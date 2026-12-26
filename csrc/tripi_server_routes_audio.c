/*
 * tripi_server_routes_audio.c - OpenAI-Compatible /v1/audio/{transcriptions,translations,speech}
 *                               HTTP Route Handlers (Whisper ASR + Kokoro TTS).
 *
 * Pure GNU C11; zero abort()/exit(); TSan-safe rwlock-guarded state.
 */
#define _GNU_SOURCE

#include "tripi_server_routes_audio.h"
#include "tripi_json.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AUDIO_DEFAULT_SPEECH_MAX_BODY (256u * 1024u)

struct TriPiAudioRoutesState {
    pthread_rwlock_t     rwlock;
    bool                 rwlock_inited;
    const TriPiWhisper  *whisper;
    const TriPiKokoro   *kokoro;
    TriPiAsrCapability   asr_cap;
    TriPiTtsCapability   tts_cap;
    size_t               max_audio_upload_bytes;
    size_t               max_speech_body_bytes;
    int                  unconfigured_http_status;
    void               (*note_req_result)(void *host_ctx, bool ok);
    void                *host_ctx;
};

static void set_err(char *err, size_t err_cap, const char *fmt, ...) {
    if (!err || err_cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_cap, fmt, ap);
    va_end(ap);
}

static void note_result(const TriPiAudioRoutesState *st, bool ok) {
    if (st && st->note_req_result) {
        st->note_req_result(st->host_ctx, ok);
    }
}

static int map_audio_err_http(TriPiAudioError err, int uncfg_status) {
    switch (err) {
        case TRIPI_AUDIO_OK:                        return 200;
        case TRIPI_AUDIO_ERR_CAPABILITY_UNVERIFIED: return uncfg_status;
        case TRIPI_AUDIO_ERR_INVALID_ARG:
        case TRIPI_AUDIO_ERR_CORRUPT_WAV:
        case TRIPI_AUDIO_ERR_UNSUPPORTED_FORMAT:
        case TRIPI_AUDIO_ERR_INVALID_JSON:
        case TRIPI_AUDIO_ERR_INVALID_UTF8:
        case TRIPI_AUDIO_ERR_TEXT_TOO_LONG:
        case TRIPI_AUDIO_ERR_UNKNOWN_VOICE:
        case TRIPI_AUDIO_ERR_INVALID_SPEED:
        case TRIPI_AUDIO_ERR_SAMPLE_RATE_LIMIT:     return 400;
        case TRIPI_AUDIO_ERR_DURATION_LIMIT:
        case TRIPI_AUDIO_ERR_BUFFER_LIMIT:          return 413;
        case TRIPI_AUDIO_ERR_CANCELLED:             return 499;
        case TRIPI_AUDIO_ERR_OOM:
        case TRIPI_AUDIO_ERR_BACKEND_FAILED:
        default:                                    return 500;
    }
}

static const char *http_status_str(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 499: return "Client Closed Request";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

/* ============================================================================
 * Lifecycle & Configuration
 * ============================================================================ */

void tripi_server_audio_routes_config_default(TriPiAudioRoutesConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_audio_upload_bytes   = TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
    cfg->max_speech_body_bytes    = AUDIO_DEFAULT_SPEECH_MAX_BODY;
    cfg->unconfigured_http_status = 503;
}

static void apply_whisper_locked(TriPiAudioRoutesState *st,
                                 const TriPiWhisper *whisper,
                                 const TriPiAsrCapability *cap_opt) {
    st->whisper = whisper;
    tripi_audio_asr_capability_init(&st->asr_cap);
    if (cap_opt) {
        st->asr_cap = *cap_opt;
    } else if (whisper) {
        (void)tripi_whisper_fill_capability(whisper, &st->asr_cap);
    }
}

static void apply_kokoro_locked(TriPiAudioRoutesState *st,
                                const TriPiKokoro *kokoro,
                                const TriPiTtsCapability *cap_opt) {
    st->kokoro = kokoro;
    tripi_audio_tts_capability_init(&st->tts_cap);
    if (cap_opt) {
        st->tts_cap = *cap_opt;
    } else if (kokoro) {
        (void)tripi_kokoro_fill_capability(kokoro, &st->tts_cap);
    }
}

TriPiAudioRoutesState *tripi_server_audio_routes_create(const TriPiAudioRoutesConfig *cfg,
                                                        char *err,
                                                        size_t err_cap) {
    TriPiAudioRoutesConfig c;
    if (cfg) c = *cfg;
    else tripi_server_audio_routes_config_default(&c);

    TriPiAudioRoutesState *st = (TriPiAudioRoutesState *)calloc(1, sizeof(TriPiAudioRoutesState));
    if (!st) {
        set_err(err, err_cap, "OOM allocating TriPiAudioRoutesState");
        return NULL;
    }
    if (pthread_rwlock_init(&st->rwlock, NULL) != 0) {
        free(st);
        set_err(err, err_cap, "failed initializing audio routes rwlock");
        return NULL;
    }
    st->rwlock_inited          = true;
    st->max_audio_upload_bytes = c.max_audio_upload_bytes ? c.max_audio_upload_bytes
                                                          : TRIPI_AUDIO_ASR_DEFAULT_MAX_BYTES;
    st->max_speech_body_bytes  = c.max_speech_body_bytes  ? c.max_speech_body_bytes
                                                          : AUDIO_DEFAULT_SPEECH_MAX_BODY;
    st->unconfigured_http_status = (c.unconfigured_http_status == 501 || c.unconfigured_http_status == 503)
                                       ? c.unconfigured_http_status
                                       : 503;
    st->note_req_result        = c.note_req_result;
    st->host_ctx               = c.host_ctx;

    apply_whisper_locked(st, c.whisper, c.asr_cap_opt);
    apply_kokoro_locked(st, c.kokoro, c.tts_cap_opt);
    return st;
}

void tripi_server_audio_routes_destroy(TriPiAudioRoutesState *st) {
    if (!st) return;
    if (st->rwlock_inited) {
        pthread_rwlock_destroy(&st->rwlock);
        st->rwlock_inited = false;
    }
    free(st);
}

int tripi_server_audio_routes_set_whisper(TriPiAudioRoutesState *st,
                                          const TriPiWhisper *whisper,
                                          const TriPiAsrCapability *asr_cap_opt) {
    if (!st) return -1;
    pthread_rwlock_wrlock(&st->rwlock);
    apply_whisper_locked(st, whisper, asr_cap_opt);
    pthread_rwlock_unlock(&st->rwlock);
    return 0;
}

int tripi_server_audio_routes_set_kokoro(TriPiAudioRoutesState *st,
                                         const TriPiKokoro *kokoro,
                                         const TriPiTtsCapability *tts_cap_opt) {
    if (!st) return -1;
    pthread_rwlock_wrlock(&st->rwlock);
    apply_kokoro_locked(st, kokoro, tts_cap_opt);
    pthread_rwlock_unlock(&st->rwlock);
    return 0;
}

uint32_t tripi_server_audio_routes_advertised_endpoints(const TriPiAudioRoutesState *st) {
    if (!st) return TRIPI_AUDIO_EP_NONE;
    TriPiAudioRoutesState *mst = (TriPiAudioRoutesState *)st;
    pthread_rwlock_rdlock(&mst->rwlock);
    const TriPiAsrCapability *ac = st->whisper ? &st->asr_cap : NULL;
    const TriPiTtsCapability *tc = st->kokoro  ? &st->tts_cap : NULL;
    uint32_t mask = tripi_audio_advertised_endpoints(ac, tc);
    pthread_rwlock_unlock(&mst->rwlock);
    return mask;
}

/* ============================================================================
 * Multipart / Query / Subtitle Helpers
 * ============================================================================ */

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool query_get_param(const char *query, const char *key, char *out, size_t out_cap) {
    if (out && out_cap > 0u) out[0] = '\0';
    if (!query || !query[0] || !key || !key[0] || !out || out_cap < 2u) return false;
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t slen = amp ? (size_t)(amp - p) : strlen(p);
        if (slen > klen && memcmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1u;
            size_t vlen = slen - klen - 1u;
            size_t w = 0u;
            for (size_t i = 0; i < vlen && w + 1u < out_cap; i++) {
                if (v[i] == '%' && i + 2u < vlen) {
                    int h1 = hex_digit(v[i + 1u]), h2 = hex_digit(v[i + 2u]);
                    if (h1 >= 0 && h2 >= 0) {
                        char ch = (char)((h1 << 4) | h2);
                        if (ch == '\0') return false;
                        out[w++] = ch;
                        i += 2u;
                        continue;
                    }
                } else if (v[i] == '+') {
                    out[w++] = ' ';
                    continue;
                }
                out[w++] = v[i];
            }
            out[w] = '\0';
            return true;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return false;
}

static bool parse_multipart_boundary(const char *ct, char *out_b, size_t cap) {
    if (out_b && cap > 0u) out_b[0] = '\0';
    if (!ct || !out_b || cap < 4u) return false;
    if (strncasecmp(ct, "multipart/form-data", 19u) != 0) return false;
    const char *p = ct + 19u;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ';') p++;
        if (!*p) break;
        if (strncasecmp(p, "boundary=", 9u) == 0) {
            p += 9u;
            bool quoted = (*p == '"');
            if (quoted) p++;
            size_t w = 0u;
            while (*p && w + 1u < cap) {
                if (quoted) { if (*p == '"') break; }
                else if (*p == ';' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') break;
                if ((unsigned char)*p < 0x20u || (unsigned char)*p == 0x7Fu) return false;
                out_b[w++] = *p++;
            }
            out_b[w] = '\0';
            if (quoted && *p != '"') return false;
            return (w >= 1u && w <= 128u);
        }
        while (*p && *p != ';') p++;
    }
    return false;
}

static bool parse_cd_name(const char *hdr_block, size_t hdr_len, char *out_name, size_t cap) {
    if (out_name && cap > 0u) out_name[0] = '\0';
    if (!hdr_block || hdr_len == 0u) return false;
    /* Find "name=" inside Content-Disposition header */
    for (size_t i = 0; i + 5u < hdr_len; i++) {
        if ((i == 0u || hdr_block[i - 1u] == ';' || hdr_block[i - 1u] == ' ' || hdr_block[i - 1u] == '\t') &&
            strncasecmp(hdr_block + i, "name=", 5u) == 0) {
            size_t p = i + 5u;
            bool quoted = (p < hdr_len && hdr_block[p] == '"');
            if (quoted) p++;
            size_t w = 0u;
            while (p < hdr_len && w + 1u < cap) {
                char c = hdr_block[p++];
                if (quoted) { if (c == '"') break; }
                else if (c == ';' || c == '\r' || c == '\n') break;
                out_name[w++] = c;
            }
            out_name[w] = '\0';
            return w > 0u;
        }
    }
    return false;
}

static const uint8_t *find_bytes(const uint8_t *hay, size_t hay_len,
                                 const uint8_t *ndl, size_t ndl_len) {
    if (!hay || !ndl || ndl_len == 0u || hay_len < ndl_len) return NULL;
    for (size_t i = 0; i + ndl_len <= hay_len; i++) {
        if (hay[i] == ndl[0] && memcmp(hay + i, ndl, ndl_len) == 0) return hay + i;
    }
    return NULL;
}

typedef struct {
    const uint8_t *file_bytes;
    size_t         file_len;
    char           model[TRIPI_AUDIO_MODEL_ID_MAX];
    char           language[TRIPI_AUDIO_LANG_MAX];
    char           response_format[32];
    char           prompt[512];
    bool           has_temperature;
    float          temperature;
    bool           want_timestamps;
} AsrParsedReq;

/* Validate RFC 2046 §5.1.1 suffix immediately following "--<boundary>":
 *   - Closing delimiter: "--" + optional LWSP (' '/'\\t') + (EOF | "\\r\\n" | "\\n")
 *   - Part delimiter:    optional LWSP (' '/'\\t') + ("\\r\\n" | "\\n") */
static bool match_multipart_delim_suffix(const uint8_t *after, const uint8_t *end,
                                         bool *out_is_close, const uint8_t **out_after_line) {
    const uint8_t *p = after;
    bool is_close = false;
    if (p + 2 <= end && p[0] == '-' && p[1] == '-') {
        is_close = true;
        p += 2;
    }
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    if (is_close) {
        if (p == end) {
            if (out_is_close) *out_is_close = true;
            if (out_after_line) *out_after_line = p;
            return true;
        }
        if (p + 2 <= end && p[0] == '\r' && p[1] == '\n') {
            if (out_is_close) *out_is_close = true;
            if (out_after_line) *out_after_line = p + 2;
            return true;
        }
        if (p < end && p[0] == '\n') {
            if (out_is_close) *out_is_close = true;
            if (out_after_line) *out_after_line = p + 1;
            return true;
        }
        return false;
    }
    if (p + 2 <= end && p[0] == '\r' && p[1] == '\n') {
        if (out_is_close) *out_is_close = false;
        if (out_after_line) *out_after_line = p + 2;
        return true;
    }
    if (p < end && p[0] == '\n') {
        if (out_is_close) *out_is_close = false;
        if (out_after_line) *out_after_line = p + 1;
        return true;
    }
    return false;
}

/* Locate the next RFC 2046 framed "--<boundary>" within [search_start, end).
 * Scans past embedded false matches inside binary audio payloads. */
static const uint8_t *find_multipart_delim(const uint8_t *search_start,
                                           const uint8_t *end,
                                           const uint8_t *delim,
                                           size_t dlen,
                                           bool allow_at_start,
                                           const uint8_t **out_body_end,
                                           bool *out_is_close,
                                           const uint8_t **out_after_line) {
    const uint8_t *scan = search_start;
    while (scan < end) {
        const uint8_t *hit = find_bytes(scan, (size_t)(end - scan), delim, dlen);
        if (!hit) return NULL;

        bool framing_ok = false;
        const uint8_t *body_end = hit;
        if (hit == search_start) {
            if (allow_at_start) {
                framing_ok = true;
                body_end = hit;
            }
        } else if (hit[-1] == '\n') {
            framing_ok = true;
            if (hit - search_start >= 2 && hit[-2] == '\r') {
                body_end = hit - 2;
            } else {
                body_end = hit - 1;
            }
        }

        if (framing_ok) {
            bool is_close = false;
            const uint8_t *after_line = NULL;
            if (match_multipart_delim_suffix(hit + dlen, end, &is_close, &after_line)) {
                if (out_body_end) *out_body_end = body_end;
                if (out_is_close) *out_is_close = is_close;
                if (out_after_line) *out_after_line = after_line;
                return hit;
            }
        }
        scan = hit + 1;
    }
    return NULL;
}

static bool parse_multipart_asr(const uint8_t *body, size_t body_len,
                                const char *boundary, AsrParsedReq *out,
                                char *err, size_t err_cap) {
    char delim[144];
    int dn = snprintf(delim, sizeof(delim), "--%s", boundary);
    if (dn <= 2 || (size_t)dn >= sizeof(delim)) {
        set_err(err, err_cap, "invalid multipart boundary");
        return false;
    }
    if (!body || body_len == 0u) {
        set_err(err, err_cap, "multipart boundary not found in request body");
        return false;
    }
    size_t dlen = (size_t)dn;
    const uint8_t *end = body + body_len;
    bool is_close = false;
    const uint8_t *part_hdr = NULL;
    const uint8_t *cur = find_multipart_delim(body, end, (const uint8_t *)delim, dlen,
                                              true, NULL, &is_close, &part_hdr);
    if (!cur) {
        set_err(err, err_cap, "multipart boundary not found in request body");
        return false;
    }
    while (!is_close && part_hdr && part_hdr < end) {
        /* Locate header/body separator \r\n\r\n or \n\n */
        const uint8_t *hdr_end = find_bytes(part_hdr, (size_t)(end - part_hdr), (const uint8_t *)"\r\n\r\n", 4u);
        size_t sep_len = 4u;
        if (!hdr_end) {
            hdr_end = find_bytes(part_hdr, (size_t)(end - part_hdr), (const uint8_t *)"\n\n", 2u);
            sep_len = 2u;
        }
        if (!hdr_end) {
            set_err(err, err_cap, "unterminated multipart part headers");
            return false;
        }
        char field_name[64] = {0};
        (void)parse_cd_name((const char *)part_hdr, (size_t)(hdr_end - part_hdr), field_name, sizeof(field_name));

        const uint8_t *part_data = hdr_end + sep_len;
        const uint8_t *body_end = NULL;
        bool next_is_close = false;
        const uint8_t *next_hdr = NULL;
        const uint8_t *next_delim = find_multipart_delim(part_data, end, (const uint8_t *)delim, dlen,
                                                         false, &body_end, &next_is_close, &next_hdr);
        if (!next_delim || !body_end || body_end < part_data) {
            set_err(err, err_cap, "unterminated multipart part body");
            return false;
        }
        size_t part_len = (size_t)(body_end - part_data);

        if (strcmp(field_name, "file") == 0) {
            out->file_bytes = part_data;
            out->file_len   = part_len;
        } else if (part_len < 512u) {
            char val[512];
            memcpy(val, part_data, part_len);
            val[part_len] = '\0';
            if (strcmp(field_name, "model") == 0) {
                snprintf(out->model, sizeof(out->model), "%.*s",
                         (int)(sizeof(out->model) - 1u), val);
            } else if (strcmp(field_name, "language") == 0) {
                snprintf(out->language, sizeof(out->language), "%.*s",
                         (int)(sizeof(out->language) - 1u), val);
            } else if (strcmp(field_name, "response_format") == 0) {
                snprintf(out->response_format, sizeof(out->response_format), "%.*s",
                         (int)(sizeof(out->response_format) - 1u), val);
            } else if (strcmp(field_name, "prompt") == 0) {
                snprintf(out->prompt, sizeof(out->prompt), "%.*s",
                         (int)(sizeof(out->prompt) - 1u), val);
            } else if (strcmp(field_name, "temperature") == 0) {
                char *ep = NULL;
                double tv = strtod(val, &ep);
                if (ep && ep != val && isfinite(tv) && tv >= 0.0 && tv <= 1.0) {
                    out->has_temperature = true;
                    out->temperature     = (float)tv;
                }
            } else if (strcmp(field_name, "timestamp_granularities[]") == 0 ||
                       strcmp(field_name, "timestamp_granularities") == 0) {
                out->want_timestamps = true;
            }
        }
        is_close = next_is_close;
        part_hdr = next_hdr;
    }
    if (!is_close) {
        set_err(err, err_cap, "missing closing multipart boundary");
        return false;
    }
    return true;
}

static void fmt_ts_srt(double sec, char out[32], char ms_sep) {
    if (!isfinite(sec) || sec < 0.0) sec = 0.0;
    long total_ms = lrint(sec * 1000.0);
    long h  = total_ms / 3600000L;
    long m  = (total_ms / 60000L) % 60L;
    long s  = (total_ms / 1000L) % 60L;
    long ms = total_ms % 1000L;
    snprintf(out, 32u, "%02ld:%02ld:%02ld%c%03ld", h, m, s, ms_sep, ms);
}

static TriPiAudioError serialize_srt_vtt(const TriPiAsrResult *res, bool is_vtt,
                                         char **out_body, size_t *out_len) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) return TRIPI_AUDIO_ERR_OOM;
    if (is_vtt) tripi_jb_puts(&jb, "WEBVTT\n\n");

    char t0[32], t1[32];
    for (size_t i = 0; i < res->n_segments; i++) {
        const TriPiAsrSegment *sg = &res->segments[i];
        fmt_ts_srt(sg->start_s, t0, is_vtt ? '.' : ',');
        fmt_ts_srt(sg->end_s,   t1, is_vtt ? '.' : ',');
        if (!is_vtt) tripi_jb_printf(&jb, "%zu\n", i + 1u);
        tripi_jb_printf(&jb, "%s --> %s\n%s\n\n", t0, t1, sg->text ? sg->text : "");
    }
    *out_body = jb.buf;
    *out_len  = jb.len;
    return TRIPI_AUDIO_OK;
}

/* ============================================================================
 * POST /v1/audio/transcriptions & POST /v1/audio/translations
 * ============================================================================ */

static void handle_audio_asr(TriPiHttpConn *conn, const TriPiHttpReq *req,
                             TriPiAudioRoutesState *st, bool is_translation) {
    pthread_rwlock_rdlock(&st->rwlock);
    const TriPiWhisper *w = st->whisper;
    TriPiAsrCapability cap = st->asr_cap;
    int uncfg_status = st->unconfigured_http_status;

    char err[256] = {0};
    if (!w) {
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        tripi_http_conn_send_openai_error(
            conn, uncfg_status, http_status_str(uncfg_status),
            is_translation ? "no Whisper ASR model configured for /v1/audio/translations"
                           : "no Whisper ASR model configured for /v1/audio/transcriptions");
        return;
    }

    TriPiAudioError gate_rc = tripi_audio_asr_route_allowed(&cap, is_translation, err, sizeof(err));
    if (gate_rc != TRIPI_AUDIO_OK) {
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        int hst = map_audio_err_http(gate_rc, uncfg_status);
        tripi_http_conn_send_openai_error(conn, hst, http_status_str(hst), err);
        return;
    }

    AsrParsedReq preq;
    memset(&preq, 0, sizeof(preq));
    char boundary[132] = {0};
    if (req->has_content_type && parse_multipart_boundary(req->content_type, boundary, sizeof(boundary))) {
        if (!parse_multipart_asr((const uint8_t *)req->body, req->body_len, boundary,
                                 &preq, err, sizeof(err))) {
            pthread_rwlock_unlock(&st->rwlock);
            note_result(st, false);
            tripi_http_conn_send_openai_error(conn, 400, "Bad Request", err);
            return;
        }
    } else if (req->body && req->body_len > 0u) {
        /* Raw audio/wav or application/octet-stream with optional query params */
        preq.file_bytes = (const uint8_t *)req->body;
        preq.file_len   = req->body_len;
        (void)query_get_param(req->query, "model", preq.model, sizeof(preq.model));
        (void)query_get_param(req->query, "language", preq.language, sizeof(preq.language));
        (void)query_get_param(req->query, "response_format", preq.response_format, sizeof(preq.response_format));
        (void)query_get_param(req->query, "prompt", preq.prompt, sizeof(preq.prompt));
        char tbuf[32] = {0};
        if (query_get_param(req->query, "temperature", tbuf, sizeof(tbuf))) {
            char *ep = NULL;
            double tv = strtod(tbuf, &ep);
            if (ep && ep != tbuf && isfinite(tv) && tv >= 0.0 && tv <= 1.0) {
                preq.has_temperature = true;
                preq.temperature     = (float)tv;
            }
        }
    }

    if (!preq.file_bytes || preq.file_len == 0u) {
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        tripi_http_conn_send_openai_error_param(
            conn, 400, "Bad Request", "file", "missing required audio 'file' payload");
        return;
    }

    /* Validate response_format */
    bool is_srt = (strcmp(preq.response_format, "srt") == 0);
    bool is_vtt = (strcmp(preq.response_format, "vtt") == 0);
    TriPiAsrResponseFormat fmt = TRIPI_AUDIO_ASR_FMT_JSON;
    if (!is_srt && !is_vtt) {
        TriPiAudioError frc = tripi_audio_parse_asr_response_format(preq.response_format, &fmt);
        if (frc != TRIPI_AUDIO_OK) {
            pthread_rwlock_unlock(&st->rwlock);
            note_result(st, false);
            tripi_http_conn_send_openai_error_param(
                conn, 400, "Bad Request", "response_format",
                "unsupported response_format (supported: json, text, verbose_json, srt, vtt)");
            return;
        }
    }

    TriPiWhisperDecodeOptions dopts;
    tripi_whisper_decode_options_default(&dopts);
    dopts.is_translation    = is_translation;
    dopts.return_timestamps = preq.want_timestamps || is_srt || is_vtt ||
                              (fmt == TRIPI_AUDIO_ASR_FMT_VERBOSE_JSON);
    if (preq.language[0]) {
        snprintf(dopts.language, sizeof(dopts.language), "%s", preq.language);
    }
    if (preq.prompt[0]) dopts.prompt = preq.prompt;
    if (preq.has_temperature) {
        dopts.temperatures[0] = preq.temperature;
        dopts.n_temperatures  = 1u;
    }

    TriPiAsrResult res;
    TriPiAudioError rc = tripi_whisper_transcribe_wav(
        w, preq.file_bytes, preq.file_len, &dopts, NULL, &res, err, sizeof(err));
    pthread_rwlock_unlock(&st->rwlock);

    if (rc != TRIPI_AUDIO_OK) {
        note_result(st, false);
        int hst = map_audio_err_http(rc, uncfg_status);
        tripi_http_conn_send_openai_error(conn, hst, http_status_str(hst),
                                          err[0] ? err : tripi_audio_strerror(rc));
        return;
    }

    char *body = NULL;
    size_t body_len = 0u;
    const char *ctype = "application/json";
    if (is_srt || is_vtt) {
        rc = serialize_srt_vtt(&res, is_vtt, &body, &body_len);
        ctype = is_vtt ? "text/vtt; charset=utf-8" : "application/x-subrip; charset=utf-8";
    } else {
        rc = tripi_audio_asr_serialize_response(&res, fmt, cap.max_output_bytes,
                                                &body, &body_len, &ctype, err, sizeof(err));
    }
    tripi_audio_asr_result_free(&res);

    if (rc != TRIPI_AUDIO_OK || !body) {
        note_result(st, false);
        int hst = map_audio_err_http(rc, uncfg_status);
        tripi_http_conn_send_openai_error(conn, hst, http_status_str(hst),
                                          err[0] ? err : "failed serializing ASR response");
        return;
    }

    int sret = tripi_http_conn_send_text(conn, 200, "OK", ctype, body, body_len);
    free(body);
    note_result(st, sret == TRIPI_HTTP_SEND_OK);
}

static void route_transcriptions(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_audio_asr(conn, req, (TriPiAudioRoutesState *)ctx, false);
}

static void route_translations(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_audio_asr(conn, req, (TriPiAudioRoutesState *)ctx, true);
}

/* ============================================================================
 * POST /v1/audio/speech (Buffered WAV/PCM + Chunked HTTP/1.1 Streaming)
 * ============================================================================ */

typedef struct {
    TriPiHttpConn         *conn;
    TriPiTtsResponseFormat fmt;
    uint32_t               sample_rate;
    bool                   headers_committed;
    size_t                 max_output_bytes;
    size_t                 bytes_sent;
} SpeechStreamSink;

static int send_http_chunk(TriPiHttpConn *conn, const uint8_t *data, size_t len) {
    if (len == 0u) return TRIPI_HTTP_SEND_OK;
    char chdr[32];
    int n = snprintf(chdr, sizeof(chdr), "%zx\r\n", len);
    if (n <= 0 || (size_t)n >= sizeof(chdr)) return TRIPI_HTTP_SEND_ERR_INVALID;
    if (tripi_http_conn_write_all(conn, chdr, (size_t)n) != TRIPI_HTTP_SEND_OK) return TRIPI_HTTP_SEND_ERR_IO;
    if (tripi_http_conn_write_all(conn, data, len) != TRIPI_HTTP_SEND_OK) return TRIPI_HTTP_SEND_ERR_IO;
    return tripi_http_conn_write_all(conn, "\r\n", 2u);
}

static TriPiAudioError speech_stream_chunk_cb(const float *pcm_f32, size_t n_samples,
                                              uint32_t sample_rate, uint32_t chunk_idx,
                                              void *user) {
    (void)chunk_idx;
    SpeechStreamSink *sk = (SpeechStreamSink *)user;
    if (n_samples == 0u) return TRIPI_AUDIO_OK;

    size_t max_bytes = sk->max_output_bytes ? sk->max_output_bytes
                                            : TRIPI_AUDIO_TTS_DEFAULT_MAX_BYTES;
    size_t hdr_bytes = (!sk->headers_committed && sk->fmt == TRIPI_AUDIO_TTS_FMT_WAV) ? 44u : 0u;
    if (sk->bytes_sent >= max_bytes || hdr_bytes > max_bytes - sk->bytes_sent) {
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }
    size_t rem = max_bytes - sk->bytes_sent - hdr_bytes;
    if (rem == 0u || n_samples > rem / 2u) {
        return TRIPI_AUDIO_ERR_BUFFER_LIMIT;
    }

    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    TriPiAudioError rc = tripi_audio_pcm16_encode_raw(pcm_f32, n_samples, rem, NULL,
                                                      &raw, &raw_len, NULL, 0u);
    if (rc != TRIPI_AUDIO_OK) return rc;

    if (!sk->headers_committed) {
        const char *ctype = (sk->fmt == TRIPI_AUDIO_TTS_FMT_WAV) ? "audio/wav" : "audio/pcm";
        char extra[160];
        snprintf(extra, sizeof(extra),
                 "Transfer-Encoding: chunked\r\nX-TriPi-Sample-Rate: %u\r\n",
                 sample_rate);
        if (tripi_http_conn_begin_stream(sk->conn, 200, "OK", ctype, extra, NULL, 0u, NULL) != TRIPI_HTTP_SEND_OK) {
            free(raw);
            return TRIPI_AUDIO_ERR_BACKEND_FAILED;
        }
        sk->headers_committed = true;
        if (sk->fmt == TRIPI_AUDIO_TTS_FMT_WAV) {
            uint8_t whdr[44];
            tripi_audio_wav_header_write(whdr, sample_rate, 0xFFFFFFFFu);
            if (send_http_chunk(sk->conn, whdr, 44u) != TRIPI_HTTP_SEND_OK) {
                free(raw);
                return TRIPI_AUDIO_ERR_BACKEND_FAILED;
            }
            sk->bytes_sent += 44u;
        }
    }

    int wrc = send_http_chunk(sk->conn, raw, raw_len);
    free(raw);
    if (wrc != TRIPI_HTTP_SEND_OK) return TRIPI_AUDIO_ERR_BACKEND_FAILED;
    sk->bytes_sent += raw_len;
    return TRIPI_AUDIO_OK;
}

static void route_speech(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiAudioRoutesState *st = (TriPiAudioRoutesState *)ctx;
    pthread_rwlock_rdlock(&st->rwlock);
    const TriPiKokoro *k = st->kokoro;
    TriPiTtsCapability cap = st->tts_cap;
    int uncfg_status = st->unconfigured_http_status;

    char err[256] = {0};
    if (!k) {
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        tripi_http_conn_send_openai_error(
            conn, uncfg_status, http_status_str(uncfg_status),
            "no Kokoro TTS model configured for /v1/audio/speech");
        return;
    }

    TriPiAudioError gate_rc = tripi_audio_tts_route_allowed(&cap, err, sizeof(err));
    if (gate_rc != TRIPI_AUDIO_OK) {
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        int hst = map_audio_err_http(gate_rc, uncfg_status);
        tripi_http_conn_send_openai_error(conn, hst, http_status_str(hst), err);
        return;
    }

    if (!req->body || req->body_len == 0u) {
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "empty /v1/audio/speech body");
        return;
    }

    /* Parse JSON strictly (allowing OpenAI fields + optional stream & phonemes_mode) */
    char jerr[192] = {0};
    TriPiJson *root = tripi_json_parse_ex(req->body, req->body_len, TRIPI_JSON_PARSE_STRICT,
                                          jerr, sizeof(jerr));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        tripi_http_conn_send_openai_error(conn, 400, "Bad Request",
                                          jerr[0] ? jerr : "expected JSON object");
        return;
    }

    for (size_t i = 0; i < root->v.obj.len; i++) {
        const char *key = root->v.obj.keys[i];
        bool ok = (strcmp(key, "model") == 0 || strcmp(key, "input") == 0 ||
                   strcmp(key, "voice") == 0 || strcmp(key, "response_format") == 0 ||
                   strcmp(key, "speed") == 0 || strcmp(key, "stream") == 0 ||
                   strcmp(key, "phonemes_mode") == 0);
        if (!ok) {
            snprintf(err, sizeof(err), "unknown /v1/audio/speech field '%s'", key);
            tripi_json_free(root);
            pthread_rwlock_unlock(&st->rwlock);
            note_result(st, false);
            tripi_http_conn_send_openai_error(conn, 400, "Bad Request", err);
            return;
        }
    }

    const TriPiJson *j_model = tripi_json_get(root, "model");
    const TriPiJson *j_input = tripi_json_get(root, "input");
    const TriPiJson *j_voice = tripi_json_get(root, "voice");
    const TriPiJson *j_fmt   = tripi_json_get(root, "response_format");
    const TriPiJson *j_speed = tripi_json_get(root, "speed");
    const TriPiJson *j_strm  = tripi_json_get(root, "stream");
    const TriPiJson *j_phm   = tripi_json_get(root, "phonemes_mode");

    if (!j_input || j_input->type != TRIPI_JSON_STRING || j_input->v.str.len == 0u) {
        tripi_json_free(root);
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "input",
                                                "missing or empty required 'input' string");
        return;
    }
    if (j_model && j_model->type == TRIPI_JSON_STRING && j_model->v.str.len > 0u &&
        strcmp(j_model->v.str.s, cap.model_id) != 0) {
        snprintf(err, sizeof(err), "model '%s' does not match loaded TTS model '%s'",
                 j_model->v.str.s, cap.model_id);
        tripi_json_free(root);
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "model", err);
        return;
    }

    char voice_buf[TRIPI_AUDIO_VOICE_ID_MAX];
    if (j_voice && j_voice->type == TRIPI_JSON_STRING && j_voice->v.str.len > 0u) {
        snprintf(voice_buf, sizeof(voice_buf), "%s", j_voice->v.str.s);
    } else if (tripi_kokoro_num_voices(k) > 0u) {
        snprintf(voice_buf, sizeof(voice_buf), "%s", tripi_kokoro_voice_name(k, 0u));
    } else {
        voice_buf[0] = '\0';
    }

    TriPiTtsResponseFormat fmt = TRIPI_AUDIO_TTS_FMT_WAV;
    if (j_fmt) {
        if (j_fmt->type != TRIPI_JSON_STRING) {
            tripi_json_free(root); pthread_rwlock_unlock(&st->rwlock);
            note_result(st, false);
            tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "response_format",
                                                    "response_format must be a string");
            return;
        }
        if (strcmp(j_fmt->v.str.s, "wav") == 0) fmt = TRIPI_AUDIO_TTS_FMT_WAV;
        else if (strcmp(j_fmt->v.str.s, "pcm") == 0) fmt = TRIPI_AUDIO_TTS_FMT_PCM;
        else {
            tripi_json_free(root); pthread_rwlock_unlock(&st->rwlock);
            note_result(st, false);
            tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "response_format",
                                                    "unsupported response_format (supported: wav, pcm)");
            return;
        }
    }

    double speed = 1.0;
    if (j_speed) {
        if (!tripi_json_as_f64_finite(j_speed, &speed) ||
            speed < TRIPI_AUDIO_TTS_SPEED_MIN || speed > TRIPI_AUDIO_TTS_SPEED_MAX) {
            tripi_json_free(root); pthread_rwlock_unlock(&st->rwlock);
            note_result(st, false);
            tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "speed",
                                                    "speed must be in [0.25, 4.0]");
            return;
        }
    }

    bool stream_mode   = (j_strm && j_strm->type == TRIPI_JSON_BOOL && j_strm->v.b);
    bool phonemes_mode = (j_phm  && j_phm->type  == TRIPI_JSON_BOOL && j_phm->v.b);

    char *norm_text = NULL;
    size_t norm_len = 0u;
    TriPiAudioError nrc = tripi_audio_tts_normalize_text(
        j_input->v.str.s, j_input->v.str.len, cap.max_text_bytes,
        &norm_text, &norm_len, err, sizeof(err));
    tripi_json_free(root);
    if (nrc != TRIPI_AUDIO_OK) {
        pthread_rwlock_unlock(&st->rwlock);
        note_result(st, false);
        int hst = map_audio_err_http(nrc, uncfg_status);
        tripi_http_conn_send_openai_error(conn, hst, http_status_str(hst), err);
        return;
    }

    TriPiKokoroSynthOptions sopt;
    tripi_kokoro_synth_options_default(&sopt);
    sopt.voice         = voice_buf;
    sopt.speed         = (float)speed;
    sopt.phonemes_mode = phonemes_mode;
    sopt.max_samples   = (size_t)cap.max_duration_s * cap.output_sample_rate;

    if (stream_mode) {
        SpeechStreamSink sink;
        memset(&sink, 0, sizeof(sink));
        sink.conn             = conn;
        sink.fmt              = fmt;
        sink.sample_rate      = cap.output_sample_rate;
        sink.max_output_bytes = cap.max_output_bytes;

        size_t total_samp = 0u;
        TriPiAudioError rc = tripi_kokoro_synthesize_stream(
            k, norm_text, &sopt, speech_stream_chunk_cb, &sink, NULL,
            &total_samp, err, sizeof(err));
        free(norm_text);
        pthread_rwlock_unlock(&st->rwlock);

        if (sink.headers_committed) {
            if (rc == TRIPI_AUDIO_OK) {
                (void)tripi_http_conn_write_all(conn, "0\r\n\r\n", 5u);
            }
            note_result(st, rc == TRIPI_AUDIO_OK);
            return;
        }
        note_result(st, false);
        int hst = map_audio_err_http(rc, uncfg_status);
        tripi_http_conn_send_openai_error(conn, hst, http_status_str(hst),
                                          err[0] ? err : tripi_audio_strerror(rc));
        return;
    }

    float *pcm = NULL;
    size_t n_samp = 0u;
    TriPiAudioError rc = tripi_kokoro_synthesize_pcm(
        k, norm_text, &sopt, NULL, &pcm, &n_samp, err, sizeof(err));
    free(norm_text);
    pthread_rwlock_unlock(&st->rwlock);

    if (rc != TRIPI_AUDIO_OK) {
        note_result(st, false);
        int hst = map_audio_err_http(rc, uncfg_status);
        tripi_http_conn_send_openai_error(conn, hst, http_status_str(hst),
                                          err[0] ? err : tripi_audio_strerror(rc));
        return;
    }

    uint8_t *out_bytes = NULL;
    size_t out_len = 0u;
    const char *ctype = NULL;
    if (fmt == TRIPI_AUDIO_TTS_FMT_WAV) {
        rc = tripi_audio_wav_encode_pcm16(pcm, n_samp, cap.output_sample_rate,
                                          cap.max_output_bytes, NULL,
                                          &out_bytes, &out_len, err, sizeof(err));
        ctype = "audio/wav";
    } else {
        rc = tripi_audio_pcm16_encode_raw(pcm, n_samp, cap.max_output_bytes, NULL,
                                          &out_bytes, &out_len, err, sizeof(err));
        ctype = "audio/pcm";
    }
    free(pcm);

    if (rc != TRIPI_AUDIO_OK || !out_bytes) {
        note_result(st, false);
        int hst = map_audio_err_http(rc, uncfg_status);
        tripi_http_conn_send_openai_error(conn, hst, http_status_str(hst),
                                          err[0] ? err : tripi_audio_strerror(rc));
        return;
    }

    char extra[96];
    snprintf(extra, sizeof(extra), "X-TriPi-Sample-Rate: %u\r\n", cap.output_sample_rate);
    int sret = tripi_http_conn_send_text_ex(conn, 200, "OK", ctype, extra,
                                            (const char *)out_bytes, out_len);
    free(out_bytes);
    note_result(st, sret == TRIPI_HTTP_SEND_OK);
}

/* ============================================================================
 * Router Mount API
 * ============================================================================ */

int tripi_server_audio_routes_register(TriPiHttpRouter *router,
                                       TriPiAudioRoutesState *st) {
    if (!router || !st) return -1;
    if (tripi_http_router_add_conn_body(router, "POST", "/v1/audio/transcriptions", false,
                                        TRIPI_HTTP_ROUTE_INFERENCE, st->max_audio_upload_bytes,
                                        route_transcriptions, st) != 0) {
        return -1;
    }
    if (tripi_http_router_add_conn_body(router, "POST", "/v1/audio/translations", false,
                                        TRIPI_HTTP_ROUTE_INFERENCE, st->max_audio_upload_bytes,
                                        route_translations, st) != 0) {
        return -1;
    }
    if (tripi_http_router_add_conn_body(router, "POST", "/v1/audio/speech", false,
                                        TRIPI_HTTP_ROUTE_INFERENCE, st->max_speech_body_bytes,
                                        route_speech, st) != 0) {
        return -1;
    }
    return 0;
}
