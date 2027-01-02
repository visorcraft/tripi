/*
 * tripi_server_routes_ckpt.c - Self-Contained Opt-In HTTP Route Module for
 *                              Cross-Replica Checkpoint Transfer (Phase 5B / X5).
 *
 * Strictly server-side: zero libtripi_engine.map exports, zero abort()/exit().
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_server_routes_ckpt.h"
#include "tripi_mkkv.h"

#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * Internal Utilities (Zero External Helpers Required)
 * ============================================================================ */

static void ckpt_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void ckpt_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0u) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t i = 0u; i < len; i++) {
        p[i] = 0u;
    }
}

static bool ckpt_safe_id(const char *s, size_t cap, bool allow_empty) {
    if (!s || cap == 0u) return false;
    size_t len = 0u;
    while (len < cap && s[len] != '\0') {
        unsigned char c = (unsigned char)s[len];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ':';
        if (!ok) return false;
        len++;
    }
    if (len == cap) return false;
    return allow_empty || len > 0u;
}

static uint64_t ckpt_now_unix_ms(const TriPiCkptRoutesState *st) {
    if (st && st->clock_unix_ms_fn) {
        return st->clock_unix_ms_fn(st->user_ctx);
    }
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) return 0ULL;
    if (ts.tv_sec < 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

static const char *ckpt_http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 409: return "Conflict";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

int tripi_server_ckpt_status_to_http(TriPiCkptTransferStatus st) {
    switch (st) {
        case TRIPI_CKPT_XFER_OK:                         return 200;
        case TRIPI_CKPT_XFER_ERR_AUTH_FAILED:            return 401;
        case TRIPI_CKPT_XFER_ERR_PEER_UNTRUSTED:
        case TRIPI_CKPT_XFER_ERR_TENANT_MISMATCH:        return 403;
        case TRIPI_CKPT_XFER_ERR_STALE_GENERATION:       return 409;
        case TRIPI_CKPT_XFER_ERR_MODEL_MISMATCH:
        case TRIPI_CKPT_XFER_ERR_TOKENIZER_MISMATCH:
        case TRIPI_CKPT_XFER_ERR_ADAPTER_MISMATCH:
        case TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH:
        case TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH:
        case TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH:
        case TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH:        return 422;
        case TRIPI_CKPT_XFER_ERR_OOM:                    return 500;
        case TRIPI_CKPT_XFER_ERR_INVALID:
        case TRIPI_CKPT_XFER_ERR_MAGIC_OR_VERSION:
        case TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN:
        case TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE:
        case TRIPI_CKPT_XFER_ERR_PAYLOAD_HASH_MISMATCH:
        case TRIPI_CKPT_XFER_ERR_BUFFER_TOO_SMALL:
        case TRIPI_CKPT_XFER_ERR_UNKNOWN_FLAGS:
        case TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID:
        default:                                         return 400;
    }
}

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t rd_u64_le(const uint8_t *p) {
    uint64_t v = 0u;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i]) << (i * 8);
    return v;
}

static void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void wr_u64_le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
}

/* ---- Strict Self-Contained RFC 4648 Base64 Codec ---- */

static char *ckpt_b64_encode(const uint8_t *src, size_t len, size_t *out_len) {
    static const char k_tab[65] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (out_len) *out_len = 0u;
    if (!src && len > 0u) return NULL;
    if (len > (SIZE_MAX / 4u) * 3u - 4u) return NULL;
    size_t enc_len = ((len + 2u) / 3u) * 4u;
    char *out = (char *)malloc(enc_len + 1u);
    if (!out) return NULL;

    size_t i = 0u, o = 0u;
    while (i + 3u <= len) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1u] << 8) | (uint32_t)src[i + 2u];
        out[o++] = k_tab[(v >> 18) & 0x3Fu];
        out[o++] = k_tab[(v >> 12) & 0x3Fu];
        out[o++] = k_tab[(v >> 6) & 0x3Fu];
        out[o++] = k_tab[v & 0x3Fu];
        i += 3u;
    }
    size_t rem = len - i;
    if (rem == 1u) {
        uint32_t v = (uint32_t)src[i] << 16;
        out[o++] = k_tab[(v >> 18) & 0x3Fu];
        out[o++] = k_tab[(v >> 12) & 0x3Fu];
        out[o++] = '=';
        out[o++] = '=';
    } else if (rem == 2u) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1u] << 8);
        out[o++] = k_tab[(v >> 18) & 0x3Fu];
        out[o++] = k_tab[(v >> 12) & 0x3Fu];
        out[o++] = k_tab[(v >> 6) & 0x3Fu];
        out[o++] = '=';
    }
    out[o] = '\0';
    if (out_len) *out_len = o;
    return out;
}

static int ckpt_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static int ckpt_b64_decode(const char *b64, size_t b64_len, uint8_t **out_data, size_t *out_len) {
    if (out_data) *out_data = NULL;
    if (out_len) *out_len = 0u;
    if (!b64 || !out_data || !out_len || b64_len == 0u || (b64_len % 4u) != 0u) return -1;

    size_t pad = 0u;
    if (b64[b64_len - 1u] == '=') pad++;
    if (b64[b64_len - 2u] == '=') pad++;
    size_t dec_len = (b64_len / 4u) * 3u - pad;
    if (dec_len == 0u) return -1;

    uint8_t *buf = (uint8_t *)malloc(dec_len);
    if (!buf) return -2;

    size_t o = 0u;
    for (size_t i = 0u; i < b64_len; i += 4u) {
        int a = ckpt_b64_val((unsigned char)b64[i]);
        int b = ckpt_b64_val((unsigned char)b64[i + 1u]);
        bool c_pad = (b64[i + 2u] == '=');
        bool d_pad = (b64[i + 3u] == '=');
        if (a < 0 || b < 0) { free(buf); return -1; }
        if ((c_pad || d_pad) && (i + 4u != b64_len)) { free(buf); return -1; }
        if (c_pad && !d_pad) { free(buf); return -1; }

        int c = c_pad ? 0 : ckpt_b64_val((unsigned char)b64[i + 2u]);
        int d = d_pad ? 0 : ckpt_b64_val((unsigned char)b64[i + 3u]);
        if (c < 0 || d < 0) { free(buf); return -1; }

        /* Reject non-canonical trailing bits */
        if (c_pad && (b & 0x0Fu) != 0) { free(buf); return -1; }
        if (d_pad && !c_pad && (c & 0x03u) != 0) { free(buf); return -1; }

        uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) | ((uint32_t)c << 6) | (uint32_t)d;
        buf[o++] = (uint8_t)((v >> 16) & 0xFFu);
        if (!c_pad) buf[o++] = (uint8_t)((v >> 8) & 0xFFu);
        if (!d_pad) buf[o++] = (uint8_t)(v & 0xFFu);
    }

    *out_data = buf;
    *out_len = o;
    return 0;
}

static void ckpt_free_bundle(TriPiCkptExportBundle *b) {
    if (!b || !b->payload_data) return;
    if (b->payload_free_fn) {
        b->payload_free_fn(b->payload_data, b->payload_free_ctx);
    } else {
        free(b->payload_data);
    }
    b->payload_data = NULL;
    b->payload_len = 0u;
}

static bool ckpt_json_opt_str(const TriPiJson *obj, const char *key,
                              char *dst, size_t cap, bool *present) {
    if (present) *present = false;
    if (dst && cap > 0u) dst[0] = '\0';
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v) return true;
    if (v->type != TRIPI_JSON_STRING || !v->v.str.s ||
        tripi_json_str_has_nul(v) || v->v.str.len >= cap) {
        return false;
    }
    memcpy(dst, v->v.str.s, v->v.str.len);
    dst[v->v.str.len] = '\0';
    if (present) *present = true;
    return true;
}

static bool ckpt_json_opt_u64(const TriPiJson *obj, const char *key,
                              uint64_t *out, bool *present) {
    if (present) *present = false;
    const TriPiJson *v = tripi_json_get(obj, key);
    if (!v) return true;
    if (!tripi_json_as_u64_exact(v, out)) return false;
    if (present) *present = true;
    return true;
}

static bool ckpt_key_in_list(const char *k, const char *const *list, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        if (strcmp(k, list[i]) == 0) return true;
    }
    return false;
}

/* Re-serialize an arbitrary parsed JSON subtree so tripi_ckpt_transfer_from_json()
 * can validate the embedded manifest object with its full strict parser. */
static bool ckpt_jb_append_json(TriPiJsonBuf *jb, const TriPiJson *v) {
    if (!jb || !v) return false;
    switch (v->type) {
        case TRIPI_JSON_NULL:
            tripi_jb_puts(jb, "null");
            return jb->buf != NULL;
        case TRIPI_JSON_BOOL:
            tripi_jb_puts(jb, v->v.b ? "true" : "false");
            return jb->buf != NULL;
        case TRIPI_JSON_NUMBER:
            if ((v->num_flags & TRIPI_JSON_NUM_HAS_UINT64) != 0u) {
                tripi_jb_printf(jb, "%llu", (unsigned long long)v->num_exact.u64);
            } else if ((v->num_flags & TRIPI_JSON_NUM_HAS_INT64) != 0u) {
                tripi_jb_printf(jb, "%lld", (long long)v->num_exact.i64);
            } else {
                tripi_jb_printf(jb, "%.17g", v->v.num);
            }
            return jb->buf != NULL;
        case TRIPI_JSON_STRING:
            if (tripi_json_str_has_nul(v)) return false;
            tripi_jb_str(jb, v->v.str.s ? v->v.str.s : "", v->v.str.len);
            return jb->buf != NULL;
        case TRIPI_JSON_ARRAY:
            tripi_jb_putc(jb, '[');
            for (size_t i = 0u; i < v->v.arr.len; i++) {
                if (i > 0u) tripi_jb_putc(jb, ',');
                if (!ckpt_jb_append_json(jb, v->v.arr.items[i])) return false;
            }
            tripi_jb_putc(jb, ']');
            return jb->buf != NULL;
        case TRIPI_JSON_OBJECT:
            tripi_jb_putc(jb, '{');
            for (size_t i = 0u; i < v->v.obj.len; i++) {
                if (i > 0u) tripi_jb_putc(jb, ',');
                tripi_jb_cstr(jb, v->v.obj.keys[i]);
                tripi_jb_putc(jb, ':');
                if (!ckpt_jb_append_json(jb, v->v.obj.vals[i])) return false;
            }
            tripi_jb_putc(jb, '}');
            return jb->buf != NULL;
        default:
            return false;
    }
}

/* ============================================================================
 * Lifecycle & Registration API
 * ============================================================================ */

void tripi_server_ckpt_routes_config_default(TriPiCkptRoutesConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled              = false; /* Opt-in --enable-ckpt-transfer */
    cfg->require_export_hmac  = true;
    cfg->require_tenant_match = true;
    cfg->max_age_ms           = TRIPI_CKPT_ROUTES_DEFAULT_MAX_AGE_MS;
    cfg->max_future_skew_ms   = TRIPI_CKPT_ROUTES_DEFAULT_MAX_SKEW_MS;
    cfg->max_body_bytes       = 0u; /* 0 = default 64 MiB, scaling with MKKV blob cap env */
    cfg->replay_cache_cap     = TRIPI_CKPT_XFER_GUARD_DEFAULT_CAP;
    cfg->route_flags          = TRIPI_HTTP_ROUTE_CONTROL;
}

int tripi_server_ckpt_routes_init(
    TriPiCkptRoutesState *st,
    const TriPiCkptRoutesConfig *cfg,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!st || !cfg) {
        ckpt_set_err(err_buf, err_cap, "NULL checkpoint routes state or config");
        return -1;
    }
    memset(st, 0, sizeof(*st));

    if (pthread_mutex_init(&st->stats_mu, NULL) != 0) {
        ckpt_set_err(err_buf, err_cap, "failed to initialize checkpoint routes mutex");
        return -1;
    }
    st->stats_mu_inited = true;

    if (!cfg->enabled) {
        st->enabled = false;
        st->stats.enabled = false;
        st->initialized = true;
        return 0;
    }

    if (!ckpt_safe_id(cfg->local_peer_id, sizeof(st->local_peer_id), false)) {
        tripi_server_ckpt_routes_destroy(st);
        ckpt_set_err(err_buf, err_cap,
                     "checkpoint transfer enabled without valid local_peer_id");
        return -1;
    }
    if (cfg->allowed_source_peer && cfg->allowed_source_peer[0] != '\0') {
        if (!ckpt_safe_id(cfg->allowed_source_peer, sizeof(st->allowed_source_peer), false)) {
            tripi_server_ckpt_routes_destroy(st);
            ckpt_set_err(err_buf, err_cap, "invalid allowed_source_peer identifier");
            return -1;
        }
        snprintf(st->allowed_source_peer, sizeof(st->allowed_source_peer), "%s",
                 cfg->allowed_source_peer);
    }
    if (!cfg->peer_secret || cfg->peer_secret_len < TRIPI_CKPT_XFER_MIN_SECRET_BYTES) {
        tripi_server_ckpt_routes_destroy(st);
        ckpt_set_err(err_buf, err_cap,
                     "checkpoint transfer requires peer_secret >= %u bytes",
                     TRIPI_CKPT_XFER_MIN_SECRET_BYTES);
        return -1;
    }

    st->peer_secret = (uint8_t *)malloc(cfg->peer_secret_len);
    if (!st->peer_secret) {
        tripi_server_ckpt_routes_destroy(st);
        ckpt_set_err(err_buf, err_cap, "out of memory copying peer_secret");
        return -1;
    }
    memcpy(st->peer_secret, cfg->peer_secret, cfg->peer_secret_len);
    st->peer_secret_len = cfg->peer_secret_len;

    if (cfg->external_replay_guard) {
        st->replay_guard = cfg->external_replay_guard;
        st->owns_replay_guard = false;
    } else {
        st->replay_guard = tripi_ckpt_gen_guard_create(cfg->replay_cache_cap);
        if (!st->replay_guard) {
            tripi_server_ckpt_routes_destroy(st);
            ckpt_set_err(err_buf, err_cap, "failed to allocate replay generation guard");
            return -1;
        }
        st->owns_replay_guard = true;
    }

    snprintf(st->local_peer_id, sizeof(st->local_peer_id), "%s", cfg->local_peer_id);
    st->enabled              = true;
    st->stats.enabled        = true;
    st->require_export_hmac  = cfg->require_export_hmac;
    st->require_tenant_match = cfg->require_tenant_match;
    st->max_age_ms           = cfg->max_age_ms;
    st->max_future_skew_ms   = cfg->max_future_skew_ms;
    size_t max_body_cap = TRIPI_CKPT_ROUTES_MAX_BODY_CAP;
    size_t default_body = TRIPI_CKPT_ROUTES_DEFAULT_MAX_BODY;
    if (getenv("TRIPI_MKKV_MAX_BLOB_BYTES") != NULL || getenv("MONGRELKV_MAX_BLOB_BYTES") != NULL) {
        size_t env_blob_cap = 0u;
        if (tripi_mkkv_resolve_max_blob_bytes(&env_blob_cap, err_buf, err_cap) != 0) {
            tripi_server_ckpt_routes_destroy(st);
            return -1;
        }
        /* Include base64 + JSON envelope headroom for payload_b64 checkpoint imports. */
        size_t env_b64_cap = env_blob_cap;
        if (env_blob_cap <= (SIZE_MAX - 65536u) / 4u * 3u) {
            env_b64_cap = ((env_blob_cap + 2u) / 3u) * 4u + 65536u;
        } else {
            env_b64_cap = SIZE_MAX;
        }
        if (env_b64_cap > max_body_cap) max_body_cap = env_b64_cap;
        if (env_b64_cap > default_body) default_body = env_b64_cap;
    }
    st->max_body_bytes       = (cfg->max_body_bytes > 0u) ? cfg->max_body_bytes : default_body;
    if (st->max_body_bytes > max_body_cap) {
        st->max_body_bytes = max_body_cap;
    }
    st->route_flags       = (cfg->route_flags != 0u) ? cfg->route_flags
                                                     : (TRIPI_HTTP_ROUTE_ADMIN | TRIPI_HTTP_ROUTE_CONTROL);
    st->clock_unix_ms_fn  = cfg->clock_unix_ms_fn;
    st->user_ctx          = cfg->user_ctx;
    st->auth_check_fn     = cfg->auth_check_fn;
    st->export_state_fn   = cfg->export_state_fn;
    st->import_state_fn   = cfg->import_state_fn;
    st->build_expect_fn   = cfg->build_expect_fn;
    st->release_expect_fn = cfg->release_expect_fn;
    st->next_generation   = 1ULL;
    st->initialized       = true;
    return 0;
}

int tripi_server_ckpt_routes_register(
    TriPiHttpRouter *router,
    TriPiCkptRoutesState *st
) {
    if (!router || !st || !st->initialized) return -1;
    if (!st->enabled) return 0; /* Opt-in disabled: expose zero internal routes */

    if (tripi_http_router_add_conn_body(router, "POST", "/v1/internal/checkpoints/export", false,
                                        st->route_flags, 1024u * 1024u,
                                        tripi_server_ckpt_handle_export, st) != 0) {
        return -1;
    }
    if (tripi_http_router_add_conn_body(router, "POST", "/v1/internal/checkpoints/import", false,
                                        st->route_flags, st->max_body_bytes,
                                        tripi_server_ckpt_handle_import, st) != 0) {
        return -1;
    }
    return 0;
}

void tripi_server_ckpt_routes_get_stats(
    const TriPiCkptRoutesState *st,
    TriPiCkptRoutesStats *out
) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!st || !st->stats_mu_inited) return;
    pthread_mutex_lock((pthread_mutex_t *)&st->stats_mu);
    *out = st->stats;
    pthread_mutex_unlock((pthread_mutex_t *)&st->stats_mu);
}

void tripi_server_ckpt_routes_destroy(TriPiCkptRoutesState *st) {
    if (!st) return;
    if (st->peer_secret) {
        ckpt_secure_zero(st->peer_secret, st->peer_secret_len);
        free(st->peer_secret);
        st->peer_secret = NULL;
        st->peer_secret_len = 0u;
    }
    if (st->owns_replay_guard && st->replay_guard) {
        tripi_ckpt_gen_guard_destroy(st->replay_guard);
    }
    st->replay_guard = NULL;
    st->owns_replay_guard = false;
    if (st->stats_mu_inited) {
        pthread_mutex_destroy(&st->stats_mu);
        st->stats_mu_inited = false;
    }
    st->enabled = false;
    st->initialized = false;
}

/* ============================================================================
 * POST /v1/internal/checkpoints/export
 * ============================================================================ */

void tripi_server_ckpt_handle_export(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiCkptRoutesState *st = (TriPiCkptRoutesState *)ctx;
    if (!conn || !req || !st || !st->initialized || !st->enabled) {
        if (conn) {
            (void)tripi_http_conn_send_openai_error(
                conn, 503, "Service Unavailable",
                "checkpoint transfer routes are disabled (--enable-ckpt-transfer required)");
        }
        return;
    }

    char err[256];
    err[0] = '\0';

    /* 1. Optional host auth / tenant check */
    char auth_tenant[TRIPI_CKPT_XFER_TENANT_MAX];
    auth_tenant[0] = '\0';
    if (st->auth_check_fn) {
        int a_rc = st->auth_check_fn(st->user_ctx, conn, req, false,
                                     auth_tenant, sizeof(auth_tenant), err, sizeof(err));
        if (a_rc != 0) {
            int hs = (a_rc >= 400 && a_rc <= 599) ? a_rc : 403;
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            st->stats.auth_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, hs, ckpt_http_status_text(hs),
                err[0] ? err : "checkpoint export unauthorized");
            return;
        }
    }

    if (!st->export_state_fn) {
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 501, "Not Implemented", "checkpoint export backend callback is not configured");
        return;
    }

    /* 2. Strictly parse JSON export request body */
    if (!req->body || req->body_len == 0u) {
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request", "checkpoint export requires a JSON request body");
        return;
    }

    TriPiJson *root = tripi_json_parse_ex(req->body, req->body_len, TRIPI_JSON_PARSE_STRICT,
                                          err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request", err[0] ? err : "invalid export request JSON object");
        return;
    }

    static const char *const k_exp_keys[] = {
        "model", "tenant_id", "prefix_digest", "handle", "page_id",
        "state_format", "encoding", "requester_peer_id", "timestamp_ms", "request_hmac"
    };
    for (size_t i = 0u; i < root->v.obj.len; i++) {
        if (!ckpt_key_in_list(root->v.obj.keys[i], k_exp_keys,
                              sizeof(k_exp_keys) / sizeof(k_exp_keys[0]))) {
            snprintf(err, sizeof(err), "unknown export field '%s'", root->v.obj.keys[i]);
            tripi_json_free(root);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", err);
            return;
        }
    }

    TriPiCkptExportRequest ereq;
    memset(&ereq, 0, sizeof(ereq));
    char body_tenant[TRIPI_CKPT_XFER_TENANT_MAX];
    char fmt_str[32];
    char enc_str[32];
    char req_hmac[TRIPI_SHA256_HEX];
    bool has_tenant = false, has_fmt = false, has_enc = false, has_hmac = false, has_ts = false;

    if (!ckpt_json_opt_str(root, "model", ereq.model, sizeof(ereq.model), NULL) ||
        !ckpt_json_opt_str(root, "tenant_id", body_tenant, sizeof(body_tenant), &has_tenant) ||
        !ckpt_json_opt_str(root, "prefix_digest", ereq.prefix_digest, sizeof(ereq.prefix_digest), NULL) ||
        !ckpt_json_opt_str(root, "handle", ereq.handle, sizeof(ereq.handle), NULL) ||
        !ckpt_json_opt_str(root, "requester_peer_id", ereq.requester_peer_id, sizeof(ereq.requester_peer_id), NULL) ||
        !ckpt_json_opt_str(root, "state_format", fmt_str, sizeof(fmt_str), &has_fmt) ||
        !ckpt_json_opt_str(root, "encoding", enc_str, sizeof(enc_str), &has_enc) ||
        !ckpt_json_opt_str(root, "request_hmac", req_hmac, sizeof(req_hmac), &has_hmac) ||
        !ckpt_json_opt_u64(root, "page_id", &ereq.page_id, NULL) ||
        !ckpt_json_opt_u64(root, "timestamp_ms", &ereq.timestamp_ms, &has_ts)) {
        tripi_json_free(root);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request", "invalid field type or length in export request");
        return;
    }
    tripi_json_free(root);

    if (ereq.handle[0] != '\0' && !ckpt_safe_id(ereq.handle, TRIPI_CKPT_XFER_HANDLE_MAX, false)) {
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request", "invalid handle in export request");
        return;
    }

    if (has_fmt) {
        if (tripi_ckpt_state_format_parse(fmt_str, &ereq.preferred_format) != TRIPI_CKPT_XFER_OK) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            st->stats.format_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 400, "Bad Request", "unsupported state_format in export request");
            return;
        }
        ereq.has_preferred_format = true;
    }

    if (has_enc) {
        if (strcmp(enc_str, "binary") == 0) {
            ereq.want_binary_encoding = true;
        } else if (strcmp(enc_str, "json") != 0) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 400, "Bad Request", "encoding must be 'json' or 'binary'");
            return;
        }
    }

    /* Resolve tenant scope fail-closed */
    if (auth_tenant[0] != '\0') {
        if (has_tenant && body_tenant[0] != '\0' && strcmp(auth_tenant, body_tenant) != 0) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            st->stats.auth_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 403, "Forbidden", "export tenant_id conflicts with authenticated tenant");
            return;
        }
        snprintf(ereq.tenant_id, sizeof(ereq.tenant_id), "%s", auth_tenant);
    } else if (has_tenant && body_tenant[0] != '\0') {
        if (!ckpt_safe_id(body_tenant, sizeof(ereq.tenant_id), false)) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid tenant_id");
            return;
        }
        snprintf(ereq.tenant_id, sizeof(ereq.tenant_id), "%s", body_tenant);
    } else if (req->has_tenant_hdr && req->tenant_hdr[0] != '\0' && !req->tenant_hdr_truncated) {
        if (!ckpt_safe_id(req->tenant_hdr, sizeof(ereq.tenant_id), false)) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid tenant header");
            return;
        }
        snprintf(ereq.tenant_id, sizeof(ereq.tenant_id), "%s", req->tenant_hdr);
    }

    /* 3. Verify constant-time export request HMAC + timestamp freshness when required or supplied */
    if (st->require_export_hmac || has_hmac) {
        if (!has_hmac || strlen(req_hmac) != 64u) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            st->stats.auth_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 401, "Unauthorized", "missing or malformed export request_hmac");
            return;
        }
        if (!has_ts || ereq.timestamp_ms == 0ULL) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            st->stats.replay_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 409, "Conflict", "missing or zero export request timestamp_ms");
            return;
        }
        {
            uint64_t now_ms = ckpt_now_unix_ms(st);
            if (st->max_age_ms > 0ULL && now_ms > ereq.timestamp_ms &&
                (now_ms - ereq.timestamp_ms) > st->max_age_ms) {
                pthread_mutex_lock(&st->stats_mu);
                st->stats.exports_err++;
                st->stats.replay_rejects++;
                pthread_mutex_unlock(&st->stats_mu);
                (void)tripi_http_conn_send_openai_error(
                    conn, 409, "Conflict", "stale export request timestamp");
                return;
            }
            if (st->max_future_skew_ms > 0ULL && ereq.timestamp_ms > now_ms &&
                (ereq.timestamp_ms - now_ms) > st->max_future_skew_ms) {
                pthread_mutex_lock(&st->stats_mu);
                st->stats.exports_err++;
                st->stats.replay_rejects++;
                pthread_mutex_unlock(&st->stats_mu);
                (void)tripi_http_conn_send_openai_error(
                    conn, 409, "Conflict", "export request timestamp skewed in future");
                return;
            }
        }
        char expected_hmac[TRIPI_SHA256_HEX];
        int hrc = tripi_ckpt_transfer_sign_export_req(
            st->peer_secret, st->peer_secret_len,
            ereq.requester_peer_id, ereq.model, ereq.tenant_id,
            ereq.prefix_digest, ereq.handle, ereq.timestamp_ms,
            expected_hmac);
        bool ok = (hrc == TRIPI_CKPT_XFER_OK) && tripi_ckpt_ct_eq(req_hmac, expected_hmac, 64u);
        ckpt_secure_zero(expected_hmac, sizeof(expected_hmac));
        if (!ok) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            st->stats.auth_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 401, "Unauthorized", "export request HMAC-SHA256 verification failed");
            return;
        }
    }

    /* 4. Invoke backend export callback */
    TriPiCkptExportBundle bundle;
    memset(&bundle, 0, sizeof(bundle));
    tripi_ckpt_transfer_manifest_init(&bundle.manifest);
    int cb_http = 500;
    int cb_rc = st->export_state_fn(st->user_ctx, &ereq, &bundle, &cb_http, err, sizeof(err));
    if (cb_rc != 0 || !bundle.payload_data || bundle.payload_len == 0u) {
        ckpt_free_bundle(&bundle);
        int hs = (cb_http >= 400 && cb_http <= 599) ? cb_http : 404;
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, hs, ckpt_http_status_text(hs),
            err[0] ? err : "requested checkpoint state not available for export");
        return;
    }

    /* 5. Auto-seal live format if backend did not seal payload_sha256 yet, stamp provenance & sign */
    TriPiCkptTransferManifest *m = &bundle.manifest;
    if (m->payload_sha256[0] == '\0') {
        TriPiCkptStateFormat fmt = m->state_format;
        if (fmt == TRIPI_CKPT_FMT_RAW_KV_V1) {
            fmt = tripi_ckpt_transfer_detect_payload_format(bundle.payload_data, bundle.payload_len);
        }
        int seal_rc = TRIPI_CKPT_XFER_OK;
        if (fmt == TRIPI_CKPT_FMT_V4_SNAPSHOT) {
            seal_rc = tripi_ckpt_transfer_seal_v4_snapshot(m, bundle.payload_data, bundle.payload_len,
                                                           NULL, err, sizeof(err));
        } else if (fmt == TRIPI_CKPT_FMT_MKKV_V2) {
            seal_rc = tripi_ckpt_transfer_seal_mkkv_v2(m, bundle.payload_data, bundle.payload_len,
                                                       NULL, err, sizeof(err));
        } else if (fmt == TRIPI_CKPT_FMT_HYBRID_CHSP_V1 || fmt == TRIPI_CKPT_FMT_HYBRID_MHSP_V1) {
            seal_rc = tripi_ckpt_transfer_seal_hybrid_page(m, bundle.payload_data, bundle.payload_len,
                                                           NULL, err, sizeof(err));
        } else {
            m->kv_payload_bytes = (uint64_t)bundle.payload_len;
            m->aux_state_bytes = 0u;
            m->recurrent_state_bytes = 0u;
            tripi_sha256_bytes_hex(bundle.payload_data, bundle.payload_len, m->payload_sha256);
            m->state_complete = true;
        }
        if (seal_rc != TRIPI_CKPT_XFER_OK) {
            ckpt_free_bundle(&bundle);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            st->stats.format_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            int hs = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)seal_rc);
            (void)tripi_http_conn_send_openai_error(
                conn, hs, ckpt_http_status_text(hs), err[0] ? err : "failed to seal exported checkpoint");
            return;
        }
    }

    if (m->source_peer_id[0] == '\0') {
        snprintf(m->source_peer_id, sizeof(m->source_peer_id), "%s", st->local_peer_id);
    }
    if (m->tenant_id[0] == '\0' && ereq.tenant_id[0] != '\0') {
        snprintf(m->tenant_id, sizeof(m->tenant_id), "%s", ereq.tenant_id);
    }
    if (m->handle[0] == '\0' && ereq.handle[0] != '\0') {
        snprintf(m->handle, sizeof(m->handle), "%s", ereq.handle);
    }
    if (!ckpt_safe_id(m->handle, sizeof(m->handle), true)) {
        ckpt_free_bundle(&bundle);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request", "invalid checkpoint handle in export manifest");
        return;
    }
    if (m->page_id == 0ULL) {
        m->page_id = (ereq.page_id > 0ULL)
            ? ereq.page_id
            : tripi_ckpt_transfer_derive_page_id(m->tenant_id, m->handle,
                                                 m->prefix_tokens_sha256,
                                                 m->payload_sha256);
    }
    uint64_t now_ms = ckpt_now_unix_ms(st);
    if (m->created_unix_ms == 0ULL) {
        m->created_unix_ms = now_ms;
    }
    if (m->generation == 0ULL) {
        uint64_t floor_gen = (now_ms > 0ULL && now_ms <= (UINT64_MAX >> 10))
                           ? (now_ms << 10) : 1ULL;
        pthread_mutex_lock(&st->stats_mu);
        if (st->next_generation < floor_gen) {
            st->next_generation = floor_gen;
        }
        m->generation = st->next_generation++;
        pthread_mutex_unlock(&st->stats_mu);
    }

    int sign_rc = tripi_ckpt_transfer_sign(m, st->peer_secret, st->peer_secret_len, err, sizeof(err));
    if (sign_rc != TRIPI_CKPT_XFER_OK) {
        ckpt_free_bundle(&bundle);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        int hs = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)sign_rc);
        (void)tripi_http_conn_send_openai_error(
            conn, hs, ckpt_http_status_text(hs), err[0] ? err : "manifest signing failed");
        return;
    }

    /* Validate payload consistency before transmitting */
    int v_rc = tripi_ckpt_transfer_validate_payload(m->state_format, m,
                                                    bundle.payload_data, bundle.payload_len,
                                                    err, sizeof(err));
    if (v_rc != TRIPI_CKPT_XFER_OK) {
        ckpt_free_bundle(&bundle);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        st->stats.format_rejects++;
        pthread_mutex_unlock(&st->stats_mu);
        int hs = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)v_rc);
        (void)tripi_http_conn_send_openai_error(
            conn, hs, ckpt_http_status_text(hs), err[0] ? err : "exported payload failed validation");
        return;
    }

    char manifest_json[TRIPI_CKPT_XFER_MAX_JSON_BYTES];
    size_t manifest_len = 0u;
    int jrc = tripi_ckpt_transfer_to_json(m, manifest_json, sizeof(manifest_json), &manifest_len,
                                          err, sizeof(err));
    if (jrc != TRIPI_CKPT_XFER_OK) {
        ckpt_free_bundle(&bundle);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.exports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 500, "Internal Server Error", err[0] ? err : "manifest JSON serialization failed");
        return;
    }

    char extra_hdrs[512];
    if (m->handle[0] != '\0') {
        snprintf(extra_hdrs, sizeof(extra_hdrs),
                 "X-TriPi-Ckpt-Magic: %s\r\n"
                 "X-TriPi-Ckpt-Format: %s\r\n"
                 "X-TriPi-Ckpt-HMAC: %s\r\n"
                 "X-TriPi-Ckpt-Generation: %llu\r\n"
                 "X-TriPi-Ckpt-Handle: %s\r\n",
                 TRIPI_CKPT_XFER_MAGIC,
                 tripi_ckpt_state_format_name(m->state_format),
                 m->hmac_sha256,
                 (unsigned long long)m->generation,
                 m->handle);
    } else {
        snprintf(extra_hdrs, sizeof(extra_hdrs),
                 "X-TriPi-Ckpt-Magic: %s\r\n"
                 "X-TriPi-Ckpt-Format: %s\r\n"
                 "X-TriPi-Ckpt-HMAC: %s\r\n"
                 "X-TriPi-Ckpt-Generation: %llu\r\n",
                 TRIPI_CKPT_XFER_MAGIC,
                 tripi_ckpt_state_format_name(m->state_format),
                 m->hmac_sha256,
                 (unsigned long long)m->generation);
    }

    int send_rc = TRIPI_HTTP_SEND_OK;
    if (ereq.want_binary_encoding) {
        size_t frame_len = TRIPI_CKPT_BIN_FRAME_HEADER_BYTES + manifest_len + bundle.payload_len;
        uint8_t *frame = (uint8_t *)malloc(frame_len);
        if (!frame) {
            ckpt_free_bundle(&bundle);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "OOM building frame");
            return;
        }
        memcpy(frame, TRIPI_CKPT_XFER_MAGIC, TRIPI_CKPT_XFER_MAGIC_LEN);
        wr_u32_le(frame + 8u, (uint32_t)manifest_len);
        wr_u64_le(frame + 12u, (uint64_t)bundle.payload_len);
        memcpy(frame + TRIPI_CKPT_BIN_FRAME_HEADER_BYTES, manifest_json, manifest_len);
        memcpy(frame + TRIPI_CKPT_BIN_FRAME_HEADER_BYTES + manifest_len,
               bundle.payload_data, bundle.payload_len);
        send_rc = tripi_http_conn_send_text_ex(conn, 200, "OK", "application/octet-stream",
                                               extra_hdrs, (const char *)frame, frame_len);
        free(frame);
    } else {
        size_t b64_len = 0u;
        char *b64 = ckpt_b64_encode(bundle.payload_data, bundle.payload_len, &b64_len);
        if (!b64) {
            ckpt_free_bundle(&bundle);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "OOM base64 encoding");
            return;
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, manifest_len + b64_len + 256u);
        if (jb.buf) {
            tripi_jb_puts(&jb, "{\"manifest\":");
            tripi_jb_raw(&jb, manifest_json, manifest_len);
            tripi_jb_puts(&jb, ",\"payload_b64\":\"");
            tripi_jb_raw(&jb, b64, b64_len);
            tripi_jb_printf(&jb, "\",\"payload_bytes\":%zu,\"state_format\":", bundle.payload_len);
            tripi_jb_cstr(&jb, tripi_ckpt_state_format_name(m->state_format));
            if (m->handle[0] != '\0') {
                tripi_jb_puts(&jb, ",\"handle\":");
                tripi_jb_cstr(&jb, m->handle);
            }
            tripi_jb_putc(&jb, '}');
        }
        free(b64);
        if (!jb.buf) {
            ckpt_free_bundle(&bundle);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.exports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "OOM response JSON");
            return;
        }
        send_rc = tripi_http_conn_send_json_ex(conn, 200, "OK", extra_hdrs, jb.buf, jb.len);
        tripi_jb_free(&jb);
    }

    size_t exported_bytes = bundle.payload_len;
    uint64_t exported_gen = m->generation;
    ckpt_free_bundle(&bundle);

    pthread_mutex_lock(&st->stats_mu);
    if (send_rc == TRIPI_HTTP_SEND_OK) {
        st->stats.exports_ok++;
        st->stats.bytes_exported += exported_bytes;
        st->stats.last_generation = exported_gen;
    } else {
        st->stats.exports_err++;
    }
    pthread_mutex_unlock(&st->stats_mu);
}

/* ============================================================================
 * POST /v1/internal/checkpoints/import
 * ============================================================================ */

void tripi_server_ckpt_handle_import(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiCkptRoutesState *st = (TriPiCkptRoutesState *)ctx;
    if (!conn || !req || !st || !st->initialized || !st->enabled) {
        if (conn) {
            (void)tripi_http_conn_send_openai_error(
                conn, 503, "Service Unavailable",
                "checkpoint transfer routes are disabled (--enable-ckpt-transfer required)");
        }
        return;
    }

    char err[256];
    err[0] = '\0';

    /* 1. Optional host auth / tenant check */
    char auth_tenant[TRIPI_CKPT_XFER_TENANT_MAX];
    auth_tenant[0] = '\0';
    if (st->auth_check_fn) {
        int a_rc = st->auth_check_fn(st->user_ctx, conn, req, true,
                                     auth_tenant, sizeof(auth_tenant), err, sizeof(err));
        if (a_rc != 0) {
            int hs = (a_rc >= 400 && a_rc <= 599) ? a_rc : 403;
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            st->stats.auth_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, hs, ckpt_http_status_text(hs),
                err[0] ? err : "checkpoint import unauthorized");
            return;
        }
    }

    if (!st->import_state_fn) {
        pthread_mutex_lock(&st->stats_mu);
        st->stats.imports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 501, "Not Implemented", "checkpoint import backend callback is not configured");
        return;
    }

    if (!req->body || req->body_len == 0u) {
        pthread_mutex_lock(&st->stats_mu);
        st->stats.imports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request", "empty checkpoint import body");
        return;
    }

    /* 2. Decode either binary TCXT0001 wire frame OR JSON envelope */
    TriPiCkptTransferManifest manifest;
    memset(&manifest, 0, sizeof(manifest));
    const uint8_t *payload_ptr = NULL;
    uint8_t *owned_payload = NULL;
    size_t payload_len = 0u;
    char handle_buf[TRIPI_CKPT_XFER_HANDLE_MAX];
    handle_buf[0] = '\0';

    bool is_binary = (req->body_len >= TRIPI_CKPT_XFER_MAGIC_LEN &&
                      memcmp(req->body, TRIPI_CKPT_XFER_MAGIC, TRIPI_CKPT_XFER_MAGIC_LEN) == 0);
    if (is_binary) {
        if (req->body_len < TRIPI_CKPT_BIN_FRAME_HEADER_BYTES) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 400, "Bad Request", "truncated binary TCXT0001 frame header");
            return;
        }
        const uint8_t *raw = (const uint8_t *)req->body;
        uint32_t mlen = rd_u32_le(raw + 8u);
        uint64_t plen = rd_u64_le(raw + 12u);
        if (mlen == 0u || mlen > TRIPI_CKPT_XFER_MAX_JSON_BYTES || plen == 0u ||
            plen > (uint64_t)req->body_len ||
            (uint64_t)TRIPI_CKPT_BIN_FRAME_HEADER_BYTES + (uint64_t)mlen + plen != (uint64_t)req->body_len) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 400, "Bad Request", "invalid binary TCXT0001 frame lengths");
            return;
        }
        int prc = tripi_ckpt_transfer_from_json(
            (const char *)(raw + TRIPI_CKPT_BIN_FRAME_HEADER_BYTES), mlen,
            &manifest, err, sizeof(err));
        if (prc != TRIPI_CKPT_XFER_OK) {
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            if (prc == TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH) st->stats.format_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            int hs = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)prc);
            (void)tripi_http_conn_send_openai_error(
                conn, hs, ckpt_http_status_text(hs), err[0] ? err : "invalid manifest in binary frame");
            return;
        }
        payload_ptr = raw + TRIPI_CKPT_BIN_FRAME_HEADER_BYTES + mlen;
        payload_len = (size_t)plen;
    } else {
        TriPiJson *root = tripi_json_parse_ex(req->body, req->body_len, TRIPI_JSON_PARSE_STRICT,
                                              err, sizeof(err));
        if (!root || root->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(root);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 400, "Bad Request", err[0] ? err : "invalid import JSON object");
            return;
        }

        static const char *const k_imp_keys[] = {
            "manifest", "payload_b64", "payload_bytes", "state_format", "handle"
        };
        for (size_t i = 0u; i < root->v.obj.len; i++) {
            if (!ckpt_key_in_list(root->v.obj.keys[i], k_imp_keys,
                                  sizeof(k_imp_keys) / sizeof(k_imp_keys[0]))) {
                snprintf(err, sizeof(err), "unknown import field '%s'", root->v.obj.keys[i]);
                tripi_json_free(root);
                pthread_mutex_lock(&st->stats_mu);
                st->stats.imports_err++;
                pthread_mutex_unlock(&st->stats_mu);
                (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", err);
                return;
            }
        }

        const TriPiJson *jm = tripi_json_get(root, "manifest");
        const TriPiJson *jb64 = tripi_json_get(root, "payload_b64");
        if (!jm || jm->type != TRIPI_JSON_OBJECT ||
            !jb64 || jb64->type != TRIPI_JSON_STRING || !jb64->v.str.s ||
            tripi_json_str_has_nul(jb64)) {
            tripi_json_free(root);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, 400, "Bad Request", "import JSON requires object 'manifest' and string 'payload_b64'");
            return;
        }
        if (!ckpt_json_opt_str(root, "handle", handle_buf, sizeof(handle_buf), NULL) ||
            (handle_buf[0] != '\0' && !ckpt_safe_id(handle_buf, TRIPI_CKPT_XFER_HANDLE_MAX, false))) {
            tripi_json_free(root);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid handle field");
            return;
        }

        TriPiJsonBuf mjb;
        tripi_jb_init(&mjb, 2048u);
        bool ser_ok = mjb.buf != NULL && ckpt_jb_append_json(&mjb, jm);
        int b64_rc = ser_ok ? ckpt_b64_decode(jb64->v.str.s, jb64->v.str.len, &owned_payload, &payload_len) : -1;
        tripi_json_free(root);

        if (!ser_ok) {
            tripi_jb_free(&mjb);
            free(owned_payload);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "failed to serialize manifest");
            return;
        }
        if (b64_rc != 0) {
            tripi_jb_free(&mjb);
            free(owned_payload);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, (b64_rc == -2) ? 500 : 400,
                (b64_rc == -2) ? "Internal Server Error" : "Bad Request",
                (b64_rc == -2) ? "out of memory decoding payload_b64" : "invalid base64 in payload_b64");
            return;
        }

        int prc = tripi_ckpt_transfer_from_json(mjb.buf, mjb.len, &manifest, err, sizeof(err));
        tripi_jb_free(&mjb);
        if (prc != TRIPI_CKPT_XFER_OK) {
            free(owned_payload);
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            if (prc == TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH) st->stats.format_rejects++;
            pthread_mutex_unlock(&st->stats_mu);
            int hs = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)prc);
            (void)tripi_http_conn_send_openai_error(
                conn, hs, ckpt_http_status_text(hs), err[0] ? err : "manifest validation failed");
            return;
        }
        payload_ptr = owned_payload;
    }

    /* 3. Build expectations (freshness, peer allowlist, tenant isolation, optional model/KV expect) */
    TriPiCkptTransferExpect expect;
    memset(&expect, 0, sizeof(expect));
    if (st->allowed_source_peer[0] != '\0') {
        expect.expected_source_peer_id = st->allowed_source_peer;
    }
    if (st->require_tenant_match && auth_tenant[0] != '\0') {
        expect.require_tenant_match = true;
        expect.expected_tenant_id = auth_tenant;
    } else if (st->require_tenant_match && req->has_tenant_hdr &&
               req->tenant_hdr[0] != '\0' && !req->tenant_hdr_truncated) {
        expect.require_tenant_match = true;
        expect.expected_tenant_id = req->tenant_hdr;
    }
    if (st->max_age_ms > 0ULL || st->max_future_skew_ms > 0ULL) {
        expect.now_unix_ms = ckpt_now_unix_ms(st);
        expect.max_age_ms = st->max_age_ms;
        expect.max_future_skew_ms = st->max_future_skew_ms;
    }

    void *expect_ctx = NULL;
    if (st->build_expect_fn) {
        int exp_http = 422;
        int erc = st->build_expect_fn(st->user_ctx, &manifest, &expect, &expect_ctx,
                                      &exp_http, err, sizeof(err));
        if (erc != 0) {
            free(owned_payload);
            int hs = (exp_http >= 400 && exp_http <= 599) ? exp_http : 422;
            pthread_mutex_lock(&st->stats_mu);
            st->stats.imports_err++;
            pthread_mutex_unlock(&st->stats_mu);
            (void)tripi_http_conn_send_openai_error(
                conn, hs, ckpt_http_status_text(hs), err[0] ? err : "destination model incompatible");
            return;
        }
    }

    /* 4. Full constant-time HMAC + SHA-256 + live wire format + semantic verification */
    int vrc = tripi_ckpt_transfer_verify(&manifest, st->peer_secret, st->peer_secret_len,
                                         &expect, payload_ptr, payload_len, err, sizeof(err));
    if (st->release_expect_fn && expect_ctx) {
        st->release_expect_fn(st->user_ctx, expect_ctx);
        expect_ctx = NULL;
    }
    if (vrc != TRIPI_CKPT_XFER_OK) {
        free(owned_payload);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.imports_err++;
        if (vrc == TRIPI_CKPT_XFER_ERR_AUTH_FAILED ||
            vrc == TRIPI_CKPT_XFER_ERR_PEER_UNTRUSTED ||
            vrc == TRIPI_CKPT_XFER_ERR_TENANT_MISMATCH) {
            st->stats.auth_rejects++;
        } else if (vrc == TRIPI_CKPT_XFER_ERR_STALE_GENERATION) {
            st->stats.replay_rejects++;
        } else if (vrc == TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH ||
                   vrc == TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID) {
            st->stats.format_rejects++;
        }
        pthread_mutex_unlock(&st->stats_mu);
        int hs = tripi_server_ckpt_status_to_http((TriPiCkptTransferStatus)vrc);
        (void)tripi_http_conn_send_openai_error(
            conn, hs, ckpt_http_status_text(hs), err[0] ? err : tripi_ckpt_transfer_status_str((TriPiCkptTransferStatus)vrc));
        return;
    }

    /* 4b. Validate & resolve effective handle before reserving generation or invoking backend */
    if (handle_buf[0] != '\0' && manifest.handle[0] != '\0' &&
        strcmp(handle_buf, manifest.handle) != 0) {
        free(owned_payload);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.imports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request", "import envelope handle conflicts with manifest handle");
        return;
    }
    const char *hdl_opt = (handle_buf[0] != '\0')
                        ? handle_buf
                        : ((manifest.handle[0] != '\0') ? manifest.handle : NULL);
    char eff_handle[TRIPI_CKPT_XFER_HANDLE_MAX];
    if (tripi_ckpt_transfer_effective_handle(&manifest, hdl_opt,
                                             eff_handle, sizeof(eff_handle)) != TRIPI_CKPT_XFER_OK) {
        free(owned_payload);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.imports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 400, "Bad Request", "invalid checkpoint handle");
        return;
    }

    /* 5. Two-phase per-(source_peer_id, tenant_id, page_id) generation replay guard:
     *    reserve now to prevent concurrent replays, commit ONLY after import_state_fn == 0. */
    int grc = tripi_ckpt_gen_guard_reserve_peer(
        st->replay_guard, manifest.source_peer_id, manifest.tenant_id,
        manifest.page_id, manifest.generation);
    if (grc != TRIPI_CKPT_XFER_OK) {
        free(owned_payload);
        pthread_mutex_lock(&st->stats_mu);
        st->stats.imports_err++;
        st->stats.replay_rejects++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, 409, "Conflict", "stale or replayed checkpoint generation rejected");
        return;
    }

    /* 6. Commit verified live checkpoint bytes via host backend callback */
    int imp_http = 500;
    int irc = st->import_state_fn(st->user_ctx, &manifest, payload_ptr, payload_len,
                                  hdl_opt, &imp_http, err, sizeof(err));
    free(owned_payload);
    if (irc != 0) {
        tripi_ckpt_gen_guard_abort_peer(
            st->replay_guard, manifest.source_peer_id, manifest.tenant_id,
            manifest.page_id, manifest.generation);
        int hs = (imp_http >= 400 && imp_http <= 599) ? imp_http : 500;
        pthread_mutex_lock(&st->stats_mu);
        st->stats.imports_err++;
        pthread_mutex_unlock(&st->stats_mu);
        (void)tripi_http_conn_send_openai_error(
            conn, hs, ckpt_http_status_text(hs), err[0] ? err : "backend failed to import checkpoint");
        return;
    }

    /* 6b. Backend import succeeded -> commit generation watermark permanently */
    (void)tripi_ckpt_gen_guard_commit_peer(
        st->replay_guard, manifest.source_peer_id, manifest.tenant_id,
        manifest.page_id, manifest.generation);

    /* 7. Respond 200 OK with verified transfer receipt including effective handle */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) {
        (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "OOM response JSON");
        return;
    }
    tripi_jb_puts(&jb, "{\"status\":\"imported\",\"state_format\":");
    tripi_jb_cstr(&jb, tripi_ckpt_state_format_name(manifest.state_format));
    tripi_jb_printf(&jb, ",\"page_id\":%llu,\"generation\":%llu,\"n_tokens\":%u,\"payload_bytes\":%zu",
                    (unsigned long long)manifest.page_id,
                    (unsigned long long)manifest.generation,
                    manifest.n_tokens,
                    payload_len);
    tripi_jb_puts(&jb, ",\"page_handle\":");
    tripi_jb_cstr(&jb, eff_handle);
    tripi_jb_puts(&jb, ",\"handle\":");
    tripi_jb_cstr(&jb, eff_handle);
    tripi_jb_puts(&jb, ",\"payload_sha256\":");
    tripi_jb_cstr(&jb, manifest.payload_sha256);
    tripi_jb_puts(&jb, ",\"source_peer_id\":");
    tripi_jb_cstr(&jb, manifest.source_peer_id);
    tripi_jb_putc(&jb, '}');

    char extra_hdrs[384];
    snprintf(extra_hdrs, sizeof(extra_hdrs),
             "X-TriPi-Ckpt-Status: imported\r\n"
             "X-TriPi-Ckpt-Format: %s\r\n"
             "X-TriPi-Ckpt-Generation: %llu\r\n"
             "X-TriPi-Ckpt-Handle: %s\r\n",
             tripi_ckpt_state_format_name(manifest.state_format),
             (unsigned long long)manifest.generation,
             eff_handle);

    int send_rc = tripi_http_conn_send_json_ex(conn, 200, "OK", extra_hdrs, jb.buf, jb.len);
    tripi_jb_free(&jb);

    pthread_mutex_lock(&st->stats_mu);
    if (send_rc == TRIPI_HTTP_SEND_OK) {
        st->stats.imports_ok++;
        st->stats.bytes_imported += payload_len;
        st->stats.last_generation = manifest.generation;
    } else {
        st->stats.imports_err++;
    }
    pthread_mutex_unlock(&st->stats_mu);
}
