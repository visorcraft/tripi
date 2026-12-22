/*
 * tripi_fim_ctx.c - llama-server Conveniences (/props, Scoped/Redacted /slots,
 *                   /tokenize, /detokenize, echo), Built-In Per-Model FIM
 *                   (Independent of Jinja), and Context Overflow Policies (P4).
 *
 * Pure GNU C11 shared CLI/server module. Zero abort()/exit() calls.
 */
#define _GNU_SOURCE
#include "tripi_fim_ctx.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Internal Helpers (Zero abort()/exit())
 * ============================================================================ */

static void fim_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static char *dup_str_n(const char *s, size_t len) {
    char *p = (char *)malloc(len + 1u);
    if (!p) return NULL;
    if (len > 0u && s) memcpy(p, s, len);
    p[len] = '\0';
    return p;
}

static char *dup_cstr(const char *s) {
    if (!s) return NULL;
    return dup_str_n(s, strlen(s));
}

static void str_to_lower_copy(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0u;
    for (; src[i] && i + 1u < cap; i++) {
        dst[i] = (char)tolower((unsigned char)src[i]);
    }
    dst[i] = '\0';
}

static bool ascii_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    size_t hlen = strlen(hay);
    if (nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; i++) {
        size_t k = 0u;
        for (; k < nlen; k++) {
            if (tolower((unsigned char)hay[i + k]) != tolower((unsigned char)needle[k])) break;
        }
        if (k == nlen) return true;
    }
    return false;
}

/* Strict RFC 3629 UTF-8 validity check (rejects surrogates, overlong encodings, >U+10FFFF). */
static bool is_valid_utf8_bytes(const uint8_t *b, size_t n) {
    size_t i = 0u;
    while (i < n) {
        uint8_t c0 = b[i];
        if (c0 < 0x80u) {
            i += 1u;
        } else if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 2u > n || (b[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (c0 >= 0xE0u && c0 <= 0xEFu) {
            if (i + 3u > n) return false;
            uint8_t c1 = b[i + 1u], c2 = b[i + 2u];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            if (c0 == 0xE0u && c1 < 0xA0u) return false;
            if (c0 == 0xEDu && c1 >= 0xA0u) return false; /* surrogate */
            i += 3u;
        } else if (c0 >= 0xF0u && c0 <= 0xF4u) {
            if (i + 4u > n) return false;
            uint8_t c1 = b[i + 1u], c2 = b[i + 2u], c3 = b[i + 3u];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) {
                return false;
            }
            if (c0 == 0xF0u && c1 < 0x90u) return false;
            if (c0 == 0xF4u && c1 >= 0x90u) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static bool has_embedded_nul(const char *s, size_t len) {
    return (s && len > 0u && memchr(s, '\0', len) != NULL);
}

static bool json_tree_strict_ok(const TriPiJson *node, char *err_buf, size_t err_cap) {
    if (!node) return false;
    switch (node->type) {
        case TRIPI_JSON_NULL:
        case TRIPI_JSON_BOOL:
            return true;
        case TRIPI_JSON_NUMBER:
            if ((node->num_flags & (TRIPI_JSON_NUM_LEAD_ZERO | TRIPI_JSON_NUM_F64_OVERFLOW)) != 0u ||
                node->v.num != node->v.num) {
                fim_set_err(err_buf, err_cap, "invalid JSON number");
                return false;
            }
            return true;
        case TRIPI_JSON_STRING:
            if (tripi_json_str_has_nul(node)) {
                fim_set_err(err_buf, err_cap, "embedded NUL byte in JSON string");
                return false;
            }
            if (!is_valid_utf8_bytes((const uint8_t *)node->v.str.s, node->v.str.len)) {
                fim_set_err(err_buf, err_cap, "invalid UTF-8 in JSON string");
                return false;
            }
            return true;
        case TRIPI_JSON_ARRAY:
            for (size_t i = 0u; i < node->v.arr.len; i++) {
                if (!json_tree_strict_ok(node->v.arr.items[i], err_buf, err_cap)) return false;
            }
            return true;
        case TRIPI_JSON_OBJECT:
            for (size_t i = 0u; i < node->v.obj.len; i++) {
                for (size_t k = i + 1u; k < node->v.obj.len; k++) {
                    if (strcmp(node->v.obj.keys[i], node->v.obj.keys[k]) == 0) {
                        fim_set_err(err_buf, err_cap, "duplicate JSON key '%s'", node->v.obj.keys[i]);
                        return false;
                    }
                }
                if (!json_tree_strict_ok(node->v.obj.vals[i], err_buf, err_cap)) return false;
            }
            return true;
        default:
            return false;
    }
}

static TriPiJson *parse_json_strict_local(const char *src, size_t len, char *err_buf, size_t err_cap) {
    if (!src || len == 0u) {
        fim_set_err(err_buf, err_cap, "empty JSON body");
        return NULL;
    }
    if (!is_valid_utf8_bytes((const uint8_t *)src, len)) {
        fim_set_err(err_buf, err_cap, "invalid UTF-8 in JSON body");
        return NULL;
    }
    TriPiJson *j = tripi_json_parse(src, len);
    if (!j) {
        fim_set_err(err_buf, err_cap, "malformed JSON body");
        return NULL;
    }
    if (!json_tree_strict_ok(j, err_buf, err_cap)) {
        tripi_json_free(j);
        return NULL;
    }
    return j;
}

static bool json_obj_has_only_keys(const TriPiJson *obj,
                                   const char *const *allowed,
                                   size_t n_allowed,
                                   char *err_buf,
                                   size_t err_cap) {
    if (!obj || obj->type != TRIPI_JSON_OBJECT) return false;
    for (size_t i = 0u; i < obj->v.obj.len; i++) {
        const char *k = obj->v.obj.keys[i];
        bool ok = false;
        for (size_t j = 0u; j < n_allowed; j++) {
            if (strcmp(k, allowed[j]) == 0) {
                ok = true;
                break;
            }
        }
        if (!ok) {
            fim_set_err(err_buf, err_cap, "unknown field '%s'", k);
            return false;
        }
    }
    return true;
}

/* ============================================================================
 * 1. GET /props & Scoped/Redacted GET /slots
 * ============================================================================ */

void tripi_fim_ctx_props_init(TriPiPropsSnapshot *snap) {
    if (!snap) return;
    memset(snap, 0, sizeof(*snap));
    snap->bos_token_id           = -1;
    snap->eos_token_id           = -1;
    snap->total_slots            = 1;
    snap->default_n_predict      = 512;
    snap->default_temperature    = 0.7f;
    snap->default_top_k          = 40;
    snap->default_top_p          = 0.95f;
    snap->default_min_p          = 0.0f;
    snap->default_repeat_penalty = 1.0f;
    snprintf(snap->build_info, sizeof(snap->build_info), "tripi-%s", TRIPI_VERSION);
}

void tripi_fim_ctx_props_from_engine_info(
    const TriPiEngineInfo *info,
    const TriPiTokenizer *tok_opt,
    const TriPiGenParams *default_gp_opt,
    const char *model_id,
    const char *model_alias,
    int32_t total_slots,
    bool has_vision,
    bool supports_tools,
    bool supports_embeddings,
    bool supports_rerank,
    TriPiPropsSnapshot *out
) {
    if (!out) return;
    tripi_fim_ctx_props_init(out);

    if (model_id && model_id[0]) {
        snprintf(out->model_id, sizeof(out->model_id), "%s", model_id);
    }
    if (model_alias && model_alias[0]) {
        snprintf(out->model_alias, sizeof(out->model_alias), "%s", model_alias);
    } else if (out->model_id[0]) {
        snprintf(out->model_alias, sizeof(out->model_alias), "%s", out->model_id);
    }
    out->total_slots = (total_slots > 0) ? total_slots : 1;

    if (info) {
        out->family = info->family;
        snprintf(out->arch, sizeof(out->arch), "%s", info->arch);
        snprintf(out->default_template, sizeof(out->default_template), "%s", info->default_template);
        snprintf(out->active_template, sizeof(out->active_template), "%s", info->default_template);
        out->tmax       = info->tmax;
        out->n_ctx      = (info->effective_context_window > 0) ? info->effective_context_window : info->tmax;
        out->vocab_size = info->vocab;
        out->can_batch  = info->can_batch;
    }

    if (tok_opt) {
        if (out->vocab_size <= 0) out->vocab_size = tripi_tok_vocab_size(tok_opt);
        out->bos_token_id  = tripi_tok_bos_id(tok_opt);
        out->eos_token_id  = tripi_tok_eos_id(tok_opt);
        out->add_bos_token = tripi_tok_add_bos_default(tok_opt);
        if (out->bos_token_id >= 0) {
            uint32_t plen = 0u;
            const char *p = tripi_tok_piece(tok_opt, out->bos_token_id, &plen);
            if (p && plen > 0u) {
                size_t cp = (plen < sizeof(out->bos_token) - 1u) ? plen : (sizeof(out->bos_token) - 1u);
                memcpy(out->bos_token, p, cp);
                out->bos_token[cp] = '\0';
            }
        }
        if (out->eos_token_id >= 0) {
            uint32_t plen = 0u;
            const char *p = tripi_tok_piece(tok_opt, out->eos_token_id, &plen);
            if (p && plen > 0u) {
                size_t cp = (plen < sizeof(out->eos_token) - 1u) ? plen : (sizeof(out->eos_token) - 1u);
                memcpy(out->eos_token, p, cp);
                out->eos_token[cp] = '\0';
            }
        }
        if (!out->default_template[0]) {
            const char *dt = tripi_tok_default_template(tok_opt);
            if (dt && dt[0]) {
                snprintf(out->default_template, sizeof(out->default_template), "%s", dt);
                snprintf(out->active_template, sizeof(out->active_template), "%s", dt);
            }
        }
        TriPiFimPolicy fim;
        int fim_http = 0;
        if (tripi_fim_resolve_policy(tok_opt, out->arch[0] ? out->arch : NULL, NULL,
                                     &fim, &fim_http, NULL, 0u) == 0 && fim.supported) {
            out->supports_fim = true;
            snprintf(out->fim_family, sizeof(out->fim_family), "%s", fim.family_name);
        }
    }

    if (default_gp_opt) {
        out->default_n_predict      = default_gp_opt->max_new;
        out->default_temperature    = default_gp_opt->temperature;
        out->default_top_k          = default_gp_opt->top_k;
        out->default_top_p          = default_gp_opt->top_p;
        out->default_repeat_penalty = default_gp_opt->repeat_penalty;
        out->default_seed           = default_gp_opt->seed;
    }

    out->has_vision          = has_vision;
    out->has_audio           = false;
    out->supports_tools      = supports_tools;
    out->supports_embeddings = supports_embeddings;
    out->supports_rerank     = supports_rerank;
}

int tripi_fim_ctx_format_props(const TriPiPropsSnapshot *snap, TriPiJsonBuf *jb) {
    if (!snap || !jb) return -1;
    double temp = isfinite(snap->default_temperature) ? (double)snap->default_temperature : 0.0;
    double topp = isfinite(snap->default_top_p) ? (double)snap->default_top_p : 1.0;
    double minp = isfinite(snap->default_min_p) ? (double)snap->default_min_p : 0.0;
    double rpen = isfinite(snap->default_repeat_penalty) ? (double)snap->default_repeat_penalty : 1.0;

    tripi_jb_puts(jb, "{\"default_generation_settings\":{\"id\":0,\"n_ctx\":");
    tripi_jb_printf(jb, "%d,\"params\":{\"n_predict\":%d,\"temperature\":%.6g,"
                        "\"top_k\":%d,\"top_p\":%.6g,\"min_p\":%.6g,"
                        "\"repeat_penalty\":%.6g,\"seed\":%llu}}",
                    snap->n_ctx,
                    snap->default_n_predict,
                    temp,
                    snap->default_top_k,
                    topp,
                    minp,
                    rpen,
                    (unsigned long long)snap->default_seed);
    tripi_jb_printf(jb, ",\"total_slots\":%d,\"model_alias\":", snap->total_slots);
    tripi_jb_cstr(jb, snap->model_alias[0] ? snap->model_alias : snap->model_id);
    tripi_jb_puts(jb, ",\"model_id\":");
    tripi_jb_cstr(jb, snap->model_id);
    tripi_jb_puts(jb, ",\"arch\":");
    tripi_jb_cstr(jb, snap->arch);
    tripi_jb_puts(jb, ",\"default_template\":");
    tripi_jb_cstr(jb, snap->default_template);
    tripi_jb_puts(jb, ",\"active_template\":");
    tripi_jb_cstr(jb, snap->active_template[0] ? snap->active_template : snap->default_template);
    tripi_jb_puts(jb, ",\"chat_template\":");
    if (snap->chat_template_source && snap->chat_template_source[0]) {
        tripi_jb_cstr(jb, snap->chat_template_source);
    } else {
        tripi_jb_cstr(jb, snap->active_template[0] ? snap->active_template : snap->default_template);
    }
    tripi_jb_puts(jb, ",\"bos_token\":");
    tripi_jb_cstr(jb, snap->bos_token);
    tripi_jb_puts(jb, ",\"eos_token\":");
    tripi_jb_cstr(jb, snap->eos_token);
    tripi_jb_printf(jb, ",\"bos_token_id\":%d,\"eos_token_id\":%d,\"add_bos_token\":%s",
                    snap->bos_token_id,
                    snap->eos_token_id,
                    snap->add_bos_token ? "true" : "false");
    tripi_jb_printf(jb, ",\"vocab_size\":%d,\"n_ctx\":%d,\"tmax\":%d",
                    snap->vocab_size, snap->n_ctx, snap->tmax);
    tripi_jb_printf(jb, ",\"modalities\":{\"vision\":%s,\"audio\":%s}",
                    snap->has_vision ? "true" : "false",
                    snap->has_audio ? "true" : "false");
    tripi_jb_printf(jb, ",\"capabilities\":{\"fim\":%s,\"fim_family\":",
                    snap->supports_fim ? "true" : "false");
    tripi_jb_cstr(jb, snap->supports_fim ? snap->fim_family : "");
    tripi_jb_printf(jb, ",\"tools\":%s,\"embeddings\":%s,\"rerank\":%s,\"batching\":%s}",
                    snap->supports_tools ? "true" : "false",
                    snap->supports_embeddings ? "true" : "false",
                    snap->supports_rerank ? "true" : "false",
                    snap->can_batch ? "true" : "false");
    tripi_jb_puts(jb, ",\"build_info\":");
    tripi_jb_cstr(jb, snap->build_info[0] ? snap->build_info : TRIPI_VERSION);
    tripi_jb_putc(jb, '}');
    return jb->buf ? 0 : -1;
}

int tripi_fim_ctx_authorize_slots(
    TriPiAuthMode auth_mode,
    const TriPiAuthPrincipal *principal,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_http_status) *out_http_status = 200;
    if (auth_mode == TRIPI_AUTH_MODE_NONE) {
        return 0;
    }
    if (!principal || !principal->authenticated) {
        if (out_http_status) *out_http_status = 401;
        fim_set_err(err_buf, err_cap, "authentication required for GET /slots");
        return -1;
    }
    if (auth_mode == TRIPI_AUTH_MODE_LEGACY_KEY) {
        return 0;
    }
    if (auth_mode == TRIPI_AUTH_MODE_SCOPED) {
        TriPiAuthScopes allowed = (TRIPI_AUTH_SCOPE_METRICS | TRIPI_AUTH_SCOPE_ADMIN);
        if ((principal->scopes & allowed) == 0u) {
            if (out_http_status) *out_http_status = 403;
            fim_set_err(err_buf, err_cap,
                        "GET /slots requires 'metrics' or 'admin' scope in scoped auth mode");
            return -1;
        }
        return 0;
    }
    if (out_http_status) *out_http_status = 403;
    fim_set_err(err_buf, err_cap, "unsupported auth mode for GET /slots");
    return -1;
}

static const char *slot_state_name(TriPiSlotState st) {
    switch (st) {
        case TRIPI_SLOT_STATE_IDLE:       return "idle";
        case TRIPI_SLOT_STATE_PROCESSING: return "processing";
        case TRIPI_SLOT_STATE_DRAINING:   return "draining";
        default:                          return "unknown";
    }
}

int tripi_fim_ctx_format_slots(
    const TriPiSlotSnapshot *slots,
    size_t n_slots,
    TriPiJsonBuf *jb
) {
    if (!jb || (n_slots > 0u && !slots)) return -1;
    tripi_jb_putc(jb, '[');
    for (size_t i = 0u; i < n_slots; i++) {
        const TriPiSlotSnapshot *s = &slots[i];
        /* Explicitly ignore s->private_* fields: NEVER emit prompt text, tenant IDs,
         * conversation IDs, user content, or API key IDs. */
        if (i > 0u) tripi_jb_putc(jb, ',');
        bool is_proc = (s->state == TRIPI_SLOT_STATE_PROCESSING);
        tripi_jb_printf(jb,
                        "{\"id\":%d,\"id_task\":%llu,\"n_ctx\":%d,\"speculative\":%s,"
                        "\"is_processing\":%s,\"state\":",
                        s->slot_id,
                        (unsigned long long)s->task_id,
                        s->n_ctx,
                        s->speculative ? "true" : "false",
                        is_proc ? "true" : "false");
        tripi_jb_cstr(jb, slot_state_name(s->state));
        tripi_jb_printf(jb,
                        ",\"n_prompt_tokens\":%d,\"n_decoded_tokens\":%d,"
                        "\"n_past\":%d,\"n_cached\":%d,\"has_next_token\":%s,"
                        "\"truncated\":%s,\"stopped_eos\":%s,\"stopped_word\":%s,"
                        "\"stopped_limit\":%s,\"model_id\":",
                        s->n_prompt_tokens,
                        s->n_decoded_tokens,
                        s->n_past,
                        s->n_cached,
                        s->has_next_token ? "true" : "false",
                        s->truncated ? "true" : "false",
                        s->stopped_eos ? "true" : "false",
                        s->stopped_word ? "true" : "false",
                        s->stopped_limit ? "true" : "false");
        tripi_jb_cstr(jb, s->model_id);
        tripi_jb_puts(jb, ",\"redacted\":true}");
    }
    tripi_jb_putc(jb, ']');
    return jb->buf ? 0 : -1;
}

int tripi_fim_ctx_handle_slots(
    TriPiAuthMode auth_mode,
    const TriPiAuthPrincipal *principal,
    const TriPiSlotSnapshot *slots,
    size_t n_slots,
    TriPiJsonBuf *out_json,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (!out_json) {
        if (out_http_status) *out_http_status = 400;
        fim_set_err(err_buf, err_cap, "invalid output buffer");
        return -1;
    }
    if (tripi_fim_ctx_authorize_slots(auth_mode, principal, out_http_status, err_buf, err_cap) != 0) {
        return -1;
    }
    if (tripi_fim_ctx_format_slots(slots, n_slots, out_json) != 0) {
        if (out_http_status) *out_http_status = 500;
        fim_set_err(err_buf, err_cap, "failed to format /slots response");
        return -1;
    }
    if (out_http_status) *out_http_status = 200;
    return 0;
}

/* ============================================================================
 * 1B. POST /tokenize & POST /detokenize
 * ============================================================================ */

static void emit_token_piece_json(const TriPiTokenizer *tok, int32_t id, bool is_first, TriPiJsonBuf *jb) {
    TriPiStreamDecoder dec;
    tripi_sdec_init(&dec, tok, false);
    dec.first_emitted = !is_first;

    char decoded[1024];
    size_t n = tripi_sdec_push(&dec, id, decoded, sizeof(decoded));

    if (dec.pending_len == 0) {
        if (is_valid_utf8_bytes((const uint8_t *)decoded, n)) {
            tripi_jb_str(jb, decoded, n);
            return;
        }
    }

    /* Incomplete multi-byte UTF-8 fragment or raw non-UTF-8 bytes -> llama-server byte array */
    tripi_jb_putc(jb, '[');
    size_t emitted = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (emitted++ > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_printf(jb, "%u", (unsigned)(uint8_t)decoded[i]);
    }
    for (int i = 0; i < dec.pending_len; i++) {
        if (emitted++ > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_printf(jb, "%u", (unsigned)dec.pending[i]);
    }
    tripi_jb_putc(jb, ']');
}

int tripi_fim_ctx_handle_tokenize(
    const TriPiTokenizer *tok,
    const char *body_json,
    size_t body_len,
    TriPiJsonBuf *out_json,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_http_status) *out_http_status = 400;
    if (!tok || !body_json || !out_json) {
        fim_set_err(err_buf, err_cap, "invalid arguments to /tokenize");
        return -1;
    }

    TriPiJson *j = parse_json_strict_local(body_json, body_len, err_buf, err_cap);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        if (!j && err_buf && !err_buf[0]) fim_set_err(err_buf, err_cap, "malformed JSON body");
        else if (j) fim_set_err(err_buf, err_cap, "/tokenize body must be a JSON object");
        tripi_json_free(j);
        return -1;
    }

    static const char *const k_allowed[] = {
        "content", "add_special", "parse_special", "with_pieces", "model"
    };
    if (!json_obj_has_only_keys(j, k_allowed, sizeof(k_allowed) / sizeof(k_allowed[0]), err_buf, err_cap)) {
        tripi_json_free(j);
        return -1;
    }

    const TriPiJson *jc = tripi_json_get(j, "content");
    if (!jc || jc->type != TRIPI_JSON_STRING) {
        fim_set_err(err_buf, err_cap, "/tokenize requires string field 'content'");
        tripi_json_free(j);
        return -1;
    }
    if (jc->v.str.len > TRIPI_TOKENIZE_MAX_INPUT_BYTES) {
        fim_set_err(err_buf, err_cap, "/tokenize 'content' exceeds maximum size (%u bytes)",
                    TRIPI_TOKENIZE_MAX_INPUT_BYTES);
        tripi_json_free(j);
        return -1;
    }
    if (has_embedded_nul(jc->v.str.s, jc->v.str.len)) {
        fim_set_err(err_buf, err_cap, "/tokenize 'content' must not contain embedded NUL bytes");
        tripi_json_free(j);
        return -1;
    }

    bool add_special   = false;
    bool parse_special = false;
    bool with_pieces   = false;

    const TriPiJson *ja = tripi_json_get(j, "add_special");
    if (ja) {
        if (ja->type != TRIPI_JSON_BOOL) {
            fim_set_err(err_buf, err_cap, "/tokenize 'add_special' must be boolean");
            tripi_json_free(j);
            return -1;
        }
        add_special = ja->v.b;
    }
    const TriPiJson *jp = tripi_json_get(j, "parse_special");
    if (jp) {
        if (jp->type != TRIPI_JSON_BOOL) {
            fim_set_err(err_buf, err_cap, "/tokenize 'parse_special' must be boolean");
            tripi_json_free(j);
            return -1;
        }
        parse_special = jp->v.b;
    }
    const TriPiJson *jw = tripi_json_get(j, "with_pieces");
    if (jw) {
        if (jw->type != TRIPI_JSON_BOOL) {
            fim_set_err(err_buf, err_cap, "/tokenize 'with_pieces' must be boolean");
            tripi_json_free(j);
            return -1;
        }
        with_pieces = jw->v.b;
    }
    const TriPiJson *jm = tripi_json_get(j, "model");
    if (jm && jm->type != TRIPI_JSON_STRING) {
        fim_set_err(err_buf, err_cap, "/tokenize 'model' must be string");
        tripi_json_free(j);
        return -1;
    }

    int32_t *ids = NULL;
    /* llama-server semantics: add_special=false suppresses BOS; add_special=true honors model default BOS */
    int add_bos = add_special ? -1 : 0;
    int32_t n_ids = tripi_tok_encode(tok, jc->v.str.s, jc->v.str.len, add_bos, parse_special, &ids);
    tripi_json_free(j);
    if (n_ids < 0) {
        if (out_http_status) *out_http_status = 500;
        fim_set_err(err_buf, err_cap, "tokenizer encode failed");
        free(ids);
        return -1;
    }

    tripi_jb_puts(out_json, "{\"tokens\":[");
    for (int32_t i = 0; i < n_ids; i++) {
        if (i > 0) tripi_jb_putc(out_json, ',');
        if (with_pieces) {
            tripi_jb_printf(out_json, "{\"id\":%d,\"piece\":", ids[i]);
            emit_token_piece_json(tok, ids[i], i == 0, out_json);
            tripi_jb_putc(out_json, '}');
        } else {
            tripi_jb_printf(out_json, "%d", ids[i]);
        }
    }
    tripi_jb_puts(out_json, "]}");
    free(ids);

    if (!out_json->buf) {
        if (out_http_status) *out_http_status = 500;
        fim_set_err(err_buf, err_cap, "OOM formatting /tokenize response");
        return -1;
    }
    if (out_http_status) *out_http_status = 200;
    return 0;
}

int tripi_fim_ctx_handle_detokenize(
    const TriPiTokenizer *tok,
    const char *body_json,
    size_t body_len,
    TriPiJsonBuf *out_json,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_http_status) *out_http_status = 400;
    if (!tok || !body_json || !out_json) {
        fim_set_err(err_buf, err_cap, "invalid arguments to /detokenize");
        return -1;
    }

    TriPiJson *j = parse_json_strict_local(body_json, body_len, err_buf, err_cap);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        if (!j && err_buf && !err_buf[0]) fim_set_err(err_buf, err_cap, "malformed JSON body");
        else if (j) fim_set_err(err_buf, err_cap, "/detokenize body must be a JSON object");
        tripi_json_free(j);
        return -1;
    }

    static const char *const k_allowed[] = { "tokens", "skip_special", "model" };
    if (!json_obj_has_only_keys(j, k_allowed, sizeof(k_allowed) / sizeof(k_allowed[0]), err_buf, err_cap)) {
        tripi_json_free(j);
        return -1;
    }

    const TriPiJson *jt = tripi_json_get(j, "tokens");
    if (!jt || jt->type != TRIPI_JSON_ARRAY) {
        fim_set_err(err_buf, err_cap, "/detokenize requires integer array 'tokens'");
        tripi_json_free(j);
        return -1;
    }
    size_t n_toks = jt->v.arr.len;
    if (n_toks > TRIPI_DETOKENIZE_MAX_TOKENS) {
        fim_set_err(err_buf, err_cap, "/detokenize 'tokens' exceeds maximum length (%u)",
                    TRIPI_DETOKENIZE_MAX_TOKENS);
        tripi_json_free(j);
        return -1;
    }

    bool skip_special = false;
    const TriPiJson *js = tripi_json_get(j, "skip_special");
    if (js) {
        if (js->type != TRIPI_JSON_BOOL) {
            fim_set_err(err_buf, err_cap, "/detokenize 'skip_special' must be boolean");
            tripi_json_free(j);
            return -1;
        }
        skip_special = js->v.b;
    }
    const TriPiJson *jm = tripi_json_get(j, "model");
    if (jm && jm->type != TRIPI_JSON_STRING) {
        fim_set_err(err_buf, err_cap, "/detokenize 'model' must be string");
        tripi_json_free(j);
        return -1;
    }

    int32_t vocab = tripi_tok_vocab_size(tok);
    int32_t *ids = NULL;
    if (n_toks > 0u) {
        ids = (int32_t *)malloc(n_toks * sizeof(int32_t));
        if (!ids) {
            tripi_json_free(j);
            if (out_http_status) *out_http_status = 500;
            fim_set_err(err_buf, err_cap, "OOM allocating token array");
            return -1;
        }
        for (size_t i = 0u; i < n_toks; i++) {
            int64_t val = 0;
            if (!tripi_json_as_i64_exact(jt->v.arr.items[i], &val) ||
                val < 0 || val >= (int64_t)vocab) {
                fim_set_err(err_buf, err_cap,
                            "/detokenize tokens[%zu] must be an integer in [0, %d)",
                            i, vocab);
                free(ids);
                tripi_json_free(j);
                return -1;
            }
            ids[i] = (int32_t)val;
        }
    }
    tripi_json_free(j);

    size_t dec_len = 0u;
    char *decoded = tripi_tok_decode(tok, ids, (int32_t)n_toks, skip_special, &dec_len);
    free(ids);
    if (!decoded) {
        if (out_http_status) *out_http_status = 500;
        fim_set_err(err_buf, err_cap, "tokenizer decode failed");
        return -1;
    }

    tripi_jb_puts(out_json, "{\"content\":");
    tripi_jb_str(out_json, decoded, dec_len);
    tripi_jb_putc(out_json, '}');
    free(decoded);

    if (!out_json->buf) {
        if (out_http_status) *out_http_status = 500;
        fim_set_err(err_buf, err_cap, "OOM formatting /detokenize response");
        return -1;
    }
    if (out_http_status) *out_http_status = 200;
    return 0;
}

/* ============================================================================
 * 2. OpenAI `echo` Completion Helper
 * ============================================================================ */

int tripi_fim_ctx_apply_echo(
    bool echo,
    const char *prompt_prefix,
    size_t prompt_prefix_len,
    const char *completion_text,
    size_t completion_len,
    int32_t n_prompt_tokens,
    int32_t n_completion_tokens,
    TriPiEchoResult *out,
    char *err_buf,
    size_t err_cap
) {
    if (!out) {
        fim_set_err(err_buf, err_cap, "invalid echo result output");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (n_prompt_tokens < 0 || n_completion_tokens < 0) {
        fim_set_err(err_buf, err_cap, "token counts must be non-negative");
        return -1;
    }
    if ((prompt_prefix_len > 0u && !prompt_prefix) || (completion_len > 0u && !completion_text)) {
        fim_set_err(err_buf, err_cap, "NULL text pointer with non-zero length");
        return -1;
    }
    if (n_prompt_tokens > INT32_MAX - n_completion_tokens) {
        fim_set_err(err_buf, err_cap, "token usage sum overflow");
        return -1;
    }

    size_t p_len = echo ? prompt_prefix_len : 0u;
    if (p_len > SIZE_MAX - completion_len - 1u) {
        fim_set_err(err_buf, err_cap, "echo output size overflow");
        return -1;
    }
    size_t total_len = p_len + completion_len;
    char *buf = (char *)malloc(total_len + 1u);
    if (!buf) {
        fim_set_err(err_buf, err_cap, "OOM allocating echo output buffer");
        return -1;
    }
    if (p_len > 0u) memcpy(buf, prompt_prefix, p_len);
    if (completion_len > 0u) memcpy(buf + p_len, completion_text, completion_len);
    buf[total_len] = '\0';

    out->output_text            = buf;
    out->output_len             = total_len;
    out->echoed                 = echo;
    out->echoed_prefix_bytes    = p_len;
    out->completion_byte_offset = p_len;
    out->echoed_prefix_tokens   = echo ? n_prompt_tokens : 0;
    /* Explicit accounting: echoed prompt tokens are NEVER double-counted in completion_tokens */
    out->prompt_tokens          = n_prompt_tokens;
    out->completion_tokens      = n_completion_tokens;
    out->total_tokens           = n_prompt_tokens + n_completion_tokens;
    return 0;
}

void tripi_echo_result_free(TriPiEchoResult *res) {
    if (!res) return;
    free(res->output_text);
    memset(res, 0, sizeof(*res));
}

/* ============================================================================
 * 3. Built-In Per-Model Fill-In-The-Middle (FIM) — Independent of Jinja
 * ============================================================================ */

const char *tripi_fim_family_name(TriPiFimFamily fam) {
    switch (fam) {
        case TRIPI_FIM_FAMILY_QWEN:       return "qwen";
        case TRIPI_FIM_FAMILY_STARCODER:  return "starcoder";
        case TRIPI_FIM_FAMILY_DEEPSEEK:   return "deepseek";
        case TRIPI_FIM_FAMILY_CODELLAMA:  return "codellama";
        case TRIPI_FIM_FAMILY_GEMMA_CODE: return "codegemma";
        case TRIPI_FIM_FAMILY_GGUF_META:  return "gguf_meta";
        default:                          return "none";
    }
}

const char *tripi_fim_order_name(TriPiFimOrder order) {
    switch (order) {
        case TRIPI_FIM_ORDER_PSM:           return "psm";
        case TRIPI_FIM_ORDER_SPM:           return "spm";
        case TRIPI_FIM_ORDER_SPM_CODELLAMA: return "spm_codellama";
        default:                            return "default";
    }
}

static int32_t tok_find_exact_piece(const TriPiTokenizer *tok, const char *piece) {
    if (!tok || !piece || !piece[0]) return -1;
    size_t want_len = strlen(piece);
    int32_t vocab = tripi_tok_vocab_size(tok);
    for (int32_t id = 0; id < vocab; id++) {
        uint32_t plen = 0u;
        const char *p = tripi_tok_piece(tok, id, &plen);
        if (p && (size_t)plen == want_len && p[0] == piece[0] && memcmp(p, piece, want_len) == 0) {
            return id;
        }
    }
    return -1;
}

typedef struct {
    TriPiFimFamily family;
    const char    *prefix;
    const char    *suffix;
    const char    *middle;
    const char    *pad;
    const char    *file_sep;
    const char    *repo_name;
    const char    *eot;
    bool           add_bos;
    const char    *extra_stops[6];
} FimCandidateSpec;

/* Fullwidth vertical bar U+FF5C (\xEF\xBD\x9C) + Lower one eighth block U+2581 (\xE2\x96\x81) */
#define DS_FIM_BEGIN "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "begin\xEF\xBD\x9C>"
#define DS_FIM_HOLE  "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "hole\xEF\xBD\x9C>"
#define DS_FIM_END   "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "end\xEF\xBD\x9C>"
#define DS_EOS       "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"
#define SP_PRE       "\xE2\x96\x81<PRE>"
#define SP_SUF       "\xE2\x96\x81<SUF>"
#define SP_MID       "\xE2\x96\x81<MID>"
#define SP_EOT       "\xE2\x96\x81<EOT>"

static const FimCandidateSpec k_fim_specs[] = {
    /* Qwen2.5 / Qwen3 / Qwen3.5 / Qwen4 FIM */
    {
        TRIPI_FIM_FAMILY_QWEN,
        "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>",
        "<|fim_pad|>", "<|file_sep|>", "<|repo_name|>", "<|endoftext|>",
        false,
        { "<|endoftext|>", "<|im_end|>", "<|file_sep|>", "<|fim_pad|>", NULL, NULL }
    },
    /* StarCoder / StarCoder2 / SantaCoder FIM */
    {
        TRIPI_FIM_FAMILY_STARCODER,
        "<fim_prefix>", "<fim_suffix>", "<fim_middle>",
        "<fim_pad>", "<file_sep>", "<repo_name>", "<|endoftext|>",
        false,
        { "<|endoftext|>", "<file_sep|>", "<fim_pad|>", NULL, NULL, NULL }
    },
    /* DeepSeek-Coder Unicode fullwidth sentinels */
    {
        TRIPI_FIM_FAMILY_DEEPSEEK,
        DS_FIM_BEGIN, DS_FIM_HOLE, DS_FIM_END,
        NULL, NULL, NULL, DS_EOS,
        true,
        { DS_EOS, "<|EOT|>", "</s>", NULL, NULL, NULL }
    },
    /* DeepSeek-Coder ASCII variant */
    {
        TRIPI_FIM_FAMILY_DEEPSEEK,
        "<|fim_begin|>", "<|fim_hole|>", "<|fim_end|>",
        NULL, NULL, NULL, "<|EOT|>",
        true,
        { "<|EOT|>", "</s>", "<|endoftext|>", NULL, NULL, NULL }
    },
    /* CodeLlama SPM-prefixed sentinels */
    {
        TRIPI_FIM_FAMILY_CODELLAMA,
        SP_PRE, SP_SUF, SP_MID,
        NULL, NULL, NULL, SP_EOT,
        true,
        { SP_EOT, "<EOT>", "</s>", "<|eot_id|>", NULL, NULL }
    },
    /* CodeLlama bare sentinels */
    {
        TRIPI_FIM_FAMILY_CODELLAMA,
        "<PRE>", "<SUF>", "<MID>",
        NULL, NULL, NULL, "<EOT>",
        true,
        { "<EOT>", "</s>", "<|eot_id|>", "<|end_of_text|>", NULL, NULL }
    },
    /* Codestral / Mistral FIM */
    {
        TRIPI_FIM_FAMILY_CODELLAMA,
        "[PREFIX]", "[SUFFIX]", "[MIDDLE]",
        NULL, NULL, NULL, "</s>",
        true,
        { "</s>", "[PREFIX]", "[SUFFIX]", NULL, NULL, NULL }
    },
    /* CodeGemma */
    {
        TRIPI_FIM_FAMILY_GEMMA_CODE,
        "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>",
        NULL, "<|file_separator|>", NULL, "<eos>",
        true,
        { "<eos>", "<|file_separator|>", "<end_of_turn>", NULL, NULL, NULL }
    },
};

static bool fim_arch_explicitly_incapable(const char *arch_lower) {
    if (!arch_lower || !arch_lower[0]) return false;
    return (strcmp(arch_lower, "pixellm") == 0 ||
            strcmp(arch_lower, "flung") == 0 ||
            strcmp(arch_lower, "anima") == 0 ||
            strcmp(arch_lower, "ideogram4") == 0 ||
            strcmp(arch_lower, "bert") == 0 ||
            strcmp(arch_lower, "roberta") == 0 ||
            strcmp(arch_lower, "xlm-roberta") == 0 ||
            strcmp(arch_lower, "nomic-bert") == 0 ||
            strcmp(arch_lower, "nemotron_h") == 0 ||
            strcmp(arch_lower, "nemotron-h") == 0 ||
            strcmp(arch_lower, "mamba") == 0);
}

static TriPiFimFamily fim_preferred_family_for_arch(const char *arch_lower) {
    if (!arch_lower || !arch_lower[0]) return TRIPI_FIM_FAMILY_NONE;
    if (strncmp(arch_lower, "qwen", 4) == 0) return TRIPI_FIM_FAMILY_QWEN;
    if (strncmp(arch_lower, "starcoder", 9) == 0 || strcmp(arch_lower, "gpt_bigcode") == 0) {
        return TRIPI_FIM_FAMILY_STARCODER;
    }
    if (strncmp(arch_lower, "deepseek", 8) == 0) return TRIPI_FIM_FAMILY_DEEPSEEK;
    if (strncmp(arch_lower, "llama", 5) == 0 || strncmp(arch_lower, "codellama", 9) == 0 ||
        strncmp(arch_lower, "mistral", 7) == 0 || strncmp(arch_lower, "codestral", 9) == 0) {
        return TRIPI_FIM_FAMILY_CODELLAMA;
    }
    if (strcmp(arch_lower, "gemma") == 0 || strcmp(arch_lower, "gemma2") == 0 ||
        strcmp(arch_lower, "codegemma") == 0) {
        return TRIPI_FIM_FAMILY_GEMMA_CODE;
    }
    return TRIPI_FIM_FAMILY_NONE;
}

static void fim_policy_add_stop_str(TriPiFimPolicy *p, const char *s) {
    if (!p || !s || !s[0] || p->n_stop_strings >= TRIPI_FIM_MAX_STOPS) return;
    for (size_t i = 0u; i < p->n_stop_strings; i++) {
        if (strcmp(p->stop_strings[i], s) == 0) return;
    }
    snprintf(p->stop_strings[p->n_stop_strings], TRIPI_FIM_MAX_SENTINEL_LEN, "%s", s);
    p->n_stop_strings++;
}

static void fim_policy_add_stop_id(TriPiFimPolicy *p, int32_t id) {
    if (!p || id < 0 || p->n_stop_token_ids >= TRIPI_FIM_MAX_STOPS) return;
    for (size_t i = 0u; i < p->n_stop_token_ids; i++) {
        if (p->stop_token_ids[i] == id) return;
    }
    p->stop_token_ids[p->n_stop_token_ids++] = id;
}

static bool fim_try_spec(const TriPiTokenizer *tok,
                         const char *arch_lower,
                         const FimCandidateSpec *spec,
                         TriPiFimPolicy *out) {
    int32_t pre_id = tok_find_exact_piece(tok, spec->prefix);
    int32_t suf_id = tok_find_exact_piece(tok, spec->suffix);
    int32_t mid_id = tok_find_exact_piece(tok, spec->middle);
    if (pre_id < 0 || suf_id < 0 || mid_id < 0) return false;
    if (pre_id == suf_id || pre_id == mid_id || suf_id == mid_id) return false;

    memset(out, 0, sizeof(*out));
    out->supported       = true;
    out->family          = spec->family;
    snprintf(out->family_name, sizeof(out->family_name), "%s", tripi_fim_family_name(spec->family));
    snprintf(out->arch, sizeof(out->arch), "%s", arch_lower ? arch_lower : "");
    out->default_order   = TRIPI_FIM_ORDER_PSM;
    out->bos_id          = tripi_tok_bos_id(tok);
    out->eos_id          = tripi_tok_eos_id(tok);
    out->default_add_bos = spec->add_bos && (out->bos_id >= 0);

    out->prefix_id = pre_id;
    out->suffix_id = suf_id;
    out->middle_id = mid_id;
    snprintf(out->prefix_str, sizeof(out->prefix_str), "%s", spec->prefix);
    snprintf(out->suffix_str, sizeof(out->suffix_str), "%s", spec->suffix);
    snprintf(out->middle_str, sizeof(out->middle_str), "%s", spec->middle);

    out->pad_id       = spec->pad ? tok_find_exact_piece(tok, spec->pad) : -1;
    out->file_sep_id  = spec->file_sep ? tok_find_exact_piece(tok, spec->file_sep) : -1;
    out->repo_name_id = spec->repo_name ? tok_find_exact_piece(tok, spec->repo_name) : -1;
    out->eot_id       = spec->eot ? tok_find_exact_piece(tok, spec->eot) : tripi_tok_eot_id(tok);
    if (out->pad_id >= 0 && spec->pad) snprintf(out->pad_str, sizeof(out->pad_str), "%s", spec->pad);
    if (out->file_sep_id >= 0 && spec->file_sep) snprintf(out->file_sep_str, sizeof(out->file_sep_str), "%s", spec->file_sep);
    if (out->repo_name_id >= 0 && spec->repo_name) snprintf(out->repo_name_str, sizeof(out->repo_name_str), "%s", spec->repo_name);

    /* Stop strings & token IDs: EOS, EOT, extra stops, and FIM sentinels */
    if (out->eos_id >= 0) {
        fim_policy_add_stop_id(out, out->eos_id);
        uint32_t el = 0u;
        const char *ep = tripi_tok_piece(tok, out->eos_id, &el);
        if (ep && el > 0u && el < TRIPI_FIM_MAX_SENTINEL_LEN) fim_policy_add_stop_str(out, ep);
    }
    if (out->eot_id >= 0) fim_policy_add_stop_id(out, out->eot_id);
    if (out->file_sep_id >= 0) fim_policy_add_stop_id(out, out->file_sep_id);
    if (out->pad_id >= 0) fim_policy_add_stop_id(out, out->pad_id);
    fim_policy_add_stop_id(out, out->prefix_id);
    fim_policy_add_stop_id(out, out->suffix_id);
    fim_policy_add_stop_id(out, out->middle_id);

    for (size_t i = 0u; i < 6u && spec->extra_stops[i]; i++) {
        fim_policy_add_stop_str(out, spec->extra_stops[i]);
    }
    fim_policy_add_stop_str(out, out->prefix_str);
    fim_policy_add_stop_str(out, out->suffix_str);
    fim_policy_add_stop_str(out, out->middle_str);
    return true;
}

static bool fim_try_gguf_metadata(const TriPiTokenizer *tok,
                                  const char *arch_lower,
                                  const TriPiGguf *gguf,
                                  TriPiFimPolicy *out) {
    if (!tok || !gguf) return false;
    int32_t vocab = tripi_tok_vocab_size(tok);
    int32_t pre = (int32_t)tripi_gguf_get_i64(gguf, "tokenizer.ggml.fim_pre_token_id",
                   tripi_gguf_get_i64(gguf, "tokenizer.ggml.prefix_token_id", -1));
    int32_t suf = (int32_t)tripi_gguf_get_i64(gguf, "tokenizer.ggml.fim_suf_token_id",
                   tripi_gguf_get_i64(gguf, "tokenizer.ggml.suffix_token_id", -1));
    int32_t mid = (int32_t)tripi_gguf_get_i64(gguf, "tokenizer.ggml.fim_mid_token_id",
                   tripi_gguf_get_i64(gguf, "tokenizer.ggml.middle_token_id", -1));
    if (pre < 0 || suf < 0 || mid < 0 || pre >= vocab || suf >= vocab || mid >= vocab) {
        return false;
    }
    if (pre == suf || pre == mid || suf == mid) return false;

    uint32_t pl = 0u, sl = 0u, ml = 0u;
    const char *ps = tripi_tok_piece(tok, pre, &pl);
    const char *ss = tripi_tok_piece(tok, suf, &sl);
    const char *ms = tripi_tok_piece(tok, mid, &ml);
    if (!ps || !ss || !ms || pl == 0u || sl == 0u || ml == 0u) return false;

    memset(out, 0, sizeof(*out));
    out->supported       = true;
    out->family          = TRIPI_FIM_FAMILY_GGUF_META;
    snprintf(out->family_name, sizeof(out->family_name), "%s", tripi_fim_family_name(out->family));
    snprintf(out->arch, sizeof(out->arch), "%s", arch_lower ? arch_lower : "");
    out->default_order   = TRIPI_FIM_ORDER_PSM;
    out->bos_id          = tripi_tok_bos_id(tok);
    out->eos_id          = tripi_tok_eos_id(tok);
    out->default_add_bos = tripi_tok_add_bos_default(tok) && (out->bos_id >= 0);

    out->prefix_id = pre;
    out->suffix_id = suf;
    out->middle_id = mid;
    snprintf(out->prefix_str, sizeof(out->prefix_str), "%.*s", (int)pl, ps);
    snprintf(out->suffix_str, sizeof(out->suffix_str), "%.*s", (int)sl, ss);
    snprintf(out->middle_str, sizeof(out->middle_str), "%.*s", (int)ml, ms);

    int32_t pad = (int32_t)tripi_gguf_get_i64(gguf, "tokenizer.ggml.fim_pad_token_id", -1);
    int32_t sep = (int32_t)tripi_gguf_get_i64(gguf, "tokenizer.ggml.fim_sep_token_id", -1);
    int32_t rep = (int32_t)tripi_gguf_get_i64(gguf, "tokenizer.ggml.fim_rep_token_id", -1);
    out->pad_id       = (pad >= 0 && pad < vocab) ? pad : -1;
    out->file_sep_id  = (sep >= 0 && sep < vocab) ? sep : -1;
    out->repo_name_id = (rep >= 0 && rep < vocab) ? rep : -1;
    out->eot_id       = tripi_tok_eot_id(tok);

    if (out->eos_id >= 0) fim_policy_add_stop_id(out, out->eos_id);
    if (out->eot_id >= 0) fim_policy_add_stop_id(out, out->eot_id);
    fim_policy_add_stop_id(out, out->prefix_id);
    fim_policy_add_stop_id(out, out->suffix_id);
    fim_policy_add_stop_id(out, out->middle_id);
    fim_policy_add_stop_str(out, out->prefix_str);
    fim_policy_add_stop_str(out, out->suffix_str);
    fim_policy_add_stop_str(out, out->middle_str);
    return true;
}

int tripi_fim_resolve_policy(
    const TriPiTokenizer *tok,
    const char *arch_opt,
    const TriPiGguf *gguf_opt,
    TriPiFimPolicy *out_policy,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_http_status) *out_http_status = 400;
    if (out_policy) memset(out_policy, 0, sizeof(*out_policy));
    if (!tok || !out_policy) {
        fim_set_err(err_buf, err_cap, "FIM requires a valid tokenizer");
        return -1;
    }

    char arch_lower[64];
    const char *raw_arch = (arch_opt && arch_opt[0]) ? arch_opt : tripi_tok_arch(tok);
    str_to_lower_copy(raw_arch, arch_lower, sizeof(arch_lower));

    if (tripi_tok_mode(tok) == TRIPI_TOK_MODE_BYTES || fim_arch_explicitly_incapable(arch_lower)) {
        fim_set_err(err_buf, err_cap, "model arch '%s' does not support Fill-In-The-Middle (FIM)",
                    arch_lower[0] ? arch_lower : "unknown");
        return -1;
    }

    TriPiFimFamily pref = fim_preferred_family_for_arch(arch_lower);

    /* Pass 1: Try architecture-matched FIM sentinel conventions first */
    if (pref != TRIPI_FIM_FAMILY_NONE) {
        for (size_t i = 0u; i < sizeof(k_fim_specs) / sizeof(k_fim_specs[0]); i++) {
            if (k_fim_specs[i].family != pref) continue;
            if (fim_try_spec(tok, arch_lower, &k_fim_specs[i], out_policy)) {
                if (out_http_status) *out_http_status = 200;
                return 0;
            }
        }
    }

    /* Pass 2: Try explicit GGUF tokenizer.ggml.fim_* metadata IDs */
    if (gguf_opt && fim_try_gguf_metadata(tok, arch_lower, gguf_opt, out_policy)) {
        if (out_http_status) *out_http_status = 200;
        return 0;
    }

    /* Pass 3: For llama/mistral/generic code models, check Llama-FIM <|fim_prefix|> etc. */
    if (pref == TRIPI_FIM_FAMILY_CODELLAMA || pref == TRIPI_FIM_FAMILY_NONE) {
        for (size_t i = 0u; i < sizeof(k_fim_specs) / sizeof(k_fim_specs[0]); i++) {
            if (fim_try_spec(tok, arch_lower, &k_fim_specs[i], out_policy)) {
                if (pref == TRIPI_FIM_FAMILY_CODELLAMA) {
                    out_policy->family = TRIPI_FIM_FAMILY_CODELLAMA;
                    snprintf(out_policy->family_name, sizeof(out_policy->family_name), "%s",
                             tripi_fim_family_name(TRIPI_FIM_FAMILY_CODELLAMA));
                    out_policy->default_add_bos = (out_policy->bos_id >= 0);
                }
                if (out_http_status) *out_http_status = 200;
                return 0;
            }
        }
    }

    fim_set_err(err_buf, err_cap,
                "model arch '%s' lacks required distinct FIM sentinel tokens in tokenizer vocabulary",
                arch_lower[0] ? arch_lower : "unknown");
    return -1;
}

static bool fim_is_sentinel_id(const TriPiFimPolicy *p, int32_t id) {
    if (!p || id < 0) return false;
    return (id == p->prefix_id || id == p->suffix_id || id == p->middle_id ||
            (p->pad_id >= 0 && id == p->pad_id) ||
            (p->file_sep_id >= 0 && id == p->file_sep_id) ||
            (p->repo_name_id >= 0 && id == p->repo_name_id));
}

static bool fim_text_contains_sentinel(const TriPiFimPolicy *p, const char *text, size_t len) {
    if (!p || !text || len == 0u) return false;
    const char *sentinels[6] = {
        p->prefix_str, p->suffix_str, p->middle_str,
        p->pad_str, p->file_sep_str, p->repo_name_str
    };
    for (size_t i = 0u; i < 6u; i++) {
        if (!sentinels[i][0]) continue;
        size_t slen = strlen(sentinels[i]);
        if (slen == 0u || slen > len) continue;
        for (size_t pos = 0u; pos + slen <= len; pos++) {
            if (text[pos] == sentinels[i][0] && memcmp(text + pos, sentinels[i], slen) == 0) {
                return true;
            }
        }
    }
    return false;
}

typedef struct {
    int32_t *data;
    int32_t  len;
    int32_t  cap;
    bool     oom;
} FimIdVec;

static void fim_vec_push(FimIdVec *v, int32_t id) {
    if (v->oom) return;
    if (v->len >= v->cap) {
        int32_t ncap = (v->cap == 0) ? 128 : (v->cap * 2);
        if (ncap <= v->cap) { v->oom = true; return; }
        int32_t *nd = (int32_t *)realloc(v->data, (size_t)ncap * sizeof(int32_t));
        if (!nd) { v->oom = true; return; }
        v->data = nd;
        v->cap  = ncap;
    }
    v->data[v->len++] = id;
}

static size_t fim_utf8_step(const char *s, size_t rem) {
    if (rem == 0u) return 0u;
    uint8_t c0 = (uint8_t)s[0];
    if (c0 < 0x80u) return 1u;
    if ((c0 & 0xE0u) == 0xC0u && rem >= 2u) return 2u;
    if ((c0 & 0xF0u) == 0xE0u && rem >= 3u) return 3u;
    if ((c0 & 0xF8u) == 0xF0u && rem >= 4u) return 4u;
    return 1u;
}

/* Encode user span with allow_special=false AND defense-in-depth sentinel ID immunity. */
static int fim_encode_user_span(
    const TriPiTokenizer *tok,
    const TriPiFimPolicy *policy,
    const char *text,
    size_t len,
    FimIdVec *out,
    int32_t *out_added,
    bool *io_collision_detected,
    bool *io_collision_neutralized
) {
    if (out_added) *out_added = 0;
    if (!text || len == 0u) return 0;

    bool has_lit = fim_text_contains_sentinel(policy, text, len);
    if (has_lit && io_collision_detected) *io_collision_detected = true;

    int32_t *ids = NULL;
    int32_t n = tripi_tok_encode(tok, text, len, 0 /* add_bos=0 */, false /* allow_special=false */, &ids);
    if (n < 0) {
        free(ids);
        return -1;
    }

    bool leaked_sentinel = false;
    for (int32_t i = 0; i < n; i++) {
        if (fim_is_sentinel_id(policy, ids[i])) {
            leaked_sentinel = true;
            break;
        }
    }

    if (!leaked_sentinel) {
        for (int32_t i = 0; i < n; i++) fim_vec_push(out, ids[i]);
        free(ids);
        if (out->oom) return -1;
        if (out_added) *out_added = n;
        if (has_lit && io_collision_neutralized) *io_collision_neutralized = true;
        return 0;
    }

    /* Defense-in-depth fallback: encode per UTF-8 codepoint so multi-char sentinel tokens cannot form */
    free(ids);
    int32_t added = 0;
    size_t pos = 0u;
    while (pos < len) {
        size_t cl = fim_utf8_step(text + pos, len - pos);
        int32_t *cids = NULL;
        int32_t cn = tripi_tok_encode(tok, text + pos, cl, 0, false, &cids);
        if (cn < 0) {
            free(cids);
            return -1;
        }
        for (int32_t k = 0; k < cn; k++) {
            if (fim_is_sentinel_id(policy, cids[k])) {
                free(cids);
                return -1;
            }
            fim_vec_push(out, cids[k]);
            added++;
        }
        free(cids);
        if (out->oom) return -1;
        pos += cl;
    }
    if (out_added) *out_added = added;
    if (has_lit && io_collision_neutralized) *io_collision_neutralized = true;
    return 0;
}

void tripi_fim_request_init(TriPiFimRequest *req) {
    if (!req) return;
    memset(req, 0, sizeof(*req));
    req->order   = TRIPI_FIM_ORDER_DEFAULT;
    req->add_bos = -1;
}

void tripi_fim_request_free(TriPiFimRequest *req) {
    if (!req) return;
    free(req->_owned_prefix);
    free(req->_owned_suffix);
    free(req->_owned_extras);
    if (req->_owned_extra_bufs) {
        for (size_t i = 0u; i < req->_n_owned_extra_bufs; i++) {
            free(req->_owned_extra_bufs[i]);
        }
        free(req->_owned_extra_bufs);
    }
    memset(req, 0, sizeof(*req));
}

void tripi_fim_prepared_free(TriPiFimPrepared *prep) {
    if (!prep) return;
    free(prep->prompt_ids);
    memset(prep, 0, sizeof(*prep));
}

int tripi_fim_build(
    const TriPiTokenizer *tok,
    const TriPiFimPolicy *policy,
    const TriPiFimRequest *req,
    TriPiFimPrepared *out,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_http_status) *out_http_status = 400;
    if (out) memset(out, 0, sizeof(*out));
    if (!tok || !policy || !req || !out) {
        fim_set_err(err_buf, err_cap, "invalid arguments to tripi_fim_build");
        return -1;
    }
    if (!policy->supported || policy->prefix_id < 0 || policy->suffix_id < 0 || policy->middle_id < 0) {
        fim_set_err(err_buf, err_cap, "model does not support FIM (missing validated sentinel IDs)");
        return -1;
    }
    if ((req->prefix_len > 0u && !req->prefix) || (req->suffix_len > 0u && !req->suffix)) {
        fim_set_err(err_buf, err_cap, "NULL FIM prefix/suffix with non-zero length");
        return -1;
    }
    if (has_embedded_nul(req->prefix, req->prefix_len) ||
        has_embedded_nul(req->suffix, req->suffix_len)) {
        fim_set_err(err_buf, err_cap, "FIM prefix/suffix must not contain embedded NUL bytes");
        return -1;
    }
    if (req->n_extra_files > TRIPI_FIM_MAX_EXTRA_FILES) {
        fim_set_err(err_buf, err_cap, "too many FIM input_extra files (max %u)", TRIPI_FIM_MAX_EXTRA_FILES);
        return -1;
    }
    if (req->n_extra_files > 0u && !req->extra_files) {
        fim_set_err(err_buf, err_cap, "NULL FIM extra_files with non-zero count");
        return -1;
    }

    TriPiFimOrder order = (req->order == TRIPI_FIM_ORDER_DEFAULT) ? policy->default_order : req->order;
    if (order != TRIPI_FIM_ORDER_PSM &&
        order != TRIPI_FIM_ORDER_SPM &&
        order != TRIPI_FIM_ORDER_SPM_CODELLAMA) {
        fim_set_err(err_buf, err_cap, "invalid FIM ordering mode");
        return -1;
    }

    bool use_bos = (req->add_bos < 0) ? policy->default_add_bos : (req->add_bos != 0);
    if (use_bos && policy->bos_id < 0) use_bos = false;

    FimIdVec vec = { NULL, 0, 0, false };
    int32_t n_bos = 0, n_pre = 0, n_suf = 0, n_extra = 0, n_sent = 0;
    int32_t pre_pos = -1, suf_pos = -1, mid_pos = -1;
    bool col_det = false, col_neut = false;

    if (use_bos) {
        fim_vec_push(&vec, policy->bos_id);
        n_bos = 1;
    }

    /* Optional cross-file context chunks (llama-server /infill input_extra) */
    for (size_t i = 0u; i < req->n_extra_files; i++) {
        const TriPiFimExtraFile *ef = &req->extra_files[i];
        if (policy->file_sep_id >= 0) {
            fim_vec_push(&vec, policy->file_sep_id);
            n_sent++;
        }
        if (ef->filename && ef->filename_len > 0u) {
            int32_t added = 0;
            if (fim_encode_user_span(tok, policy, ef->filename, ef->filename_len,
                                     &vec, &added, &col_det, &col_neut) != 0) {
                free(vec.data);
                fim_set_err(err_buf, err_cap, "failed to encode FIM extra filename");
                return -1;
            }
            n_extra += added;
            int32_t nl_added = 0;
            if (fim_encode_user_span(tok, policy, "\n", 1u, &vec, &nl_added, &col_det, &col_neut) != 0) {
                free(vec.data);
                return -1;
            }
            n_extra += nl_added;
        }
        if (ef->text && ef->text_len > 0u) {
            int32_t added = 0;
            if (fim_encode_user_span(tok, policy, ef->text, ef->text_len,
                                     &vec, &added, &col_det, &col_neut) != 0) {
                free(vec.data);
                fim_set_err(err_buf, err_cap, "failed to encode FIM extra file text");
                return -1;
            }
            n_extra += added;
        }
    }

    if (order == TRIPI_FIM_ORDER_PSM) {
        /* [BOS?] <PRE> prefix <SUF> suffix <MID> */
        pre_pos = vec.len;
        fim_vec_push(&vec, policy->prefix_id);
        n_sent++;
        if (fim_encode_user_span(tok, policy, req->prefix, req->prefix_len,
                                 &vec, &n_pre, &col_det, &col_neut) != 0) {
            free(vec.data);
            fim_set_err(err_buf, err_cap, "failed to encode FIM prefix");
            return -1;
        }
        suf_pos = vec.len;
        fim_vec_push(&vec, policy->suffix_id);
        n_sent++;
        if (fim_encode_user_span(tok, policy, req->suffix, req->suffix_len,
                                 &vec, &n_suf, &col_det, &col_neut) != 0) {
            free(vec.data);
            fim_set_err(err_buf, err_cap, "failed to encode FIM suffix");
            return -1;
        }
        mid_pos = vec.len;
        fim_vec_push(&vec, policy->middle_id);
        n_sent++;
    } else if (order == TRIPI_FIM_ORDER_SPM) {
        /* [BOS?] <SUF> suffix <PRE> prefix <MID> (llama.cpp spm_infill) */
        suf_pos = vec.len;
        fim_vec_push(&vec, policy->suffix_id);
        n_sent++;
        if (fim_encode_user_span(tok, policy, req->suffix, req->suffix_len,
                                 &vec, &n_suf, &col_det, &col_neut) != 0) {
            free(vec.data);
            fim_set_err(err_buf, err_cap, "failed to encode FIM suffix");
            return -1;
        }
        pre_pos = vec.len;
        fim_vec_push(&vec, policy->prefix_id);
        n_sent++;
        if (fim_encode_user_span(tok, policy, req->prefix, req->prefix_len,
                                 &vec, &n_pre, &col_det, &col_neut) != 0) {
            free(vec.data);
            fim_set_err(err_buf, err_cap, "failed to encode FIM prefix");
            return -1;
        }
        mid_pos = vec.len;
        fim_vec_push(&vec, policy->middle_id);
        n_sent++;
    } else {
        /* TRIPI_FIM_ORDER_SPM_CODELLAMA: [BOS?] <PRE> <SUF> suffix <MID> prefix */
        pre_pos = vec.len;
        fim_vec_push(&vec, policy->prefix_id);
        n_sent++;
        suf_pos = vec.len;
        fim_vec_push(&vec, policy->suffix_id);
        n_sent++;
        if (fim_encode_user_span(tok, policy, req->suffix, req->suffix_len,
                                 &vec, &n_suf, &col_det, &col_neut) != 0) {
            free(vec.data);
            fim_set_err(err_buf, err_cap, "failed to encode FIM suffix");
            return -1;
        }
        mid_pos = vec.len;
        fim_vec_push(&vec, policy->middle_id);
        n_sent++;
        if (fim_encode_user_span(tok, policy, req->prefix, req->prefix_len,
                                 &vec, &n_pre, &col_det, &col_neut) != 0) {
            free(vec.data);
            fim_set_err(err_buf, err_cap, "failed to encode FIM prefix");
            return -1;
        }
    }

    if (vec.oom) {
        free(vec.data);
        if (out_http_status) *out_http_status = 500;
        fim_set_err(err_buf, err_cap, "OOM building FIM prompt tokens");
        return -1;
    }

    if (req->max_prompt_toks > 0 && vec.len > req->max_prompt_toks) {
        int32_t got = vec.len;
        free(vec.data);
        fim_set_err(err_buf, err_cap,
                    "FIM prompt length (%d tokens) exceeds context budget (%d)",
                    got, req->max_prompt_toks);
        return -1;
    }

    out->family                         = policy->family;
    out->order_used                     = order;
    out->prompt_ids                     = vec.data;
    out->n_prompt                       = vec.len;
    out->n_bos_tokens                   = n_bos;
    out->n_prefix_tokens                = n_pre;
    out->n_suffix_tokens                = n_suf;
    out->n_extra_tokens                 = n_extra;
    out->n_sentinel_tokens              = n_sent;
    out->prefix_sentinel_pos            = pre_pos;
    out->suffix_sentinel_pos            = suf_pos;
    out->middle_sentinel_pos            = mid_pos;
    out->sentinel_collision_detected    = col_det;
    out->sentinel_collision_neutralized = col_neut;
    out->n_stops                        = policy->n_stop_strings;
    for (size_t i = 0u; i < policy->n_stop_strings; i++) {
        snprintf(out->stop_strings[i], TRIPI_FIM_MAX_SENTINEL_LEN, "%s", policy->stop_strings[i]);
        out->stop_ptrs[i] = out->stop_strings[i];
    }
    out->n_stop_token_ids = policy->n_stop_token_ids;
    for (size_t i = 0u; i < policy->n_stop_token_ids; i++) {
        out->stop_token_ids[i] = policy->stop_token_ids[i];
    }

    if (out_http_status) *out_http_status = 200;
    return 0;
}

int tripi_fim_from_cli_suffix(
    const char *prompt,
    const char *suffix,
    TriPiFimOrder order,
    TriPiFimRequest *out_req,
    char *err_buf,
    size_t err_cap
) {
    if (!out_req || !suffix) {
        fim_set_err(err_buf, err_cap, "--suffix requires a non-NULL suffix string");
        return -1;
    }
    tripi_fim_request_init(out_req);
    const char *pre = prompt ? prompt : "";
    out_req->_owned_prefix = dup_cstr(pre);
    out_req->_owned_suffix = dup_cstr(suffix);
    if (!out_req->_owned_prefix || !out_req->_owned_suffix) {
        tripi_fim_request_free(out_req);
        fim_set_err(err_buf, err_cap, "OOM copying CLI FIM prefix/suffix");
        return -1;
    }
    out_req->prefix     = out_req->_owned_prefix;
    out_req->prefix_len = strlen(out_req->_owned_prefix);
    out_req->suffix     = out_req->_owned_suffix;
    out_req->suffix_len = strlen(out_req->_owned_suffix);
    out_req->order      = order;
    return 0;
}

int tripi_fim_from_openai_completion_json(
    const TriPiJson *j,
    TriPiFimRequest *out_req,
    bool *out_has_fim,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_has_fim) *out_has_fim = false;
    if (out_http_status) *out_http_status = 400;
    if (!j || j->type != TRIPI_JSON_OBJECT || !out_req) {
        fim_set_err(err_buf, err_cap, "invalid completion request object");
        return -1;
    }
    tripi_fim_request_init(out_req);

    const TriPiJson *jsuf = tripi_json_get(j, "suffix");
    if (!jsuf || jsuf->type == TRIPI_JSON_NULL) {
        if (out_http_status) *out_http_status = 200;
        return 0;
    }
    if (jsuf->type != TRIPI_JSON_STRING) {
        fim_set_err(err_buf, err_cap, "completion 'suffix' must be a string");
        return -1;
    }
    if (tripi_json_str_has_nul(jsuf)) {
        fim_set_err(err_buf, err_cap, "completion 'suffix' must not contain embedded NUL bytes");
        return -1;
    }

    const TriPiJson *jpre = tripi_json_get(j, "prompt");
    const char *pre_s = "";
    size_t pre_len = 0u;
    if (jpre && jpre->type != TRIPI_JSON_NULL) {
        if (jpre->type != TRIPI_JSON_STRING) {
            fim_set_err(err_buf, err_cap, "completion 'prompt' must be a string when 'suffix' is used");
            return -1;
        }
        if (tripi_json_str_has_nul(jpre)) {
            fim_set_err(err_buf, err_cap, "completion 'prompt' must not contain embedded NUL bytes");
            return -1;
        }
        pre_s   = jpre->v.str.s;
        pre_len = jpre->v.str.len;
    }

    out_req->_owned_prefix = dup_str_n(pre_s, pre_len);
    out_req->_owned_suffix = dup_str_n(jsuf->v.str.s, jsuf->v.str.len);
    if (!out_req->_owned_prefix || !out_req->_owned_suffix) {
        tripi_fim_request_free(out_req);
        if (out_http_status) *out_http_status = 500;
        fim_set_err(err_buf, err_cap, "OOM copying OpenAI FIM fields");
        return -1;
    }
    out_req->prefix     = out_req->_owned_prefix;
    out_req->prefix_len = pre_len;
    out_req->suffix     = out_req->_owned_suffix;
    out_req->suffix_len = jsuf->v.str.len;
    out_req->order      = TRIPI_FIM_ORDER_DEFAULT;

    if (out_has_fim) *out_has_fim = true;
    if (out_http_status) *out_http_status = 200;
    return 0;
}

int tripi_fim_from_infill_json(
    const TriPiJson *j,
    TriPiFimRequest *out_req,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
) {
    if (out_http_status) *out_http_status = 400;
    if (!j || j->type != TRIPI_JSON_OBJECT || !out_req) {
        fim_set_err(err_buf, err_cap, "/infill body must be a JSON object");
        return -1;
    }
    tripi_fim_request_init(out_req);

    const TriPiJson *jpre = tripi_json_get(j, "input_prefix");
    const TriPiJson *jsuf = tripi_json_get(j, "input_suffix");
    const TriPiJson *jprompt = tripi_json_get(j, "prompt");
    if (!jpre || jpre->type != TRIPI_JSON_STRING) {
        fim_set_err(err_buf, err_cap, "/infill requires string field 'input_prefix'");
        return -1;
    }
    if (!jsuf || jsuf->type != TRIPI_JSON_STRING) {
        fim_set_err(err_buf, err_cap, "/infill requires string field 'input_suffix'");
        return -1;
    }
    if (tripi_json_str_has_nul(jpre) || tripi_json_str_has_nul(jsuf)) {
        fim_set_err(err_buf, err_cap, "/infill prefix/suffix must not contain embedded NUL bytes");
        return -1;
    }

    size_t extra_prompt_len = 0u;
    const char *extra_prompt = NULL;
    if (jprompt && jprompt->type != TRIPI_JSON_NULL) {
        if (jprompt->type != TRIPI_JSON_STRING || tripi_json_str_has_nul(jprompt)) {
            fim_set_err(err_buf, err_cap, "/infill optional 'prompt' must be a valid string");
            return -1;
        }
        extra_prompt     = jprompt->v.str.s;
        extra_prompt_len = jprompt->v.str.len;
    }

    /* Optional llama-server `prompt` appends directly to `input_prefix` */
    size_t pre_total = jpre->v.str.len + extra_prompt_len;
    out_req->_owned_prefix = (char *)malloc(pre_total + 1u);
    out_req->_owned_suffix = dup_str_n(jsuf->v.str.s, jsuf->v.str.len);
    if (!out_req->_owned_prefix || !out_req->_owned_suffix) {
        tripi_fim_request_free(out_req);
        if (out_http_status) *out_http_status = 500;
        fim_set_err(err_buf, err_cap, "OOM copying /infill fields");
        return -1;
    }
    if (jpre->v.str.len > 0u) memcpy(out_req->_owned_prefix, jpre->v.str.s, jpre->v.str.len);
    if (extra_prompt_len > 0u) memcpy(out_req->_owned_prefix + jpre->v.str.len, extra_prompt, extra_prompt_len);
    out_req->_owned_prefix[pre_total] = '\0';

    out_req->prefix     = out_req->_owned_prefix;
    out_req->prefix_len = pre_total;
    out_req->suffix     = out_req->_owned_suffix;
    out_req->suffix_len = jsuf->v.str.len;

    const TriPiJson *jspm = tripi_json_get(j, "spm_infill");
    if (jspm) {
        if (jspm->type != TRIPI_JSON_BOOL) {
            tripi_fim_request_free(out_req);
            fim_set_err(err_buf, err_cap, "/infill 'spm_infill' must be boolean");
            return -1;
        }
        out_req->order = jspm->v.b ? TRIPI_FIM_ORDER_SPM : TRIPI_FIM_ORDER_PSM;
    }

    const TriPiJson *jex = tripi_json_get(j, "input_extra");
    if (jex && jex->type != TRIPI_JSON_NULL) {
        if (jex->type != TRIPI_JSON_ARRAY || jex->v.arr.len > TRIPI_FIM_MAX_EXTRA_FILES) {
            tripi_fim_request_free(out_req);
            fim_set_err(err_buf, err_cap, "/infill 'input_extra' must be an array of at most %u objects",
                        TRIPI_FIM_MAX_EXTRA_FILES);
            return -1;
        }
        size_t nex = jex->v.arr.len;
        if (nex > 0u) {
            out_req->_owned_extras = (TriPiFimExtraFile *)calloc(nex, sizeof(TriPiFimExtraFile));
            out_req->_owned_extra_bufs = (char **)calloc(nex * 2u, sizeof(char *));
            if (!out_req->_owned_extras || !out_req->_owned_extra_bufs) {
                tripi_fim_request_free(out_req);
                if (out_http_status) *out_http_status = 500;
                fim_set_err(err_buf, err_cap, "OOM copying /infill input_extra");
                return -1;
            }
            out_req->_n_owned_extra_bufs = nex * 2u;
            for (size_t i = 0u; i < nex; i++) {
                const TriPiJson *item = jex->v.arr.items[i];
                if (!item || item->type != TRIPI_JSON_OBJECT) {
                    tripi_fim_request_free(out_req);
                    fim_set_err(err_buf, err_cap, "/infill input_extra[%zu] must be an object", i);
                    return -1;
                }
                const TriPiJson *jf = tripi_json_get(item, "filename");
                const TriPiJson *jt = tripi_json_get(item, "text");
                if (!jf || jf->type != TRIPI_JSON_STRING || tripi_json_str_has_nul(jf) ||
                    !jt || jt->type != TRIPI_JSON_STRING || tripi_json_str_has_nul(jt)) {
                    tripi_fim_request_free(out_req);
                    fim_set_err(err_buf, err_cap,
                                "/infill input_extra[%zu] requires valid string 'filename' and 'text'", i);
                    return -1;
                }
                char *fdup = dup_str_n(jf->v.str.s, jf->v.str.len);
                char *tdup = dup_str_n(jt->v.str.s, jt->v.str.len);
                if (!fdup || !tdup) {
                    free(fdup);
                    free(tdup);
                    tripi_fim_request_free(out_req);
                    if (out_http_status) *out_http_status = 500;
                    fim_set_err(err_buf, err_cap, "OOM copying /infill extra entry");
                    return -1;
                }
                out_req->_owned_extra_bufs[i * 2u]      = fdup;
                out_req->_owned_extra_bufs[i * 2u + 1u] = tdup;
                out_req->_owned_extras[i].filename      = fdup;
                out_req->_owned_extras[i].filename_len  = jf->v.str.len;
                out_req->_owned_extras[i].text          = tdup;
                out_req->_owned_extras[i].text_len      = jt->v.str.len;
            }
            out_req->extra_files   = out_req->_owned_extras;
            out_req->n_extra_files = nex;
        }
    }

    if (out_http_status) *out_http_status = 200;
    return 0;
}

int tripi_fim_format_infill_response(
    const char *model_id,
    const char *content,
    size_t content_len,
    int32_t tokens_evaluated,
    int32_t tokens_predicted,
    bool stopped,
    bool truncated,
    const char *stopping_word_opt,
    TriPiJsonBuf *jb
) {
    if (!jb) return -1;
    tripi_jb_puts(jb, "{\"content\":");
    tripi_jb_str(jb, content ? content : "", content ? content_len : 0u);
    tripi_jb_puts(jb, ",\"model\":");
    tripi_jb_cstr(jb, model_id ? model_id : "");
    tripi_jb_printf(jb,
                    ",\"stop\":%s,\"truncated\":%s,"
                    "\"tokens_evaluated\":%d,\"tokens_predicted\":%d,\"stopping_word\":",
                    stopped ? "true" : "false",
                    truncated ? "true" : "false",
                    tokens_evaluated,
                    tokens_predicted);
    tripi_jb_cstr(jb, stopping_word_opt ? stopping_word_opt : "");
    tripi_jb_putc(jb, '}');
    return jb->buf ? 0 : -1;
}

/* ============================================================================
 * 4. Context Overflow Policies (Reject Default, Truncate, Summarize, Shift)
 * ============================================================================ */

void tripi_ctx_policy_default(TriPiContextPolicy *p, int32_t tmax) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->mode                  = TRIPI_CTX_OVERFLOW_REJECT;
    p->tmax                  = tmax;
    p->effective_window      = 0;
    p->output_reserve_tokens = 128;
    p->keep_recent_messages  = 1;
    p->summary_max_tokens    = TRIPI_CTX_DEFAULT_SUMMARY_MAX_TOKS;
    p->summarization_depth   = 0u;
    p->shift_keep_sinks      = 4;
    p->shift_keep_recent     = 0;
}

const char *tripi_ctx_overflow_mode_name(TriPiContextOverflowMode mode) {
    switch (mode) {
        case TRIPI_CTX_OVERFLOW_REJECT:    return "reject";
        case TRIPI_CTX_OVERFLOW_TRUNCATE:  return "truncate";
        case TRIPI_CTX_OVERFLOW_SUMMARIZE: return "summarize";
        case TRIPI_CTX_OVERFLOW_SHIFT:     return "shift";
        default:                           return "unknown";
    }
}

int tripi_ctx_overflow_mode_parse(const char *s, TriPiContextOverflowMode *out) {
    if (!s || !s[0] || !out) return -1;
    if (strcasecmp(s, "reject") == 0 || strcasecmp(s, "error") == 0) {
        *out = TRIPI_CTX_OVERFLOW_REJECT;
        return 0;
    }
    if (strcasecmp(s, "truncate") == 0) {
        *out = TRIPI_CTX_OVERFLOW_TRUNCATE;
        return 0;
    }
    if (strcasecmp(s, "summarize") == 0) {
        *out = TRIPI_CTX_OVERFLOW_SUMMARIZE;
        return 0;
    }
    if (strcasecmp(s, "shift") == 0) {
        *out = TRIPI_CTX_OVERFLOW_SHIFT;
        return 0;
    }
    return -1;
}

int tripi_ctx_overflow_resolve_mode(
    const char *cli_opt,
    const char *cfg_opt,
    const char *env_opt,
    TriPiContextOverflowMode *out_mode
) {
    if (!out_mode) return -1;
    if (cli_opt && cli_opt[0]) return tripi_ctx_overflow_mode_parse(cli_opt, out_mode);
    if (cfg_opt && cfg_opt[0]) return tripi_ctx_overflow_mode_parse(cfg_opt, out_mode);
    if (env_opt && env_opt[0]) return tripi_ctx_overflow_mode_parse(env_opt, out_mode);
    *out_mode = TRIPI_CTX_OVERFLOW_REJECT;
    return 0;
}

void tripi_ctx_kv_layout_from_engine_info(const TriPiEngineInfo *info, TriPiCtxKvLayoutInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!info) return;
    out->family        = info->family;
    snprintf(out->arch, sizeof(out->arch), "%s", info->arch);
    out->has_recurrent = info->has_recurrent;
    out->has_loopres   = info->has_loopres;
    out->kv_window     = info->kv_window;
    out->tmax          = info->tmax;
    out->kv_type       = info->kv_type;
}

bool tripi_ctx_shift_is_layout_supported(
    const TriPiCtxKvLayoutInfo *layout,
    char *err_buf,
    size_t err_cap
) {
    if (!layout) {
        fim_set_err(err_buf, err_cap, "SHIFT policy requires a validated KV layout descriptor");
        return false;
    }
    if (layout->has_recurrent) {
        fim_set_err(err_buf, err_cap,
                    "SHIFT context policy rejected for arch '%s': recurrent state (GDN/ShortConv/Mamba) "
                    "cannot be heuristically shifted",
                    layout->arch[0] ? layout->arch : "unknown");
        return false;
    }
    if (layout->has_loopres) {
        fim_set_err(err_buf, err_cap,
                    "SHIFT context policy rejected for arch '%s': LoopRes recurrent pass layout unsupported",
                    layout->arch[0] ? layout->arch : "unknown");
        return false;
    }
    switch (layout->family) {
        case TRIPI_FAMILY_NEMOTRON_H:
            fim_set_err(err_buf, err_cap,
                        "SHIFT context policy rejected: Nemotron-H Mamba-2 SSM recurrent state cannot be shifted");
            return false;
        case TRIPI_FAMILY_QWEN4:
            fim_set_err(err_buf, err_cap,
                        "SHIFT context policy rejected: Qwen4 hybrid GDN/HC layout cannot be shifted");
            return false;
        case TRIPI_FAMILY_GEMMA4:
            fim_set_err(err_buf, err_cap,
                        "SHIFT context policy rejected: Gemma-4 hybrid SWA/global ring layout unsupported");
            return false;
        case TRIPI_FAMILY_FLUNG:
            fim_set_err(err_buf, err_cap,
                        "SHIFT context policy rejected: FLUNG diffusion layout is non-causal");
            return false;
        case TRIPI_FAMILY_PIXELLM:
            fim_set_err(err_buf, err_cap,
                        "SHIFT context policy rejected: PixelLM layout unsupported");
            return false;
        case TRIPI_FAMILY_DENSE:
        case TRIPI_FAMILY_MOE:
        case TRIPI_FAMILY_GPTOSS:
            break;
        default:
            fim_set_err(err_buf, err_cap, "SHIFT context policy rejected: unknown model family");
            return false;
    }
    /* Secondary arch-name safety net even if caller forgot to set has_recurrent */
    static const char *const k_recurrent_hints[] = {
        "gdn", "shortconv", "mamba", "nemotron", "qwen35", "qwen4", "lfm", "loopres", "ssm", "rwkv"
    };
    for (size_t i = 0u; i < sizeof(k_recurrent_hints) / sizeof(k_recurrent_hints[0]); i++) {
        if (ascii_contains_ci(layout->arch, k_recurrent_hints[i])) {
            fim_set_err(err_buf, err_cap,
                        "SHIFT context policy rejected for arch '%s': matches recurrent/hybrid family '%s'",
                        layout->arch, k_recurrent_hints[i]);
            return false;
        }
    }
    return true;
}

/* ---- Message cloning, JSON conversion & cleanup ---- */

static void ctx_msg_free_one(TriPiCtxMessage *m) {
    if (!m) return;
    free(m->role);
    free(m->content);
    free(m->name);
    free(m->tool_call_id);
    if (m->tool_call_ids) {
        for (size_t i = 0u; i < m->n_tool_call_ids; i++) free(m->tool_call_ids[i]);
        free(m->tool_call_ids);
    }
    free(m->tool_calls_json);
    memset(m, 0, sizeof(*m));
}

void tripi_ctx_messages_free(TriPiCtxMessage *msgs, size_t n_msgs) {
    if (!msgs) return;
    for (size_t i = 0u; i < n_msgs; i++) ctx_msg_free_one(&msgs[i]);
    free(msgs);
}

void tripi_ctx_policy_result_free(TriPiCtxPolicyResult *res) {
    if (!res) return;
    tripi_ctx_messages_free(res->out_msgs, res->n_out_msgs);
    free(res->out_tokens);
    memset(res, 0, sizeof(*res));
}

static int ctx_msg_clone(const TriPiCtxMessage *src, TriPiCtxMessage *dst) {
    memset(dst, 0, sizeof(*dst));
    dst->role = dup_cstr(src->role ? src->role : "");
    dst->content = dup_cstr(src->content ? src->content : "");
    if (!dst->role || !dst->content) goto oom;
    if (src->name) {
        dst->name = dup_cstr(src->name);
        if (!dst->name) goto oom;
    }
    if (src->tool_call_id) {
        dst->tool_call_id = dup_cstr(src->tool_call_id);
        if (!dst->tool_call_id) goto oom;
    }
    if (src->tool_calls_json) {
        dst->tool_calls_json = dup_cstr(src->tool_calls_json);
        if (!dst->tool_calls_json) goto oom;
    }
    if (src->n_tool_call_ids > 0u && src->tool_call_ids) {
        dst->tool_call_ids = (char **)calloc(src->n_tool_call_ids, sizeof(char *));
        if (!dst->tool_call_ids) goto oom;
        dst->n_tool_call_ids = src->n_tool_call_ids;
        for (size_t i = 0u; i < src->n_tool_call_ids; i++) {
            dst->tool_call_ids[i] = dup_cstr(src->tool_call_ids[i] ? src->tool_call_ids[i] : "");
            if (!dst->tool_call_ids[i]) goto oom;
        }
    }
    dst->is_summary = src->is_summary;
    dst->orig_index = src->orig_index;
    return 0;

oom:
    ctx_msg_free_one(dst);
    return -1;
}

int tripi_ctx_messages_from_json(
    const TriPiJson *jmsgs,
    TriPiCtxMessage **out_msgs,
    size_t *out_n_msgs,
    char *err_buf,
    size_t err_cap
) {
    if (!out_msgs || !out_n_msgs) return -1;
    *out_msgs   = NULL;
    *out_n_msgs = 0u;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) {
        fim_set_err(err_buf, err_cap, "messages must be a JSON array");
        return -1;
    }
    size_t n = jmsgs->v.arr.len;
    if (n == 0u) return 0;

    TriPiCtxMessage *arr = (TriPiCtxMessage *)calloc(n, sizeof(TriPiCtxMessage));
    if (!arr) {
        fim_set_err(err_buf, err_cap, "OOM allocating messages");
        return -1;
    }

    for (size_t i = 0u; i < n; i++) {
        const TriPiJson *jm = jmsgs->v.arr.items[i];
        if (!jm || jm->type != TRIPI_JSON_OBJECT) {
            fim_set_err(err_buf, err_cap, "messages[%zu] must be an object", i);
            tripi_ctx_messages_free(arr, n);
            return -1;
        }
        const TriPiJson *jrole = tripi_json_get(jm, "role");
        if (!jrole || jrole->type != TRIPI_JSON_STRING || jrole->v.str.len == 0u) {
            fim_set_err(err_buf, err_cap, "messages[%zu] requires non-empty string 'role'", i);
            tripi_ctx_messages_free(arr, n);
            return -1;
        }
        arr[i].role = dup_str_n(jrole->v.str.s, jrole->v.str.len);
        const TriPiJson *jcont = tripi_json_get(jm, "content");
        if (jcont && jcont->type == TRIPI_JSON_STRING) {
            arr[i].content = dup_str_n(jcont->v.str.s, jcont->v.str.len);
        } else {
            arr[i].content = dup_cstr("");
        }
        if (!arr[i].role || !arr[i].content) {
            fim_set_err(err_buf, err_cap, "OOM copying message fields");
            tripi_ctx_messages_free(arr, n);
            return -1;
        }
        const TriPiJson *jname = tripi_json_get(jm, "name");
        if (jname && jname->type == TRIPI_JSON_STRING) {
            arr[i].name = dup_str_n(jname->v.str.s, jname->v.str.len);
            if (!arr[i].name) { tripi_ctx_messages_free(arr, n); return -1; }
        }
        const TriPiJson *jtcid = tripi_json_get(jm, "tool_call_id");
        if (jtcid && jtcid->type == TRIPI_JSON_STRING) {
            arr[i].tool_call_id = dup_str_n(jtcid->v.str.s, jtcid->v.str.len);
            if (!arr[i].tool_call_id) { tripi_ctx_messages_free(arr, n); return -1; }
        }
        const TriPiJson *jtcs = tripi_json_get(jm, "tool_calls");
        if (jtcs && jtcs->type == TRIPI_JSON_ARRAY && jtcs->v.arr.len > 0u) {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 128u);
            tripi_jb_json(&jb, jtcs);
            arr[i].tool_calls_json = jb.buf; /* transfer ownership */
            arr[i].tool_call_ids   = (char **)calloc(jtcs->v.arr.len, sizeof(char *));
            if (!arr[i].tool_calls_json || !arr[i].tool_call_ids) {
                tripi_ctx_messages_free(arr, n);
                return -1;
            }
            arr[i].n_tool_call_ids = jtcs->v.arr.len;
            for (size_t k = 0u; k < jtcs->v.arr.len; k++) {
                const TriPiJson *tc = jtcs->v.arr.items[k];
                const char *id_s = (tc && tc->type == TRIPI_JSON_OBJECT)
                                 ? tripi_json_get_str(tc, "id", "")
                                 : "";
                arr[i].tool_call_ids[k] = dup_cstr(id_s);
                if (!arr[i].tool_call_ids[k]) { tripi_ctx_messages_free(arr, n); return -1; }
            }
        }
        arr[i].is_summary = (strstr(arr[i].content, TRIPI_CTX_SUMMARY_PROVENANCE_PREFIX) != NULL);
        arr[i].orig_index = (int32_t)i;
    }

    *out_msgs   = arr;
    *out_n_msgs = n;
    return 0;
}

int tripi_ctx_messages_to_json(
    const TriPiCtxMessage *msgs,
    size_t n_msgs,
    TriPiJsonBuf *jb
) {
    if (!jb || (n_msgs > 0u && !msgs)) return -1;
    tripi_jb_putc(jb, '[');
    for (size_t i = 0u; i < n_msgs; i++) {
        const TriPiCtxMessage *m = &msgs[i];
        if (i > 0u) tripi_jb_putc(jb, ',');
        tripi_jb_puts(jb, "{\"role\":");
        tripi_jb_cstr(jb, m->role ? m->role : "");
        tripi_jb_puts(jb, ",\"content\":");
        tripi_jb_cstr(jb, m->content ? m->content : "");
        if (m->name && m->name[0]) {
            tripi_jb_puts(jb, ",\"name\":");
            tripi_jb_cstr(jb, m->name);
        }
        if (m->tool_call_id && m->tool_call_id[0]) {
            tripi_jb_puts(jb, ",\"tool_call_id\":");
            tripi_jb_cstr(jb, m->tool_call_id);
        }
        if (m->tool_calls_json && m->tool_calls_json[0]) {
            tripi_jb_puts(jb, ",\"tool_calls\":");
            tripi_jb_puts(jb, m->tool_calls_json);
        }
        tripi_jb_putc(jb, '}');
    }
    tripi_jb_putc(jb, ']');
    return jb->buf ? 0 : -1;
}

int32_t tripi_ctx_default_count_tokens(
    const TriPiCtxMessage *msgs,
    size_t n_msgs,
    void *tok_user
) {
    const TriPiTokenizer *tok = (const TriPiTokenizer *)tok_user;
    if (!tok) return -1;
    if (n_msgs == 0u) return 0;

    TriPiJsonBuf sb;
    tripi_jb_init(&sb, 256u);
    for (size_t i = 0u; i < n_msgs; i++) {
        const TriPiCtxMessage *m = &msgs[i];
        tripi_jb_puts(&sb, "<|im_start|>");
        tripi_jb_puts(&sb, m->role ? m->role : "user");
        tripi_jb_putc(&sb, '\n');
        if (m->content && m->content[0]) tripi_jb_puts(&sb, m->content);
        if (m->tool_calls_json && m->tool_calls_json[0]) {
            tripi_jb_putc(&sb, '\n');
            tripi_jb_puts(&sb, m->tool_calls_json);
        }
        if (m->tool_call_id && m->tool_call_id[0]) {
            tripi_jb_puts(&sb, " [call:");
            tripi_jb_puts(&sb, m->tool_call_id);
            tripi_jb_putc(&sb, ']');
        }
        tripi_jb_puts(&sb, "<|im_end|>\n");
    }
    tripi_jb_puts(&sb, "<|im_start|>assistant\n");
    if (!sb.buf) return -1;

    int32_t *ids = NULL;
    int32_t n = tripi_tok_encode(tok, sb.buf, sb.len, -1, true, &ids);
    tripi_jb_free(&sb);
    free(ids);
    return n;
}

/* ---- Atomic grouping helpers (System pinned; Assistant tool_calls + matching Tool results atomic) ---- */

static bool ctx_role_is_system(const char *role) {
    return (role && (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0));
}

static bool ctx_role_is_assistant(const char *role) {
    return (role && strcmp(role, "assistant") == 0);
}

static bool ctx_role_is_tool(const char *role) {
    return (role && strcmp(role, "tool") == 0);
}

static bool ctx_msg_has_tool_call_id(const TriPiCtxMessage *asst, const char *tcid) {
    if (!asst || !tcid || !tcid[0]) return false;
    for (size_t k = 0u; k < asst->n_tool_call_ids; k++) {
        if (asst->tool_call_ids[k] && strcmp(asst->tool_call_ids[k], tcid) == 0) {
            return true;
        }
    }
    return false;
}

typedef struct {
    size_t *indices;
    size_t  count;
    size_t  cap;
} CtxAtomicUnit;

static bool unit_push_idx(CtxAtomicUnit *u, size_t idx) {
    if (u->count >= u->cap) {
        size_t ncap = (u->cap == 0u) ? 4u : (u->cap * 2u);
        size_t *ni = (size_t *)realloc(u->indices, ncap * sizeof(size_t));
        if (!ni) return false;
        u->indices = ni;
        u->cap     = ncap;
    }
    u->indices[u->count++] = idx;
    return true;
}

static void units_free(CtxAtomicUnit *units, size_t n_units) {
    if (!units) return;
    for (size_t i = 0u; i < n_units; i++) free(units[i].indices);
    free(units);
}

/* Partition messages into pinned system indices + ordered non-system atomic units. */
static int build_atomic_units(
    const TriPiCtxMessage *msgs,
    size_t n_msgs,
    size_t **out_sys_idx,
    size_t *out_n_sys,
    CtxAtomicUnit **out_units,
    size_t *out_n_units
) {
    *out_sys_idx = NULL;
    *out_n_sys   = 0u;
    *out_units   = NULL;
    *out_n_units = 0u;
    if (n_msgs == 0u) return 0;

    bool *consumed = (bool *)calloc(n_msgs, sizeof(bool));
    size_t *sys_idx = (size_t *)calloc(n_msgs, sizeof(size_t));
    CtxAtomicUnit *units = (CtxAtomicUnit *)calloc(n_msgs, sizeof(CtxAtomicUnit));
    if (!consumed || !sys_idx || !units) {
        free(consumed); free(sys_idx); free(units);
        return -1;
    }

    size_t n_sys = 0u;
    size_t n_units = 0u;

    for (size_t i = 0u; i < n_msgs; i++) {
        if (ctx_role_is_system(msgs[i].role)) {
            sys_idx[n_sys++] = i;
            consumed[i] = true;
        }
    }

    for (size_t i = 0u; i < n_msgs; i++) {
        if (consumed[i]) continue;
        CtxAtomicUnit *u = &units[n_units];
        if (!unit_push_idx(u, i)) goto oom;
        consumed[i] = true;

        if (ctx_role_is_assistant(msgs[i].role) && msgs[i].n_tool_call_ids > 0u) {
            /* Bind ALL matching tool_result messages atomically with this assistant tool_call */
            for (size_t j = i + 1u; j < n_msgs; j++) {
                if (consumed[j]) continue;
                if (!ctx_role_is_tool(msgs[j].role)) continue;
                bool match = false;
                if (msgs[j].tool_call_id && msgs[j].tool_call_id[0]) {
                    match = ctx_msg_has_tool_call_id(&msgs[i], msgs[j].tool_call_id);
                } else if (j == u->indices[u->count - 1u] + 1u) {
                    /* Adjacent untagged tool result immediately following this tool-call block */
                    match = true;
                }
                if (match) {
                    if (!unit_push_idx(u, j)) goto oom;
                    consumed[j] = true;
                }
            }
        }
        n_units++;
    }

    free(consumed);
    *out_sys_idx = sys_idx;
    *out_n_sys   = n_sys;
    *out_units   = units;
    *out_n_units = n_units;
    return 0;

oom:
    free(consumed);
    free(sys_idx);
    units_free(units, n_msgs);
    return -1;
}

/* Assemble candidate message list in original order from included flags (+ optional summary msg). */
static int assemble_candidate_msgs(
    const TriPiCtxMessage *orig,
    size_t n_orig,
    const bool *keep_mask,
    const TriPiCtxMessage *summary_msg_opt,
    TriPiCtxMessage **out_arr,
    size_t *out_n
) {
    *out_arr = NULL;
    *out_n   = 0u;

    size_t cnt = summary_msg_opt ? 1u : 0u;
    for (size_t i = 0u; i < n_orig; i++) {
        if (keep_mask[i]) cnt++;
    }
    if (cnt == 0u) return 0;

    TriPiCtxMessage *arr = (TriPiCtxMessage *)calloc(cnt, sizeof(TriPiCtxMessage));
    if (!arr) return -1;

    size_t pos = 0u;
    bool summary_inserted = (summary_msg_opt == NULL);

    /* Insert leading system/developer messages first, then optional summary, then remaining kept */
    for (size_t i = 0u; i < n_orig; i++) {
        if (!keep_mask[i]) continue;
        if (!summary_inserted && !ctx_role_is_system(orig[i].role)) {
            if (ctx_msg_clone(summary_msg_opt, &arr[pos]) != 0) {
                tripi_ctx_messages_free(arr, cnt);
                return -1;
            }
            pos++;
            summary_inserted = true;
        }
        if (ctx_msg_clone(&orig[i], &arr[pos]) != 0) {
            tripi_ctx_messages_free(arr, cnt);
            return -1;
        }
        pos++;
    }
    if (!summary_inserted) {
        if (ctx_msg_clone(summary_msg_opt, &arr[pos]) != 0) {
            tripi_ctx_messages_free(arr, cnt);
            return -1;
        }
        pos++;
    }

    *out_arr = arr;
    *out_n   = pos;
    return 0;
}

static int32_t resolve_effective_limit(const TriPiContextPolicy *policy) {
    if (!policy || policy->tmax <= 0) return -1;
    if (policy->effective_window > 0 && policy->effective_window < policy->tmax) {
        return policy->effective_window;
    }
    return policy->tmax;
}

TriPiCtxPolicyStatus tripi_ctx_apply_message_policy(
    const TriPiContextPolicy *policy,
    const TriPiCtxMessage *msgs,
    size_t n_msgs,
    TriPiCtxCountTokensFn count_fn,
    void *count_user,
    TriPiCtxSummarizeFn summarize_fn_opt,
    void *summarize_user_opt,
    TriPiCtxPolicyResult *out
) {
    if (!out) return TRIPI_CTX_ERR_INVALID_ARGS;
    memset(out, 0, sizeof(*out));
    out->http_status = 400;

    if (!policy || !count_fn || (n_msgs > 0u && !msgs)) {
        out->status = TRIPI_CTX_ERR_INVALID_ARGS;
        snprintf(out->detail, sizeof(out->detail), "invalid policy, messages, or token counter");
        return out->status;
    }
    out->mode_used         = policy->mode;
    out->original_messages = n_msgs;

    if (policy->mode == TRIPI_CTX_OVERFLOW_SHIFT) {
        out->status = TRIPI_CTX_ERR_INVALID_ARGS;
        snprintf(out->detail, sizeof(out->detail),
                 "SHIFT policy operates on validated positional token layouts via tripi_ctx_apply_token_shift_policy()");
        return out->status;
    }

    int32_t limit = resolve_effective_limit(policy);
    int32_t reserve = policy->output_reserve_tokens;
    if (limit <= 0 || reserve < 0 || reserve >= limit) {
        out->status          = TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET;
        out->effective_limit = limit;
        out->output_reserve_tokens = reserve;
        snprintf(out->detail, sizeof(out->detail),
                 "impossible context budget: output_reserve (%d) >= effective_limit (%d)",
                 reserve, limit);
        return out->status;
    }
    int32_t prompt_budget = limit - reserve;
    out->effective_limit       = limit;
    out->output_reserve_tokens = reserve;

    /* Strict non-recursion guard checked upfront for SUMMARIZE */
    if (policy->mode == TRIPI_CTX_OVERFLOW_SUMMARIZE) {
        if (policy->summarization_depth >= TRIPI_CTX_MAX_SUMMARIZATION_DEPTH) {
            out->status = TRIPI_CTX_ERR_RECURSIVE_SUMMARY;
            snprintf(out->detail, sizeof(out->detail),
                     "recursive summarization refused: summarization_depth=%u >= max=%u",
                     policy->summarization_depth, TRIPI_CTX_MAX_SUMMARIZATION_DEPTH);
            return out->status;
        }
        if (!summarize_fn_opt) {
            out->status = TRIPI_CTX_ERR_INVALID_ARGS;
            snprintf(out->detail, sizeof(out->detail),
                     "SUMMARIZE policy requires a non-NULL summarizer callback");
            return out->status;
        }
    }

    /* Partition system vs atomic non-system units */
    size_t *sys_idx = NULL;
    size_t n_sys = 0u;
    CtxAtomicUnit *units = NULL;
    size_t n_units = 0u;
    if (build_atomic_units(msgs, n_msgs, &sys_idx, &n_sys, &units, &n_units) != 0) {
        out->status      = TRIPI_CTX_ERR_OOM;
        out->http_status = 500;
        snprintf(out->detail, sizeof(out->detail), "OOM partitioning conversation units");
        return out->status;
    }

    /* Count pinned system tokens BEFORE submit / drop / summarize */
    int32_t sys_toks = 0;
    if (n_sys > 0u) {
        TriPiCtxMessage *sys_arr = (TriPiCtxMessage *)calloc(n_sys, sizeof(TriPiCtxMessage));
        if (!sys_arr) {
            free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }
        for (size_t i = 0u; i < n_sys; i++) {
            if (ctx_msg_clone(&msgs[sys_idx[i]], &sys_arr[i]) != 0) {
                tripi_ctx_messages_free(sys_arr, n_sys);
                free(sys_idx); units_free(units, n_units);
                out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
                return out->status;
            }
        }
        sys_toks = count_fn(sys_arr, n_sys, count_user);
        tripi_ctx_messages_free(sys_arr, n_sys);
        if (sys_toks < 0) {
            free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_INVALID_ARGS;
            snprintf(out->detail, sizeof(out->detail), "token counter failed on system messages");
            return out->status;
        }
    }
    out->system_tokens = sys_toks;

    int32_t orig_toks = count_fn(msgs, n_msgs, count_user);
    if (orig_toks < 0) {
        free(sys_idx); units_free(units, n_units);
        out->status = TRIPI_CTX_ERR_INVALID_ARGS;
        snprintf(out->detail, sizeof(out->detail), "token counter failed on input messages");
        return out->status;
    }
    out->original_prompt_tokens = orig_toks;

    /* Pre-submit impossible-budget check: system + output_reserve > limit */
    if (sys_toks + reserve > limit) {
        free(sys_idx); units_free(units, n_units);
        out->status = TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET;
        snprintf(out->detail, sizeof(out->detail),
                 "impossible budget: system_tokens (%d) + output_reserve (%d) > limit (%d)",
                 sys_toks, reserve, limit);
        return out->status;
    }

    /* Fast path: fits without overflow */
    if (orig_toks <= prompt_budget) {
        bool *all_keep = (bool *)malloc((n_msgs > 0u ? n_msgs : 1u) * sizeof(bool));
        if (!all_keep) {
            free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }
        for (size_t i = 0u; i < n_msgs; i++) all_keep[i] = true;
        int rc = assemble_candidate_msgs(msgs, n_msgs, all_keep, NULL, &out->out_msgs, &out->n_out_msgs);
        free(all_keep);
        free(sys_idx);
        units_free(units, n_units);
        if (rc != 0) {
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }
        out->status                          = TRIPI_CTX_OK;
        out->http_status                     = 200;
        out->modified                        = false;
        out->invalidate_checkpoints          = false;
        out->disable_prefix_reuse            = false;
        out->final_prompt_tokens             = orig_toks;
        out->final_messages                  = out->n_out_msgs;
        out->total_accounting_prompt_tokens  = orig_toks;
        return TRIPI_CTX_OK;
    }

    /* Overflow detected! Default REJECT mode returns 400 immediately */
    if (policy->mode == TRIPI_CTX_OVERFLOW_REJECT) {
        free(sys_idx);
        units_free(units, n_units);
        out->status = TRIPI_CTX_ERR_OVERFLOW;
        snprintf(out->detail, sizeof(out->detail),
                 "context overflow: prompt (%d) + output_reserve (%d) > limit (%d) (policy=reject)",
                 orig_toks, reserve, limit);
        return out->status;
    }

    size_t min_keep_units = (policy->keep_recent_messages > 0) ? (size_t)policy->keep_recent_messages : 1u;
    if (min_keep_units > n_units) min_keep_units = n_units;
    size_t max_droppable_units = (n_units > min_keep_units) ? (n_units - min_keep_units) : 0u;

    /* ---- Opt-In TRUNCATE Policy ---- */
    if (policy->mode == TRIPI_CTX_OVERFLOW_TRUNCATE) {
        bool *keep_mask = (bool *)calloc(n_msgs > 0u ? n_msgs : 1u, sizeof(bool));
        if (!keep_mask) {
            free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }

        size_t dropped_units = 0u;
        TriPiCtxMessage *best_msgs = NULL;
        size_t best_n = 0u;
        int32_t best_toks = -1;
        bool fitted = false;

        for (size_t drop_u = 1u; drop_u <= max_droppable_units; drop_u++) {
            memset(keep_mask, 0, n_msgs * sizeof(bool));
            for (size_t s = 0u; s < n_sys; s++) keep_mask[sys_idx[s]] = true;
            for (size_t u = drop_u; u < n_units; u++) {
                for (size_t k = 0u; k < units[u].count; k++) {
                    keep_mask[units[u].indices[k]] = true;
                }
            }
            TriPiCtxMessage *cand = NULL;
            size_t n_cand = 0u;
            if (assemble_candidate_msgs(msgs, n_msgs, keep_mask, NULL, &cand, &n_cand) != 0) {
                free(keep_mask); free(sys_idx); units_free(units, n_units);
                out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
                return out->status;
            }
            int32_t ctoks = count_fn(cand, n_cand, count_user);
            if (ctoks < 0) {
                tripi_ctx_messages_free(cand, n_cand);
                free(keep_mask); free(sys_idx); units_free(units, n_units);
                out->status = TRIPI_CTX_ERR_INVALID_ARGS;
                snprintf(out->detail, sizeof(out->detail), "token counter failed during truncation");
                return out->status;
            }
            if (ctoks <= prompt_budget) {
                best_msgs     = cand;
                best_n        = n_cand;
                best_toks     = ctoks;
                dropped_units = drop_u;
                fitted        = true;
                break;
            }
            tripi_ctx_messages_free(cand, n_cand);
        }

        if (!fitted) {
            free(keep_mask);
            free(sys_idx);
            units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET;
            snprintf(out->detail, sizeof(out->detail),
                     "impossible budget after preserving system (%d tok) + trailing %zu atomic unit(s) "
                     "+ output_reserve (%d) > limit (%d)",
                     sys_toks, min_keep_units, reserve, limit);
            return out->status;
        }

        /* Compute standalone omitted token count for reporting */
        size_t n_omit = 0u;
        for (size_t i = 0u; i < n_msgs; i++) {
            if (!keep_mask[i]) n_omit++;
        }
        int32_t omit_standalone = 0;
        if (n_omit > 0u) {
            bool *omit_mask = (bool *)calloc(n_msgs, sizeof(bool));
            if (omit_mask) {
                for (size_t i = 0u; i < n_msgs; i++) omit_mask[i] = !keep_mask[i];
                TriPiCtxMessage *om_arr = NULL;
                size_t om_n = 0u;
                if (assemble_candidate_msgs(msgs, n_msgs, omit_mask, NULL, &om_arr, &om_n) == 0) {
                    int32_t ot = count_fn(om_arr, om_n, count_user);
                    if (ot > 0) omit_standalone = ot;
                    tripi_ctx_messages_free(om_arr, om_n);
                }
                free(omit_mask);
            }
        }

        free(keep_mask);
        free(sys_idx);
        units_free(units, n_units);

        out->status                         = TRIPI_CTX_OK;
        out->http_status                    = 200;
        out->modified                       = true;
        out->invalidate_checkpoints         = true;
        out->disable_prefix_reuse           = true;
        out->final_prompt_tokens            = best_toks;
        out->final_messages                 = best_n;
        out->omitted_messages               = n_omit;
        out->omitted_atomic_groups          = dropped_units;
        out->omitted_tokens                 = (orig_toks > best_toks) ? (orig_toks - best_toks) : 0;
        out->omitted_standalone_tokens      = omit_standalone;
        out->total_accounting_prompt_tokens = best_toks;
        out->out_msgs                       = best_msgs;
        out->n_out_msgs                     = best_n;
        snprintf(out->detail, sizeof(out->detail),
                 "truncated %zu message(s) across %zu atomic group(s), saved %d tokens",
                 n_omit, dropped_units, out->omitted_tokens);
        return TRIPI_CTX_OK;
    }

    /* ---- Opt-In Bounded Non-Recursive SUMMARIZE Policy ---- */
    if (policy->mode == TRIPI_CTX_OVERFLOW_SUMMARIZE) {
        /* Scan ALL messages (including pinned system/developer summaries) so feeding an
         * already-summarized history back into SUMMARIZE NEVER stacks or loops recursively. */
        for (size_t i = 0u; i < n_msgs; i++) {
            if (msgs[i].is_summary ||
                (msgs[i].content && strstr(msgs[i].content, TRIPI_CTX_SUMMARY_PROVENANCE_PREFIX) != NULL)) {
                free(sys_idx);
                units_free(units, n_units);
                out->status = TRIPI_CTX_ERR_RECURSIVE_SUMMARY;
                snprintf(out->detail, sizeof(out->detail),
                         "recursive summarization refused: history already contains a context summary (msg %zu)",
                         i);
                return out->status;
            }
        }
        if (max_droppable_units == 0u) {
            free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET;
            snprintf(out->detail, sizeof(out->detail),
                     "impossible budget: no droppable history before protected turn (limit=%d, reserve=%d)",
                     limit, reserve);
            return out->status;
        }

        int32_t desired_sum_cap = (policy->summary_max_tokens > 0)
                                ? policy->summary_max_tokens
                                : TRIPI_CTX_DEFAULT_SUMMARY_MAX_TOKS;
        const int32_t k_prov_overhead = 24;

        bool *keep_mask = (bool *)calloc(n_msgs, sizeof(bool));
        if (!keep_mask) {
            free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }

        /* Find smallest prefix of droppable units whose replacement leaves room for summary */
        size_t chosen_drop_u = 0u;
        int32_t base_kept_toks = -1;
        for (size_t drop_u = 1u; drop_u <= max_droppable_units; drop_u++) {
            memset(keep_mask, 0, n_msgs * sizeof(bool));
            for (size_t s = 0u; s < n_sys; s++) keep_mask[sys_idx[s]] = true;
            for (size_t u = drop_u; u < n_units; u++) {
                for (size_t k = 0u; k < units[u].count; k++) {
                    keep_mask[units[u].indices[k]] = true;
                }
            }
            TriPiCtxMessage *cand = NULL;
            size_t n_cand = 0u;
            if (assemble_candidate_msgs(msgs, n_msgs, keep_mask, NULL, &cand, &n_cand) != 0) {
                free(keep_mask); free(sys_idx); units_free(units, n_units);
                out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
                return out->status;
            }
            int32_t ctoks = count_fn(cand, n_cand, count_user);
            tripi_ctx_messages_free(cand, n_cand);
            if (ctoks < 0) {
                free(keep_mask); free(sys_idx); units_free(units, n_units);
                out->status = TRIPI_CTX_ERR_INVALID_ARGS;
                return out->status;
            }
            if (ctoks + k_prov_overhead + 8 <= prompt_budget) {
                chosen_drop_u  = drop_u;
                base_kept_toks = ctoks;
                break;
            }
        }

        if (chosen_drop_u == 0u) {
            free(keep_mask); free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET;
            snprintf(out->detail, sizeof(out->detail),
                     "impossible budget for summarization: remaining kept messages + reserve exceed limit (%d)",
                     limit);
            return out->status;
        }

        /* Collect omitted messages and enforce NO recursive re-summarization of existing summaries */
        bool *omit_mask = (bool *)calloc(n_msgs, sizeof(bool));
        if (!omit_mask) {
            free(keep_mask); free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }
        size_t n_omit = 0u;
        for (size_t i = 0u; i < n_msgs; i++) {
            omit_mask[i] = !keep_mask[i];
            if (omit_mask[i]) {
                n_omit++;
                if (msgs[i].is_summary ||
                    (msgs[i].content && strstr(msgs[i].content, TRIPI_CTX_SUMMARY_PROVENANCE_PREFIX) != NULL)) {
                    free(omit_mask); free(keep_mask); free(sys_idx); units_free(units, n_units);
                    out->status = TRIPI_CTX_ERR_RECURSIVE_SUMMARY;
                    snprintf(out->detail, sizeof(out->detail),
                             "recursive summarization refused: omitted span already contains a context summary");
                    return out->status;
                }
            }
        }

        TriPiCtxMessage *omitted_arr = NULL;
        size_t omitted_n = 0u;
        if (assemble_candidate_msgs(msgs, n_msgs, omit_mask, NULL, &omitted_arr, &omitted_n) != 0) {
            free(omit_mask); free(keep_mask); free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }
        free(omit_mask);

        int32_t omit_standalone = count_fn(omitted_arr, omitted_n, count_user);
        if (omit_standalone < 0) omit_standalone = 0;

        int32_t avail_sum = prompt_budget - base_kept_toks - k_prov_overhead;
        int32_t eff_sum_cap = (desired_sum_cap < avail_sum) ? desired_sum_cap : avail_sum;
        if (eff_sum_cap < 1) {
            tripi_ctx_messages_free(omitted_arr, omitted_n);
            free(keep_mask); free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET;
            snprintf(out->detail, sizeof(out->detail),
                     "impossible budget: zero room left for bounded summary");
            return out->status;
        }

        size_t raw_cap = (size_t)eff_sum_cap * 16u + 512u;
        if (raw_cap > 65536u) raw_cap = 65536u;
        char *raw_sum = (char *)calloc(1u, raw_cap);
        if (!raw_sum) {
            tripi_ctx_messages_free(omitted_arr, omitted_n);
            free(keep_mask); free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }

        int32_t sum_in_toks = 0, sum_out_toks = 0;
        uint32_t next_depth = policy->summarization_depth + 1u; /* strictly 1 */
        int s_rc = summarize_fn_opt(omitted_arr, omitted_n, eff_sum_cap, next_depth,
                                    raw_sum, raw_cap, &sum_in_toks, &sum_out_toks,
                                    summarize_user_opt);
        tripi_ctx_messages_free(omitted_arr, omitted_n);
        if (s_rc != 0 || !raw_sum[0]) {
            free(raw_sum);
            free(keep_mask); free(sys_idx); units_free(units, n_units);
            out->status      = TRIPI_CTX_ERR_SUMMARIZER_FAILED;
            out->http_status = 500;
            snprintf(out->detail, sizeof(out->detail), "bounded summarization hook failed");
            return out->status;
        }
        if (sum_in_toks < 0) sum_in_toks = omit_standalone;
        if (sum_out_toks < 0) sum_out_toks = 0;

        char prov[160];
        snprintf(prov, sizeof(prov),
                 "%s v1 depth=%u omitted_messages=%zu omitted_tokens=%d]",
                 TRIPI_CTX_SUMMARY_PROVENANCE_PREFIX,
                 next_depth, n_omit, omit_standalone);

        size_t full_sum_len = strlen(prov) + 1u + strlen(raw_sum);
        char *full_sum = (char *)malloc(full_sum_len + 1u);
        if (!full_sum) {
            free(raw_sum);
            free(keep_mask); free(sys_idx); units_free(units, n_units);
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }
        snprintf(full_sum, full_sum_len + 1u, "%s\n%s", prov, raw_sum);
        free(raw_sum);

        TriPiCtxMessage sum_msg;
        memset(&sum_msg, 0, sizeof(sum_msg));
        sum_msg.role       = (char *)"system";
        sum_msg.content    = full_sum;
        sum_msg.is_summary = true;
        sum_msg.orig_index = -1;

        TriPiCtxMessage *final_arr = NULL;
        size_t final_n = 0u;
        int arc = assemble_candidate_msgs(msgs, n_msgs, keep_mask, &sum_msg, &final_arr, &final_n);
        int32_t sum_msg_toks = count_fn(&sum_msg, 1u, count_user);
        free(full_sum);
        free(keep_mask);
        free(sys_idx);
        units_free(units, n_units);
        if (arc != 0) {
            out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
            return out->status;
        }

        int32_t final_toks = count_fn(final_arr, final_n, count_user);
        if (final_toks < 0 || final_toks > prompt_budget) {
            tripi_ctx_messages_free(final_arr, final_n);
            out->status = TRIPI_CTX_ERR_OVERFLOW;
            snprintf(out->detail, sizeof(out->detail),
                     "summarized prompt (%d tokens) + reserve (%d) still exceeds limit (%d)",
                     final_toks, reserve, limit);
            return out->status;
        }

        out->status                              = TRIPI_CTX_OK;
        out->http_status                         = 200;
        out->modified                            = true;
        out->invalidate_checkpoints              = true;
        out->disable_prefix_reuse                = true;
        out->final_prompt_tokens                 = final_toks;
        out->final_messages                      = final_n;
        out->omitted_messages                    = n_omit;
        out->omitted_atomic_groups               = chosen_drop_u;
        out->omitted_tokens                      = (orig_toks > final_toks) ? (orig_toks - final_toks) : 0;
        out->omitted_standalone_tokens           = omit_standalone;
        out->summary_applied                     = true;
        out->summary_depth_used                  = next_depth;
        out->summary_input_tokens                = sum_in_toks;
        out->summary_output_tokens               = sum_out_toks;
        out->summary_message_tokens              = (sum_msg_toks > 0) ? sum_msg_toks : 0;
        out->total_accounting_prompt_tokens      = final_toks + sum_in_toks;
        out->total_accounting_completion_tokens  = sum_out_toks;
        snprintf(out->summary_provenance, sizeof(out->summary_provenance), "%s", prov);
        out->out_msgs                            = final_arr;
        out->n_out_msgs                          = final_n;
        snprintf(out->detail, sizeof(out->detail),
                 "summarized %zu message(s) at depth=%u (summary_in=%d, summary_out=%d, final=%d)",
                 n_omit, next_depth, sum_in_toks, sum_out_toks, final_toks);
        return TRIPI_CTX_OK;
    }

    free(sys_idx);
    units_free(units, n_units);
    out->status = TRIPI_CTX_ERR_INVALID_ARGS;
    snprintf(out->detail, sizeof(out->detail), "unknown context overflow policy mode");
    return out->status;
}

TriPiCtxPolicyStatus tripi_ctx_apply_token_shift_policy(
    const TriPiContextPolicy *policy,
    const TriPiCtxKvLayoutInfo *layout,
    const int32_t *prompt_ids,
    int32_t n_prompt,
    TriPiCtxPolicyResult *out
) {
    if (!out) return TRIPI_CTX_ERR_INVALID_ARGS;
    memset(out, 0, sizeof(*out));
    out->http_status = 400;

    if (!policy || n_prompt < 0 || (n_prompt > 0 && !prompt_ids)) {
        out->status = TRIPI_CTX_ERR_INVALID_ARGS;
        snprintf(out->detail, sizeof(out->detail), "invalid arguments to token shift policy");
        return out->status;
    }
    out->mode_used              = policy->mode;
    out->original_prompt_tokens = n_prompt;

    int32_t limit = resolve_effective_limit(policy);
    int32_t reserve = policy->output_reserve_tokens;
    if (limit <= 0 || reserve < 0 || reserve >= limit) {
        out->status                = TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET;
        out->effective_limit       = limit;
        out->output_reserve_tokens = reserve;
        snprintf(out->detail, sizeof(out->detail),
                 "impossible budget: output_reserve (%d) >= limit (%d)", reserve, limit);
        return out->status;
    }
    out->effective_limit       = limit;
    out->output_reserve_tokens = reserve;
    int32_t prompt_budget      = limit - reserve;

    if (policy->mode == TRIPI_CTX_OVERFLOW_SHIFT) {
        /* Gate SHIFT strictly BEFORE inspecting/mutating tokens so recurrent families are always caught */
        if (!tripi_ctx_shift_is_layout_supported(layout, out->detail, sizeof(out->detail))) {
            out->status = TRIPI_CTX_ERR_SHIFT_UNSUPPORTED_LAYOUT;
            return out->status;
        }
    } else if (policy->mode != TRIPI_CTX_OVERFLOW_REJECT) {
        out->status = TRIPI_CTX_ERR_INVALID_ARGS;
        snprintf(out->detail, sizeof(out->detail),
                 "tripi_ctx_apply_token_shift_policy supports only REJECT or SHIFT modes");
        return out->status;
    }

    if (n_prompt <= prompt_budget) {
        int32_t *cp = NULL;
        if (n_prompt > 0) {
            cp = (int32_t *)malloc((size_t)n_prompt * sizeof(int32_t));
            if (!cp) {
                out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
                return out->status;
            }
            memcpy(cp, prompt_ids, (size_t)n_prompt * sizeof(int32_t));
        }
        out->status                         = TRIPI_CTX_OK;
        out->http_status                    = 200;
        out->modified                       = false;
        out->invalidate_checkpoints         = false;
        out->disable_prefix_reuse           = false;
        out->final_prompt_tokens            = n_prompt;
        out->total_accounting_prompt_tokens = n_prompt;
        out->out_tokens                     = cp;
        out->n_out_tokens                   = n_prompt;
        return TRIPI_CTX_OK;
    }

    if (policy->mode == TRIPI_CTX_OVERFLOW_REJECT) {
        out->status = TRIPI_CTX_ERR_OVERFLOW;
        snprintf(out->detail, sizeof(out->detail),
                 "context overflow: prompt (%d) + reserve (%d) > limit (%d) (policy=reject)",
                 n_prompt, reserve, limit);
        return out->status;
    }

    int32_t sinks = (policy->shift_keep_sinks >= 0) ? policy->shift_keep_sinks : 4;
    if (sinks >= prompt_budget) {
        out->status = TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET;
        snprintf(out->detail, sizeof(out->detail),
                 "impossible shift budget: shift_keep_sinks (%d) >= prompt_budget (%d)",
                 sinks, prompt_budget);
        return out->status;
    }

    int32_t max_tail = prompt_budget - sinks;
    int32_t tail = (policy->shift_keep_recent > 0 && policy->shift_keep_recent < max_tail)
                 ? policy->shift_keep_recent
                 : max_tail;
    if (tail <= 0 || sinks + tail >= n_prompt) {
        tail = max_tail;
    }
    int32_t final_n = sinks + tail;
    int32_t discard_n = n_prompt - final_n;
    int32_t tail_start = n_prompt - tail;

    int32_t *shifted = (int32_t *)malloc((size_t)final_n * sizeof(int32_t));
    if (!shifted) {
        out->status = TRIPI_CTX_ERR_OOM; out->http_status = 500;
        return out->status;
    }
    if (sinks > 0) memcpy(shifted, prompt_ids, (size_t)sinks * sizeof(int32_t));
    if (tail > 0)  memcpy(shifted + sinks, prompt_ids + tail_start, (size_t)tail * sizeof(int32_t));

    out->status                         = TRIPI_CTX_OK;
    out->http_status                    = 200;
    out->modified                       = true;
    out->invalidate_checkpoints         = true;
    out->disable_prefix_reuse           = true;
    out->final_prompt_tokens            = final_n;
    out->omitted_tokens                 = discard_n;
    out->total_accounting_prompt_tokens = final_n;
    out->shift_sinks_kept               = sinks;
    out->shift_discard_start            = sinks;
    out->shift_discard_count            = discard_n;
    out->shift_tail_kept                = tail;
    out->out_tokens                     = shifted;
    out->n_out_tokens                   = final_n;
    snprintf(out->detail, sizeof(out->detail),
             "shifted positional KV prompt: kept %d sink(s) + %d tail token(s), discarded %d middle token(s)",
             sinks, tail, discard_n);
    return TRIPI_CTX_OK;
}
