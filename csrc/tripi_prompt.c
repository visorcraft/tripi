/*
 * tripi_prompt.c - Shared Prompt Preparation, Tokenization, Split-Prefix Verification,
 *                  Tool-Parser Selection, Token Counting, and Protocol-Neutral Execution
 *                  Contract for TriPi (P1).
 */
#define _GNU_SOURCE

#include "tripi_prompt.h"
#include "tripi_jinja.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

/* Weak linkage for tripi_jinja_* so legacy partial-linkage host harnesses that compile
 * tripi_prompt.c without tripi_jinja.c (e.g. test-prompt-unit) link cleanly while
 * tripi-cli, tripi-server, and test-gen-compat-unit resolve the strong P3 definitions. */
#if defined(__GNUC__)
extern __typeof__(tripi_jinja_source_init)                 tripi_jinja_source_init                 __attribute__((weak));
extern __typeof__(tripi_jinja_source_free)                 tripi_jinja_source_free                 __attribute__((weak));
extern __typeof__(tripi_jinja_source_set)                  tripi_jinja_source_set                  __attribute__((weak));
extern __typeof__(tripi_jinja_resolve_template_mode)       tripi_jinja_resolve_template_mode       __attribute__((weak));
extern __typeof__(tripi_jinja_compile)                     tripi_jinja_compile                     __attribute__((weak));
extern __typeof__(tripi_jinja_template_free)               tripi_jinja_template_free               __attribute__((weak));
extern __typeof__(tripi_jinja_context_init)                tripi_jinja_context_init                __attribute__((weak));
extern __typeof__(tripi_jinja_render)                      tripi_jinja_render                      __attribute__((weak));
extern __typeof__(tripi_jinja_render_result_free)          tripi_jinja_render_result_free          __attribute__((weak));
extern __typeof__(tripi_jinja_digest_options_from_context) tripi_jinja_digest_options_from_context __attribute__((weak));
extern __typeof__(tripi_jinja_compute_digest)              tripi_jinja_compute_digest              __attribute__((weak));
extern __typeof__(tripi_jinja_status_name)                 tripi_jinja_status_name                 __attribute__((weak));
extern __typeof__(tripi_mm_count_item_tokens)              tripi_mm_count_item_tokens              __attribute__((weak));
extern __typeof__(tripi_mm_compute_canvas_mrope)           tripi_mm_compute_canvas_mrope           __attribute__((weak));
extern __typeof__(tripi_mm_compute_canvas_mrope_ex)        tripi_mm_compute_canvas_mrope_ex        __attribute__((weak));
extern __typeof__(tripi_mm_is_minicpm_gap_marker)          tripi_mm_is_minicpm_gap_marker          __attribute__((weak));
extern __typeof__(tripi_mm_prepare_messages_ex)            tripi_mm_prepare_messages_ex            __attribute__((weak));
extern __typeof__(tripi_mm_splice_prompt_ex)               tripi_mm_splice_prompt_ex               __attribute__((weak));
#endif

/* ============================================================================
 * Internal Utilities (No abort() / exit() anywhere)
 * ============================================================================ */

static double prompt_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void prompt_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static char *prompt_dup_n(const char *s, size_t n) {
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    if (n > 0u && s) memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

static TriPiJson *prompt_json_clone(const TriPiJson *node) {
    if (!node) return NULL;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) return NULL;
    tripi_jb_json(&jb, node);
    TriPiJson *copy = jb.buf ? tripi_json_parse(jb.buf, jb.len) : NULL;
    tripi_jb_free(&jb);
    return copy;
}

static bool prompt_is_system_role(const char *role) {
    return role && (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0);
}

/* Matches tripi_chat_detect_template() without requiring an unexported DSO symbol. */
static const char *prompt_resolve_template_id(const char *arch,
                                              const char *default_tmpl,
                                              const char *override_tmpl) {
    if (override_tmpl && override_tmpl[0]) return override_tmpl;
    if (default_tmpl && default_tmpl[0]) return default_tmpl;
    if (!arch || !arch[0]) return "chatml";
    if (strcmp(arch, "qwen4exp") == 0) return "qwen4";
    if (strcmp(arch, "qwen35") == 0 || strcmp(arch, "qwen35moe") == 0 ||
        strcmp(arch, "qwen3moe") == 0 || strcmp(arch, "qwen3") == 0 ||
        strcmp(arch, "quokka") == 0 || strcmp(arch, "nanbeige") == 0 ||
        strcmp(arch, "nemotron_h_moe") == 0 || strcmp(arch, "nemotron_h") == 0) {
        return "qwen35";
    }
    if (strcmp(arch, "lfm3") == 0) return "lfm3";
    if (strcmp(arch, "flung") == 0) return "flung";
    if (strcmp(arch, "pixellm") == 0) return "pixellm";
    if (strcmp(arch, "zaya1") == 0) return "zaya1";
    if (strcmp(arch, "gemma4") == 0 || strcmp(arch, "gemma3n") == 0) return "gemma4";
    if (strcmp(arch, "gemma3") == 0 || strcmp(arch, "gemma2") == 0) return "gemma";
    if (strcmp(arch, "llama") == 0) return "llama3";
    if (strcmp(arch, "ernie4_5") == 0) return "ernie4_5";
    if (strcmp(arch, "gpt-oss") == 0) return "harmony";
    if (strcmp(arch, "muse-glimmer") == 0 || strcmp(arch, "muse_glimmer") == 0) return "muse-glimmer";
    return "chatml";
}

static bool prompt_arch_is_nemotron_h(const char *arch) {
    return arch && (strcmp(arch, "nemotron_h_moe") == 0 || strcmp(arch, "nemotron_h") == 0);
}

static int32_t prompt_common_token_prefix(const int32_t *a, int32_t na,
                                          const int32_t *b, int32_t nb) {
    if (!a || !b || na <= 0 || nb <= 0) return 0;
    int32_t lim = (na < nb) ? na : nb;
    int32_t i = 0;
    while (i < lim && a[i] == b[i]) i++;
    return i;
}

static bool prompt_json_str_clean(const TriPiJson *node, const char **out_s, size_t *out_len) {
    if (!node) {
        if (out_s) *out_s = "";
        if (out_len) *out_len = 0u;
        return true;
    }
    if (node->type != TRIPI_JSON_STRING || !node->v.str.s) return false;
    if (node->v.str.len > 0u && memchr(node->v.str.s, '\0', node->v.str.len) != NULL) {
        return false;
    }
    if (out_s) *out_s = node->v.str.s;
    if (out_len) *out_len = node->v.str.len;
    return true;
}

/* ============================================================================
 * Model Context & Partitioned Prefix Cache
 * ============================================================================ */

void tripi_prompt_model_ctx_init(TriPiPromptModelCtx *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->default_tool_parser = TRIPI_TOOL_PARSER_AUTO;
    ctx->default_add_bos     = -1;
}

void tripi_prompt_model_ctx_from_info(
    const TriPiEngineInfo *info,
    const TriPiTokenizer *tok,
    const TriPiGguf *gguf_opt,
    TriPiMmContext *mm_opt,
    const char *model_id,
    const char *template_override,
    TriPiToolParserMode default_tool_parser,
    TriPiPromptModelCtx *out
) {
    if (!out) return;
    tripi_prompt_model_ctx_init(out);
    out->tok                 = tok;
    out->gguf                = gguf_opt;
    out->mm                  = mm_opt;
    out->has_vision          = (mm_opt != NULL);
    out->default_tool_parser = default_tool_parser;

    if (model_id && model_id[0]) {
        snprintf(out->model_id, sizeof(out->model_id), "%s", model_id);
    }
    if (template_override && template_override[0]) {
        snprintf(out->template_override, sizeof(out->template_override), "%s", template_override);
    }
    if (info) {
        snprintf(out->arch, sizeof(out->arch), "%s", info->arch);
        snprintf(out->model_fp, sizeof(out->model_fp), "%s", info->model_fp);
        snprintf(out->tok_fp, sizeof(out->tok_fp), "%s", info->tok_fp);
        snprintf(out->default_template, sizeof(out->default_template), "%s", info->default_template);
        out->family                   = info->family;
        out->vocab                    = info->vocab;
        out->tmax                     = info->tmax;
        out->effective_context_window = info->effective_context_window;
        out->H                        = info->H;
        out->supports_tools           = (info->family != TRIPI_FAMILY_PIXELLM);
    }
    if (out->vocab <= 0 && tok) {
        out->vocab = tripi_tok_vocab_size(tok);
    }
    if (!out->default_template[0] && tok) {
        const char *dt = tripi_tok_default_template(tok);
        if (dt && dt[0]) snprintf(out->default_template, sizeof(out->default_template), "%s", dt);
    }
    if (gguf_opt) {
        const char *raw_ct = tripi_gguf_get_str(gguf_opt, "tokenizer.chat_template", NULL);
        if (raw_ct && raw_ct[0]) {
            out->chat_template_source     = raw_ct;
            out->chat_template_source_len = strlen(raw_ct);
        }
    }
    if (!out->model_id[0] && out->arch[0]) {
        snprintf(out->model_id, sizeof(out->model_id), "%s", out->arch);
    }
}

void tripi_prompt_prefix_cache_init(TriPiPromptPrefixCache *cache) {
    if (!cache) return;
    memset(cache, 0, sizeof(*cache));
    pthread_mutex_init(&cache->mu, NULL);
    cache->initialized = true;
}

void tripi_prompt_prefix_cache_destroy(TriPiPromptPrefixCache *cache) {
    if (!cache || !cache->initialized) return;
    pthread_mutex_lock(&cache->mu);
    for (int i = 0; i < TRIPI_PROMPT_PREFIX_CACHE_SLOTS; i++) {
        free(cache->slots[i].ids);
        cache->slots[i].ids   = NULL;
        cache->slots[i].n_ids = 0;
        cache->slots[i].valid = false;
    }
    pthread_mutex_unlock(&cache->mu);
    pthread_mutex_destroy(&cache->mu);
    cache->initialized = false;
}

void tripi_prompt_prefix_cache_stats(TriPiPromptPrefixCache *cache, uint64_t *out_hits, uint64_t *out_misses) {
    if (out_hits) *out_hits = 0;
    if (out_misses) *out_misses = 0;
    if (!cache || !cache->initialized) return;
    pthread_mutex_lock(&cache->mu);
    if (out_hits) *out_hits = cache->hits;
    if (out_misses) *out_misses = cache->misses;
    pthread_mutex_unlock(&cache->mu);
}

static void ptok_sha_field(TriPiSha256 *sha, const char *s, size_t len) {
    uint64_t n = (uint64_t)len;
    tripi_sha256_update(sha, &n, sizeof(n));
    if (len > 0u && s) tripi_sha256_update(sha, s, len);
}

static int32_t prefix_cache_lookup_or_encode(
    TriPiPromptPrefixCache *cache,
    const TriPiPromptModelCtx *model,
    const char *renderer_digest,
    const char *tenant_id,
    const char *conv_id,
    bool enable_thinking,
    int eff_add_bos,
    const char *prefix_buf,
    size_t prefix_len,
    const int32_t *full_ids,
    int32_t n_full,
    int32_t *out_raw_prefix_tokens
) {
    if (out_raw_prefix_tokens) *out_raw_prefix_tokens = 0;
    if (!model || !model->tok || !prefix_buf || prefix_len == 0u || !full_ids || n_full <= 0) {
        return 0;
    }

    char sha_hex[TRIPI_SHA256_HEX];
    if (cache && cache->initialized) {
        TriPiSha256 sha;
        tripi_sha256_init(&sha);
        static const char tag[] = "tripi_prompt_ptok_v2";
        tripi_sha256_update(&sha, tag, sizeof(tag) - 1u);
        ptok_sha_field(&sha, model->model_id, strlen(model->model_id));
        ptok_sha_field(&sha, model->model_namespace, strlen(model->model_namespace));
        ptok_sha_field(&sha, model->model_fp, strlen(model->model_fp));
        ptok_sha_field(&sha, model->tok_fp, strlen(model->tok_fp));
        ptok_sha_field(&sha, renderer_digest ? renderer_digest : "",
                       renderer_digest ? strlen(renderer_digest) : 0u);
        ptok_sha_field(&sha, tenant_id ? tenant_id : "", tenant_id ? strlen(tenant_id) : 0u);
        ptok_sha_field(&sha, conv_id ? conv_id : "", conv_id ? strlen(conv_id) : 0u);
        uint8_t flags_b[2] = { enable_thinking ? 1u : 0u, (uint8_t)(eff_add_bos + 2) };
        tripi_sha256_update(&sha, flags_b, sizeof(flags_b));
        ptok_sha_field(&sha, prefix_buf, prefix_len);
        uint8_t digest[TRIPI_SHA256_BYTES];
        tripi_sha256_final(&sha, digest);
        tripi_sha256_hex(digest, sha_hex);

        pthread_mutex_lock(&cache->mu);
        for (int i = 0; i < TRIPI_PROMPT_PREFIX_CACHE_SLOTS; i++) {
            TriPiPromptPrefixCacheEntry *e = &cache->slots[i];
            if (e->valid && e->text_len == prefix_len && strcmp(e->sha_hex, sha_hex) == 0) {
                e->lru_tick = ++cache->lru_clock;
                cache->hits++;
                if (out_raw_prefix_tokens) *out_raw_prefix_tokens = e->n_ids;
                int32_t common = prompt_common_token_prefix(e->ids, e->n_ids, full_ids, n_full);
                pthread_mutex_unlock(&cache->mu);
                return common;
            }
        }
        cache->misses++;
        pthread_mutex_unlock(&cache->mu);
    }

    int32_t *p_ids = NULL;
    int32_t np = tripi_tok_encode(model->tok, prefix_buf, prefix_len, eff_add_bos, true, &p_ids);
    if (np <= 0 || !p_ids) {
        free(p_ids);
        return 0;
    }
    if (out_raw_prefix_tokens) *out_raw_prefix_tokens = np;
    int32_t common = prompt_common_token_prefix(p_ids, np, full_ids, n_full);

    if (cache && cache->initialized) {
        pthread_mutex_lock(&cache->mu);
        int dup = -1, slot = -1;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < TRIPI_PROMPT_PREFIX_CACHE_SLOTS; i++) {
            TriPiPromptPrefixCacheEntry *e = &cache->slots[i];
            if (e->valid && e->text_len == prefix_len && strcmp(e->sha_hex, sha_hex) == 0) {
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
            cache->slots[dup].lru_tick = ++cache->lru_clock;
            free(p_ids);
        } else if (slot >= 0) {
            TriPiPromptPrefixCacheEntry *e = &cache->slots[slot];
            free(e->ids);
            e->valid    = true;
            e->text_len = prefix_len;
            e->ids      = p_ids;
            e->n_ids    = np;
            e->lru_tick = ++cache->lru_clock;
            memcpy(e->sha_hex, sha_hex, sizeof(e->sha_hex));
        } else {
            free(p_ids);
        }
        pthread_mutex_unlock(&cache->mu);
    } else {
        free(p_ids);
    }
    return common;
}

/* ============================================================================
 * Request Initialization & Protocol Normalizers (CLI, OpenAI, Ollama)
 * ============================================================================ */

void tripi_prompt_req_init_default(TriPiPromptRequest *req, TriPiPromptClient client) {
    if (!req) return;
    memset(req, 0, sizeof(*req));
    req->client                = client;
    req->parallel_tool_calls   = true;
    req->tool_parser           = TRIPI_TOOL_PARSER_AUTO;
    req->add_bos               = -2; /* inherit model default */
    req->enforce_context_limit = true;
    req->recall_top_k          = 4;
}

void tripi_prompt_req_free_owned(TriPiPromptRequest *req) {
    if (!req) return;
    tripi_json_free(req->_owned_jmsgs);
    tripi_json_free(req->_owned_jresponse_format);
    tripi_json_free(req->_owned_jtool_choice);
    tripi_json_free(req->_owned_jstop);
    req->_owned_jmsgs            = NULL;
    req->_owned_jresponse_format = NULL;
    req->_owned_jtool_choice     = NULL;
    req->_owned_jstop            = NULL;
}

int tripi_prompt_parse_tool_choice(
    const TriPiJson *jtool_choice,
    TriPiPromptToolChoiceKind *out_kind,
    char *out_forced_name,
    size_t out_forced_cap,
    char *err,
    size_t err_cap
) {
    if (out_kind) *out_kind = TRIPI_TOOL_CHOICE_AUTO;
    if (out_forced_name && out_forced_cap > 0u) out_forced_name[0] = '\0';
    if (err && err_cap > 0u) err[0] = '\0';
    if (!jtool_choice || jtool_choice->type == TRIPI_JSON_NULL) return 0;

    if (jtool_choice->type == TRIPI_JSON_STRING) {
        const char *s = NULL;
        size_t slen = 0u;
        if (!prompt_json_str_clean(jtool_choice, &s, &slen)) {
            prompt_set_err(err, err_cap, "tool_choice string contains embedded NUL");
            return -1;
        }
        if (strcmp(s, "auto") == 0) {
            if (out_kind) *out_kind = TRIPI_TOOL_CHOICE_AUTO;
            return 0;
        }
        if (strcmp(s, "none") == 0) {
            if (out_kind) *out_kind = TRIPI_TOOL_CHOICE_NONE;
            return 0;
        }
        if (strcmp(s, "required") == 0) {
            if (out_kind) *out_kind = TRIPI_TOOL_CHOICE_REQUIRED;
            return 0;
        }
        prompt_set_err(err, err_cap, "invalid tool_choice '%s' (expected auto, none, required, or function object)", s);
        return -1;
    }

    if (jtool_choice->type == TRIPI_JSON_OBJECT) {
        const char *t = tripi_json_get_str(jtool_choice, "type", NULL);
        if (t && strcmp(t, "auto") == 0) {
            if (out_kind) *out_kind = TRIPI_TOOL_CHOICE_AUTO;
            return 0;
        }
        if (t && strcmp(t, "none") == 0) {
            if (out_kind) *out_kind = TRIPI_TOOL_CHOICE_NONE;
            return 0;
        }
        if (t && (strcmp(t, "required") == 0 || strcmp(t, "any") == 0)) {
            if (out_kind) *out_kind = TRIPI_TOOL_CHOICE_REQUIRED;
            return 0;
        }
        const char *forced = tripi_tool_choice_forced_name(jtool_choice);
        if (!forced || !forced[0]) {
            prompt_set_err(err, err_cap, "tool_choice object requires non-empty function name");
            return -1;
        }
        if (out_kind) *out_kind = TRIPI_TOOL_CHOICE_FUNCTION;
        if (out_forced_name && out_forced_cap > 0u) {
            snprintf(out_forced_name, out_forced_cap, "%s", forced);
        }
        return 0;
    }

    prompt_set_err(err, err_cap, "tool_choice must be a string or object");
    return -1;
}

static TriPiJson *build_tool_choice_json(TriPiPromptToolChoiceKind kind, const char *forced_name) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 128u);
    if (!jb.buf) return NULL;
    if (kind == TRIPI_TOOL_CHOICE_NONE) {
        tripi_jb_puts(&jb, "\"none\"");
    } else if (kind == TRIPI_TOOL_CHOICE_REQUIRED) {
        tripi_jb_puts(&jb, "\"required\"");
    } else if (kind == TRIPI_TOOL_CHOICE_FUNCTION && forced_name && forced_name[0]) {
        tripi_jb_puts(&jb, "{\"type\":\"function\",\"function\":{\"name\":");
        tripi_jb_cstr(&jb, forced_name);
        tripi_jb_puts(&jb, "}}");
    } else {
        tripi_jb_puts(&jb, "\"auto\"");
    }
    TriPiJson *out = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    return out;
}

/* Ollama image/message/format normalization helpers (self-contained so tripi-cli
 * never needs to link tripi_ollama.o). */
static void prompt_append_ollama_image_part(TriPiJsonBuf *jb, const char *img_s, size_t img_len) {
    tripi_jb_puts(jb, "{\"type\":\"image_url\",\"image_url\":{\"url\":");
    if (img_len >= 5u && strncasecmp(img_s, "data:", 5u) == 0) {
        tripi_jb_str(jb, img_s, img_len);
    } else {
        TriPiJsonBuf uri;
        tripi_jb_init(&uri, img_len + 40u);
        if (uri.buf) {
            tripi_jb_puts(&uri, "data:image/octet-stream;base64,");
            tripi_jb_raw(&uri, img_s, img_len);
            tripi_jb_str(jb, uri.buf, uri.len);
            tripi_jb_free(&uri);
        } else {
            tripi_jb_puts(jb, "\"\"");
        }
    }
    tripi_jb_puts(jb, "}}");
}

static TriPiJson *prompt_translate_ollama_format(const TriPiJson *jfmt, char *err, size_t err_cap) {
    if (!jfmt || jfmt->type == TRIPI_JSON_NULL) return NULL;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) {
        prompt_set_err(err, err_cap, "out of memory translating format");
        return NULL;
    }
    if (jfmt->type == TRIPI_JSON_STRING) {
        if (jfmt->v.str.len == 0u) {
            tripi_jb_free(&jb);
            return NULL;
        }
        if (strcmp(jfmt->v.str.s, "json") == 0) {
            tripi_jb_puts(&jb, "{\"type\":\"json_object\"}");
        } else {
            tripi_jb_free(&jb);
            prompt_set_err(err, err_cap, "format must be \"json\" or a JSON Schema object");
            return NULL;
        }
    } else if (jfmt->type == TRIPI_JSON_OBJECT) {
        tripi_jb_puts(&jb, "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"ollama_format\",\"schema\":");
        tripi_jb_json(&jb, jfmt);
        tripi_jb_puts(&jb, "}}");
    } else {
        tripi_jb_free(&jb);
        prompt_set_err(err, err_cap, "format must be \"json\" or a JSON Schema object");
        return NULL;
    }
    TriPiJson *out = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    if (!out) prompt_set_err(err, err_cap, "failed to translate format schema");
    return out;
}

static TriPiJson *prompt_normalize_ollama_messages(const TriPiJson *ollama_msgs,
                                                   bool *out_has_images,
                                                   char *err, size_t err_cap) {
    if (out_has_images) *out_has_images = false;
    if (!ollama_msgs || ollama_msgs->type != TRIPI_JSON_ARRAY || ollama_msgs->v.arr.len == 0u) {
        prompt_set_err(err, err_cap, "missing non-empty 'messages' array");
        return NULL;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    if (!jb.buf) {
        prompt_set_err(err, err_cap, "out of memory normalizing Ollama messages");
        return NULL;
    }
    tripi_jb_putc(&jb, '[');
    int call_counter = 0;

    for (size_t i = 0; i < ollama_msgs->v.arr.len; i++) {
        const TriPiJson *m = ollama_msgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) {
            tripi_jb_free(&jb);
            prompt_set_err(err, err_cap, "each item in 'messages' must be a JSON object");
            return NULL;
        }
        if (i > 0u) tripi_jb_putc(&jb, ',');

        const char *role = tripi_json_get_str(m, "role", "user");
        const TriPiJson *jcontent = tripi_json_get(m, "content");
        const TriPiJson *jimages  = tripi_json_get(m, "images");
        const TriPiJson *jtcalls  = tripi_json_get(m, "tool_calls");
        const TriPiJson *jrc      = tripi_json_get(m, "reasoning_content");
        if (!jrc) jrc             = tripi_json_get(m, "thinking");
        const char *tool_name     = tripi_json_get_str(m, "tool_name", NULL);
        if (!tool_name) tool_name = tripi_json_get_str(m, "name", NULL);
        const char *tool_call_id  = tripi_json_get_str(m, "tool_call_id", NULL);

        bool msg_has_images = (jimages && jimages->type == TRIPI_JSON_ARRAY && jimages->v.arr.len > 0u);
        if (jimages && jimages->type != TRIPI_JSON_NULL && jimages->type != TRIPI_JSON_ARRAY) {
            tripi_jb_free(&jb);
            prompt_set_err(err, err_cap, "message 'images' must be an array of base64 strings");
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
                if (!im || im->type != TRIPI_JSON_STRING || im->v.str.len == 0u) {
                    tripi_jb_free(&jb);
                    prompt_set_err(err, err_cap, "each entry in 'images' must be a non-empty base64 string");
                    return NULL;
                }
                if (!first_part) tripi_jb_putc(&jb, ',');
                prompt_append_ollama_image_part(&jb, im->v.str.s, im->v.str.len);
                first_part = false;
            }
            if (jcontent && jcontent->type == TRIPI_JSON_STRING && jcontent->v.str.len > 0u) {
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

        if (jrc && jrc->type == TRIPI_JSON_STRING && jrc->v.str.len > 0u) {
            tripi_jb_puts(&jb, ",\"reasoning_content\":");
            tripi_jb_str(&jb, jrc->v.str.s, jrc->v.str.len);
        }
        if (tool_name && tool_name[0]) {
            tripi_jb_puts(&jb, ",\"name\":");
            tripi_jb_cstr(&jb, tool_name);
        }
        if (tool_call_id && tool_call_id[0]) {
            tripi_jb_puts(&jb, ",\"tool_call_id\":");
            tripi_jb_cstr(&jb, tool_call_id);
        }
        if (jtcalls && jtcalls->type == TRIPI_JSON_ARRAY && jtcalls->v.arr.len > 0u) {
            tripi_jb_puts(&jb, ",\"tool_calls\":[");
            for (size_t t = 0; t < jtcalls->v.arr.len; t++) {
                const TriPiJson *tc = jtcalls->v.arr.items[t];
                if (!tc || tc->type != TRIPI_JSON_OBJECT) continue;
                if (t > 0u) tripi_jb_putc(&jb, ',');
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
                    TriPiJsonBuf ab;
                    tripi_jb_init(&ab, 128u);
                    if (ab.buf) {
                        tripi_jb_json(&ab, fn_args);
                        tripi_jb_str(&jb, ab.buf, ab.len);
                        tripi_jb_free(&ab);
                    } else {
                        tripi_jb_puts(&jb, "\"{}\"");
                    }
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
    if (!out) prompt_set_err(err, err_cap, "failed to normalize Ollama messages");
    return out;
}

static TriPiJson *prompt_build_ollama_generate_messages(const char *system,
                                                        const char *prompt,
                                                        size_t prompt_len,
                                                        const TriPiJson *jimages,
                                                        bool *out_has_images,
                                                        char *err, size_t err_cap) {
    if (out_has_images) *out_has_images = false;
    bool has_images = (jimages && jimages->type == TRIPI_JSON_ARRAY && jimages->v.arr.len > 0u);
    if (jimages && jimages->type != TRIPI_JSON_NULL && jimages->type != TRIPI_JSON_ARRAY) {
        prompt_set_err(err, err_cap, "'images' must be an array of base64 strings");
        return NULL;
    }
    if (has_images && out_has_images) *out_has_images = true;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, prompt_len + 256u);
    if (!jb.buf) {
        prompt_set_err(err, err_cap, "out of memory constructing Ollama generate messages");
        return NULL;
    }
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
            if (!im || im->type != TRIPI_JSON_STRING || im->v.str.len == 0u) {
                tripi_jb_free(&jb);
                prompt_set_err(err, err_cap, "each entry in 'images' must be a non-empty base64 string");
                return NULL;
            }
            if (!first_part) tripi_jb_putc(&jb, ',');
            prompt_append_ollama_image_part(&jb, im->v.str.s, im->v.str.len);
            first_part = false;
        }
        if (prompt && prompt_len > 0u) {
            if (!first_part) tripi_jb_putc(&jb, ',');
            tripi_jb_puts(&jb, "{\"type\":\"text\",\"text\":");
            tripi_jb_str(&jb, prompt, prompt_len);
            tripi_jb_putc(&jb, '}');
        }
        tripi_jb_putc(&jb, ']');
    } else {
        tripi_jb_str(&jb, prompt ? prompt : "", prompt ? prompt_len : 0u);
    }
    tripi_jb_puts(&jb, "}]");
    TriPiJson *out = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    if (!out) prompt_set_err(err, err_cap, "failed to construct generate messages");
    return out;
}

int tripi_prompt_from_openai_json(
    const TriPiJson *j,
    bool is_chat,
    TriPiPromptRequest *out_req,
    char *err,
    size_t err_cap
) {
    if (!out_req) return -1;
    tripi_prompt_req_init_default(out_req, TRIPI_PROMPT_CLIENT_OPENAI);
    if (err && err_cap > 0u) err[0] = '\0';
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        prompt_set_err(err, err_cap, "invalid JSON request object");
        return -1;
    }

    out_req->is_chat = is_chat;
    out_req->raw     = !is_chat;

    const TriPiJson *jmt  = tripi_json_get(j, "max_tokens");
    const TriPiJson *jmct = tripi_json_get(j, "max_completion_tokens");
    const TriPiJson *jlim = (jmt && jmt->type != TRIPI_JSON_NULL) ? jmt
                          : ((jmct && jmct->type != TRIPI_JSON_NULL) ? jmct : NULL);
    if (jlim && jlim->type == TRIPI_JSON_NUMBER && isfinite(jlim->v.num) && jlim->v.num >= 1.0) {
        out_req->max_new = (jlim->v.num >= (double)INT32_MAX) ? INT32_MAX : (int32_t)jlim->v.num;
    }

    out_req->jchat_template_kwargs = tripi_json_get(j, "chat_template_kwargs");
    out_req->enable_thinking = tripi_json_get_bool(j, "enable_thinking", false);
    if (out_req->jchat_template_kwargs &&
        out_req->jchat_template_kwargs->type == TRIPI_JSON_OBJECT &&
        tripi_json_get(out_req->jchat_template_kwargs, "enable_thinking")) {
        out_req->enable_thinking = tripi_json_get_bool(out_req->jchat_template_kwargs,
                                                       "enable_thinking",
                                                       out_req->enable_thinking);
    }
    out_req->enable_thinking_explicit =
        tripi_json_get(j, "enable_thinking") != NULL ||
        (out_req->jchat_template_kwargs &&
         out_req->jchat_template_kwargs->type == TRIPI_JSON_OBJECT &&
         tripi_json_get(out_req->jchat_template_kwargs, "enable_thinking") != NULL);

    out_req->reasoning_effort = tripi_json_get_str(j, "reasoning_effort", NULL);
    const TriPiJson *jreas = tripi_json_get(j, "reasoning");
    if (jreas && jreas->type == TRIPI_JSON_OBJECT) {
        out_req->reasoning_obj_effort = tripi_json_get_str(jreas, "effort", NULL);
    }

    out_req->jtools              = tripi_json_get(j, "tools");
    out_req->jtool_choice        = tripi_json_get(j, "tool_choice");
    out_req->jresponse_format    = tripi_json_get(j, "response_format");
    out_req->parallel_tool_calls = tripi_json_get_bool(j, "parallel_tool_calls", true);
    out_req->jliteral_hints      = tripi_json_get(j, "literal_hints");
    out_req->jstop               = tripi_json_get(j, "stop");

    const TriPiJson *jtp = tripi_json_get(j, "tool_parser");
    if (jtp && jtp->type != TRIPI_JSON_NULL) {
        if (jtp->type != TRIPI_JSON_STRING ||
            tripi_tool_parser_mode_parse(jtp->v.str.s, &out_req->tool_parser) != 0) {
            prompt_set_err(err, err_cap, "invalid tool_parser mode");
            return -1;
        }
        out_req->tool_parser_explicit = true;
    }

    const TriPiJson *juse_rec = tripi_json_get(j, "use_recall");
    if (juse_rec && juse_rec->type == TRIPI_JSON_BOOL) {
        out_req->use_recall_explicit = true;
        out_req->use_recall          = juse_rec->v.b;
    }

    const char *conv_s = NULL;
    size_t conv_len = 0u;
    const TriPiJson *jconv = tripi_json_get(j, "conversation_id");
    if (jconv && jconv->type != TRIPI_JSON_NULL) {
        if (!prompt_json_str_clean(jconv, &conv_s, &conv_len)) {
            prompt_set_err(err, err_cap, "conversation_id must be a string without embedded NUL bytes");
            return -1;
        }
        out_req->conversation_id = conv_s;
    }

    const char *ten_s = NULL;
    size_t ten_len = 0u;
    const TriPiJson *jten = tripi_json_get(j, "tenant_id");
    if (jten && jten->type != TRIPI_JSON_NULL) {
        if (!prompt_json_str_clean(jten, &ten_s, &ten_len)) {
            prompt_set_err(err, err_cap, "tenant_id must be a string without embedded NUL bytes");
            return -1;
        }
        out_req->tenant_id = ten_s;
    }

    if (is_chat) {
        const TriPiJson *jap = tripi_json_get(j, "assistant_prefill");
        if (jap && jap->type != TRIPI_JSON_NULL) {
            if (jap->type != TRIPI_JSON_STRING) {
                prompt_set_err(err, err_cap, "assistant_prefill must be a string");
                return -1;
            }
            out_req->assistant_prefill     = jap->v.str.s;
            out_req->assistant_prefill_len = jap->v.str.len;
        }
        out_req->jmsgs = tripi_json_get(j, "messages");
        if (!out_req->jmsgs || out_req->jmsgs->type != TRIPI_JSON_ARRAY ||
            out_req->jmsgs->v.arr.len == 0u) {
            prompt_set_err(err, err_cap, "missing non-empty 'messages' array");
            return -1;
        }
    } else {
        const TriPiJson *jp = tripi_json_get(j, "prompt");
        if (!jp || jp->type != TRIPI_JSON_STRING) {
            prompt_set_err(err, err_cap, "missing 'prompt' string");
            return -1;
        }
        out_req->raw_prompt     = jp->v.str.s;
        out_req->raw_prompt_len = jp->v.str.len;
    }

    return 0;
}

int tripi_prompt_from_ollama_json(
    const TriPiJson *j,
    bool is_chat,
    TriPiPromptRequest *out_req,
    char *err,
    size_t err_cap
) {
    if (!out_req) return -1;
    tripi_prompt_req_init_default(out_req, TRIPI_PROMPT_CLIENT_OLLAMA);
    if (err && err_cap > 0u) err[0] = '\0';
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        prompt_set_err(err, err_cap, "invalid JSON request body");
        return -1;
    }

    out_req->is_chat = is_chat;
    out_req->raw     = tripi_json_get_bool(j, "raw", false);

    const TriPiJson *jthink = tripi_json_get(j, "think");
    if (jthink && jthink->type == TRIPI_JSON_BOOL) {
        out_req->enable_thinking          = jthink->v.b;
        out_req->enable_thinking_explicit = true;
    }
    const TriPiJson *jrec = tripi_json_get(j, "use_recall");
    if (jrec && jrec->type == TRIPI_JSON_BOOL) {
        out_req->use_recall_explicit = true;
        out_req->use_recall          = jrec->v.b;
    }
    const TriPiJson *jtp = tripi_json_get(j, "tool_parser");
    if (jtp && jtp->type != TRIPI_JSON_NULL) {
        if (jtp->type != TRIPI_JSON_STRING ||
            tripi_tool_parser_mode_parse(jtp->v.str.s, &out_req->tool_parser) != 0) {
            prompt_set_err(err, err_cap, "invalid tool_parser mode");
            return -1;
        }
        out_req->tool_parser_explicit = true;
    }

    /* Options: num_predict and stop */
    const TriPiJson *jopts = tripi_json_get(j, "options");
    if (jopts && jopts->type != TRIPI_JSON_NULL) {
        if (jopts->type != TRIPI_JSON_OBJECT) {
            prompt_set_err(err, err_cap, "'options' must be a JSON object");
            return -1;
        }
        if (tripi_json_get(jopts, "num_predict")) {
            int64_t np = tripi_json_get_i64(jopts, "num_predict", 0);
            if (np > 0) out_req->max_new = (np > (int64_t)INT32_MAX) ? INT32_MAX : (int32_t)np;
        }
        const TriPiJson *jstop = tripi_json_get(jopts, "stop");
        if (jstop && jstop->type != TRIPI_JSON_NULL) {
            out_req->_owned_jstop = prompt_json_clone(jstop);
            out_req->jstop        = out_req->_owned_jstop;
        }
    }

    /* Format -> OpenAI response_format */
    const TriPiJson *jfmt = tripi_json_get(j, "format");
    if (jfmt && jfmt->type != TRIPI_JSON_NULL) {
        char ferr[256] = {0};
        out_req->_owned_jresponse_format = prompt_translate_ollama_format(jfmt, ferr, sizeof(ferr));
        if (!out_req->_owned_jresponse_format && ferr[0]) {
            tripi_prompt_req_free_owned(out_req);
            prompt_set_err(err, err_cap, "%s", ferr);
            return -1;
        }
        out_req->jresponse_format = out_req->_owned_jresponse_format;
    }

    if (!is_chat) {
        const TriPiJson *jp = tripi_json_get(j, "prompt");
        const TriPiJson *ji = tripi_json_get(j, "images");
        const char *sys     = tripi_json_get_str(j, "system", NULL);
        out_req->raw_prompt     = (jp && jp->type == TRIPI_JSON_STRING) ? jp->v.str.s : "";
        out_req->raw_prompt_len = (jp && jp->type == TRIPI_JSON_STRING) ? jp->v.str.len : 0u;
        out_req->system_prompt  = sys;
        out_req->system_prompt_len = sys ? strlen(sys) : 0u;
        out_req->jimages        = ji;

        bool has_imgs = (ji && ji->type == TRIPI_JSON_ARRAY && ji->v.arr.len > 0u);
        if (!out_req->raw || has_imgs) {
            bool norm_imgs = false;
            out_req->_owned_jmsgs = prompt_build_ollama_generate_messages(
                sys, out_req->raw_prompt, out_req->raw_prompt_len, ji,
                &norm_imgs, err, err_cap);
            if (!out_req->_owned_jmsgs) {
                tripi_prompt_req_free_owned(out_req);
                return -1;
            }
            out_req->jmsgs   = out_req->_owned_jmsgs;
            out_req->is_chat = true;
            if (norm_imgs) out_req->raw = false;
        }
    } else {
        const TriPiJson *jmsgs = tripi_json_get(j, "messages");
        if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len == 0u) {
            tripi_prompt_req_free_owned(out_req);
            prompt_set_err(err, err_cap, "missing non-empty 'messages' array");
            return -1;
        }
        bool norm_imgs = false;
        out_req->_owned_jmsgs = prompt_normalize_ollama_messages(jmsgs, &norm_imgs, err, err_cap);
        if (!out_req->_owned_jmsgs) {
            tripi_prompt_req_free_owned(out_req);
            return -1;
        }
        out_req->jmsgs               = out_req->_owned_jmsgs;
        out_req->raw                 = false;
        out_req->jtools              = tripi_json_get(j, "tools");
        /* Forward forced tool_choice through Ollama! */
        out_req->jtool_choice        = tripi_json_get(j, "tool_choice");
        out_req->parallel_tool_calls = tripi_json_get_bool(j, "parallel_tool_calls", true);
        out_req->jchat_template_kwargs = tripi_json_get(j, "chat_template_kwargs");
        out_req->reasoning_effort    = tripi_json_get_str(j, "reasoning_effort", NULL);
        out_req->jliteral_hints      = tripi_json_get(j, "literal_hints");
    }

    return 0;
}

/* ============================================================================
 * Immutable Message Working Copy Helpers
 * ============================================================================ */

/* Count image/video placeholder parts inside an OpenAI-style JSON messages array. */
static int count_media_placeholders_in_jmsgs(const TriPiJson *jmsgs) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) return 0;
    int count = 0;
    for (size_t i = 0; i < jmsgs->v.arr.len; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (!jc || jc->type != TRIPI_JSON_ARRAY) continue;
        for (size_t k = 0; k < jc->v.arr.len; k++) {
            const TriPiJson *it = jc->v.arr.items[k];
            if (!it || it->type != TRIPI_JSON_OBJECT) continue;
            const char *itype = tripi_json_get_str(it, "type", "");
            if (tripi_json_get(it, "image") || tripi_json_get(it, "image_url") ||
                strcmp(itype, "image") == 0 || strcmp(itype, "input_image") == 0 ||
                strcmp(itype, "image_url") == 0 ||
                tripi_json_get(it, "video") || tripi_json_get(it, "video_url") ||
                strcmp(itype, "video") == 0 || strcmp(itype, "input_video") == 0 ||
                strcmp(itype, "video_url") == 0) {
                count++;
            }
        }
    }
    return count;
}

/* Build an owned JSON messages array from req without ever mutating req->jmsgs or req->chat_msgs. */
static TriPiJson *build_private_working_msgs(
    const TriPiPromptRequest *req,
    char *err,
    size_t err_cap
) {
    TriPiJson *base_arr = NULL;
    bool owns_base = false;

    if (req->jmsgs) {
        if (req->jmsgs->type != TRIPI_JSON_ARRAY || req->jmsgs->v.arr.len == 0u) {
            prompt_set_err(err, err_cap, "missing non-empty 'messages' array");
            return NULL;
        }
        if (req->ollama_messages) {
            bool has_imgs = false;
            base_arr = prompt_normalize_ollama_messages(req->jmsgs, &has_imgs, err, err_cap);
            if (!base_arr) return NULL;
            owns_base = true;
        } else {
            base_arr = (TriPiJson *)req->jmsgs; /* strictly read-only until cloned below */
        }
    } else if (req->chat_msgs && req->n_chat_msgs > 0) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        if (!jb.buf) { prompt_set_err(err, err_cap, "out of memory"); return NULL; }
        tripi_jb_putc(&jb, '[');
        for (int i = 0; i < req->n_chat_msgs; i++) {
            if (i > 0) tripi_jb_putc(&jb, ',');
            const char *role = req->chat_msgs[i].role ? req->chat_msgs[i].role : "user";
            const char *cont = req->chat_msgs[i].content ? req->chat_msgs[i].content : "";
            tripi_jb_puts(&jb, "{\"role\":");
            tripi_jb_cstr(&jb, role);
            tripi_jb_puts(&jb, ",\"content\":");
            tripi_jb_cstr(&jb, cont);
            tripi_jb_putc(&jb, '}');
        }
        tripi_jb_putc(&jb, ']');
        base_arr = tripi_json_parse(jb.buf, jb.len);
        tripi_jb_free(&jb);
        if (!base_arr) { prompt_set_err(err, err_cap, "failed to build messages"); return NULL; }
        owns_base = true;
    } else {
        const char *u = req->raw_prompt ? req->raw_prompt : "";
        size_t ulen   = req->raw_prompt ? (req->raw_prompt_len ? req->raw_prompt_len : strlen(u)) : 0u;
        if (req->jimages && req->jimages->type == TRIPI_JSON_ARRAY && req->jimages->v.arr.len > 0u) {
            bool dummy = false;
            base_arr = prompt_build_ollama_generate_messages(
                NULL, u, ulen, req->jimages, &dummy, err, err_cap);
            if (!base_arr) return NULL;
            owns_base = true;
        } else {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, ulen + 64u);
            if (!jb.buf) { prompt_set_err(err, err_cap, "out of memory"); return NULL; }
            tripi_jb_puts(&jb, "[{\"role\":\"user\",\"content\":");
            tripi_jb_str(&jb, u, ulen);
            tripi_jb_puts(&jb, "}]");
            base_arr = tripi_json_parse(jb.buf, jb.len);
            tripi_jb_free(&jb);
            if (!base_arr) { prompt_set_err(err, err_cap, "failed to build user message"); return NULL; }
            owns_base = true;
        }
    }

    const char *sys = req->system_prompt;
    size_t sys_len  = (sys && sys[0]) ? (req->system_prompt_len ? req->system_prompt_len : strlen(sys)) : 0u;

    /* Always return a freshly owned array; prepend or merge standalone system_prompt if given. */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u);
    if (!jb.buf) {
        if (owns_base) tripi_json_free(base_arr);
        prompt_set_err(err, err_cap, "out of memory");
        return NULL;
    }
    tripi_jb_putc(&jb, '[');
    bool first_out = true;
    bool merged_sys0 = false;

    if (sys_len > 0u) {
        const TriPiJson *m0 = (base_arr->v.arr.len > 0u) ? base_arr->v.arr.items[0] : NULL;
        const char *m0_role = (m0 && m0->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(m0, "role", "") : "";
        const TriPiJson *m0_c = (m0 && m0->type == TRIPI_JSON_OBJECT) ? tripi_json_get(m0, "content") : NULL;
        if (prompt_is_system_role(m0_role) && m0_c && m0_c->type == TRIPI_JSON_STRING) {
            tripi_jb_puts(&jb, "{\"role\":\"system\",\"content\":");
            TriPiJsonBuf combined;
            tripi_jb_init(&combined, sys_len + m0_c->v.str.len + 4u);
            if (combined.buf) {
                tripi_jb_raw(&combined, sys, sys_len);
                if (m0_c->v.str.len > 0u) {
                    tripi_jb_puts(&combined, "\n\n");
                    tripi_jb_raw(&combined, m0_c->v.str.s, m0_c->v.str.len);
                }
                tripi_jb_str(&jb, combined.buf, combined.len);
                tripi_jb_free(&combined);
            } else {
                tripi_jb_str(&jb, sys, sys_len);
            }
            tripi_jb_putc(&jb, '}');
            first_out = false;
            merged_sys0 = true;
        } else {
            tripi_jb_puts(&jb, "{\"role\":\"system\",\"content\":");
            tripi_jb_str(&jb, sys, sys_len);
            tripi_jb_putc(&jb, '}');
            first_out = false;
        }
    }

    for (size_t i = merged_sys0 ? 1u : 0u; i < base_arr->v.arr.len; i++) {
        if (!first_out) tripi_jb_putc(&jb, ',');
        tripi_jb_json(&jb, base_arr->v.arr.items[i]);
        first_out = false;
    }
    tripi_jb_putc(&jb, ']');

    TriPiJson *owned = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    if (owns_base) tripi_json_free(base_arr);
    if (!owned) {
        prompt_set_err(err, err_cap, "failed to clone working messages");
        return NULL;
    }
    return owned;
}

/* Clone prefix slice [0..count-1] of an owned message array (no peeking at later messages!). */
static TriPiJson *clone_msg_prefix_slice(const TriPiJson *jmsgs, size_t count) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || count == 0u) return NULL;
    if (count > jmsgs->v.arr.len) count = jmsgs->v.arr.len;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) return NULL;
    tripi_jb_putc(&jb, '[');
    for (size_t i = 0; i < count; i++) {
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_json(&jb, jmsgs->v.arr.items[i]);
    }
    tripi_jb_putc(&jb, ']');
    TriPiJson *slice = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    return slice;
}

/* Find index of the last user message with non-empty string content (returns -1 if none). */
static ssize_t find_last_user_string_msg_index(const TriPiJson *jmsgs) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY) return -1;
    ssize_t found = -1;
    for (size_t i = 0; i < jmsgs->v.arr.len; i++) {
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "");
        if (strcmp(role, "user") != 0) continue;
        const TriPiJson *jc = tripi_json_get(m, "content");
        if (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.len > 0u) {
            found = (ssize_t)i;
        }
    }
    return found;
}

/* Clone jmsgs with ONLY message[target_idx].content replaced by new_content (NEVER mutates jmsgs). */
static TriPiJson *clone_msgs_with_replaced_content(
    const TriPiJson *jmsgs,
    size_t target_idx,
    const char *new_content,
    size_t new_len
) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || target_idx >= jmsgs->v.arr.len) return NULL;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1024u + new_len);
    if (!jb.buf) return NULL;
    tripi_jb_putc(&jb, '[');
    for (size_t i = 0; i < jmsgs->v.arr.len; i++) {
        if (i > 0u) tripi_jb_putc(&jb, ',');
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (i != target_idx || !m || m->type != TRIPI_JSON_OBJECT) {
            tripi_jb_json(&jb, m);
            continue;
        }
        tripi_jb_putc(&jb, '{');
        bool wrote_content = false;
        for (size_t k = 0; k < m->v.obj.len; k++) {
            if (k > 0u) tripi_jb_putc(&jb, ',');
            const char *key = m->v.obj.keys[k] ? m->v.obj.keys[k] : "";
            tripi_jb_cstr(&jb, key);
            tripi_jb_putc(&jb, ':');
            if (strcmp(key, "content") == 0) {
                tripi_jb_str(&jb, new_content ? new_content : "", new_content ? new_len : 0u);
                wrote_content = true;
            } else {
                tripi_jb_json(&jb, m->v.obj.vals[k]);
            }
        }
        if (!wrote_content) {
            if (m->v.obj.len > 0u) tripi_jb_putc(&jb, ',');
            tripi_jb_puts(&jb, "\"content\":");
            tripi_jb_str(&jb, new_content ? new_content : "", new_content ? new_len : 0u);
        }
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_putc(&jb, ']');
    TriPiJson *copy = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    return copy;
}

/* Format separated recall evidence + private user query without mutating either input. */
static char *format_separated_recall_turn(
    const char *evidence,
    size_t evidence_len,
    const char *user_text,
    size_t user_len,
    bool is_preformatted_turn,
    size_t *out_len
) {
    if (out_len) *out_len = 0u;
    if (!evidence || evidence_len == 0u) return NULL;
    if (is_preformatted_turn) {
        char *cp = prompt_dup_n(evidence, evidence_len);
        if (cp && out_len) *out_len = evidence_len;
        return cp;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, evidence_len + user_len + 64u);
    if (!jb.buf) return NULL;
    tripi_jb_puts(&jb, "[Retrieved context]\n");
    tripi_jb_raw(&jb, evidence, evidence_len);
    tripi_jb_puts(&jb, "\n\n[User question]\n");
    if (user_text && user_len > 0u) tripi_jb_raw(&jb, user_text, user_len);
    if (out_len) *out_len = jb.len;
    return jb.buf;
}

/* ============================================================================
 * Unified Single Render + Tokenize Core (Prefix, Tail, Recall Budget, Count, Gen)
 * ============================================================================ */

typedef struct {
    const TriPiPromptModelCtx *model;
    const TriPiPromptRequest  *req;
    const char                *eff_tmpl;
    TriPiToolRoute             route;
    bool                       use_tool_prompt;
    bool                       use_jinja;
    const TriPiJinjaTemplate  *jinja_tmpl;
    const char                *jinja_bos_tok;
    const char                *jinja_eos_tok;
    bool                       enable_thinking;
    bool                       raw_mode;
    int                        eff_add_bos;
    const TriPiJson           *eff_jtool_choice;
    const TriPiJson           *jtools;
    const TriPiJson           *jresponse_format;
    bool                       has_media;
    int                        media_placeholder_count;
    char                       last_render_err[256];
} PromptRenderPlan;

static void flatten_content_with_placeholders(const TriPiJson *jc, const char *arch,
                                              const char *tmpl, TriPiJsonBuf *out) {
    if (!jc || jc->type == TRIPI_JSON_NULL) return;
    if (jc->type == TRIPI_JSON_STRING) {
        tripi_jb_raw(out, jc->v.str.s ? jc->v.str.s : "", jc->v.str.len);
        return;
    }
    if (jc->type != TRIPI_JSON_ARRAY) return;

    bool is_glimmer = (tmpl && (strcmp(tmpl, "muse-glimmer") == 0 || strcmp(tmpl, "glimmer") == 0)) ||
                      (arch && (strcmp(arch, "muse-glimmer") == 0 || strcmp(arch, "muse_glimmer") == 0));
    bool is_gemma4  = (tmpl && strcmp(tmpl, "gemma4") == 0) ||
                      (arch && (strcmp(arch, "gemma4") == 0 || strcmp(arch, "gemma3n") == 0));

    for (size_t i = 0; i < jc->v.arr.len; i++) {
        const TriPiJson *it = jc->v.arr.items[i];
        if (!it || it->type != TRIPI_JSON_OBJECT) continue;
        const char *itype = tripi_json_get_str(it, "type", "");
        if (tripi_json_get(it, "image") || tripi_json_get(it, "image_url") ||
            strcmp(itype, "image") == 0 || strcmp(itype, "input_image") == 0 ||
            strcmp(itype, "image_url") == 0) {
            if (is_glimmer)     tripi_jb_puts(out, "<|patch|>");
            else if (is_gemma4) tripi_jb_puts(out, "<|image|>");
            else                tripi_jb_puts(out, "<|vision_start|><|image_pad|><|vision_end|>");
        } else if (tripi_json_get(it, "video") || tripi_json_get(it, "video_url") ||
                   strcmp(itype, "video") == 0 || strcmp(itype, "input_video") == 0 ||
                   strcmp(itype, "video_url") == 0) {
            if (is_glimmer)     tripi_jb_puts(out, "<|video|>");
            else if (is_gemma4) tripi_jb_puts(out, "<|video|>");
            else                tripi_jb_puts(out, "<|vision_start|><|video_pad|><|vision_end|>");
        } else {
            const TriPiJson *jt = tripi_json_get(it, "text");
            if (jt && jt->type == TRIPI_JSON_STRING) {
                tripi_jb_raw(out, jt->v.str.s ? jt->v.str.s : "", jt->v.str.len);
            }
        }
    }
}

static TriPiJson *materialize_media_placeholders_in_msgs(
    const TriPiJson *msgs,
    const char *arch,
    const char *tmpl
) {
    if (!msgs || msgs->type != TRIPI_JSON_ARRAY) return NULL;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) return NULL;
    tripi_jb_putc(&jb, '[');
    for (size_t i = 0; i < msgs->v.arr.len; i++) {
        if (i > 0) tripi_jb_putc(&jb, ',');
        const TriPiJson *m = msgs->v.arr.items[i];
        const TriPiJson *jc = (m && m->type == TRIPI_JSON_OBJECT) ? tripi_json_get(m, "content") : NULL;
        if (m && m->type == TRIPI_JSON_OBJECT && jc && jc->type == TRIPI_JSON_ARRAY) {
            tripi_jb_putc(&jb, '{');
            bool first = true;
            for (size_t k = 0; k < m->v.obj.len; k++) {
                if (!first) tripi_jb_putc(&jb, ',');
                first = false;
                tripi_jb_cstr(&jb, m->v.obj.keys[k]);
                tripi_jb_putc(&jb, ':');
                if (strcmp(m->v.obj.keys[k], "content") == 0) {
                    TriPiJsonBuf fb;
                    tripi_jb_init(&fb, 128u);
                    if (fb.buf) {
                        flatten_content_with_placeholders(jc, arch, tmpl, &fb);
                        tripi_jb_str(&jb, fb.buf, fb.len);
                        tripi_jb_free(&fb);
                    } else {
                        tripi_jb_puts(&jb, "\"\"");
                    }
                } else {
                    tripi_jb_json(&jb, m->v.obj.vals[k]);
                }
            }
            tripi_jb_putc(&jb, '}');
        } else {
            tripi_jb_json(&jb, m);
        }
    }
    tripi_jb_putc(&jb, ']');
    TriPiJson *res = tripi_json_parse(jb.buf, jb.len);
    tripi_jb_free(&jb);
    return res;
}

static bool prompt_jinja_output_has_media_marker(const char *s, size_t len) {
    if (!s || len == 0u) return false;
    static const char *const k_markers[] = {
        "<|image_pad|>", "<|video_pad|>", "<|vision_start|>",
        "<|image|>", "<|video|>", "<|patch|>", "<image>", "<video>",
        "<start_of_image>", "<image_soft_token>"
    };
    for (size_t i = 0; i < sizeof(k_markers) / sizeof(k_markers[0]); i++) {
        size_t ml = strlen(k_markers[i]);
        if (ml <= len && memmem(s, len, k_markers[i], ml) != NULL) return true;
    }
    return false;
}

static char *render_plan_once(
    PromptRenderPlan *plan,
    const TriPiJson *msgs_arr,
    const TriPiMmPrepared *mm_opt,
    const char *raw_override,
    size_t raw_override_len,
    bool add_generation_prompt,
    bool include_assistant_prefill,
    size_t *out_len
) {
    if (out_len) *out_len = 0u;
    if (plan) plan->last_render_err[0] = '\0';
    char *pbuf = NULL;
    size_t plen = 0u;

    if (plan->raw_mode) {
        const char *src = raw_override ? raw_override : (plan->req->raw_prompt ? plan->req->raw_prompt : "");
        size_t slen = raw_override
                    ? raw_override_len
                    : (plan->req->raw_prompt
                       ? (plan->req->raw_prompt_len ? plan->req->raw_prompt_len : strlen(plan->req->raw_prompt))
                       : 0u);
        pbuf = prompt_dup_n(src, slen);
        if (!pbuf) return NULL;
        plen = slen;
        if (plan->jresponse_format && plan->req->client == TRIPI_PROMPT_CLIENT_OLLAMA) {
            pbuf = tripi_tools_apply_response_format(pbuf, &plen, plan->jresponse_format);
        }
    } else if (plan->use_jinja && plan->jinja_tmpl && msgs_arr) {
        if (!tripi_jinja_context_init || !tripi_jinja_render || !tripi_jinja_render_result_free) {
            snprintf(plan->last_render_err, sizeof(plan->last_render_err),
                     "jinja template interpreter is not linked in this build");
            return NULL;
        }
        TriPiJinjaContext jctx;
        tripi_jinja_context_init(&jctx);
        jctx.messages_json         = msgs_arr;
        jctx.tools_json            = plan->jtools;
        jctx.tool_choice_json      = plan->eff_jtool_choice;
        jctx.add_generation_prompt = add_generation_prompt;
        jctx.bos_token             = (plan->jinja_bos_tok && plan->jinja_bos_tok[0]) ? plan->jinja_bos_tok : NULL;
        jctx.eos_token             = (plan->jinja_eos_tok && plan->jinja_eos_tok[0]) ? plan->jinja_eos_tok : NULL;
        jctx.enable_thinking       = plan->req->enable_thinking_explicit ? (plan->enable_thinking ? 1 : 0) : -1;
        jctx.has_timestamp         = plan->req->has_jinja_timestamp;
        jctx.unix_timestamp_utc    = plan->req->jinja_unix_timestamp_utc;
        jctx.extra_vars_json       = plan->req->jchat_template_kwargs;

        TriPiJinjaRenderResult jres;
        memset(&jres, 0, sizeof(jres));
        TriPiJinjaError jerr;
        memset(&jerr, 0, sizeof(jerr));
        TriPiJinjaStatus jst = tripi_jinja_render(plan->jinja_tmpl, &jctx, NULL, &jres, &jerr);
        if (jst != TRIPI_JINJA_OK) {
            tripi_jinja_render_result_free(&jres);
            snprintf(plan->last_render_err, sizeof(plan->last_render_err), "%s",
                     jerr.message[0] ? jerr.message
                                     : (tripi_jinja_status_name ? tripi_jinja_status_name(jst) : "jinja render failed"));
            return NULL;
        }
        if (plan->has_media && add_generation_prompt && plan->media_placeholder_count > 0) {
            bool saw_parts      = (jres.stats.multimodal_parts_seen > 0u);
            bool rendered_parts = (jres.stats.multimodal_parts_rendered > 0u);
            bool has_marker     = prompt_jinja_output_has_media_marker(jres.output, jres.output_len);
            if (!rendered_parts || (mm_opt && mm_opt->has_media && !has_marker) ||
                (!saw_parts && !has_marker)) {
                tripi_jinja_render_result_free(&jres);
                snprintf(plan->last_render_err, sizeof(plan->last_render_err),
                         "jinja template does not emit multimodal splice placeholders for media inputs");
                return NULL;
            }
        }
        pbuf = jres.output;
        plen = jres.output_len;
        jres.output = NULL;
        jres.output_len = 0u;
        tripi_jinja_render_result_free(&jres);
        if (plan->jresponse_format && pbuf) {
            pbuf = tripi_tools_apply_response_format(pbuf, &plen, plan->jresponse_format);
        }
    } else if (plan->req->custom_render_fn && msgs_arr) {
        pbuf = plan->req->custom_render_fn(
            msgs_arr, plan->jtools, plan->eff_jtool_choice, plan->jresponse_format,
            plan->enable_thinking, add_generation_prompt, &plen,
            plan->req->custom_render_user);
    } else if (plan->use_tool_prompt && !mm_opt && msgs_arr) {
        if (plan->route.shell == TRIPI_TOOL_SHELL_GLIMMER) {
            pbuf = tripi_tools_render_glimmer(
                msgs_arr, plan->jtools, plan->eff_jtool_choice, plan->jresponse_format,
                plan->route.effort, plan->req->current_date,
                add_generation_prompt, 0, &plen);
        } else if (plan->route.shell == TRIPI_TOOL_SHELL_QWEN4) {
            pbuf = tripi_tools_render_qwen4(
                msgs_arr, plan->jtools, plan->eff_jtool_choice,
                plan->route.format, plan->route.effort,
                add_generation_prompt, 0, &plen);
        } else if (plan->route.shell == TRIPI_TOOL_SHELL_CHATML) {
            pbuf = tripi_tools_render_json_chatml(
                msgs_arr, plan->jtools, plan->eff_jtool_choice,
                plan->enable_thinking, add_generation_prompt, 0, &plen);
        } else {
            pbuf = tripi_tools_render_qwen35(
                msgs_arr, plan->jtools, plan->eff_jtool_choice,
                plan->enable_thinking, add_generation_prompt, 0, &plen);
        }
        if (plan->jresponse_format && plan->route.shell != TRIPI_TOOL_SHELL_GLIMMER && pbuf) {
            pbuf = tripi_tools_apply_response_format(pbuf, &plen, plan->jresponse_format);
        }
    } else if (mm_opt && mm_opt->has_media) {
        pbuf = tripi_chat_render(
            plan->model->arch, plan->eff_tmpl,
            mm_opt->text_msgs, mm_opt->n_messages,
            plan->enable_thinking, &plen);
        if (plan->jresponse_format && pbuf) {
            pbuf = tripi_tools_apply_response_format(pbuf, &plen, plan->jresponse_format);
        }
    } else if (msgs_arr && msgs_arr->type == TRIPI_JSON_ARRAY) {
        size_t nm = msgs_arr->v.arr.len;
        TriPiChatMessage *cmsgs = (TriPiChatMessage *)calloc(nm + 1u, sizeof(TriPiChatMessage));
        char **owned_flat = (char **)calloc(nm + 1u, sizeof(char *));
        if (!cmsgs || !owned_flat) {
            free(cmsgs);
            free(owned_flat);
            return NULL;
        }
        int out_nm = 0;
        for (size_t i = 0; i < nm; i++) {
            const TriPiJson *m = msgs_arr->v.arr.items[i];
            if (!m || m->type != TRIPI_JSON_OBJECT) continue;
            const char *role = tripi_json_get_str(m, "role", "user");
            const TriPiJson *jc = tripi_json_get(m, "content");
            if (jc && jc->type == TRIPI_JSON_STRING) {
                cmsgs[out_nm].role    = role;
                cmsgs[out_nm].content = jc->v.str.s ? jc->v.str.s : "";
            } else if (jc && jc->type == TRIPI_JSON_ARRAY) {
                TriPiJsonBuf fb;
                tripi_jb_init(&fb, 128u);
                if (fb.buf) {
                    flatten_content_with_placeholders(jc, plan->model->arch, plan->eff_tmpl, &fb);
                    owned_flat[out_nm]    = fb.buf;
                    cmsgs[out_nm].role    = role;
                    cmsgs[out_nm].content = fb.buf;
                } else {
                    cmsgs[out_nm].role    = role;
                    cmsgs[out_nm].content = "";
                }
            } else {
                cmsgs[out_nm].role    = role;
                cmsgs[out_nm].content = "";
            }
            out_nm++;
        }
        pbuf = tripi_chat_render(
            plan->model->arch, plan->eff_tmpl,
            cmsgs, out_nm, plan->enable_thinking, &plen);
        for (int i = 0; i < out_nm; i++) free(owned_flat[i]);
        free(owned_flat);
        free(cmsgs);
        if (plan->jresponse_format && pbuf) {
            pbuf = tripi_tools_apply_response_format(pbuf, &plen, plan->jresponse_format);
        }
    }

    if (pbuf && include_assistant_prefill && !plan->raw_mode &&
        plan->req->assistant_prefill && plan->req->assistant_prefill_len > 0u) {
        size_t aplen = plan->req->assistant_prefill_len;
        char *joined = (char *)realloc(pbuf, plen + aplen + 1u);
        if (!joined) {
            free(pbuf);
            return NULL;
        }
        memcpy(joined + plen, plan->req->assistant_prefill, aplen);
        plen += aplen;
        joined[plen] = '\0';
        pbuf = joined;
    }

    if (out_len) *out_len = pbuf ? plen : 0u;
    return pbuf;
}

typedef struct {
    PromptRenderPlan       *plan;
    const TriPiJson        *working_msgs;
    ssize_t                 last_user_idx;
} PromptRecallBudgetCtx;

/* Immutable recall budget counter: clones only working_msgs, never mutates caller inputs,
 * and invokes the EXACT same render_plan_once + tripi_tok_encode pipeline! */
static int32_t prompt_recall_count_toks_cb(const char *merged_user, size_t merged_len, void *vctx) {
    PromptRecallBudgetCtx *rc = (PromptRecallBudgetCtx *)vctx;
    if (!rc || !rc->plan || !rc->plan->model || !rc->plan->model->tok) return -1;

    char *pbuf = NULL;
    size_t plen = 0u;
    if (rc->plan->raw_mode) {
        pbuf = render_plan_once(rc->plan, NULL, NULL, merged_user, merged_len, true, false, &plen);
    } else {
        if (!rc->working_msgs || rc->last_user_idx < 0) return -1;
        TriPiJson *trial = clone_msgs_with_replaced_content(
            rc->working_msgs, (size_t)rc->last_user_idx, merged_user, merged_len);
        if (!trial) return -1;
        pbuf = render_plan_once(rc->plan, trial, NULL, NULL, 0u, true, true, &plen);
        tripi_json_free(trial);
    }
    if (!pbuf) return -1;
    int32_t *ids = NULL;
    int32_t nt = tripi_tok_encode(rc->plan->model->tok, pbuf, plen,
                                  rc->plan->eff_add_bos, true, &ids);
    free(ids);
    free(pbuf);
    return (nt > 0) ? nt : -1;
}

/* Exact multimodal token count matching tripi_mm_splice_prompt() without dequantizing embeddings. */
static int32_t count_spliced_mm_tokens(
    const TriPiTokenizer *tok,
    const char *rendered_prompt,
    size_t rendered_len,
    const TriPiMmPrepared *mm,
    int eff_add_bos,
    char *err,
    size_t err_cap
) {
    if (!tok || !rendered_prompt || !mm || !mm->has_media) return -1;
    int32_t total = 0;
    bool first_seg = true;
    int img_local_idx = 0;
    const char *cur = rendered_prompt;
    const char *end = rendered_prompt + rendered_len;
    for (int i = 0; i < mm->n_items; i++) {
        const char *mk = mm->markers[i];
        size_t mkl = strlen(mk);
        const char *hit = strstr(cur, mk);
        if (!hit || hit >= end) {
            prompt_set_err(err, err_cap, "rendered chat prompt lost media marker %s", mk);
            return -1;
        }
        size_t seg_len = (size_t)(hit - cur);
        if (seg_len > 0u || first_seg) {
            int32_t *seg_ids = NULL;
            int32_t sn = tripi_tok_encode(tok, cur, seg_len, first_seg ? eff_add_bos : 0, true, &seg_ids);
            free(seg_ids);
            if (sn < 0) return -1;
            total += sn;
            first_seg = false;
        }
        if (tripi_mm_count_item_tokens) {
            int32_t inc = tripi_mm_count_item_tokens(tok, mm, i, mm->item_is_video[i] ? 0 : img_local_idx++);
            if (inc < 0) {
                prompt_set_err(err, err_cap, "invalid multimodal item metadata while counting tokens");
                return -1;
            }
            total += inc;
        } else {
            for (int fi = 0; fi < mm->item_n_frames[i]; fi++) {
                total += 1 + mm->item_tok_counts[i][fi] + 1;
            }
        }
        cur = hit + mkl;
    }
    if (cur < end) {
        int32_t *tail_ids = NULL;
        int32_t tn = tripi_tok_encode(tok, cur, (size_t)(end - cur), first_seg ? eff_add_bos : 0, true, &tail_ids);
        free(tail_ids);
        if (tn < 0) return -1;
        total += tn;
    }
    return total;
}

/* ============================================================================
 * Stop String & Literal Hint Normalization
 * ============================================================================ */

static int add_stop_unique(TriPiPromptPrepared *out, const char *s, size_t slen,
                           char *err, size_t err_cap) {
    if (!s || slen == 0u) return 0;
    if (memchr(s, '\0', slen) != NULL) {
        prompt_set_err(err, err_cap, "stop string contains embedded NUL");
        return -1;
    }
    if (slen > TRIPI_REQ_OPTS_MAX_STOP_LEN) {
        prompt_set_err(err, err_cap, "stop string exceeds maximum length");
        return -1;
    }
    for (int i = 0; i < out->n_stops; i++) {
        if (strlen(out->owned_stops[i]) == slen && memcmp(out->owned_stops[i], s, slen) == 0) {
            return 0; /* already present */
        }
    }
    if (out->n_stops >= TRIPI_PROMPT_MAX_STOPS) return 0;

    char *cp = prompt_dup_n(s, slen);
    if (!cp) {
        prompt_set_err(err, err_cap, "out of memory allocating stop string");
        return -1;
    }
    char **ns = (char **)realloc(out->owned_stops, (size_t)(out->n_stops + 1) * sizeof(char *));
    if (!ns) { free(cp); prompt_set_err(err, err_cap, "out of memory"); return -1; }
    out->owned_stops = ns;
    const char **np = (const char **)realloc(out->stop_ptrs, (size_t)(out->n_stops + 1) * sizeof(const char *));
    if (!np) { free(cp); prompt_set_err(err, err_cap, "out of memory"); return -1; }
    out->stop_ptrs = np;

    out->owned_stops[out->n_stops] = cp;
    out->stop_ptrs[out->n_stops]   = cp;
    out->n_stops++;
    return 0;
}

static int normalize_stops(
    const TriPiPromptModelCtx *model,
    const TriPiPromptRequest *req,
    const char *eff_tmpl,
    bool raw_mode,
    TriPiPromptPrepared *out,
    char *err,
    size_t err_cap
) {
    /* 1. User custom stops from array */
    for (int i = 0; i < req->n_custom_stops; i++) {
        const char *s = req->custom_stops ? req->custom_stops[i] : NULL;
        if (s && s[0]) {
            if (add_stop_unique(out, s, strlen(s), err, err_cap) != 0) return -1;
        }
    }
    /* 2. User custom stops from JSON string/array */
    if (req->jstop && req->jstop->type != TRIPI_JSON_NULL) {
        if (req->jstop->type == TRIPI_JSON_STRING) {
            if (req->jstop->v.str.len > 0u) {
                if (add_stop_unique(out, req->jstop->v.str.s, req->jstop->v.str.len, err, err_cap) != 0) {
                    return -1;
                }
            }
        } else if (req->jstop->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0; i < req->jstop->v.arr.len; i++) {
                const TriPiJson *it = req->jstop->v.arr.items[i];
                if (!it || it->type == TRIPI_JSON_NULL) continue;
                if (it->type != TRIPI_JSON_STRING) {
                    prompt_set_err(err, err_cap, "stop array entries must be strings");
                    return -1;
                }
                if (it->v.str.len > 0u) {
                    if (add_stop_unique(out, it->v.str.s, it->v.str.len, err, err_cap) != 0) {
                        return -1;
                    }
                }
            }
        } else {
            prompt_set_err(err, err_cap, "stop must be a string or array of strings");
            return -1;
        }
    }
    /* 3. Model / template default stops when NOT in raw mode */
    if (!raw_mode) {
        if (model->default_stops) {
            if (model->n_default_stops > 0) {
                for (int i = 0; i < model->n_default_stops; i++) {
                    if (model->default_stops[i] && model->default_stops[i][0]) {
                        if (add_stop_unique(out, model->default_stops[i],
                                            strlen(model->default_stops[i]), err, err_cap) != 0) {
                            return -1;
                        }
                    }
                }
            } else {
                for (int i = 0; model->default_stops[i]; i++) {
                    if (model->default_stops[i][0]) {
                        if (add_stop_unique(out, model->default_stops[i],
                                            strlen(model->default_stops[i]), err, err_cap) != 0) {
                            return -1;
                        }
                    }
                }
            }
        } else {
            const char *const *dstops = tripi_chat_stop_strings(model->arch, eff_tmpl);
            if (dstops) {
                for (int i = 0; dstops[i]; i++) {
                    if (dstops[i][0]) {
                        if (add_stop_unique(out, dstops[i], strlen(dstops[i]), err, err_cap) != 0) {
                            return -1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

static int encode_literal_hints(
    const TriPiTokenizer *tok,
    const TriPiPromptRequest *req,
    TriPiPromptPrepared *out,
    char *err,
    size_t err_cap
) {
    const char *raw_items[TRIPI_PROMPT_MAX_LITERAL_HINTS];
    size_t      raw_lens[TRIPI_PROMPT_MAX_LITERAL_HINTS];
    size_t      n_items = 0u;

    if (req->jliteral_hints && req->jliteral_hints->type != TRIPI_JSON_NULL) {
        if (req->jliteral_hints->type != TRIPI_JSON_ARRAY) {
            prompt_set_err(err, err_cap, "literal_hints must be an array of strings");
            return -1;
        }
        if (req->jliteral_hints->v.arr.len > TRIPI_PROMPT_MAX_LITERAL_HINTS) {
            prompt_set_err(err, err_cap, "literal_hints exceeds maximum of %u entries",
                           TRIPI_PROMPT_MAX_LITERAL_HINTS);
            return -1;
        }
        for (size_t i = 0; i < req->jliteral_hints->v.arr.len; i++) {
            const TriPiJson *it = req->jliteral_hints->v.arr.items[i];
            const char *s = NULL;
            size_t slen = 0u;
            if (!it || !prompt_json_str_clean(it, &s, &slen)) {
                prompt_set_err(err, err_cap, "every literal_hints entry must be a clean string");
                return -1;
            }
            if (slen > TRIPI_PROMPT_MAX_HINT_BYTES) {
                prompt_set_err(err, err_cap, "literal_hints entry exceeds maximum length of %u bytes",
                               TRIPI_PROMPT_MAX_HINT_BYTES);
                return -1;
            }
            raw_items[n_items] = s;
            raw_lens[n_items]  = slen;
            n_items++;
        }
    } else if (req->literal_hints && req->n_literal_hints > 0u) {
        if (req->n_literal_hints > TRIPI_PROMPT_MAX_LITERAL_HINTS) {
            prompt_set_err(err, err_cap, "literal_hints exceeds maximum of %u entries",
                           TRIPI_PROMPT_MAX_LITERAL_HINTS);
            return -1;
        }
        for (size_t i = 0; i < req->n_literal_hints; i++) {
            const char *s = req->literal_hints[i];
            if (!s) {
                prompt_set_err(err, err_cap, "every literal_hints entry must be a non-NULL string");
                return -1;
            }
            size_t slen = strlen(s);
            if (slen > TRIPI_PROMPT_MAX_HINT_BYTES) {
                prompt_set_err(err, err_cap, "literal_hints entry exceeds maximum length of %u bytes",
                               TRIPI_PROMPT_MAX_HINT_BYTES);
                return -1;
            }
            raw_items[n_items] = s;
            raw_lens[n_items]  = slen;
            n_items++;
        }
    }

    if (n_items == 0u || !tok) return 0;

    int32_t cap = 256;
    int32_t len = 0;
    int32_t *hint_ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!hint_ids) {
        prompt_set_err(err, err_cap, "out of memory allocating literal_hints");
        return -1;
    }

    char sp_buf[TRIPI_PROMPT_MAX_HINT_BYTES + 4u];
    for (size_t i = 0; i < n_items && len < TRIPI_PROMPT_MAX_HINT_INTS; i++) {
        if (raw_lens[i] == 0u) continue;
        int variants = (raw_items[i][0] != ' ') ? 2 : 1;
        for (int v = 0; v < variants && len < TRIPI_PROMPT_MAX_HINT_INTS; v++) {
            const char *ts = raw_items[i];
            size_t tl = raw_lens[i];
            if (v == 1) {
                sp_buf[0] = ' ';
                memcpy(sp_buf + 1, raw_items[i], raw_lens[i]);
                sp_buf[1u + raw_lens[i]] = '\0';
                ts = sp_buf;
                tl = raw_lens[i] + 1u;
            }
            int32_t *enc = NULL;
            int32_t nenc = tripi_tok_encode(tok, ts, tl, 0, false, &enc);
            if (nenc >= 2 && enc) {
                int32_t need = nenc + 1;
                if (len + need <= TRIPI_PROMPT_MAX_HINT_INTS) {
                    if (len + need > cap) {
                        int32_t ncap = cap;
                        while (ncap < len + need) ncap *= 2;
                        if (ncap > TRIPI_PROMPT_MAX_HINT_INTS) ncap = TRIPI_PROMPT_MAX_HINT_INTS;
                        int32_t *nh = (int32_t *)realloc(hint_ids, (size_t)ncap * sizeof(int32_t));
                        if (!nh) {
                            free(enc);
                            free(hint_ids);
                            prompt_set_err(err, err_cap, "out of memory growing literal_hints");
                            return -1;
                        }
                        hint_ids = nh;
                        cap = ncap;
                    }
                    memcpy(hint_ids + len, enc, (size_t)nenc * sizeof(int32_t));
                    len += nenc;
                    hint_ids[len++] = -1;
                }
            }
            free(enc);
        }
    }

    if (len == 0) {
        free(hint_ids);
        return 0;
    }
    out->literal_hint_ids = hint_ids;
    out->literal_hint_len = len;
    return 0;
}

/* ============================================================================
 * Split-Prefix Exact Token Verification
 * ============================================================================ */

int32_t tripi_prompt_verify_split_prefix(
    const int32_t *prefix_ids,
    int32_t n_prefix,
    const int32_t *full_ids,
    int32_t n_full,
    int32_t *out_common,
    bool *out_shortened,
    TriPiPrefixReuseReason *out_reason
) {
    int32_t common = prompt_common_token_prefix(prefix_ids, n_prefix, full_ids, n_full);
    bool shortened = (n_prefix > 0 && common < n_prefix);
    if (out_common) *out_common = common;
    if (out_shortened) *out_shortened = shortened;

    if (n_prefix <= 0 || n_full <= 0) {
        if (out_reason) *out_reason = TRIPI_PREFIX_REUSE_DISABLED_NO_SPLIT;
        return 0;
    }
    if (common < TRIPI_PROMPT_MIN_PREFIX_TOKENS) {
        if (out_reason) {
            *out_reason = shortened ? TRIPI_PREFIX_REUSE_DISABLED_DIVERGED
                                    : TRIPI_PREFIX_REUSE_DISABLED_TOO_SHORT;
        }
        return 0;
    }
    if (common >= n_full) {
        if (out_reason) *out_reason = TRIPI_PREFIX_REUSE_DISABLED_EMPTY_TAIL;
        return 0;
    }
    if (out_reason) *out_reason = TRIPI_PREFIX_REUSE_ENABLED;
    return common;
}

/* ============================================================================
 * Shared Preparation & Count-Only Core
 * ============================================================================ */

static TriPiToolParserMode expected_parser_for_route(const TriPiToolRoute *route) {
    if (!route) return TRIPI_TOOL_PARSER_NONE;
    if (route->shell == TRIPI_TOOL_SHELL_GLIMMER) return TRIPI_TOOL_PARSER_GLIMMER_ATEM;
    if (route->shell == TRIPI_TOOL_SHELL_QWEN35)  return TRIPI_TOOL_PARSER_QWEN35_XML;
    if (route->shell == TRIPI_TOOL_SHELL_QWEN4) {
        return (route->format == TRIPI_TOOL_FMT_XML)
             ? TRIPI_TOOL_PARSER_QWEN4_XML
             : TRIPI_TOOL_PARSER_QWEN4_JSON;
    }
    if (route->shell == TRIPI_TOOL_SHELL_CHATML) return TRIPI_TOOL_PARSER_CHATML_JSON;
    return TRIPI_TOOL_PARSER_NONE;
}

static int prompt_prepare_core(
    const TriPiPromptModelCtx *model,
    const TriPiPromptRequest *req,
    bool count_only,
    TriPiPromptCountDynamicPolicy count_policy,
    TriPiPromptPrepared *out,
    bool *out_dynamic_recall_skipped,
    bool *out_dynamic_recall_resolved,
    char *err,
    size_t err_cap
) {
    double t0 = prompt_mono_ms();
    if (out_dynamic_recall_skipped) *out_dynamic_recall_skipped = false;
    if (out_dynamic_recall_resolved) *out_dynamic_recall_resolved = false;
    if (err && err_cap > 0u) err[0] = '\0';
    if (!model || !req || !out) {
        prompt_set_err(err, err_cap, "invalid arguments to tripi_prompt_prepare");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (!model->tok) {
        prompt_set_err(err, err_cap, "TriPiPromptModelCtx requires a non-NULL tokenizer");
        return -1;
    }

    snprintf(out->model_id, sizeof(out->model_id), "%s", model->model_id);
    snprintf(out->model_namespace, sizeof(out->model_namespace), "%s", model->model_namespace);
    snprintf(out->arch, sizeof(out->arch), "%s", model->arch);
    out->client   = req->client;
    out->is_chat  = req->is_chat;
    out->raw_mode = req->raw || !req->is_chat;

    /* 1. Validate tool_choice (supports both JSON and structured C controls, OpenAI + Ollama) */
    TriPiJson *synth_jtool_choice = NULL;
    const TriPiJson *eff_jtool_choice = req->jtool_choice;
    if (req->jtool_choice && req->jtool_choice->type != TRIPI_JSON_NULL) {
        if (tripi_prompt_parse_tool_choice(req->jtool_choice, &out->tool_choice_kind,
                                           out->forced_tool_name, sizeof(out->forced_tool_name),
                                           err, err_cap) != 0) {
            return -1;
        }
    } else {
        out->tool_choice_kind = req->tool_choice_kind;
        if (req->tool_choice_kind == TRIPI_TOOL_CHOICE_FUNCTION) {
            if (!req->forced_tool_name || !req->forced_tool_name[0]) {
                prompt_set_err(err, err_cap, "forced_tool_name is required for TRIPI_TOOL_CHOICE_FUNCTION");
                return -1;
            }
            snprintf(out->forced_tool_name, sizeof(out->forced_tool_name), "%s", req->forced_tool_name);
        }
        if (req->tool_choice_kind != TRIPI_TOOL_CHOICE_AUTO) {
            synth_jtool_choice = build_tool_choice_json(req->tool_choice_kind, out->forced_tool_name);
            if (!synth_jtool_choice) {
                prompt_set_err(err, err_cap, "out of memory building tool_choice");
                return -1;
            }
            eff_jtool_choice = synth_jtool_choice;
        }
    }

    /* Validate reasoning_effort conflict between top-level and reasoning.effort */
    const char *top_effort = (req->reasoning_effort && req->reasoning_effort[0]) ? req->reasoning_effort : NULL;
    if (req->reasoning_obj_effort && req->reasoning_obj_effort[0]) {
        if (top_effort && strcmp(top_effort, req->reasoning_obj_effort) != 0) {
            tripi_json_free(synth_jtool_choice);
            prompt_set_err(err, err_cap, "conflicting reasoning_effort controls");
            return -1;
        }
        top_effort = req->reasoning_obj_effort;
    }

    /* Effective template, P3 Jinja mode resolution & BOS policy */
    const char *tmpl_ov = (req->template_override && req->template_override[0])
                        ? req->template_override
                        : (model->template_override[0] ? model->template_override : NULL);
    bool eff_legacy_jinja = req->legacy_jinja_flag || model->legacy_jinja_flag;
    const char *builtin_detected = prompt_resolve_template_id(model->arch, model->default_template, NULL);
    const char *eff_tmpl = (tmpl_ov && tmpl_ov[0])
                         ? tmpl_ov
                         : (model->default_template[0] ? model->default_template : NULL);
    const char *resolved_tmpl = prompt_resolve_template_id(model->arch, model->default_template, tmpl_ov);
    snprintf(out->resolved_template, sizeof(out->resolved_template), "%s", resolved_tmpl);

    /* P3: Resolve explicit `--template jinja` vs deprecated `--jinja` compatibility */
    bool use_jinja = false;
    TriPiJinjaTemplate *jinja_tmpl = NULL;
    char *jinja_bos_tok = NULL;
    char *jinja_eos_tok = NULL;
    const char *jinja_raw_src = NULL;
    size_t jinja_raw_len = 0u;
    TriPiJinjaSourceOrigin jinja_src_origin = TRIPI_JINJA_SRC_NONE;
    if (req->jinja_template_source && req->jinja_template_source[0]) {
        jinja_raw_src    = req->jinja_template_source;
        jinja_raw_len    = req->jinja_template_source_len ? req->jinja_template_source_len : strlen(req->jinja_template_source);
        jinja_src_origin = TRIPI_JINJA_SRC_EXPLICIT_STRING;
    } else if (model->chat_template_source && model->chat_template_source[0]) {
        jinja_raw_src    = model->chat_template_source;
        jinja_raw_len    = model->chat_template_source_len ? model->chat_template_source_len : strlen(model->chat_template_source);
        jinja_src_origin = TRIPI_JINJA_SRC_GGUF_METADATA;
    } else if (model->gguf) {
        const char *gct = tripi_gguf_get_str(model->gguf, "tokenizer.chat_template", NULL);
        if (gct && gct[0]) {
            jinja_raw_src    = gct;
            jinja_raw_len    = strlen(gct);
            jinja_src_origin = TRIPI_JINJA_SRC_GGUF_METADATA;
        }
    }

    bool wants_jinja_mode = (!out->raw_mode && tmpl_ov && strcmp(tmpl_ov, "jinja") == 0);
    if (!out->raw_mode && (wants_jinja_mode || eff_legacy_jinja)) {
        if (!tripi_jinja_source_init || !tripi_jinja_source_free || !tripi_jinja_source_set ||
            !tripi_jinja_resolve_template_mode || !tripi_jinja_compile || !tripi_jinja_template_free) {
            if (wants_jinja_mode) {
                tripi_json_free(synth_jtool_choice);
                prompt_set_err(err, err_cap,
                               "template 'jinja' requested, but tripi_jinja interpreter is not linked");
                return -1;
            }
            if (eff_legacy_jinja) {
                out->jinja_deprecation_notice = true;
                snprintf(out->jinja_notice, sizeof(out->jinja_notice),
                         "warning: --jinja is deprecated and keeps built-in template '%s'; "
                         "use --template jinja to opt into embedded Jinja2 rendering",
                         builtin_detected);
            }
        } else {
            TriPiJinjaTemplateSource tsrc;
            tripi_jinja_source_init(&tsrc);
            TriPiJinjaError jerr;
            memset(&jerr, 0, sizeof(jerr));
            if (jinja_raw_src && jinja_raw_len > 0u) {
                TriPiJinjaStatus sst = tripi_jinja_source_set(
                    &tsrc, jinja_src_origin, jinja_raw_src, jinja_raw_len,
                    builtin_detected, NULL, &jerr);
                if (sst != TRIPI_JINJA_OK) {
                    tripi_jinja_source_free(&tsrc);
                    tripi_json_free(synth_jtool_choice);
                    prompt_set_err(err, err_cap, "%s",
                                   jerr.message[0] ? jerr.message : "invalid tokenizer.chat_template source");
                    return -1;
                }
            } else {
                snprintf(tsrc.detected_name, sizeof(tsrc.detected_name), "%s", builtin_detected);
            }
            TriPiTemplateModeResolution mres;
            memset(&mres, 0, sizeof(mres));
            TriPiJinjaStatus mst = tripi_jinja_resolve_template_mode(
                tmpl_ov, eff_legacy_jinja, &tsrc, &mres, &jerr);
            if (mst != TRIPI_JINJA_OK) {
                tripi_jinja_source_free(&tsrc);
                tripi_json_free(synth_jtool_choice);
                prompt_set_err(err, err_cap, "%s",
                               jerr.message[0] ? jerr.message : "failed to resolve jinja template mode");
                return -1;
            }
            if (mres.deprecation_notice_needed) {
                out->jinja_deprecation_notice = true;
                snprintf(out->jinja_notice, sizeof(out->jinja_notice), "%s", mres.notice);
            }
            if (mres.mode == TRIPI_TEMPLATE_MODE_JINJA) {
                TriPiJinjaStatus cst = tripi_jinja_compile(
                    tsrc.source, tsrc.source_len, NULL, &jinja_tmpl, &jerr);
                if (cst != TRIPI_JINJA_OK || !jinja_tmpl) {
                    tripi_jinja_source_free(&tsrc);
                    tripi_json_free(synth_jtool_choice);
                    prompt_set_err(err, err_cap, "%s",
                                   jerr.message[0] ? jerr.message : "unsupported or invalid Jinja2 chat template");
                    return -1;
                }
                use_jinja = true;
                out->used_jinja_template = true;
                snprintf(out->resolved_template, sizeof(out->resolved_template), "jinja");
            }
            tripi_jinja_source_free(&tsrc);
        }
    }

    int eff_add_bos = (req->add_bos >= -1) ? req->add_bos : model->default_add_bos;

    /* 2. Build immutable private working messages (when not raw_mode) */
    TriPiJson *working_msgs = NULL;
    bool has_media = false;
    const TriPiMmPrepared *active_mm = NULL;

    if (!out->raw_mode) {
        working_msgs = build_private_working_msgs(req, err, err_cap);
        if (!working_msgs) {
            if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
            tripi_json_free(synth_jtool_choice);
            return -1;
        }
        out->private_history_msgs = (int32_t)working_msgs->v.arr.len;
        has_media = (req->precomputed_mm && req->precomputed_mm->has_media) ||
                    tripi_mm_messages_have_media(working_msgs);
        out->has_media = has_media;
        if (has_media) {
            out->media_placeholder_count = count_media_placeholders_in_jmsgs(working_msgs);
            if (req->precomputed_mm && req->precomputed_mm->has_media) {
                active_mm = req->precomputed_mm;
                snprintf(out->media_digest, sizeof(out->media_digest), "%s",
                         active_mm->has_media_digest_v3 ? active_mm->media_digest_v3_hex
                                                        : active_mm->media_digest);
            } else if (count_only || req->media_placeholder_only) {
                /* Count-only & placeholder-only never touch media files, GPU, or VPU!
                 * In built-in mode, materialize deterministic media placeholders into our private
                 * working copy; in `--template jinja` mode, preserve structured content parts so
                 * string-only templates explicitly fail with TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED! */
                out->has_unencoded_media = true;
                if (!use_jinja) {
                    TriPiJson *ph_msgs = materialize_media_placeholders_in_msgs(
                        working_msgs, model->arch, eff_tmpl);
                    if (!ph_msgs) {
                        if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                        tripi_json_free(working_msgs);
                        tripi_json_free(synth_jtool_choice);
                        prompt_set_err(err, err_cap, "out of memory materializing media placeholders");
                        return -1;
                    }
                    tripi_json_free(working_msgs);
                    working_msgs = ph_msgs;
                }
            } else {
                if (req->has_mkkv || req->has_hybrid_state) {
                    if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                    tripi_json_free(working_msgs);
                    tripi_json_free(synth_jtool_choice);
                    prompt_set_err(err, err_cap, "mongrel_kv_v2 or hybrid state cannot be combined with multimodal media");
                    return -1;
                }
                if (!model->mm) {
                    if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                    tripi_json_free(working_msgs);
                    tripi_json_free(synth_jtool_choice);
                    prompt_set_err(err, err_cap,
                                   "multimodal input received, but loaded model has no --mmproj vision projector");
                    return -1;
                }
                double mt0 = prompt_mono_ms();
                char mm_err[256] = {0};
                int mm_rc = tripi_mm_prepare_messages_ex
                          ? tripi_mm_prepare_messages_ex(model->mm, working_msgs, model->H,
                                                         req->disable_vision_cache,
                                                         &out->owned_mm, mm_err, sizeof(mm_err))
                          : tripi_mm_prepare_messages(model->mm, working_msgs, model->H,
                                                      &out->owned_mm, mm_err, sizeof(mm_err));
                if (mm_rc != 0) {
                    tripi_mm_prepared_free(&out->owned_mm);
                    if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                    tripi_json_free(working_msgs);
                    tripi_json_free(synth_jtool_choice);
                    prompt_set_err(err, err_cap, "%s",
                                   mm_err[0] ? mm_err : "multimodal preprocessing failed");
                    return -1;
                }
                out->media_prepare_ms = prompt_mono_ms() - mt0;
                out->owns_mm = true;
                active_mm    = &out->owned_mm;
                snprintf(out->media_digest, sizeof(out->media_digest), "%s",
                         active_mm->has_media_digest_v3 ? active_mm->media_digest_v3_hex
                                                        : active_mm->media_digest);
            }
        }
    }

    /* 3. Route renderer & decouple output tool parser */
    bool enable_think = req->enable_thinking;
    bool has_tools = (req->jtools && req->jtools->type == TRIPI_JSON_ARRAY && req->jtools->v.arr.len > 0u);
    bool has_tool_msgs = false;
    bool tool_choice_none = (out->tool_choice_kind == TRIPI_TOOL_CHOICE_NONE);

    if (!out->raw_mode && working_msgs) {
        for (size_t i = 0; i < working_msgs->v.arr.len; i++) {
            const TriPiJson *m = working_msgs->v.arr.items[i];
            if (!m || m->type != TRIPI_JSON_OBJECT) continue;
            const char *r = tripi_json_get_str(m, "role", "");
            if (strcmp(r, "tool") == 0 || tripi_json_get(m, "tool_calls") != NULL) {
                has_tool_msgs = true;
                break;
            }
        }
    }

    bool has_tool_format_kw = (req->jchat_template_kwargs &&
                               req->jchat_template_kwargs->type == TRIPI_JSON_OBJECT &&
                               tripi_json_get(req->jchat_template_kwargs, "tool_call_format") != NULL);
    bool cli_tool_features = has_tools || has_tool_msgs || has_tool_format_kw ||
                             (top_effort != NULL) || (req->current_date && req->current_date[0]);
    bool eff_think_explicit = req->enable_thinking_explicit ||
                              (req->client == TRIPI_PROMPT_CLIENT_CLI && !cli_tool_features);

    const char *route_tmpl = use_jinja ? (model->default_template[0] ? model->default_template : NULL) : eff_tmpl;
    if (!out->raw_mode && !active_mm) {
        if (tripi_tools_route(model->arch, route_tmpl, req->jchat_template_kwargs,
                              enable_think, eff_think_explicit,
                              top_effort, &out->tool_route) != 0 ||
            out->tool_route.err != 0) {
            int rerr = out->tool_route.err;
            if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
            tripi_json_free(working_msgs);
            tripi_json_free(synth_jtool_choice);
            tripi_prompt_prepared_free(out);
            prompt_set_err(err, err_cap, "%s",
                           rerr == 1 ? "enable_thinking conflicts with reasoning_effort"
                                     : "invalid tool_call_format or reasoning_effort");
            return -1;
        }
        if (out->tool_route.shell == TRIPI_TOOL_SHELL_QWEN4) {
            enable_think = out->tool_route.enable_thinking;
        }
    }
    out->enable_thinking = enable_think;
    out->starts_in_think = (!out->raw_mode) && enable_think;
    if (req->has_hybrid_state && out->enable_thinking) {
        if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
        tripi_json_free(working_msgs);
        tripi_json_free(synth_jtool_choice);
        tripi_prompt_prepared_free(out);
        prompt_set_err(err, err_cap, "enable_thinking must be false when hybrid_state is active");
        return -1;
    }

    /* Preserve exact CLI A4 defaults: CLI without tools/tool_msgs/tool_call_format/effort uses
     * tripi_chat_render(); OpenAI & Ollama preserve their exact tool-shell routing! */
    bool qwen4_special_effort = (out->tool_route.shell == TRIPI_TOOL_SHELL_QWEN4 &&
                                 strcmp(out->tool_route.effort, "off") != 0 &&
                                 strcmp(out->tool_route.effort, "high") != 0);

    if (out->raw_mode || active_mm || req->custom_render_fn || use_jinja) {
        out->use_tool_prompt = false;
    } else if (req->client == TRIPI_PROMPT_CLIENT_CLI && !cli_tool_features) {
        out->use_tool_prompt = false;
    } else if (out->tool_route.shell != TRIPI_TOOL_SHELL_LEGACY) {
        out->use_tool_prompt = (out->tool_route.shell == TRIPI_TOOL_SHELL_QWEN35 ||
                                out->tool_route.shell == TRIPI_TOOL_SHELL_GLIMMER ||
                                qwen4_special_effort || has_tools || has_tool_msgs ||
                                has_tool_format_kw);
    } else {
        out->use_tool_prompt = false;
    }
    out->use_qwen4_prompt = out->use_tool_prompt && (out->tool_route.shell == TRIPI_TOOL_SHELL_QWEN4);

    /* Decoupled output tool parser selection (--tool-parser) */
    TriPiToolParserMode requested_parser =
        (req->tool_parser_explicit || req->tool_parser != TRIPI_TOOL_PARSER_AUTO)
            ? req->tool_parser
            : model->default_tool_parser;
    if ((int)requested_parser < (int)TRIPI_TOOL_PARSER_AUTO ||
        (int)requested_parser > (int)TRIPI_TOOL_PARSER_NONE) {
        if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
        tripi_json_free(working_msgs);
        tripi_json_free(synth_jtool_choice);
        tripi_prompt_prepared_free(out);
        prompt_set_err(err, err_cap, "invalid tool_parser mode");
        return -1;
    }
    out->requested_tool_parser    = requested_parser;
    out->renderer_expected_parser = expected_parser_for_route(&out->tool_route);

    bool auto_parse_tools = false;
    if (!out->raw_mode && !tool_choice_none && out->tool_route.shell != TRIPI_TOOL_SHELL_LEGACY) {
        auto_parse_tools = (has_tools || has_tool_msgs);
        if (req->client == TRIPI_PROMPT_CLIENT_OLLAMA && prompt_arch_is_nemotron_h(model->arch)) {
            auto_parse_tools = true;
        }
    }

    if (requested_parser == TRIPI_TOOL_PARSER_NONE) {
        out->resolved_tool_parser = TRIPI_TOOL_PARSER_NONE;
        out->parse_tools          = false;
        out->glimmer_mode         = (!out->raw_mode && out->use_tool_prompt &&
                                     out->tool_route.shell == TRIPI_TOOL_SHELL_GLIMMER);
    } else if (requested_parser == TRIPI_TOOL_PARSER_AUTO) {
        out->resolved_tool_parser = TRIPI_TOOL_PARSER_AUTO;
        out->parse_tools          = auto_parse_tools;
        out->glimmer_mode         = (!out->raw_mode && out->tool_route.shell == TRIPI_TOOL_SHELL_GLIMMER &&
                                     (out->use_tool_prompt || req->client != TRIPI_PROMPT_CLIENT_CLI));
    } else {
        /* Explicit parser format overrides renderer-inferred parser! */
        out->resolved_tool_parser = requested_parser;
        out->parse_tools          = !tool_choice_none;
        out->glimmer_mode         = (requested_parser == TRIPI_TOOL_PARSER_GLIMMER_ATEM);
    }

    if (req->max_tool_calls > 0) {
        out->max_tool_calls = req->max_tool_calls;
    } else {
        out->max_tool_calls = req->parallel_tool_calls ? 0 : 1;
    }

    /* Decode BOS/EOS strings for Jinja rendering & digest computation (uses exported tripi_tok_decode) */
    if (use_jinja && model->tok) {
        int32_t bid = tripi_tok_bos_id(model->tok);
        int32_t eid = tripi_tok_eos_id(model->tok);
        size_t bl = 0u, el = 0u;
        if (bid >= 0) jinja_bos_tok = tripi_tok_decode(model->tok, &bid, 1, false, &bl);
        if (eid >= 0) jinja_eos_tok = tripi_tok_decode(model->tok, &eid, 1, false, &el);
    }

    /* Renderer digest (distinct from output parser; captures template + options for E2 v2 keys) */
    if (out->raw_mode) {
        snprintf(out->renderer_digest, sizeof(out->renderer_digest), "raw");
    } else if (use_jinja && tripi_jinja_compute_digest && tripi_jinja_context_init &&
               tripi_jinja_digest_options_from_context) {
        TriPiJinjaContext dctx;
        tripi_jinja_context_init(&dctx);
        dctx.tools_json            = req->jtools;
        dctx.tool_choice_json      = eff_jtool_choice;
        dctx.add_generation_prompt = true;
        dctx.bos_token             = (jinja_bos_tok && jinja_bos_tok[0]) ? jinja_bos_tok : NULL;
        dctx.eos_token             = (jinja_eos_tok && jinja_eos_tok[0]) ? jinja_eos_tok : NULL;
        dctx.enable_thinking       = req->enable_thinking_explicit ? (out->enable_thinking ? 1 : 0) : -1;
        dctx.has_timestamp         = req->has_jinja_timestamp;
        dctx.unix_timestamp_utc    = req->jinja_unix_timestamp_utc;
        dctx.extra_vars_json       = req->jchat_template_kwargs;
        TriPiJinjaDigestOptions dopts;
        tripi_jinja_digest_options_from_context(&dctx, &dopts);
        if (tripi_jinja_compute_digest(jinja_raw_src, jinja_raw_len, &dopts,
                                       out->jinja_digest_hex,
                                       out->renderer_digest,
                                       sizeof(out->renderer_digest)) != TRIPI_JINJA_OK) {
            free(jinja_bos_tok);
            free(jinja_eos_tok);
            if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
            tripi_json_free(working_msgs);
            tripi_json_free(synth_jtool_choice);
            tripi_prompt_prepared_free(out);
            prompt_set_err(err, err_cap, "failed to compute Jinja template cache digest");
            return -1;
        }
    } else if (out->use_qwen4_prompt) {
        snprintf(out->renderer_digest, sizeof(out->renderer_digest), "qwen4:%s", out->tool_route.effort);
    } else if (out->use_tool_prompt && out->tool_route.shell == TRIPI_TOOL_SHELL_GLIMMER) {
        snprintf(out->renderer_digest, sizeof(out->renderer_digest), "muse-glimmer:%s", out->tool_route.effort);
    } else {
        snprintf(out->renderer_digest, sizeof(out->renderer_digest), "%s", out->resolved_template);
    }

    /* 4. Normalize stops and literal hints */
    const char *stops_tmpl = use_jinja ? (model->default_template[0] ? model->default_template : NULL) : eff_tmpl;
    if (normalize_stops(model, req, stops_tmpl, out->raw_mode, out, err, err_cap) != 0) {
        free(jinja_bos_tok);
        free(jinja_eos_tok);
        if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
        tripi_json_free(working_msgs);
        tripi_json_free(synth_jtool_choice);
        tripi_prompt_prepared_free(out);
        return -1;
    }
    if (!count_only) {
        if (encode_literal_hints(model->tok, req, out, err, err_cap) != 0) {
            free(jinja_bos_tok);
            free(jinja_eos_tok);
            if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
            tripi_json_free(working_msgs);
            tripi_json_free(synth_jtool_choice);
            tripi_prompt_prepared_free(out);
            return -1;
        }
    }

    /* 5. Build unified render plan */
    PromptRenderPlan plan;
    memset(&plan, 0, sizeof(plan));
    plan.model                   = model;
    plan.req                     = req;
    plan.eff_tmpl                = eff_tmpl;
    plan.route                   = out->tool_route;
    plan.use_tool_prompt         = out->use_tool_prompt;
    plan.use_jinja               = use_jinja;
    plan.jinja_tmpl              = jinja_tmpl;
    plan.jinja_bos_tok           = jinja_bos_tok;
    plan.jinja_eos_tok           = jinja_eos_tok;
    plan.enable_thinking         = out->enable_thinking;
    plan.raw_mode                = out->raw_mode;
    plan.eff_add_bos             = eff_add_bos;
    plan.eff_jtool_choice        = eff_jtool_choice;
    plan.jtools                  = req->jtools;
    plan.jresponse_format        = req->jresponse_format;
    plan.has_media               = has_media;
    plan.media_placeholder_count = out->media_placeholder_count;

    /* 6. Determine private stable prefix boundary & render prefix strictly from private history
     *    (NO later messages, NO recall evidence, NO assistant prefill!) */
    size_t pmsgs = 0u;
    if (!out->raw_mode && working_msgs && !has_media && !req->has_mkkv &&
        !req->has_hybrid_state && !req->disable_prefix_reuse) {
        if (plan.use_tool_prompt || req->custom_render_fn || use_jinja) {
            pmsgs = tripi_tools_prefix_msg_count(working_msgs);
        } else {
            ssize_t last_u = find_last_user_string_msg_index(working_msgs);
            if (last_u > 0) pmsgs = (size_t)last_u;
        }
    }
    out->stable_prefix_msgs = (int32_t)pmsgs;

    if (pmsgs > 0u) {
        TriPiJson *prefix_slice = clone_msg_prefix_slice(working_msgs, pmsgs);
        if (prefix_slice) {
            out->rendered_prefix = render_plan_once(&plan, prefix_slice, NULL, NULL, 0u,
                                                    false, false, &out->rendered_prefix_len);
            tripi_json_free(prefix_slice);
        }
    }

    /* 7. Render & tokenize base prompt (private history alone, BEFORE any recall evidence) */
    size_t base_len = 0u;
    char *base_rendered = render_plan_once(&plan, working_msgs, active_mm, NULL, 0u,
                                           true, true, &base_len);
    if (!base_rendered) {
        free(jinja_bos_tok);
        free(jinja_eos_tok);
        if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
        tripi_json_free(working_msgs);
        tripi_json_free(synth_jtool_choice);
        tripi_prompt_prepared_free(out);
        prompt_set_err(err, err_cap, "%s",
                       plan.last_render_err[0] ? plan.last_render_err : "failed to render prompt");
        return -1;
    }

    /* 8. Strictly separated recall evidence handling (explicit evidence OR dynamic store/hook) */
    char *recall_merged_turn = NULL;
    size_t recall_merged_len = 0u;
    ssize_t last_user_idx = (!out->raw_mode && working_msgs)
                          ? find_last_user_string_msg_index(working_msgs) : -1;

    bool has_explicit_evidence = (req->recall_evidence.text && req->recall_evidence.len > 0u);
    bool has_dynamic_source    = (req->recall_store != NULL || req->recall_query_fn != NULL);
    bool want_dynamic_recall   = (!has_explicit_evidence && !has_media && has_dynamic_source &&
                                  (req->use_recall_explicit ? req->use_recall : true));

    if (has_explicit_evidence && !has_media) {
        out->recall_attempted = true;
        out->recall_top_score = req->recall_evidence.top_score;
        out->recall_query_ms  = req->recall_evidence.query_ms;
        if (req->recall_evidence.sources_csv && req->recall_evidence.sources_csv[0]) {
            snprintf(out->recall_sources_csv, sizeof(out->recall_sources_csv), "%s",
                     req->recall_evidence.sources_csv);
        }
        const char *orig_u = NULL;
        size_t orig_ulen = 0u;
        if (out->raw_mode) {
            orig_u    = req->raw_prompt ? req->raw_prompt : "";
            orig_ulen = req->raw_prompt ? (req->raw_prompt_len ? req->raw_prompt_len : strlen(req->raw_prompt)) : 0u;
        } else if (last_user_idx >= 0) {
            const TriPiJson *um = working_msgs->v.arr.items[last_user_idx];
            const TriPiJson *uc = tripi_json_get(um, "content");
            if (uc && uc->type == TRIPI_JSON_STRING) {
                orig_u    = uc->v.str.s;
                orig_ulen = uc->v.str.len;
            }
        }
        if (out->raw_mode || last_user_idx >= 0) {
            recall_merged_turn = format_separated_recall_turn(
                req->recall_evidence.text, req->recall_evidence.len,
                orig_u, orig_ulen, req->recall_evidence.is_preformatted_turn,
                &recall_merged_len);
            if (recall_merged_turn) out->recall_injected = true;
        }
    } else if (want_dynamic_recall) {
        if (count_only && count_policy == TRIPI_COUNT_DYNAMIC_STATIC_ONLY) {
            if (out_dynamic_recall_skipped) *out_dynamic_recall_skipped = true;
        } else {
            const char *query_s = NULL;
            size_t query_len = 0u;
            if (out->raw_mode) {
                query_s   = req->raw_prompt;
                query_len = req->raw_prompt
                          ? (req->raw_prompt_len ? req->raw_prompt_len : strlen(req->raw_prompt)) : 0u;
            } else if (last_user_idx >= 0) {
                const TriPiJson *um = working_msgs->v.arr.items[last_user_idx];
                const TriPiJson *uc = tripi_json_get(um, "content");
                if (uc && uc->type == TRIPI_JSON_STRING) {
                    query_s   = uc->v.str.s;
                    query_len = uc->v.str.len;
                }
            }
            if (query_s && query_len > 0u) {
                out->recall_attempted = true;
                int32_t *base_ids_tmp = NULL;
                int32_t base_toks = tripi_tok_encode(model->tok, base_rendered, base_len,
                                                     eff_add_bos, true, &base_ids_tmp);
                free(base_ids_tmp);
                if (base_toks < 1) base_toks = (int32_t)(base_len / 4u + 1u);
                int32_t eff_tmax = (model->tmax > 0) ? model->tmax : 4096;
                int32_t max_prompt_toks = 0;
                size_t dyn_max_chars = 0u;
                int32_t avail_toks = tripi_recall_compute_budget(
                    eff_tmax, model->effective_context_window,
                    base_toks, req->max_new > 0 ? req->max_new : 128,
                    &max_prompt_toks, &dyn_max_chars);

                PromptRecallBudgetCtx rctx = {
                    .plan          = &plan,
                    .working_msgs  = working_msgs,
                    .last_user_idx = last_user_idx,
                };

                if (avail_toks > 0 && dyn_max_chars > 0u) {
                    double qt0 = prompt_mono_ms();
                    if (req->recall_query_fn) {
                        bool inj = false;
                        double top_sc = 0.0;
                        int qrc = req->recall_query_fn(
                            query_s, query_len, max_prompt_toks, dyn_max_chars,
                            prompt_recall_count_toks_cb, &rctx, count_only,
                            req->recall_query_user,
                            &inj, &recall_merged_turn, &recall_merged_len,
                            &top_sc, out->recall_sources_csv, sizeof(out->recall_sources_csv));
                        out->recall_query_ms = prompt_mono_ms() - qt0;
                        out->recall_top_score = top_sc;
                        if (qrc == 0 && inj && recall_merged_turn) {
                            out->recall_injected = true;
                        } else {
                            free(recall_merged_turn);
                            recall_merged_turn = NULL;
                            recall_merged_len  = 0u;
                        }
                        if (out_dynamic_recall_resolved) *out_dynamic_recall_resolved = true;
                    } else if (req->recall_store) {
                        bool handled_corpus_stats = false;
                        if (req->recall_corpus_stats &&
                            tripi_recall_store_corpus_stats_enabled(req->recall_store)) {
                            size_t stats_k = 10u;
                            if (tripi_recall_query_wants_corpus_stats(query_s, query_len, &stats_k)) {
                                TriPiRecallCorpusStatsResult cstats;
                                memset(&cstats, 0, sizeof(cstats));
                                if (tripi_recall_store_query_corpus_stats(
                                        req->recall_store, NULL, stats_k,
                                        false, true, 2u, &cstats) == 0 &&
                                    cstats.count > 0u) {
                                    out->recall_query_ms = prompt_mono_ms() - qt0;
                                    if (out_dynamic_recall_resolved) *out_dynamic_recall_resolved = true;
                                    if (tripi_recall_pack_corpus_stats_turn(
                                            &cstats, query_s, query_len,
                                            dyn_max_chars, max_prompt_toks,
                                            prompt_recall_count_toks_cb, &rctx,
                                            &recall_merged_turn, &recall_merged_len,
                                            out->recall_sources_csv,
                                            sizeof(out->recall_sources_csv)) == 0 &&
                                        recall_merged_turn) {
                                        out->recall_injected              = true;
                                        out->recall_top_score             = 100.0;
                                        out->recall_corpus_stats_used     = true;
                                        out->recall_corpus_total_terms    = cstats.total_terms;
                                        out->recall_corpus_distinct_terms = cstats.distinct_terms;
                                        handled_corpus_stats              = true;
                                    }
                                }
                                tripi_recall_corpus_stats_result_free(&cstats);
                            }
                        }
                        if (!handled_corpus_stats) {
                            TriPiRecallHit *hits = NULL;
                            int nh = 0;
                            int top_k = (req->recall_top_k > 0) ? req->recall_top_k : 4;
                            int qrc = tripi_recall_store_query(req->recall_store, query_s, query_len,
                                                               top_k, true, &hits, &nh);
                            out->recall_query_ms = prompt_mono_ms() - qt0;
                            if (out_dynamic_recall_resolved) *out_dynamic_recall_resolved = true;
                            if (qrc == 0 && nh > 0) {
                                out->recall_top_score = hits[0].relevance_score;
                                double eff_min = req->recall_min_score_explicit
                                               ? req->recall_min_score
                                               : (req->recall_auto_triggered ? TRIPI_RECALL_DEFAULT_MIN_SCORE : 0.0);
                                if (eff_min <= 0.0 || out->recall_top_score >= eff_min) {
                                    if (tripi_recall_pack_user_turn_ex(
                                            req->recall_store, query_s, query_len,
                                            hits, nh, dyn_max_chars, max_prompt_toks,
                                            prompt_recall_count_toks_cb, &rctx, false,
                                            &recall_merged_turn, &recall_merged_len,
                                            out->recall_sources_csv, sizeof(out->recall_sources_csv)) == 0 &&
                                        recall_merged_turn) {
                                        out->recall_injected = true;
                                    }
                                }
                            }
                            tripi_recall_hits_free(hits, nh);
                        }
                    }
                }
            }
        }
    }

    /* 9. Compute final rendered prompt & exact token IDs (reusing base when no recall injected) */
    int32_t *base_ids = NULL;
    int32_t n_base = 0;
    if (active_mm && active_mm->has_media) {
        if (!count_only && !req->skip_media_splice && model->gguf) {
            char serr[256] = {0};
            int s_rc = tripi_mm_splice_prompt_ex
                ? tripi_mm_splice_prompt_ex(
                    model->arch, model->gguf, model->tok,
                    base_rendered, base_len, active_mm, eff_add_bos, model->H, model->tmax,
                    &out->prompt_ids, &out->prompt_embeds, &out->n_prompt,
                    serr, sizeof(serr))
                : tripi_mm_splice_prompt(
                    model->arch, model->gguf, model->tok,
                    base_rendered, base_len, active_mm, model->H, model->tmax,
                    &out->prompt_ids, &out->prompt_embeds, &out->n_prompt,
                    serr, sizeof(serr));
            if (s_rc != 0) {
                free(jinja_bos_tok);
                free(jinja_eos_tok);
                if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                free(recall_merged_turn);
                free(base_rendered);
                tripi_json_free(working_msgs);
                tripi_json_free(synth_jtool_choice);
                tripi_prompt_prepared_free(out);
                prompt_set_err(err, err_cap, "%s",
                               serr[0] ? serr : "failed to splice multimodal embeddings");
                return -1;
            }
            n_base = out->n_prompt;
            if (active_mm->vis_arch == 6 /* TRIPI_VIS_ARCH_MINICPMV47 */) {
                int32_t m_sec[3] = { 11, 11, 10 };
                int64_t rot_dim = tripi_gguf_arch_i64(model->gguf, "rope.dimension_count", 0);
                if (rot_dim <= 0) rot_dim = tripi_gguf_arch_i64(model->gguf, "attention.key_length", 0);
                int64_t half_lim = (rot_dim > 0) ? (rot_dim / 2) : 256;
                if (half_lim > 256) half_lim = 256;
                bool sec_ok = (half_lim > 0);
                const TriPiGgufKv *ks = tripi_gguf_arch_kv(model->gguf, "rope.dimension_sections");
                if (ks) {
                    if (ks->vtype != TRIPI_GGUF_TYPE_ARRAY || ks->v.arr.count < 3u) {
                        sec_ok = false;
                    } else {
                        int64_t s0 = tripi_gguf_arr_i64(&ks->v.arr, 0);
                        int64_t s1 = tripi_gguf_arr_i64(&ks->v.arr, 1);
                        int64_t s2 = tripi_gguf_arr_i64(&ks->v.arr, 2);
                        if (s0 <= 0 || s1 <= 0 || s2 <= 0 ||
                            s0 > half_lim || s1 > half_lim || s2 > half_lim ||
                            s0 + s1 + s2 > half_lim) {
                            sec_ok = false;
                        } else {
                            m_sec[0] = (int32_t)s0;
                            m_sec[1] = (int32_t)s1;
                            m_sec[2] = (int32_t)s2;
                        }
                    }
                } else if ((int64_t)m_sec[0] + (int64_t)m_sec[1] + (int64_t)m_sec[2] > half_lim) {
                    sec_ok = false;
                }
                int32_t *mpos = NULL;
                int32_t mdelta = 0;
                int32_t last_frame_end = 0;
                int mrope_rc = -1;
                if (sec_ok && out->prompt_ids && out->n_prompt > 0) {
                    if (tripi_mm_compute_canvas_mrope_ex) {
                        mrope_rc = tripi_mm_compute_canvas_mrope_ex(
                            model->tok, active_mm, out->prompt_ids, out->n_prompt,
                            0, 0, &mpos, &mdelta, &last_frame_end);
                    } else if (tripi_mm_compute_canvas_mrope) {
                        mrope_rc = tripi_mm_compute_canvas_mrope(
                            model->tok, active_mm, out->prompt_ids, out->n_prompt,
                            &mpos, &mdelta);
                    }
                }
                if (mrope_rc != 0 || !mpos) {
                    free(mpos);
                    free(jinja_bos_tok);
                    free(jinja_eos_tok);
                    if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                    free(recall_merged_turn);
                    free(base_rendered);
                    tripi_json_free(working_msgs);
                    tripi_json_free(synth_jtool_choice);
                    tripi_prompt_prepared_free(out);
                    prompt_set_err(err, err_cap,
                                   sec_ok ? "failed to compute MiniCPM-V-4.7 Canvas M-RoPE positions"
                                          : "invalid rope.dimension_sections for MiniCPM-V-4.7 Canvas M-RoPE");
                    return -1;
                }
                out->prompt_mrope_pos    = mpos;
                out->prompt_mrope_delta  = mdelta;
                out->prompt_mrope_sec[0] = m_sec[0];
                out->prompt_mrope_sec[1] = m_sec[1];
                out->prompt_mrope_sec[2] = m_sec[2];
                out->has_mrope           = true;
                out->mm_last_frame_end   = last_frame_end;
            }
        } else {
            n_base = count_spliced_mm_tokens(model->tok, base_rendered, base_len,
                                             active_mm, eff_add_bos, err, err_cap);
            if (n_base < 0) {
                free(jinja_bos_tok);
                free(jinja_eos_tok);
                if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                free(recall_merged_turn);
                free(base_rendered);
                tripi_json_free(working_msgs);
                tripi_json_free(synth_jtool_choice);
                tripi_prompt_prepared_free(out);
                return -1;
            }
            out->n_prompt = n_base;
        }
        out->rendered_prompt    = base_rendered;
        out->rendered_len       = base_len;
        out->base_prompt_tokens = n_base;
    } else {
        n_base = tripi_tok_encode(model->tok, base_rendered, base_len, eff_add_bos, true, &base_ids);
        if (n_base < 0) {
            free(jinja_bos_tok);
            free(jinja_eos_tok);
            if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
            free(base_ids);
            free(recall_merged_turn);
            free(base_rendered);
            tripi_json_free(working_msgs);
            tripi_json_free(synth_jtool_choice);
            tripi_prompt_prepared_free(out);
            prompt_set_err(err, err_cap, "tokenization failed");
            return -1;
        }
        out->base_prompt_tokens = n_base;

        if (out->recall_injected && recall_merged_turn) {
            size_t final_len = 0u;
            char *final_rendered = NULL;
            if (out->raw_mode) {
                final_rendered = render_plan_once(&plan, NULL, NULL,
                                                  recall_merged_turn, recall_merged_len,
                                                  true, false, &final_len);
            } else {
                TriPiJson *msgs_with_recall = clone_msgs_with_replaced_content(
                    working_msgs, (size_t)last_user_idx,
                    recall_merged_turn, recall_merged_len);
                if (msgs_with_recall) {
                    final_rendered = render_plan_once(&plan, msgs_with_recall, NULL, NULL, 0u,
                                                      true, true, &final_len);
                    tripi_json_free(msgs_with_recall);
                }
            }
            free(base_ids);
            free(base_rendered);
            base_ids = NULL;
            base_rendered = NULL;
            if (!final_rendered) {
                free(jinja_bos_tok);
                free(jinja_eos_tok);
                if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                free(recall_merged_turn);
                tripi_json_free(working_msgs);
                tripi_json_free(synth_jtool_choice);
                tripi_prompt_prepared_free(out);
                prompt_set_err(err, err_cap, "%s",
                               plan.last_render_err[0] ? plan.last_render_err : "failed to render recall-augmented prompt");
                return -1;
            }
            int32_t *final_ids = NULL;
            int32_t n_final = tripi_tok_encode(model->tok, final_rendered, final_len,
                                               eff_add_bos, true, &final_ids);
            if (n_final < 0) {
                free(jinja_bos_tok);
                free(jinja_eos_tok);
                if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                free(final_ids);
                free(final_rendered);
                free(recall_merged_turn);
                tripi_json_free(working_msgs);
                tripi_json_free(synth_jtool_choice);
                tripi_prompt_prepared_free(out);
                prompt_set_err(err, err_cap, "tokenization of recall-augmented prompt failed");
                return -1;
            }
            out->rendered_prompt        = final_rendered;
            out->rendered_len           = final_len;
            out->prompt_ids             = final_ids;
            out->n_prompt               = n_final;
            out->recall_evidence_tokens = (n_final > n_base) ? (n_final - n_base) : 0;
        } else {
            out->rendered_prompt        = base_rendered;
            out->rendered_len           = base_len;
            out->prompt_ids             = base_ids;
            out->n_prompt               = n_base;
            out->recall_evidence_tokens = 0;
        }
    }
    free(recall_merged_turn);
    recall_merged_turn = NULL;

    /* 10. Context bounds enforcement (matching CLI/server exact family rules) */
    out->clamped_max_new = req->max_new;
    if (req->enforce_context_limit) {
        if (model->family == TRIPI_FAMILY_PIXELLM) {
            if (out->n_prompt < 0 || (model->tmax > 0 && out->n_prompt >= model->tmax)) {
                free(jinja_bos_tok);
                free(jinja_eos_tok);
                if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                tripi_json_free(working_msgs);
                tripi_json_free(synth_jtool_choice);
                tripi_prompt_prepared_free(out);
                prompt_set_err(err, err_cap, "prompt exceeds PixelLM context limit");
                return -1;
            }
            if (model->tmax > 0 && out->clamped_max_new > 0 &&
                out->n_prompt + out->clamped_max_new > model->tmax) {
                out->clamped_max_new = model->tmax - out->n_prompt;
            }
        } else {
            if (out->n_prompt <= 0 || (model->tmax > 0 && out->n_prompt >= model->tmax)) {
                free(jinja_bos_tok);
                free(jinja_eos_tok);
                if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
                tripi_json_free(working_msgs);
                tripi_json_free(synth_jtool_choice);
                tripi_prompt_prepared_free(out);
                prompt_set_err(err, err_cap, "prompt empty or exceeds model max context length");
                return -1;
            }
        }
    }

    /* 11. Exact token-level split-prefix verification */
    if (out->raw_mode) {
        out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_RAW;
    } else if (has_media) {
        /* Suite 3 Arm C: genuine warm-RAM multimodal prefix checkpointing for live
         * MiniCPM-V-4.7 Canvas M-RoPE requests with a verified full 256-bit media_digest.
         * Boundary is strictly at `mm_last_frame_end` (never includes question tokens),
         * guarded by non-gap suffix start and exact 1D continuation delta parity. */
        bool can_mm_prefix = (!count_only && !req->media_placeholder_only && !req->skip_media_splice &&
                              !req->has_mkkv && !req->has_hybrid_state && !req->disable_prefix_reuse &&
                              out->has_mrope && out->prompt_mrope_pos && out->prompt_ids &&
                              active_mm && active_mm->vis_arch == 6 && active_mm->has_media_digest_v3 &&
                              out->mm_last_frame_end >= TRIPI_PROMPT_MIN_PREFIX_TOKENS &&
                              out->mm_last_frame_end < out->n_prompt);
        if (can_mm_prefix) {
            int32_t fe = out->mm_last_frame_end;
            int32_t pt = out->prompt_mrope_pos[(size_t)fe];
            int32_t ph = out->prompt_mrope_pos[(size_t)out->n_prompt + (size_t)fe];
            int32_t pw = out->prompt_mrope_pos[2u * (size_t)out->n_prompt + (size_t)fe];
            bool gap_ok = (!tripi_mm_is_minicpm_gap_marker ||
                           !tripi_mm_is_minicpm_gap_marker(model->tok, out->prompt_ids[fe]));
            if (gap_ok && pt == ph && pt == pw && (pt - fe) == out->prompt_mrope_delta) {
                out->prefix_len             = fe;
                out->raw_prefix_tokens      = fe;
                out->verified_common_tokens = fe;
                out->prefix_reason          = TRIPI_PREFIX_REUSE_ENABLED;
            } else {
                out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_MEDIA;
            }
        } else if (req->has_mkkv || req->has_hybrid_state) {
            out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_MKKV;
        } else if (req->disable_prefix_reuse && !req->media_placeholder_only && !count_only) {
            out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_BY_OPT;
        } else {
            out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_MEDIA;
        }
    } else if (req->has_mkkv || req->has_hybrid_state) {
        out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_MKKV;
    } else if (req->disable_prefix_reuse) {
        out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_BY_OPT;
    } else if (!out->rendered_prefix || out->rendered_prefix_len == 0u || !out->prompt_ids) {
        out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_NO_SPLIT;
    } else {
        int32_t raw_pfx_toks = 0;
        int32_t common = prefix_cache_lookup_or_encode(
            req->prefix_cache, model, out->renderer_digest,
            req->tenant_id, req->conversation_id,
            out->enable_thinking, eff_add_bos,
            out->rendered_prefix, out->rendered_prefix_len,
            out->prompt_ids, out->n_prompt, &raw_pfx_toks);

        out->raw_prefix_tokens      = raw_pfx_toks;
        out->verified_common_tokens = common;
        out->prefix_shortened       = (raw_pfx_toks > 0 && common < raw_pfx_toks);

        if (raw_pfx_toks <= 0) {
            out->prefix_len    = 0;
            out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_NO_SPLIT;
        } else if (common < TRIPI_PROMPT_MIN_PREFIX_TOKENS) {
            out->prefix_len    = 0;
            out->prefix_reason = out->prefix_shortened
                               ? TRIPI_PREFIX_REUSE_DISABLED_DIVERGED
                               : TRIPI_PREFIX_REUSE_DISABLED_TOO_SHORT;
        } else if (common >= out->n_prompt) {
            out->prefix_len    = 0;
            out->prefix_reason = TRIPI_PREFIX_REUSE_DISABLED_EMPTY_TAIL;
        } else {
            out->prefix_len    = common;
            out->prefix_reason = TRIPI_PREFIX_REUSE_ENABLED;
        }
    }
    out->tail_len = out->n_prompt - out->prefix_len;
    out->save_turn_checkpoint = (!out->raw_mode && !has_media && !req->has_mkkv &&
                                 !req->has_hybrid_state &&
                                 out->prefix_len >= TRIPI_PROMPT_MIN_PREFIX_TOKENS);

    /* Populate TriPiPrefixIdentity (recall_digest ALWAYS empty at checkpoint boundary!) */
    snprintf(out->prefix_id.template_id, sizeof(out->prefix_id.template_id), "%.*s",
             (int)(sizeof(out->prefix_id.template_id) - 1u),
             (out->use_qwen4_prompt || out->used_jinja_template) ? out->renderer_digest : out->resolved_template);
    out->prefix_id.enable_thinking = out->enable_thinking;
    if (out->media_digest[0]) {
        snprintf(out->prefix_id.media_digest, sizeof(out->prefix_id.media_digest), "%s", out->media_digest);
    }
    if (req->tenant_id && req->tenant_id[0]) {
        snprintf(out->prefix_id.tenant_id, sizeof(out->prefix_id.tenant_id), "%s", req->tenant_id);
    }
    if (req->conversation_id && req->conversation_id[0]) {
        snprintf(out->prefix_id.conversation_id, sizeof(out->prefix_id.conversation_id), "%s",
                 req->conversation_id);
    }
    out->prefix_id.recall_digest[0] = '\0';

    /* Clone schemas into prepared output so parsing/validation stay self-contained */
    if (!count_only) {
        if (req->jtools) out->jtools_copy = prompt_json_clone(req->jtools);
        if (req->jresponse_format) out->jresponse_format_copy = prompt_json_clone(req->jresponse_format);
    }

    free(jinja_bos_tok);
    free(jinja_eos_tok);
    if (jinja_tmpl && tripi_jinja_template_free) tripi_jinja_template_free(jinja_tmpl);
    tripi_json_free(working_msgs);
    tripi_json_free(synth_jtool_choice);

    /* Lowercase 64-hex SHA-256 of the final rendered prompt bytes (serving-contract audit). */
    if (out->rendered_prompt && out->rendered_len > 0u) {
        tripi_sha256_bytes_hex(out->rendered_prompt, out->rendered_len, out->prompt_sha256);
    } else {
        out->prompt_sha256[0] = '\0';
    }

    out->prepare_ms = prompt_mono_ms() - t0;
    return 0;
}

int tripi_prompt_prepare(
    const TriPiPromptModelCtx *model,
    const TriPiPromptRequest *req,
    TriPiPromptPrepared *out,
    char *err,
    size_t err_cap
) {
    return prompt_prepare_core(model, req, false, TRIPI_COUNT_DYNAMIC_RESOLVE_READONLY,
                               out, NULL, NULL, err, err_cap);
}

void tripi_prompt_prepared_free(TriPiPromptPrepared *prep) {
    if (!prep) return;
    free(prep->rendered_prompt);
    free(prep->rendered_prefix);
    free(prep->prompt_ids);
    free(prep->prompt_embeds);
    free(prep->prompt_mrope_pos);
    if (prep->owns_mm) tripi_mm_prepared_free(&prep->owned_mm);
    if (prep->owned_stops) {
        for (int i = 0; i < prep->n_stops; i++) free(prep->owned_stops[i]);
        free(prep->owned_stops);
    }
    free(prep->stop_ptrs);
    free(prep->literal_hint_ids);
    tripi_json_free(prep->jtools_copy);
    tripi_json_free(prep->jresponse_format_copy);
    memset(prep, 0, sizeof(*prep));
}

int tripi_prompt_count_only(
    const TriPiPromptModelCtx *model,
    const TriPiPromptRequest *req,
    TriPiPromptCountDynamicPolicy dynamic_policy,
    TriPiPromptCountResult *out,
    char *err,
    size_t err_cap
) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!model || !req || !out) {
        prompt_set_err(err, err_cap, "invalid arguments to tripi_prompt_count_only");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (dynamic_policy != TRIPI_COUNT_DYNAMIC_STATIC_ONLY &&
        dynamic_policy != TRIPI_COUNT_DYNAMIC_RESOLVE_READONLY) {
        prompt_set_err(err, err_cap, "invalid TriPiPromptCountDynamicPolicy %d", (int)dynamic_policy);
        return -1;
    }

    TriPiPromptPrepared prep;
    bool dyn_skipped = false;
    bool dyn_resolved = false;
    int rc = prompt_prepare_core(model, req, true, dynamic_policy,
                                 &prep, &dyn_skipped, &dyn_resolved, err, err_cap);
    if (rc != 0) return rc;

    snprintf(out->model_id, sizeof(out->model_id), "%s", prep.model_id);
    out->prompt_tokens           = prep.n_prompt;
    out->base_prompt_tokens      = prep.base_prompt_tokens;
    out->recall_evidence_tokens  = prep.recall_evidence_tokens;
    out->stable_prefix_tokens    = prep.prefix_len;
    out->tail_tokens             = prep.tail_len;
    out->generation_tokens       = 0;     /* NEVER charges generation tokens */
    out->has_media               = prep.has_media;
    out->has_unencoded_media     = prep.has_unencoded_media;
    out->media_placeholder_count = prep.media_placeholder_count;
    out->dynamic_recall_skipped  = dyn_skipped;
    out->dynamic_recall_resolved = dyn_resolved;
    out->generated               = false; /* NEVER generates */
    out->archived                = false; /* NEVER archives */
    out->history_mutated         = false; /* NEVER mutates history */
    out->dynamic_policy          = dynamic_policy;
    out->prefix_reason           = prep.prefix_reason;
    out->resolved_tool_parser    = prep.resolved_tool_parser;
    out->prepare_ms              = prep.prepare_ms;
    out->recall_query_ms         = prep.recall_query_ms;

    tripi_prompt_prepared_free(&prep);
    return 0;
}

/* ============================================================================
 * GenParams / ReqOptions / PrefixIdentity Wiring Helpers
 * ============================================================================ */

void tripi_prompt_apply_to_gen_params(const TriPiPromptPrepared *prep, TriPiGenParams *gp) {
    if (!prep || !gp) return;
    if (prep->n_stops > 0 && prep->stop_ptrs) {
        gp->stop_strings   = prep->stop_ptrs;
        gp->n_stop_strings = prep->n_stops;
    } else {
        gp->stop_strings   = NULL;
        gp->n_stop_strings = 0;
    }
    gp->stop_after_tool_calls = (prep->parse_tools && prep->max_tool_calls > 0 &&
                                 prep->forced_tool_name[0] == '\0')
                              ? prep->max_tool_calls : 0;
    if (prep->clamped_max_new > 0 && gp->max_new > prep->clamped_max_new) {
        gp->max_new = prep->clamped_max_new;
    }
}

int tripi_prompt_apply_to_req_opts(const TriPiPromptPrepared *prep, TriPiReqOptions *opts) {
    if (!prep || !opts) return -1;
    if (prep->renderer_digest[0] && !prep->raw_mode) {
        if (tripi_req_opts_set_renderer_digest(opts, prep->renderer_digest) != 0) return -1;
    }
    if (prep->model_namespace[0]) {
        if (tripi_req_opts_set_model_namespace(opts, prep->model_namespace) != 0) return -1;
    }
    if (prep->prefix_id.tenant_id[0]) {
        if (tripi_req_opts_set_tenant_id(opts, prep->prefix_id.tenant_id) != 0) return -1;
    }
    if (prep->prefix_id.conversation_id[0]) {
        if (tripi_req_opts_set_conversation_id(opts, prep->prefix_id.conversation_id) != 0) return -1;
    }
    return 0;
}

void tripi_prompt_fill_prefix_identity(const TriPiPromptPrepared *prep, TriPiPrefixIdentity *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!prep) return;
    *out = prep->prefix_id;
    out->recall_digest[0] = '\0'; /* Guarantee split-prefix boundary independence */
}

/* ============================================================================
 * Stop Matching, Response Format Validation & Output Block Parsing
 * ============================================================================ */

bool tripi_prompt_match_stop_suffix(
    const char *text,
    size_t len,
    const char *const *stops,
    int n_stops,
    char *out_matched,
    size_t out_cap,
    size_t *out_trimmed_len
) {
    if (out_matched && out_cap > 0u) out_matched[0] = '\0';
    if (out_trimmed_len) *out_trimmed_len = len;
    if (!text || len == 0u || !stops || n_stops <= 0) return false;

    const char *best_pos = NULL;
    const char *best_stop = NULL;
    size_t best_slen = 0u;

    for (int i = 0; i < n_stops; i++) {
        const char *st = stops[i];
        if (!st || !st[0]) continue;
        size_t slen = strlen(st);
        if (slen > len) continue;
        /* Find earliest occurrence in text */
        for (size_t off = 0; off + slen <= len; off++) {
            if (text[off] == st[0] && memcmp(text + off, st, slen) == 0) {
                const char *pos = text + off;
                if (!best_pos || pos < best_pos || (pos == best_pos && slen > best_slen)) {
                    best_pos  = pos;
                    best_stop = st;
                    best_slen = slen;
                }
                break;
            }
        }
    }
    if (!best_pos) return false;
    if (out_matched && out_cap > 0u) snprintf(out_matched, out_cap, "%s", best_stop);
    if (out_trimmed_len) *out_trimmed_len = (size_t)(best_pos - text);
    return true;
}

bool tripi_prompt_validate_response_format(
    const char *content,
    size_t len,
    const TriPiJson *jresponse_format
) {
    if (!jresponse_format || jresponse_format->type != TRIPI_JSON_OBJECT) return true;
    const char *rft = tripi_json_get_str(jresponse_format, "type", NULL);
    if (!rft) return true;
    int rf_mode = 0;
    const TriPiJson *rf_schema = NULL;
    if (strcmp(rft, "json_object") == 0) {
        rf_mode = 1;
    } else if (strcmp(rft, "json_schema") == 0) {
        rf_mode = 2;
        const TriPiJson *js = tripi_json_get(jresponse_format, "json_schema");
        if (js && js->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *inner = tripi_json_get(js, "schema");
            if (inner && inner->type == TRIPI_JSON_OBJECT) rf_schema = inner;
            else if (tripi_json_get(js, "type") || tripi_json_get(js, "properties")) rf_schema = js;
        }
    } else {
        return true;
    }
    if (!content || len == 0u) return true;
    TriPiJson *parsed = tripi_json_parse(content, len);
    if (!parsed) return false;
    bool ok = true;
    if (rf_mode == 2 && rf_schema) {
        ok = (tripi_schema_validate(parsed, rf_schema, NULL, 0) == 0);
    }
    tripi_json_free(parsed);
    return ok;
}

static void prompt_jb_append_tool_schema_entry(TriPiJsonBuf *jb,
                                               const char *fn_name,
                                               const TriPiJson *params_opt,
                                               bool wrap_envelope) {
    if (wrap_envelope) {
        tripi_jb_puts(jb, "{\"type\":\"object\",\"properties\":{\"name\":{\"const\":");
        tripi_jb_cstr(jb, fn_name ? fn_name : "");
        tripi_jb_puts(jb, "},\"arguments\":");
    }
    if (params_opt && params_opt->type == TRIPI_JSON_OBJECT) {
        tripi_jb_json(jb, params_opt);
    } else {
        tripi_jb_puts(jb, "{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}");
    }
    if (wrap_envelope) {
        tripi_jb_puts(jb, "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}");
    }
}

int tripi_prompt_build_tool_grammar_schema(
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    bool wrap_tool_call_envelope,
    char **out_schema_json,
    size_t *out_schema_len,
    char *out_tool_name,
    size_t out_tool_name_cap,
    char *err,
    size_t err_cap
) {
    if (out_schema_json) *out_schema_json = NULL;
    if (out_schema_len)  *out_schema_len  = 0u;
    if (out_tool_name && out_tool_name_cap > 0u) out_tool_name[0] = '\0';
    if (err && err_cap > 0u) err[0] = '\0';
    if (!out_schema_json) {
        prompt_set_err(err, err_cap, "out_schema_json is required");
        return -1;
    }

    TriPiPromptToolChoiceKind kind = TRIPI_TOOL_CHOICE_AUTO;
    char forced_name[256] = {0};
    if (jtool_choice && jtool_choice->type != TRIPI_JSON_NULL) {
        if (tripi_prompt_parse_tool_choice(jtool_choice, &kind,
                                           forced_name, sizeof(forced_name),
                                           err, err_cap) != 0) {
            return -1;
        }
    }

    if (!jtools || jtools->type == TRIPI_JSON_NULL) {
        if (kind == TRIPI_TOOL_CHOICE_FUNCTION || kind == TRIPI_TOOL_CHOICE_REQUIRED) {
            prompt_set_err(err, err_cap, "tool_choice requires a non-empty tools array");
            return -1;
        }
        return 0;
    }
    if (jtools->type != TRIPI_JSON_ARRAY) {
        prompt_set_err(err, err_cap, "tools must be a JSON array");
        return -1;
    }
    if (jtools->v.arr.len == 0u) {
        if (kind == TRIPI_TOOL_CHOICE_FUNCTION || kind == TRIPI_TOOL_CHOICE_REQUIRED) {
            prompt_set_err(err, err_cap, "tool_choice requires a non-empty tools array");
            return -1;
        }
        return 0;
    }

    size_t n_tools = jtools->v.arr.len;
    size_t n_strict = 0u;
    const TriPiJson *forced_fn = NULL;
    bool forced_strict = false;

    for (size_t i = 0u; i < n_tools; i++) {
        const TriPiJson *t = jtools->v.arr.items[i];
        if (!t || t->type != TRIPI_JSON_OBJECT) {
            prompt_set_err(err, err_cap, "tools[%zu] must be a JSON object", i);
            return -1;
        }
        const TriPiJson *fn = tripi_json_get(t, "function");
        if (!fn || fn->type != TRIPI_JSON_OBJECT) {
            prompt_set_err(err, err_cap, "tools[%zu].function must be a JSON object", i);
            return -1;
        }
        const char *fname = NULL;
        size_t fname_len = 0u;
        const TriPiJson *jname = tripi_json_get(fn, "name");
        if (!jname || !prompt_json_str_clean(jname, &fname, &fname_len) || fname_len == 0u) {
            prompt_set_err(err, err_cap, "tools[%zu].function.name must be a non-empty string", i);
            return -1;
        }
        const TriPiJson *jstrict = tripi_json_get(fn, "strict");
        if (!jstrict) jstrict = tripi_json_get(t, "strict");
        bool is_strict = false;
        if (jstrict && jstrict->type != TRIPI_JSON_NULL) {
            if (jstrict->type != TRIPI_JSON_BOOL) {
                prompt_set_err(err, err_cap, "tools[%zu].function.strict must be a boolean", i);
                return -1;
            }
            is_strict = jstrict->v.b;
        }
        const TriPiJson *jparams = tripi_json_get(fn, "parameters");
        if (jparams && jparams->type != TRIPI_JSON_NULL && jparams->type != TRIPI_JSON_OBJECT) {
            prompt_set_err(err, err_cap, "tools[%zu].function.parameters must be a JSON object", i);
            return -1;
        }
        if (is_strict) n_strict++;
        if (kind == TRIPI_TOOL_CHOICE_FUNCTION && strcmp(fname, forced_name) == 0) {
            forced_fn     = fn;
            forced_strict = is_strict;
        }
    }

    if (kind == TRIPI_TOOL_CHOICE_NONE || kind == TRIPI_TOOL_CHOICE_AUTO) {
        return 0;
    }

    if (kind == TRIPI_TOOL_CHOICE_FUNCTION) {
        if (!forced_fn) {
            prompt_set_err(err, err_cap, "tool_choice references unknown function '%s'", forced_name);
            return -1;
        }
        if (out_tool_name && out_tool_name_cap > 0u) {
            snprintf(out_tool_name, out_tool_name_cap, "%s", forced_name);
        }
        if (!forced_strict) {
            return 0; /* Prompt-only forced tool choice when strict is absent/false */
        }
        const TriPiJson *jparams = tripi_json_get(forced_fn, "parameters");
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 256u);
        if (!jb.buf) {
            prompt_set_err(err, err_cap, "out of memory synthesizing tool schema");
            return -1;
        }
        prompt_jb_append_tool_schema_entry(&jb, forced_name, jparams, wrap_tool_call_envelope);
        *out_schema_json = jb.buf;
        if (out_schema_len) *out_schema_len = jb.len;
        return 1;
    }

    /* kind == TRIPI_TOOL_CHOICE_REQUIRED */
    if (n_strict == 0u || n_strict != n_tools) {
        return 0;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    if (!jb.buf) {
        prompt_set_err(err, err_cap, "out of memory synthesizing required tool schema");
        return -1;
    }

    if (n_tools == 1u) {
        const TriPiJson *fn = tripi_json_get(jtools->v.arr.items[0], "function");
        const char *fname = tripi_json_get_str(fn, "name", "");
        const TriPiJson *jparams = tripi_json_get(fn, "parameters");
        if (out_tool_name && out_tool_name_cap > 0u) {
            snprintf(out_tool_name, out_tool_name_cap, "%s", fname);
        }
        prompt_jb_append_tool_schema_entry(&jb, fname, jparams, wrap_tool_call_envelope);
    } else {
        tripi_jb_puts(&jb, "{\"anyOf\":[");
        for (size_t i = 0u; i < n_tools; i++) {
            if (i > 0u) tripi_jb_putc(&jb, ',');
            const TriPiJson *fn = tripi_json_get(jtools->v.arr.items[i], "function");
            const char *fname = tripi_json_get_str(fn, "name", "");
            const TriPiJson *jparams = tripi_json_get(fn, "parameters");
            prompt_jb_append_tool_schema_entry(&jb, fname, jparams, wrap_tool_call_envelope);
        }
        tripi_jb_puts(&jb, "]}");
    }

    *out_schema_json = jb.buf;
    if (out_schema_len) *out_schema_len = jb.len;
    return 1;
}

void tripi_prompt_parsed_blocks_free(TriPiPromptParsedBlocks *pb) {
    if (!pb) return;
    free(pb->blocks);
    free(pb->thinking);
    free(pb->text);
    for (int i = 0; i < pb->n_tool_calls; i++) {
        free(pb->tool_calls[i].id);
        free(pb->tool_calls[i].name);
        free(pb->tool_calls[i].arguments);
    }
    free(pb->tool_calls);
    memset(pb, 0, sizeof(*pb));
}

int tripi_prompt_parse_output(
    const TriPiPromptPrepared *prep,
    const char *text,
    size_t len,
    uint64_t req_seq,
    TriPiPromptParsedBlocks *out
) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!text || len == 0u) return 0;

    TriPiToolParserMode mode = TRIPI_TOOL_PARSER_AUTO;
    const TriPiJson *jtools  = NULL;
    const char *forced_name  = NULL;
    int max_calls            = 0;

    if (prep) {
        jtools = prep->jtools_copy;
        if (prep->forced_tool_name[0]) forced_name = prep->forced_tool_name;
        max_calls = prep->max_tool_calls;
        if (!prep->parse_tools || prep->resolved_tool_parser == TRIPI_TOOL_PARSER_NONE) {
            mode = TRIPI_TOOL_PARSER_NONE;
        } else {
            mode = prep->resolved_tool_parser;
        }
    }

    int parse_cap = forced_name ? 0 : max_calls;
    TriPiToolParseResult tres;
    memset(&tres, 0, sizeof(tres));
    if (tripi_tools_parse_output_mode(text, len, jtools, req_seq, parse_cap, mode, &tres) != 0) {
        return -1;
    }

    if (forced_name) {
        tripi_tools_keep_named_calls(&tres, forced_name);
        if (max_calls > 0 && tres.n_calls > max_calls) {
            for (int i = max_calls; i < tres.n_calls; i++) {
                free(tres.calls[i].id);
                free(tres.calls[i].name);
                free(tres.calls[i].arguments);
            }
            tres.n_calls = max_calls;
        }
    }

    /* Transfer ownership into TriPiPromptParsedBlocks and assemble ordered block array */
    out->thinking     = tres.reasoning_content;
    out->thinking_len = out->thinking ? strlen(out->thinking) : 0u;
    out->text         = tres.content;
    out->text_len     = out->text ? strlen(out->text) : 0u;
    out->tool_calls   = tres.calls;
    out->n_tool_calls = tres.n_calls;

    int total_blocks = (out->thinking && out->thinking_len > 0u ? 1 : 0) +
                       (out->text && out->text_len > 0u ? 1 : 0) +
                       out->n_tool_calls;
    if (total_blocks > 0) {
        out->blocks = (TriPiPromptBlock *)calloc((size_t)total_blocks, sizeof(TriPiPromptBlock));
        if (!out->blocks) {
            tripi_prompt_parsed_blocks_free(out);
            return -1;
        }
        int bi = 0;
        if (out->thinking && out->thinking_len > 0u) {
            out->blocks[bi].kind     = TRIPI_BLOCK_THINKING;
            out->blocks[bi].text     = out->thinking;
            out->blocks[bi].text_len = out->thinking_len;
            bi++;
        }
        if (out->text && out->text_len > 0u) {
            out->blocks[bi].kind     = TRIPI_BLOCK_TEXT;
            out->blocks[bi].text     = out->text;
            out->blocks[bi].text_len = out->text_len;
            bi++;
        }
        for (int i = 0; i < out->n_tool_calls; i++) {
            out->blocks[bi].kind      = TRIPI_BLOCK_TOOL_CALL;
            out->blocks[bi].tool_id   = out->tool_calls[i].id;
            out->blocks[bi].tool_name = out->tool_calls[i].name;
            out->blocks[bi].tool_args = out->tool_calls[i].arguments;
            bi++;
        }
        out->n_blocks = bi;
    }
    return 0;
}

/* ============================================================================
 * Protocol-Neutral Streaming Parser (Exact Format + Forced-Tool Parity)
 * ============================================================================ */

static void prompt_stream_bridge_cb(const TriPiSseDelta *d, void *user) {
    TriPiPromptStreamParser *p = (TriPiPromptStreamParser *)user;
    if (!p || !d) return;

    TriPiPromptDelta out;
    memset(&out, 0, sizeof(out));

    if (d->kind == TRIPI_SSE_DELTA_CONTENT) {
        out.kind = TRIPI_PROMPT_DELTA_TEXT;
        out.data = d->data;
        out.len  = d->len;
        if (p->cb) p->cb(&out, p->cb_user);
    } else if (d->kind == TRIPI_SSE_DELTA_REASONING) {
        out.kind = TRIPI_PROMPT_DELTA_THINKING;
        out.data = d->data;
        out.len  = d->len;
        if (p->cb) p->cb(&out, p->cb_user);
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_HEAD) {
        bool match_forced = (p->forced_tool_name[0] == '\0') ||
                            (d->name && strcmp(d->name, p->forced_tool_name) == 0);
        bool under_cap    = (p->max_tool_calls <= 0) || (p->emitted_tool_calls < p->max_tool_calls);
        if (!match_forced || !under_cap) {
            p->suppress_cur_tool = true;
            return;
        }
        p->suppress_cur_tool = false;
        out.kind       = TRIPI_PROMPT_DELTA_TOOL_HEAD;
        out.tool_index = p->emitted_tool_calls;
        out.id         = d->id;
        out.name       = d->name;
        out.data       = d->data;
        out.len        = d->len;
        if (p->cb) p->cb(&out, p->cb_user);
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_ARGS) {
        if (p->suppress_cur_tool) {
            p->suppress_cur_tool = false;
            return;
        }
        out.kind       = TRIPI_PROMPT_DELTA_TOOL_ARGS;
        out.tool_index = p->emitted_tool_calls;
        out.id         = d->id;
        out.name       = d->name;
        out.data       = d->data;
        out.len        = d->len;
        p->emitted_tool_calls++;
        if (p->cb) p->cb(&out, p->cb_user);
    }
}

void tripi_prompt_stream_init(
    TriPiPromptStreamParser *p,
    const TriPiPromptPrepared *prep,
    uint64_t req_seq,
    TriPiPromptDeltaCb cb,
    void *cb_user
) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->cb      = cb;
    p->cb_user = cb_user;

    const TriPiJson *jtools = prep ? prep->jtools_copy : NULL;
    bool parse_tools        = prep ? prep->parse_tools : false;
    bool starts_in_think    = prep ? prep->starts_in_think : false;
    bool glimmer_mode       = prep ? prep->glimmer_mode : false;
    TriPiToolParserMode mode = prep ? prep->resolved_tool_parser : TRIPI_TOOL_PARSER_AUTO;
    int max_calls           = prep ? prep->max_tool_calls : 0;

    if (prep && prep->forced_tool_name[0]) {
        snprintf(p->forced_tool_name, sizeof(p->forced_tool_name), "%s", prep->forced_tool_name);
    }
    p->resolved_mode  = mode;
    p->parse_tools    = parse_tools;
    p->glimmer_mode   = glimmer_mode;
    p->max_tool_calls = max_calls;

    int inner_max = p->forced_tool_name[0] ? 0 : max_calls;
    tripi_tool_stream_init(&p->inner, jtools, req_seq, inner_max,
                           parse_tools, starts_in_think,
                           prompt_stream_bridge_cb, p);
    if (glimmer_mode) {
        tripi_tool_stream_set_glimmer(&p->inner, true);
    }
    tripi_tool_stream_set_mode(&p->inner, mode);
}

void tripi_prompt_stream_feed(TriPiPromptStreamParser *p, const char *piece, size_t len) {
    if (!p || !piece || len == 0u) return;
    tripi_tool_stream_feed(&p->inner, piece, len);
}

void tripi_prompt_stream_finish(TriPiPromptStreamParser *p) {
    if (!p) return;
    tripi_tool_stream_finish(&p->inner);
}

void tripi_prompt_stream_free(TriPiPromptStreamParser *p) {
    if (!p) return;
    tripi_tool_stream_free(&p->inner);
    memset(p, 0, sizeof(*p));
}

/* ============================================================================
 * Protocol-Neutral Execution Lifecycle Handle
 * ============================================================================ */

struct TriPiPromptExecHandle {
    TriPiPromptExecOps      ops;
    void                   *ops_user;
    void                   *backend_handle;
    bool                    stream;
    bool                    stream_finished;
    uint64_t                req_seq;
    double                  submit_ms;

    /* Snapshot of immutable prepared metadata needed after caller frees/keeps prep */
    char                    model_id[128];
    int32_t                 prompt_tokens;
    int32_t                 base_prompt_tokens;
    int32_t                 recall_evidence_tokens;
    int32_t                 stable_prefix_tokens;
    double                  prepare_ms;
    double                  recall_query_ms;
    double                  media_prepare_ms;
    bool                    parse_tools;
    bool                    glimmer_mode;
    bool                    starts_in_think;
    TriPiToolParserMode     resolved_tool_parser;
    char                    forced_tool_name[256];
    int                     max_tool_calls;
    char                  **owned_stops;
    const char            **stop_ptrs;
    int                     n_stops;
    TriPiJson              *jtools_copy;
    TriPiJson              *jresponse_format_copy;

    /* Streaming parser + raw accumulator */
    TriPiPromptStreamParser sparser;
    TriPiJsonBuf            raw_accum;
    TriPiPromptDeltaCb      cur_cb;
    void                   *cur_cb_user;
};

static void exec_drain_delta_forward(const TriPiPromptDelta *d, void *user) {
    TriPiPromptExecHandle *h = (TriPiPromptExecHandle *)user;
    if (h && h->cur_cb) h->cur_cb(d, h->cur_cb_user);
}

static void exec_raw_chunk_cb(int32_t tok_id, const char *data, size_t len, void *user) {
    (void)tok_id;
    TriPiPromptExecHandle *h = (TriPiPromptExecHandle *)user;
    if (!h || !data || len == 0u) return;
    tripi_jb_raw(&h->raw_accum, data, len);
    tripi_prompt_stream_feed(&h->sparser, data, len);
}

int tripi_prompt_exec_submit_ex(
    const TriPiPromptExecOps *ops,
    void *ops_user,
    const TriPiPromptModelCtx *model,
    const TriPiPromptPrepared *prep,
    const TriPiGenParams *gp,
    const TriPiReqOptions *opts,
    bool stream,
    uint64_t req_seq,
    TriPiPromptExecHandle **out_handle,
    TriPiPromptExecSubmitError *out_err_detail,
    char *err,
    size_t err_cap
) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (out_err_detail) memset(out_err_detail, 0, sizeof(*out_err_detail));
    if (out_handle) *out_handle = NULL;
    if (!ops || !ops->submit || !model || !prep || !out_handle) {
        prompt_set_err(err, err_cap, "invalid arguments to tripi_prompt_exec_submit");
        return -1;
    }

    TriPiPromptExecHandle *h = (TriPiPromptExecHandle *)calloc(1, sizeof(TriPiPromptExecHandle));
    if (!h) {
        prompt_set_err(err, err_cap, "out of memory allocating TriPiPromptExecHandle");
        return -1;
    }

    h->ops                   = *ops;
    h->ops_user              = ops_user;
    h->stream                = stream;
    h->req_seq               = req_seq;
    h->submit_ms             = prompt_mono_ms();
    snprintf(h->model_id, sizeof(h->model_id), "%s",
             prep->model_id[0] ? prep->model_id : model->model_id);
    h->prompt_tokens         = prep->n_prompt;
    h->base_prompt_tokens    = prep->base_prompt_tokens;
    h->recall_evidence_tokens = prep->recall_evidence_tokens;
    h->stable_prefix_tokens  = prep->prefix_len;
    h->prepare_ms            = prep->prepare_ms;
    h->recall_query_ms       = prep->recall_query_ms;
    h->media_prepare_ms      = prep->media_prepare_ms;
    h->parse_tools           = prep->parse_tools;
    h->glimmer_mode          = prep->glimmer_mode;
    h->starts_in_think       = prep->starts_in_think;
    h->resolved_tool_parser  = prep->resolved_tool_parser;
    snprintf(h->forced_tool_name, sizeof(h->forced_tool_name), "%s", prep->forced_tool_name);
    h->max_tool_calls        = prep->max_tool_calls;

    if (prep->n_stops > 0 && prep->stop_ptrs) {
        h->owned_stops = (char **)calloc((size_t)prep->n_stops, sizeof(char *));
        h->stop_ptrs   = (const char **)calloc((size_t)prep->n_stops, sizeof(const char *));
        if (!h->owned_stops || !h->stop_ptrs) {
            tripi_prompt_exec_release(h);
            prompt_set_err(err, err_cap, "out of memory cloning stops");
            return -1;
        }
        for (int i = 0; i < prep->n_stops; i++) {
            h->owned_stops[i] = strdup(prep->stop_ptrs[i] ? prep->stop_ptrs[i] : "");
            if (!h->owned_stops[i]) {
                h->n_stops = i;
                tripi_prompt_exec_release(h);
                prompt_set_err(err, err_cap, "out of memory cloning stop string");
                return -1;
            }
            h->stop_ptrs[i] = h->owned_stops[i];
        }
        h->n_stops = prep->n_stops;
    }

    if (prep->jtools_copy) h->jtools_copy = prompt_json_clone(prep->jtools_copy);
    if (prep->jresponse_format_copy) {
        h->jresponse_format_copy = prompt_json_clone(prep->jresponse_format_copy);
    }

    tripi_jb_init(&h->raw_accum, 256u);
    tripi_prompt_stream_init(&h->sparser, prep, req_seq, exec_drain_delta_forward, h);
    /* Rebind inner jtools to handle-owned clone so caller can free prep immediately */
    h->sparser.inner.jtools = h->jtools_copy;

    TriPiGenParams eff_gp;
    if (gp) {
        eff_gp = *gp;
    } else {
        memset(&eff_gp, 0, sizeof(eff_gp));
        eff_gp.max_new = 128;
        eff_gp.top_k   = 40;
        eff_gp.top_p   = 0.95f;
        eff_gp.repeat_penalty = 1.0f;
    }
    tripi_prompt_apply_to_gen_params(prep, &eff_gp);

    TriPiPromptExecSubmitParams sp;
    memset(&sp, 0, sizeof(sp));
    sp.model      = model;
    sp.prep       = prep;
    sp.gp         = &eff_gp;
    sp.opts       = opts;
    sp.stream     = stream;
    sp.req_seq    = req_seq;
    sp.err_detail = out_err_detail;

    if (ops->submit(ops_user, &sp, &h->backend_handle, err, err_cap) != 0) {
        tripi_prompt_exec_release(h);
        return -1;
    }

    *out_handle = h;
    return 0;
}

int tripi_prompt_exec_submit(
    const TriPiPromptExecOps *ops,
    void *ops_user,
    const TriPiPromptModelCtx *model,
    const TriPiPromptPrepared *prep,
    const TriPiGenParams *gp,
    const TriPiReqOptions *opts,
    bool stream,
    uint64_t req_seq,
    TriPiPromptExecHandle **out_handle,
    char *err,
    size_t err_cap
) {
    return tripi_prompt_exec_submit_ex(
        ops, ops_user, model, prep, gp, opts, stream, req_seq,
        out_handle, NULL, err, err_cap);
}

int tripi_prompt_exec_wake_fd(const TriPiPromptExecHandle *h) {
    if (!h || !h->ops.wake_fd || !h->backend_handle) return -1;
    return h->ops.wake_fd(h->ops_user, h->backend_handle);
}

int tripi_prompt_exec_drain(TriPiPromptExecHandle *h, TriPiPromptDeltaCb cb, void *cb_user) {
    if (!h || !h->ops.drain_raw || !h->backend_handle) return -1;
    h->cur_cb      = cb;
    h->cur_cb_user = cb_user;
    int rc = h->ops.drain_raw(h->ops_user, h->backend_handle, exec_raw_chunk_cb, h);
    if (rc < 0 && !h->stream_finished) {
        tripi_prompt_stream_finish(&h->sparser);
        h->stream_finished = true;
    }
    h->cur_cb      = NULL;
    h->cur_cb_user = NULL;
    return rc;
}

bool tripi_prompt_exec_is_done(const TriPiPromptExecHandle *h) {
    if (!h || !h->ops.is_done || !h->backend_handle) return true;
    return h->ops.is_done(h->ops_user, h->backend_handle);
}

bool tripi_prompt_exec_was_cancelled(const TriPiPromptExecHandle *h) {
    if (!h || !h->ops.was_cancelled || !h->backend_handle) return false;
    return h->ops.was_cancelled(h->ops_user, h->backend_handle);
}

void tripi_prompt_exec_cancel(TriPiPromptExecHandle *h, const char *reason) {
    if (!h || !h->ops.cancel || !h->backend_handle) return;
    h->ops.cancel(h->ops_user, h->backend_handle, reason ? reason : "cancelled");
}

int tripi_prompt_exec_wait_completion(
    TriPiPromptExecHandle *h,
    TriPiPromptCompletionResult *out,
    char *err,
    size_t err_cap
) {
    if (err && err_cap > 0u) err[0] = '\0';
    if (!h || !out) {
        prompt_set_err(err, err_cap, "invalid arguments to tripi_prompt_exec_wait_completion");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (!h->ops.wait_done || !h->backend_handle) {
        prompt_set_err(err, err_cap, "execution backend missing wait_done");
        return -1;
    }

    TriPiPromptExecWaitOut wo;
    memset(&wo, 0, sizeof(wo));
    int rc = h->ops.wait_done(h->ops_user, h->backend_handle, &wo);
    if (rc != 0) {
        free(wo.raw_text);
        prompt_set_err(err, err_cap, "backend generation failed");
        return rc;
    }

    snprintf(out->model_id, sizeof(out->model_id), "%s", h->model_id);
    out->prompt_tokens          = (wo.prompt_tokens > 0) ? wo.prompt_tokens : h->prompt_tokens;
    out->cached_tokens          = wo.cached_tokens;
    out->completion_tokens      = (wo.completion_tokens > 0)
                                ? wo.completion_tokens : wo.gen_stats.generated_tokens;
    out->total_tokens           = out->prompt_tokens + out->completion_tokens;
    out->base_prompt_tokens     = h->base_prompt_tokens;
    out->recall_evidence_tokens = h->recall_evidence_tokens;
    out->stable_prefix_tokens   = h->stable_prefix_tokens;
    out->prefix_hit             = wo.prefix_hit;
    out->cancelled              = wo.cancelled || tripi_prompt_exec_was_cancelled(h);
    out->tool_parser_used       = h->resolved_tool_parser;

    out->timing.prepare_ms       = h->prepare_ms;
    out->timing.recall_query_ms  = h->recall_query_ms;
    out->timing.media_prepare_ms = h->media_prepare_ms;
    out->timing.queue_wait_ms    = wo.queue_wait_ms;
    out->timing.prefill_ms       = wo.gen_stats.prefill_s * 1e3;
    out->timing.decode_ms        = wo.gen_stats.decode_s * 1e3;
    out->timing.ttft_ms          = wo.gen_stats.ttft_ms;
    out->timing.pp_tps           = wo.gen_stats.pp_tps;
    out->timing.decode_tps       = wo.gen_stats.decode_tps;
    out->timing.total_ms         = h->prepare_ms + (prompt_mono_ms() - h->submit_ms);

    /* Resolve raw output text (prefer backend raw_text; fallback to accumulated streamed text) */
    if (wo.raw_text) {
        out->raw_text     = wo.raw_text;
        out->raw_text_len = wo.raw_text_len ? wo.raw_text_len : strlen(wo.raw_text);
    } else if (h->raw_accum.buf && h->raw_accum.len > 0u) {
        out->raw_text     = prompt_dup_n(h->raw_accum.buf, h->raw_accum.len);
        out->raw_text_len = out->raw_text ? h->raw_accum.len : 0u;
    } else {
        out->raw_text     = prompt_dup_n("", 0u);
        out->raw_text_len = 0u;
    }

    /* Detect or copy matched_stop */
    size_t parse_len = out->raw_text_len;
    if (wo.matched_stop[0]) {
        snprintf(out->matched_stop, sizeof(out->matched_stop), "%s", wo.matched_stop);
        out->has_matched_stop = true;
    } else if (out->raw_text && out->raw_text_len > 0u && h->n_stops > 0) {
        if (tripi_prompt_match_stop_suffix(out->raw_text, out->raw_text_len,
                                           h->stop_ptrs, h->n_stops,
                                           out->matched_stop, sizeof(out->matched_stop),
                                           &parse_len)) {
            out->has_matched_stop = true;
        }
    }

    /* Parse structured blocks (thinking, text, tool_calls) using the exact resolved parser mode */
    TriPiPromptPrepared fake_prep;
    memset(&fake_prep, 0, sizeof(fake_prep));
    fake_prep.parse_tools          = h->parse_tools;
    fake_prep.glimmer_mode         = h->glimmer_mode;
    fake_prep.starts_in_think      = h->starts_in_think;
    fake_prep.resolved_tool_parser = h->resolved_tool_parser;
    fake_prep.max_tool_calls       = h->max_tool_calls;
    fake_prep.jtools_copy          = h->jtools_copy;
    snprintf(fake_prep.forced_tool_name, sizeof(fake_prep.forced_tool_name), "%s", h->forced_tool_name);

    if (out->raw_text && parse_len > 0u) {
        if (tripi_prompt_parse_output(&fake_prep, out->raw_text, parse_len,
                                      h->req_seq, &out->parsed) != 0) {
            tripi_prompt_completion_free(out);
            prompt_set_err(err, err_cap, "failed to parse completion output");
            return -1;
        }
    }

    /* Validate response_format and compute final finish_reason */
    out->response_format_valid = true;
    if (h->jresponse_format_copy && out->parsed.text && out->parsed.text_len > 0u) {
        out->response_format_valid = tripi_prompt_validate_response_format(
            out->parsed.text, out->parsed.text_len, h->jresponse_format_copy);
    }

    const char *raw_fin = wo.finish_reason[0] ? wo.finish_reason
                        : (wo.gen_stats.finish_reason[0] ? wo.gen_stats.finish_reason : "stop");
    if (out->cancelled) {
        snprintf(out->finish_reason, sizeof(out->finish_reason), "cancelled");
    } else if (out->parsed.n_tool_calls > 0 && strcmp(raw_fin, "length") != 0) {
        snprintf(out->finish_reason, sizeof(out->finish_reason), "tool_calls");
    } else if (!out->response_format_valid && strcmp(raw_fin, "length") != 0) {
        snprintf(out->finish_reason, sizeof(out->finish_reason), "content_filter");
    } else {
        snprintf(out->finish_reason, sizeof(out->finish_reason), "%s", raw_fin);
    }
    return 0;
}

void tripi_prompt_exec_release(TriPiPromptExecHandle *h) {
    if (!h) return;
    if (h->backend_handle && h->ops.release) {
        h->ops.release(h->ops_user, h->backend_handle);
        h->backend_handle = NULL;
    }
    tripi_prompt_stream_free(&h->sparser);
    tripi_jb_free(&h->raw_accum);
    if (h->owned_stops) {
        for (int i = 0; i < h->n_stops; i++) free(h->owned_stops[i]);
        free(h->owned_stops);
    }
    free(h->stop_ptrs);
    tripi_json_free(h->jtools_copy);
    tripi_json_free(h->jresponse_format_copy);
    free(h);
}

void tripi_prompt_completion_free(TriPiPromptCompletionResult *res) {
    if (!res) return;
    free(res->raw_text);
    tripi_prompt_parsed_blocks_free(&res->parsed);
    memset(res, 0, sizeof(*res));
}
