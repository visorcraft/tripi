/*
 * tripi_jinja.c - Bounded Pure-C11 Jinja2 Subset Interpreter for HuggingFace
 *                 Transformers Chat Templates (Wave 5 / P3).
 *
 * Security & portability invariants:
 *   - ZERO filesystem, environment, socket, clock, or subprocess I/O.
 *   - ZERO calls to abort(), exit(), _exit(), getenv(), time(), localtime(), or setlocale().
 *   - Tracked bump/block memory pools for compile & execute phases guarantee zero
 *     leaks on every error path and enforce hard byte budgets.
 *   - Compile-time validation rejects unsupported tags, filters, tests, methods,
 *     globals, and dunder (`__*`) attribute accesses with TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX.
 *   - Deterministic UTC calendar formatting for `strftime_now(fmt)`.
 */
#define _GNU_SOURCE

#include "tripi_jinja.h"
#include "tripi_siphash.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Status Names & Error Formatting
 * ============================================================================ */

const char *tripi_jinja_status_name(TriPiJinjaStatus st) {
    switch (st) {
        case TRIPI_JINJA_OK:                         return "OK";
        case TRIPI_JINJA_ERR_INVALID_ARG:            return "INVALID_ARG";
        case TRIPI_JINJA_ERR_MISSING_TEMPLATE:       return "MISSING_TEMPLATE";
        case TRIPI_JINJA_ERR_SYNTAX:                 return "SYNTAX";
        case TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX:     return "UNSUPPORTED_SYNTAX";
        case TRIPI_JINJA_ERR_DEPTH_EXCEEDED:         return "DEPTH_EXCEEDED";
        case TRIPI_JINJA_ERR_BUDGET_EXCEEDED:        return "BUDGET_EXCEEDED";
        case TRIPI_JINJA_ERR_RUNTIME:                return "RUNTIME";
        case TRIPI_JINJA_ERR_TEMPLATE_EXCEPTION:     return "TEMPLATE_EXCEPTION";
        case TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED: return "MULTIMODAL_UNSUPPORTED";
        case TRIPI_JINJA_ERR_OOM:                    return "OOM";
    }
    return "UNKNOWN";
}

static void jerr_clear(TriPiJinjaError *err) {
    if (err) memset(err, 0, sizeof(*err));
}

static TriPiJinjaStatus jerr_set(
    TriPiJinjaError *err,
    TriPiJinjaStatus code,
    size_t offset,
    uint32_t line,
    uint32_t col,
    const char *fmt,
    ...
) {
    if (err && err->code == TRIPI_JINJA_OK) {
        err->code   = code;
        err->offset = offset;
        err->line   = line;
        err->col    = col;
        if (fmt) {
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(err->message, sizeof(err->message), fmt, ap);
            va_end(ap);
        } else {
            snprintf(err->message, sizeof(err->message), "%s", tripi_jinja_status_name(code));
        }
    }
    return code;
}

/* ============================================================================
 * Default Limits & Context Helpers
 * ============================================================================ */

void tripi_jinja_limits_default(TriPiJinjaLimits *limits) {
    if (!limits) return;
    limits->max_source_bytes      = TRIPI_JINJA_DEFAULT_MAX_SOURCE_BYTES;
    limits->max_ast_nodes         = TRIPI_JINJA_DEFAULT_MAX_AST_NODES;
    limits->max_compile_mem_bytes = TRIPI_JINJA_DEFAULT_MAX_COMPILE_MEM_BYTES;
    limits->max_exec_mem_bytes    = TRIPI_JINJA_DEFAULT_MAX_EXEC_MEM_BYTES;
    limits->max_ops               = TRIPI_JINJA_DEFAULT_MAX_OPS;
    limits->max_loop_iters        = TRIPI_JINJA_DEFAULT_MAX_LOOP_ITERS;
    limits->max_nesting_depth     = TRIPI_JINJA_DEFAULT_MAX_NESTING_DEPTH;
    limits->max_output_bytes      = TRIPI_JINJA_DEFAULT_MAX_OUTPUT_BYTES;
    limits->max_macros            = TRIPI_JINJA_DEFAULT_MAX_MACROS;
    limits->max_string_bytes      = TRIPI_JINJA_DEFAULT_MAX_STRING_BYTES;
}

static TriPiJinjaLimits resolve_limits(const TriPiJinjaLimits *opt) {
    TriPiJinjaLimits def;
    tripi_jinja_limits_default(&def);
    if (!opt) return def;
    TriPiJinjaLimits r = *opt;
    if (r.max_source_bytes == 0)      r.max_source_bytes      = def.max_source_bytes;
    if (r.max_ast_nodes == 0)         r.max_ast_nodes         = def.max_ast_nodes;
    if (r.max_compile_mem_bytes == 0) r.max_compile_mem_bytes = def.max_compile_mem_bytes;
    if (r.max_exec_mem_bytes == 0)    r.max_exec_mem_bytes    = def.max_exec_mem_bytes;
    if (r.max_ops == 0)               r.max_ops               = def.max_ops;
    if (r.max_loop_iters == 0)        r.max_loop_iters        = def.max_loop_iters;
    if (r.max_nesting_depth == 0)     r.max_nesting_depth     = def.max_nesting_depth;
    if (r.max_output_bytes == 0)      r.max_output_bytes      = def.max_output_bytes;
    if (r.max_macros == 0)            r.max_macros            = def.max_macros;
    if (r.max_string_bytes == 0)      r.max_string_bytes      = def.max_string_bytes;
    return r;
}

void tripi_jinja_context_init(TriPiJinjaContext *ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->add_generation_prompt     = true;
    ctx->enable_thinking           = -1; /* unset / undefined */
    ctx->parse_tool_call_arguments = true;
}

void tripi_jinja_digest_options_init(TriPiJinjaDigestOptions *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->enable_thinking       = -1;
    opts->add_generation_prompt = true;
}

void tripi_jinja_digest_options_from_context(const TriPiJinjaContext *ctx,
                                             TriPiJinjaDigestOptions *out) {
    if (!out) return;
    tripi_jinja_digest_options_init(out);
    if (!ctx) return;
    out->bos_token             = ctx->bos_token;
    out->eos_token             = ctx->eos_token;
    out->tools_json            = ctx->tools_json;
    out->tool_choice_json      = ctx->tool_choice_json;
    out->enable_thinking       = ctx->enable_thinking;
    out->add_generation_prompt = ctx->add_generation_prompt;
    out->has_timestamp         = ctx->has_timestamp;
    out->unix_timestamp_utc    = ctx->unix_timestamp_utc;
    out->extra_vars_json       = ctx->extra_vars_json;
}

void tripi_jinja_render_result_free(TriPiJinjaRenderResult *res) {
    if (!res) return;
    free(res->output);
    memset(res, 0, sizeof(*res));
}

/* ============================================================================
 * Template Source Preservation & Explicit Mode Resolution
 * ============================================================================ */

void tripi_jinja_source_init(TriPiJinjaTemplateSource *src) {
    if (src) memset(src, 0, sizeof(*src));
}

void tripi_jinja_source_free(TriPiJinjaTemplateSource *src) {
    if (!src) return;
    free(src->source);
    memset(src, 0, sizeof(*src));
}

bool tripi_jinja_source_has_template(const TriPiJinjaTemplateSource *src) {
    return src && src->source && src->source_len > 0;
}

TriPiJinjaStatus tripi_jinja_source_set(
    TriPiJinjaTemplateSource *src,
    TriPiJinjaSourceOrigin origin,
    const char *raw_source,
    size_t raw_len,
    const char *detected_name,
    const char *variant_name,
    TriPiJinjaError *err
) {
    jerr_clear(err);
    if (!src) return jerr_set(err, TRIPI_JINJA_ERR_INVALID_ARG, 0, 0, 0, "null template source struct");
    if (raw_source && raw_len > TRIPI_JINJA_DEFAULT_MAX_SOURCE_BYTES) {
        return jerr_set(err, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0,
                        "template source size (%zu) exceeds limit (%u)",
                        raw_len, (unsigned)TRIPI_JINJA_DEFAULT_MAX_SOURCE_BYTES);
    }

    char *copy = NULL;
    if (raw_source && raw_len > 0) {
        copy = (char *)malloc(raw_len + 1u);
        if (!copy) return jerr_set(err, TRIPI_JINJA_ERR_OOM, 0, 0, 0, "OOM copying template source");
        memcpy(copy, raw_source, raw_len);
        copy[raw_len] = '\0';
    }

    free(src->source);
    memset(src, 0, sizeof(*src));
    src->origin     = (copy != NULL) ? origin : TRIPI_JINJA_SRC_NONE;
    src->source     = copy;
    src->source_len = (copy != NULL) ? raw_len : 0u;
    if (detected_name && detected_name[0]) {
        snprintf(src->detected_name, sizeof(src->detected_name), "%s", detected_name);
    }
    if (variant_name && variant_name[0]) {
        snprintf(src->variant_name, sizeof(src->variant_name), "%s", variant_name);
    }
    return TRIPI_JINJA_OK;
}

TriPiJinjaStatus tripi_jinja_source_from_tokenizer_config(
    TriPiJinjaTemplateSource *src,
    const TriPiJson *tokenizer_config_json,
    const char *detected_name,
    const char *preferred_variant,
    TriPiJinjaError *err
) {
    jerr_clear(err);
    if (!src) return jerr_set(err, TRIPI_JINJA_ERR_INVALID_ARG, 0, 0, 0, "null template source struct");
    if (!tokenizer_config_json || tokenizer_config_json->type != TRIPI_JSON_OBJECT) {
        return jerr_set(err, TRIPI_JINJA_ERR_MISSING_TEMPLATE, 0, 0, 0,
                        "tokenizer_config.json is missing or not a JSON object");
    }

    const TriPiJson *ct = tripi_json_get(tokenizer_config_json, "chat_template");
    if (!ct || ct->type == TRIPI_JSON_NULL) {
        (void)tripi_jinja_source_set(src, TRIPI_JINJA_SRC_NONE, NULL, 0, detected_name, NULL, NULL);
        return jerr_set(err, TRIPI_JINJA_ERR_MISSING_TEMPLATE, 0, 0, 0,
                        "tokenizer_config.json has no chat_template field");
    }

    if (ct->type == TRIPI_JSON_STRING) {
        if (!ct->v.str.s || ct->v.str.len == 0) {
            (void)tripi_jinja_source_set(src, TRIPI_JINJA_SRC_NONE, NULL, 0, detected_name, NULL, NULL);
            return jerr_set(err, TRIPI_JINJA_ERR_MISSING_TEMPLATE, 0, 0, 0,
                            "tokenizer_config.json chat_template is empty");
        }
        return tripi_jinja_source_set(src, TRIPI_JINJA_SRC_TOKENIZER_CONFIG,
                                      ct->v.str.s, ct->v.str.len,
                                      detected_name, "default", err);
    }

    if (ct->type == TRIPI_JSON_ARRAY) {
        const char *want = (preferred_variant && preferred_variant[0]) ? preferred_variant : "default";
        const TriPiJson *matched = NULL;
        const TriPiJson *fallback_first = NULL;
        const char *matched_name = NULL;
        const char *first_name = NULL;

        for (size_t i = 0; i < ct->v.arr.len; i++) {
            const TriPiJson *entry = ct->v.arr.items[i];
            if (!entry || entry->type != TRIPI_JSON_OBJECT) continue;
            const char *ename = tripi_json_get_str(entry, "name", "");
            const TriPiJson *etmpl = tripi_json_get(entry, "template");
            if (!etmpl || etmpl->type != TRIPI_JSON_STRING || !etmpl->v.str.s || etmpl->v.str.len == 0) {
                continue;
            }
            if (!fallback_first) {
                fallback_first = etmpl;
                first_name = ename;
            }
            if (strcmp(ename, want) == 0) {
                matched = etmpl;
                matched_name = ename;
                break;
            }
        }
        if (!matched && (!preferred_variant || !preferred_variant[0])) {
            matched = fallback_first;
            matched_name = first_name;
        }
        if (!matched) {
            (void)tripi_jinja_source_set(src, TRIPI_JINJA_SRC_NONE, NULL, 0, detected_name, NULL, NULL);
            return jerr_set(err, TRIPI_JINJA_ERR_MISSING_TEMPLATE, 0, 0, 0,
                            "chat_template variant '%s' not found in tokenizer_config.json", want);
        }
        return tripi_jinja_source_set(src, TRIPI_JINJA_SRC_TOKENIZER_CONFIG,
                                      matched->v.str.s, matched->v.str.len,
                                      detected_name, matched_name, err);
    }

    return jerr_set(err, TRIPI_JINJA_ERR_INVALID_ARG, 0, 0, 0,
                    "tokenizer_config.json chat_template has unsupported JSON type");
}

TriPiJinjaStatus tripi_jinja_resolve_template_mode(
    const char *template_arg,
    bool legacy_jinja_flag,
    const TriPiJinjaTemplateSource *embedded_src,
    TriPiTemplateModeResolution *out,
    TriPiJinjaError *err
) {
    jerr_clear(err);
    if (!out) return jerr_set(err, TRIPI_JINJA_ERR_INVALID_ARG, 0, 0, 0, "null mode resolution output");
    memset(out, 0, sizeof(*out));
    out->legacy_jinja_flag_seen = legacy_jinja_flag;

    bool explicit_jinja = (template_arg && strcmp(template_arg, "jinja") == 0);

    if (explicit_jinja) {
        out->mode = TRIPI_TEMPLATE_MODE_JINJA;
        snprintf(out->effective_template, sizeof(out->effective_template), "jinja");
        if (legacy_jinja_flag) {
            out->deprecation_notice_needed = true;
            snprintf(out->notice, sizeof(out->notice),
                     "notice: --jinja is deprecated and redundant with --template jinja; drop --jinja in future scripts");
        }
        if (embedded_src && !tripi_jinja_source_has_template(embedded_src)) {
            return jerr_set(err, TRIPI_JINJA_ERR_MISSING_TEMPLATE, 0, 0, 0,
                            "--template jinja requested, but model has no embedded tokenizer.chat_template source");
        }
        return TRIPI_JINJA_OK;
    }

    out->mode = TRIPI_TEMPLATE_MODE_BUILTIN;
    if (template_arg && template_arg[0]) {
        snprintf(out->effective_template, sizeof(out->effective_template), "%s", template_arg);
    } else if (embedded_src && embedded_src->detected_name[0]) {
        snprintf(out->effective_template, sizeof(out->effective_template), "%s", embedded_src->detected_name);
    } else {
        snprintf(out->effective_template, sizeof(out->effective_template), "auto");
    }

    if (legacy_jinja_flag) {
        out->deprecation_notice_needed = true;
        snprintf(out->notice, sizeof(out->notice),
                 "notice: --jinja is deprecated and preserves built-in template rendering for compatibility; "
                 "pass --template jinja to opt in to the validated embedded Jinja2 interpreter");
    }
    return TRIPI_JINJA_OK;
}

/* ============================================================================
 * Tracked Memory Pool (Zero-Leak Compile & Exec Arena + Exact Budget Accounting)
 * ============================================================================ */

#define JPOOL_SLAB_MIN 8192u

typedef struct JPoolSlab {
    struct JPoolSlab *next;
    size_t            used;
    size_t            cap;
    unsigned char     data[];
} JPoolSlab;

typedef struct JPoolBlock {
    struct JPoolBlock *prev;
    struct JPoolBlock *next;
    size_t             bytes;
    uint64_t           _align_pad;
} JPoolBlock;

_Static_assert((sizeof(JPoolBlock) % sizeof(double)) == 0, "JPoolBlock alignment");

typedef struct {
    JPoolSlab  *slabs;
    JPoolBlock *blocks;
    size_t      used_bytes;
    size_t      max_bytes;
    bool        budget_hit;
    bool        oom_hit;
} JPool;

static void jpool_init(JPool *p, size_t max_bytes) {
    memset(p, 0, sizeof(*p));
    p->max_bytes = max_bytes;
}

static void jpool_destroy(JPool *p) {
    if (!p) return;
    JPoolSlab *s = p->slabs;
    while (s) {
        JPoolSlab *nx = s->next;
        free(s);
        s = nx;
    }
    JPoolBlock *b = p->blocks;
    while (b) {
        JPoolBlock *nx = b->next;
        free(b);
        b = nx;
    }
    memset(p, 0, sizeof(*p));
}

static size_t align8(size_t n) {
    if (n > SIZE_MAX - 7u) return SIZE_MAX;
    return (n + 7u) & ~(size_t)7u;
}

static void *jpool_alloc(JPool *p, size_t nbytes) {
    if (!p) return NULL;
    size_t sz = align8(nbytes ? nbytes : 1u);
    if (sz == SIZE_MAX || sz > p->max_bytes || p->used_bytes > p->max_bytes - sz) {
        p->budget_hit = true;
        return NULL;
    }
    if (p->slabs && p->slabs->cap - p->slabs->used >= sz) {
        void *ptr = p->slabs->data + p->slabs->used;
        p->slabs->used += sz;
        p->used_bytes  += sz;
        memset(ptr, 0, sz);
        return ptr;
    }
    size_t slab_cap = sz > JPOOL_SLAB_MIN ? sz : JPOOL_SLAB_MIN;
    if (slab_cap > SIZE_MAX - sizeof(JPoolSlab)) {
        p->budget_hit = true;
        return NULL;
    }
    JPoolSlab *ns = (JPoolSlab *)malloc(sizeof(JPoolSlab) + slab_cap);
    if (!ns) {
        p->oom_hit = true;
        return NULL;
    }
    ns->next = p->slabs;
    ns->used = sz;
    ns->cap  = slab_cap;
    p->slabs = ns;
    p->used_bytes += sz;
    memset(ns->data, 0, sz);
    return ns->data;
}

static char *jpool_strndup(JPool *p, const char *s, size_t n) {
    if (n > SIZE_MAX - 1u) {
        p->budget_hit = true;
        return NULL;
    }
    char *out = (char *)jpool_alloc(p, n + 1u);
    if (!out) return NULL;
    if (n > 0 && s) memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

/* Tracked growable typed vector backed by JPoolBlock (enforces max_bytes live). */
static void *jpool_vec_grow(JPool *p, JPoolBlock **hdr_io, size_t elem_sz,
                            size_t cur_cap, size_t min_cap, size_t init_cap,
                            size_t *out_cap) {
    if (!p || !hdr_io || elem_sz == 0u) return NULL;
    if (min_cap <= cur_cap && *hdr_io) {
        *out_cap = cur_cap;
        return (void *)(*hdr_io + 1);
    }
    size_t ncap = cur_cap ? cur_cap : (init_cap ? init_cap : 16u);
    while (ncap < min_cap) {
        if (ncap > SIZE_MAX / 2u) {
            ncap = min_cap;
            break;
        }
        ncap *= 2u;
    }
    if (ncap > (SIZE_MAX - sizeof(JPoolBlock)) / elem_sz) {
        p->budget_hit = true;
        return NULL;
    }
    size_t nbytes = ncap * elem_sz;
    size_t old_bytes = *hdr_io ? (*hdr_io)->bytes : 0u;
    size_t delta = (nbytes > old_bytes) ? (nbytes - old_bytes) : 0u;
    if (delta > p->max_bytes || p->used_bytes > p->max_bytes - delta) {
        p->budget_hit = true;
        return NULL;
    }

    JPoolBlock *old  = *hdr_io;
    JPoolBlock *prev = old ? old->prev : NULL;
    JPoolBlock *next = old ? old->next : NULL;
    JPoolBlock *nb   = (JPoolBlock *)realloc(old, sizeof(JPoolBlock) + nbytes);
    if (!nb) {
        p->oom_hit = true;
        return NULL;
    }
    if (old) {
        if (prev) prev->next = nb;
        else      p->blocks = nb;
        if (next) next->prev = nb;
    } else {
        nb->prev = NULL;
        nb->next = p->blocks;
        if (p->blocks) p->blocks->prev = nb;
        p->blocks = nb;
    }
    nb->bytes = nbytes;
    p->used_bytes += delta;
    *hdr_io  = nb;
    *out_cap = ncap;
    return (void *)(nb + 1);
}

static void *jpool_vec_shrink(JPool *p, JPoolBlock **hdr_io, size_t exact_bytes) {
    if (!p || !hdr_io || !*hdr_io) return NULL;
    JPoolBlock *old = *hdr_io;
    if (exact_bytes == 0u) {
        if (old->prev) old->prev->next = old->next;
        else           p->blocks = old->next;
        if (old->next) old->next->prev = old->prev;
        if (p->used_bytes >= old->bytes) p->used_bytes -= old->bytes;
        free(old);
        *hdr_io = NULL;
        return NULL;
    }
    if (exact_bytes >= old->bytes) return (void *)(old + 1);
    JPoolBlock *prev = old->prev;
    JPoolBlock *next = old->next;
    size_t old_bytes = old->bytes;
    JPoolBlock *nb = (JPoolBlock *)realloc(old, sizeof(JPoolBlock) + exact_bytes);
    if (!nb) return (void *)(old + 1); /* shrink failure is non-fatal */
    if (prev) prev->next = nb;
    else      p->blocks = nb;
    if (next) next->prev = nb;
    nb->bytes = exact_bytes;
    if (p->used_bytes >= old_bytes - exact_bytes) {
        p->used_bytes -= (old_bytes - exact_bytes);
    }
    *hdr_io = nb;
    return (void *)(nb + 1);
}

/* Tracked growable buffer backed by JPoolBlock (realloc-safe & leak-proof). */
typedef struct {
    JPool      *pool;
    JPoolBlock *hdr;
    char       *buf;
    size_t      len;
    size_t      cap;
    size_t      hard_cap;
} JBuf;

static void jbuf_init(JBuf *jb, JPool *pool, size_t hard_cap) {
    memset(jb, 0, sizeof(*jb));
    jb->pool     = pool;
    jb->hard_cap = hard_cap;
}

static bool jbuf_reserve(JBuf *jb, size_t extra) {
    if (!jb || !jb->pool) return false;
    if (extra > SIZE_MAX - jb->len - 1u) {
        jb->pool->budget_hit = true;
        return false;
    }
    size_t need = jb->len + extra;
    if (jb->hard_cap > 0 && need > jb->hard_cap) {
        jb->pool->budget_hit = true;
        return false;
    }
    if (need + 1u <= jb->cap) return true;

    size_t ncap = jb->cap ? jb->cap : 64u;
    while (ncap < need + 1u) {
        if (ncap > SIZE_MAX / 2u) {
            ncap = need + 1u;
            break;
        }
        ncap *= 2u;
    }
    if (jb->hard_cap > 0 && ncap > jb->hard_cap + 1u) {
        ncap = jb->hard_cap + 1u;
    }
    if (ncap > SIZE_MAX - sizeof(JPoolBlock)) {
        jb->pool->budget_hit = true;
        return false;
    }
    size_t old_bytes = jb->hdr ? jb->hdr->bytes : 0u;
    size_t delta = (ncap > old_bytes) ? (ncap - old_bytes) : 0u;
    if (delta > jb->pool->max_bytes || jb->pool->used_bytes > jb->pool->max_bytes - delta) {
        jb->pool->budget_hit = true;
        return false;
    }

    JPoolBlock *old = jb->hdr;
    JPoolBlock *prev = old ? old->prev : NULL;
    JPoolBlock *next = old ? old->next : NULL;

    JPoolBlock *nb = (JPoolBlock *)realloc(old, sizeof(JPoolBlock) + ncap);
    if (!nb) {
        jb->pool->oom_hit = true;
        return false;
    }
    if (old) {
        if (prev) prev->next = nb;
        else      jb->pool->blocks = nb;
        if (next) next->prev = nb;
    } else {
        nb->prev = NULL;
        nb->next = jb->pool->blocks;
        if (jb->pool->blocks) jb->pool->blocks->prev = nb;
        jb->pool->blocks = nb;
    }
    nb->bytes = ncap;
    jb->pool->used_bytes += delta;
    jb->hdr = nb;
    jb->buf = (char *)(nb + 1);
    jb->cap = ncap;
    jb->buf[jb->len] = '\0';
    return true;
}

static bool jbuf_append(JBuf *jb, const char *s, size_t n) {
    if (n == 0) {
        if (!jb->buf) return jbuf_reserve(jb, 0);
        return true;
    }
    if (!jbuf_reserve(jb, n)) return false;
    memcpy(jb->buf + jb->len, s, n);
    jb->len += n;
    jb->buf[jb->len] = '\0';
    return true;
}

static bool jbuf_puts(JBuf *jb, const char *s) {
    return jbuf_append(jb, s ? s : "", s ? strlen(s) : 0u);
}

static bool jbuf_putc(JBuf *jb, char c) {
    return jbuf_append(jb, &c, 1u);
}

static bool jbuf_printf(JBuf *jb, const char *fmt, ...) {
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) return false;
    if ((size_t)n < sizeof(tmp)) {
        return jbuf_append(jb, tmp, (size_t)n);
    }
    if (!jbuf_reserve(jb, (size_t)n)) return false;
    va_start(ap, fmt);
    vsnprintf(jb->buf + jb->len, (size_t)n + 1u, fmt, ap);
    va_end(ap);
    jb->len += (size_t)n;
    return true;
}

/* ============================================================================
 * UTF-8 & Pure-C Deterministic UTC Calendar Formatter
 * ============================================================================ */

static size_t utf8_decode_one(const char *s, size_t len, uint32_t *out_cp) {
    if (len == 0) { *out_cp = 0; return 0; }
    unsigned char c0 = (unsigned char)s[0];
    if (c0 < 0x80u) { *out_cp = c0; return 1u; }
    if ((c0 & 0xE0u) == 0xC0u && len >= 2u && ((unsigned char)s[1] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((unsigned char)s[1] & 0x3Fu);
        if (cp >= 0x80u) { *out_cp = cp; return 2u; }
    } else if ((c0 & 0xF0u) == 0xE0u && len >= 3u &&
               ((unsigned char)s[1] & 0xC0u) == 0x80u &&
               ((unsigned char)s[2] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                      ((uint32_t)((unsigned char)s[1] & 0x3Fu) << 6) |
                      (uint32_t)((unsigned char)s[2] & 0x3Fu);
        if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) { *out_cp = cp; return 3u; }
    } else if ((c0 & 0xF8u) == 0xF0u && len >= 4u &&
               ((unsigned char)s[1] & 0xC0u) == 0x80u &&
               ((unsigned char)s[2] & 0xC0u) == 0x80u &&
               ((unsigned char)s[3] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                      ((uint32_t)((unsigned char)s[1] & 0x3Fu) << 12) |
                      ((uint32_t)((unsigned char)s[2] & 0x3Fu) << 6) |
                      (uint32_t)((unsigned char)s[3] & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_cp = cp; return 4u; }
    }
    *out_cp = c0;
    return 1u;
}

static size_t utf8_encode_one(uint32_t cp, char out[4]) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1u;
    } else if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    } else if (cp < 0x10000u) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    } else if (cp <= 0x10FFFFu) {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4u;
    }
    return 0u;
}

static size_t utf8_cp_count(const char *s, size_t len) {
    size_t i = 0, cnt = 0;
    while (i < len) {
        uint32_t cp = 0;
        size_t adv = utf8_decode_one(s + i, len - i, &cp);
        i += adv ? adv : 1u;
        cnt++;
    }
    return cnt;
}

/* Howard Hinnant's exact civil-from-days UTC calendar breakdown (ZERO TZ/locale access). */
typedef struct {
    int64_t year;
    int     month;  /* 1..12 */
    int     day;    /* 1..31 */
    int     wday;   /* 0=Sun..6=Sat */
    int     yday;   /* 1..366 */
    int     hour;   /* 0..23 */
    int     minute; /* 0..59 */
    int     second; /* 0..59 */
} UtcTime;

static void utc_from_unix(int64_t ts, UtcTime *out) {
    int64_t days = ts / 86400;
    int64_t rem  = ts % 86400;
    if (rem < 0) {
        rem  += 86400;
        days -= 1;
    }
    out->hour   = (int)(rem / 3600);
    out->minute = (int)((rem % 3600) / 60);
    out->second = (int)(rem % 60);

    int64_t wd = (days + 4) % 7;
    if (wd < 0) wd += 7;
    out->wday = (int)wd;

    int64_t z   = days + 719468;
    int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    uint64_t doe = (uint64_t)(z - era * 146097);
    uint64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int64_t  y   = (int64_t)yoe + era * 400;
    uint64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    uint64_t mp  = (5 * doy + 2) / 153;
    uint64_t d   = doy - (153 * mp + 2) / 5 + 1;
    uint64_t m   = mp < 10 ? mp + 3 : mp - 9;
    if (m <= 2) y += 1;

    out->year  = y;
    out->month = (int)m;
    out->day   = (int)d;

    static const int mdays_cum[12] = { 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334 };
    bool leap = ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
    out->yday = mdays_cum[out->month - 1] + out->day + ((leap && out->month > 2) ? 1 : 0);
}

static bool format_utc_strftime(int64_t unix_ts, const char *fmt, size_t fmt_len, JBuf *out) {
    static const char *const MON_ABBR[12] = {
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    };
    static const char *const MON_FULL[12] = {
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    };
    static const char *const DAY_ABBR[7] = {
        "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"
    };
    static const char *const DAY_FULL[7] = {
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
    };

    UtcTime t;
    utc_from_unix(unix_ts, &t);

    for (size_t i = 0; i < fmt_len; i++) {
        if (fmt[i] != '%' || i + 1u >= fmt_len) {
            if (!jbuf_putc(out, fmt[i])) return false;
            continue;
        }
        char spec = fmt[++i];
        bool ok = true;
        switch (spec) {
            case '%': ok = jbuf_putc(out, '%'); break;
            case 'Y': ok = jbuf_printf(out, "%04lld", (long long)t.year); break;
            case 'y': {
                int yy = (int)(t.year % 100);
                if (yy < 0) yy += 100;
                ok = jbuf_printf(out, "%02d", yy);
                break;
            }
            case 'm': ok = jbuf_printf(out, "%02d", t.month); break;
            case 'd': ok = jbuf_printf(out, "%02d", t.day); break;
            case 'e': ok = jbuf_printf(out, "%2d", t.day); break;
            case 'b': case 'h': ok = jbuf_puts(out, MON_ABBR[t.month - 1]); break;
            case 'B': ok = jbuf_puts(out, MON_FULL[t.month - 1]); break;
            case 'a': ok = jbuf_puts(out, DAY_ABBR[t.wday]); break;
            case 'A': ok = jbuf_puts(out, DAY_FULL[t.wday]); break;
            case 'H': ok = jbuf_printf(out, "%02d", t.hour); break;
            case 'I': {
                int h12 = t.hour % 12;
                if (h12 == 0) h12 = 12;
                ok = jbuf_printf(out, "%02d", h12);
                break;
            }
            case 'p': ok = jbuf_puts(out, t.hour < 12 ? "AM" : "PM"); break;
            case 'M': ok = jbuf_printf(out, "%02d", t.minute); break;
            case 'S': ok = jbuf_printf(out, "%02d", t.second); break;
            case 'j': ok = jbuf_printf(out, "%03d", t.yday); break;
            case 'w': ok = jbuf_printf(out, "%d", t.wday); break;
            case 'u': ok = jbuf_printf(out, "%d", t.wday == 0 ? 7 : t.wday); break;
            case 'F': ok = jbuf_printf(out, "%04lld-%02d-%02d", (long long)t.year, t.month, t.day); break;
            case 'T': ok = jbuf_printf(out, "%02d:%02d:%02d", t.hour, t.minute, t.second); break;
            case 'Z': ok = jbuf_puts(out, "UTC"); break;
            default:
                ok = jbuf_putc(out, '%') && jbuf_putc(out, spec);
                break;
        }
        if (!ok) return false;
    }
    return true;
}

/* ============================================================================
 * AST Definitions
 * ============================================================================ */

typedef enum {
    EXPR_LITERAL_NONE = 0,
    EXPR_LITERAL_BOOL,
    EXPR_LITERAL_INT,
    EXPR_LITERAL_FLOAT,
    EXPR_LITERAL_STRING,
    EXPR_VAR,
    EXPR_LIST,
    EXPR_DICT,
    EXPR_UNARY,
    EXPR_BINARY,
    EXPR_COMPARE,
    EXPR_TERNARY,
    EXPR_TEST,
    EXPR_ATTR,
    EXPR_SUBSCRIPT,
    EXPR_SLICE,
    EXPR_CALL,
    EXPR_FILTER,
} ExprKind;

typedef enum {
    UOP_NEG = 0,
    UOP_POS,
    UOP_NOT,
} UnaryOp;

typedef enum {
    BOP_OR = 0,
    BOP_AND,
    BOP_CONCAT, /* ~ */
    BOP_ADD,
    BOP_SUB,
    BOP_MUL,
    BOP_DIV,
    BOP_FLOORDIV,
    BOP_MOD,
} BinOp;

typedef enum {
    CMP_EQ = 0,
    CMP_NE,
    CMP_LT,
    CMP_LE,
    CMP_GT,
    CMP_GE,
    CMP_IN,
    CMP_NOT_IN,
} CmpOp;

typedef struct Expr Expr;

typedef struct {
    const char *kw_name; /* NULL for positional argument */
    Expr       *expr;
} CallArg;

typedef struct {
    Expr *key;
    Expr *val;
} DictPair;

typedef struct {
    CmpOp op;
    Expr *rhs;
} CmpTerm;

struct Expr {
    ExprKind kind;
    size_t   offset;
    uint32_t line;
    uint32_t col;
    union {
        bool    bval;
        int64_t ival;
        double  fval;
        struct { const char *s; size_t len; } sval;
        struct { const char *name; } var;
        struct { Expr **items; size_t len; bool is_tuple; } list;
        struct { DictPair *pairs; size_t len; } dict;
        struct { UnaryOp op; Expr *operand; } unary;
        struct { BinOp op; Expr *lhs; Expr *rhs; } bin;
        struct { Expr *first; CmpTerm *terms; size_t n_terms; } cmp;
        struct { Expr *cond; Expr *then_expr; Expr *else_expr; } ternary;
        struct { Expr *expr; const char *test_name; bool negated; CallArg *args; size_t n_args; } test;
        struct { Expr *obj; const char *attr; } attr;
        struct { Expr *obj; Expr *index; } sub;
        struct { Expr *obj; Expr *start; Expr *stop; Expr *step; } slice;
        struct { Expr *callee; CallArg *args; size_t n_args; } call;
        struct { Expr *expr; const char *filter_name; CallArg *args; size_t n_args; } filter;
    } u;
};

typedef enum {
    STMT_TEXT = 0,
    STMT_OUTPUT,
    STMT_IF,
    STMT_FOR,
    STMT_SET_VAR,
    STMT_SET_ATTR,
    STMT_SET_BLOCK,
    STMT_MACRO,
    STMT_BREAK,
    STMT_CONTINUE,
} StmtKind;

typedef struct Stmt Stmt;

typedef struct {
    Stmt **items;
    size_t len;
} StmtList;

typedef struct {
    Expr    *cond;
    StmtList body;
} IfBranch;

typedef struct {
    const char *name;
    Expr       *default_expr;
} MacroParam;

struct Stmt {
    StmtKind kind;
    size_t   offset;
    uint32_t line;
    uint32_t col;
    union {
        struct { const char *s; size_t len; } text;
        struct { Expr *expr; } output;
        struct { IfBranch *branches; size_t n_branches; StmtList else_body; } if_s;
        struct {
            const char *var1;
            const char *var2; /* optional for tuple unpacking `for k, v in ...` */
            Expr       *iter;
            Expr       *filter_cond; /* optional `if cond` */
            StmtList    body;
            StmtList    else_body;
        } for_s;
        struct { const char *name; Expr *expr; } set_var;
        struct { const char *obj_name; const char *attr_name; Expr *expr; } set_attr;
        struct { const char *name; StmtList body; } set_block;
        struct {
            const char *name;
            uint32_t    macro_id;
            MacroParam *params;
            size_t      n_params;
            StmtList    body;
        } macro_s;
    } u;
};

typedef struct {
    const char *name;
    Stmt       *stmt;
    uint32_t    macro_id;
} CompiledMacro;

struct TriPiJinjaTemplate {
    JPool            pool;
    StmtList         root;
    CompiledMacro   *macros;
    size_t           n_macros;
    size_t           ast_nodes;
    bool             uses_strftime;
    TriPiJinjaLimits compile_limits;
};

/* ============================================================================
 * Compile-Time Allowlists (Strictly Bounded HuggingFace Dialect)
 * ============================================================================ */

static bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static bool is_ident_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static bool is_ident_cont(char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

static bool is_dunder_name(const char *s) {
    return s && s[0] == '_' && s[1] == '_';
}

static bool str_in_table(const char *s, const char *const *tbl) {
    if (!s) return false;
    for (size_t i = 0; tbl[i] != NULL; i++) {
        if (strcmp(s, tbl[i]) == 0) return true;
    }
    return false;
}

static bool is_supported_filter(const char *name) {
    static const char *const FILTERS[] = {
        "tojson", "trim", "strip", "lower", "upper", "title", "capitalize",
        "length", "count", "default", "d", "join", "string", "int", "float",
        "bool", "replace", "selectattr", "rejectattr", "list", "first", "last",
        "reverse", "items", "sort", "map", "safe", "abs", NULL
    };
    return str_in_table(name, FILTERS);
}

static bool is_supported_test(const char *name) {
    static const char *const TESTS[] = {
        "defined", "undefined", "none", "string", "mapping", "iterable",
        "sequence", "boolean", "number", "integer", "float", "true", "false",
        "odd", "even", "divisibleby", "equalto", "eq", "ne", "lt", "le", "gt",
        "ge", "in", "startingwith", "endingwith", NULL
    };
    return str_in_table(name, TESTS);
}

static bool is_supported_method(const char *name) {
    static const char *const METHODS[] = {
        "strip", "lstrip", "rstrip", "startswith", "endswith", "split", "rsplit",
        "replace", "lower", "upper", "title", "capitalize", "find", "join",
        "get", "items", "keys", "values", NULL
    };
    return str_in_table(name, METHODS);
}

static bool is_supported_global(const char *name) {
    static const char *const GLOBALS[] = {
        "namespace", "strftime_now", "raise_exception", "range", "dict", NULL
    };
    return str_in_table(name, GLOBALS);
}

/* ============================================================================
 * Template-Level Lexer (Exact HF Transformers trim_blocks + lstrip_blocks)
 * ============================================================================ */

typedef enum {
    CHUNK_TEXT = 0,
    CHUNK_EXPR,
    CHUNK_STMT,
    CHUNK_COMMENT,
} ChunkKind;

typedef struct {
    ChunkKind   kind;
    const char *data;
    size_t      len;
    size_t      offset;
    uint32_t    line;
    uint32_t    col;
    bool        strip_left;
    bool        strip_right;
    bool        keep_lstrip;
} Chunk;

static void advance_lc(const char *s, size_t n, uint32_t *line, uint32_t *col) {
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\n') {
            (*line)++;
            *col = 1;
        } else {
            (*col)++;
        }
    }
}

/* Normalize CRLF/CR to LF and apply keep_trailing_newline=False (strip 1 trailing \n). */
static char *normalize_source(JPool *pool, const char *src, size_t len, size_t *out_len) {
    char *buf = (char *)jpool_alloc(pool, len + 1u);
    if (!buf) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < len; i++) {
        if (src[i] == '\r') {
            buf[j++] = '\n';
            if (i + 1u < len && src[i + 1u] == '\n') i++;
        } else {
            buf[j++] = src[i];
        }
    }
    if (j > 0 && buf[j - 1u] == '\n') {
        j--;
    }
    buf[j] = '\0';
    *out_len = j;
    return buf;
}

/* Scan inside {{ ... }} or {% ... %} for closing delimiter respecting quotes & escapes. */
static bool find_tag_close(const char *s, size_t len, size_t start, char c0, char c1, size_t *out_close) {
    char in_quote = 0;
    for (size_t i = start; i + 1u < len; i++) {
        char c = s[i];
        if (in_quote) {
            if (c == '\\') {
                if (i + 1u < len) i++;
                continue;
            }
            if (c == in_quote) in_quote = 0;
            continue;
        }
        if (c == '\'' || c == '"') {
            in_quote = c;
            continue;
        }
        if (c == c0 && s[i + 1u] == c1) {
            *out_close = i;
            return true;
        }
    }
    return false;
}

static TriPiJinjaStatus lex_template_chunks(
    JPool *pool,
    const char *s,
    size_t len,
    Chunk **out_chunks,
    size_t *out_n,
    TriPiJinjaError *err
) {
    JPoolBlock *hdr = NULL;
    size_t cap = 0u;
    size_t n = 0;
    Chunk *arr = (Chunk *)jpool_vec_grow(pool, &hdr, sizeof(Chunk), 0u, 16u, 16u, &cap);
    if (!arr) {
        return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                        0, 1, 1, "compile memory budget exceeded allocating chunk array");
    }

    size_t pos = 0;
    uint32_t line = 1, col = 1;
    size_t text_start = 0;
    uint32_t text_line = 1, text_col = 1;

    while (pos < len) {
        bool is_expr = (pos + 1u < len && s[pos] == '{' && s[pos + 1u] == '{');
        bool is_stmt = (pos + 1u < len && s[pos] == '{' && s[pos + 1u] == '%');
        bool is_comm = (pos + 1u < len && s[pos] == '{' && s[pos + 1u] == '#');

        if (!is_expr && !is_stmt && !is_comm) {
            if (s[pos] == '\n') { line++; col = 1; } else { col++; }
            pos++;
            continue;
        }

        /* Flush preceding text chunk if non-empty */
        if (pos > text_start) {
            if (n == cap) {
                Chunk *na = (Chunk *)jpool_vec_grow(pool, &hdr, sizeof(Chunk), cap, n + 1u, 16u, &cap);
                if (!na) {
                    return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                                    pos, line, col, "compile memory budget exceeded growing chunks");
                }
                arr = na;
            }
            arr[n++] = (Chunk){
                .kind = CHUNK_TEXT,
                .data = s + text_start,
                .len  = pos - text_start,
                .offset = text_start,
                .line = text_line,
                .col  = text_col,
            };
        }

        size_t tag_off = pos;
        uint32_t tag_line = line, tag_col = col;
        size_t inner_start = pos + 2u;
        bool strip_left = false;
        bool keep_lstrip = false;

        if (inner_start < len && s[inner_start] == '-') {
            strip_left = true;
            inner_start++;
        } else if ((is_stmt || is_comm) && inner_start < len && s[inner_start] == '+') {
            keep_lstrip = true;
            inner_start++;
        }

        size_t close_pos = 0;
        bool found = false;
        if (is_comm) {
            for (size_t i = inner_start; i + 1u < len; i++) {
                if (s[i] == '#' && s[i + 1u] == '}') {
                    close_pos = i;
                    found = true;
                    break;
                }
            }
        } else if (is_expr) {
            found = find_tag_close(s, len, inner_start, '}', '}', &close_pos);
        } else {
            found = find_tag_close(s, len, inner_start, '%', '}', &close_pos);
        }

        if (!found) {
            return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, tag_off, tag_line, tag_col,
                            "unterminated %s tag",
                            is_comm ? "comment" : (is_expr ? "expression '{{'" : "statement '{%'"));
        }

        size_t inner_end = close_pos;
        bool strip_right = false;
        if (inner_end > inner_start && s[inner_end - 1u] == '-') {
            strip_right = true;
            inner_end--;
        }

        if (n == cap) {
            Chunk *na = (Chunk *)jpool_vec_grow(pool, &hdr, sizeof(Chunk), cap, n + 1u, 16u, &cap);
            if (!na) {
                return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                                tag_off, tag_line, tag_col, "compile memory budget exceeded growing chunks");
            }
            arr = na;
        }
        arr[n++] = (Chunk){
            .kind        = is_comm ? CHUNK_COMMENT : (is_expr ? CHUNK_EXPR : CHUNK_STMT),
            .data        = s + inner_start,
            .len         = inner_end - inner_start,
            .offset      = tag_off,
            .line        = tag_line,
            .col         = tag_col,
            .strip_left  = strip_left,
            .strip_right = strip_right,
            .keep_lstrip = keep_lstrip,
        };

        size_t next_pos = close_pos + 2u;
        advance_lc(s + pos, next_pos - pos, &line, &col);
        pos = next_pos;
        text_start = pos;
        text_line  = line;
        text_col   = col;
    }

    if (pos > text_start) {
        if (n == cap) {
            Chunk *na = (Chunk *)jpool_vec_grow(pool, &hdr, sizeof(Chunk), cap, n + 1u, 16u, &cap);
            if (!na) {
                return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                                text_start, text_line, text_col, "compile memory budget exceeded growing chunks");
            }
            arr = na;
        }
        arr[n++] = (Chunk){
            .kind   = CHUNK_TEXT,
            .data   = s + text_start,
            .len    = pos - text_start,
            .offset = text_start,
            .line   = text_line,
            .col    = text_col,
        };
    }

    /* Apply HuggingFace Transformers whitespace rules:
     * trim_blocks=True, lstrip_blocks=True, plus explicit `{%-`, `-%}`, `{{-`, `-}}`, `{#-`, `-#}`. */
    bool at_line_start = true;
    for (size_t i = 0; i < n; i++) {
        Chunk *c = &arr[i];
        if (c->kind == CHUNK_TEXT) {
            /* Update line-start tracker based on original text before next tag sees it?
             * No: next tag inspects this text chunk AND our current `at_line_start` (whether
             * the start of THIS text chunk is at column 1 of a line). */
            continue;
        }

        bool is_block_tag = (c->kind == CHUNK_STMT || c->kind == CHUNK_COMMENT);

        /* 1. Left whitespace trimming on immediately preceding CHUNK_TEXT */
        if (i > 0 && arr[i - 1u].kind == CHUNK_TEXT) {
            Chunk *prev = &arr[i - 1u];
            if (c->strip_left) {
                while (prev->len > 0 && is_ascii_ws(prev->data[prev->len - 1u])) {
                    prev->len--;
                }
            } else if (is_block_tag && !c->keep_lstrip) {
                /* Strip trailing [ \t]+ after the last '\n' (or from start of chunk if chunk started at line start). */
                size_t k = prev->len;
                while (k > 0 && (prev->data[k - 1u] == ' ' || prev->data[k - 1u] == '\t')) {
                    k--;
                }
                if ((k > 0 && prev->data[k - 1u] == '\n') || (k == 0 && at_line_start)) {
                    prev->len = k;
                }
            }
        }

        /* 2. Right whitespace trimming on immediately following CHUNK_TEXT */
        bool trimmed_nl = false;
        if (i + 1u < n && arr[i + 1u].kind == CHUNK_TEXT) {
            Chunk *nxt = &arr[i + 1u];
            if (c->strip_right) {
                while (nxt->len > 0 && is_ascii_ws(nxt->data[0])) {
                    if (nxt->data[0] == '\n') trimmed_nl = true;
                    nxt->data++;
                    nxt->len--;
                }
            } else if (is_block_tag) {
                if (nxt->len > 0 && nxt->data[0] == '\n') {
                    nxt->data++;
                    nxt->len--;
                    trimmed_nl = true;
                }
            }
        }

        /* Determine whether the text chunk right after this tag begins at start-of-line */
        if (trimmed_nl) {
            at_line_start = true;
        } else if (c->kind == CHUNK_EXPR) {
            at_line_start = false;
        } else if (i > 0 && arr[i - 1u].kind == CHUNK_TEXT && arr[i - 1u].len > 0) {
            at_line_start = (arr[i - 1u].data[arr[i - 1u].len - 1u] == '\n');
        }
    }

    /* Shrink pool-backed chunk array to exact used size (already owned by pool) */
    Chunk *out = (Chunk *)jpool_vec_shrink(pool, &hdr, n * sizeof(Chunk));
    *out_chunks = out;
    *out_n = n;
    return TRIPI_JINJA_OK;
}

/* ============================================================================
 * Expression Tokenizer
 * ============================================================================ */

typedef enum {
    TOK_EOF = 0,
    TOK_IDENT,
    TOK_STRING,
    TOK_INT,
    TOK_FLOAT,
    TOK_LPAREN,
    TOK_RPAREN,
    TOK_LBRACK,
    TOK_RBRACK,
    TOK_LBRACE,
    TOK_RBRACE,
    TOK_COMMA,
    TOK_COLON,
    TOK_DOT,
    TOK_PIPE,
    TOK_ASSIGN,   /* = */
    TOK_EQ,       /* == */
    TOK_NE,       /* != */
    TOK_LT,       /* < */
    TOK_LE,       /* <= */
    TOK_GT,       /* > */
    TOK_GE,       /* >= */
    TOK_PLUS,     /* + */
    TOK_MINUS,    /* - */
    TOK_STAR,     /* * */
    TOK_SLASH,    /* / */
    TOK_FLOORDIV, /* // */
    TOK_MOD,      /* % */
    TOK_TILDE,    /* ~ */
} TokKind;

typedef struct {
    TokKind     kind;
    const char *str;
    size_t      len;
    int64_t     ival;
    double      fval;
    size_t      offset;
    uint32_t    line;
    uint32_t    col;
} Token;

typedef struct {
    Token *tokens;
    size_t len;
    size_t pos;
} TokStream;

static int parse_hex_n(const char *s, size_t n, uint32_t *out) {
    uint32_t v = 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(10 + c - 'A');
        else return -1;
    }
    *out = v;
    return 0;
}

static TriPiJinjaStatus lex_expr_tokens(
    JPool *pool,
    size_t max_string_bytes,
    const char *s,
    size_t len,
    size_t base_offset,
    uint32_t base_line,
    uint32_t base_col,
    TokStream *out,
    TriPiJinjaError *err
) {
    memset(out, 0, sizeof(*out));
    JPoolBlock *hdr = NULL;
    size_t cap = 0u;
    size_t n = 0;
    Token *arr = (Token *)jpool_vec_grow(pool, &hdr, sizeof(Token), 0u, 8u, 8u, &cap);
    if (!arr) {
        return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                        base_offset, base_line, base_col, "compile memory budget exceeded allocating tokens");
    }

    size_t i = 0;
    uint32_t line = base_line, col = base_col;

    while (i < len) {
        if (is_ascii_ws(s[i])) {
            if (s[i] == '\n') { line++; col = 1; } else { col++; }
            i++;
            continue;
        }

        if (n + 1u >= cap) {
            Token *na = (Token *)jpool_vec_grow(pool, &hdr, sizeof(Token), cap, n + 2u, 8u, &cap);
            if (!na) {
                return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                                base_offset + i, line, col, "compile memory budget exceeded growing tokens");
            }
            arr = na;
        }

        size_t tok_off = base_offset + i;
        uint32_t tok_line = line, tok_col = col;
        char c = s[i];

        /* String literal */
        if (c == '\'' || c == '"') {
            char q = c;
            i++; col++;
            JBuf sb;
            jbuf_init(&sb, pool, max_string_bytes);
            bool closed = false;
            while (i < len) {
                char ch = s[i++];
                if (ch == '\n') { line++; col = 1; } else { col++; }
                if (ch == q) {
                    closed = true;
                    break;
                }
                if (ch == '\\') {
                    if (i >= len) {
                        return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, tok_off, tok_line, tok_col,
                                        "unterminated escape in string literal");
                    }
                    char e = s[i++];
                    if (e == '\n') { line++; col = 1; continue; } /* line continuation */
                    col++;
                    bool ok = true;
                    switch (e) {
                        case '\\': ok = jbuf_putc(&sb, '\\'); break;
                        case '\'': ok = jbuf_putc(&sb, '\''); break;
                        case '"':  ok = jbuf_putc(&sb, '"'); break;
                        case 'n':  ok = jbuf_putc(&sb, '\n'); break;
                        case 'r':  ok = jbuf_putc(&sb, '\r'); break;
                        case 't':  ok = jbuf_putc(&sb, '\t'); break;
                        case 'b':  ok = jbuf_putc(&sb, '\b'); break;
                        case 'f':  ok = jbuf_putc(&sb, '\f'); break;
                        case 'a':  ok = jbuf_putc(&sb, '\a'); break;
                        case 'v':  ok = jbuf_putc(&sb, '\v'); break;
                        case '0':  ok = jbuf_putc(&sb, '\0'); break;
                        case 'x': {
                            uint32_t v = 0;
                            if (i + 2u > len || parse_hex_n(s + i, 2u, &v) != 0) {
                                return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, base_offset + i, line, col,
                                                "invalid \\xHH escape in string literal");
                            }
                            i += 2u; col += 2u;
                            char u8[4];
                            size_t ul = utf8_encode_one(v, u8);
                            ok = jbuf_append(&sb, u8, ul);
                            break;
                        }
                        case 'u': {
                            uint32_t v = 0;
                            if (i + 4u > len || parse_hex_n(s + i, 4u, &v) != 0) {
                                return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, base_offset + i, line, col,
                                                "invalid \\uHHHH escape in string literal");
                            }
                            i += 4u; col += 4u;
                            if (v >= 0xD800u && v <= 0xDFFFu) {
                                return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, base_offset + i, line, col,
                                                "lone surrogate in \\uHHHH escape");
                            }
                            char u8[4];
                            size_t ul = utf8_encode_one(v, u8);
                            ok = jbuf_append(&sb, u8, ul);
                            break;
                        }
                        case 'U': {
                            uint32_t v = 0;
                            if (i + 8u > len || parse_hex_n(s + i, 8u, &v) != 0 ||
                                v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) {
                                return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, base_offset + i, line, col,
                                                "invalid \\UHHHHHHHH escape in string literal");
                            }
                            i += 8u; col += 8u;
                            char u8[4];
                            size_t ul = utf8_encode_one(v, u8);
                            ok = jbuf_append(&sb, u8, ul);
                            break;
                        }
                        default:
                            ok = jbuf_putc(&sb, '\\') && jbuf_putc(&sb, e);
                            break;
                    }
                    if (!ok) {
                        return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                                        tok_off, tok_line, tok_col, "string literal exceeds budget");
                    }
                } else {
                    if (!jbuf_putc(&sb, ch)) {
                        return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                                        tok_off, tok_line, tok_col, "string literal exceeds budget");
                    }
                }
            }
            if (!closed) {
                return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, tok_off, tok_line, tok_col,
                                "unterminated string literal");
            }
            char *copy = jpool_strndup(pool, sb.buf ? sb.buf : "", sb.len);
            if (!copy) {
                return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                                tok_off, tok_line, tok_col, "compile memory budget exceeded");
            }
            arr[n++] = (Token){ .kind = TOK_STRING, .str = copy, .len = sb.len,
                                .offset = tok_off, .line = tok_line, .col = tok_col };
            continue;
        }

        /* Number literal */
        if (isdigit((unsigned char)c)) {
            size_t start = i;
            bool is_float = false;
            while (i < len && isdigit((unsigned char)s[i])) { i++; col++; }
            if (i + 1u < len && s[i] == '.' && isdigit((unsigned char)s[i + 1u])) {
                is_float = true;
                i++; col++;
                while (i < len && isdigit((unsigned char)s[i])) { i++; col++; }
            }
            if (i < len && (s[i] == 'e' || s[i] == 'E')) {
                is_float = true;
                i++; col++;
                if (i < len && (s[i] == '+' || s[i] == '-')) { i++; col++; }
                if (i >= len || !isdigit((unsigned char)s[i])) {
                    return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, tok_off, tok_line, tok_col,
                                    "malformed float exponent");
                }
                while (i < len && isdigit((unsigned char)s[i])) { i++; col++; }
            }
            size_t nlen = i - start;
            char tmp[128];
            if (nlen >= sizeof(tmp)) {
                return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, tok_off, tok_line, tok_col,
                                "numeric literal too long");
            }
            memcpy(tmp, s + start, nlen);
            tmp[nlen] = '\0';
            if (is_float) {
                char *ep = NULL;
                errno = 0;
                double dv = strtod(tmp, &ep);
                if (ep != tmp + nlen || !isfinite(dv)) {
                    return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, tok_off, tok_line, tok_col,
                                    "invalid float literal '%s'", tmp);
                }
                arr[n++] = (Token){ .kind = TOK_FLOAT, .fval = dv,
                                    .offset = tok_off, .line = tok_line, .col = tok_col };
            } else {
                uint64_t uv = 0;
                for (size_t k = 0; k < nlen; k++) {
                    uint64_t d = (uint64_t)(tmp[k] - '0');
                    if (uv > ((uint64_t)INT64_MAX - d) / 10ULL) {
                        return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, tok_off, tok_line, tok_col,
                                        "integer literal overflows int64");
                    }
                    uv = uv * 10ULL + d;
                }
                arr[n++] = (Token){ .kind = TOK_INT, .ival = (int64_t)uv,
                                    .offset = tok_off, .line = tok_line, .col = tok_col };
            }
            continue;
        }

        /* Identifier / keyword */
        if (is_ident_start(c)) {
            size_t start = i;
            while (i < len && is_ident_cont(s[i])) { i++; col++; }
            size_t idlen = i - start;
            char *id = jpool_strndup(pool, s + start, idlen);
            if (!id) {
                return jerr_set(err, pool->oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                                tok_off, tok_line, tok_col, "compile memory budget exceeded");
            }
            arr[n++] = (Token){ .kind = TOK_IDENT, .str = id, .len = idlen,
                                .offset = tok_off, .line = tok_line, .col = tok_col };
            continue;
        }

        /* Two-character operators */
        if (i + 1u < len) {
            char c2 = s[i + 1u];
            TokKind tk = TOK_EOF;
            if (c == '=' && c2 == '=') tk = TOK_EQ;
            else if (c == '!' && c2 == '=') tk = TOK_NE;
            else if (c == '<' && c2 == '=') tk = TOK_LE;
            else if (c == '>' && c2 == '=') tk = TOK_GE;
            else if (c == '/' && c2 == '/') tk = TOK_FLOORDIV;
            else if (c == '*' && c2 == '*') {
                return jerr_set(err, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, tok_off, tok_line, tok_col,
                                "unsupported operator '**'");
            }
            if (tk != TOK_EOF) {
                arr[n++] = (Token){ .kind = tk, .offset = tok_off, .line = tok_line, .col = tok_col };
                i += 2u; col += 2u;
                continue;
            }
        }

        /* Single-character tokens */
        TokKind tk = TOK_EOF;
        switch (c) {
            case '(': tk = TOK_LPAREN; break;
            case ')': tk = TOK_RPAREN; break;
            case '[': tk = TOK_LBRACK; break;
            case ']': tk = TOK_RBRACK; break;
            case '{': tk = TOK_LBRACE; break;
            case '}': tk = TOK_RBRACE; break;
            case ',': tk = TOK_COMMA;  break;
            case ':': tk = TOK_COLON;  break;
            case '.': tk = TOK_DOT;    break;
            case '|': tk = TOK_PIPE;   break;
            case '=': tk = TOK_ASSIGN; break;
            case '<': tk = TOK_LT;     break;
            case '>': tk = TOK_GT;     break;
            case '+': tk = TOK_PLUS;   break;
            case '-': tk = TOK_MINUS;  break;
            case '*': tk = TOK_STAR;   break;
            case '/': tk = TOK_SLASH;  break;
            case '%': tk = TOK_MOD;    break;
            case '~': tk = TOK_TILDE;  break;
            default:
                return jerr_set(err, TRIPI_JINJA_ERR_SYNTAX, tok_off, tok_line, tok_col,
                                "unexpected character '%c' (0x%02x)",
                                isprint((unsigned char)c) ? c : '?', (unsigned char)c);
        }
        arr[n++] = (Token){ .kind = tk, .offset = tok_off, .line = tok_line, .col = tok_col };
        i++; col++;
    }

    arr[n++] = (Token){ .kind = TOK_EOF, .offset = base_offset + len, .line = line, .col = col };

    Token *ptoks = (Token *)jpool_vec_shrink(pool, &hdr, n * sizeof(Token));
    out->tokens = ptoks;
    out->len    = n;
    out->pos    = 0;
    return TRIPI_JINJA_OK;
}

/* ============================================================================
 * Recursive-Descent Parser (AST Builder with Depth & Node Caps)
 * ============================================================================ */

typedef struct {
    TriPiJinjaTemplate *tmpl;
    TriPiJinjaLimits    limits;
    TriPiJinjaError    *err;
    Chunk              *chunks;
    size_t              n_chunks;
    size_t              chunk_pos;
    uint32_t            depth;
    uint32_t            loop_depth;
    bool                failed;
    TriPiJinjaStatus    fail_code;

    /* Temporary dynamic list of macro registrations during compile */
    CompiledMacro      *macros;
    size_t              n_macros;
    size_t              cap_macros;
} Parser;

static TriPiJinjaStatus parser_fail(Parser *p, TriPiJinjaStatus code, size_t off,
                                    uint32_t line, uint32_t col, const char *fmt, ...) {
    if (!p->failed) {
        p->failed = true;
        p->fail_code = code;
        if (p->err && p->err->code == TRIPI_JINJA_OK) {
            p->err->code   = code;
            p->err->offset = off;
            p->err->line   = line;
            p->err->col    = col;
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(p->err->message, sizeof(p->err->message), fmt, ap);
            va_end(ap);
        }
    }
    return code;
}

static bool parser_enter(Parser *p, size_t off, uint32_t line, uint32_t col) {
    if (p->depth >= p->limits.max_nesting_depth) {
        parser_fail(p, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, off, line, col,
                    "maximum nesting depth (%u) exceeded during parse", p->limits.max_nesting_depth);
        return false;
    }
    p->depth++;
    return true;
}

static void parser_leave(Parser *p) {
    if (p->depth > 0) p->depth--;
}

static Expr *new_expr(Parser *p, ExprKind kind, const Token *tok) {
    if (p->tmpl->ast_nodes >= p->limits.max_ast_nodes) {
        parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                    tok ? tok->offset : 0, tok ? tok->line : 0, tok ? tok->col : 0,
                    "AST node limit (%zu) exceeded", p->limits.max_ast_nodes);
        return NULL;
    }
    Expr *e = (Expr *)jpool_alloc(&p->tmpl->pool, sizeof(Expr));
    if (!e) {
        parser_fail(p, p->tmpl->pool.oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                    tok ? tok->offset : 0, tok ? tok->line : 0, tok ? tok->col : 0,
                    "compile memory budget exceeded");
        return NULL;
    }
    p->tmpl->ast_nodes++;
    e->kind = kind;
    if (tok) { e->offset = tok->offset; e->line = tok->line; e->col = tok->col; }
    return e;
}

static Stmt *new_stmt(Parser *p, StmtKind kind, const Chunk *ch) {
    if (p->tmpl->ast_nodes >= p->limits.max_ast_nodes) {
        parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                    ch ? ch->offset : 0, ch ? ch->line : 0, ch ? ch->col : 0,
                    "AST node limit (%zu) exceeded", p->limits.max_ast_nodes);
        return NULL;
    }
    Stmt *st = (Stmt *)jpool_alloc(&p->tmpl->pool, sizeof(Stmt));
    if (!st) {
        parser_fail(p, p->tmpl->pool.oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                    ch ? ch->offset : 0, ch ? ch->line : 0, ch ? ch->col : 0,
                    "compile memory budget exceeded");
        return NULL;
    }
    p->tmpl->ast_nodes++;
    st->kind = kind;
    if (ch) { st->offset = ch->offset; st->line = ch->line; st->col = ch->col; }
    return st;
}

static const Token *ts_peek(const TokStream *ts) {
    return &ts->tokens[ts->pos < ts->len ? ts->pos : ts->len - 1u];
}

static const Token *ts_peek_n(const TokStream *ts, size_t ahead) {
    size_t idx = ts->pos + ahead;
    return &ts->tokens[idx < ts->len ? idx : ts->len - 1u];
}

static const Token *ts_next(TokStream *ts) {
    const Token *t = ts_peek(ts);
    if (ts->pos + 1u < ts->len) ts->pos++;
    return t;
}

static bool ts_is_kw(const TokStream *ts, const char *kw) {
    const Token *t = ts_peek(ts);
    return t->kind == TOK_IDENT && strcmp(t->str, kw) == 0;
}

static bool ts_match_kw(TokStream *ts, const char *kw) {
    if (ts_is_kw(ts, kw)) {
        ts_next(ts);
        return true;
    }
    return false;
}

static bool ts_match(TokStream *ts, TokKind kind) {
    if (ts_peek(ts)->kind == kind) {
        ts_next(ts);
        return true;
    }
    return false;
}

static Expr *parse_expr(Parser *p, TokStream *ts);
static Expr *parse_or(Parser *p, TokStream *ts);

/* Parse call argument list `(arg1, kw=arg2, ...)` after consuming `(`. */
static bool parse_call_args(Parser *p, TokStream *ts, CallArg **out_args, size_t *out_n) {
    *out_args = NULL;
    *out_n = 0;
    if (ts_match(ts, TOK_RPAREN)) return true;

    size_t cap = 8u, n = 0;
    CallArg *tmp = (CallArg *)malloc(cap * sizeof(CallArg));
    if (!tmp) {
        parser_fail(p, TRIPI_JINJA_ERR_OOM, ts_peek(ts)->offset, ts_peek(ts)->line, ts_peek(ts)->col, "OOM");
        return false;
    }

    bool seen_kw = false;
    while (!p->failed) {
        if (ts_peek(ts)->kind == TOK_STAR) {
            free(tmp);
            parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, ts_peek(ts)->offset, ts_peek(ts)->line, ts_peek(ts)->col,
                        "unsupported star-argument unpacking in call");
            return false;
        }
        const char *kw = NULL;
        if (ts_peek(ts)->kind == TOK_IDENT && ts_peek_n(ts, 1)->kind == TOK_ASSIGN) {
            kw = ts_next(ts)->str;
            ts_next(ts); /* consume '=' */
            seen_kw = true;
        } else if (seen_kw) {
            free(tmp);
            parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ts_peek(ts)->offset, ts_peek(ts)->line, ts_peek(ts)->col,
                        "positional argument cannot follow keyword argument");
            return false;
        }
        Expr *arg_e = parse_expr(p, ts);
        if (!arg_e) { free(tmp); return false; }

        if (n == cap) {
            size_t ncap = cap * 2u;
            CallArg *nt = (CallArg *)realloc(tmp, ncap * sizeof(CallArg));
            if (!nt) { free(tmp); parser_fail(p, TRIPI_JINJA_ERR_OOM, 0, 0, 0, "OOM"); return false; }
            tmp = nt; cap = ncap;
        }
        tmp[n++] = (CallArg){ .kw_name = kw, .expr = arg_e };

        if (ts_match(ts, TOK_COMMA)) {
            if (ts_peek(ts)->kind == TOK_RPAREN) break;
            continue;
        }
        break;
    }

    if (!ts_match(ts, TOK_RPAREN)) {
        free(tmp);
        const Token *t = ts_peek(ts);
        parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, t->offset, t->line, t->col, "expected ')' closing argument list");
        return false;
    }

    CallArg *res = (CallArg *)jpool_alloc(&p->tmpl->pool, n * sizeof(CallArg));
    if (!res) {
        free(tmp);
        parser_fail(p, p->tmpl->pool.oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                    0, 0, 0, "compile memory budget exceeded");
        return false;
    }
    memcpy(res, tmp, n * sizeof(CallArg));
    free(tmp);
    *out_args = res;
    *out_n = n;
    return true;
}

static Expr *parse_primary(Parser *p, TokStream *ts) {
    const Token *t = ts_peek(ts);
    if (!parser_enter(p, t->offset, t->line, t->col)) return NULL;
    Expr *res = NULL;

    if (t->kind == TOK_STRING) {
        ts_next(ts);
        /* Support Python/Jinja adjacent string literal concatenation ("a" "b") */
        if (ts_peek(ts)->kind == TOK_STRING) {
            JBuf sb;
            jbuf_init(&sb, &p->tmpl->pool, p->limits.max_string_bytes);
            if (!jbuf_append(&sb, t->str, t->len)) {
                parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, t->offset, t->line, t->col,
                            "string literal concatenation exceeds budget");
                parser_leave(p);
                return NULL;
            }
            while (ts_peek(ts)->kind == TOK_STRING) {
                const Token *t2 = ts_next(ts);
                if (!jbuf_append(&sb, t2->str, t2->len)) {
                    parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, t2->offset, t2->line, t2->col,
                                "string literal concatenation exceeds budget");
                    parser_leave(p);
                    return NULL;
                }
            }
            char *s = jpool_strndup(&p->tmpl->pool, sb.buf ? sb.buf : "", sb.len);
            if (!s) {
                parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, t->offset, t->line, t->col, "compile memory exceeded");
                parser_leave(p);
                return NULL;
            }
            res = new_expr(p, EXPR_LITERAL_STRING, t);
            if (res) { res->u.sval.s = s; res->u.sval.len = sb.len; }
        } else {
            res = new_expr(p, EXPR_LITERAL_STRING, t);
            if (res) { res->u.sval.s = t->str; res->u.sval.len = t->len; }
        }
    } else if (t->kind == TOK_INT) {
        ts_next(ts);
        res = new_expr(p, EXPR_LITERAL_INT, t);
        if (res) res->u.ival = t->ival;
    } else if (t->kind == TOK_FLOAT) {
        ts_next(ts);
        res = new_expr(p, EXPR_LITERAL_FLOAT, t);
        if (res) res->u.fval = t->fval;
    } else if (t->kind == TOK_IDENT) {
        ts_next(ts);
        if (strcmp(t->str, "true") == 0 || strcmp(t->str, "True") == 0) {
            res = new_expr(p, EXPR_LITERAL_BOOL, t);
            if (res) res->u.bval = true;
        } else if (strcmp(t->str, "false") == 0 || strcmp(t->str, "False") == 0) {
            res = new_expr(p, EXPR_LITERAL_BOOL, t);
            if (res) res->u.bval = false;
        } else if (strcmp(t->str, "none") == 0 || strcmp(t->str, "None") == 0) {
            res = new_expr(p, EXPR_LITERAL_NONE, t);
        } else if (is_dunder_name(t->str)) {
            parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, t->offset, t->line, t->col,
                        "dunder identifier '%s' is forbidden", t->str);
        } else {
            res = new_expr(p, EXPR_VAR, t);
            if (res) res->u.var.name = t->str;
        }
    } else if (t->kind == TOK_LPAREN) {
        ts_next(ts);
        if (ts_match(ts, TOK_RPAREN)) {
            res = new_expr(p, EXPR_LIST, t);
            if (res) { res->u.list.items = NULL; res->u.list.len = 0; res->u.list.is_tuple = true; }
        } else {
            Expr *first = parse_expr(p, ts);
            if (first) {
                if (ts_match(ts, TOK_COMMA)) {
                    size_t cap = 8u, n = 1u;
                    Expr **items = (Expr **)malloc(cap * sizeof(Expr *));
                    if (!items) {
                        parser_fail(p, TRIPI_JINJA_ERR_OOM, t->offset, t->line, t->col, "OOM");
                        parser_leave(p);
                        return NULL;
                    }
                    items[0] = first;
                    while (!p->failed && ts_peek(ts)->kind != TOK_RPAREN) {
                        Expr *it = parse_expr(p, ts);
                        if (!it) { free(items); parser_leave(p); return NULL; }
                        if (n == cap) {
                            size_t ncap = cap * 2u;
                            Expr **ni = (Expr **)realloc(items, ncap * sizeof(Expr *));
                            if (!ni) { free(items); parser_fail(p, TRIPI_JINJA_ERR_OOM, 0, 0, 0, "OOM"); parser_leave(p); return NULL; }
                            items = ni; cap = ncap;
                        }
                        items[n++] = it;
                        if (!ts_match(ts, TOK_COMMA)) break;
                    }
                    if (!ts_match(ts, TOK_RPAREN)) {
                        free(items);
                        const Token *cur = ts_peek(ts);
                        parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col, "expected ')' closing tuple");
                    } else {
                        Expr **pi = (Expr **)jpool_alloc(&p->tmpl->pool, n * sizeof(Expr *));
                        if (!pi) {
                            free(items);
                            parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, t->offset, t->line, t->col, "compile memory exceeded");
                        } else {
                            memcpy(pi, items, n * sizeof(Expr *));
                            free(items);
                            res = new_expr(p, EXPR_LIST, t);
                            if (res) { res->u.list.items = pi; res->u.list.len = n; res->u.list.is_tuple = true; }
                        }
                    }
                } else if (ts_match(ts, TOK_RPAREN)) {
                    res = first;
                } else {
                    const Token *cur = ts_peek(ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col, "expected ')' after expression");
                }
            }
        }
    } else if (t->kind == TOK_LBRACK) {
        ts_next(ts);
        size_t cap = 8u, n = 0;
        Expr **items = NULL;
        if (!ts_match(ts, TOK_RBRACK)) {
            items = (Expr **)malloc(cap * sizeof(Expr *));
            if (!items) {
                parser_fail(p, TRIPI_JINJA_ERR_OOM, t->offset, t->line, t->col, "OOM");
                parser_leave(p);
                return NULL;
            }
            while (!p->failed) {
                Expr *it = parse_expr(p, ts);
                if (!it) { free(items); parser_leave(p); return NULL; }
                if (ts_is_kw(ts, "for")) {
                    free(items);
                    const Token *cur = ts_peek(ts);
                    parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, cur->offset, cur->line, cur->col,
                                "list comprehensions are not supported");
                    parser_leave(p);
                    return NULL;
                }
                if (n == cap) {
                    size_t ncap = cap * 2u;
                    Expr **ni = (Expr **)realloc(items, ncap * sizeof(Expr *));
                    if (!ni) { free(items); parser_fail(p, TRIPI_JINJA_ERR_OOM, 0, 0, 0, "OOM"); parser_leave(p); return NULL; }
                    items = ni; cap = ncap;
                }
                items[n++] = it;
                if (ts_match(ts, TOK_COMMA)) {
                    if (ts_peek(ts)->kind == TOK_RBRACK) break;
                    continue;
                }
                break;
            }
            if (!ts_match(ts, TOK_RBRACK)) {
                free(items);
                const Token *cur = ts_peek(ts);
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col, "expected ']' closing list literal");
                parser_leave(p);
                return NULL;
            }
        }
        Expr **pi = NULL;
        if (n > 0) {
            pi = (Expr **)jpool_alloc(&p->tmpl->pool, n * sizeof(Expr *));
            if (!pi) {
                free(items);
                parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, t->offset, t->line, t->col, "compile memory exceeded");
                parser_leave(p);
                return NULL;
            }
            memcpy(pi, items, n * sizeof(Expr *));
        }
        free(items);
        res = new_expr(p, EXPR_LIST, t);
        if (res) { res->u.list.items = pi; res->u.list.len = n; res->u.list.is_tuple = false; }
    } else if (t->kind == TOK_LBRACE) {
        ts_next(ts);
        size_t cap = 8u, n = 0;
        DictPair *pairs = NULL;
        if (!ts_match(ts, TOK_RBRACE)) {
            pairs = (DictPair *)malloc(cap * sizeof(DictPair));
            if (!pairs) {
                parser_fail(p, TRIPI_JINJA_ERR_OOM, t->offset, t->line, t->col, "OOM");
                parser_leave(p);
                return NULL;
            }
            while (!p->failed) {
                Expr *k = parse_expr(p, ts);
                if (!k) { free(pairs); parser_leave(p); return NULL; }
                if (!ts_match(ts, TOK_COLON)) {
                    free(pairs);
                    const Token *cur = ts_peek(ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col, "expected ':' in dict literal");
                    parser_leave(p);
                    return NULL;
                }
                Expr *v = parse_expr(p, ts);
                if (!v) { free(pairs); parser_leave(p); return NULL; }
                if (n == cap) {
                    size_t ncap = cap * 2u;
                    DictPair *np = (DictPair *)realloc(pairs, ncap * sizeof(DictPair));
                    if (!np) { free(pairs); parser_fail(p, TRIPI_JINJA_ERR_OOM, 0, 0, 0, "OOM"); parser_leave(p); return NULL; }
                    pairs = np; cap = ncap;
                }
                pairs[n++] = (DictPair){ .key = k, .val = v };
                if (ts_match(ts, TOK_COMMA)) {
                    if (ts_peek(ts)->kind == TOK_RBRACE) break;
                    continue;
                }
                break;
            }
            if (!ts_match(ts, TOK_RBRACE)) {
                free(pairs);
                const Token *cur = ts_peek(ts);
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col, "expected '}' closing dict literal");
                parser_leave(p);
                return NULL;
            }
        }
        DictPair *pp = NULL;
        if (n > 0) {
            pp = (DictPair *)jpool_alloc(&p->tmpl->pool, n * sizeof(DictPair));
            if (!pp) {
                free(pairs);
                parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, t->offset, t->line, t->col, "compile memory exceeded");
                parser_leave(p);
                return NULL;
            }
            memcpy(pp, pairs, n * sizeof(DictPair));
        }
        free(pairs);
        res = new_expr(p, EXPR_DICT, t);
        if (res) { res->u.dict.pairs = pp; res->u.dict.len = n; }
    } else {
        parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, t->offset, t->line, t->col,
                    "unexpected token in expression");
    }

    parser_leave(p);
    return res;
}

static Expr *parse_postfix(Parser *p, TokStream *ts) {
    Expr *e = parse_primary(p, ts);
    if (!e) return NULL;

    while (!p->failed) {
        const Token *t = ts_peek(ts);
        if (t->kind == TOK_DOT) {
            ts_next(ts);
            const Token *id = ts_peek(ts);
            if (id->kind != TOK_IDENT) {
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, id->offset, id->line, id->col,
                            "expected attribute identifier after '.'");
                return NULL;
            }
            ts_next(ts);
            if (is_dunder_name(id->str)) {
                parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, id->offset, id->line, id->col,
                            "dunder attribute access '.%s' is forbidden", id->str);
                return NULL;
            }
            Expr *ae = new_expr(p, EXPR_ATTR, id);
            if (!ae) return NULL;
            ae->u.attr.obj  = e;
            ae->u.attr.attr = id->str;
            e = ae;
        } else if (t->kind == TOK_LBRACK) {
            ts_next(ts);
            /* Subscript `x[idx]` OR slice `x[a:b]` / `x[a:b:c]` */
            Expr *first = NULL;
            if (ts_peek(ts)->kind != TOK_COLON) {
                first = parse_expr(p, ts);
                if (!first) return NULL;
            }
            if (ts_match(ts, TOK_COLON)) {
                Expr *stop = NULL;
                Expr *step = NULL;
                if (ts_peek(ts)->kind != TOK_COLON && ts_peek(ts)->kind != TOK_RBRACK) {
                    stop = parse_expr(p, ts);
                    if (!stop) return NULL;
                }
                if (ts_match(ts, TOK_COLON)) {
                    if (ts_peek(ts)->kind != TOK_RBRACK) {
                        step = parse_expr(p, ts);
                        if (!step) return NULL;
                    }
                }
                if (!ts_match(ts, TOK_RBRACK)) {
                    const Token *cur = ts_peek(ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col,
                                "expected ']' closing slice");
                    return NULL;
                }
                Expr *se = new_expr(p, EXPR_SLICE, t);
                if (!se) return NULL;
                se->u.slice.obj   = e;
                se->u.slice.start = first;
                se->u.slice.stop  = stop;
                se->u.slice.step  = step;
                e = se;
            } else {
                if (!first) {
                    const Token *cur = ts_peek(ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col,
                                "empty subscript '[]'");
                    return NULL;
                }
                if (!ts_match(ts, TOK_RBRACK)) {
                    const Token *cur = ts_peek(ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col,
                                "expected ']' closing subscript");
                    return NULL;
                }
                Expr *sub = new_expr(p, EXPR_SUBSCRIPT, t);
                if (!sub) return NULL;
                sub->u.sub.obj   = e;
                sub->u.sub.index = first;
                e = sub;
            }
        } else if (t->kind == TOK_LPAREN) {
            ts_next(ts);
            /* Compile-time method/callee allowlist validation */
            if (e->kind == EXPR_ATTR) {
                if (!is_supported_method(e->u.attr.attr)) {
                    parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, e->offset, e->line, e->col,
                                "unsupported method '.%s()'", e->u.attr.attr);
                    return NULL;
                }
            } else if (e->kind == EXPR_VAR) {
                if (strcmp(e->u.var.name, "strftime_now") == 0) {
                    p->tmpl->uses_strftime = true;
                }
                /* Macro names are checked in a post-parse validation pass so forward calls work cleanly */
            } else {
                parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, t->offset, t->line, t->col,
                            "indirect/dynamic function calls are not supported");
                return NULL;
            }
            CallArg *args = NULL;
            size_t n_args = 0;
            if (!parse_call_args(p, ts, &args, &n_args)) return NULL;
            Expr *ce = new_expr(p, EXPR_CALL, t);
            if (!ce) return NULL;
            ce->u.call.callee = e;
            ce->u.call.args   = args;
            ce->u.call.n_args = n_args;
            e = ce;
        } else if (t->kind == TOK_PIPE) {
            ts_next(ts);
            const Token *fn = ts_peek(ts);
            if (fn->kind != TOK_IDENT) {
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, fn->offset, fn->line, fn->col,
                            "expected filter name after '|'");
                return NULL;
            }
            ts_next(ts);
            if (!is_supported_filter(fn->str)) {
                parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, fn->offset, fn->line, fn->col,
                            "unsupported filter '| %s'", fn->str);
                return NULL;
            }
            CallArg *args = NULL;
            size_t n_args = 0;
            if (ts_match(ts, TOK_LPAREN)) {
                if (!parse_call_args(p, ts, &args, &n_args)) return NULL;
            }
            Expr *fe = new_expr(p, EXPR_FILTER, fn);
            if (!fe) return NULL;
            fe->u.filter.expr        = e;
            fe->u.filter.filter_name = fn->str;
            fe->u.filter.args        = args;
            fe->u.filter.n_args      = n_args;
            e = fe;
        } else {
            break;
        }
    }
    return e;
}

static Expr *parse_unary(Parser *p, TokStream *ts) {
    const Token *t = ts_peek(ts);
    if (t->kind == TOK_MINUS || t->kind == TOK_PLUS) {
        if (!parser_enter(p, t->offset, t->line, t->col)) return NULL;
        ts_next(ts);
        Expr *op = parse_unary(p, ts);
        parser_leave(p);
        if (!op) return NULL;
        Expr *e = new_expr(p, EXPR_UNARY, t);
        if (!e) return NULL;
        e->u.unary.op      = (t->kind == TOK_MINUS) ? UOP_NEG : UOP_POS;
        e->u.unary.operand = op;
        return e;
    }
    return parse_postfix(p, ts);
}

static Expr *parse_mul(Parser *p, TokStream *ts) {
    Expr *lhs = parse_unary(p, ts);
    if (!lhs) return NULL;
    while (!p->failed) {
        const Token *t = ts_peek(ts);
        BinOp op;
        if (t->kind == TOK_STAR)          op = BOP_MUL;
        else if (t->kind == TOK_SLASH)    op = BOP_DIV;
        else if (t->kind == TOK_FLOORDIV) op = BOP_FLOORDIV;
        else if (t->kind == TOK_MOD)      op = BOP_MOD;
        else break;
        ts_next(ts);
        Expr *rhs = parse_unary(p, ts);
        if (!rhs) return NULL;
        Expr *be = new_expr(p, EXPR_BINARY, t);
        if (!be) return NULL;
        be->u.bin.op = op; be->u.bin.lhs = lhs; be->u.bin.rhs = rhs;
        lhs = be;
    }
    return lhs;
}

static Expr *parse_add(Parser *p, TokStream *ts) {
    Expr *lhs = parse_mul(p, ts);
    if (!lhs) return NULL;
    while (!p->failed) {
        const Token *t = ts_peek(ts);
        BinOp op;
        if (t->kind == TOK_PLUS)       op = BOP_ADD;
        else if (t->kind == TOK_MINUS) op = BOP_SUB;
        else break;
        ts_next(ts);
        Expr *rhs = parse_mul(p, ts);
        if (!rhs) return NULL;
        Expr *be = new_expr(p, EXPR_BINARY, t);
        if (!be) return NULL;
        be->u.bin.op = op; be->u.bin.lhs = lhs; be->u.bin.rhs = rhs;
        lhs = be;
    }
    return lhs;
}

static Expr *parse_concat(Parser *p, TokStream *ts) {
    Expr *lhs = parse_add(p, ts);
    if (!lhs) return NULL;
    while (!p->failed && ts_peek(ts)->kind == TOK_TILDE) {
        const Token *t = ts_next(ts);
        Expr *rhs = parse_add(p, ts);
        if (!rhs) return NULL;
        Expr *be = new_expr(p, EXPR_BINARY, t);
        if (!be) return NULL;
        be->u.bin.op = BOP_CONCAT; be->u.bin.lhs = lhs; be->u.bin.rhs = rhs;
        lhs = be;
    }
    return lhs;
}

static Expr *parse_compare(Parser *p, TokStream *ts) {
    Expr *lhs = parse_concat(p, ts);
    if (!lhs) return NULL;

    /* Check for Jinja `is [not] <test>[(args)]` */
    if (ts_is_kw(ts, "is")) {
        const Token *ist = ts_next(ts);
        bool negated = ts_match_kw(ts, "not");
        const Token *tn = ts_peek(ts);
        if (tn->kind != TOK_IDENT) {
            parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, tn->offset, tn->line, tn->col,
                        "expected test name after 'is'");
            return NULL;
        }
        ts_next(ts);
        if (!is_supported_test(tn->str)) {
            parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, tn->offset, tn->line, tn->col,
                        "unsupported test 'is %s'", tn->str);
            return NULL;
        }
        CallArg *args = NULL;
        size_t n_args = 0;
        if (ts_match(ts, TOK_LPAREN)) {
            if (!parse_call_args(p, ts, &args, &n_args)) return NULL;
        }
        Expr *te = new_expr(p, EXPR_TEST, ist);
        if (!te) return NULL;
        te->u.test.expr      = lhs;
        te->u.test.test_name = tn->str;
        te->u.test.negated   = negated;
        te->u.test.args      = args;
        te->u.test.n_args    = n_args;
        return te;
    }

    size_t cap = 4u, n = 0;
    CmpTerm *terms = NULL;

    while (!p->failed) {
        const Token *t = ts_peek(ts);
        CmpOp op;
        bool matched = true;
        if (t->kind == TOK_EQ)      { op = CMP_EQ; ts_next(ts); }
        else if (t->kind == TOK_NE) { op = CMP_NE; ts_next(ts); }
        else if (t->kind == TOK_LT) { op = CMP_LT; ts_next(ts); }
        else if (t->kind == TOK_LE) { op = CMP_LE; ts_next(ts); }
        else if (t->kind == TOK_GT) { op = CMP_GT; ts_next(ts); }
        else if (t->kind == TOK_GE) { op = CMP_GE; ts_next(ts); }
        else if (ts_is_kw(ts, "in")) { op = CMP_IN; ts_next(ts); }
        else if (ts_is_kw(ts, "not") && ts_peek_n(ts, 1)->kind == TOK_IDENT &&
                 strcmp(ts_peek_n(ts, 1)->str, "in") == 0) {
            op = CMP_NOT_IN;
            ts_next(ts);
            ts_next(ts);
        } else {
            matched = false;
        }
        if (!matched) break;

        Expr *rhs = parse_concat(p, ts);
        if (!rhs) { free(terms); return NULL; }
        if (!terms) {
            terms = (CmpTerm *)malloc(cap * sizeof(CmpTerm));
            if (!terms) { parser_fail(p, TRIPI_JINJA_ERR_OOM, t->offset, t->line, t->col, "OOM"); return NULL; }
        } else if (n == cap) {
            size_t ncap = cap * 2u;
            CmpTerm *nt = (CmpTerm *)realloc(terms, ncap * sizeof(CmpTerm));
            if (!nt) { free(terms); parser_fail(p, TRIPI_JINJA_ERR_OOM, t->offset, t->line, t->col, "OOM"); return NULL; }
            terms = nt; cap = ncap;
        }
        terms[n++] = (CmpTerm){ .op = op, .rhs = rhs };
    }

    if (n == 0) return lhs;
    CmpTerm *pt = (CmpTerm *)jpool_alloc(&p->tmpl->pool, n * sizeof(CmpTerm));
    if (!pt) {
        free(terms);
        parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, lhs->offset, lhs->line, lhs->col, "compile memory exceeded");
        return NULL;
    }
    memcpy(pt, terms, n * sizeof(CmpTerm));
    free(terms);
    Expr *ce = new_expr(p, EXPR_COMPARE, NULL);
    if (!ce) return NULL;
    ce->offset = lhs->offset; ce->line = lhs->line; ce->col = lhs->col;
    ce->u.cmp.first   = lhs;
    ce->u.cmp.terms   = pt;
    ce->u.cmp.n_terms = n;
    return ce;
}

static Expr *parse_not(Parser *p, TokStream *ts) {
    if (ts_is_kw(ts, "not")) {
        const Token *t = ts_next(ts);
        if (!parser_enter(p, t->offset, t->line, t->col)) return NULL;
        Expr *op = parse_not(p, ts);
        parser_leave(p);
        if (!op) return NULL;
        Expr *e = new_expr(p, EXPR_UNARY, t);
        if (!e) return NULL;
        e->u.unary.op      = UOP_NOT;
        e->u.unary.operand = op;
        return e;
    }
    return parse_compare(p, ts);
}

static Expr *parse_and(Parser *p, TokStream *ts) {
    Expr *lhs = parse_not(p, ts);
    if (!lhs) return NULL;
    while (!p->failed && ts_is_kw(ts, "and")) {
        const Token *t = ts_next(ts);
        Expr *rhs = parse_not(p, ts);
        if (!rhs) return NULL;
        Expr *be = new_expr(p, EXPR_BINARY, t);
        if (!be) return NULL;
        be->u.bin.op = BOP_AND; be->u.bin.lhs = lhs; be->u.bin.rhs = rhs;
        lhs = be;
    }
    return lhs;
}

static Expr *parse_or(Parser *p, TokStream *ts) {
    Expr *lhs = parse_and(p, ts);
    if (!lhs) return NULL;
    while (!p->failed && ts_is_kw(ts, "or")) {
        const Token *t = ts_next(ts);
        Expr *rhs = parse_and(p, ts);
        if (!rhs) return NULL;
        Expr *be = new_expr(p, EXPR_BINARY, t);
        if (!be) return NULL;
        be->u.bin.op = BOP_OR; be->u.bin.lhs = lhs; be->u.bin.rhs = rhs;
        lhs = be;
    }
    return lhs;
}

static Expr *parse_expr(Parser *p, TokStream *ts) {
    Expr *e = parse_or(p, ts);
    if (!e) return NULL;
    if (ts_is_kw(ts, "if")) {
        const Token *t = ts_next(ts);
        if (!parser_enter(p, t->offset, t->line, t->col)) return NULL;
        Expr *cond = parse_or(p, ts);
        Expr *else_e = NULL;
        if (cond && ts_match_kw(ts, "else")) {
            else_e = parse_expr(p, ts);
        }
        parser_leave(p);
        if (!cond || p->failed) return NULL;
        Expr *te = new_expr(p, EXPR_TERNARY, t);
        if (!te) return NULL;
        te->u.ternary.cond      = cond;
        te->u.ternary.then_expr = e;
        te->u.ternary.else_expr = else_e;
        return te;
    }
    return e;
}

/* Statement block parser stopping on any tag in `stop_tags` (NULL-terminated). */
static StmtList parse_block(Parser *p, const char *const *stop_tags, const char **out_stopped_tag, TokStream *out_stop_ts) {
    StmtList empty = { NULL, 0 };
    if (out_stopped_tag) *out_stopped_tag = NULL;
    if (out_stop_ts) memset(out_stop_ts, 0, sizeof(*out_stop_ts));

    size_t cap = 16u, n = 0;
    Stmt **items = (Stmt **)malloc(cap * sizeof(Stmt *));
    if (!items) {
        parser_fail(p, TRIPI_JINJA_ERR_OOM, 0, 0, 0, "OOM");
        return empty;
    }

    while (p->chunk_pos < p->n_chunks && !p->failed) {
        const Chunk *ch = &p->chunks[p->chunk_pos];
        if (ch->kind == CHUNK_COMMENT) {
            p->chunk_pos++;
            continue;
        }
        if (ch->kind == CHUNK_TEXT) {
            p->chunk_pos++;
            if (ch->len == 0) continue;
            Stmt *st = new_stmt(p, STMT_TEXT, ch);
            if (!st) break;
            st->u.text.s   = ch->data;
            st->u.text.len = ch->len;
            if (n == cap) {
                size_t ncap = cap * 2u;
                Stmt **ni = (Stmt **)realloc(items, ncap * sizeof(Stmt *));
                if (!ni) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                items = ni; cap = ncap;
            }
            items[n++] = st;
            continue;
        }
        if (ch->kind == CHUNK_EXPR) {
            p->chunk_pos++;
            TokStream ts;
            TriPiJinjaStatus lrc = lex_expr_tokens(&p->tmpl->pool, p->limits.max_string_bytes,
                                                   ch->data, ch->len,
                                                   ch->offset, ch->line, ch->col, &ts, p->err);
            if (lrc != TRIPI_JINJA_OK) { p->failed = true; p->fail_code = lrc; break; }
            if (ts_peek(&ts)->kind == TOK_EOF) {
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ch->offset, ch->line, ch->col, "empty '{{ }}' expression");
                break;
            }
            Expr *e = parse_expr(p, &ts);
            if (!e) break;
            if (ts_peek(&ts)->kind != TOK_EOF) {
                const Token *rem = ts_peek(&ts);
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                            "unexpected trailing token inside '{{ ... }}'");
                break;
            }
            Stmt *st = new_stmt(p, STMT_OUTPUT, ch);
            if (!st) break;
            st->u.output.expr = e;
            if (n == cap) {
                size_t ncap = cap * 2u;
                Stmt **ni = (Stmt **)realloc(items, ncap * sizeof(Stmt *));
                if (!ni) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                items = ni; cap = ncap;
            }
            items[n++] = st;
            continue;
        }

        /* CHUNK_STMT */
        TokStream ts;
        TriPiJinjaStatus lrc = lex_expr_tokens(&p->tmpl->pool, p->limits.max_string_bytes,
                                               ch->data, ch->len,
                                               ch->offset, ch->line, ch->col, &ts, p->err);
        if (lrc != TRIPI_JINJA_OK) { p->failed = true; p->fail_code = lrc; break; }
        const Token *kw = ts_peek(&ts);
        if (kw->kind != TOK_IDENT) {
            parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ch->offset, ch->line, ch->col,
                        "expected statement keyword inside '{%% ... %%}'");
            break;
        }

        /* Check if this tag closes the enclosing block */
        if (stop_tags) {
            for (size_t si = 0; stop_tags[si] != NULL; si++) {
                if (strcmp(kw->str, stop_tags[si]) == 0) {
                    p->chunk_pos++;
                    ts_next(&ts); /* consume stop keyword */
                    if (out_stopped_tag) *out_stopped_tag = stop_tags[si];
                    if (out_stop_ts) *out_stop_ts = ts;
                    goto done;
                }
            }
        }

        p->chunk_pos++;
        ts_next(&ts); /* consume keyword */

        if (strcmp(kw->str, "if") == 0) {
            if (!parser_enter(p, ch->offset, ch->line, ch->col)) break;
            Expr *cond = parse_expr(p, &ts);
            if (!cond || ts_peek(&ts)->kind != TOK_EOF) {
                if (!p->failed) {
                    const Token *rem = ts_peek(&ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                                "unexpected token in 'if' condition");
                }
                parser_leave(p);
                break;
            }

            size_t bcap = 4u, bn = 0;
            IfBranch *branches = (IfBranch *)malloc(bcap * sizeof(IfBranch));
            if (!branches) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); parser_leave(p); break; }

            static const char *const IF_STOPS[] = { "elif", "else", "endif", NULL };
            static const char *const ELSE_STOPS[] = { "endif", NULL };
            const char *stopped = NULL;
            TokStream stop_ts;

            StmtList body = parse_block(p, IF_STOPS, &stopped, &stop_ts);
            if (p->failed) { free(branches); parser_leave(p); break; }
            branches[bn++] = (IfBranch){ .cond = cond, .body = body };

            StmtList else_body = { NULL, 0 };
            while (stopped && strcmp(stopped, "elif") == 0) {
                Expr *ec = parse_expr(p, &stop_ts);
                if (!ec || ts_peek(&stop_ts)->kind != TOK_EOF) {
                    if (!p->failed) {
                        const Token *rem = ts_peek(&stop_ts);
                        parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                                    "unexpected token in 'elif' condition");
                    }
                    break;
                }
                StmtList eb = parse_block(p, IF_STOPS, &stopped, &stop_ts);
                if (p->failed) break;
                if (bn == bcap) {
                    size_t nb = bcap * 2u;
                    IfBranch *nb_arr = (IfBranch *)realloc(branches, nb * sizeof(IfBranch));
                    if (!nb_arr) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                    branches = nb_arr; bcap = nb;
                }
                branches[bn++] = (IfBranch){ .cond = ec, .body = eb };
            }

            if (!p->failed && stopped && strcmp(stopped, "else") == 0) {
                if (ts_peek(&stop_ts)->kind != TOK_EOF) {
                    const Token *rem = ts_peek(&stop_ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                                "unexpected token after 'else'");
                } else {
                    else_body = parse_block(p, ELSE_STOPS, &stopped, &stop_ts);
                }
            }

            if (!p->failed) {
                if (!stopped || strcmp(stopped, "endif") != 0) {
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ch->offset, ch->line, ch->col,
                                "missing 'endif' for 'if' statement");
                } else if (ts_peek(&stop_ts)->kind != TOK_EOF) {
                    const Token *rem = ts_peek(&stop_ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                                "unexpected token after 'endif'");
                }
            }

            parser_leave(p);
            if (p->failed) { free(branches); break; }

            IfBranch *pb = (IfBranch *)jpool_alloc(&p->tmpl->pool, bn * sizeof(IfBranch));
            if (!pb) { free(branches); parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, ch->offset, ch->line, ch->col, "compile memory exceeded"); break; }
            memcpy(pb, branches, bn * sizeof(IfBranch));
            free(branches);

            Stmt *st = new_stmt(p, STMT_IF, ch);
            if (!st) break;
            st->u.if_s.branches   = pb;
            st->u.if_s.n_branches = bn;
            st->u.if_s.else_body  = else_body;

            if (n == cap) {
                size_t ncap = cap * 2u;
                Stmt **ni = (Stmt **)realloc(items, ncap * sizeof(Stmt *));
                if (!ni) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                items = ni; cap = ncap;
            }
            items[n++] = st;
        } else if (strcmp(kw->str, "for") == 0) {
            if (!parser_enter(p, ch->offset, ch->line, ch->col)) break;
            const Token *v1 = ts_peek(&ts);
            if (v1->kind != TOK_IDENT) {
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, v1->offset, v1->line, v1->col,
                            "expected valid loop variable name after 'for'");
                parser_leave(p);
                break;
            }
            if (is_dunder_name(v1->str)) {
                parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, v1->offset, v1->line, v1->col,
                            "dunder loop variable '%s' is forbidden", v1->str);
                parser_leave(p);
                break;
            }
            ts_next(&ts);
            const char *var2 = NULL;
            if (ts_match(&ts, TOK_COMMA)) {
                const Token *v2 = ts_peek(&ts);
                if (v2->kind != TOK_IDENT) {
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, v2->offset, v2->line, v2->col,
                                "expected second loop variable name after ','");
                    parser_leave(p);
                    break;
                }
                if (is_dunder_name(v2->str)) {
                    parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, v2->offset, v2->line, v2->col,
                                "dunder loop variable '%s' is forbidden", v2->str);
                    parser_leave(p);
                    break;
                }
                var2 = v2->str;
                ts_next(&ts);
            }
            if (!ts_match_kw(&ts, "in")) {
                const Token *cur = ts_peek(&ts);
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col,
                            "expected 'in' in 'for' statement");
                parser_leave(p);
                break;
            }
            Expr *iter = parse_or(p, &ts);
            if (!iter) { parser_leave(p); break; }
            Expr *filter_cond = NULL;
            if (ts_match_kw(&ts, "if")) {
                filter_cond = parse_expr(p, &ts);
                if (!filter_cond) { parser_leave(p); break; }
            }
            if (ts_is_kw(&ts, "recursive")) {
                const Token *cur = ts_peek(&ts);
                parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, cur->offset, cur->line, cur->col,
                            "recursive 'for' loops are not supported");
                parser_leave(p);
                break;
            }
            if (ts_peek(&ts)->kind != TOK_EOF) {
                const Token *rem = ts_peek(&ts);
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                            "unexpected token in 'for' header");
                parser_leave(p);
                break;
            }

            static const char *const FOR_STOPS[] = { "else", "endfor", NULL };
            static const char *const FOR_ELSE_STOPS[] = { "endfor", NULL };
            const char *stopped = NULL;
            TokStream stop_ts;

            p->loop_depth++;
            StmtList body = parse_block(p, FOR_STOPS, &stopped, &stop_ts);
            p->loop_depth--;

            StmtList else_body = { NULL, 0 };
            if (!p->failed && stopped && strcmp(stopped, "else") == 0) {
                if (ts_peek(&stop_ts)->kind != TOK_EOF) {
                    const Token *rem = ts_peek(&stop_ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                                "unexpected token after 'else'");
                } else {
                    else_body = parse_block(p, FOR_ELSE_STOPS, &stopped, &stop_ts);
                }
            }
            if (!p->failed) {
                if (!stopped || strcmp(stopped, "endfor") != 0) {
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ch->offset, ch->line, ch->col,
                                "missing 'endfor' for 'for' loop");
                } else if (ts_peek(&stop_ts)->kind != TOK_EOF) {
                    const Token *rem = ts_peek(&stop_ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                                "unexpected token after 'endfor'");
                }
            }
            parser_leave(p);
            if (p->failed) break;

            Stmt *st = new_stmt(p, STMT_FOR, ch);
            if (!st) break;
            st->u.for_s.var1        = v1->str;
            st->u.for_s.var2        = var2;
            st->u.for_s.iter        = iter;
            st->u.for_s.filter_cond = filter_cond;
            st->u.for_s.body        = body;
            st->u.for_s.else_body   = else_body;

            if (n == cap) {
                size_t ncap = cap * 2u;
                Stmt **ni = (Stmt **)realloc(items, ncap * sizeof(Stmt *));
                if (!ni) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                items = ni; cap = ncap;
            }
            items[n++] = st;
        } else if (strcmp(kw->str, "set") == 0) {
            const Token *target = ts_peek(&ts);
            if (target->kind != TOK_IDENT) {
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, target->offset, target->line, target->col,
                            "expected variable name after 'set'");
                break;
            }
            if (is_dunder_name(target->str)) {
                parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, target->offset, target->line, target->col,
                            "dunder variable assignment '%s' is forbidden", target->str);
                break;
            }
            ts_next(&ts);
            Stmt *st = NULL;
            if (ts_match(&ts, TOK_DOT)) {
                const Token *attr = ts_peek(&ts);
                if (attr->kind != TOK_IDENT) {
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, attr->offset, attr->line, attr->col,
                                "expected attribute name after '.' in 'set'");
                    break;
                }
                ts_next(&ts);
                if (is_dunder_name(attr->str)) {
                    parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, attr->offset, attr->line, attr->col,
                                "dunder attribute assignment '.%s' is forbidden", attr->str);
                    break;
                }
                if (!ts_match(&ts, TOK_ASSIGN)) {
                    const Token *cur = ts_peek(&ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col,
                                "expected '=' in namespace attribute 'set'");
                    break;
                }
                Expr *rhs = parse_expr(p, &ts);
                if (!rhs || ts_peek(&ts)->kind != TOK_EOF) {
                    if (!p->failed) {
                        const Token *rem = ts_peek(&ts);
                        parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                                    "unexpected trailing token in 'set'");
                    }
                    break;
                }
                st = new_stmt(p, STMT_SET_ATTR, ch);
                if (!st) break;
                st->u.set_attr.obj_name  = target->str;
                st->u.set_attr.attr_name = attr->str;
                st->u.set_attr.expr      = rhs;
            } else if (ts_match(&ts, TOK_ASSIGN)) {
                Expr *rhs = parse_expr(p, &ts);
                if (!rhs || ts_peek(&ts)->kind != TOK_EOF) {
                    if (!p->failed) {
                        const Token *rem = ts_peek(&ts);
                        parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                                    "unexpected trailing token in 'set'");
                    }
                    break;
                }
                st = new_stmt(p, STMT_SET_VAR, ch);
                if (!st) break;
                st->u.set_var.name = target->str;
                st->u.set_var.expr = rhs;
            } else if (ts_peek(&ts)->kind == TOK_EOF) {
                /* Block set: {% set name %}...{% endset %} */
                if (!parser_enter(p, ch->offset, ch->line, ch->col)) break;
                static const char *const ENDSET_STOPS[] = { "endset", NULL };
                const char *stopped = NULL;
                TokStream stop_ts;
                StmtList body = parse_block(p, ENDSET_STOPS, &stopped, &stop_ts);
                parser_leave(p);
                if (p->failed) break;
                if (!stopped || strcmp(stopped, "endset") != 0 || ts_peek(&stop_ts)->kind != TOK_EOF) {
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ch->offset, ch->line, ch->col,
                                "missing or malformed 'endset' for block 'set'");
                    break;
                }
                st = new_stmt(p, STMT_SET_BLOCK, ch);
                if (!st) break;
                st->u.set_block.name = target->str;
                st->u.set_block.body = body;
            } else {
                const Token *cur = ts_peek(&ts);
                parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, cur->offset, cur->line, cur->col,
                            "unsupported syntax in 'set' statement");
                break;
            }

            if (n == cap) {
                size_t ncap = cap * 2u;
                Stmt **ni = (Stmt **)realloc(items, ncap * sizeof(Stmt *));
                if (!ni) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                items = ni; cap = ncap;
            }
            items[n++] = st;
        } else if (strcmp(kw->str, "macro") == 0) {
            if (p->n_macros >= p->limits.max_macros) {
                parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, ch->offset, ch->line, ch->col,
                            "maximum macro count (%u) exceeded", p->limits.max_macros);
                break;
            }
            if (!parser_enter(p, ch->offset, ch->line, ch->col)) break;
            const Token *mname = ts_peek(&ts);
            if (mname->kind != TOK_IDENT || is_supported_global(mname->str)) {
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, mname->offset, mname->line, mname->col,
                            "invalid macro name");
                parser_leave(p);
                break;
            }
            if (is_dunder_name(mname->str)) {
                parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, mname->offset, mname->line, mname->col,
                            "dunder macro name '%s' is forbidden", mname->str);
                parser_leave(p);
                break;
            }
            ts_next(&ts);
            if (!ts_match(&ts, TOK_LPAREN)) {
                const Token *cur = ts_peek(&ts);
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col,
                            "expected '(' after macro name");
                parser_leave(p);
                break;
            }
            size_t pcap = 8u, pn = 0;
            MacroParam *params = NULL;
            if (!ts_match(&ts, TOK_RPAREN)) {
                params = (MacroParam *)malloc(pcap * sizeof(MacroParam));
                if (!params) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); parser_leave(p); break; }
                while (!p->failed) {
                    const Token *pn_tok = ts_peek(&ts);
                    if (pn_tok->kind != TOK_IDENT || is_dunder_name(pn_tok->str)) {
                        parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, pn_tok->offset, pn_tok->line, pn_tok->col,
                                    "expected macro parameter name");
                        break;
                    }
                    ts_next(&ts);
                    Expr *def_e = NULL;
                    if (ts_match(&ts, TOK_ASSIGN)) {
                        def_e = parse_expr(p, &ts);
                        if (!def_e) break;
                    }
                    if (pn == pcap) {
                        size_t np = pcap * 2u;
                        MacroParam *nparr = (MacroParam *)realloc(params, np * sizeof(MacroParam));
                        if (!nparr) { parser_fail(p, TRIPI_JINJA_ERR_OOM, 0, 0, 0, "OOM"); break; }
                        params = nparr; pcap = np;
                    }
                    params[pn++] = (MacroParam){ .name = pn_tok->str, .default_expr = def_e };
                    if (ts_match(&ts, TOK_COMMA)) {
                        if (ts_peek(&ts)->kind == TOK_RPAREN) break;
                        continue;
                    }
                    break;
                }
                if (!p->failed && !ts_match(&ts, TOK_RPAREN)) {
                    const Token *cur = ts_peek(&ts);
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, cur->offset, cur->line, cur->col,
                                "expected ')' closing macro parameter list");
                }
            }
            if (!p->failed && ts_peek(&ts)->kind != TOK_EOF) {
                const Token *rem = ts_peek(&ts);
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                            "unexpected token in macro header");
            }
            static const char *const ENDMACRO_STOPS[] = { "endmacro", NULL };
            const char *stopped = NULL;
            TokStream stop_ts;
            StmtList body = { NULL, 0 };
            if (!p->failed) {
                body = parse_block(p, ENDMACRO_STOPS, &stopped, &stop_ts);
            }
            if (!p->failed) {
                if (!stopped || strcmp(stopped, "endmacro") != 0 || ts_peek(&stop_ts)->kind != TOK_EOF) {
                    parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ch->offset, ch->line, ch->col,
                                "missing or malformed 'endmacro'");
                }
            }
            parser_leave(p);
            if (p->failed) { free(params); break; }

            MacroParam *pp = NULL;
            if (pn > 0) {
                pp = (MacroParam *)jpool_alloc(&p->tmpl->pool, pn * sizeof(MacroParam));
                if (!pp) { free(params); parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, ch->offset, ch->line, ch->col, "compile memory exceeded"); break; }
                memcpy(pp, params, pn * sizeof(MacroParam));
            }
            free(params);

            uint32_t mid = (uint32_t)p->n_macros;
            Stmt *st = new_stmt(p, STMT_MACRO, ch);
            if (!st) break;
            st->u.macro_s.name     = mname->str;
            st->u.macro_s.macro_id = mid;
            st->u.macro_s.params   = pp;
            st->u.macro_s.n_params = pn;
            st->u.macro_s.body     = body;

            if (p->n_macros == p->cap_macros) {
                size_t nc = p->cap_macros ? p->cap_macros * 2u : 8u;
                CompiledMacro *nm = (CompiledMacro *)realloc(p->macros, nc * sizeof(CompiledMacro));
                if (!nm) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                p->macros = nm; p->cap_macros = nc;
            }
            p->macros[p->n_macros++] = (CompiledMacro){ .name = mname->str, .stmt = st, .macro_id = mid };

            if (n == cap) {
                size_t ncap = cap * 2u;
                Stmt **ni = (Stmt **)realloc(items, ncap * sizeof(Stmt *));
                if (!ni) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                items = ni; cap = ncap;
            }
            items[n++] = st;
        } else if (strcmp(kw->str, "break") == 0 || strcmp(kw->str, "continue") == 0) {
            if (p->loop_depth == 0) {
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ch->offset, ch->line, ch->col,
                            "'%s' outside of 'for' loop", kw->str);
                break;
            }
            if (ts_peek(&ts)->kind != TOK_EOF) {
                const Token *rem = ts_peek(&ts);
                parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, rem->offset, rem->line, rem->col,
                            "unexpected token after '%s'", kw->str);
                break;
            }
            Stmt *st = new_stmt(p, strcmp(kw->str, "break") == 0 ? STMT_BREAK : STMT_CONTINUE, ch);
            if (!st) break;
            if (n == cap) {
                size_t ncap = cap * 2u;
                Stmt **ni = (Stmt **)realloc(items, ncap * sizeof(Stmt *));
                if (!ni) { parser_fail(p, TRIPI_JINJA_ERR_OOM, ch->offset, ch->line, ch->col, "OOM"); break; }
                items = ni; cap = ncap;
            }
            items[n++] = st;
        } else if (strcmp(kw->str, "endif") == 0 || strcmp(kw->str, "elif") == 0 ||
                   strcmp(kw->str, "else") == 0 || strcmp(kw->str, "endfor") == 0 ||
                   strcmp(kw->str, "endset") == 0 || strcmp(kw->str, "endmacro") == 0) {
            parser_fail(p, TRIPI_JINJA_ERR_SYNTAX, ch->offset, ch->line, ch->col,
                        "unexpected '%s' without matching opening tag", kw->str);
            break;
        } else {
            parser_fail(p, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, ch->offset, ch->line, ch->col,
                        "unsupported statement tag '{%% %s %%}'", kw->str);
            break;
        }
    }

done:
    if (p->failed) {
        free(items);
        return empty;
    }
    StmtList res = { NULL, n };
    if (n > 0) {
        Stmt **pi = (Stmt **)jpool_alloc(&p->tmpl->pool, n * sizeof(Stmt *));
        if (!pi) {
            free(items);
            parser_fail(p, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "compile memory budget exceeded");
            return empty;
        }
        memcpy(pi, items, n * sizeof(Stmt *));
        res.items = pi;
    }
    free(items);
    return res;
}

/* Post-parse AST validation: verify every global call targets either a supported global or a defined macro. */
static bool validate_expr_calls(const TriPiJinjaTemplate *tmpl, const Expr *e, uint32_t depth, TriPiJinjaError *err);
static bool validate_stmt_list_calls(const TriPiJinjaTemplate *tmpl, StmtList list, uint32_t depth, TriPiJinjaError *err);

static bool is_defined_macro_name(const TriPiJinjaTemplate *tmpl, const char *name) {
    for (size_t i = 0; i < tmpl->n_macros; i++) {
        if (strcmp(tmpl->macros[i].name, name) == 0) return true;
    }
    return false;
}

static bool validate_expr_calls(const TriPiJinjaTemplate *tmpl, const Expr *e, uint32_t depth, TriPiJinjaError *err) {
    if (!e) return true;
    if (depth > tmpl->compile_limits.max_nesting_depth + 4u) {
        jerr_set(err, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, e->offset, e->line, e->col, "expression depth exceeded");
        return false;
    }
    switch (e->kind) {
        case EXPR_LITERAL_NONE:
        case EXPR_LITERAL_BOOL:
        case EXPR_LITERAL_INT:
        case EXPR_LITERAL_FLOAT:
        case EXPR_LITERAL_STRING:
        case EXPR_VAR:
            return true;
        case EXPR_LIST:
            for (size_t i = 0; i < e->u.list.len; i++) {
                if (!validate_expr_calls(tmpl, e->u.list.items[i], depth + 1u, err)) return false;
            }
            return true;
        case EXPR_DICT:
            for (size_t i = 0; i < e->u.dict.len; i++) {
                if (!validate_expr_calls(tmpl, e->u.dict.pairs[i].key, depth + 1u, err)) return false;
                if (!validate_expr_calls(tmpl, e->u.dict.pairs[i].val, depth + 1u, err)) return false;
            }
            return true;
        case EXPR_UNARY:
            return validate_expr_calls(tmpl, e->u.unary.operand, depth + 1u, err);
        case EXPR_BINARY:
            return validate_expr_calls(tmpl, e->u.bin.lhs, depth + 1u, err) &&
                   validate_expr_calls(tmpl, e->u.bin.rhs, depth + 1u, err);
        case EXPR_COMPARE:
            if (!validate_expr_calls(tmpl, e->u.cmp.first, depth + 1u, err)) return false;
            for (size_t i = 0; i < e->u.cmp.n_terms; i++) {
                if (!validate_expr_calls(tmpl, e->u.cmp.terms[i].rhs, depth + 1u, err)) return false;
            }
            return true;
        case EXPR_TERNARY:
            return validate_expr_calls(tmpl, e->u.ternary.cond, depth + 1u, err) &&
                   validate_expr_calls(tmpl, e->u.ternary.then_expr, depth + 1u, err) &&
                   validate_expr_calls(tmpl, e->u.ternary.else_expr, depth + 1u, err);
        case EXPR_TEST:
            if (!validate_expr_calls(tmpl, e->u.test.expr, depth + 1u, err)) return false;
            for (size_t i = 0; i < e->u.test.n_args; i++) {
                if (!validate_expr_calls(tmpl, e->u.test.args[i].expr, depth + 1u, err)) return false;
            }
            return true;
        case EXPR_ATTR:
            return validate_expr_calls(tmpl, e->u.attr.obj, depth + 1u, err);
        case EXPR_SUBSCRIPT:
            return validate_expr_calls(tmpl, e->u.sub.obj, depth + 1u, err) &&
                   validate_expr_calls(tmpl, e->u.sub.index, depth + 1u, err);
        case EXPR_SLICE:
            return validate_expr_calls(tmpl, e->u.slice.obj, depth + 1u, err) &&
                   validate_expr_calls(tmpl, e->u.slice.start, depth + 1u, err) &&
                   validate_expr_calls(tmpl, e->u.slice.stop, depth + 1u, err) &&
                   validate_expr_calls(tmpl, e->u.slice.step, depth + 1u, err);
        case EXPR_CALL:
            if (e->u.call.callee->kind == EXPR_VAR) {
                const char *fn = e->u.call.callee->u.var.name;
                if (!is_supported_global(fn) && !is_defined_macro_name(tmpl, fn)) {
                    jerr_set(err, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX,
                             e->u.call.callee->offset, e->u.call.callee->line, e->u.call.callee->col,
                             "unsupported global function '%s()'", fn);
                    return false;
                }
            } else if (!validate_expr_calls(tmpl, e->u.call.callee, depth + 1u, err)) {
                return false;
            }
            for (size_t i = 0; i < e->u.call.n_args; i++) {
                if (!validate_expr_calls(tmpl, e->u.call.args[i].expr, depth + 1u, err)) return false;
            }
            return true;
        case EXPR_FILTER:
            if (!validate_expr_calls(tmpl, e->u.filter.expr, depth + 1u, err)) return false;
            for (size_t i = 0; i < e->u.filter.n_args; i++) {
                if (!validate_expr_calls(tmpl, e->u.filter.args[i].expr, depth + 1u, err)) return false;
            }
            return true;
    }
    return true;
}

static bool validate_stmt_list_calls(const TriPiJinjaTemplate *tmpl, StmtList list, uint32_t depth, TriPiJinjaError *err) {
    if (depth > tmpl->compile_limits.max_nesting_depth + 4u) {
        jerr_set(err, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, 0, 0, 0, "statement nesting depth exceeded");
        return false;
    }
    for (size_t i = 0; i < list.len; i++) {
        const Stmt *st = list.items[i];
        switch (st->kind) {
            case STMT_TEXT:
            case STMT_BREAK:
            case STMT_CONTINUE:
                break;
            case STMT_OUTPUT:
                if (!validate_expr_calls(tmpl, st->u.output.expr, depth + 1u, err)) return false;
                break;
            case STMT_IF:
                for (size_t b = 0; b < st->u.if_s.n_branches; b++) {
                    if (!validate_expr_calls(tmpl, st->u.if_s.branches[b].cond, depth + 1u, err)) return false;
                    if (!validate_stmt_list_calls(tmpl, st->u.if_s.branches[b].body, depth + 1u, err)) return false;
                }
                if (!validate_stmt_list_calls(tmpl, st->u.if_s.else_body, depth + 1u, err)) return false;
                break;
            case STMT_FOR:
                if (!validate_expr_calls(tmpl, st->u.for_s.iter, depth + 1u, err)) return false;
                if (!validate_expr_calls(tmpl, st->u.for_s.filter_cond, depth + 1u, err)) return false;
                if (!validate_stmt_list_calls(tmpl, st->u.for_s.body, depth + 1u, err)) return false;
                if (!validate_stmt_list_calls(tmpl, st->u.for_s.else_body, depth + 1u, err)) return false;
                break;
            case STMT_SET_VAR:
                if (!validate_expr_calls(tmpl, st->u.set_var.expr, depth + 1u, err)) return false;
                break;
            case STMT_SET_ATTR:
                if (!validate_expr_calls(tmpl, st->u.set_attr.expr, depth + 1u, err)) return false;
                break;
            case STMT_SET_BLOCK:
                if (!validate_stmt_list_calls(tmpl, st->u.set_block.body, depth + 1u, err)) return false;
                break;
            case STMT_MACRO:
                for (size_t p = 0; p < st->u.macro_s.n_params; p++) {
                    if (!validate_expr_calls(tmpl, st->u.macro_s.params[p].default_expr, depth + 1u, err)) return false;
                }
                if (!validate_stmt_list_calls(tmpl, st->u.macro_s.body, depth + 1u, err)) return false;
                break;
        }
    }
    return true;
}

TriPiJinjaStatus tripi_jinja_compile(
    const char *source,
    size_t source_len,
    const TriPiJinjaLimits *limits_opt,
    TriPiJinjaTemplate **out_tmpl,
    TriPiJinjaError *err_opt
) {
    jerr_clear(err_opt);
    if (out_tmpl) *out_tmpl = NULL;
    if (!out_tmpl) {
        return jerr_set(err_opt, TRIPI_JINJA_ERR_INVALID_ARG, 0, 0, 0, "null out_tmpl pointer");
    }
    if (!source) {
        return jerr_set(err_opt, TRIPI_JINJA_ERR_MISSING_TEMPLATE, 0, 0, 0, "template source is NULL");
    }

    TriPiJinjaLimits lim = resolve_limits(limits_opt);
    if (source_len > lim.max_source_bytes) {
        return jerr_set(err_opt, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 1, 1,
                        "template source (%zu bytes) exceeds max_source_bytes (%zu)",
                        source_len, lim.max_source_bytes);
    }

    TriPiJinjaTemplate *tmpl = (TriPiJinjaTemplate *)calloc(1, sizeof(TriPiJinjaTemplate));
    if (!tmpl) return jerr_set(err_opt, TRIPI_JINJA_ERR_OOM, 0, 1, 1, "OOM allocating TriPiJinjaTemplate");
    jpool_init(&tmpl->pool, lim.max_compile_mem_bytes);
    tmpl->compile_limits = lim;

    size_t norm_len = 0;
    char *norm = normalize_source(&tmpl->pool, source, source_len, &norm_len);
    if (!norm) {
        TriPiJinjaStatus rc = tmpl->pool.oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED;
        tripi_jinja_template_free(tmpl);
        return jerr_set(err_opt, rc, 0, 1, 1, "compile memory budget exceeded");
    }

    Chunk *chunks = NULL;
    size_t n_chunks = 0;
    TriPiJinjaStatus lrc = lex_template_chunks(&tmpl->pool, norm, norm_len, &chunks, &n_chunks, err_opt);
    if (lrc != TRIPI_JINJA_OK) {
        tripi_jinja_template_free(tmpl);
        return lrc;
    }

    Parser p;
    memset(&p, 0, sizeof(p));
    p.tmpl     = tmpl;
    p.limits   = lim;
    p.err      = err_opt;
    p.chunks   = chunks;
    p.n_chunks = n_chunks;

    tmpl->root = parse_block(&p, NULL, NULL, NULL);
    if (p.failed) {
        free(p.macros);
        tripi_jinja_template_free(tmpl);
        return p.fail_code;
    }

    if (p.n_macros > 0) {
        CompiledMacro *pm = (CompiledMacro *)jpool_alloc(&tmpl->pool, p.n_macros * sizeof(CompiledMacro));
        if (!pm) {
            free(p.macros);
            TriPiJinjaStatus rc = tmpl->pool.oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED;
            tripi_jinja_template_free(tmpl);
            return jerr_set(err_opt, rc, 0, 0, 0, "compile memory budget exceeded");
        }
        memcpy(pm, p.macros, p.n_macros * sizeof(CompiledMacro));
        tmpl->macros   = pm;
        tmpl->n_macros = p.n_macros;
    }
    free(p.macros);

    if (!validate_stmt_list_calls(tmpl, tmpl->root, 0, err_opt)) {
        TriPiJinjaStatus rc = (err_opt && err_opt->code != TRIPI_JINJA_OK)
                            ? err_opt->code : TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX;
        tripi_jinja_template_free(tmpl);
        return rc;
    }

    *out_tmpl = tmpl;
    return TRIPI_JINJA_OK;
}

void tripi_jinja_template_free(TriPiJinjaTemplate *tmpl) {
    if (!tmpl) return;
    jpool_destroy(&tmpl->pool);
    free(tmpl);
}

bool tripi_jinja_template_uses_strftime(const TriPiJinjaTemplate *tmpl) {
    return tmpl ? tmpl->uses_strftime : false;
}

size_t tripi_jinja_template_ast_nodes(const TriPiJinjaTemplate *tmpl) {
    return tmpl ? tmpl->ast_nodes : 0u;
}

size_t tripi_jinja_template_compile_bytes(const TriPiJinjaTemplate *tmpl) {
    return tmpl ? tmpl->pool.used_bytes : 0u;
}

/* ============================================================================
 * Runtime Value System & Execution Engine
 * ============================================================================ */

typedef enum {
    JVAL_UNDEFINED = 0,
    JVAL_NONE,
    JVAL_BOOL,
    JVAL_INT,
    JVAL_FLOAT,
    JVAL_STRING,
    JVAL_LIST,
    JVAL_DICT,
    JVAL_NAMESPACE,
    JVAL_LOOP,
} JValKind;

typedef struct JVal JVal;

typedef struct {
    const char *key;
    size_t      key_len;
    JVal       *val;
} JDictEntry;

typedef struct {
    size_t index0;
    size_t length;
    JVal  *previtem;
    JVal  *nextitem;
} JLoopObj;

struct JVal {
    JValKind kind;
    union {
        bool    b;
        int64_t i;
        double  f;
        struct { const char *s; size_t len; } str;
        struct {
            JVal  **items;
            size_t  len;
            size_t  cap;
            bool    is_tuple;
            bool    is_content_parts;
            bool    has_non_text_media;
            bool   *inspected_flag;
        } list;
        struct {
            JDictEntry *entries;
            size_t      len;
            size_t      cap;
            uint32_t   *slots;    /* 1-based entry index hash table (NULL for small <=8 dicts) */
            size_t      slot_cap; /* power of 2 */
            uint64_t    k0;       /* per-Exec SipHash-2-4 key */
            uint64_t    k1;
        } dict; /* used by JVAL_DICT and JVAL_NAMESPACE */
        JLoopObj loop;
    } u;
};

typedef struct JScopeEntry {
    const char         *name;
    JVal               *val;
    struct JScopeEntry *next;
} JScopeEntry;

typedef struct JScope {
    struct JScope *parent;
    JScopeEntry   *head;
} JScope;

typedef enum {
    FLOW_NONE = 0,
    FLOW_BREAK,
    FLOW_CONTINUE,
} LoopFlow;

typedef struct {
    const TriPiJinjaTemplate *tmpl;
    const TriPiJinjaContext  *ctx;
    TriPiJinjaLimits          limits;
    TriPiJinjaError          *err;
    JPool                     pool;
    JScope                   *global_scope;
    JBuf                     *cur_out;

    uint64_t                  ops;
    uint64_t                  loop_iters;
    uint32_t                  depth;
    uint32_t                  max_depth_seen;
    uint32_t                  strftime_calls;
    uint32_t                  mm_parts_seen;
    uint64_t                  sip_k0;
    uint64_t                  sip_k1;

    uint64_t                  active_macros_lo; /* recursion guard for macro_id < 64 */
    bool                     *active_macros_ext;/* fallback if max_macros > 64 */
    size_t                    active_macros_ext_n;

    LoopFlow                  flow;
    bool                      failed;
    TriPiJinjaStatus          fail_code;
} Exec;

static TriPiJinjaStatus exec_fail(Exec *ex, TriPiJinjaStatus code, size_t off,
                                  uint32_t line, uint32_t col, const char *fmt, ...) {
    if (!ex->failed) {
        ex->failed    = true;
        ex->fail_code = code;
        if (ex->err && ex->err->code == TRIPI_JINJA_OK) {
            ex->err->code   = code;
            ex->err->offset = off;
            ex->err->line   = line;
            ex->err->col    = col;
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(ex->err->message, sizeof(ex->err->message), fmt, ap);
            va_end(ap);
        }
    }
    return code;
}

static bool exec_tick(Exec *ex, size_t off, uint32_t line, uint32_t col) {
    if (ex->failed) return false;
    if (++ex->ops > ex->limits.max_ops) {
        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col,
                  "evaluation operations budget (%llu) exceeded", (unsigned long long)ex->limits.max_ops);
        return false;
    }
    return true;
}

#define JINJA_SCAN_BYTES_PER_OP 64u

static bool exec_charge_ops(Exec *ex, uint64_t cost, size_t off, uint32_t line, uint32_t col) {
    if (ex->failed) return false;
    if (cost == 0u) cost = 1u;
    if (cost > ex->limits.max_ops || ex->ops > ex->limits.max_ops - cost) {
        ex->ops = ex->limits.max_ops + 1u;
        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col,
                  "evaluation operations budget (%llu) exceeded", (unsigned long long)ex->limits.max_ops);
        return false;
    }
    ex->ops += cost;
    return true;
}

static bool exec_charge_bytes(Exec *ex, size_t nbytes, size_t off, uint32_t line, uint32_t col) {
    uint64_t cost = (uint64_t)(nbytes / JINJA_SCAN_BYTES_PER_OP) + 1u;
    return exec_charge_ops(ex, cost, off, line, col);
}

static bool exec_enter(Exec *ex, size_t off, uint32_t line, uint32_t col) {
    if (ex->failed) return false;
    if (ex->depth >= ex->limits.max_nesting_depth) {
        exec_fail(ex, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, off, line, col,
                  "runtime nesting/recursion depth (%u) exceeded", ex->limits.max_nesting_depth);
        return false;
    }
    ex->depth++;
    if (ex->depth > ex->max_depth_seen) ex->max_depth_seen = ex->depth;
    return true;
}

static void exec_leave(Exec *ex) {
    if (ex->depth > 0) ex->depth--;
}

static void *exec_alloc(Exec *ex, size_t nbytes, size_t off, uint32_t line, uint32_t col) {
    void *ptr = jpool_alloc(&ex->pool, nbytes);
    if (!ptr) {
        exec_fail(ex, ex->pool.oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                  off, line, col, "execution memory budget (%zu bytes) exceeded", ex->limits.max_exec_mem_bytes);
    }
    return ptr;
}

static JVal *jval_new(Exec *ex, JValKind kind) {
    JVal *v = (JVal *)exec_alloc(ex, sizeof(JVal), 0, 0, 0);
    if (v) v->kind = kind;
    return v;
}

static JVal *jval_undef(Exec *ex) { return jval_new(ex, JVAL_UNDEFINED); }
static JVal *jval_none(Exec *ex)  { return jval_new(ex, JVAL_NONE); }

static JVal *jval_bool(Exec *ex, bool b) {
    JVal *v = jval_new(ex, JVAL_BOOL);
    if (v) v->u.b = b;
    return v;
}

static JVal *jval_int(Exec *ex, int64_t i) {
    JVal *v = jval_new(ex, JVAL_INT);
    if (v) v->u.i = i;
    return v;
}

static JVal *jval_float(Exec *ex, double f) {
    JVal *v = jval_new(ex, JVAL_FLOAT);
    if (v) v->u.f = f;
    return v;
}

static JVal *jval_str_copy(Exec *ex, const char *s, size_t len) {
    if (len > ex->limits.max_string_bytes) {
        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0,
                  "string length (%zu) exceeds max_string_bytes (%zu)", len, ex->limits.max_string_bytes);
        return NULL;
    }
    char *copy = jpool_strndup(&ex->pool, s ? s : "", len);
    if (!copy) {
        exec_fail(ex, ex->pool.oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                  0, 0, 0, "execution memory budget exceeded allocating string");
        return NULL;
    }
    JVal *v = jval_new(ex, JVAL_STRING);
    if (!v) return NULL;
    v->u.str.s   = copy;
    v->u.str.len = len;
    return v;
}

static JVal *jval_list_new(Exec *ex, size_t init_cap, bool is_tuple) {
    JVal *v = jval_new(ex, JVAL_LIST);
    if (!v) return NULL;
    v->u.list.is_tuple = is_tuple;
    if (init_cap > 0) {
        if (init_cap > SIZE_MAX / sizeof(JVal *)) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "list capacity overflow");
            return NULL;
        }
        v->u.list.items = (JVal **)exec_alloc(ex, init_cap * sizeof(JVal *), 0, 0, 0);
        if (!v->u.list.items) return NULL;
        v->u.list.cap = init_cap;
    }
    return v;
}

static bool jval_list_push(Exec *ex, JVal *lst, JVal *item) {
    if (!lst || lst->kind != JVAL_LIST || !item) return false;
    if (lst->u.list.len >= lst->u.list.cap) {
        size_t ncap = lst->u.list.cap ? lst->u.list.cap * 2u : 8u;
        if (ncap > SIZE_MAX / sizeof(JVal *)) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "list capacity overflow");
            return false;
        }
        JVal **ni = (JVal **)exec_alloc(ex, ncap * sizeof(JVal *), 0, 0, 0);
        if (!ni) return false;
        if (lst->u.list.len > 0) memcpy(ni, lst->u.list.items, lst->u.list.len * sizeof(JVal *));
        lst->u.list.items = ni;
        lst->u.list.cap   = ncap;
    }
    lst->u.list.items[lst->u.list.len++] = item;
    return true;
}

#define JVAL_DICT_HASH_THRESHOLD 8u

static bool jval_dict_rehash(Exec *ex, JVal *d, size_t min_entries) {
    size_t need = min_entries > d->u.dict.len ? min_entries : d->u.dict.len;
    if (need > (SIZE_MAX / 4u) / sizeof(uint32_t)) {
        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "dict hash table size overflow");
        return false;
    }
    size_t ncap = 32u;
    while (ncap < need * 2u + 1u) {
        if (ncap > SIZE_MAX / 2u) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "dict hash table size overflow");
            return false;
        }
        ncap *= 2u;
    }
    if (ncap > SIZE_MAX / sizeof(uint32_t)) {
        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "dict hash table size overflow");
        return false;
    }
    uint32_t *nslots = (uint32_t *)exec_alloc(ex, ncap * sizeof(uint32_t), 0, 0, 0);
    if (!nslots) return false;

    size_t mask = ncap - 1u;
    for (size_t i = 0; i < d->u.dict.len; i++) {
        const JDictEntry *e = &d->u.dict.entries[i];
        uint64_t h = tripi_siphash24(e->key ? e->key : "", e->key_len, d->u.dict.k0, d->u.dict.k1);
        size_t idx = (size_t)h & mask;
        while (nslots[idx] != 0u) idx = (idx + 1u) & mask;
        nslots[idx] = (uint32_t)(i + 1u);
    }
    d->u.dict.slots    = nslots;
    d->u.dict.slot_cap = ncap;
    return true;
}

static JVal *jval_dict_new(Exec *ex, JValKind kind, size_t init_cap) {
    JVal *v = jval_new(ex, kind);
    if (!v) return NULL;
    v->u.dict.k0 = ex->sip_k0;
    v->u.dict.k1 = ex->sip_k1;
    if (init_cap > 0) {
        if (init_cap > SIZE_MAX / sizeof(JDictEntry)) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "dict capacity overflow");
            return NULL;
        }
        v->u.dict.entries = (JDictEntry *)exec_alloc(ex, init_cap * sizeof(JDictEntry), 0, 0, 0);
        if (!v->u.dict.entries) return NULL;
        v->u.dict.cap = init_cap;
        if (init_cap > JVAL_DICT_HASH_THRESHOLD) {
            if (!jval_dict_rehash(ex, v, init_cap)) return NULL;
        }
    }
    return v;
}

static JVal *jval_dict_get(const JVal *d, const char *key, size_t key_len) {
    if (!d || (d->kind != JVAL_DICT && d->kind != JVAL_NAMESPACE)) return NULL;
    if (d->u.dict.slots && d->u.dict.slot_cap > 0u) {
        size_t mask = d->u.dict.slot_cap - 1u;
        uint64_t h = tripi_siphash24(key ? key : "", key_len, d->u.dict.k0, d->u.dict.k1);
        size_t idx = (size_t)h & mask;
        for (;;) {
            uint32_t s = d->u.dict.slots[idx];
            if (s == 0u) return NULL;
            const JDictEntry *e = &d->u.dict.entries[s - 1u];
            if (e->key_len == key_len &&
                (key_len == 0u || memcmp(e->key, key, key_len) == 0)) {
                return e->val;
            }
            idx = (idx + 1u) & mask;
        }
    }
    for (size_t i = 0; i < d->u.dict.len; i++) {
        if (d->u.dict.entries[i].key_len == key_len &&
            (key_len == 0u || memcmp(d->u.dict.entries[i].key, key, key_len) == 0)) {
            return d->u.dict.entries[i].val;
        }
    }
    return NULL;
}

static bool jval_dict_set(Exec *ex, JVal *d, const char *key, size_t key_len, JVal *val) {
    if (!d || (d->kind != JVAL_DICT && d->kind != JVAL_NAMESPACE) || !val) return false;
    if (d->u.dict.slots && d->u.dict.slot_cap > 0u) {
        size_t mask = d->u.dict.slot_cap - 1u;
        uint64_t h = tripi_siphash24(key ? key : "", key_len, d->u.dict.k0, d->u.dict.k1);
        size_t idx = (size_t)h & mask;
        for (;;) {
            uint32_t s = d->u.dict.slots[idx];
            if (s == 0u) break;
            JDictEntry *e = &d->u.dict.entries[s - 1u];
            if (e->key_len == key_len &&
                (key_len == 0u || memcmp(e->key, key, key_len) == 0)) {
                e->val = val;
                return true;
            }
            idx = (idx + 1u) & mask;
        }
    } else {
        for (size_t i = 0; i < d->u.dict.len; i++) {
            if (d->u.dict.entries[i].key_len == key_len &&
                (key_len == 0u || memcmp(d->u.dict.entries[i].key, key, key_len) == 0)) {
                d->u.dict.entries[i].val = val;
                return true;
            }
        }
    }
    if (d->u.dict.len >= (size_t)(UINT32_MAX - 1u)) {
        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "dict entry count overflow");
        return false;
    }
    if (d->u.dict.len >= d->u.dict.cap) {
        size_t ncap = d->u.dict.cap ? d->u.dict.cap * 2u : 8u;
        if (ncap > SIZE_MAX / sizeof(JDictEntry)) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "dict capacity overflow");
            return false;
        }
        JDictEntry *ne = (JDictEntry *)exec_alloc(ex, ncap * sizeof(JDictEntry), 0, 0, 0);
        if (!ne) return false;
        if (d->u.dict.len > 0) memcpy(ne, d->u.dict.entries, d->u.dict.len * sizeof(JDictEntry));
        d->u.dict.entries = ne;
        d->u.dict.cap     = ncap;
    }
    char *kcopy = jpool_strndup(&ex->pool, key ? key : "", key_len);
    if (!kcopy) {
        exec_fail(ex, ex->pool.oom_hit ? TRIPI_JINJA_ERR_OOM : TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                  0, 0, 0, "execution memory budget exceeded");
        return false;
    }
    size_t new_idx = d->u.dict.len;
    d->u.dict.entries[new_idx] = (JDictEntry){ .key = kcopy, .key_len = key_len, .val = val };
    d->u.dict.len = new_idx + 1u;

    if (d->u.dict.slots) {
        if (d->u.dict.len * 2u >= d->u.dict.slot_cap) {
            if (!jval_dict_rehash(ex, d, d->u.dict.len)) return false;
        } else {
            size_t mask = d->u.dict.slot_cap - 1u;
            uint64_t h = tripi_siphash24(kcopy, key_len, d->u.dict.k0, d->u.dict.k1);
            size_t idx = (size_t)h & mask;
            while (d->u.dict.slots[idx] != 0u) idx = (idx + 1u) & mask;
            d->u.dict.slots[idx] = (uint32_t)(new_idx + 1u);
        }
    } else if (d->u.dict.len > JVAL_DICT_HASH_THRESHOLD) {
        if (!jval_dict_rehash(ex, d, d->u.dict.len)) return false;
    }
    return true;
}

static bool scope_set_local(Exec *ex, JScope *sc, const char *name, JVal *val) {
    for (JScopeEntry *e = sc->head; e; e = e->next) {
        if (strcmp(e->name, name) == 0) {
            e->val = val;
            return true;
        }
    }
    JScopeEntry *ne = (JScopeEntry *)exec_alloc(ex, sizeof(JScopeEntry), 0, 0, 0);
    if (!ne) return false;
    ne->name = jpool_strndup(&ex->pool, name, strlen(name));
    if (!ne->name) {
        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "execution memory budget exceeded");
        return false;
    }
    ne->val  = val;
    ne->next = sc->head;
    sc->head = ne;
    return true;
}

static JVal *scope_lookup(const JScope *sc, const char *name) {
    for (const JScope *s = sc; s; s = s->parent) {
        for (const JScopeEntry *e = s->head; e; e = e->next) {
            if (strcmp(e->name, name) == 0) return e->val;
        }
    }
    return NULL;
}

/* ============================================================================
 * Context Materialization (Structured Messages, Parsed Tool Args & Multimodal)
 * ============================================================================ */

static JVal *jval_from_json(Exec *ex, const TriPiJson *j, uint32_t depth);

static bool json_part_is_non_text_media(const TriPiJson *part) {
    if (!part || part->type != TRIPI_JSON_OBJECT) return false;
    const char *ptype = tripi_json_get_str(part, "type", "");
    if (ptype && ptype[0] && strcmp(ptype, "text") != 0) {
        if (strcmp(ptype, "image") == 0 || strcmp(ptype, "image_url") == 0 ||
            strcmp(ptype, "video") == 0 || strcmp(ptype, "video_url") == 0 ||
            strcmp(ptype, "audio") == 0 || strcmp(ptype, "input_audio") == 0) {
            return true;
        }
    }
    if (tripi_json_get(part, "image") || tripi_json_get(part, "image_url") ||
        tripi_json_get(part, "video") || tripi_json_get(part, "audio")) {
        return true;
    }
    return false;
}

/* Stable pool-allocated linked list for tracked multimodal content lists (never invalidated). */
typedef struct TrackedMmNode {
    bool                  has_non_text_media;
    bool                  inspected;
    struct TrackedMmNode *next;
} TrackedMmNode;

static JVal *jval_from_json_content(Exec *ex, const TriPiJson *j, uint32_t depth, TrackedMmNode **mm_head) {
    if (!j || j->type == TRIPI_JSON_NULL) return jval_none(ex);
    JVal *v = jval_from_json(ex, j, depth);
    if (!v || v->kind != JVAL_LIST) return v;

    bool has_media = false;
    for (size_t i = 0; i < j->v.arr.len; i++) {
        if (json_part_is_non_text_media(j->v.arr.items[i])) {
            has_media = true;
            ex->mm_parts_seen++;
        }
    }
    TrackedMmNode *node = (TrackedMmNode *)exec_alloc(ex, sizeof(TrackedMmNode), 0, 0, 0);
    if (!node) return NULL;
    node->has_non_text_media = has_media;
    node->inspected          = false;
    node->next               = *mm_head;
    *mm_head                 = node;

    v->u.list.is_content_parts   = true;
    v->u.list.has_non_text_media = has_media;
    v->u.list.inspected_flag     = &node->inspected;
    return v;
}

static JVal *jval_parse_tool_args(Exec *ex, const TriPiJson *jargs, uint32_t depth) {
    if (!jargs || jargs->type == TRIPI_JSON_NULL) {
        return jval_dict_new(ex, JVAL_DICT, 0);
    }
    if (jargs->type == TRIPI_JSON_STRING && ex->ctx->parse_tool_call_arguments) {
        const char *s = jargs->v.str.s ? jargs->v.str.s : "";
        size_t slen = jargs->v.str.len;
        if (slen == 0) return jval_dict_new(ex, JVAL_DICT, 0);
        TriPiJson *parsed = tripi_json_parse(s, slen);
        if (parsed) {
            JVal *v = jval_from_json(ex, parsed, depth + 1u);
            tripi_json_free(parsed);
            return v;
        }
        if (ex->ctx->strict_tool_call_arguments) {
            exec_fail(ex, TRIPI_JINJA_ERR_INVALID_ARG, 0, 0, 0,
                      "malformed JSON in tool_call arguments string");
            return NULL;
        }
    }
    return jval_from_json(ex, jargs, depth + 1u);
}

static JVal *jval_from_tool_call_json(Exec *ex, const TriPiJson *jtc, uint32_t depth) {
    if (!exec_tick(ex, 0, 0, 0)) return NULL;
    if (!jtc || jtc->type != TRIPI_JSON_OBJECT) return jval_from_json(ex, jtc, depth);
    JVal *d = jval_dict_new(ex, JVAL_DICT, jtc->v.obj.len);
    if (!d) return NULL;
    for (size_t i = 0; i < jtc->v.obj.len; i++) {
        if (!exec_tick(ex, 0, 0, 0)) return NULL;
        const char *k = jtc->v.obj.keys[i] ? jtc->v.obj.keys[i] : "";
        const TriPiJson *jv = jtc->v.obj.vals[i];
        JVal *val = NULL;
        if (strcmp(k, "function") == 0 && jv && jv->type == TRIPI_JSON_OBJECT) {
            JVal *fd = jval_dict_new(ex, JVAL_DICT, jv->v.obj.len);
            if (!fd) return NULL;
            for (size_t fi = 0; fi < jv->v.obj.len; fi++) {
                if (!exec_tick(ex, 0, 0, 0)) return NULL;
                const char *fk = jv->v.obj.keys[fi] ? jv->v.obj.keys[fi] : "";
                const TriPiJson *fv = jv->v.obj.vals[fi];
                JVal *fval = (strcmp(fk, "arguments") == 0)
                           ? jval_parse_tool_args(ex, fv, depth + 1u)
                           : jval_from_json(ex, fv, depth + 1u);
                if (!fval || !jval_dict_set(ex, fd, fk, strlen(fk), fval)) return NULL;
            }
            val = fd;
        } else if (strcmp(k, "arguments") == 0) {
            val = jval_parse_tool_args(ex, jv, depth + 1u);
        } else {
            val = jval_from_json(ex, jv, depth + 1u);
        }
        if (!val || !jval_dict_set(ex, d, k, strlen(k), val)) return NULL;
    }
    return d;
}

static JVal *jval_from_message_json(Exec *ex, const TriPiJson *jm, uint32_t depth, TrackedMmNode **mm_head) {
    if (!exec_tick(ex, 0, 0, 0)) return NULL;
    if (!jm || jm->type != TRIPI_JSON_OBJECT) return jval_from_json(ex, jm, depth);
    JVal *d = jval_dict_new(ex, JVAL_DICT, jm->v.obj.len);
    if (!d) return NULL;
    for (size_t i = 0; i < jm->v.obj.len; i++) {
        if (!exec_tick(ex, 0, 0, 0)) return NULL;
        const char *k = jm->v.obj.keys[i] ? jm->v.obj.keys[i] : "";
        const TriPiJson *jv = jm->v.obj.vals[i];
        JVal *val = NULL;
        if (strcmp(k, "content") == 0) {
            val = jval_from_json_content(ex, jv, depth + 1u, mm_head);
        } else if (strcmp(k, "tool_calls") == 0 && jv && jv->type == TRIPI_JSON_ARRAY) {
            val = jval_list_new(ex, jv->v.arr.len, false);
            if (!val) return NULL;
            for (size_t ti = 0; ti < jv->v.arr.len; ti++) {
                JVal *tc = jval_from_tool_call_json(ex, jv->v.arr.items[ti], depth + 1u);
                if (!tc || !jval_list_push(ex, val, tc)) return NULL;
            }
        } else {
            val = jval_from_json(ex, jv, depth + 1u);
        }
        if (!val || !jval_dict_set(ex, d, k, strlen(k), val)) return NULL;
    }
    return d;
}

static JVal *jval_from_json(Exec *ex, const TriPiJson *j, uint32_t depth) {
    if (!exec_tick(ex, 0, 0, 0)) return NULL;
    if (depth > ex->limits.max_nesting_depth + 16u) {
        exec_fail(ex, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, 0, 0, 0, "JSON input nesting depth exceeded");
        return NULL;
    }
    if (!j || j->type == TRIPI_JSON_NULL) return jval_none(ex);
    switch (j->type) {
        case TRIPI_JSON_NULL:
            return jval_none(ex);
        case TRIPI_JSON_BOOL:
            return jval_bool(ex, j->v.b);
        case TRIPI_JSON_NUMBER:
            if (j->num_flags & TRIPI_JSON_NUM_HAS_INT64) return jval_int(ex, j->num_exact.i64);
            return jval_float(ex, j->v.num);
        case TRIPI_JSON_STRING:
            return jval_str_copy(ex, j->v.str.s ? j->v.str.s : "", j->v.str.len);
        case TRIPI_JSON_ARRAY: {
            JVal *lst = jval_list_new(ex, j->v.arr.len, false);
            if (!lst) return NULL;
            for (size_t i = 0; i < j->v.arr.len; i++) {
                JVal *it = jval_from_json(ex, j->v.arr.items[i], depth + 1u);
                if (!it || !jval_list_push(ex, lst, it)) return NULL;
            }
            return lst;
        }
        case TRIPI_JSON_OBJECT: {
            JVal *d = jval_dict_new(ex, JVAL_DICT, j->v.obj.len);
            if (!d) return NULL;
            for (size_t i = 0; i < j->v.obj.len; i++) {
                const char *k = j->v.obj.keys[i] ? j->v.obj.keys[i] : "";
                JVal *v = jval_from_json(ex, j->v.obj.vals[i], depth + 1u);
                if (!v || !jval_dict_set(ex, d, k, strlen(k), v)) return NULL;
            }
            return d;
        }
    }
    return jval_none(ex);
}

/* ============================================================================
 * Value Truthiness, Equality, Ordering, Formatting & Transformers `tojson`
 * ============================================================================ */

static bool jval_is_truthy(const JVal *v) {
    if (!v) return false;
    switch (v->kind) {
        case JVAL_UNDEFINED: return false;
        case JVAL_NONE:      return false;
        case JVAL_BOOL:      return v->u.b;
        case JVAL_INT:       return v->u.i != 0;
        case JVAL_FLOAT:     return v->u.f != 0.0;
        case JVAL_STRING:    return v->u.str.len > 0;
        case JVAL_LIST:      return v->u.list.len > 0;
        case JVAL_DICT:      return v->u.dict.len > 0;
        case JVAL_NAMESPACE: return true;
        case JVAL_LOOP:      return true;
    }
    return false;
}

static bool jval_is_number(const JVal *v) {
    return v && (v->kind == JVAL_INT || v->kind == JVAL_FLOAT || v->kind == JVAL_BOOL);
}

static double jval_as_double(const JVal *v) {
    if (v->kind == JVAL_FLOAT) return v->u.f;
    if (v->kind == JVAL_INT)   return (double)v->u.i;
    if (v->kind == JVAL_BOOL)  return v->u.b ? 1.0 : 0.0;
    return 0.0;
}

static bool jval_equals(Exec *ex, const JVal *a, const JVal *b, uint32_t depth) {
    if (!exec_tick(ex, 0, 0, 0)) return false;
    if (depth > ex->limits.max_nesting_depth) {
        exec_fail(ex, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, 0, 0, 0, "equality comparison depth exceeded");
        return false;
    }
    if (!a || !b) return a == b;
    if (a->kind == JVAL_UNDEFINED && b->kind == JVAL_UNDEFINED) return true;
    if (a->kind == JVAL_NONE && b->kind == JVAL_NONE) return true;
    if (jval_is_number(a) && jval_is_number(b)) {
        if (a->kind != JVAL_FLOAT && b->kind != JVAL_FLOAT) {
            int64_t ai = (a->kind == JVAL_BOOL) ? (a->u.b ? 1 : 0) : a->u.i;
            int64_t bi = (b->kind == JVAL_BOOL) ? (b->u.b ? 1 : 0) : b->u.i;
            return ai == bi;
        }
        return jval_as_double(a) == jval_as_double(b);
    }
    if (a->kind != b->kind) return false;
    switch (a->kind) {
        case JVAL_STRING:
            return a->u.str.len == b->u.str.len &&
                   (a->u.str.len == 0 || memcmp(a->u.str.s, b->u.str.s, a->u.str.len) == 0);
        case JVAL_LIST:
            if (a->u.list.len != b->u.list.len) return false;
            for (size_t i = 0; i < a->u.list.len; i++) {
                if (!jval_equals(ex, a->u.list.items[i], b->u.list.items[i], depth + 1u)) return false;
            }
            return true;
        case JVAL_DICT:
            if (a->u.dict.len != b->u.dict.len) return false;
            for (size_t i = 0; i < a->u.dict.len; i++) {
                const JVal *bv = jval_dict_get(b, a->u.dict.entries[i].key, a->u.dict.entries[i].key_len);
                if (!bv || !jval_equals(ex, a->u.dict.entries[i].val, bv, depth + 1u)) return false;
            }
            return true;
        default:
            return a == b;
    }
}

static int jval_compare(Exec *ex, const JVal *a, const JVal *b, uint32_t depth, bool *ok) {
    *ok = true;
    if (!exec_tick(ex, 0, 0, 0)) { *ok = false; return 0; }
    if (depth > ex->limits.max_nesting_depth) {
        exec_fail(ex, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, 0, 0, 0, "comparison depth exceeded");
        *ok = false;
        return 0;
    }
    if (jval_is_number(a) && jval_is_number(b)) {
        if (a->kind != JVAL_FLOAT && b->kind != JVAL_FLOAT) {
            int64_t ai = (a->kind == JVAL_BOOL) ? (a->u.b ? 1 : 0) : a->u.i;
            int64_t bi = (b->kind == JVAL_BOOL) ? (b->u.b ? 1 : 0) : b->u.i;
            return (ai < bi) ? -1 : ((ai > bi) ? 1 : 0);
        }
        double ad = jval_as_double(a), bd = jval_as_double(b);
        return (ad < bd) ? -1 : ((ad > bd) ? 1 : 0);
    }
    if (a->kind == JVAL_STRING && b->kind == JVAL_STRING) {
        size_t m = a->u.str.len < b->u.str.len ? a->u.str.len : b->u.str.len;
        int c = m ? memcmp(a->u.str.s, b->u.str.s, m) : 0;
        if (c != 0) return c < 0 ? -1 : 1;
        return (a->u.str.len < b->u.str.len) ? -1 : ((a->u.str.len > b->u.str.len) ? 1 : 0);
    }
    if (a->kind == JVAL_LIST && b->kind == JVAL_LIST) {
        size_t m = a->u.list.len < b->u.list.len ? a->u.list.len : b->u.list.len;
        for (size_t i = 0; i < m; i++) {
            int c = jval_compare(ex, a->u.list.items[i], b->u.list.items[i], depth + 1u, ok);
            if (!*ok || c != 0) return c;
        }
        return (a->u.list.len < b->u.list.len) ? -1 : ((a->u.list.len > b->u.list.len) ? 1 : 0);
    }
    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, 0, 0, 0, "ordered comparison between incompatible types");
    *ok = false;
    return 0;
}

static bool format_python_float(double d, JBuf *out) {
    if (!isfinite(d)) {
        if (isnan(d)) return jbuf_puts(out, "nan");
        return jbuf_puts(out, d < 0 ? "-inf" : "inf");
    }
    if (d == 0.0) {
        return jbuf_puts(out, signbit(d) ? "-0.0" : "0.0");
    }
    char tmp[64];
    snprintf(tmp, sizeof(tmp), "%.15g", d);
    bool has_dot_or_exp = (strchr(tmp, '.') != NULL || strchr(tmp, 'e') != NULL || strchr(tmp, 'E') != NULL);
    if (!jbuf_puts(out, tmp)) return false;
    if (!has_dot_or_exp) {
        if (!jbuf_puts(out, ".0")) return false;
    }
    return true;
}

static bool jval_format_repr(Exec *ex, const JVal *v, JBuf *out, uint32_t depth);

static bool jval_format_py_str_repr(const char *s, size_t len, JBuf *out) {
    bool has_sq = (memchr(s, '\'', len) != NULL);
    bool has_dq = (memchr(s, '"', len) != NULL);
    char q = (has_sq && !has_dq) ? '"' : '\'';
    if (!jbuf_putc(out, q)) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        bool ok = true;
        if (c == '\\')      ok = jbuf_puts(out, "\\\\");
        else if (c == (unsigned char)q) ok = jbuf_putc(out, '\\') && jbuf_putc(out, (char)c);
        else if (c == '\n') ok = jbuf_puts(out, "\\n");
        else if (c == '\r') ok = jbuf_puts(out, "\\r");
        else if (c == '\t') ok = jbuf_puts(out, "\\t");
        else if (c < 0x20u || c == 0x7Fu) ok = jbuf_printf(out, "\\x%02x", (unsigned)c);
        else ok = jbuf_putc(out, (char)c);
        if (!ok) return false;
    }
    return jbuf_putc(out, q);
}

static bool jval_format_repr(Exec *ex, const JVal *v, JBuf *out, uint32_t depth) {
    if (!exec_tick(ex, 0, 0, 0)) return false;
    if (depth > ex->limits.max_nesting_depth) {
        exec_fail(ex, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, 0, 0, 0, "formatting recursion depth exceeded");
        return false;
    }
    if (!v || v->kind == JVAL_UNDEFINED) return jbuf_puts(out, "Undefined");
    switch (v->kind) {
        case JVAL_UNDEFINED: return jbuf_puts(out, "Undefined");
        case JVAL_NONE:      return jbuf_puts(out, "None");
        case JVAL_BOOL:      return jbuf_puts(out, v->u.b ? "True" : "False");
        case JVAL_INT:       return jbuf_printf(out, "%lld", (long long)v->u.i);
        case JVAL_FLOAT:     return format_python_float(v->u.f, out);
        case JVAL_STRING:    return jval_format_py_str_repr(v->u.str.s, v->u.str.len, out);
        case JVAL_LIST: {
            if (!jbuf_putc(out, v->u.list.is_tuple ? '(' : '[')) return false;
            for (size_t i = 0; i < v->u.list.len; i++) {
                if (i > 0 && !jbuf_puts(out, ", ")) return false;
                if (!jval_format_repr(ex, v->u.list.items[i], out, depth + 1u)) return false;
            }
            if (v->u.list.is_tuple && v->u.list.len == 1u) {
                if (!jbuf_putc(out, ',')) return false;
            }
            return jbuf_putc(out, v->u.list.is_tuple ? ')' : ']');
        }
        case JVAL_DICT:
        case JVAL_NAMESPACE: {
            if (v->kind == JVAL_NAMESPACE && !jbuf_puts(out, "<Namespace ")) return false;
            if (!jbuf_putc(out, '{')) return false;
            for (size_t i = 0; i < v->u.dict.len; i++) {
                if (i > 0 && !jbuf_puts(out, ", ")) return false;
                if (!jval_format_py_str_repr(v->u.dict.entries[i].key, v->u.dict.entries[i].key_len, out)) return false;
                if (!jbuf_puts(out, ": ")) return false;
                if (!jval_format_repr(ex, v->u.dict.entries[i].val, out, depth + 1u)) return false;
            }
            if (!jbuf_putc(out, '}')) return false;
            if (v->kind == JVAL_NAMESPACE && !jbuf_putc(out, '>')) return false;
            return true;
        }
        case JVAL_LOOP:
            return jbuf_puts(out, "<LoopContext>");
    }
    return true;
}

static bool jval_format_str(Exec *ex, const JVal *v, JBuf *out, bool reject_content_parts) {
    if (!v || v->kind == JVAL_UNDEFINED) return true; /* Jinja2 renders Undefined as "" */
    if (v->kind == JVAL_LIST && v->u.list.is_content_parts && reject_content_parts) {
        exec_fail(ex, TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED, 0, 0, 0,
                  "template attempted to render multimodal content list directly as text; "
                  "multimodal content parts are not supported by this template");
        return false;
    }
    switch (v->kind) {
        case JVAL_UNDEFINED: return true;
        case JVAL_NONE:      return jbuf_puts(out, "None");
        case JVAL_BOOL:      return jbuf_puts(out, v->u.b ? "True" : "False");
        case JVAL_INT:       return jbuf_printf(out, "%lld", (long long)v->u.i);
        case JVAL_FLOAT:     return format_python_float(v->u.f, out);
        case JVAL_STRING:    return jbuf_append(out, v->u.str.s, v->u.str.len);
        case JVAL_LIST:
        case JVAL_DICT:
        case JVAL_NAMESPACE:
        case JVAL_LOOP:
            return jval_format_repr(ex, v, out, 0);
    }
    return true;
}

/* Exact HuggingFace Transformers / Python json.dumps serializer for `tojson` filter */
typedef struct {
    bool        ensure_ascii;
    bool        has_indent;
    int         indent_spaces;
    const char *indent_str;
    size_t      indent_str_len;
    const char *item_sep;
    size_t      item_sep_len;
    const char *key_sep;
    size_t      key_sep_len;
    bool        sort_keys;
} ToJsonOpts;

static bool tojson_emit_indent(const ToJsonOpts *opt, uint32_t level, JBuf *out) {
    if (!opt->has_indent) return true;
    if (!jbuf_putc(out, '\n')) return false;
    for (uint32_t i = 0; i < level; i++) {
        if (opt->indent_str) {
            if (!jbuf_append(out, opt->indent_str, opt->indent_str_len)) return false;
        } else {
            for (int sp = 0; sp < opt->indent_spaces; sp++) {
                if (!jbuf_putc(out, ' ')) return false;
            }
        }
    }
    return true;
}

static bool tojson_emit_string(const char *s, size_t len, bool ensure_ascii, JBuf *out) {
    if (!jbuf_putc(out, '"')) return false;
    size_t i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        bool ok = true;
        if (c == '"')       { ok = jbuf_puts(out, "\\\""); i++; }
        else if (c == '\\') { ok = jbuf_puts(out, "\\\\"); i++; }
        else if (c == '\b') { ok = jbuf_puts(out, "\\b");  i++; }
        else if (c == '\f') { ok = jbuf_puts(out, "\\f");  i++; }
        else if (c == '\n') { ok = jbuf_puts(out, "\\n");  i++; }
        else if (c == '\r') { ok = jbuf_puts(out, "\\r");  i++; }
        else if (c == '\t') { ok = jbuf_puts(out, "\\t");  i++; }
        else if (c < 0x20u) { ok = jbuf_printf(out, "\\u%04x", (unsigned)c); i++; }
        else if (c < 0x80u || !ensure_ascii) {
            ok = jbuf_putc(out, (char)c);
            i++;
        } else {
            uint32_t cp = 0;
            size_t adv = utf8_decode_one(s + i, len - i, &cp);
            i += adv ? adv : 1u;
            if (cp <= 0xFFFFu) {
                ok = jbuf_printf(out, "\\u%04x", (unsigned)cp);
            } else {
                uint32_t u = cp - 0x10000u;
                uint32_t hi = 0xD800u + (u >> 10);
                uint32_t lo = 0xDC00u + (u & 0x3FFu);
                ok = jbuf_printf(out, "\\u%04x\\u%04x", (unsigned)hi, (unsigned)lo);
            }
        }
        if (!ok) return false;
    }
    return jbuf_putc(out, '"');
}

typedef struct {
    const JDictEntry *e;
} SortDictIdx;

static int cmp_dict_entry_key(const void *pa, const void *pb) {
    const JDictEntry *a = ((const SortDictIdx *)pa)->e;
    const JDictEntry *b = ((const SortDictIdx *)pb)->e;
    size_t m = a->key_len < b->key_len ? a->key_len : b->key_len;
    int c = m ? memcmp(a->key, b->key, m) : 0;
    if (c != 0) return c;
    return (a->key_len < b->key_len) ? -1 : ((a->key_len > b->key_len) ? 1 : 0);
}

static bool tojson_emit_val(Exec *ex, const JVal *v, const ToJsonOpts *opt, uint32_t depth, JBuf *out) {
    if (!exec_tick(ex, 0, 0, 0)) return false;
    if (depth > ex->limits.max_nesting_depth) {
        exec_fail(ex, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, 0, 0, 0, "tojson recursion depth exceeded");
        return false;
    }
    if (!v || v->kind == JVAL_NONE || v->kind == JVAL_UNDEFINED) {
        return jbuf_puts(out, "null");
    }
    switch (v->kind) {
        case JVAL_UNDEFINED:
        case JVAL_NONE:
            return jbuf_puts(out, "null");
        case JVAL_BOOL:
            return jbuf_puts(out, v->u.b ? "true" : "false");
        case JVAL_INT:
            return jbuf_printf(out, "%lld", (long long)v->u.i);
        case JVAL_FLOAT:
            if (!isfinite(v->u.f)) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, 0, 0, 0, "non-finite float in tojson");
                return false;
            }
            return format_python_float(v->u.f, out);
        case JVAL_STRING:
            return tojson_emit_string(v->u.str.s, v->u.str.len, opt->ensure_ascii, out);
        case JVAL_LIST: {
            if (v->u.list.len == 0) return jbuf_puts(out, "[]");
            if (!jbuf_putc(out, '[')) return false;
            for (size_t i = 0; i < v->u.list.len; i++) {
                if (i > 0 && !jbuf_append(out, opt->item_sep, opt->item_sep_len)) return false;
                if (!tojson_emit_indent(opt, depth + 1u, out)) return false;
                if (!tojson_emit_val(ex, v->u.list.items[i], opt, depth + 1u, out)) return false;
            }
            if (!tojson_emit_indent(opt, depth, out)) return false;
            return jbuf_putc(out, ']');
        }
        case JVAL_DICT:
        case JVAL_NAMESPACE: {
            size_t n = v->u.dict.len;
            if (n == 0) return jbuf_puts(out, "{}");
            SortDictIdx *order = NULL;
            if (opt->sort_keys) {
                order = (SortDictIdx *)exec_alloc(ex, n * sizeof(SortDictIdx), 0, 0, 0);
                if (!order) return false;
                for (size_t i = 0; i < n; i++) order[i].e = &v->u.dict.entries[i];
                qsort(order, n, sizeof(SortDictIdx), cmp_dict_entry_key);
            }
            if (!jbuf_putc(out, '{')) return false;
            for (size_t i = 0; i < n; i++) {
                const JDictEntry *e = order ? order[i].e : &v->u.dict.entries[i];
                if (i > 0 && !jbuf_append(out, opt->item_sep, opt->item_sep_len)) return false;
                if (!tojson_emit_indent(opt, depth + 1u, out)) return false;
                if (!tojson_emit_string(e->key, e->key_len, opt->ensure_ascii, out)) return false;
                if (!jbuf_append(out, opt->key_sep, opt->key_sep_len)) return false;
                if (!tojson_emit_val(ex, e->val, opt, depth + 1u, out)) return false;
            }
            if (!tojson_emit_indent(opt, depth, out)) return false;
            return jbuf_putc(out, '}');
        }
        case JVAL_LOOP:
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, 0, 0, 0, "LoopContext is not JSON serializable");
            return false;
    }
    return false;
}

/* ============================================================================
 * Linear O(N + M) O(1)-Space Reverse Two-Way Substring Search (`rsplit`)
 * ============================================================================ */

static size_t rev_twoway_max_suffix(const uint8_t *needle, size_t m, bool inv, size_t *out_p) {
    ptrdiff_t ms = -1;
    ptrdiff_t j  = 0;
    ptrdiff_t k  = 1;
    ptrdiff_t p  = 1;
    ptrdiff_t sm = (ptrdiff_t)m;
    while (j + k < sm) {
        uint8_t a = needle[(size_t)(sm - 1 - (j + k))];
        uint8_t b = needle[(size_t)(sm - 1 - (ms + k))];
        bool lt = inv ? (a > b) : (a < b);
        if (lt) {
            j += k;
            k = 1;
            p = j - ms;
        } else if (a == b) {
            if (k != p) {
                k++;
            } else {
                j += p;
                k = 1;
            }
        } else {
            ms = j;
            j = ms + 1;
            k = p = 1;
        }
    }
    *out_p = (size_t)p;
    return (size_t)(ms + 1);
}

static const char *memrmem_twoway(const char *hay_s, size_t n, const char *needle_s, size_t m) {
    if (m == 0u) return hay_s + n;
    if (m > n || !hay_s || !needle_s) return NULL;
    const uint8_t *hay    = (const uint8_t *)hay_s;
    const uint8_t *needle = (const uint8_t *)needle_s;

    if (m == 1u) {
        uint8_t target = needle[0];
        for (size_t i = n; i > 0u; i--) {
            if (hay[i - 1u] == target) return hay_s + (i - 1u);
        }
        return NULL;
    }

    size_t p1 = 0u, p2 = 0u;
    size_t ell1 = rev_twoway_max_suffix(needle, m, false, &p1);
    size_t ell2 = rev_twoway_max_suffix(needle, m, true,  &p2);
    size_t ell, p;
    if (ell1 > ell2) { ell = ell1; p = p1; }
    else             { ell = ell2; p = p2; }

    bool periodic = (ell <= p && p + ell <= m);
    if (periodic) {
        for (size_t t = 0u; t < ell; t++) {
            if (needle[m - 1u - t] != needle[m - 1u - (p + t)]) {
                periodic = false;
                break;
            }
        }
    }

    if (periodic) {
        size_t pos = 0u;
        size_t mem = 0u;
        while (pos + m <= n) {
            size_t i = (ell > mem) ? ell : mem;
            while (i < m && needle[m - 1u - i] == hay[n - 1u - (pos + i)]) i++;
            if (i < m) {
                pos += i - ell + 1u;
                mem = 0u;
            } else {
                size_t j = ell;
                while (j > mem && needle[m - 1u - (j - 1u)] == hay[n - 1u - (pos + j - 1u)]) j--;
                if (j <= mem) {
                    return hay_s + (n - pos - m);
                }
                pos += p;
                mem = m - p;
            }
        }
    } else {
        size_t step = ((ell > m - ell) ? ell : (m - ell)) + 1u;
        size_t pos = 0u;
        while (pos + m <= n) {
            size_t i = ell;
            while (i < m && needle[m - 1u - i] == hay[n - 1u - (pos + i)]) i++;
            if (i < m) {
                pos += i - ell + 1u;
            } else {
                size_t j = ell;
                while (j > 0u && needle[m - 1u - (j - 1u)] == hay[n - 1u - (pos + j - 1u)]) j--;
                if (j == 0u) {
                    return hay_s + (n - pos - m);
                }
                pos += step;
            }
        }
    }
    return NULL;
}

/* ============================================================================
 * Tests (`is ...`), Filters (`| ...`), Methods (`.foo(...)`), Slicing
 * ============================================================================ */

static bool eval_test_val(Exec *ex, const JVal *v, const char *name, JVal *const *args, size_t n_args,
                          size_t off, uint32_t line, uint32_t col) {
    if (strcmp(name, "defined") == 0)   return v && v->kind != JVAL_UNDEFINED;
    if (strcmp(name, "undefined") == 0) return !v || v->kind == JVAL_UNDEFINED;
    if (strcmp(name, "none") == 0)      return v && v->kind == JVAL_NONE;
    if (strcmp(name, "string") == 0)    return v && v->kind == JVAL_STRING;
    if (strcmp(name, "mapping") == 0)   return v && (v->kind == JVAL_DICT || v->kind == JVAL_NAMESPACE);
    if (strcmp(name, "iterable") == 0)  return v && (v->kind == JVAL_LIST || v->kind == JVAL_DICT || v->kind == JVAL_STRING);
    if (strcmp(name, "sequence") == 0)  return v && (v->kind == JVAL_LIST || v->kind == JVAL_DICT || v->kind == JVAL_STRING);
    if (strcmp(name, "boolean") == 0)   return v && v->kind == JVAL_BOOL;
    if (strcmp(name, "number") == 0)    return jval_is_number(v);
    if (strcmp(name, "integer") == 0)   return v && (v->kind == JVAL_INT || v->kind == JVAL_BOOL);
    if (strcmp(name, "float") == 0)     return v && v->kind == JVAL_FLOAT;
    if (strcmp(name, "true") == 0)      return v && v->kind == JVAL_BOOL && v->u.b;
    if (strcmp(name, "false") == 0)     return v && v->kind == JVAL_BOOL && !v->u.b;
    if (strcmp(name, "odd") == 0) {
        if (!v || (v->kind != JVAL_INT && v->kind != JVAL_BOOL)) return false;
        int64_t iv = (v->kind == JVAL_BOOL) ? (v->u.b ? 1 : 0) : v->u.i;
        return (iv & 1) != 0;
    }
    if (strcmp(name, "even") == 0) {
        if (!v || (v->kind != JVAL_INT && v->kind != JVAL_BOOL)) return false;
        int64_t iv = (v->kind == JVAL_BOOL) ? (v->u.b ? 1 : 0) : v->u.i;
        return (iv & 1) == 0;
    }
    if (strcmp(name, "divisibleby") == 0) {
        if (n_args != 1u || !v || v->kind != JVAL_INT || args[0]->kind != JVAL_INT || args[0]->u.i == 0) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "invalid arguments to 'divisibleby'");
            return false;
        }
        if (v->u.i == INT64_MIN && args[0]->u.i == -1) return true;
        return (v->u.i % args[0]->u.i) == 0;
    }
    if (strcmp(name, "equalto") == 0 || strcmp(name, "eq") == 0) {
        return n_args == 1u && jval_equals(ex, v, args[0], 0);
    }
    if (strcmp(name, "ne") == 0) {
        return n_args == 1u && !jval_equals(ex, v, args[0], 0);
    }
    if (strcmp(name, "lt") == 0 || strcmp(name, "le") == 0 ||
        strcmp(name, "gt") == 0 || strcmp(name, "ge") == 0) {
        if (n_args != 1u) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "test '%s' expects 1 argument", name);
            return false;
        }
        bool ok = false;
        int c = jval_compare(ex, v, args[0], 0, &ok);
        if (!ok) return false;
        if (strcmp(name, "lt") == 0) return c < 0;
        if (strcmp(name, "le") == 0) return c <= 0;
        if (strcmp(name, "gt") == 0) return c > 0;
        return c >= 0;
    }
    if (strcmp(name, "in") == 0) {
        if (n_args != 1u) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "test 'in' expects 1 argument");
            return false;
        }
        const JVal *seq = args[0];
        if (!seq || seq->kind == JVAL_UNDEFINED) return false;
        if (seq->kind == JVAL_STRING) {
            if (!v || v->kind != JVAL_STRING) return false;
            if (v->u.str.len == 0) return true;
            if (v->u.str.len > seq->u.str.len) return false;
            const char *hit = (const char *)memmem(seq->u.str.s, seq->u.str.len,
                                                   v->u.str.s, v->u.str.len);
            size_t scanned = hit ? ((size_t)(hit - seq->u.str.s) + v->u.str.len) : seq->u.str.len;
            if (!exec_charge_bytes(ex, scanned + v->u.str.len, off, line, col)) return false;
            return hit != NULL;
        }
        if (seq->kind == JVAL_LIST) {
            for (size_t i = 0; i < seq->u.list.len; i++) {
                if (jval_equals(ex, v, seq->u.list.items[i], 0)) return true;
            }
            return false;
        }
        if (seq->kind == JVAL_DICT || seq->kind == JVAL_NAMESPACE) {
            if (!v || v->kind != JVAL_STRING) return false;
            return jval_dict_get(seq, v->u.str.s, v->u.str.len) != NULL;
        }
        return false;
    }
    if (strcmp(name, "startingwith") == 0) {
        if (n_args != 1u || !v || v->kind != JVAL_STRING || args[0]->kind != JVAL_STRING) return false;
        return v->u.str.len >= args[0]->u.str.len &&
               memcmp(v->u.str.s, args[0]->u.str.s, args[0]->u.str.len) == 0;
    }
    if (strcmp(name, "endingwith") == 0) {
        if (n_args != 1u || !v || v->kind != JVAL_STRING || args[0]->kind != JVAL_STRING) return false;
        return v->u.str.len >= args[0]->u.str.len &&
               memcmp(v->u.str.s + v->u.str.len - args[0]->u.str.len, args[0]->u.str.s, args[0]->u.str.len) == 0;
    }
    exec_fail(ex, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, off, line, col, "unsupported test '%s'", name);
    return false;
}

static int cmp_u32_asc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x < y) ? -1 : ((x > y) ? 1 : 0);
}

static size_t utf8_decode_strip_cp(const char *s, size_t len, uint32_t *out_cp) {
    uint32_t cp = 0;
    size_t adv = utf8_decode_one(s, len, &cp);
    if (adv == 1u && (unsigned char)s[0] >= 0x80u) {
        /* Tag malformed lone non-ASCII bytes outside Unicode scalar space so they
         * never collide with valid U+0080..U+00FF code points. */
        cp = 0x80000000u | (uint32_t)(unsigned char)s[0];
    }
    *out_cp = cp;
    return adv;
}

static bool strip_set_contains(uint32_t cp, const uint64_t ascii_lut[2],
                               const uint32_t *non_ascii, size_t n_non_ascii) {
    if (cp < 128u) {
        return (((ascii_lut[cp >> 6] >> (cp & 63u)) & 1ULL) != 0ULL);
    }
    size_t lo = 0, hi = n_non_ascii;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        uint32_t v = non_ascii[mid];
        if (v == cp) return true;
        if (v < cp) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

static JVal *str_strip_impl(Exec *ex, const JVal *sv, const char *chars, size_t chars_len,
                            bool do_left, bool do_right) {
    const char *s = sv->u.str.s;
    size_t len = sv->u.str.len;
    size_t a = 0, b = len;
    if (!chars) {
        if (do_left) {
            while (a < b && is_ascii_ws(s[a])) a++;
        }
        if (do_right) {
            while (b > a && is_ascii_ws(s[b - 1u])) b--;
        }
        if (!exec_charge_bytes(ex, a + (len - b), 0, 0, 0)) return NULL;
    } else {
        bool has_non_ascii = false;
        for (size_t i = 0; i < chars_len; i++) {
            if ((unsigned char)chars[i] >= 0x80u) { has_non_ascii = true; break; }
        }
        if (!has_non_ascii) {
            uint64_t lut[4] = { 0, 0, 0, 0 };
            for (size_t i = 0; i < chars_len; i++) {
                unsigned char ch = (unsigned char)chars[i];
                lut[ch >> 6] |= (1ULL << (ch & 63u));
            }
            if (do_left) {
                while (a < b) {
                    unsigned char ch = (unsigned char)s[a];
                    if (((lut[ch >> 6] >> (ch & 63u)) & 1ULL) == 0ULL) break;
                    a++;
                }
            }
            if (do_right) {
                while (b > a) {
                    unsigned char ch = (unsigned char)s[b - 1u];
                    if (((lut[ch >> 6] >> (ch & 63u)) & 1ULL) == 0ULL) break;
                    b--;
                }
            }
        } else {
            uint64_t ascii_lut[2] = { 0, 0 };
            uint32_t stack_cps[64];
            uint32_t *non_ascii = stack_cps;
            if (chars_len > 64u) {
                if (chars_len > SIZE_MAX / sizeof(uint32_t)) {
                    exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "strip chars exceeds budget");
                    return NULL;
                }
                non_ascii = (uint32_t *)exec_alloc(ex, chars_len * sizeof(uint32_t), 0, 0, 0);
                if (!non_ascii) return NULL;
            }
            size_t n_non_ascii = 0;
            for (size_t i = 0; i < chars_len; ) {
                uint32_t cp = 0;
                size_t adv = utf8_decode_strip_cp(chars + i, chars_len - i, &cp);
                if (adv == 0u) break;
                if (cp < 128u) {
                    ascii_lut[cp >> 6] |= (1ULL << (cp & 63u));
                } else {
                    non_ascii[n_non_ascii++] = cp;
                }
                i += adv;
            }
            if (n_non_ascii > 1u) {
                qsort(non_ascii, n_non_ascii, sizeof(uint32_t), cmp_u32_asc);
                size_t w = 1u;
                for (size_t i = 1u; i < n_non_ascii; i++) {
                    if (non_ascii[i] != non_ascii[w - 1u]) non_ascii[w++] = non_ascii[i];
                }
                n_non_ascii = w;
            }
            if (do_left) {
                while (a < b) {
                    uint32_t cp = 0;
                    size_t adv = utf8_decode_strip_cp(s + a, b - a, &cp);
                    if (adv == 0u || !strip_set_contains(cp, ascii_lut, non_ascii, n_non_ascii)) break;
                    a += adv;
                    if (!exec_tick(ex, 0, 0, 0)) return NULL;
                }
            }
            if (do_right) {
                while (b > a) {
                    size_t start = b - 1u;
                    size_t back = 0;
                    while (start > a && back < 3u && ((unsigned char)s[start] & 0xC0u) == 0x80u) {
                        start--;
                        back++;
                    }
                    uint32_t cp = 0;
                    size_t adv = utf8_decode_strip_cp(s + start, b - start, &cp);
                    if (adv != b - start) {
                        start = b - 1u;
                        unsigned char raw = (unsigned char)s[start];
                        cp = (raw < 0x80u) ? (uint32_t)raw : (0x80000000u | (uint32_t)raw);
                    }
                    if (!strip_set_contains(cp, ascii_lut, non_ascii, n_non_ascii)) break;
                    b = start;
                    if (!exec_tick(ex, 0, 0, 0)) return NULL;
                }
            }
        }
        if (!exec_charge_bytes(ex, chars_len + a + (len - b), 0, 0, 0)) return NULL;
    }
    return jval_str_copy(ex, s + a, b - a);
}

static JVal *str_replace_impl(Exec *ex, const JVal *sv, const char *old_s, size_t old_l,
                              const char *new_s, size_t new_l, bool has_count, int64_t count) {
    JBuf out;
    jbuf_init(&out, &ex->pool, ex->limits.max_string_bytes);
    const char *s = sv->u.str.s;
    size_t len = sv->u.str.len;

    if (has_count) {
        if (count < 0) {
            has_count = false;
        } else if (count == 0) {
            return jval_str_copy(ex, s, len);
        }
    }

    int64_t replaced = 0;
    if (old_l == 0) {
        /* Python "".replace("", new) inserts `new` between every UTF-8 char */
        size_t pos = 0;
        while (true) {
            if (!has_count || replaced < count) {
                if (!jbuf_append(&out, new_s, new_l)) {
                    exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "replace string exceeds budget");
                    return NULL;
                }
                if (!exec_charge_bytes(ex, new_l, 0, 0, 0)) return NULL;
                replaced++;
            }
            if (pos >= len) break;
            uint32_t cp = 0;
            size_t adv = utf8_decode_one(s + pos, len - pos, &cp);
            if (!jbuf_append(&out, s + pos, adv)) {
                exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "replace string exceeds budget");
                return NULL;
            }
            pos += adv;
            if (!exec_tick(ex, 0, 0, 0)) return NULL;
        }
        return jval_str_copy(ex, out.buf ? out.buf : "", out.len);
    }

    size_t i = 0;
    while (i < len) {
        if (has_count && replaced >= count) {
            size_t rem = len - i;
            if (!exec_charge_bytes(ex, rem, 0, 0, 0)) return NULL;
            if (!jbuf_append(&out, s + i, rem)) {
                exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "replace string exceeds budget");
                return NULL;
            }
            break;
        }
        const char *hit = (i + old_l <= len)
                        ? (const char *)memmem(s + i, len - i, old_s, old_l)
                        : NULL;
        if (!hit) {
            size_t rem = len - i;
            if (!exec_charge_bytes(ex, rem + old_l, 0, 0, 0)) return NULL;
            if (!jbuf_append(&out, s + i, rem)) {
                exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "replace string exceeds budget");
                return NULL;
            }
            break;
        }
        size_t match_pos = (size_t)(hit - s);
        size_t gap = match_pos - i;
        if (!exec_charge_bytes(ex, gap + old_l + new_l, 0, 0, 0)) return NULL;
        if (gap > 0 && !jbuf_append(&out, s + i, gap)) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "replace string exceeds budget");
            return NULL;
        }
        if (new_l > 0 && !jbuf_append(&out, new_s, new_l)) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, 0, 0, 0, "replace string exceeds budget");
            return NULL;
        }
        i = match_pos + old_l;
        replaced++;
    }
    return jval_str_copy(ex, out.buf ? out.buf : "", out.len);
}

static JVal *str_split_impl(Exec *ex, const JVal *sv, bool has_sep, const char *sep, size_t sep_l,
                            int64_t maxsplit, bool right_split) {
    const char *s = sv->u.str.s;
    size_t len = sv->u.str.len;
    JVal *lst = jval_list_new(ex, 8u, false);
    if (!lst) return NULL;

    if (!has_sep) {
        /* Whitespace splitting (collapses runs, trims ends like Python str.split(None)) */
        if (!right_split) {
            size_t i = 0;
            int64_t splits = 0;
            while (i < len) {
                size_t ws_start = i;
                while (i < len && is_ascii_ws(s[i])) i++;
                if (i > ws_start && !exec_charge_bytes(ex, i - ws_start, 0, 0, 0)) return NULL;
                if (i >= len) break;
                if (maxsplit >= 0 && splits >= maxsplit) {
                    if (!exec_charge_bytes(ex, len - i, 0, 0, 0)) return NULL;
                    JVal *part = jval_str_copy(ex, s + i, len - i);
                    if (!part || !jval_list_push(ex, lst, part)) return NULL;
                    break;
                }
                size_t start = i;
                while (i < len && !is_ascii_ws(s[i])) i++;
                if (!exec_charge_bytes(ex, i - start, 0, 0, 0)) return NULL;
                JVal *part = jval_str_copy(ex, s + start, i - start);
                if (!part || !jval_list_push(ex, lst, part)) return NULL;
                splits++;
            }
        } else {
            size_t end = len;
            int64_t splits = 0;
            while (end > 0) {
                size_t ws_end = end;
                while (end > 0 && is_ascii_ws(s[end - 1u])) end--;
                if (ws_end > end && !exec_charge_bytes(ex, ws_end - end, 0, 0, 0)) return NULL;
                if (end == 0) break;
                if (maxsplit >= 0 && splits >= maxsplit) {
                    if (!exec_charge_bytes(ex, end, 0, 0, 0)) return NULL;
                    JVal *part = jval_str_copy(ex, s, end);
                    if (!part || !jval_list_push(ex, lst, part)) return NULL;
                    break;
                }
                size_t tok_end = end;
                while (end > 0 && !is_ascii_ws(s[end - 1u])) end--;
                if (!exec_charge_bytes(ex, tok_end - end, 0, 0, 0)) return NULL;
                JVal *part = jval_str_copy(ex, s + end, tok_end - end);
                if (!part || !jval_list_push(ex, lst, part)) return NULL;
                splits++;
            }
            /* Reverse collected parts */
            for (size_t a = 0, b = lst->u.list.len; a + 1u < b; a++, b--) {
                JVal *t = lst->u.list.items[a];
                lst->u.list.items[a] = lst->u.list.items[b - 1u];
                lst->u.list.items[b - 1u] = t;
            }
        }
        return lst;
    }

    if (sep_l == 0) {
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, 0, 0, 0, "empty separator in split()");
        return NULL;
    }

    if (!right_split) {
        size_t start = 0;
        int64_t splits = 0;
        while (start + sep_l <= len && (maxsplit < 0 || splits < maxsplit)) {
            const char *hit = (const char *)memmem(s + start, len - start, sep, sep_l);
            if (!hit) {
                if (!exec_charge_bytes(ex, (len - start) + sep_l, 0, 0, 0)) return NULL;
                break;
            }
            size_t match_pos = (size_t)(hit - s);
            size_t gap = match_pos - start;
            if (!exec_charge_bytes(ex, gap + sep_l, 0, 0, 0)) return NULL;
            JVal *part = jval_str_copy(ex, s + start, gap);
            if (!part || !jval_list_push(ex, lst, part)) return NULL;
            start = match_pos + sep_l;
            splits++;
        }
        if (maxsplit >= 0 && splits >= maxsplit) {
            if (!exec_charge_bytes(ex, len - start, 0, 0, 0)) return NULL;
        } else if (start + sep_l > len && len > start) {
            if (!exec_charge_bytes(ex, len - start, 0, 0, 0)) return NULL;
        }
        JVal *tail = jval_str_copy(ex, s + start, len - start);
        if (!tail || !jval_list_push(ex, lst, tail)) return NULL;
        return lst;
    }

    /* Right split with explicit separator using linear O(N+M) reverse Two-Way search */
    size_t end = len;
    int64_t splits = 0;
    while (end >= sep_l && (maxsplit < 0 || splits < maxsplit)) {
        const char *hit = memrmem_twoway(s, end, sep, sep_l);
        if (!hit) {
            if (!exec_charge_bytes(ex, end + sep_l, 0, 0, 0)) return NULL;
            break;
        }
        size_t match_pos = (size_t)(hit - s);
        size_t tail_len = end - (match_pos + sep_l);
        if (!exec_charge_bytes(ex, tail_len + sep_l, 0, 0, 0)) return NULL;
        JVal *part = jval_str_copy(ex, s + match_pos + sep_l, tail_len);
        if (!part || !jval_list_push(ex, lst, part)) return NULL;
        end = match_pos;
        splits++;
    }
    if (maxsplit >= 0 && splits >= maxsplit) {
        if (!exec_charge_bytes(ex, end, 0, 0, 0)) return NULL;
    } else if (end < sep_l && end > 0u) {
        if (!exec_charge_bytes(ex, end, 0, 0, 0)) return NULL;
    }
    JVal *head = jval_str_copy(ex, s, end);
    if (!head || !jval_list_push(ex, lst, head)) return NULL;
    for (size_t a = 0, b = lst->u.list.len; a + 1u < b; a++, b--) {
        JVal *t = lst->u.list.items[a];
        lst->u.list.items[a] = lst->u.list.items[b - 1u];
        lst->u.list.items[b - 1u] = t;
    }
    return lst;
}

typedef struct {
    const char *kw;
    JVal       *val;
} EvalArg;

static JVal *find_arg(const EvalArg *args, size_t n_args, size_t pos_idx, const char *kw_name) {
    if (kw_name) {
        for (size_t i = 0; i < n_args; i++) {
            if (args[i].kw && strcmp(args[i].kw, kw_name) == 0) return args[i].val;
        }
    }
    size_t p = 0;
    for (size_t i = 0; i < n_args; i++) {
        if (!args[i].kw) {
            if (p == pos_idx) return args[i].val;
            p++;
        }
    }
    return NULL;
}

static size_t count_pos_args(const EvalArg *args, size_t n_args) {
    size_t p = 0;
    for (size_t i = 0; i < n_args; i++) {
        if (!args[i].kw) p++;
    }
    return p;
}

static JVal *eval_attr_lookup(Exec *ex, const JVal *obj, const char *attr,
                              size_t off, uint32_t line, uint32_t col) {
    if (is_dunder_name(attr)) {
        exec_fail(ex, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, off, line, col,
                  "dunder attribute '.%s' is forbidden", attr);
        return NULL;
    }
    if (!obj || obj->kind == JVAL_UNDEFINED) {
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col,
                  "cannot access attribute '.%s' on Undefined", attr);
        return NULL;
    }
    if (obj->kind == JVAL_DICT || obj->kind == JVAL_NAMESPACE) {
        JVal *v = jval_dict_get(obj, attr, strlen(attr));
        return v ? v : jval_undef(ex);
    }
    if (obj->kind == JVAL_LOOP) {
        const JLoopObj *lo = &obj->u.loop;
        if (strcmp(attr, "index") == 0)    return jval_int(ex, (int64_t)(lo->index0 + 1u));
        if (strcmp(attr, "index0") == 0)   return jval_int(ex, (int64_t)lo->index0);
        if (strcmp(attr, "length") == 0)   return jval_int(ex, (int64_t)lo->length);
        if (strcmp(attr, "revindex") == 0) return jval_int(ex, (int64_t)(lo->length - lo->index0));
        if (strcmp(attr, "revindex0") == 0) return jval_int(ex, (int64_t)(lo->length - lo->index0 - 1u));
        if (strcmp(attr, "first") == 0)    return jval_bool(ex, lo->index0 == 0u);
        if (strcmp(attr, "last") == 0)     return jval_bool(ex, lo->index0 + 1u == lo->length);
        if (strcmp(attr, "previtem") == 0) return lo->previtem ? lo->previtem : jval_undef(ex);
        if (strcmp(attr, "nextitem") == 0) return lo->nextitem ? lo->nextitem : jval_undef(ex);
        exec_fail(ex, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, off, line, col,
                  "unsupported loop attribute 'loop.%s'", attr);
        return NULL;
    }
    return jval_undef(ex);
}

static JVal *eval_method_call(Exec *ex, JVal *obj, const char *mname,
                              const EvalArg *args, size_t n_args,
                              size_t off, uint32_t line, uint32_t col) {
    if (!obj || obj->kind == JVAL_UNDEFINED) {
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col,
                  "cannot call method '.%s()' on Undefined", mname);
        return NULL;
    }

    /* Explicit multimodal capability error when string method is called on content parts list */
    if (obj->kind == JVAL_LIST && obj->u.list.is_content_parts) {
        if (strcmp(mname, "strip") == 0 || strcmp(mname, "lstrip") == 0 ||
            strcmp(mname, "rstrip") == 0 || strcmp(mname, "startswith") == 0 ||
            strcmp(mname, "endswith") == 0 || strcmp(mname, "split") == 0 ||
            strcmp(mname, "rsplit") == 0 || strcmp(mname, "replace") == 0 ||
            strcmp(mname, "lower") == 0 || strcmp(mname, "upper") == 0 ||
            strcmp(mname, "title") == 0 || strcmp(mname, "capitalize") == 0 ||
            strcmp(mname, "find") == 0 || strcmp(mname, "join") == 0) {
            exec_fail(ex, TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED, off, line, col,
                      "template called string method '.%s()' on multimodal content part list; "
                      "multimodal content parts are not supported by this template", mname);
            return NULL;
        }
    }

    /* Dict / Namespace methods */
    if (obj->kind == JVAL_DICT || obj->kind == JVAL_NAMESPACE) {
        if (strcmp(mname, "get") == 0) {
            JVal *k = find_arg(args, n_args, 0, "key");
            JVal *def = find_arg(args, n_args, 1, "default");
            if (!k || k->kind != JVAL_STRING) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "dict.get() expects string key");
                return NULL;
            }
            JVal *found = jval_dict_get(obj, k->u.str.s, k->u.str.len);
            if (found) return found;
            return def ? def : jval_none(ex);
        }
        if (strcmp(mname, "items") == 0) {
            JVal *lst = jval_list_new(ex, obj->u.dict.len, false);
            if (!lst) return NULL;
            for (size_t i = 0; i < obj->u.dict.len; i++) {
                JVal *pair = jval_list_new(ex, 2u, true);
                JVal *ks = jval_str_copy(ex, obj->u.dict.entries[i].key, obj->u.dict.entries[i].key_len);
                if (!pair || !ks || !jval_list_push(ex, pair, ks) ||
                    !jval_list_push(ex, pair, obj->u.dict.entries[i].val) ||
                    !jval_list_push(ex, lst, pair)) return NULL;
            }
            return lst;
        }
        if (strcmp(mname, "keys") == 0) {
            JVal *lst = jval_list_new(ex, obj->u.dict.len, false);
            if (!lst) return NULL;
            for (size_t i = 0; i < obj->u.dict.len; i++) {
                JVal *ks = jval_str_copy(ex, obj->u.dict.entries[i].key, obj->u.dict.entries[i].key_len);
                if (!ks || !jval_list_push(ex, lst, ks)) return NULL;
            }
            return lst;
        }
        if (strcmp(mname, "values") == 0) {
            JVal *lst = jval_list_new(ex, obj->u.dict.len, false);
            if (!lst) return NULL;
            for (size_t i = 0; i < obj->u.dict.len; i++) {
                if (!jval_list_push(ex, lst, obj->u.dict.entries[i].val)) return NULL;
            }
            return lst;
        }
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "dict has no method '.%s()'", mname);
        return NULL;
    }

    /* String methods */
    if (obj->kind == JVAL_STRING) {
        if (strcmp(mname, "strip") == 0 || strcmp(mname, "lstrip") == 0 || strcmp(mname, "rstrip") == 0) {
            const char *chars = NULL;
            size_t chars_len = 0;
            JVal *cval = find_arg(args, n_args, 0, NULL);
            if (cval && cval->kind != JVAL_NONE) {
                if (cval->kind != JVAL_STRING) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s() chars must be string", mname);
                    return NULL;
                }
                chars = cval->u.str.s;
                chars_len = cval->u.str.len;
            }
            return str_strip_impl(ex, obj, chars, chars_len,
                                  strcmp(mname, "rstrip") != 0, strcmp(mname, "lstrip") != 0);
        }
        if (strcmp(mname, "startswith") == 0 || strcmp(mname, "endswith") == 0) {
            bool is_start = (strcmp(mname, "startswith") == 0);
            JVal *pat = find_arg(args, n_args, 0, NULL);
            if (!pat) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s() requires 1 argument", mname);
                return NULL;
            }
            if (pat->kind == JVAL_STRING) {
                bool match = false;
                if (obj->u.str.len >= pat->u.str.len) {
                    const char *cmp_p = is_start ? obj->u.str.s : (obj->u.str.s + obj->u.str.len - pat->u.str.len);
                    match = (pat->u.str.len == 0 || memcmp(cmp_p, pat->u.str.s, pat->u.str.len) == 0);
                }
                return jval_bool(ex, match);
            }
            if (pat->kind == JVAL_LIST) {
                for (size_t i = 0; i < pat->u.list.len; i++) {
                    const JVal *it = pat->u.list.items[i];
                    if (it->kind != JVAL_STRING) {
                        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s() tuple elements must be strings", mname);
                        return NULL;
                    }
                    if (obj->u.str.len >= it->u.str.len) {
                        const char *cmp_p = is_start ? obj->u.str.s : (obj->u.str.s + obj->u.str.len - it->u.str.len);
                        if (it->u.str.len == 0 || memcmp(cmp_p, it->u.str.s, it->u.str.len) == 0) {
                            return jval_bool(ex, true);
                        }
                    }
                }
                return jval_bool(ex, false);
            }
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s() expects string or tuple of strings", mname);
            return NULL;
        }
        if (strcmp(mname, "split") == 0 || strcmp(mname, "rsplit") == 0) {
            bool is_r = (strcmp(mname, "rsplit") == 0);
            JVal *sep_v = find_arg(args, n_args, 0, "sep");
            JVal *max_v = find_arg(args, n_args, 1, "maxsplit");
            bool has_sep = false;
            const char *sep = NULL;
            size_t sep_l = 0;
            if (sep_v && sep_v->kind != JVAL_NONE) {
                if (sep_v->kind != JVAL_STRING) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s() sep must be string", mname);
                    return NULL;
                }
                has_sep = true; sep = sep_v->u.str.s; sep_l = sep_v->u.str.len;
            }
            int64_t maxsplit = -1;
            if (max_v && max_v->kind != JVAL_NONE) {
                if (max_v->kind != JVAL_INT) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s() maxsplit must be int", mname);
                    return NULL;
                }
                maxsplit = max_v->u.i;
            }
            return str_split_impl(ex, obj, has_sep, sep, sep_l, maxsplit, is_r);
        }
        if (strcmp(mname, "replace") == 0) {
            JVal *old_v = find_arg(args, n_args, 0, NULL);
            JVal *new_v = find_arg(args, n_args, 1, NULL);
            JVal *cnt_v = find_arg(args, n_args, 2, NULL);
            if (!old_v || old_v->kind != JVAL_STRING || !new_v || new_v->kind != JVAL_STRING) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "str.replace() expects (old, new[, count])");
                return NULL;
            }
            bool has_cnt = false;
            int64_t cnt = -1;
            if (cnt_v && cnt_v->kind != JVAL_NONE) {
                if (cnt_v->kind != JVAL_INT) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "str.replace() count must be int");
                    return NULL;
                }
                if (cnt_v->u.i >= 0) {
                    has_cnt = true;
                    cnt = cnt_v->u.i;
                }
            }
            return str_replace_impl(ex, obj, old_v->u.str.s, old_v->u.str.len,
                                    new_v->u.str.s, new_v->u.str.len, has_cnt, cnt);
        }
        if (strcmp(mname, "lower") == 0 || strcmp(mname, "upper") == 0 ||
            strcmp(mname, "title") == 0 || strcmp(mname, "capitalize") == 0) {
            size_t l = obj->u.str.len;
            char *buf = (char *)exec_alloc(ex, l + 1u, off, line, col);
            if (!buf) return NULL;
            bool cap_next = true;
            for (size_t i = 0; i < l; i++) {
                unsigned char c = (unsigned char)obj->u.str.s[i];
                if (strcmp(mname, "lower") == 0) {
                    buf[i] = (char)tolower(c);
                } else if (strcmp(mname, "upper") == 0) {
                    buf[i] = (char)toupper(c);
                } else if (strcmp(mname, "capitalize") == 0) {
                    buf[i] = (i == 0) ? (char)toupper(c) : (char)tolower(c);
                } else {
                    if (isalpha(c)) {
                        buf[i] = cap_next ? (char)toupper(c) : (char)tolower(c);
                        cap_next = false;
                    } else {
                        buf[i] = (char)c;
                        cap_next = true;
                    }
                }
            }
            buf[l] = '\0';
            JVal *v = jval_new(ex, JVAL_STRING);
            if (!v) return NULL;
            v->u.str.s = buf; v->u.str.len = l;
            return v;
        }
        if (strcmp(mname, "find") == 0) {
            JVal *sub = find_arg(args, n_args, 0, NULL);
            if (!sub || sub->kind != JVAL_STRING) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "str.find() expects string");
                return NULL;
            }
            if (sub->u.str.len == 0) return jval_int(ex, 0);
            if (sub->u.str.len > obj->u.str.len) return jval_int(ex, -1);
            const char *hit = (const char *)memmem(obj->u.str.s, obj->u.str.len,
                                                   sub->u.str.s, sub->u.str.len);
            size_t scanned = hit ? ((size_t)(hit - obj->u.str.s) + sub->u.str.len) : obj->u.str.len;
            if (!exec_charge_bytes(ex, scanned + sub->u.str.len, off, line, col)) return NULL;
            if (hit) {
                size_t match_off = (size_t)(hit - obj->u.str.s);
                return jval_int(ex, (int64_t)utf8_cp_count(obj->u.str.s, match_off));
            }
            return jval_int(ex, -1);
        }
        if (strcmp(mname, "join") == 0) {
            JVal *seq = find_arg(args, n_args, 0, NULL);
            if (!seq || seq->kind != JVAL_LIST) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "str.join() expects sequence");
                return NULL;
            }
            JBuf jb;
            jbuf_init(&jb, &ex->pool, ex->limits.max_string_bytes);
            for (size_t i = 0; i < seq->u.list.len; i++) {
                if (i > 0 && !jbuf_append(&jb, obj->u.str.s, obj->u.str.len)) {
                    exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col, "str.join() exceeded string budget");
                    return NULL;
                }
                if (!jval_format_str(ex, seq->u.list.items[i], &jb, true)) return NULL;
            }
            return jval_str_copy(ex, jb.buf ? jb.buf : "", jb.len);
        }
    }

    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "object has no method '.%s()'", mname);
    return NULL;
}

typedef struct {
    Exec *ex;
    bool  reverse;
    const char *attr;
    bool  failed;
} SortCtx;

static JVal *eval_filter(Exec *ex, JVal *val, const char *fname,
                         const EvalArg *args, size_t n_args,
                         size_t off, uint32_t line, uint32_t col) {
    /* Multimodal safety: string-only filters on content_parts fail cleanly */
    if (val && val->kind == JVAL_LIST && val->u.list.is_content_parts) {
        if (strcmp(fname, "trim") == 0 || strcmp(fname, "strip") == 0 ||
            strcmp(fname, "lower") == 0 || strcmp(fname, "upper") == 0 ||
            strcmp(fname, "title") == 0 || strcmp(fname, "capitalize") == 0 ||
            strcmp(fname, "replace") == 0) {
            exec_fail(ex, TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED, off, line, col,
                      "template applied string filter '| %s' to multimodal content list; "
                      "multimodal content parts are not supported by this template", fname);
            return NULL;
        }
    }

    if (strcmp(fname, "safe") == 0) return val;

    if (strcmp(fname, "default") == 0 || strcmp(fname, "d") == 0) {
        JVal *def_v = find_arg(args, n_args, 0, "default_value");
        JVal *bool_v = find_arg(args, n_args, 1, "boolean");
        bool use_bool = bool_v ? jval_is_truthy(bool_v) : false;
        bool is_undef = (!val || val->kind == JVAL_UNDEFINED);
        if (is_undef || (use_bool && !jval_is_truthy(val))) {
            return def_v ? def_v : jval_str_copy(ex, "", 0);
        }
        return val;
    }

    if (strcmp(fname, "tojson") == 0) {
        ToJsonOpts opt;
        memset(&opt, 0, sizeof(opt));
        opt.ensure_ascii = false; /* HuggingFace Transformers chat_template_utils default */
        opt.sort_keys    = false;

        JVal *ea = find_arg(args, n_args, 0, "ensure_ascii");
        /* Note: in Jinja2 `tojson(indent=2)` has indent as 1st positional if someone calls `tojson(2)`!
         * In HF Transformers `tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
         * If positional arg 0 is an int, treat as indent (matching standard Jinja2 `tojson(indent)`).
         * If positional arg 0 is a bool, treat as ensure_ascii. Keyword args always win cleanly! */
        JVal *pos0 = find_arg(args, n_args, 0, NULL);
        JVal *kw_ea = NULL, *kw_ind = NULL, *kw_sep = NULL, *kw_sk = NULL;
        for (size_t i = 0; i < n_args; i++) {
            if (!args[i].kw) continue;
            if (strcmp(args[i].kw, "ensure_ascii") == 0) kw_ea = args[i].val;
            else if (strcmp(args[i].kw, "indent") == 0) kw_ind = args[i].val;
            else if (strcmp(args[i].kw, "separators") == 0) kw_sep = args[i].val;
            else if (strcmp(args[i].kw, "sort_keys") == 0) kw_sk = args[i].val;
        }
        (void)ea;
        if (kw_ea) {
            opt.ensure_ascii = jval_is_truthy(kw_ea);
        } else if (pos0 && pos0->kind == JVAL_BOOL) {
            opt.ensure_ascii = pos0->u.b;
        }

        JVal *ind = kw_ind;
        if (!ind && pos0 && pos0->kind == JVAL_INT) ind = pos0;
        if (!ind && count_pos_args(args, n_args) >= 2u) ind = find_arg(args, n_args, 1, NULL);
        if (ind && ind->kind != JVAL_NONE && ind->kind != JVAL_UNDEFINED) {
            if (ind->kind == JVAL_INT) {
                int64_t iv = ind->u.i;
                if (iv < 0) iv = 0;
                if (iv > 32) {
                    exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col, "tojson indent exceeds cap (32)");
                    return NULL;
                }
                opt.has_indent    = true;
                opt.indent_spaces = (int)iv;
            } else if (ind->kind == JVAL_STRING) {
                if (ind->u.str.len > 32u) {
                    exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col, "tojson indent string exceeds cap");
                    return NULL;
                }
                opt.has_indent     = true;
                opt.indent_str     = ind->u.str.s;
                opt.indent_str_len = ind->u.str.len;
            }
        }

        if (kw_sk) opt.sort_keys = jval_is_truthy(kw_sk);

        if (opt.has_indent) {
            opt.item_sep = ",";  opt.item_sep_len = 1u;
            opt.key_sep  = ": "; opt.key_sep_len  = 2u;
        } else {
            opt.item_sep = ", "; opt.item_sep_len = 2u;
            opt.key_sep  = ": "; opt.key_sep_len  = 2u;
        }
        if (kw_sep && kw_sep->kind == JVAL_LIST && kw_sep->u.list.len == 2u &&
            kw_sep->u.list.items[0]->kind == JVAL_STRING &&
            kw_sep->u.list.items[1]->kind == JVAL_STRING) {
            opt.item_sep     = kw_sep->u.list.items[0]->u.str.s;
            opt.item_sep_len = kw_sep->u.list.items[0]->u.str.len;
            opt.key_sep      = kw_sep->u.list.items[1]->u.str.s;
            opt.key_sep_len  = kw_sep->u.list.items[1]->u.str.len;
        }

        JBuf jb;
        jbuf_init(&jb, &ex->pool, ex->limits.max_string_bytes);
        if (!tojson_emit_val(ex, val, &opt, 0, &jb)) {
            if (!ex->failed) {
                exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col, "tojson output exceeds string budget");
            }
            return NULL;
        }
        return jval_str_copy(ex, jb.buf ? jb.buf : "", jb.len);
    }

    if (strcmp(fname, "trim") == 0 || strcmp(fname, "strip") == 0) {
        JBuf sb;
        jbuf_init(&sb, &ex->pool, ex->limits.max_string_bytes);
        if (!jval_format_str(ex, val, &sb, true)) return NULL;
        JVal tmp_sv = { .kind = JVAL_STRING, .u.str = { sb.buf ? sb.buf : "", sb.len } };
        JVal *cval = find_arg(args, n_args, 0, "chars");
        const char *chars = NULL;
        size_t chars_l = 0;
        if (cval && cval->kind == JVAL_STRING) { chars = cval->u.str.s; chars_l = cval->u.str.len; }
        return str_strip_impl(ex, &tmp_sv, chars, chars_l, true, true);
    }

    if (strcmp(fname, "lower") == 0 || strcmp(fname, "upper") == 0 ||
        strcmp(fname, "title") == 0 || strcmp(fname, "capitalize") == 0) {
        JBuf sb;
        jbuf_init(&sb, &ex->pool, ex->limits.max_string_bytes);
        if (!jval_format_str(ex, val, &sb, true)) return NULL;
        JVal *sv = jval_str_copy(ex, sb.buf ? sb.buf : "", sb.len);
        if (!sv) return NULL;
        return eval_method_call(ex, sv, fname, NULL, 0, off, line, col);
    }

    if (strcmp(fname, "string") == 0) {
        JBuf sb;
        jbuf_init(&sb, &ex->pool, ex->limits.max_string_bytes);
        if (!jval_format_str(ex, val, &sb, true)) return NULL;
        return jval_str_copy(ex, sb.buf ? sb.buf : "", sb.len);
    }

    if (strcmp(fname, "bool") == 0) {
        return jval_bool(ex, jval_is_truthy(val));
    }

    if (strcmp(fname, "int") == 0) {
        JVal *def_v = find_arg(args, n_args, 0, "default");
        JVal *base_v = find_arg(args, n_args, 1, "base");
        int64_t def = (def_v && def_v->kind == JVAL_INT) ? def_v->u.i : 0;
        int base = (base_v && base_v->kind == JVAL_INT) ? (int)base_v->u.i : 10;
        if (base != 0 && (base < 2 || base > 36)) base = 10;
        if (!val) return jval_int(ex, def);
        if (val->kind == JVAL_INT)   return val;
        if (val->kind == JVAL_BOOL)  return jval_int(ex, val->u.b ? 1 : 0);
        if (val->kind == JVAL_FLOAT) {
            if (!isfinite(val->u.f) || val->u.f >= 9223372036854775808.0 || val->u.f < -9223372036854775808.0) {
                return jval_int(ex, def);
            }
            return jval_int(ex, (int64_t)val->u.f);
        }
        if (val->kind == JVAL_STRING && val->u.str.len > 0) {
            char *ep = NULL;
            errno = 0;
            long long r = strtoll(val->u.str.s, &ep, base);
            if (errno == 0 && ep != val->u.str.s) {
                while (*ep && is_ascii_ws(*ep)) ep++;
                if (*ep == '\0') return jval_int(ex, (int64_t)r);
            }
        }
        return jval_int(ex, def);
    }

    if (strcmp(fname, "float") == 0) {
        JVal *def_v = find_arg(args, n_args, 0, "default");
        double def = (def_v && jval_is_number(def_v)) ? jval_as_double(def_v) : 0.0;
        if (!val) return jval_float(ex, def);
        if (jval_is_number(val)) return jval_float(ex, jval_as_double(val));
        if (val->kind == JVAL_STRING && val->u.str.len > 0) {
            char *ep = NULL;
            errno = 0;
            double d = strtod(val->u.str.s, &ep);
            if (errno == 0 && isfinite(d) && ep != val->u.str.s) {
                while (*ep && is_ascii_ws(*ep)) ep++;
                if (*ep == '\0') return jval_float(ex, d);
            }
        }
        return jval_float(ex, def);
    }

    if (strcmp(fname, "abs") == 0) {
        if (val && val->kind == JVAL_INT) {
            if (val->u.i == INT64_MIN) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "abs(INT64_MIN) overflow");
                return NULL;
            }
            return jval_int(ex, val->u.i < 0 ? -val->u.i : val->u.i);
        }
        if (val && val->kind == JVAL_FLOAT) return jval_float(ex, fabs(val->u.f));
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "abs filter requires numeric input");
        return NULL;
    }

    if (strcmp(fname, "length") == 0 || strcmp(fname, "count") == 0) {
        if (!val || val->kind == JVAL_UNDEFINED || val->kind == JVAL_NONE) return jval_int(ex, 0);
        if (val->kind == JVAL_STRING) return jval_int(ex, (int64_t)utf8_cp_count(val->u.str.s, val->u.str.len));
        if (val->kind == JVAL_LIST)   return jval_int(ex, (int64_t)val->u.list.len);
        if (val->kind == JVAL_DICT || val->kind == JVAL_NAMESPACE) return jval_int(ex, (int64_t)val->u.dict.len);
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "object has no length()");
        return NULL;
    }

    if (strcmp(fname, "join") == 0) {
        JVal *sep_v = find_arg(args, n_args, 0, "d");
        JVal *attr_v = find_arg(args, n_args, 1, "attribute");
        const char *sep = "";
        size_t sep_l = 0;
        if (sep_v && sep_v->kind == JVAL_STRING) { sep = sep_v->u.str.s; sep_l = sep_v->u.str.len; }
        const char *attr = (attr_v && attr_v->kind == JVAL_STRING) ? attr_v->u.str.s : NULL;
        if (!val || val->kind == JVAL_UNDEFINED) return jval_str_copy(ex, "", 0);
        if (val->kind != JVAL_LIST) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "join filter requires list/sequence");
            return NULL;
        }
        JBuf jb;
        jbuf_init(&jb, &ex->pool, ex->limits.max_string_bytes);
        for (size_t i = 0; i < val->u.list.len; i++) {
            if (i > 0 && !jbuf_append(&jb, sep, sep_l)) {
                exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col, "join exceeded string budget");
                return NULL;
            }
            JVal *item = val->u.list.items[i];
            if (attr) {
                item = eval_attr_lookup(ex, item, attr, off, line, col);
                if (!item) return NULL;
            }
            if (!jval_format_str(ex, item, &jb, true)) return NULL;
        }
        return jval_str_copy(ex, jb.buf ? jb.buf : "", jb.len);
    }

    if (strcmp(fname, "replace") == 0) {
        JBuf sb;
        jbuf_init(&sb, &ex->pool, ex->limits.max_string_bytes);
        if (!jval_format_str(ex, val, &sb, true)) return NULL;
        JVal *sv = jval_str_copy(ex, sb.buf ? sb.buf : "", sb.len);
        if (!sv) return NULL;
        return eval_method_call(ex, sv, "replace", args, n_args, off, line, col);
    }

    if (strcmp(fname, "items") == 0) {
        if (!val || val->kind == JVAL_UNDEFINED) return jval_list_new(ex, 0, false);
        if (val->kind != JVAL_DICT && val->kind != JVAL_NAMESPACE) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "items filter requires mapping");
            return NULL;
        }
        return eval_method_call(ex, val, "items", NULL, 0, off, line, col);
    }

    if (strcmp(fname, "list") == 0) {
        if (!val || val->kind == JVAL_UNDEFINED) return jval_list_new(ex, 0, false);
        if (val->kind == JVAL_LIST) {
            JVal *out = jval_list_new(ex, val->u.list.len, false);
            if (!out) return NULL;
            for (size_t i = 0; i < val->u.list.len; i++) {
                if (!jval_list_push(ex, out, val->u.list.items[i])) return NULL;
            }
            return out;
        }
        if (val->kind == JVAL_DICT || val->kind == JVAL_NAMESPACE) {
            return eval_method_call(ex, val, "keys", NULL, 0, off, line, col);
        }
        if (val->kind == JVAL_STRING) {
            JVal *out = jval_list_new(ex, val->u.str.len, false);
            if (!out) return NULL;
            size_t i = 0;
            while (i < val->u.str.len) {
                uint32_t cp = 0;
                size_t adv = utf8_decode_one(val->u.str.s + i, val->u.str.len - i, &cp);
                JVal *ch = jval_str_copy(ex, val->u.str.s + i, adv);
                if (!ch || !jval_list_push(ex, out, ch)) return NULL;
                i += adv;
                if (!exec_tick(ex, off, line, col)) return NULL;
            }
            return out;
        }
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "list filter requires iterable");
        return NULL;
    }

    if (strcmp(fname, "first") == 0 || strcmp(fname, "last") == 0) {
        bool is_first = (strcmp(fname, "first") == 0);
        if (!val || val->kind == JVAL_UNDEFINED) return jval_undef(ex);
        if (val->kind == JVAL_LIST) {
            if (val->u.list.len == 0) return jval_undef(ex);
            if (val->u.list.is_content_parts && val->u.list.inspected_flag) {
                *val->u.list.inspected_flag = true;
            }
            return val->u.list.items[is_first ? 0u : (val->u.list.len - 1u)];
        }
        if (val->kind == JVAL_STRING) {
            if (val->u.str.len == 0) return jval_undef(ex);
            if (is_first) {
                uint32_t cp = 0;
                size_t adv = utf8_decode_one(val->u.str.s, val->u.str.len, &cp);
                return jval_str_copy(ex, val->u.str.s, adv);
            }
            size_t pos = 0, last_pos = 0, last_adv = 0;
            while (pos < val->u.str.len) {
                uint32_t cp = 0;
                size_t adv = utf8_decode_one(val->u.str.s + pos, val->u.str.len - pos, &cp);
                last_pos = pos; last_adv = adv;
                pos += adv;
            }
            return jval_str_copy(ex, val->u.str.s + last_pos, last_adv);
        }
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "'%s' filter requires sequence", fname);
        return NULL;
    }

    if (strcmp(fname, "reverse") == 0) {
        if (!val || val->kind == JVAL_UNDEFINED) return jval_list_new(ex, 0, false);
        if (val->kind == JVAL_LIST) {
            JVal *out = jval_list_new(ex, val->u.list.len, false);
            if (!out) return NULL;
            for (size_t i = val->u.list.len; i > 0; i--) {
                if (!jval_list_push(ex, out, val->u.list.items[i - 1u])) return NULL;
            }
            return out;
        }
        if (val->kind == JVAL_STRING) {
            JBuf jb;
            jbuf_init(&jb, &ex->pool, ex->limits.max_string_bytes);
            size_t cnt = utf8_cp_count(val->u.str.s, val->u.str.len);
            if (cnt == 0) return jval_str_copy(ex, "", 0);
            size_t *offs = (size_t *)exec_alloc(ex, (cnt + 1u) * sizeof(size_t), off, line, col);
            if (!offs) return NULL;
            size_t pos = 0, idx = 0;
            while (pos < val->u.str.len) {
                offs[idx++] = pos;
                uint32_t cp = 0;
                pos += utf8_decode_one(val->u.str.s + pos, val->u.str.len - pos, &cp);
            }
            offs[idx] = val->u.str.len;
            for (size_t k = idx; k > 0; k--) {
                size_t a = offs[k - 1u], b = offs[k];
                if (!jbuf_append(&jb, val->u.str.s + a, b - a)) {
                    exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col, "reverse exceeded string budget");
                    return NULL;
                }
            }
            return jval_str_copy(ex, jb.buf ? jb.buf : "", jb.len);
        }
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "reverse filter requires list or string");
        return NULL;
    }

    if (strcmp(fname, "selectattr") == 0 || strcmp(fname, "rejectattr") == 0) {
        bool keep_match = (strcmp(fname, "selectattr") == 0);
        JVal *attr_v = find_arg(args, n_args, 0, NULL);
        if (!attr_v || attr_v->kind != JVAL_STRING) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s requires attribute name string", fname);
            return NULL;
        }
        JVal *test_v = find_arg(args, n_args, 1, NULL);
        const char *test_name = NULL;
        if (test_v) {
            if (test_v->kind != JVAL_STRING) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s test name must be string", fname);
                return NULL;
            }
            test_name = test_v->u.str.s;
            if (!is_supported_test(test_name)) {
                exec_fail(ex, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, off, line, col,
                          "unsupported test '%s' in %s", test_name, fname);
                return NULL;
            }
        }
        JVal *targs[4];
        size_t n_targs = 0;
        for (size_t i = 2u; i < count_pos_args(args, n_args) && n_targs < 4u; i++) {
            targs[n_targs++] = find_arg(args, n_args, i, NULL);
        }
        if (!val || val->kind == JVAL_UNDEFINED) return jval_list_new(ex, 0, false);
        if (val->kind != JVAL_LIST) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "%s requires list/iterable", fname);
            return NULL;
        }
        JVal *out = jval_list_new(ex, val->u.list.len, false);
        if (!out) return NULL;
        for (size_t i = 0; i < val->u.list.len; i++) {
            if (!exec_tick(ex, off, line, col)) return NULL;
            JVal *item = val->u.list.items[i];
            JVal *av = eval_attr_lookup(ex, item, attr_v->u.str.s, off, line, col);
            if (!av) return NULL;
            bool m = test_name ? eval_test_val(ex, av, test_name, targs, n_targs, off, line, col)
                               : jval_is_truthy(av);
            if (ex->failed) return NULL;
            if (m == keep_match) {
                if (!jval_list_push(ex, out, item)) return NULL;
            }
        }
        return out;
    }

    if (strcmp(fname, "map") == 0) {
        JVal *attr_v = find_arg(args, n_args, 0, "attribute");
        if (!attr_v || attr_v->kind != JVAL_STRING) {
            exec_fail(ex, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, off, line, col,
                      "map filter supports attribute='<name>'");
            return NULL;
        }
        if (!val || val->kind == JVAL_UNDEFINED) return jval_list_new(ex, 0, false);
        if (val->kind != JVAL_LIST) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "map requires list");
            return NULL;
        }
        JVal *out = jval_list_new(ex, val->u.list.len, false);
        if (!out) return NULL;
        for (size_t i = 0; i < val->u.list.len; i++) {
            if (!exec_tick(ex, off, line, col)) return NULL;
            JVal *av = eval_attr_lookup(ex, val->u.list.items[i], attr_v->u.str.s, off, line, col);
            if (!av || !jval_list_push(ex, out, av)) return NULL;
        }
        return out;
    }

    if (strcmp(fname, "sort") == 0) {
        JVal *rev_v  = find_arg(args, n_args, 0, "reverse");
        JVal *attr_v = find_arg(args, n_args, 2, "attribute");
        bool rev = rev_v ? jval_is_truthy(rev_v) : false;
        const char *attr = (attr_v && attr_v->kind == JVAL_STRING) ? attr_v->u.str.s : NULL;
        if (!val || val->kind == JVAL_UNDEFINED) return jval_list_new(ex, 0, false);
        if (val->kind != JVAL_LIST) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "sort filter requires list");
            return NULL;
        }
        size_t n = val->u.list.len;
        JVal *out = jval_list_new(ex, n, false);
        if (!out) return NULL;
        for (size_t i = 0; i < n; i++) {
            if (!jval_list_push(ex, out, val->u.list.items[i])) return NULL;
        }
        /* Insertion sort (stable, deterministic, ops-budgeted, no global qsort state!) */
        for (size_t i = 1u; i < n; i++) {
            JVal *key_item = out->u.list.items[i];
            JVal *key_cmp  = attr ? eval_attr_lookup(ex, key_item, attr, off, line, col) : key_item;
            if (!key_cmp) return NULL;
            size_t j = i;
            while (j > 0) {
                if (!exec_tick(ex, off, line, col)) return NULL;
                JVal *prev_cmp = attr ? eval_attr_lookup(ex, out->u.list.items[j - 1u], attr, off, line, col)
                                      : out->u.list.items[j - 1u];
                if (!prev_cmp) return NULL;
                bool ok = false;
                int c = jval_compare(ex, prev_cmp, key_cmp, 0, &ok);
                if (!ok) return NULL;
                if (rev ? (c >= 0) : (c <= 0)) break;
                out->u.list.items[j] = out->u.list.items[j - 1u];
                j--;
            }
            out->u.list.items[j] = key_item;
        }
        return out;
    }

    exec_fail(ex, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, off, line, col, "unsupported filter '| %s'", fname);
    return NULL;
}

/* Python exact slice index clamping (supports positive & negative step, UB-free for INT64_MIN!) */
static void clamp_slice(int64_t len, bool has_start, int64_t start,
                        bool has_stop, int64_t stop, int64_t step,
                        int64_t *out_start, int64_t *out_stop, int64_t *out_count) {
    if (step > 0) {
        if (!has_start) start = 0;
        else {
            if (start < 0) start += len;
            if (start < 0) start = 0;
            if (start > len) start = len;
        }
        if (!has_stop) stop = len;
        else {
            if (stop < 0) stop += len;
            if (stop < 0) stop = 0;
            if (stop > len) stop = len;
        }
        *out_start = start;
        *out_stop  = stop;
        if (stop > start) {
            uint64_t diff = (uint64_t)stop - (uint64_t)start;
            *out_count = (int64_t)((diff - 1ULL) / (uint64_t)step + 1ULL);
        } else {
            *out_count = 0;
        }
    } else {
        if (!has_start) start = len - 1;
        else {
            if (start < 0) start += len;
            if (start < -1) start = -1;
            if (start >= len) start = len - 1;
        }
        if (!has_stop) stop = -1;
        else {
            if (stop < 0) stop += len;
            if (stop < -1) stop = -1;
            if (stop >= len) stop = len - 1;
        }
        *out_start = start;
        *out_stop  = stop;
        if (start > stop) {
            uint64_t diff = (uint64_t)start - (uint64_t)stop;
            uint64_t ustep = (step == INT64_MIN) ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)(-step);
            *out_count = (int64_t)((diff - 1ULL) / ustep + 1ULL);
        } else {
            *out_count = 0;
        }
    }
}

/* ============================================================================
 * Expression & Statement Evaluator
 * ============================================================================ */

static JVal *eval_expr(Exec *ex, JScope *sc, const Expr *e);
static void  eval_stmt_list(Exec *ex, JScope *sc, StmtList list);

static JVal *eval_macro_call(Exec *ex, const CompiledMacro *m, const EvalArg *args, size_t n_args,
                             size_t off, uint32_t line, uint32_t col) {
    /* Non-recursive macro guard: immediate DEPTH_EXCEEDED if macro is already active */
    uint32_t mid = m->macro_id;
    bool active = false;
    if (mid < 64u) {
        active = (ex->active_macros_lo & (1ULL << mid)) != 0ULL;
    } else if (mid < ex->active_macros_ext_n) {
        active = ex->active_macros_ext[mid];
    }
    if (active) {
        exec_fail(ex, TRIPI_JINJA_ERR_DEPTH_EXCEEDED, off, line, col,
                  "recursive macro call to '%s()' is forbidden", m->name);
        return NULL;
    }
    if (!exec_enter(ex, off, line, col)) return NULL;

    if (mid < 64u) ex->active_macros_lo |= (1ULL << mid);
    else if (mid < ex->active_macros_ext_n) ex->active_macros_ext[mid] = true;

    JScope mscope = { .parent = ex->global_scope, .head = NULL };
    const Stmt *ms = m->stmt;
    size_t n_pos = count_pos_args(args, n_args);
    if (n_pos > ms->u.macro_s.n_params) {
        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col,
                  "macro '%s()' takes at most %zu positional arguments, got %zu",
                  m->name, ms->u.macro_s.n_params, n_pos);
        goto cleanup;
    }

    for (size_t i = 0; i < ms->u.macro_s.n_params; i++) {
        const MacroParam *mp = &ms->u.macro_s.params[i];
        JVal *pv = find_arg(args, n_args, i, mp->name);
        if (!pv) {
            if (mp->default_expr) {
                pv = eval_expr(ex, ex->global_scope, mp->default_expr);
                if (!pv) goto cleanup;
            } else {
                pv = jval_undef(ex);
                if (!pv) goto cleanup;
            }
        }
        if (!scope_set_local(ex, &mscope, mp->name, pv)) goto cleanup;
    }

    JBuf mbuf;
    jbuf_init(&mbuf, &ex->pool, ex->limits.max_string_bytes);
    JBuf *saved_out = ex->cur_out;
    LoopFlow saved_flow = ex->flow;
    ex->cur_out = &mbuf;
    ex->flow = FLOW_NONE;
    eval_stmt_list(ex, &mscope, ms->u.macro_s.body);
    ex->cur_out = saved_out;
    ex->flow = saved_flow;

cleanup:
    if (mid < 64u) ex->active_macros_lo &= ~(1ULL << mid);
    else if (mid < ex->active_macros_ext_n) ex->active_macros_ext[mid] = false;
    exec_leave(ex);
    if (ex->failed) return NULL;
    return jval_str_copy(ex, mbuf.buf ? mbuf.buf : "", mbuf.len);
}

static JVal *eval_global_call(Exec *ex, const char *fn, const EvalArg *args, size_t n_args,
                              size_t off, uint32_t line, uint32_t col) {
    if (strcmp(fn, "namespace") == 0) {
        JVal *ns = jval_dict_new(ex, JVAL_NAMESPACE, n_args);
        if (!ns) return NULL;
        for (size_t i = 0; i < n_args; i++) {
            if (!args[i].kw) {
                if (args[i].val && args[i].val->kind == JVAL_DICT) {
                    for (size_t k = 0; k < args[i].val->u.dict.len; k++) {
                        const JDictEntry *de = &args[i].val->u.dict.entries[k];
                        if (!jval_dict_set(ex, ns, de->key, de->key_len, de->val)) return NULL;
                    }
                } else {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col,
                              "namespace() positional arg must be mapping");
                    return NULL;
                }
            } else {
                if (!jval_dict_set(ex, ns, args[i].kw, strlen(args[i].kw), args[i].val)) return NULL;
            }
        }
        return ns;
    }

    if (strcmp(fn, "dict") == 0) {
        JVal *d = jval_dict_new(ex, JVAL_DICT, n_args);
        if (!d) return NULL;
        for (size_t i = 0; i < n_args; i++) {
            if (!args[i].kw) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "dict() expects keyword arguments");
                return NULL;
            }
            if (!jval_dict_set(ex, d, args[i].kw, strlen(args[i].kw), args[i].val)) return NULL;
        }
        return d;
    }

    if (strcmp(fn, "strftime_now") == 0) {
        JVal *fmt_v = find_arg(args, n_args, 0, NULL);
        if (!fmt_v || fmt_v->kind != JVAL_STRING) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "strftime_now() expects format string");
            return NULL;
        }
        if (!ex->ctx->has_timestamp) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col,
                      "strftime_now() requires deterministic unix_timestamp_utc in TriPiJinjaContext");
            return NULL;
        }
        ex->strftime_calls++;
        JBuf jb;
        jbuf_init(&jb, &ex->pool, 256u);
        if (!format_utc_strftime(ex->ctx->unix_timestamp_utc, fmt_v->u.str.s, fmt_v->u.str.len, &jb)) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col,
                      "strftime_now() formatted output exceeded 256-byte cap");
            return NULL;
        }
        return jval_str_copy(ex, jb.buf ? jb.buf : "", jb.len);
    }

    if (strcmp(fn, "raise_exception") == 0) {
        JVal *msg_v = find_arg(args, n_args, 0, NULL);
        JBuf jb;
        jbuf_init(&jb, &ex->pool, 256u);
        if (msg_v) (void)jval_format_str(ex, msg_v, &jb, false);
        exec_fail(ex, TRIPI_JINJA_ERR_TEMPLATE_EXCEPTION, off, line, col,
                  "template exception: %s", (jb.buf && jb.len > 0) ? jb.buf : "(no message)");
        return NULL;
    }

    if (strcmp(fn, "range") == 0) {
        size_t np = count_pos_args(args, n_args);
        if (np < 1u || np > 3u) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "range() expects 1 to 3 integer args");
            return NULL;
        }
        int64_t start = 0, stop = 0, step = 1;
        JVal *a0 = find_arg(args, n_args, 0, NULL);
        JVal *a1 = find_arg(args, n_args, 1, NULL);
        JVal *a2 = find_arg(args, n_args, 2, NULL);
        if (!a0 || a0->kind != JVAL_INT ||
            (np >= 2u && (!a1 || a1->kind != JVAL_INT)) ||
            (np == 3u && (!a2 || a2->kind != JVAL_INT))) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "range() arguments must be integers");
            return NULL;
        }
        if (np == 1u) { stop = a0->u.i; }
        else if (np == 2u) { start = a0->u.i; stop = a1->u.i; }
        else { start = a0->u.i; stop = a1->u.i; step = a2->u.i; }
        if (step == 0) {
            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, off, line, col, "range() step cannot be 0");
            return NULL;
        }
        uint64_t count = 0;
        if (step > 0 && stop > start) {
            uint64_t diff = (uint64_t)stop - (uint64_t)start;
            count = (diff - 1ULL) / (uint64_t)step + 1ULL;
        } else if (step < 0 && start > stop) {
            uint64_t diff = (uint64_t)start - (uint64_t)stop;
            uint64_t ustep = (step == INT64_MIN) ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)(-step);
            count = (diff - 1ULL) / ustep + 1ULL;
        }
        if (count > ex->limits.max_loop_iters) {
            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, off, line, col,
                      "range() size (%llu) exceeds max_loop_iters (%llu)",
                      (unsigned long long)count, (unsigned long long)ex->limits.max_loop_iters);
            return NULL;
        }
        JVal *lst = jval_list_new(ex, (size_t)count, false);
        if (!lst) return NULL;
        int64_t cur = start;
        for (uint64_t i = 0; i < count; i++) {
            if (!exec_tick(ex, off, line, col)) return NULL;
            JVal *iv = jval_int(ex, cur);
            if (!iv || !jval_list_push(ex, lst, iv)) return NULL;
            if (i + 1u < count) cur += step;
        }
        return lst;
    }

    for (size_t i = 0; i < ex->tmpl->n_macros; i++) {
        if (strcmp(ex->tmpl->macros[i].name, fn) == 0) {
            return eval_macro_call(ex, &ex->tmpl->macros[i], args, n_args, off, line, col);
        }
    }

    exec_fail(ex, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, off, line, col, "unsupported function '%s()'", fn);
    return NULL;
}

static JVal *eval_expr(Exec *ex, JScope *sc, const Expr *e) {
    if (!e || !exec_tick(ex, e->offset, e->line, e->col)) return NULL;
    if (!exec_enter(ex, e->offset, e->line, e->col)) return NULL;
    JVal *res = NULL;

    switch (e->kind) {
        case EXPR_LITERAL_NONE:   res = jval_none(ex); break;
        case EXPR_LITERAL_BOOL:   res = jval_bool(ex, e->u.bval); break;
        case EXPR_LITERAL_INT:    res = jval_int(ex, e->u.ival); break;
        case EXPR_LITERAL_FLOAT:  res = jval_float(ex, e->u.fval); break;
        case EXPR_LITERAL_STRING: res = jval_str_copy(ex, e->u.sval.s, e->u.sval.len); break;
        case EXPR_VAR: {
            JVal *v = scope_lookup(sc, e->u.var.name);
            res = v ? v : jval_undef(ex);
            break;
        }
        case EXPR_LIST: {
            JVal *lst = jval_list_new(ex, e->u.list.len, e->u.list.is_tuple);
            if (!lst) break;
            for (size_t i = 0; i < e->u.list.len; i++) {
                JVal *it = eval_expr(ex, sc, e->u.list.items[i]);
                if (!it || !jval_list_push(ex, lst, it)) { lst = NULL; break; }
            }
            res = lst;
            break;
        }
        case EXPR_DICT: {
            JVal *d = jval_dict_new(ex, JVAL_DICT, e->u.dict.len);
            if (!d) break;
            for (size_t i = 0; i < e->u.dict.len; i++) {
                JVal *k = eval_expr(ex, sc, e->u.dict.pairs[i].key);
                JVal *v = k ? eval_expr(ex, sc, e->u.dict.pairs[i].val) : NULL;
                if (!k || !v) { d = NULL; break; }
                JBuf kb;
                jbuf_init(&kb, &ex->pool, ex->limits.max_string_bytes);
                if (!jval_format_str(ex, k, &kb, true)) { d = NULL; break; }
                if (!jval_dict_set(ex, d, kb.buf ? kb.buf : "", kb.len, v)) { d = NULL; break; }
            }
            res = d;
            break;
        }
        case EXPR_UNARY: {
            JVal *op = eval_expr(ex, sc, e->u.unary.operand);
            if (!op) break;
            if (e->u.unary.op == UOP_NOT) {
                res = jval_bool(ex, !jval_is_truthy(op));
            } else if (e->u.unary.op == UOP_NEG) {
                if (op->kind == JVAL_INT) {
                    if (op->u.i == INT64_MIN) {
                        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "integer negation overflow");
                    } else {
                        res = jval_int(ex, -op->u.i);
                    }
                } else if (op->kind == JVAL_FLOAT) {
                    res = jval_float(ex, -op->u.f);
                } else if (op->kind == JVAL_BOOL) {
                    res = jval_int(ex, op->u.b ? -1 : 0);
                } else {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "unary '-' requires number");
                }
            } else { /* UOP_POS */
                if (op->kind == JVAL_INT || op->kind == JVAL_FLOAT) res = op;
                else if (op->kind == JVAL_BOOL) res = jval_int(ex, op->u.b ? 1 : 0);
                else exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "unary '+' requires number");
            }
            break;
        }
        case EXPR_BINARY: {
            BinOp op = e->u.bin.op;
            if (op == BOP_OR) {
                JVal *lhs = eval_expr(ex, sc, e->u.bin.lhs);
                if (!lhs) break;
                res = jval_is_truthy(lhs) ? lhs : eval_expr(ex, sc, e->u.bin.rhs);
                break;
            }
            if (op == BOP_AND) {
                JVal *lhs = eval_expr(ex, sc, e->u.bin.lhs);
                if (!lhs) break;
                res = !jval_is_truthy(lhs) ? lhs : eval_expr(ex, sc, e->u.bin.rhs);
                break;
            }
            JVal *lhs = eval_expr(ex, sc, e->u.bin.lhs);
            JVal *rhs = lhs ? eval_expr(ex, sc, e->u.bin.rhs) : NULL;
            if (!lhs || !rhs) break;

            if (op == BOP_CONCAT) {
                JBuf jb;
                jbuf_init(&jb, &ex->pool, ex->limits.max_string_bytes);
                if (!jval_format_str(ex, lhs, &jb, true) || !jval_format_str(ex, rhs, &jb, true)) {
                    if (!ex->failed) {
                        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, e->offset, e->line, e->col,
                                  "string concatenation '~' exceeded string budget");
                    }
                    break;
                }
                res = jval_str_copy(ex, jb.buf ? jb.buf : "", jb.len);
                break;
            }

            if (op == BOP_ADD) {
                if ((lhs->kind == JVAL_STRING && rhs->kind == JVAL_LIST && rhs->u.list.is_content_parts) ||
                    (rhs->kind == JVAL_STRING && lhs->kind == JVAL_LIST && lhs->u.list.is_content_parts)) {
                    exec_fail(ex, TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED, e->offset, e->line, e->col,
                              "template concatenated string with multimodal content list; "
                              "multimodal content parts are not supported by this template");
                    break;
                }
                if (lhs->kind == JVAL_STRING && rhs->kind == JVAL_STRING) {
                    if (lhs->u.str.len > ex->limits.max_string_bytes ||
                        rhs->u.str.len > ex->limits.max_string_bytes - lhs->u.str.len) {
                        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, e->offset, e->line, e->col,
                                  "string '+' concatenation exceeded max_string_bytes");
                        break;
                    }
                    JBuf jb;
                    jbuf_init(&jb, &ex->pool, ex->limits.max_string_bytes);
                    if (!jbuf_append(&jb, lhs->u.str.s, lhs->u.str.len) ||
                        !jbuf_append(&jb, rhs->u.str.s, rhs->u.str.len)) {
                        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, e->offset, e->line, e->col,
                                  "string '+' concatenation exceeded budget");
                        break;
                    }
                    res = jval_str_copy(ex, jb.buf ? jb.buf : "", jb.len);
                } else if (lhs->kind == JVAL_LIST && rhs->kind == JVAL_LIST) {
                    size_t total = lhs->u.list.len + rhs->u.list.len;
                    if (total < lhs->u.list.len) {
                        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, e->offset, e->line, e->col, "list size overflow");
                        break;
                    }
                    JVal *nl = jval_list_new(ex, total, false);
                    if (!nl) break;
                    for (size_t i = 0; i < lhs->u.list.len; i++) {
                        if (!jval_list_push(ex, nl, lhs->u.list.items[i])) { nl = NULL; break; }
                    }
                    for (size_t i = 0; nl && i < rhs->u.list.len; i++) {
                        if (!jval_list_push(ex, nl, rhs->u.list.items[i])) { nl = NULL; break; }
                    }
                    res = nl;
                } else if (jval_is_number(lhs) && jval_is_number(rhs)) {
                    if (lhs->kind == JVAL_FLOAT || rhs->kind == JVAL_FLOAT) {
                        res = jval_float(ex, jval_as_double(lhs) + jval_as_double(rhs));
                    } else {
                        int64_t a = (lhs->kind == JVAL_BOOL) ? (lhs->u.b ? 1 : 0) : lhs->u.i;
                        int64_t b = (rhs->kind == JVAL_BOOL) ? (rhs->u.b ? 1 : 0) : rhs->u.i;
                        int64_t sum = 0;
                        if (__builtin_add_overflow(a, b, &sum)) {
                            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "integer addition overflow");
                        } else {
                            res = jval_int(ex, sum);
                        }
                    }
                } else {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "incompatible types for '+'");
                }
                break;
            }

            if (op == BOP_MUL) {
                /* String repetition s * n or n * s */
                if ((lhs->kind == JVAL_STRING && rhs->kind == JVAL_INT) ||
                    (lhs->kind == JVAL_INT && rhs->kind == JVAL_STRING)) {
                    const JVal *sv = (lhs->kind == JVAL_STRING) ? lhs : rhs;
                    int64_t rep = (lhs->kind == JVAL_INT) ? lhs->u.i : rhs->u.i;
                    if (rep <= 0 || sv->u.str.len == 0) {
                        res = jval_str_copy(ex, "", 0);
                        break;
                    }
                    uint64_t urep = (uint64_t)rep;
                    if (sv->u.str.len > ex->limits.max_string_bytes / urep) {
                        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, e->offset, e->line, e->col,
                                  "string repetition exceeds max_string_bytes");
                        break;
                    }
                    size_t tot = sv->u.str.len * (size_t)urep;
                    char *buf = (char *)exec_alloc(ex, tot + 1u, e->offset, e->line, e->col);
                    if (!buf) break;
                    for (uint64_t i = 0; i < urep; i++) {
                        memcpy(buf + i * sv->u.str.len, sv->u.str.s, sv->u.str.len);
                    }
                    buf[tot] = '\0';
                    JVal *nv = jval_new(ex, JVAL_STRING);
                    if (nv) { nv->u.str.s = buf; nv->u.str.len = tot; }
                    res = nv;
                    break;
                }
                if (jval_is_number(lhs) && jval_is_number(rhs)) {
                    if (lhs->kind == JVAL_FLOAT || rhs->kind == JVAL_FLOAT) {
                        res = jval_float(ex, jval_as_double(lhs) * jval_as_double(rhs));
                    } else {
                        int64_t a = (lhs->kind == JVAL_BOOL) ? (lhs->u.b ? 1 : 0) : lhs->u.i;
                        int64_t b = (rhs->kind == JVAL_BOOL) ? (rhs->u.b ? 1 : 0) : rhs->u.i;
                        int64_t prod = 0;
                        if (__builtin_mul_overflow(a, b, &prod)) {
                            exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "integer multiplication overflow");
                        } else {
                            res = jval_int(ex, prod);
                        }
                    }
                } else {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "incompatible types for '*'");
                }
                break;
            }

            if (!jval_is_number(lhs) || !jval_is_number(rhs)) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "arithmetic operator requires numbers");
                break;
            }

            if (op == BOP_SUB) {
                if (lhs->kind == JVAL_FLOAT || rhs->kind == JVAL_FLOAT) {
                    res = jval_float(ex, jval_as_double(lhs) - jval_as_double(rhs));
                } else {
                    int64_t a = (lhs->kind == JVAL_BOOL) ? (lhs->u.b ? 1 : 0) : lhs->u.i;
                    int64_t b = (rhs->kind == JVAL_BOOL) ? (rhs->u.b ? 1 : 0) : rhs->u.i;
                    int64_t diff = 0;
                    if (__builtin_sub_overflow(a, b, &diff)) {
                        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "integer subtraction overflow");
                    } else {
                        res = jval_int(ex, diff);
                    }
                }
            } else if (op == BOP_DIV) {
                double bd = jval_as_double(rhs);
                if (bd == 0.0) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "division by zero");
                } else {
                    res = jval_float(ex, jval_as_double(lhs) / bd);
                }
            } else if (op == BOP_FLOORDIV || op == BOP_MOD) {
                if (lhs->kind == JVAL_FLOAT || rhs->kind == JVAL_FLOAT) {
                    double ad = jval_as_double(lhs), bd = jval_as_double(rhs);
                    if (bd == 0.0) {
                        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "division by zero");
                    } else if (op == BOP_FLOORDIV) {
                        res = jval_float(ex, floor(ad / bd));
                    } else {
                        double q = floor(ad / bd);
                        res = jval_float(ex, ad - q * bd);
                    }
                } else {
                    int64_t a = (lhs->kind == JVAL_BOOL) ? (lhs->u.b ? 1 : 0) : lhs->u.i;
                    int64_t b = (rhs->kind == JVAL_BOOL) ? (rhs->u.b ? 1 : 0) : rhs->u.i;
                    if (b == 0) {
                        exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "division by zero");
                    } else if (a == INT64_MIN && b == -1) {
                        if (op == BOP_MOD) res = jval_int(ex, 0);
                        else exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "integer division overflow");
                    } else {
                        int64_t q = a / b;
                        int64_t r = a % b;
                        if (r != 0 && ((r < 0) != (b < 0))) {
                            q -= 1;
                            r += b;
                        }
                        res = jval_int(ex, (op == BOP_FLOORDIV) ? q : r);
                    }
                }
            }
            break;
        }
        case EXPR_COMPARE: {
            JVal *left = eval_expr(ex, sc, e->u.cmp.first);
            if (!left) break;
            bool all_ok = true;
            for (size_t i = 0; i < e->u.cmp.n_terms && all_ok; i++) {
                JVal *right = eval_expr(ex, sc, e->u.cmp.terms[i].rhs);
                if (!right) { all_ok = false; break; }
                CmpOp op = e->u.cmp.terms[i].op;
                bool pass = false;
                if (op == CMP_EQ) {
                    pass = jval_equals(ex, left, right, 0);
                } else if (op == CMP_NE) {
                    pass = !jval_equals(ex, left, right, 0);
                } else if (op == CMP_IN || op == CMP_NOT_IN) {
                    JVal *arg1[1] = { right };
                    pass = eval_test_val(ex, left, "in", arg1, 1u, e->offset, e->line, e->col);
                    if (op == CMP_NOT_IN) pass = !pass;
                } else {
                    bool cok = false;
                    int c = jval_compare(ex, left, right, 0, &cok);
                    if (!cok) { all_ok = false; break; }
                    if (op == CMP_LT)      pass = (c < 0);
                    else if (op == CMP_LE) pass = (c <= 0);
                    else if (op == CMP_GT) pass = (c > 0);
                    else if (op == CMP_GE) pass = (c >= 0);
                }
                if (ex->failed) { all_ok = false; break; }
                if (!pass) { all_ok = false; break; }
                left = right;
            }
            if (!ex->failed) res = jval_bool(ex, all_ok);
            break;
        }
        case EXPR_TERNARY: {
            JVal *cond = eval_expr(ex, sc, e->u.ternary.cond);
            if (!cond) break;
            if (jval_is_truthy(cond)) {
                res = eval_expr(ex, sc, e->u.ternary.then_expr);
            } else if (e->u.ternary.else_expr) {
                res = eval_expr(ex, sc, e->u.ternary.else_expr);
            } else {
                res = jval_undef(ex);
            }
            break;
        }
        case EXPR_TEST: {
            JVal *v = eval_expr(ex, sc, e->u.test.expr);
            if (!v) break;
            JVal *targs[8];
            size_t na = e->u.test.n_args;
            if (na > 8u) {
                exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, e->offset, e->line, e->col, "too many test args");
                break;
            }
            for (size_t i = 0; i < na; i++) {
                targs[i] = eval_expr(ex, sc, e->u.test.args[i].expr);
                if (!targs[i]) break;
            }
            if (ex->failed) break;
            bool b = eval_test_val(ex, v, e->u.test.test_name, targs, na, e->offset, e->line, e->col);
            if (!ex->failed) res = jval_bool(ex, e->u.test.negated ? !b : b);
            break;
        }
        case EXPR_ATTR: {
            JVal *obj = eval_expr(ex, sc, e->u.attr.obj);
            if (!obj) break;
            res = eval_attr_lookup(ex, obj, e->u.attr.attr, e->offset, e->line, e->col);
            break;
        }
        case EXPR_SUBSCRIPT: {
            JVal *obj = eval_expr(ex, sc, e->u.sub.obj);
            JVal *idx = obj ? eval_expr(ex, sc, e->u.sub.index) : NULL;
            if (!obj || !idx) break;
            if (obj->kind == JVAL_UNDEFINED) {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "cannot subscript Undefined");
                break;
            }
            if (obj->kind == JVAL_DICT || obj->kind == JVAL_NAMESPACE) {
                if (idx->kind != JVAL_STRING) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "dict subscript key must be string");
                    break;
                }
                JVal *fv = jval_dict_get(obj, idx->u.str.s, idx->u.str.len);
                res = fv ? fv : jval_undef(ex);
            } else if (obj->kind == JVAL_LIST) {
                if (idx->kind != JVAL_INT) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "list index must be integer");
                    break;
                }
                if (obj->u.list.is_content_parts && obj->u.list.inspected_flag) {
                    *obj->u.list.inspected_flag = true;
                }
                int64_t ii = idx->u.i;
                int64_t n = (int64_t)obj->u.list.len;
                if (ii < 0) ii += n;
                if (ii < 0 || ii >= n) {
                    res = jval_undef(ex);
                } else {
                    res = obj->u.list.items[(size_t)ii];
                }
            } else if (obj->kind == JVAL_STRING) {
                if (idx->kind != JVAL_INT) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "string index must be integer");
                    break;
                }
                int64_t n = (int64_t)utf8_cp_count(obj->u.str.s, obj->u.str.len);
                int64_t ii = idx->u.i;
                if (ii < 0) ii += n;
                if (ii < 0 || ii >= n) {
                    res = jval_undef(ex);
                } else {
                    size_t pos = 0;
                    int64_t k = 0;
                    while (pos < obj->u.str.len) {
                        uint32_t cp = 0;
                        size_t adv = utf8_decode_one(obj->u.str.s + pos, obj->u.str.len - pos, &cp);
                        if (k == ii) { res = jval_str_copy(ex, obj->u.str.s + pos, adv); break; }
                        pos += adv; k++;
                    }
                }
            } else {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "object is not subscriptable");
            }
            break;
        }
        case EXPR_SLICE: {
            JVal *obj = eval_expr(ex, sc, e->u.slice.obj);
            if (!obj) break;
            bool has_start = false, has_stop = false;
            int64_t start = 0, stop = 0, step = 1;
            if (e->u.slice.start) {
                JVal *sv = eval_expr(ex, sc, e->u.slice.start);
                if (!sv) break;
                if (sv->kind != JVAL_NONE) {
                    if (sv->kind != JVAL_INT) { exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "slice start must be int"); break; }
                    has_start = true; start = sv->u.i;
                }
            }
            if (e->u.slice.stop) {
                JVal *sv = eval_expr(ex, sc, e->u.slice.stop);
                if (!sv) break;
                if (sv->kind != JVAL_NONE) {
                    if (sv->kind != JVAL_INT) { exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "slice stop must be int"); break; }
                    has_stop = true; stop = sv->u.i;
                }
            }
            if (e->u.slice.step) {
                JVal *sv = eval_expr(ex, sc, e->u.slice.step);
                if (!sv) break;
                if (sv->kind != JVAL_NONE) {
                    if (sv->kind != JVAL_INT) { exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "slice step must be int"); break; }
                    step = sv->u.i;
                    if (step == 0) { exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "slice step cannot be zero"); break; }
                }
            }
            if (obj->kind == JVAL_LIST) {
                if (obj->u.list.is_content_parts && obj->u.list.inspected_flag) {
                    *obj->u.list.inspected_flag = true;
                }
                int64_t s0 = 0, s1 = 0, cnt = 0;
                clamp_slice((int64_t)obj->u.list.len, has_start, start, has_stop, stop, step, &s0, &s1, &cnt);
                JVal *out = jval_list_new(ex, (size_t)cnt, obj->u.list.is_tuple);
                if (!out) break;
                for (int64_t k = 0, idx = s0; k < cnt; k++) {
                    if (!exec_tick(ex, e->offset, e->line, e->col)) { out = NULL; break; }
                    if (!jval_list_push(ex, out, obj->u.list.items[(size_t)idx])) { out = NULL; break; }
                    if (k + 1 < cnt) idx += step;
                }
                res = out;
            } else if (obj->kind == JVAL_STRING) {
                size_t ncp = utf8_cp_count(obj->u.str.s, obj->u.str.len);
                int64_t s0 = 0, s1 = 0, cnt = 0;
                clamp_slice((int64_t)ncp, has_start, start, has_stop, stop, step, &s0, &s1, &cnt);
                if (cnt == 0) { res = jval_str_copy(ex, "", 0); break; }
                size_t *offs = (size_t *)exec_alloc(ex, (ncp + 1u) * sizeof(size_t), e->offset, e->line, e->col);
                if (!offs) break;
                size_t pos = 0, ci = 0;
                while (pos < obj->u.str.len) {
                    offs[ci++] = pos;
                    uint32_t cp = 0;
                    pos += utf8_decode_one(obj->u.str.s + pos, obj->u.str.len - pos, &cp);
                }
                offs[ci] = obj->u.str.len;
                JBuf jb;
                jbuf_init(&jb, &ex->pool, ex->limits.max_string_bytes);
                for (int64_t k = 0, idx = s0; k < cnt; k++) {
                    if (!exec_tick(ex, e->offset, e->line, e->col)) { jb.buf = NULL; break; }
                    size_t a = offs[(size_t)idx], b = offs[(size_t)idx + 1u];
                    if (!jbuf_append(&jb, obj->u.str.s + a, b - a)) {
                        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, e->offset, e->line, e->col, "slice string exceeded budget");
                        jb.buf = NULL; break;
                    }
                    if (k + 1 < cnt) idx += step;
                }
                if (!ex->failed) res = jval_str_copy(ex, jb.buf ? jb.buf : "", jb.len);
            } else {
                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, e->offset, e->line, e->col, "object is not sliceable");
            }
            break;
        }
        case EXPR_CALL: {
            EvalArg *eargs = NULL;
            size_t na = e->u.call.n_args;
            if (na > 0) {
                eargs = (EvalArg *)exec_alloc(ex, na * sizeof(EvalArg), e->offset, e->line, e->col);
                if (!eargs) break;
            }
            if (e->u.call.callee->kind == EXPR_ATTR) {
                JVal *obj = eval_expr(ex, sc, e->u.call.callee->u.attr.obj);
                if (!obj) break;
                for (size_t i = 0; i < na; i++) {
                    eargs[i].kw  = e->u.call.args[i].kw_name;
                    eargs[i].val = eval_expr(ex, sc, e->u.call.args[i].expr);
                    if (!eargs[i].val) break;
                }
                if (!ex->failed) {
                    res = eval_method_call(ex, obj, e->u.call.callee->u.attr.attr,
                                           eargs, na, e->offset, e->line, e->col);
                }
            } else if (e->u.call.callee->kind == EXPR_VAR) {
                for (size_t i = 0; i < na; i++) {
                    eargs[i].kw  = e->u.call.args[i].kw_name;
                    eargs[i].val = eval_expr(ex, sc, e->u.call.args[i].expr);
                    if (!eargs[i].val) break;
                }
                if (!ex->failed) {
                    res = eval_global_call(ex, e->u.call.callee->u.var.name,
                                           eargs, na, e->offset, e->line, e->col);
                }
            } else {
                exec_fail(ex, TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX, e->offset, e->line, e->col,
                          "unsupported call target");
            }
            break;
        }
        case EXPR_FILTER: {
            JVal *v = eval_expr(ex, sc, e->u.filter.expr);
            if (!v) break;
            EvalArg *eargs = NULL;
            size_t na = e->u.filter.n_args;
            if (na > 0) {
                eargs = (EvalArg *)exec_alloc(ex, na * sizeof(EvalArg), e->offset, e->line, e->col);
                if (!eargs) break;
                for (size_t i = 0; i < na; i++) {
                    eargs[i].kw  = e->u.filter.args[i].kw_name;
                    eargs[i].val = eval_expr(ex, sc, e->u.filter.args[i].expr);
                    if (!eargs[i].val) break;
                }
            }
            if (!ex->failed) {
                res = eval_filter(ex, v, e->u.filter.filter_name, eargs, na, e->offset, e->line, e->col);
            }
            break;
        }
    }

    exec_leave(ex);
    return res;
}

static void eval_stmt_list(Exec *ex, JScope *sc, StmtList list) {
    for (size_t i = 0; i < list.len && !ex->failed && ex->flow == FLOW_NONE; i++) {
        const Stmt *st = list.items[i];
        if (!exec_tick(ex, st->offset, st->line, st->col)) return;

        switch (st->kind) {
            case STMT_TEXT:
                if (!jbuf_append(ex->cur_out, st->u.text.s, st->u.text.len)) {
                    exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, st->offset, st->line, st->col,
                              "rendered output exceeded max_output_bytes (%zu)", ex->limits.max_output_bytes);
                    return;
                }
                break;

            case STMT_OUTPUT: {
                JVal *v = eval_expr(ex, sc, st->u.output.expr);
                if (!v || ex->failed) return;
                if (!jval_format_str(ex, v, ex->cur_out, true)) {
                    if (!ex->failed) {
                        exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, st->offset, st->line, st->col,
                                  "rendered output exceeded max_output_bytes (%zu)", ex->limits.max_output_bytes);
                    }
                    return;
                }
                break;
            }

            case STMT_IF: {
                bool matched = false;
                for (size_t b = 0; b < st->u.if_s.n_branches; b++) {
                    JVal *cv = eval_expr(ex, sc, st->u.if_s.branches[b].cond);
                    if (!cv || ex->failed) return;
                    if (jval_is_truthy(cv)) {
                        eval_stmt_list(ex, sc, st->u.if_s.branches[b].body);
                        matched = true;
                        break;
                    }
                }
                if (!matched && !ex->failed && ex->flow == FLOW_NONE) {
                    eval_stmt_list(ex, sc, st->u.if_s.else_body);
                }
                break;
            }

            case STMT_FOR: {
                JVal *iter = eval_expr(ex, sc, st->u.for_s.iter);
                if (!iter || ex->failed) return;
                if (!exec_enter(ex, st->offset, st->line, st->col)) return;

                /* Materialize sequence to iterate */
                JVal *seq = NULL;
                if (iter->kind == JVAL_UNDEFINED || iter->kind == JVAL_NONE) {
                    seq = jval_list_new(ex, 0, false);
                } else if (iter->kind == JVAL_LIST) {
                    if (iter->u.list.is_content_parts && iter->u.list.inspected_flag) {
                        *iter->u.list.inspected_flag = true;
                    }
                    seq = iter;
                } else if (iter->kind == JVAL_DICT || iter->kind == JVAL_NAMESPACE) {
                    seq = eval_method_call(ex, iter, "keys", NULL, 0, st->offset, st->line, st->col);
                } else if (iter->kind == JVAL_STRING) {
                    seq = eval_filter(ex, iter, "list", NULL, 0, st->offset, st->line, st->col);
                } else {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, st->offset, st->line, st->col,
                              "object in 'for' loop is not iterable");
                    exec_leave(ex);
                    return;
                }
                if (!seq || ex->failed) { exec_leave(ex); return; }

                /* Optional loop filter `for x in seq if cond` */
                JVal *filtered = seq;
                if (st->u.for_s.filter_cond) {
                    filtered = jval_list_new(ex, seq->u.list.len, false);
                    if (!filtered) { exec_leave(ex); return; }
                    for (size_t k = 0; k < seq->u.list.len; k++) {
                        JVal *item = seq->u.list.items[k];
                        JScope fsc = { .parent = sc, .head = NULL };
                        if (st->u.for_s.var2) {
                            if (item->kind != JVAL_LIST || item->u.list.len != 2u) {
                                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, st->offset, st->line, st->col,
                                          "cannot unpack item into 2 loop variables");
                                exec_leave(ex);
                                return;
                            }
                            if (!scope_set_local(ex, &fsc, st->u.for_s.var1, item->u.list.items[0]) ||
                                !scope_set_local(ex, &fsc, st->u.for_s.var2, item->u.list.items[1])) {
                                exec_leave(ex); return;
                            }
                        } else {
                            if (!scope_set_local(ex, &fsc, st->u.for_s.var1, item)) {
                                exec_leave(ex); return;
                            }
                        }
                        JVal *cv = eval_expr(ex, &fsc, st->u.for_s.filter_cond);
                        if (!cv || ex->failed) { exec_leave(ex); return; }
                        if (jval_is_truthy(cv)) {
                            if (!jval_list_push(ex, filtered, item)) { exec_leave(ex); return; }
                        }
                    }
                }

                size_t total = filtered->u.list.len;
                if (total == 0) {
                    eval_stmt_list(ex, sc, st->u.for_s.else_body);
                } else {
                    for (size_t k = 0; k < total && !ex->failed; k++) {
                        if (++ex->loop_iters > ex->limits.max_loop_iters) {
                            exec_fail(ex, TRIPI_JINJA_ERR_BUDGET_EXCEEDED, st->offset, st->line, st->col,
                                      "loop iteration budget (%llu) exceeded",
                                      (unsigned long long)ex->limits.max_loop_iters);
                            break;
                        }
                        JScope lsc = { .parent = sc, .head = NULL };
                        JVal *item = filtered->u.list.items[k];
                        if (st->u.for_s.var2) {
                            if (item->kind != JVAL_LIST || item->u.list.len != 2u) {
                                exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, st->offset, st->line, st->col,
                                          "cannot unpack item into 2 loop variables");
                                break;
                            }
                            if (!scope_set_local(ex, &lsc, st->u.for_s.var1, item->u.list.items[0]) ||
                                !scope_set_local(ex, &lsc, st->u.for_s.var2, item->u.list.items[1])) break;
                        } else {
                            if (!scope_set_local(ex, &lsc, st->u.for_s.var1, item)) break;
                        }

                        JVal *loop_v = jval_new(ex, JVAL_LOOP);
                        if (!loop_v) break;
                        loop_v->u.loop.index0   = k;
                        loop_v->u.loop.length   = total;
                        loop_v->u.loop.previtem = (k > 0) ? filtered->u.list.items[k - 1u] : NULL;
                        loop_v->u.loop.nextitem = (k + 1u < total) ? filtered->u.list.items[k + 1u] : NULL;
                        if (!scope_set_local(ex, &lsc, "loop", loop_v)) break;

                        eval_stmt_list(ex, &lsc, st->u.for_s.body);
                        if (ex->flow == FLOW_BREAK) {
                            ex->flow = FLOW_NONE;
                            break;
                        }
                        if (ex->flow == FLOW_CONTINUE) {
                            ex->flow = FLOW_NONE;
                        }
                    }
                }
                exec_leave(ex);
                break;
            }

            case STMT_SET_VAR: {
                JVal *v = eval_expr(ex, sc, st->u.set_var.expr);
                if (!v || ex->failed) return;
                if (!scope_set_local(ex, sc, st->u.set_var.name, v)) return;
                break;
            }

            case STMT_SET_ATTR: {
                JVal *ns = scope_lookup(sc, st->u.set_attr.obj_name);
                if (!ns || ns->kind != JVAL_NAMESPACE) {
                    exec_fail(ex, TRIPI_JINJA_ERR_RUNTIME, st->offset, st->line, st->col,
                              "cannot assign attribute '.%s' on non-namespace '%s'",
                              st->u.set_attr.attr_name, st->u.set_attr.obj_name);
                    return;
                }
                JVal *v = eval_expr(ex, sc, st->u.set_attr.expr);
                if (!v || ex->failed) return;
                if (!jval_dict_set(ex, ns, st->u.set_attr.attr_name, strlen(st->u.set_attr.attr_name), v)) return;
                break;
            }

            case STMT_SET_BLOCK: {
                if (!exec_enter(ex, st->offset, st->line, st->col)) return;
                JBuf bbuf;
                jbuf_init(&bbuf, &ex->pool, ex->limits.max_string_bytes);
                JBuf *saved_out = ex->cur_out;
                ex->cur_out = &bbuf;
                eval_stmt_list(ex, sc, st->u.set_block.body);
                ex->cur_out = saved_out;
                exec_leave(ex);
                if (ex->failed) return;
                JVal *sv = jval_str_copy(ex, bbuf.buf ? bbuf.buf : "", bbuf.len);
                if (!sv || !scope_set_local(ex, sc, st->u.set_block.name, sv)) return;
                break;
            }

            case STMT_MACRO:
                /* Registered at compile time; no runtime output at definition site */
                break;

            case STMT_BREAK:
                ex->flow = FLOW_BREAK;
                return;

            case STMT_CONTINUE:
                ex->flow = FLOW_CONTINUE;
                return;
        }
    }
}

/* ============================================================================
 * Public Render Entry Points
 * ============================================================================ */

TriPiJinjaStatus tripi_jinja_render(
    const TriPiJinjaTemplate *tmpl,
    const TriPiJinjaContext *ctx,
    const TriPiJinjaLimits *limits_opt,
    TriPiJinjaRenderResult *out,
    TriPiJinjaError *err_opt
) {
    jerr_clear(err_opt);
    if (out) memset(out, 0, sizeof(*out));
    if (!tmpl || !ctx || !out) {
        return jerr_set(err_opt, TRIPI_JINJA_ERR_INVALID_ARG, 0, 0, 0, "null argument to tripi_jinja_render");
    }

    TriPiJinjaLimits lim = resolve_limits(limits_opt);
    Exec ex;
    memset(&ex, 0, sizeof(ex));
    ex.tmpl   = tmpl;
    ex.ctx    = ctx;
    ex.limits = lim;
    ex.err    = err_opt;
    tripi_siphash24_random_key(&ex.sip_k0, &ex.sip_k1);
    jpool_init(&ex.pool, lim.max_exec_mem_bytes);

    if (tmpl->n_macros > 64u) {
        ex.active_macros_ext = (bool *)exec_alloc(&ex, tmpl->n_macros * sizeof(bool), 0, 0, 0);
        ex.active_macros_ext_n = tmpl->n_macros;
        if (!ex.active_macros_ext) goto done;
    }

    JScope gscope = { .parent = NULL, .head = NULL };
    ex.global_scope = &gscope;

    TrackedMmNode *mm_head = NULL;

    /* 1. Build `messages` list */
    JVal *msgs_val = NULL;
    if (ctx->messages_json) {
        if (ctx->messages_json->type != TRIPI_JSON_ARRAY) {
            exec_fail(&ex, TRIPI_JINJA_ERR_INVALID_ARG, 0, 0, 0, "messages_json must be a JSON array");
            goto done;
        }
        msgs_val = jval_list_new(&ex, ctx->messages_json->v.arr.len, false);
        if (!msgs_val) goto done;
        for (size_t i = 0; i < ctx->messages_json->v.arr.len; i++) {
            JVal *m = jval_from_message_json(&ex, ctx->messages_json->v.arr.items[i], 0, &mm_head);
            if (!m || !jval_list_push(&ex, msgs_val, m)) goto done;
        }
    } else if (ctx->messages && ctx->n_messages > 0) {
        msgs_val = jval_list_new(&ex, ctx->n_messages, false);
        if (!msgs_val) goto done;
        for (size_t i = 0; i < ctx->n_messages; i++) {
            const TriPiJinjaMessage *cm = &ctx->messages[i];
            JVal *d = jval_dict_new(&ex, JVAL_DICT, 6u);
            if (!d) goto done;
            JVal *rv = jval_str_copy(&ex, cm->role ? cm->role : "user", cm->role ? strlen(cm->role) : 4u);
            if (!rv || !jval_dict_set(&ex, d, "role", 4u, rv)) goto done;

            JVal *cv = NULL;
            if (cm->content_json) {
                cv = jval_from_json_content(&ex, cm->content_json, 0, &mm_head);
            } else if (cm->content) {
                cv = jval_str_copy(&ex, cm->content, strlen(cm->content));
            } else {
                cv = jval_none(&ex);
            }
            if (!cv || !jval_dict_set(&ex, d, "content", 7u, cv)) goto done;

            if (cm->tool_calls_json && cm->tool_calls_json->type == TRIPI_JSON_ARRAY) {
                JVal *tcs = jval_list_new(&ex, cm->tool_calls_json->v.arr.len, false);
                if (!tcs) goto done;
                for (size_t ti = 0; ti < cm->tool_calls_json->v.arr.len; ti++) {
                    JVal *tc = jval_from_tool_call_json(&ex, cm->tool_calls_json->v.arr.items[ti], 0);
                    if (!tc || !jval_list_push(&ex, tcs, tc)) goto done;
                }
                if (!jval_dict_set(&ex, d, "tool_calls", 10u, tcs)) goto done;
            }
            if (cm->tool_call_id) {
                JVal *v = jval_str_copy(&ex, cm->tool_call_id, strlen(cm->tool_call_id));
                if (!v || !jval_dict_set(&ex, d, "tool_call_id", 12u, v)) goto done;
            }
            if (cm->name) {
                JVal *v = jval_str_copy(&ex, cm->name, strlen(cm->name));
                if (!v || !jval_dict_set(&ex, d, "name", 4u, v)) goto done;
            }
            if (cm->reasoning_content) {
                JVal *v = jval_str_copy(&ex, cm->reasoning_content, strlen(cm->reasoning_content));
                if (!v || !jval_dict_set(&ex, d, "reasoning_content", 17u, v)) goto done;
            }
            if (!jval_list_push(&ex, msgs_val, d)) goto done;
        }
    } else {
        msgs_val = jval_list_new(&ex, 0, false);
        if (!msgs_val) goto done;
    }
    if (!scope_set_local(&ex, &gscope, "messages", msgs_val)) goto done;

    /* 2. Populate `tools`, `tool_choice`, special tokens, flags, extra_vars */
    if (ctx->tools_json && ctx->tools_json->type != TRIPI_JSON_NULL) {
        JVal *tv = jval_from_json(&ex, ctx->tools_json, 0);
        if (!tv || !scope_set_local(&ex, &gscope, "tools", tv)) goto done;
    }
    if (ctx->tool_choice_json && ctx->tool_choice_json->type != TRIPI_JSON_NULL) {
        JVal *tcv = jval_from_json(&ex, ctx->tool_choice_json, 0);
        if (!tcv || !scope_set_local(&ex, &gscope, "tool_choice", tcv)) goto done;
    }
    {
        JVal *agp = jval_bool(&ex, ctx->add_generation_prompt);
        if (!agp || !scope_set_local(&ex, &gscope, "add_generation_prompt", agp)) goto done;
    }
    if (ctx->bos_token) {
        JVal *bv = jval_str_copy(&ex, ctx->bos_token, strlen(ctx->bos_token));
        if (!bv || !scope_set_local(&ex, &gscope, "bos_token", bv)) goto done;
    }
    if (ctx->eos_token) {
        JVal *ev = jval_str_copy(&ex, ctx->eos_token, strlen(ctx->eos_token));
        if (!ev || !scope_set_local(&ex, &gscope, "eos_token", ev)) goto done;
    }
    if (ctx->enable_thinking >= 0) {
        JVal *et = jval_bool(&ex, ctx->enable_thinking != 0);
        if (!et || !scope_set_local(&ex, &gscope, "enable_thinking", et)) goto done;
    }
    if (ctx->extra_vars_json && ctx->extra_vars_json->type == TRIPI_JSON_OBJECT) {
        for (size_t i = 0; i < ctx->extra_vars_json->v.obj.len; i++) {
            if (!exec_tick(&ex, 0, 0, 0)) goto done;
            const char *k = ctx->extra_vars_json->v.obj.keys[i];
            if (!k || !k[0] || is_dunder_name(k)) continue;
            if (strcmp(k, "messages") == 0) continue; /* never override structured messages */
            JVal *ev = jval_from_json(&ex, ctx->extra_vars_json->v.obj.vals[i], 0);
            if (!ev || !scope_set_local(&ex, &gscope, k, ev)) goto done;
        }
    }

    /* 3. Execute compiled AST into bounded output buffer */
    JBuf out_buf;
    jbuf_init(&out_buf, &ex.pool, lim.max_output_bytes);
    ex.cur_out = &out_buf;

    eval_stmt_list(&ex, &gscope, tmpl->root);
    if (ex.failed) goto done;

    /* 4. Post-render multimodal audit: reject if non-text media was silently dropped */
    uint32_t mm_rendered = 0;
    for (TrackedMmNode *nd = mm_head; nd; nd = nd->next) {
        if (nd->has_non_text_media) {
            if (!nd->inspected) {
                exec_fail(&ex, TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED, 0, 0, 0,
                          "template ignored multimodal content part list without iterating media parts; "
                          "multimodal rendering is not supported by this template");
                goto done;
            }
            mm_rendered++;
        }
    }

    /* 5. Copy final rendered string to caller-owned heap buffer */
    size_t final_len = out_buf.len;
    char *final_s = (char *)malloc(final_len + 1u);
    if (!final_s) {
        exec_fail(&ex, TRIPI_JINJA_ERR_OOM, 0, 0, 0, "OOM allocating final rendered prompt");
        goto done;
    }
    if (final_len > 0 && out_buf.buf) memcpy(final_s, out_buf.buf, final_len);
    final_s[final_len] = '\0';

    out->output                          = final_s;
    out->output_len                      = final_len;
    out->stats.ops_used                  = ex.ops;
    out->stats.loop_iters_used           = ex.loop_iters;
    out->stats.exec_mem_bytes            = ex.pool.used_bytes;
    out->stats.max_depth_seen            = ex.max_depth_seen;
    out->stats.output_bytes              = final_len;
    out->stats.multimodal_parts_seen     = ex.mm_parts_seen;
    out->stats.multimodal_parts_rendered = mm_rendered;
    out->stats.strftime_calls            = ex.strftime_calls;

done: {
    TriPiJinjaStatus rc = ex.failed ? ex.fail_code : TRIPI_JINJA_OK;
    jpool_destroy(&ex.pool);
    return rc;
}
}

TriPiJinjaStatus tripi_jinja_compile_and_render(
    const char *source,
    size_t source_len,
    const TriPiJinjaContext *ctx,
    const TriPiJinjaLimits *limits_opt,
    TriPiJinjaRenderResult *out,
    TriPiJinjaError *err_opt
) {
    TriPiJinjaTemplate *tmpl = NULL;
    TriPiJinjaStatus rc = tripi_jinja_compile(source, source_len, limits_opt, &tmpl, err_opt);
    if (rc != TRIPI_JINJA_OK) return rc;
    rc = tripi_jinja_render(tmpl, ctx, limits_opt, out, err_opt);
    tripi_jinja_template_free(tmpl);
    return rc;
}

/* ============================================================================
 * Cache Identity Digest (SHA-256 for E2 v2 Prefix-Cache Keying)
 * ============================================================================ */

static void sha_u64_le(TriPiSha256 *h, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    tripi_sha256_update(h, b, 8u);
}

static void sha_tag(TriPiSha256 *h, uint8_t tag) {
    tripi_sha256_update(h, &tag, 1u);
}

static void sha_lp_bytes(TriPiSha256 *h, const char *s, size_t n) {
    sha_u64_le(h, (uint64_t)n);
    if (n > 0 && s) tripi_sha256_update(h, s, n);
}

static void sha_opt_cstr(TriPiSha256 *h, const char *s) {
    if (!s) {
        sha_tag(h, 0u);
    } else {
        sha_tag(h, 1u);
        sha_lp_bytes(h, s, strlen(s));
    }
}

static void sha_canonical_source(TriPiSha256 *h, const char *src, size_t len) {
    /* Stream canonical LF-normalized source without allocating */
    size_t norm_len = 0;
    for (size_t i = 0; i < len; i++) {
        if (src[i] == '\r' && i + 1u < len && src[i + 1u] == '\n') i++;
        norm_len++;
    }
    bool strip_trailing_nl = false;
    if (len > 0 && (src[len - 1u] == '\n' || src[len - 1u] == '\r')) {
        strip_trailing_nl = true;
        if (norm_len > 0) norm_len--;
    }
    sha_u64_le(h, (uint64_t)norm_len);

    char chunk[256];
    size_t clen = 0;
    size_t emitted = 0;
    for (size_t i = 0; i < len && emitted < norm_len; i++) {
        char c = src[i];
        if (c == '\r') {
            c = '\n';
            if (i + 1u < len && src[i + 1u] == '\n') i++;
        }
        chunk[clen++] = c;
        emitted++;
        if (clen == sizeof(chunk)) {
            tripi_sha256_update(h, chunk, clen);
            clen = 0;
        }
    }
    if (clen > 0) tripi_sha256_update(h, chunk, clen);
    (void)strip_trailing_nl;
}

typedef struct {
    const char      *key;
    const TriPiJson *val;
    size_t           orig_idx;
} CanonObjEntry;

static int cmp_canon_obj_entry(const void *pa, const void *pb) {
    const CanonObjEntry *a = (const CanonObjEntry *)pa;
    const CanonObjEntry *b = (const CanonObjEntry *)pb;
    int c = strcmp(a->key, b->key);
    if (c != 0) return c;
    return (a->orig_idx < b->orig_idx) ? -1 : ((a->orig_idx > b->orig_idx) ? 1 : 0);
}

static TriPiJinjaStatus sha_json_canonical(TriPiSha256 *h, const TriPiJson *j, int depth) {
    if (!j) {
        sha_tag(h, '0');
        return TRIPI_JINJA_OK;
    }
    if (depth > 64) {
        return TRIPI_JINJA_ERR_DEPTH_EXCEEDED;
    }
    switch (j->type) {
        case TRIPI_JSON_NULL:
            sha_tag(h, 'N');
            return TRIPI_JINJA_OK;
        case TRIPI_JSON_BOOL:
            sha_tag(h, j->v.b ? 'T' : 'F');
            return TRIPI_JINJA_OK;
        case TRIPI_JSON_NUMBER:
            if (j->num_flags & TRIPI_JSON_NUM_HAS_INT64) {
                sha_tag(h, 'I');
                sha_u64_le(h, (uint64_t)j->num_exact.i64);
            } else if (j->num_flags & TRIPI_JSON_NUM_HAS_UINT64) {
                sha_tag(h, 'U');
                sha_u64_le(h, j->num_exact.u64);
            } else {
                sha_tag(h, 'D');
                uint64_t bits = 0;
                double d = (j->v.num == 0.0) ? 0.0 : j->v.num;
                memcpy(&bits, &d, sizeof(bits));
                sha_u64_le(h, bits);
            }
            return TRIPI_JINJA_OK;
        case TRIPI_JSON_STRING:
            sha_tag(h, 'S');
            sha_lp_bytes(h, j->v.str.s ? j->v.str.s : "", j->v.str.len);
            return TRIPI_JINJA_OK;
        case TRIPI_JSON_ARRAY:
            sha_tag(h, 'A');
            sha_u64_le(h, (uint64_t)j->v.arr.len);
            for (size_t i = 0; i < j->v.arr.len; i++) {
                TriPiJinjaStatus rc = sha_json_canonical(h, j->v.arr.items[i], depth + 1);
                if (rc != TRIPI_JINJA_OK) return rc;
            }
            return TRIPI_JINJA_OK;
        case TRIPI_JSON_OBJECT: {
            size_t n = j->v.obj.len;
            sha_tag(h, 'O');
            sha_u64_le(h, (uint64_t)n);
            if (n == 0u) return TRIPI_JINJA_OK;
            CanonObjEntry stack_entries[32];
            CanonObjEntry *entries = stack_entries;
            if (n > 32u) {
                if (n > SIZE_MAX / sizeof(CanonObjEntry)) return TRIPI_JINJA_ERR_OOM;
                entries = (CanonObjEntry *)malloc(n * sizeof(CanonObjEntry));
                if (!entries) return TRIPI_JINJA_ERR_OOM;
            }
            for (size_t i = 0; i < n; i++) {
                entries[i].key      = j->v.obj.keys[i] ? j->v.obj.keys[i] : "";
                entries[i].val      = j->v.obj.vals[i];
                entries[i].orig_idx = i;
            }
            if (n > 1u) {
                qsort(entries, n, sizeof(CanonObjEntry), cmp_canon_obj_entry);
            }
            TriPiJinjaStatus rc = TRIPI_JINJA_OK;
            for (size_t i = 0; i < n; i++) {
                sha_lp_bytes(h, entries[i].key, strlen(entries[i].key));
                rc = sha_json_canonical(h, entries[i].val, depth + 1);
                if (rc != TRIPI_JINJA_OK) break;
            }
            if (entries != stack_entries) free(entries);
            return rc;
        }
    }
    return TRIPI_JINJA_OK;
}

static bool source_mentions_strftime(const char *s, size_t len) {
    const char *needle = "strftime_now";
    size_t nlen = 12u;
    if (!s || len < nlen) return false;
    return memmem(s, len, needle, nlen) != NULL;
}

TriPiJinjaStatus tripi_jinja_compute_digest(
    const char *template_source,
    size_t template_len,
    const TriPiJinjaDigestOptions *opts,
    char out_hex[TRIPI_JINJA_DIGEST_HEX],
    char *out_renderer_id,
    size_t out_renderer_id_cap
) {
    if (!out_hex) return TRIPI_JINJA_ERR_INVALID_ARG;
    out_hex[0] = '\0';
    if (out_renderer_id && out_renderer_id_cap > 0) out_renderer_id[0] = '\0';
    if (!template_source || template_len == 0) return TRIPI_JINJA_ERR_MISSING_TEMPLATE;

    TriPiJinjaDigestOptions def;
    if (!opts) {
        tripi_jinja_digest_options_init(&def);
        opts = &def;
    }

    TriPiSha256 h;
    tripi_sha256_init(&h);
    sha_lp_bytes(&h, "TRIPI_JINJA_CACHE_DIGEST", 24u);
    sha_lp_bytes(&h, TRIPI_JINJA_DIALECT_VERSION, strlen(TRIPI_JINJA_DIALECT_VERSION));
    sha_canonical_source(&h, template_source, template_len);
    sha_opt_cstr(&h, opts->bos_token);
    sha_opt_cstr(&h, opts->eos_token);
    sha_tag(&h, (uint8_t)(opts->enable_thinking < 0 ? 2u : (opts->enable_thinking ? 1u : 0u)));
    sha_tag(&h, (uint8_t)(opts->add_generation_prompt ? 1u : 0u));

    TriPiJinjaStatus rc = sha_json_canonical(&h, opts->tools_json, 0);
    if (rc != TRIPI_JINJA_OK) return rc;
    rc = sha_json_canonical(&h, opts->tool_choice_json, 0);
    if (rc != TRIPI_JINJA_OK) return rc;

    bool hash_ts = opts->has_timestamp &&
                   (opts->include_timestamp || source_mentions_strftime(template_source, template_len));
    sha_tag(&h, (uint8_t)(hash_ts ? 1u : 0u));
    if (hash_ts) {
        sha_u64_le(&h, (uint64_t)opts->unix_timestamp_utc);
    }

    rc = sha_json_canonical(&h, opts->extra_vars_json, 0);
    if (rc != TRIPI_JINJA_OK) return rc;

    uint8_t raw[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&h, raw);
    tripi_sha256_hex(raw, out_hex);

    if (out_renderer_id && out_renderer_id_cap > 0) {
        snprintf(out_renderer_id, out_renderer_id_cap, "jinja:%.32s", out_hex);
    }
    return TRIPI_JINJA_OK;
}
