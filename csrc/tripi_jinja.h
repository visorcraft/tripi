/*
 * tripi_jinja.h - Bounded Pure-C11 Jinja2 Subset Interpreter for HuggingFace
 *                 Transformers Chat Templates (Wave 5 / P3).
 *
 * Design invariants:
 *   1. ZERO I/O, ZERO filesystem/env/process/clock/network access, ZERO abort()/exit().
 *   2. Preserves the raw embedded `tokenizer.chat_template` source strictly distinct
 *      from any detected built-in template identifier (e.g. "qwen35", "llama3").
 *   3. Validates and executes ONLY a documented, strictly bounded HuggingFace
 *      Transformers chat-template dialect (`tripi-jinja-v1`). Unknown tags, filters,
 *      tests, methods, globals, and dunder (`__*`) attribute accesses are rejected
 *      explicitly with TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX.
 *   4. Caps source bytes, AST nodes, compile/exec memory, total evaluation operations,
 *      loop iterations, nesting/macro recursion depth, string length, and output bytes.
 *   5. Explicit `--template jinja` opt-in; deprecated `--jinja` stays on built-in
 *      rendering with a compatibility deprecation notice during migration.
 *   6. Multimodal content part lists are preserved for multimodal-aware templates and
 *      fail explicitly with TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED when passed to a
 *      string-only template instead of corrupting or silently dropping media.
 *   7. `tripi_jinja_compute_digest()` produces a deterministic SHA-256 cache key over
 *      canonical template source + rendering options for E2 v2 prefix-cache keying.
 */
#ifndef TRIPI_JINJA_H
#define TRIPI_JINJA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_json.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_JINJA_DIALECT_VERSION "tripi-jinja-v1"
#define TRIPI_JINJA_DIGEST_HEX      TRIPI_SHA256_HEX /* 64 hex chars + NUL */

/* Default hard security & resource bounds */
#define TRIPI_JINJA_DEFAULT_MAX_SOURCE_BYTES      (128u * 1024u)
#define TRIPI_JINJA_DEFAULT_MAX_AST_NODES         8192u
#define TRIPI_JINJA_DEFAULT_MAX_COMPILE_MEM_BYTES (2u * 1024u * 1024u)
#define TRIPI_JINJA_DEFAULT_MAX_EXEC_MEM_BYTES    (8u * 1024u * 1024u)
#define TRIPI_JINJA_DEFAULT_MAX_OPS               200000u
#define TRIPI_JINJA_DEFAULT_MAX_LOOP_ITERS        10000u
#define TRIPI_JINJA_DEFAULT_MAX_NESTING_DEPTH     32u
#define TRIPI_JINJA_DEFAULT_MAX_OUTPUT_BYTES      (1u * 1024u * 1024u)
#define TRIPI_JINJA_DEFAULT_MAX_MACROS            32u
#define TRIPI_JINJA_DEFAULT_MAX_STRING_BYTES      (512u * 1024u)

/* ============================================================================
 * Structured Status Codes & Diagnostics
 * ============================================================================ */

typedef enum {
    TRIPI_JINJA_OK                         = 0,
    TRIPI_JINJA_ERR_INVALID_ARG            = 1,
    TRIPI_JINJA_ERR_MISSING_TEMPLATE       = 2,
    TRIPI_JINJA_ERR_SYNTAX                 = 3,
    TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX     = 4,
    TRIPI_JINJA_ERR_DEPTH_EXCEEDED         = 5,
    TRIPI_JINJA_ERR_BUDGET_EXCEEDED        = 6,
    TRIPI_JINJA_ERR_RUNTIME                = 7,
    TRIPI_JINJA_ERR_TEMPLATE_EXCEPTION     = 8,
    TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED = 9,
    TRIPI_JINJA_ERR_OOM                    = 10,
} TriPiJinjaStatus;

typedef struct {
    TriPiJinjaStatus code;
    size_t           offset; /* 0-based byte offset in source when applicable */
    uint32_t         line;   /* 1-based line number (0 if N/A) */
    uint32_t         col;    /* 1-based column number (0 if N/A) */
    char             message[256];
} TriPiJinjaError;

const char *tripi_jinja_status_name(TriPiJinjaStatus st);

/* ============================================================================
 * Raw Template Source Preservation (Distinct from Detected Template Name)
 * ============================================================================ */

typedef enum {
    TRIPI_JINJA_SRC_NONE             = 0,
    TRIPI_JINJA_SRC_GGUF_METADATA    = 1, /* raw GGUF `tokenizer.chat_template` */
    TRIPI_JINJA_SRC_TOKENIZER_CONFIG = 2, /* HF `tokenizer_config.json` `chat_template` */
    TRIPI_JINJA_SRC_EXPLICIT_STRING  = 3, /* explicit caller-supplied template string */
} TriPiJinjaSourceOrigin;

typedef struct {
    TriPiJinjaSourceOrigin origin;
    char                  *source;            /* owned raw template source (NULL if absent) */
    size_t                 source_len;
    char                   detected_name[64]; /* distinct built-in template ID (e.g. "qwen35") */
    char                   variant_name[64];  /* optional named variant (e.g. "default") */
} TriPiJinjaTemplateSource;

void tripi_jinja_source_init(TriPiJinjaTemplateSource *src);
void tripi_jinja_source_free(TriPiJinjaTemplateSource *src);

/* Store raw `tokenizer.chat_template` source distinctly from `detected_name`. */
TriPiJinjaStatus tripi_jinja_source_set(
    TriPiJinjaTemplateSource *src,
    TriPiJinjaSourceOrigin origin,
    const char *raw_source,
    size_t raw_len,
    const char *detected_name,
    const char *variant_name,
    TriPiJinjaError *err
);

/* Extract `chat_template` from a parsed HF `tokenizer_config.json` object
 * (supports both plain string and list-of-named-template entries). */
TriPiJinjaStatus tripi_jinja_source_from_tokenizer_config(
    TriPiJinjaTemplateSource *src,
    const TriPiJson *tokenizer_config_json,
    const char *detected_name,
    const char *preferred_variant,
    TriPiJinjaError *err
);

bool tripi_jinja_source_has_template(const TriPiJinjaTemplateSource *src);

/* ============================================================================
 * Explicit Mode Selection Helper (`--template jinja` vs Deprecated `--jinja`)
 * ============================================================================ */

typedef enum {
    TRIPI_TEMPLATE_MODE_BUILTIN = 0, /* existing built-in renderer (default, unchanged) */
    TRIPI_TEMPLATE_MODE_JINJA   = 1, /* explicit `--template jinja` embedded interpreter */
} TriPiTemplateMode;

typedef struct {
    TriPiTemplateMode mode;
    bool              legacy_jinja_flag_seen;
    bool              deprecation_notice_needed;
    char              effective_template[64]; /* "jinja" or built-in template name */
    char              notice[256];            /* compatibility deprecation notice when --jinja passed */
} TriPiTemplateModeResolution;

/* Resolve CLI/server template mode:
 *  - Default (template_arg == NULL, legacy_jinja_flag == false) -> BUILTIN.
 *  - Legacy `--jinja` without `--template jinja` -> BUILTIN + deprecation notice
 *    (preserves compatibility during documented migration window).
 *  - Explicit `--template jinja` -> JINJA; if `embedded_src` is non-NULL and has no
 *    template source, fails explicitly with TRIPI_JINJA_ERR_MISSING_TEMPLATE.
 */
TriPiJinjaStatus tripi_jinja_resolve_template_mode(
    const char *template_arg,
    bool legacy_jinja_flag,
    const TriPiJinjaTemplateSource *embedded_src,
    TriPiTemplateModeResolution *out,
    TriPiJinjaError *err
);

/* ============================================================================
 * Resource Bounds, Compilation, Context & Rendering
 * ============================================================================ */

typedef struct {
    size_t   max_source_bytes;
    size_t   max_ast_nodes;
    size_t   max_compile_mem_bytes;
    size_t   max_exec_mem_bytes;
    uint64_t max_ops;
    uint64_t max_loop_iters;
    uint32_t max_nesting_depth;
    size_t   max_output_bytes;
    uint32_t max_macros;
    size_t   max_string_bytes;
} TriPiJinjaLimits;

void tripi_jinja_limits_default(TriPiJinjaLimits *limits);

typedef struct TriPiJinjaTemplate TriPiJinjaTemplate;

/* Compile and validate a Jinja2 chat template against the supported dialect.
 * Returned TriPiJinjaTemplate is immutable and safe for concurrent renders. */
TriPiJinjaStatus tripi_jinja_compile(
    const char *source,
    size_t source_len,
    const TriPiJinjaLimits *limits_opt,
    TriPiJinjaTemplate **out_tmpl,
    TriPiJinjaError *err_opt
);

void   tripi_jinja_template_free(TriPiJinjaTemplate *tmpl);
bool   tripi_jinja_template_uses_strftime(const TriPiJinjaTemplate *tmpl);
size_t tripi_jinja_template_ast_nodes(const TriPiJinjaTemplate *tmpl);
size_t tripi_jinja_template_compile_bytes(const TriPiJinjaTemplate *tmpl);

/* Optional C message descriptor (used when TriPiJinjaContext.messages_json == NULL) */
typedef struct {
    const char      *role;
    const char      *content;           /* string content (NULL if using content_json) */
    const TriPiJson *content_json;      /* optional structured multimodal content list/string */
    const TriPiJson *tool_calls_json;   /* optional JSON array of OpenAI/HF tool calls */
    const char      *tool_call_id;      /* optional tool_call_id */
    const char      *name;              /* optional message/tool name */
    const char      *reasoning_content; /* optional reasoning/thinking content */
} TriPiJinjaMessage;

typedef struct {
    /* Primary structured messages input (OpenAI/HF JSON array) OR C message array */
    const TriPiJson         *messages_json;
    const TriPiJinjaMessage *messages;
    size_t                   n_messages;

    /* Tools & tool choice */
    const TriPiJson         *tools_json;
    const TriPiJson         *tool_choice_json;

    /* Generation & special token flags */
    bool                     add_generation_prompt;      /* default: true */
    const char              *bos_token;                  /* optional (NULL -> undefined) */
    const char              *eos_token;                  /* optional (NULL -> undefined) */
    int                      enable_thinking;            /* -1=unset/undefined, 0=false, 1=true */

    /* Deterministic injected UTC timestamp for strftime_now(fmt) (ZERO ambient clock access) */
    bool                     has_timestamp;
    int64_t                  unix_timestamp_utc;

    /* Tool-call argument JSON parsing policy */
    bool                     parse_tool_call_arguments;  /* default: true */
    bool                     strict_tool_call_arguments; /* default: false */

    /* Optional extra template variables (e.g. chat_template_kwargs object) */
    const TriPiJson         *extra_vars_json;
} TriPiJinjaContext;

void tripi_jinja_context_init(TriPiJinjaContext *ctx);

typedef struct {
    uint64_t ops_used;
    uint64_t loop_iters_used;
    size_t   exec_mem_bytes;
    uint32_t max_depth_seen;
    size_t   output_bytes;
    uint32_t multimodal_parts_seen;
    uint32_t multimodal_parts_rendered;
    uint32_t strftime_calls;
} TriPiJinjaRenderStats;

typedef struct {
    char                  *output;     /* owned NUL-terminated rendered string */
    size_t                 output_len;
    TriPiJinjaRenderStats  stats;
} TriPiJinjaRenderResult;

TriPiJinjaStatus tripi_jinja_render(
    const TriPiJinjaTemplate *tmpl,
    const TriPiJinjaContext *ctx,
    const TriPiJinjaLimits *limits_opt,
    TriPiJinjaRenderResult *out,
    TriPiJinjaError *err_opt
);

TriPiJinjaStatus tripi_jinja_compile_and_render(
    const char *source,
    size_t source_len,
    const TriPiJinjaContext *ctx,
    const TriPiJinjaLimits *limits_opt,
    TriPiJinjaRenderResult *out,
    TriPiJinjaError *err_opt
);

void tripi_jinja_render_result_free(TriPiJinjaRenderResult *res);

/* ============================================================================
 * Cache Identity Digest (E2 v2 Prefix-Cache Keying)
 * ============================================================================ */

typedef struct {
    const char      *bos_token;
    const char      *eos_token;
    const TriPiJson *tools_json;
    const TriPiJson *tool_choice_json;
    int              enable_thinking;       /* -1=unset, 0=false, 1=true */
    bool             add_generation_prompt; /* default: true */
    bool             has_timestamp;
    int64_t          unix_timestamp_utc;
    bool             include_timestamp;     /* if false, timestamp hashed iff source references strftime_now */
    const TriPiJson *extra_vars_json;
} TriPiJinjaDigestOptions;

void tripi_jinja_digest_options_init(TriPiJinjaDigestOptions *opts);
void tripi_jinja_digest_options_from_context(const TriPiJinjaContext *ctx,
                                             TriPiJinjaDigestOptions *out);

/* Compute deterministic SHA-256 digest over canonical template source + options + dialect version.
 * If out_renderer_id != NULL, writes "jinja:<first-32-hex>" suitable for TriPiReqOptions.renderer_digest. */
TriPiJinjaStatus tripi_jinja_compute_digest(
    const char *template_source,
    size_t template_len,
    const TriPiJinjaDigestOptions *opts,
    char out_hex[TRIPI_JINJA_DIGEST_HEX],
    char *out_renderer_id,
    size_t out_renderer_id_cap
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_JINJA_H */
