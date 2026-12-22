/*
 * fuzz_jinja.c - libFuzzer + standalone replay target for TriPi bounded Jinja2
 *                chat-template interpreter (Wave 5 / P3).
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_jinja.c csrc/tripi_jinja.c csrc/tripi_json.c csrc/tripi_hash.c -lm
 */
#define _GNU_SOURCE

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tripi_jinja.h"
#include "tripi_json.h"

#define FUZZ_JINJA_MAX_BYTES (32u * 1024u)

static const char FUZZ_MSGS_TEXT_JSON[] =
    "["
    "{\"role\":\"system\",\"content\":\"Be concise. \\\"quotes\\\" \\\\ \\n\\t\\u0007 caf\\u00e9 \\ud83d\\ude80\"},"
    "{\"role\":\"user\",\"content\":\"Check weather & math.\"},"
    "{\"role\":\"assistant\",\"reasoning_content\":\"think\",\"content\":\"Calling.\","
    " \"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\","
    "   \"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris\\\",\\\"n\\\":1.5,\\\"ok\\\":true}\"}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"name\":\"get_weather\",\"content\":\"18C\"}"
    "]";

static const char FUZZ_TOOLS_JSON[] =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]";

static const char FUZZ_MSGS_MM_JSON[] =
    "[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"image\":\"x.png\"},{\"type\":\"text\",\"text\":\"Look!\"}]}]";

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_JINJA_MAX_BYTES) return 0;
    const char *src = (const char *)data;

    /* Tight per-input resource limits to keep fuzzing fast and catch any budget leak */
    TriPiJinjaLimits lim;
    tripi_jinja_limits_default(&lim);
    lim.max_source_bytes      = FUZZ_JINJA_MAX_BYTES;
    lim.max_ast_nodes         = 1024u;
    lim.max_compile_mem_bytes = 512u * 1024u;
    lim.max_exec_mem_bytes    = 1024u * 1024u;
    lim.max_ops               = 5000u;
    lim.max_loop_iters        = 256u;
    lim.max_nesting_depth     = 16u;
    lim.max_output_bytes      = 16u * 1024u;
    lim.max_macros            = 16u;
    lim.max_string_bytes      = 8u * 1024u;

    TriPiJson *jmsgs_text = tripi_json_parse(FUZZ_MSGS_TEXT_JSON, sizeof(FUZZ_MSGS_TEXT_JSON) - 1u);
    TriPiJson *jtools     = tripi_json_parse(FUZZ_TOOLS_JSON, sizeof(FUZZ_TOOLS_JSON) - 1u);
    TriPiJson *jmsgs_mm   = tripi_json_parse(FUZZ_MSGS_MM_JSON, sizeof(FUZZ_MSGS_MM_JSON) - 1u);

    /* 1. Exercise source preservation, mode resolution & digest computation */
    TriPiJinjaTemplateSource tsrc;
    tripi_jinja_source_init(&tsrc);
    TriPiJinjaError err;
    (void)tripi_jinja_source_set(&tsrc, TRIPI_JINJA_SRC_GGUF_METADATA, src, size, "qwen35", NULL, &err);
    TriPiTemplateModeResolution mr;
    (void)tripi_jinja_resolve_template_mode("jinja", false, &tsrc, &mr, &err);

    TriPiJinjaDigestOptions dopt;
    tripi_jinja_digest_options_init(&dopt);
    dopt.bos_token             = "<bos>";
    dopt.eos_token             = "<eos>";
    dopt.tools_json            = jtools;
    dopt.enable_thinking       = 1;
    dopt.add_generation_prompt = true;
    dopt.has_timestamp         = true;
    dopt.unix_timestamp_utc    = 1735689600;
    char hex[TRIPI_JINJA_DIGEST_HEX];
    char rid[96];
    (void)tripi_jinja_compute_digest(src, size, &dopt, hex, rid, sizeof(rid));

    /* 2. Compile template under strict bounds */
    TriPiJinjaTemplate *tmpl = NULL;
    TriPiJinjaStatus crc = tripi_jinja_compile(src, size, &lim, &tmpl, &err);
    if (crc == TRIPI_JINJA_OK && tmpl) {
        (void)tripi_jinja_template_uses_strftime(tmpl);
        (void)tripi_jinja_template_ast_nodes(tmpl);
        (void)tripi_jinja_template_compile_bytes(tmpl);

        /* 2a. Render with structured text + tool_calls + tools + deterministic timestamp */
        TriPiJinjaContext ctx;
        tripi_jinja_context_init(&ctx);
        ctx.messages_json         = jmsgs_text;
        ctx.tools_json            = jtools;
        ctx.bos_token             = "<bos>";
        ctx.eos_token             = "<eos>";
        ctx.enable_thinking       = 1;
        ctx.add_generation_prompt = true;
        ctx.has_timestamp         = true;
        ctx.unix_timestamp_utc    = 1735689600;

        TriPiJinjaRenderResult res;
        if (tripi_jinja_render(tmpl, &ctx, &lim, &res, &err) == TRIPI_JINJA_OK) {
            tripi_jinja_render_result_free(&res);
        }

        /* 2b. Render with multimodal content part list + thinking off */
        tripi_jinja_context_init(&ctx);
        ctx.messages_json         = jmsgs_mm;
        ctx.bos_token             = "<bos>";
        ctx.eos_token             = "<eos>";
        ctx.enable_thinking       = 0;
        ctx.add_generation_prompt = false;
        ctx.has_timestamp         = true;
        ctx.unix_timestamp_utc    = 1735689600;

        if (tripi_jinja_render(tmpl, &ctx, &lim, &res, &err) == TRIPI_JINJA_OK) {
            tripi_jinja_render_result_free(&res);
        }

        tripi_jinja_template_free(tmpl);
    }

    tripi_jinja_source_free(&tsrc);
    tripi_json_free(jmsgs_text);
    tripi_json_free(jtools);
    tripi_json_free(jmsgs_mm);
    return 0;
}
