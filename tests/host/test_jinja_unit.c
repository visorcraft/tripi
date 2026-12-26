/*
 * test_jinja_unit.c - Host ASan+UBSan+LSan unit & HF Transformers parity test suite
 *                     for csrc/tripi_jinja.{h,c} (Wave 5 / P3).
 *
 * Exercises:
 *   1. Byte-for-byte parity against 10 golden fixtures spanning 6 real HF Transformers
 *      chat-template dialects (Qwen2.5/Qwen3, Qwen3.5/Qwen4 thinking+XML, Llama-3.1/3.3,
 *      Gemma-3/4, Mistral/DeepSeek, SmolLM/ChatML-default).
 *   2. Exact HF Transformers `tojson`, whitespace trimming (`trim_blocks`/`lstrip_blocks` +
 *      `{%-`/`-%}`/`{{-`/`-}}`/`{#-`/`-#}`/`{%+`), CRLF & keep_trailing_newline=False.
 *   3. Expressions, operators, Python floor div/mod, slicing, filters, safe methods,
 *      `namespace`, block `set`, non-recursive `macro`, `for ... else`, `break`/`continue`.
 *   4. Tool-call arguments JSON parsing (strict & lenient) and C struct message context.
 *   5. Multimodal content parts rendering & explicit TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED.
 *   6. Raw `tokenizer.chat_template` source preservation & `--template jinja` vs `--jinja`.
 *   7. Security sandbox, malformed syntax, unsupported dialect rejection, and all resource
 *      & recursion budgets (source/AST/compile-mem/exec-mem/ops/loops/depth/string/output).
 *   8. E2 v2 prefix-cache identity digest (`tripi_jinja_compute_digest`) sensitivity.
 */
#define _GNU_SOURCE

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tripi_jinja.h"
#include "tripi_json.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_fail++; \
        return; \
    } \
} while (0)

#define CHECK_EQ_STR(got, got_len, exp, exp_len, label) do { \
    size_t _gl = (size_t)(got_len); \
    size_t _el = (size_t)(exp_len); \
    if (_gl != _el || (_el > 0 && memcmp((got), (exp), _el) != 0)) { \
        size_t diff_at = 0; \
        size_t min_l = _gl < _el ? _gl : _el; \
        while (diff_at < min_l && (got)[diff_at] == (exp)[diff_at]) diff_at++; \
        fprintf(stderr, "FAIL [%s:%d] %s: len got=%zu exp=%zu first_diff=%zu\n" \
                        "  GOT: <<<%.*s>>>\n  EXP: <<<%.*s>>>\n", \
                __FILE__, __LINE__, (label), _gl, _el, diff_at, \
                (int)(_gl > 300 ? 300 : _gl), (got) ? (got) : "", \
                (int)(_el > 300 ? 300 : _el), (exp) ? (exp) : ""); \
        g_fail++; \
        return; \
    } \
} while (0)

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = (sz > 0) ? fread(buf, 1, (size_t)sz, fp) : 0u;
    fclose(fp);
    if (got != (size_t)sz) { free(buf); return NULL; }
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static void render_simple_expect(const char *tmpl, const char *ctx_json_str, const char *expected, const char *label) {
    TriPiJson *j = ctx_json_str ? tripi_json_parse(ctx_json_str, strlen(ctx_json_str)) : NULL;
    TriPiJinjaContext ctx;
    tripi_jinja_context_init(&ctx);
    ctx.has_timestamp = true;
    ctx.unix_timestamp_utc = 1735689600;
    if (j && j->type == TRIPI_JSON_OBJECT) {
        ctx.messages_json    = tripi_json_get(j, "messages");
        ctx.tools_json       = tripi_json_get(j, "tools");
        ctx.tool_choice_json = tripi_json_get(j, "tool_choice");
        ctx.extra_vars_json  = j;
        const TriPiJson *jbos = tripi_json_get(j, "bos_token");
        if (jbos && jbos->type == TRIPI_JSON_STRING) ctx.bos_token = jbos->v.str.s;
        const TriPiJson *jeos = tripi_json_get(j, "eos_token");
        if (jeos && jeos->type == TRIPI_JSON_STRING) ctx.eos_token = jeos->v.str.s;
        const TriPiJson *jeth = tripi_json_get(j, "enable_thinking");
        if (jeth && jeth->type == TRIPI_JSON_BOOL) ctx.enable_thinking = jeth->v.b ? 1 : 0;
        const TriPiJson *jagp = tripi_json_get(j, "add_generation_prompt");
        if (jagp && jagp->type == TRIPI_JSON_BOOL) ctx.add_generation_prompt = jagp->v.b;
    }

    TriPiJinjaRenderResult res;
    TriPiJinjaError err;
    TriPiJinjaStatus rc = tripi_jinja_compile_and_render(tmpl, strlen(tmpl), &ctx, NULL, &res, &err);
    if (rc != TRIPI_JINJA_OK) {
        fprintf(stderr, "FAIL [%s]: expected OK, got %s (%s) at %u:%u\n",
                label, tripi_jinja_status_name(rc), err.message, err.line, err.col);
        tripi_json_free(j);
        g_fail++;
        return;
    }
    CHECK_EQ_STR(res.output, res.output_len, expected, strlen(expected), label);
    tripi_jinja_render_result_free(&res);
    tripi_json_free(j);
}

/* ============================================================================
 * 1. Byte-for-Byte Parity Against 10 Golden Fixtures (6 Real HF Dialects)
 * ============================================================================ */

static void test_hf_parity_fixtures(const char *fixture_dir) {
    static const char *const FIXTURES[] = {
        "01_qwen25_chatml_tools",
        "02_qwen25_chatml_no_tools",
        "03_qwen35_thinking_xml_tools",
        "04_qwen35_thinking_off_multimodal",
        "05_llama31_instruct_tools",
        "06_llama31_plain_chat",
        "07_gemma3_gemma4_turns",
        "08_mistral_deepseek_tools",
        "09_smollm_chatml_default_sys",
        "10_smollm_empty_messages_else",
    };

    for (size_t i = 0; i < sizeof(FIXTURES) / sizeof(FIXTURES[0]); i++) {
        const char *name = FIXTURES[i];
        char p_tmpl[512], p_json[512];
        snprintf(p_tmpl, sizeof(p_tmpl), "%s/%s.jinja", fixture_dir, name);
        snprintf(p_json, sizeof(p_json), "%s/%s.json", fixture_dir, name);

        size_t tmpl_len = 0, json_len = 0;
        char *tmpl_s = read_file_all(p_tmpl, &tmpl_len);
        char *json_s = read_file_all(p_json, &json_len);
        CHECK(tmpl_s && json_s, "failed to load fixture files for %s", name);

        TriPiJson *cfg = tripi_json_parse(json_s, json_len);
        CHECK(cfg && cfg->type == TRIPI_JSON_OBJECT, "failed to parse JSON for %s", name);
        const TriPiJson *jexp = tripi_json_get(cfg, "expected");
        const char *exp_sha   = tripi_json_get_str(cfg, "expected_sha256", NULL);
        CHECK(jexp && jexp->type == TRIPI_JSON_STRING && jexp->v.str.s && exp_sha,
              "missing expected/expected_sha256 in %s", name);
        const char *exp_s = jexp->v.str.s;
        size_t exp_len = jexp->v.str.len;

        TriPiJinjaTemplate *compiled = NULL;
        TriPiJinjaError err;
        TriPiJinjaStatus rc = tripi_jinja_compile(tmpl_s, tmpl_len, NULL, &compiled, &err);
        CHECK(rc == TRIPI_JINJA_OK && compiled != NULL,
              "fixture %s compile failed: %s (%s) at %u:%u",
              name, tripi_jinja_status_name(rc), err.message, err.line, err.col);

        TriPiJinjaContext ctx;
        tripi_jinja_context_init(&ctx);
        ctx.messages_json    = tripi_json_get(cfg, "messages");
        ctx.tools_json       = tripi_json_get(cfg, "tools");
        ctx.tool_choice_json = tripi_json_get(cfg, "tool_choice");
        const TriPiJson *jbos = tripi_json_get(cfg, "bos_token");
        if (jbos && jbos->type == TRIPI_JSON_STRING) ctx.bos_token = jbos->v.str.s;
        const TriPiJson *jeos = tripi_json_get(cfg, "eos_token");
        if (jeos && jeos->type == TRIPI_JSON_STRING) ctx.eos_token = jeos->v.str.s;
        const TriPiJson *jeth = tripi_json_get(cfg, "enable_thinking");
        if (jeth && jeth->type == TRIPI_JSON_BOOL) ctx.enable_thinking = jeth->v.b ? 1 : 0;
        const TriPiJson *jagp = tripi_json_get(cfg, "add_generation_prompt");
        if (jagp && jagp->type == TRIPI_JSON_BOOL) ctx.add_generation_prompt = jagp->v.b;
        const TriPiJson *jts = tripi_json_get(cfg, "unix_timestamp_utc");
        if (jts && jts->type == TRIPI_JSON_NUMBER) {
            ctx.has_timestamp = true;
            ctx.unix_timestamp_utc = tripi_json_get_i64(cfg, "unix_timestamp_utc", 0);
        }

        /* Render twice to verify compiled template immutability & zero cross-render bleed */
        for (int rep = 0; rep < 2; rep++) {
            TriPiJinjaRenderResult res;
            rc = tripi_jinja_render(compiled, &ctx, NULL, &res, &err);
            CHECK(rc == TRIPI_JINJA_OK, "fixture %s render #%d failed: %s (%s)",
                  name, rep, tripi_jinja_status_name(rc), err.message);
            CHECK_EQ_STR(res.output, res.output_len, exp_s, exp_len, name);
            char got_sha[TRIPI_SHA256_HEX];
            tripi_sha256_bytes_hex(res.output, res.output_len, got_sha);
            CHECK(strcmp(got_sha, exp_sha) == 0, "fixture %s SHA-256 mismatch", name);

            if (strstr(name, "multimodal") || strstr(name, "gemma3_gemma4")) {
                CHECK(res.stats.multimodal_parts_seen >= 1u && res.stats.multimodal_parts_rendered >= 1u,
                      "fixture %s should report multimodal parts rendered", name);
            }
            if (strstr(name, "llama31")) {
                CHECK(tripi_jinja_template_uses_strftime(compiled), "llama31 must detect strftime_now usage");
                CHECK(res.stats.strftime_calls == 1u, "llama31 must count 1 strftime_now call");
            }
            tripi_jinja_render_result_free(&res);
        }

        tripi_jinja_template_free(compiled);
        tripi_json_free(cfg);
        free(tmpl_s);
        free(json_s);
    }

    /* Gemma-3/4 real template rejects non-alternating user/user via raise_exception */
    char p_gemma[512];
    snprintf(p_gemma, sizeof(p_gemma), "%s/07_gemma3_gemma4_turns.jinja", fixture_dir);
    size_t g_len = 0;
    char *g_tmpl = read_file_all(p_gemma, &g_len);
    CHECK(g_tmpl != NULL, "read gemma fixture");
    const char *bad_roles_s = "[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"user\",\"content\":\"b\"}]";
    TriPiJson *jbad_roles = tripi_json_parse(bad_roles_s, strlen(bad_roles_s));
    CHECK(jbad_roles != NULL, "parse bad roles");
    TriPiJinjaContext gctx;
    tripi_jinja_context_init(&gctx);
    gctx.messages_json = jbad_roles;
    gctx.bos_token = "<bos>";
    TriPiJinjaRenderResult gres;
    TriPiJinjaError gerr;
    TriPiJinjaStatus grc = tripi_jinja_compile_and_render(g_tmpl, g_len, &gctx, NULL, &gres, &gerr);
    CHECK(grc == TRIPI_JINJA_ERR_TEMPLATE_EXCEPTION && strstr(gerr.message, "alternate") != NULL,
          "gemma non-alternating roles must fail TEMPLATE_EXCEPTION, got %s (%s)",
          tripi_jinja_status_name(grc), gerr.message);
    tripi_json_free(jbad_roles);
    free(g_tmpl);
    g_pass++;
}

/* ============================================================================
 * 2. `tojson` Exact HuggingFace / Python Formatting & Escaping
 * ============================================================================ */

static void test_tojson_formatting(void) {
    const char *ctx = "{\"obj\": {\"b\": 1, \"a\": [2, true, null, \"hi<x>\"]}, "
                      "\"u\": \"caf\\u00e9 \\u65e5\\u672c\\u8a9e \\ud83d\\ude80\", "
                      "\"esc\": \"q\\\"bs\\\\nl\\ntab\\tctrl\\u0007\", "
                      "\"empty\": {\"a\": [], \"b\": {}}, "
                      "\"flt\": [1.0, 1.5, -0.25]}";

    render_simple_expect("{{ obj | tojson }}", ctx,
                         "{\"b\": 1, \"a\": [2, true, null, \"hi<x>\"]}", "tojson_default");
    render_simple_expect("{{ obj | tojson(sort_keys=true) }}", ctx,
                         "{\"a\": [2, true, null, \"hi<x>\"], \"b\": 1}", "tojson_sort_keys");
    render_simple_expect("{{ obj | tojson(separators=(',', ':')) }}", ctx,
                         "{\"b\":1,\"a\":[2,true,null,\"hi<x>\"]}", "tojson_compact_sep");
    render_simple_expect("{{ obj | tojson(indent=2) }}", ctx,
                         "{\n  \"b\": 1,\n  \"a\": [\n    2,\n    true,\n    null,\n    \"hi<x>\"\n  ]\n}",
                         "tojson_indent2");
    render_simple_expect("{{ empty | tojson(indent=2) }}", ctx,
                         "{\n  \"a\": [],\n  \"b\": {}\n}", "tojson_empty_indent2");
    render_simple_expect("{{ u | tojson }}", ctx,
                         "\"caf\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xF0\x9F\x9A\x80\"",
                         "tojson_utf8_passthrough");
    render_simple_expect("{{ u | tojson(ensure_ascii=true) }}", ctx,
                         "\"caf\\u00e9 \\u65e5\\u672c\\u8a9e \\ud83d\\ude80\"",
                         "tojson_ensure_ascii_surrogate");
    render_simple_expect("{{ esc | tojson }}", ctx,
                         "\"q\\\"bs\\\\nl\\ntab\\tctrl\\u0007\"", "tojson_escapes");
    render_simple_expect("{{ flt | tojson }}", ctx,
                         "[1.0, 1.5, -0.25]", "tojson_floats");
    g_pass++;
}

/* ============================================================================
 * 3. Whitespace Control (`trim_blocks`, `lstrip_blocks`, `{%-`, `-%}`, CRLF)
 * ============================================================================ */

static void test_whitespace_control(void) {
    render_simple_expect("a\n  {% if true %}\nb\n  {% endif %}\nc", NULL, "a\nb\nc", "ws_basic_trim_lstrip");
    render_simple_expect("a {% if true %}\nb\n{% endif %} c", NULL, "a b\n c", "ws_inline_no_lstrip");
    render_simple_expect("hello\n", NULL, "hello", "ws_keep_trailing_nl_false_1");
    render_simple_expect("hello\n\n", NULL, "hello\n", "ws_keep_trailing_nl_false_2");
    render_simple_expect("\n", NULL, "", "ws_single_nl");
    render_simple_expect("", NULL, "", "ws_empty");
    render_simple_expect("hello  \n  {{- 'world' -}}\n  !", NULL, "helloworld!", "ws_expr_dash");
    render_simple_expect("hello  \n  {%- if true -%}\n  world\n  {%- endif -%}\n  !", NULL,
                         "helloworld!", "ws_stmt_dash");
    render_simple_expect("a\n  {# comment #}\nb", NULL, "a\nb", "ws_comment_lstrip_trim");
    render_simple_expect("a\n  {{ 'x' }}\nb", NULL, "a\n  x\nb", "ws_expr_preserves_indent");
    render_simple_expect("{# c #}\n  {% if true %}\nX\n  {% endif %}\n", NULL, "X\n", "ws_comment_then_indented_stmt");
    render_simple_expect("  {{ 'A' }}  {% if true %}\nB\n{% endif %}", NULL, "  A  B\n", "ws_expr_then_stmt");
    render_simple_expect("A{%- if true -%}  {# c #}  B{% endif %}", NULL, "A  B", "ws_dash_stops_at_comment");
    render_simple_expect("  {%+ if true %}\nX\n{% endif %}", NULL, "  X\n", "ws_plus_keep_lstrip");
    render_simple_expect("a\r\n  {% if true %}\r\nb\r\n  {% endif %}\r\nc\r\n", NULL, "a\nb\nc", "ws_crlf_norm");
    g_pass++;
}

/* ============================================================================
 * 4. Expressions, Operators, Loops, Filters, Methods, Scoping & Macros
 * ============================================================================ */

static void test_dialect_features(void) {
    /* Python floor div & mod including negatives */
    render_simple_expect("{{ 7 // 2 }},{{ -7 // 2 }},{{ 7 // -2 }},{{ -7 // -2 }}|"
                         "{{ 7 % 2 }},{{ -7 % 2 }},{{ 7 % -2 }},{{ -7 % -2 }}",
                         NULL, "3,-4,-4,3|1,1,-1,-1", "python_floordiv_mod");

    /* String concat ~, ternary, chained comparisons, logical short-circuit */
    render_simple_expect("{{ ('a' ~ 1 ~ true) }}|{{ 'yes' if 1 < 2 <= 2 < 5 else 'no' }}|"
                         "{{ '' or 'fallback' }}|{{ 'keep' and 42 }}",
                         NULL, "a1True|yes|fallback|42", "ops_ternary_chain");

    /* Type tests */
    render_simple_expect("{{ none is none }} {{ undef is undefined }} {{ undef is defined }} "
                         "{{ '' is string }} {{ {} is mapping }} {{ [] is sequence }} "
                         "{{ [] is iterable }} {{ true is boolean }} {{ 1 is boolean }} "
                         "{{ 1 is number }} {{ true is number }} {{ 1.5 is number }} "
                         "{{ 3 is odd }} {{ 4 is even }} {{ 9 is divisibleby(3) }}",
                         NULL,
                         "True True False True True True True True False True True True True True True",
                         "type_tests");

    /* Slicing (lists & UTF-8 strings, negative indices, reverse & huge step) */
    render_simple_expect("{{ [0,1,2,3,4][1:4] }}|{{ [0,1,2,3,4][-2:] }}|"
                         "{{ [0,1,2][::9223372036854775807] }}|{{ [0,1,2][::-9223372036854775807] }}|"
                         "{{ 'caf\xC3\xA9'[0:3] }}|{{ 'caf\xC3\xA9'[::-1] }}|{{ 'caf\xC3\xA9' | length }}",
                         NULL, "[1, 2, 3]|[3, 4]|[0]|[2]|caf|\xC3\xA9" "fac|4", "utf8_slicing");

    /* Loop context properties, for-else, dict items unpacking, filtered loop, break/continue */
    render_simple_expect(
        "{% for x in ['a','b','c'] %}"
        "{{ loop.index }},{{ loop.index0 }},{{ loop.revindex }},{{ loop.revindex0 }},"
        "{{ loop.first }},{{ loop.last }},{{ loop.length }},"
        "{{ loop.previtem | default('N') }},{{ loop.nextitem | default('N') }}|"
        "{% endfor %}",
        NULL,
        "1,0,3,2,True,False,3,N,b|2,1,2,1,False,False,3,a,c|3,2,1,0,False,True,3,b,N|",
        "loop_vars");
    render_simple_expect("{% for x in [] %}Y{% else %}EMPTY{% endfor %}", NULL, "EMPTY", "for_else");
    render_simple_expect("{% for k, v in {'x': 1, 'y': 2}.items() %}{{ k }}={{ v }};{% endfor %}",
                         NULL, "x=1;y=2;", "for_kv_unpack");
    render_simple_expect("{% for i in range(6) %}{% if i == 1 %}{% continue %}{% endif %}"
                         "{% if i == 4 %}{% break %}{% endif %}{{ i }}{% endfor %}",
                         NULL, "023", "for_break_continue");

    /* Scoping: if shares scope, for isolates local set, namespace mutates across loop, block set */
    render_simple_expect(
        "{% if true %}{% set a = 'outer' %}{% endif %}"
        "{% set ns = namespace(sum=0) %}"
        "{% for i in [1, 2, 3] %}{% set a = 'inner' %}{% set ns.sum = ns.sum + i %}{% endfor %}"
        "{% set blk %}S={{ ns.sum }}{% endset %}"
        "{{ a }}|{{ blk }}",
        NULL, "outer|S=6", "scoping_and_namespace");

    /* Filters & safe methods */
    const char *items_ctx = "{\"items\": [{\"k\": \"b\", \"n\": 2}, {\"k\": \"a\", \"n\": 1}, {\"k\": \"c\", \"n\": 3}]}";
    render_simple_expect(
        "{{ '  Hello,World,Test  '.strip().lower().replace('world', 'tripi').split(',', 1) | join(':') }}|"
        "{{ 'abc'.startswith(('x', 'ab')) }}|{{ 'abc'.endswith(('bc', 'z')) }}|"
        "{{ {'k': 7}.get('k') }},{{ {'k': 7}.get('miss', 9) }}|"
        "{{ items | selectattr('n', 'gt', 1) | map(attribute='k') | sort | join(',') }}|"
        "{{ items | rejectattr('k', 'equalto', 'b') | list | first | tojson }}|"
        "{{ '42' | int + 8 }}|{{ '' | default('D', true) }}|{{ 'abc' | reverse }}",
        items_ctx,
        "hello:tripi,test|True|True|7,9|b,c|{\"k\": \"a\", \"n\": 1}|50|D|cba",
        "filters_and_methods");

    /* Non-recursive macro with defaults & keyword args */
    render_simple_expect(
        "{% macro wrap(tag, body, end='!') %}<{{ tag }}>{{ body }}{{ end }}</{{ tag }}>{% endmacro %}"
        "{{ wrap('b', 'hi') }} {{ wrap('i', 'ok', end='?') }}",
        NULL, "<b>hi!</b> <i>ok?</i>", "macro_non_recursive");

    /* Deterministic UTC strftime_now across multiple format specifiers */
    render_simple_expect("{{ strftime_now('%Y-%m-%d %H:%M:%S %a %A %b %B %Z %%') }}",
                         NULL, "2025-01-01 00:00:00 Wed Wednesday Jan January UTC %",
                         "strftime_utc_deterministic");
    g_pass++;
}

/* ============================================================================
 * 5. Tool Arguments Parsing & C Struct Context Input
 * ============================================================================ */

static void test_tool_args_and_c_messages(void) {
    const char *tmpl =
        "{%- for m in messages -%}"
        "[{{ m.role }}]"
        "{%- if m.reasoning_content is defined %}<r>{{ m.reasoning_content }}</r>{% endif -%}"
        "{%- if m.content %}{{ m.content }}{% endif -%}"
        "{%- if m.tool_calls is defined -%}"
        "{%- for tc in m.tool_calls -%}"
        "<call name={{ tc.function.name }} args_is_map={{ tc.function.arguments is mapping }}>"
        "{%- if tc.function.arguments is mapping -%}"
        "{%- for k, v in tc.function.arguments | items %}{{ k }}={{ v }};{% endfor -%}"
        "{%- else -%}{{ tc.function.arguments }}{%- endif -%}"
        "</call>"
        "{%- endfor -%}"
        "{%- endif -%}"
        "{%- if m.tool_call_id is defined %}(id={{ m.tool_call_id }}){% endif -%}"
        "{{ '\\n' }}"
        "{%- endfor -%}";

    /* 5a. C struct TriPiJinjaMessage with JSON-string arguments & pre-parsed object arguments */
    const char *tcs_str =
        "[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f1\",\"arguments\":\"{\\\"x\\\":10,\\\"y\\\":\\\"ok\\\"}\"}},"
        " {\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"f2\",\"arguments\":{\"z\":true}}}]";
    TriPiJson *jtcs = tripi_json_parse(tcs_str, strlen(tcs_str));
    CHECK(jtcs != NULL, "parse tool_calls_json");

    TriPiJinjaMessage cmsgs[2];
    memset(cmsgs, 0, sizeof(cmsgs));
    cmsgs[0].role              = "assistant";
    cmsgs[0].content           = "";
    cmsgs[0].reasoning_content = "thinking";
    cmsgs[0].tool_calls_json   = jtcs;
    cmsgs[1].role              = "tool";
    cmsgs[1].content           = "result";
    cmsgs[1].tool_call_id      = "c1";
    cmsgs[1].name              = "f1";

    TriPiJinjaContext ctx;
    tripi_jinja_context_init(&ctx);
    ctx.messages   = cmsgs;
    ctx.n_messages = 2;

    TriPiJinjaRenderResult res;
    TriPiJinjaError err;
    TriPiJinjaStatus rc = tripi_jinja_compile_and_render(tmpl, strlen(tmpl), &ctx, NULL, &res, &err);
    CHECK(rc == TRIPI_JINJA_OK, "C struct render failed: %s (%s)", tripi_jinja_status_name(rc), err.message);
    const char *exp =
        "[assistant]<r>thinking</r>"
        "<call name=f1 args_is_map=True>x=10;y=ok;</call>"
        "<call name=f2 args_is_map=True>z=True;</call>\n"
        "[tool]result(id=c1)\n";
    CHECK_EQ_STR(res.output, res.output_len, exp, strlen(exp), "c_struct_tool_args");
    tripi_jinja_render_result_free(&res);
    tripi_json_free(jtcs);

    /* 5b. Malformed JSON string in arguments: lenient keeps raw string; strict rejects */
    const char *bad_tc = "[{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"f\",\"arguments\":\"{not-json\"}}]}]";
    TriPiJson *jbad = tripi_json_parse(bad_tc, strlen(bad_tc));
    CHECK(jbad != NULL, "parse bad_tc");

    tripi_jinja_context_init(&ctx);
    ctx.messages_json = jbad;
    ctx.strict_tool_call_arguments = false;
    rc = tripi_jinja_compile_and_render(tmpl, strlen(tmpl), &ctx, NULL, &res, &err);
    CHECK(rc == TRIPI_JINJA_OK, "lenient bad tool args should keep string");
    CHECK(strstr(res.output, "args_is_map=False>{not-json</call>") != NULL, "expected raw fallback string");
    tripi_jinja_render_result_free(&res);

    ctx.strict_tool_call_arguments = true;
    rc = tripi_jinja_compile_and_render(tmpl, strlen(tmpl), &ctx, NULL, &res, &err);
    CHECK(rc == TRIPI_JINJA_ERR_INVALID_ARG, "strict bad tool args should fail INVALID_ARG, got %s",
          tripi_jinja_status_name(rc));
    tripi_json_free(jbad);
    g_pass++;
}

/* ============================================================================
 * 6. Multimodal Content Parts & Explicit Capability Errors
 * ============================================================================ */

static void test_multimodal_capability_errors(void) {
    const char *mm_msgs_s =
        "[{\"role\":\"user\",\"content\":["
        "  {\"type\":\"image\",\"image\":\"img.png\"},"
        "  {\"type\":\"text\",\"text\":\"Describe.\"}"
        "]}]";
    TriPiJson *jmm = tripi_json_parse(mm_msgs_s, strlen(mm_msgs_s));
    CHECK(jmm != NULL, "parse multimodal messages");

    TriPiJinjaContext ctx;
    tripi_jinja_context_init(&ctx);
    ctx.messages_json = jmm;

    /* 6a. String-only templates MUST return TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED */
    const char *string_only_templates[] = {
        /* method .strip() on content list */
        "{% for m in messages %}{{ m.content.strip() }}{% endfor %}",
        /* filter | trim on content list */
        "{% for m in messages %}{{ m.content | trim }}{% endfor %}",
        /* direct {{ m.content }} interpolation */
        "{% for m in messages %}{{ m.content }}{% endfor %}",
        /* string concatenation '+' on content list */
        "{% for m in messages %}{{ 'User: ' + m.content }}{% endfor %}",
        /* string concatenation '~' on content list */
        "{% for m in messages %}{{ 'User: ' ~ m.content }}{% endfor %}",
        /* silently dropping multimodal content when is string is false */
        "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% endif %}{% endfor %}",
    };

    for (size_t i = 0; i < sizeof(string_only_templates) / sizeof(string_only_templates[0]); i++) {
        TriPiJinjaRenderResult res;
        TriPiJinjaError err;
        TriPiJinjaStatus rc = tripi_jinja_compile_and_render(
            string_only_templates[i], strlen(string_only_templates[i]), &ctx, NULL, &res, &err);
        CHECK(rc == TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED,
              "case %zu: expected MULTIMODAL_UNSUPPORTED, got %s (%s)",
              i, tripi_jinja_status_name(rc), err.message);
        tripi_jinja_render_result_free(&res);
    }

    /* 6b. Multimodal-aware template succeeds and reports rendered media stats */
    const char *mm_aware =
        "{% for m in messages %}"
        "{% if m.content is string %}{{ m.content }}"
        "{% else %}{% for p in m.content %}{% if p.type == 'image' %}<IMG>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}"
        "{% endif %}{% endfor %}";
    TriPiJinjaRenderResult res;
    TriPiJinjaError err;
    TriPiJinjaStatus rc = tripi_jinja_compile_and_render(mm_aware, strlen(mm_aware), &ctx, NULL, &res, &err);
    CHECK(rc == TRIPI_JINJA_OK, "mm_aware failed: %s (%s)", tripi_jinja_status_name(rc), err.message);
    CHECK_EQ_STR(res.output, res.output_len, "<IMG>Describe.", 14u, "mm_aware");
    CHECK(res.stats.multimodal_parts_seen == 1u && res.stats.multimodal_parts_rendered == 1u,
          "expected multimodal_parts_seen=1 rendered=1");
    tripi_jinja_render_result_free(&res);
    tripi_json_free(jmm);
    g_pass++;
}

/* ============================================================================
 * 7. Source Preservation & `--template jinja` vs Deprecated `--jinja`
 * ============================================================================ */

static void test_source_and_mode_resolution(void) {
    TriPiJinjaTemplateSource src;
    tripi_jinja_source_init(&src);
    TriPiJinjaError err;

    /* 7a. Raw tokenizer.chat_template preserved distinctly from detected built-in name */
    const char *raw_tmpl = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}";
    TriPiJinjaStatus rc = tripi_jinja_source_set(&src, TRIPI_JINJA_SRC_GGUF_METADATA,
                                                 raw_tmpl, strlen(raw_tmpl), "qwen35", NULL, &err);
    CHECK(rc == TRIPI_JINJA_OK, "source_set failed");
    CHECK(tripi_jinja_source_has_template(&src), "expected source present");
    CHECK(strcmp(src.detected_name, "qwen35") == 0, "detected_name must stay 'qwen35'");
    CHECK(strcmp(src.source, raw_tmpl) == 0, "raw source must be preserved intact");

    /* 7b. Mode resolution matrix */
    TriPiTemplateModeResolution mr;

    /* Default: built-in, no notice */
    rc = tripi_jinja_resolve_template_mode(NULL, false, &src, &mr, &err);
    CHECK(rc == TRIPI_JINJA_OK && mr.mode == TRIPI_TEMPLATE_MODE_BUILTIN &&
          !mr.deprecation_notice_needed && strcmp(mr.effective_template, "qwen35") == 0,
          "default mode should remain built-in");

    /* Deprecated --jinja alone: preserves built-in + emits deprecation notice */
    rc = tripi_jinja_resolve_template_mode(NULL, true, &src, &mr, &err);
    CHECK(rc == TRIPI_JINJA_OK && mr.mode == TRIPI_TEMPLATE_MODE_BUILTIN &&
          mr.legacy_jinja_flag_seen && mr.deprecation_notice_needed &&
          strstr(mr.notice, "--template jinja") != NULL,
          "legacy --jinja must stay built-in with deprecation notice");

    /* Explicit --template jinja with source: enables Jinja interpreter cleanly */
    rc = tripi_jinja_resolve_template_mode("jinja", false, &src, &mr, &err);
    CHECK(rc == TRIPI_JINJA_OK && mr.mode == TRIPI_TEMPLATE_MODE_JINJA &&
          !mr.deprecation_notice_needed && strcmp(mr.effective_template, "jinja") == 0,
          "explicit --template jinja should activate JINJA mode");

    /* Explicit --template jinja + deprecated --jinja: JINJA mode + redundancy notice */
    rc = tripi_jinja_resolve_template_mode("jinja", true, &src, &mr, &err);
    CHECK(rc == TRIPI_JINJA_OK && mr.mode == TRIPI_TEMPLATE_MODE_JINJA &&
          mr.deprecation_notice_needed,
          "--template jinja + --jinja should warn deprecated flag");

    /* Explicit --template jinja WITHOUT embedded template: MUST fail MISSING_TEMPLATE */
    TriPiJinjaTemplateSource empty_src;
    tripi_jinja_source_init(&empty_src);
    rc = tripi_jinja_resolve_template_mode("jinja", false, &empty_src, &mr, &err);
    CHECK(rc == TRIPI_JINJA_ERR_MISSING_TEMPLATE,
          "missing embedded template must return MISSING_TEMPLATE, got %s", tripi_jinja_status_name(rc));

    /* 7c. Extract from HF tokenizer_config.json (both string & list of named variants) */
    const char *tc_list =
        "{\"chat_template\": ["
        "  {\"name\": \"default\", \"template\": \"DEF:{{ messages|length }}\"},"
        "  {\"name\": \"tool_use\", \"template\": \"TOOL:{{ messages|length }}\"}"
        "]}";
    TriPiJson *jtc = tripi_json_parse(tc_list, strlen(tc_list));
    CHECK(jtc != NULL, "parse tokenizer_config list");
    rc = tripi_jinja_source_from_tokenizer_config(&empty_src, jtc, "llama3", "tool_use", &err);
    CHECK(rc == TRIPI_JINJA_OK && strcmp(empty_src.source, "TOOL:{{ messages|length }}") == 0 &&
          strcmp(empty_src.detected_name, "llama3") == 0 &&
          strcmp(empty_src.variant_name, "tool_use") == 0,
          "tokenizer_config variant extraction failed");
    tripi_json_free(jtc);
    tripi_jinja_source_free(&empty_src);
    tripi_jinja_source_free(&src);
    g_pass++;
}

/* ============================================================================
 * 8. Malformed Syntax, Unsupported Constructs & Sandbox Escapes
 * ============================================================================ */

static void test_malformed_and_unsupported(void) {
    TriPiJinjaContext ctx;
    tripi_jinja_context_init(&ctx);
    TriPiJinjaError err;
    TriPiJinjaRenderResult res;

    /* Syntax errors */
    const char *syntax_bad[] = {
        "{{ unclosed",
        "{% if true %}",
        "{# unclosed comment",
        "{{ 'unterminated string }}",
        "{% endif %}",
        "{% break %}",
        "{% for x in [1,2] %}{{ x }}",
        "{{ }}",
        "{% if 1 == %}{% endif %}",
    };
    for (size_t i = 0; i < sizeof(syntax_bad) / sizeof(syntax_bad[0]); i++) {
        TriPiJinjaTemplate *t = NULL;
        TriPiJinjaStatus rc = tripi_jinja_compile(syntax_bad[i], strlen(syntax_bad[i]), NULL, &t, &err);
        CHECK(rc == TRIPI_JINJA_ERR_SYNTAX && t == NULL,
              "syntax_bad[%zu] ('%s'): expected SYNTAX, got %s", i, syntax_bad[i], tripi_jinja_status_name(rc));
    }

    /* Unsupported syntax & sandbox escapes (MUST fail at compile time with UNSUPPORTED_SYNTAX!) */
    const char *unsupported[] = {
        "{% include 'other.jinja' %}",
        "{% extends 'base.jinja' %}",
        "{% import 'macros.jinja' as m %}",
        "{% from 'macros.jinja' import x %}",
        "{% block content %}hi{% endblock %}",
        "{% with a=1 %}{{ a }}{% endwith %}",
        "{% do messages.append(1) %}",
        "{{ ''.__class__.__mro__ }}",
        "{{ messages.__globals__ }}",
        "{% set __x = 1 %}",
        "{% set ns.__class__ = 1 %}",
        "{{ open('/etc/passwd') }}",
        "{{ eval('1+1') }}",
        "{{ lipsum() }}",
        "{{ 'x' | attr('__class__') }}",
        "{{ 'x' | xmlattr }}",
        "{{ 'x' is callable }}",
        "{{ [1,2].append(3) }}",
        "{{ {'a':1}.pop('a') }}",
        "{{ [x for x in [1,2]] }}",
        "{% for x in [1] recursive %}{{ x }}{% endfor %}",
        "{{ 2 ** 100 }}",
    };
    for (size_t i = 0; i < sizeof(unsupported) / sizeof(unsupported[0]); i++) {
        TriPiJinjaTemplate *t = NULL;
        TriPiJinjaStatus rc = tripi_jinja_compile(unsupported[i], strlen(unsupported[i]), NULL, &t, &err);
        CHECK(rc == TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX && t == NULL,
              "unsupported[%zu] ('%s'): expected UNSUPPORTED_SYNTAX, got %s (%s)",
              i, unsupported[i], tripi_jinja_status_name(rc), err.message);
    }

    /* raise_exception -> TEMPLATE_EXCEPTION */
    const char *raise_t = "{{ raise_exception('invalid role sequence') }}";
    TriPiJinjaStatus rc = tripi_jinja_compile_and_render(raise_t, strlen(raise_t), &ctx, NULL, &res, &err);
    CHECK(rc == TRIPI_JINJA_ERR_TEMPLATE_EXCEPTION && strstr(err.message, "invalid role sequence") != NULL,
          "expected TEMPLATE_EXCEPTION, got %s (%s)", tripi_jinja_status_name(rc), err.message);

    /* strftime_now without deterministic timestamp -> RUNTIME error (never reads wall clock!) */
    const char *st_t = "{{ strftime_now('%Y') }}";
    rc = tripi_jinja_compile_and_render(st_t, strlen(st_t), &ctx, NULL, &res, &err);
    CHECK(rc == TRIPI_JINJA_ERR_RUNTIME,
          "strftime_now without timestamp must fail RUNTIME, got %s", tripi_jinja_status_name(rc));

    /* NULL source -> MISSING_TEMPLATE */
    TriPiJinjaTemplate *t = NULL;
    rc = tripi_jinja_compile(NULL, 0, NULL, &t, &err);
    CHECK(rc == TRIPI_JINJA_ERR_MISSING_TEMPLATE, "NULL source must return MISSING_TEMPLATE");
    g_pass++;
}

/* ============================================================================
 * 9. Resource, Recursion & Budget Exhaustion Tests
 * ============================================================================ */

static void test_resource_and_budget_limits(void) {
    TriPiJinjaContext ctx;
    tripi_jinja_context_init(&ctx);
    TriPiJinjaError err;
    TriPiJinjaRenderResult res;
    TriPiJinjaTemplate *t = NULL;
    TriPiJinjaLimits lim;

    /* 9a. Source size limit */
    tripi_jinja_limits_default(&lim);
    lim.max_source_bytes = 32;
    const char *src64 = "0123456789012345678901234567890123456789";
    CHECK(tripi_jinja_compile(src64, strlen(src64), &lim, &t, &err) == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
          "source size cap failed");

    /* 9b. AST node limit */
    tripi_jinja_limits_default(&lim);
    lim.max_ast_nodes = 10;
    const char *many_nodes = "{{ 1+2+3+4+5+6+7+8+9+10+11+12 }}";
    CHECK(tripi_jinja_compile(many_nodes, strlen(many_nodes), &lim, &t, &err) == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
          "AST node cap failed");

    /* 9c. Nesting depth limit (parse-time deeply nested if) */
    tripi_jinja_limits_default(&lim);
    lim.max_nesting_depth = 8;
    char deep_if[1024] = {0};
    for (int i = 0; i < 12; i++) strcat(deep_if, "{% if true %}");
    strcat(deep_if, "x");
    for (int i = 0; i < 12; i++) strcat(deep_if, "{% endif %}");
    CHECK(tripi_jinja_compile(deep_if, strlen(deep_if), &lim, &t, &err) == TRIPI_JINJA_ERR_DEPTH_EXCEEDED,
          "nesting depth cap failed");

    /* 9d. Direct & mutual macro recursion rejected with DEPTH_EXCEEDED */
    const char *rec1 = "{% macro a(n) %}{{ a(n) }}{% endmacro %}{{ a(1) }}";
    CHECK(tripi_jinja_compile_and_render(rec1, strlen(rec1), &ctx, NULL, &res, &err) == TRIPI_JINJA_ERR_DEPTH_EXCEEDED,
          "direct macro recursion must fail DEPTH_EXCEEDED");

    const char *rec2 = "{% macro a() %}{{ b() }}{% endmacro %}{% macro b() %}{{ a() }}{% endmacro %}{{ a() }}";
    CHECK(tripi_jinja_compile_and_render(rec2, strlen(rec2), &ctx, NULL, &res, &err) == TRIPI_JINJA_ERR_DEPTH_EXCEEDED,
          "mutual macro recursion must fail DEPTH_EXCEEDED");

    /* 9e. Loop iteration budget */
    tripi_jinja_limits_default(&lim);
    lim.max_loop_iters = 50;
    const char *big_loop = "{% for i in range(10) %}{% for j in range(10) %}x{% endfor %}{% endfor %}";
    CHECK(tripi_jinja_compile_and_render(big_loop, strlen(big_loop), &ctx, &lim, &res, &err) == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
          "loop iteration budget must fail BUDGET_EXCEEDED");

    /* 9f. Operations budget */
    tripi_jinja_limits_default(&lim);
    lim.max_ops = 40;
    const char *many_ops = "{% for i in range(20) %}{{ i + 1 + 2 + 3 }}{% endfor %}";
    CHECK(tripi_jinja_compile_and_render(many_ops, strlen(many_ops), &ctx, &lim, &res, &err) == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
          "ops budget must fail BUDGET_EXCEEDED");

    /* 9g. Output byte cap */
    tripi_jinja_limits_default(&lim);
    lim.max_output_bytes = 64;
    const char *big_out = "{% for i in range(20) %}0123456789{% endfor %}";
    CHECK(tripi_jinja_compile_and_render(big_out, strlen(big_out), &ctx, &lim, &res, &err) == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
          "output byte cap must fail BUDGET_EXCEEDED");

    /* 9h. String bomb (`*` repetition and exponential `~` doubling) */
    tripi_jinja_limits_default(&lim);
    lim.max_string_bytes = 1024;
    const char *str_mul_bomb = "{{ 'a' * 1000000 }}";
    CHECK(tripi_jinja_compile_and_render(str_mul_bomb, strlen(str_mul_bomb), &ctx, &lim, &res, &err) == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
          "string multiplication bomb must fail BUDGET_EXCEEDED");

    const char *str_dbl_bomb = "{% set ns = namespace(s='abcdefgh') %}{% for i in range(20) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}{{ ns.s }}";
    CHECK(tripi_jinja_compile_and_render(str_dbl_bomb, strlen(str_dbl_bomb), &ctx, &lim, &res, &err) == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
          "string exponential doubling bomb must fail BUDGET_EXCEEDED");

    /* 9i. Execution memory cap */
    tripi_jinja_limits_default(&lim);
    lim.max_exec_mem_bytes = 4096;
    const char *mem_bomb = "{% set ns = namespace(a=[]) %}{% for i in range(200) %}{% set ns.a = ns.a + [i] %}{% endfor %}{{ ns.a | length }}";
    CHECK(tripi_jinja_compile_and_render(mem_bomb, strlen(mem_bomb), &ctx, &lim, &res, &err) == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
          "exec memory budget must fail BUDGET_EXCEEDED");

    g_pass++;
}

/* ============================================================================
 * 10. Cache Identity Digest Sensitivity (`tripi_jinja_compute_digest`)
 * ============================================================================ */

static void test_cache_digest_sensitivity(void) {
    const char *tmpl_lf   = "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}\n";
    const char *tmpl_crlf = "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}\r\n";
    const char *tmpl_alt  = "{{ bos_token }}ALT{% for m in messages %}{{ m.content }}{% endfor %}\n";
    const char *tmpl_date = "Date: {{ strftime_now('%Y-%m-%d') }}";

    TriPiJson *tools_a = tripi_json_parse("[{\"type\":\"function\",\"function\":{\"name\":\"a\"}}]", 45);
    TriPiJson *tools_b = tripi_json_parse("[{\"type\":\"function\",\"function\":{\"name\":\"b\"}}]", 45);
    TriPiJson *tc_auto = tripi_json_parse("\"auto\"", 6);
    TriPiJson *tc_none = tripi_json_parse("\"none\"", 6);
    CHECK(tools_a && tools_b && tc_auto && tc_none, "parse digest json inputs");

    TriPiJinjaDigestOptions opt;
    tripi_jinja_digest_options_init(&opt);
    opt.bos_token             = "<bos>";
    opt.eos_token             = "<eos>";
    opt.tools_json            = tools_a;
    opt.tool_choice_json      = tc_auto;
    opt.enable_thinking       = 1;
    opt.add_generation_prompt = true;
    opt.has_timestamp         = true;
    opt.unix_timestamp_utc    = 1735689600;

    char h_base[TRIPI_JINJA_DIGEST_HEX], rid[96];
    char h_crlf[TRIPI_JINJA_DIGEST_HEX];
    char h_alt[TRIPI_JINJA_DIGEST_HEX];
    char h_bos[TRIPI_JINJA_DIGEST_HEX];
    char h_eos[TRIPI_JINJA_DIGEST_HEX];
    char h_think0[TRIPI_JINJA_DIGEST_HEX];
    char h_thinku[TRIPI_JINJA_DIGEST_HEX];
    char h_tools[TRIPI_JINJA_DIGEST_HEX];
    char h_tc[TRIPI_JINJA_DIGEST_HEX];
    char h_agp[TRIPI_JINJA_DIGEST_HEX];
    char h_ts_nodate[TRIPI_JINJA_DIGEST_HEX];
    char h_date1[TRIPI_JINJA_DIGEST_HEX];
    char h_date2[TRIPI_JINJA_DIGEST_HEX];

    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &opt, h_base, rid, sizeof(rid)) == TRIPI_JINJA_OK,
          "base digest");
    CHECK(strlen(h_base) == 64u, "SHA-256 hex must be 64 chars");
    CHECK(strncmp(rid, "jinja:", 6) == 0 && strlen(rid) == 38u, "renderer_id must be 'jinja:<32hex>'");

    /* CRLF canonicalization matches LF */
    CHECK(tripi_jinja_compute_digest(tmpl_crlf, strlen(tmpl_crlf), &opt, h_crlf, NULL, 0) == TRIPI_JINJA_OK, "crlf");
    CHECK(strcmp(h_base, h_crlf) == 0, "LF and CRLF canonical template must share digest");

    /* Template source change -> distinct digest */
    CHECK(tripi_jinja_compute_digest(tmpl_alt, strlen(tmpl_alt), &opt, h_alt, NULL, 0) == TRIPI_JINJA_OK, "alt");
    CHECK(strcmp(h_base, h_alt) != 0, "different template source must change digest");

    /* Every option affects digest */
    TriPiJinjaDigestOptions o2 = opt; o2.bos_token = "<s>";
    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &o2, h_bos, NULL, 0) == TRIPI_JINJA_OK, "bos");
    CHECK(strcmp(h_base, h_bos) != 0, "bos_token must change digest");

    o2 = opt; o2.eos_token = "</s>";
    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &o2, h_eos, NULL, 0) == TRIPI_JINJA_OK, "eos");
    CHECK(strcmp(h_base, h_eos) != 0, "eos_token must change digest");

    o2 = opt; o2.enable_thinking = 0;
    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &o2, h_think0, NULL, 0) == TRIPI_JINJA_OK, "think0");
    o2 = opt; o2.enable_thinking = -1;
    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &o2, h_thinku, NULL, 0) == TRIPI_JINJA_OK, "thinku");
    CHECK(strcmp(h_base, h_think0) != 0 && strcmp(h_base, h_thinku) != 0 && strcmp(h_think0, h_thinku) != 0,
          "enable_thinking tri-state must produce 3 distinct digests");

    o2 = opt; o2.tools_json = tools_b;
    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &o2, h_tools, NULL, 0) == TRIPI_JINJA_OK, "tools");
    CHECK(strcmp(h_base, h_tools) != 0, "tools change must change digest");

    o2 = opt; o2.tool_choice_json = tc_none;
    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &o2, h_tc, NULL, 0) == TRIPI_JINJA_OK, "tc");
    CHECK(strcmp(h_base, h_tc) != 0, "tool_choice change must change digest");

    o2 = opt; o2.add_generation_prompt = false;
    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &o2, h_agp, NULL, 0) == TRIPI_JINJA_OK, "agp");
    CHECK(strcmp(h_base, h_agp) != 0, "add_generation_prompt change must change digest");

    /* Non-strftime template keeps stable digest when timestamp changes */
    o2 = opt; o2.unix_timestamp_utc = 1767225600;
    CHECK(tripi_jinja_compute_digest(tmpl_lf, strlen(tmpl_lf), &o2, h_ts_nodate, NULL, 0) == TRIPI_JINJA_OK, "ts_nodate");
    CHECK(strcmp(h_base, h_ts_nodate) == 0, "non-strftime template digest should stay stable across timestamps");

    /* strftime_now template busts cache when timestamp changes */
    CHECK(tripi_jinja_compute_digest(tmpl_date, strlen(tmpl_date), &opt, h_date1, NULL, 0) == TRIPI_JINJA_OK, "date1");
    CHECK(tripi_jinja_compute_digest(tmpl_date, strlen(tmpl_date), &o2, h_date2, NULL, 0) == TRIPI_JINJA_OK, "date2");
    CHECK(strcmp(h_date1, h_date2) != 0, "strftime_now template digest must change with timestamp");

    /* Missing template rejected */
    CHECK(tripi_jinja_compute_digest(NULL, 0, &opt, h_base, NULL, 0) == TRIPI_JINJA_ERR_MISSING_TEMPLATE,
          "null template must fail MISSING_TEMPLATE");

    tripi_json_free(tools_a);
    tripi_json_free(tools_b);
    tripi_json_free(tc_auto);
    tripi_json_free(tc_none);
    g_pass++;
}

/* ============================================================================
 * 11. Phase 2b Adversarial Hardening Regressions (CPU DoS, SipHash, JPool,
 *     Canonical Digest Sorting & Depth Limit)
 * ============================================================================ */

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void test_phase2b_hardening(void) {
    TriPiJinjaError err;
    TriPiJinjaRenderResult res;
    TriPiJinjaLimits lim;

    /* 11a. 512 KiB near-match find / in / replace / split / rsplit:
     * Must run in milliseconds (linear memmem / Two-Way) AND charge ops proportional
     * to scanned bytes so pathological inputs cannot bypass max_ops! */
    {
        const size_t N = 512u * 1024u;
        const size_t M = 256u * 1024u;
        char *big  = (char *)malloc(N + 1u);
        char *pat  = (char *)malloc(M + 1u);
        char *rpat = (char *)malloc(M + 1u);
        CHECK(big && pat && rpat, "OOM allocating 512 KiB adversarial strings");
        memset(big,  'a', N); big[N] = '\0';
        memset(pat,  'a', M); pat[M - 1u] = 'b'; pat[M] = '\0';
        memset(rpat, 'a', M); rpat[0] = 'b';     rpat[M] = '\0';

        TriPiJson jbig = { .type = TRIPI_JSON_STRING, .v.str = { big, N } };
        TriPiJson jpat = { .type = TRIPI_JSON_STRING, .v.str = { pat, M } };
        TriPiJson jrpat = { .type = TRIPI_JSON_STRING, .v.str = { rpat, M } };
        char *keys[3] = { (char *)"big", (char *)"pat", (char *)"rpat" };
        TriPiJson *vals[3] = { &jbig, &jpat, &jrpat };
        TriPiJson jextra = { .type = TRIPI_JSON_OBJECT, .v.obj = { keys, vals, 3u, 3u } };

        TriPiJinjaContext ctx;
        tripi_jinja_context_init(&ctx);
        ctx.extra_vars_json = &jextra;

        const struct {
            const char *tmpl;
            const char *expected;
            const char *label;
        } cases[] = {
            { "{{ big.find(pat) }}",               "-1",    "512K find near-match"    },
            { "{{ pat in big }}",                  "False", "512K in near-match"      },
            { "{{ big.replace(pat, 'z') | length }}", "524288", "512K replace near-match" },
            { "{{ big.split(pat) | length }}",     "1",     "512K split near-match"   },
            { "{{ big.rsplit(rpat) | length }}",   "1",     "512K rsplit near-match"  },
        };

        for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
            double t0 = monotonic_ms();
            TriPiJinjaStatus rc = tripi_jinja_compile_and_render(
                cases[c].tmpl, strlen(cases[c].tmpl), &ctx, NULL, &res, &err);
            double elapsed_ms = monotonic_ms() - t0;
            CHECK(rc == TRIPI_JINJA_OK, "%s failed: %s (%s)",
                  cases[c].label, tripi_jinja_status_name(rc), err.message);
            CHECK_EQ_STR(res.output, res.output_len, cases[c].expected,
                         strlen(cases[c].expected), cases[c].label);
            CHECK(elapsed_ms < 500.0, "%s too slow (%.1f ms, expected linear time)",
                  cases[c].label, elapsed_ms);
            CHECK(res.stats.ops_used >= 5000u,
                  "%s must charge ops proportional to 512 KiB scan, got %llu",
                  cases[c].label, (unsigned long long)res.stats.ops_used);
            tripi_jinja_render_result_free(&res);

            /* Tight max_ops MUST reject 512 KiB scan with BUDGET_EXCEEDED */
            tripi_jinja_limits_default(&lim);
            lim.max_ops = 1000u;
            rc = tripi_jinja_compile_and_render(
                cases[c].tmpl, strlen(cases[c].tmpl), &ctx, &lim, &res, &err);
            CHECK(rc == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
                  "%s under max_ops=1000 must hit BUDGET_EXCEEDED, got %s",
                  cases[c].label, tripi_jinja_status_name(rc));
        }

        /* Repeated 512 KiB scans in a loop MUST hit default max_ops (200,000) */
        const char *loop_dos = "{% for i in range(40) %}{{ big.find(pat) }}{% endfor %}";
        TriPiJinjaStatus lrc = tripi_jinja_compile_and_render(
            loop_dos, strlen(loop_dos), &ctx, NULL, &res, &err);
        CHECK(lrc == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
              "loop of 40x 512 KiB find must hit default max_ops, got %s",
              tripi_jinja_status_name(lrc));

        free(big);
        free(pat);
        free(rpat);
    }

    /* 11b. Reverse Two-Way (`rsplit`) brute-force equivalence across periodic,
     * non-periodic, overlapping, and 200 pseudo-random strings */
    {
        render_simple_expect("{{ 'aaa'.rsplit('aa', 1) | join('|') }}", NULL, "a|", "rsplit overlap");
        render_simple_expect("{{ 'abababab'.rsplit('aba') | join('|') }}", NULL, "|b|b", "rsplit periodic");
        render_simple_expect("{{ 'aaabaaabaa'.rsplit('aaabaa') | join('|') }}", NULL, "aaab|", "rsplit aaabaa");
        render_simple_expect("{{ 'xbaabaa'.rsplit('abaa', 1) | join('|') }}", NULL, "xba|", "rsplit xbaabaa");
        render_simple_expect("{{ 'abaabaaabaa'.rsplit('aabaa', 1) | join('|') }}", NULL, "abaaba|", "rsplit aabaa");
        render_simple_expect("{{ ',,'.rsplit(',') | join('|') }}", NULL, "||", "rsplit empty parts");
        render_simple_expect("{{ 'ab'.rsplit('ab') | join('|') }}", NULL, "|", "rsplit full match");

        uint64_t rng = 0x123456789ABCDEF0ULL;
        const char *tmpl_rs = "{{ hay.rsplit(sep, 1) | join(':') }}";
        TriPiJinjaTemplate *t_rs = NULL;
        CHECK(tripi_jinja_compile(tmpl_rs, strlen(tmpl_rs), NULL, &t_rs, &err) == TRIPI_JINJA_OK,
              "compile rsplit eq tmpl");
        for (int trial = 0; trial < 200; trial++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            size_t hlen = 1u + (size_t)(rng % 40u);
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            size_t slen = 1u + (size_t)(rng % 10u);
            size_t alph = (trial % 3 == 0) ? 2u : 3u; /* 'a'..'b' or 'a'..'c' for heavy periodicity */
            char hbuf[48], sbuf[16];
            for (size_t i = 0; i < hlen; i++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                hbuf[i] = (char)('a' + (rng % alph));
            }
            hbuf[hlen] = '\0';
            for (size_t i = 0; i < slen; i++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                sbuf[i] = (char)('a' + (rng % alph));
            }
            sbuf[slen] = '\0';

            /* Reference naive last-occurrence search */
            char exp_buf[96];
            size_t exp_len = 0;
            bool found = false;
            size_t found_pos = 0;
            if (slen <= hlen) {
                for (size_t pos = hlen - slen + 1u; pos > 0u; pos--) {
                    if (memcmp(hbuf + (pos - 1u), sbuf, slen) == 0) {
                        found = true;
                        found_pos = pos - 1u;
                        break;
                    }
                }
            }
            if (found) {
                memcpy(exp_buf, hbuf, found_pos);
                exp_buf[found_pos] = ':';
                size_t tail_l = hlen - (found_pos + slen);
                memcpy(exp_buf + found_pos + 1u, hbuf + found_pos + slen, tail_l);
                exp_len = found_pos + 1u + tail_l;
                exp_buf[exp_len] = '\0';
            } else {
                memcpy(exp_buf, hbuf, hlen);
                exp_len = hlen;
                exp_buf[exp_len] = '\0';
            }

            TriPiJson jh = { .type = TRIPI_JSON_STRING, .v.str = { hbuf, hlen } };
            TriPiJson js = { .type = TRIPI_JSON_STRING, .v.str = { sbuf, slen } };
            char *ks[2] = { (char *)"hay", (char *)"sep" };
            TriPiJson *vs[2] = { &jh, &js };
            TriPiJson jex = { .type = TRIPI_JSON_OBJECT, .v.obj = { ks, vs, 2u, 2u } };
            TriPiJinjaContext ctx;
            tripi_jinja_context_init(&ctx);
            ctx.extra_vars_json = &jex;
            CHECK(tripi_jinja_render(t_rs, &ctx, NULL, &res, &err) == TRIPI_JINJA_OK,
                  "rsplit trial %d failed", trial);
            const char *exp_p = exp_buf;
            CHECK_EQ_STR(res.output, res.output_len, exp_p, exp_len, "rsplit brute-force eq");
            tripi_jinja_render_result_free(&res);
        }
        tripi_jinja_template_free(t_rs);
    }

    /* 11c. 10,000-key JSON object: SipHash dict indexing eliminates O(K^2) in
     * jval_from_json / jval_dict_set / jval_equals AND meters jval_from_json via exec_tick() */
    {
        const size_t K = 10000u;
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 256u * 1024u);
        tripi_jb_puts(&jb, "{\"big\":{");
        for (size_t i = 0; i < K; i++) {
            char kv[32];
            int n = snprintf(kv, sizeof(kv), "%s\"k%05zu\":%zu", i ? "," : "", i, i);
            tripi_jb_raw(&jb, kv, (size_t)n);
        }
        tripi_jb_puts(&jb, "},\"big2\":{");
        for (size_t i = K; i > 0; i--) {
            size_t idx = i - 1u;
            char kv[32];
            int n = snprintf(kv, sizeof(kv), "%s\"k%05zu\":%zu", (i < K) ? "," : "", idx, idx);
            tripi_jb_raw(&jb, kv, (size_t)n);
        }
        tripi_jb_puts(&jb, "}}");

        TriPiJson *jobj = tripi_json_parse(jb.buf, jb.len);
        tripi_jb_free(&jb);
        CHECK(jobj != NULL, "parse 10K-key JSON");

        TriPiJinjaContext ctx;
        tripi_jinja_context_init(&ctx);
        ctx.extra_vars_json = jobj;

        const char *t_10k = "{{ big['k00000'] }},{{ big['k05000'] }},{{ big['k09999'] }},{{ big == big2 }},{{ big | length }}";
        double t0 = monotonic_ms();
        TriPiJinjaStatus rc = tripi_jinja_compile_and_render(
            t_10k, strlen(t_10k), &ctx, NULL, &res, &err);
        double elapsed_ms = monotonic_ms() - t0;
        CHECK(rc == TRIPI_JINJA_OK, "10K-key render failed: %s (%s)",
              tripi_jinja_status_name(rc), err.message);
        CHECK_EQ_STR(res.output, res.output_len, "0,5000,9999,True,10000", 22u, "10K-key dict ops");
        CHECK(elapsed_ms < 500.0, "10K-key jval_from_json + equals too slow (%.1f ms)", elapsed_ms);
        CHECK(res.stats.ops_used >= 20000u,
              "jval_from_json must meter 20K nodes via exec_tick, got %llu",
              (unsigned long long)res.stats.ops_used);
        tripi_jinja_render_result_free(&res);

        /* Tight max_ops MUST reject 10K-key JSON materialization */
        tripi_jinja_limits_default(&lim);
        lim.max_ops = 5000u;
        rc = tripi_jinja_compile_and_render(t_10k, strlen(t_10k), &ctx, &lim, &res, &err);
        CHECK(rc == TRIPI_JINJA_ERR_BUDGET_EXCEEDED,
              "10K-key JSON under max_ops=5000 must fail BUDGET_EXCEEDED, got %s",
              tripi_jinja_status_name(rc));

        tripi_json_free(jobj);

        /* Verify overwrite & insertion-order preservation past hash threshold (> 8 keys) */
        const char *ns_order =
            "{% set ns = namespace(k0=0,k1=1,k2=2,k3=3,k4=4,k5=5,k6=6,k7=7,k8=8,k9=9,k10=10) %}"
            "{% set ns.k2 = 200 %}{% set ns.k10 = 1000 %}"
            "{{ ns.keys() | join(',') }}|{{ ns.k2 }}|{{ ns.k10 }}";
        render_simple_expect(ns_order, NULL,
                             "k0,k1,k2,k3,k4,k5,k6,k7,k8,k9,k10|200|1000",
                             "hash-indexed dict preserves insertion order on update");
    }

    /* 11d. Compile-time lexer JPool live accounting & lim.max_string_bytes enforcement */
    {
        TriPiJinjaTemplate *t = NULL;
        /* Tiny compile mem budget rejected live in lex_template_chunks */
        tripi_jinja_limits_default(&lim);
        lim.max_compile_mem_bytes = 2048u;
        char many_tags[4096];
        size_t pos = 0;
        for (int i = 0; i < 200 && pos + 16 < sizeof(many_tags); i++) {
            pos += (size_t)snprintf(many_tags + pos, sizeof(many_tags) - pos, "{{ %d }}", i);
        }
        TriPiJinjaStatus rc = tripi_jinja_compile(many_tags, pos, &lim, &t, &err);
        CHECK(rc == TRIPI_JINJA_ERR_BUDGET_EXCEEDED && t == NULL,
              "lex_template_chunks must enforce max_compile_mem_bytes live, got %s",
              tripi_jinja_status_name(rc));

        /* Tiny compile mem budget rejected live in lex_expr_tokens */
        char many_toks[2048];
        pos = (size_t)snprintf(many_toks, sizeof(many_toks), "{{ 1");
        for (int i = 0; i < 200 && pos + 8 < sizeof(many_toks); i++) {
            pos += (size_t)snprintf(many_toks + pos, sizeof(many_toks) - pos, "+1");
        }
        pos += (size_t)snprintf(many_toks + pos, sizeof(many_toks) - pos, " }}");
        rc = tripi_jinja_compile(many_toks, pos, &lim, &t, &err);
        CHECK(rc == TRIPI_JINJA_ERR_BUDGET_EXCEEDED && t == NULL,
              "lex_expr_tokens must enforce max_compile_mem_bytes live, got %s",
              tripi_jinja_status_name(rc));

        /* Custom lim.max_string_bytes honored in lex_expr_tokens */
        tripi_jinja_limits_default(&lim);
        lim.max_string_bytes = 32u;
        const char *long_lit  = "{{ '0123456789012345678901234567890123456789' }}";
        const char *short_lit = "{{ '01234567890123456789' }}";
        rc = tripi_jinja_compile(long_lit, strlen(long_lit), &lim, &t, &err);
        CHECK(rc == TRIPI_JINJA_ERR_BUDGET_EXCEEDED && t == NULL,
              "lex_expr_tokens must honor lim.max_string_bytes=32, got %s",
              tripi_jinja_status_name(rc));
        rc = tripi_jinja_compile(short_lit, strlen(short_lit), &lim, &t, &err);
        CHECK(rc == TRIPI_JINJA_OK && t != NULL,
              "20-byte literal must compile under max_string_bytes=32, got %s",
              tripi_jinja_status_name(rc));
        tripi_jinja_template_free(t);
    }

    /* 11e. sha_json_canonical key-order invariance & nesting depth > 64 rejection */
    {
        const char *s1 = "{\"z\":1,\"a\":{\"d\":4,\"b\":2,\"c\":[{\"y\":1,\"x\":2},{\"k2\":\"v2\",\"k1\":\"v1\"}]},\"m\":true}";
        const char *s2 = "{\"m\":true,\"a\":{\"c\":[{\"x\":2,\"y\":1},{\"k1\":\"v1\",\"k2\":\"v2\"}],\"b\":2,\"d\":4},\"z\":1}";
        const char *s3 = "{\"m\":true,\"a\":{\"c\":[{\"x\":2,\"y\":9},{\"k1\":\"v1\",\"k2\":\"v2\"}],\"b\":2,\"d\":4},\"z\":1}";
        TriPiJson *j1 = tripi_json_parse(s1, strlen(s1));
        TriPiJson *j2 = tripi_json_parse(s2, strlen(s2));
        TriPiJson *j3 = tripi_json_parse(s3, strlen(s3));
        CHECK(j1 && j2 && j3, "parse canonical digest test JSONs");

        const char *src = "{{ x }}";
        TriPiJinjaDigestOptions o1, o2, o3;
        tripi_jinja_digest_options_init(&o1); o1.extra_vars_json = j1; o1.tools_json = j1;
        tripi_jinja_digest_options_init(&o2); o2.extra_vars_json = j2; o2.tools_json = j2;
        tripi_jinja_digest_options_init(&o3); o3.extra_vars_json = j3; o3.tools_json = j3;

        char h1[TRIPI_JINJA_DIGEST_HEX], h2[TRIPI_JINJA_DIGEST_HEX], h3[TRIPI_JINJA_DIGEST_HEX];
        CHECK(tripi_jinja_compute_digest(src, strlen(src), &o1, h1, NULL, 0) == TRIPI_JINJA_OK, "h1");
        CHECK(tripi_jinja_compute_digest(src, strlen(src), &o2, h2, NULL, 0) == TRIPI_JINJA_OK, "h2");
        CHECK(tripi_jinja_compute_digest(src, strlen(src), &o3, h3, NULL, 0) == TRIPI_JINJA_OK, "h3");
        CHECK(strcmp(h1, h2) == 0, "canonical digest must be key-order invariant");
        CHECK(strcmp(h1, h3) != 0, "canonical digest must detect nested value change");
        tripi_json_free(j1);
        tripi_json_free(j2);
        tripi_json_free(j3);

        /* Depth 64 succeeds; depth 65 fails with TRIPI_JINJA_ERR_DEPTH_EXCEEDED */
        TriPiJson nodes[67];
        TriPiJson *ptrs[66];
        memset(nodes, 0, sizeof(nodes));
        for (int d = 0; d < 66; d++) {
            ptrs[d] = &nodes[d + 1];
            nodes[d].type = TRIPI_JSON_ARRAY;
            nodes[d].v.arr.items = &ptrs[d];
            nodes[d].v.arr.len   = 1u;
            nodes[d].v.arr.cap   = 1u;
        }
        nodes[66].type = TRIPI_JSON_NULL;

        TriPiJinjaDigestOptions od;
        tripi_jinja_digest_options_init(&od);
        /* Root at nodes[2] -> leaf at depth 64 (valid) */
        od.extra_vars_json = &nodes[2];
        char hd[TRIPI_JINJA_DIGEST_HEX];
        CHECK(tripi_jinja_compute_digest(src, strlen(src), &od, hd, NULL, 0) == TRIPI_JINJA_OK,
              "depth 64 JSON must succeed in compute_digest");

        /* Root at nodes[1] -> leaf at depth 65 (> 64 -> DEPTH_EXCEEDED!) */
        od.extra_vars_json = &nodes[1];
        TriPiJinjaStatus drc = tripi_jinja_compute_digest(src, strlen(src), &od, hd, NULL, 0);
        CHECK(drc == TRIPI_JINJA_ERR_DEPTH_EXCEEDED && hd[0] == '\0',
              "depth 65 JSON must fail DEPTH_EXCEEDED (never collide to '0'), got %s",
              tripi_jinja_status_name(drc));

        /* Also test depth > 64 inside tools_json */
        tripi_jinja_digest_options_init(&od);
        od.tools_json = &nodes[0];
        drc = tripi_jinja_compute_digest(src, strlen(src), &od, hd, NULL, 0);
        CHECK(drc == TRIPI_JINJA_ERR_DEPTH_EXCEEDED && hd[0] == '\0',
              "depth 66 tools_json must fail DEPTH_EXCEEDED, got %s",
              tripi_jinja_status_name(drc));
    }

    g_pass++;
}

/* ============================================================================
 * 12. String Method Edge Cases: UTF-8 strip (S1-F3), split/rsplit maxsplit
 *     remainder whitespace (S1-F4), negative replace count (S1-F5)
 * ============================================================================ */

static void test_codex_string_method_fixes(void) {
    /* S1-F3: UTF-8 code-point aware strip/lstrip/rstrip/trim */
    render_simple_expect("{{ '\xC3\xA0x'.lstrip('\xC3\xA9') }}", NULL, "\xC3\xA0x", "s1f3_lstrip_shared_lead");
    render_simple_expect("{{ 'x\xC3\xA0'.rstrip('\xC3\xA9') }}", NULL, "x\xC3\xA0", "s1f3_rstrip_shared_lead");
    render_simple_expect("{{ '\xC3\xA9\xC3\xA0x\xC3\xA9'.strip('\xC3\xA9') }}", NULL, "\xC3\xA0x", "s1f3_strip_utf8");
    render_simple_expect("{{ '\xC3\xA9\xC3\xA0x\xC3\xA9' | trim('\xC3\xA9') }}", NULL, "\xC3\xA0x", "s1f3_trim_filter_utf8");
    render_simple_expect("{{ '\xF0\x9F\x9A\x80\xE4\xB8\xADhi\xE4\xB8\xAD\xF0\x9F\x9A\x80'.strip('\xF0\x9F\x9A\x80\xE4\xB8\xAD') }}",
                         NULL, "hi", "s1f3_strip_3b_4b_utf8");
    render_simple_expect("{{ '\xE4\xB8\xADx\xE4\xB8\xAD'.strip('\xE4\xB8\x81') }}",
                         NULL, "\xE4\xB8\xADx\xE4\xB8\xAD", "s1f3_strip_3b_shared_prefix");
    render_simple_expect("{{ ' a\xC3\xA9" "hi\xC3\xA9" "b '.strip(' ab\xC3\xA9') }}",
                         NULL, "hi", "s1f3_strip_mixed_ascii_utf8");

    /* S1-F4: Whitespace split/rsplit preserves untouched remainder whitespace on maxsplit */
    render_simple_expect("{{ '  a  b  c  '.split(none, 0) | tojson }}", NULL, "[\"a  b  c  \"]", "s1f4_split_max0");
    render_simple_expect("{{ '  a  b  c  '.split(none, 1) | tojson }}", NULL, "[\"a\", \"b  c  \"]", "s1f4_split_max1");
    render_simple_expect("{{ '  a  b  c  '.split(none, 2) | tojson }}", NULL, "[\"a\", \"b\", \"c  \"]", "s1f4_split_max2");
    render_simple_expect("{{ '  a  b  c  '.split(none, 3) | tojson }}", NULL, "[\"a\", \"b\", \"c\"]", "s1f4_split_max3");
    render_simple_expect("{{ '   '.split(none, 0) | tojson }}", NULL, "[]", "s1f4_split_ws_only");
    render_simple_expect("{{ '  a  b  c  '.rsplit(none, 0) | tojson }}", NULL, "[\"  a  b  c\"]", "s1f4_rsplit_max0");
    render_simple_expect("{{ '  a  b  c  '.rsplit(none, 1) | tojson }}", NULL, "[\"  a  b\", \"c\"]", "s1f4_rsplit_max1");
    render_simple_expect("{{ '  a  b  c  '.rsplit(none, 2) | tojson }}", NULL, "[\"  a\", \"b\", \"c\"]", "s1f4_rsplit_max2");
    render_simple_expect("{{ '  a  b  c  '.rsplit(none, 3) | tojson }}", NULL, "[\"a\", \"b\", \"c\"]", "s1f4_rsplit_max3");
    render_simple_expect("{{ '   '.rsplit(none, 0) | tojson }}", NULL, "[]", "s1f4_rsplit_ws_only");

    /* S1-F5: Negative replace count means unlimited; count == 0 performs zero replacements */
    render_simple_expect("{{ 'aaa'.replace('a', 'b', -1) }}", NULL, "bbb", "s1f5_replace_neg1");
    render_simple_expect("{{ 'aaa'.replace('a', 'b', -42) }}", NULL, "bbb", "s1f5_replace_neg42");
    render_simple_expect("{{ 'aaa'.replace('a', 'b', 0) }}", NULL, "aaa", "s1f5_replace_zero");
    render_simple_expect("{{ 'aaa'.replace('a', 'b', 2) }}", NULL, "bba", "s1f5_replace_pos2");
    render_simple_expect("{{ 'ab'.replace('', '-', -1) }}", NULL, "-a-b-", "s1f5_replace_empty_neg1");
    render_simple_expect("{{ 'ab'.replace('', '-', 0) }}", NULL, "ab", "s1f5_replace_empty_zero");
    render_simple_expect("{{ 'aaa' | replace('a', 'b', -1) }}", NULL, "bbb", "s1f5_filter_replace_neg1");
    render_simple_expect("{{ 'aaa' | replace('a', 'b', 0) }}", NULL, "aaa", "s1f5_filter_replace_zero");

    g_pass++;
}

int main(int argc, char **argv) {
    const char *fixture_dir = (argc > 1 && argv[1][0]) ? argv[1] : "tests/host/fixtures/jinja";

    test_hf_parity_fixtures(fixture_dir);
    test_tojson_formatting();
    test_whitespace_control();
    test_dialect_features();
    test_tool_args_and_c_messages();
    test_multimodal_capability_errors();
    test_source_and_mode_resolution();
    test_malformed_and_unsupported();
    test_resource_and_budget_limits();
    test_cache_digest_sensitivity();
    test_phase2b_hardening();
    test_codex_string_method_fixes();

    printf("[test_jinja_unit] %d suites passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
