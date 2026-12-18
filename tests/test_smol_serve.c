/*
 * test_smol_serve.c - Table-driven tests for SmolSwarm-9B / Qwen3.5 chat template,
 *                     XML tool-call parsing (non-streaming and SSE streaming),
 *                     and multi-turn prefix checkpoint reuse.
 */
#define _GNU_SOURCE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "tripi_json.h"
#include "tripi_tools.h"

/* ============================================================================
 * Test 1: JSON serializer + SmolSwarm-9B / Qwen3.5 chat template rendering
 * ============================================================================ */
int test_smol_serve_template_and_tools(void) {
    /* 1a. tripi_jb_json roundtrip */
    {
        const char *src = "{\"a\":1,\"b\":-2.5,\"c\":true,\"d\":false,\"e\":null,\"f\":[1,\"x\\ny\",{\"k\":\"v\"}]}";
        TriPiJson *j = tripi_json_parse(src, strlen(src));
        EXPECT(j != NULL, "parse roundtrip json");
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 128);
        tripi_jb_json(&jb, j);
        EXPECT(jb.buf != NULL && strcmp(jb.buf, src) == 0,
               "tripi_jb_json mismatch: got '%s'", jb.buf ? jb.buf : "(null)");
        tripi_jb_free(&jb);
        tripi_json_free(j);
    }

    /* 1b. Table-driven exact chat_template.jinja checks */
    typedef struct {
        const char *name;
        const char *msgs_json;
        const char *tools_json;
        const char *tool_choice_json;
        bool        enable_thinking;
        const char *expected;
    } TmplCase;

    static const char *const TOOLS_WEATHER =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]";

    static const char *const TOOLS_TWO =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}}]";

    const TmplCase cases[] = {
        {
            "simple_user_nothink",
            "[{\"role\":\"user\",\"content\":\"Hi\"}]",
            NULL, NULL, false,
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        },
        {
            "simple_user_think",
            "[{\"role\":\"user\",\"content\":\"Hi\"}]",
            NULL, NULL, true,
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        },
        {
            "system_and_array_content",
            "[{\"role\":\"system\",\"content\":\"  Be terse.  \"},"
            "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Hello \"},{\"type\":\"text\",\"text\":\"world\"}]}]",
            NULL, NULL, false,
            "<|im_start|>system\nBe terse.<|im_end|>\n"
            "<|im_start|>user\nHello world<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        },
        {
            "tool_choice_none_omits_tools",
            "[{\"role\":\"user\",\"content\":\"Hi\"}]",
            TOOLS_WEATHER, "\"none\"", false,
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        },
        {
            "multi_turn_tool_loop_last_query_index",
            "[{\"role\":\"user\",\"content\":\"Old q\"},"
            "{\"role\":\"assistant\",\"content\":\"Old a\"},"
            "{\"role\":\"user\",\"content\":\"Read a.c and b.c\"},"
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
              "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\",\\\"limit\\\":10}\"}},"
              "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":{\"path\":\"b.c\",\"tags\":[\"x\",\"y\"]}}}"
            "]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"int a;\"},"
            "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"int b;\"}]",
            NULL, NULL, false,
            "<|im_start|>user\nOld q<|im_end|>\n"
            "<|im_start|>assistant\nOld a<|im_end|>\n"
            "<|im_start|>user\nRead a.c and b.c<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            "<tool_call>\n<function=read>\n<parameter=path>\na.c\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=read>\n<parameter=path>\nb.c\n</parameter>\n<parameter=tags>\n[\"x\",\"y\"]\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>\nint a;\n</tool_response>\n<tool_response>\nint b;\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        },
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        TriPiJson *jm = tripi_json_parse(cases[i].msgs_json, strlen(cases[i].msgs_json));
        TriPiJson *jt = cases[i].tools_json ? tripi_json_parse(cases[i].tools_json, strlen(cases[i].tools_json)) : NULL;
        TriPiJson *jc = cases[i].tool_choice_json ? tripi_json_parse(cases[i].tool_choice_json, strlen(cases[i].tool_choice_json)) : NULL;
        EXPECT(jm != NULL, "case %s: parse msgs", cases[i].name);
        size_t rlen = 0;
        char *got = tripi_tools_render_qwen35(jm, jt, jc, cases[i].enable_thinking, true, 0, &rlen);
        EXPECT(got != NULL, "case %s: render failed", cases[i].name);
        EXPECT(strcmp(got, cases[i].expected) == 0,
               "case %s mismatch:\nGOT:\n%s\nEXP:\n%s", cases[i].name, got, cases[i].expected);
        free(got);
        tripi_json_free(jm);
        tripi_json_free(jt);
        tripi_json_free(jc);
    }

    /* 1c. Tools header + system prompt + forced tool_choice + byte-exact prefix slice */
    {
        const char *mjson =
            "[{\"role\":\"system\",\"content\":\"You are a coding agent.\"},"
            "{\"role\":\"user\",\"content\":\"Check main.c\"},"
            "{\"role\":\"assistant\",\"content\":\"Checking.\",\"tool_calls\":["
              "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"main.c\\\"}\"}}"
            "]},"
            "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"int main(){}\"}]";
        TriPiJson *jm = tripi_json_parse(mjson, strlen(mjson));
        TriPiJson *jt = tripi_json_parse(TOOLS_TWO, strlen(TOOLS_TWO));
        const char *fjson = "{\"type\":\"function\",\"function\":{\"name\":\"read\"}}";
        TriPiJson *jf = tripi_json_parse(fjson, strlen(fjson));
        EXPECT(jm && jt && jf, "parse tools+prefix fixtures");

        size_t full_len = 0, pfx_len = 0;
        char *full = tripi_tools_render_qwen35(jm, jt, NULL, false, true, 0, &full_len);
        size_t pmsgs = tripi_tools_prefix_msg_count(jm);
        EXPECT(pmsgs == 3u, "prefix_msg_count before trailing tool msg should be 3, got %zu", pmsgs);
        char *pfx = tripi_tools_render_qwen35(jm, jt, NULL, false, false, pmsgs, &pfx_len);
        EXPECT(full && pfx && pfx_len > 100u && pfx_len < full_len, "prefix slice sizes");
        EXPECT(memcmp(full, pfx, pfx_len) == 0, "prefix slice must be byte-exact prefix of full prompt");
        EXPECT(strstr(full, "<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"read\"") != NULL,
               "full prompt must include serialized tools");
        EXPECT(strstr(full, "</IMPORTANT>\n\nYou are a coding agent.<|im_end|>\n") != NULL,
               "system message must follow </IMPORTANT> with blank line");
        EXPECT(strstr(full, "Checking.\n\n<tool_call>\n<function=read>") != NULL,
               "assistant content + tool_call separated by blank line");

        /* Forced tool_choice filters tools to only 'read' */
        size_t flen = 0;
        char *forced = tripi_tools_render_qwen35(jm, jt, jf, false, true, 0, &flen);
        EXPECT(forced != NULL, "forced tool_choice render");
        EXPECT(strstr(forced, "\"name\":\"read\"") != NULL && strstr(forced, "\"name\":\"bash\"") == NULL,
               "forced tool_choice must filter to requested function");

        free(full);
        free(pfx);
        free(forced);
        tripi_json_free(jm);
        tripi_json_free(jt);
        tripi_json_free(jf);
    }

    return 0;
}

/* ============================================================================
 * Test 2: Non-streaming & SSE streaming tool-call parsing
 * ============================================================================ */
typedef struct {
    TriPiJsonBuf reasoning;
    TriPiJsonBuf content;
    int          n_heads;
    int          n_args;
    char         ids[8][64];
    char         names[8][64];
    char         args[8][1024];
} StreamCollect;

static void on_sse_delta(const TriPiSseDelta *d, void *user) {
    StreamCollect *c = (StreamCollect *)user;
    if (d->kind == TRIPI_SSE_DELTA_REASONING) {
        tripi_jb_raw(&c->reasoning, d->data, d->len);
    } else if (d->kind == TRIPI_SSE_DELTA_CONTENT) {
        tripi_jb_raw(&c->content, d->data, d->len);
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_HEAD) {
        if (d->tool_index >= 0 && d->tool_index < 8) {
            snprintf(c->ids[d->tool_index], sizeof(c->ids[0]), "%s", d->id ? d->id : "");
            snprintf(c->names[d->tool_index], sizeof(c->names[0]), "%s", d->name ? d->name : "");
        }
        c->n_heads++;
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_ARGS) {
        if (d->tool_index >= 0 && d->tool_index < 8) {
            snprintf(c->args[d->tool_index], sizeof(c->args[0]), "%.*s", (int)d->len, d->data ? d->data : "");
        }
        c->n_args++;
    }
}

int test_smol_serve_tool_parse_and_stream(void) {
    const char *schema_json =
        "["
        "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\",\"properties\":{"
          "\"path\":{\"type\":\"string\"},\"offset\":{\"type\":\"integer\"},\"limit\":{\"type\":\"integer\"}}}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"write\",\"parameters\":{\"type\":\"object\",\"properties\":{"
          "\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"},\"overwrite\":{\"type\":\"boolean\"}}}}}"
        "]";
    TriPiJson *jtools = tripi_json_parse(schema_json, strlen(schema_json));
    EXPECT(jtools != NULL, "parse schema");

    /* 2a. Schema-aware typing + multiline code + string-typed numeric content */
    {
        const char *out_text =
            "Writing the file now.\n\n"
            "<tool_call>\n"
            "<function=write>\n"
            "<parameter=path>\n"
            "hello.c\n"
            "</parameter>\n"
            "<parameter=content>\n"
            "#include <stdio.h>\n"
            "int main(void) {\n"
            "    return 123;\n"
            "}\n"
            "</parameter>\n"
            "<parameter=overwrite>\n"
            "true\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=read>\n"
            "<parameter=path>\n"
            "12345\n"
            "</parameter>\n"
            "<parameter=offset>\n"
            "1\n"
            "</parameter>\n"
            "<parameter=limit>\n"
            "50\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>";

        TriPiToolParseResult res;
        EXPECT(tripi_tools_parse_output(out_text, strlen(out_text), jtools, 7, 0, &res) == 0, "parse output");
        EXPECT(res.content != NULL && strcmp(res.content, "Writing the file now.") == 0,
               "leading content mismatch: '%s'", res.content ? res.content : "(null)");
        EXPECT(res.n_calls == 2, "expected 2 tool calls, got %d", res.n_calls);
        EXPECT(strcmp(res.calls[0].id, "call_7_0") == 0, "call 0 id");
        EXPECT(strcmp(res.calls[0].name, "write") == 0, "call 0 name");
        EXPECT(strcmp(res.calls[1].id, "call_7_1") == 0, "call 1 id");
        EXPECT(strcmp(res.calls[1].name, "read") == 0, "call 1 name");

        /* Validate arguments are valid JSON with exact schema types */
        TriPiJson *a0 = tripi_json_parse(res.calls[0].arguments, strlen(res.calls[0].arguments));
        EXPECT(a0 && a0->type == TRIPI_JSON_OBJECT, "call 0 args valid json");
        EXPECT(strcmp(tripi_json_get_str(a0, "path", ""), "hello.c") == 0, "call 0 path");
        EXPECT(strcmp(tripi_json_get_str(a0, "content", ""),
                      "#include <stdio.h>\nint main(void) {\n    return 123;\n}") == 0,
               "call 0 multiline content preserved");
        const TriPiJson *ow = tripi_json_get(a0, "overwrite");
        EXPECT(ow && ow->type == TRIPI_JSON_BOOL && ow->v.b == true, "call 0 overwrite bool");
        tripi_json_free(a0);

        TriPiJson *a1 = tripi_json_parse(res.calls[1].arguments, strlen(res.calls[1].arguments));
        EXPECT(a1 && a1->type == TRIPI_JSON_OBJECT, "call 1 args valid json");
        const TriPiJson *p1 = tripi_json_get(a1, "path");
        EXPECT(p1 && p1->type == TRIPI_JSON_STRING && strcmp(p1->v.str.s, "12345") == 0,
               "string-typed numeric path stays JSON string");
        const TriPiJson *off1 = tripi_json_get(a1, "offset");
        const TriPiJson *lim1 = tripi_json_get(a1, "limit");
        EXPECT(off1 && off1->type == TRIPI_JSON_NUMBER && (int)off1->v.num == 1, "offset integer");
        EXPECT(lim1 && lim1->type == TRIPI_JSON_NUMBER && (int)lim1->v.num == 50, "limit integer");
        tripi_json_free(a1);

        /* Verify byte-by-byte streaming parser produces identical tool calls! */
        StreamCollect sc;
        memset(&sc, 0, sizeof(sc));
        tripi_jb_init(&sc.reasoning, 64);
        tripi_jb_init(&sc.content, 64);
        TriPiToolStreamParser sp;
        tripi_tool_stream_init(&sp, jtools, 7, 0, true, false, on_sse_delta, &sc);
        size_t olen = strlen(out_text);
        for (size_t i = 0; i < olen; i++) {
            tripi_tool_stream_feed(&sp, out_text + i, 1u);
        }
        tripi_tool_stream_finish(&sp);
        EXPECT(sp.n_tool_calls == 2 && sc.n_heads == 2 && sc.n_args == 2,
               "streaming 1-byte chunks: n_calls=%d heads=%d args=%d", sp.n_tool_calls, sc.n_heads, sc.n_args);
        EXPECT(strcmp(sc.ids[0], res.calls[0].id) == 0 && strcmp(sc.names[0], res.calls[0].name) == 0 &&
               strcmp(sc.args[0], res.calls[0].arguments) == 0, "streaming call 0 parity");
        EXPECT(strcmp(sc.ids[1], res.calls[1].id) == 0 && strcmp(sc.names[1], res.calls[1].name) == 0 &&
               strcmp(sc.args[1], res.calls[1].arguments) == 0, "streaming call 1 parity");
        tripi_tool_stream_free(&sp);
        tripi_jb_free(&sc.reasoning);
        tripi_jb_free(&sc.content);

        /* parallel_tool_calls=false (max_calls=1) caps to 1 call */
        TriPiToolParseResult res1;
        EXPECT(tripi_tools_parse_output(out_text, strlen(out_text), jtools, 7, 1, &res1) == 0, "max_calls=1");
        EXPECT(res1.n_calls == 1 && strcmp(res1.calls[0].name, "write") == 0, "capped to 1 call");
        tripi_tool_parse_result_free(&res1);
        tripi_tool_parse_result_free(&res);
    }

    /* 2b. Streaming with starts_in_think=true + tool call */
    {
        const char *think_out =
            "Plan: read file.\n</think>\n\n"
            "<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>";
        StreamCollect sc;
        memset(&sc, 0, sizeof(sc));
        tripi_jb_init(&sc.reasoning, 64);
        tripi_jb_init(&sc.content, 64);
        TriPiToolStreamParser sp;
        tripi_tool_stream_init(&sp, jtools, 9, 0, true, true, on_sse_delta, &sc);
        /* Feed in 3-byte chunks to split tags across boundaries */
        size_t n = strlen(think_out);
        for (size_t i = 0; i < n; i += 3u) {
            size_t ch = (i + 3u <= n) ? 3u : (n - i);
            tripi_tool_stream_feed(&sp, think_out + i, ch);
        }
        tripi_tool_stream_finish(&sp);
        EXPECT(strcmp(sc.reasoning.buf, "Plan: read file.\n") == 0,
               "streaming reasoning mismatch: '%s'", sc.reasoning.buf);
        EXPECT(sc.content.len == 0, "no spurious content between </think> and <tool_call>");
        EXPECT(sp.n_tool_calls == 1 && strcmp(sc.names[0], "read") == 0 &&
               strcmp(sc.args[0], "{\"path\":\"README.md\"}") == 0, "streaming think+tool parity");
        tripi_tool_stream_free(&sp);
        tripi_jb_free(&sc.reasoning);
        tripi_jb_free(&sc.content);
    }

    tripi_json_free(jtools);
    return 0;
}
