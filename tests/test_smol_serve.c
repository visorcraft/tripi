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
#include "tripi_engine_c.h"
#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_scheduler.h"
#include "tripi_tokenizer.h"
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

    /* 1d. Token-level validation against SmolSwarm-9B GGUF tokenizer when present on board */
    {
        char root[512], smol_path[1024];
        resolve_models_root(root, sizeof(root));
        snprintf(smol_path, sizeof(smol_path), "%s/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf", root);
        if (path_is_file(smol_path)) {
            TriPiGguf *g = tripi_gguf_open(smol_path);
            EXPECT(g != NULL, "open SmolSwarm-9B GGUF for tokenizer validation");
            TriPiTokenizer *tok = tripi_tok_from_gguf(g);
            EXPECT(tok != NULL, "load SmolSwarm-9B tokenizer");

            const char *mjson =
                "[{\"role\":\"system\",\"content\":\"Be concise.\"},"
                "{\"role\":\"user\",\"content\":\"Read main.c\"},"
                "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
                  "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"main.c\\\"}\"}}"
                "]},"
                "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"int main(void){return 0;}\"}]";
            TriPiJson *jm = tripi_json_parse(mjson, strlen(mjson));
            TriPiJson *jt = tripi_json_parse(TOOLS_TWO, strlen(TOOLS_TWO));
            EXPECT(jm && jt, "parse smol tok fixtures");

            size_t flen = 0, plen = 0;
            char *full = tripi_tools_render_qwen35(jm, jt, NULL, false, true, 0, &flen);
            size_t pmsgs = tripi_tools_prefix_msg_count(jm);
            char *pfx  = tripi_tools_render_qwen35(jm, jt, NULL, false, false, pmsgs, &plen);
            EXPECT(full && pfx && plen < flen, "render smol tok prompt+prefix");

            int32_t *fids = NULL, *pids = NULL;
            int32_t fn = tripi_tok_encode(tok, full, flen, -1, true, &fids);
            int32_t pn = tripi_tok_encode(tok, pfx,  plen, -1, true, &pids);
            EXPECT(fn > 40 && pn > 20 && pn < fn, "encode smol prompt (%d) and prefix (%d)", fn, pn);
            EXPECT(memcmp(fids, pids, (size_t)pn * sizeof(int32_t)) == 0,
                   "SmolSwarm-9B token-level prefix must match full prompt without BPE seam breaks");

            /* Verify special tokens <|im_start|> and <|im_end|> encode to single tokens */
            int32_t *s_ids = NULL, *e_ids = NULL;
            int32_t sn = tripi_tok_encode(tok, "<|im_start|>", 12, 0, true, &s_ids);
            int32_t en = tripi_tok_encode(tok, "<|im_end|>", 10, 0, true, &e_ids);
            EXPECT(sn == 1 && en == 1 && fids[0] == s_ids[0] && pids[pn - 2] == e_ids[0],
                   "SmolSwarm special tokens: sn=%d en=%d fids[0]=%d im_start=%d",
                   sn, en, fids[0], sn > 0 ? s_ids[0] : -1);

            free(s_ids);
            free(e_ids);
            free(fids);
            free(pids);
            free(full);
            free(pfx);
            tripi_json_free(jm);
            tripi_json_free(jt);
            tripi_tok_free(tok);
            tripi_gguf_close(g);
        }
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

/* ============================================================================
 * Test 3: 4-agent multi-turn scheduler prefix checkpoint reuse & eviction
 * ============================================================================ */
int test_smol_serve_sched_multiturn(void) {
    char root[512], lfm_path[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(lfm_path, sizeof(lfm_path), "%s/bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf", root);
    if (!path_is_file(lfm_path)) { g_skip++; return 0; }

    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path       = lfm_path;
    cfg.tmax            = 512;
    cfg.n_threads       = 4;
    cfg.kv_type         = 1;
    cfg.npu_policy      = TRIPI_POLICY_OFF;
    cfg.gpu_head_policy = TRIPI_POLICY_OFF;
    TriPiEngine *eng = tripi_engine_create(&cfg);
    EXPECT(eng != NULL, "create LFM2 engine for multi-turn scheduler test");

    const TriPiTokenizer *tok = tripi_engine_tokenizer(eng);
    TriPiSchedulerConfig scfg;
    tripi_scheduler_config_default(&scfg);
    scfg.max_batch        = 4;
    scfg.max_total_slots  = 12;
    scfg.max_prefix_slots = 4; /* Exactly 4 slots for 4 concurrent agents -> must not thrash! */
    scfg.force_batch_path = true;

    TriPiScheduler *sched = tripi_scheduler_create(eng, &scfg);
    EXPECT(sched != NULL, "create scheduler");

    /* Build 4 distinct agent conversations sharing a system prefix */
    const char *sys_pfx =
        "System: You are a coding swarm agent with read, edit, write, and bash tools. "
        "Keep answers concise and deterministic.\n";
    int32_t *sys_ids = NULL;
    int32_t sys_n = tripi_tok_encode(tok, sys_pfx, strlen(sys_pfx), -1, true, &sys_ids);
    EXPECT(sys_n >= 16, "encode shared system prefix");

    int32_t *t1_ids[4] = {0}, *t2_ids[4] = {0};
    int32_t  t1_n[4]   = {0},  t2_n[4]   = {0};
    int32_t *gen1[4]   = {0};
    int      ngen1[4]  = {0};

    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new     = 6;
    gp.temperature = 0.0f;
    gp.mtp_policy  = TRIPI_POLICY_OFF;
    gp.pld_policy  = TRIPI_POLICY_OFF;

    /* Turn 1: submit all 4 agents concurrently */
    TriPiSchedReq *reqs1[4] = {0};
    for (int a = 0; a < 4; a++) {
        char buf[512];
        snprintf(buf, sizeof(buf), "%sUser: Agent %d task: inspect module_%d.c and summarize.\nAssistant: ",
                 sys_pfx, a, a);
        t1_n[a] = tripi_tok_encode(tok, buf, strlen(buf), -1, true, &t1_ids[a]);
        EXPECT(t1_n[a] > sys_n + 4, "encode agent turn 1");

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids           = t1_ids[a];
        sub.n_prompt             = t1_n[a];
        sub.prefix_len           = sys_n;
        sub.save_turn_checkpoint = true;
        snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "qwen35");
        snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "default");
        sub.gp = gp;
        reqs1[a] = tripi_scheduler_submit(sched, &sub);
        EXPECT(reqs1[a] != NULL, "submit turn 1 agent %d", a);
    }

    for (int a = 0; a < 4; a++) {
        TriPiGenStats st;
        EXPECT(tripi_sched_req_wait_done(reqs1[a], &gen1[a], &ngen1[a], &st) == 0, "wait turn 1 agent %d", a);
        EXPECT(ngen1[a] >= 2, "agent %d generated >= 2 tokens", a);
        tripi_sched_req_release(reqs1[a]);
    }

    /* Turn 2: each agent extends its own Turn 1 prompt + generated tokens with a new tool response */
    const char *tool_sfx = "\n<tool_response>\nOK\n</tool_response>\nAssistant: ";
    int32_t *sfx_ids = NULL;
    int32_t sfx_n = tripi_tok_encode(tok, tool_sfx, strlen(tool_sfx), 0, true, &sfx_ids);
    EXPECT(sfx_n >= 4, "encode tool suffix");

    TriPiSchedReq *reqs2[4] = {0};
    for (int a = 0; a < 4; a++) {
        int32_t prev_len = t1_n[a] + ngen1[a];
        t2_n[a] = prev_len + sfx_n;
        t2_ids[a] = (int32_t *)malloc((size_t)t2_n[a] * sizeof(int32_t));
        EXPECT(t2_ids[a] != NULL, "alloc turn 2 ids");
        memcpy(t2_ids[a], t1_ids[a], (size_t)t1_n[a] * sizeof(int32_t));
        memcpy(t2_ids[a] + t1_n[a], gen1[a], (size_t)ngen1[a] * sizeof(int32_t));
        memcpy(t2_ids[a] + prev_len, sfx_ids, (size_t)sfx_n * sizeof(int32_t));

        TriPiSchedSubmit sub;
        memset(&sub, 0, sizeof(sub));
        sub.prompt_ids           = t2_ids[a];
        sub.n_prompt             = t2_n[a];
        sub.prefix_len           = prev_len;
        sub.save_turn_checkpoint = true;
        snprintf(sub.prefix_id.template_id, sizeof(sub.prefix_id.template_id), "qwen35");
        snprintf(sub.prefix_id.tenant_id, sizeof(sub.prefix_id.tenant_id), "default");
        sub.gp = gp;
        reqs2[a] = tripi_scheduler_submit(sched, &sub);
        EXPECT(reqs2[a] != NULL, "submit turn 2 agent %d", a);
    }

    int t2_hits = 0;
    for (int a = 0; a < 4; a++) {
        TriPiGenStats st;
        int32_t *g2 = NULL;
        int ng2 = 0;
        EXPECT(tripi_sched_req_wait_done(reqs2[a], &g2, &ng2, &st) == 0, "wait turn 2 agent %d", a);
        if (tripi_sched_req_was_prefix_hit(reqs2[a])) t2_hits++;
        free(g2);
        tripi_sched_req_release(reqs2[a]);
    }

    TriPiSchedStats sst;
    tripi_scheduler_stats(sched, &sst);
    EXPECT(t2_hits == 4, "all 4 agents must hit Turn 1 checkpoints on Turn 2, got %d/4 (hits=%llu misses=%llu evict=%llu)",
           t2_hits, (unsigned long long)sst.prefix_hits, (unsigned long long)sst.prefix_misses,
           (unsigned long long)sst.prefix_evictions);
    EXPECT(sst.prefix_entries <= 4, "prefix_entries must respect max_prefix_slots=4, got %d", sst.prefix_entries);

    for (int a = 0; a < 4; a++) {
        free(t1_ids[a]);
        free(t2_ids[a]);
        free(gen1[a]);
    }
    free(sys_ids);
    free(sfx_ids);
    tripi_scheduler_destroy(sched);
    tripi_engine_destroy(eng);
    return 0;
}

int test_qwen_json_tool_parse(void) {
    const char *object_form =
        "I'll read it.\n"
        "<tool_call>\n"
        "{\"name\": \"read\", \"arguments\": {\"path\": \"a.c\", \"limit\": 10}}\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"b.c\\\"}\"}\n"
        "</tool_call>";
    TriPiToolParseResult res;
    memset(&res, 0, sizeof(res));
    EXPECT(tripi_tools_parse_output(object_form, strlen(object_form), NULL, 4, 0, &res) == 0,
           "json parse rc");
    EXPECT(res.content != NULL && strcmp(res.content, "I'll read it.") == 0,
           "leading content: '%s'", res.content ? res.content : "(null)");
    EXPECT(res.n_calls == 2, "two json calls, got %d", res.n_calls);
    EXPECT(strcmp(res.calls[0].id, "call_4_0") == 0, "id 0");
    EXPECT(strcmp(res.calls[0].name, "read") == 0, "name 0");
    EXPECT(strcmp(res.calls[0].arguments, "{\"path\":\"a.c\",\"limit\":10}") == 0,
           "object arguments: '%s'", res.calls[0].arguments ? res.calls[0].arguments : "(null)");
    EXPECT(strcmp(res.calls[1].id, "call_4_1") == 0, "id 1");
    EXPECT(strcmp(res.calls[1].arguments, "{\"path\":\"b.c\"}") == 0,
           "string arguments unwrapped: '%s'", res.calls[1].arguments ? res.calls[1].arguments : "(null)");
    tripi_tool_parse_result_free(&res);

    const char *nested =
        "<tool_call>\n"
        "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":{\"path\":\"c.c\"}}}\n"
        "</tool_call>";
    EXPECT(tripi_tools_parse_output(nested, strlen(nested), NULL, 5, 0, &res) == 0, "nested rc");
    EXPECT(res.n_calls == 1 && strcmp(res.calls[0].name, "read") == 0, "nested name");
    EXPECT(strcmp(res.calls[0].arguments, "{\"path\":\"c.c\"}") == 0, "nested arguments");
    tripi_tool_parse_result_free(&res);

    const char *empty_args = "<tool_call>\n{\"name\":\"read\"}\n</tool_call>";
    EXPECT(tripi_tools_parse_output(empty_args, strlen(empty_args), NULL, 6, 0, &res) == 0, "empty rc");
    EXPECT(res.n_calls == 1 && strcmp(res.calls[0].arguments, "{}") == 0, "missing arguments is {}");
    tripi_tool_parse_result_free(&res);

    const char *bad = "nope <tool_call>\nnot-json\n</tool_call>";
    EXPECT(tripi_tools_parse_output(bad, strlen(bad), NULL, 7, 0, &res) == 0, "bad rc");
    EXPECT(res.n_calls == 0, "malformed json is not a call");
    EXPECT(res.content != NULL && strstr(res.content, "<tool_call>") != NULL, "malformed block kept as text");
    tripi_tool_parse_result_free(&res);

    const char *mixed =
        "<think>\nreason\n</think>\n\n"
        "<tool_call>\n<function=read>\n<parameter=path>\na.c\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"b.c\"}}\n</tool_call>";
    EXPECT(tripi_tools_parse_output(mixed, strlen(mixed), NULL, 8, 0, &res) == 0, "mixed rc");
    EXPECT(res.reasoning_content != NULL && strcmp(res.reasoning_content, "reason") == 0, "think split");
    EXPECT(res.n_calls == 2, "xml then json, got %d", res.n_calls);
    EXPECT(strcmp(res.calls[0].name, "read") == 0 && strcmp(res.calls[0].arguments, "{\"path\":\"a.c\"}") == 0,
           "xml call still schema-free string");
    EXPECT(strcmp(res.calls[1].arguments, "{\"path\":\"b.c\"}") == 0, "second call is json");
    tripi_tool_parse_result_free(&res);

    const char *capped =
        "<tool_call>\n{\"name\":\"read\",\"arguments\":{}}\n</tool_call>\n"
        "<tool_call>\n{\"name\":\"bash\",\"arguments\":{}}\n</tool_call>";
    EXPECT(tripi_tools_parse_output(capped, strlen(capped), NULL, 9, 1, &res) == 0, "cap rc");
    EXPECT(res.n_calls == 1 && strcmp(res.calls[0].name, "read") == 0, "max_calls=1");
    tripi_tool_parse_result_free(&res);
    return 0;
}

int test_qwen_json_tool_stream(void) {
    const char *text =
        "Plan.\n</think>\n\n"
        "Reading.\n"
        "<tool_call>\n"
        "{\"name\": \"read\", \"arguments\": {\"path\": \"a.c\", \"limit\": 10}}\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "{\"name\":\"bash\",\"arguments\":{}}\n"
        "</tool_call>";

    TriPiToolParseResult res;
    EXPECT(tripi_tools_parse_output(text, strlen(text), NULL, 11, 0, &res) == 0, "batch rc");

    StreamCollect sc;
    memset(&sc, 0, sizeof(sc));
    tripi_jb_init(&sc.reasoning, 64);
    tripi_jb_init(&sc.content, 64);
    TriPiToolStreamParser sp;
    tripi_tool_stream_init(&sp, NULL, 11, 0, true, true, on_sse_delta, &sc);
    size_t n = strlen(text);
    for (size_t i = 0; i < n; i++) tripi_tool_stream_feed(&sp, text + i, 1u);
    tripi_tool_stream_finish(&sp);

    EXPECT(sp.n_tool_calls == 2 && sc.n_heads == 2 && sc.n_args == 2,
           "1-byte stream n=%d heads=%d args=%d", sp.n_tool_calls, sc.n_heads, sc.n_args);
    EXPECT(strcmp(sc.reasoning.buf, "Plan.\n") == 0, "reasoning '%s'", sc.reasoning.buf);
    EXPECT(sc.content.buf && strcmp(sc.content.buf, "Reading.\n") == 0,
           "content '%s'", sc.content.buf ? sc.content.buf : "(null)");
    EXPECT(strcmp(sc.names[0], res.calls[0].name) == 0 && strcmp(sc.args[0], res.calls[0].arguments) == 0,
           "stream call 0");
    EXPECT(strcmp(sc.args[0], "{\"path\":\"a.c\",\"limit\":10}") == 0, "canonical args");
    EXPECT(strcmp(sc.names[1], "bash") == 0 && strcmp(sc.args[1], "{}") == 0, "second call");
    tripi_tool_stream_free(&sp);
    tripi_jb_free(&sc.reasoning);
    tripi_jb_free(&sc.content);
    tripi_tool_parse_result_free(&res);

    /* HEAD is emitted once "name" is complete, before </tool_call>. */
    memset(&sc, 0, sizeof(sc));
    tripi_jb_init(&sc.reasoning, 32);
    tripi_jb_init(&sc.content, 32);
    tripi_tool_stream_init(&sp, NULL, 12, 0, true, false, on_sse_delta, &sc);
    const char *partial = "<tool_call>\n{\"name\":\"read\",\"arguments\":";
    tripi_tool_stream_feed(&sp, partial, strlen(partial));
    EXPECT(sc.n_heads == 1 && sc.n_args == 0 && strcmp(sc.names[0], "read") == 0,
           "early head heads=%d args=%d name=%s", sc.n_heads, sc.n_args, sc.names[0]);
    const char *rest = "{\"path\":\"z\"}}\n</tool_call>";
    tripi_tool_stream_feed(&sp, rest, strlen(rest));
    tripi_tool_stream_finish(&sp);
    EXPECT(sc.n_args == 1 && strcmp(sc.args[0], "{\"path\":\"z\"}") == 0, "args after close");
    tripi_tool_stream_free(&sp);
    tripi_jb_free(&sc.reasoning);
    tripi_jb_free(&sc.content);

    /* 3-byte splits across tags, plus a malformed block that stays content. */
    const char *chunked =
        "<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"a.c\"}}\n</tool_call>"
        "<tool_call>\nNOPE\n</tool_call>";
    memset(&sc, 0, sizeof(sc));
    tripi_jb_init(&sc.reasoning, 32);
    tripi_jb_init(&sc.content, 64);
    tripi_tool_stream_init(&sp, NULL, 13, 0, true, false, on_sse_delta, &sc);
    n = strlen(chunked);
    for (size_t i = 0; i < n; i += 3u) {
        size_t ch = (i + 3u <= n) ? 3u : (n - i);
        tripi_tool_stream_feed(&sp, chunked + i, ch);
    }
    tripi_tool_stream_finish(&sp);
    EXPECT(sp.n_tool_calls == 1 && strcmp(sc.names[0], "read") == 0, "one good call");
    EXPECT(sc.content.buf && strstr(sc.content.buf, "NOPE") != NULL, "bad block kept");
    tripi_tool_stream_free(&sp);
    tripi_jb_free(&sc.reasoning);
    tripi_jb_free(&sc.content);
    return 0;
}

int test_qwen4_tool_render(void) {
    static const char *const TOOLS =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]";
    const char *tool_json =
        "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}";

    /* No tools: byte-identical to tripi_chat_render for both think modes. */
    {
        const char *msgs_json = "[{\"role\":\"system\",\"content\":\"Be terse.\"},{\"role\":\"user\",\"content\":\"Hi\"}]";
        TriPiJson *jm = tripi_json_parse(msgs_json, strlen(msgs_json));
        EXPECT(jm != NULL, "parse identity msgs");
        TriPiChatMessage msgs[2];
        msgs[0].role = "system"; msgs[0].content = "Be terse.";
        msgs[1].role = "user";   msgs[1].content = "Hi";
        size_t llen = 0, rlen = 0;
        char *legacy = tripi_chat_render("qwen4exp", NULL, msgs, 2, false, &llen);
        char *got = tripi_tools_render_qwen4(jm, NULL, NULL, TRIPI_TOOL_FMT_JSON, "off", true, 0, &rlen);
        EXPECT(got && legacy && strcmp(got, legacy) == 0, "off identity\nGOT:\n%s\nLEGACY:\n%s",
               got ? got : "(null)", legacy ? legacy : "(null)");
        free(got); free(legacy);
        legacy = tripi_chat_render("qwen4exp", NULL, msgs, 2, true, &llen);
        got = tripi_tools_render_qwen4(jm, NULL, NULL, TRIPI_TOOL_FMT_JSON, "high", true, 0, &rlen);
        EXPECT(got && legacy && strcmp(got, legacy) == 0, "high identity\nGOT:\n%s", got ? got : "(null)");
        free(got); free(legacy);
        tripi_json_free(jm);
    }

    TriPiJson *jt = tripi_json_parse(TOOLS, strlen(TOOLS));
    TriPiJson *jm = tripi_json_parse("[{\"role\":\"user\",\"content\":\"Hi\"}]", strlen("[{\"role\":\"user\",\"content\":\"Hi\"}]"));
    EXPECT(jt && jm, "parse tools case");
    size_t rlen = 0;
    char *got = tripi_tools_render_qwen4(jm, jt, NULL, TRIPI_TOOL_FMT_JSON, "off", true, 0, &rlen);
    const char *exp_json =
        "<|im_start|>system\nReasoning effort is set to off.\n\n"
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    EXPECT(got != NULL && strncmp(got, exp_json, strlen(exp_json)) == 0, "json tools header");
    EXPECT(strstr(got, tool_json) != NULL, "tool schema embedded");
    EXPECT(strstr(got,
        "</tools>\n\nFor each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>") != NULL,
        "json example and generation prefill:\n%s", got ? got : "(null)");
    EXPECT(strstr(got, "<IMPORTANT>") == NULL, "qwen4 json prompt has no qwen35 IMPORTANT block");
    free(got);

    got = tripi_tools_render_qwen4(jm, jt, NULL, TRIPI_TOOL_FMT_XML, "low", true, 0, &rlen);
    EXPECT(got && strstr(got, "Reasoning effort is set to low.") != NULL, "low effort");
    EXPECT(strstr(got, "If you choose to call a function, use exactly this format:\n<tool_call>\n"
                       "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                       "</parameter>\n</function>\n</tool_call><|im_end|>\n") != NULL,
           "official xml example");
    EXPECT(strcmp(got + strlen(got) - strlen("<|im_start|>assistant\n<think>"),
                  "<|im_start|>assistant\n<think>") == 0, "low/high prefill opens think");
    free(got);

    TriPiJson *jc = tripi_json_parse("\"none\"", 6);
    got = tripi_tools_render_qwen4(jm, jt, jc, TRIPI_TOOL_FMT_JSON, "off", true, 0, &rlen);
    EXPECT(got && strstr(got, "# Tools") == NULL, "tool_choice none omits tools");
    EXPECT(strcmp(got,
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>") == 0, "none matches bare qwen4");
    free(got);
    tripi_json_free(jc);
    tripi_json_free(jm);
    tripi_json_free(jt);

    const char *loop =
        "[{\"role\":\"user\",\"content\":\"Read a.c\"},"
        "{\"role\":\"assistant\",\"content\":\"Checking.\",\"tool_calls\":["
          "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"}}"
        "]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"int a;\"}]";
    jm = tripi_json_parse(loop, strlen(loop));
    got = tripi_tools_render_qwen4(jm, NULL, NULL, TRIPI_TOOL_FMT_JSON, "off", true, 0, &rlen);
    EXPECT(got && strstr(got,
        "<|im_start|>assistant\n<think></think>Checking.\n"
        "<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"a.c\"}}\n</tool_call><|im_end|>\n"
        "<|im_start|>tool\nint a;<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>") != NULL,
        "json history loop:\n%s", got ? got : "(null)");
    free(got);

    /* Prefix slice is a byte prefix of the full prompt. */
    got = tripi_tools_render_qwen4(jm, NULL, NULL, TRIPI_TOOL_FMT_JSON, "off", true, 0, &rlen);
    size_t plen = 0;
    char *pre = tripi_tools_render_qwen4(jm, NULL, NULL, TRIPI_TOOL_FMT_JSON, "off", false, 1, &plen);
    EXPECT(got && pre && plen > 0 && plen < rlen && memcmp(got, pre, plen) == 0, "prefix is a byte prefix");
    EXPECT(pre && strstr(pre, "<|im_start|>assistant\n<think></think>") == NULL, "prefix has no generation prefill");
    free(got);
    free(pre);
    tripi_json_free(jm);
    return 0;
}

int test_chatml_json_tool_render(void) {
    const char *hi = "[{\"role\":\"user\",\"content\":\"Hi\"}]";
    TriPiJson *jm = tripi_json_parse(hi, strlen(hi));
    TriPiChatMessage msg;
    msg.role = "user";
    msg.content = "Hi";
    size_t llen = 0, rlen = 0;
    char *legacy = tripi_chat_render("llama", "chatml", &msg, 1, false, &llen);
    char *got = tripi_tools_render_json_chatml(jm, NULL, NULL, false, true, 0, &rlen);
    EXPECT(got && legacy && strcmp(got, legacy) == 0, "chatml identity\nGOT:\n%s", got ? got : "(null)");
    free(got);
    free(legacy);

    const char *tools =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}}]";
    TriPiJson *jt = tripi_json_parse(tools, strlen(tools));
    got = tripi_tools_render_json_chatml(jm, jt, NULL, false, true, 0, &rlen);
    EXPECT(got && strstr(got, "You are a helpful assistant.") == NULL, "tools replace the default persona");
    EXPECT(strstr(got, "<tools>\n{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}}\n</tools>") != NULL,
           "schema line");
    EXPECT(strcmp(got + strlen(got) - strlen("<|im_start|>assistant\n"), "<|im_start|>assistant\n") == 0,
           "generation prompt");
    free(got);

    const char *loop =
        "[{\"role\":\"system\",\"content\":\"Be terse.\"},"
        "{\"role\":\"user\",\"content\":\"Read\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
          "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":{\"path\":\"a.c\"}}}"
        "]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"int a;\"}]";
    TriPiJson *jl = tripi_json_parse(loop, strlen(loop));
    got = tripi_tools_render_json_chatml(jl, jt, NULL, true, true, 0, &rlen);
    EXPECT(got && strstr(got, "<|im_start|>system\nBe terse.\n\n# Tools\n") == got, "system then tools");
    EXPECT(strstr(got, "<|im_start|>assistant\n<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"a.c\"}}\n</tool_call><|im_end|>\n") != NULL,
           "assistant json call");
    EXPECT(strstr(got, "<|im_start|>user\n<tool_response>\nint a;\n</tool_response><|im_end|>\n") != NULL,
           "grouped tool_response");
    EXPECT(strcmp(got + strlen(got) - strlen("<|im_start|>assistant\n<think>\n"),
                  "<|im_start|>assistant\n<think>\n") == 0, "thinking generation prompt");
    free(got);
    tripi_json_free(jl);
    tripi_json_free(jt);
    tripi_json_free(jm);
    return 0;
}

int test_qwen_tool_route(void) {
    TriPiToolRoute r;
    EXPECT(tripi_tools_route("qwen35moe", NULL, NULL, false, false, NULL, &r) == 0, "qwen35 rc");
    EXPECT(r.err == 0 && r.shell == TRIPI_TOOL_SHELL_QWEN35 && r.format == TRIPI_TOOL_FMT_XML, "qwen35 xml");

    EXPECT(tripi_tools_route("qwen4exp", NULL, NULL, false, false, NULL, &r) == 0, "qwen4 rc");
    EXPECT(r.err == 0 && r.shell == TRIPI_TOOL_SHELL_QWEN4 && r.format == TRIPI_TOOL_FMT_JSON, "qwen4 defaults to json");
    EXPECT(strcmp(r.effort, "off") == 0 && r.enable_thinking == false, "default effort off");

    EXPECT(tripi_tools_route("qwen4exp", NULL, NULL, true, true, NULL, &r) == 0, "think rc");
    EXPECT(strcmp(r.effort, "high") == 0 && r.enable_thinking == true, "explicit think is high");

    const char *low = "{\"reasoning_effort\":\"low\"}";
    TriPiJson *j = tripi_json_parse(low, strlen(low));
    EXPECT(tripi_tools_route("qwen4exp", NULL, j, false, false, NULL, &r) == 0, "low rc");
    EXPECT(r.err == 0 && strcmp(r.effort, "low") == 0 && r.enable_thinking == true,
           "effort alone wins over the default false flag");
    tripi_json_free(j);

    const char *bad = "{\"enable_thinking\":true,\"reasoning_effort\":\"off\"}";
    j = tripi_json_parse(bad, strlen(bad));
    EXPECT(tripi_tools_route("qwen4exp", NULL, j, true, true, NULL, &r) == 0 && r.err == 1, "conflict");
    tripi_json_free(j);

    const char *xml = "{\"tool_call_format\":\"xml\"}";
    j = tripi_json_parse(xml, strlen(xml));
    EXPECT(tripi_tools_route("qwen4exp", NULL, j, false, false, NULL, &r) == 0, "xml rc");
    EXPECT(r.shell == TRIPI_TOOL_SHELL_QWEN4 && r.format == TRIPI_TOOL_FMT_XML, "qwen4 xml override");
    tripi_json_free(j);

    const char *js = "{\"tool_call_format\":\"json\"}";
    j = tripi_json_parse(js, strlen(js));
    EXPECT(tripi_tools_route("gemma4", NULL, j, false, false, NULL, &r) == 0, "gemma json rc");
    EXPECT(r.shell == TRIPI_TOOL_SHELL_CHATML && r.format == TRIPI_TOOL_FMT_JSON, "opt-in chatml");
    EXPECT(tripi_tools_route("qwen3", NULL, j, false, false, NULL, &r) == 0 && r.err == 2, "qwen35 rejects json format");
    tripi_json_free(j);

    EXPECT(tripi_tools_route("gemma4", NULL, NULL, false, false, NULL, &r) == 0, "gemma rc");
    EXPECT(r.shell == TRIPI_TOOL_SHELL_LEGACY, "gemma tools are not silently retargeted at qwen35");

    const char *bogus = "{\"tool_call_format\":\"yaml\"}";
    j = tripi_json_parse(bogus, strlen(bogus));
    EXPECT(tripi_tools_route("qwen4exp", NULL, j, false, false, NULL, &r) == 0 && r.err == 2, "bad format");
    tripi_json_free(j);

    const char *kw = "{\"reasoning_effort\":\"high\"}";
    TriPiJson *jkw = tripi_json_parse(kw, strlen(kw));
    EXPECT(tripi_tools_route("qwen4exp", NULL, jkw, false, false, "low", &r) == 0 && r.err == 1,
           "top-level effort and chat_template_kwargs effort disagree");
    EXPECT(tripi_tools_route("qwen4exp", NULL, NULL, false, false, "xhigh", &r) == 0 && r.err == 0 &&
           strcmp(r.effort, "xhigh") == 0 && r.enable_thinking == true,
           "top-level xhigh");
    EXPECT(tripi_tools_route("qwen4exp", NULL, NULL, false, false, "medium", &r) == 0 && r.err == 2,
           "unknown effort");
    tripi_json_free(jkw);
    return 0;
}

int test_tool_call_id_order(void) {
    const char *msgs =
        "[{\"role\":\"user\",\"content\":\"Go\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
          "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":{\"path\":\"a.c\"}}},"
          "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":{\"path\":\"b.c\"}}}"
        "]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c2\",\"content\":\"bbb\"},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"aaa\"}]";
    TriPiJson *jm = tripi_json_parse(msgs, strlen(msgs));
    EXPECT(jm != NULL, "parse");
    size_t n = 0;
    size_t *order = tripi_tools_message_order(jm, 4, &n);
    EXPECT(order && n == 4, "order len");
    EXPECT(order[0] == 0 && order[1] == 1 && order[2] == 3 && order[3] == 2,
           "swapped tool results follow call id order %zu %zu %zu %zu",
           order ? order[0] : 9, order ? order[1] : 9, order ? order[2] : 9, order ? order[3] : 9);
    free(order);

    /* Missing id: keep arrival order. */
    const char *loose =
        "[{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
          "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":{}}}"
        "]},"
        "{\"role\":\"tool\",\"content\":\"x\"}]";
    TriPiJson *jl = tripi_json_parse(loose, strlen(loose));
    order = tripi_tools_message_order(jl, 2, &n);
    EXPECT(order && order[0] == 0 && order[1] == 1, "no ids means arrival order");
    free(order);
    tripi_json_free(jl);

    size_t rlen = 0;
    char *got = tripi_tools_render_qwen35(jm, NULL, NULL, false, true, 0, &rlen);
    const char *a = strstr(got ? got : "", "<tool_response>\naaa\n</tool_response>");
    const char *b = strstr(got ? got : "", "<tool_response>\nbbb\n</tool_response>");
    EXPECT(a && b && a < b, "qwen35 prompt emits c1 before c2");
    EXPECT(strstr(got ? got : "",
                  "<|im_start|>user\n<tool_response>\naaa\n</tool_response>\n"
                  "<tool_response>\nbbb\n</tool_response><|im_end|>\n") != NULL,
           "reordered tool responses stay grouped in one user turn");
    free(got);
    tripi_json_free(jm);
    return 0;
}

int test_tool_choice_required(void) {
    char carry[16];
    size_t cl = 0;
    memset(carry, 0, sizeof(carry));
    EXPECT(tripi_tool_close_count(carry, &cl, "</tool_ca", 9) == 0, "split open");
    EXPECT(tripi_tool_close_count(carry, &cl, "ll>NEXT", 7) == 1, "split close counts once");
    EXPECT(cl == 0, "carry consumed");

    const char *text =
        "<tool_call>\n<function=read>\n<parameter=path>\na.c\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>";
    TriPiToolParseResult res;
    EXPECT(tripi_tools_parse_output(text, strlen(text), NULL, 3, 0, &res) == 0, "parse");
    EXPECT(res.n_calls == 2, "two calls before filter");
    tripi_tools_keep_named_calls(&res, "bash");
    EXPECT(res.n_calls == 1 && strcmp(res.calls[0].name, "bash") == 0, "named choice keeps bash");
    tripi_tool_parse_result_free(&res);

    const char *hi = "[{\"role\":\"user\",\"content\":\"Hi\"}]";
    const char *tools =
        "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}}]";
    const char *choice = "\"required\"";
    TriPiJson *jm = tripi_json_parse(hi, strlen(hi));
    TriPiJson *jt = tripi_json_parse(tools, strlen(tools));
    TriPiJson *jc = tripi_json_parse(choice, strlen(choice));
    size_t rlen = 0;
    char *got = tripi_tools_render_qwen35(jm, jt, jc, false, true, 0, &rlen);
    EXPECT(got && strstr(got, "You MUST call a function.") != NULL, "required sentence");
    EXPECT(strstr(got, "If there is no function call available") == NULL,
           "required prompt drops the optional-call reminder");
    free(got);
    tripi_json_free(jc);
    tripi_json_free(jt);
    tripi_json_free(jm);
    return 0;
}

int test_json_schema_subset(void) {
    const char *schema =
        "{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"city\"],"
        "\"properties\":{\"city\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\",\"minimum\":0}}}";
    const char *good = "{\"city\":\"Paris\",\"n\":2}";
    const char *bad_extra = "{\"city\":\"Paris\",\"zip\":1}";
    const char *bad_type = "{\"city\":\"Paris\",\"n\":1.5}";
    TriPiJson *js = tripi_json_parse(schema, strlen(schema));
    TriPiJson *jg = tripi_json_parse(good, strlen(good));
    TriPiJson *je = tripi_json_parse(bad_extra, strlen(bad_extra));
    TriPiJson *jt = tripi_json_parse(bad_type, strlen(bad_type));
    char err[128];
    EXPECT(tripi_schema_validate(jg, js, err, sizeof(err)) == 0, "good object");
    EXPECT(tripi_schema_validate(je, js, err, sizeof(err)) != 0, "extra property");
    EXPECT(tripi_schema_validate(jt, js, err, sizeof(err)) != 0, "integer rejects 1.5");
    const char *oneof = "{\"oneOf\":[{\"type\":\"string\"}]}";
    TriPiJson *ju = tripi_json_parse(oneof, strlen(oneof));
    EXPECT(tripi_schema_validate(jg, ju, err, sizeof(err)) != 0, "oneOf unsupported");
    EXPECT(strstr(err, "unsupported schema keyword") != NULL, "err text");
    tripi_json_free(ju);
    tripi_json_free(jt);
    tripi_json_free(je);
    tripi_json_free(jg);
    tripi_json_free(js);
    return 0;
}

int test_openai_usage_object(void) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 128);
    tripi_format_usage(&jb, 100, 20, 64);
    EXPECT(jb.buf && strcmp(jb.buf,
        "\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"total_tokens\":120,"
        "\"prompt_tokens_details\":{\"cached_tokens\":64}}") == 0,
        "usage json: %s", jb.buf ? jb.buf : "(null)");
    tripi_jb_free(&jb);
    tripi_jb_init(&jb, 128);
    tripi_format_usage(&jb, 5, 0, -1);
    EXPECT(jb.buf && strstr(jb.buf, "\"cached_tokens\":0") != NULL, "negative cache clamps");
    tripi_jb_free(&jb);
    return 0;
}

int test_openai_error_object(void) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 128);
    tripi_format_error(&jb, "invalid_request_error", "unsupported_parameter", "n", "n > 1 is not supported");
    EXPECT(jb.buf && strcmp(jb.buf,
        "{\"error\":{\"message\":\"n > 1 is not supported\",\"type\":\"invalid_request_error\","
        "\"param\":\"n\",\"code\":\"unsupported_parameter\"}}") == 0,
        "error json: %s", jb.buf ? jb.buf : "(null)");
    tripi_jb_free(&jb);
    tripi_jb_init(&jb, 128);
    tripi_format_error(&jb, NULL, NULL, NULL, "nope");
    EXPECT(jb.buf && strstr(jb.buf, "\"param\":null") && strstr(jb.buf, "\"code\":null") &&
           strstr(jb.buf, "\"type\":\"invalid_request_error\""),
           "null param and code: %s", jb.buf ? jb.buf : "(null)");
    tripi_jb_free(&jb);
    return 0;
}

int test_qwen4exp_chat_template_detect(void) {
    /* 1. Pure unit checks on tripi_chat_detect_template() */
    const char *qwen4_jinja =
        "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}"
        "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}"
        "{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}";
    const char *qwen38_jinja_escaped =
        "{%- if enable_thinking is defined and enable_thinking is false %}"
        "{{- '<think>\\n\\n</think>\\n\\n' }}{%- else %}{{- '<think>\\n' }}{%- endif %}"
        "{{- '\\n<tool_response>\\n' }}";
    const char *qwen38_jinja_newline =
        "{%- if enable_thinking is defined and enable_thinking is false %}"
        "{{- '<think>\n\n</think>\n\n' }}{%- else %}{{- '<think>\n' }}{%- endif %}";

    EXPECT(strcmp(tripi_chat_detect_template("qwen4exp", NULL, NULL), "qwen4") == 0,
           "qwen4exp NULL metadata falls back to qwen4");
    EXPECT(strcmp(tripi_chat_detect_template("qwen4exp", "", NULL), "qwen4") == 0,
           "qwen4exp empty metadata falls back to qwen4");
    EXPECT(strcmp(tripi_chat_detect_template("qwen4exp", qwen4_jinja, NULL), "qwen4") == 0,
           "Qwen4-35B-A3B template stays qwen4");
    EXPECT(strcmp(tripi_chat_detect_template("qwen4exp", qwen38_jinja_escaped, NULL), "qwen35") == 0,
           "Qwen3.8-Flash-Next escaped-newline template resolves to qwen35");
    EXPECT(strcmp(tripi_chat_detect_template("qwen4exp", qwen38_jinja_newline, NULL), "qwen35") == 0,
           "Qwen3.8-Flash-Next literal-newline template resolves to qwen35");

    /* Explicit overrides always win */
    EXPECT(strcmp(tripi_chat_detect_template("qwen4exp", qwen38_jinja_escaped, "qwen4"), "qwen4") == 0,
           "explicit qwen4 override wins");
    EXPECT(strcmp(tripi_chat_detect_template("qwen4exp", qwen4_jinja, "qwen35"), "qwen35") == 0,
           "explicit qwen35 override wins");
    EXPECT(strcmp(tripi_chat_detect_template("qwen4exp", qwen38_jinja_escaped, "chatml"), "chatml") == 0,
           "explicit chatml override wins");

    /* 2. Render & tool routing checks for both variants */
    TriPiChatMessage msg = { "user", "Explain memory ordering in ARMv9." };
    size_t rlen = 0;
    char *q35_off = tripi_chat_render("qwen4exp", "qwen35", &msg, 1, false, &rlen);
    EXPECT(q35_off != NULL && strstr(q35_off, "Reasoning effort is set to off.") == NULL,
           "qwen35 render omits Qwen4 off system line");
    EXPECT(q35_off && rlen >= strlen("<|im_start|>assistant\n<think>\n\n</think>\n\n") &&
           strcmp(q35_off + rlen - strlen("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n") == 0,
           "qwen35 non-thinking prefill has newlines");
    free(q35_off);

    char *q35_on = tripi_chat_render("qwen4exp", "qwen35", &msg, 1, true, &rlen);
    EXPECT(q35_on && rlen >= strlen("<|im_start|>assistant\n<think>\n") &&
           strcmp(q35_on + rlen - strlen("<|im_start|>assistant\n<think>\n"),
                  "<|im_start|>assistant\n<think>\n") == 0,
           "qwen35 thinking prefill ends with <think>\\n");
    free(q35_on);

    char *q4_off = tripi_chat_render("qwen4exp", "qwen4", &msg, 1, false, &rlen);
    EXPECT(q4_off != NULL &&
           strncmp(q4_off, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
                   strlen("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")) == 0,
           "qwen4 render keeps Reasoning effort is set to off.");
    EXPECT(q4_off && rlen >= strlen("<|im_start|>assistant\n<think></think>") &&
           strcmp(q4_off + rlen - strlen("<|im_start|>assistant\n<think></think>"),
                  "<|im_start|>assistant\n<think></think>") == 0,
           "qwen4 non-thinking prefill keeps tight <think></think>");
    free(q4_off);

    TriPiToolRoute r;
    EXPECT(tripi_tools_route("qwen4exp", "qwen35", NULL, false, false, NULL, &r) == 0 &&
           r.err == 0 && r.shell == TRIPI_TOOL_SHELL_QWEN35 && r.format == TRIPI_TOOL_FMT_XML,
           "qwen4exp with qwen35 template routes to Qwen3.5 XML shell");
    EXPECT(tripi_tools_route("qwen4exp", "qwen4", NULL, false, false, NULL, &r) == 0 &&
           r.err == 0 && r.shell == TRIPI_TOOL_SHELL_QWEN4 && r.format == TRIPI_TOOL_FMT_JSON,
           "qwen4exp with qwen4 template routes to Qwen4 JSON shell");

    /* 3. Optional real-GGUF metadata checks on board (do not skip if absent) */
    char root[512], path[1024];
    resolve_models_root(root, sizeof(root));
    const struct {
        const char *rel;
        const char *expected_tmpl;
    } real_cases[] = {
        { "streaming_models/qwen38-flash-next/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf", "qwen35" },
        { "bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",           "qwen4"  },
        { "bench_models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",                 "qwen4"  },
    };
    for (size_t i = 0; i < sizeof(real_cases) / sizeof(real_cases[0]); i++) {
        snprintf(path, sizeof(path), "%s/%s", root, real_cases[i].rel);
        if (!path_is_file(path)) continue;
        TriPiGguf *g = tripi_gguf_open(path);
        EXPECT(g != NULL, "open %s", path);
        TriPiTokenizer *tok = tripi_tok_from_gguf(g);
        EXPECT(tok != NULL, "tok %s", path);
        EXPECT(strcmp(tripi_tok_arch(tok), "qwen4exp") == 0, "arch qwen4exp on %s", real_cases[i].rel);
        EXPECT(strcmp(tripi_tok_default_template(tok), real_cases[i].expected_tmpl) == 0,
               "expected default_template=%s on %s, got %s",
               real_cases[i].expected_tmpl, real_cases[i].rel, tripi_tok_default_template(tok));
        tripi_tok_free(tok);
        tripi_gguf_close(g);
    }
    return 0;
}
