/*
 * test_glimmer_tools.c - Unit tests for Muse Glimmer 1.5 inkling2/llama4 tokenizer,
 *                        chat_template.jinja renderer, and ATEM XML tool-call parser
 *                        (non-streaming and incremental SSE streaming).
 */
#define _GNU_SOURCE

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "test_harness.h"

/* ---- Minimal GGUF writer helper for tokenizer unit tests ---- */
typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} GgufBuf;

static void gb_reserve(GgufBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2u : 4096u;
    while (ncap < b->len + extra) ncap *= 2u;
    uint8_t *nb = (uint8_t *)realloc(b->buf, ncap);
    if (!nb) return;
    b->buf = nb;
    b->cap = ncap;
}

static void gb_bytes(GgufBuf *b, const void *p, size_t n) {
    gb_reserve(b, n);
    if (!b->buf) return;
    memcpy(b->buf + b->len, p, n);
    b->len += n;
}

static void gb_u32(GgufBuf *b, uint32_t v) { gb_bytes(b, &v, 4u); }
static void gb_u64(GgufBuf *b, uint64_t v) { gb_bytes(b, &v, 8u); }

static void gb_str(GgufBuf *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    gb_u64(b, n);
    gb_bytes(b, s, (size_t)n);
}

static void gb_kv_str(GgufBuf *b, const char *k, const char *v) {
    gb_str(b, k);
    gb_u32(b, 8u); /* STRING */
    gb_str(b, v);
}

static void gb_kv_u32(GgufBuf *b, const char *k, uint32_t v) {
    gb_str(b, k);
    gb_u32(b, 4u); /* UINT32 */
    gb_u32(b, v);
}

static void gb_kv_str_arr(GgufBuf *b, const char *k, const char *const *vals, size_t n) {
    gb_str(b, k);
    gb_u32(b, 9u); /* ARRAY */
    gb_u32(b, 8u); /* STRING */
    gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_str(b, vals[i]);
}

static void gb_kv_i32_arr(GgufBuf *b, const char *k, const int32_t *vals, size_t n) {
    gb_str(b, k);
    gb_u32(b, 9u); /* ARRAY */
    gb_u32(b, 5u); /* INT32 */
    gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_bytes(b, &vals[i], 4u);
}

/* Build a minimal GPT-2 byte-level BPE GGUF with all 256 byte tokens, selected merges, and Glimmer specials. */
static TriPiTokenizer *build_synthetic_inkling_tok(const char *arch, const char *pre_name) {
    char b2u[256][5];
    uint8_t direct[256] = {0};
    for (int i = '!'; i <= '~'; i++) direct[i] = 1;
    for (int i = 0xA1; i <= 0xAC; i++) direct[i] = 1;
    for (int i = 0xAE; i <= 0xFF; i++) direct[i] = 1;
    uint32_t next_cp = 256;
    for (int i = 0; i < 256; i++) {
        uint32_t cp = direct[i] ? (uint32_t)i : next_cp++;
        if (cp < 0x80) {
            b2u[i][0] = (char)cp; b2u[i][1] = '\0';
        } else {
            b2u[i][0] = (char)(0xC0u | (cp >> 6));
            b2u[i][1] = (char)(0x80u | (cp & 0x3Fu));
            b2u[i][2] = '\0';
        }
    }

    /* Extra merged tokens + special tokens */
    const char *extra_toks[] = {
        "Ca", "Cam", "Came", "Camel",          /* 256..259 */
        "Cas", "Case",                         /* 260..261 */
        "do", "don", "don'", "don't",          /* 262..265 */
        "12", "123", "45", "456",              /* 266..269 */
        "at", "ate", "atem",                   /* 270..272 */
        "<|begin_of_text|>",                   /* 273 (BOS) */
        "<|end_of_text|>",                     /* 274 (EOS) */
        "<|eom|>",                             /* 275 (EOM) */
        "<|eot|>",                             /* 276 (EOT) */
        "<|finetune_right_pad|>",              /* 277 (PAD) */
        "<|start|>",                           /* 278 */
        "<|message|>",                         /* 279 */
    };
    const size_t n_extra = sizeof(extra_toks) / sizeof(extra_toks[0]);
    const size_t n_vocab = 256u + n_extra;

    const char *vocab[300];
    int32_t ttypes[300];
    for (size_t i = 0; i < 256u; i++) { vocab[i] = b2u[i]; ttypes[i] = 1; }
    for (size_t i = 0; i < n_extra; i++) {
        vocab[256u + i] = extra_toks[i];
        ttypes[256u + i] = (i >= 17u) ? 3 : 1; /* control tokens 273..279 */
    }

    const char *merges[] = {
        "C a", "Ca m", "Cam e", "Came l",
        "Ca s", "Cas e",
        "d o", "do n", "don '", "don' t",
        "1 2", "12 3", "4 5", "45 6",
        "a t", "at e", "ate m",
        /* Cross-boundary merge that MUST NOT fire if pre-tokenizer splits Camel|Case or 123|456 */
        "Camel Case", "123 456",
    };

    GgufBuf gb = { NULL, 0, 0 };
    gb_bytes(&gb, "GGUF", 4u);
    gb_u32(&gb, 3u);       /* version */
    gb_u64(&gb, 0ULL);     /* n_tensors */
    gb_u64(&gb, 10ULL);    /* n_kv */
    gb_kv_str(&gb, "general.architecture", arch);
    gb_kv_str(&gb, "tokenizer.ggml.model", "gpt2");
    gb_kv_str(&gb, "tokenizer.ggml.pre", pre_name);
    gb_kv_u32(&gb, "tokenizer.ggml.bos_token_id", 273u);
    gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", 274u);
    gb_kv_u32(&gb, "tokenizer.ggml.eot_token_id", 276u);
    gb_kv_u32(&gb, "tokenizer.ggml.padding_token_id", 277u);
    gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, n_vocab);
    gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", ttypes, n_vocab);
    gb_kv_str_arr(&gb, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));

    char path[128];
    snprintf(path, sizeof(path), "/tmp/tripi_test_inkling_%d_%s.gguf", (int)getpid(), pre_name);
    FILE *f = fopen(path, "wb");
    if (!f) { free(gb.buf); return NULL; }
    fwrite(gb.buf, 1u, gb.len, f);
    fclose(f);
    free(gb.buf);

    TriPiGguf *g = tripi_gguf_open(path);
    TriPiTokenizer *tok = g ? tripi_tok_from_gguf(g) : NULL;
    if (g) tripi_gguf_close(g);
    unlink(path);
    return tok;
}

int test_glimmer_inkling2_tokenizer(void) {
    TriPiTokenizer *tok = build_synthetic_inkling_tok("muse-glimmer", "inkling2");
    EXPECT(tok != NULL, "inkling2 tokenizer constructed");
    EXPECT(strcmp(tripi_tok_pre(tok), "inkling2") == 0, "pre should be inkling2");
    EXPECT(tripi_tok_bos_id(tok) == 273, "bos=273");
    EXPECT(tripi_tok_eos_id(tok) == 274, "eos=274");
    EXPECT(tripi_tok_eot_id(tok) == 276, "eot=276");
    EXPECT(tripi_tok_pad_id(tok) == 277, "pad=277");
    EXPECT(tripi_tok_add_bos_default(tok), "muse-glimmer defaults to add_bos=true");
    EXPECT(tripi_tok_is_eos(tok, 274), "eos token stops generation");
    EXPECT(tripi_tok_is_eos(tok, 276), "eot token stops generation");
    EXPECT(!tripi_tok_is_eos(tok, 275), "eom token must not stop generation");

    /* 1. CamelCase split: "CamelCase" -> [259 ("Camel"), 261 ("Case")], NOT merged across boundary */
    int32_t *ids = NULL;
    int32_t n = tripi_tok_encode(tok, "CamelCase", 9u, 0, true, &ids);
    EXPECT(n == 2 && ids[0] == 259 && ids[1] == 261, "CamelCase split into Camel + Case (got n=%d)", n);
    free(ids);

    /* 2. Contraction stays attached: "don't" -> [265 ("don't")] */
    n = tripi_tok_encode(tok, "don't", 5u, 0, true, &ids);
    EXPECT(n == 1 && ids[0] == 265, "don't stays single pretoken (got n=%d)", n);
    free(ids);

    /* 3. 3-digit number grouping: "123456" -> [267 ("123"), 269 ("456")] */
    n = tripi_tok_encode(tok, "123456", 6u, 0, true, &ids);
    EXPECT(n == 2 && ids[0] == 267 && ids[1] == 269, "123456 split into 123 + 456 (got n=%d)", n);
    free(ids);

    /* 4. Control tokens + BOS deduplication + skip_special preservation of start/message/eom */
    const char *env = "<|begin_of_text|><|start|>assistant to=self<|message|>atem<|eom|><|eot|>";
    n = tripi_tok_encode(tok, env, strlen(env), 1, true, &ids);
    EXPECT(n > 6, "encoded envelope");
    EXPECT(ids[0] == 273 && ids[1] == 278, "BOS deduplicated before <|start|>");
    EXPECT(ids[n - 2] == 275 && ids[n - 1] == 276, "ends with <|eom|><|eot|>");

    size_t dlen = 0;
    char *dec = tripi_tok_decode(tok, ids, n, true, &dlen);
    EXPECT(dec != NULL, "decode non-null");
    EXPECT(strstr(dec, "<|start|>") != NULL, "inkling2 preserves <|start|> on skip_special=true");
    EXPECT(strstr(dec, "<|message|>") != NULL, "inkling2 preserves <|message|> on skip_special=true");
    EXPECT(strstr(dec, "<|eom|>") != NULL, "inkling2 preserves <|eom|> on skip_special=true");
    EXPECT(strstr(dec, "<|begin_of_text|>") == NULL, "BOS skipped on skip_special=true");
    EXPECT(strstr(dec, "<|eot|>") == NULL, "EOT skipped on skip_special=true");
    free(dec);
    free(ids);

    /* 5. Unicode round-trip (Latin accents, Greek, Cyrillic, CJK, emoji, ATEM XML) */
    const char *uni = "caf\xC3\xA9 \xCE\xB1\xCE\xB2 \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 "
                      "\xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x9A\x80 <atem:invoke name=\"f\">1234</atem:invoke>";
    n = tripi_tok_encode(tok, uni, strlen(uni), 0, false, &ids);
    EXPECT(n > 0, "unicode encode ok");
    dec = tripi_tok_decode(tok, ids, n, false, &dlen);
    EXPECT(dec != NULL && dlen == strlen(uni) && memcmp(dec, uni, dlen) == 0, "unicode exact round-trip");
    free(dec);
    free(ids);

    tripi_tok_free(tok);

    /* 6. llama4 pre-tokenizer (dflash drafter) uses same o200k/inkling2 pre-tokenizer cleanly */
    TriPiTokenizer *l4 = build_synthetic_inkling_tok("dflash", "llama4");
    EXPECT(l4 != NULL, "llama4 tokenizer constructed");
    EXPECT(strcmp(tripi_tok_pre(l4), "llama4") == 0, "pre should be llama4");
    n = tripi_tok_encode(l4, "123456", 6u, 0, true, &ids);
    EXPECT(n == 2 && ids[0] == 267 && ids[1] == 269, "llama4 splits 123456 into 123 + 456");
    free(ids);
    tripi_tok_free(l4);

    return 0;
}

int test_glimmer_chat_template(void) {
    /* 1. reasoning_effort mapping + default xhigh + invalid rejection */
    const char *msgs_json =
        "[{\"role\":\"system\",\"content\":\"Be concise. Check <|eot|> and <image> and <video>. Reasoning effort matters.\"},"
        " {\"role\":\"user\",\"content\":\"What is the weather in Tokyo?\"}]";
    const char *tools_json =
        "[{\"type\":\"function\",\"function\":{"
        "  \"name\":\"get_weather\","
        "  \"description\":\"Get current weather\","
        "  \"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}"
        "}}]";
    TriPiJson *jmsgs  = tripi_json_parse(msgs_json, strlen(msgs_json));
    TriPiJson *jtools = tripi_json_parse(tools_json, strlen(tools_json));
    EXPECT(jmsgs != NULL && jtools != NULL, "parsed test json");

    struct { const char *eff; const char *expect; } cases[] = {
        { NULL,     "Reasoning strength: 512." },
        { "xhigh",  "Reasoning strength: 512." },
        { "high",   "Reasoning strength: 256." },
        { "medium", "Reasoning strength: 32."  },
        { "low",    "Reasoning strength: 8."   },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        size_t plen = 0;
        char *p = tripi_tools_render_glimmer(jmsgs, jtools, NULL, NULL, cases[i].eff, NULL, true, 0, &plen);
        EXPECT(p != NULL && plen > 0, "rendered glimmer prompt for effort %s", cases[i].eff ? cases[i].eff : "default");
        EXPECT(memcmp(p, "<|begin_of_text|><|start|>system<|message|>", 43u) == 0, "starts with BOS + system");
        EXPECT(strstr(p, cases[i].expect) != NULL, "contains %s", cases[i].expect);
        EXPECT(strstr(p, "< |eot|>") != NULL, "esc neutralized <|eot|>");
        EXPECT(strstr(p, "< image>") != NULL, "esc neutralized <image>");
        EXPECT(strstr(p, "< video>") != NULL, "esc neutralized <video>");
        EXPECT(strstr(p, "Reasoning strength matters.") != NULL, "rewrote Reasoning effort -> Reasoning strength");
        EXPECT(strstr(p, "\"additionalProperties\": false") != NULL, "injected additionalProperties: false");
        EXPECT(strstr(p, "<atem:function_calls>") != NULL, "injected ATEM instructions");
        EXPECT(strstr(p, "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".") != NULL,
               "valid recipients list matches template");
        EXPECT(plen >= 18u && memcmp(p + plen - 18u, "<|start|>assistant", 18u) == 0, "ends with generation prompt");
        free(p);
    }

    /* Invalid reasoning_effort returns NULL */
    EXPECT(tripi_tools_render_glimmer(jmsgs, NULL, NULL, NULL, "off", NULL, true, 0, NULL) == NULL,
           "rejects off for glimmer");
    EXPECT(tripi_tools_render_glimmer(jmsgs, NULL, NULL, NULL, "turbo", NULL, true, 0, NULL) == NULL,
           "rejects unknown effort");

    /* tool_choice="none" omits tool defs; tool_choice="required" adds constraint */
    TriPiJson *tc_none = tripi_json_parse("\"none\"", 6u);
    TriPiJson *tc_req  = tripi_json_parse("\"required\"", 10u);
    char *p_none = tripi_tools_render_glimmer(jmsgs, jtools, tc_none, NULL, "low", "2026-04-01", true, 0, NULL);
    EXPECT(p_none != NULL, "render tool_choice=none");
    EXPECT(strstr(p_none, "// Function schemas") == NULL, "tool_choice=none omits tools");
    EXPECT(strstr(p_none, "Current date: 2026-04-01.") != NULL, "current_date included");
    free(p_none);

    char *p_req = tripi_tools_render_glimmer(jmsgs, jtools, tc_req, NULL, "medium", NULL, true, 0, NULL);
    EXPECT(p_req != NULL && strstr(p_req, "You MUST invoke a tool") != NULL, "tool_choice=required constraint");
    free(p_req);
    tripi_json_free(tc_none);
    tripi_json_free(tc_req);

    /* Multi-turn history with assistant reasoning + commentary + tool_calls + tool response */
    const char *mt_json =
        "[{\"role\":\"user\",\"content\":\"Weather in Paris?\"},"
        " {\"role\":\"assistant\",\"reasoning_content\":\"Need weather tool.\",\"content\":\"Checking Paris...\","
        "  \"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":"
        "    {\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Paris & Lyon\\\"}\"}}]},"
        " {\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"18C sunny\"}]";
    TriPiJson *jmt = tripi_json_parse(mt_json, strlen(mt_json));
    EXPECT(jmt != NULL, "parsed multi-turn json");
    char *pmt = tripi_tools_render_glimmer(jmt, jtools, NULL, NULL, "high", NULL, true, 0, NULL);
    EXPECT(pmt != NULL, "rendered multi-turn");
    EXPECT(strstr(pmt, "<|start|>assistant to=self<|message|>Need weather tool.<|eom|>") != NULL, "reasoning turn");
    EXPECT(strstr(pmt, "<|start|>assistant to=commentary<|message|>Checking Paris...<|eom|>") != NULL, "commentary turn");
    EXPECT(strstr(pmt, "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
                       "<atem:invoke name=\"get_weather\">\n"
                       "<atem:parameter name=\"city\">Paris & Lyon</atem:parameter>\n"
                       "</atem:invoke>\n</atem:function_calls><|eot|>") != NULL, "atem tool_call history");
    EXPECT(strstr(pmt, "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n18C sunny\n</tool_output><|eot|>") != NULL,
           "tool output resolved name from tool_call_id");
    free(pmt);
    tripi_json_free(jmt);

    /* Routing checks via tripi_tools_route */
    TriPiToolRoute rt;
    EXPECT(tripi_tools_route("muse-glimmer", NULL, NULL, true, false, NULL, &rt) == 0 && rt.err == 0, "default route ok");
    EXPECT(rt.shell == TRIPI_TOOL_SHELL_GLIMMER && rt.format == TRIPI_TOOL_FMT_ATEM && strcmp(rt.effort, "xhigh") == 0,
           "routes muse-glimmer to GLIMMER/ATEM/xhigh");

    EXPECT(tripi_tools_route("muse-glimmer", NULL, NULL, true, false, "medium", &rt) == 0 && rt.err == 0 &&
           strcmp(rt.effort, "medium") == 0, "accepts medium effort");

    EXPECT(tripi_tools_route("muse-glimmer", NULL, NULL, true, false, "off", &rt) == 0 && rt.err == 2,
           "rejects off effort on muse-glimmer");

    TriPiJson *jkw_bad = tripi_json_parse("{\"tool_call_format\":\"json\"}", 27u);
    EXPECT(tripi_tools_route("muse-glimmer", NULL, jkw_bad, true, false, NULL, &rt) == 0 && rt.err == 2,
           "rejects json tool_call_format on muse-glimmer");
    tripi_json_free(jkw_bad);

    TriPiJson *jkw_rs = tripi_json_parse("{\"reasoning_strength\":\"low\"}", 28u);
    EXPECT(tripi_tools_route("muse-glimmer", NULL, jkw_rs, true, false, NULL, &rt) == 0 && rt.err == 0 &&
           strcmp(rt.effort, "low") == 0, "accepts reasoning_strength in chat_template_kwargs");
    EXPECT(tripi_tools_route("muse-glimmer", NULL, jkw_rs, true, false, "high", &rt) == 0 && rt.err == 1,
           "detects conflict between reasoning_strength and reasoning_effort");
    tripi_json_free(jkw_rs);

    tripi_json_free(jmsgs);
    tripi_json_free(jtools);
    return 0;
}

/* ---- Streaming collector helper ---- */
typedef struct {
    TriPiJsonBuf reasoning;
    TriPiJsonBuf content;
    int          n_heads;
    int          n_args;
    char         ids[8][64];
    char         names[8][128];
    char         args[8][512];
} StreamCollect;

static void stream_collect_cb(const TriPiSseDelta *d, void *user) {
    StreamCollect *sc = (StreamCollect *)user;
    if (d->kind == TRIPI_SSE_DELTA_REASONING) {
        tripi_jb_raw(&sc->reasoning, d->data, d->len);
    } else if (d->kind == TRIPI_SSE_DELTA_CONTENT) {
        tripi_jb_raw(&sc->content, d->data, d->len);
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_HEAD) {
        if (d->tool_index >= 0 && d->tool_index < 8) {
            snprintf(sc->ids[d->tool_index], sizeof(sc->ids[0]), "%s", d->id ? d->id : "");
            snprintf(sc->names[d->tool_index], sizeof(sc->names[0]), "%s", d->name ? d->name : "");
        }
        sc->n_heads++;
    } else if (d->kind == TRIPI_SSE_DELTA_TOOL_ARGS) {
        if (d->tool_index >= 0 && d->tool_index < 8) {
            snprintf(sc->args[d->tool_index], sizeof(sc->args[0]), "%.*s", (int)d->len, d->data ? d->data : "");
        }
        sc->n_args++;
    }
}

static void stream_collect_free(StreamCollect *sc) {
    tripi_jb_free(&sc->reasoning);
    tripi_jb_free(&sc->content);
}

int test_glimmer_atem_parse_and_stream(void) {
    const char *tools_json =
        "[{\"type\":\"function\",\"function\":{"
        "  \"name\":\"run_query\","
        "  \"parameters\":{\"type\":\"object\",\"properties\":{"
        "    \"sql\":{\"type\":\"string\"},"
        "    \"limit\":{\"type\":\"integer\"},"
        "    \"dry_run\":{\"type\":\"boolean\"},"
        "    \"tags\":{\"type\":\"array\"},"
        "    \"meta\":{\"type\":\"object\"}"
        "  }}"
        "}},"
        " {\"type\":\"function\",\"function\":{"
        "  \"name\":\"get_time\","
        "  \"parameters\":{\"type\":\"object\",\"properties\":{\"tz\":{\"type\":\"string\"}}}"
        "}}]";
    TriPiJson *jtools = tripi_json_parse(tools_json, strlen(tools_json));
    EXPECT(jtools != NULL, "parsed tools schema");

    /* 1. Non-streaming: mixed prose + <think> + multi-invoke ATEM XML with typed & spaced params */
    const char *mixed =
        "<think>Planning the SQL query.</think>\n"
        "Running query now.\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"run_query\">\n"
        "<atem:parameter name=\"sql\">  SELECT 1\nFROM dual  </atem:parameter>\n"
        "<atem:parameter name=\"limit\">25</atem:parameter>\n"
        "<atem:parameter name=\"dry_run\">true</atem:parameter>\n"
        "<atem:parameter name=\"tags\">[\"a\",\"b\"]</atem:parameter>\n"
        "<atem:parameter name=\"meta\">{\"k\":1}</atem:parameter>\n"
        "</atem:invoke>\n"
        "<atem:invoke name=\"get_time\">\n"
        "<atem:parameter name=\"tz\">UTC</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>";

    TriPiToolParseResult res;
    EXPECT(tripi_tools_parse_output(mixed, strlen(mixed), jtools, 7u, 0, &res) == 0, "parse mixed ATEM");
    EXPECT(res.reasoning_content && strcmp(res.reasoning_content, "Planning the SQL query.") == 0, "reasoning extracted");
    EXPECT(res.content && strcmp(res.content, "Running query now.") == 0, "prose extracted");
    EXPECT(res.n_calls == 2, "parsed 2 invokes (got %d)", res.n_calls);
    EXPECT(strcmp(res.calls[0].id, "call_7_0") == 0 && strcmp(res.calls[0].name, "run_query") == 0, "call 0 id/name");
    EXPECT(strcmp(res.calls[1].id, "call_7_1") == 0 && strcmp(res.calls[1].name, "get_time") == 0, "call 1 id/name");

    TriPiJson *a0 = tripi_json_parse(res.calls[0].arguments, strlen(res.calls[0].arguments));
    EXPECT(a0 != NULL && a0->type == TRIPI_JSON_OBJECT, "call 0 arguments valid JSON object");
    EXPECT(strcmp(tripi_json_get_str(a0, "sql", ""), "  SELECT 1\nFROM dual  ") == 0,
           "string param preserves exact leading/trailing spaces and newline");
    const TriPiJson *jl = tripi_json_get(a0, "limit");
    EXPECT(jl && jl->type == TRIPI_JSON_NUMBER && jl->v.num == 25.0, "integer param typed as number");
    const TriPiJson *jd = tripi_json_get(a0, "dry_run");
    EXPECT(jd && jd->type == TRIPI_JSON_BOOL && jd->v.b == true, "boolean param typed as bool");
    const TriPiJson *jt = tripi_json_get(a0, "tags");
    EXPECT(jt && jt->type == TRIPI_JSON_ARRAY && jt->v.arr.len == 2u, "array param typed as array");
    const TriPiJson *jm = tripi_json_get(a0, "meta");
    EXPECT(jm && jm->type == TRIPI_JSON_OBJECT, "object param typed as object");
    tripi_json_free(a0);

    /* Save expected args strings for streaming parity */
    char exp_args0[512], exp_args1[512];
    snprintf(exp_args0, sizeof(exp_args0), "%s", res.calls[0].arguments);
    snprintf(exp_args1, sizeof(exp_args1), "%s", res.calls[1].arguments);
    tripi_tool_parse_result_free(&res);

    /* 2. Streaming parity across chunk sizes 1, 2, 3, 7 bytes for mixed ATEM */
    const size_t chunks[] = { 1u, 2u, 3u, 7u };
    for (size_t ci = 0; ci < sizeof(chunks) / sizeof(chunks[0]); ci++) {
        size_t step = chunks[ci];
        StreamCollect sc;
        memset(&sc, 0, sizeof(sc));
        tripi_jb_init(&sc.reasoning, 64u);
        tripi_jb_init(&sc.content, 64u);

        TriPiToolStreamParser p;
        tripi_tool_stream_init(&p, jtools, 7u, 0, true, true, stream_collect_cb, &sc);
        /* Skip leading "<think>" since starts_in_think=true matches prompt ending in <think> */
        const char *sbody = mixed + 7u;
        size_t slen = strlen(sbody);
        for (size_t off = 0; off < slen; off += step) {
            size_t n = (off + step <= slen) ? step : (slen - off);
            tripi_tool_stream_feed(&p, sbody + off, n);
        }
        tripi_tool_stream_finish(&p);
        tripi_tool_stream_free(&p);

        EXPECT(sc.reasoning.buf && strcmp(sc.reasoning.buf, "Planning the SQL query.") == 0,
               "stream(step=%zu) reasoning match", step);
        EXPECT(sc.content.buf && strstr(sc.content.buf, "Running query now.") != NULL,
               "stream(step=%zu) content match", step);
        EXPECT(sc.n_heads == 2 && sc.n_args == 2, "stream(step=%zu) 2 tool calls", step);
        EXPECT(strcmp(sc.names[0], "run_query") == 0 && strcmp(sc.args[0], exp_args0) == 0,
               "stream(step=%zu) call 0 exact match", step);
        EXPECT(strcmp(sc.names[1], "get_time") == 0 && strcmp(sc.args[1], exp_args1) == 0,
               "stream(step=%zu) call 1 exact match", step);
        stream_collect_free(&sc);
    }

    /* 3. Full Muse Glimmer envelope: to=self + to=commentary + parallel to=tool1 + to=tool2 */
    const char *env_tools =
        " to=self<|message|>Let me check time and run query.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking both now.<|eom|>"
        "<|start|>assistant to=get_time<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"get_time\">\n"
        "<atem:parameter name=\"tz\">Asia/Tokyo</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
        "<|start|>assistant to=run_query<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"run_query\">\n"
        "<atem:parameter name=\"sql\">SELECT 42</atem:parameter>\n"
        "<atem:parameter name=\"limit\">5</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>";

    EXPECT(tripi_tools_parse_output(env_tools, strlen(env_tools), jtools, 11u, 0, &res) == 0, "parse glimmer envelope");
    EXPECT(res.reasoning_content && strcmp(res.reasoning_content, "Let me check time and run query.") == 0,
           "envelope reasoning");
    EXPECT(res.content && strcmp(res.content, "Checking both now.") == 0, "envelope commentary");
    EXPECT(res.n_calls == 2, "envelope 2 parallel calls");
    EXPECT(strcmp(res.calls[0].name, "get_time") == 0 &&
           strcmp(res.calls[0].arguments, "{\"tz\":\"Asia/Tokyo\"}") == 0, "envelope call 0");
    EXPECT(strcmp(res.calls[1].name, "run_query") == 0 &&
           strcmp(res.calls[1].arguments, "{\"sql\":\"SELECT 42\",\"limit\":5}") == 0, "envelope call 1");
    tripi_tool_parse_result_free(&res);

    /* Same envelope streamed 1 byte at a time with glimmer_mode=true */
    {
        StreamCollect sc;
        memset(&sc, 0, sizeof(sc));
        tripi_jb_init(&sc.reasoning, 64u);
        tripi_jb_init(&sc.content, 64u);

        TriPiToolStreamParser p;
        tripi_tool_stream_init(&p, jtools, 11u, 0, true, false, stream_collect_cb, &sc);
        tripi_tool_stream_set_glimmer(&p, true);
        size_t elen = strlen(env_tools);
        for (size_t i = 0; i < elen; i++) tripi_tool_stream_feed(&p, env_tools + i, 1u);
        tripi_tool_stream_finish(&p);
        tripi_tool_stream_free(&p);

        EXPECT(sc.reasoning.buf && strcmp(sc.reasoning.buf, "Let me check time and run query.") == 0,
               "glimmer stream 1B reasoning");
        EXPECT(sc.content.buf && strcmp(sc.content.buf, "Checking both now.") == 0,
               "glimmer stream 1B commentary");
        EXPECT(sc.n_heads == 2 && sc.n_args == 2, "glimmer stream 1B 2 calls");
        EXPECT(strcmp(sc.names[0], "get_time") == 0 &&
               strcmp(sc.args[0], "{\"tz\":\"Asia/Tokyo\"}") == 0, "glimmer stream 1B call 0");
        EXPECT(strcmp(sc.names[1], "run_query") == 0 &&
               strcmp(sc.args[1], "{\"sql\":\"SELECT 42\",\"limit\":5}") == 0, "glimmer stream 1B call 1");
        stream_collect_free(&sc);
    }

    /* 4. Plain Glimmer envelope without tool calls: to=self + to=user */
    const char *env_plain =
        " to=self<|message|>2+2 is 4.<|eom|>"
        "<|start|>assistant to=user<|message|>The answer is 4.";
    EXPECT(tripi_tools_parse_output(env_plain, strlen(env_plain), NULL, 12u, 0, &res) == 0, "parse plain glimmer");
    EXPECT(res.reasoning_content && strcmp(res.reasoning_content, "2+2 is 4.") == 0, "plain reasoning");
    EXPECT(res.content && strcmp(res.content, "The answer is 4.") == 0, "plain content");
    EXPECT(res.n_calls == 0, "plain 0 calls");
    tripi_tool_parse_result_free(&res);

    /* 5. max_calls=1 cap in non-streaming and streaming */
    EXPECT(tripi_tools_parse_output(env_tools, strlen(env_tools), jtools, 13u, 1, &res) == 0, "max_calls=1 non-stream");
    EXPECT(res.n_calls == 1 && strcmp(res.calls[0].name, "get_time") == 0, "max_calls=1 keeps first call only");
    tripi_tool_parse_result_free(&res);

    {
        StreamCollect sc;
        memset(&sc, 0, sizeof(sc));
        tripi_jb_init(&sc.reasoning, 64u);
        tripi_jb_init(&sc.content, 64u);
        TriPiToolStreamParser p;
        tripi_tool_stream_init(&p, jtools, 13u, 1, true, false, stream_collect_cb, &sc);
        tripi_tool_stream_set_glimmer(&p, true);
        tripi_tool_stream_feed(&p, env_tools, strlen(env_tools));
        tripi_tool_stream_finish(&p);
        tripi_tool_stream_free(&p);
        EXPECT(sc.n_heads == 1 && sc.n_args == 1 && strcmp(sc.names[0], "get_time") == 0,
               "max_calls=1 streaming keeps first call only");
        stream_collect_free(&sc);
    }

    /* 6. XML entity unescaping in invoke/parameter names + unclosed block safety */
    const char *esc_call =
        "<atem:function_calls>\n"
        "<atem:invoke name=\"ns.fn&amp;1\">\n"
        "<atem:parameter name=\"k&quot;1\">val</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>";
    EXPECT(tripi_tools_parse_output(esc_call, strlen(esc_call), NULL, 14u, 0, &res) == 0, "parse escaped attrs");
    EXPECT(res.n_calls == 1 && strcmp(res.calls[0].name, "ns.fn&1") == 0 &&
           strcmp(res.calls[0].arguments, "{\"k\\\"1\":\"val\"}") == 0, "XML entities unescaped in names");
    tripi_tool_parse_result_free(&res);

    const char *unclosed = "prefix <atem:function_calls><atem:invoke name=\"x\">";
    EXPECT(tripi_tools_parse_output(unclosed, strlen(unclosed), NULL, 15u, 0, &res) == 0, "unclosed safe");
    EXPECT(res.n_calls == 0 && res.content && strcmp(res.content, unclosed) == 0, "unclosed preserved as content");
    tripi_tool_parse_result_free(&res);

    tripi_json_free(jtools);
    return 0;
}
