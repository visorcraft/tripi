/*
 * test_api_transcript_goldens.c - Canonical baseline API/CLI/OpenAI/Ollama transcript
 *                                 goldens captured before P1/H1 refactors (Roadmap Task A4).
 *
 * Captures and verifies:
 *   1. cli_prompts_and_stops_v1.json:
 *      All current model families/templates (qwen35, qwen4, gemma4, gemma, llama3,
 *      ernie4_5, lfm3, flung, zaya1, harmony, muse-glimmer, pixellm, chatml, plain):
 *      template detection, rendered prompts (single & multi-turn, thinking off/on),
 *      default stop strings, and synthetic BPE / byte-identity token sequences.
 *   2. openai_tools_and_streams_v1.json:
 *      tripi_tools_route matrix, tool prompt rendering (qwen35 XML, qwen4 JSON/XML+effort,
 *      chatml JSON, muse-glimmer ATEM), split-prefix lengths (message count, exact byte prefix,
 *      token common prefix), response_format prompt injection, non-streaming tool output
 *      parsing (XML, JSON, ATEM, forced tool_choice, max_calls), incremental SSE delta
 *      stream transcripts, stop-string & split-UTF-8 decoding transcripts, and OpenAI
 *      usage/error default JSON shapes.
 *   3. ollama_endpoints_and_streams_v1.json:
 *      End-to-end socketpair HTTP dispatch through csrc/tripi_ollama.c + csrc/tripi_server_http.c
 *      for /api/version, /api/tags, /api/ps, /api/show, /api/generate (sync, stream NDJSON,
 *      raw, options, format), /api/chat (sync, stream NDJSON with thinking/content/tools),
 *      /api/embed (unsupported default 400 error shape), plus fixed-timestamp NDJSON/JSON
 *      formatter outputs and message/format normalization goldens.
 *
 * Usage:
 *   Verify committed fixtures:
 *     ./test_api_transcript_goldens [fixtures_dir]
 *   Generate / refresh fixtures:
 *     ./test_api_transcript_goldens --generate [fixtures_dir]
 */
#define _GNU_SOURCE

#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_ollama.h"
#include "tripi_server_http.h"
#include "tripi_stop_match.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_version.h"

#define DEFAULT_FIXTURE_DIR "tests/host/fixtures/api_transcripts"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Minimal Deterministic Synthetic GGUF BPE Tokenizer (No External Weights)
 * ============================================================================ */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} GgufBuf;

static void gb_reserve(GgufBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2u : 4096u;
    while (nc < b->len + extra) nc *= 2u;
    uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
    CHECK(nb != NULL, "oom GgufBuf");
    b->buf = nb;
    b->cap = nc;
}

static void gb_bytes(GgufBuf *b, const void *p, size_t n) {
    gb_reserve(b, n);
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
    gb_u32(b, 8u);
    gb_str(b, v);
}

static void gb_kv_u32(GgufBuf *b, const char *k, uint32_t v) {
    gb_str(b, k);
    gb_u32(b, 4u);
    gb_u32(b, v);
}

static void gb_kv_str_arr(GgufBuf *b, const char *k, const char *const *vals, size_t n) {
    gb_str(b, k);
    gb_u32(b, 9u);
    gb_u32(b, 8u);
    gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_str(b, vals[i]);
}

static void gb_kv_i32_arr(GgufBuf *b, const char *k, const int32_t *vals, size_t n) {
    gb_str(b, k);
    gb_u32(b, 9u);
    gb_u32(b, 5u);
    gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_bytes(b, &vals[i], 4u);
}

static TriPiTokenizer *build_synthetic_bpe_tok(const char *arch, const char *pre_name) {
    char b2u[256][5];
    uint8_t direct[256] = {0};
    for (int i = '!'; i <= '~'; i++) direct[i] = 1;
    for (int i = 0xA1; i <= 0xAC; i++) direct[i] = 1;
    for (int i = 0xAE; i <= 0xFF; i++) direct[i] = 1;
    uint32_t next_cp = 256;
    for (int i = 0; i < 256; i++) {
        uint32_t cp = direct[i] ? (uint32_t)i : next_cp++;
        if (cp < 0x80u) {
            b2u[i][0] = (char)cp;
            b2u[i][1] = '\0';
        } else {
            b2u[i][0] = (char)(0xC0u | (cp >> 6));
            b2u[i][1] = (char)(0x80u | (cp & 0x3Fu));
            b2u[i][2] = '\0';
        }
    }

    const char *extra_toks[] = {
        "th", "the", "re", "read", "sy", "sys", "system", "us", "user", "as", "ass", "assistant",
        "<|im_start|>",        /* 268 */
        "<|im_end|>",          /* 269 */
        "<|endoftext|>",       /* 270 */
        "<|begin_of_text|>",   /* 271 */
        "<|end_of_text|>",     /* 272 */
        "<|eot|>",             /* 273 */
        "<|start|>",           /* 274 */
        "<|message|>",         /* 275 */
        "<|eom|>",             /* 276 */
        "<|turn>",             /* 277 */
        "<turn|>",             /* 278 */
        "<eos>",               /* 279 */
    };
    const size_t n_extra = sizeof(extra_toks) / sizeof(extra_toks[0]);
    const size_t n_vocab = 256u + n_extra;

    const char *vocab[300];
    int32_t ttypes[300];
    for (size_t i = 0; i < 256u; i++) { vocab[i] = b2u[i]; ttypes[i] = 1; }
    for (size_t i = 0; i < n_extra; i++) {
        vocab[256u + i] = extra_toks[i];
        ttypes[256u + i] = (i >= 12u) ? 3 : 1;
    }

    const char *merges[] = {
        "t h", "th e",
        "r e", "re a",
        "s y", "sy s",
        "u s", "us e",
        "a s", "as s",
    };

    GgufBuf gb = { NULL, 0, 0 };
    gb_bytes(&gb, "GGUF", 4u);
    gb_u32(&gb, 3u);
    gb_u64(&gb, 0ULL);
    gb_u64(&gb, 9ULL);
    gb_kv_str(&gb, "general.architecture", arch);
    gb_kv_str(&gb, "tokenizer.ggml.model", "gpt2");
    gb_kv_str(&gb, "tokenizer.ggml.pre", pre_name);
    gb_kv_u32(&gb, "tokenizer.ggml.bos_token_id", 271u);
    gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", 270u);
    gb_kv_u32(&gb, "tokenizer.ggml.eot_token_id", 269u);
    gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, n_vocab);
    gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", ttypes, n_vocab);
    gb_kv_str_arr(&gb, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));

    char path[128];
    snprintf(path, sizeof(path), "/tmp/tripi_api_golden_tok_%d_%s.gguf", (int)getpid(), arch);
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "fopen temp gguf");
    CHECK(fwrite(gb.buf, 1u, gb.len, f) == gb.len, "fwrite temp gguf");
    fclose(f);
    free(gb.buf);

    TriPiGguf *g = tripi_gguf_open(path);
    CHECK(g != NULL, "tripi_gguf_open temp");
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    tripi_gguf_close(g);
    unlink(path);
    CHECK(tok != NULL, "tripi_tok_from_gguf temp");
    return tok;
}

static void jb_append_i32_array(TriPiJsonBuf *jb, const int32_t *ids, int32_t n) {
    tripi_jb_putc(jb, '[');
    for (int32_t i = 0; i < n; i++) {
        tripi_jb_printf(jb, "%s%d", (i > 0) ? "," : "", ids[i]);
    }
    tripi_jb_putc(jb, ']');
}

/* ============================================================================
 * Fixture 1: CLI Prompts, Template Detection, Stop Strings, Token Sequences
 * ============================================================================ */

static void build_cli_prompts_fixture(TriPiJsonBuf *jb) {
    TriPiTokenizer *bpe_tok   = build_synthetic_bpe_tok("qwen35", "qwen2");
    TriPiTokenizer *pixel_tok = tripi_tok_create_byte_identity("pixellm", 256);
    CHECK(pixel_tok != NULL, "pixel byte tokenizer");

    tripi_jb_puts(jb, "{\n  \"schema_version\": \"tripi_api_transcript_cli_v1\",\n  \"families\": [\n");

    typedef struct {
        const char *arch;
        const char *gguf_ct;
        const char *override_tmpl;
        bool        thinking;
    } FamilySpec;

    static const FamilySpec specs[] = {
        { "qwen35",         NULL, NULL, false },
        { "qwen35",         NULL, NULL, true  },
        { "qwen4exp",       "{% if effort == 'off' %}...{% endif %}", NULL, false },
        { "qwen4exp",       "{% if effort == 'off' %}...{% endif %}", NULL, true  },
        { "qwen4exp",       "<think>\n\n</think>\n\n<tool_response>", NULL, false },
        { "gemma4",         NULL, NULL, false },
        { "gemma4",         NULL, NULL, true  },
        { "gemma3",         NULL, NULL, false },
        { "llama",          NULL, NULL, false },
        { "ernie4_5",       NULL, NULL, false },
        { "lfm3",           NULL, NULL, false },
        { "flung",          NULL, NULL, false },
        { "zaya1",          NULL, NULL, false },
        { "gpt-oss",        NULL, NULL, false },
        { "muse-glimmer",   NULL, NULL, false },
        { "pixellm",        NULL, NULL, false },
        { "unknown_arch",   NULL, NULL, false },
        { "qwen35",         NULL, "plain", false },
    };

    static const TriPiChatMessage single_msgs[2] = {
        { "system", "You are a concise C systems engineer." },
        { "user",   "Explain cache locality in one sentence." },
    };
    static const TriPiChatMessage multi_msgs[4] = {
        { "system",    "You are a concise C systems engineer." },
        { "user",      "What is L1 cache?" },
        { "assistant", "Fast on-core SRAM." },
        { "user",      "How does it help read loops?" },
    };

    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); i++) {
        const FamilySpec *sp = &specs[i];
        const char *detected = tripi_chat_detect_template(sp->arch, sp->gguf_ct, sp->override_tmpl);
        const char *const *stops = tripi_chat_stop_strings(sp->arch, detected);

        size_t slen = 0, mlen = 0, plen = 0;
        char *srend = tripi_chat_render(sp->arch, detected, single_msgs, 2, sp->thinking, &slen);
        char *mrend = tripi_chat_render(sp->arch, detected, multi_msgs, 4, sp->thinking, &mlen);
        char *prend = tripi_chat_render(sp->arch, detected, multi_msgs, 3, false, &plen);
        CHECK(srend && mrend && prend, "tripi_chat_render returned NULL");

        const TriPiTokenizer *tok = (strcmp(sp->arch, "pixellm") == 0) ? pixel_tok : bpe_tok;
        int32_t *s_ids = NULL, *m_ids = NULL, *p_ids = NULL;
        int32_t sn = tripi_tok_encode(tok, srend, slen, 0, true, &s_ids);
        int32_t mn = tripi_tok_encode(tok, mrend, mlen, 0, true, &m_ids);
        int32_t pn = tripi_tok_encode(tok, prend, plen, 0, true, &p_ids);
        CHECK(sn > 0 && mn > 0 && pn >= 0, "encode chat prompts");

        int32_t common_toks = 0;
        int32_t lim = (pn < mn) ? pn : mn;
        while (common_toks < lim && p_ids[common_toks] == m_ids[common_toks]) common_toks++;

        if (i > 0) tripi_jb_puts(jb, ",\n");
        tripi_jb_puts(jb, "    {\"arch\":");
        tripi_jb_cstr(jb, sp->arch);
        tripi_jb_puts(jb, ",\"detected_template\":");
        tripi_jb_cstr(jb, detected);
        tripi_jb_printf(jb, ",\"thinking\":%s,\"stops\":[", sp->thinking ? "true" : "false");
        if (stops) {
            for (int k = 0; stops[k]; k++) {
                if (k > 0) tripi_jb_putc(jb, ',');
                tripi_jb_cstr(jb, stops[k]);
            }
        }
        tripi_jb_puts(jb, "],\"single_prompt\":");
        tripi_jb_str(jb, srend, slen);
        tripi_jb_printf(jb, ",\"single_n_tokens\":%d,\"single_token_ids\":", sn);
        jb_append_i32_array(jb, s_ids, sn);
        tripi_jb_puts(jb, ",\"multi_prompt\":");
        tripi_jb_str(jb, mrend, mlen);
        tripi_jb_printf(jb, ",\"multi_n_tokens\":%d,\"split_prefix_str_len\":%zu,\"split_prefix_common_tokens\":%d}",
                        mn, plen, common_toks);

        free(s_ids);
        free(m_ids);
        free(p_ids);
        free(srend);
        free(mrend);
        free(prend);
    }

    tripi_jb_puts(jb, "\n  ]\n}\n");
    tripi_tok_free(bpe_tok);
    tripi_tok_free(pixel_tok);
}

/* ============================================================================
 * Fixture 2: OpenAI Tool Routing, Rendering, Split-Prefix, Parsing, SSE & Stops
 * ============================================================================ */

typedef struct {
    TriPiJsonBuf events;
    int          count;
} DeltaLog;

static void record_sse_delta(const TriPiSseDelta *d, void *user) {
    DeltaLog *log = (DeltaLog *)user;
    if (log->count > 0) tripi_jb_putc(&log->events, ',');
    log->count++;
    const char *kstr = (d->kind == TRIPI_SSE_DELTA_CONTENT)   ? "content" :
                       (d->kind == TRIPI_SSE_DELTA_REASONING) ? "reasoning" :
                       (d->kind == TRIPI_SSE_DELTA_TOOL_HEAD) ? "tool_head" : "tool_args";
    tripi_jb_puts(&log->events, "{\"kind\":");
    tripi_jb_cstr(&log->events, kstr);
    tripi_jb_printf(&log->events, ",\"tool_index\":%d", d->tool_index);
    if (d->id && d->id[0]) {
        tripi_jb_puts(&log->events, ",\"id\":");
        tripi_jb_cstr(&log->events, d->id);
    }
    if (d->name && d->name[0]) {
        tripi_jb_puts(&log->events, ",\"name\":");
        tripi_jb_cstr(&log->events, d->name);
    }
    tripi_jb_puts(&log->events, ",\"data\":");
    tripi_jb_str(&log->events, d->data ? d->data : "", d->len);
    tripi_jb_putc(&log->events, '}');
}

static void build_openai_fixture(TriPiJsonBuf *jb) {
    TriPiTokenizer *tok = build_synthetic_bpe_tok("qwen35", "qwen2");

    const char *tools_json =
        "["
        "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read source file\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}},\"required\":[\"path\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"run_tests\",\"description\":\"Run test target\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"},\"strict\":{\"type\":\"boolean\"}},\"required\":[\"target\"]}}}"
        "]";
    const char *msgs_json =
        "["
        "{\"role\":\"system\",\"content\":\"You are a concise C systems engineer.\"},"
        "{\"role\":\"user\",\"content\":\"Inspect csrc/tripi_sampler.c.\"},"
        "{\"role\":\"assistant\",\"content\":\"Reading file.\",\"tool_calls\":["
          "{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"csrc/tripi_sampler.c\\\",\\\"limit\\\":40}\"}}"
        "]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"int32_t tripi_engine_sample(...);\"}"
        "]";
    const char *rf_json =
        "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"summary\",\"schema\":"
        "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}}}";

    TriPiJson *jtools = tripi_json_parse(tools_json, strlen(tools_json));
    TriPiJson *jmsgs  = tripi_json_parse(msgs_json, strlen(msgs_json));
    TriPiJson *jrf    = tripi_json_parse(rf_json, strlen(rf_json));
    const char *force_json = "{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}}";
    TriPiJson *jforce = tripi_json_parse(force_json, strlen(force_json));
    CHECK(jtools && jmsgs && jrf && jforce, "parse openai fixtures");

    tripi_jb_puts(jb, "{\n  \"schema_version\": \"tripi_api_transcript_openai_v1\",\n");

    /* 2A. Route matrix */
    tripi_jb_puts(jb, "  \"tool_routes\": [\n");
    struct {
        const char *arch;
        const char *tmpl;
        const char *kwargs;
        bool        think;
        bool        think_exp;
        const char *effort;
    } rcases[] = {
        { "qwen35",       NULL, NULL, false, false, NULL },
        { "qwen35",       NULL, NULL, true,  true,  NULL },
        { "qwen4exp",     "qwen4", NULL, false, false, NULL },
        { "qwen4exp",     "qwen4", "{\"tool_call_format\":\"xml\"}", false, false, "medium" },
        { "muse-glimmer", NULL, NULL, false, false, "high" },
        { "muse-glimmer", NULL, NULL, false, true,  NULL },
        { "llama",        "chatml", NULL, false, false, NULL },
        { "gemma4",       NULL, NULL, false, false, NULL },
    };
    for (size_t i = 0; i < sizeof(rcases) / sizeof(rcases[0]); i++) {
        TriPiJson *jk = rcases[i].kwargs ? tripi_json_parse(rcases[i].kwargs, strlen(rcases[i].kwargs)) : NULL;
        TriPiToolRoute rt;
        CHECK(tripi_tools_route(rcases[i].arch, rcases[i].tmpl, jk,
                                rcases[i].think, rcases[i].think_exp, rcases[i].effort, &rt) == 0, "route");
        if (i > 0) tripi_jb_puts(jb, ",\n");
        tripi_jb_puts(jb, "    {\"arch\":");
        tripi_jb_cstr(jb, rcases[i].arch);
        tripi_jb_printf(jb, ",\"shell\":%d,\"format\":%d,\"effort\":", (int)rt.shell, (int)rt.format);
        tripi_jb_cstr(jb, rt.effort);
        tripi_jb_printf(jb, ",\"enable_thinking\":%s,\"err\":%d}", rt.enable_thinking ? "true" : "false", rt.err);
        tripi_json_free(jk);
    }
    tripi_jb_puts(jb, "\n  ],\n");

    /* 2B. Tool prompt rendering + split-prefix lengths across all 4 tool shells */
    size_t pmsgs = tripi_tools_prefix_msg_count(jmsgs);
    tripi_jb_printf(jb, "  \"prefix_msg_count\": %zu,\n  \"rendered_prompts\": [\n", pmsgs);
    for (int s = 0; s < 5; s++) {
        const char *label = NULL;
        size_t flen = 0, plen = 0;
        char *full = NULL, *pfx = NULL;
        if (s == 0) {
            label = "qwen35_xml_nothink";
            full = tripi_tools_render_qwen35(jmsgs, jtools, NULL, false, true, 0, &flen);
            pfx  = tripi_tools_render_qwen35(jmsgs, jtools, NULL, false, false, pmsgs, &plen);
        } else if (s == 1) {
            label = "qwen35_xml_forced_read";
            full = tripi_tools_render_qwen35(jmsgs, jtools, jforce, false, true, 0, &flen);
            pfx  = tripi_tools_render_qwen35(jmsgs, jtools, jforce, false, false, pmsgs, &plen);
        } else if (s == 2) {
            label = "qwen4_json_effort_off";
            full = tripi_tools_render_qwen4(jmsgs, jtools, NULL, TRIPI_TOOL_FMT_JSON, "off", true, 0, &flen);
            pfx  = tripi_tools_render_qwen4(jmsgs, jtools, NULL, TRIPI_TOOL_FMT_JSON, "off", false, pmsgs, &plen);
        } else if (s == 3) {
            label = "chatml_json_response_format";
            full = tripi_tools_render_json_chatml(jmsgs, jtools, NULL, false, true, 0, &flen);
            pfx  = tripi_tools_render_json_chatml(jmsgs, jtools, NULL, false, false, pmsgs, &plen);
            full = tripi_tools_apply_response_format(full, &flen, jrf);
            pfx  = tripi_tools_apply_response_format(pfx,  &plen, jrf);
        } else {
            label = "glimmer_atem_medium";
            full = tripi_tools_render_glimmer(jmsgs, jtools, NULL, jrf, "medium", "2026-04-01", true, 0, &flen);
            pfx  = tripi_tools_render_glimmer(jmsgs, jtools, NULL, jrf, "medium", "2026-04-01", false, pmsgs, &plen);
        }
        CHECK(full && pfx, "tool prompt render");
        bool byte_pfx_ok = (plen <= flen && memcmp(full, pfx, plen) == 0);
        int32_t *fids = NULL, *pids = NULL;
        int32_t fn = tripi_tok_encode(tok, full, flen, 0, true, &fids);
        int32_t pn = tripi_tok_encode(tok, pfx,  plen, 0, true, &pids);
        int32_t common = 0;
        int32_t lim = (pn < fn) ? pn : fn;
        while (common < lim && fids[common] == pids[common]) common++;

        if (s > 0) tripi_jb_puts(jb, ",\n");
        tripi_jb_puts(jb, "    {\"id\":");
        tripi_jb_cstr(jb, label);
        tripi_jb_printf(jb, ",\"full_bytes\":%zu,\"prefix_bytes\":%zu,\"byte_prefix_exact\":%s,"
                            "\"full_tokens\":%d,\"prefix_tokens\":%d,\"common_prefix_tokens\":%d,"
                            "\"prompt\":",
                        flen, plen, byte_pfx_ok ? "true" : "false", fn, pn, common);
        tripi_jb_str(jb, full, flen);
        tripi_jb_putc(jb, '}');

        free(fids);
        free(pids);
        free(full);
        free(pfx);
    }
    tripi_jb_puts(jb, "\n  ],\n");

    /* 2C. Non-streaming & incremental streaming tool-call parsing transcripts */
    tripi_jb_puts(jb, "  \"tool_parse_and_stream\": [\n");
    struct {
        const char *id;
        const char *raw_output;
        bool        glimmer;
        bool        starts_in_think;
        int         max_calls;
        const char *forced_name;
    } pcases[] = {
        {
            "qwen35_xml_think_and_two_calls",
            "<think>\nCheck sampler first.\n</think>\nInspecting now.\n"
            "<tool_call>\n<function=read_file>\n<parameter=path>\ncsrc/tripi_sampler.c\n</parameter>\n"
            "<parameter=limit>\n32\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=run_tests>\n<parameter=target>\ntest-sampler-golden\n</parameter>\n"
            "<parameter=strict>\ntrue\n</parameter>\n</function>\n</tool_call>",
            false, false, 0, NULL
        },
        {
            "qwen4_json_single_cap",
            "Running call.\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"Makefile\",\"limit\":10}}\n</tool_call>\n"
            "<tool_call>\n{\"name\":\"run_tests\",\"arguments\":{\"target\":\"all\"}}\n</tool_call>",
            false, false, 1, NULL
        },
        {
            "glimmer_atem_stream",
            " to=self<|message|>Plan tool call.<|eom|><|start|>assistant to=read_file<|message|>"
            "<atem:function_calls><atem:invoke name=\"read_file\"><atem:parameter name=\"path\">csrc/tripi_bench.c</atem:parameter>"
            "<atem:parameter name=\"limit\">64</atem:parameter></atem:invoke></atem:function_calls><|eom|>",
            true, false, 0, NULL
        },
        {
            "forced_tool_choice_filter",
            "<tool_call>\n{\"name\":\"run_tests\",\"arguments\":{\"target\":\"x\"}}\n</tool_call>\n"
            "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"VERSION\"}}\n</tool_call>",
            false, false, 0, "read_file"
        },
    };

    for (size_t i = 0; i < sizeof(pcases) / sizeof(pcases[0]); i++) {
        TriPiToolParseResult res;
        memset(&res, 0, sizeof(res));
        CHECK(tripi_tools_parse_output(pcases[i].raw_output, strlen(pcases[i].raw_output),
                                       jtools, 100u + i, pcases[i].max_calls, &res) == 0, "parse_output");
        if (pcases[i].forced_name) {
            tripi_tools_keep_named_calls(&res, pcases[i].forced_name);
        }

        /* Stream in awkward 7-byte chunks to split tags & JSON tokens */
        DeltaLog dlog;
        tripi_jb_init(&dlog.events, 512u);
        dlog.count = 0;
        TriPiToolStreamParser sp;
        tripi_tool_stream_init(&sp, jtools, 100u + i, pcases[i].max_calls, true,
                               pcases[i].starts_in_think, record_sse_delta, &dlog);
        if (pcases[i].glimmer) tripi_tool_stream_set_glimmer(&sp, true);
        size_t rlen = strlen(pcases[i].raw_output);
        for (size_t off = 0; off < rlen; off += 7u) {
            size_t ch = (rlen - off < 7u) ? (rlen - off) : 7u;
            tripi_tool_stream_feed(&sp, pcases[i].raw_output + off, ch);
        }
        tripi_tool_stream_finish(&sp);
        tripi_tool_stream_free(&sp);

        if (i > 0) tripi_jb_puts(jb, ",\n");
        tripi_jb_puts(jb, "    {\"id\":");
        tripi_jb_cstr(jb, pcases[i].id);
        tripi_jb_puts(jb, ",\"parsed\":{\"reasoning\":");
        if (res.reasoning_content) tripi_jb_cstr(jb, res.reasoning_content); else tripi_jb_puts(jb, "null");
        tripi_jb_puts(jb, ",\"content\":");
        if (res.content) tripi_jb_cstr(jb, res.content); else tripi_jb_puts(jb, "null");
        tripi_jb_puts(jb, ",\"calls\":[");
        for (int c = 0; c < res.n_calls; c++) {
            if (c > 0) tripi_jb_putc(jb, ',');
            tripi_jb_puts(jb, "{\"id\":"); tripi_jb_cstr(jb, res.calls[c].id ? res.calls[c].id : "");
            tripi_jb_puts(jb, ",\"name\":"); tripi_jb_cstr(jb, res.calls[c].name ? res.calls[c].name : "");
            tripi_jb_puts(jb, ",\"arguments\":"); tripi_jb_cstr(jb, res.calls[c].arguments ? res.calls[c].arguments : "{}");
            tripi_jb_putc(jb, '}');
        }
        tripi_jb_puts(jb, "]},\"stream_deltas\":[");
        if (dlog.events.len > 0) tripi_jb_raw(jb, dlog.events.buf, dlog.events.len);
        tripi_jb_puts(jb, "]}");

        tripi_jb_free(&dlog.events);
        tripi_tool_parse_result_free(&res);
    }
    tripi_jb_puts(jb, "\n  ],\n");

    /* 2D. Stop-string + split-UTF-8 decode + tool-close counter transcripts */
    tripi_jb_puts(jb, "  \"stop_handling\": {\n");
    {
        const char *stops[3] = { "<|im_end|>", "\nUser:", "STOP_NOW" };
        TriPiStopMatcher sm;
        CHECK(tripi_stop_match_init(&sm, stops, 3) == 0, "stop_match_init");
        const char *chunks[] = { "Hello ", "caf\xC3\xA9 ", "<|im_", "end|>", "trailing" };
        int matched_at = -1;
        TriPiJsonBuf emitted;
        tripi_jb_init(&emitted, 128u);
        for (int i = 0; i < 5; i++) {
            int mr = tripi_stop_match_push(&sm, chunks[i], strlen(chunks[i]));
            if (mr > 0) { matched_at = i; break; }
            tripi_jb_raw(&emitted, chunks[i], strlen(chunks[i]));
        }
        tripi_stop_match_free(&sm);

        /* Byte-identity split UTF-8 + stop decode via tripi_stop_decode_token */
        TriPiTokenizer *btok = tripi_tok_create_byte_identity("pixellm", 256);
        TriPiStreamDecoder sdec;
        tripi_sdec_init(&sdec, btok, true);
        const char *bstop[1] = { "END" };
        TriPiStopMatcher bsm;
        CHECK(tripi_stop_match_init(&bsm, bstop, 1) == 0, "bsm init");
        const int32_t seq[] = { 'c', 'a', 'f', 0xC3, 0xA9, ' ', 'E', 'N', 'D', '!' };
        TriPiJsonBuf b_emit;
        tripi_jb_init(&b_emit, 64u);
        int b_match_idx = -1;
        for (size_t i = 0; i < sizeof(seq) / sizeof(seq[0]); i++) {
            char piece[64];
            size_t plen = 0;
            TriPiStopDecStatus st = tripi_stop_decode_token(&sdec, &bsm, seq[i], piece, sizeof(piece), &plen);
            if (st == TRIPI_STOP_DEC_MATCH) { b_match_idx = (int)i; break; }
            if (plen > 0) tripi_jb_raw(&b_emit, piece, plen);
        }
        tripi_stop_match_free(&bsm);
        tripi_tok_free(btok);

        /* Split </tool_call> close counter */
        char carry[16] = {0};
        size_t carry_len = 0;
        int tc_cnt = 0;
        const char *tc_chunks[] = { "<tool_call>a</tool_", "call><tool_call>b</to", "ol_call>" };
        for (int i = 0; i < 3; i++) {
            tc_cnt += tripi_tool_close_count(carry, &carry_len, tc_chunks[i], strlen(tc_chunks[i]));
        }

        tripi_jb_printf(jb, "    \"split_stop_matched_at\": %d, \"before_stop\": ", matched_at);
        tripi_jb_str(jb, emitted.buf ? emitted.buf : "", emitted.len);
        tripi_jb_printf(jb, ",\n    \"utf8_byte_stop_matched_at\": %d, \"utf8_before_stop\": ", b_match_idx);
        tripi_jb_str(jb, b_emit.buf ? b_emit.buf : "", b_emit.len);
        tripi_jb_printf(jb, ",\n    \"split_tool_close_count\": %d\n", tc_cnt);

        tripi_jb_free(&emitted);
        tripi_jb_free(&b_emit);
    }
    tripi_jb_puts(jb, "  },\n");

    /* 2E. Default OpenAI JSON shapes (usage & error) */
    tripi_jb_puts(jb, "  \"default_json_shapes\": {\n");
    {
        TriPiJsonBuf u0, u1, e0, e1;
        tripi_jb_init(&u0, 128u); tripi_jb_putc(&u0, '{'); tripi_format_usage(&u0, 42, 17, 0);  tripi_jb_putc(&u0, '}');
        tripi_jb_init(&u1, 128u); tripi_jb_putc(&u1, '{'); tripi_format_usage(&u1, 42, 17, 24); tripi_jb_putc(&u1, '}');
        tripi_jb_init(&e0, 128u); tripi_format_error(&e0, "invalid_request_error", "invalid_value", "n", "only n=1 is supported");
        tripi_jb_init(&e1, 128u); tripi_format_error(&e1, "server_error", NULL, NULL, "inference generation failed");

        tripi_jb_puts(jb, "    \"usage_uncached\": "); tripi_jb_raw(jb, u0.buf, u0.len);
        tripi_jb_puts(jb, ",\n    \"usage_cached\": "); tripi_jb_raw(jb, u1.buf, u1.len);
        tripi_jb_puts(jb, ",\n    \"error_with_param\": "); tripi_jb_raw(jb, e0.buf, e0.len);
        tripi_jb_puts(jb, ",\n    \"error_generic\": "); tripi_jb_raw(jb, e1.buf, e1.len);
        tripi_jb_puts(jb, "\n");

        tripi_jb_free(&u0); tripi_jb_free(&u1); tripi_jb_free(&e0); tripi_jb_free(&e1);
    }
    tripi_jb_puts(jb, "  }\n}\n");

    tripi_json_free(jtools);
    tripi_json_free(jmsgs);
    tripi_json_free(jrf);
    tripi_json_free(jforce);
    tripi_tok_free(tok);
}

/* ============================================================================
 * Fixture 3: Ollama Endpoints, Normalization & NDJSON Stream Transcripts
 * ============================================================================ */

typedef struct {
    const char *pieces[16];
    int         n_pieces;
    int         cursor;
    bool        done;
    char       *full_text;
    TriPiGenStats stats;
} MockOlStream;

typedef struct {
    TriPiOllamaModelInfo info;
    const char          *next_pieces[16];
    int                  n_next_pieces;
    const char          *next_full_text;
    bool                 next_parse_tools;
    bool                 next_starts_in_think;
    uint64_t             seq;
} MockOlBackend;

static void mol_get_info(void *user, TriPiOllamaModelInfo *out) {
    *out = ((MockOlBackend *)user)->info;
}

static int mol_submit(void *user, const TriPiOllamaGenReq *req, TriPiOllamaSubmitOut *out,
                      int *err_status, char *err_msg, size_t err_cap) {
    (void)req; (void)err_status; (void)err_msg; (void)err_cap;
    MockOlBackend *mb = (MockOlBackend *)user;
    mb->seq++;
    MockOlStream *ms = (MockOlStream *)calloc(1, sizeof(MockOlStream));
    CHECK(ms != NULL, "oom MockOlStream");
    ms->n_pieces = mb->n_next_pieces;
    for (int i = 0; i < ms->n_pieces; i++) ms->pieces[i] = mb->next_pieces[i];
    ms->full_text = strdup(mb->next_full_text ? mb->next_full_text : "");
    ms->stats.prompt_tokens    = 24;
    ms->stats.generated_tokens = 11;
    ms->stats.prefill_s        = 0.015;
    ms->stats.decode_s         = 0.055;
    snprintf(ms->stats.finish_reason, sizeof(ms->stats.finish_reason), "stop");

    out->handle          = ms;
    out->parse_tools     = mb->next_parse_tools;
    out->glimmer_mode    = false;
    out->starts_in_think = mb->next_starts_in_think;
    out->req_seq         = mb->seq;
    return 0;
}

static int  mol_wake_fd(void *u, void *h) { (void)u; (void)h; return -1; }
static bool mol_is_done(void *u, void *h) { (void)u; return ((MockOlStream *)h)->done; }
static bool mol_was_cancelled(void *u, void *h) { (void)u; (void)h; return false; }
static void mol_cancel(void *u, void *h, const char *r) { (void)u; (void)r; ((MockOlStream *)h)->done = true; }
static int  mol_drain(void *u, void *h, TriPiSseChunkCb cb, void *cb_user) {
    (void)u;
    MockOlStream *ms = (MockOlStream *)h;
    if (ms->cursor < ms->n_pieces) {
        const char *p = ms->pieces[ms->cursor++];
        cb(ms->cursor, p, strlen(p), cb_user);
        return 1;
    }
    ms->done = true;
    return -1;
}
static int mol_wait(void *u, void *h, char **out_text, size_t *out_len, TriPiGenStats *st) {
    (void)u;
    MockOlStream *ms = (MockOlStream *)h;
    if (st) *st = ms->stats;
    if (out_text) {
        *out_text = strdup(ms->full_text ? ms->full_text : "");
        if (out_len) *out_len = strlen(*out_text);
    }
    return 0;
}
static void mol_release(void *u, void *h) {
    (void)u;
    MockOlStream *ms = (MockOlStream *)h;
    if (!ms) return;
    free(ms->full_text);
    free(ms);
}

typedef struct {
    const TriPiHttpRouter *router;
    int                    fd;
} OlDispatchArg;

static void *ol_dispatch_fn(void *arg) {
    OlDispatchArg *da = (OlDispatchArg *)arg;
    (void)tripi_http_dispatch_fd(da->router, da->fd);
    close(da->fd);
    return NULL;
}

/* Normalize dynamic UTC timestamps ("YYYY-MM-DDTHH:MM:SS.uuuuuuZ") and total_duration
 * (monotonic wall-clock ns) after validating their exact format so HTTP transcripts
 * remain 100% deterministic across runs without weakening schema checks. */
static char *normalize_dynamic_ollama_body(const char *raw, size_t len) {
    TriPiJsonBuf out;
    tripi_jb_init(&out, len + 64u);
    size_t i = 0;
    while (i < len) {
        /* Detect exact RFC3339 microsecond timestamp: 2026-12-22T14:25:00.123456Z (27 chars) */
        if (i + 27u <= len &&
            isdigit((unsigned char)raw[i]) && isdigit((unsigned char)raw[i + 1]) &&
            isdigit((unsigned char)raw[i + 2]) && isdigit((unsigned char)raw[i + 3]) &&
            raw[i + 4] == '-' && raw[i + 7] == '-' && raw[i + 10] == 'T' &&
            raw[i + 13] == ':' && raw[i + 16] == ':' && raw[i + 19] == '.' &&
            raw[i + 26] == 'Z') {
            tripi_jb_puts(&out, "<UTC_TIMESTAMP>");
            i += 27u;
            continue;
        }
        /* Detect "total_duration":<digits> (wall-clock measured inside handler) */
        if (i + 17u <= len && memcmp(raw + i, "\"total_duration\":", 17u) == 0) {
            tripi_jb_raw(&out, raw + i, 17u);
            i += 17u;
            size_t d0 = i;
            while (i < len && isdigit((unsigned char)raw[i])) i++;
            CHECK(i > d0, "total_duration must be a non-negative integer");
            tripi_jb_puts(&out, "0");
            continue;
        }
        /* Normalize TRIPI_VERSION inside /api/version after asserting exact match */
        size_t vlen = strlen(TRIPI_VERSION);
        if (i + 11u + vlen + 1u <= len &&
            memcmp(raw + i, "{\"version\":\"", 12u) == 0 &&
            memcmp(raw + i + 12u, TRIPI_VERSION, vlen) == 0 &&
            raw[i + 12u + vlen] == '"') {
            tripi_jb_puts(&out, "{\"version\":\"<TRIPI_VERSION>\"");
            i += 12u + vlen + 1u;
            continue;
        }
        tripi_jb_putc(&out, raw[i++]);
    }
    return out.buf;
}

static void run_ol_http(const TriPiHttpRouter *router, const char *method, const char *path,
                        const char *body, int *out_status, char **out_norm_body) {
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair");
    OlDispatchArg da = { router, fds[1] };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, ol_dispatch_fn, &da) == 0, "pthread_create");

    size_t blen = body ? strlen(body) : 0;
    TriPiJsonBuf req;
    tripi_jb_init(&req, blen + 256u);
    tripi_jb_printf(&req, "%s %s HTTP/1.1\r\nHost: localhost\r\n", method, path);
    if (body) tripi_jb_printf(&req, "Content-Type: application/json\r\nContent-Length: %zu\r\n", blen);
    tripi_jb_puts(&req, "\r\n");
    if (body && blen > 0) tripi_jb_raw(&req, body, blen);

    size_t sent = 0;
    while (sent < req.len) {
        ssize_t n = send(fds[0], req.buf + sent, req.len - sent, MSG_NOSIGNAL);
        CHECK(n > 0, "send");
        sent += (size_t)n;
    }
    tripi_jb_free(&req);

    size_t cap = 4096u, len = 0;
    char *buf = (char *)malloc(cap);
    CHECK(buf != NULL, "oom recv");
    for (;;) {
        if (len + 1024u >= cap) {
            cap *= 2u;
            buf = (char *)realloc(buf, cap);
            CHECK(buf != NULL, "oom realloc");
        }
        ssize_t n = recv(fds[0], buf + len, cap - len - 1u, 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';
    close(fds[0]);
    pthread_join(th, NULL);

    char *sep = strstr(buf, "\r\n\r\n");
    CHECK(sep != NULL, "HTTP response separator");
    *out_status = 0;
    sscanf(buf, "HTTP/1.1 %d", out_status);
    const char *bstart = sep + 4;
    size_t rlen = len - (size_t)(bstart - buf);
    *out_norm_body = normalize_dynamic_ollama_body(bstart, rlen);
    free(buf);
}

static void build_ollama_fixture(TriPiJsonBuf *jb) {
    MockOlBackend mb;
    memset(&mb, 0, sizeof(mb));
    snprintf(mb.info.model_name, sizeof(mb.info.model_name), "smolswarm-9b");
    snprintf(mb.info.arch, sizeof(mb.info.arch), "qwen35");
    snprintf(mb.info.active_template, sizeof(mb.info.active_template), "qwen35");
    snprintf(mb.info.digest, sizeof(mb.info.digest), "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
    mb.info.size_bytes = 5368709120ULL;
    mb.info.size_vram  = 0ULL;
    mb.info.tmax       = 4096;
    mb.info.H          = 4096;
    mb.info.nl         = 32;
    mb.info.NH         = 32;
    mb.info.NKV        = 8;
    mb.info.vocab      = 151936;
    mb.info.load_duration_ns = 123456789LL;
    mb.info.has_tools  = true;
    mb.info.supports_embeddings = false;
    mb.info.default_gp.max_new        = 512;
    mb.info.default_gp.temperature    = 0.7f;
    mb.info.default_gp.top_k          = 40;
    mb.info.default_gp.top_p          = 0.95f;
    mb.info.default_gp.repeat_penalty = 1.0f;
    mb.info.default_gp.seed           = 42ULL;

    TriPiOllamaBackend ops;
    memset(&ops, 0, sizeof(ops));
    ops.get_model_info = mol_get_info;
    ops.submit         = mol_submit;
    ops.wake_fd        = mol_wake_fd;
    ops.drain_chunks   = mol_drain;
    ops.is_done        = mol_is_done;
    ops.was_cancelled  = mol_was_cancelled;
    ops.cancel         = mol_cancel;
    ops.wait_done      = mol_wait;
    ops.release        = mol_release;
    ops.embed          = NULL; /* default baseline: embeddings unsupported */

    TriPiHttpTransport tp = { NULL, -1, 4u * 1024u * 1024u, NULL };
    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);
    TriPiOllamaContext octx;
    tripi_ollama_ctx_init(&octx, &router.tp, &ops, &mb);
    CHECK(tripi_ollama_register_routes(&router, &octx) == 0, "register ollama routes");

    tripi_jb_puts(jb, "{\n  \"schema_version\": \"tripi_api_transcript_ollama_v1\",\n  \"http_endpoints\": [\n");

    struct {
        const char *id;
        const char *method;
        const char *path;
        const char *body;
        const char *full_text;
        const char *pieces[6];
        int         n_pieces;
        bool        parse_tools;
    } cases[] = {
        { "version", "GET", "/api/version", NULL, NULL, {NULL}, 0, false },
        { "tags",    "GET", "/api/tags",    NULL, NULL, {NULL}, 0, false },
        { "ps",      "GET", "/api/ps",      NULL, NULL, {NULL}, 0, false },
        { "show",    "POST", "/api/show", "{\"name\":\"smolswarm-9b\"}", NULL, {NULL}, 0, false },
        {
            "generate_nonstream", "POST", "/api/generate",
            "{\"model\":\"smolswarm-9b\",\"prompt\":\"Hi\",\"stream\":false,\"options\":{\"temperature\":0,\"num_predict\":32}}",
            "Hello from TriPi.", {NULL}, 0, false
        },
        {
            "generate_stream_ndjson", "POST", "/api/generate",
            "{\"model\":\"smolswarm-9b\",\"prompt\":\"Hi\",\"stream\":true,\"raw\":true}",
            "Hello world", { "Hello ", "world" }, 2, false
        },
        {
            "chat_nonstream_tools", "POST", "/api/chat",
            "{\"model\":\"smolswarm-9b\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Read VERSION\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}]}",
            "<think>Need VERSION.</think>Checking.\n<tool_call>\n<function=read_file>\n<parameter=path>\nVERSION\n</parameter>\n</function>\n</tool_call>",
            {NULL}, 0, true
        },
        {
            "chat_stream_ndjson_think_and_tools", "POST", "/api/chat",
            "{\"model\":\"smolswarm-9b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Read VERSION\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}]}",
            "",
            { "<think>Plan", ".</think>Hi", "<tool_call><function=read_file>", "<parameter=path>VERSION</parameter>", "</function></tool_call>" },
            5, true
        },
        {
            "embed_unsupported_default", "POST", "/api/embed",
            "{\"model\":\"smolswarm-9b\",\"input\":\"hello\"}",
            NULL, {NULL}, 0, false
        },
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        mb.next_full_text = cases[i].full_text;
        mb.n_next_pieces  = cases[i].n_pieces;
        for (int k = 0; k < cases[i].n_pieces; k++) mb.next_pieces[k] = cases[i].pieces[k];
        mb.next_parse_tools = cases[i].parse_tools;
        mb.next_starts_in_think = false;

        int st = 0;
        char *nb = NULL;
        run_ol_http(&router, cases[i].method, cases[i].path, cases[i].body, &st, &nb);

        if (i > 0) tripi_jb_puts(jb, ",\n");
        tripi_jb_puts(jb, "    {\"id\":");
        tripi_jb_cstr(jb, cases[i].id);
        tripi_jb_printf(jb, ",\"status\":%d,\"body\":", st);
        tripi_jb_cstr(jb, nb);
        tripi_jb_putc(jb, '}');
        free(nb);
    }
    tripi_jb_puts(jb, "\n  ],\n");

    /* Exact fixed-timestamp deterministic Ollama formatter goldens + normalization goldens */
    tripi_jb_puts(jb, "  \"fixed_formatters\": {\n");
    {
        char ts[36];
        tripi_ollama_format_timestamp(0, 123456789L, ts);

        TriPiJsonBuf ch_chat, ch_tool, done_chat;
        tripi_jb_init(&ch_chat, 256u);
        tripi_ollama_format_stream_chunk(&ch_chat, true, "smolswarm-9b", ts, "hi", 2u, "plan", 4u);

        tripi_jb_init(&ch_tool, 256u);
        tripi_ollama_format_stream_tool_chunk(&ch_tool, "smolswarm-9b", ts, 0, "read_file", "{\"path\":\"VERSION\"}", 18u);

        TriPiParsedToolCall tc = { "call_1_0", "read_file", "{\"path\":\"VERSION\"}" };
        tripi_jb_init(&done_chat, 512u);
        tripi_ollama_format_done_object(&done_chat, true, false, "smolswarm-9b", ts,
                                        "Checking.", 9u, "Need VERSION.", 13u,
                                        &tc, 1, "stop", 70000000LL, 123456789LL,
                                        24, 15000000LL, 11, 55000000LL);

        char err[128] = {0};
        bool has_img = false;
        const char *ol_msgs_s =
            "[{\"role\":\"user\",\"content\":\"Look\",\"images\":[\"AQID\"]},"
            "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.c\"}}}]}]";
        TriPiJson *jol = tripi_json_parse(ol_msgs_s, strlen(ol_msgs_s));
        TriPiJson *jnorm = tripi_ollama_normalize_messages(jol, &has_img, err, sizeof(err));
        CHECK(jnorm != NULL && has_img, "normalize ollama messages");
        TriPiJsonBuf norm_b;
        tripi_jb_init(&norm_b, 256u);
        tripi_jb_json(&norm_b, jnorm);

        tripi_jb_puts(jb, "    \"stream_chunk_chat\": "); tripi_jb_str(jb, ch_chat.buf, ch_chat.len);
        tripi_jb_puts(jb, ",\n    \"stream_chunk_tool\": "); tripi_jb_str(jb, ch_tool.buf, ch_tool.len);
        tripi_jb_puts(jb, ",\n    \"done_object_chat\": "); tripi_jb_raw(jb, done_chat.buf, done_chat.len);
        tripi_jb_puts(jb, ",\n    \"normalized_messages\": "); tripi_jb_raw(jb, norm_b.buf, norm_b.len);
        tripi_jb_puts(jb, "\n");

        tripi_jb_free(&ch_chat);
        tripi_jb_free(&ch_tool);
        tripi_jb_free(&done_chat);
        tripi_jb_free(&norm_b);
        tripi_json_free(jnorm);
        tripi_json_free(jol);
    }
    tripi_jb_puts(jb, "  }\n}\n");

    tripi_ollama_ctx_destroy(&octx);
}

/* ============================================================================
 * File I/O & Main
 * ============================================================================ */

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static int write_or_verify(const char *dir, const char *filename, const TriPiJsonBuf *jb, bool generate) {
    /* Always ensure our generated output parses cleanly as strict JSON */
    TriPiJson *parsed = tripi_json_parse(jb->buf, jb->len);
    if (!parsed) {
        fprintf(stderr, "FAIL: generated fixture '%s' is not valid JSON!\n", filename);
        return 1;
    }
    tripi_json_free(parsed);

    char full_path[512];
    snprintf(full_path, sizeof(full_path), "%s/%s", dir, filename);

    if (generate) {
        FILE *f = fopen(full_path, "wb");
        if (!f || fwrite(jb->buf, 1u, jb->len, f) != jb->len || fclose(f) != 0) {
            if (f) fclose(f);
            fprintf(stderr, "FAIL: cannot write '%s': %s\n", full_path, strerror(errno));
            return 1;
        }
        printf("[api-goldens] generated %s (%zu bytes)\n", full_path, jb->len);
        return 0;
    }

    size_t dlen = 0;
    char *disk = read_file_all(full_path, &dlen);
    if (!disk) {
        fprintf(stderr, "FAIL: cannot read golden fixture '%s': %s\n", full_path, strerror(errno));
        return 1;
    }
    if (dlen != jb->len || memcmp(disk, jb->buf, dlen) != 0) {
        size_t pos = 0;
        while (pos < dlen && pos < jb->len && disk[pos] == jb->buf[pos]) pos++;
        fprintf(stderr, "FAIL: fixture mismatch in '%s' at byte %zu (disk=%zu gen=%zu)\n",
                full_path, pos, dlen, jb->len);
        free(disk);
        return 1;
    }
    free(disk);
    printf("[api-goldens] verified %s (%zu bytes, exact match)\n", full_path, jb->len);
    return 0;
}

int main(int argc, char **argv) {
    bool generate = false;
    const char *dir = DEFAULT_FIXTURE_DIR;
    if (argc >= 2 && strcmp(argv[1], "--generate") == 0) {
        generate = true;
        if (argc >= 3) dir = argv[2];
    } else if (argc >= 2) {
        dir = argv[1];
    }

    TriPiJsonBuf f_cli, f_oai, f_ol;
    tripi_jb_init(&f_cli, 16384u);
    tripi_jb_init(&f_oai, 16384u);
    tripi_jb_init(&f_ol,  16384u);

    build_cli_prompts_fixture(&f_cli);
    build_openai_fixture(&f_oai);
    build_ollama_fixture(&f_ol);

    int rc = 0;
    rc |= write_or_verify(dir, "cli_prompts_and_stops_v1.json", &f_cli, generate);
    rc |= write_or_verify(dir, "openai_tools_and_streams_v1.json", &f_oai, generate);
    rc |= write_or_verify(dir, "ollama_endpoints_and_streams_v1.json", &f_ol, generate);

    tripi_jb_free(&f_cli);
    tripi_jb_free(&f_oai);
    tripi_jb_free(&f_ol);

    if (rc != 0) return 1;
    if (!generate) printf("ALL PASS (test_api_transcript_goldens)\n");
    return 0;
}
