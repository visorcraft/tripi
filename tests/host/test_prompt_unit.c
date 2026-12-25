/*
 * test_prompt_unit.c - Host-native ASan+UBSan+LSan verification suite for P1:
 *   Shared prompt preparation, tokenization, split-prefix verification,
 *   decoupled tool-parser selection, token counting, and protocol-neutral
 *   execution lifecycle (csrc/tripi_prompt.{h,c} & csrc/tripi_tools.{h,c}).
 */
#define _GNU_SOURCE

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_mm.h"
#include "tripi_prompt.h"
#include "tripi_req_opts.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_v4_families.h"

/* Portable host stubs for tripi_v4 helpers referenced by tripi_mm.c / tripi_recall_plan.c */
void tripi_v4_fwht_rows_f32(TriPiRuntime *rt, float *x, int n_rows, int K, int block_size, const float *signs_opt) {
    (void)rt; (void)x; (void)n_rows; (void)K; (void)block_size; (void)signs_opt;
}
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids,
                               int n_rows, int K, float *out_f32) {
    (void)rt; (void)src; (void)type; (void)row_ids; (void)n_rows; (void)K;
    if (out_f32 && n_rows > 0 && K > 0) {
        memset(out_f32, 0, (size_t)n_rows * (size_t)K * sizeof(float));
    }
}

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

#define CHECKF(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, __VA_ARGS__); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Deterministic Synthetic BPE Tokenizer (Matches A4 Golden Fixtures)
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
    snprintf(path, sizeof(path), "/tmp/tripi_prompt_unit_tok_%d_%s.gguf", (int)getpid(), arch);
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

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    CHECK(fseek(f, 0, SEEK_END) == 0, "fseek");
    long sz = ftell(f);
    CHECK(sz >= 0, "ftell");
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    CHECK(buf != NULL, "oom read_file_all");
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static char *json_to_str(const TriPiJson *node) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_json(&jb, node);
    return jb.buf;
}

static void make_model_ctx(TriPiPromptModelCtx *mctx, const TriPiTokenizer *tok,
                           const char *arch, const char *def_tmpl, const char *model_id,
                           TriPiModelFamily fam, int32_t tmax) {
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family = fam;
    snprintf(info.arch, sizeof(info.arch), "%s", arch);
    if (def_tmpl && def_tmpl[0]) {
        snprintf(info.default_template, sizeof(info.default_template), "%s", def_tmpl);
    }
    info.tmax  = tmax;
    info.vocab = tripi_tok_vocab_size(tok);
    info.H     = 128;
    snprintf(info.model_fp, sizeof(info.model_fp), "deadbeef0123456789abcdef");
    snprintf(info.tok_fp, sizeof(info.tok_fp), "cafebabe0123456789abcdef");
    tripi_prompt_model_ctx_from_info(&info, tok, NULL, NULL, model_id, NULL,
                                     TRIPI_TOOL_PARSER_AUTO, mctx);
    mctx->default_add_bos = 0; /* match A4 fixtures add_bos=0 */
}

/* ============================================================================
 * Test 1: A4 CLI Prompts, Stops, Tokens & Raw Mode Parity Replay
 * ============================================================================ */

static void test_a4_cli_replay(const TriPiTokenizer *bpe_tok, const TriPiTokenizer *pixel_tok) {
    size_t flen = 0u;
    char *fbuf = read_file_all("tests/host/fixtures/api_transcripts/cli_prompts_and_stops_v1.json", &flen);
    CHECK(fbuf != NULL, "read cli_prompts_and_stops_v1.json");
    TriPiJson *jfix = tripi_json_parse(fbuf, flen);
    free(fbuf);
    CHECK(jfix != NULL, "parse cli_prompts_and_stops_v1.json");

    const TriPiJson *fams = tripi_json_get(jfix, "families");
    CHECK(fams && fams->type == TRIPI_JSON_ARRAY && fams->v.arr.len == 18u, "18 A4 CLI family entries");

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

    for (size_t i = 0; i < fams->v.arr.len; i++) {
        const TriPiJson *entry = fams->v.arr.items[i];
        const char *arch      = tripi_json_get_str(entry, "arch", "");
        const char *det_tmpl  = tripi_json_get_str(entry, "detected_template", "");
        bool thinking         = tripi_json_get_bool(entry, "thinking", false);
        const TriPiJson *exp_stops = tripi_json_get(entry, "stops");
        const char *exp_single = tripi_json_get_str(entry, "single_prompt", "");
        int32_t exp_sn        = (int32_t)tripi_json_get_i64(entry, "single_n_tokens", -1);
        const TriPiJson *exp_sids = tripi_json_get(entry, "single_token_ids");
        const char *exp_multi = tripi_json_get_str(entry, "multi_prompt", "");
        int32_t exp_mn        = (int32_t)tripi_json_get_i64(entry, "multi_n_tokens", -1);

        bool is_pixel = (strcmp(arch, "pixellm") == 0);
        const TriPiTokenizer *tok = is_pixel ? pixel_tok : bpe_tok;

        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, tok, arch, det_tmpl, arch,
                       is_pixel ? TRIPI_FAMILY_PIXELLM : TRIPI_FAMILY_DENSE, 4096);

        /* Single-turn CLI chat replay */
        TriPiPromptRequest req;
        tripi_prompt_req_init_default(&req, TRIPI_PROMPT_CLIENT_CLI);
        req.is_chat                  = true;
        req.raw                      = false;
        req.chat_msgs                = single_msgs;
        req.n_chat_msgs              = 2;
        req.enable_thinking          = thinking;
        req.enable_thinking_explicit = true;

        TriPiPromptPrepared prep;
        char err[256] = {0};
        CHECKF(tripi_prompt_prepare(&mctx, &req, &prep, err, sizeof(err)) == 0,
               "CLI single prepare failed for %s/%s: %s", arch, det_tmpl, err);
        CHECKF(strcmp(prep.rendered_prompt, exp_single) == 0,
               "CLI single prompt mismatch for %s/%s", arch, det_tmpl);
        CHECKF(prep.n_prompt == exp_sn,
               "CLI single n_prompt mismatch for %s/%s: got %d exp %d",
               arch, det_tmpl, prep.n_prompt, exp_sn);
        CHECK(exp_sids && (int32_t)exp_sids->v.arr.len == prep.n_prompt, "single_token_ids len");
        for (int32_t k = 0; k < prep.n_prompt; k++) {
            CHECK((int32_t)exp_sids->v.arr.items[k]->v.num == prep.prompt_ids[k], "single token_id exact");
        }
        CHECK(exp_stops && (int)exp_stops->v.arr.len == prep.n_stops, "CLI stops count exact");
        for (int k = 0; k < prep.n_stops; k++) {
            CHECK(strcmp(prep.stop_ptrs[k], exp_stops->v.arr.items[k]->v.str.s) == 0, "CLI stop string exact");
        }

        /* Exact count-only equality */
        TriPiPromptCountResult cnt;
        CHECK(tripi_prompt_count_only(&mctx, &req, TRIPI_COUNT_DYNAMIC_STATIC_ONLY, &cnt, err, sizeof(err)) == 0,
              "CLI count_only ok");
        CHECK(cnt.prompt_tokens == prep.n_prompt && cnt.generation_tokens == 0 &&
              !cnt.generated && !cnt.archived && !cnt.history_mutated,
              "CLI count_only exact token equality and zero side effects");
        tripi_prompt_prepared_free(&prep);

        /* Multi-turn CLI chat replay + split-prefix exact verification */
        req.chat_msgs   = multi_msgs;
        req.n_chat_msgs = 4;
        CHECKF(tripi_prompt_prepare(&mctx, &req, &prep, err, sizeof(err)) == 0,
               "CLI multi prepare failed for %s/%s: %s", arch, det_tmpl, err);
        CHECKF(strcmp(prep.rendered_prompt, exp_multi) == 0,
               "CLI multi prompt mismatch for %s/%s", arch, det_tmpl);
        CHECK(prep.n_prompt == exp_mn, "CLI multi n_prompt exact");
        CHECK(prep.prefix_len >= TRIPI_PROMPT_MIN_PREFIX_TOKENS && prep.prefix_len < prep.n_prompt,
              "CLI multi split-prefix verified >=16 and non-empty tail");
        CHECK(prep.tail_len == prep.n_prompt - prep.prefix_len && prep.tail_len >= 1,
              "CLI multi tail_len >= 1");

        /* Verify exact token equality between rendered_prefix and full prompt_ids */
        int32_t *pids = NULL;
        int32_t pn = tripi_tok_encode(tok, prep.rendered_prefix, prep.rendered_prefix_len, 0, true, &pids);
        CHECK(pn >= prep.prefix_len &&
              memcmp(pids, prep.prompt_ids, (size_t)prep.prefix_len * sizeof(int32_t)) == 0,
              "CLI multi prefix token IDs exact prefix of full prompt_ids");
        free(pids);

        CHECK(tripi_prompt_count_only(&mctx, &req, TRIPI_COUNT_DYNAMIC_STATIC_ONLY, &cnt, err, sizeof(err)) == 0,
              "CLI multi count_only ok");
        CHECK(cnt.prompt_tokens == prep.n_prompt && cnt.stable_prefix_tokens == prep.prefix_len &&
              cnt.tail_tokens == prep.tail_len,
              "CLI multi count_only matches prepare exactly");
        tripi_prompt_prepared_free(&prep);
    }

    /* CLI raw mode preserves verbatim prompt, zero default stops, disabled prefix reuse */
    {
        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, bpe_tok, "qwen35", "qwen35", "qwen35-cli", TRIPI_FAMILY_DENSE, 4096);
        TriPiPromptRequest req;
        tripi_prompt_req_init_default(&req, TRIPI_PROMPT_CLIENT_CLI);
        req.is_chat        = false;
        req.raw            = true;
        req.raw_prompt     = "Raw prompt without chat template.";
        req.raw_prompt_len = strlen(req.raw_prompt);
        TriPiPromptPrepared prep;
        char err[256] = {0};
        CHECK(tripi_prompt_prepare(&mctx, &req, &prep, err, sizeof(err)) == 0, "CLI raw prepare ok");
        CHECK(strcmp(prep.rendered_prompt, req.raw_prompt) == 0, "CLI raw verbatim");
        CHECK(prep.n_stops == 0, "CLI raw has no default stops");
        CHECK(prep.prefix_len == 0 && prep.prefix_reason == TRIPI_PREFIX_REUSE_DISABLED_RAW,
              "CLI raw disables split-prefix reuse");
        tripi_prompt_prepared_free(&prep);
    }

    /* Verify CLI default on Qwen4 keeps thinking OFF even without enable_thinking_explicit */
    {
        TriPiPromptModelCtx q4ctx;
        make_model_ctx(&q4ctx, bpe_tok, "qwen4exp", "qwen4", "cli-qwen4-default", TRIPI_FAMILY_QWEN4, 4096);
        TriPiPromptRequest creq;
        tripi_prompt_req_init_default(&creq, TRIPI_PROMPT_CLIENT_CLI);
        creq.is_chat        = true;
        creq.raw_prompt     = "Hi";
        creq.raw_prompt_len = 2u;
        TriPiPromptPrepared cprep;
        char cerr[256] = {0};
        CHECK(tripi_prompt_prepare(&q4ctx, &creq, &cprep, cerr, sizeof(cerr)) == 0, "cli qwen4 default prep ok");
        CHECK(!cprep.enable_thinking && !cprep.use_tool_prompt,
              "CLI default on qwen4 keeps thinking OFF and uses exact CLI chat template");
        tripi_prompt_prepared_free(&cprep);
    }

    tripi_json_free(jfix);
    printf("ok (1) A4 CLI 18-family replay, stops, exact tokens, raw mode & count-only parity\n");
}

/* ============================================================================
 * Test 2: A4 OpenAI + Ollama Replay, Prefill, Response Format & Forced Choice
 * ============================================================================ */

static void test_a4_openai_and_ollama_replay(const TriPiTokenizer *tok) {
    size_t flen = 0u;
    char *fbuf = read_file_all("tests/host/fixtures/api_transcripts/openai_tools_and_streams_v1.json", &flen);
    CHECK(fbuf != NULL, "read openai_tools_and_streams_v1.json");
    TriPiJson *jfix = tripi_json_parse(fbuf, flen);
    free(fbuf);
    CHECK(jfix != NULL, "parse openai_tools_and_streams_v1.json");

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

    const TriPiJson *rprompts = tripi_json_get(jfix, "rendered_prompts");
    CHECK(rprompts && rprompts->type == TRIPI_JSON_ARRAY && rprompts->v.arr.len == 5u, "5 A4 OpenAI prompts");

    struct {
        const char *arch;
        const char *tmpl;
        const char *body_extra;
        const char *current_date;
    } cases[5] = {
        { "qwen35",       "qwen35",       "", NULL },
        { "qwen35",       "qwen35",       ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}}", NULL },
        { "qwen4exp",     "qwen4",        "", NULL },
        { "llama",        "chatml",       ",\"chat_template_kwargs\":{\"tool_call_format\":\"json\"},\"response_format\":RF", NULL },
        { "muse-glimmer", "muse-glimmer", ",\"reasoning_effort\":\"medium\",\"response_format\":RF", "2026-04-01" },
    };

    for (int i = 0; i < 5; i++) {
        const TriPiJson *exp = rprompts->v.arr.items[i];
        const char *exp_prompt = tripi_json_get_str(exp, "prompt", "");
        int32_t exp_ft = (int32_t)tripi_json_get_i64(exp, "full_tokens", -1);
        int32_t exp_cp = (int32_t)tripi_json_get_i64(exp, "common_prefix_tokens", -1);

        TriPiJsonBuf body;
        tripi_jb_init(&body, 2048u);
        tripi_jb_puts(&body, "{\"messages\":");
        tripi_jb_puts(&body, msgs_json);
        tripi_jb_puts(&body, ",\"tools\":");
        tripi_jb_puts(&body, tools_json);
        if (strstr(cases[i].body_extra, "RF")) {
            const char *p = strstr(cases[i].body_extra, "RF");
            tripi_jb_raw(&body, cases[i].body_extra, (size_t)(p - cases[i].body_extra));
            tripi_jb_puts(&body, rf_json);
        } else {
            tripi_jb_puts(&body, cases[i].body_extra);
        }
        tripi_jb_putc(&body, '}');

        TriPiJson *jreq = tripi_json_parse(body.buf, body.len);
        tripi_jb_free(&body);
        CHECK(jreq != NULL, "parse OpenAI request json");

        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, tok, cases[i].arch, cases[i].tmpl, "test-model", TRIPI_FAMILY_DENSE, 8192);

        TriPiPromptRequest preq;
        char err[256] = {0};
        CHECKF(tripi_prompt_from_openai_json(jreq, true, &preq, err, sizeof(err)) == 0,
               "from_openai_json case %d failed: %s", i, err);
        preq.current_date = cases[i].current_date;

        TriPiPromptPrepared prep;
        CHECKF(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0,
               "OpenAI prepare case %d failed: %s", i, err);
        CHECKF(strcmp(prep.rendered_prompt, exp_prompt) == 0,
               "OpenAI prompt mismatch case %d", i);
        CHECKF(prep.n_prompt == exp_ft,
               "OpenAI full_tokens mismatch case %d: got %d exp %d", i, prep.n_prompt, exp_ft);
        CHECKF(prep.prefix_len == exp_cp,
               "OpenAI prefix_len mismatch case %d: got %d exp %d", i, prep.prefix_len, exp_cp);

        TriPiPromptCountResult cnt;
        CHECK(tripi_prompt_count_only(&mctx, &preq, TRIPI_COUNT_DYNAMIC_STATIC_ONLY, &cnt, err, sizeof(err)) == 0,
              "OpenAI count_only ok");
        CHECK(cnt.prompt_tokens == prep.n_prompt && cnt.stable_prefix_tokens == prep.prefix_len,
              "OpenAI count_only == prepare");

        tripi_prompt_prepared_free(&prep);
        tripi_prompt_req_free_owned(&preq);
        tripi_json_free(jreq);
    }

    /* Assistant prefill appended strictly after generation prompt and excluded from stable prefix */
    {
        const char *ap_json =
            "{\"messages\":["
            "{\"role\":\"system\",\"content\":\"Be concise.\"},"
            "{\"role\":\"user\",\"content\":\"Turn one question.\"},"
            "{\"role\":\"assistant\",\"content\":\"Turn one answer.\"},"
            "{\"role\":\"user\",\"content\":\"Give JSON.\"}"
            "],\"assistant_prefill\":\"{\\\"status\\\":\\\"ok\\\"\"}";
        TriPiJson *jreq = tripi_json_parse(ap_json, strlen(ap_json));
        CHECK(jreq != NULL, "parse assistant_prefill json");
        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, tok, "qwen4exp", "qwen4", "qwen4-test", TRIPI_FAMILY_QWEN4, 4096);
        TriPiPromptRequest preq;
        char err[256] = {0};
        CHECK(tripi_prompt_from_openai_json(jreq, true, &preq, err, sizeof(err)) == 0, "from_openai ap");
        TriPiPromptPrepared prep;
        CHECK(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0, "prepare ap");
        CHECK(strstr(prep.rendered_prompt, "<think></think>{\"status\":\"ok\"") != NULL,
              "assistant_prefill appended at tail");
        CHECK(prep.rendered_prefix && strstr(prep.rendered_prefix, "\"status\"") == NULL,
              "assistant_prefill excluded from stable prefix");
        CHECK(prep.prefix_len >= 16 && prep.prefix_len < prep.n_prompt, "split prefix intact with prefill");
        tripi_prompt_prepared_free(&prep);
        tripi_prompt_req_free_owned(&preq);
        tripi_json_free(jreq);
    }

    /* Ollama /api/chat with forced tool_choice (required + named function + none) and object args */
    {
        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, tok, "qwen35", "qwen35", "smol-ollama", TRIPI_FAMILY_DENSE, 8192);

        const char *ol_forced =
            "{\"model\":\"smol-ollama\","
            "\"messages\":["
            "  {\"role\":\"user\",\"content\":\"Check VERSION\"},"
            "  {\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"VERSION\",\"limit\":5}}}]},"
            "  {\"role\":\"tool\",\"tool_name\":\"read_file\",\"content\":\"1.15.2\"}"
            "],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}}}}},"
            "           {\"type\":\"function\",\"function\":{\"name\":\"run_tests\",\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\"}}}}}],"
            "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}},"
            "\"format\":\"json\","
            "\"options\":{\"stop\":[\"END_STOP\"],\"num_predict\":64}}";
        TriPiJson *jol = tripi_json_parse(ol_forced, strlen(ol_forced));
        CHECK(jol != NULL, "parse ollama forced chat");

        TriPiPromptRequest preq;
        char err[256] = {0};
        CHECKF(tripi_prompt_from_ollama_json(jol, true, &preq, err, sizeof(err)) == 0,
               "from_ollama_json forced failed: %s", err);
        TriPiPromptPrepared prep;
        CHECKF(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0,
               "prepare ollama forced failed: %s", err);

        CHECK(prep.tool_choice_kind == TRIPI_TOOL_CHOICE_FUNCTION, "Ollama forced tool_choice_kind");
        CHECK(strcmp(prep.forced_tool_name, "read_file") == 0, "Ollama forced_tool_name=read_file");
        CHECK(strstr(prep.rendered_prompt, "\"name\":\"read_file\"") != NULL &&
              strstr(prep.rendered_prompt, "\"name\":\"run_tests\"") == NULL,
              "Ollama forced tool_choice filters tools in rendered prompt");
        CHECK(strstr(prep.rendered_prompt, "Respond with a single JSON value") != NULL,
              "Ollama format=json applied");
        CHECK(prep.n_stops >= 3 && strcmp(prep.stop_ptrs[0], "END_STOP") == 0,
              "Ollama options.stop + template stops merged");

        /* Forced tool_choice filters BOTH complete and fragmented streaming outputs! */
        const char *mixed_out =
            "<tool_call>\n<function=run_tests>\n<parameter=target>\nall\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=read_file>\n<parameter=path>\nVERSION\n</parameter>\n<parameter=limit>\n1\n</parameter>\n</function>\n</tool_call>";
        TriPiPromptParsedBlocks pb;
        CHECK(tripi_prompt_parse_output(&prep, mixed_out, strlen(mixed_out), 77u, &pb) == 0,
              "Ollama forced parse_output ok");
        CHECK(pb.n_tool_calls == 1 && strcmp(pb.tool_calls[0].name, "read_file") == 0 &&
              strcmp(pb.tool_calls[0].arguments, "{\"path\":\"VERSION\",\"limit\":1}") == 0,
              "Ollama forced complete output keeps only read_file");
        tripi_prompt_parsed_blocks_free(&pb);

        /* Also test Ollama tool_choice="required" and tool_choice="none" */
        const char *ol_req_s =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Run\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"tool_choice\":\"required\"}";
        TriPiJson *jol_req = tripi_json_parse(ol_req_s, strlen(ol_req_s));
        TriPiPromptRequest preq_r;
        TriPiPromptPrepared prep_r;
        CHECK(tripi_prompt_from_ollama_json(jol_req, true, &preq_r, err, sizeof(err)) == 0, "ollama required parse");
        CHECK(tripi_prompt_prepare(&mctx, &preq_r, &prep_r, err, sizeof(err)) == 0, "ollama required prep");
        CHECK(prep_r.tool_choice_kind == TRIPI_TOOL_CHOICE_REQUIRED &&
              strstr(prep_r.rendered_prompt, "You MUST call a function.") != NULL,
              "Ollama tool_choice=required forwarded into prompt");
        tripi_prompt_prepared_free(&prep_r);
        tripi_prompt_req_free_owned(&preq_r);
        tripi_json_free(jol_req);

        const char *ol_none_s =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"tool_choice\":\"none\"}";
        TriPiJson *jol_none = tripi_json_parse(ol_none_s, strlen(ol_none_s));
        TriPiPromptRequest preq_n;
        TriPiPromptPrepared prep_n;
        CHECK(tripi_prompt_from_ollama_json(jol_none, true, &preq_n, err, sizeof(err)) == 0, "ollama none parse");
        CHECK(tripi_prompt_prepare(&mctx, &preq_n, &prep_n, err, sizeof(err)) == 0, "ollama none prep");
        CHECK(prep_n.tool_choice_kind == TRIPI_TOOL_CHOICE_NONE && !prep_n.parse_tools &&
              strstr(prep_n.rendered_prompt, "<tools>") == NULL,
              "Ollama tool_choice=none omits tools and disables parsing");
        tripi_prompt_prepared_free(&prep_n);
        tripi_prompt_req_free_owned(&preq_n);
        tripi_json_free(jol_none);

        /* Ollama /api/generate raw mode */
        const char *ol_raw_s = "{\"prompt\":\"RAW_TEXT\",\"raw\":true}";
        TriPiJson *jol_raw = tripi_json_parse(ol_raw_s, strlen(ol_raw_s));
        TriPiPromptRequest preq_raw;
        TriPiPromptPrepared prep_raw;
        CHECK(tripi_prompt_from_ollama_json(jol_raw, false, &preq_raw, err, sizeof(err)) == 0, "ollama raw parse");
        CHECK(tripi_prompt_prepare(&mctx, &preq_raw, &prep_raw, err, sizeof(err)) == 0, "ollama raw prep");
        CHECK(prep_raw.raw_mode && strcmp(prep_raw.rendered_prompt, "RAW_TEXT") == 0 && prep_raw.n_stops == 0,
              "Ollama generate raw mode preserves verbatim prompt");
        tripi_prompt_prepared_free(&prep_raw);
        tripi_prompt_req_free_owned(&preq_raw);
        tripi_json_free(jol_raw);

        /* UBSan overflow regression: huge max_tokens / max_completion_tokens / num_predict clamp to INT32_MAX */
        const char *huge_oa_s =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":1e12}";
        TriPiJson *jhuge_oa = tripi_json_parse(huge_oa_s, strlen(huge_oa_s));
        TriPiPromptRequest preq_hoa;
        CHECK(tripi_prompt_from_openai_json(jhuge_oa, true, &preq_hoa, err, sizeof(err)) == 0,
              "openai huge max_tokens parse ok");
        CHECK(preq_hoa.max_new == INT32_MAX, "openai huge max_tokens clamps cleanly to INT32_MAX");
        tripi_prompt_req_free_owned(&preq_hoa);
        tripi_json_free(jhuge_oa);

        const char *huge_ol_s =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"options\":{\"num_predict\":999999999999}}";
        TriPiJson *jhuge_ol = tripi_json_parse(huge_ol_s, strlen(huge_ol_s));
        TriPiPromptRequest preq_hol;
        CHECK(tripi_prompt_from_ollama_json(jhuge_ol, true, &preq_hol, err, sizeof(err)) == 0,
              "ollama huge num_predict parse ok");
        CHECK(preq_hol.max_new == INT32_MAX, "ollama huge num_predict clamps cleanly to INT32_MAX");
        tripi_prompt_req_free_owned(&preq_hol);
        tripi_json_free(jhuge_ol);

        /* ABI size & field-offset check for TriPiToolStreamParser on LP64 */
#if defined(__LP64__)
        CHECK(sizeof(TriPiToolStreamParser) == 408u &&
              offsetof(TriPiToolStreamParser, glimmer_mode) == 400u &&
              offsetof(TriPiToolStreamParser, glimmer_in_tool) == 401u &&
              offsetof(TriPiToolStreamParser, parser_mode) == 402u &&
              offsetof(TriPiToolStreamParser, glimmer_seen_hdr) == 403u,
              "TriPiToolStreamParser LP64 ABI layout preserved at exactly 408 bytes");
#endif

        tripi_prompt_prepared_free(&prep);
        tripi_prompt_req_free_owned(&preq);
        tripi_json_free(jol);
    }

    tripi_json_free(jfix);
    printf("ok (2) A4 OpenAI/Ollama replay, assistant_prefill, response_format & Ollama forced tool_choice\n");
}

/* ============================================================================
 * Test 3: Decoupled Tool Parser Modes + Fragmented Streaming & Escaped Text
 * ============================================================================ */

typedef struct {
    TriPiJsonBuf thinking;
    TriPiJsonBuf text;
    int          n_heads;
    int          n_args;
    int          indices[8];
    char         ids[8][64];
    char         names[8][128];
    char         args[8][1024];
} PromptStreamCap;

static void cap_delta_cb(const TriPiPromptDelta *d, void *user) {
    PromptStreamCap *c = (PromptStreamCap *)user;
    if (d->kind == TRIPI_PROMPT_DELTA_THINKING) {
        tripi_jb_raw(&c->thinking, d->data, d->len);
    } else if (d->kind == TRIPI_PROMPT_DELTA_TEXT) {
        tripi_jb_raw(&c->text, d->data, d->len);
    } else if (d->kind == TRIPI_PROMPT_DELTA_TOOL_HEAD) {
        if (c->n_heads < 8) {
            c->indices[c->n_heads] = d->tool_index;
            snprintf(c->ids[c->n_heads], sizeof(c->ids[0]), "%s", d->id ? d->id : "");
            snprintf(c->names[c->n_heads], sizeof(c->names[0]), "%s", d->name ? d->name : "");
        }
        c->n_heads++;
    } else if (d->kind == TRIPI_PROMPT_DELTA_TOOL_ARGS) {
        if (c->n_args < 8) {
            snprintf(c->args[c->n_args], sizeof(c->args[0]), "%.*s", (int)d->len, d->data ? d->data : "");
        }
        c->n_args++;
    }
}

static void run_stream_capture(const TriPiPromptPrepared *prep, uint64_t req_seq,
                               const char *raw, size_t chunk_sz, PromptStreamCap *out) {
    memset(out, 0, sizeof(*out));
    tripi_jb_init(&out->thinking, 128u);
    tripi_jb_init(&out->text, 128u);
    TriPiPromptStreamParser sp;
    tripi_prompt_stream_init(&sp, prep, req_seq, cap_delta_cb, out);
    size_t len = strlen(raw);
    for (size_t off = 0; off < len; off += chunk_sz) {
        size_t n = (len - off < chunk_sz) ? (len - off) : chunk_sz;
        tripi_prompt_stream_feed(&sp, raw + off, n);
    }
    tripi_prompt_stream_finish(&sp);
    tripi_prompt_stream_free(&sp);
}

static void cap_free(PromptStreamCap *c) {
    tripi_jb_free(&c->thinking);
    tripi_jb_free(&c->text);
}

static void test_tool_parser_modes_and_streaming(const TriPiTokenizer *tok) {
    /* 3A. Enum string resolver for all 7 modes + invalid rejection */
    const struct { const char *name; TriPiToolParserMode mode; } all_modes[] = {
        { "auto",         TRIPI_TOOL_PARSER_AUTO },
        { "qwen35_xml",   TRIPI_TOOL_PARSER_QWEN35_XML },
        { "qwen4_json",   TRIPI_TOOL_PARSER_QWEN4_JSON },
        { "qwen4_xml",    TRIPI_TOOL_PARSER_QWEN4_XML },
        { "chatml_json",  TRIPI_TOOL_PARSER_CHATML_JSON },
        { "glimmer_atem", TRIPI_TOOL_PARSER_GLIMMER_ATEM },
        { "none",         TRIPI_TOOL_PARSER_NONE },
    };
    for (size_t i = 0; i < sizeof(all_modes) / sizeof(all_modes[0]); i++) {
        TriPiToolParserMode got = TRIPI_TOOL_PARSER_NONE;
        CHECK(tripi_tool_parser_mode_parse(all_modes[i].name, &got) == 0 && got == all_modes[i].mode,
              "tool_parser_mode_parse valid");
        CHECK(strcmp(tripi_tool_parser_mode_name(got), all_modes[i].name) == 0,
              "tool_parser_mode_name roundtrip");
    }
    TriPiToolParserMode bad = TRIPI_TOOL_PARSER_AUTO;
    CHECK(tripi_tool_parser_mode_parse("bogus", &bad) != 0, "reject bogus tool_parser");
    CHECK(tripi_tool_parser_mode_parse("", &bad) != 0, "reject empty tool_parser");
    CHECK(tripi_tool_parser_mode_parse(NULL, &bad) != 0, "reject NULL tool_parser");

    const char *tools_json =
        "["
        "{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "  \"path\":{\"type\":\"string\"},\"code\":{\"type\":\"string\"},\"line\":{\"type\":\"integer\"},\"ok\":{\"type\":\"boolean\"}}}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "  \"path\":{\"type\":\"string\"}}}}}"
        "]";
    const char *msgs_json = "[{\"role\":\"user\",\"content\":\"Do tool calls.\"}]";
    TriPiJson *jtools = tripi_json_parse(tools_json, strlen(tools_json));
    TriPiJson *jmsgs  = tripi_json_parse(msgs_json, strlen(msgs_json));
    CHECK(jtools && jmsgs, "parse tool parser fixtures");

    /* Payloads across XML, JSON (with escaped quotes/newlines/backslashes + args-before-name), and ATEM */
    const char *xml_multi_escaped =
        "<think>\nPlan with \"quotes\" and \\ slash.\n</think>\n"
        "Writing code now.\n"
        "<tool_call>\n<function=write_file>\n"
        "<parameter=path>\nsrc/\"a\\b\".c\n</parameter>\n"
        "<parameter=code>\nint f(void) {\n    printf(\"hi\\n\");\n    return 0;\n}\n</parameter>\n"
        "<parameter=line>\n42\n</parameter>\n"
        "<parameter=ok>\ntrue\n</parameter>\n"
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>\nVERSION\n</parameter>\n</function>\n</tool_call>";

    const char *json_multi_escaped =
        "Running JSON calls.\n"
        "<tool_call>\n{\"arguments\":{\"path\":\"a\\\"b.c\",\"code\":\"x\\ny\\\\z\",\"line\":7,\"ok\":false},\"name\":\"write_file\"}\n</tool_call>\n"
        "<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}\n</tool_call>";

    const char *atem_multi_escaped =
        " to=self<|message|>Thinking ATEM.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Calling two tools.<|eom|>"
        "<|start|>assistant to=write_file<|message|>"
        "<atem:function_calls><atem:invoke name=\"write_file\">"
        "<atem:parameter name=\"path\">dir/a&amp;b.c</atem:parameter>"
        "<atem:parameter name=\"code\">  line1\n  \"line2\"  </atem:parameter>"
        "<atem:parameter name=\"line\">9</atem:parameter>"
        "<atem:parameter name=\"ok\">true</atem:parameter>"
        "</atem:invoke></atem:function_calls><|eom|>"
        "<|start|>assistant to=read_file<|message|>"
        "<atem:function_calls><atem:invoke name=\"read_file\">"
        "<atem:parameter name=\"path\">Makefile</atem:parameter>"
        "</atem:invoke></atem:function_calls>";

    TriPiPromptModelCtx mctx;
    make_model_ctx(&mctx, tok, "qwen35", "qwen35", "parser-test", TRIPI_FAMILY_DENSE, 4096);

    const size_t chunk_sizes[] = { 1u, 2u, 3u, 7u };

    /* 3B. Explicit --tool-parser none disables extraction on XML, JSON, AND ATEM (complete + streaming) */
    {
        TriPiPromptRequest preq;
        tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
        preq.is_chat              = true;
        preq.jmsgs                = jmsgs;
        preq.jtools               = jtools;
        preq.tool_parser          = TRIPI_TOOL_PARSER_NONE;
        preq.tool_parser_explicit = true;
        TriPiPromptPrepared prep;
        char err[256] = {0};
        CHECK(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0, "prep none ok");
        CHECK(prep.resolved_tool_parser == TRIPI_TOOL_PARSER_NONE && !prep.parse_tools,
              "none mode disables parse_tools");

        const char *inputs[3] = { xml_multi_escaped, json_multi_escaped, atem_multi_escaped };
        for (int k = 0; k < 3; k++) {
            TriPiPromptParsedBlocks pb;
            CHECK(tripi_prompt_parse_output(&prep, inputs[k], strlen(inputs[k]), 50u + (uint64_t)k, &pb) == 0,
                  "parse none ok");
            CHECK(pb.n_tool_calls == 0, "tool-parser=none extracts 0 tool calls");
            CHECK(pb.text && (strstr(pb.text, "<tool_call>") != NULL ||
                              strstr(pb.text, "<atem:function_calls>") != NULL),
                  "tool-parser=none preserves raw tool markup in text");

            PromptStreamCap sc;
            run_stream_capture(&prep, 50u + (uint64_t)k, inputs[k], 3u, &sc);
            CHECK(sc.n_heads == 0 && sc.n_args == 0, "streaming tool-parser=none emits 0 tool calls");
            CHECK(sc.text.buf && (strstr(sc.text.buf, "<tool_call>") != NULL ||
                                  strstr(sc.text.buf, "<atem:function_calls>") != NULL),
                  "streaming tool-parser=none preserves raw tool markup");
            cap_free(&sc);
            tripi_prompt_parsed_blocks_free(&pb);
        }
        tripi_prompt_prepared_free(&prep);
    }

    /* 3C. Every explicit mode parses ONLY its own format (and rejects other formats as literal text)
     *     with 100% parity across complete and 1B/2B/3B/7B fragmented streaming! */
    const struct {
        TriPiToolParserMode mode;
        const char         *matching_input;
        const char         *non_matching_input;
    } mode_matrix[] = {
        { TRIPI_TOOL_PARSER_QWEN35_XML,   xml_multi_escaped,  json_multi_escaped },
        { TRIPI_TOOL_PARSER_QWEN4_XML,    xml_multi_escaped,  atem_multi_escaped },
        { TRIPI_TOOL_PARSER_QWEN4_JSON,   json_multi_escaped, xml_multi_escaped  },
        { TRIPI_TOOL_PARSER_CHATML_JSON,  json_multi_escaped, atem_multi_escaped },
        { TRIPI_TOOL_PARSER_GLIMMER_ATEM, atem_multi_escaped, xml_multi_escaped  },
    };

    for (size_t mi = 0; mi < sizeof(mode_matrix) / sizeof(mode_matrix[0]); mi++) {
        TriPiPromptRequest preq;
        tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
        preq.is_chat              = true;
        preq.jmsgs                = jmsgs;
        preq.jtools               = jtools;
        preq.tool_parser          = mode_matrix[mi].mode;
        preq.tool_parser_explicit = true;

        TriPiPromptPrepared prep;
        char err[256] = {0};
        CHECK(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0, "prep explicit mode ok");
        CHECK(prep.resolved_tool_parser == mode_matrix[mi].mode && prep.parse_tools,
              "explicit mode resolved accurately");

        /* Matching input: complete parse */
        TriPiPromptParsedBlocks pb;
        CHECK(tripi_prompt_parse_output(&prep, mode_matrix[mi].matching_input,
                                        strlen(mode_matrix[mi].matching_input),
                                        200u + mi, &pb) == 0, "parse matching input");
        CHECKF(pb.n_tool_calls == 2, "mode %s expected 2 calls got %d",
               tripi_tool_parser_mode_name(mode_matrix[mi].mode), pb.n_tool_calls);
        CHECK(strcmp(pb.tool_calls[0].name, "write_file") == 0 &&
              strcmp(pb.tool_calls[1].name, "read_file") == 0, "2 calls names exact");
        /* Validate call 0 arguments are valid JSON with proper escaped characters */
        TriPiJson *a0 = tripi_json_parse(pb.tool_calls[0].arguments, strlen(pb.tool_calls[0].arguments));
        CHECK(a0 && a0->type == TRIPI_JSON_OBJECT, "call 0 args valid JSON");
        CHECK(tripi_json_get(a0, "path") != NULL && tripi_json_get(a0, "code") != NULL &&
              tripi_json_get(a0, "line")->type == TRIPI_JSON_NUMBER &&
              tripi_json_get(a0, "ok")->type == TRIPI_JSON_BOOL,
              "call 0 typed/escaped args intact");
        tripi_json_free(a0);

        /* Fragmented streaming parity across 1B, 2B, 3B, 7B chunks */
        for (size_t ci = 0; ci < sizeof(chunk_sizes) / sizeof(chunk_sizes[0]); ci++) {
            PromptStreamCap sc;
            run_stream_capture(&prep, 200u + mi, mode_matrix[mi].matching_input, chunk_sizes[ci], &sc);
            CHECKF(sc.n_heads == 2 && sc.n_args == 2,
                   "mode %s chunk=%zu expected 2 streamed calls, got h=%d a=%d",
                   tripi_tool_parser_mode_name(mode_matrix[mi].mode), chunk_sizes[ci],
                   sc.n_heads, sc.n_args);
            CHECK(strcmp(sc.names[0], pb.tool_calls[0].name) == 0 &&
                  strcmp(sc.args[0], pb.tool_calls[0].arguments) == 0 &&
                  strcmp(sc.names[1], pb.tool_calls[1].name) == 0 &&
                  strcmp(sc.args[1], pb.tool_calls[1].arguments) == 0,
                  "fragmented streaming args == complete parsed args");
            cap_free(&sc);
        }
        tripi_prompt_parsed_blocks_free(&pb);

        /* Non-matching format MUST NOT be parsed as tool calls in EITHER complete or streaming! */
        CHECK(tripi_prompt_parse_output(&prep, mode_matrix[mi].non_matching_input,
                                        strlen(mode_matrix[mi].non_matching_input),
                                        300u + mi, &pb) == 0, "parse non-matching input");
        CHECKF(pb.n_tool_calls == 0, "mode %s must reject wrong wire format (got %d calls)",
               tripi_tool_parser_mode_name(mode_matrix[mi].mode), pb.n_tool_calls);
        tripi_prompt_parsed_blocks_free(&pb);

        PromptStreamCap sc_bad;
        run_stream_capture(&prep, 300u + mi, mode_matrix[mi].non_matching_input, 2u, &sc_bad);
        CHECKF(sc_bad.n_heads == 0 && sc_bad.n_args == 0,
               "streaming mode %s must reject wrong wire format (got h=%d a=%d)",
               tripi_tool_parser_mode_name(mode_matrix[mi].mode), sc_bad.n_heads, sc_bad.n_args);
        cap_free(&sc_bad);

        tripi_prompt_prepared_free(&prep);
    }

    /* 3D. Forced tool_choice filtering parity in fragmented streaming (1-byte chunks) */
    {
        TriPiPromptRequest preq;
        tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
        preq.is_chat             = true;
        preq.jmsgs               = jmsgs;
        preq.jtools              = jtools;
        preq.tool_choice_kind    = TRIPI_TOOL_CHOICE_FUNCTION;
        preq.forced_tool_name    = "read_file";
        preq.parallel_tool_calls = false; /* max_tool_calls = 1 */
        preq.tool_parser         = TRIPI_TOOL_PARSER_QWEN4_JSON;
        preq.tool_parser_explicit = true;

        TriPiPromptPrepared prep;
        char err[256] = {0};
        CHECK(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0, "forced json prep ok");

        TriPiPromptParsedBlocks pb;
        CHECK(tripi_prompt_parse_output(&prep, json_multi_escaped, strlen(json_multi_escaped), 400u, &pb) == 0,
              "forced complete ok");
        CHECK(pb.n_tool_calls == 1 && strcmp(pb.tool_calls[0].name, "read_file") == 0 &&
              strcmp(pb.tool_calls[0].arguments, "{\"path\":\"README.md\"}") == 0,
              "forced complete skips write_file and keeps read_file");

        PromptStreamCap sc;
        run_stream_capture(&prep, 400u, json_multi_escaped, 1u, &sc);
        CHECK(sc.n_heads == 1 && sc.n_args == 1 && sc.indices[0] == 0 &&
              strcmp(sc.names[0], "read_file") == 0 &&
              strcmp(sc.args[0], pb.tool_calls[0].arguments) == 0,
              "forced 1B streaming skips write_file, re-indexes read_file to 0");
        cap_free(&sc);
        tripi_prompt_parsed_blocks_free(&pb);
        tripi_prompt_prepared_free(&prep);
    }

    tripi_json_free(jtools);
    tripi_json_free(jmsgs);
    printf("ok (3) all 7 --tool-parser modes, decoupled parser, escaped args & 1B/2B/3B/7B streaming parity\n");
}

/* ============================================================================
 * Test 4: Strict Immutability & Private History vs Recall Evidence Separation
 * ============================================================================ */

typedef struct {
    int  calls;
    int  count_only_calls;
    int  budget_cb_calls;
    bool archived_flag;
    bool mutated_flag;
    const char *evidence_text;
} MockRecallProvider;

static int mock_recall_query_cb(
    const char *query_text,
    size_t query_len,
    int32_t max_prompt_toks,
    size_t dyn_max_chars,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    bool count_only,
    void *user,
    bool *out_injected,
    char **out_merged_turn,
    size_t *out_merged_len,
    double *out_top_score,
    char *out_sources_csv,
    size_t sources_cap
) {
    MockRecallProvider *mp = (MockRecallProvider *)user;
    mp->calls++;
    if (count_only) mp->count_only_calls++;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, query_len + strlen(mp->evidence_text) + 64u);
    tripi_jb_puts(&jb, "[Retrieved context from memory]\n");
    tripi_jb_puts(&jb, mp->evidence_text);
    tripi_jb_puts(&jb, "\n\n[User question]\n");
    tripi_jb_raw(&jb, query_text, query_len);

    CHECK(count_toks_fn != NULL, "recall provider receives exact count_toks_fn");
    int32_t counted = count_toks_fn(jb.buf, jb.len, count_ctx);
    mp->budget_cb_calls++;
    CHECK(counted > 0 && counted <= max_prompt_toks && dyn_max_chars > 0u,
          "recall budget callback uses unified render+tokenize within max_prompt_toks");

    *out_injected    = true;
    *out_merged_turn = jb.buf;
    *out_merged_len  = jb.len;
    *out_top_score   = 4.25;
    snprintf(out_sources_csv, sources_cap, "csrc/tripi_prompt.c:L1-L40");
    return 0;
}

static void test_immutability_and_recall_separation(const TriPiTokenizer *tok) {
    const char *msgs_s =
        "["
        "{\"role\":\"system\",\"content\":\"You are a precise TriPi kernel systems engineer working on CIX P1.\"},"
        "{\"role\":\"user\",\"content\":\"Summarize the split-prefix verification rules.\"},"
        "{\"role\":\"assistant\",\"content\":\"A stable prefix must match exact tokens with at least 16 tokens and a non-empty tail.\"},"
        "{\"role\":\"user\",\"content\":\"Where is tripi_prompt_verify_split_prefix implemented?\"}"
        "]";
    TriPiJson *jmsgs = tripi_json_parse(msgs_s, strlen(msgs_s));
    CHECK(jmsgs != NULL, "parse immutability jmsgs");

    /* Snapshot original JSON text and inner user string pointer before ANY call */
    char *before_json = json_to_str(jmsgs);
    const TriPiJson *orig_last_c = tripi_json_get(jmsgs->v.arr.items[3], "content");
    const char *orig_ptr = orig_last_c->v.str.s;
    size_t orig_len = orig_last_c->v.str.len;

    TriPiPromptModelCtx mctx;
    make_model_ctx(&mctx, tok, "qwen4exp", "qwen4", "qwen4-lease", TRIPI_FAMILY_QWEN4, 4096);
    snprintf(mctx.model_namespace, sizeof(mctx.model_namespace), "tenant-lease-ns-a");

    /* 4A. Explicit separated recall_evidence */
    TriPiPromptRequest reqA, reqB;
    tripi_prompt_req_init_default(&reqA, TRIPI_PROMPT_CLIENT_OPENAI);
    reqA.is_chat              = true;
    reqA.jmsgs                = jmsgs;
    reqA.tenant_id            = "tenant_alpha";
    reqA.conversation_id      = "conv_1";
    reqA.recall_evidence.text = "EVIDENCE_ALPHA: tripi_prompt_verify_split_prefix lives in csrc/tripi_prompt.c.";
    reqA.recall_evidence.len  = strlen(reqA.recall_evidence.text);
    reqA.recall_evidence.sources_csv = "csrc/tripi_prompt.c:L600";

    reqB = reqA;
    reqB.recall_evidence.text = "EVIDENCE_BETA_COMPLETELY_DIFFERENT_DOCUMENT_BODY_WITH_MORE_WORDS";
    reqB.recall_evidence.len  = strlen(reqB.recall_evidence.text);

    TriPiPromptPrepared prepA, prepB;
    char err[256] = {0};
    CHECK(tripi_prompt_prepare(&mctx, &reqA, &prepA, err, sizeof(err)) == 0, "prepA ok");
    CHECK(tripi_prompt_prepare(&mctx, &reqB, &prepB, err, sizeof(err)) == 0, "prepB ok");

    /* Verify original jmsgs is 100% untouched (deep content + pointer identity) */
    char *after_json = json_to_str(jmsgs);
    CHECK(strcmp(before_json, after_json) == 0, "original jmsgs strictly immutable");
    CHECK(orig_last_c->v.str.s == orig_ptr && orig_last_c->v.str.len == orig_len,
          "original jmsgs string pointer & length untouched");
    free(after_json);

    /* Verify strict separation of private history vs injected recall evidence */
    CHECK(prepA.recall_injected && prepB.recall_injected, "both injected recall");
    CHECK(prepA.base_prompt_tokens == prepB.base_prompt_tokens, "private base_prompt_tokens identical");
    CHECK(prepA.recall_evidence_tokens == prepA.n_prompt - prepA.base_prompt_tokens &&
          prepA.recall_evidence_tokens > 0, "recall_evidence_tokens exact delta");
    CHECK(strstr(prepA.rendered_prompt, "EVIDENCE_ALPHA") != NULL, "final prompt includes evidence A");
    CHECK(prepA.rendered_prefix != NULL && strstr(prepA.rendered_prefix, "EVIDENCE_ALPHA") == NULL,
          "stable prefix MUST NOT contain injected recall evidence");
    CHECK(prepA.prefix_id.recall_digest[0] == '\0' && prepB.prefix_id.recall_digest[0] == '\0',
          "prefix_id.recall_digest is empty at checkpoint boundary");
    CHECK(prepA.prefix_len >= 16 && prepA.prefix_len == prepB.prefix_len,
          "same private history shares exact same split-prefix length across different recall injections");
    CHECK(memcmp(prepA.prompt_ids, prepB.prompt_ids, (size_t)prepA.prefix_len * sizeof(int32_t)) == 0,
          "shared prefix token IDs are byte-identical despite different recall evidence in tail");

    /* Verify count-only equals prepare with explicit recall evidence */
    TriPiPromptCountResult cntA;
    CHECK(tripi_prompt_count_only(&mctx, &reqA, TRIPI_COUNT_DYNAMIC_STATIC_ONLY, &cntA, err, sizeof(err)) == 0,
          "count_only explicit recall ok");
    CHECK(cntA.prompt_tokens == prepA.n_prompt &&
          cntA.base_prompt_tokens == prepA.base_prompt_tokens &&
          cntA.recall_evidence_tokens == prepA.recall_evidence_tokens &&
          cntA.stable_prefix_tokens == prepA.prefix_len &&
          cntA.generation_tokens == 0 && !cntA.generated && !cntA.archived && !cntA.history_mutated,
          "count_only matches explicit recall prepare exactly");

    tripi_prompt_prepared_free(&prepA);
    tripi_prompt_prepared_free(&prepB);

    /* 4B. Dynamic recall provider: STATIC_ONLY skips query, RESOLVE_READONLY equals prepare! */
    MockRecallProvider mp;
    memset(&mp, 0, sizeof(mp));
    mp.evidence_text = "DYNAMIC_RECALL_FACT: min_prefix=16 and tail>=1.";

    TriPiPromptRequest reqD;
    tripi_prompt_req_init_default(&reqD, TRIPI_PROMPT_CLIENT_OPENAI);
    reqD.is_chat           = true;
    reqD.jmsgs             = jmsgs;
    reqD.recall_query_fn   = mock_recall_query_cb;
    reqD.recall_query_user = &mp;
    reqD.use_recall        = true;
    reqD.use_recall_explicit = true;
    reqD.max_new           = 128;

    TriPiPromptCountResult cnt_static;
    CHECK(tripi_prompt_count_only(&mctx, &reqD, TRIPI_COUNT_DYNAMIC_STATIC_ONLY,
                                  &cnt_static, err, sizeof(err)) == 0, "count_only static ok");
    CHECK(mp.calls == 0 && cnt_static.dynamic_recall_skipped && !cnt_static.dynamic_recall_resolved &&
          cnt_static.recall_evidence_tokens == 0 && cnt_static.generation_tokens == 0 &&
          !cnt_static.generated && !cnt_static.archived && !cnt_static.history_mutated,
          "STATIC_ONLY skips dynamic recall query cleanly with zero side effects");

    TriPiPromptCountResult cnt_ro;
    CHECK(tripi_prompt_count_only(&mctx, &reqD, TRIPI_COUNT_DYNAMIC_RESOLVE_READONLY,
                                  &cnt_ro, err, sizeof(err)) == 0, "count_only resolve_readonly ok");
    CHECK(mp.calls == 1 && mp.count_only_calls == 1 && mp.budget_cb_calls == 1 &&
          cnt_ro.dynamic_recall_resolved && !cnt_ro.dynamic_recall_skipped &&
          cnt_ro.recall_evidence_tokens > 0 && cnt_ro.generation_tokens == 0 &&
          !cnt_ro.generated && !cnt_ro.archived && !cnt_ro.history_mutated,
          "RESOLVE_READONLY resolves dynamic recall read-only");

    TriPiPromptPrepared prepD;
    CHECK(tripi_prompt_prepare(&mctx, &reqD, &prepD, err, sizeof(err)) == 0, "prepare dynamic recall ok");
    CHECK(cnt_ro.prompt_tokens == prepD.n_prompt &&
          cnt_ro.base_prompt_tokens == prepD.base_prompt_tokens &&
          cnt_ro.recall_evidence_tokens == prepD.recall_evidence_tokens &&
          cnt_ro.stable_prefix_tokens == prepD.prefix_len &&
          cnt_ro.tail_tokens == prepD.tail_len,
          "count_only(RESOLVE_READONLY) == prepare(dynamic recall) exact token equality");
    CHECK(strstr(prepD.rendered_prefix, "DYNAMIC_RECALL_FACT") == NULL,
          "dynamic recall never enters stable prefix");

    after_json = json_to_str(jmsgs);
    CHECK(strcmp(before_json, after_json) == 0, "jmsgs still immutable after dynamic recall & budget cb");
    free(after_json);
    free(before_json);
    tripi_prompt_prepared_free(&prepD);
    tripi_json_free(jmsgs);
    printf("ok (4) strict message immutability, private-vs-evidence separation & dynamic recall count-only\n");
}

/* ============================================================================
 * Test 5: Split-Prefix Exact Verification (<16, Empty Tail, Late-Msg Shorten)
 * ============================================================================ */

static char *late_msg_dependent_header_render(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    const TriPiJson *jresponse_format,
    bool enable_thinking,
    bool add_generation_prompt,
    size_t *out_len,
    void *user
) {
    (void)jtools; (void)jtool_choice; (void)jresponse_format; (void)enable_thinking; (void)user;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    /* Header depends on total message count -> prefix-only slice diverges at byte 0! */
    tripi_jb_printf(&jb, "COUNT=%zu\n", jmsgs ? jmsgs->v.arr.len : 0u);
    for (size_t i = 0; jmsgs && i < jmsgs->v.arr.len; i++) {
        const char *role = tripi_json_get_str(jmsgs->v.arr.items[i], "role", "user");
        const char *cont = tripi_json_get_str(jmsgs->v.arr.items[i], "content", "");
        tripi_jb_printf(&jb, "%s: %s\n", role, cont);
    }
    if (add_generation_prompt) tripi_jb_puts(&jb, "assistant: ");
    if (out_len) *out_len = jb.len;
    return jb.buf;
}

static void test_split_prefix_verification(const TriPiTokenizer *tok) {
    /* 5A. Direct unit checks on tripi_prompt_verify_split_prefix: <16, ==16 + tail=1, empty tail */
    int32_t full[32], pfx[32];
    for (int i = 0; i < 32; i++) { full[i] = 10 + i; pfx[i] = 10 + i; }

    int32_t common = 0;
    bool shortened = false;
    TriPiPrefixReuseReason reason = TRIPI_PREFIX_REUSE_ENABLED;

    /* 15 shared tokens -> DISABLED */
    CHECK(tripi_prompt_verify_split_prefix(pfx, 15, full, 20, &common, &shortened, &reason) == 0 &&
          common == 15 && !shortened && reason == TRIPI_PREFIX_REUSE_DISABLED_TOO_SHORT,
          "15 tokens disabled (<16)");

    /* 16 shared tokens + 1 tail token -> ENABLED */
    CHECK(tripi_prompt_verify_split_prefix(pfx, 16, full, 17, &common, &shortened, &reason) == 16 &&
          common == 16 && !shortened && reason == TRIPI_PREFIX_REUSE_ENABLED,
          "16 tokens + 1 tail token enabled");

    /* 16 shared tokens + 0 tail tokens -> DISABLED (empty tail) */
    CHECK(tripi_prompt_verify_split_prefix(pfx, 16, full, 16, &common, &shortened, &reason) == 0 &&
          common == 16 && !shortened && reason == TRIPI_PREFIX_REUSE_DISABLED_EMPTY_TAIL,
          "empty remaining tail disabled");

    /* BPE/late-msg divergence at token 18 of 24 -> shortened to 18 (>=16, tail=14) */
    pfx[18] = 999;
    CHECK(tripi_prompt_verify_split_prefix(pfx, 24, full, 32, &common, &shortened, &reason) == 18 &&
          common == 18 && shortened && reason == TRIPI_PREFIX_REUSE_ENABLED,
          "shortened to verified common length 18");

    /* Divergence at token 5 of 24 -> <16 -> disabled DIVERGED */
    pfx[5] = 888;
    CHECK(tripi_prompt_verify_split_prefix(pfx, 24, full, 32, &common, &shortened, &reason) == 0 &&
          common == 5 && shortened && reason == TRIPI_PREFIX_REUSE_DISABLED_DIVERGED,
          "divergence below 16 disables reuse");

    /* 5B. Real Qwen3.5 late-message dependency (last_query_index flips assistant <think>!) */
    {
        const char *q35_msgs =
            "["
            "{\"role\":\"system\",\"content\":\"You are a helpful C11 systems engineer.\"},"
            "{\"role\":\"user\",\"content\":\"First question.\"},"
            "{\"role\":\"assistant\",\"reasoning_content\":\"Internal thought.\",\"content\":\"First answer.\"},"
            "{\"role\":\"user\",\"content\":\"Second question.\"}"
            "]";
        TriPiJson *jm = tripi_json_parse(q35_msgs, strlen(q35_msgs));
        CHECK(jm != NULL, "parse qwen35 late-msg fixture");

        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, tok, "qwen35", "qwen35", "qwen35-test", TRIPI_FAMILY_DENSE, 4096);

        TriPiPromptRequest preq;
        tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
        preq.is_chat = true;
        preq.jmsgs   = jm;

        TriPiPromptPrepared prep;
        char err[256] = {0};
        CHECK(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0, "qwen35 late-msg prep ok");
        /* Prefix-only [sys, u1, a1] rendered a1 WITH <think>Internal thought.</think>,
         * while full [sys, u1, a1, u2] rendered a1 WITHOUT <think>!
         * Exact verification MUST shorten prefix_len to right before <think>! */
        CHECK(prep.prefix_shortened, "Qwen3.5 late-message last_query_index triggers prefix shortening");
        CHECK(prep.prefix_len >= 16 && prep.prefix_len < prep.raw_prefix_tokens &&
              prep.prefix_len < prep.n_prompt,
              "Qwen3.5 shortened prefix is >=16 and strictly shorter than raw prefix");
        int32_t *pids = NULL;
        int32_t pn = tripi_tok_encode(tok, prep.rendered_prefix, prep.rendered_prefix_len, 0, true, &pids);
        CHECK(pn == prep.raw_prefix_tokens &&
              memcmp(pids, prep.prompt_ids, (size_t)prep.prefix_len * sizeof(int32_t)) == 0 &&
              pids[prep.prefix_len] != prep.prompt_ids[prep.prefix_len],
              "shortened prefix stops at exact first diverging token");
        free(pids);
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(jm);
    }

    /* 5C. Real Glimmer split-prefix exact verification */
    {
        const char *gl_msgs =
            "["
            "{\"role\":\"system\",\"content\":\"Be concise and accurate on CIX P1 systems.\"},"
            "{\"role\":\"user\",\"content\":\"Turn 1.\"},"
            "{\"role\":\"assistant\",\"content\":\"Answer 1.\"},"
            "{\"role\":\"user\",\"content\":\"Turn 2.\"}"
            "]";
        TriPiJson *jm = tripi_json_parse(gl_msgs, strlen(gl_msgs));
        CHECK(jm != NULL, "parse glimmer split-prefix fixture");
        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, tok, "muse-glimmer", "muse-glimmer", "glimmer-test", TRIPI_FAMILY_DENSE, 8192);
        TriPiPromptRequest preq;
        tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
        preq.is_chat = true;
        preq.jmsgs   = jm;
        TriPiPromptPrepared prep;
        char err[256] = {0};
        CHECK(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0, "glimmer split-prefix prep ok");
        CHECK(prep.prefix_len >= 16 && prep.prefix_len < prep.n_prompt, "glimmer prefix valid");
        int32_t *pids = NULL;
        int32_t pn = tripi_tok_encode(tok, prep.rendered_prefix, prep.rendered_prefix_len, 0, true, &pids);
        CHECK(pn >= prep.prefix_len &&
              memcmp(pids, prep.prompt_ids, (size_t)prep.prefix_len * sizeof(int32_t)) == 0,
              "glimmer prefix token equality exact");
        free(pids);
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(jm);
    }

    /* 5D. Late-message-dependent renderer altering header -> reuse DISABLED cleanly */
    {
        const char *msgs_s =
            "[{\"role\":\"system\",\"content\":\"Long system prompt with plenty of characters for tokens.\"},"
            " {\"role\":\"user\",\"content\":\"Turn one\"},"
            " {\"role\":\"assistant\",\"content\":\"Reply one\"},"
            " {\"role\":\"user\",\"content\":\"Turn two\"}]";
        TriPiJson *jm = tripi_json_parse(msgs_s, strlen(msgs_s));
        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, tok, "qwen35", "qwen35", "custom-test", TRIPI_FAMILY_DENSE, 4096);
        TriPiPromptRequest preq;
        tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
        preq.is_chat          = true;
        preq.jmsgs            = jm;
        preq.custom_render_fn = late_msg_dependent_header_render;

        TriPiPromptPrepared prep;
        char err[256] = {0};
        CHECK(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0, "custom late-msg prep ok");
        /* "COUNT=3\n" vs "COUNT=4\n" diverges at byte 6 (< 16 tokens) -> MUST disable reuse! */
        CHECK(prep.prefix_len == 0 && prep.prefix_shortened &&
              prep.prefix_reason == TRIPI_PREFIX_REUSE_DISABLED_DIVERGED,
              "late-message-dependent header disables split-prefix reuse cleanly");
        tripi_prompt_prepared_free(&prep);
        tripi_json_free(jm);
    }

    /* 5E. Partitioned TriPiPromptPrefixCache hits/misses & tenant/namespace isolation */
    {
        TriPiPromptPrefixCache pcache;
        tripi_prompt_prefix_cache_init(&pcache);
        const char *msgs_s =
            "[{\"role\":\"system\",\"content\":\"You are a concise C systems engineer.\"},"
            " {\"role\":\"user\",\"content\":\"First turn.\"},"
            " {\"role\":\"assistant\",\"content\":\"First reply.\"},"
            " {\"role\":\"user\",\"content\":\"Second turn.\"}]";
        TriPiJson *jm = tripi_json_parse(msgs_s, strlen(msgs_s));

        TriPiPromptModelCtx mctx;
        make_model_ctx(&mctx, tok, "qwen4exp", "qwen4", "lease-m1", TRIPI_FAMILY_QWEN4, 4096);
        snprintf(mctx.model_namespace, sizeof(mctx.model_namespace), "ns-1");

        TriPiPromptRequest preq;
        tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
        preq.is_chat      = true;
        preq.jmsgs        = jm;
        preq.tenant_id    = "tenant-a";
        preq.prefix_cache = &pcache;

        TriPiPromptPrepared p1, p2, p3;
        char err[256] = {0};
        uint64_t hits = 0, misses = 0;

        CHECK(tripi_prompt_prepare(&mctx, &preq, &p1, err, sizeof(err)) == 0, "cache miss 1");
        tripi_prompt_prefix_cache_stats(&pcache, &hits, &misses);
        CHECK(hits == 0 && misses == 1 && p1.prefix_len >= 16, "1st call misses");

        CHECK(tripi_prompt_prepare(&mctx, &preq, &p2, err, sizeof(err)) == 0, "cache hit 2");
        tripi_prompt_prefix_cache_stats(&pcache, &hits, &misses);
        CHECK(hits == 1 && misses == 1 && p2.prefix_len == p1.prefix_len, "2nd identical call hits");

        /* Different tenant MUST miss (partitioned cache) */
        preq.tenant_id = "tenant-b";
        CHECK(tripi_prompt_prepare(&mctx, &preq, &p3, err, sizeof(err)) == 0, "different tenant misses");
        tripi_prompt_prefix_cache_stats(&pcache, &hits, &misses);
        CHECK(hits == 1 && misses == 2 && p3.prefix_len == p1.prefix_len, "tenant-b partitioned miss");

        tripi_prompt_prepared_free(&p1);
        tripi_prompt_prepared_free(&p2);
        tripi_prompt_prepared_free(&p3);
        tripi_prompt_prefix_cache_destroy(&pcache);
        tripi_json_free(jm);
    }

    printf("ok (5) split-prefix verification (<16, empty tail, late-msg shortening/disable & cache partitioning)\n");
}

/* ============================================================================
 * Test 6: Media Placeholders, Literal Hints & ReqOptions Lowering
 * ============================================================================ */

static void test_media_hints_and_req_opts(const TriPiTokenizer *tok) {
    /* 6A. Media placeholders in count-only and placeholder-only vs missing mmproj failure */
    const char *mm_msgs_s =
        "[{\"role\":\"user\",\"content\":["
        "  {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,iVBORw0KGgo=\"}},"
        "  {\"type\":\"video_url\",\"video_url\":{\"url\":\"file:///tmp/demo.mp4\"}},"
        "  {\"type\":\"text\",\"text\":\"Describe both items.\"}"
        "]}]";
    TriPiJson *jmm = tripi_json_parse(mm_msgs_s, strlen(mm_msgs_s));
    CHECK(jmm != NULL, "parse mm_msgs");

    TriPiPromptModelCtx mctx;
    make_model_ctx(&mctx, tok, "qwen35", "qwen35", "vl-model", TRIPI_FAMILY_DENSE, 4096);

    TriPiPromptRequest preq;
    tripi_prompt_req_init_default(&preq, TRIPI_PROMPT_CLIENT_OPENAI);
    preq.is_chat = true;
    preq.jmsgs   = jmm;

    char err[256] = {0};
    /* Live prepare without --mmproj MUST fail cleanly */
    TriPiPromptPrepared prep_fail;
    CHECK(tripi_prompt_prepare(&mctx, &preq, &prep_fail, err, sizeof(err)) != 0 &&
          strstr(err, "mmproj") != NULL,
          "live prepare rejects unencoded media when model has no mmproj");

    /* Count-only succeeds without mmproj, reports media_placeholder_count == 2 & has_unencoded_media */
    TriPiPromptCountResult cnt;
    CHECK(tripi_prompt_count_only(&mctx, &preq, TRIPI_COUNT_DYNAMIC_STATIC_ONLY, &cnt, err, sizeof(err)) == 0,
          "count_only media placeholders ok");
    CHECK(cnt.has_media && cnt.has_unencoded_media && cnt.media_placeholder_count == 2 &&
          cnt.prompt_tokens > 0 && cnt.generation_tokens == 0 && !cnt.generated,
          "count_only reports 2 media placeholders cleanly");

    /* Placeholder-only prepare matches count-only token count exactly! */
    preq.media_placeholder_only = true;
    TriPiPromptPrepared prep_ph;
    CHECK(tripi_prompt_prepare(&mctx, &preq, &prep_ph, err, sizeof(err)) == 0, "placeholder prepare ok");
    CHECK(prep_ph.n_prompt == cnt.prompt_tokens && prep_ph.media_placeholder_count == 2 &&
          strstr(prep_ph.rendered_prompt, "<|image_pad|>") != NULL &&
          strstr(prep_ph.rendered_prompt, "<|video_pad|>") != NULL &&
          prep_ph.prefix_len == 0 && prep_ph.prefix_reason == TRIPI_PREFIX_REUSE_DISABLED_MEDIA,
          "placeholder prepare matches count-only and disables split-prefix reuse");
    tripi_prompt_prepared_free(&prep_ph);

    /* Precomputed TriPiMmPrepared count-only exact spliced token accounting (BOI + vis + EOI) */
    {
        TriPiMmPrepared fake_mm;
        memset(&fake_mm, 0, sizeof(fake_mm));
        TriPiChatMessage tm[1] = { { "user", "Look: __TRIPI_MM_0__ done." } };
        fake_mm.has_media            = true;
        fake_mm.n_messages           = 1;
        fake_mm.text_msgs            = tm;
        fake_mm.n_items              = 1;
        snprintf(fake_mm.markers[0], sizeof(fake_mm.markers[0]), "__TRIPI_MM_0__");
        fake_mm.item_n_frames[0]     = 1;
        fake_mm.item_tok_counts[0][0] = 16;
        fake_mm.n_vis_tokens         = 16;
        snprintf(fake_mm.media_digest, sizeof(fake_mm.media_digest), "aabbccddeeff001122334455");

        preq.media_placeholder_only = false;
        preq.precomputed_mm         = &fake_mm;
        preq.skip_media_splice      = true;

        TriPiPromptCountResult cnt_mm;
        TriPiPromptPrepared prep_mm;
        CHECK(tripi_prompt_count_only(&mctx, &preq, TRIPI_COUNT_DYNAMIC_STATIC_ONLY, &cnt_mm, err, sizeof(err)) == 0,
              "count_only precomputed_mm ok");
        CHECK(tripi_prompt_prepare(&mctx, &preq, &prep_mm, err, sizeof(err)) == 0,
              "prepare precomputed_mm ok");
        CHECK(cnt_mm.has_media && !cnt_mm.has_unencoded_media &&
              cnt_mm.prompt_tokens == prep_mm.n_prompt && cnt_mm.prompt_tokens > 18,
              "precomputed_mm exact spliced count equality");
        tripi_prompt_prepared_free(&prep_mm);
    }
    tripi_json_free(jmm);

    /* 6B. Literal hints encoding & validation + TriPiReqOptions wiring */
    {
        const char *hints[] = { "tripi_prompt_prepare", " leading_space" };
        TriPiPromptRequest hreq;
        tripi_prompt_req_init_default(&hreq, TRIPI_PROMPT_CLIENT_OPENAI);
        hreq.is_chat         = true;
        hreq.raw_prompt      = "Write code.";
        hreq.raw_prompt_len  = 11u;
        hreq.literal_hints   = hints;
        hreq.n_literal_hints = 2u;
        hreq.tenant_id       = "t1";
        hreq.conversation_id = "c1";
        snprintf(mctx.model_namespace, sizeof(mctx.model_namespace), "s5-lease-ns");

        TriPiPromptPrepared hprep;
        CHECK(tripi_prompt_prepare(&mctx, &hreq, &hprep, err, sizeof(err)) == 0, "literal hints prep ok");
        CHECK(hprep.literal_hint_ids != NULL && hprep.literal_hint_len >= 6, "literal hints encoded");
        /* Verify -1 sentinel delimiters */
        int sentinels = 0;
        for (int32_t i = 0; i < hprep.literal_hint_len; i++) {
            if (hprep.literal_hint_ids[i] == -1) sentinels++;
        }
        /* First hint produces 2 variants (no-space + leading-space), second produces 1 -> 3 sentinels */
        CHECK(sentinels == 3, "literal hints emitted 3 -1-delimited blocks");

        TriPiReqOptions ro;
        tripi_req_opts_init_default(&ro);
        CHECK(tripi_prompt_apply_to_req_opts(&hprep, &ro) == 0, "apply_to_req_opts ok");
        CHECK(strcmp(ro.renderer_digest, "qwen35") == 0 &&
              strcmp(ro.model_namespace, "s5-lease-ns") == 0 &&
              strcmp(ro.tenant_id, "t1") == 0 &&
              strcmp(ro.conversation_id, "c1") == 0,
              "TriPiReqOptions populated from prepared prompt");
        tripi_req_opts_destroy(&ro);
        tripi_prompt_prepared_free(&hprep);

        /* Reject >64 literal hints */
        const char *too_many[65];
        for (int i = 0; i < 65; i++) too_many[i] = "ab";
        hreq.literal_hints   = too_many;
        hreq.n_literal_hints = 65u;
        CHECK(tripi_prompt_prepare(&mctx, &hreq, &hprep, err, sizeof(err)) != 0,
              "reject >64 literal hints");
    }

    printf("ok (6) media placeholders, precomputed_mm counting, literal_hints & TriPiReqOptions wiring\n");
}

/* ============================================================================
 * Test 7: Protocol-Neutral Execution Lifecycle (Submit/Drain/Cancel/Complete/Release)
 * ============================================================================ */

typedef struct {
    const char *pieces[16];
    int         n_pieces;
    int         cursor;
    bool        done;
    bool        cancelled;
    char       *raw_text;
    int32_t     prompt_tokens;
    int32_t     cached_tokens;
    int32_t     completion_tokens;
    bool        prefix_hit;
    char        finish_reason[32];
} MockExecState;

typedef struct {
    const char *next_pieces[16];
    int         n_next_pieces;
    const char *next_raw_text;
    int32_t     next_cached_tokens;
    bool        next_prefix_hit;
    const char *next_finish_reason;
    int         submits;
    int         releases;
    int         cancels;
    char        last_model_id[128];
} MockExecBackend;

static int me_submit(void *user, const TriPiPromptExecSubmitParams *params,
                     void **out_handle, char *err, size_t err_cap) {
    (void)err; (void)err_cap;
    MockExecBackend *be = (MockExecBackend *)user;
    be->submits++;
    snprintf(be->last_model_id, sizeof(be->last_model_id), "%s", params->model->model_id);
    MockExecState *st = (MockExecState *)calloc(1, sizeof(MockExecState));
    CHECK(st != NULL, "oom MockExecState");
    st->n_pieces = be->n_next_pieces;
    for (int i = 0; i < st->n_pieces; i++) st->pieces[i] = be->next_pieces[i];
    if (be->next_raw_text) st->raw_text = strdup(be->next_raw_text);
    st->prompt_tokens     = params->prep->n_prompt;
    st->cached_tokens     = be->next_cached_tokens;
    st->completion_tokens = 19;
    st->prefix_hit        = be->next_prefix_hit;
    snprintf(st->finish_reason, sizeof(st->finish_reason), "%s",
             be->next_finish_reason ? be->next_finish_reason : "stop");
    *out_handle = st;
    return 0;
}

static int me_wake_fd(void *u, void *h) { (void)u; (void)h; return 42; }
static bool me_is_done(void *u, void *h) { (void)u; return ((MockExecState *)h)->done; }
static bool me_was_cancelled(void *u, void *h) { (void)u; return ((MockExecState *)h)->cancelled; }
static void me_cancel(void *u, void *h, const char *r) {
    (void)r;
    MockExecBackend *be = (MockExecBackend *)u;
    MockExecState *st = (MockExecState *)h;
    be->cancels++;
    st->cancelled = true;
    st->done = true;
}
static int me_drain_raw(void *u, void *h, TriPiSseChunkCb cb, void *cb_user) {
    (void)u;
    MockExecState *st = (MockExecState *)h;
    if (st->cancelled) { st->done = true; return -1; }
    if (st->cursor < st->n_pieces) {
        const char *p = st->pieces[st->cursor++];
        cb(st->cursor, p, strlen(p), cb_user);
        return 1;
    }
    st->done = true;
    return -1;
}
static int me_wait_done(void *u, void *h, TriPiPromptExecWaitOut *out) {
    (void)u;
    MockExecState *st = (MockExecState *)h;
    memset(out, 0, sizeof(*out));
    out->raw_text          = st->raw_text ? strdup(st->raw_text) : NULL;
    out->raw_text_len      = out->raw_text ? strlen(out->raw_text) : 0u;
    out->prompt_tokens     = st->prompt_tokens;
    out->cached_tokens     = st->cached_tokens;
    out->completion_tokens = st->completion_tokens;
    out->prefix_hit        = st->prefix_hit;
    out->cancelled         = st->cancelled;
    snprintf(out->finish_reason, sizeof(out->finish_reason), "%s", st->finish_reason);
    out->queue_wait_ms     = 1.25;
    out->gen_stats.prompt_tokens    = st->prompt_tokens;
    out->gen_stats.generated_tokens = st->completion_tokens;
    out->gen_stats.prefill_s        = 0.020;
    out->gen_stats.decode_s         = 0.080;
    out->gen_stats.ttft_ms          = 22.0;
    out->gen_stats.pp_tps           = 500.0;
    out->gen_stats.decode_tps       = 45.0;
    return 0;
}
static void me_release(void *u, void *h) {
    MockExecBackend *be = (MockExecBackend *)u;
    MockExecState *st = (MockExecState *)h;
    be->releases++;
    if (!st) return;
    free(st->raw_text);
    free(st);
}

static void test_protocol_neutral_execution(const TriPiTokenizer *tok) {
    const TriPiPromptExecOps ops = {
        .submit        = me_submit,
        .wake_fd       = me_wake_fd,
        .drain_raw     = me_drain_raw,
        .is_done       = me_is_done,
        .was_cancelled = me_was_cancelled,
        .cancel        = me_cancel,
        .wait_done     = me_wait_done,
        .release       = me_release,
    };

    TriPiPromptModelCtx mctx;
    make_model_ctx(&mctx, tok, "qwen35", "qwen35", "smolswarm-9b-lease", TRIPI_FAMILY_DENSE, 4096);
    int dummy_lease = 12345;
    mctx.lease_ctx = &dummy_lease;

    const char *req_json =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"Be concise.\"},"
        "{\"role\":\"user\",\"content\":\"Turn 1.\"},"
        "{\"role\":\"assistant\",\"content\":\"Done 1.\"},"
        "{\"role\":\"user\",\"content\":\"Read VERSION and stop.\"}"
        "],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}],"
        "\"stop\":[\"STOP_HERE\"]}";
    TriPiJson *jreq = tripi_json_parse(req_json, strlen(req_json));

    TriPiPromptRequest preq;
    char err[256] = {0};
    CHECK(tripi_prompt_from_openai_json(jreq, true, &preq, err, sizeof(err)) == 0, "exec openai parse");
    TriPiPromptPrepared prep;
    CHECK(tripi_prompt_prepare(&mctx, &preq, &prep, err, sizeof(err)) == 0, "exec prepare ok");

    /* 7A. Streaming drain + completion with matched_stop + thinking + text + tool_calls blocks */
    MockExecBackend be;
    memset(&be, 0, sizeof(be));
    be.next_pieces[0]      = "<think>Checking";
    be.next_pieces[1]      = " file.</think>\nReading.\n<tool_";
    be.next_pieces[2]      = "call>\n<function=read_file>\n<parameter=path>\nVERSION\n</parameter>\n</function>\n</tool_call>";
    be.next_pieces[3]      = "STOP_HERE trailing";
    be.n_next_pieces       = 4;
    be.next_raw_text       = NULL; /* test reconstruction from streamed chunks */
    be.next_cached_tokens  = prep.prefix_len;
    be.next_prefix_hit     = true;
    be.next_finish_reason  = "stop";

    TriPiPromptExecHandle *h = NULL;
    CHECK(tripi_prompt_exec_submit(&ops, &be, &mctx, &prep, NULL, NULL, true, 99u, &h, err, sizeof(err)) == 0,
          "exec submit ok");
    CHECK(tripi_prompt_exec_wake_fd(h) == 42, "wake_fd forwarded");
    CHECK(strcmp(be.last_model_id, "smolswarm-9b-lease") == 0, "model_id forwarded to backend");

    PromptStreamCap cap;
    memset(&cap, 0, sizeof(cap));
    tripi_jb_init(&cap.thinking, 64u);
    tripi_jb_init(&cap.text, 64u);
    for (;;) {
        int drc = tripi_prompt_exec_drain(h, cap_delta_cb, &cap);
        if (drc < 0) break;
    }
    CHECK(tripi_prompt_exec_is_done(h), "exec done after drain");
    CHECK(cap.n_heads == 1 && cap.n_args == 1 && strcmp(cap.names[0], "read_file") == 0 &&
          strcmp(cap.args[0], "{\"path\":\"VERSION\"}") == 0, "streamed tool call exact");
    CHECK(strstr(cap.thinking.buf, "Checking file.") != NULL, "streamed thinking exact");

    TriPiPromptCompletionResult cres;
    CHECK(tripi_prompt_exec_wait_completion(h, &cres, err, sizeof(err)) == 0, "wait_completion ok");
    CHECK(strcmp(cres.model_id, "smolswarm-9b-lease") == 0, "completion model_id");
    CHECK(cres.prompt_tokens == prep.n_prompt && cres.cached_tokens == prep.prefix_len &&
          cres.completion_tokens == 19 && cres.total_tokens == prep.n_prompt + 19 &&
          cres.prefix_hit && !cres.cancelled, "completion token counts & prefix_hit");
    CHECK(cres.has_matched_stop && strcmp(cres.matched_stop, "STOP_HERE") == 0,
          "completion detected matched_stop");
    CHECK(strcmp(cres.finish_reason, "tool_calls") == 0, "completion finish_reason=tool_calls");
    CHECK(cres.timing.prefill_ms == 20.0 && cres.timing.decode_ms == 80.0 &&
          cres.timing.queue_wait_ms == 1.25 && cres.timing.ttft_ms == 22.0,
          "completion timing populated");
    CHECK(cres.parsed.n_blocks == 3 &&
          cres.parsed.blocks[0].kind == TRIPI_BLOCK_THINKING &&
          cres.parsed.blocks[1].kind == TRIPI_BLOCK_TEXT &&
          cres.parsed.blocks[2].kind == TRIPI_BLOCK_TOOL_CALL &&
          strcmp(cres.parsed.blocks[0].text, "Checking file.") == 0 &&
          strcmp(cres.parsed.blocks[1].text, "Reading.") == 0 &&
          strcmp(cres.parsed.blocks[2].tool_name, "read_file") == 0 &&
          strcmp(cres.parsed.blocks[2].tool_args, "{\"path\":\"VERSION\"}") == 0,
          "completion ordered parsed blocks (THINKING, TEXT, TOOL_CALL)");

    tripi_prompt_completion_free(&cres);
    cap_free(&cap);
    tripi_prompt_exec_release(h);
    CHECK(be.releases == 1, "exec backend released once");

    /* 7B. Cancellation path + clean release */
    CHECK(tripi_prompt_exec_submit(&ops, &be, &mctx, &prep, NULL, NULL, true, 100u, &h, err, sizeof(err)) == 0,
          "exec submit for cancel");
    tripi_prompt_exec_cancel(h, "client_disconnect");
    CHECK(tripi_prompt_exec_was_cancelled(h) && be.cancels == 1, "exec cancelled");
    CHECK(tripi_prompt_exec_wait_completion(h, &cres, err, sizeof(err)) == 0 &&
          cres.cancelled && strcmp(cres.finish_reason, "cancelled") == 0,
          "cancelled completion reports finish_reason=cancelled");
    tripi_prompt_completion_free(&cres);
    tripi_prompt_exec_release(h);
    CHECK(be.releases == 2, "cancelled handle released cleanly");

    /* 7C. response_format schema failure sets content_filter */
    const char *rf_req_s =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Return json.\"}],"
        "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"s\",\"schema\":"
        "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}}}}";
    TriPiJson *jrf_req = tripi_json_parse(rf_req_s, strlen(rf_req_s));
    TriPiPromptRequest rpreq;
    TriPiPromptPrepared rprep;
    CHECK(tripi_prompt_from_openai_json(jrf_req, true, &rpreq, err, sizeof(err)) == 0, "rf parse");
    CHECK(tripi_prompt_prepare(&mctx, &rpreq, &rprep, err, sizeof(err)) == 0, "rf prep");

    be.n_next_pieces = 0;
    be.next_raw_text = "{\"wrong\":123}";
    CHECK(tripi_prompt_exec_submit(&ops, &be, &mctx, &rprep, NULL, NULL, false, 101u, &h, err, sizeof(err)) == 0,
          "rf submit");
    CHECK(tripi_prompt_exec_wait_completion(h, &cres, err, sizeof(err)) == 0 &&
          !cres.response_format_valid && strcmp(cres.finish_reason, "content_filter") == 0,
          "invalid response_format sets content_filter");
    tripi_prompt_completion_free(&cres);
    tripi_prompt_exec_release(h);

    tripi_prompt_prepared_free(&rprep);
    tripi_prompt_req_free_owned(&rpreq);
    tripi_json_free(jrf_req);

    tripi_prompt_prepared_free(&prep);
    tripi_prompt_req_free_owned(&preq);
    tripi_json_free(jreq);

    printf("ok (7) protocol-neutral submit/drain/cancel/completion/release, matched_stop & parsed blocks\n");
}

int main(void) {
    TriPiTokenizer *bpe_tok   = build_synthetic_bpe_tok("qwen35", "qwen2");
    TriPiTokenizer *pixel_tok = tripi_tok_create_byte_identity("pixellm", 256);
    CHECK(bpe_tok != NULL && pixel_tok != NULL, "synthetic tokenizers ready");

    test_a4_cli_replay(bpe_tok, pixel_tok);
    test_a4_openai_and_ollama_replay(bpe_tok);
    test_tool_parser_modes_and_streaming(bpe_tok);
    test_immutability_and_recall_separation(bpe_tok);
    test_split_prefix_verification(bpe_tok);
    test_media_hints_and_req_opts(bpe_tok);
    test_protocol_neutral_execution(bpe_tok);

    tripi_tok_free(bpe_tok);
    tripi_tok_free(pixel_tok);
    printf("test_prompt_unit: ALL PASS\n");
    return 0;
}
