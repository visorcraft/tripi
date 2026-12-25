/*
 * test_cascade_server_renderer.c - Host-native ASan+UBSan+LSan suite (milestone T2C).
 *
 * Part 1 - live Cascade server renderer contract through tripi_prompt_prepare():
 *   - qwen35 tool renderer selected with no Jinja template and no tools array
 *   - enable_thinking == false (explicit) and omitted (default) both stay off
 *   - a no-tools request preserves <mem_query> evidence verbatim in content
 *   - assistant_prefill is appended after the recorded assistant generation prefix
 *   - has_hybrid_state suppresses prefix reuse + turn checkpoints and populates
 *     prompt_sha256 (64 lowercase hex) plus a non-empty renderer_digest
 *
 * Part 2 - pure hybrid-cache capture helpers in csrc/tripi_hybrid_cache.c:
 *   tripi_hybrid_locate_unique, tripi_hybrid_split_prefix,
 *   tripi_hybrid_prefix_token_sha256, tripi_hybrid_fp_from_hex, tripi_hybrid_cache_copy.
 */
#define _GNU_SOURCE

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_hybrid_cache.h"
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
        fprintf(stderr, "FAIL [%s:%d]: %s" NL, __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

#define CHECKF(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt NL, __FILE__, __LINE__, __VA_ARGS__); \
        exit(1); \
    } \
} while (0)

/* Quote / newline helpers keep the request fixtures free of escape noise. */
#define Q  "\""
#define NL "\n"
#define BLANK NL NL

/* Recorded qwen35 assistant generation prefix (thinking disabled). */
#define GEN_PREFIX "<|im_start|>assistant" NL "<think>" BLANK "</think>" BLANK

static const char *REQ_JSON =
    "{" Q "messages" Q ":["
    "{" Q "role" Q ":" Q "system" Q "," Q "content" Q ":"
        Q "You are a concise C systems engineer." Q "},"
    "{" Q "role" Q ":" Q "user" Q "," Q "content" Q ":"
        Q "Summarize the note: <mem_query>alpha beta</mem_query> and reply." Q "}"
    "]}";

static const char *MULTI_JSON =
    "{" Q "messages" Q ":["
    "{" Q "role" Q ":" Q "system" Q "," Q "content" Q ":"
        Q "You are a concise C systems engineer." Q "},"
    "{" Q "role" Q ":" Q "user" Q "," Q "content" Q ":"
        Q "What is L1 cache and why does it matter for tight read loops?" Q "},"
    "{" Q "role" Q ":" Q "assistant" Q "," Q "content" Q ":"
        Q "It is fast on-core SRAM sitting next to the load and store unit." Q "},"
    "{" Q "role" Q ":" Q "user" Q "," Q "content" Q ":"
        Q "How does it help read loops? Keep <mem_query>beta gamma</mem_query> intact." Q "}"
    "]}";

static bool ends_with(const char *s, size_t slen, const char *suffix) {
    size_t n = strlen(suffix);
    return slen >= n && memcmp(s + (slen - n), suffix, n) == 0;
}

static bool is_lower_hex64(const char *s) {
    if (!s) return false;
    size_t n = 0u;
    while (s[n] != 0) {
        char c = s[n];
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
        n++;
    }
    return n == 64u;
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
    mctx->default_add_bos = 0;
}

static const TriPiJson *parse_messages(const char *json_text, TriPiJson **out_root) {
    TriPiJson *root = tripi_json_parse(json_text, strlen(json_text));
    CHECK(root != NULL, "parse request json");
    const TriPiJson *msgs = tripi_json_get(root, "messages");
    CHECK(msgs != NULL && msgs->type == TRIPI_JSON_ARRAY, "messages array present");
    *out_root = root;
    return msgs;
}

/* ============================================================================
 * Part 1: live Cascade server renderer contract
 * ============================================================================ */

static void test_server_renderer_contract(const TriPiTokenizer *tok) {
    TriPiPromptModelCtx mctx;
    make_model_ctx(&mctx, tok, "qwen35", "qwen35", "cascade-renderer-unit", TRIPI_FAMILY_DENSE, 4096);

    TriPiJson *root = NULL;
    const TriPiJson *msgs = parse_messages(REQ_JSON, &root);

    char err[256];
    TriPiPromptRequest req;
    TriPiPromptPrepared prep;

    /* 1A. qwen35 tool renderer, no Jinja, no tools array, thinking explicitly off. */
    memset(err, 0, sizeof(err));
    tripi_prompt_req_init_default(&req, TRIPI_PROMPT_CLIENT_OPENAI);
    req.is_chat                  = true;
    req.jmsgs                    = msgs;
    req.enable_thinking          = false;
    req.enable_thinking_explicit = true;
    CHECKF(tripi_prompt_prepare(&mctx, &req, &prep, err, sizeof(err)) == 0,
           "prepare (thinking explicitly off) failed: %s", err);
    CHECK(!prep.used_jinja_template, "no Jinja template in use");
    CHECK(prep.use_tool_prompt, "qwen35 tool renderer selected without a tools array");
    CHECK(prep.tool_route.shell == TRIPI_TOOL_SHELL_QWEN35, "route shell is qwen35");
    CHECK(!prep.use_qwen4_prompt && !prep.glimmer_mode, "not the qwen4 or glimmer renderer");
    CHECK(prep.renderer_digest[0] != 0 && strcmp(prep.renderer_digest, "qwen35") == 0,
          "renderer_digest is the qwen35 renderer");
    CHECK(!prep.enable_thinking && !prep.starts_in_think, "enable_thinking == false stays off");
    CHECK(prep.jtools_copy == NULL && !prep.parse_tools, "no tools array means no tool schema and no tool parsing");
    CHECK(strstr(prep.rendered_prompt, "<tools>") == NULL, "no tools section rendered");
    CHECK(strstr(prep.rendered_prompt, "<mem_query>alpha beta</mem_query>") != NULL,
          "<mem_query> evidence preserved verbatim");
    CHECK(strstr(prep.rendered_prompt,
                 "Summarize the note: <mem_query>alpha beta</mem_query> and reply.") != NULL,
          "no-tools user content rendered verbatim");
    CHECK(prep.rendered_len == strlen(prep.rendered_prompt), "rendered_len matches the NUL-terminated render");
    CHECK(ends_with(prep.rendered_prompt, prep.rendered_len, GEN_PREFIX),
          "render ends with the recorded assistant generation prefix");

    char *base_render = strdup(prep.rendered_prompt);
    size_t  base_len  = prep.rendered_len;
    int32_t base_n    = prep.n_prompt;
    CHECK(base_render != NULL, "dup baseline render");
    tripi_prompt_prepared_free(&prep);

    /* 1B. enable_thinking omitted entirely defaults to false. */
    memset(err, 0, sizeof(err));
    tripi_prompt_req_init_default(&req, TRIPI_PROMPT_CLIENT_OPENAI);
    req.is_chat = true;
    req.jmsgs   = msgs;
    CHECKF(tripi_prompt_prepare(&mctx, &req, &prep, err, sizeof(err)) == 0,
           "prepare (thinking omitted) failed: %s", err);
    CHECK(!prep.enable_thinking && !prep.starts_in_think, "omitted enable_thinking defaults to false");
    CHECK(prep.use_tool_prompt, "omitted thinking keeps the qwen35 tool renderer");
    CHECK(strcmp(prep.rendered_prompt, base_render) == 0,
          "omitted thinking renders identically to explicit false");
    CHECK(prep.n_prompt == base_n, "omitted thinking tokenizes identically");
    tripi_prompt_prepared_free(&prep);

    /* 1C. assistant_prefill is appended after the recorded assistant generation prefix. */
    const char *prefill     = "PREFILL_AFTER_GEN_PREFIX";
    size_t      prefill_len = strlen(prefill);
    memset(err, 0, sizeof(err));
    tripi_prompt_req_init_default(&req, TRIPI_PROMPT_CLIENT_OPENAI);
    req.is_chat                  = true;
    req.jmsgs                    = msgs;
    req.enable_thinking          = false;
    req.enable_thinking_explicit = true;
    req.assistant_prefill        = prefill;
    req.assistant_prefill_len    = prefill_len;
    CHECKF(tripi_prompt_prepare(&mctx, &req, &prep, err, sizeof(err)) == 0,
           "prepare (assistant_prefill) failed: %s", err);
    CHECK(ends_with(base_render, base_len, GEN_PREFIX),
          "baseline render records the assistant generation prefix");
    CHECK(prep.rendered_len == base_len + prefill_len, "prefill appended exactly once");
    CHECK(memcmp(prep.rendered_prompt, base_render, base_len) == 0,
          "rendered bytes before the prefill are unchanged");
    CHECK(memcmp(prep.rendered_prompt + base_len, prefill, prefill_len) == 0,
          "prefill lands at the very end of the render");
    {
        size_t gp = strlen(GEN_PREFIX);
        CHECK(prep.rendered_len >= gp + prefill_len, "generation prefix plus prefill present");
        CHECK(memcmp(prep.rendered_prompt + (prep.rendered_len - prefill_len - gp), GEN_PREFIX, gp) == 0,
              "prefill follows the recorded assistant generation prefix");
    }
    tripi_prompt_prepared_free(&prep);

    /* 1D. has_hybrid_state suppresses prefix reuse and turn checkpoints. */
    TriPiJson *mroot = NULL;
    const TriPiJson *mmsgs = parse_messages(MULTI_JSON, &mroot);

    memset(err, 0, sizeof(err));
    tripi_prompt_req_init_default(&req, TRIPI_PROMPT_CLIENT_OPENAI);
    req.is_chat                  = true;
    req.jmsgs                    = mmsgs;
    req.enable_thinking          = false;
    req.enable_thinking_explicit = true;
    CHECKF(tripi_prompt_prepare(&mctx, &req, &prep, err, sizeof(err)) == 0,
           "prepare (multi-turn baseline) failed: %s", err);
    CHECK(prep.prefix_reason != TRIPI_PREFIX_REUSE_DISABLED_MKKV,
          "baseline turn does not take the state-bearing disable path");
    CHECK(prep.prefix_reason == TRIPI_PREFIX_REUSE_ENABLED &&
          prep.prefix_len >= TRIPI_PROMPT_MIN_PREFIX_TOKENS &&
          prep.prefix_len < prep.n_prompt,
          "baseline turn verifies a reusable split prefix");
    CHECK(prep.save_turn_checkpoint, "baseline turn saves a turn checkpoint");
    CHECK(prep.stable_prefix_msgs > 0 && prep.rendered_prefix != NULL,
          "baseline turn renders a private stable prefix");
    printf("     baseline: prefix_len=%d n_prompt=%d reason=%d checkpoint=%d" NL,
           prep.prefix_len, prep.n_prompt, (int)prep.prefix_reason, (int)prep.save_turn_checkpoint);

    char  *multi_render = strdup(prep.rendered_prompt);
    size_t multi_len    = prep.rendered_len;
    char   multi_digest[96];
    snprintf(multi_digest, sizeof(multi_digest), "%s", prep.renderer_digest);
    CHECK(multi_render != NULL, "dup multi-turn render");
    tripi_prompt_prepared_free(&prep);

    memset(err, 0, sizeof(err));
    tripi_prompt_req_init_default(&req, TRIPI_PROMPT_CLIENT_OPENAI);
    req.is_chat                  = true;
    req.jmsgs                    = mmsgs;
    req.enable_thinking          = false;
    req.enable_thinking_explicit = true;
    req.has_hybrid_state         = true;
    CHECKF(tripi_prompt_prepare(&mctx, &req, &prep, err, sizeof(err)) == 0,
           "prepare (hybrid-state turn) failed: %s", err);
    CHECK(prep.prefix_len == 0 && prep.tail_len == prep.n_prompt, "hybrid state disables prefix reuse");
    CHECK(prep.prefix_reason == TRIPI_PREFIX_REUSE_DISABLED_MKKV,
          "hybrid state reports the state-bearing disable reason");
    CHECK(!prep.save_turn_checkpoint, "hybrid state suppresses turn checkpoints");
    CHECK(prep.stable_prefix_msgs == 0 && prep.rendered_prefix == NULL &&
          prep.rendered_prefix_len == 0u,
          "hybrid state renders no private stable prefix");
    CHECK(prep.rendered_len == multi_len && memcmp(prep.rendered_prompt, multi_render, multi_len) == 0,
          "hybrid state does not change the rendered prompt");
    CHECK(prep.renderer_digest[0] != 0 && strcmp(prep.renderer_digest, multi_digest) == 0,
          "hybrid state keeps a non-empty renderer_digest");
    CHECK(is_lower_hex64(prep.prompt_sha256), "prompt_sha256 is 64 lowercase hex chars");
    {
        char expect[TRIPI_SHA256_HEX];
        tripi_sha256_bytes_hex(prep.rendered_prompt, prep.rendered_len, expect);
        CHECK(strcmp(prep.prompt_sha256, expect) == 0,
              "prompt_sha256 matches SHA-256 over the rendered prompt bytes");
    }
    CHECK(strstr(prep.rendered_prompt, "<mem_query>beta gamma</mem_query>") != NULL,
          "hybrid turn keeps <mem_query> evidence verbatim");
    tripi_prompt_prepared_free(&prep);

    free(multi_render);
    tripi_json_free(mroot);
    free(base_render);
    tripi_json_free(root);

    printf("ok (1) live Cascade server renderer contract via tripi_prompt_prepare" NL);
}

/* ============================================================================
 * Part 2: pure hybrid-cache capture helpers
 * ============================================================================ */

static void test_locate_unique(void) {
    const char *hay    = "alpha <|im_start|>assistant" NL " beta";
    const char *needle = "<|im_start|>assistant" NL;
    const char *hit    = strstr(hay, needle);
    size_t      end    = 999u;

    CHECK(hit != NULL, "locate fixture sanity");
    CHECK(tripi_hybrid_locate_unique(hay, strlen(hay), needle, strlen(needle), &end) == 0,
          "unique occurrence located");
    CHECK(end == (size_t)(hit - hay) + strlen(needle), "out_end is one past the unique occurrence");

    /* 0 occurrences fails closed. */
    end = 777u;
    CHECK(tripi_hybrid_locate_unique(hay, strlen(hay), "no-such-sentinel", strlen("no-such-sentinel"), &end) < 0,
          "absent needle fails closed");
    CHECK(end == 0u, "out_end reset when absent");

    /* 2 occurrences fails closed. */
    const char *dup = "x" BLANK "y" BLANK "z";
    end = 555u;
    CHECK(tripi_hybrid_locate_unique(dup, strlen(dup), BLANK, 2u, &end) < 0, "ambiguous needle fails closed");
    CHECK(end == 0u, "out_end reset when ambiguous");

    /* Blank-line evidence: a non-blank-line sentinel succeeds, a bare blank-line sentinel
     * fails closed as soon as the evidence repeats a blank line. */
    const char *evidence = "a" BLANK "b";
    end = 0u;
    CHECK(tripi_hybrid_locate_unique(evidence, strlen(evidence), evidence, strlen(evidence), &end) == 0,
          "blank-line evidence located with a non-blank-line sentinel");
    CHECK(end == strlen(evidence), "blank-line evidence out_end exact");

    const char *repeated = "a" BLANK "b" BLANK "c";
    end = 0u;
    CHECK(tripi_hybrid_locate_unique(repeated, strlen(repeated), BLANK, 2u, &end) < 0,
          "bare blank-line sentinel fails closed on repeated blank lines");
    CHECK(end == 0u, "out_end reset for the ambiguous blank-line sentinel");
    CHECK(tripi_hybrid_locate_unique(repeated, strlen(repeated), "b" BLANK "c", 4u, &end) == 0,
          "non-blank-line sentinel still succeeds on the same evidence");
    CHECK(end == strlen(repeated), "non-blank-line sentinel out_end exact");

    /* Uniqueness contract on minimal single-blank-line evidence. */
    end = 0u;
    CHECK(tripi_hybrid_locate_unique(evidence, strlen(evidence), BLANK, 2u, &end) == 0,
          "a single blank line is unique and is therefore located");
    CHECK(end == 3u, "single blank line out_end exact");

    /* Degenerate inputs fail closed; out_end is optional. */
    CHECK(tripi_hybrid_locate_unique(hay, strlen(hay), needle, 0u, &end) < 0, "empty needle fails closed");
    CHECK(tripi_hybrid_locate_unique(hay, 4u, needle, strlen(needle), &end) < 0,
          "needle longer than hay fails closed");
    CHECK(tripi_hybrid_locate_unique(NULL, 0u, needle, strlen(needle), &end) < 0, "NULL hay fails closed");
    CHECK(tripi_hybrid_locate_unique(hay, strlen(hay), NULL, 4u, &end) < 0, "NULL needle fails closed");
    CHECK(tripi_hybrid_locate_unique(hay, strlen(hay), needle, strlen(needle), NULL) == 0,
          "out_end is optional");

    printf("ok (2) tripi_hybrid_locate_unique unique / absent / ambiguous / blank-line evidence" NL);
}

typedef struct {
    int32_t     ids[8];
    const char *pieces[8];
    size_t      lens[8];
    int         n;
} FakeVocab;

static int fake_decode_one(void *user, int32_t tok_id, const char **out_ptr, size_t *out_len) {
    const FakeVocab *v = (const FakeVocab *)user;
    if (!v || !out_ptr || !out_len) return -1;
    for (int i = 0; i < v->n; i++) {
        if (v->ids[i] == tok_id) {
            *out_ptr = v->pieces[i];
            *out_len = v->lens[i];
            return 0;
        }
    }
    return -1;
}

static void manual_token_sha256(const int32_t *ids, uint32_t n, bool little_endian,
                                uint8_t out[TRIPI_SHA256_BYTES]) {
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t v = (uint32_t)ids[i];
        uint8_t  b[4];
        if (little_endian) {
            b[0] = (uint8_t)(v & 0xFFu);
            b[1] = (uint8_t)((v >> 8) & 0xFFu);
            b[2] = (uint8_t)((v >> 16) & 0xFFu);
            b[3] = (uint8_t)((v >> 24) & 0xFFu);
        } else {
            b[0] = (uint8_t)((v >> 24) & 0xFFu);
            b[1] = (uint8_t)((v >> 16) & 0xFFu);
            b[2] = (uint8_t)((v >> 8) & 0xFFu);
            b[3] = (uint8_t)(v & 0xFFu);
        }
        tripi_sha256_update(&ctx, b, sizeof(b));
    }
    tripi_sha256_final(&ctx, out);
}

static void test_split_prefix(void) {
    FakeVocab vocab;
    memset(&vocab, 0, sizeof(vocab));
    vocab.n = 4;
    vocab.ids[0] = 1; vocab.pieces[0] = "ab"; vocab.lens[0] = 2u;
    vocab.ids[1] = 2; vocab.pieces[1] = "cd"; vocab.lens[1] = 2u;
    vocab.ids[2] = 3; vocab.pieces[2] = "ef"; vocab.lens[2] = 2u;
    vocab.ids[3] = 4; vocab.pieces[3] = "gh"; vocab.lens[3] = 2u;

    TriPiHybridTokenDecoder dec;
    dec.decode_one = fake_decode_one;
    dec.user       = &vocab;

    const int32_t ids[3] = { 1, 2, 3 };
    uint32_t n_pos = 99u;
    uint8_t  sha[TRIPI_SHA256_BYTES];
    uint8_t  sentinel[TRIPI_SHA256_BYTES];
    memset(sentinel, 0xAA, sizeof(sentinel));
    memset(sha, 0xAA, sizeof(sha));

    /* Exact token boundary: ids[0..2) decode to "abcd" and end exactly at target_end. */
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, "cd", 2u, 4u, &n_pos, sha) == 0,
          "exact token-boundary split accepted");
    CHECK(n_pos == 2u, "n_pos counts whole tokens up to the boundary");
    {
        uint8_t expect[TRIPI_SHA256_BYTES];
        tripi_hybrid_prefix_token_sha256(ids, 2u, expect);
        CHECK(memcmp(sha, expect, sizeof(sha)) == 0, "split prefix sha matches prefix_token_sha256");
    }

    /* Mid-token split fails closed and writes nothing. */
    n_pos = 77u;
    memset(sha, 0xAA, sizeof(sha));
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, "cd", 2u, 3u, &n_pos, sha) < 0, "mid-token split fails closed");
    CHECK(n_pos == 0u, "n_pos reset on mid-token split");
    CHECK(memcmp(sha, sentinel, sizeof(sha)) == 0, "no prefix sha written on mid-token split");

    /* Boundary needle mismatch. */
    n_pos = 5u;
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, "zz", 2u, 4u, &n_pos, sha) < 0,
          "needle mismatch at the boundary fails closed");
    CHECK(n_pos == 0u, "n_pos reset on boundary mismatch");

    /* Decoded prefix never reaches the boundary. */
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, "ef", 2u, 10u, &n_pos, sha) < 0,
          "short decoded prefix fails closed");
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, "cd", 2u, 1u, &n_pos, sha) < 0,
          "target_end below needle_len fails closed");
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, "cd", 2u, 0u, &n_pos, sha) < 0,
          "target_end == 0 fails closed");

    /* Decoder failure. */
    {
        const int32_t bad[3] = { 1, 99, 3 };
        CHECK(tripi_hybrid_split_prefix(bad, 3, &dec, "cd", 2u, 4u, &n_pos, sha) < 0,
              "decoder failure fails closed");
    }

    /* Degenerate arguments. */
    CHECK(tripi_hybrid_split_prefix(NULL, 3, &dec, "cd", 2u, 4u, &n_pos, sha) < 0, "NULL ids fails closed");
    CHECK(tripi_hybrid_split_prefix(ids, 0, &dec, "cd", 2u, 4u, &n_pos, sha) < 0, "n_ids <= 0 fails closed");
    CHECK(tripi_hybrid_split_prefix(ids, 3, NULL, "cd", 2u, 4u, &n_pos, sha) < 0, "NULL decoder fails closed");
    {
        TriPiHybridTokenDecoder nodev;
        nodev.decode_one = NULL;
        nodev.user       = NULL;
        CHECK(tripi_hybrid_split_prefix(ids, 3, &nodev, "cd", 2u, 4u, &n_pos, sha) < 0,
              "missing decode_one fails closed");
    }
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, NULL, 2u, 4u, &n_pos, sha) < 0, "NULL needle fails closed");
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, "cd", 0u, 4u, &n_pos, sha) < 0, "empty needle fails closed");

    /* Optional outputs. */
    CHECK(tripi_hybrid_split_prefix(ids, 3, &dec, "cd", 2u, 4u, NULL, NULL) == 0,
          "out_n_pos and out_prefix_sha are optional");

    printf("ok (3) tripi_hybrid_split_prefix boundary accept / mid-token fail closed" NL);
}

static void test_prefix_token_sha256(void) {
    uint8_t out[TRIPI_SHA256_BYTES];
    uint8_t three_out[TRIPI_SHA256_BYTES];
    char    hex[TRIPI_SHA256_HEX];

    /* Known vectors: SHA-256 over token ids encoded as little-endian u32. */
    tripi_hybrid_prefix_token_sha256(NULL, 0u, out);
    tripi_sha256_hex(out, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "empty id vector");

    const int32_t one[1] = { 1 };
    tripi_hybrid_prefix_token_sha256(one, 1u, out);
    tripi_sha256_hex(out, hex);
    CHECK(strcmp(hex, "67abdd721024f0ff4e0b3f4c2fc13bc5bad42d0b7851d456d88d203d15aaa450") == 0,
          "single id vector");

    const int32_t three[3] = { 1, 2, 3 };
    tripi_hybrid_prefix_token_sha256(three, 3u, three_out);
    tripi_sha256_hex(three_out, hex);
    CHECK(strcmp(hex, "4636993d3e1da4e9d6b8f87b79e8f7c6d018580d52661950eabc3845c5897a4d") == 0,
          "three id vector");

    const int32_t mixed[3] = { 0x12345678, -1, 0 };
    tripi_hybrid_prefix_token_sha256(mixed, 3u, out);
    tripi_sha256_hex(out, hex);
    CHECK(strcmp(hex, "0357107765cd370f936ad74ee9272005bad3b56a6cc910387dc6f84025407ad1") == 0,
          "mixed id vector (little-endian two's complement)");

    /* Manual little-endian re-implementation agrees; big-endian must differ. */
    uint8_t manual_le[TRIPI_SHA256_BYTES];
    uint8_t manual_be[TRIPI_SHA256_BYTES];
    manual_token_sha256(three, 3u, true, manual_le);
    manual_token_sha256(three, 3u, false, manual_be);
    CHECK(memcmp(manual_le, three_out, sizeof(manual_le)) == 0, "manual little-endian hash matches helper");
    CHECK(memcmp(manual_be, three_out, sizeof(manual_be)) != 0, "big-endian encoding differs (LE contract)");

    /* Determinism and prefix sensitivity. */
    uint8_t again[TRIPI_SHA256_BYTES];
    uint8_t prefix_only[TRIPI_SHA256_BYTES];
    tripi_hybrid_prefix_token_sha256(three, 3u, again);
    CHECK(memcmp(again, three_out, sizeof(again)) == 0, "deterministic across calls");
    tripi_hybrid_prefix_token_sha256(three, 2u, prefix_only);
    CHECK(memcmp(prefix_only, three_out, sizeof(prefix_only)) != 0, "strict prefix hash differs from full hash");

    printf("ok (4) tripi_hybrid_prefix_token_sha256 deterministic little-endian u32 vectors" NL);
}

static void test_fp_from_hex(void) {
    uint8_t out[TRIPI_SHA256_BYTES];
    uint8_t expect[TRIPI_SHA256_BYTES];
    uint8_t sentinel[TRIPI_SHA256_BYTES];
    char    lower[TRIPI_SHA256_HEX];
    char    upper[TRIPI_SHA256_HEX];

    for (int i = 0; i < TRIPI_SHA256_BYTES; i++) expect[i] = (uint8_t)i;
    tripi_sha256_hex(expect, lower);
    for (size_t i = 0u; lower[i] != 0; i++) {
        char c = lower[i];
        upper[i] = (c >= 'a' && c <= 'z') ? (char)(c - 'a' + 'A') : c;
    }
    upper[strlen(lower)] = 0;

    memset(out, 0x5A, sizeof(out));
    CHECK(tripi_hybrid_fp_from_hex(lower, out), "lowercase 64-hex accepted");
    CHECK(memcmp(out, expect, sizeof(out)) == 0, "lowercase hex decoded exactly");

    memset(out, 0x5A, sizeof(out));
    CHECK(tripi_hybrid_fp_from_hex(upper, out), "uppercase 64-hex accepted");
    CHECK(memcmp(out, expect, sizeof(out)) == 0, "uppercase hex decoded exactly");

    /* Fail closed: short, long, non-hex, NULL. */
    char short_hex[TRIPI_SHA256_HEX];
    snprintf(short_hex, sizeof(short_hex), "%s", lower);
    short_hex[63] = 0;
    memset(out, 0x5A, sizeof(out));
    memset(sentinel, 0x5A, sizeof(sentinel));
    CHECK(!tripi_hybrid_fp_from_hex(short_hex, out), "63-char hex fails closed");
    CHECK(memcmp(out, sentinel, sizeof(out)) == 0, "no bytes written on short hex");

    char long_hex[TRIPI_SHA256_HEX + 1u];
    snprintf(long_hex, sizeof(long_hex), "%s0", lower);
    CHECK(!tripi_hybrid_fp_from_hex(long_hex, out), "65-char hex fails closed");

    char bad_hex[TRIPI_SHA256_HEX];
    snprintf(bad_hex, sizeof(bad_hex), "%s", lower);
    bad_hex[10] = 'g';
    CHECK(!tripi_hybrid_fp_from_hex(bad_hex, out), "non-hex digit fails closed");

    char empty_hex[1] = { 0 };
    CHECK(!tripi_hybrid_fp_from_hex(empty_hex, out), "empty hex fails closed");
    CHECK(!tripi_hybrid_fp_from_hex(NULL, out), "NULL hex fails closed");
    CHECK(!tripi_hybrid_fp_from_hex(lower, NULL), "NULL out fails closed");

    printf("ok (5) tripi_hybrid_fp_from_hex upper/lower accept, short/non-hex fail closed" NL);
}

static void wr_u16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

static void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static void fill_fp(uint8_t out[32], uint8_t seed) {
    for (int i = 0; i < 32; i++) out[i] = (uint8_t)(seed + i);
}

static size_t make_page(uint8_t *out, const char *magic, size_t payload_len,
                        uint32_t n_pos, uint32_t tmax,
                        const uint8_t mfp[32], const uint8_t tfp[32]) {
    size_t total = (size_t)TRIPI_HYBRID_ENVELOPE_BYTES + payload_len;
    memset(out, 0, total);
    memcpy(out, magic, 4u);
    wr_u16(out + 4, (uint16_t)TRIPI_HYBRID_VERSION_V1);
    wr_u16(out + 6, 0u);
    wr_u32(out + 8, (uint32_t)TRIPI_HYBRID_ENVELOPE_BYTES);
    wr_u32(out + 12, (uint32_t)payload_len);
    wr_u32(out + 16, n_pos);
    wr_u32(out + 20, tmax);
    memcpy(out + 24, mfp, 32u);
    memcpy(out + 56, tfp, 32u);
    for (int i = 0; i < 32; i++) out[120 + i] = (uint8_t)(0xA0 + i);
    for (size_t i = 0; i < payload_len; i++) out[TRIPI_HYBRID_ENVELOPE_BYTES + i] = (uint8_t)(i & 0xFFu);
    return total;
}

static void test_cache_copy(void) {
    uint8_t mfp[32], tfp[32];
    fill_fp(mfp, 0x10);
    fill_fp(tfp, 0x40);
    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(mfp, mhex);
    tripi_sha256_hex(tfp, thex);

    TriPiHybridCache *cache = tripi_hybrid_cache_create(1024u * 1024u, 8u);
    CHECK(cache != NULL, "cache create");

    uint8_t page[512];
    size_t  len = make_page(page, "CHSP", 64u, 128u, 8192u, mfp, tfp);

    TriPiHybridFingerprintPolicy pol;
    pol.model_fingerprint_hex     = mhex;
    pol.tokenizer_fingerprint_hex = thex;
    pol.adapter_fingerprint_hex   = NULL; /* no adapter loaded: pages must carry all-zero bytes */

    TriPiHybridPageInfo info;
    char err[128];
    memset(&info, 0, sizeof(info));
    memset(err, 0, sizeof(err));
    CHECK(tripi_hybrid_cache_put(cache, "tenant-a", "hs_alpha", page, len,
                                 TRIPI_HYBRID_FAMILY_CASCADE, &pol, &info, err, sizeof(err)) == TRIPI_HYBRID_OK,
          "owning tenant put");

    /* Owning tenant: metadata + parsed envelope + private blob copy. */
    TriPiHybridPageInfo got;
    TriPiHybridEnvelope env;
    uint8_t *blob     = NULL;
    size_t   blob_len = 0u;
    memset(&got, 0, sizeof(got));
    memset(&env, 0, sizeof(env));
    CHECK(tripi_hybrid_cache_copy(cache, "tenant-a", "hs_alpha", &got, &env, &blob, &blob_len),
          "owning tenant copy succeeds");
    CHECK(blob != NULL && blob_len == len, "blob length matches the stored page");
    CHECK(blob != NULL && memcmp(blob, page, len) == 0, "blob bytes match the stored page");
    CHECK(strcmp(got.tenant_id, "tenant-a") == 0 && strcmp(got.handle, "hs_alpha") == 0,
          "copy metadata identity");
    CHECK(got.len == len && got.n_pos == 128u && got.tmax == 8192u, "copy metadata envelope fields");
    CHECK(env.family == TRIPI_HYBRID_FAMILY_CASCADE && env.n_pos == 128u && env.tmax == 8192u,
          "parsed envelope from the copy");
    CHECK(memcmp(env.model_fingerprint, mfp, 32u) == 0 &&
          memcmp(env.tokenizer_fingerprint, tfp, 32u) == 0,
          "parsed envelope fingerprints");

    /* The blob is a private copy: mutating it must not affect the cached page. */
    if (blob) blob[0] = 0x7Fu;
    uint8_t *blob2     = NULL;
    size_t   blob2_len = 0u;
    CHECK(tripi_hybrid_cache_copy(cache, "tenant-a", "hs_alpha", NULL, NULL, &blob2, &blob2_len),
          "second owning-tenant copy");
    CHECK(blob2 != NULL && blob2_len == len && memcmp(blob2, page, len) == 0,
          "cached page unchanged by blob mutation");
    free(blob2);
    free(blob);

    /* Envelope-only copy (no blob requested). */
    TriPiHybridEnvelope env2;
    memset(&env2, 0, sizeof(env2));
    CHECK(tripi_hybrid_cache_copy(cache, "tenant-a", "hs_alpha", NULL, &env2, NULL, NULL),
          "envelope-only copy succeeds");
    CHECK(env2.family == TRIPI_HYBRID_FAMILY_CASCADE, "envelope-only copy parsed");

    /* Wrong tenant fails closed. */
    blob     = NULL;
    blob_len = 99u;
    CHECK(!tripi_hybrid_cache_copy(cache, "tenant-b", "hs_alpha", &got, &env, &blob, &blob_len),
          "wrong tenant rejected");
    CHECK(blob == NULL && blob_len == 0u, "wrong tenant leaves outputs empty");

    /* Missing handle fails closed. */
    blob     = NULL;
    blob_len = 99u;
    CHECK(!tripi_hybrid_cache_copy(cache, "tenant-a", "hs_missing", &got, &env, &blob, &blob_len),
          "missing handle rejected");
    CHECK(blob == NULL && blob_len == 0u, "missing handle leaves outputs empty");

    /* Invalid tenant / handle / cache, and no requested output. */
    CHECK(!tripi_hybrid_cache_copy(cache, NULL, "hs_alpha", &got, &env, &blob, &blob_len),
          "NULL tenant rejected");
    CHECK(!tripi_hybrid_cache_copy(cache, "", "hs_alpha", &got, &env, &blob, &blob_len),
          "empty tenant rejected");
    CHECK(!tripi_hybrid_cache_copy(cache, "tenant-a", "bad handle", &got, &env, &blob, &blob_len),
          "invalid handle rejected");
    CHECK(!tripi_hybrid_cache_copy(NULL, "tenant-a", "hs_alpha", &got, &env, &blob, &blob_len),
          "NULL cache rejected");
    CHECK(!tripi_hybrid_cache_copy(cache, "tenant-a", "hs_alpha", &got, NULL, NULL, NULL),
          "no output requested rejected");

    CHECK(tripi_hybrid_cache_entries(cache) == 1u, "exactly one cached entry");
    tripi_hybrid_cache_destroy(cache);

    printf("ok (6) tripi_hybrid_cache_copy tenant isolation and missing-handle fail closed" NL);
}

typedef struct {
    const TriPiTokenizer *tok;
    TriPiStreamDecoder    sdec;
    char                  buf[1024];
} SdecAdapter;

static int sdec_adapter_decode_one(void *user, int32_t tok_id,
                                   const char **out_ptr, size_t *out_len) {
    SdecAdapter *a = (SdecAdapter *)user;
    if (!a || !a->tok) return -1;
    size_t len = tripi_sdec_push(&a->sdec, tok_id, a->buf, sizeof(a->buf));
    if (len + 1u >= sizeof(a->buf)) return -1;
    *out_ptr = a->buf;
    *out_len = len;
    return 0;
}

static void test_stateful_utf8_and_skip_bos_prefix_split(void) {
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("nemotron_h_moe", 256);
    CHECK(tok != NULL, "byte-identity tokenizer ready for stateful UTF-8 test");

    /* 1) Multi-byte UTF-8 separator U+241F (E2 90 9F) decoded across byte tokens. */
    const char *rendered = "ev\n\xE2\x90\x9FSPLIT\nq?";
    const size_t rlen = strlen(rendered);
    const char *needle = "ev\n\xE2\x90\x9FSPLIT\n";
    const size_t nlen = strlen(needle);
    size_t occ_end = 0u;
    CHECK(tripi_hybrid_locate_unique(rendered, rlen, needle, nlen, &occ_end) == 0,
          "UTF-8 needle located uniquely");
    CHECK(occ_end == nlen, "occ_end matches needle length");

    /* Simulate synthetic leading BOS token (id=256) not present in rendered text. */
    int32_t full_ids[32];
    const int32_t skip_bos = 1;
    full_ids[0] = 256;
    CHECK(rlen + (size_t)skip_bos <= 32u, "test prompt fits buffer");
    for (size_t i = 0u; i < rlen; i++) {
        full_ids[i + (size_t)skip_bos] = (int32_t)(uint8_t)rendered[i];
    }
    const int32_t n_full = (int32_t)rlen + skip_bos;

    SdecAdapter ad;
    memset(&ad, 0, sizeof(ad));
    ad.tok = tok;
    tripi_sdec_init(&ad.sdec, tok, false);
    TriPiHybridTokenDecoder dec = { sdec_adapter_decode_one, &ad };

    uint32_t sub_n_pos = 0u;
    CHECK(tripi_hybrid_split_prefix_rendered(full_ids + skip_bos, n_full - skip_bos,
                                             &dec, needle, nlen, rendered, rlen,
                                             occ_end, &sub_n_pos, NULL) == 0,
          "stateful UTF-8 split succeeds with synthetic BOS skipped");
    CHECK(ad.sdec.pending_len == 0, "stateful UTF-8 decoder has zero pending bytes at boundary");
    CHECK(sub_n_pos == (uint32_t)nlen, "sub_n_pos equals rendered byte count");

    const uint32_t n_pos = sub_n_pos + (uint32_t)skip_bos;
    uint8_t sha_with_bos[TRIPI_SHA256_BYTES];
    uint8_t sha_without_bos[TRIPI_SHA256_BYTES];
    tripi_hybrid_prefix_token_sha256(full_ids, n_pos, sha_with_bos);
    tripi_hybrid_prefix_token_sha256(full_ids + skip_bos, sub_n_pos, sha_without_bos);
    CHECK(memcmp(sha_with_bos, sha_without_bos, TRIPI_SHA256_BYTES) != 0,
          "prefix SHA-256 commits to synthetic leading BOS matching restore path");

    /* 2) Mid-UTF-8-char cut (ending after 0xE2 0x90) must fail closed. */
    const char *half_needle = "ev\n\xE2\x90";
    const size_t half_len = strlen(half_needle);
    memset(&ad.sdec, 0, sizeof(ad.sdec));
    tripi_sdec_init(&ad.sdec, tok, false);
    uint32_t bad_pos = 0u;
    int bad_rc = tripi_hybrid_split_prefix_rendered(full_ids + skip_bos, n_full - skip_bos,
                                                    &dec, half_needle, half_len,
                                                    rendered, rlen, half_len, &bad_pos, NULL);
    CHECK(bad_rc != 0 || ad.sdec.pending_len != 0,
          "mid-UTF-8-codepoint boundary fails closed");

    tripi_tok_free(tok);
    printf("ok (7) stateful UTF-8 TriPiStreamDecoder + synthetic skip_bos prefix split" NL);
}

int main(void) {
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("qwen35", 256);
    CHECK(tok != NULL, "byte-identity tokenizer ready");

    test_server_renderer_contract(tok);
    tripi_tok_free(tok);

    test_locate_unique();
    test_split_prefix();
    test_prefix_token_sha256();
    test_fp_from_hex();
    test_cache_copy();
    test_stateful_utf8_and_skip_bos_prefix_split();

    printf("test_cascade_server_renderer: ALL PASS" NL);
    return 0;
}
