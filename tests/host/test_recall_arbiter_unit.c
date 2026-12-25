/*
 * Host-native ASan+UBSan+LSan and TSan unit suite for TriPi R1 Cost-Aware Recall Arbiter
 * (csrc/tripi_recall_arbiter.{h,c}).
 *
 * Covers:
 *   1. Enum parsers (`off|balanced|strict`, `auto|skip|compact|medium|full`) & legacy `off` parity.
 *   2. Pre-search fast skip (acknowledgements & trivial formatting) BEFORE extra token count or
 *      store lookup, vs strict protection of short identifiers, paths, code, error numbers,
 *      non-English UTF-8 queries, and explicit overrides (`use_recall=true`, `recall_budget_mode`).
 *   3. Post-search calibrated floors (2.5 balanced / 3.5 strict), noisy separation margins,
 *      case-sensitive exact identifier evidence, same-doc corroboration, and multi-doc diversity.
 *   4. Bounded case-sensitive visible active window answer-line overlap (bare symbol mention NEVER
 *      suppresses; case-sensitive distinction preserved; configurable 80% tuning threshold; huge
 *      >128 KiB window bound).
 *   5. All 4 budget tiers (`skip`, `compact` <=256, `medium` <=512, `full`), per-model prefill EWMA,
 *      prefix reuse factor, SUNK post-search query latency accounting, exact UTF-8 & token-cap
 *      re-verification, plus no-hit, no-budget, and pack-failure edge cases.
 *   6. Bad-timing hygiene (NaN/Inf/negative/extreme), pre- & post-search false-skip tracking,
 *      H3 TriPiMetrics recording (zero double-counting), Prometheus formatter overflow semantics,
 *      and multithreaded TSan concurrency stress across >32 models.
 */
#define _GNU_SOURCE
#include "tripi_backend_bind.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_metrics.h"
#include "tripi_pld.h"
#include "tripi_recall_arbiter.h"
#include "tripi_recall_plan.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal link stubs for untested symbols referenced by tripi_recall_plan.c */
int tripi_bind_recall_ops(const char *lib_dir_opt, TriPiRecallOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt; (void)out;
    if (err && err_cap > 0u) err[0] = '\0';
    return -1;
}
TriPiGguf *tripi_gguf_open(const char *path) { (void)path; return NULL; }
void tripi_gguf_close(TriPiGguf *g) { (void)g; }
const TriPiGgufTensor *tripi_gguf_find_tensor(const TriPiGguf *g, const char *name) {
    (void)g; (void)name; return NULL;
}
int tripi_pld_add_corpus_block(TriPiPld *pld, const int32_t *tokens, int n_tokens) {
    (void)pld; (void)tokens; (void)n_tokens; return 0;
}
TriPiTokenizer *tripi_tok_from_gguf(const TriPiGguf *g) { (void)g; return NULL; }
void tripi_tok_free(TriPiTokenizer *tok) { (void)tok; }
int32_t tripi_tok_encode(const TriPiTokenizer *tok, const char *text, size_t text_len,
                         int add_bos, bool allow_special, int32_t **out_ids) {
    (void)tok; (void)text; (void)text_len; (void)add_bos; (void)allow_special;
    if (out_ids) *out_ids = NULL;
    return 0;
}
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids,
                               int n_rows, int K, float *out_f32) {
    (void)rt; (void)src; (void)type; (void)row_ids; (void)n_rows; (void)K; (void)out_f32;
}

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_fail++; \
    } \
} while (0)

typedef struct {
    int32_t base_overhead;
    int32_t bytes_per_tok;
    int     calls;
    bool    force_overflow;
} MockTokCounter;

static int32_t mock_count_toks(const char *text, size_t len, void *ctx) {
    MockTokCounter *mc = (MockTokCounter *)ctx;
    if (!mc) return (int32_t)((len + 2u) / 3u) + 1;
    mc->calls++;
    if (mc->force_overflow) return 999999;
    int32_t bpt = (mc->bytes_per_tok > 0) ? mc->bytes_per_tok : 3;
    return mc->base_overhead + (int32_t)((len + (size_t)bpt - 1u) / (size_t)bpt);
}

static bool is_valid_utf8(const char *s, size_t len) {
    const unsigned char *p = (const unsigned char *)s;
    size_t i = 0u;
    while (i < len) {
        unsigned char c = p[i];
        if (c < 0x80u) {
            i += 1u;
        } else if ((c & 0xE0u) == 0xC0u) {
            if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if ((c & 0xF0u) == 0xE0u) {
            if (i + 2u >= len || (p[i + 1u] & 0xC0u) != 0x80u ||
                (p[i + 2u] & 0xC0u) != 0x80u) return false;
            i += 3u;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (i + 3u >= len || (p[i + 1u] & 0xC0u) != 0x80u ||
                (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static TriPiRecallHit make_hit(int64_t cid, const char *doc_id, int32_t lstart, int32_t lend,
                               double score, const char *text) {
    TriPiRecallHit h;
    memset(&h, 0, sizeof(h));
    h.chunk_id        = cid;
    h.pos_start       = (int64_t)lstart * 40;
    h.pos_end         = (int64_t)lend * 40;
    h.src_byte_start  = h.pos_start;
    h.src_byte_end    = h.pos_end;
    h.src_char_start  = h.pos_start;
    h.src_char_end    = h.pos_end;
    h.src_line_start  = lstart;
    h.src_line_end    = lend;
    h.relevance_score = score;
    snprintf(h.doc_id, sizeof(h.doc_id), "%s", doc_id);
    h.text     = (char *)text;
    h.text_len = strlen(text);
    return h;
}

/* ============================================================================
 * 1. Enum Parsers & Legacy Arbiter=OFF Parity
 * ============================================================================ */
static void test_enum_parsers_and_off_mode(void) {
    TriPiRecallArbiterMode m = TRIPI_RECALL_ARBITER_BALANCED;
    CHECK(tripi_recall_arbiter_mode_parse("off", &m) == 0 && m == TRIPI_RECALL_ARBITER_OFF, "parse off");
    CHECK(tripi_recall_arbiter_mode_parse("BALANCED", &m) == 0 && m == TRIPI_RECALL_ARBITER_BALANCED, "parse balanced");
    CHECK(tripi_recall_arbiter_mode_parse("strict", &m) == 0 && m == TRIPI_RECALL_ARBITER_STRICT, "parse strict");
    CHECK(tripi_recall_arbiter_mode_parse("auto", &m) != 0, "reject invalid arbiter mode");
    CHECK(tripi_recall_arbiter_mode_parse("", &m) != 0, "reject empty arbiter mode");
    CHECK(tripi_recall_arbiter_mode_parse(NULL, &m) != 0, "reject NULL arbiter mode");

    TriPiRecallBudgetMode bm = TRIPI_RECALL_BUDGET_FULL;
    CHECK(tripi_recall_budget_mode_parse("auto", &bm) == 0 && bm == TRIPI_RECALL_BUDGET_AUTO, "parse auto");
    CHECK(tripi_recall_budget_mode_parse("skip", &bm) == 0 && bm == TRIPI_RECALL_BUDGET_SKIP, "parse skip");
    CHECK(tripi_recall_budget_mode_parse("compact", &bm) == 0 && bm == TRIPI_RECALL_BUDGET_COMPACT, "parse compact");
    CHECK(tripi_recall_budget_mode_parse("MEDIUM", &bm) == 0 && bm == TRIPI_RECALL_BUDGET_MEDIUM, "parse medium");
    CHECK(tripi_recall_budget_mode_parse("full", &bm) == 0 && bm == TRIPI_RECALL_BUDGET_FULL, "parse full");
    CHECK(tripi_recall_budget_mode_parse("huge", &bm) != 0, "reject invalid budget mode");

    CHECK(strcmp(tripi_recall_arbiter_mode_name(TRIPI_RECALL_ARBITER_OFF), "off") == 0, "mode name off");
    CHECK(strcmp(tripi_recall_budget_tier_name(TRIPI_RECALL_TIER_COMPACT), "compact") == 0, "tier name compact");
    CHECK(strcmp(tripi_recall_arbiter_reason_str(TRIPI_RECALL_REASON_PRE_SKIP_ACK), "pre_skip_ack") == 0, "reason str");

    /* Default config must be OFF */
    TriPiRecallArbiterConfig cfg;
    tripi_recall_arbiter_config_default(&cfg);
    CHECK(cfg.mode == TRIPI_RECALL_ARBITER_OFF, "default arbiter mode must be off");
    TriPiRecallArbiter *arb = tripi_recall_arbiter_create(&cfg);
    CHECK(arb != NULL && tripi_recall_arbiter_mode(arb) == TRIPI_RECALL_ARBITER_OFF, "create off arbiter");

    /* OFF mode must NOT pre-skip casual acknowledgement (preserves legacy behavior) */
    TriPiRecallArbiterPreInput pre = {0};
    pre.model_id       = "smolswarm-9b";
    pre.query          = "thanks!";
    pre.query_len      = strlen(pre.query);
    pre.auto_triggered = true;
    TriPiRecallArbiterDecision dec;
    CHECK(tripi_recall_arbiter_pre_check(arb, &pre, &dec) == true, "off mode does not pre-skip ack");

    /* Explicit use_recall=false skips even in OFF mode */
    pre.use_recall_explicit = true;
    pre.use_recall          = false;
    CHECK(tripi_recall_arbiter_pre_check(arb, &pre, &dec) == false &&
          dec.reason == TRIPI_RECALL_REASON_EXPLICIT_DISABLED, "explicit use_recall=false skips");

    /* OFF mode post-search: auto-triggered low score (<2.5) skips; explicit use_recall=true injects */
    MockTokCounter mc = { .base_overhead = 40, .bytes_per_tok = 3 };
    const char *q = "check server flag";
    const char *h_txt = "[csrc/tripi_server.c:L10-L14]\nint max_batch = 4;\n";
    TriPiRecallHit hit = make_hit(1, "csrc/tripi_server.c", 10, 14, 1.8, h_txt);

    TriPiRecallArbiterPostInput pin = {0};
    pin.model_id          = "smolswarm-9b";
    pin.query             = q;
    pin.query_len         = strlen(q);
    pin.hits              = &hit;
    pin.n_hits            = 1;
    pin.tmax              = 2048;
    pin.effective_ctx     = 2048;
    pin.base_tokens       = mock_count_toks(q, strlen(q), &mc);
    pin.max_new           = 256;
    pin.measured_query_ms = 5.0;
    pin.auto_triggered    = true;
    pin.count_toks_fn     = mock_count_toks;
    pin.count_ctx         = &mc;

    char *merged = NULL;
    size_t merged_len = 0u;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "off auto eval");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_LOW_SCORE && merged == NULL,
          "off mode auto-triggered respects default 2.5 floor");

    pin.auto_triggered      = false;
    pin.use_recall_explicit = true;
    pin.use_recall          = true;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "off explicit eval");
    CHECK(dec.injected && dec.reason == TRIPI_RECALL_REASON_ARBITER_OFF &&
          dec.chosen_tier == TRIPI_RECALL_TIER_FULL && merged != NULL && merged_len > 0u,
          "off mode explicit use_recall=true injects even at score 1.8");
    free(merged);
    tripi_recall_arbiter_destroy(arb);
}

/* ============================================================================
 * 2. Pre-Search Fast Skip vs Protected Signals & Explicit Overrides
 * ============================================================================ */
static void test_pre_search_fast_skip_and_protection(void) {
    TriPiRecallArbiterConfig cfg;
    tripi_recall_arbiter_config_default(&cfg);
    cfg.mode = TRIPI_RECALL_ARBITER_BALANCED;
    TriPiRecallArbiter *arb = tripi_recall_arbiter_create(&cfg);
    CHECK(arb != NULL, "create balanced arbiter");

    /* High-confidence acknowledgements -> MUST pre-skip with ZERO token counts or store queries */
    const char *acks[] = {
        "ok", "OK!", "thanks!", "Thank you so much.", "got it", "looks good",
        "sounds great!", "lgtm", "perfect, thanks", "yes please", "understood"
    };
    MockTokCounter mc = { .base_overhead = 20, .bytes_per_tok = 3 };
    for (size_t i = 0; i < sizeof(acks) / sizeof(acks[0]); i++) {
        TriPiRecallArbiterPreInput pre = {0};
        pre.model_id       = "gemma-4-e2b";
        pre.query          = acks[i];
        pre.query_len      = strlen(acks[i]);
        pre.auto_triggered = true;
        TriPiRecallArbiterDecision dec;
        bool should = tripi_recall_arbiter_pre_check(arb, &pre, &dec);
        CHECK(!should && dec.pre_skipped && !dec.search_executed &&
              dec.reason == TRIPI_RECALL_REASON_PRE_SKIP_ACK && dec.false_skip_tracked,
              "ack '%s' must pre-skip (got should=%d reason=%s)",
              acks[i], should ? 1 : 0, tripi_recall_arbiter_reason_str(dec.reason));
    }
    CHECK(mc.calls == 0, "zero token-count callbacks during pre-search fast skip");

    /* Trivial formatting requests -> MUST pre-skip */
    const char *trivials[] = {
        "format that as json",
        "make it shorter",
        "convert to markdown",
        "bullet points please",
        "rewrite more concisely",
        "put that in a table"
    };
    for (size_t i = 0; i < sizeof(trivials) / sizeof(trivials[0]); i++) {
        TriPiRecallArbiterPreInput pre = {0};
        pre.model_id       = "gemma-4-e2b";
        pre.query          = trivials[i];
        pre.query_len      = strlen(trivials[i]);
        pre.auto_triggered = true;
        TriPiRecallArbiterDecision dec;
        bool should = tripi_recall_arbiter_pre_check(arb, &pre, &dec);
        CHECK(!should && dec.pre_skipped && !dec.search_executed &&
              dec.reason == TRIPI_RECALL_REASON_PRE_SKIP_TRIVIAL && dec.false_skip_tracked,
              "trivial '%s' must pre-skip (got should=%d reason=%s)",
              trivials[i], should ? 1 : 0, tripi_recall_arbiter_reason_str(dec.reason));
    }

    /* Protected queries -> MUST NEVER pre-skip! */
    const char *protected_queries[] = {
        /* Short identifiers */
        "g4_prefill_impl",
        "tripi_auth",
        "mmap",
        "S.gc_faulted",
        "MKKV",
        "fooBar",
        "TRIPI_RECALL_ARBITER",
        /* File paths & build files */
        "csrc/tripi_server.c",
        "docs/README.md",
        "Makefile",
        "scripts/ci_host_suites.sh",
        "format csrc/tripi_server.c as json",
        /* Code syntax */
        "thanks, check `foo()`",
        "x->y == 0",
        "a && b || c",
        "#include <stdio.h>",
        /* Error numbers / codes */
        "ENOENT",
        "HTTP 403",
        "rc=-1",
        "0x1F",
        "error 429",
        "ok exit code 2",
        /* Real lookup questions */
        "where is the kv cache allocated?",
        "explain how prefix checkpoints work"
    };
    for (size_t i = 0; i < sizeof(protected_queries) / sizeof(protected_queries[0]); i++) {
        TriPiRecallArbiterPreInput pre = {0};
        pre.model_id       = "gemma-4-e2b";
        pre.query          = protected_queries[i];
        pre.query_len      = strlen(protected_queries[i]);
        pre.auto_triggered = true;
        TriPiRecallArbiterDecision dec;
        bool should = tripi_recall_arbiter_pre_check(arb, &pre, &dec);
        CHECK(should && !dec.pre_skipped,
              "protected query '%s' MUST NOT pre-skip (got reason=%s)",
              protected_queries[i], tripi_recall_arbiter_reason_str(dec.reason));
    }

    /* Non-English queries -> MUST NEVER pre-skip and MUST flag has_non_english */
    const char *non_english[] = {
        "谢谢",
        "ありがとう",
        "спасибо",
        "شكرا",
        "merci beaucoup, vérifier",
        "danke schön"
    };
    for (size_t i = 0; i < sizeof(non_english) / sizeof(non_english[0]); i++) {
        TriPiRecallArbiterPreInput pre = {0};
        pre.model_id       = "gemma-4-e2b";
        pre.query          = non_english[i];
        pre.query_len      = strlen(non_english[i]);
        pre.auto_triggered = true;
        TriPiRecallArbiterDecision dec;
        bool should = tripi_recall_arbiter_pre_check(arb, &pre, &dec);
        CHECK(should && !dec.pre_skipped && dec.has_non_english,
              "non-English query '%s' MUST NOT pre-skip", non_english[i]);
    }

    /* Explicit overrides bypass pre-search fast skip */
    {
        TriPiRecallArbiterPreInput pre = {0};
        pre.model_id            = "gemma-4-e2b";
        pre.query               = "thanks!";
        pre.query_len           = strlen(pre.query);
        pre.use_recall_explicit = true;
        pre.use_recall          = true;
        TriPiRecallArbiterDecision dec;
        CHECK(tripi_recall_arbiter_pre_check(arb, &pre, &dec) == true && dec.explicit_override,
              "use_recall=true overrides ack fast skip");
    }
    {
        TriPiRecallArbiterPreInput pre = {0};
        pre.model_id             = "gemma-4-e2b";
        pre.query                = "format that as json";
        pre.query_len            = strlen(pre.query);
        pre.budget_mode          = TRIPI_RECALL_BUDGET_FULL;
        pre.budget_mode_explicit = true;
        TriPiRecallArbiterDecision dec;
        CHECK(tripi_recall_arbiter_pre_check(arb, &pre, &dec) == true && dec.explicit_override,
              "recall_budget_mode=full overrides trivial fast skip");
    }
    {
        TriPiRecallArbiterPreInput pre = {0};
        pre.model_id             = "gemma-4-e2b";
        pre.query                = "where is g4_prefill_impl?";
        pre.query_len            = strlen(pre.query);
        pre.budget_mode          = TRIPI_RECALL_BUDGET_SKIP;
        pre.budget_mode_explicit = true;
        TriPiRecallArbiterDecision dec;
        CHECK(tripi_recall_arbiter_pre_check(arb, &pre, &dec) == false &&
              dec.reason == TRIPI_RECALL_REASON_EXPLICIT_DISABLED,
              "recall_budget_mode=skip disables recall cleanly");
    }

    tripi_recall_arbiter_destroy(arb);
}

/* ============================================================================
 * 3. Post-Search Floors, Margins, Case-Sensitive Idents, Corroboration & Diversity
 * ============================================================================ */
static void test_post_search_floors_margins_ident_diversity(void) {
    TriPiRecallArbiterConfig bcfg, scfg;
    tripi_recall_arbiter_config_default(&bcfg);
    bcfg.mode = TRIPI_RECALL_ARBITER_BALANCED;
    bcfg.default_prefill_ms_per_tok = 0.25;
    tripi_recall_arbiter_config_default(&scfg);
    scfg.mode = TRIPI_RECALL_ARBITER_STRICT;
    scfg.default_prefill_ms_per_tok = 0.25;

    TriPiRecallArbiter *bal = tripi_recall_arbiter_create(&bcfg);
    TriPiRecallArbiter *str = tripi_recall_arbiter_create(&scfg);
    MockTokCounter mc = { .base_overhead = 32, .bytes_per_tok = 3 };

    /* Score 3.0 passes balanced (2.5) and fails strict (3.5) */
    const char *q1 = "how does speculative prefill gate short outputs?";
    const char *t1 = "[csrc/tripi_spec_prefill.c:L40-L48]\n"
                     "double break_even_tokens = overhead_ms / delta_decode_ms_per_tok;\n";
    TriPiRecallHit h1 = make_hit(1, "csrc/tripi_spec_prefill.c", 40, 48, 3.0, t1);

    TriPiRecallArbiterPostInput pin = {0};
    pin.model_id          = "smolswarm-9b";
    pin.query             = q1;
    pin.query_len         = strlen(q1);
    pin.hits              = &h1;
    pin.n_hits            = 1;
    pin.tmax              = 2048;
    pin.effective_ctx     = 2048;
    pin.base_tokens       = mock_count_toks(q1, strlen(q1), &mc);
    pin.max_new           = 256;
    pin.measured_query_ms = 8.0;
    pin.auto_triggered    = true;
    pin.count_toks_fn     = mock_count_toks;
    pin.count_ctx         = &mc;

    TriPiRecallArbiterDecision dec;
    char *merged = NULL;
    size_t merged_len = 0u;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(bal, &pin, &dec, &merged, &merged_len) == 0, "bal 3.0");
    CHECK(dec.injected && merged != NULL, "balanced accepts score 3.0");
    free(merged); merged = NULL;

    CHECK(tripi_recall_arbiter_evaluate_and_pack(str, &pin, &dec, &merged, &merged_len) == 0, "strict 3.0");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_LOW_SCORE && merged == NULL,
          "strict rejects score 3.0 below 3.5 floor (got %s)", tripi_recall_arbiter_reason_str(dec.reason));

    /* Noisy cross-doc margin rejection: 2.80 vs 2.75 across different docs, no exact ident */
    const char *q_noisy = "explain memory layout of buffers";
    const char *t_n0 = "[doc_a.md:L1-L4]\nBuffers store sequential numeric values in host memory.\n";
    const char *t_n1 = "[doc_b.md:L1-L4]\nAnother generic paragraph mentioning memory buffers.\n";
    TriPiRecallHit noisy_hits[2] = {
        make_hit(10, "doc_a.md", 1, 4, 2.80, t_n0),
        make_hit(11, "doc_b.md", 1, 4, 2.75, t_n1),
    };
    pin.query       = q_noisy;
    pin.query_len   = strlen(q_noisy);
    pin.hits        = noisy_hits;
    pin.n_hits      = 2;
    pin.base_tokens = mock_count_toks(q_noisy, strlen(q_noisy), &mc);
    CHECK(tripi_recall_arbiter_evaluate_and_pack(bal, &pin, &dec, &merged, &merged_len) == 0, "noisy margin");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_NOISY_MARGIN &&
          dec.distinct_docs == 2 && fabs(dec.score_margin - 0.05) < 1e-6,
          "flat cross-doc scores without exact ident rejected as NOISY_MARGIN (got %s)",
          tripi_recall_arbiter_reason_str(dec.reason));

    /* Exact CASE-SENSITIVE identifier match protects against noisy margin */
    const char *q_ident = "where is g4_prefill_impl defined?";
    const char *t_wrong_case = "[csrc/a.c:L1-L3]\n/* note about G4_PREFILL_IMPL macro */\n";
    const char *t_exact_case = "[csrc/tripi_gemma4.c:L10-L15]\nstatic int g4_prefill_impl(G4State *s) { return 0; }\n";
    TriPiRecallHit wrong_case_hits[2] = {
        make_hit(20, "csrc/a.c", 1, 3, 2.80, t_wrong_case),
        make_hit(21, "csrc/b.c", 1, 3, 2.75, t_n1),
    };
    pin.query       = q_ident;
    pin.query_len   = strlen(q_ident);
    pin.hits        = wrong_case_hits;
    pin.n_hits      = 2;
    pin.base_tokens = mock_count_toks(q_ident, strlen(q_ident), &mc);
    CHECK(tripi_recall_arbiter_evaluate_and_pack(bal, &pin, &dec, &merged, &merged_len) == 0, "wrong case ident");
    CHECK(!dec.injected && !dec.has_exact_ident_match && dec.reason == TRIPI_RECALL_REASON_NOISY_MARGIN,
          "wrong-case G4_PREFILL_IMPL must NOT count as exact ident match");

    TriPiRecallHit exact_case_hits[2] = {
        make_hit(22, "csrc/tripi_gemma4.c", 10, 15, 2.80, t_exact_case),
        make_hit(23, "csrc/b.c", 1, 3, 2.75, t_n1),
    };
    pin.hits = exact_case_hits;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(bal, &pin, &dec, &merged, &merged_len) == 0, "exact case ident");
    CHECK(dec.injected && dec.has_exact_ident_match && merged != NULL,
          "exact case-sensitive g4_prefill_impl protects hit from noisy margin");
    free(merged); merged = NULL;

    /* Same-doc corroboration protects against noisy-margin rejection */
    TriPiRecallHit same_doc_hits[2] = {
        make_hit(30, "doc_a.md", 1, 4, 2.80, t_n0),
        make_hit(31, "doc_a.md", 5, 8, 2.75, "[doc_a.md:L5-L8]\nAdditional detail from the same doc_a file.\n"),
    };
    pin.query       = q_noisy;
    pin.query_len   = strlen(q_noisy);
    pin.hits        = same_doc_hits;
    pin.n_hits      = 2;
    pin.base_tokens = mock_count_toks(q_noisy, strlen(q_noisy), &mc);
    CHECK(tripi_recall_arbiter_evaluate_and_pack(bal, &pin, &dec, &merged, &merged_len) == 0, "same doc corr");
    CHECK(dec.injected && dec.distinct_docs == 1 && merged != NULL,
          "same-doc corroboration is not penalized as noisy cross-doc tie");
    free(merged); merged = NULL;

    /* Explicit use_recall=true overrides low score & noisy margin */
    TriPiRecallHit low_hit = make_hit(40, "doc_low.md", 1, 3, 0.9, t_n0);
    pin.hits                = &low_hit;
    pin.n_hits              = 1;
    pin.use_recall_explicit = true;
    pin.use_recall          = true;
    pin.auto_triggered      = false;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(str, &pin, &dec, &merged, &merged_len) == 0, "explicit override");
    CHECK(dec.injected && dec.explicit_override && merged != NULL,
          "explicit use_recall=true overrides strict score floor");
    free(merged);

    /* Explicit --recall-min-score override (e.g. 4.5) respected in balanced mode */
    {
        TriPiRecallArbiterConfig ocfg = bcfg;
        ocfg.explicit_min_score     = 4.5;
        ocfg.explicit_min_score_set = true;
        TriPiRecallArbiter *arb_ov = tripi_recall_arbiter_create(&ocfg);
        TriPiRecallHit h4 = make_hit(41, "csrc/tripi_spec_prefill.c", 40, 48, 4.0, t1);
        TriPiRecallArbiterPostInput p2 = pin;
        p2.query               = q1;
        p2.query_len           = strlen(q1);
        p2.hits                = &h4;
        p2.n_hits              = 1;
        p2.use_recall_explicit = false;
        p2.use_recall          = false;
        p2.auto_triggered      = true;
        CHECK(tripi_recall_arbiter_evaluate_and_pack(arb_ov, &p2, &dec, &merged, &merged_len) == 0, "min-score ov");
        CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_LOW_SCORE && merged == NULL,
              "explicit --recall-min-score=4.5 rejects score 4.0");
        tripi_recall_arbiter_destroy(arb_ov);
    }

    tripi_recall_arbiter_destroy(bal);
    tripi_recall_arbiter_destroy(str);
}

/* Cold-start default strict mode (pf=2.0 ms/tok, 1200B real chunk):
 * high-signal exact-ID match injects COMPACT; weak non-exact-ID skips LOW_UTILITY. */
static void test_strict_cold_start_calibration(void) {
    TriPiRecallArbiterConfig scfg;
    tripi_recall_arbiter_config_default(&scfg);
    scfg.mode = TRIPI_RECALL_ARBITER_STRICT;
    CHECK(fabs(scfg.evidence_value_ms_strict - 155.0) < 1e-9, "strict evidence scale 155.0");

    TriPiRecallArbiter *str = tripi_recall_arbiter_create(&scfg);
    MockTokCounter mc = { .base_overhead = 32, .bytes_per_tok = 3 };

    /* 1200-byte chunk matching real ingest size */
    char chunk_hi[1300];
    size_t off = (size_t)snprintf(chunk_hi, sizeof(chunk_hi),
        "[csrc/tripi_recall_plan.c:L100-L140]\n"
        "int tripi_strict_exact_fn(int x) {\n");
    while (off + 64u < 1200u) {
        off += (size_t)snprintf(chunk_hi + off, sizeof(chunk_hi) - off,
            "    /* line detail about tripi_strict_exact_fn behavior */\n");
    }
    snprintf(chunk_hi + off, sizeof(chunk_hi) - off, "    return x;\n}\n");

    const char *q_hi = "How does tripi_strict_exact_fn behave?";
    TriPiRecallHit h_hi = make_hit(80, "csrc/tripi_recall_plan.c", 100, 140, 12.0, chunk_hi);
    TriPiRecallArbiterPostInput pin = {0};
    pin.model_id          = "cold-strict";
    pin.query             = q_hi;
    pin.query_len         = strlen(q_hi);
    pin.hits              = &h_hi;
    pin.n_hits            = 1;
    pin.tmax              = 8192;
    pin.effective_ctx     = 8192;
    pin.base_tokens       = mock_count_toks(q_hi, strlen(q_hi), &mc);
    pin.max_new           = 256;
    pin.measured_query_ms = 20.0;
    pin.auto_triggered    = true;
    pin.count_toks_fn     = mock_count_toks;
    pin.count_ctx         = &mc;

    TriPiRecallArbiterDecision dec;
    char *merged = NULL;
    size_t merged_len = 0u;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(str, &pin, &dec, &merged, &merged_len) == 0, "strict hi");
    CHECK(dec.injected && dec.has_exact_ident_match &&
          dec.chosen_tier == TRIPI_RECALL_TIER_COMPACT && merged != NULL,
          "cold-start strict accepts high-signal exact-ID 1200B chunk (got %s util_c=%.1f)",
          tripi_recall_arbiter_reason_str(dec.reason),
          dec.tier_utility[TRIPI_RECALL_TIER_COMPACT]);
    free(merged); merged = NULL;

    /* Weak non-exact-ID hit (score 4.0, no exact ident) must still skip LOW_UTILITY */
    const char *q_lo = "explain general memory allocation concepts";
    TriPiRecallHit h_lo = make_hit(81, "csrc/notes.md", 1, 40, 4.0,
        "[csrc/notes.md:L1-L40]\nGeneral commentary about memory buffers and pointers.\n"
        "See documentation for more details about allocation lifetimes and pools.\n"
        "This paragraph intentionally omits any exact identifier from the query.\n"
        "Extra padding line one for realistic chunk byte budget estimation here.\n"
        "Extra padding line two for realistic chunk byte budget estimation here.\n"
        "Extra padding line three for realistic chunk byte budget estimation here.\n"
        "Extra padding line four for realistic chunk byte budget estimation here.\n"
        "Extra padding line five for realistic chunk byte budget estimation here.\n"
        "Extra padding line six for realistic chunk byte budget estimation here.\n"
        "Extra padding line seven for realistic chunk byte budget estimation here.\n"
        "Extra padding line eight for realistic chunk byte budget estimation here.\n"
        "Extra padding line nine for realistic chunk byte budget estimation here.\n"
        "Extra padding line ten for realistic chunk byte budget estimation here.\n"
        "Extra padding line eleven for realistic chunk byte budget estimation here.\n"
        "Extra padding line twelve for realistic chunk byte budget estimation here.\n");
    pin.query       = q_lo;
    pin.query_len   = strlen(q_lo);
    pin.hits        = &h_lo;
    pin.n_hits      = 1;
    pin.base_tokens = mock_count_toks(q_lo, strlen(q_lo), &mc);
    CHECK(tripi_recall_arbiter_evaluate_and_pack(str, &pin, &dec, &merged, &merged_len) == 0, "strict lo");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_LOW_UTILITY && merged == NULL,
          "cold-start strict skips weak non-exact-ID chunk as LOW_UTILITY (got %s util_c=%.1f)",
          tripi_recall_arbiter_reason_str(dec.reason),
          dec.tier_utility[TRIPI_RECALL_TIER_COMPACT]);

    tripi_recall_arbiter_destroy(str);
}

/* ============================================================================
 * 4. Visible Active Window Answer-Line Overlap (Case-Sensitive, Symbol-Safe, Bounded)
 * ============================================================================ */
static void test_visible_window_overlap_case_sensitive_and_bounded(void) {
    const char *q = "What is TRIPI_AUTH_WINDOW_SECONDS and how is window rollover handled?";
    const char *hit_txt =
        "[csrc/tripi_auth.h:L60-L65]\n"
        "#define TRIPI_AUTH_WINDOW_SECONDS 60.0\n"
        "if (now_sec - tenant->window_start_sec >= TRIPI_AUTH_WINDOW_SECONDS) { tenant->window_epoch++; }\n";
    TriPiRecallHit hit = make_hit(50, "csrc/tripi_auth.h", 60, 65, 6.2, hit_txt);

    /* (a) Bare symbol mention in visible window MUST yield 0.0 overlap & NEVER suppress! */
    const char *vis_bare =
        "User: Let's audit TRIPI_AUTH_WINDOW_SECONDS next.\n"
        "Assistant: Sure, I will inspect TRIPI_AUTH_WINDOW_SECONDS and rollover logic.\n";
    int m_lines = -1, t_lines = -1;
    double ov_bare = tripi_recall_arbiter_compute_visible_overlap(
        q, strlen(q), vis_bare, strlen(vis_bare), &hit, 1, &m_lines, &t_lines);
    CHECK(ov_bare == 0.0 && m_lines == 0 && t_lines == 2,
          "bare symbol mention must have 0.0 overlap (got %.3f matched=%d total=%d)",
          ov_bare, m_lines, t_lines);

    /* (b) Case-sensitive code distinction: lowercase text must NOT match uppercase macro/code */
    const char *vis_wrong_case =
        "#define tripi_auth_window_seconds 60.0\n"
        "if (now_sec - tenant->window_start_sec >= tripi_auth_window_seconds) { tenant->window_epoch++; }\n";
    double ov_case = tripi_recall_arbiter_compute_visible_overlap(
        q, strlen(q), vis_wrong_case, strlen(vis_wrong_case), &hit, 1, &m_lines, &t_lines);
    CHECK(ov_case == 0.0 && m_lines == 0,
          "case-different code lines must NOT count as overlap (got %.3f)", ov_case);

    /* (c) Exact verbatim answer lines present -> overlap == 1.0 -> suppressed! */
    const char *vis_exact =
        "Earlier we read csrc/tripi_auth.h:\n"
        "  #define TRIPI_AUTH_WINDOW_SECONDS   60.0  \n"
        "  if (now_sec - tenant->window_start_sec >= TRIPI_AUTH_WINDOW_SECONDS) { tenant->window_epoch++; }\n";
    double ov_exact = tripi_recall_arbiter_compute_visible_overlap(
        q, strlen(q), vis_exact, strlen(vis_exact), &hit, 1, &m_lines, &t_lines);
    CHECK(ov_exact >= 0.99 && m_lines == 2 && t_lines == 2,
          "exact answer lines in visible window must yield ~1.0 overlap (got %.3f)", ov_exact);

    TriPiRecallArbiterConfig cfg;
    tripi_recall_arbiter_config_default(&cfg);
    cfg.mode = TRIPI_RECALL_ARBITER_BALANCED;
    cfg.default_prefill_ms_per_tok = 0.25;
    TriPiRecallArbiter *arb = tripi_recall_arbiter_create(&cfg);
    MockTokCounter mc = { .base_overhead = 40, .bytes_per_tok = 3 };

    TriPiRecallArbiterPostInput pin = {0};
    pin.model_id           = "gemma-4-e2b";
    pin.query              = q;
    pin.query_len          = strlen(q);
    pin.visible_window     = vis_exact;
    pin.visible_window_len = strlen(vis_exact);
    pin.hits               = &hit;
    pin.n_hits             = 1;
    pin.tmax               = 2048;
    pin.effective_ctx      = 2048;
    pin.base_tokens        = mock_count_toks(q, strlen(q), &mc);
    pin.max_new            = 256;
    pin.measured_query_ms  = 6.0;
    pin.auto_triggered     = true;
    pin.count_toks_fn      = mock_count_toks;
    pin.count_ctx          = &mc;

    TriPiRecallArbiterDecision dec;
    char *merged = NULL;
    size_t merged_len = 0u;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "overlap skip");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_VISIBLE_OVERLAP &&
          dec.visible_overlap >= 0.99 && merged == NULL,
          "100%% answer-line overlap must skip with VISIBLE_OVERLAP");

    /* Bare symbol visible window injects normally! */
    pin.visible_window     = vis_bare;
    pin.visible_window_len = strlen(vis_bare);
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "bare inject");
    CHECK(dec.injected && dec.visible_overlap == 0.0 && merged != NULL,
          "bare symbol mention in visible window must still inject");
    free(merged); merged = NULL;

    /* (d) Configurable tuning threshold: 50% overlap (1 of 2 lines) passes 0.80, skips at 0.45 */
    const char *vis_half = "#define TRIPI_AUTH_WINDOW_SECONDS 60.0\n";
    pin.visible_window     = vis_half;
    pin.visible_window_len = strlen(vis_half);
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "half @0.80");
    CHECK(dec.injected && fabs(dec.visible_overlap - 0.5) < 1e-6 && merged != NULL,
          "50%% overlap passes default 0.80 threshold");
    free(merged); merged = NULL;

    TriPiRecallArbiterConfig tcfg = cfg;
    tcfg.visible_overlap_threshold = 0.45;
    TriPiRecallArbiter *arb_tight = tripi_recall_arbiter_create(&tcfg);
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb_tight, &pin, &dec, &merged, &merged_len) == 0, "half @0.45");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_VISIBLE_OVERLAP && merged == NULL,
          "50%% overlap skips when configurable threshold is 0.45");
    tripi_recall_arbiter_destroy(arb_tight);

    /* Explicit override injects even when visible_overlap == 1.0 */
    pin.visible_window      = vis_exact;
    pin.visible_window_len  = strlen(vis_exact);
    pin.use_recall_explicit = true;
    pin.use_recall          = true;
    pin.auto_triggered      = false;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "override overlap");
    CHECK(dec.injected && dec.visible_overlap >= 0.99 && merged != NULL,
          "explicit use_recall=true overrides visible overlap");
    free(merged); merged = NULL;

    /* (e) Bounded work on huge >140 KiB visible window (tail window contains answer lines) */
    size_t big_sz = 145000u;
    char *big_vis = (char *)malloc(big_sz + 256u);
    CHECK(big_vis != NULL, "alloc huge visible window");
    if (big_vis) {
        size_t pos = 0u;
        while (pos + 64u < big_sz) {
            int n = snprintf(big_vis + pos, 64u, "filler_context_line_%06zu unrelated_payload_data\n", pos);
            if (n <= 0) break;
            pos += (size_t)n;
        }
        size_t tail_len = strlen(vis_exact);
        memcpy(big_vis + pos, vis_exact, tail_len + 1u);
        pos += tail_len;
        double ov_big = tripi_recall_arbiter_compute_visible_overlap(
            q, strlen(q), big_vis, pos, &hit, 1, &m_lines, &t_lines);
        CHECK(ov_big >= 0.99, "bounded tail scan of 145 KiB visible window finds recent answer lines (got %.3f)", ov_big);
        free(big_vis);
    }

    tripi_recall_arbiter_destroy(arb);
}

/* ============================================================================
 * 5. All 4 Budget Tiers, EWMA, Sunk-Search Invariant, Prefix Reuse & UTF-8/Token Caps
 * ============================================================================ */
static void test_four_tiers_ewma_sunk_search_and_utf8_exact_caps(void) {
    /* Build 4 rich multi-doc hits (~3800 chars total) with multibyte UTF-8 (emoji + CJK) */
    char hbuf[4][1024];
    for (int i = 0; i < 4; i++) {
        snprintf(hbuf[i], sizeof(hbuf[i]),
            "[csrc/mod_%d.c:L10-L35]\n"
            "/* Module %d kernel path 🚀 测试数据%d */\n"
            "int tripi_tier_kernel_%d(int n, float *dst) {\n"
            "    /* Unique architectural evidence block #%d explaining A720/NPU dispatch split=%d */\n"
            "    int acc_%d = 0;\n"
            "    for (int k = 0; k < n; k++) { acc_%d += (k * %d) ^ 0x5A; dst[k] = (float)acc_%d; }\n"
            "    /* Second evidence paragraph #%d: checkpoint_boundary=%d headroom=64 valid_utf8=🚀中文 */\n"
            "    /* Third evidence paragraph #%d: ring_window=2048 sinks=64 kv_type=q8_0 group=32 */\n"
            "    /* Fourth evidence paragraph #%d: verify_token_cap_exact_recount_delta_%d */\n"
            "    return acc_%d;\n"
            "}\n",
            i, i, i, i, i, i + 2, i, i, i + 3, i, i, i * 16, i, i, i, i);
    }
    TriPiRecallHit hits[4];
    for (int i = 0; i < 4; i++) {
        char doc[32];
        snprintf(doc, sizeof(doc), "csrc/mod_%d.c", i);
        hits[i] = make_hit(100 + i, doc, 10, 35, 7.5 - 0.8 * (double)i, hbuf[i]);
    }
    const char *q = "Explain tripi_tier_kernel_0 through tripi_tier_kernel_3 dispatch details";
    MockTokCounter mc = { .base_overhead = 50, .bytes_per_tok = 3 };
    int32_t base_toks = mock_count_toks(q, strlen(q), &mc);

    /* (a) SUNK SEARCH COST INVARIANT: changing measured_query_ms from 1 ms to 4000 ms
     *     MUST NOT change post-search tier utilities or chosen tier! */
    TriPiRecallArbiterConfig cfg;
    tripi_recall_arbiter_config_default(&cfg);
    cfg.mode = TRIPI_RECALL_ARBITER_BALANCED;
    cfg.default_prefill_ms_per_tok = 0.50;

    TriPiRecallArbiter *a_fast_q = tripi_recall_arbiter_create(&cfg);
    TriPiRecallArbiter *a_slow_q = tripi_recall_arbiter_create(&cfg);

    TriPiRecallArbiterPostInput pin = {0};
    pin.model_id             = "smolswarm-9b";
    pin.query                = q;
    pin.query_len            = strlen(q);
    pin.hits                 = hits;
    pin.n_hits               = 4;
    pin.tmax                 = 4096;
    pin.effective_ctx        = 4096;
    pin.base_tokens          = base_toks;
    pin.max_new              = 256;
    pin.stable_prefix_tokens = 128;
    pin.prefix_reuse_prob    = 0.85;
    pin.auto_triggered       = true;
    pin.count_toks_fn        = mock_count_toks;
    pin.count_ctx            = &mc;

    TriPiRecallArbiterDecision d_fast, d_slow;
    char *m1 = NULL, *m2 = NULL;
    size_t ml1 = 0u, ml2 = 0u;
    pin.measured_query_ms = 1.0;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(a_fast_q, &pin, &d_fast, &m1, &ml1) == 0, "sunk fast");
    pin.measured_query_ms = 4000.0;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(a_slow_q, &pin, &d_slow, &m2, &ml2) == 0, "sunk slow");

    CHECK(d_fast.chosen_tier == d_slow.chosen_tier && d_fast.reason == d_slow.reason,
          "sunk search cost must NOT alter chosen tier (%s vs %s)",
          tripi_recall_budget_tier_name(d_fast.chosen_tier),
          tripi_recall_budget_tier_name(d_slow.chosen_tier));
    for (int t = 0; t < TRIPI_RECALL_TIER_COUNT; t++) {
        CHECK(fabs(d_fast.tier_utility[t] - d_slow.tier_utility[t]) < 1e-9 &&
              fabs(d_fast.tier_cost_ms[t] - d_slow.tier_cost_ms[t]) < 1e-9,
              "sunk search cost must NOT alter tier %d utility/cost", t);
    }
    /* Yet query EWMA MUST learn from measured_query_ms for future predicted_query_ms! */
    double qew_fast = 0.0, qew_slow = 0.0;
    tripi_recall_arbiter_get_model_ewma(a_fast_q, "smolswarm-9b", NULL, &qew_fast, NULL);
    tripi_recall_arbiter_get_model_ewma(a_slow_q, "smolswarm-9b", NULL, &qew_slow, NULL);
    CHECK(qew_slow > qew_fast * 100.0, "measured query latency updates future EWMA (%.1f vs %.1f)", qew_slow, qew_fast);
    free(m1); free(m2);
    tripi_recall_arbiter_destroy(a_fast_q);
    tripi_recall_arbiter_destroy(a_slow_q);

    /* (b) Exercise ALL 4 tiers via per-model prefill EWMA */
    TriPiRecallArbiter *arb = tripi_recall_arbiter_create(&cfg);
    TriPiRecallArbiterDecision dec;
    char *merged = NULL;
    size_t merged_len = 0u;

    /* Tier 0: SKIP (LOW_UTILITY) on slow model (12.0 ms/tok prefill EWMA) */
    tripi_recall_arbiter_observe_prefill(arb, "slow-model", 100, 1200.0);
    pin.model_id          = "slow-model";
    pin.hits              = &hits[0];
    pin.n_hits            = 1;
    pin.measured_query_ms = 10.0;
    TriPiRecallHit mod_hit = hits[0];
    mod_hit.relevance_score = 2.6;
    pin.hits = &mod_hit;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "tier skip");
    CHECK(!dec.injected && dec.chosen_tier == TRIPI_RECALL_TIER_SKIP &&
          dec.reason == TRIPI_RECALL_REASON_LOW_UTILITY && merged == NULL,
          "slow prefill EWMA selects SKIP / LOW_UTILITY (got tier=%s reason=%s util_c=%.1f)",
          tripi_recall_budget_tier_name(dec.chosen_tier),
          tripi_recall_arbiter_reason_str(dec.reason),
          dec.tier_utility[TRIPI_RECALL_TIER_COMPACT]);

    /* Tier 1: COMPACT (<= 256 extra tokens) on medium-cost model with 4 hits */
    tripi_recall_arbiter_observe_prefill(arb, "compact-model", 100, 220.0); /* 2.2 ms/tok */
    pin.model_id = "compact-model";
    pin.hits     = hits;
    pin.n_hits   = 4;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "tier compact");
    CHECK(dec.injected && dec.chosen_tier == TRIPI_RECALL_TIER_COMPACT &&
          dec.reason == TRIPI_RECALL_REASON_INJECT_COMPACT &&
          dec.actual_injected_tokens > 0 && dec.actual_injected_tokens <= 256 &&
          merged != NULL && is_valid_utf8(merged, merged_len),
          "2.2 ms/tok selects COMPACT <=256 toks & valid UTF-8 (got tier=%s toks=%d)",
          tripi_recall_budget_tier_name(dec.chosen_tier), (int)dec.actual_injected_tokens);
    if (merged) {
        int32_t exact_final = mock_count_toks(merged, merged_len, &mc);
        CHECK(exact_final - base_toks == dec.actual_injected_tokens &&
              exact_final <= base_toks + 256 && exact_final <= dec.max_prompt_tokens,
              "exact compact token cap verified (%d - %d = %d)",
              exact_final, base_toks, dec.actual_injected_tokens);
        free(merged); merged = NULL;
    }

    /* Tier 2: MEDIUM (<= 512 extra tokens) when top 2 hits are high-signal (~1.3 KiB)
     * and hits 2..3 are lower-scoring tail hits that don't justify FULL prefill cost */
    TriPiRecallHit med_hits[4] = { hits[0], hits[1], hits[2], hits[3] };
    med_hits[0].relevance_score = 7.2;
    med_hits[1].relevance_score = 6.0;
    med_hits[2].relevance_score = 2.6;
    med_hits[3].relevance_score = 2.5;
    tripi_recall_arbiter_observe_prefill(arb, "medium-model", 100, 125.0); /* 1.25 ms/tok */
    pin.model_id = "medium-model";
    pin.hits     = med_hits;
    pin.n_hits   = 4;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "tier medium");
    CHECK(dec.injected && dec.chosen_tier == TRIPI_RECALL_TIER_MEDIUM &&
          dec.reason == TRIPI_RECALL_REASON_INJECT_MEDIUM &&
          dec.actual_injected_tokens > 0 && dec.actual_injected_tokens <= 512 &&
          merged != NULL && is_valid_utf8(merged, merged_len),
          "1.25 ms/tok with 2 strong + 2 weak hits selects MEDIUM <=512 toks & valid UTF-8 (got tier=%s toks=%d)",
          tripi_recall_budget_tier_name(dec.chosen_tier), (int)dec.actual_injected_tokens);
    if (merged) {
        int32_t exact_final = mock_count_toks(merged, merged_len, &mc);
        CHECK(exact_final - base_toks == dec.actual_injected_tokens &&
              exact_final <= base_toks + 512 && exact_final <= dec.max_prompt_tokens,
              "exact medium token cap verified");
        free(merged); merged = NULL;
    }

    /* Tier 3: FULL on fast-prefill model */
    tripi_recall_arbiter_observe_prefill(arb, "fast-model", 100, 8.0); /* 0.08 ms/tok */
    pin.model_id = "fast-model";
    pin.hits     = hits;
    pin.n_hits   = 4;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "tier full");
    CHECK(dec.injected && dec.chosen_tier == TRIPI_RECALL_TIER_FULL &&
          dec.reason == TRIPI_RECALL_REASON_INJECT_FULL &&
          dec.actual_injected_tokens > 0 && merged != NULL && is_valid_utf8(merged, merged_len),
          "0.08 ms/tok selects FULL (got tier=%s toks=%d)",
          tripi_recall_budget_tier_name(dec.chosen_tier), (int)dec.actual_injected_tokens);
    free(merged); merged = NULL;

    /* Explicit recall_budget_mode="compact" / "medium" / "full" enforce exact tier caps */
    pin.budget_mode_explicit = true;
    pin.budget_mode          = TRIPI_RECALL_BUDGET_COMPACT;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "explicit compact");
    CHECK(dec.injected && dec.chosen_tier == TRIPI_RECALL_TIER_COMPACT &&
          dec.actual_injected_tokens <= 256 && merged != NULL && is_valid_utf8(merged, merged_len),
          "explicit compact caps <= 256 toks");
    free(merged); merged = NULL;

    pin.budget_mode = TRIPI_RECALL_BUDGET_MEDIUM;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "explicit medium");
    CHECK(dec.injected && dec.chosen_tier == TRIPI_RECALL_TIER_MEDIUM &&
          dec.actual_injected_tokens <= 512 && merged != NULL && is_valid_utf8(merged, merged_len),
          "explicit medium caps <= 512 toks");
    free(merged); merged = NULL;

    pin.budget_mode = TRIPI_RECALL_BUDGET_FULL;
    pin.model_id    = "slow-model";
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "explicit full");
    CHECK(dec.injected && dec.chosen_tier == TRIPI_RECALL_TIER_FULL &&
          dec.reason == TRIPI_RECALL_REASON_EXPLICIT_OVERRIDE && merged != NULL,
          "explicit recall_budget_mode=full forces FULL even on slow model");
    free(merged); merged = NULL;
    pin.budget_mode_explicit = false;
    pin.budget_mode          = TRIPI_RECALL_BUDGET_AUTO;

    /* Prefix reuse probability affects marginal prefill cost monotonically */
    pin.model_id          = "compact-model";
    pin.prefix_reuse_prob = 0.0;
    TriPiRecallArbiterDecision d_cold, d_warm;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &d_cold, &merged, &merged_len) == 0, "cold pfx");
    free(merged); merged = NULL;
    pin.prefix_reuse_prob = 1.0;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &d_warm, &merged, &merged_len) == 0, "warm pfx");
    free(merged); merged = NULL;
    CHECK(d_warm.tier_cost_ms[TRIPI_RECALL_TIER_COMPACT] > d_cold.tier_cost_ms[TRIPI_RECALL_TIER_COMPACT],
          "prefix reuse probability scales marginal prefill cost cleanly");

    /* Edge cases: no hits, zero budget (NO_BUDGET), and pack failure (PACK_FAILED) */
    pin.n_hits = 0;
    pin.hits   = NULL;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "no hits");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_NO_HITS && dec.false_skip_tracked && merged == NULL,
          "no hits returns NO_HITS");

    pin.hits        = hits;
    pin.n_hits      = 4;
    pin.tmax        = 128;
    pin.effective_ctx = 128;
    pin.base_tokens = 120;
    pin.max_new     = 64;
    pin.budget_mode_explicit = true;
    pin.budget_mode          = TRIPI_RECALL_BUDGET_FULL; /* even explicit full respects hard context limit! */
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "no budget");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_NO_BUDGET && merged == NULL,
          "hard context limit overrides recall_budget_mode=full with NO_BUDGET");

    pin.tmax           = 4096;
    pin.effective_ctx  = 4096;
    pin.base_tokens    = base_toks;
    pin.max_new        = 256;
    mc.force_overflow  = true;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec, &merged, &merged_len) == 0, "pack fail");
    CHECK(!dec.injected && dec.reason == TRIPI_RECALL_REASON_PACK_FAILED && merged == NULL,
          "recount overflow returns PACK_FAILED");
    mc.force_overflow = false;

    tripi_recall_arbiter_destroy(arb);
}

/* ============================================================================
 * 6. Bad Timings, False-Skip Tracking, H3 Metrics, Prometheus & TSan Stress
 * ============================================================================ */
typedef struct {
    TriPiRecallArbiter *arb;
    TriPiMetrics       *metrics;
    int                 tid;
} StressArg;

static void *stress_worker(void *p) {
    StressArg *a = (StressArg *)p;
    MockTokCounter mc = { .base_overhead = 24, .bytes_per_tok = 3 };
    const char *hit_s = "[csrc/worker.c:L1-L6]\nint worker_fn(int x) { return x + 42; }\n";
    TriPiRecallHit hit = make_hit(700 + a->tid, "csrc/worker.c", 1, 6, 5.2, hit_s);

    for (int i = 0; i < 120; i++) {
        char mid[32];
        /* Cycle through 40 model names to test bounded 32-slot EWMA table under contention */
        snprintf(mid, sizeof(mid), "model_%02d", (a->tid * 7 + i) % 40);

        TriPiRecallArbiterPreInput pre = {0};
        pre.model_id       = mid;
        pre.auto_triggered = true;
        TriPiRecallArbiterDecision dec;

        if ((i & 3) == 0) {
            pre.query     = "thanks!";
            pre.query_len = 7u;
            bool go = tripi_recall_arbiter_pre_check(a->arb, &pre, &dec);
            if (!go) {
                tripi_recall_arbiter_record_metrics(a->metrics, &dec);
                if ((i % 20) == 0) tripi_recall_arbiter_record_false_skip(a->arb, &dec);
            }
        } else {
            pre.query     = "where is worker_fn defined?";
            pre.query_len = strlen(pre.query);
            if (tripi_recall_arbiter_pre_check(a->arb, &pre, &dec)) {
                TriPiRecallArbiterPostInput pin = {0};
                pin.model_id          = mid;
                pin.query             = pre.query;
                pin.query_len         = pre.query_len;
                pin.hits              = &hit;
                pin.n_hits            = 1;
                pin.tmax              = 2048;
                pin.effective_ctx     = 2048;
                pin.base_tokens       = 40;
                pin.max_new           = 128;
                pin.measured_query_ms = 4.0 + (double)(i % 10);
                pin.auto_triggered    = true;
                pin.count_toks_fn     = mock_count_toks;
                pin.count_ctx         = &mc;
                char *merged = NULL;
                size_t mlen = 0u;
                (void)tripi_recall_arbiter_evaluate_and_pack(a->arb, &pin, &dec, &merged, &mlen);
                tripi_recall_arbiter_record_metrics(a->metrics, &dec);
                free(merged);
            }
        }

        tripi_recall_arbiter_observe_prefill(a->arb, mid, 64, 16.0 + (double)(i % 5));
        tripi_recall_arbiter_observe_query(a->arb, mid, 3.0 + (double)(i % 4));

        if ((i % 30) == 0) {
            TriPiRecallArbiterStats snap;
            tripi_recall_arbiter_snapshot(a->arb, &snap);
            char pbuf[4096];
            (void)tripi_recall_arbiter_format_prometheus(&snap, pbuf, sizeof(pbuf));
        }
    }
    return NULL;
}

static void test_bad_timings_false_skip_metrics_prometheus_and_tsan(void) {
    TriPiRecallArbiterConfig cfg;
    tripi_recall_arbiter_config_default(&cfg);
    cfg.mode = TRIPI_RECALL_ARBITER_BALANCED;
    cfg.default_prefill_ms_per_tok = 0.5;
    TriPiRecallArbiter *arb = tripi_recall_arbiter_create(&cfg);
    TriPiMetrics *metrics = tripi_metrics_create(NULL);
    CHECK(arb != NULL && metrics != NULL, "create arbiter & H3 metrics");

    /* (a) Bad timing hygiene: NaN, +Inf, -Inf, negative, 0 tokens, extreme */
    tripi_recall_arbiter_observe_prefill(arb, "m1", 0, 10.0);
    tripi_recall_arbiter_observe_prefill(arb, "m1", 100, -5.0);
    tripi_recall_arbiter_observe_prefill(arb, "m1", 100, NAN);
    tripi_recall_arbiter_observe_prefill(arb, "m1", 100, INFINITY);
    tripi_recall_arbiter_observe_prefill(arb, "m1", 100, 1e9);
    tripi_recall_arbiter_observe_query(arb, "m1", -1.0);
    tripi_recall_arbiter_observe_query(arb, "m1", NAN);
    tripi_recall_arbiter_observe_query(arb, "m1", -INFINITY);
    tripi_recall_arbiter_observe_query(arb, "m1", 1e8);

    double pf = 0.0, qm = 0.0, pk = 0.0;
    tripi_recall_arbiter_get_model_ewma(arb, "m1", &pf, &qm, &pk);
    CHECK(isfinite(pf) && pf == 0.5 && isfinite(qm) && qm == 15.0 && isfinite(pk),
          "bad timings must NEVER corrupt EWMA (got pf=%.3f qm=%.3f)", pf, qm);

    TriPiRecallArbiterStats st;
    tripi_recall_arbiter_snapshot(arb, &st);
    CHECK(st.bad_timing_observations_total == 9u,
          "expected 9 bad timing observations counted (got %llu)",
          (unsigned long long)st.bad_timing_observations_total);

    /* (b) Pre-search skip + post-search inject + post-search skip -> H3 metrics + false-skip tracking */
    TriPiRecallArbiterPreInput pre = {0};
    pre.model_id       = "m1";
    pre.query          = "thanks!";
    pre.query_len      = 7u;
    pre.auto_triggered = true;
    TriPiRecallArbiterDecision dec_pre;
    CHECK(tripi_recall_arbiter_pre_check(arb, &pre, &dec_pre) == false, "pre skip");
    tripi_recall_arbiter_record_metrics(metrics, &dec_pre);
    tripi_recall_arbiter_record_false_skip(arb, &dec_pre);

    MockTokCounter mc = { .base_overhead = 20, .bytes_per_tok = 3 };
    const char *q_hit = "find tripi_arbiter_symbol";
    const char *t_hit = "[csrc/sym.c:L1-L4]\nint tripi_arbiter_symbol = 123;\n";
    TriPiRecallHit hit = make_hit(90, "csrc/sym.c", 1, 4, 6.0, t_hit);

    TriPiRecallArbiterPostInput pin = {0};
    pin.model_id          = "m1";
    pin.query             = q_hit;
    pin.query_len         = strlen(q_hit);
    pin.hits              = &hit;
    pin.n_hits            = 1;
    pin.tmax              = 2048;
    pin.effective_ctx     = 2048;
    pin.base_tokens       = mock_count_toks(q_hit, strlen(q_hit), &mc);
    pin.max_new           = 256;
    pin.measured_query_ms = 12.5;
    pin.auto_triggered    = true;
    pin.count_toks_fn     = mock_count_toks;
    pin.count_ctx         = &mc;

    TriPiRecallArbiterDecision dec_inj;
    char *merged = NULL;
    size_t mlen = 0u;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec_inj, &merged, &mlen) == 0 && dec_inj.injected,
          "post inject");
    tripi_recall_arbiter_record_metrics(metrics, &dec_inj);
    free(merged); merged = NULL;

    /* Post-search skip (no hits) + false-skip tracking */
    pin.hits   = NULL;
    pin.n_hits = 0;
    TriPiRecallArbiterDecision dec_post_skip;
    CHECK(tripi_recall_arbiter_evaluate_and_pack(arb, &pin, &dec_post_skip, &merged, &mlen) == 0 &&
          !dec_post_skip.injected, "post skip");
    tripi_recall_arbiter_record_metrics(metrics, &dec_post_skip);
    tripi_recall_arbiter_record_false_skip(arb, &dec_post_skip);

    /* Verify exact H3 metrics counters — CRITICAL: ZERO double-counting of recall_injected_tokens_total! */
    TriPiMetricsSnapshot msnap;
    tripi_metrics_snapshot(metrics, &msnap);
    CHECK(msnap.recall_queries_total == 2u, "2 store queries (pre-skip did NOT search)");
    CHECK(msnap.recall_hits_total == 1u && msnap.recall_misses_total == 1u, "1 hit, 1 miss");
    CHECK(msnap.recall_auto_injects_total == 1u, "1 auto inject");
    CHECK(msnap.recall_skipped_total == 2u, "2 skipped (1 pre-search + 1 post-search)");
    CHECK(msnap.hist_recall_query.count == 2u, "2 query duration histogram samples");
    CHECK(msnap.recall_injected_tokens_total == (uint64_t)dec_inj.actual_injected_tokens,
          "EXACTLY ONCE recall_injected_tokens_total (got %llu expected %d)",
          (unsigned long long)msnap.recall_injected_tokens_total,
          (int)dec_inj.actual_injected_tokens);

    /* Verify false-skip pre vs post counters */
    tripi_recall_arbiter_snapshot(arb, &st);
    CHECK(st.false_skips_total == 2u &&
          st.false_skips_pre_search_total == 1u &&
          st.false_skips_post_search_total == 1u,
          "false-skip tracking covers both pre-search (no search) and post-search skips");

    /* (c) Prometheus formatter & exact snprintf overflow semantics */
    size_t req_len = tripi_recall_arbiter_format_prometheus(&st, NULL, 0u);
    CHECK(req_len > 200u, "prometheus output non-empty (%zu bytes)", req_len);
    char small[32];
    size_t small_ret = tripi_recall_arbiter_format_prometheus(&st, small, sizeof(small));
    CHECK(small_ret == req_len && small[sizeof(small) - 1u] == '\0',
          "exact snprintf overflow semantics on small buffer");
    char *full = (char *)malloc(req_len + 1u);
    CHECK(full != NULL, "alloc prom buf");
    if (full) {
        size_t got = tripi_recall_arbiter_format_prometheus(&st, full, req_len + 1u);
        CHECK(got == req_len && strlen(full) == req_len, "exact full prom write");
        CHECK(strstr(full, "tripi_recall_arbiter_decisions_total{reason=\"pre_skip_ack\"} 1") != NULL,
              "prom contains pre_skip_ack=1");
        CHECK(strstr(full, "tripi_recall_arbiter_false_skips_total{phase=\"pre_search\"} 1") != NULL,
              "prom contains false_skips pre_search=1");
        CHECK(strstr(full, "tripi_recall_arbiter_false_skips_total{phase=\"post_search\"} 1") != NULL,
              "prom contains false_skips post_search=1");
        CHECK(strstr(full, "tripi_recall_arbiter_tier_total{tier=\"skip\"} 2") != NULL,
              "prom contains tier skip=2");
        free(full);
    }

    /* (d) Multithreaded TSan concurrency stress (6 threads x 120 ops across 40 models) */
    pthread_t th[6];
    StressArg args[6];
    for (int t = 0; t < 6; t++) {
        args[t].arb     = arb;
        args[t].metrics = metrics;
        args[t].tid     = t;
        CHECK(pthread_create(&th[t], NULL, stress_worker, &args[t]) == 0, "spawn worker %d", t);
    }
    for (int t = 0; t < 6; t++) {
        pthread_join(th[t], NULL);
    }

    tripi_recall_arbiter_snapshot(arb, &st);
    CHECK(st.decisions_total == 3u + 6u * 120u,
          "all 723 concurrent decisions accounted for (got %llu)",
          (unsigned long long)st.decisions_total);
    CHECK(st.pre_skips_total == 1u + 6u * 30u,
          "all 181 pre-skips accounted for (got %llu)",
          (unsigned long long)st.pre_skips_total);

    tripi_metrics_destroy(metrics);
    tripi_recall_arbiter_destroy(arb);
}

int main(void) {
    printf("=== TriPi R1 Cost-Aware Recall Arbiter Unit Suite ===\n");
    test_enum_parsers_and_off_mode();
    printf("  [PASS] (1) enum parsers & legacy arbiter=off parity\n");
    test_pre_search_fast_skip_and_protection();
    printf("  [PASS] (2) pre-search fast skip vs protected signals, non-English & explicit overrides\n");
    test_post_search_floors_margins_ident_diversity();
    printf("  [PASS] (3) post-search floors (2.5/3.5), noisy margins, case-sensitive idents & diversity\n");
    test_strict_cold_start_calibration();
    printf("  [PASS] (3b) cold-start strict calibration (exact-ID injects, weak skips LOW_UTILITY)\n");
    test_visible_window_overlap_case_sensitive_and_bounded();
    printf("  [PASS] (4) bounded case-sensitive visible-window answer-line overlap & symbol safety\n");
    test_four_tiers_ewma_sunk_search_and_utf8_exact_caps();
    printf("  [PASS] (5) 4 budget tiers, EWMA, sunk-search invariant, prefix reuse & UTF-8/token caps\n");
    test_bad_timings_false_skip_metrics_prometheus_and_tsan();
    printf("  [PASS] (6) bad-timing hygiene, false-skip tracking, H3 metrics, Prometheus & TSan stress\n");

    if (g_fail > 0) {
        fprintf(stderr, "FAILED: %d failed, %d passed\n", g_fail, g_pass);
        return 1;
    }
    printf("ALL PASS (test_recall_arbiter_unit: %d assertions across 6 groups)\n", g_pass);
    return 0;
}
