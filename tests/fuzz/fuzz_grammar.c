/*
 * fuzz_grammar.c - Fuzz target for tripi_grammar (E5 constrained decoding):
 *                  exercises JSON Schema (strict & non-strict), GBNF, and Regex
 *                  compilation, stop validation, vocab masking, bounded mask
 *                  caching, clone/restore rollback, and incremental byte stepping.
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_grammar.c csrc/tripi_grammar.c csrc/tripi_json.c -lm
 */
#define _GNU_SOURCE

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "tripi_grammar.h"

#define FUZZ_GRAMMAR_MAX_BYTES (32u * 1024u)

static TriPiGrammarVocab *make_fuzz_vocab(void) {
    static const TriPiGrammarTokenInfo toks[] = {
        { "<eos>",         5u, true,  true  },
        { "<pad>",         5u, false, true  },
        { "{",             1u, false, false },
        { "}",             1u, false, false },
        { "[",             1u, false, false },
        { "]",             1u, false, false },
        { "\"",            1u, false, false },
        { ":",             1u, false, false },
        { ",",             1u, false, false },
        { " ",             1u, false, false },
        { "a",             1u, false, false },
        { "0",             1u, false, false },
        { "1",             1u, false, false },
        { "true",          4u, false, false },
        { "false",         5u, false, false },
        { "null",          4u, false, false },
        { "\\\"",          2u, false, false },
        { "\\u00",         4u, false, false },
        { "41\"",          3u, false, false },
        { "\xF0\x9F",      2u, false, false },
        { "\x98\x80",      2u, false, false },
        { "\xC3\xA9",      2u, false, false },
        { "\xE4\xB8\xAD",  3u, false, false },
        { "{\"a\":1}",     7u, false, false },
    };
    return tripi_grammar_vocab_create(toks, (int32_t)(sizeof(toks) / sizeof(toks[0])), 0xF022ULL);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size < 2u || size > FUZZ_GRAMMAR_MAX_BYTES) return 0;

    uint8_t mode = data[0] & 3u;
    const uint8_t *payload = data + 1u;
    size_t payload_len = size - 1u;

    /* Split payload into spec + step_bytes at first NUL, or 3/4 split */
    const uint8_t *sep = (const uint8_t *)memchr(payload, 0, payload_len);
    const char *spec = (const char *)payload;
    size_t spec_len = 0u;
    const char *step_bytes = NULL;
    size_t step_len = 0u;

    if (sep) {
        spec_len   = (size_t)(sep - payload);
        step_bytes = (const char *)(sep + 1u);
        step_len   = payload_len - spec_len - 1u;
    } else {
        spec_len   = (payload_len * 3u) / 4u;
        if (spec_len == 0u) spec_len = payload_len;
        step_bytes = (const char *)(payload + spec_len);
        step_len   = payload_len - spec_len;
    }
    if (step_len > 256u) step_len = 256u;

    TriPiGrammarLimits lim;
    tripi_grammar_limits_default(&lim);
    lim.max_spec_bytes    = 16384u;
    lim.max_rules         = 512u;
    lim.max_nodes         = 8192u;
    lim.max_stack_depth   = 32u;
    lim.max_active_states = 64u;
    lim.max_mask_cache    = 8u;
    lim.max_compile_ops   = 40000u;
    lim.max_repeat        = 32u;
    lim.max_schema_depth  = 16u;
    lim.strict            = (mode != 1u);

    TriPiConstraintKind kind = TRIPI_CONSTRAINT_JSON_SCHEMA;
    if (mode == 2u) kind = TRIPI_CONSTRAINT_GBNF;
    else if (mode == 3u) kind = TRIPI_CONSTRAINT_REGEX;

    char err[128] = {0};
    TriPiGrammarStatus st = TRIPI_GRAMMAR_OK;
    TriPiGrammar *g = tripi_grammar_compile(kind, spec, spec_len, &lim, &st, err, sizeof(err));
    if (!g) return 0;

    TriPiGrammarInfo info;
    tripi_grammar_info(g, &info);

    const char *stops[2] = { "<|im_end|>", "}" };
    (void)tripi_grammar_validate_stops(g, stops, 1u, err, sizeof(err));
    (void)tripi_grammar_validate_stops(g, stops, 2u, err, sizeof(err));

    TriPiGrammarVocab *vocab = make_fuzz_vocab();
    TriPiGrammarState *gs    = tripi_grammar_state_create(g);
    if (gs && vocab) {
        TriPiGrammarState *snap = tripi_grammar_state_clone(gs);

        uint64_t mask[2] = {0};
        int32_t n_allowed = 0;
        (void)tripi_grammar_compute_vocab_mask(gs, vocab, mask, 2u, &n_allowed);

        TriPiGrammarAllowCtx ctx;
        if (tripi_grammar_allow_ctx_prepare(&ctx, gs, vocab) == TRIPI_GRAMMAR_OK) {
            int32_t V = tripi_grammar_vocab_size(vocab);
            for (int32_t tid = 0; tid < V; tid++) {
                (void)tripi_grammar_allow_token(tid, &ctx);
            }
        }

        /* Incremental stepping over fuzz-supplied bytes */
        for (size_t i = 0u; i < step_len && !tripi_grammar_state_is_dead(gs); ) {
            size_t chunk = ((i & 3u) == 0u && i + 2u <= step_len) ? 2u : 1u;
            TriPiGrammarStatus arc = tripi_grammar_state_advance_bytes(gs, step_bytes + i, chunk);
            (void)tripi_grammar_can_accept_eos(gs);
            (void)tripi_grammar_state_is_complete(gs);
            (void)tripi_grammar_state_is_finished(gs);
            if (arc != TRIPI_GRAMMAR_OK) break;
            if ((i & 7u) == 0u) {
                (void)tripi_grammar_compute_vocab_mask(gs, vocab, mask, 2u, &n_allowed);
            }
            i += chunk;
        }
        (void)tripi_grammar_state_finish(gs, tripi_grammar_can_accept_eos(gs));
        (void)tripi_grammar_state_finish(gs, false);

        if (snap) {
            (void)tripi_grammar_state_restore(gs, snap);
            (void)tripi_grammar_compute_vocab_mask(gs, vocab, mask, 2u, &n_allowed);
            /* Try advancing on first allowed token if any */
            int32_t V = tripi_grammar_vocab_size(vocab);
            for (int32_t tid = 0; tid < V; tid++) {
                if (tripi_grammar_mask_test(mask, tid)) {
                    (void)tripi_grammar_state_advance_token(gs, vocab, tid);
                    break;
                }
            }
            tripi_grammar_state_destroy(snap);
        }

        TriPiGrammarStateStats stats;
        tripi_grammar_state_stats(gs, &stats);
    }

    tripi_grammar_state_destroy(gs);
    tripi_grammar_vocab_destroy(vocab);
    tripi_grammar_destroy(g);
    return 0;
}
