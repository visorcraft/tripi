/*
 * tripi_grammar.h - Bounded incremental byte-level constrained decoding engine (E5)
 *                   compiling JSON Schema, GBNF, and Regex subsets to a shared
 *                   immutable pushdown grammar IR with exact RFC-3629 UTF-8 tracking,
 *                   JSON string escapes, special/EOS handling, stop validation,
 *                   E4 TriPiSamplerAllowFn masking, bounded per-state mask caching,
 *                   and per-choice snapshot/rollback state lifecycle.
 *
 * Pure C11 library: zero abort()/exit(), zero global mutable state.
 * TriPiGrammar and TriPiGrammarVocab are immutable once constructed and may be
 * shared concurrently across threads without locking. TriPiGrammarState is a
 * lightweight per-choice instance (cloned cleanly for speculative verify/rollback).
 */
#ifndef TRIPI_GRAMMAR_H
#define TRIPI_GRAMMAR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_json.h"
#include "tripi_req_opts.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Status & Error Codes
 * ============================================================================ */

typedef enum {
    TRIPI_GRAMMAR_OK                  =   0, /* Success / valid transition / complete output */
    TRIPI_GRAMMAR_INCOMPLETE          =   1, /* Generation exhausted budget before accepting EOS */
    TRIPI_GRAMMAR_ERR_INVALID_ARG     =  -1, /* NULL pointer or invalid API argument */
    TRIPI_GRAMMAR_ERR_INVALID_SYNTAX  =  -2, /* Malformed JSON Schema JSON, GBNF, or Regex */
    TRIPI_GRAMMAR_ERR_UNSUPPORTED     =  -3, /* Explicitly rejected unsupported construct/keyword */
    TRIPI_GRAMMAR_ERR_SCHEMA_CYCLE    =  -4, /* Recursive JSON Schema $ref cycle detected */
    TRIPI_GRAMMAR_ERR_CYCLE           =  -5, /* Indirect left-recursive or epsilon-cyclic grammar */
    TRIPI_GRAMMAR_ERR_IMPOSSIBLE      =  -6, /* Unsatisfiable grammar or dead continuation */
    TRIPI_GRAMMAR_ERR_INVALID_STOP    =  -7, /* Malformed stop or stop combination precludes valid output */
    TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED =  -8, /* Compile ops / rules / nodes / repeat bound exceeded */
    TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED  =  -9, /* Runtime pushdown stack depth bound exceeded */
    TRIPI_GRAMMAR_ERR_STATE_LIMIT     = -10, /* Runtime active parser state count bound exceeded */
    TRIPI_GRAMMAR_ERR_OOM             = -11, /* Memory allocation failure */
} TriPiGrammarStatus;

const char *tripi_grammar_status_str(TriPiGrammarStatus status);

/* ============================================================================
 * 2. Strict Resource Bounds (Compile-Time & Runtime)
 * ============================================================================ */

#define TRIPI_GRAMMAR_DEFAULT_MAX_SPEC_BYTES     (256u * 1024u)
#define TRIPI_GRAMMAR_DEFAULT_MAX_RULES          4096u
#define TRIPI_GRAMMAR_DEFAULT_MAX_NODES          65536u
#define TRIPI_GRAMMAR_DEFAULT_MAX_STACK_DEPTH    64u
#define TRIPI_GRAMMAR_DEFAULT_MAX_ACTIVE_STATES  256u
#define TRIPI_GRAMMAR_DEFAULT_MAX_MASK_CACHE     64u
#define TRIPI_GRAMMAR_DEFAULT_MAX_COMPILE_OPS    200000u
#define TRIPI_GRAMMAR_DEFAULT_MAX_REPEAT         256u
#define TRIPI_GRAMMAR_DEFAULT_MAX_SCHEMA_DEPTH   32u

#define TRIPI_GRAMMAR_HARD_MAX_SPEC_BYTES        (1024u * 1024u)
#define TRIPI_GRAMMAR_HARD_MAX_RULES             16384u
#define TRIPI_GRAMMAR_HARD_MAX_NODES             262144u
#define TRIPI_GRAMMAR_HARD_MAX_STACK_DEPTH       256u
#define TRIPI_GRAMMAR_HARD_MAX_ACTIVE_STATES     1024u
#define TRIPI_GRAMMAR_HARD_MAX_MASK_CACHE        512u
#define TRIPI_GRAMMAR_HARD_MAX_COMPILE_OPS       1000000u
#define TRIPI_GRAMMAR_HARD_MAX_REPEAT            1024u
#define TRIPI_GRAMMAR_HARD_MAX_SCHEMA_DEPTH      64u

typedef struct {
    uint32_t max_spec_bytes;    /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_SPEC_BYTES */
    uint32_t max_rules;         /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_RULES */
    uint32_t max_nodes;         /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_NODES */
    uint32_t max_stack_depth;   /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_STACK_DEPTH */
    uint32_t max_active_states; /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_ACTIVE_STATES */
    uint32_t max_mask_cache;    /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_MASK_CACHE */
    uint32_t max_compile_ops;   /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_COMPILE_OPS */
    uint32_t max_repeat;        /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_REPEAT */
    uint32_t max_schema_depth;  /* 0 -> TRIPI_GRAMMAR_DEFAULT_MAX_SCHEMA_DEPTH */
    bool     strict;            /* true: reject unknown JSON Schema keywords / strict checks */
} TriPiGrammarLimits;

/* Populate `out` with documented safe defaults (`strict = true`). */
void tripi_grammar_limits_default(TriPiGrammarLimits *out);

/* ============================================================================
 * 3. Immutable Compiled Grammar Program (TriPiGrammar)
 * ============================================================================ */

typedef struct TriPiGrammar TriPiGrammar;

typedef struct {
    TriPiConstraintKind kind;
    uint32_t            n_rules;
    uint32_t            n_prods;
    uint32_t            n_elems;
    uint32_t            n_byte_sets;
    uint32_t            compile_ops;
    uint32_t            max_stack_depth;
    uint32_t            max_active_states;
    uint32_t            max_mask_cache;
    bool                strict;
} TriPiGrammarInfo;

/* Generic dispatch compiler matching TriPiConstraintKind. */
TriPiGrammar *tripi_grammar_compile(
    TriPiConstraintKind kind,
    const char *spec,
    size_t spec_len,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
);

/* Compile documented bounded JSON Schema subset directly into grammar IR. */
TriPiGrammar *tripi_grammar_compile_json_schema(
    const char *schema_json,
    size_t schema_len,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
);

/* Compile an already-parsed TriPiJson schema object (e.g. OpenAI tool parameters). */
TriPiGrammar *tripi_grammar_compile_json_schema_node(
    const TriPiJson *schema_obj,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
);

/* Compile documented llama.cpp-style GBNF subset into grammar IR. */
TriPiGrammar *tripi_grammar_compile_gbnf(
    const char *gbnf,
    size_t gbnf_len,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
);

/* Compile documented anchored full-match Regex subset into grammar IR. */
TriPiGrammar *tripi_grammar_compile_regex(
    const char *regex,
    size_t regex_len,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
);

void tripi_grammar_destroy(TriPiGrammar *g);
void tripi_grammar_info(const TriPiGrammar *g, TriPiGrammarInfo *out);

/* Validate stop sequences against a compiled grammar.
 * Rejects empty/malformed stops and any stop set that precludes all valid
 * accepting derivations of `g` (returning TRIPI_GRAMMAR_ERR_INVALID_STOP). */
TriPiGrammarStatus tripi_grammar_validate_stops(
    const TriPiGrammar *g,
    const char *const *stops,
    size_t n_stops,
    char *err_buf,
    size_t err_cap
);

/* ============================================================================
 * 4. Immutable Tokenizer Vocabulary Index (TriPiGrammarVocab)
 * ============================================================================ */

typedef struct TriPiGrammarVocab TriPiGrammarVocab;

typedef struct {
    const char *bytes;      /* Raw decoded bytes emitted by this token (may be partial UTF-8) */
    uint32_t    len;        /* Byte length (0 for EOS or non-emitting control/special tokens) */
    bool        is_eos;     /* True iff token terminates generation (EOS / EOT) */
    bool        is_special; /* True iff special/control token (disallowed unless is_eos) */
} TriPiGrammarTokenInfo;

typedef bool (*TriPiGrammarVocabFillFn)(int32_t token_id,
                                        TriPiGrammarTokenInfo *out,
                                        void *user);

/* Build an immutable first-byte-indexed, lexicographically sorted vocab descriptor. */
TriPiGrammarVocab *tripi_grammar_vocab_create(
    const TriPiGrammarTokenInfo *tokens,
    int32_t vocab_size,
    uint64_t vocab_id
);

/* Build via callback (decoupled from TriPiTokenizer internals; safe for host & board). */
TriPiGrammarVocab *tripi_grammar_vocab_create_fn(
    int32_t vocab_size,
    uint64_t vocab_id,
    TriPiGrammarVocabFillFn fill_fn,
    void *user
);

void     tripi_grammar_vocab_destroy(TriPiGrammarVocab *v);
int32_t  tripi_grammar_vocab_size(const TriPiGrammarVocab *v);
uint64_t tripi_grammar_vocab_id(const TriPiGrammarVocab *v);

/* Query raw decoded piece metadata for a token_id (returns false if out of range). */
bool tripi_grammar_vocab_token(const TriPiGrammarVocab *v,
                               int32_t token_id,
                               TriPiGrammarTokenInfo *out);

/* ============================================================================
 * 5. Per-Choice Incremental State Lifecycle (TriPiGrammarState)
 * ============================================================================ */

typedef struct TriPiGrammarState TriPiGrammarState;

typedef struct {
    uint64_t mask_cache_hits;
    uint64_t mask_cache_misses;
    uint64_t mask_cache_evictions;
    uint64_t bytes_committed;
    uint64_t tokens_committed;
    uint32_t active_states;
    uint32_t max_active_states_seen;
    uint32_t max_stack_depth_seen;
    uint32_t mask_cache_entries;
} TriPiGrammarStateStats;

/* Create initial per-choice state for `g` (`g` must outlive the state). */
TriPiGrammarState *tripi_grammar_state_create(const TriPiGrammar *g);

/* Deep-copy state for speculative snapshot / rollback (X2).
 * Independent allocation; mask cache is NOT aliased between source and clone. */
TriPiGrammarState *tripi_grammar_state_clone(const TriPiGrammarState *src);

/* Restore `dst` to exact parser configuration of `snapshot` (same TriPiGrammar). */
TriPiGrammarStatus tripi_grammar_state_restore(TriPiGrammarState *dst,
                                               const TriPiGrammarState *snapshot);

void tripi_grammar_state_destroy(TriPiGrammarState *st);

/* Advance recognizer ONLY on committed bytes.
 * Updates active parser state set incrementally across UTF-8 fragments, JSON escapes,
 * and multi-rule token boundaries. Returns TRIPI_GRAMMAR_OK if alive,
 * TRIPI_GRAMMAR_ERR_IMPOSSIBLE if dead, or depth/state limit error. */
TriPiGrammarStatus tripi_grammar_state_advance_bytes(TriPiGrammarState *st,
                                                     const char *bytes,
                                                     size_t len);

/* Advance recognizer on a committed token ID from `vocab`.
 * Handles EOS (requires can_accept_eos), rejects special/invalid tokens cleanly. */
TriPiGrammarStatus tripi_grammar_state_advance_token(TriPiGrammarState *st,
                                                     const TriPiGrammarVocab *vocab,
                                                     int32_t token_id);

/* State predicates */
bool tripi_grammar_can_accept_eos(const TriPiGrammarState *st);
bool tripi_grammar_state_is_complete(const TriPiGrammarState *st);
bool tripi_grammar_state_is_finished(const TriPiGrammarState *st);
bool tripi_grammar_state_is_dead(const TriPiGrammarState *st);

/* Finalize generation status:
 * - hit_eos == true  && can_accept_eos -> TRIPI_GRAMMAR_OK
 * - hit_eos == false && !is_dead       -> TRIPI_GRAMMAR_INCOMPLETE (e.g. max_tokens exhausted!)
 * - is_dead or premature EOS           -> TRIPI_GRAMMAR_ERR_IMPOSSIBLE (or recorded limit error)
 */
TriPiGrammarStatus tripi_grammar_state_finish(const TriPiGrammarState *st, bool hit_eos);

TriPiGrammarStatus tripi_grammar_state_last_error(const TriPiGrammarState *st);
void               tripi_grammar_state_stats(const TriPiGrammarState *st,
                                             TriPiGrammarStateStats *out);

/* ============================================================================
 * 6. Vocab Masking & E4 TriPiSamplerAllowFn Integration
 * ============================================================================ */

static inline size_t tripi_grammar_mask_words(int32_t vocab_size) {
    return (vocab_size > 0) ? (((size_t)vocab_size + 63u) >> 6) : 0u;
}

static inline bool tripi_grammar_mask_test(const uint64_t *bits, int32_t token_id) {
    if (!bits || token_id < 0) return false;
    return ((bits[(size_t)token_id >> 6] >> ((unsigned)token_id & 63u)) & 1ULL) != 0ULL;
}

/* Compute exact allowed-token bitset for `st` over `vocab` using first-byte
 * prefiltering, sorted-bucket shared-prefix traversal, and bounded exact-key
 * per-state mask caching.
 * Returns TRIPI_GRAMMAR_OK if >= 1 token is allowed, TRIPI_GRAMMAR_ERR_IMPOSSIBLE
 * if 0 tokens can continue (impossible continuation), or negative error code. */
TriPiGrammarStatus tripi_grammar_compute_vocab_mask(
    TriPiGrammarState *st,
    const TriPiGrammarVocab *vocab,
    uint64_t *out_bits,
    size_t out_words,
    int32_t *out_n_allowed
);

/* Direct single-token probe (useful for verification or sparse checks). */
bool tripi_grammar_state_allow_single_token(
    const TriPiGrammarState *st,
    const TriPiGrammarVocab *vocab,
    int32_t token_id
);

/* User context for E4's TriPiSamplerAllowFn (`tripi_grammar_allow_token`). */
typedef struct {
    TriPiGrammarState       *state;       /* Per-choice active grammar state */
    const TriPiGrammarVocab *vocab;       /* Immutable vocab descriptor */
    const uint64_t          *mask_bits;   /* Cached/precomputed mask bitset (borrowed) */
    int32_t                  vocab_size;  /* Vocab size matching mask_bits */
    int32_t                  n_allowed;   /* Count of allowed tokens for current step */
    TriPiGrammarStatus       last_status; /* Status from prepare() */
} TriPiGrammarAllowCtx;

/* Populate/fetch bounded cached vocab mask in `st` and bind `ctx` for sampling.
 * Must be called before `tripi_engine_sample_ex(..., tripi_grammar_allow_token, &ctx, &res)`.
 * Returns TRIPI_GRAMMAR_ERR_IMPOSSIBLE immediately if 0 tokens are permitted. */
TriPiGrammarStatus tripi_grammar_allow_ctx_prepare(
    TriPiGrammarAllowCtx *ctx,
    TriPiGrammarState *st,
    const TriPiGrammarVocab *vocab
);

/* E4 TriPiSamplerAllowFn callback (`bool (*)(int32_t token_id, void *user)`).
 * Applied in tripi_engine_sample_ex() BEFORE stochastic truncation (top_k/min_p/typical_p/top_p). */
bool tripi_grammar_allow_token(int32_t token_id, void *user);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_GRAMMAR_H */
