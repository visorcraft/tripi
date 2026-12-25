/*
 * tripi_grammar.c - Bounded incremental byte-level constrained decoding engine (E5).
 *
 * Implements:
 *   1. Shared immutable byte-level pushdown CFG IR (TriPiGrammar) with exact
 *      RFC-3629 UTF-8 codepoint-range compilation, direct left-recursion
 *      elimination, nullable-prefix cycle rejection, productivity pruning,
 *      and strict compile-time operation/rule/node budgets.
 *   2. Documented bounded compilers for:
 *        - JSON Schema (type, properties, required, additionalProperties bool/schema,
 *          items, minItems/maxItems, minLength/maxLength, integer minimum/maximum,
 *          enum, const, pattern, anyOf/oneOf, local $defs/definitions + $ref with
 *          strict cycle detection & rejection, strict unknown-keyword rejection).
 *        - GBNF (llama.cpp-style rule definitions, sequences, alternations,
 *          grouping, literals, char classes & negation, *, +, ?, {m}, {m,}, {m,n},
 *          comments).
 *        - Regex (anchored full-match subset: literals, '.', char classes,
 *          \d/\D/\w/\W/\s/\S, anchors, grouping, alternation, quantifiers,
 *          explicit rejection of unsupported constructs like lookaround/backrefs).
 *   3. Stop-string compatibility validation (rejecting malformed stops and stop
 *      combinations that preclude all valid derivations).
 *   4. Immutable first-byte-indexed, lexicographically sorted TriPiGrammarVocab.
 *   5. Lightweight per-choice TriPiGrammarState with tail-call-optimized bounded
 *      pushdown stack sets, snapshot/clone/restore for X2 speculative rollback,
 *      implicit prefix-trie vocab mask computation, bounded LRU exact-key mask
 *      cache, and E4 TriPiSamplerAllowFn integration.
 *
 * Pure C11 library: zero abort()/exit(), zero global mutable state.
 */
#define _GNU_SOURCE
#include "tripi_grammar.h"
#include "tripi_siphash.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Status Strings, Error Formatting & Limits Normalization
 * ============================================================================ */

const char *tripi_grammar_status_str(TriPiGrammarStatus status) {
    switch (status) {
        case TRIPI_GRAMMAR_OK:                  return "ok";
        case TRIPI_GRAMMAR_INCOMPLETE:          return "incomplete";
        case TRIPI_GRAMMAR_ERR_INVALID_ARG:     return "invalid_arg";
        case TRIPI_GRAMMAR_ERR_INVALID_SYNTAX:  return "invalid_syntax";
        case TRIPI_GRAMMAR_ERR_UNSUPPORTED:     return "unsupported";
        case TRIPI_GRAMMAR_ERR_SCHEMA_CYCLE:    return "schema_cycle";
        case TRIPI_GRAMMAR_ERR_CYCLE:           return "grammar_cycle";
        case TRIPI_GRAMMAR_ERR_IMPOSSIBLE:      return "impossible";
        case TRIPI_GRAMMAR_ERR_INVALID_STOP:    return "invalid_stop";
        case TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED: return "budget_exceeded";
        case TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED:  return "depth_exceeded";
        case TRIPI_GRAMMAR_ERR_STATE_LIMIT:     return "state_limit";
        case TRIPI_GRAMMAR_ERR_OOM:             return "oom";
    }
    return "unknown";
}

void tripi_grammar_limits_default(TriPiGrammarLimits *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->max_spec_bytes    = TRIPI_GRAMMAR_DEFAULT_MAX_SPEC_BYTES;
    out->max_rules         = TRIPI_GRAMMAR_DEFAULT_MAX_RULES;
    out->max_nodes         = TRIPI_GRAMMAR_DEFAULT_MAX_NODES;
    out->max_stack_depth   = TRIPI_GRAMMAR_DEFAULT_MAX_STACK_DEPTH;
    out->max_active_states = TRIPI_GRAMMAR_DEFAULT_MAX_ACTIVE_STATES;
    out->max_mask_cache    = TRIPI_GRAMMAR_DEFAULT_MAX_MASK_CACHE;
    out->max_compile_ops   = TRIPI_GRAMMAR_DEFAULT_MAX_COMPILE_OPS;
    out->max_repeat        = TRIPI_GRAMMAR_DEFAULT_MAX_REPEAT;
    out->max_schema_depth  = TRIPI_GRAMMAR_DEFAULT_MAX_SCHEMA_DEPTH;
    out->strict            = true;
}

static uint32_t norm_u32(uint32_t v, uint32_t def_v, uint32_t hard_max) {
    if (v == 0u) return def_v;
    return (v > hard_max) ? hard_max : v;
}

static void resolve_limits(const TriPiGrammarLimits *in, TriPiGrammarLimits *out) {
    if (!in) {
        tripi_grammar_limits_default(out);
        return;
    }
    out->max_spec_bytes    = norm_u32(in->max_spec_bytes,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_SPEC_BYTES,
                                      TRIPI_GRAMMAR_HARD_MAX_SPEC_BYTES);
    out->max_rules         = norm_u32(in->max_rules,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_RULES,
                                      TRIPI_GRAMMAR_HARD_MAX_RULES);
    out->max_nodes         = norm_u32(in->max_nodes,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_NODES,
                                      TRIPI_GRAMMAR_HARD_MAX_NODES);
    out->max_stack_depth   = norm_u32(in->max_stack_depth,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_STACK_DEPTH,
                                      TRIPI_GRAMMAR_HARD_MAX_STACK_DEPTH);
    out->max_active_states = norm_u32(in->max_active_states,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_ACTIVE_STATES,
                                      TRIPI_GRAMMAR_HARD_MAX_ACTIVE_STATES);
    out->max_mask_cache    = norm_u32(in->max_mask_cache,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_MASK_CACHE,
                                      TRIPI_GRAMMAR_HARD_MAX_MASK_CACHE);
    out->max_compile_ops   = norm_u32(in->max_compile_ops,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_COMPILE_OPS,
                                      TRIPI_GRAMMAR_HARD_MAX_COMPILE_OPS);
    out->max_repeat        = norm_u32(in->max_repeat,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_REPEAT,
                                      TRIPI_GRAMMAR_HARD_MAX_REPEAT);
    out->max_schema_depth  = norm_u32(in->max_schema_depth,
                                      TRIPI_GRAMMAR_DEFAULT_MAX_SCHEMA_DEPTH,
                                      TRIPI_GRAMMAR_HARD_MAX_SCHEMA_DEPTH);
    out->strict            = in->strict;
}

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u || !fmt || buf[0] != '\0') return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

/* ============================================================================
 * 2. 256-bit ByteSet, UTF-8 Codepoint Helpers & Codepoint Range Arithmetic
 * ============================================================================ */

typedef struct {
    uint64_t w[4];
} ByteSet;

static inline void bs_zero(ByteSet *s) {
    s->w[0] = s->w[1] = s->w[2] = s->w[3] = 0ULL;
}

static inline void bs_set(ByteSet *s, uint8_t b) {
    s->w[b >> 6] |= (1ULL << (b & 63u));
}

static inline bool bs_test(const ByteSet *s, uint8_t b) {
    return ((s->w[b >> 6] >> (b & 63u)) & 1ULL) != 0ULL;
}

static inline void bs_set_range(ByteSet *s, uint8_t lo, uint8_t hi) {
    for (unsigned b = lo; b <= (unsigned)hi; b++) {
        bs_set(s, (uint8_t)b);
    }
}

static inline void bs_or(ByteSet *dst, const ByteSet *src) {
    dst->w[0] |= src->w[0];
    dst->w[1] |= src->w[1];
    dst->w[2] |= src->w[2];
    dst->w[3] |= src->w[3];
}

static inline bool bs_empty(const ByteSet *s) {
    return (s->w[0] | s->w[1] | s->w[2] | s->w[3]) == 0ULL;
}

static inline bool bs_eq(const ByteSet *a, const ByteSet *b) {
    return a->w[0] == b->w[0] && a->w[1] == b->w[1] &&
           a->w[2] == b->w[2] && a->w[3] == b->w[3];
}

static int utf8_encode_cp(uint32_t cp, uint8_t out[4]) {
    if (cp < 0x80u) {
        out[0] = (uint8_t)cp;
        return 1;
    } else if (cp < 0x800u) {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp < 0x10000u) {
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    } else if (cp <= 0x10FFFFu) {
        out[0] = (uint8_t)(0xF0u | (cp >> 18));
        out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 4;
    }
    return 0;
}

/* Decode one valid RFC-3629 UTF-8 codepoint from s[0..len-1]. Returns byte length or -1. */
static int utf8_decode_cp(const char *s, size_t len, uint32_t *out_cp) {
    if (!s || len == 0u) return -1;
    const uint8_t *b = (const uint8_t *)s;
    uint8_t c0 = b[0];
    if (c0 < 0x80u) {
        *out_cp = c0;
        return 1;
    }
    if ((c0 & 0xE0u) == 0xC0u) {
        if (len < 2u || (b[1] & 0xC0u) != 0x80u) return -1;
        uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(b[1] & 0x3Fu);
        if (cp < 0x80u) return -1;
        *out_cp = cp;
        return 2;
    }
    if ((c0 & 0xF0u) == 0xE0u) {
        if (len < 3u || (b[1] & 0xC0u) != 0x80u || (b[2] & 0xC0u) != 0x80u) return -1;
        uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                      ((uint32_t)(b[1] & 0x3Fu) << 6) |
                      (uint32_t)(b[2] & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return -1;
        *out_cp = cp;
        return 3;
    }
    if ((c0 & 0xF8u) == 0xF0u) {
        if (len < 4u || (b[1] & 0xC0u) != 0x80u ||
            (b[2] & 0xC0u) != 0x80u || (b[3] & 0xC0u) != 0x80u) return -1;
        uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                      ((uint32_t)(b[1] & 0x3Fu) << 12) |
                      ((uint32_t)(b[2] & 0x3Fu) << 6) |
                      (uint32_t)(b[3] & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) return -1;
        *out_cp = cp;
        return 4;
    }
    return -1;
}

typedef struct {
    uint32_t lo;
    uint32_t hi;
} CpRange;

typedef struct {
    CpRange *items;
    size_t   len;
    size_t   cap;
} CpRangeVec;

static void cprv_free(CpRangeVec *v) {
    free(v->items);
    v->items = NULL;
    v->len = v->cap = 0u;
}

static bool cprv_push(CpRangeVec *v, uint32_t lo, uint32_t hi) {
    if (lo > hi) return true;
    if (lo > 0x10FFFFu) return true;
    if (hi > 0x10FFFFu) hi = 0x10FFFFu;
    /* Split out UTF-16 surrogates 0xD800..0xDFFF */
    if (lo <= 0xDFFFu && hi >= 0xD800u) {
        bool ok = true;
        if (lo < 0xD800u) ok = ok && cprv_push(v, lo, 0xD7FFu);
        if (hi > 0xDFFFu) ok = ok && cprv_push(v, 0xE000u, hi);
        return ok;
    }
    if (v->len == v->cap) {
        size_t ncap = v->cap ? v->cap * 2u : 16u;
        if (ncap > 65536u) return false;
        CpRange *ni = (CpRange *)realloc(v->items, ncap * sizeof(CpRange));
        if (!ni) return false;
        v->items = ni;
        v->cap   = ncap;
    }
    v->items[v->len].lo = lo;
    v->items[v->len].hi = hi;
    v->len++;
    return true;
}

static int cmp_cprange(const void *pa, const void *pb) {
    const CpRange *a = (const CpRange *)pa;
    const CpRange *b = (const CpRange *)pb;
    if (a->lo < b->lo) return -1;
    if (a->lo > b->lo) return 1;
    if (a->hi < b->hi) return -1;
    if (a->hi > b->hi) return 1;
    return 0;
}

static void cprv_normalize(CpRangeVec *v) {
    if (v->len <= 1u) return;
    qsort(v->items, v->len, sizeof(CpRange), cmp_cprange);
    size_t out = 0u;
    for (size_t i = 0u; i < v->len; i++) {
        CpRange cur = v->items[i];
        if (out > 0u && cur.lo <= v->items[out - 1u].hi + 1u) {
            if (cur.hi > v->items[out - 1u].hi) {
                v->items[out - 1u].hi = cur.hi;
            }
        } else {
            v->items[out++] = cur;
        }
    }
    v->len = out;
}

static bool cprv_negate(const CpRangeVec *in, CpRangeVec *out) {
    CpRangeVec tmp = {0};
    for (size_t i = 0u; i < in->len; i++) {
        if (!cprv_push(&tmp, in->items[i].lo, in->items[i].hi)) {
            cprv_free(&tmp);
            return false;
        }
    }
    cprv_normalize(&tmp);
    uint32_t cur = 0u;
    for (size_t i = 0u; i < tmp.len; i++) {
        if (cur < tmp.items[i].lo) {
            if (!cprv_push(out, cur, tmp.items[i].lo - 1u)) {
                cprv_free(&tmp);
                return false;
            }
        }
        if (tmp.items[i].hi == 0x10FFFFu) {
            cur = 0x110000u;
            break;
        }
        cur = tmp.items[i].hi + 1u;
    }
    if (cur <= 0x10FFFFu) {
        if (!cprv_push(out, cur, 0x10FFFFu)) {
            cprv_free(&tmp);
            return false;
        }
    }
    cprv_free(&tmp);
    cprv_normalize(out);
    return true;
}

static bool cprv_contains(const CpRangeVec *v, uint32_t cp) {
    for (size_t i = 0u; i < v->len; i++) {
        if (cp >= v->items[i].lo && cp <= v->items[i].hi) return true;
    }
    return false;
}

/* ============================================================================
 * 3. Grammar IR & Builder
 * ============================================================================ */

typedef enum {
    GRAM_ELEM_END   = 0,
    GRAM_ELEM_BYTE  = 1,
    GRAM_ELEM_RANGE = 2,
    GRAM_ELEM_SET   = 3,
    GRAM_ELEM_RULE  = 4,
} GramElemKind;

typedef struct {
    uint8_t  kind;
    uint8_t  lo;
    uint8_t  hi;
    uint8_t  pad;
    uint32_t idx; /* rule_id for GRAM_ELEM_RULE, set_idx for GRAM_ELEM_SET */
} GramElem;

typedef struct {
    uint32_t elem_off; /* Start index in g->elems[] (terminated by GRAM_ELEM_END) */
    uint32_t n_elems;  /* Number of non-END elements */
} GramProd;

typedef struct {
    uint32_t prod_off; /* Start index in g->prods[] */
    uint32_t n_prods;
} GramRule;

struct TriPiGrammar {
    TriPiConstraintKind kind;
    TriPiGrammarLimits  limits;
    uint32_t            root_rule;
    uint32_t            n_rules;
    uint32_t            n_prods;
    uint32_t            n_elems;
    uint32_t            n_byte_sets;
    uint32_t            compile_ops;
    GramRule           *rules;
    GramProd           *prods;
    GramElem           *elems;
    ByteSet            *byte_sets;
};

static inline bool gram_elem_matches_byte(const TriPiGrammar *g, GramElem e, uint8_t b) {
    switch (e.kind) {
        case GRAM_ELEM_BYTE:  return b == e.lo;
        case GRAM_ELEM_RANGE: return b >= e.lo && b <= e.hi;
        case GRAM_ELEM_SET:   return bs_test(&g->byte_sets[e.idx], b);
        default:              return false;
    }
}

static inline void gram_elem_add_first_bytes(const TriPiGrammar *g, GramElem e, ByteSet *dst) {
    switch (e.kind) {
        case GRAM_ELEM_BYTE:  bs_set(dst, e.lo); break;
        case GRAM_ELEM_RANGE: bs_set_range(dst, e.lo, e.hi); break;
        case GRAM_ELEM_SET:   bs_or(dst, &g->byte_sets[e.idx]); break;
        default:              break;
    }
}

/* Mutable builder types */
typedef struct {
    GramElem *elems;
    uint32_t  len;
    uint32_t  cap;
} BuildProd;

typedef struct {
    BuildProd *prods;
    uint32_t   len;
    uint32_t   cap;
    bool       is_loop_rule;    /* Compiler-generated X* / X+ wrapper */
    uint32_t   loop_body_rule;  /* Inner rule for nullable-body cleanup */
    bool       loop_allows_eps; /* true for X*, false for X+ */
} BuildRule;

typedef struct {
    TriPiGrammarLimits  limits;
    TriPiGrammarStatus  status;
    char               *err_buf;
    size_t              err_cap;
    uint32_t            compile_ops;
    uint32_t            total_nodes;

    BuildRule          *rules;
    uint32_t            n_rules;
    uint32_t            cap_rules;

    ByteSet            *byte_sets;
    uint32_t            n_byte_sets;
    uint32_t            cap_byte_sets;

    /* Cached reusable JSON/UTF-8 rule IDs (UINT32_MAX = not yet created) */
    uint32_t            r_ws;
    uint32_t            r_json_str_char;
    uint32_t            r_json_string;
    uint32_t            r_json_int;
    uint32_t            r_json_num;
    uint32_t            r_json_bool;
    uint32_t            r_json_null;
    uint32_t            r_json_value;
    uint32_t            r_json_array_any;
    uint32_t            r_json_object_any;
    uint32_t            r_hex_digit;
} GramBuilder;

static void gb_init(GramBuilder *gb, const TriPiGrammarLimits *limits, char *err_buf, size_t err_cap) {
    memset(gb, 0, sizeof(*gb));
    gb->limits  = *limits;
    gb->status  = TRIPI_GRAMMAR_OK;
    gb->err_buf = err_buf;
    gb->err_cap = err_cap;
    gb->r_ws = gb->r_json_str_char = gb->r_json_string = UINT32_MAX;
    gb->r_json_int = gb->r_json_num = gb->r_json_bool = gb->r_json_null = UINT32_MAX;
    gb->r_json_value = gb->r_json_array_any = gb->r_json_object_any = UINT32_MAX;
    gb->r_hex_digit = UINT32_MAX;
}

static void gb_free(GramBuilder *gb) {
    if (!gb) return;
    for (uint32_t i = 0u; i < gb->n_rules; i++) {
        for (uint32_t j = 0u; j < gb->rules[i].len; j++) {
            free(gb->rules[i].prods[j].elems);
        }
        free(gb->rules[i].prods);
    }
    free(gb->rules);
    free(gb->byte_sets);
    memset(gb, 0, sizeof(*gb));
}

static void gb_fail(GramBuilder *gb, TriPiGrammarStatus st, const char *fmt, ...) {
    if (gb->status != TRIPI_GRAMMAR_OK) return;
    gb->status = st;
    if (gb->err_buf && gb->err_cap > 0u && gb->err_buf[0] == '\0' && fmt) {
        va_list ap;
        va_start(ap, fmt);
        (void)vsnprintf(gb->err_buf, gb->err_cap, fmt, ap);
        va_end(ap);
    }
}

static bool gb_charge(GramBuilder *gb, uint32_t ops) {
    if (gb->status != TRIPI_GRAMMAR_OK) return false;
    if (ops > gb->limits.max_compile_ops ||
        gb->compile_ops > gb->limits.max_compile_ops - ops) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "compile operation budget (%u) exceeded", gb->limits.max_compile_ops);
        return false;
    }
    gb->compile_ops += ops;
    return true;
}

static uint32_t gb_new_rule(GramBuilder *gb) {
    if (!gb_charge(gb, 1u)) return UINT32_MAX;
    if (gb->n_rules >= gb->limits.max_rules) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "grammar rule limit (%u) exceeded", gb->limits.max_rules);
        return UINT32_MAX;
    }
    if (gb->n_rules == gb->cap_rules) {
        uint32_t ncap = gb->cap_rules ? gb->cap_rules * 2u : 32u;
        if (ncap > gb->limits.max_rules) ncap = gb->limits.max_rules;
        if (ncap <= gb->n_rules) ncap = gb->n_rules + 1u;
        BuildRule *nr = (BuildRule *)realloc(gb->rules, (size_t)ncap * sizeof(BuildRule));
        if (!nr) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM growing rule table");
            return UINT32_MAX;
        }
        gb->rules     = nr;
        gb->cap_rules = ncap;
    }
    uint32_t id = gb->n_rules++;
    memset(&gb->rules[id], 0, sizeof(BuildRule));
    gb->rules[id].loop_body_rule = UINT32_MAX;
    return id;
}

static uint32_t gb_intern_byte_set(GramBuilder *gb, const ByteSet *bs) {
    if (!gb_charge(gb, 1u)) return UINT32_MAX;
    for (uint32_t i = 0u; i < gb->n_byte_sets; i++) {
        if (bs_eq(&gb->byte_sets[i], bs)) return i;
    }
    if (gb->n_byte_sets >= gb->limits.max_nodes) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "byte-set pool limit exceeded");
        return UINT32_MAX;
    }
    if (gb->n_byte_sets == gb->cap_byte_sets) {
        uint32_t ncap = gb->cap_byte_sets ? gb->cap_byte_sets * 2u : 16u;
        ByteSet *nb = (ByteSet *)realloc(gb->byte_sets, (size_t)ncap * sizeof(ByteSet));
        if (!nb) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM growing byte-set table");
            return UINT32_MAX;
        }
        gb->byte_sets     = nb;
        gb->cap_byte_sets = ncap;
    }
    uint32_t idx = gb->n_byte_sets++;
    gb->byte_sets[idx] = *bs;
    return idx;
}

static bool bp_push_elem(GramBuilder *gb, BuildProd *bp, GramElem e) {
    if (!gb_charge(gb, 1u)) return false;
    if (gb->total_nodes >= gb->limits.max_nodes) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "grammar node limit (%u) exceeded", gb->limits.max_nodes);
        return false;
    }
    if (bp->len == bp->cap) {
        uint32_t ncap = bp->cap ? bp->cap * 2u : 8u;
        GramElem *ne = (GramElem *)realloc(bp->elems, (size_t)ncap * sizeof(GramElem));
        if (!ne) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM growing production elements");
            return false;
        }
        bp->elems = ne;
        bp->cap   = ncap;
    }
    bp->elems[bp->len++] = e;
    gb->total_nodes++;
    return true;
}

static inline GramElem elem_byte(uint8_t b) {
    GramElem e = { GRAM_ELEM_BYTE, b, b, 0u, 0u };
    return e;
}

static inline GramElem elem_range(uint8_t lo, uint8_t hi) {
    GramElem e = { (lo == hi) ? GRAM_ELEM_BYTE : GRAM_ELEM_RANGE, lo, hi, 0u, 0u };
    return e;
}

static inline GramElem elem_set(uint32_t set_idx) {
    GramElem e = { GRAM_ELEM_SET, 0u, 0u, 0u, set_idx };
    return e;
}

static inline GramElem elem_rule(uint32_t rid) {
    GramElem e = { GRAM_ELEM_RULE, 0u, 0u, 0u, rid };
    return e;
}

static bool bp_push_bytes(GramBuilder *gb, BuildProd *bp, const char *s, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        if (!bp_push_elem(gb, bp, elem_byte((uint8_t)s[i]))) return false;
    }
    return true;
}

static bool gb_add_prod_move(GramBuilder *gb, uint32_t rid, BuildProd *bp) {
    if (gb->status != TRIPI_GRAMMAR_OK || rid >= gb->n_rules) {
        free(bp->elems);
        bp->elems = NULL;
        bp->len = bp->cap = 0u;
        return false;
    }
    if (!gb_charge(gb, 1u)) {
        free(bp->elems);
        bp->elems = NULL;
        bp->len = bp->cap = 0u;
        return false;
    }
    BuildRule *r = &gb->rules[rid];
    /* Deduplicate identical productions within the same rule */
    for (uint32_t i = 0u; i < r->len; i++) {
        if (r->prods[i].len == bp->len &&
            (bp->len == 0u || memcmp(r->prods[i].elems, bp->elems,
                                     (size_t)bp->len * sizeof(GramElem)) == 0)) {
            free(bp->elems);
            bp->elems = NULL;
            bp->len = bp->cap = 0u;
            return true;
        }
    }
    if (r->len == r->cap) {
        uint32_t ncap = r->cap ? r->cap * 2u : 4u;
        BuildProd *np = (BuildProd *)realloc(r->prods, (size_t)ncap * sizeof(BuildProd));
        if (!np) {
            free(bp->elems);
            bp->elems = NULL;
            bp->len = bp->cap = 0u;
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM growing rule productions");
            return false;
        }
        r->prods = np;
        r->cap   = ncap;
    }
    r->prods[r->len++] = *bp;
    bp->elems = NULL;
    bp->len = bp->cap = 0u;
    return true;
}

static bool gb_add_empty_prod(GramBuilder *gb, uint32_t rid) {
    BuildProd bp = {0};
    return gb_add_prod_move(gb, rid, &bp);
}

static bool gb_add_single_elem_prod(GramBuilder *gb, uint32_t rid, GramElem e) {
    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, e)) {
        free(bp.elems);
        return false;
    }
    return gb_add_prod_move(gb, rid, &bp);
}

static bool gb_add_bytes_prod(GramBuilder *gb, uint32_t rid, const char *s, size_t n) {
    BuildProd bp = {0};
    if (!bp_push_bytes(gb, &bp, s, n)) {
        free(bp.elems);
        return false;
    }
    return gb_add_prod_move(gb, rid, &bp);
}

static uint32_t gb_make_optional(GramBuilder *gb, uint32_t inner) {
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    if (!gb_add_single_elem_prod(gb, r, elem_rule(inner))) return UINT32_MAX;
    if (!gb_add_empty_prod(gb, r)) return UINT32_MAX;
    return r;
}

static uint32_t gb_make_star(GramBuilder *gb, uint32_t inner) {
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    gb->rules[r].is_loop_rule    = true;
    gb->rules[r].loop_body_rule  = inner;
    gb->rules[r].loop_allows_eps = true;
    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, elem_rule(inner)) ||
        !bp_push_elem(gb, &bp, elem_rule(r))) {
        free(bp.elems);
        return UINT32_MAX;
    }
    if (!gb_add_prod_move(gb, r, &bp)) return UINT32_MAX;
    if (!gb_add_empty_prod(gb, r)) return UINT32_MAX;
    return r;
}

static uint32_t gb_make_plus(GramBuilder *gb, uint32_t inner) {
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    gb->rules[r].is_loop_rule    = true;
    gb->rules[r].loop_body_rule  = inner;
    gb->rules[r].loop_allows_eps = false;
    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, elem_rule(inner)) ||
        !bp_push_elem(gb, &bp, elem_rule(r))) {
        free(bp.elems);
        return UINT32_MAX;
    }
    if (!gb_add_prod_move(gb, r, &bp)) return UINT32_MAX;
    if (!gb_add_single_elem_prod(gb, r, elem_rule(inner))) return UINT32_MAX;
    return r;
}

/* Linear-size bounded repetition inner{min_r, max_r} (if has_max is false, min_r..inf). */
static uint32_t gb_make_repeat(GramBuilder *gb, uint32_t inner,
                               uint32_t min_r, bool has_max, uint32_t max_r) {
    if (has_max && min_r > max_r) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
                "invalid repetition bounds {%u,%u}", min_r, max_r);
        return UINT32_MAX;
    }
    if (min_r > gb->limits.max_repeat || (has_max && max_r > gb->limits.max_repeat)) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "repetition bound exceeds max_repeat (%u)", gb->limits.max_repeat);
        return UINT32_MAX;
    }
    if (!has_max) {
        if (min_r == 0u) return gb_make_star(gb, inner);
        if (min_r == 1u) return gb_make_plus(gb, inner);
        uint32_t star = gb_make_star(gb, inner);
        uint32_t r    = gb_new_rule(gb);
        if (star == UINT32_MAX || r == UINT32_MAX) return UINT32_MAX;
        BuildProd bp = {0};
        for (uint32_t i = 0u; i < min_r; i++) {
            if (!bp_push_elem(gb, &bp, elem_rule(inner))) { free(bp.elems); return UINT32_MAX; }
        }
        if (!bp_push_elem(gb, &bp, elem_rule(star))) { free(bp.elems); return UINT32_MAX; }
        if (!gb_add_prod_move(gb, r, &bp)) return UINT32_MAX;
        return r;
    }
    if (min_r == 0u && max_r == 0u) {
        uint32_t r = gb_new_rule(gb);
        if (r == UINT32_MAX || !gb_add_empty_prod(gb, r)) return UINT32_MAX;
        return r;
    }
    if (min_r == 0u && max_r == 1u) return gb_make_optional(gb, inner);
    if (min_r == 1u && max_r == 1u) return inner;

    /* Nested optional tail: tail_0 = eps; tail_k = inner tail_{k-1} | eps (avoids 2^k ambiguity!) */
    uint32_t opt_n = max_r - min_r;
    uint32_t tail  = UINT32_MAX;
    for (uint32_t k = 1u; k <= opt_n; k++) {
        uint32_t nt = gb_new_rule(gb);
        if (nt == UINT32_MAX) return UINT32_MAX;
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(inner))) { free(bp.elems); return UINT32_MAX; }
        if (tail != UINT32_MAX && !bp_push_elem(gb, &bp, elem_rule(tail))) {
            free(bp.elems);
            return UINT32_MAX;
        }
        if (!gb_add_prod_move(gb, nt, &bp)) return UINT32_MAX;
        if (!gb_add_empty_prod(gb, nt)) return UINT32_MAX;
        tail = nt;
    }
    if (min_r == 0u) return tail;

    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    BuildProd bp = {0};
    for (uint32_t i = 0u; i < min_r; i++) {
        if (!bp_push_elem(gb, &bp, elem_rule(inner))) { free(bp.elems); return UINT32_MAX; }
    }
    if (tail != UINT32_MAX && !bp_push_elem(gb, &bp, elem_rule(tail))) {
        free(bp.elems);
        return UINT32_MAX;
    }
    if (!gb_add_prod_move(gb, r, &bp)) return UINT32_MAX;
    return r;
}

/* ============================================================================
 * 4. Exact RFC-3629 UTF-8 Byte-Sequence Compiler for Codepoint Ranges
 * ============================================================================ */

static bool utf8_emit_box(GramBuilder *gb, uint32_t target_rule,
                          const uint8_t *prefix, int plen,
                          const uint8_t *a, const uint8_t *b, int rem) {
    if (!gb_charge(gb, 1u)) return false;
    if (rem == 1) {
        BuildProd bp = {0};
        for (int i = 0; i < plen; i++) {
            if (!bp_push_elem(gb, &bp, elem_byte(prefix[i]))) { free(bp.elems); return false; }
        }
        if (!bp_push_elem(gb, &bp, elem_range(a[0], b[0]))) { free(bp.elems); return false; }
        return gb_add_prod_move(gb, target_rule, &bp);
    }

    uint8_t next_pre[4];
    for (int i = 0; i < plen; i++) next_pre[i] = prefix[i];

    if (a[0] == b[0]) {
        next_pre[plen] = a[0];
        return utf8_emit_box(gb, target_rule, next_pre, plen + 1, a + 1, b + 1, rem - 1);
    }

    bool a_tail_min = true;
    for (int i = 1; i < rem; i++) {
        if (a[i] != 0x80u) { a_tail_min = false; break; }
    }
    bool b_tail_max = true;
    for (int i = 1; i < rem; i++) {
        if (b[i] != 0xBFu) { b_tail_max = false; break; }
    }

    uint8_t lo0 = a[0];
    uint8_t hi0 = b[0];

    if (!a_tail_min) {
        uint8_t max_tail[3] = { 0xBFu, 0xBFu, 0xBFu };
        next_pre[plen] = a[0];
        if (!utf8_emit_box(gb, target_rule, next_pre, plen + 1, a + 1, max_tail, rem - 1)) {
            return false;
        }
        lo0 = (uint8_t)(a[0] + 1u);
    }

    if (!b_tail_max) {
        hi0 = (uint8_t)(b[0] - 1u);
    }

    if (lo0 <= hi0) {
        BuildProd bp = {0};
        for (int i = 0; i < plen; i++) {
            if (!bp_push_elem(gb, &bp, elem_byte(prefix[i]))) { free(bp.elems); return false; }
        }
        if (!bp_push_elem(gb, &bp, elem_range(lo0, hi0))) { free(bp.elems); return false; }
        for (int i = 1; i < rem; i++) {
            if (!bp_push_elem(gb, &bp, elem_range(0x80u, 0xBFu))) { free(bp.elems); return false; }
        }
        if (!gb_add_prod_move(gb, target_rule, &bp)) return false;
    }

    if (!b_tail_max) {
        uint8_t min_tail[3] = { 0x80u, 0x80u, 0x80u };
        next_pre[plen] = b[0];
        if (!utf8_emit_box(gb, target_rule, next_pre, plen + 1, min_tail, b + 1, rem - 1)) {
            return false;
        }
    }
    return true;
}

static bool gb_emit_utf8_range(GramBuilder *gb, uint32_t target_rule, uint32_t lo, uint32_t hi) {
    static const struct { uint32_t lo; uint32_t hi; } buckets[5] = {
        { 0x00000u, 0x0007Fu },
        { 0x00080u, 0x007FFu },
        { 0x00800u, 0x0D7FFu },
        { 0x0E000u, 0x0FFFFu },
        { 0x10000u, 0x10FFFFu },
    };
    for (int k = 1; k < 5; k++) { /* Multi-byte buckets only (ASCII handled in ByteSet) */
        uint32_t a = (lo > buckets[k].lo) ? lo : buckets[k].lo;
        uint32_t b = (hi < buckets[k].hi) ? hi : buckets[k].hi;
        if (a > b) continue;
        uint8_t ea[4], eb[4];
        int la = utf8_encode_cp(a, ea);
        int lb = utf8_encode_cp(b, eb);
        if (la <= 0 || la != lb) continue;
        uint8_t pre[4] = {0};
        if (!utf8_emit_box(gb, target_rule, pre, 0, ea, eb, la)) return false;
    }
    return true;
}

/* Compile normalized CpRangeVec into a rule matching any codepoint in the set.
 * If json_string_mode == true, emits valid JSON string content (escaping ", \, control chars). */
static uint32_t gb_compile_cp_ranges(GramBuilder *gb, const CpRangeVec *ranges,
                                     bool json_string_mode) {
    CpRangeVec norm = {0};
    for (size_t i = 0u; i < ranges->len; i++) {
        if (!cprv_push(&norm, ranges->items[i].lo, ranges->items[i].hi)) {
            cprv_free(&norm);
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM normalizing codepoint ranges");
            return UINT32_MAX;
        }
    }
    cprv_normalize(&norm);
    if (norm.len == 0u) {
        cprv_free(&norm);
        gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE, "empty character class");
        return UINT32_MAX;
    }

    uint32_t rid = gb_new_rule(gb);
    if (rid == UINT32_MAX) {
        cprv_free(&norm);
        return UINT32_MAX;
    }

    /* Collect 1-byte ASCII bits into a single ByteSet */
    ByteSet ascii_bs;
    bs_zero(&ascii_bs);
    bool has_multibyte = false;
    for (size_t i = 0u; i < norm.len; i++) {
        uint32_t lo = norm.items[i].lo;
        uint32_t hi = norm.items[i].hi;
        if (lo < 0x80u) {
            uint32_t ahi = (hi < 0x7Fu) ? hi : 0x7Fu;
            for (uint32_t c = lo; c <= ahi; c++) {
                if (json_string_mode) {
                    if (c >= 0x20u && c != '"' && c != '\\') {
                        bs_set(&ascii_bs, (uint8_t)c);
                    }
                } else {
                    bs_set(&ascii_bs, (uint8_t)c);
                }
            }
        }
        if (hi >= 0x80u) has_multibyte = true;
    }

    if (!bs_empty(&ascii_bs)) {
        /* Optimize single-byte or contiguous ASCII range if possible */
        int first = -1, last = -1, cnt = 0;
        for (int b = 0; b < 128; b++) {
            if (bs_test(&ascii_bs, (uint8_t)b)) {
                if (first < 0) first = b;
                last = b;
                cnt++;
            }
        }
        if (cnt == 1) {
            if (!gb_add_single_elem_prod(gb, rid, elem_byte((uint8_t)first))) {
                cprv_free(&norm);
                return UINT32_MAX;
            }
        } else if (cnt == last - first + 1) {
            if (!gb_add_single_elem_prod(gb, rid, elem_range((uint8_t)first, (uint8_t)last))) {
                cprv_free(&norm);
                return UINT32_MAX;
            }
        } else {
            uint32_t si = gb_intern_byte_set(gb, &ascii_bs);
            if (si == UINT32_MAX || !gb_add_single_elem_prod(gb, rid, elem_set(si))) {
                cprv_free(&norm);
                return UINT32_MAX;
            }
        }
    }

    /* In JSON string mode, emit JSON escape sequences for special/control chars in set */
    if (json_string_mode) {
        static const struct { uint32_t cp; const char *esc; } esc_map[] = {
            { '"',  "\\\"" },
            { '\\', "\\\\" },
            { '\b', "\\b"  },
            { '\f', "\\f"  },
            { '\n', "\\n"  },
            { '\r', "\\r"  },
            { '\t', "\\t"  },
        };
        for (size_t k = 0u; k < sizeof(esc_map) / sizeof(esc_map[0]); k++) {
            if (cprv_contains(&norm, esc_map[k].cp)) {
                if (!gb_add_bytes_prod(gb, rid, esc_map[k].esc, 2u)) {
                    cprv_free(&norm);
                    return UINT32_MAX;
                }
            }
        }
    }

    if (has_multibyte) {
        for (size_t i = 0u; i < norm.len; i++) {
            if (norm.items[i].hi >= 0x80u) {
                if (!gb_emit_utf8_range(gb, rid, norm.items[i].lo, norm.items[i].hi)) {
                    cprv_free(&norm);
                    return UINT32_MAX;
                }
            }
        }
    }

    cprv_free(&norm);
    if (gb->rules[rid].len == 0u) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE, "character class has no representable characters");
        return UINT32_MAX;
    }
    return rid;
}

/* ============================================================================
 * 5. Reusable JSON Primitive Rules (RFC-8259 + Strict UTF-8 / Surrogates)
 * ============================================================================ */

static uint32_t gb_get_ws(GramBuilder *gb) {
    if (gb->r_ws != UINT32_MAX) return gb->r_ws;
    uint32_t ws_ch = gb_new_rule(gb);
    if (ws_ch == UINT32_MAX) return UINT32_MAX;
    ByteSet bs;
    bs_zero(&bs);
    bs_set(&bs, ' ');
    bs_set(&bs, '\t');
    bs_set(&bs, '\r');
    bs_set(&bs, '\n');
    uint32_t si = gb_intern_byte_set(gb, &bs);
    if (si == UINT32_MAX || !gb_add_single_elem_prod(gb, ws_ch, elem_set(si))) return UINT32_MAX;
    /* Bounded optional whitespace [ \t\r\n]{0,8} supports compact & pretty JSON without loops */
    gb->r_ws = gb_make_repeat(gb, ws_ch, 0u, true, 8u);
    return gb->r_ws;
}

static uint32_t gb_get_hex_digit(GramBuilder *gb) {
    if (gb->r_hex_digit != UINT32_MAX) return gb->r_hex_digit;
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    ByteSet bs;
    bs_zero(&bs);
    bs_set_range(&bs, '0', '9');
    bs_set_range(&bs, 'a', 'f');
    bs_set_range(&bs, 'A', 'F');
    uint32_t si = gb_intern_byte_set(gb, &bs);
    if (si == UINT32_MAX || !gb_add_single_elem_prod(gb, r, elem_set(si))) return UINT32_MAX;
    gb->r_hex_digit = r;
    return r;
}

static uint32_t gb_get_json_str_char(GramBuilder *gb) {
    if (gb->r_json_str_char != UINT32_MAX) return gb->r_json_str_char;
    uint32_t hex = gb_get_hex_digit(gb);
    if (hex == UINT32_MAX) return UINT32_MAX;

    /* Base unescaped valid RFC-3629 UTF-8 codepoints >= 0x20 excluding '"' and '\\' */
    CpRangeVec v = {0};
    bool ok = cprv_push(&v, 0x20u, 0x21u) &&
              cprv_push(&v, 0x23u, 0x5Bu) &&
              cprv_push(&v, 0x5Du, 0x10FFFFu);
    if (!ok) {
        cprv_free(&v);
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM building json_str_char");
        return UINT32_MAX;
    }
    uint32_t r = gb_compile_cp_ranges(gb, &v, false);
    cprv_free(&v);
    if (r == UINT32_MAX) return UINT32_MAX;

    /* Standard JSON escapes: \" \\ \/ \b \f \n \r \t */
    ByteSet esc_bs;
    bs_zero(&esc_bs);
    bs_set(&esc_bs, '"');
    bs_set(&esc_bs, '\\');
    bs_set(&esc_bs, '/');
    bs_set(&esc_bs, 'b');
    bs_set(&esc_bs, 'f');
    bs_set(&esc_bs, 'n');
    bs_set(&esc_bs, 'r');
    bs_set(&esc_bs, 't');
    uint32_t esc_si = gb_intern_byte_set(gb, &esc_bs);
    if (esc_si == UINT32_MAX) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('\\')) ||
            !bp_push_elem(gb, &bp, elem_set(esc_si)) ||
            !gb_add_prod_move(gb, r, &bp)) {
            free(bp.elems);
            return UINT32_MAX;
        }
    }

    /* Non-NUL, non-surrogate \uXXXX escapes:
     *   \u[1-9a-cA-Ce-fE-F] H H H          (0x1000..0xCFFF, 0xE000..0xFFFF)
     *   \u0 [1-9a-fA-F] H H                (0x0100..0x0FFF)
     *   \u0 0 [1-9a-fA-F] H                (0x0010..0x00FF)
     *   \u0 0 0 [1-9a-fA-F]                (0x0001..0x000F)
     *   \u[dD] [0-7] H H                   (0xD000..0xD7FF)
     * Plus valid UTF-16 surrogate pair (1 codepoint):
     *   \u[dD] [89aAbB] H H \u[dD] [c-fC-F] H H
     */
    ByteSet nz_hex, non_d0_hex, d_ch, hi_sur, lo_sur;
    bs_zero(&nz_hex);
    bs_set_range(&nz_hex, '1', '9');
    bs_set_range(&nz_hex, 'a', 'f');
    bs_set_range(&nz_hex, 'A', 'F');

    bs_zero(&non_d0_hex);
    bs_set_range(&non_d0_hex, '1', '9');
    bs_set_range(&non_d0_hex, 'a', 'c');
    bs_set_range(&non_d0_hex, 'A', 'C');
    bs_set_range(&non_d0_hex, 'e', 'f');
    bs_set_range(&non_d0_hex, 'E', 'F');

    bs_zero(&d_ch);
    bs_set(&d_ch, 'd');
    bs_set(&d_ch, 'D');

    bs_zero(&hi_sur);
    bs_set(&hi_sur, '8'); bs_set(&hi_sur, '9');
    bs_set(&hi_sur, 'a'); bs_set(&hi_sur, 'b');
    bs_set(&hi_sur, 'A'); bs_set(&hi_sur, 'B');

    bs_zero(&lo_sur);
    bs_set_range(&lo_sur, 'c', 'f');
    bs_set_range(&lo_sur, 'C', 'F');

    uint32_t si_nz  = gb_intern_byte_set(gb, &nz_hex);
    uint32_t si_nd0 = gb_intern_byte_set(gb, &non_d0_hex);
    uint32_t si_d   = gb_intern_byte_set(gb, &d_ch);
    uint32_t si_hi  = gb_intern_byte_set(gb, &hi_sur);
    uint32_t si_lo  = gb_intern_byte_set(gb, &lo_sur);
    if (si_nz == UINT32_MAX || si_nd0 == UINT32_MAX || si_d == UINT32_MAX ||
        si_hi == UINT32_MAX || si_lo == UINT32_MAX) {
        return UINT32_MAX;
    }

    uint32_t r_u = gb_new_rule(gb);
    if (r_u == UINT32_MAX) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_set(si_nd0)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !gb_add_prod_move(gb, r_u, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('0')) ||
            !bp_push_elem(gb, &bp, elem_set(si_nz)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !gb_add_prod_move(gb, r_u, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('0')) ||
            !bp_push_elem(gb, &bp, elem_byte('0')) ||
            !bp_push_elem(gb, &bp, elem_set(si_nz)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !gb_add_prod_move(gb, r_u, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('0')) ||
            !bp_push_elem(gb, &bp, elem_byte('0')) ||
            !bp_push_elem(gb, &bp, elem_byte('0')) ||
            !bp_push_elem(gb, &bp, elem_set(si_nz)) ||
            !gb_add_prod_move(gb, r_u, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_set(si_d)) ||
            !bp_push_elem(gb, &bp, elem_range('0', '7')) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !gb_add_prod_move(gb, r_u, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_set(si_d)) ||
            !bp_push_elem(gb, &bp, elem_set(si_hi)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !bp_push_elem(gb, &bp, elem_byte('\\')) ||
            !bp_push_elem(gb, &bp, elem_byte('u')) ||
            !bp_push_elem(gb, &bp, elem_set(si_d)) ||
            !bp_push_elem(gb, &bp, elem_set(si_lo)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !bp_push_elem(gb, &bp, elem_rule(hex)) ||
            !gb_add_prod_move(gb, r_u, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('\\')) ||
            !bp_push_elem(gb, &bp, elem_byte('u')) ||
            !bp_push_elem(gb, &bp, elem_rule(r_u)) ||
            !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    }

    gb->r_json_str_char = r;
    return r;
}

static uint32_t gb_get_json_string(GramBuilder *gb) {
    if (gb->r_json_string != UINT32_MAX) return gb->r_json_string;
    uint32_t ch = gb_get_json_str_char(gb);
    uint32_t st = gb_make_star(gb, ch);
    uint32_t r  = gb_new_rule(gb);
    if (ch == UINT32_MAX || st == UINT32_MAX || r == UINT32_MAX) return UINT32_MAX;
    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, elem_byte('"')) ||
        !bp_push_elem(gb, &bp, elem_rule(st)) ||
        !bp_push_elem(gb, &bp, elem_byte('"')) ||
        !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    gb->r_json_string = r;
    return r;
}

static uint32_t gb_get_json_int(GramBuilder *gb) {
    if (gb->r_json_int != UINT32_MAX) return gb->r_json_int;
    uint32_t digit = gb_new_rule(gb);
    if (digit == UINT32_MAX || !gb_add_single_elem_prod(gb, digit, elem_range('0', '9'))) {
        return UINT32_MAX;
    }
    uint32_t tail = gb_make_repeat(gb, digit, 0u, true, 17u);
    uint32_t pos  = gb_new_rule(gb);
    uint32_t r    = gb_new_rule(gb);
    if (tail == UINT32_MAX || pos == UINT32_MAX || r == UINT32_MAX) return UINT32_MAX;
    if (!gb_add_single_elem_prod(gb, pos, elem_byte('0'))) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_range('1', '9')) ||
            !bp_push_elem(gb, &bp, elem_rule(tail)) ||
            !gb_add_prod_move(gb, pos, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    if (!gb_add_single_elem_prod(gb, r, elem_rule(pos))) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('-')) ||
            !bp_push_elem(gb, &bp, elem_rule(pos)) ||
            !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    gb->r_json_int = r;
    return r;
}

static uint32_t gb_get_json_num(GramBuilder *gb) {
    if (gb->r_json_num != UINT32_MAX) return gb->r_json_num;
    uint32_t r_int = gb_get_json_int(gb);
    uint32_t digit = gb_new_rule(gb);
    if (r_int == UINT32_MAX || digit == UINT32_MAX ||
        !gb_add_single_elem_prod(gb, digit, elem_range('0', '9'))) return UINT32_MAX;

    uint32_t frac_d = gb_make_repeat(gb, digit, 1u, true, 12u);
    uint32_t frac   = gb_new_rule(gb);
    if (frac_d == UINT32_MAX || frac == UINT32_MAX) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('.')) ||
            !bp_push_elem(gb, &bp, elem_rule(frac_d)) ||
            !gb_add_prod_move(gb, frac, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    if (!gb_add_empty_prod(gb, frac)) return UINT32_MAX;

    uint32_t exp_d = gb_make_repeat(gb, digit, 1u, true, 2u);
    uint32_t sign  = gb_new_rule(gb);
    uint32_t exp_r = gb_new_rule(gb);
    uint32_t e_ch  = gb_new_rule(gb);
    if (exp_d == UINT32_MAX || sign == UINT32_MAX || exp_r == UINT32_MAX || e_ch == UINT32_MAX) {
        return UINT32_MAX;
    }
    ByteSet bs_e, bs_s;
    bs_zero(&bs_e); bs_set(&bs_e, 'e'); bs_set(&bs_e, 'E');
    bs_zero(&bs_s); bs_set(&bs_s, '+'); bs_set(&bs_s, '-');
    uint32_t si_e = gb_intern_byte_set(gb, &bs_e);
    uint32_t si_s = gb_intern_byte_set(gb, &bs_s);
    if (si_e == UINT32_MAX || si_s == UINT32_MAX) return UINT32_MAX;
    if (!gb_add_single_elem_prod(gb, e_ch, elem_set(si_e))) return UINT32_MAX;
    if (!gb_add_single_elem_prod(gb, sign, elem_set(si_s))) return UINT32_MAX;
    if (!gb_add_empty_prod(gb, sign)) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(e_ch)) ||
            !bp_push_elem(gb, &bp, elem_rule(sign)) ||
            !bp_push_elem(gb, &bp, elem_rule(exp_d)) ||
            !gb_add_prod_move(gb, exp_r, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    if (!gb_add_empty_prod(gb, exp_r)) return UINT32_MAX;

    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(r_int)) ||
            !bp_push_elem(gb, &bp, elem_rule(frac)) ||
            !bp_push_elem(gb, &bp, elem_rule(exp_r)) ||
            !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    gb->r_json_num = r;
    return r;
}

static uint32_t gb_get_json_bool(GramBuilder *gb) {
    if (gb->r_json_bool != UINT32_MAX) return gb->r_json_bool;
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    if (!gb_add_bytes_prod(gb, r, "true", 4u) ||
        !gb_add_bytes_prod(gb, r, "false", 5u)) return UINT32_MAX;
    gb->r_json_bool = r;
    return r;
}

static uint32_t gb_get_json_null(GramBuilder *gb) {
    if (gb->r_json_null != UINT32_MAX) return gb->r_json_null;
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX || !gb_add_bytes_prod(gb, r, "null", 4u)) return UINT32_MAX;
    gb->r_json_null = r;
    return r;
}

static uint32_t gb_get_json_value(GramBuilder *gb) {
    if (gb->r_json_value != UINT32_MAX) return gb->r_json_value;
    /* Pre-allocate mutually right-recursive containers so value -> array/object works cleanly */
    uint32_t r_val = gb_new_rule(gb);
    uint32_t r_arr = gb_new_rule(gb);
    uint32_t r_obj = gb_new_rule(gb);
    if (r_val == UINT32_MAX || r_arr == UINT32_MAX || r_obj == UINT32_MAX) return UINT32_MAX;
    gb->r_json_value      = r_val;
    gb->r_json_array_any  = r_arr;
    gb->r_json_object_any = r_obj;

    uint32_t ws   = gb_get_ws(gb);
    uint32_t jstr = gb_get_json_string(gb);
    uint32_t jnum = gb_get_json_num(gb);
    uint32_t jbl  = gb_get_json_bool(gb);
    uint32_t jnul = gb_get_json_null(gb);
    if (ws == UINT32_MAX || jstr == UINT32_MAX || jnum == UINT32_MAX ||
        jbl == UINT32_MAX || jnul == UINT32_MAX) return UINT32_MAX;

    if (!gb_add_single_elem_prod(gb, r_val, elem_rule(jstr)) ||
        !gb_add_single_elem_prod(gb, r_val, elem_rule(jnum)) ||
        !gb_add_single_elem_prod(gb, r_val, elem_rule(jbl))  ||
        !gb_add_single_elem_prod(gb, r_val, elem_rule(jnul)) ||
        !gb_add_single_elem_prod(gb, r_val, elem_rule(r_arr)) ||
        !gb_add_single_elem_prod(gb, r_val, elem_rule(r_obj))) return UINT32_MAX;

    /* Array: "[" ws ( val (ws "," ws val)* )? ws "]" */
    uint32_t arr_more = gb_new_rule(gb);
    if (arr_more == UINT32_MAX) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(',')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_rule(r_val)) ||
            !bp_push_elem(gb, &bp, elem_rule(arr_more)) ||
            !gb_add_prod_move(gb, arr_more, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    if (!gb_add_empty_prod(gb, arr_more)) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('[')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(']')) ||
            !gb_add_prod_move(gb, r_arr, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('[')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_rule(r_val)) ||
            !bp_push_elem(gb, &bp, elem_rule(arr_more)) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(']')) ||
            !gb_add_prod_move(gb, r_arr, &bp)) { free(bp.elems); return UINT32_MAX; }
    }

    /* Object: "{" ws ( kv (ws "," ws kv)* )? ws "}" */
    uint32_t kv = gb_new_rule(gb);
    uint32_t obj_more = gb_new_rule(gb);
    if (kv == UINT32_MAX || obj_more == UINT32_MAX) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(jstr)) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(':')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_rule(r_val)) ||
            !gb_add_prod_move(gb, kv, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(',')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_rule(kv)) ||
            !bp_push_elem(gb, &bp, elem_rule(obj_more)) ||
            !gb_add_prod_move(gb, obj_more, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    if (!gb_add_empty_prod(gb, obj_more)) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('{')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte('}')) ||
            !gb_add_prod_move(gb, r_obj, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('{')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_rule(kv)) ||
            !bp_push_elem(gb, &bp, elem_rule(obj_more)) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte('}')) ||
            !gb_add_prod_move(gb, r_obj, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    return r_val;
}

/* ============================================================================
 * 6. Shared Expression AST (Used by Both Regex & GBNF Compilers)
 * ============================================================================ */

typedef enum {
    AST_EPS = 0,
    AST_BYTES,
    AST_CHARCLASS,
    AST_RULE_REF,
    AST_SEQ,
    AST_ALT,
    AST_REPEAT,
} AstKind;

typedef struct AstNode AstNode;
struct AstNode {
    AstKind    kind;
    char      *bytes;
    size_t     bytes_len;
    CpRangeVec ranges;
    uint32_t   rule_id;
    AstNode  **kids;
    size_t     n_kids;
    size_t     cap_kids;
    AstNode   *sub;
    uint32_t   rep_min;
    uint32_t   rep_max;
    bool       rep_has_max;
};

static void ast_free(AstNode *n) {
    if (!n) return;
    free(n->bytes);
    cprv_free(&n->ranges);
    for (size_t i = 0u; i < n->n_kids; i++) ast_free(n->kids[i]);
    free(n->kids);
    ast_free(n->sub);
    free(n);
}

static AstNode *ast_new(GramBuilder *gb, AstKind kind) {
    if (!gb_charge(gb, 1u)) return NULL;
    AstNode *n = (AstNode *)calloc(1u, sizeof(AstNode));
    if (!n) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM allocating AST node");
        return NULL;
    }
    n->kind = kind;
    return n;
}

static bool ast_push_kid(GramBuilder *gb, AstNode *parent, AstNode *kid) {
    if (!kid) return false;
    if (parent->n_kids == parent->cap_kids) {
        size_t ncap = parent->cap_kids ? parent->cap_kids * 2u : 4u;
        AstNode **nk = (AstNode **)realloc(parent->kids, ncap * sizeof(AstNode *));
        if (!nk) {
            ast_free(kid);
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM growing AST children");
            return false;
        }
        parent->kids     = nk;
        parent->cap_kids = ncap;
    }
    parent->kids[parent->n_kids++] = kid;
    return true;
}

static AstNode *ast_clone(GramBuilder *gb, const AstNode *src, int depth) {
    if (!src) return NULL;
    if (depth > 64) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "AST nesting depth exceeded");
        return NULL;
    }
    AstNode *n = ast_new(gb, src->kind);
    if (!n) return NULL;
    n->rule_id     = src->rule_id;
    n->rep_min     = src->rep_min;
    n->rep_max     = src->rep_max;
    n->rep_has_max = src->rep_has_max;
    if (src->bytes && src->bytes_len > 0u) {
        n->bytes = (char *)malloc(src->bytes_len);
        if (!n->bytes) {
            ast_free(n);
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM cloning AST bytes");
            return NULL;
        }
        memcpy(n->bytes, src->bytes, src->bytes_len);
        n->bytes_len = src->bytes_len;
    }
    for (size_t i = 0u; i < src->ranges.len; i++) {
        if (!cprv_push(&n->ranges, src->ranges.items[i].lo, src->ranges.items[i].hi)) {
            ast_free(n);
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM cloning AST ranges");
            return NULL;
        }
    }
    if (src->sub) {
        n->sub = ast_clone(gb, src->sub, depth + 1);
        if (!n->sub) { ast_free(n); return NULL; }
    }
    for (size_t i = 0u; i < src->n_kids; i++) {
        AstNode *ck = ast_clone(gb, src->kids[i], depth + 1);
        if (!ck || !ast_push_kid(gb, n, ck)) { ast_free(n); return NULL; }
    }
    return n;
}

/* Local AST nullability check (for regex & inline GBNF groups to prevent nullable-body loops). */
static bool ast_is_nullable_local(const AstNode *n, int depth) {
    if (!n || depth > 64) return false;
    switch (n->kind) {
        case AST_EPS:       return true;
        case AST_BYTES:     return n->bytes_len == 0u;
        case AST_CHARCLASS: return false;
        case AST_RULE_REF:  return false; /* resolved during IR finalization */
        case AST_REPEAT:
            if (n->rep_min == 0u) return true;
            return ast_is_nullable_local(n->sub, depth + 1);
        case AST_ALT:
            for (size_t i = 0u; i < n->n_kids; i++) {
                if (ast_is_nullable_local(n->kids[i], depth + 1)) return true;
            }
            return false;
        case AST_SEQ:
            for (size_t i = 0u; i < n->n_kids; i++) {
                if (!ast_is_nullable_local(n->kids[i], depth + 1)) return false;
            }
            return true;
    }
    return false;
}

/* Produce a non-empty equivalent AST (stripping epsilon paths) for nullable loop bodies.
 * Returns NULL (with gb->status == OK) iff the node ONLY matches empty string. */
static AstNode *ast_strip_epsilon(GramBuilder *gb, const AstNode *n, int depth) {
    if (!n || gb->status != TRIPI_GRAMMAR_OK) return NULL;
    if (depth > 64) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "AST epsilon stripping depth exceeded");
        return NULL;
    }
    if (!ast_is_nullable_local(n, 0)) {
        return ast_clone(gb, n, depth);
    }
    switch (n->kind) {
        case AST_EPS:
            return NULL;
        case AST_BYTES:
            return (n->bytes_len == 0u) ? NULL : ast_clone(gb, n, depth);
        case AST_CHARCLASS:
        case AST_RULE_REF:
            return ast_clone(gb, n, depth);
        case AST_REPEAT: {
            if (n->rep_has_max && n->rep_max == 0u) return NULL;
            AstNode *inner_ne = ast_strip_epsilon(gb, n->sub, depth + 1);
            if (!inner_ne) return NULL;
            if (!n->rep_has_max) {
                AstNode *res = ast_new(gb, AST_REPEAT);
                if (!res) { ast_free(inner_ne); return NULL; }
                res->sub         = inner_ne;
                res->rep_min     = (n->rep_min > 1u) ? n->rep_min : 1u;
                res->rep_has_max = false;
                return res;
            }
            if (n->rep_max == 1u) return inner_ne;
            AstNode *res = ast_new(gb, AST_REPEAT);
            if (!res) { ast_free(inner_ne); return NULL; }
            res->sub         = inner_ne;
            res->rep_min     = (n->rep_min > 1u) ? n->rep_min : 1u;
            res->rep_max     = n->rep_max;
            res->rep_has_max = true;
            return res;
        }
        case AST_ALT: {
            AstNode *alt = ast_new(gb, AST_ALT);
            if (!alt) return NULL;
            for (size_t i = 0u; i < n->n_kids; i++) {
                AstNode *k = ast_strip_epsilon(gb, n->kids[i], depth + 1);
                if (gb->status != TRIPI_GRAMMAR_OK) { ast_free(alt); return NULL; }
                if (k && !ast_push_kid(gb, alt, k)) { ast_free(alt); return NULL; }
            }
            if (alt->n_kids == 0u) { ast_free(alt); return NULL; }
            if (alt->n_kids == 1u) {
                AstNode *only = alt->kids[0];
                alt->kids[0] = NULL;
                alt->n_kids = 0u;
                ast_free(alt);
                return only;
            }
            return alt;
        }
        case AST_SEQ: {
            /* All kids are nullable! Non-empty = OR_i (strip(k_i) k_{i+1} ... k_{n-1}) */
            AstNode *alt = ast_new(gb, AST_ALT);
            if (!alt) return NULL;
            for (size_t i = 0u; i < n->n_kids; i++) {
                AstNode *ki = ast_strip_epsilon(gb, n->kids[i], depth + 1);
                if (gb->status != TRIPI_GRAMMAR_OK) { ast_free(alt); return NULL; }
                if (!ki) continue;
                if (i + 1u == n->n_kids) {
                    if (!ast_push_kid(gb, alt, ki)) { ast_free(alt); return NULL; }
                } else {
                    AstNode *seq = ast_new(gb, AST_SEQ);
                    if (!seq || !ast_push_kid(gb, seq, ki)) {
                        ast_free(seq);
                        ast_free(alt);
                        return NULL;
                    }
                    for (size_t j = i + 1u; j < n->n_kids; j++) {
                        AstNode *kj = ast_clone(gb, n->kids[j], depth + 1);
                        if (!kj || !ast_push_kid(gb, seq, kj)) {
                            ast_free(seq);
                            ast_free(alt);
                            return NULL;
                        }
                    }
                    if (!ast_push_kid(gb, alt, seq)) { ast_free(alt); return NULL; }
                }
            }
            if (alt->n_kids == 0u) { ast_free(alt); return NULL; }
            if (alt->n_kids == 1u) {
                AstNode *only = alt->kids[0];
                alt->kids[0] = NULL;
                alt->n_kids = 0u;
                ast_free(alt);
                return only;
            }
            return alt;
        }
    }
    return NULL;
}

static bool bp_push_json_escaped_bytes(GramBuilder *gb, BuildProd *bp, const char *s, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        uint8_t c = (uint8_t)s[i];
        switch (c) {
            case '"':  if (!bp_push_bytes(gb, bp, "\\\"", 2u)) return false; break;
            case '\\': if (!bp_push_bytes(gb, bp, "\\\\", 2u)) return false; break;
            case '\b': if (!bp_push_bytes(gb, bp, "\\b", 2u))  return false; break;
            case '\f': if (!bp_push_bytes(gb, bp, "\\f", 2u))  return false; break;
            case '\n': if (!bp_push_bytes(gb, bp, "\\n", 2u))  return false; break;
            case '\r': if (!bp_push_bytes(gb, bp, "\\r", 2u))  return false; break;
            case '\t': if (!bp_push_bytes(gb, bp, "\\t", 2u))  return false; break;
            default:
                if (c < 0x20u) {
                    char ubuf[8];
                    snprintf(ubuf, sizeof(ubuf), "\\u%04x", (unsigned)c);
                    if (!bp_push_bytes(gb, bp, ubuf, 6u)) return false;
                } else {
                    if (!bp_push_elem(gb, bp, elem_byte(c))) return false;
                }
                break;
        }
    }
    return true;
}

static uint32_t gb_compile_ast(GramBuilder *gb, const AstNode *n,
                               bool json_str_mode, int depth);

static bool gb_emit_ast_into_prod(GramBuilder *gb, BuildProd *bp, const AstNode *n,
                                  bool json_str_mode, int depth) {
    if (!n || gb->status != TRIPI_GRAMMAR_OK) return false;
    if (depth > 64) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "expression compilation depth exceeded");
        return false;
    }
    switch (n->kind) {
        case AST_EPS:
            return true;
        case AST_BYTES:
            if (n->bytes_len == 0u) return true;
            if (json_str_mode) {
                return bp_push_json_escaped_bytes(gb, bp, n->bytes, n->bytes_len);
            }
            return bp_push_bytes(gb, bp, n->bytes, n->bytes_len);
        case AST_RULE_REF:
            return bp_push_elem(gb, bp, elem_rule(n->rule_id));
        case AST_SEQ:
            for (size_t i = 0u; i < n->n_kids; i++) {
                if (!gb_emit_ast_into_prod(gb, bp, n->kids[i], json_str_mode, depth + 1)) {
                    return false;
                }
            }
            return true;
        case AST_CHARCLASS:
        case AST_ALT:
        case AST_REPEAT: {
            uint32_t rid = gb_compile_ast(gb, n, json_str_mode, depth + 1);
            if (rid == UINT32_MAX) return false;
            return bp_push_elem(gb, bp, elem_rule(rid));
        }
    }
    return false;
}

static uint32_t gb_compile_ast(GramBuilder *gb, const AstNode *n,
                               bool json_str_mode, int depth) {
    if (!n || gb->status != TRIPI_GRAMMAR_OK) return UINT32_MAX;
    if (depth > 64) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "expression compilation depth exceeded");
        return UINT32_MAX;
    }
    switch (n->kind) {
        case AST_EPS: {
            uint32_t r = gb_new_rule(gb);
            if (r == UINT32_MAX || !gb_add_empty_prod(gb, r)) return UINT32_MAX;
            return r;
        }
        case AST_BYTES: {
            uint32_t r = gb_new_rule(gb);
            if (r == UINT32_MAX) return UINT32_MAX;
            BuildProd bp = {0};
            if (!gb_emit_ast_into_prod(gb, &bp, n, json_str_mode, depth + 1)) {
                free(bp.elems);
                return UINT32_MAX;
            }
            if (!gb_add_prod_move(gb, r, &bp)) return UINT32_MAX;
            return r;
        }
        case AST_CHARCLASS:
            return gb_compile_cp_ranges(gb, &n->ranges, json_str_mode);
        case AST_RULE_REF:
            return n->rule_id;
        case AST_SEQ: {
            uint32_t r = gb_new_rule(gb);
            if (r == UINT32_MAX) return UINT32_MAX;
            BuildProd bp = {0};
            if (!gb_emit_ast_into_prod(gb, &bp, n, json_str_mode, depth + 1)) {
                free(bp.elems);
                return UINT32_MAX;
            }
            if (!gb_add_prod_move(gb, r, &bp)) return UINT32_MAX;
            return r;
        }
        case AST_ALT: {
            uint32_t r = gb_new_rule(gb);
            if (r == UINT32_MAX) return UINT32_MAX;
            for (size_t i = 0u; i < n->n_kids; i++) {
                BuildProd bp = {0};
                if (!gb_emit_ast_into_prod(gb, &bp, n->kids[i], json_str_mode, depth + 1)) {
                    free(bp.elems);
                    return UINT32_MAX;
                }
                if (!gb_add_prod_move(gb, r, &bp)) return UINT32_MAX;
            }
            return r;
        }
        case AST_REPEAT: {
            /* If unbounded repetition (* or +) has a locally nullable body, strip epsilon first! */
            if (!n->rep_has_max && ast_is_nullable_local(n->sub, 0)) {
                AstNode *ne = ast_strip_epsilon(gb, n->sub, 0);
                if (gb->status != TRIPI_GRAMMAR_OK) { ast_free(ne); return UINT32_MAX; }
                if (!ne) {
                    /* Body ONLY matches empty -> entire repetition matches only empty */
                    uint32_t r = gb_new_rule(gb);
                    if (r == UINT32_MAX || !gb_add_empty_prod(gb, r)) return UINT32_MAX;
                    return r;
                }
                uint32_t inner = gb_compile_ast(gb, ne, json_str_mode, depth + 1);
                ast_free(ne);
                if (inner == UINT32_MAX) return UINT32_MAX;
                /* Since original body could match empty, min repetitions can also be 0! */
                return gb_make_star(gb, inner);
            }
            uint32_t inner = gb_compile_ast(gb, n->sub, json_str_mode, depth + 1);
            if (inner == UINT32_MAX) return UINT32_MAX;
            return gb_make_repeat(gb, inner, n->rep_min, n->rep_has_max, n->rep_max);
        }
    }
    return UINT32_MAX;
}

/* ============================================================================
 * 7. Frontend: Regex Parser & Compiler (Anchored Full-Match & JSON Pattern)
 * ============================================================================ */

typedef struct {
    GramBuilder *gb;
    const char  *s;
    size_t       len;
    size_t       pos;
    int          depth;
} RegexParser;

static int parse_hex_digits(const char *s, size_t len, size_t pos, int count, uint32_t *out) {
    if (pos + (size_t)count > len) return -1;
    uint32_t v = 0u;
    for (int i = 0; i < count; i++) {
        char c = s[pos + (size_t)i];
        v <<= 4;
        if (c >= '0' && c <= '9')      v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(10 + c - 'A');
        else return -1;
    }
    *out = v;
    return 0;
}

static bool add_shorthand_class(CpRangeVec *v, char esc) {
    CpRangeVec tmp = {0};
    bool neg = false;
    switch (esc) {
        case 'd': return cprv_push(v, '0', '9');
        case 'D': neg = true; (void)cprv_push(&tmp, '0', '9'); break;
        case 'w':
            return cprv_push(v, '0', '9') && cprv_push(v, 'A', 'Z') &&
                   cprv_push(v, '_', '_') && cprv_push(v, 'a', 'z');
        case 'W':
            neg = true;
            (void)(cprv_push(&tmp, '0', '9') && cprv_push(&tmp, 'A', 'Z') &&
                   cprv_push(&tmp, '_', '_') && cprv_push(&tmp, 'a', 'z'));
            break;
        case 's':
            return cprv_push(v, ' ', ' ') && cprv_push(v, '\t', '\r');
        case 'S':
            neg = true;
            (void)(cprv_push(&tmp, ' ', ' ') && cprv_push(&tmp, '\t', '\r'));
            break;
        default:
            return false;
    }
    if (neg) {
        CpRangeVec inv = {0};
        bool ok = cprv_negate(&tmp, &inv);
        cprv_free(&tmp);
        if (!ok) { cprv_free(&inv); return false; }
        for (size_t i = 0u; i < inv.len; i++) {
            if (!cprv_push(v, inv.items[i].lo, inv.items[i].hi)) {
                cprv_free(&inv);
                return false;
            }
        }
        cprv_free(&inv);
        return true;
    }
    cprv_free(&tmp);
    return false;
}

static bool re_parse_escape_cp(RegexParser *p, uint32_t *out_cp, bool in_class, bool *is_shorthand, char *sh_ch) {
    *is_shorthand = false;
    if (p->pos >= p->len) {
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "dangling '\\' in regex");
        return false;
    }
    char c = p->s[p->pos++];
    switch (c) {
        case 'd': case 'D': case 'w': case 'W': case 's': case 'S':
            *is_shorthand = true;
            *sh_ch = c;
            return true;
        case 'n': *out_cp = '\n'; return true;
        case 'r': *out_cp = '\r'; return true;
        case 't': *out_cp = '\t'; return true;
        case 'f': *out_cp = '\f'; return true;
        case 'v': *out_cp = '\v'; return true;
        case 'b':
            if (in_class) { *out_cp = '\b'; return true; }
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED, "word boundary \\b is unsupported in regex");
            return false;
        case 'B':
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED, "word boundary \\B is unsupported in regex");
            return false;
        case '0':
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED, "NUL/octal escape \\0 is unsupported in regex");
            return false;
        case '1': case '2': case '3': case '4': case '5':
        case '6': case '7': case '8': case '9':
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED, "backreference \\%c is unsupported in regex", c);
            return false;
        case 'x': {
            uint32_t v = 0u;
            if (parse_hex_digits(p->s, p->len, p->pos, 2, &v) != 0) {
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid \\xHH escape in regex");
                return false;
            }
            p->pos += 2u;
            *out_cp = v;
            return true;
        }
        case 'u': {
            uint32_t v = 0u;
            if (parse_hex_digits(p->s, p->len, p->pos, 4, &v) != 0) {
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid \\uXXXX escape in regex");
                return false;
            }
            if (v >= 0xD800u && v <= 0xDFFFu) {
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "surrogate codepoint in \\uXXXX escape");
                return false;
            }
            p->pos += 4u;
            *out_cp = v;
            return true;
        }
        case 'p': case 'P': case 'k': case 'A': case 'Z': case 'z':
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED, "regex escape \\%c is unsupported", c);
            return false;
        default:
            /* Escaped metacharacter or literal punctuation */
            if ((unsigned char)c < 0x80u) {
                *out_cp = (uint32_t)(unsigned char)c;
                return true;
            }
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid escape in regex");
            return false;
    }
}

static AstNode *re_parse_alt(RegexParser *p);

static AstNode *re_parse_charclass(RegexParser *p) {
    p->pos++; /* skip '[' */
    bool neg = false;
    if (p->pos < p->len && p->s[p->pos] == '^') {
        neg = true;
        p->pos++;
    }
    CpRangeVec v = {0};
    bool first = true;
    while (p->pos < p->len) {
        if (!first && p->s[p->pos] == ']') {
            p->pos++;
            AstNode *n = ast_new(p->gb, AST_CHARCLASS);
            if (!n) { cprv_free(&v); return NULL; }
            if (neg) {
                if (!cprv_negate(&v, &n->ranges)) {
                    cprv_free(&v);
                    ast_free(n);
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM negating regex class");
                    return NULL;
                }
            } else {
                cprv_normalize(&v);
                n->ranges = v;
                memset(&v, 0, sizeof(v));
            }
            cprv_free(&v);
            if (n->ranges.len == 0u) {
                ast_free(n);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE, "empty regex character class");
                return NULL;
            }
            return n;
        }
        first = false;
        uint32_t cp1 = 0u;
        bool is_sh = false;
        char sh_c = 0;
        if (p->s[p->pos] == '\\') {
            p->pos++;
            if (!re_parse_escape_cp(p, &cp1, true, &is_sh, &sh_c)) {
                cprv_free(&v);
                return NULL;
            }
            if (is_sh) {
                if (!add_shorthand_class(&v, sh_c)) {
                    cprv_free(&v);
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM expanding shorthand class");
                    return NULL;
                }
                continue;
            }
        } else {
            int nlen = utf8_decode_cp(p->s + p->pos, p->len - p->pos, &cp1);
            if (nlen <= 0) {
                cprv_free(&v);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid UTF-8 in regex class");
                return NULL;
            }
            p->pos += (size_t)nlen;
        }

        if (p->pos + 1u < p->len && p->s[p->pos] == '-' && p->s[p->pos + 1u] != ']') {
            p->pos++; /* skip '-' */
            uint32_t cp2 = 0u;
            bool is_sh2 = false;
            char sh_c2 = 0;
            if (p->s[p->pos] == '\\') {
                p->pos++;
                if (!re_parse_escape_cp(p, &cp2, true, &is_sh2, &sh_c2)) {
                    cprv_free(&v);
                    return NULL;
                }
                if (is_sh2) {
                    cprv_free(&v);
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "shorthand class in range bound");
                    return NULL;
                }
            } else {
                int nlen = utf8_decode_cp(p->s + p->pos, p->len - p->pos, &cp2);
                if (nlen <= 0) {
                    cprv_free(&v);
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid UTF-8 in regex range");
                    return NULL;
                }
                p->pos += (size_t)nlen;
            }
            if (cp1 > cp2) {
                cprv_free(&v);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                        "inverted character range in regex");
                return NULL;
            }
            if (!cprv_push(&v, cp1, cp2)) {
                cprv_free(&v);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM adding regex range");
                return NULL;
            }
        } else {
            if (!cprv_push(&v, cp1, cp1)) {
                cprv_free(&v);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM adding regex char");
                return NULL;
            }
        }
    }
    cprv_free(&v);
    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "unterminated '[' in regex");
    return NULL;
}

static AstNode *re_parse_atom(RegexParser *p) {
    if (p->pos >= p->len) return NULL;
    char c = p->s[p->pos];
    if (c == '(') {
        if (p->depth >= (int)p->gb->limits.max_schema_depth) {
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "regex group nesting too deep");
            return NULL;
        }
        p->pos++;
        if (p->pos < p->len && p->s[p->pos] == '?') {
            if (p->pos + 1u < p->len && p->s[p->pos + 1u] == ':') {
                p->pos += 2u; /* non-capturing (?:...) */
            } else {
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                        "unsupported regex group construct '(?...'");
                return NULL;
            }
        }
        p->depth++;
        AstNode *inner = re_parse_alt(p);
        p->depth--;
        if (!inner) return NULL;
        if (p->pos >= p->len || p->s[p->pos] != ')') {
            ast_free(inner);
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "unclosed '(' in regex");
            return NULL;
        }
        p->pos++;
        return inner;
    }
    if (c == '[') {
        return re_parse_charclass(p);
    }
    if (c == '.') {
        p->pos++;
        AstNode *n = ast_new(p->gb, AST_CHARCLASS);
        if (!n) return NULL;
        /* Any valid UTF-8 codepoint except '\n' (and '\0' excluded by range start 1 for NUL safety) */
        if (!cprv_push(&n->ranges, 0x01u, 0x09u) ||
            !cprv_push(&n->ranges, 0x0Bu, 0x10FFFFu)) {
            ast_free(n);
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM building '.' class");
            return NULL;
        }
        return n;
    }
    if (c == '\\') {
        p->pos++;
        uint32_t cp = 0u;
        bool is_sh = false;
        char sh_c = 0;
        if (!re_parse_escape_cp(p, &cp, false, &is_sh, &sh_c)) return NULL;
        if (is_sh) {
            AstNode *n = ast_new(p->gb, AST_CHARCLASS);
            if (!n) return NULL;
            if (!add_shorthand_class(&n->ranges, sh_c)) {
                ast_free(n);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM building shorthand class");
                return NULL;
            }
            cprv_normalize(&n->ranges);
            return n;
        }
        uint8_t u8[4];
        int ulen = utf8_encode_cp(cp, u8);
        if (ulen <= 0) {
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid escaped codepoint in regex");
            return NULL;
        }
        AstNode *n = ast_new(p->gb, AST_BYTES);
        if (!n) return NULL;
        n->bytes = (char *)malloc((size_t)ulen);
        if (!n->bytes) {
            ast_free(n);
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM allocating regex literal");
            return NULL;
        }
        memcpy(n->bytes, u8, (size_t)ulen);
        n->bytes_len = (size_t)ulen;
        return n;
    }
    if (c == '^' || c == '$') {
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                "mid-expression anchor '%c' is unsupported in regex", c);
        return NULL;
    }
    if (c == '*' || c == '+' || c == '?' || c == '{' || c == ')') {
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                "unexpected quantifier or metacharacter '%c' in regex", c);
        return NULL;
    }
    uint32_t cp = 0u;
    int nlen = utf8_decode_cp(p->s + p->pos, p->len - p->pos, &cp);
    if (nlen <= 0) {
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid UTF-8 literal in regex");
        return NULL;
    }
    AstNode *n = ast_new(p->gb, AST_BYTES);
    if (!n) return NULL;
    n->bytes = (char *)malloc((size_t)nlen);
    if (!n->bytes) {
        ast_free(n);
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM allocating regex UTF-8 literal");
        return NULL;
    }
    memcpy(n->bytes, p->s + p->pos, (size_t)nlen);
    n->bytes_len = (size_t)nlen;
    p->pos += (size_t)nlen;
    return n;
}

static bool parse_u32_dec(const char *s, size_t len, size_t *io_pos, uint32_t *out) {
    size_t start = *io_pos;
    uint64_t v = 0u;
    while (*io_pos < len && isdigit((unsigned char)s[*io_pos])) {
        v = v * 10u + (uint64_t)(s[*io_pos] - '0');
        if (v > 1000000u) return false;
        (*io_pos)++;
    }
    if (*io_pos == start) return false;
    *out = (uint32_t)v;
    return true;
}

static AstNode *re_parse_quant(RegexParser *p) {
    AstNode *atom = re_parse_atom(p);
    if (!atom) return NULL;
    if (p->pos >= p->len) return atom;

    char c = p->s[p->pos];
    uint32_t min_r = 0u, max_r = 0u;
    bool has_q = false, has_max = false;

    if (c == '*') {
        p->pos++;
        has_q = true; min_r = 0u; has_max = false;
    } else if (c == '+') {
        p->pos++;
        has_q = true; min_r = 1u; has_max = false;
    } else if (c == '?') {
        p->pos++;
        has_q = true; min_r = 0u; has_max = true; max_r = 1u;
    } else if (c == '{') {
        size_t save = p->pos;
        p->pos++;
        uint32_t m = 0u;
        if (!parse_u32_dec(p->s, p->len, &p->pos, &m)) {
            ast_free(atom);
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "invalid '{m,n}' quantifier at offset %zu", save);
            return NULL;
        }
        min_r = m;
        if (p->pos < p->len && p->s[p->pos] == '}') {
            p->pos++;
            has_q = true; has_max = true; max_r = m;
        } else if (p->pos < p->len && p->s[p->pos] == ',') {
            p->pos++;
            if (p->pos < p->len && p->s[p->pos] == '}') {
                p->pos++;
                has_q = true; has_max = false;
            } else {
                uint32_t n = 0u;
                if (!parse_u32_dec(p->s, p->len, &p->pos, &n) ||
                    p->pos >= p->len || p->s[p->pos] != '}') {
                    ast_free(atom);
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                            "malformed '{m,n}' quantifier at offset %zu", save);
                    return NULL;
                }
                p->pos++;
                has_q = true; has_max = true; max_r = n;
            }
        } else {
            ast_free(atom);
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "unterminated '{' quantifier at offset %zu", save);
            return NULL;
        }
    }

    if (!has_q) return atom;

    /* Explicitly reject lazy/possessive modifiers and chained quantifiers */
    if (p->pos < p->len && (p->s[p->pos] == '?' || p->s[p->pos] == '+' ||
                            p->s[p->pos] == '*' || p->s[p->pos] == '{')) {
        ast_free(atom);
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                "lazy/possessive or chained quantifier '%c' is unsupported", p->s[p->pos]);
        return NULL;
    }
    if (has_max && min_r > max_r) {
        ast_free(atom);
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                "invalid regex quantifier {%u,%u}: min > max", min_r, max_r);
        return NULL;
    }
    if (min_r > p->gb->limits.max_repeat || (has_max && max_r > p->gb->limits.max_repeat)) {
        ast_free(atom);
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "regex quantifier exceeds max_repeat (%u)", p->gb->limits.max_repeat);
        return NULL;
    }

    AstNode *rep = ast_new(p->gb, AST_REPEAT);
    if (!rep) { ast_free(atom); return NULL; }
    rep->sub         = atom;
    rep->rep_min     = min_r;
    rep->rep_max     = max_r;
    rep->rep_has_max = has_max;
    return rep;
}

static AstNode *re_parse_seq(RegexParser *p) {
    AstNode *seq = ast_new(p->gb, AST_SEQ);
    if (!seq) return NULL;
    while (p->pos < p->len && p->s[p->pos] != '|' && p->s[p->pos] != ')') {
        AstNode *q = re_parse_quant(p);
        if (!q) { ast_free(seq); return NULL; }
        if (!ast_push_kid(p->gb, seq, q)) { ast_free(seq); return NULL; }
    }
    if (seq->n_kids == 0u) {
        ast_free(seq);
        return ast_new(p->gb, AST_EPS);
    }
    if (seq->n_kids == 1u) {
        AstNode *only = seq->kids[0];
        seq->kids[0] = NULL;
        seq->n_kids = 0u;
        ast_free(seq);
        return only;
    }
    return seq;
}

static AstNode *re_parse_alt(RegexParser *p) {
    AstNode *first = re_parse_seq(p);
    if (!first) return NULL;
    if (p->pos >= p->len || p->s[p->pos] != '|') return first;
    AstNode *alt = ast_new(p->gb, AST_ALT);
    if (!alt || !ast_push_kid(p->gb, alt, first)) {
        ast_free(alt);
        if (!alt) ast_free(first);
        return NULL;
    }
    while (p->pos < p->len && p->s[p->pos] == '|') {
        p->pos++;
        AstNode *branch = re_parse_seq(p);
        if (!branch || !ast_push_kid(p->gb, alt, branch)) {
            ast_free(alt);
            return NULL;
        }
    }
    return alt;
}

static uint32_t compile_regex_body(GramBuilder *gb, const char *regex, size_t len,
                                   bool json_str_mode) {
    /* Strip optional outer ^ / $ anchors (handling escaped \$ carefully!) */
    bool anchored_start = false;
    bool anchored_end   = false;
    size_t start = 0u;
    size_t end   = len;

    if (start < end && regex[start] == '^') {
        anchored_start = true;
        start++;
    }
    if (end > start && regex[end - 1u] == '$') {
        size_t bs_cnt = 0u;
        size_t k = end - 1u;
        while (k > start && regex[k - 1u] == '\\') { bs_cnt++; k--; }
        if ((bs_cnt & 1u) == 0u) {
            anchored_end = true;
            end--;
        }
    }

    RegexParser rp = { gb, regex + start, end - start, 0u, 0 };
    AstNode *ast = re_parse_alt(&rp);
    if (!ast) return UINT32_MAX;
    if (rp.pos != rp.len) {
        ast_free(ast);
        gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                "unexpected '%c' in regex at offset %zu", rp.s[rp.pos], start + rp.pos);
        return UINT32_MAX;
    }

    uint32_t body = gb_compile_ast(gb, ast, json_str_mode, 0);
    ast_free(ast);
    if (body == UINT32_MAX) return UINT32_MAX;

    if (!json_str_mode) {
        /* Standalone regex has anchored full-match semantics regardless of ^/$ */
        return body;
    }

    /* Inside JSON Schema pattern: unanchored unless ^ / $ present, wrapped in "..." */
    uint32_t any_star = UINT32_MAX;
    if (!anchored_start || !anchored_end) {
        uint32_t jch = gb_get_json_str_char(gb);
        any_star = gb_make_star(gb, jch);
        if (any_star == UINT32_MAX) return UINT32_MAX;
    }
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, elem_byte('"'))) { free(bp.elems); return UINT32_MAX; }
    if (!anchored_start && !bp_push_elem(gb, &bp, elem_rule(any_star))) {
        free(bp.elems); return UINT32_MAX;
    }
    if (!bp_push_elem(gb, &bp, elem_rule(body))) { free(bp.elems); return UINT32_MAX; }
    if (!anchored_end && !bp_push_elem(gb, &bp, elem_rule(any_star))) {
        free(bp.elems); return UINT32_MAX;
    }
    if (!bp_push_elem(gb, &bp, elem_byte('"')) || !gb_add_prod_move(gb, r, &bp)) {
        free(bp.elems); return UINT32_MAX;
    }
    return r;
}

/* ============================================================================
 * 8. Frontend: GBNF Parser & Compiler (llama.cpp-style BNF)
 * ============================================================================ */

typedef struct {
    char    *name;
    uint32_t rule_id;
    bool     defined;
} GbnfSym;

typedef struct {
    GramBuilder *gb;
    const char  *s;
    size_t       len;
    size_t       pos;
    int          depth;
    GbnfSym     *syms;
    size_t       n_syms;
    size_t       cap_syms;
} GbnfParser;

static void gbnf_syms_free(GbnfParser *p) {
    for (size_t i = 0u; i < p->n_syms; i++) free(p->syms[i].name);
    free(p->syms);
    p->syms = NULL;
    p->n_syms = p->cap_syms = 0u;
}

static bool gbnf_is_ident_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static bool gbnf_is_ident_cont(char c) {
    return gbnf_is_ident_start(c) || (c >= '0' && c <= '9') || c == '-';
}

static void gbnf_skip_ws(GbnfParser *p, bool skip_nl) {
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || (skip_nl && c == '\n')) {
            p->pos++;
        } else if (c == '#') {
            while (p->pos < p->len && p->s[p->pos] != '\n') p->pos++;
        } else {
            break;
        }
    }
}

/* Peek ahead to see if current position (after optional ws/nl/comments) starts "<ident> ::=" */
static bool gbnf_at_next_rule_def(const GbnfParser *p) {
    size_t i = p->pos;
    while (i < p->len) {
        char c = p->s[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { i++; continue; }
        if (c == '#') { while (i < p->len && p->s[i] != '\n') i++; continue; }
        break;
    }
    if (i >= p->len || !gbnf_is_ident_start(p->s[i])) return false;
    while (i < p->len && gbnf_is_ident_cont(p->s[i])) i++;
    while (i < p->len && (p->s[i] == ' ' || p->s[i] == '\t' || p->s[i] == '\r')) i++;
    return (i + 3u <= p->len && memcmp(p->s + i, "::=", 3u) == 0);
}

static uint32_t gbnf_intern_sym(GbnfParser *p, const char *name, size_t nlen, bool is_def) {
    for (size_t i = 0u; i < p->n_syms; i++) {
        if (strlen(p->syms[i].name) == nlen && memcmp(p->syms[i].name, name, nlen) == 0) {
            if (is_def) {
                if (p->syms[i].defined) {
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                            "duplicate GBNF rule '%s'", p->syms[i].name);
                    return UINT32_MAX;
                }
                p->syms[i].defined = true;
            }
            return p->syms[i].rule_id;
        }
    }
    uint32_t rid = gb_new_rule(p->gb);
    if (rid == UINT32_MAX) return UINT32_MAX;
    if (p->n_syms == p->cap_syms) {
        size_t ncap = p->cap_syms ? p->cap_syms * 2u : 16u;
        GbnfSym *ns = (GbnfSym *)realloc(p->syms, ncap * sizeof(GbnfSym));
        if (!ns) {
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM growing GBNF symbol table");
            return UINT32_MAX;
        }
        p->syms     = ns;
        p->cap_syms = ncap;
    }
    char *dup = (char *)malloc(nlen + 1u);
    if (!dup) {
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM duplicating GBNF rule name");
        return UINT32_MAX;
    }
    memcpy(dup, name, nlen);
    dup[nlen] = '\0';
    p->syms[p->n_syms].name    = dup;
    p->syms[p->n_syms].rule_id = rid;
    p->syms[p->n_syms].defined = is_def;
    p->n_syms++;
    return rid;
}

static bool gbnf_parse_escape(GbnfParser *p, uint32_t *out_cp) {
    if (p->pos >= p->len) {
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "unterminated escape in GBNF");
        return false;
    }
    char c = p->s[p->pos++];
    switch (c) {
        case 'n':  *out_cp = '\n'; return true;
        case 'r':  *out_cp = '\r'; return true;
        case 't':  *out_cp = '\t'; return true;
        case '\\': *out_cp = '\\'; return true;
        case '"':  *out_cp = '"';  return true;
        case ']':  *out_cp = ']';  return true;
        case '[':  *out_cp = '[';  return true;
        case '-':  *out_cp = '-';  return true;
        case 'x': {
            uint32_t v = 0u;
            if (parse_hex_digits(p->s, p->len, p->pos, 2, &v) != 0) {
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid \\xHH escape in GBNF");
                return false;
            }
            p->pos += 2u;
            *out_cp = v;
            return true;
        }
        case 'u': {
            uint32_t v = 0u;
            if (parse_hex_digits(p->s, p->len, p->pos, 4, &v) != 0 ||
                (v >= 0xD800u && v <= 0xDFFFu)) {
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid \\uXXXX escape in GBNF");
                return false;
            }
            p->pos += 4u;
            *out_cp = v;
            return true;
        }
        case 'U': {
            uint32_t v = 0u;
            if (parse_hex_digits(p->s, p->len, p->pos, 8, &v) != 0 ||
                v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) {
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid \\UXXXXXXXX escape in GBNF");
                return false;
            }
            p->pos += 8u;
            *out_cp = v;
            return true;
        }
        default:
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "unknown escape '\\%c' in GBNF", c);
            return false;
    }
}

static AstNode *gbnf_parse_alt(GbnfParser *p);

static AstNode *gbnf_parse_string(GbnfParser *p) {
    p->pos++; /* skip '"' */
    TriPiJsonBuf buf;
    tripi_jb_init(&buf, 32u);
    if (!buf.buf) {
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM building GBNF literal");
        return NULL;
    }
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == '"') {
            p->pos++;
            AstNode *n = ast_new(p->gb, AST_BYTES);
            if (!n) { tripi_jb_free(&buf); return NULL; }
            if (buf.len > 0u) {
                n->bytes = buf.buf;
                n->bytes_len = buf.len;
            } else {
                tripi_jb_free(&buf);
            }
            return n;
        }
        if (c == '\\') {
            p->pos++;
            uint32_t cp = 0u;
            if (!gbnf_parse_escape(p, &cp)) { tripi_jb_free(&buf); return NULL; }
            uint8_t u8[4];
            int ulen = utf8_encode_cp(cp, u8);
            if (ulen <= 0) {
                tripi_jb_free(&buf);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid codepoint in GBNF string");
                return NULL;
            }
            tripi_jb_raw(&buf, (const char *)u8, (size_t)ulen);
        } else {
            uint32_t cp = 0u;
            int nlen = utf8_decode_cp(p->s + p->pos, p->len - p->pos, &cp);
            if (nlen <= 0) {
                tripi_jb_free(&buf);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid UTF-8 in GBNF string");
                return NULL;
            }
            tripi_jb_raw(&buf, p->s + p->pos, (size_t)nlen);
            p->pos += (size_t)nlen;
        }
        if (!buf.buf) {
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM growing GBNF literal");
            return NULL;
        }
    }
    tripi_jb_free(&buf);
    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "unterminated GBNF string literal");
    return NULL;
}

static AstNode *gbnf_parse_charclass(GbnfParser *p) {
    p->pos++; /* skip '[' */
    bool neg = false;
    if (p->pos < p->len && p->s[p->pos] == '^') {
        neg = true;
        p->pos++;
    }
    CpRangeVec v = {0};
    bool first = true;
    while (p->pos < p->len) {
        if (!first && p->s[p->pos] == ']') {
            p->pos++;
            AstNode *n = ast_new(p->gb, AST_CHARCLASS);
            if (!n) { cprv_free(&v); return NULL; }
            if (neg) {
                if (!cprv_negate(&v, &n->ranges)) {
                    cprv_free(&v); ast_free(n);
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM negating GBNF class");
                    return NULL;
                }
            } else {
                cprv_normalize(&v);
                n->ranges = v;
                memset(&v, 0, sizeof(v));
            }
            cprv_free(&v);
            if (n->ranges.len == 0u) {
                ast_free(n);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE, "empty GBNF character class");
                return NULL;
            }
            return n;
        }
        first = false;
        uint32_t cp1 = 0u;
        if (p->s[p->pos] == '\\') {
            p->pos++;
            if (!gbnf_parse_escape(p, &cp1)) { cprv_free(&v); return NULL; }
        } else {
            int nlen = utf8_decode_cp(p->s + p->pos, p->len - p->pos, &cp1);
            if (nlen <= 0) {
                cprv_free(&v);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid UTF-8 in GBNF class");
                return NULL;
            }
            p->pos += (size_t)nlen;
        }
        if (p->pos + 1u < p->len && p->s[p->pos] == '-' && p->s[p->pos + 1u] != ']') {
            p->pos++;
            uint32_t cp2 = 0u;
            if (p->s[p->pos] == '\\') {
                p->pos++;
                if (!gbnf_parse_escape(p, &cp2)) { cprv_free(&v); return NULL; }
            } else {
                int nlen = utf8_decode_cp(p->s + p->pos, p->len - p->pos, &cp2);
                if (nlen <= 0) {
                    cprv_free(&v);
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid UTF-8 in GBNF range");
                    return NULL;
                }
                p->pos += (size_t)nlen;
            }
            if (cp1 > cp2) {
                cprv_free(&v);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "inverted GBNF char range");
                return NULL;
            }
            if (!cprv_push(&v, cp1, cp2)) {
                cprv_free(&v);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM adding GBNF range");
                return NULL;
            }
        } else {
            if (!cprv_push(&v, cp1, cp1)) {
                cprv_free(&v);
                gb_fail(p->gb, TRIPI_GRAMMAR_ERR_OOM, "OOM adding GBNF char");
                return NULL;
            }
        }
    }
    cprv_free(&v);
    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "unterminated '[' in GBNF");
    return NULL;
}

static AstNode *gbnf_parse_atom(GbnfParser *p) {
    gbnf_skip_ws(p, p->depth > 0);
    if (p->pos >= p->len) return NULL;
    char c = p->s[p->pos];
    if (c == '"') return gbnf_parse_string(p);
    if (c == '[') return gbnf_parse_charclass(p);
    if (c == '(') {
        if (p->depth >= (int)p->gb->limits.max_schema_depth) {
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "GBNF group nesting too deep");
            return NULL;
        }
        p->pos++;
        p->depth++;
        AstNode *inner = gbnf_parse_alt(p);
        p->depth--;
        if (!inner) return NULL;
        gbnf_skip_ws(p, true);
        if (p->pos >= p->len || p->s[p->pos] != ')') {
            ast_free(inner);
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "unclosed '(' in GBNF");
            return NULL;
        }
        p->pos++;
        return inner;
    }
    if (gbnf_is_ident_start(c)) {
        size_t start = p->pos;
        while (p->pos < p->len && gbnf_is_ident_cont(p->s[p->pos])) p->pos++;
        size_t nlen = p->pos - start;
        uint32_t rid = gbnf_intern_sym(p, p->s + start, nlen, false);
        if (rid == UINT32_MAX) return NULL;
        AstNode *n = ast_new(p->gb, AST_RULE_REF);
        if (!n) return NULL;
        n->rule_id = rid;
        return n;
    }
    if (c == '!' || c == '&' || c == '<') {
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                "unsupported GBNF operator '%c'", c);
        return NULL;
    }
    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
            "unexpected character '%c' in GBNF at offset %zu", c, p->pos);
    return NULL;
}

static AstNode *gbnf_parse_quant(GbnfParser *p) {
    AstNode *atom = gbnf_parse_atom(p);
    if (!atom) return NULL;
    if (p->pos >= p->len) return atom;

    char c = p->s[p->pos];
    uint32_t min_r = 0u, max_r = 0u;
    bool has_q = false, has_max = false;
    if (c == '*')      { p->pos++; has_q = true; min_r = 0u; has_max = false; }
    else if (c == '+') { p->pos++; has_q = true; min_r = 1u; has_max = false; }
    else if (c == '?') { p->pos++; has_q = true; min_r = 0u; has_max = true; max_r = 1u; }
    else if (c == '{') {
        size_t save = p->pos;
        p->pos++;
        uint32_t m = 0u;
        if (!parse_u32_dec(p->s, p->len, &p->pos, &m)) {
            ast_free(atom);
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "invalid GBNF '{m,n}' at offset %zu", save);
            return NULL;
        }
        min_r = m;
        if (p->pos < p->len && p->s[p->pos] == '}') {
            p->pos++;
            has_q = true; has_max = true; max_r = m;
        } else if (p->pos < p->len && p->s[p->pos] == ',') {
            p->pos++;
            if (p->pos < p->len && p->s[p->pos] == '}') {
                p->pos++;
                has_q = true; has_max = false;
            } else {
                uint32_t n = 0u;
                if (!parse_u32_dec(p->s, p->len, &p->pos, &n) ||
                    p->pos >= p->len || p->s[p->pos] != '}') {
                    ast_free(atom);
                    gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                            "malformed GBNF '{m,n}' at offset %zu", save);
                    return NULL;
                }
                p->pos++;
                has_q = true; has_max = true; max_r = n;
            }
        } else {
            ast_free(atom);
            gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "unterminated GBNF '{' at offset %zu", save);
            return NULL;
        }
    }
    if (!has_q) return atom;
    if (has_max && min_r > max_r) {
        ast_free(atom);
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                "invalid GBNF quantifier {%u,%u}", min_r, max_r);
        return NULL;
    }
    if (min_r > p->gb->limits.max_repeat || (has_max && max_r > p->gb->limits.max_repeat)) {
        ast_free(atom);
        gb_fail(p->gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "GBNF quantifier exceeds max_repeat (%u)", p->gb->limits.max_repeat);
        return NULL;
    }
    AstNode *rep = ast_new(p->gb, AST_REPEAT);
    if (!rep) { ast_free(atom); return NULL; }
    rep->sub         = atom;
    rep->rep_min     = min_r;
    rep->rep_max     = max_r;
    rep->rep_has_max = has_max;
    return rep;
}

static AstNode *gbnf_parse_seq(GbnfParser *p) {
    AstNode *seq = ast_new(p->gb, AST_SEQ);
    if (!seq) return NULL;
    for (;;) {
        gbnf_skip_ws(p, p->depth > 0);
        if (p->pos >= p->len) break;
        char c = p->s[p->pos];
        if (c == '|' || c == ')') break;
        if (c == '\n') {
            if (p->depth == 0) {
                /* Continue rule body across newline ONLY if next non-blank line is NOT a new rule */
                if (gbnf_at_next_rule_def(p)) break;
                /* Check if next non-blank token is '|' or EOF */
                size_t save = p->pos;
                gbnf_skip_ws(p, true);
                if (p->pos >= p->len || p->s[p->pos] == '|') break;
                if (gbnf_at_next_rule_def(p)) { p->pos = save; break; }
                /* Otherwise multi-line continuation inside rule body */
            } else {
                p->pos++;
                continue;
            }
        }
        AstNode *q = gbnf_parse_quant(p);
        if (!q) { ast_free(seq); return NULL; }
        if (!ast_push_kid(p->gb, seq, q)) { ast_free(seq); return NULL; }
    }
    if (seq->n_kids == 0u) {
        ast_free(seq);
        return ast_new(p->gb, AST_EPS);
    }
    if (seq->n_kids == 1u) {
        AstNode *only = seq->kids[0];
        seq->kids[0] = NULL;
        seq->n_kids = 0u;
        ast_free(seq);
        return only;
    }
    return seq;
}

static AstNode *gbnf_parse_alt(GbnfParser *p) {
    AstNode *first = gbnf_parse_seq(p);
    if (!first) return NULL;
    gbnf_skip_ws(p, p->depth > 0);
    if (p->pos >= p->len || p->s[p->pos] != '|') return first;

    AstNode *alt = ast_new(p->gb, AST_ALT);
    if (!alt || !ast_push_kid(p->gb, alt, first)) {
        ast_free(alt);
        if (!alt) ast_free(first);
        return NULL;
    }
    while (p->pos < p->len && p->s[p->pos] == '|') {
        p->pos++;
        AstNode *branch = gbnf_parse_seq(p);
        if (!branch || !ast_push_kid(p->gb, alt, branch)) {
            ast_free(alt);
            return NULL;
        }
        gbnf_skip_ws(p, p->depth > 0);
    }
    return alt;
}

static uint32_t compile_gbnf_program(GramBuilder *gb, const char *gbnf, size_t len) {
    GbnfParser p;
    memset(&p, 0, sizeof(p));
    p.gb  = gb;
    p.s   = gbnf;
    p.len = len;

    while (gb->status == TRIPI_GRAMMAR_OK) {
        gbnf_skip_ws(&p, true);
        if (p.pos >= p.len) break;
        if (!gbnf_is_ident_start(p.s[p.pos])) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "expected GBNF rule identifier at offset %zu", p.pos);
            break;
        }
        size_t start = p.pos;
        while (p.pos < p.len && gbnf_is_ident_cont(p.s[p.pos])) p.pos++;
        size_t nlen = p.pos - start;
        gbnf_skip_ws(&p, false);
        if (p.pos + 3u > p.len || memcmp(p.s + p.pos, "::=", 3u) != 0) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "expected '::=' after rule name at offset %zu", p.pos);
            break;
        }
        p.pos += 3u;
        uint32_t rid = gbnf_intern_sym(&p, p.s + start, nlen, true);
        if (rid == UINT32_MAX) break;

        AstNode *rhs = gbnf_parse_alt(&p);
        if (!rhs) break;
        if (rhs->kind == AST_ALT) {
            for (size_t i = 0u; i < rhs->n_kids; i++) {
                BuildProd bp = {0};
                if (!gb_emit_ast_into_prod(gb, &bp, rhs->kids[i], false, 0)) {
                    free(bp.elems);
                    break;
                }
                if (!gb_add_prod_move(gb, rid, &bp)) break;
            }
        } else {
            BuildProd bp = {0};
            if (gb_emit_ast_into_prod(gb, &bp, rhs, false, 0)) {
                (void)gb_add_prod_move(gb, rid, &bp);
            } else {
                free(bp.elems);
            }
        }
        ast_free(rhs);
    }

    uint32_t root_id = UINT32_MAX;
    if (gb->status == TRIPI_GRAMMAR_OK) {
        for (size_t i = 0u; i < p.n_syms; i++) {
            if (!p.syms[i].defined) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                        "undefined GBNF rule '%s'", p.syms[i].name);
                break;
            }
            if (strcmp(p.syms[i].name, "root") == 0) {
                root_id = p.syms[i].rule_id;
            }
        }
        if (gb->status == TRIPI_GRAMMAR_OK && root_id == UINT32_MAX) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "GBNF grammar must define a 'root' rule");
        }
    }
    gbnf_syms_free(&p);
    return root_id;
}

/* ============================================================================
 * 9. Frontend: JSON Schema Compiler (Documented Bounded Subset)
 * ============================================================================ */

/* Exact decimal range compiler for integer minimum/maximum bounds */
static bool decimal_emit_box(GramBuilder *gb, uint32_t target_rule,
                             const char *prefix, int plen,
                             const char *sa, const char *sb, int rem) {
    if (!gb_charge(gb, 1u)) return false;
    if (rem == 1) {
        BuildProd bp = {0};
        if (plen > 0 && !bp_push_bytes(gb, &bp, prefix, (size_t)plen)) {
            free(bp.elems); return false;
        }
        if (!bp_push_elem(gb, &bp, elem_range((uint8_t)sa[0], (uint8_t)sb[0]))) {
            free(bp.elems); return false;
        }
        return gb_add_prod_move(gb, target_rule, &bp);
    }

    char next_pre[24];
    for (int i = 0; i < plen; i++) next_pre[i] = prefix[i];

    if (sa[0] == sb[0]) {
        next_pre[plen] = sa[0];
        return decimal_emit_box(gb, target_rule, next_pre, plen + 1, sa + 1, sb + 1, rem - 1);
    }

    bool a_tail_zero = true;
    for (int i = 1; i < rem; i++) {
        if (sa[i] != '0') { a_tail_zero = false; break; }
    }
    bool b_tail_nine = true;
    for (int i = 1; i < rem; i++) {
        if (sb[i] != '9') { b_tail_nine = false; break; }
    }

    uint8_t lo0 = (uint8_t)sa[0];
    uint8_t hi0 = (uint8_t)sb[0];
    static const char nines[24] = "99999999999999999999999";
    static const char zeros[24] = "00000000000000000000000";

    if (!a_tail_zero) {
        next_pre[plen] = sa[0];
        if (!decimal_emit_box(gb, target_rule, next_pre, plen + 1, sa + 1, nines, rem - 1)) {
            return false;
        }
        lo0 = (uint8_t)(sa[0] + 1);
    }
    if (!b_tail_nine) {
        hi0 = (uint8_t)(sb[0] - 1);
    }
    if (lo0 <= hi0) {
        BuildProd bp = {0};
        if (plen > 0 && !bp_push_bytes(gb, &bp, prefix, (size_t)plen)) {
            free(bp.elems); return false;
        }
        if (!bp_push_elem(gb, &bp, elem_range(lo0, hi0))) { free(bp.elems); return false; }
        for (int i = 1; i < rem; i++) {
            if (!bp_push_elem(gb, &bp, elem_range('0', '9'))) { free(bp.elems); return false; }
        }
        if (!gb_add_prod_move(gb, target_rule, &bp)) return false;
    }
    if (!b_tail_nine) {
        next_pre[plen] = sb[0];
        if (!decimal_emit_box(gb, target_rule, next_pre, plen + 1, zeros, sb + 1, rem - 1)) {
            return false;
        }
    }
    return true;
}

static bool gb_emit_u64_range(GramBuilder *gb, uint32_t target_rule,
                              uint64_t lo, uint64_t hi, bool neg_prefix) {
    char sa[24], sb[24];
    int la = snprintf(sa, sizeof(sa), "%llu", (unsigned long long)lo);
    int lb = snprintf(sb, sizeof(sb), "%llu", (unsigned long long)hi);
    if (la <= 0 || lb <= 0) return false;
    char pre[24] = {0};
    int plen = 0;
    if (neg_prefix) pre[plen++] = '-';

    if (la == lb) {
        return decimal_emit_box(gb, target_rule, pre, plen, sa, sb, la);
    }
    static const char nines[24] = "99999999999999999999999";
    static const char zeros[24] = "00000000000000000000000";
    /* [lo, 10^la - 1] */
    if (!decimal_emit_box(gb, target_rule, pre, plen, sa, nines, la)) return false;
    /* Intermediate lengths: [1-9][0-9]{L-1} */
    for (int L = la + 1; L < lb; L++) {
        BuildProd bp = {0};
        if (plen > 0 && !bp_push_bytes(gb, &bp, pre, (size_t)plen)) {
            free(bp.elems); return false;
        }
        if (!bp_push_elem(gb, &bp, elem_range('1', '9'))) { free(bp.elems); return false; }
        for (int k = 1; k < L; k++) {
            if (!bp_push_elem(gb, &bp, elem_range('0', '9'))) { free(bp.elems); return false; }
        }
        if (!gb_add_prod_move(gb, target_rule, &bp)) return false;
    }
    /* [10^(lb-1), hi] */
    char lo_b[24];
    lo_b[0] = '1';
    memcpy(lo_b + 1, zeros, (size_t)(lb - 1));
    lo_b[lb] = '\0';
    return decimal_emit_box(gb, target_rule, pre, plen, lo_b, sb, lb);
}

static uint64_t neg_i64_mag(int64_t v) {
    /* Safe unsigned magnitude for v < 0 without UB on INT64_MIN */
    return (uint64_t)(-(v + 1)) + 1ULL;
}

static uint32_t gb_compile_int_bounds(GramBuilder *gb, bool has_min, int64_t min_v,
                                      bool has_max, int64_t max_v) {
    if (!has_min && !has_max) return gb_get_json_int(gb);
    const int64_t lim_lo = -999999999999999LL;
    const int64_t lim_hi =  999999999999999LL;
    int64_t lo = has_min ? min_v : lim_lo;
    int64_t hi = has_max ? max_v : lim_hi;
    if (lo > hi) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
                "integer minimum (%lld) > maximum (%lld)", (long long)lo, (long long)hi);
        return UINT32_MAX;
    }
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    if (hi < 0) {
        if (!gb_emit_u64_range(gb, r, neg_i64_mag(hi), neg_i64_mag(lo), true)) return UINT32_MAX;
    } else if (lo >= 0) {
        if (!gb_emit_u64_range(gb, r, (uint64_t)lo, (uint64_t)hi, false)) return UINT32_MAX;
    } else {
        if (!gb_emit_u64_range(gb, r, 1ULL, neg_i64_mag(lo), true)) return UINT32_MAX;
        if (!gb_emit_u64_range(gb, r, 0ULL, (uint64_t)hi, false)) return UINT32_MAX;
    }
    return r;
}

/* Build a JSON string rule excluding a finite set of forbidden property key strings
 * (ensures additionalProperties never collides with known properties keys). */
typedef struct KeyTrieNode {
    uint8_t             ch;
    bool                is_forbidden;
    struct KeyTrieNode *first_child;
    struct KeyTrieNode *next_sibling;
} KeyTrieNode;

static void kt_free(KeyTrieNode *n) {
    if (!n) return;
    kt_free(n->first_child);
    kt_free(n->next_sibling);
    free(n);
}

static bool kt_insert(KeyTrieNode *root, const char *s, size_t len) {
    KeyTrieNode *cur = root;
    for (size_t i = 0u; i < len; i++) {
        uint8_t c = (uint8_t)s[i];
        KeyTrieNode *ch = cur->first_child;
        while (ch && ch->ch != c) ch = ch->next_sibling;
        if (!ch) {
            ch = (KeyTrieNode *)calloc(1u, sizeof(KeyTrieNode));
            if (!ch) return false;
            ch->ch = c;
            ch->next_sibling = cur->first_child;
            cur->first_child = ch;
        }
        cur = ch;
    }
    cur->is_forbidden = true;
    return true;
}

static uint32_t kt_compile_node(GramBuilder *gb, const KeyTrieNode *node,
                                uint32_t any_tail, uint32_t utf8_multi, int depth) {
    if (depth > 128) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "property exclusion trie too deep");
        return UINT32_MAX;
    }
    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;

    if (!node->is_forbidden) {
        if (!gb_add_empty_prod(gb, r)) return UINT32_MAX;
    }

    /* ASCII printable chars [0x20..0x7F] excluding '"', '\\', and child bytes */
    ByteSet other_ascii;
    bs_zero(&other_ascii);
    bs_set_range(&other_ascii, 0x20u, 0x7Fu);
    other_ascii.w['"' >> 6]  &= ~(1ULL << ('"' & 63u));
    other_ascii.w['\\' >> 6] &= ~(1ULL << ('\\' & 63u));

    bool has_non_ascii_child = false;
    for (const KeyTrieNode *ch = node->first_child; ch; ch = ch->next_sibling) {
        if (ch->ch < 0x80u) {
            other_ascii.w[ch->ch >> 6] &= ~(1ULL << (ch->ch & 63u));
        } else {
            has_non_ascii_child = true;
        }
        uint32_t sub = kt_compile_node(gb, ch, any_tail, utf8_multi, depth + 1);
        if (sub == UINT32_MAX) return UINT32_MAX;
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte(ch->ch)) ||
            !bp_push_elem(gb, &bp, elem_rule(sub)) ||
            !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    }

    if (!bs_empty(&other_ascii)) {
        uint32_t si = gb_intern_byte_set(gb, &other_ascii);
        if (si == UINT32_MAX) return UINT32_MAX;
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_set(si)) ||
            !bp_push_elem(gb, &bp, elem_rule(any_tail)) ||
            !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    if (!has_non_ascii_child && utf8_multi != UINT32_MAX) {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(utf8_multi)) ||
            !bp_push_elem(gb, &bp, elem_rule(any_tail)) ||
            !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    }
    return r;
}

static uint32_t gb_make_extra_key_rule(GramBuilder *gb, char *const *known_keys, size_t n_keys) {
    if (n_keys == 0u) return gb_get_json_string(gb);
    /* Only build exclusion trie if keys are ASCII & bounded in total length */
    size_t total_len = 0u;
    bool all_simple_ascii = true;
    for (size_t i = 0u; i < n_keys; i++) {
        size_t kl = strlen(known_keys[i]);
        total_len += kl;
        for (size_t j = 0u; j < kl; j++) {
            uint8_t c = (uint8_t)known_keys[i][j];
            if (c < 0x20u || c >= 0x80u || c == '"' || c == '\\') {
                all_simple_ascii = false;
                break;
            }
        }
    }
    if (!all_simple_ascii || total_len > 256u) {
        if (gb->limits.strict) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                    "additionalProperties with %s known keys cannot be strictly excluded",
                    !all_simple_ascii ? "non-ASCII/escaped" : "total length > 256 bytes");
            return UINT32_MAX;
        }
        return gb_get_json_string(gb);
    }

    KeyTrieNode *root = (KeyTrieNode *)calloc(1u, sizeof(KeyTrieNode));
    if (!root) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM allocating property trie");
        return UINT32_MAX;
    }
    for (size_t i = 0u; i < n_keys; i++) {
        if (!kt_insert(root, known_keys[i], strlen(known_keys[i]))) {
            kt_free(root);
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM building property trie");
            return UINT32_MAX;
        }
    }

    /* Unescaped UTF-8 chars for tail (guarantees no escape aliasing of known keys) */
    CpRangeVec unesc = {0};
    CpRangeVec multi = {0};
    bool ok = cprv_push(&unesc, 0x20u, 0x21u) &&
              cprv_push(&unesc, 0x23u, 0x5Bu) &&
              cprv_push(&unesc, 0x5Du, 0x10FFFFu) &&
              cprv_push(&multi, 0x80u, 0x10FFFFu);
    if (!ok) {
        cprv_free(&unesc); cprv_free(&multi); kt_free(root);
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM building extra-key charset");
        return UINT32_MAX;
    }
    uint32_t r_unesc = gb_compile_cp_ranges(gb, &unesc, false);
    uint32_t r_multi = gb_compile_cp_ranges(gb, &multi, false);
    cprv_free(&unesc);
    cprv_free(&multi);
    uint32_t any_tail = (r_unesc != UINT32_MAX) ? gb_make_star(gb, r_unesc) : UINT32_MAX;
    uint32_t body     = (any_tail != UINT32_MAX) ? kt_compile_node(gb, root, any_tail, r_multi, 0) : UINT32_MAX;
    kt_free(root);
    if (body == UINT32_MAX) return UINT32_MAX;

    uint32_t r = gb_new_rule(gb);
    if (r == UINT32_MAX) return UINT32_MAX;
    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, elem_byte('"')) ||
        !bp_push_elem(gb, &bp, elem_rule(body)) ||
        !bp_push_elem(gb, &bp, elem_byte('"')) ||
        !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    return r;
}

typedef struct {
    const TriPiJson *target;
    uint32_t         rule_id;
} RefCacheEntry;

typedef struct {
    GramBuilder     *gb;
    const TriPiJson *root_schema;
    const TriPiJson *ref_stack[TRIPI_GRAMMAR_HARD_MAX_SCHEMA_DEPTH + 4];
    int              ref_depth;
    RefCacheEntry   *ref_cache;
    size_t           n_ref_cache;
    size_t           cap_ref_cache;
} SchemaCtx;

static void schema_ctx_free(SchemaCtx *sc) {
    free(sc->ref_cache);
    sc->ref_cache = NULL;
    sc->n_ref_cache = sc->cap_ref_cache = 0u;
}

static bool schema_keyword_supported(const char *k) {
    static const char *const allowed[] = {
        /* Validation subset */
        "type", "properties", "required", "additionalProperties",
        "items", "minItems", "maxItems", "minLength", "maxLength",
        "minimum", "maximum", "enum", "const", "pattern",
        "anyOf", "oneOf", "$defs", "definitions", "$ref",
        /* Non-validating annotations */
        "$schema", "$id", "title", "description", "default",
        "examples", "$comment", "readOnly", "writeOnly", "deprecated",
    };
    for (size_t i = 0u; i < sizeof(allowed) / sizeof(allowed[0]); i++) {
        if (strcmp(k, allowed[i]) == 0) return true;
    }
    return false;
}

static bool json_type_matches_name(const TriPiJson *val, const char *tname) {
    if (!val || !tname) return false;
    if (strcmp(tname, "object") == 0)  return val->type == TRIPI_JSON_OBJECT;
    if (strcmp(tname, "array") == 0)   return val->type == TRIPI_JSON_ARRAY;
    if (strcmp(tname, "string") == 0)  return val->type == TRIPI_JSON_STRING;
    if (strcmp(tname, "boolean") == 0) return val->type == TRIPI_JSON_BOOL;
    if (strcmp(tname, "null") == 0)    return val->type == TRIPI_JSON_NULL;
    if (strcmp(tname, "number") == 0)  return val->type == TRIPI_JSON_NUMBER;
    if (strcmp(tname, "integer") == 0) {
        return val->type == TRIPI_JSON_NUMBER && isfinite(val->v.num) &&
               trunc(val->v.num) == val->v.num;
    }
    return false;
}

static bool is_valid_schema_type_name(const char *t) {
    return strcmp(t, "object") == 0 || strcmp(t, "array") == 0 ||
           strcmp(t, "string") == 0 || strcmp(t, "integer") == 0 ||
           strcmp(t, "number") == 0 || strcmp(t, "boolean") == 0 ||
           strcmp(t, "null") == 0;
}

/* Resolve local JSON Pointer "#/$defs/<name>" or "#/definitions/<name>" with RFC 6901 unescaping */
static const TriPiJson *schema_resolve_ref(SchemaCtx *sc, const char *ref_str) {
    if (!ref_str || !ref_str[0]) {
        gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "empty $ref string");
        return NULL;
    }
    if (strcmp(ref_str, "#") == 0) {
        gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_SCHEMA_CYCLE,
                "recursive root $ref '#' is rejected");
        return NULL;
    }
    if (ref_str[0] != '#') {
        gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                "remote/external $ref '%s' is unsupported", ref_str);
        return NULL;
    }
    const char *container_key = NULL;
    const char *rest = NULL;
    if (strncmp(ref_str, "#/$defs/", 8u) == 0) {
        container_key = "$defs";
        rest = ref_str + 8u;
    } else if (strncmp(ref_str, "#/definitions/", 14u) == 0) {
        container_key = "definitions";
        rest = ref_str + 14u;
    } else {
        gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                "only local '#/$defs/...' and '#/definitions/...' $ref targets are supported (got '%s')",
                ref_str);
        return NULL;
    }
    if (!rest[0]) {
        gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "empty $ref name in '%s'", ref_str);
        return NULL;
    }

    const TriPiJson *cur = tripi_json_get(sc->root_schema, container_key);
    if (!cur || cur->type != TRIPI_JSON_OBJECT) {
        gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                "$ref '%s' container '%s' not found", ref_str, container_key);
        return NULL;
    }

    /* Walk pointer segments separated by '/' */
    const char *p = rest;
    while (*p) {
        const char *slash = strchr(p, '/');
        size_t slen = slash ? (size_t)(slash - p) : strlen(p);
        char seg[256];
        size_t out = 0u;
        for (size_t i = 0u; i < slen; i++) {
            if (out + 1u >= sizeof(seg)) {
                gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "$ref segment too long");
                return NULL;
            }
            if (p[i] == '~') {
                if (i + 1u >= slen || (p[i + 1u] != '0' && p[i + 1u] != '1')) {
                    gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "invalid ~ escape in $ref");
                    return NULL;
                }
                seg[out++] = (p[i + 1u] == '1') ? '/' : '~';
                i++;
            } else {
                seg[out++] = p[i];
            }
        }
        seg[out] = '\0';
        cur = tripi_json_get(cur, seg);
        if (!cur) {
            gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "unresolved local $ref '%s'", ref_str);
            return NULL;
        }
        p = slash ? (slash + 1) : (p + slen);
    }

    if (cur->type != TRIPI_JSON_OBJECT) {
        gb_fail(sc->gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                "$ref '%s' target must be a schema object", ref_str);
        return NULL;
    }
    return cur;
}

static bool json_as_nonneg_u32(const TriPiJson *j, uint32_t *out) {
    if (!j || j->type != TRIPI_JSON_NUMBER) return false;
    int64_t iv = 0;
    if (!tripi_json_as_i64_exact(j, &iv) || iv < 0 || iv > (int64_t)UINT32_MAX) return false;
    *out = (uint32_t)iv;
    return true;
}

static uint32_t compile_schema_node(SchemaCtx *sc, const TriPiJson *schema, int depth);

static uint32_t compile_schema_const_or_enum_val(GramBuilder *gb, const TriPiJson *val) {
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 64u);
    if (!jb.buf) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM serializing const/enum value");
        return UINT32_MAX;
    }
    tripi_jb_json(&jb, val);
    if (!jb.buf) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM growing const/enum buffer");
        return UINT32_MAX;
    }
    uint32_t r = gb_new_rule(gb);
    if (r != UINT32_MAX) {
        if (!gb_add_bytes_prod(gb, r, jb.buf, jb.len)) r = UINT32_MAX;
    }
    tripi_jb_free(&jb);
    return r;
}

static uint32_t compile_schema_object_type(SchemaCtx *sc, const TriPiJson *schema, int depth) {
    GramBuilder *gb = sc->gb;
    uint32_t ws = gb_get_ws(gb);
    if (ws == UINT32_MAX) return UINT32_MAX;

    const TriPiJson *props = tripi_json_get(schema, "properties");
    const TriPiJson *req   = tripi_json_get(schema, "required");
    const TriPiJson *addp  = tripi_json_get(schema, "additionalProperties");

    if (props && props->type != TRIPI_JSON_OBJECT) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'properties' must be an object");
        return UINT32_MAX;
    }
    if (req && req->type != TRIPI_JSON_ARRAY) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'required' must be an array");
        return UINT32_MAX;
    }

    bool allow_addl = true;
    const TriPiJson *addl_schema = NULL;
    if (addp) {
        if (addp->type == TRIPI_JSON_BOOL) {
            allow_addl = addp->v.b;
        } else if (addp->type == TRIPI_JSON_OBJECT) {
            allow_addl = true;
            addl_schema = addp;
        } else {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                    "'additionalProperties' must be a boolean or schema object");
            return UINT32_MAX;
        }
    }

    /* Collect all known properties + any required keys not explicitly in properties */
    size_t n_prop_decl = props ? props->v.obj.len : 0u;
    size_t n_req_decl  = req ? req->v.arr.len : 0u;
    size_t max_k = n_prop_decl + n_req_decl;
    if (max_k > 256u) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "too many object properties (>256)");
        return UINT32_MAX;
    }

    char **keys           = NULL;
    uint32_t *kv_rules    = NULL;
    bool *is_req          = NULL;
    size_t n_keys         = 0u;

    if (max_k > 0u) {
        keys     = (char **)calloc(max_k, sizeof(char *));
        kv_rules = (uint32_t *)calloc(max_k, sizeof(uint32_t));
        is_req   = (bool *)calloc(max_k, sizeof(bool));
        if (!keys || !kv_rules || !is_req) {
            free(keys); free(kv_rules); free(is_req);
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM allocating object property tables");
            return UINT32_MAX;
        }
    }

    /* Add declared properties */
    for (size_t i = 0u; i < n_prop_decl; i++) {
        keys[n_keys] = props->v.obj.keys[i];
        is_req[n_keys] = false;
        n_keys++;
    }

    /* Validate & mark required keys */
    for (size_t i = 0u; i < n_req_decl; i++) {
        const TriPiJson *rk = req->v.arr.items[i];
        if (!rk || rk->type != TRIPI_JSON_STRING || !rk->v.str.s) {
            free(keys); free(kv_rules); free(is_req);
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'required' entries must be strings");
            return UINT32_MAX;
        }
        bool found = false;
        for (size_t j = 0u; j < n_keys; j++) {
            if (strcmp(keys[j], rk->v.str.s) == 0) {
                is_req[j] = true;
                found = true;
                break;
            }
        }
        if (!found) {
            if (!allow_addl) {
                free(keys); free(kv_rules); free(is_req);
                gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
                        "required property '%s' forbidden by additionalProperties:false",
                        rk->v.str.s);
                return UINT32_MAX;
            }
            keys[n_keys] = rk->v.str.s;
            is_req[n_keys] = true;
            n_keys++;
        }
    }

    /* Compile value rule & kv rule for each property */
    uint32_t addl_val_rule = UINT32_MAX;
    if (allow_addl) {
        addl_val_rule = addl_schema ? compile_schema_node(sc, addl_schema, depth + 1)
                                    : gb_get_json_value(gb);
        if (addl_val_rule == UINT32_MAX) {
            free(keys); free(kv_rules); free(is_req);
            return UINT32_MAX;
        }
    }

    for (size_t i = 0u; i < n_keys; i++) {
        uint32_t vrule = UINT32_MAX;
        if (i < n_prop_decl) {
            vrule = compile_schema_node(sc, props->v.obj.vals[i], depth + 1);
        } else {
            vrule = addl_val_rule;
        }
        if (vrule == UINT32_MAX) {
            free(keys); free(kv_rules); free(is_req);
            return UINT32_MAX;
        }
        uint32_t kv = gb_new_rule(gb);
        if (kv == UINT32_MAX) {
            free(keys); free(kv_rules); free(is_req);
            return UINT32_MAX;
        }
        TriPiJsonBuf kb;
        tripi_jb_init(&kb, 32u);
        if (!kb.buf) {
            free(keys); free(kv_rules); free(is_req);
            gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM encoding property key");
            return UINT32_MAX;
        }
        tripi_jb_cstr(&kb, keys[i]);
        BuildProd bp = {0};
        bool ok = kb.buf &&
                  bp_push_bytes(gb, &bp, kb.buf, kb.len) &&
                  bp_push_elem(gb, &bp, elem_rule(ws)) &&
                  bp_push_elem(gb, &bp, elem_byte(':')) &&
                  bp_push_elem(gb, &bp, elem_rule(ws)) &&
                  bp_push_elem(gb, &bp, elem_rule(vrule)) &&
                  gb_add_prod_move(gb, kv, &bp);
        tripi_jb_free(&kb);
        if (!ok) {
            free(bp.elems);
            free(keys); free(kv_rules); free(is_req);
            return UINT32_MAX;
        }
        kv_rules[i] = kv;
    }

    /* Extra kv rule for additionalProperties (excluding known keys to avoid schema conflict) */
    uint32_t extra_kv = UINT32_MAX;
    if (allow_addl) {
        uint32_t ekey = gb_make_extra_key_rule(gb, keys, n_keys);
        extra_kv = gb_new_rule(gb);
        if (ekey == UINT32_MAX || extra_kv == UINT32_MAX) {
            free(keys); free(kv_rules); free(is_req);
            return UINT32_MAX;
        }
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(ekey)) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(':')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_rule(addl_val_rule)) ||
            !gb_add_prod_move(gb, extra_kv, &bp)) {
            free(bp.elems);
            free(keys); free(kv_rules); free(is_req);
            return UINT32_MAX;
        }
    }

    /* Linear O(K) suffix_after_first & start_from construction */
    uint32_t suffix = gb_new_rule(gb);
    uint32_t start  = gb_new_rule(gb);
    if (suffix == UINT32_MAX || start == UINT32_MAX) {
        free(keys); free(kv_rules); free(is_req);
        return UINT32_MAX;
    }
    if (allow_addl) {
        /* suffix(K) ::= ws "," ws extra_kv suffix(K) | eps */
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(',')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_rule(extra_kv)) ||
            !bp_push_elem(gb, &bp, elem_rule(suffix)) ||
            !gb_add_prod_move(gb, suffix, &bp)) {
            free(bp.elems); free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
        }
        if (!gb_add_empty_prod(gb, suffix)) {
            free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
        }
        /* start(K) ::= extra_kv suffix(K) | eps */
        BuildProd sp = {0};
        if (!bp_push_elem(gb, &sp, elem_rule(extra_kv)) ||
            !bp_push_elem(gb, &sp, elem_rule(suffix)) ||
            !gb_add_prod_move(gb, start, &sp)) {
            free(sp.elems); free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
        }
        if (!gb_add_empty_prod(gb, start)) {
            free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
        }
    } else {
        if (!gb_add_empty_prod(gb, suffix) || !gb_add_empty_prod(gb, start)) {
            free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
        }
    }

    for (size_t idx = n_keys; idx > 0u; idx--) {
        size_t i = idx - 1u;
        uint32_t next_suf   = suffix;
        uint32_t next_start = start;
        suffix = gb_new_rule(gb);
        start  = gb_new_rule(gb);
        if (suffix == UINT32_MAX || start == UINT32_MAX) {
            free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
        }
        /* suffix(i): emit "," kv[i] suffix(i+1) [ | suffix(i+1) if optional ] */
        {
            BuildProd bp = {0};
            if (!bp_push_elem(gb, &bp, elem_rule(ws)) ||
                !bp_push_elem(gb, &bp, elem_byte(',')) ||
                !bp_push_elem(gb, &bp, elem_rule(ws)) ||
                !bp_push_elem(gb, &bp, elem_rule(kv_rules[i])) ||
                !bp_push_elem(gb, &bp, elem_rule(next_suf)) ||
                !gb_add_prod_move(gb, suffix, &bp)) {
                free(bp.elems); free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
            }
            if (!is_req[i]) {
                if (!gb_add_single_elem_prod(gb, suffix, elem_rule(next_suf))) {
                    free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
                }
            }
        }
        /* start(i): emit kv[i] suffix(i+1) [ | start(i+1) if optional ] */
        {
            BuildProd bp = {0};
            if (!bp_push_elem(gb, &bp, elem_rule(kv_rules[i])) ||
                !bp_push_elem(gb, &bp, elem_rule(next_suf)) ||
                !gb_add_prod_move(gb, start, &bp)) {
                free(bp.elems); free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
            }
            if (!is_req[i]) {
                if (!gb_add_single_elem_prod(gb, start, elem_rule(next_start))) {
                    free(keys); free(kv_rules); free(is_req); return UINT32_MAX;
                }
            }
        }
    }

    free(keys);
    free(kv_rules);
    free(is_req);

    uint32_t obj = gb_new_rule(gb);
    if (obj == UINT32_MAX) return UINT32_MAX;
    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, elem_byte('{')) ||
        !bp_push_elem(gb, &bp, elem_rule(ws)) ||
        !bp_push_elem(gb, &bp, elem_rule(start)) ||
        !bp_push_elem(gb, &bp, elem_rule(ws)) ||
        !bp_push_elem(gb, &bp, elem_byte('}')) ||
        !gb_add_prod_move(gb, obj, &bp)) {
        free(bp.elems);
        return UINT32_MAX;
    }
    return obj;
}

static uint32_t compile_schema_array_type(SchemaCtx *sc, const TriPiJson *schema, int depth) {
    GramBuilder *gb = sc->gb;
    uint32_t ws = gb_get_ws(gb);
    if (ws == UINT32_MAX) return UINT32_MAX;

    const TriPiJson *jitems = tripi_json_get(schema, "items");
    const TriPiJson *jmin   = tripi_json_get(schema, "minItems");
    const TriPiJson *jmax   = tripi_json_get(schema, "maxItems");

    uint32_t min_items = 0u, max_items = 0u;
    bool has_max = false;
    if (jmin) {
        if (!json_as_nonneg_u32(jmin, &min_items)) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'minItems' must be a non-negative integer");
            return UINT32_MAX;
        }
    }
    if (jmax) {
        if (!json_as_nonneg_u32(jmax, &max_items)) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'maxItems' must be a non-negative integer");
            return UINT32_MAX;
        }
        has_max = true;
    }
    if (has_max && min_items > max_items) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
                "minItems (%u) > maxItems (%u)", min_items, max_items);
        return UINT32_MAX;
    }
    if (min_items > gb->limits.max_repeat || (has_max && max_items > gb->limits.max_repeat)) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "array items bound exceeds max_repeat (%u)", gb->limits.max_repeat);
        return UINT32_MAX;
    }

    uint32_t item_r = UINT32_MAX;
    if (jitems) {
        if (jitems->type != TRIPI_JSON_OBJECT) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED, "'items' must be a schema object");
            return UINT32_MAX;
        }
        item_r = compile_schema_node(sc, jitems, depth + 1);
    } else {
        item_r = gb_get_json_value(gb);
    }
    if (item_r == UINT32_MAX) return UINT32_MAX;

    /* comma_item ::= ws "," ws item_r */
    uint32_t c_item = gb_new_rule(gb);
    if (c_item == UINT32_MAX) return UINT32_MAX;
    {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(',')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_rule(item_r)) ||
            !gb_add_prod_move(gb, c_item, &bp)) { free(bp.elems); return UINT32_MAX; }
    }

    uint32_t arr = gb_new_rule(gb);
    if (arr == UINT32_MAX) return UINT32_MAX;

    if (min_items == 0u) {
        BuildProd bp = {0};
        if (!bp_push_elem(gb, &bp, elem_byte('[')) ||
            !bp_push_elem(gb, &bp, elem_rule(ws)) ||
            !bp_push_elem(gb, &bp, elem_byte(']')) ||
            !gb_add_prod_move(gb, arr, &bp)) { free(bp.elems); return UINT32_MAX; }
        if (has_max && max_items == 0u) return arr;
    }

    uint32_t tail_min = (min_items > 0u) ? (min_items - 1u) : 0u;
    uint32_t tail_max = has_max ? (max_items - 1u) : 0u;
    uint32_t tail_r   = gb_make_repeat(gb, c_item, tail_min, has_max, tail_max);
    if (tail_r == UINT32_MAX) return UINT32_MAX;

    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, elem_byte('[')) ||
        !bp_push_elem(gb, &bp, elem_rule(ws)) ||
        !bp_push_elem(gb, &bp, elem_rule(item_r)) ||
        !bp_push_elem(gb, &bp, elem_rule(tail_r)) ||
        !bp_push_elem(gb, &bp, elem_rule(ws)) ||
        !bp_push_elem(gb, &bp, elem_byte(']')) ||
        !gb_add_prod_move(gb, arr, &bp)) { free(bp.elems); return UINT32_MAX; }
    return arr;
}

static uint32_t compile_schema_string_type(SchemaCtx *sc, const TriPiJson *schema) {
    GramBuilder *gb = sc->gb;
    const TriPiJson *jmin = tripi_json_get(schema, "minLength");
    const TriPiJson *jmax = tripi_json_get(schema, "maxLength");
    const TriPiJson *jpat = tripi_json_get(schema, "pattern");

    uint32_t min_len = 0u, max_len = 0u;
    bool has_min = false, has_max = false;
    if (jmin) {
        if (!json_as_nonneg_u32(jmin, &min_len)) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'minLength' must be a non-negative integer");
            return UINT32_MAX;
        }
        has_min = (min_len > 0u);
    }
    if (jmax) {
        if (!json_as_nonneg_u32(jmax, &max_len)) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'maxLength' must be a non-negative integer");
            return UINT32_MAX;
        }
        has_max = true;
    }
    if (has_max && min_len > max_len) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
                "minLength (%u) > maxLength (%u)", min_len, max_len);
        return UINT32_MAX;
    }

    if (jpat) {
        if (jpat->type != TRIPI_JSON_STRING || !jpat->v.str.s) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'pattern' must be a string");
            return UINT32_MAX;
        }
        if ((has_min || has_max) && gb->limits.strict) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                    "combining 'pattern' with 'minLength'/'maxLength' is unsupported in strict mode");
            return UINT32_MAX;
        }
        return compile_regex_body(gb, jpat->v.str.s, jpat->v.str.len, true);
    }

    if (!has_min && !has_max) return gb_get_json_string(gb);

    uint32_t jch  = gb_get_json_str_char(gb);
    uint32_t body = gb_make_repeat(gb, jch, min_len, has_max, max_len);
    uint32_t r    = gb_new_rule(gb);
    if (jch == UINT32_MAX || body == UINT32_MAX || r == UINT32_MAX) return UINT32_MAX;
    BuildProd bp = {0};
    if (!bp_push_elem(gb, &bp, elem_byte('"')) ||
        !bp_push_elem(gb, &bp, elem_rule(body)) ||
        !bp_push_elem(gb, &bp, elem_byte('"')) ||
        !gb_add_prod_move(gb, r, &bp)) { free(bp.elems); return UINT32_MAX; }
    return r;
}

static uint32_t compile_schema_single_type(SchemaCtx *sc, const TriPiJson *schema,
                                           const char *tname, int depth) {
    GramBuilder *gb = sc->gb;
    if (strcmp(tname, "object") == 0)  return compile_schema_object_type(sc, schema, depth);
    if (strcmp(tname, "array") == 0)   return compile_schema_array_type(sc, schema, depth);
    if (strcmp(tname, "string") == 0)  return compile_schema_string_type(sc, schema);
    if (strcmp(tname, "boolean") == 0) return gb_get_json_bool(gb);
    if (strcmp(tname, "null") == 0)    return gb_get_json_null(gb);

    if (strcmp(tname, "integer") == 0) {
        const TriPiJson *jmin = tripi_json_get(schema, "minimum");
        const TriPiJson *jmax = tripi_json_get(schema, "maximum");
        bool has_min = false, has_max = false;
        int64_t mn = 0, mx = 0;
        if (jmin) {
            if (jmin->type != TRIPI_JSON_NUMBER || !isfinite(jmin->v.num)) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'minimum' must be a finite number");
                return UINT32_MAX;
            }
            if (tripi_json_as_i64_exact(jmin, &mn)) {
                has_min = true;
            } else {
                double c = ceil(jmin->v.num);
                if (c < -999999999999999.0 || c > 999999999999999.0) {
                    gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED, "integer 'minimum' out of bounded range");
                    return UINT32_MAX;
                }
                mn = (int64_t)c;
                has_min = true;
            }
        }
        if (jmax) {
            if (jmax->type != TRIPI_JSON_NUMBER || !isfinite(jmax->v.num)) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'maximum' must be a finite number");
                return UINT32_MAX;
            }
            if (tripi_json_as_i64_exact(jmax, &mx)) {
                has_max = true;
            } else {
                double f = floor(jmax->v.num);
                if (f < -999999999999999.0 || f > 999999999999999.0) {
                    gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED, "integer 'maximum' out of bounded range");
                    return UINT32_MAX;
                }
                mx = (int64_t)f;
                has_max = true;
            }
        }
        return gb_compile_int_bounds(gb, has_min, mn, has_max, mx);
    }

    if (strcmp(tname, "number") == 0) {
        const TriPiJson *jmin = tripi_json_get(schema, "minimum");
        const TriPiJson *jmax = tripi_json_get(schema, "maximum");
        if (jmin || jmax) {
            if (gb->limits.strict) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                        "floating-point 'minimum'/'maximum' on type 'number' is unsupported in strict mode (use 'integer')");
                return UINT32_MAX;
            }
        }
        return gb_get_json_num(gb);
    }

    gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "unknown JSON Schema type '%s'", tname);
    return UINT32_MAX;
}

static bool schema_keyword_is_annotation_or_defs(const char *k) {
    static const char *const non_val[] = {
        "$defs", "definitions",
        "$schema", "$id", "title", "description", "default",
        "examples", "$comment", "readOnly", "writeOnly", "deprecated",
    };
    for (size_t i = 0u; i < sizeof(non_val) / sizeof(non_val[0]); i++) {
        if (strcmp(k, non_val[i]) == 0) return true;
    }
    return false;
}

static bool schema_check_strict_siblings(GramBuilder *gb, const TriPiJson *schema,
                                         const char *primary, const char *allowed_sibling) {
    if (!gb->limits.strict) return true;
    for (size_t i = 0u; i < schema->v.obj.len; i++) {
        const char *k = schema->v.obj.keys[i];
        if (!k) continue;
        if (strcmp(k, primary) == 0) continue;
        if (allowed_sibling && strcmp(k, allowed_sibling) == 0) continue;
        if (schema_keyword_is_annotation_or_defs(k)) continue;
        gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                "sibling validation keyword '%s' with '%s' is unsupported in strict mode",
                k, primary);
        return false;
    }
    return true;
}

/* Sound (fail-closed) pairwise disjointness prover for strict JSON Schema `oneOf`.
 * Returns true ONLY when two branch schemas are provably mutually exclusive. */
enum {
    SDISJ_NULL   = 1u << 0,
    SDISJ_BOOL   = 1u << 1,
    SDISJ_INT    = 1u << 2,
    SDISJ_FLOAT  = 1u << 3,
    SDISJ_STRING = 1u << 4,
    SDISJ_ARRAY  = 1u << 5,
    SDISJ_OBJECT = 1u << 6,
    SDISJ_ALL    = 0x7Fu,
};

static uint32_t sdisj_type_bit_from_name(const char *t) {
    if (!t) return 0u;
    if (strcmp(t, "null") == 0)    return SDISJ_NULL;
    if (strcmp(t, "boolean") == 0) return SDISJ_BOOL;
    if (strcmp(t, "integer") == 0) return SDISJ_INT;
    if (strcmp(t, "number") == 0)  return SDISJ_INT | SDISJ_FLOAT;
    if (strcmp(t, "string") == 0)  return SDISJ_STRING;
    if (strcmp(t, "array") == 0)   return SDISJ_ARRAY;
    if (strcmp(t, "object") == 0)  return SDISJ_OBJECT;
    return SDISJ_ALL;
}

static uint32_t sdisj_type_bit_of_val(const TriPiJson *v) {
    if (!v) return 0u;
    switch (v->type) {
        case TRIPI_JSON_NULL:   return SDISJ_NULL;
        case TRIPI_JSON_BOOL:   return SDISJ_BOOL;
        case TRIPI_JSON_STRING: return SDISJ_STRING;
        case TRIPI_JSON_ARRAY:  return SDISJ_ARRAY;
        case TRIPI_JSON_OBJECT: return SDISJ_OBJECT;
        case TRIPI_JSON_NUMBER:
            if (v->num_flags & (TRIPI_JSON_NUM_HAS_INT64 | TRIPI_JSON_NUM_HAS_UINT64)) {
                return SDISJ_INT;
            }
            if (isfinite(v->v.num) && trunc(v->v.num) == v->v.num) return SDISJ_INT;
            return SDISJ_FLOAT;
    }
    return SDISJ_ALL;
}

static size_t sdisj_utf8_cp_len(const char *s, size_t len) {
    size_t i = 0u, cnt = 0u;
    while (i < len) {
        uint32_t cp = 0u;
        int n = utf8_decode_cp(s + i, len - i, &cp);
        i += (n > 0) ? (size_t)n : 1u;
        cnt++;
    }
    return cnt;
}

static bool sdisj_json_num_equal(const TriPiJson *a, const TriPiJson *b) {
    if ((a->num_flags & TRIPI_JSON_NUM_HAS_INT64) && (b->num_flags & TRIPI_JSON_NUM_HAS_INT64)) {
        return a->num_exact.i64 == b->num_exact.i64;
    }
    if ((a->num_flags & TRIPI_JSON_NUM_HAS_UINT64) && (b->num_flags & TRIPI_JSON_NUM_HAS_UINT64)) {
        return a->num_exact.u64 == b->num_exact.u64;
    }
    if ((a->num_flags & TRIPI_JSON_NUM_HAS_INT64) && (b->num_flags & TRIPI_JSON_NUM_HAS_UINT64)) {
        return a->num_exact.i64 >= 0 && (uint64_t)a->num_exact.i64 == b->num_exact.u64;
    }
    if ((a->num_flags & TRIPI_JSON_NUM_HAS_UINT64) && (b->num_flags & TRIPI_JSON_NUM_HAS_INT64)) {
        return b->num_exact.i64 >= 0 && a->num_exact.u64 == (uint64_t)b->num_exact.i64;
    }
    if (!isfinite(a->v.num) || !isfinite(b->v.num)) return true; /* fail-closed */
    return a->v.num == b->v.num;
}

/* Returns true if values are equal OR depth bound hit (fail-closed: never falsely claims unequal). */
static bool sdisj_json_val_may_equal(const TriPiJson *a, const TriPiJson *b, int depth) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (depth > 32) return true;
    if (a->type != b->type) return false;
    switch (a->type) {
        case TRIPI_JSON_NULL:   return true;
        case TRIPI_JSON_BOOL:   return a->v.b == b->v.b;
        case TRIPI_JSON_NUMBER: return sdisj_json_num_equal(a, b);
        case TRIPI_JSON_STRING:
            return a->v.str.len == b->v.str.len &&
                   (a->v.str.len == 0u || memcmp(a->v.str.s, b->v.str.s, a->v.str.len) == 0);
        case TRIPI_JSON_ARRAY:
            if (a->v.arr.len != b->v.arr.len) return false;
            for (size_t i = 0u; i < a->v.arr.len; i++) {
                if (!sdisj_json_val_may_equal(a->v.arr.items[i], b->v.arr.items[i], depth + 1)) {
                    return false;
                }
            }
            return true;
        case TRIPI_JSON_OBJECT:
            if (a->v.obj.len != b->v.obj.len) return false;
            for (size_t i = 0u; i < a->v.obj.len; i++) {
                const char *k = a->v.obj.keys[i];
                if (!k) return true;
                const TriPiJson *bv = tripi_json_get(b, k);
                if (!bv || !sdisj_json_val_may_equal(a->v.obj.vals[i], bv, depth + 1)) {
                    return false;
                }
            }
            return true;
    }
    return true;
}

static const TriPiJson *sdisj_unwrap_ref(SchemaCtx *sc, const TriPiJson *s) {
    const TriPiJson *seen[TRIPI_GRAMMAR_HARD_MAX_SCHEMA_DEPTH + 4];
    int n_seen = 0;
    while (s && s->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *jref = tripi_json_get(s, "$ref");
        if (!jref || jref->type != TRIPI_JSON_STRING || !jref->v.str.s) break;
        if (n_seen >= (int)sc->gb->limits.max_schema_depth) return NULL;
        for (int i = 0; i < n_seen; i++) {
            if (seen[i] == s) return NULL;
        }
        seen[n_seen++] = s;
        s = schema_resolve_ref(sc, jref->v.str.s);
    }
    return s;
}

static bool sdisj_val_matches_type_node(const TriPiJson *val, const TriPiJson *jtype) {
    if (!jtype) return true;
    if (jtype->type == TRIPI_JSON_STRING && jtype->v.str.s) {
        return json_type_matches_name(val, jtype->v.str.s);
    }
    if (jtype->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0u; i < jtype->v.arr.len; i++) {
            const TriPiJson *ti = jtype->v.arr.items[i];
            if (ti && ti->type == TRIPI_JSON_STRING && ti->v.str.s &&
                json_type_matches_name(val, ti->v.str.s)) {
                return true;
            }
        }
        return false;
    }
    return true;
}

static uint32_t sdisj_type_mask(SchemaCtx *sc, const TriPiJson *schema, int depth) {
    if (!schema || schema->type != TRIPI_JSON_OBJECT ||
        depth > (int)sc->gb->limits.max_schema_depth) {
        return SDISJ_ALL;
    }
    schema = sdisj_unwrap_ref(sc, schema);
    if (!schema) return SDISJ_ALL;

    const TriPiJson *jconst = tripi_json_get(schema, "const");
    if (jconst) return sdisj_type_bit_of_val(jconst);

    const TriPiJson *jtype = tripi_json_get(schema, "type");
    const TriPiJson *jenum = tripi_json_get(schema, "enum");
    if (jenum && jenum->type == TRIPI_JSON_ARRAY) {
        uint32_t mask = 0u;
        for (size_t i = 0u; i < jenum->v.arr.len; i++) {
            if (sdisj_val_matches_type_node(jenum->v.arr.items[i], jtype)) {
                mask |= sdisj_type_bit_of_val(jenum->v.arr.items[i]);
            }
        }
        return mask;
    }

    const TriPiJson *jany = tripi_json_get(schema, "anyOf");
    const TriPiJson *jone = tripi_json_get(schema, "oneOf");
    const TriPiJson *jcomb = jany ? jany : jone;
    if (jcomb && jcomb->type == TRIPI_JSON_ARRAY) {
        uint32_t mask = 0u;
        for (size_t i = 0u; i < jcomb->v.arr.len; i++) {
            mask |= sdisj_type_mask(sc, jcomb->v.arr.items[i], depth + 1);
        }
        return mask;
    }

    if (jtype) {
        if (jtype->type == TRIPI_JSON_STRING && jtype->v.str.s) {
            return sdisj_type_bit_from_name(jtype->v.str.s);
        }
        if (jtype->type == TRIPI_JSON_ARRAY) {
            uint32_t mask = 0u;
            for (size_t i = 0u; i < jtype->v.arr.len; i++) {
                const TriPiJson *ti = jtype->v.arr.items[i];
                if (ti && ti->type == TRIPI_JSON_STRING && ti->v.str.s) {
                    mask |= sdisj_type_bit_from_name(ti->v.str.s);
                } else {
                    return SDISJ_ALL;
                }
            }
            return mask;
        }
        return SDISJ_ALL;
    }

    if (tripi_json_get(schema, "properties") || tripi_json_get(schema, "required") ||
        tripi_json_get(schema, "additionalProperties")) {
        return SDISJ_OBJECT;
    }
    if (tripi_json_get(schema, "items") || tripi_json_get(schema, "minItems") ||
        tripi_json_get(schema, "maxItems")) {
        return SDISJ_ARRAY;
    }
    if (tripi_json_get(schema, "minLength") || tripi_json_get(schema, "maxLength") ||
        tripi_json_get(schema, "pattern")) {
        return SDISJ_STRING;
    }
    if (tripi_json_get(schema, "minimum") || tripi_json_get(schema, "maximum")) {
        return SDISJ_INT | SDISJ_FLOAT;
    }
    return SDISJ_ALL;
}

static bool sdisj_extract_num_bounds(const TriPiJson *s, bool is_int_only,
                                     bool *has_min, double *min_v,
                                     bool *has_max, double *max_v) {
    *has_min = false; *has_max = false;
    *min_v = 0.0; *max_v = 0.0;
    const TriPiJson *jmin = tripi_json_get(s, "minimum");
    const TriPiJson *jmax = tripi_json_get(s, "maximum");
    if (jmin && jmin->type == TRIPI_JSON_NUMBER && isfinite(jmin->v.num)) {
        *min_v = is_int_only ? ceil(jmin->v.num) : jmin->v.num;
        *has_min = true;
    }
    if (jmax && jmax->type == TRIPI_JSON_NUMBER && isfinite(jmax->v.num)) {
        *max_v = is_int_only ? floor(jmax->v.num) : jmax->v.num;
        *has_max = true;
    }
    return *has_min || *has_max;
}

/* Sound (fail-closed) membership check: returns false ONLY if `val` is provably
 * rejected by `schema`; returns true if `val` matches OR cannot be proven rejected. */
static bool sdisj_val_may_match(SchemaCtx *sc, const TriPiJson *val,
                                const TriPiJson *schema, int depth) {
    if (!gb_charge(sc->gb, 1u)) return true;
    if (!val || !schema || schema->type != TRIPI_JSON_OBJECT ||
        depth > (int)sc->gb->limits.max_schema_depth) {
        return true;
    }
    schema = sdisj_unwrap_ref(sc, schema);
    if (!schema) return true;

    uint32_t vbit  = sdisj_type_bit_of_val(val);
    uint32_t smask = sdisj_type_mask(sc, schema, depth);
    if ((vbit & smask) == 0u) return false;

    const TriPiJson *jconst = tripi_json_get(schema, "const");
    if (jconst) return sdisj_json_val_may_equal(val, jconst, 0);

    const TriPiJson *jtype = tripi_json_get(schema, "type");
    const TriPiJson *jenum = tripi_json_get(schema, "enum");
    if (jenum && jenum->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0u; i < jenum->v.arr.len; i++) {
            const TriPiJson *ev = jenum->v.arr.items[i];
            if (!sdisj_val_matches_type_node(ev, jtype)) continue;
            if (sdisj_json_val_may_equal(val, ev, 0)) return true;
        }
        return false;
    }

    const TriPiJson *jany = tripi_json_get(schema, "anyOf");
    const TriPiJson *jone = tripi_json_get(schema, "oneOf");
    const TriPiJson *jcomb = jany ? jany : jone;
    if (jcomb && jcomb->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0u; i < jcomb->v.arr.len; i++) {
            if (sdisj_val_may_match(sc, val, jcomb->v.arr.items[i], depth + 1)) return true;
        }
        return false;
    }

    if (val->type == TRIPI_JSON_STRING) {
        size_t clen = sdisj_utf8_cp_len(val->v.str.s ? val->v.str.s : "", val->v.str.len);
        uint32_t bound = 0u;
        if (json_as_nonneg_u32(tripi_json_get(schema, "minLength"), &bound) && clen < bound) {
            return false;
        }
        if (json_as_nonneg_u32(tripi_json_get(schema, "maxLength"), &bound) && clen > bound) {
            return false;
        }
        return true;
    }

    if (val->type == TRIPI_JSON_NUMBER && isfinite(val->v.num)) {
        bool has_min = false, has_max = false;
        double mn = 0.0, mx = 0.0;
        if (sdisj_extract_num_bounds(schema, (smask == SDISJ_INT), &has_min, &mn, &has_max, &mx)) {
            if (has_min && val->v.num < mn) return false;
            if (has_max && val->v.num > mx) return false;
        }
        return true;
    }

    if (val->type == TRIPI_JSON_ARRAY) {
        uint32_t bound = 0u;
        if (json_as_nonneg_u32(tripi_json_get(schema, "minItems"), &bound) &&
            val->v.arr.len < bound) {
            return false;
        }
        if (json_as_nonneg_u32(tripi_json_get(schema, "maxItems"), &bound) &&
            val->v.arr.len > bound) {
            return false;
        }
        const TriPiJson *jitems = tripi_json_get(schema, "items");
        if (jitems && jitems->type == TRIPI_JSON_OBJECT) {
            for (size_t i = 0u; i < val->v.arr.len; i++) {
                if (!sdisj_val_may_match(sc, val->v.arr.items[i], jitems, depth + 1)) return false;
            }
        }
        return true;
    }

    if (val->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *props = tripi_json_get(schema, "properties");
        const TriPiJson *req   = tripi_json_get(schema, "required");
        const TriPiJson *addp  = tripi_json_get(schema, "additionalProperties");
        if (req && req->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0u; i < req->v.arr.len; i++) {
                const TriPiJson *rk = req->v.arr.items[i];
                if (rk && rk->type == TRIPI_JSON_STRING && rk->v.str.s &&
                    !tripi_json_get(val, rk->v.str.s)) {
                    return false;
                }
            }
        }
        for (size_t i = 0u; i < val->v.obj.len; i++) {
            const char *k = val->v.obj.keys[i];
            if (!k) continue;
            const TriPiJson *ps = (props && props->type == TRIPI_JSON_OBJECT)
                                ? tripi_json_get(props, k) : NULL;
            if (ps) {
                if (!sdisj_val_may_match(sc, val->v.obj.vals[i], ps, depth + 1)) return false;
            } else if (addp) {
                if (addp->type == TRIPI_JSON_BOOL && !addp->v.b) return false;
                if (addp->type == TRIPI_JSON_OBJECT &&
                    !sdisj_val_may_match(sc, val->v.obj.vals[i], addp, depth + 1)) {
                    return false;
                }
            }
        }
        return true;
    }

    return true;
}

static bool sdisj_obj_has_required(const TriPiJson *obj_schema, const char *key) {
    const TriPiJson *req = tripi_json_get(obj_schema, "required");
    if (!req || req->type != TRIPI_JSON_ARRAY) return false;
    for (size_t i = 0u; i < req->v.arr.len; i++) {
        const TriPiJson *rk = req->v.arr.items[i];
        if (rk && rk->type == TRIPI_JSON_STRING && rk->v.str.s &&
            strcmp(rk->v.str.s, key) == 0) {
            return true;
        }
    }
    return false;
}

static const TriPiJson *sdisj_obj_prop_schema(const TriPiJson *obj_schema, const char *key,
                                              bool *out_forbidden) {
    *out_forbidden = false;
    const TriPiJson *props = tripi_json_get(obj_schema, "properties");
    if (props && props->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *ps = tripi_json_get(props, key);
        if (ps) return ps;
    }
    const TriPiJson *addp = tripi_json_get(obj_schema, "additionalProperties");
    if (addp) {
        if (addp->type == TRIPI_JSON_BOOL && !addp->v.b) {
            *out_forbidden = true;
            return NULL;
        }
        if (addp->type == TRIPI_JSON_OBJECT) {
            return addp;
        }
    }
    return NULL; /* unconstrained */
}

static bool sdisj_pair_disjoint(SchemaCtx *sc, const TriPiJson *a,
                                const TriPiJson *b, int depth) {
    if (!gb_charge(sc->gb, 1u)) return false;
    if (!a || !b || a->type != TRIPI_JSON_OBJECT || b->type != TRIPI_JSON_OBJECT) return false;
    if (depth > (int)sc->gb->limits.max_schema_depth) return false;

    a = sdisj_unwrap_ref(sc, a);
    b = sdisj_unwrap_ref(sc, b);
    if (!a || !b) return false;

    /* Decompose nested anyOf / oneOf soundly */
    const TriPiJson *acomb = tripi_json_get(a, "anyOf");
    if (!acomb) acomb = tripi_json_get(a, "oneOf");
    if (acomb && acomb->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0u; i < acomb->v.arr.len; i++) {
            if (!sdisj_pair_disjoint(sc, acomb->v.arr.items[i], b, depth + 1)) return false;
        }
        return true;
    }
    const TriPiJson *bcomb = tripi_json_get(b, "anyOf");
    if (!bcomb) bcomb = tripi_json_get(b, "oneOf");
    if (bcomb && bcomb->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0u; i < bcomb->v.arr.len; i++) {
            if (!sdisj_pair_disjoint(sc, a, bcomb->v.arr.items[i], depth + 1)) return false;
        }
        return true;
    }

    /* 1. Type-mask disjointness (integer & number share SDISJ_INT so NOT disjoint!) */
    uint32_t ma = sdisj_type_mask(sc, a, depth);
    uint32_t mb = sdisj_type_mask(sc, b, depth);
    if ((ma & mb) == 0u) return true;

    /* 2. Finite const / enum disjointness */
    const TriPiJson *aconst = tripi_json_get(a, "const");
    if (aconst) return !sdisj_val_may_match(sc, aconst, b, depth + 1);
    const TriPiJson *bconst = tripi_json_get(b, "const");
    if (bconst) return !sdisj_val_may_match(sc, bconst, a, depth + 1);

    const TriPiJson *aenum = tripi_json_get(a, "enum");
    if (aenum && aenum->type == TRIPI_JSON_ARRAY) {
        const TriPiJson *atype = tripi_json_get(a, "type");
        bool all_disj = true;
        for (size_t i = 0u; i < aenum->v.arr.len; i++) {
            if (!sdisj_val_matches_type_node(aenum->v.arr.items[i], atype)) continue;
            if (sdisj_val_may_match(sc, aenum->v.arr.items[i], b, depth + 1)) {
                all_disj = false;
                break;
            }
        }
        if (all_disj) return true;
    }
    const TriPiJson *benum = tripi_json_get(b, "enum");
    if (benum && benum->type == TRIPI_JSON_ARRAY) {
        const TriPiJson *btype = tripi_json_get(b, "type");
        bool all_disj = true;
        for (size_t i = 0u; i < benum->v.arr.len; i++) {
            if (!sdisj_val_matches_type_node(benum->v.arr.items[i], btype)) continue;
            if (sdisj_val_may_match(sc, benum->v.arr.items[i], a, depth + 1)) {
                all_disj = false;
                break;
            }
        }
        if (all_disj) return true;
    }

    /* 3. Numeric interval disjointness */
    if (((ma | mb) & ~(SDISJ_INT | SDISJ_FLOAT)) == 0u) {
        bool ha_min = false, ha_max = false, hb_min = false, hb_max = false;
        double a_min = 0.0, a_max = 0.0, b_min = 0.0, b_max = 0.0;
        sdisj_extract_num_bounds(a, (ma == SDISJ_INT), &ha_min, &a_min, &ha_max, &a_max);
        sdisj_extract_num_bounds(b, (mb == SDISJ_INT), &hb_min, &b_min, &hb_max, &b_max);
        if ((ha_max && hb_min && a_max < b_min) || (hb_max && ha_min && b_max < a_min)) {
            return true;
        }
    }

    /* 4. String length interval disjointness */
    if (ma == SDISJ_STRING && mb == SDISJ_STRING) {
        uint32_t amin = 0u, amax = 0u, bmin = 0u, bmax = 0u;
        (void)json_as_nonneg_u32(tripi_json_get(a, "minLength"), &amin);
        bool ha_max = json_as_nonneg_u32(tripi_json_get(a, "maxLength"), &amax);
        (void)json_as_nonneg_u32(tripi_json_get(b, "minLength"), &bmin);
        bool hb_max = json_as_nonneg_u32(tripi_json_get(b, "maxLength"), &bmax);
        if ((ha_max && amax < bmin) || (hb_max && bmax < amin)) return true;
    }

    /* 5. Array length or non-empty item schema disjointness */
    if (ma == SDISJ_ARRAY && mb == SDISJ_ARRAY) {
        uint32_t amin = 0u, amax = 0u, bmin = 0u, bmax = 0u;
        (void)json_as_nonneg_u32(tripi_json_get(a, "minItems"), &amin);
        bool ha_max = json_as_nonneg_u32(tripi_json_get(a, "maxItems"), &amax);
        (void)json_as_nonneg_u32(tripi_json_get(b, "minItems"), &bmin);
        bool hb_max = json_as_nonneg_u32(tripi_json_get(b, "maxItems"), &bmax);
        if ((ha_max && amax < bmin) || (hb_max && bmax < amin)) return true;
        if (amin >= 1u && bmin >= 1u) {
            const TriPiJson *ia = tripi_json_get(a, "items");
            const TriPiJson *ib = tripi_json_get(b, "items");
            if (ia && ib && sdisj_pair_disjoint(sc, ia, ib, depth + 1)) return true;
        }
    }

    /* 6. Object schema disjointness via required keys / discriminators / additionalProperties */
    if (ma == SDISJ_OBJECT && mb == SDISJ_OBJECT) {
        const TriPiJson *req_a = tripi_json_get(a, "required");
        if (req_a && req_a->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0u; i < req_a->v.arr.len; i++) {
                const TriPiJson *rk = req_a->v.arr.items[i];
                if (!rk || rk->type != TRIPI_JSON_STRING || !rk->v.str.s) continue;
                const char *k = rk->v.str.s;
                bool a_forb = false, b_forb = false;
                const TriPiJson *va = sdisj_obj_prop_schema(a, k, &a_forb);
                const TriPiJson *vb = sdisj_obj_prop_schema(b, k, &b_forb);
                if (b_forb) return true;
                if (va && vb && (sdisj_obj_has_required(b, k) ||
                    !(tripi_json_get(b, "properties") &&
                      tripi_json_get(b, "properties")->type == TRIPI_JSON_OBJECT &&
                      tripi_json_get(tripi_json_get(b, "properties"), k)))) {
                    if (sdisj_pair_disjoint(sc, va, vb, depth + 1)) return true;
                }
            }
        }
        const TriPiJson *req_b = tripi_json_get(b, "required");
        if (req_b && req_b->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0u; i < req_b->v.arr.len; i++) {
                const TriPiJson *rk = req_b->v.arr.items[i];
                if (!rk || rk->type != TRIPI_JSON_STRING || !rk->v.str.s) continue;
                const char *k = rk->v.str.s;
                bool a_forb = false, b_forb = false;
                const TriPiJson *va = sdisj_obj_prop_schema(a, k, &a_forb);
                const TriPiJson *vb = sdisj_obj_prop_schema(b, k, &b_forb);
                if (a_forb) return true;
                if (va && vb && (sdisj_obj_has_required(a, k) ||
                    !(tripi_json_get(a, "properties") &&
                      tripi_json_get(a, "properties")->type == TRIPI_JSON_OBJECT &&
                      tripi_json_get(tripi_json_get(a, "properties"), k)))) {
                    if (sdisj_pair_disjoint(sc, va, vb, depth + 1)) return true;
                }
            }
        }
    }

    return false;
}

static uint32_t compile_schema_node(SchemaCtx *sc, const TriPiJson *schema, int depth) {
    GramBuilder *gb = sc->gb;
    if (!gb_charge(gb, 1u)) return UINT32_MAX;
    if (depth > (int)gb->limits.max_schema_depth) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "JSON Schema nesting depth (%u) exceeded", gb->limits.max_schema_depth);
        return UINT32_MAX;
    }
    if (!schema || schema->type != TRIPI_JSON_OBJECT) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "JSON Schema must be an object");
        return UINT32_MAX;
    }

    /* Strict keyword audit */
    if (gb->limits.strict) {
        for (size_t i = 0u; i < schema->v.obj.len; i++) {
            const char *k = schema->v.obj.keys[i];
            if (!k || !schema_keyword_supported(k)) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                        "unsupported JSON Schema keyword '%s' in strict mode", k ? k : "");
                return UINT32_MAX;
            }
        }
    }

    /* Validate $defs / definitions container type if present */
    const TriPiJson *jdefs = tripi_json_get(schema, "$defs");
    if (jdefs && jdefs->type != TRIPI_JSON_OBJECT) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'$defs' must be an object");
        return UINT32_MAX;
    }
    const TriPiJson *jdefinitions = tripi_json_get(schema, "definitions");
    if (jdefinitions && jdefinitions->type != TRIPI_JSON_OBJECT) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'definitions' must be an object");
        return UINT32_MAX;
    }

    /* $ref with strict cycle detection & diamond memoization */
    const TriPiJson *jref = tripi_json_get(schema, "$ref");
    if (jref) {
        if (!schema_check_strict_siblings(gb, schema, "$ref", NULL)) return UINT32_MAX;
        if (jref->type != TRIPI_JSON_STRING || !jref->v.str.s) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'$ref' must be a string");
            return UINT32_MAX;
        }
        const TriPiJson *target = schema_resolve_ref(sc, jref->v.str.s);
        if (!target) return UINT32_MAX;

        /* Check active stack for direct or mutual cycle */
        for (int i = 0; i < sc->ref_depth; i++) {
            if (sc->ref_stack[i] == target) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_SCHEMA_CYCLE,
                        "recursive JSON Schema $ref cycle detected at '%s'", jref->v.str.s);
                return UINT32_MAX;
            }
        }
        /* Check memo cache for non-cyclic diamond reuse */
        for (size_t i = 0u; i < sc->n_ref_cache; i++) {
            if (sc->ref_cache[i].target == target) {
                return sc->ref_cache[i].rule_id;
            }
        }
        if (sc->ref_depth >= (int)gb->limits.max_schema_depth) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "JSON Schema $ref depth exceeded");
            return UINT32_MAX;
        }
        sc->ref_stack[sc->ref_depth++] = target;
        uint32_t rid = compile_schema_node(sc, target, depth + 1);
        sc->ref_depth--;
        if (rid == UINT32_MAX) return UINT32_MAX;

        if (sc->n_ref_cache == sc->cap_ref_cache) {
            size_t ncap = sc->cap_ref_cache ? sc->cap_ref_cache * 2u : 16u;
            RefCacheEntry *nc = (RefCacheEntry *)realloc(sc->ref_cache,
                                                         ncap * sizeof(RefCacheEntry));
            if (nc) {
                sc->ref_cache     = nc;
                sc->cap_ref_cache = ncap;
            }
        }
        if (sc->n_ref_cache < sc->cap_ref_cache) {
            sc->ref_cache[sc->n_ref_cache].target  = target;
            sc->ref_cache[sc->n_ref_cache].rule_id = rid;
            sc->n_ref_cache++;
        }
        return rid;
    }

    /* const */
    const TriPiJson *jconst = tripi_json_get(schema, "const");
    const TriPiJson *jtype  = tripi_json_get(schema, "type");
    if (jconst) {
        if (!schema_check_strict_siblings(gb, schema, "const", "type")) return UINT32_MAX;
        if (jtype) {
            bool ok = false;
            if (jtype->type == TRIPI_JSON_STRING && jtype->v.str.s) {
                ok = json_type_matches_name(jconst, jtype->v.str.s);
            } else if (jtype->type == TRIPI_JSON_ARRAY) {
                for (size_t i = 0u; i < jtype->v.arr.len; i++) {
                    const TriPiJson *ti = jtype->v.arr.items[i];
                    if (ti && ti->type == TRIPI_JSON_STRING && ti->v.str.s &&
                        json_type_matches_name(jconst, ti->v.str.s)) {
                        ok = true;
                        break;
                    }
                }
            }
            if (!ok) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
                        "'const' value contradicts schema 'type'");
                return UINT32_MAX;
            }
        }
        return compile_schema_const_or_enum_val(gb, jconst);
    }

    /* enum */
    const TriPiJson *jenum = tripi_json_get(schema, "enum");
    if (jenum) {
        if (!schema_check_strict_siblings(gb, schema, "enum", "type")) return UINT32_MAX;
        if (jenum->type != TRIPI_JSON_ARRAY) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'enum' must be an array");
            return UINT32_MAX;
        }
        if (jenum->v.arr.len == 0u) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE, "'enum' array is empty");
            return UINT32_MAX;
        }
        uint32_t r = gb_new_rule(gb);
        if (r == UINT32_MAX) return UINT32_MAX;
        size_t added = 0u;
        for (size_t i = 0u; i < jenum->v.arr.len; i++) {
            const TriPiJson *ev = jenum->v.arr.items[i];
            if (jtype) {
                bool ok = false;
                if (jtype->type == TRIPI_JSON_STRING && jtype->v.str.s) {
                    ok = json_type_matches_name(ev, jtype->v.str.s);
                } else if (jtype->type == TRIPI_JSON_ARRAY) {
                    for (size_t k = 0u; k < jtype->v.arr.len; k++) {
                        const TriPiJson *ti = jtype->v.arr.items[k];
                        if (ti && ti->type == TRIPI_JSON_STRING && ti->v.str.s &&
                            json_type_matches_name(ev, ti->v.str.s)) {
                            ok = true;
                            break;
                        }
                    }
                }
                if (!ok) continue;
            }
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 64u);
            if (!jb.buf) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM serializing enum value");
                return UINT32_MAX;
            }
            tripi_jb_json(&jb, ev);
            bool ok = jb.buf && gb_add_bytes_prod(gb, r, jb.buf, jb.len);
            tripi_jb_free(&jb);
            if (!ok) return UINT32_MAX;
            added++;
        }
        if (added == 0u) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE, "no 'enum' element satisfies 'type'");
            return UINT32_MAX;
        }
        return r;
    }

    /* anyOf / oneOf */
    const TriPiJson *jany = tripi_json_get(schema, "anyOf");
    const TriPiJson *jone = tripi_json_get(schema, "oneOf");
    if (jany && jone) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                "combining both 'anyOf' and 'oneOf' on the same node is unsupported");
        return UINT32_MAX;
    }
    const TriPiJson *jcomb = jany ? jany : jone;
    if (jcomb) {
        if (!schema_check_strict_siblings(gb, schema, jany ? "anyOf" : "oneOf", NULL)) {
            return UINT32_MAX;
        }
        if (jcomb->type != TRIPI_JSON_ARRAY) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'anyOf'/'oneOf' must be an array");
            return UINT32_MAX;
        }
        if (jcomb->v.arr.len == 0u) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE, "'anyOf'/'oneOf' array is empty");
            return UINT32_MAX;
        }
        uint32_t r = gb_new_rule(gb);
        if (r == UINT32_MAX) return UINT32_MAX;
        for (size_t i = 0u; i < jcomb->v.arr.len; i++) {
            uint32_t br = compile_schema_node(sc, jcomb->v.arr.items[i], depth + 1);
            if (br == UINT32_MAX) return UINT32_MAX;
            if (!gb_add_single_elem_prod(gb, r, elem_rule(br))) return UINT32_MAX;
        }
        if (jone && gb->limits.strict && jcomb->v.arr.len >= 2u) {
            for (size_t i = 0u; i < jcomb->v.arr.len; i++) {
                for (size_t j = i + 1u; j < jcomb->v.arr.len; j++) {
                    if (!sdisj_pair_disjoint(sc, jcomb->v.arr.items[i],
                                             jcomb->v.arr.items[j], depth + 1)) {
                        if (gb->status == TRIPI_GRAMMAR_OK) {
                            gb_fail(gb, TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                                    "'oneOf' branches %zu and %zu are not provably disjoint in strict mode",
                                    i, j);
                        }
                        return UINT32_MAX;
                    }
                }
            }
        }
        return r;
    }

    /* Explicit type (string or union array of types) */
    if (jtype) {
        if (jtype->type == TRIPI_JSON_STRING && jtype->v.str.s) {
            if (!is_valid_schema_type_name(jtype->v.str.s)) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                        "invalid JSON Schema type '%s'", jtype->v.str.s);
                return UINT32_MAX;
            }
            return compile_schema_single_type(sc, schema, jtype->v.str.s, depth);
        }
        if (jtype->type == TRIPI_JSON_ARRAY) {
            if (jtype->v.arr.len == 0u) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE, "'type' array is empty");
                return UINT32_MAX;
            }
            uint32_t r = gb_new_rule(gb);
            if (r == UINT32_MAX) return UINT32_MAX;
            for (size_t i = 0u; i < jtype->v.arr.len; i++) {
                const TriPiJson *ti = jtype->v.arr.items[i];
                if (!ti || ti->type != TRIPI_JSON_STRING || !ti->v.str.s ||
                    !is_valid_schema_type_name(ti->v.str.s)) {
                    gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                            "invalid entry in 'type' array");
                    return UINT32_MAX;
                }
                uint32_t br = compile_schema_single_type(sc, schema, ti->v.str.s, depth);
                if (br == UINT32_MAX) return UINT32_MAX;
                if (!gb_add_single_elem_prod(gb, r, elem_rule(br))) return UINT32_MAX;
            }
            return r;
        }
        gb_fail(gb, TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "'type' must be a string or array");
        return UINT32_MAX;
    }

    /* Implicit type inference when 'type' is omitted */
    if (tripi_json_get(schema, "properties") || tripi_json_get(schema, "required") ||
        tripi_json_get(schema, "additionalProperties")) {
        return compile_schema_object_type(sc, schema, depth);
    }
    if (tripi_json_get(schema, "items") || tripi_json_get(schema, "minItems") ||
        tripi_json_get(schema, "maxItems")) {
        return compile_schema_array_type(sc, schema, depth);
    }
    if (tripi_json_get(schema, "minLength") || tripi_json_get(schema, "maxLength") ||
        tripi_json_get(schema, "pattern")) {
        return compile_schema_string_type(sc, schema);
    }
    if (tripi_json_get(schema, "minimum") || tripi_json_get(schema, "maximum")) {
        return compile_schema_single_type(sc, schema, "number", depth);
    }

    /* Unconstrained schema `{}` matches any valid JSON value */
    return gb_get_json_value(gb);
}

/* ============================================================================
 * 10. IR Analysis, Left-Recursion Elimination, Cycle Check & Flattening
 * ============================================================================ */

static bool compute_nullable(GramBuilder *gb, uint8_t *nullable) {
    memset(nullable, 0, gb->n_rules);
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t r = 0u; r < gb->n_rules; r++) {
            if (!gb_charge(gb, 1u)) return false;
            if (nullable[r]) continue;
            const BuildRule *br = &gb->rules[r];
            for (uint32_t p = 0u; p < br->len; p++) {
                const BuildProd *bp = &br->prods[p];
                if (!gb_charge(gb, bp->len ? bp->len : 1u)) return false;
                bool all_null = true;
                for (uint32_t e = 0u; e < bp->len; e++) {
                    if (bp->elems[e].kind != GRAM_ELEM_RULE || !nullable[bp->elems[e].idx]) {
                        all_null = false;
                        break;
                    }
                }
                if (all_null) {
                    nullable[r] = 1u;
                    changed = true;
                    break;
                }
            }
        }
    }
    return true;
}

/* Eliminate direct left recursion: A ::= A alpha_i | beta_j  =>
 *   A  ::= beta_j A'
 *   A' ::= alpha_i A' | eps (tail-recursive -> O(1) stack depth!) */
static bool eliminate_direct_left_recursion(GramBuilder *gb) {
    uint32_t orig_n = gb->n_rules;
    for (uint32_t r = 0u; r < orig_n; r++) {
        BuildRule *br = &gb->rules[r];
        bool has_lr = false;
        bool has_base = false;
        for (uint32_t p = 0u; p < br->len; p++) {
            BuildProd *bp = &br->prods[p];
            if (bp->len > 0u && bp->elems[0].kind == GRAM_ELEM_RULE && bp->elems[0].idx == r) {
                has_lr = true;
            } else {
                has_base = true;
            }
        }
        if (!has_lr) continue;
        if (!has_base) {
            gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
                    "left-recursive rule has no base case");
            return false;
        }

        uint32_t r_prime = gb_new_rule(gb);
        if (r_prime == UINT32_MAX) return false;
        /* Re-fetch pointer after possible realloc in gb_new_rule */
        br = &gb->rules[r];

        BuildProd *old_prods = br->prods;
        uint32_t   old_len   = br->len;
        br->prods = NULL;
        br->len   = 0u;
        br->cap   = 0u;

        bool ok = true;
        for (uint32_t p = 0u; p < old_len && ok; p++) {
            BuildProd *op = &old_prods[p];
            if (op->len > 0u && op->elems[0].kind == GRAM_ELEM_RULE && op->elems[0].idx == r) {
                /* alpha (op->elems[1..len-1]) followed by r_prime */
                if (op->len == 1u) continue; /* drop trivial A ::= A */
                BuildProd np = {0};
                for (uint32_t e = 1u; e < op->len && ok; e++) {
                    ok = bp_push_elem(gb, &np, op->elems[e]);
                }
                if (ok) ok = bp_push_elem(gb, &np, elem_rule(r_prime));
                if (ok) ok = gb_add_prod_move(gb, r_prime, &np);
                else free(np.elems);
            } else {
                /* beta followed by r_prime */
                BuildProd np = {0};
                for (uint32_t e = 0u; e < op->len && ok; e++) {
                    ok = bp_push_elem(gb, &np, op->elems[e]);
                }
                if (ok) ok = bp_push_elem(gb, &np, elem_rule(r_prime));
                if (ok) ok = gb_add_prod_move(gb, r, &np);
                else free(np.elems);
            }
        }
        for (uint32_t p = 0u; p < old_len; p++) free(old_prods[p].elems);
        free(old_prods);

        if (ok) ok = gb_add_empty_prod(gb, r_prime);
        if (!ok) return false;
    }
    return true;
}

/* Build memoized non-empty projection rule deriving exact L(rid) \ {eps}.
 * For multi-element all-nullable productions R_0 ... R_{k-1}, emits the exact
 * union over i of (R_i^+ R_{i+1} ... R_{k-1}) so no non-empty derivations are lost. */
static uint32_t build_nonempty_rule(GramBuilder *gb, uint32_t rid,
                                    const uint8_t *nullable, uint32_t orig_n,
                                    uint32_t *ne_map, int depth) {
    if (rid >= orig_n || !nullable[rid]) return rid;
    if (ne_map[rid] != UINT32_MAX) return ne_map[rid];
    if (depth > 64) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
                "nullable loop elimination recursion depth exceeded");
        return UINT32_MAX;
    }
    if (!gb_charge(gb, 1u)) return UINT32_MAX;

    uint32_t ne = gb_new_rule(gb);
    if (ne == UINT32_MAX) return UINT32_MAX;
    ne_map[rid] = ne;

    /* For a compiler-generated loop rule X ::= body X | ..., L(X)\{eps} = L(body+) L(X) */
    if (gb->rules[rid].is_loop_rule) {
        uint32_t lbody = gb->rules[rid].loop_body_rule;
        if (lbody < orig_n) {
            uint32_t lbody_ne = build_nonempty_rule(gb, lbody, nullable, orig_n,
                                                    ne_map, depth + 1);
            if (lbody_ne == UINT32_MAX) return UINT32_MAX;
            BuildProd bp = {0};
            if (!bp_push_elem(gb, &bp, elem_rule(lbody_ne)) ||
                !bp_push_elem(gb, &bp, elem_rule(rid)) ||
                !gb_add_prod_move(gb, ne, &bp)) {
                free(bp.elems);
                return UINT32_MAX;
            }
        }
        return ne;
    }

    uint32_t n_prods = gb->rules[rid].len;
    for (uint32_t p = 0u; p < n_prods; p++) {
        uint32_t plen = gb->rules[rid].prods[p].len;
        if (plen == 0u) continue; /* drop pure epsilon production */

        GramElem stack_elems[32];
        GramElem *elems = stack_elems;
        if (plen > 32u) {
            elems = (GramElem *)malloc((size_t)plen * sizeof(GramElem));
            if (!elems) {
                gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM copying nullable production elements");
                return UINT32_MAX;
            }
        }
        memcpy(elems, gb->rules[rid].prods[p].elems, (size_t)plen * sizeof(GramElem));

        bool all_null = true;
        for (uint32_t e = 0u; e < plen; e++) {
            if (elems[e].kind != GRAM_ELEM_RULE ||
                elems[e].idx >= orig_n || !nullable[elems[e].idx]) {
                all_null = false;
                break;
            }
        }

        if (!all_null) {
            BuildProd cp = {0};
            bool ok = true;
            for (uint32_t e = 0u; e < plen && ok; e++) {
                ok = bp_push_elem(gb, &cp, elems[e]);
            }
            if (!ok || !gb_add_prod_move(gb, ne, &cp)) {
                free(cp.elems);
                if (elems != stack_elems) free(elems);
                return UINT32_MAX;
            }
        } else {
            for (uint32_t i = 0u; i < plen; i++) {
                uint32_t sub_ne = build_nonempty_rule(gb, elems[i].idx, nullable,
                                                      orig_n, ne_map, depth + 1);
                if (sub_ne == UINT32_MAX) {
                    if (elems != stack_elems) free(elems);
                    return UINT32_MAX;
                }
                if (i + 1u == plen && sub_ne == ne) continue; /* skip trivial self-loop */
                BuildProd cp = {0};
                bool ok = bp_push_elem(gb, &cp, elem_rule(sub_ne));
                for (uint32_t j = i + 1u; j < plen && ok; j++) {
                    ok = bp_push_elem(gb, &cp, elems[j]);
                }
                if (!ok || !gb_add_prod_move(gb, ne, &cp)) {
                    free(cp.elems);
                    if (elems != stack_elems) free(elems);
                    return UINT32_MAX;
                }
            }
        }

        if (elems != stack_elems) free(elems);
    }
    return ne;
}

/* Fix compiler-generated GBNF loop rules (R ::= X R | ...) whose forward-referenced
 * body X turned out to be nullable (e.g. `root ::= a*; a ::= b c; b ::= "x" | ""; c ::= "y" | ""`). */
static bool fix_nullable_loop_rules(GramBuilder *gb, const uint8_t *nullable) {
    uint32_t orig_n = gb->n_rules;
    if (orig_n == 0u) return true;

    bool any_nullable_loop = false;
    for (uint32_t r = 0u; r < orig_n; r++) {
        if (!gb->rules[r].is_loop_rule) continue;
        uint32_t body = gb->rules[r].loop_body_rule;
        if (body < orig_n && nullable[body]) {
            any_nullable_loop = true;
            break;
        }
    }
    if (!any_nullable_loop) return true;

    uint32_t *ne_map  = (uint32_t *)malloc((size_t)orig_n * sizeof(uint32_t));
    uint32_t *loop_ne = (uint32_t *)malloc((size_t)orig_n * sizeof(uint32_t));
    if (!ne_map || !loop_ne) {
        free(ne_map);
        free(loop_ne);
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM allocating nullable loop tables");
        return false;
    }
    for (uint32_t i = 0u; i < orig_n; i++) {
        ne_map[i]  = UINT32_MAX;
        loop_ne[i] = UINT32_MAX;
    }

    /* Phase 1: build non-empty projections before mutating any original loop rule */
    for (uint32_t r = 0u; r < orig_n; r++) {
        if (!gb->rules[r].is_loop_rule) continue;
        uint32_t body = gb->rules[r].loop_body_rule;
        if (body >= orig_n || !nullable[body]) continue;
        uint32_t ne = build_nonempty_rule(gb, body, nullable, orig_n, ne_map, 0);
        if (ne == UINT32_MAX) {
            free(ne_map);
            free(loop_ne);
            return false;
        }
        loop_ne[r] = ne;
    }

    /* Phase 2: replace each nullable-body loop rule with `r ::= ne r | ""` */
    bool ok = true;
    for (uint32_t r = 0u; r < orig_n && ok; r++) {
        uint32_t ne = loop_ne[r];
        if (ne == UINT32_MAX) continue;

        BuildRule *lr = &gb->rules[r];
        for (uint32_t p = 0u; p < lr->len; p++) free(lr->prods[p].elems);
        free(lr->prods);
        lr->prods = NULL;
        lr->len = lr->cap = 0u;

        if (gb->rules[ne].len > 0u) {
            BuildProd bp = {0};
            if (!bp_push_elem(gb, &bp, elem_rule(ne)) ||
                !bp_push_elem(gb, &bp, elem_rule(r)) ||
                !gb_add_prod_move(gb, r, &bp)) {
                free(bp.elems);
                ok = false;
                break;
            }
        }
        /* Since original body could match empty, both X* and X+ can match empty */
        if (!gb_add_empty_prod(gb, r)) {
            ok = false;
            break;
        }
    }

    free(ne_map);
    free(loop_ne);
    return ok;
}

static bool prune_unproductive(GramBuilder *gb, uint32_t root_rule) {
    uint8_t *prod = (uint8_t *)calloc(gb->n_rules ? gb->n_rules : 1u, 1u);
    if (!prod) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM in productivity check");
        return false;
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t r = 0u; r < gb->n_rules; r++) {
            if (!gb_charge(gb, 1u)) {
                free(prod);
                return false;
            }
            if (prod[r]) continue;
            const BuildRule *br = &gb->rules[r];
            for (uint32_t p = 0u; p < br->len; p++) {
                const BuildProd *bp = &br->prods[p];
                if (!gb_charge(gb, bp->len ? bp->len : 1u)) {
                    free(prod);
                    return false;
                }
                bool ok = true;
                for (uint32_t e = 0u; e < bp->len; e++) {
                    if (bp->elems[e].kind == GRAM_ELEM_RULE && !prod[bp->elems[e].idx]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    prod[r] = 1u;
                    changed = true;
                    break;
                }
            }
        }
    }

    if (root_rule >= gb->n_rules || !prod[root_rule]) {
        free(prod);
        gb_fail(gb, TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
                "grammar root rule cannot derive any finite string");
        return false;
    }

    /* Drop unproductive productions */
    for (uint32_t r = 0u; r < gb->n_rules; r++) {
        if (!gb_charge(gb, 1u)) {
            free(prod);
            return false;
        }
        BuildRule *br = &gb->rules[r];
        uint32_t w = 0u;
        for (uint32_t p = 0u; p < br->len; p++) {
            BuildProd *bp = &br->prods[p];
            bool ok = true;
            for (uint32_t e = 0u; e < bp->len; e++) {
                if (bp->elems[e].kind == GRAM_ELEM_RULE && !prod[bp->elems[e].idx]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                if (w != p) br->prods[w] = br->prods[p];
                w++;
            } else {
                free(bp->elems);
                bp->elems = NULL;
            }
        }
        br->len = w;
    }
    free(prod);
    return true;
}

/* Verify nullable-prefix call graph is a strict DAG (rejects indirect left recursion
 * and pure epsilon cycles at compile time so runtime expansion ALWAYS terminates!). */
static bool check_no_nullable_prefix_cycles(GramBuilder *gb, const uint8_t *nullable) {
    uint32_t n = gb->n_rules;
    uint8_t *color = (uint8_t *)calloc(n ? n : 1u, 1u); /* 0=white, 1=gray, 2=black */
    typedef struct { uint32_t r; uint32_t p; uint32_t e; } DfsFrame;
    DfsFrame *stack = (DfsFrame *)malloc((size_t)(n + 1u) * sizeof(DfsFrame));
    if (!color || !stack) {
        free(color); free(stack);
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM in cycle check");
        return false;
    }

    bool ok = true;
    for (uint32_t start = 0u; start < n && ok; start++) {
        if (color[start] != 0u) continue;
        size_t sp = 0u;
        color[start] = 1u;
        stack[sp].r = start;
        stack[sp].p = 0u;
        stack[sp].e = 0u;
        sp++;

        while (sp > 0u && ok) {
            if (!gb_charge(gb, 1u)) { ok = false; break; }
            DfsFrame *top = &stack[sp - 1u];
            const BuildRule *br = &gb->rules[top->r];
            bool pushed = false;

            while (top->p < br->len && !pushed) {
                const BuildProd *bp = &br->prods[top->p];
                while (top->e < bp->len) {
                    GramElem ge = bp->elems[top->e];
                    top->e++;
                    if (ge.kind != GRAM_ELEM_RULE) {
                        /* Consumes a terminal byte -> stops nullable prefix for this production */
                        top->e = bp->len;
                        break;
                    }
                    uint32_t target = ge.idx;
                    if (color[target] == 1u) {
                        gb_fail(gb, TRIPI_GRAMMAR_ERR_CYCLE,
                                "indirect left-recursive or epsilon-cyclic grammar is unsupported");
                        ok = false;
                        break;
                    }
                    if (color[target] == 0u) {
                        /* If target is non-nullable, we finish this production after returning */
                        if (!nullable[target]) top->e = bp->len;
                        color[target] = 1u;
                        stack[sp].r = target;
                        stack[sp].p = 0u;
                        stack[sp].e = 0u;
                        sp++;
                        pushed = true;
                        break;
                    }
                    if (!nullable[target]) {
                        top->e = bp->len;
                        break;
                    }
                }
                if (!ok) break;
                if (!pushed) {
                    top->p++;
                    top->e = 0u;
                }
            }
            if (!pushed && ok) {
                color[top->r] = 2u;
                sp--;
            }
        }
    }

    free(color);
    free(stack);
    return ok;
}

static TriPiGrammar *gb_finalize(GramBuilder *gb, TriPiConstraintKind kind, uint32_t root_rule) {
    if (gb->status != TRIPI_GRAMMAR_OK || root_rule >= gb->n_rules) return NULL;

    if (!eliminate_direct_left_recursion(gb)) return NULL;

    uint8_t *nullable = (uint8_t *)calloc(gb->n_rules ? gb->n_rules : 1u, 1u);
    if (!nullable) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM in nullable analysis");
        return NULL;
    }
    if (!compute_nullable(gb, nullable)) {
        free(nullable);
        return NULL;
    }
    bool loop_ok = fix_nullable_loop_rules(gb, nullable);
    free(nullable);
    if (!loop_ok) return NULL;

    if (!prune_unproductive(gb, root_rule)) return NULL;

    nullable = (uint8_t *)calloc(gb->n_rules ? gb->n_rules : 1u, 1u);
    if (!nullable) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM in post-prune nullable analysis");
        return NULL;
    }
    if (!compute_nullable(gb, nullable)) {
        free(nullable);
        return NULL;
    }
    bool dag_ok = check_no_nullable_prefix_cycles(gb, nullable);
    free(nullable);
    if (!dag_ok) return NULL;

    /* Compute flat array sizes */
    uint64_t total_prods = 0u;
    uint64_t total_elems = 0u;
    for (uint32_t r = 0u; r < gb->n_rules; r++) {
        total_prods += gb->rules[r].len;
        for (uint32_t p = 0u; p < gb->rules[r].len; p++) {
            total_elems += (uint64_t)gb->rules[r].prods[p].len + 1u; /* +1 for GRAM_ELEM_END */
        }
    }
    if (total_prods > gb->limits.max_nodes * 2u || total_elems > (uint64_t)gb->limits.max_nodes * 2u) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "flattened grammar exceeds node budget");
        return NULL;
    }

    TriPiGrammar *g = (TriPiGrammar *)calloc(1u, sizeof(TriPiGrammar));
    if (!g) {
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM allocating TriPiGrammar");
        return NULL;
    }
    g->kind        = kind;
    g->limits      = gb->limits;
    g->root_rule   = root_rule;
    g->n_rules     = gb->n_rules;
    g->n_prods     = (uint32_t)total_prods;
    g->n_elems     = (uint32_t)total_elems;
    g->n_byte_sets = gb->n_byte_sets;
    g->compile_ops = gb->compile_ops;

    g->rules     = (GramRule *)calloc(g->n_rules ? g->n_rules : 1u, sizeof(GramRule));
    g->prods     = (GramProd *)calloc(g->n_prods ? g->n_prods : 1u, sizeof(GramProd));
    g->elems     = (GramElem *)calloc(g->n_elems ? g->n_elems : 1u, sizeof(GramElem));
    g->byte_sets = (ByteSet *)calloc(g->n_byte_sets ? g->n_byte_sets : 1u, sizeof(ByteSet));
    if (!g->rules || !g->prods || !g->elems || !g->byte_sets) {
        tripi_grammar_destroy(g);
        gb_fail(gb, TRIPI_GRAMMAR_ERR_OOM, "OOM allocating flattened grammar arrays");
        return NULL;
    }

    if (g->n_byte_sets > 0u) {
        memcpy(g->byte_sets, gb->byte_sets, (size_t)g->n_byte_sets * sizeof(ByteSet));
    }

    uint32_t p_cur = 0u;
    uint32_t e_cur = 0u;
    for (uint32_t r = 0u; r < gb->n_rules; r++) {
        g->rules[r].prod_off = p_cur;
        g->rules[r].n_prods  = gb->rules[r].len;
        for (uint32_t p = 0u; p < gb->rules[r].len; p++) {
            const BuildProd *bp = &gb->rules[r].prods[p];
            g->prods[p_cur].elem_off = e_cur;
            g->prods[p_cur].n_elems  = bp->len;
            if (bp->len > 0u) {
                memcpy(g->elems + e_cur, bp->elems, (size_t)bp->len * sizeof(GramElem));
                e_cur += bp->len;
            }
            GramElem end_e = { GRAM_ELEM_END, 0u, 0u, 0u, 0u };
            g->elems[e_cur++] = end_e;
            p_cur++;
        }
    }
    return g;
}

/* ============================================================================
 * 11. Public Compilation Entry Points
 * ============================================================================ */

void tripi_grammar_destroy(TriPiGrammar *g) {
    if (!g) return;
    free(g->rules);
    free(g->prods);
    free(g->elems);
    free(g->byte_sets);
    free(g);
}

void tripi_grammar_info(const TriPiGrammar *g, TriPiGrammarInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!g) return;
    out->kind              = g->kind;
    out->n_rules           = g->n_rules;
    out->n_prods           = g->n_prods;
    out->n_elems           = g->n_elems;
    out->n_byte_sets       = g->n_byte_sets;
    out->compile_ops       = g->compile_ops;
    out->max_stack_depth   = g->limits.max_stack_depth;
    out->max_active_states = g->limits.max_active_states;
    out->max_mask_cache    = g->limits.max_mask_cache;
    out->strict            = g->limits.strict;
}

TriPiGrammar *tripi_grammar_compile_json_schema_node(
    const TriPiJson *schema_obj,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!schema_obj) {
        set_err(err_buf, err_cap, "null schema object");
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_ARG;
        return NULL;
    }

    TriPiGrammarLimits lim;
    resolve_limits(limits_opt, &lim);

    GramBuilder gb;
    gb_init(&gb, &lim, err_buf, err_cap);

    SchemaCtx sc;
    memset(&sc, 0, sizeof(sc));
    sc.gb          = &gb;
    sc.root_schema = schema_obj;

    uint32_t body = compile_schema_node(&sc, schema_obj, 0);
    schema_ctx_free(&sc);

    TriPiGrammar *g = NULL;
    if (gb.status == TRIPI_GRAMMAR_OK && body != UINT32_MAX) {
        /* Wrap top-level JSON value with optional bounded whitespace */
        uint32_t ws   = gb_get_ws(&gb);
        uint32_t root = gb_new_rule(&gb);
        if (ws != UINT32_MAX && root != UINT32_MAX) {
            BuildProd bp = {0};
            if (bp_push_elem(&gb, &bp, elem_rule(ws)) &&
                bp_push_elem(&gb, &bp, elem_rule(body)) &&
                bp_push_elem(&gb, &bp, elem_rule(ws)) &&
                gb_add_prod_move(&gb, root, &bp)) {
                g = gb_finalize(&gb, TRIPI_CONSTRAINT_JSON_SCHEMA, root);
            } else {
                free(bp.elems);
            }
        }
    }

    TriPiGrammarStatus st = g ? TRIPI_GRAMMAR_OK :
                            (gb.status != TRIPI_GRAMMAR_OK ? gb.status : TRIPI_GRAMMAR_ERR_OOM);
    gb_free(&gb);
    if (out_status_opt) *out_status_opt = st;
    return g;
}

TriPiGrammar *tripi_grammar_compile_json_schema(
    const char *schema_json,
    size_t schema_len,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!schema_json || schema_len == 0u) {
        set_err(err_buf, err_cap, "empty JSON Schema specification");
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_ARG;
        return NULL;
    }

    TriPiGrammarLimits lim;
    resolve_limits(limits_opt, &lim);
    if (schema_len > lim.max_spec_bytes) {
        set_err(err_buf, err_cap, "JSON Schema size (%zu) exceeds max_spec_bytes (%u)",
                schema_len, lim.max_spec_bytes);
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED;
        return NULL;
    }

    TriPiJson *j = tripi_json_parse_ex(schema_json, schema_len, TRIPI_JSON_PARSE_STRICT,
                                       err_buf, err_cap);
    if (!j) {
        if (err_buf && err_cap > 0u && err_buf[0] == '\0') {
            set_err(err_buf, err_cap, "invalid JSON Schema JSON");
        }
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_SYNTAX;
        return NULL;
    }

    TriPiGrammar *g = tripi_grammar_compile_json_schema_node(j, &lim, out_status_opt,
                                                             err_buf, err_cap);
    tripi_json_free(j);
    return g;
}

TriPiGrammar *tripi_grammar_compile_gbnf(
    const char *gbnf,
    size_t gbnf_len,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!gbnf || gbnf_len == 0u) {
        set_err(err_buf, err_cap, "empty GBNF specification");
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_ARG;
        return NULL;
    }

    TriPiGrammarLimits lim;
    resolve_limits(limits_opt, &lim);
    if (gbnf_len > lim.max_spec_bytes) {
        set_err(err_buf, err_cap, "GBNF size (%zu) exceeds max_spec_bytes (%u)",
                gbnf_len, lim.max_spec_bytes);
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED;
        return NULL;
    }
    if (memchr(gbnf, '\0', gbnf_len) != NULL) {
        set_err(err_buf, err_cap, "embedded NUL byte not allowed in GBNF");
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_SYNTAX;
        return NULL;
    }

    GramBuilder gb;
    gb_init(&gb, &lim, err_buf, err_cap);

    uint32_t root = compile_gbnf_program(&gb, gbnf, gbnf_len);
    TriPiGrammar *g = NULL;
    if (gb.status == TRIPI_GRAMMAR_OK && root != UINT32_MAX) {
        g = gb_finalize(&gb, TRIPI_CONSTRAINT_GBNF, root);
    }

    TriPiGrammarStatus st = g ? TRIPI_GRAMMAR_OK :
                            (gb.status != TRIPI_GRAMMAR_OK ? gb.status : TRIPI_GRAMMAR_ERR_OOM);
    gb_free(&gb);
    if (out_status_opt) *out_status_opt = st;
    return g;
}

TriPiGrammar *tripi_grammar_compile_regex(
    const char *regex,
    size_t regex_len,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!regex) {
        set_err(err_buf, err_cap, "null regex specification");
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_ARG;
        return NULL;
    }
    if (regex_len == 0u) {
        set_err(err_buf, err_cap, "empty regex specification");
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_SYNTAX;
        return NULL;
    }

    TriPiGrammarLimits lim;
    resolve_limits(limits_opt, &lim);
    if (regex_len > lim.max_spec_bytes) {
        set_err(err_buf, err_cap, "regex size (%zu) exceeds max_spec_bytes (%u)",
                regex_len, lim.max_spec_bytes);
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED;
        return NULL;
    }
    if (memchr(regex, '\0', regex_len) != NULL) {
        set_err(err_buf, err_cap, "embedded NUL byte not allowed in regex");
        if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_SYNTAX;
        return NULL;
    }

    GramBuilder gb;
    gb_init(&gb, &lim, err_buf, err_cap);

    uint32_t root = compile_regex_body(&gb, regex, regex_len, false);
    TriPiGrammar *g = NULL;
    if (gb.status == TRIPI_GRAMMAR_OK && root != UINT32_MAX) {
        g = gb_finalize(&gb, TRIPI_CONSTRAINT_REGEX, root);
    }

    TriPiGrammarStatus st = g ? TRIPI_GRAMMAR_OK :
                            (gb.status != TRIPI_GRAMMAR_OK ? gb.status : TRIPI_GRAMMAR_ERR_OOM);
    gb_free(&gb);
    if (out_status_opt) *out_status_opt = st;
    return g;
}

TriPiGrammar *tripi_grammar_compile(
    TriPiConstraintKind kind,
    const char *spec,
    size_t spec_len,
    const TriPiGrammarLimits *limits_opt,
    TriPiGrammarStatus *out_status_opt,
    char *err_buf,
    size_t err_cap
) {
    switch (kind) {
        case TRIPI_CONSTRAINT_JSON_SCHEMA:
            return tripi_grammar_compile_json_schema(spec, spec_len, limits_opt,
                                                     out_status_opt, err_buf, err_cap);
        case TRIPI_CONSTRAINT_GBNF:
            return tripi_grammar_compile_gbnf(spec, spec_len, limits_opt,
                                              out_status_opt, err_buf, err_cap);
        case TRIPI_CONSTRAINT_REGEX:
            return tripi_grammar_compile_regex(spec, spec_len, limits_opt,
                                               out_status_opt, err_buf, err_cap);
        default:
            set_err(err_buf, err_cap, "unsupported constraint kind %d", (int)kind);
            if (out_status_opt) *out_status_opt = TRIPI_GRAMMAR_ERR_INVALID_ARG;
            return NULL;
    }
}

/* ============================================================================
 * 12. Stop-String Validation Against Compiled Grammar
 * ============================================================================ */

static TriPiGrammarStatus grammar_productive_without_bytes(const TriPiGrammar *g,
                                                           const ByteSet *forbid,
                                                           bool *out_productive) {
    *out_productive = false;
    uint8_t *prod = (uint8_t *)calloc(g->n_rules ? g->n_rules : 1u, 1u);
    if (!prod) return TRIPI_GRAMMAR_ERR_OOM;
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t r = 0u; r < g->n_rules; r++) {
            if (prod[r]) continue;
            GramRule gr = g->rules[r];
            for (uint32_t pi = 0u; pi < gr.n_prods; pi++) {
                GramProd gp = g->prods[gr.prod_off + pi];
                bool ok = true;
                for (uint32_t ei = 0u; ei < gp.n_elems; ei++) {
                    GramElem e = g->elems[gp.elem_off + ei];
                    if (e.kind == GRAM_ELEM_RULE) {
                        if (!prod[e.idx]) { ok = false; break; }
                    } else {
                        ByteSet bs;
                        bs_zero(&bs);
                        gram_elem_add_first_bytes(g, e, &bs);
                        bool any_allowed = false;
                        for (int w = 0; w < 4; w++) {
                            if ((bs.w[w] & ~forbid->w[w]) != 0ULL) {
                                any_allowed = true;
                                break;
                            }
                        }
                        if (!any_allowed) { ok = false; break; }
                    }
                }
                if (ok) {
                    prod[r] = 1u;
                    changed = true;
                    break;
                }
            }
        }
    }
    *out_productive = (prod[g->root_rule] != 0u);
    free(prod);
    return TRIPI_GRAMMAR_OK;
}

static bool buf_contains_any_stop(const char *s, size_t slen,
                                  const char *const *stops, const size_t *stop_lens,
                                  size_t n_stops) {
    for (size_t i = 0u; i < n_stops; i++) {
        size_t nl = stop_lens[i];
        if (nl == 0u || nl > slen) continue;
        for (size_t pos = 0u; pos + nl <= slen; pos++) {
            if (memcmp(s + pos, stops[i], nl) == 0) return true;
        }
    }
    return false;
}

#define STOP_WIT_MAX_PER_RULE 4u
#define STOP_WIT_MAX_LEN      192u

typedef struct {
    char  *strs[STOP_WIT_MAX_PER_RULE];
    size_t lens[STOP_WIT_MAX_PER_RULE];
    uint32_t count;
    bool     truncated; /* true if shortest derivation exceeded STOP_WIT_MAX_LEN */
} RuleWitness;

static bool wit_add(RuleWitness *rw, const char *s, size_t len, bool *out_oom) {
    for (uint32_t i = 0u; i < rw->count; i++) {
        if (rw->lens[i] == len && (len == 0u || memcmp(rw->strs[i], s, len) == 0)) {
            return false;
        }
    }
    if (rw->count >= STOP_WIT_MAX_PER_RULE) return false;
    char *cp = (char *)malloc(len + 1u);
    if (!cp) {
        if (out_oom) *out_oom = true;
        return false;
    }
    if (len > 0u) memcpy(cp, s, len);
    cp[len] = '\0';
    rw->strs[rw->count] = cp;
    rw->lens[rw->count] = len;
    rw->count++;
    return true;
}

TriPiGrammarStatus tripi_grammar_validate_stops(
    const TriPiGrammar *g,
    const char *const *stops,
    size_t n_stops,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!g) {
        set_err(err_buf, err_cap, "null grammar in validate_stops");
        return TRIPI_GRAMMAR_ERR_INVALID_ARG;
    }
    if (n_stops == 0u) return TRIPI_GRAMMAR_OK;
    if (!stops || n_stops > TRIPI_REQ_OPTS_MAX_STOPS) {
        set_err(err_buf, err_cap, "invalid stop list or count (%zu > %u)",
                n_stops, TRIPI_REQ_OPTS_MAX_STOPS);
        return TRIPI_GRAMMAR_ERR_INVALID_STOP;
    }

    size_t stop_lens[TRIPI_REQ_OPTS_MAX_STOPS];
    ByteSet forbid_single;
    bs_zero(&forbid_single);
    bool has_single = false;
    bool has_multi  = false;

    for (size_t i = 0u; i < n_stops; i++) {
        if (!stops[i] || stops[i][0] == '\0') {
            set_err(err_buf, err_cap, "stop string #%zu is NULL or empty", i);
            return TRIPI_GRAMMAR_ERR_INVALID_STOP;
        }
        size_t sl = strlen(stops[i]);
        if (sl > TRIPI_REQ_OPTS_MAX_STOP_LEN) {
            set_err(err_buf, err_cap, "stop string #%zu exceeds max length", i);
            return TRIPI_GRAMMAR_ERR_INVALID_STOP;
        }
        stop_lens[i] = sl;
        if (sl == 1u) {
            bs_set(&forbid_single, (uint8_t)stops[i][0]);
            has_single = true;
        } else {
            has_multi = true;
        }
    }

    /* Exact single-byte stop exclusion check */
    if (has_single) {
        bool productive = false;
        TriPiGrammarStatus prc = grammar_productive_without_bytes(g, &forbid_single, &productive);
        if (prc != TRIPI_GRAMMAR_OK) {
            set_err(err_buf, err_cap, "OOM validating stop strings against grammar");
            return prc;
        }
        if (!productive) {
            set_err(err_buf, err_cap,
                    "stop string(s) forbid a required byte of the grammar (no valid output possible)");
            return TRIPI_GRAMMAR_ERR_INVALID_STOP;
        }
    }

    if (!has_multi) return TRIPI_GRAMMAR_OK;

    /* Bounded bottom-up avoiding-witness search for multi-byte stop combinations */
    RuleWitness *wits = (RuleWitness *)calloc(g->n_rules ? g->n_rules : 1u, sizeof(RuleWitness));
    if (!wits) return TRIPI_GRAMMAR_ERR_OOM;

    bool changed = true;
    bool wit_oom = false;
    uint32_t iters = 0u;
    const uint32_t max_iters = (g->n_rules < 64u) ? 64u : (g->n_rules + 16u);
    while (changed && !wit_oom && iters < max_iters) {
        changed = false;
        iters++;
        for (uint32_t r = 0u; r < g->n_rules && !wit_oom; r++) {
            if (wits[r].count >= STOP_WIT_MAX_PER_RULE) continue;
            GramRule gr = g->rules[r];
            for (uint32_t pi = 0u; pi < gr.n_prods && wits[r].count < STOP_WIT_MAX_PER_RULE && !wit_oom; pi++) {
                GramProd gp = g->prods[gr.prod_off + pi];
                if (gp.n_elems == 0u) {
                    if (wit_add(&wits[r], "", 0u, &wit_oom)) changed = true;
                    continue;
                }
                /* Try up to STOP_WIT_MAX_PER_RULE variant combinations along this production */
                for (uint32_t variant = 0u;
                     variant < STOP_WIT_MAX_PER_RULE && wits[r].count < STOP_WIT_MAX_PER_RULE && !wit_oom;
                     variant++) {
                    char buf[STOP_WIT_MAX_LEN + 1u];
                    size_t blen = 0u;
                    bool possible = true;
                    bool over_len = false;

                    for (uint32_t ei = 0u; ei < gp.n_elems; ei++) {
                        GramElem e = g->elems[gp.elem_off + ei];
                        if (e.kind == GRAM_ELEM_RULE) {
                            const RuleWitness *rw = &wits[e.idx];
                            if (rw->count == 0u) {
                                if (rw->truncated) over_len = true;
                                possible = false;
                                break;
                            }
                            uint32_t pick = variant % rw->count;
                            if (blen + rw->lens[pick] > STOP_WIT_MAX_LEN) {
                                over_len = true;
                                possible = false;
                                break;
                            }
                            if (rw->lens[pick] > 0u) {
                                memcpy(buf + blen, rw->strs[pick], rw->lens[pick]);
                                blen += rw->lens[pick];
                            }
                        } else {
                            ByteSet bs;
                            bs_zero(&bs);
                            gram_elem_add_first_bytes(g, e, &bs);
                            int chosen_b = -1;
                            uint32_t seen = 0u;
                            /* Pick a deterministic allowed byte not in forbid_single */
                            for (int b = 0; b < 256; b++) {
                                if (bs_test(&bs, (uint8_t)b) && !bs_test(&forbid_single, (uint8_t)b)) {
                                    if (chosen_b < 0 || seen == variant) {
                                        chosen_b = b;
                                        if (seen == variant) break;
                                    }
                                    seen++;
                                }
                            }
                            if (chosen_b < 0) {
                                possible = false;
                                break;
                            }
                            if (blen + 1u > STOP_WIT_MAX_LEN) {
                                over_len = true;
                                possible = false;
                                break;
                            }
                            buf[blen++] = (char)(uint8_t)chosen_b;
                        }
                    }
                    if (over_len) wits[r].truncated = true;
                    if (!possible) continue;
                    buf[blen] = '\0';
                    if (!buf_contains_any_stop(buf, blen, stops, stop_lens, n_stops)) {
                        if (wit_add(&wits[r], buf, blen, &wit_oom)) changed = true;
                    }
                }
            }
        }
    }

    bool ok = !wit_oom && ((wits[g->root_rule].count > 0u) || wits[g->root_rule].truncated);
    for (uint32_t r = 0u; r < g->n_rules; r++) {
        for (uint32_t i = 0u; i < wits[r].count; i++) free(wits[r].strs[i]);
    }
    free(wits);

    if (wit_oom) {
        set_err(err_buf, err_cap, "OOM validating multi-byte stop strings against grammar");
        return TRIPI_GRAMMAR_ERR_OOM;
    }
    if (!ok) {
        set_err(err_buf, err_cap,
                "stop string combination precludes all valid accepting derivations of grammar");
        return TRIPI_GRAMMAR_ERR_INVALID_STOP;
    }
    return TRIPI_GRAMMAR_OK;
}

/* ============================================================================
 * 13. Immutable First-Byte-Indexed, Lex-Sorted Vocabulary (TriPiGrammarVocab)
 * ============================================================================ */

enum {
    GVOCAB_FLAG_EOS     = 1u << 0,
    GVOCAB_FLAG_SPECIAL = 1u << 1,
};

struct TriPiGrammarVocab {
    int32_t  vocab_size;
    uint64_t vocab_id;
    uint8_t *pool;
    size_t   pool_len;
    size_t   *tok_off;
    uint32_t *tok_len;
    uint8_t  *tok_flags;

    /* Normal (non-empty, non-special) tokens partitioned into 256 lex-sorted buckets by byte[0] */
    uint32_t bucket_off[256];
    uint32_t bucket_cnt[256];
    int32_t *bucket_ids;
    uint32_t n_normal;

    /* EOS token IDs */
    int32_t *eos_ids;
    uint32_t n_eos;
};

typedef struct {
    const uint8_t  *pool;
    const size_t   *off;
    const uint32_t *len;
} VocabSortCtx;

static int cmp_vocab_tok_lex(const void *pa, const void *pb, void *arg) {
    const VocabSortCtx *ctx = (const VocabSortCtx *)arg;
    int32_t ia = *(const int32_t *)pa;
    int32_t ib = *(const int32_t *)pb;
    uint32_t la = ctx->len[ia];
    uint32_t lb = ctx->len[ib];
    uint32_t lm = (la < lb) ? la : lb;
    if (lm > 0u) {
        int c = memcmp(ctx->pool + ctx->off[ia], ctx->pool + ctx->off[ib], lm);
        if (c != 0) return c;
    }
    if (la < lb) return -1;
    if (la > lb) return 1;
    return (ia < ib) ? -1 : ((ia > ib) ? 1 : 0);
}

/* Portable heapsort using VocabSortCtx (avoids non-portable qsort_r differences across libc) */
static void sort_bucket_lex(int32_t *ids, uint32_t n, const VocabSortCtx *ctx) {
    if (n <= 1u) return;
    /* Build max-heap */
    for (uint32_t start = n / 2u; start > 0u; start--) {
        uint32_t root = start - 1u;
        for (;;) {
            uint32_t child = root * 2u + 1u;
            if (child >= n) break;
            if (child + 1u < n &&
                cmp_vocab_tok_lex(&ids[child], &ids[child + 1u], (void *)ctx) < 0) {
                child++;
            }
            if (cmp_vocab_tok_lex(&ids[root], &ids[child], (void *)ctx) < 0) {
                int32_t tmp = ids[root]; ids[root] = ids[child]; ids[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
    /* Extract */
    for (uint32_t end = n - 1u; end > 0u; end--) {
        int32_t tmp = ids[0]; ids[0] = ids[end]; ids[end] = tmp;
        uint32_t root = 0u;
        for (;;) {
            uint32_t child = root * 2u + 1u;
            if (child >= end) break;
            if (child + 1u < end &&
                cmp_vocab_tok_lex(&ids[child], &ids[child + 1u], (void *)ctx) < 0) {
                child++;
            }
            if (cmp_vocab_tok_lex(&ids[root], &ids[child], (void *)ctx) < 0) {
                int32_t t2 = ids[root]; ids[root] = ids[child]; ids[child] = t2;
                root = child;
            } else {
                break;
            }
        }
    }
}

TriPiGrammarVocab *tripi_grammar_vocab_create_fn(
    int32_t vocab_size,
    uint64_t vocab_id,
    TriPiGrammarVocabFillFn fill_fn,
    void *user
) {
    if (vocab_size <= 0 || vocab_size > 2000000 || !fill_fn) return NULL;
    TriPiGrammarVocab *v = (TriPiGrammarVocab *)calloc(1u, sizeof(TriPiGrammarVocab));
    if (!v) return NULL;
    v->vocab_size = vocab_size;
    v->vocab_id   = vocab_id;

    v->tok_off   = (size_t *)calloc((size_t)vocab_size, sizeof(size_t));
    v->tok_len   = (uint32_t *)calloc((size_t)vocab_size, sizeof(uint32_t));
    v->tok_flags = (uint8_t *)calloc((size_t)vocab_size, 1u);
    if (!v->tok_off || !v->tok_len || !v->tok_flags) {
        tripi_grammar_vocab_destroy(v);
        return NULL;
    }

    size_t pool_cap = (size_t)vocab_size * 8u;
    if (pool_cap < 256u) pool_cap = 256u;
    v->pool = (uint8_t *)malloc(pool_cap);
    if (!v->pool) {
        tripi_grammar_vocab_destroy(v);
        return NULL;
    }

    uint32_t n_normal = 0u;
    uint32_t n_eos    = 0u;
    for (int32_t id = 0; id < vocab_size; id++) {
        TriPiGrammarTokenInfo ti;
        memset(&ti, 0, sizeof(ti));
        if (!fill_fn(id, &ti, user)) {
            tripi_grammar_vocab_destroy(v);
            return NULL;
        }
        if (ti.len > 65536u || (ti.len > 0u && !ti.bytes)) {
            tripi_grammar_vocab_destroy(v);
            return NULL;
        }
        uint8_t fl = 0u;
        if (ti.is_eos)     fl |= GVOCAB_FLAG_EOS;
        if (ti.is_special) fl |= GVOCAB_FLAG_SPECIAL;
        v->tok_flags[id] = fl;
        v->tok_len[id]   = ti.len;
        if (ti.len > 0u) {
            if ((size_t)ti.len > SIZE_MAX - v->pool_len) {
                tripi_grammar_vocab_destroy(v);
                return NULL;
            }
            if (v->pool_len + (size_t)ti.len > pool_cap) {
                size_t ncap = pool_cap;
                while (v->pool_len + (size_t)ti.len > ncap) {
                    if (ncap > SIZE_MAX / 2u) {
                        tripi_grammar_vocab_destroy(v);
                        return NULL;
                    }
                    ncap *= 2u;
                }
                uint8_t *np = (uint8_t *)realloc(v->pool, ncap);
                if (!np) {
                    tripi_grammar_vocab_destroy(v);
                    return NULL;
                }
                v->pool  = np;
                pool_cap = ncap;
            }
            v->tok_off[id] = v->pool_len;
            memcpy(v->pool + v->pool_len, ti.bytes, ti.len);
            v->pool_len += ti.len;
        }
        if (ti.is_eos) {
            n_eos++;
        } else if (!ti.is_special && ti.len > 0u) {
            uint8_t b0 = v->pool[v->tok_off[id]];
            v->bucket_cnt[b0]++;
            n_normal++;
        }
    }

    v->n_normal = n_normal;
    v->n_eos    = n_eos;
    if (n_eos > 0u) {
        v->eos_ids = (int32_t *)malloc((size_t)n_eos * sizeof(int32_t));
        if (!v->eos_ids) { tripi_grammar_vocab_destroy(v); return NULL; }
    }
    if (n_normal > 0u) {
        v->bucket_ids = (int32_t *)malloc((size_t)n_normal * sizeof(int32_t));
        if (!v->bucket_ids) { tripi_grammar_vocab_destroy(v); return NULL; }
    }

    uint32_t cur = 0u;
    uint32_t cursor[256];
    for (int b = 0; b < 256; b++) {
        v->bucket_off[b] = cur;
        cursor[b]        = cur;
        cur += v->bucket_cnt[b];
    }

    uint32_t eos_cur = 0u;
    for (int32_t id = 0; id < vocab_size; id++) {
        uint8_t fl = v->tok_flags[id];
        if (fl & GVOCAB_FLAG_EOS) {
            v->eos_ids[eos_cur++] = id;
        } else if (!(fl & GVOCAB_FLAG_SPECIAL) && v->tok_len[id] > 0u) {
            uint8_t b0 = v->pool[v->tok_off[id]];
            v->bucket_ids[cursor[b0]++] = id;
        }
    }

    VocabSortCtx sctx = { v->pool, v->tok_off, v->tok_len };
    for (int b = 0; b < 256; b++) {
        if (v->bucket_cnt[b] > 1u) {
            sort_bucket_lex(v->bucket_ids + v->bucket_off[b], v->bucket_cnt[b], &sctx);
        }
    }
    return v;
}

static bool vocab_array_fill_cb(int32_t token_id, TriPiGrammarTokenInfo *out, void *user) {
    const TriPiGrammarTokenInfo *arr = (const TriPiGrammarTokenInfo *)user;
    *out = arr[token_id];
    return true;
}

TriPiGrammarVocab *tripi_grammar_vocab_create(
    const TriPiGrammarTokenInfo *tokens,
    int32_t vocab_size,
    uint64_t vocab_id
) {
    if (!tokens || vocab_size <= 0) return NULL;
    return tripi_grammar_vocab_create_fn(vocab_size, vocab_id, vocab_array_fill_cb, (void *)tokens);
}

void tripi_grammar_vocab_destroy(TriPiGrammarVocab *v) {
    if (!v) return;
    free(v->pool);
    free(v->tok_off);
    free(v->tok_len);
    free(v->tok_flags);
    free(v->bucket_ids);
    free(v->eos_ids);
    free(v);
}

int32_t tripi_grammar_vocab_size(const TriPiGrammarVocab *v) {
    return v ? v->vocab_size : 0;
}

uint64_t tripi_grammar_vocab_id(const TriPiGrammarVocab *v) {
    return v ? v->vocab_id : 0ULL;
}

bool tripi_grammar_vocab_token(const TriPiGrammarVocab *v,
                               int32_t token_id,
                               TriPiGrammarTokenInfo *out) {
    if (!v || !out || token_id < 0 || token_id >= v->vocab_size) return false;
    out->len        = v->tok_len[token_id];
    out->bytes      = (out->len > 0u) ? (const char *)(v->pool + v->tok_off[token_id]) : "";
    out->is_eos     = (v->tok_flags[token_id] & GVOCAB_FLAG_EOS) != 0u;
    out->is_special = (v->tok_flags[token_id] & GVOCAB_FLAG_SPECIAL) != 0u;
    return true;
}

/* ============================================================================
 * 14. Runtime Bounded Pushdown StackSet, Mask Cache & TriPiGrammarState
 * ============================================================================ */

static inline uint64_t siphash_u32_slice(const uint32_t *a, uint32_t n, uint64_t k0, uint64_t k1) {
    return tripi_siphash24(a, (size_t)n * sizeof(uint32_t), k0, k1);
}

typedef struct {
    uint32_t *frames;
    uint32_t  frames_len;
    uint32_t  frames_cap;
    uint32_t *stack_off;
    uint16_t *stack_len;
    uint32_t  n_stacks;
    uint32_t  stacks_cap;
    bool      can_accept;
    ByteSet   first_bytes;
    uint64_t  hash;
    uint32_t  max_depth_seen;
} StackSet;

static void ss_free(StackSet *ss) {
    free(ss->frames);
    free(ss->stack_off);
    free(ss->stack_len);
    memset(ss, 0, sizeof(*ss));
}

static void ss_clear(StackSet *ss) {
    ss->frames_len     = 0u;
    ss->n_stacks       = 0u;
    ss->can_accept     = false;
    ss->hash           = 0ULL;
    ss->max_depth_seen = 0u;
    bs_zero(&ss->first_bytes);
}

static bool ss_copy(StackSet *dst, const StackSet *src) {
    if (src->frames_len > dst->frames_cap) {
        uint32_t ncap = src->frames_len;
        uint32_t *nf = (uint32_t *)realloc(dst->frames, (size_t)ncap * sizeof(uint32_t));
        if (!nf) return false;
        dst->frames     = nf;
        dst->frames_cap = ncap;
    }
    if (src->n_stacks > dst->stacks_cap) {
        uint32_t ncap = src->n_stacks;
        uint32_t *no = (uint32_t *)realloc(dst->stack_off, (size_t)ncap * sizeof(uint32_t));
        uint16_t *nl = (uint16_t *)realloc(dst->stack_len, (size_t)ncap * sizeof(uint16_t));
        if (!no || !nl) {
            if (no) dst->stack_off = no;
            if (nl) dst->stack_len = nl;
            return false;
        }
        dst->stack_off  = no;
        dst->stack_len  = nl;
        dst->stacks_cap = ncap;
    }
    if (src->frames_len > 0u) {
        memcpy(dst->frames, src->frames, (size_t)src->frames_len * sizeof(uint32_t));
    }
    if (src->n_stacks > 0u) {
        memcpy(dst->stack_off, src->stack_off, (size_t)src->n_stacks * sizeof(uint32_t));
        memcpy(dst->stack_len, src->stack_len, (size_t)src->n_stacks * sizeof(uint16_t));
    }
    dst->frames_len     = src->frames_len;
    dst->n_stacks       = src->n_stacks;
    dst->can_accept     = src->can_accept;
    dst->first_bytes    = src->first_bytes;
    dst->hash           = src->hash;
    dst->max_depth_seen = src->max_depth_seen;
    return true;
}

static bool ss_push_raw(StackSet *ss, const uint32_t *frames, uint16_t len) {
    if (ss->n_stacks == ss->stacks_cap) {
        uint32_t ncap = ss->stacks_cap ? ss->stacks_cap * 2u : 16u;
        uint32_t *no = (uint32_t *)realloc(ss->stack_off, (size_t)ncap * sizeof(uint32_t));
        uint16_t *nl = (uint16_t *)realloc(ss->stack_len, (size_t)ncap * sizeof(uint16_t));
        if (!no || !nl) {
            if (no) ss->stack_off = no;
            if (nl) ss->stack_len = nl;
            return false;
        }
        ss->stack_off  = no;
        ss->stack_len  = nl;
        ss->stacks_cap = ncap;
    }
    if (ss->frames_len + (uint32_t)len > ss->frames_cap) {
        uint32_t ncap = ss->frames_cap ? ss->frames_cap * 2u : 64u;
        while (ncap < ss->frames_len + (uint32_t)len) ncap *= 2u;
        uint32_t *nf = (uint32_t *)realloc(ss->frames, (size_t)ncap * sizeof(uint32_t));
        if (!nf) return false;
        ss->frames     = nf;
        ss->frames_cap = ncap;
    }
    ss->stack_off[ss->n_stacks] = ss->frames_len;
    ss->stack_len[ss->n_stacks] = len;
    if (len > 0u) {
        memcpy(ss->frames + ss->frames_len, frames, (size_t)len * sizeof(uint32_t));
        ss->frames_len += len;
    }
    ss->n_stacks++;
    if (len > ss->max_depth_seen) ss->max_depth_seen = len;
    return true;
}

static int ss_cmp_stack_idx(const StackSet *ss, uint32_t a, uint32_t b) {
    uint16_t la = ss->stack_len[a];
    uint16_t lb = ss->stack_len[b];
    if (la < lb) return -1;
    if (la > lb) return 1;
    const uint32_t *fa = ss->frames + ss->stack_off[a];
    const uint32_t *fb = ss->frames + ss->stack_off[b];
    for (uint16_t i = 0u; i < la; i++) {
        if (fa[i] < fb[i]) return -1;
        if (fa[i] > fb[i]) return 1;
    }
    return 0;
}

/* Canonicalize stacks in lexicographical order & compute exact structural hash */
static bool ss_canonicalize(StackSet *ss, StackSet *tmp) {
    if (ss->n_stacks > 1u) {
        /* Insertion sort on order array for small n_stacks (typical 1..32), heapsort for larger */
        uint32_t order_stack[256];
        uint32_t *order_heap = NULL;
        uint32_t *order = order_stack;
        if (ss->n_stacks > 256u) {
            order_heap = (uint32_t *)malloc((size_t)ss->n_stacks * sizeof(uint32_t));
            if (!order_heap) return false;
            order = order_heap;
        }
        for (uint32_t i = 0u; i < ss->n_stacks; i++) order[i] = i;

        if (ss->n_stacks <= 32u) {
            for (uint32_t i = 1u; i < ss->n_stacks; i++) {
                uint32_t key = order[i];
                uint32_t j = i;
                while (j > 0u && ss_cmp_stack_idx(ss, key, order[j - 1u]) < 0) {
                    order[j] = order[j - 1u];
                    j--;
                }
                order[j] = key;
            }
        } else {
            uint32_t n = ss->n_stacks;
            for (uint32_t start = n / 2u; start > 0u; start--) {
                uint32_t root = start - 1u;
                for (;;) {
                    uint32_t ch = root * 2u + 1u;
                    if (ch >= n) break;
                    if (ch + 1u < n && ss_cmp_stack_idx(ss, order[ch], order[ch + 1u]) < 0) ch++;
                    if (ss_cmp_stack_idx(ss, order[root], order[ch]) < 0) {
                        uint32_t t = order[root]; order[root] = order[ch]; order[ch] = t;
                        root = ch;
                    } else break;
                }
            }
            for (uint32_t end = n - 1u; end > 0u; end--) {
                uint32_t t = order[0]; order[0] = order[end]; order[end] = t;
                uint32_t root = 0u;
                for (;;) {
                    uint32_t ch = root * 2u + 1u;
                    if (ch >= end) break;
                    if (ch + 1u < end && ss_cmp_stack_idx(ss, order[ch], order[ch + 1u]) < 0) ch++;
                    if (ss_cmp_stack_idx(ss, order[root], order[ch]) < 0) {
                        uint32_t t2 = order[root]; order[root] = order[ch]; order[ch] = t2;
                        root = ch;
                    } else break;
                }
            }
        }

        ss_clear(tmp);
        tmp->can_accept     = ss->can_accept;
        tmp->first_bytes    = ss->first_bytes;
        tmp->max_depth_seen = ss->max_depth_seen;
        for (uint32_t i = 0u; i < ss->n_stacks; i++) {
            uint32_t idx = order[i];
            if (i > 0u && ss_cmp_stack_idx(ss, idx, order[i - 1u]) == 0) continue;
            if (!ss_push_raw(tmp, ss->frames + ss->stack_off[idx], ss->stack_len[idx])) {
                free(order_heap);
                return false;
            }
        }
        free(order_heap);

        /* Swap buffers between ss and tmp */
        StackSet sw = *ss;
        *ss  = *tmp;
        *tmp = sw;
    }

    uint64_t hdr_words[4];
    hdr_words[0] = (uint64_t)(ss->can_accept ? 1u : 0u);
    hdr_words[1] = (uint64_t)ss->n_stacks;
    hdr_words[2] = tripi_siphash24_proc(ss->stack_len, (size_t)ss->n_stacks * sizeof(uint16_t));
    hdr_words[3] = tripi_siphash24_proc(ss->frames, (size_t)ss->frames_len * sizeof(uint32_t));
    ss->hash = tripi_siphash24_proc(hdr_words, sizeof(hdr_words));
    return true;
}

/* Open-addressed deduplication hash table for StackSet worklist & output */
typedef struct {
    uint32_t *slots; /* 1-based stack index in backing StackSet, 0 = empty */
    uint32_t  cap;   /* power of 2 */
    uint64_t  k0;    /* per-table CSPRNG SipHash-2-4 key */
    uint64_t  k1;
    bool      keyed;
} StackHashSet;

static void shs_free(StackHashSet *hs) {
    free(hs->slots);
    hs->slots = NULL;
    hs->cap   = 0u;
    hs->k0    = 0ULL;
    hs->k1    = 0ULL;
    hs->keyed = false;
}

static bool shs_reset(StackHashSet *hs, uint32_t min_cap) {
    if (!hs->keyed) {
        tripi_siphash24_random_key(&hs->k0, &hs->k1);
        hs->keyed = true;
    }
    uint32_t cap = 64u;
    while (cap < min_cap) cap <<= 1;
    if (cap > hs->cap) {
        uint32_t *ns = (uint32_t *)calloc(cap, sizeof(uint32_t));
        if (!ns) return false;
        free(hs->slots);
        hs->slots = ns;
        hs->cap   = cap;
    } else {
        memset(hs->slots, 0, (size_t)hs->cap * sizeof(uint32_t));
    }
    return true;
}

/* Returns 1 if inserted (new), 0 if duplicate, -1 on OOM. */
static int shs_insert(StackHashSet *hs, StackSet *ss, const uint32_t *frames, uint16_t len) {
    if (!hs->keyed) {
        tripi_siphash24_random_key(&hs->k0, &hs->k1);
        hs->keyed = true;
    }
    if ((ss->n_stacks + 1u) * 2u >= hs->cap) {
        uint32_t ncap = hs->cap ? hs->cap * 2u : 64u;
        uint32_t *ns = (uint32_t *)calloc(ncap, sizeof(uint32_t));
        if (!ns) return -1;
        uint32_t mask = ncap - 1u;
        for (uint32_t i = 0u; i < ss->n_stacks; i++) {
            uint64_t h = siphash_u32_slice(ss->frames + ss->stack_off[i], ss->stack_len[i],
                                           hs->k0, hs->k1);
            uint32_t sl = (uint32_t)h & mask;
            while (ns[sl] != 0u) sl = (sl + 1u) & mask;
            ns[sl] = i + 1u;
        }
        free(hs->slots);
        hs->slots = ns;
        hs->cap   = ncap;
    }
    uint32_t mask = hs->cap - 1u;
    uint32_t sl = (uint32_t)siphash_u32_slice(frames, len, hs->k0, hs->k1) & mask;
    while (hs->slots[sl] != 0u) {
        uint32_t idx = hs->slots[sl] - 1u;
        if (ss->stack_len[idx] == len &&
            (len == 0u || memcmp(ss->frames + ss->stack_off[idx],
                                 frames, (size_t)len * sizeof(uint32_t)) == 0)) {
            return 0; /* duplicate */
        }
        sl = (sl + 1u) & mask;
    }
    if (!ss_push_raw(ss, frames, len)) return -1;
    hs->slots[sl] = ss->n_stacks; /* 1-based index of newly pushed stack */
    return 1;
}

/* Reusable scratch buffers for zero-steady-state-alloc stepping & prefix-trie masking */
#define GRAMMAR_PREFIX_CACHE_DEPTH 24

typedef struct {
    StackSet     work;
    StackSet     canon_tmp;
    StackHashSet work_hs;
    StackHashSet out_hs;
    StackSet     prefix_st[GRAMMAR_PREFIX_CACHE_DEPTH + 1];
    StackSet     roll_a;
    StackSet     roll_b;
    uint64_t    *mask_tmp;
    size_t       mask_tmp_words;
} GramScratch;

static void scratch_free(GramScratch *sc) {
    ss_free(&sc->work);
    ss_free(&sc->canon_tmp);
    shs_free(&sc->work_hs);
    shs_free(&sc->out_hs);
    for (int i = 0; i <= GRAMMAR_PREFIX_CACHE_DEPTH; i++) ss_free(&sc->prefix_st[i]);
    ss_free(&sc->roll_a);
    ss_free(&sc->roll_b);
    free(sc->mask_tmp);
    sc->mask_tmp = NULL;
    sc->mask_tmp_words = 0u;
}

/* Expand all stacks currently in `sc->work` (seeded by caller) into canonical `out`.
 * Applies tail-call optimization (TCO) so right-recursive loops stay O(1) stack depth. */
static TriPiGrammarStatus expand_worklist(const TriPiGrammar *g,
                                          GramScratch *sc,
                                          StackSet *out) {
    const uint32_t max_depth  = g->limits.max_stack_depth;
    const uint32_t max_states = g->limits.max_active_states;
    const uint32_t max_work   = max_states * 8u + 64u;

    ss_clear(out);
    if (!shs_reset(&sc->out_hs, max_states * 2u)) return TRIPI_GRAMMAR_ERR_OOM;

    uint32_t tmp_buf[TRIPI_GRAMMAR_HARD_MAX_STACK_DEPTH + 2u];
    uint32_t cursor = 0u;

    while (cursor < sc->work.n_stacks) {
        uint16_t d = sc->work.stack_len[cursor];
        if (d > 0u) {
            memcpy(tmp_buf, sc->work.frames + sc->work.stack_off[cursor],
                   (size_t)d * sizeof(uint32_t));
        }
        cursor++;

        /* Pop trailing END frames immediately */
        while (d > 0u && g->elems[tmp_buf[d - 1u]].kind == GRAM_ELEM_END) {
            d--;
        }
        if (d == 0u) {
            out->can_accept = true;
            continue;
        }

        uint32_t pos = tmp_buf[d - 1u];
        GramElem e   = g->elems[pos];

        if (e.kind == GRAM_ELEM_RULE) {
            uint32_t rid   = e.idx;
            bool is_tail   = (g->elems[pos + 1u].kind == GRAM_ELEM_END);
            if (!is_tail && (uint32_t)d >= max_depth) {
                return TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED;
            }
            GramRule gr = g->rules[rid];
            for (uint32_t pi = 0u; pi < gr.n_prods; pi++) {
                uint32_t child_pos = g->prods[gr.prod_off + pi].elem_off;
                uint16_t child_d;
                if (is_tail) {
                    tmp_buf[d - 1u] = child_pos;
                    child_d = d;
                } else {
                    tmp_buf[d - 1u] = pos + 1u;
                    tmp_buf[d]      = child_pos;
                    child_d = (uint16_t)(d + 1u);
                }
                int ins = shs_insert(&sc->work_hs, &sc->work, tmp_buf, child_d);
                if (ins < 0) return TRIPI_GRAMMAR_ERR_OOM;
                if (sc->work.n_stacks > max_work) {
                    return TRIPI_GRAMMAR_ERR_STATE_LIMIT;
                }
                /* Restore tmp_buf[d-1] for next alternative */
                tmp_buf[d - 1u] = pos;
            }
        } else {
            /* Terminal byte/range/set on top of stack -> settle into `out` */
            int ins = shs_insert(&sc->out_hs, out, tmp_buf, d);
            if (ins < 0) return TRIPI_GRAMMAR_ERR_OOM;
            if (ins > 0) {
                if (out->n_stacks > max_states) {
                    return TRIPI_GRAMMAR_ERR_STATE_LIMIT;
                }
                gram_elem_add_first_bytes(g, e, &out->first_bytes);
            }
        }
    }

    if (!ss_canonicalize(out, &sc->canon_tmp)) return TRIPI_GRAMMAR_ERR_OOM;
    return TRIPI_GRAMMAR_OK;
}

static TriPiGrammarStatus init_stack_set(const TriPiGrammar *g,
                                         GramScratch *sc,
                                         StackSet *out) {
    ss_clear(&sc->work);
    if (!shs_reset(&sc->work_hs, 64u)) return TRIPI_GRAMMAR_ERR_OOM;

    GramRule root = g->rules[g->root_rule];
    for (uint32_t pi = 0u; pi < root.n_prods; pi++) {
        uint32_t f = g->prods[root.prod_off + pi].elem_off;
        if (shs_insert(&sc->work_hs, &sc->work, &f, 1u) < 0) {
            return TRIPI_GRAMMAR_ERR_OOM;
        }
    }
    return expand_worklist(g, sc, out);
}

static TriPiGrammarStatus step_stack_set_byte(const TriPiGrammar *g,
                                              GramScratch *sc,
                                              const StackSet *in,
                                              uint8_t byte_val,
                                              StackSet *out) {
    if (!bs_test(&in->first_bytes, byte_val)) {
        ss_clear(out);
        return TRIPI_GRAMMAR_OK;
    }

    ss_clear(&sc->work);
    if (!shs_reset(&sc->work_hs, in->n_stacks * 2u + 32u)) return TRIPI_GRAMMAR_ERR_OOM;

    uint32_t tmp_buf[TRIPI_GRAMMAR_HARD_MAX_STACK_DEPTH + 2u];
    for (uint32_t i = 0u; i < in->n_stacks; i++) {
        uint16_t d = in->stack_len[i];
        const uint32_t *sf = in->frames + in->stack_off[i];
        GramElem top_e = g->elems[sf[d - 1u]];
        if (!gram_elem_matches_byte(g, top_e, byte_val)) continue;
        memcpy(tmp_buf, sf, (size_t)d * sizeof(uint32_t));
        tmp_buf[d - 1u] = sf[d - 1u] + 1u;
        if (shs_insert(&sc->work_hs, &sc->work, tmp_buf, d) < 0) {
            return TRIPI_GRAMMAR_ERR_OOM;
        }
    }

    if (sc->work.n_stacks == 0u) {
        ss_clear(out);
        return TRIPI_GRAMMAR_OK;
    }
    return expand_worklist(g, sc, out);
}

/* Bounded exact-key LRU mask cache entry */
typedef struct {
    bool      valid;
    uint64_t  vocab_id;
    int32_t   vocab_size;
    uint64_t  state_hash;
    bool      can_accept;
    uint32_t  n_stacks;
    uint32_t  frames_len;
    uint16_t *stack_len;
    uint32_t *frames;
    uint64_t *mask_bits;
    size_t    mask_words;
    int32_t   n_allowed;
    uint64_t  last_used;
} MaskCacheEntry;

static void mce_free(MaskCacheEntry *e) {
    free(e->stack_len);
    free(e->frames);
    free(e->mask_bits);
    memset(e, 0, sizeof(*e));
}

static bool mce_matches(const MaskCacheEntry *e, const StackSet *st, const TriPiGrammarVocab *v) {
    if (!e->valid) return false;
    if (e->state_hash != st->hash ||
        e->vocab_id != v->vocab_id ||
        e->vocab_size != v->vocab_size ||
        e->can_accept != st->can_accept ||
        e->n_stacks != st->n_stacks ||
        e->frames_len != st->frames_len) {
        return false;
    }
    if (st->n_stacks > 0u &&
        memcmp(e->stack_len, st->stack_len, (size_t)st->n_stacks * sizeof(uint16_t)) != 0) {
        return false;
    }
    if (st->frames_len > 0u &&
        memcmp(e->frames, st->frames, (size_t)st->frames_len * sizeof(uint32_t)) != 0) {
        return false;
    }
    return true;
}

struct TriPiGrammarState {
    const TriPiGrammar  *g;
    StackSet             cur;
    StackSet             next;
    GramScratch          scratch;
    TriPiGrammarStatus   last_error;
    bool                 eos_committed;

    /* Bounded exact-key per-state mask cache */
    MaskCacheEntry      *cache;
    uint32_t             cache_cap;
    uint32_t             cache_used;
    uint64_t             lru_clock;

    TriPiGrammarStateStats stats;
};

TriPiGrammarState *tripi_grammar_state_create(const TriPiGrammar *g) {
    if (!g) return NULL;
    TriPiGrammarState *st = (TriPiGrammarState *)calloc(1u, sizeof(TriPiGrammarState));
    if (!st) return NULL;
    st->g          = g;
    st->last_error = TRIPI_GRAMMAR_OK;
    st->cache_cap  = g->limits.max_mask_cache;
    if (st->cache_cap > 0u) {
        st->cache = (MaskCacheEntry *)calloc(st->cache_cap, sizeof(MaskCacheEntry));
        if (!st->cache) {
            free(st);
            return NULL;
        }
    }

    TriPiGrammarStatus rc = init_stack_set(g, &st->scratch, &st->cur);
    if (rc != TRIPI_GRAMMAR_OK) {
        tripi_grammar_state_destroy(st);
        return NULL;
    }
    st->stats.active_states          = st->cur.n_stacks;
    st->stats.max_active_states_seen = st->cur.n_stacks;
    st->stats.max_stack_depth_seen   = st->cur.max_depth_seen;
    return st;
}

TriPiGrammarState *tripi_grammar_state_clone(const TriPiGrammarState *src) {
    if (!src || !src->g) return NULL;
    TriPiGrammarState *dst = (TriPiGrammarState *)calloc(1u, sizeof(TriPiGrammarState));
    if (!dst) return NULL;
    dst->g             = src->g;
    dst->last_error    = src->last_error;
    dst->eos_committed = src->eos_committed;
    dst->cache_cap     = src->cache_cap;
    dst->stats         = src->stats;
    dst->stats.mask_cache_entries   = 0u;
    dst->stats.mask_cache_hits      = 0u;
    dst->stats.mask_cache_misses    = 0u;
    dst->stats.mask_cache_evictions = 0u;

    if (dst->cache_cap > 0u) {
        dst->cache = (MaskCacheEntry *)calloc(dst->cache_cap, sizeof(MaskCacheEntry));
        if (!dst->cache) {
            free(dst);
            return NULL;
        }
    }
    if (!ss_copy(&dst->cur, &src->cur)) {
        tripi_grammar_state_destroy(dst);
        return NULL;
    }
    return dst;
}

TriPiGrammarStatus tripi_grammar_state_restore(TriPiGrammarState *dst,
                                               const TriPiGrammarState *snapshot) {
    if (!dst || !snapshot || dst->g != snapshot->g) {
        return TRIPI_GRAMMAR_ERR_INVALID_ARG;
    }
    if (!ss_copy(&dst->cur, &snapshot->cur)) {
        return TRIPI_GRAMMAR_ERR_OOM;
    }
    dst->last_error            = snapshot->last_error;
    dst->eos_committed         = snapshot->eos_committed;
    dst->stats.bytes_committed = snapshot->stats.bytes_committed;
    dst->stats.tokens_committed= snapshot->stats.tokens_committed;
    dst->stats.active_states   = dst->cur.n_stacks;
    /* Retain dst's existing warm mask cache across speculative rollback! */
    return TRIPI_GRAMMAR_OK;
}

void tripi_grammar_state_destroy(TriPiGrammarState *st) {
    if (!st) return;
    ss_free(&st->cur);
    ss_free(&st->next);
    scratch_free(&st->scratch);
    if (st->cache) {
        for (uint32_t i = 0u; i < st->cache_cap; i++) mce_free(&st->cache[i]);
        free(st->cache);
    }
    free(st);
}

bool tripi_grammar_can_accept_eos(const TriPiGrammarState *st) {
    if (!st || st->last_error != TRIPI_GRAMMAR_OK || st->eos_committed) return false;
    return st->cur.can_accept;
}

bool tripi_grammar_state_is_complete(const TriPiGrammarState *st) {
    if (!st || st->last_error != TRIPI_GRAMMAR_OK) return false;
    return st->cur.can_accept;
}

bool tripi_grammar_state_is_finished(const TriPiGrammarState *st) {
    if (!st || st->last_error != TRIPI_GRAMMAR_OK) return false;
    return st->cur.can_accept && (st->eos_committed || st->cur.n_stacks == 0u);
}

bool tripi_grammar_state_is_dead(const TriPiGrammarState *st) {
    if (!st) return true;
    if (st->last_error != TRIPI_GRAMMAR_OK) return true;
    return st->cur.n_stacks == 0u && !st->cur.can_accept;
}

TriPiGrammarStatus tripi_grammar_state_last_error(const TriPiGrammarState *st) {
    return st ? st->last_error : TRIPI_GRAMMAR_ERR_INVALID_ARG;
}

void tripi_grammar_state_stats(const TriPiGrammarState *st, TriPiGrammarStateStats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!st) return;
    *out = st->stats;
    out->active_states      = st->cur.n_stacks;
    out->mask_cache_entries = st->cache_used;
}

TriPiGrammarStatus tripi_grammar_state_advance_bytes(TriPiGrammarState *st,
                                                     const char *bytes,
                                                     size_t len) {
    if (!st || (len > 0u && !bytes)) return TRIPI_GRAMMAR_ERR_INVALID_ARG;
    if (tripi_grammar_state_is_dead(st)) {
        return (st->last_error != TRIPI_GRAMMAR_OK) ? st->last_error : TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    }
    if (st->eos_committed) {
        return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    }
    if (len == 0u) return TRIPI_GRAMMAR_OK;

    for (size_t i = 0u; i < len; i++) {
        uint8_t b = (uint8_t)bytes[i];
        TriPiGrammarStatus rc = step_stack_set_byte(st->g, &st->scratch, &st->cur, b, &st->next);
        if (rc != TRIPI_GRAMMAR_OK) {
            st->last_error = rc;
            ss_clear(&st->cur);
            st->stats.active_states = 0u;
            return rc;
        }
        /* Swap cur and next */
        StackSet sw = st->cur;
        st->cur  = st->next;
        st->next = sw;

        if (st->cur.n_stacks == 0u && !st->cur.can_accept) {
            st->last_error = TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
            st->stats.active_states = 0u;
            return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
        }
        st->stats.bytes_committed++;
        st->stats.active_states = st->cur.n_stacks;
        if (st->cur.n_stacks > st->stats.max_active_states_seen) {
            st->stats.max_active_states_seen = st->cur.n_stacks;
        }
        if (st->cur.max_depth_seen > st->stats.max_stack_depth_seen) {
            st->stats.max_stack_depth_seen = st->cur.max_depth_seen;
        }
    }
    return TRIPI_GRAMMAR_OK;
}

TriPiGrammarStatus tripi_grammar_state_advance_token(TriPiGrammarState *st,
                                                     const TriPiGrammarVocab *vocab,
                                                     int32_t token_id) {
    if (!st || !vocab || token_id < 0 || token_id >= vocab->vocab_size) {
        return TRIPI_GRAMMAR_ERR_INVALID_ARG;
    }
    if (st->eos_committed) {
        return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    }
    uint8_t fl = vocab->tok_flags[token_id];
    if (fl & GVOCAB_FLAG_EOS) {
        if (!tripi_grammar_can_accept_eos(st)) {
            st->last_error = TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
            ss_clear(&st->cur);
            return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
        }
        st->eos_committed = true;
        st->stats.tokens_committed++;
        return TRIPI_GRAMMAR_OK;
    }
    if ((fl & GVOCAB_FLAG_SPECIAL) || vocab->tok_len[token_id] == 0u) {
        st->last_error = TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
        ss_clear(&st->cur);
        return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    }
    const char *bytes = (const char *)(vocab->pool + vocab->tok_off[token_id]);
    TriPiGrammarStatus rc = tripi_grammar_state_advance_bytes(st, bytes, vocab->tok_len[token_id]);
    if (rc == TRIPI_GRAMMAR_OK) {
        st->stats.tokens_committed++;
    }
    return rc;
}

TriPiGrammarStatus tripi_grammar_state_finish(const TriPiGrammarState *st, bool hit_eos) {
    if (!st) return TRIPI_GRAMMAR_ERR_INVALID_ARG;
    if (st->last_error != TRIPI_GRAMMAR_OK) return st->last_error;
    if (tripi_grammar_state_is_dead(st)) return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    if (hit_eos) {
        return st->cur.can_accept ? TRIPI_GRAMMAR_OK : TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    }
    /* Budget/max_tokens exhaustion without committed accepting EOS -> distinct INCOMPLETE */
    return TRIPI_GRAMMAR_INCOMPLETE;
}

/* ============================================================================
 * 15. Fast Sorted-Bucket Implicit Prefix-Trie Masking & Bounded Mask Cache
 * ============================================================================ */

static inline bool ss_is_alive(const StackSet *ss) {
    return ss->n_stacks > 0u || ss->can_accept;
}

/* Compute exact mask bitset into `out_bits[0..n_words-1]` using sorted-bucket LCP traversal. */
static TriPiGrammarStatus compute_mask_uncached(TriPiGrammarState *st,
                                                const TriPiGrammarVocab *vocab,
                                                uint64_t *out_bits,
                                                size_t n_words,
                                                int32_t *out_n_allowed) {
    memset(out_bits, 0, n_words * sizeof(uint64_t));
    int32_t n_allowed = 0;

    if (tripi_grammar_state_is_dead(st) || st->eos_committed) {
        *out_n_allowed = 0;
        return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    }

    /* 1. EOS tokens permitted iff can_accept_eos */
    if (st->cur.can_accept) {
        for (uint32_t i = 0u; i < vocab->n_eos; i++) {
            int32_t eid = vocab->eos_ids[i];
            out_bits[(size_t)eid >> 6] |= (1ULL << ((unsigned)eid & 63u));
            n_allowed++;
        }
    }

    /* 2. Iterate ONLY over active first-byte buckets via bitscan on st->cur.first_bytes */
    GramScratch *sc = &st->scratch;
    const TriPiGrammar *g = st->g;

    for (int w = 0; w < 4; w++) {
        uint64_t bits = st->cur.first_bytes.w[w];
        while (bits != 0ULL) {
            unsigned bit = (unsigned)__builtin_ctzll(bits);
            bits &= (bits - 1ULL);
            uint8_t b0 = (uint8_t)((w << 6) | (int)bit);
            uint32_t bcnt = vocab->bucket_cnt[b0];
            if (bcnt == 0u) continue;

            /* Advance b0 ONCE for the entire bucket */
            TriPiGrammarStatus rc = step_stack_set_byte(g, sc, &st->cur, b0, &sc->prefix_st[1]);
            if (rc != TRIPI_GRAMMAR_OK) {
                memset(out_bits, 0, n_words * sizeof(uint64_t));
                *out_n_allowed = 0;
                return rc;
            }
            if (!ss_is_alive(&sc->prefix_st[1])) {
                continue;
            }

            uint8_t  prefix_bytes[GRAMMAR_PREFIX_CACHE_DEPTH + 1];
            uint8_t  dead_bytes[GRAMMAR_PREFIX_CACHE_DEPTH + 1];
            uint32_t valid_depth = 1u;
            uint32_t dead_len    = 0u;
            prefix_bytes[0]      = b0;

            const int32_t *bids = vocab->bucket_ids + vocab->bucket_off[b0];
            for (uint32_t i = 0u; i < bcnt; i++) {
                int32_t tid   = bids[i];
                uint32_t tlen = vocab->tok_len[tid];
                const uint8_t *tbytes = vocab->pool + vocab->tok_off[tid];

                if (tlen == 1u) {
                    out_bits[(size_t)tid >> 6] |= (1ULL << ((unsigned)tid & 63u));
                    n_allowed++;
                    continue;
                }

                /* O(1) dead subtree skip in lexicographically sorted bucket */
                if (dead_len > 0u && tlen >= dead_len &&
                    memcmp(tbytes, dead_bytes, dead_len) == 0) {
                    continue;
                }
                dead_len = 0u;

                /* Compute LCP with cached alive prefix_bytes[0..valid_depth-1] */
                uint32_t max_lcp = (tlen < valid_depth) ? tlen : valid_depth;
                uint32_t lcp = 1u;
                while (lcp < max_lcp && tbytes[lcp] == prefix_bytes[lcp]) lcp++;
                valid_depth = lcp;

                bool alive = true;
                if (lcp < tlen) {
                    uint32_t d = lcp;
                    /* Step within prefix cache slots [1..GRAMMAR_PREFIX_CACHE_DEPTH] */
                    while (d < tlen && d < (uint32_t)GRAMMAR_PREFIX_CACHE_DEPTH) {
                        rc = step_stack_set_byte(g, sc, &sc->prefix_st[d],
                                                 tbytes[d], &sc->prefix_st[d + 1u]);
                        if (rc != TRIPI_GRAMMAR_OK) {
                            memset(out_bits, 0, n_words * sizeof(uint64_t));
                            *out_n_allowed = 0;
                            return rc;
                        }
                        if (!ss_is_alive(&sc->prefix_st[d + 1u])) {
                            alive = false;
                            memcpy(dead_bytes, tbytes, d + 1u);
                            dead_len = d + 1u;
                            break;
                        }
                        prefix_bytes[d] = tbytes[d];
                        valid_depth = d + 1u;
                        d++;
                    }
                    /* Step any tail bytes beyond GRAMMAR_PREFIX_CACHE_DEPTH using rolling scratch */
                    if (alive && d < tlen) {
                        const StackSet *src_ss = &sc->prefix_st[d];
                        StackSet *dst_ss = &sc->roll_a;
                        StackSet *alt_ss = &sc->roll_b;
                        while (d < tlen) {
                            rc = step_stack_set_byte(g, sc, src_ss, tbytes[d], dst_ss);
                            if (rc != TRIPI_GRAMMAR_OK) {
                                memset(out_bits, 0, n_words * sizeof(uint64_t));
                                *out_n_allowed = 0;
                                return rc;
                            }
                            if (!ss_is_alive(dst_ss)) {
                                alive = false;
                                break;
                            }
                            src_ss = dst_ss;
                            StackSet *sw = dst_ss;
                            dst_ss = alt_ss;
                            alt_ss = sw;
                            d++;
                        }
                    }
                }

                if (alive) {
                    out_bits[(size_t)tid >> 6] |= (1ULL << ((unsigned)tid & 63u));
                    n_allowed++;
                }
            }
        }
    }

    *out_n_allowed = n_allowed;
    return (n_allowed > 0) ? TRIPI_GRAMMAR_OK : TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
}

/* Lookup or populate mask cache inside `st`; returns pointer to cached bitset (or NULL on error). */
static const uint64_t *state_get_or_cache_mask(TriPiGrammarState *st,
                                               const TriPiGrammarVocab *vocab,
                                               int32_t *out_n_allowed,
                                               TriPiGrammarStatus *out_rc) {
    if (tripi_grammar_state_is_dead(st) || st->eos_committed) {
        *out_n_allowed = 0;
        *out_rc        = TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
        return NULL;
    }
    size_t n_words = tripi_grammar_mask_words(vocab->vocab_size);
    if (st->cache_cap == 0u || !st->cache) {
        *out_rc = TRIPI_GRAMMAR_ERR_INVALID_ARG;
        return NULL;
    }

    st->lru_clock++;
    /* 1. Exact-key cache lookup */
    for (uint32_t i = 0u; i < st->cache_cap; i++) {
        if (mce_matches(&st->cache[i], &st->cur, vocab)) {
            st->cache[i].last_used = st->lru_clock;
            st->stats.mask_cache_hits++;
            *out_n_allowed = st->cache[i].n_allowed;
            *out_rc = (st->cache[i].n_allowed > 0) ? TRIPI_GRAMMAR_OK : TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
            return st->cache[i].mask_bits;
        }
    }

    /* 2. Miss: compute into scratch buffer FIRST so OOM/STATE_LIMIT/DEPTH_EXCEEDED
     *    errors NEVER evict valid entries or poison the mask cache! */
    st->stats.mask_cache_misses++;
    if (st->scratch.mask_tmp_words < n_words) {
        uint64_t *ntmp = (uint64_t *)realloc(st->scratch.mask_tmp, n_words * sizeof(uint64_t));
        if (!ntmp) {
            *out_n_allowed = 0;
            *out_rc = TRIPI_GRAMMAR_ERR_OOM;
            return NULL;
        }
        st->scratch.mask_tmp       = ntmp;
        st->scratch.mask_tmp_words = n_words;
    }

    int32_t n_allowed = 0;
    TriPiGrammarStatus rc = compute_mask_uncached(st, vocab, st->scratch.mask_tmp,
                                                  n_words, &n_allowed);
    if (rc != TRIPI_GRAMMAR_OK && rc != TRIPI_GRAMMAR_ERR_IMPOSSIBLE) {
        *out_n_allowed = 0;
        *out_rc        = rc;
        return NULL;
    }

    /* 3. Select free slot or LRU victim and commit clean result into cache */
    uint32_t victim = 0u;
    bool found_free = false;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0u; i < st->cache_cap; i++) {
        if (!st->cache[i].valid) {
            victim = i;
            found_free = true;
            break;
        }
        if (st->cache[i].last_used < oldest) {
            oldest = st->cache[i].last_used;
            victim = i;
        }
    }

    MaskCacheEntry *e = &st->cache[victim];
    /* Resize mask_bits if needed */
    if (e->mask_words < n_words) {
        uint64_t *nb = (uint64_t *)realloc(e->mask_bits, n_words * sizeof(uint64_t));
        if (!nb) {
            *out_n_allowed = 0;
            *out_rc = TRIPI_GRAMMAR_ERR_OOM;
            return NULL;
        }
        e->mask_bits  = nb;
        e->mask_words = n_words;
    }
    /* Copy exact state key */
    uint16_t *nsl = NULL;
    uint32_t *nfr = NULL;
    if (st->cur.n_stacks > 0u) {
        nsl = (uint16_t *)malloc((size_t)st->cur.n_stacks * sizeof(uint16_t));
        if (!nsl) {
            *out_n_allowed = 0;
            *out_rc = TRIPI_GRAMMAR_ERR_OOM;
            return NULL;
        }
        memcpy(nsl, st->cur.stack_len, (size_t)st->cur.n_stacks * sizeof(uint16_t));
    }
    if (st->cur.frames_len > 0u) {
        nfr = (uint32_t *)malloc((size_t)st->cur.frames_len * sizeof(uint32_t));
        if (!nfr) {
            free(nsl);
            *out_n_allowed = 0;
            *out_rc = TRIPI_GRAMMAR_ERR_OOM;
            return NULL;
        }
        memcpy(nfr, st->cur.frames, (size_t)st->cur.frames_len * sizeof(uint32_t));
    }

    if (!found_free) {
        st->stats.mask_cache_evictions++;
    } else {
        st->cache_used++;
    }

    memcpy(e->mask_bits, st->scratch.mask_tmp, n_words * sizeof(uint64_t));
    free(e->stack_len);
    free(e->frames);
    e->valid      = true;
    e->vocab_id   = vocab->vocab_id;
    e->vocab_size = vocab->vocab_size;
    e->state_hash = st->cur.hash;
    e->can_accept = st->cur.can_accept;
    e->n_stacks   = st->cur.n_stacks;
    e->frames_len = st->cur.frames_len;
    e->stack_len  = nsl;
    e->frames     = nfr;
    e->n_allowed  = n_allowed;
    e->last_used  = st->lru_clock;

    *out_n_allowed = n_allowed;
    *out_rc        = rc;
    return e->mask_bits;
}

TriPiGrammarStatus tripi_grammar_compute_vocab_mask(
    TriPiGrammarState *st,
    const TriPiGrammarVocab *vocab,
    uint64_t *out_bits,
    size_t out_words,
    int32_t *out_n_allowed
) {
    if (!st || !vocab || !out_bits) return TRIPI_GRAMMAR_ERR_INVALID_ARG;
    size_t need_words = tripi_grammar_mask_words(vocab->vocab_size);
    if (out_words < need_words) return TRIPI_GRAMMAR_ERR_INVALID_ARG;

    if (tripi_grammar_state_is_dead(st) || st->eos_committed) {
        memset(out_bits, 0, need_words * sizeof(uint64_t));
        if (out_n_allowed) *out_n_allowed = 0;
        return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    }

    int32_t n_allowed = 0;
    TriPiGrammarStatus rc = TRIPI_GRAMMAR_OK;
    if (st->cache_cap > 0u && st->cache) {
        const uint64_t *cached = state_get_or_cache_mask(st, vocab, &n_allowed, &rc);
        if (!cached) {
            memset(out_bits, 0, need_words * sizeof(uint64_t));
            if (out_n_allowed) *out_n_allowed = 0;
            return rc;
        }
        memcpy(out_bits, cached, need_words * sizeof(uint64_t));
    } else {
        rc = compute_mask_uncached(st, vocab, out_bits, need_words, &n_allowed);
    }
    if (out_n_allowed) *out_n_allowed = n_allowed;
    return rc;
}

bool tripi_grammar_state_allow_single_token(
    const TriPiGrammarState *st,
    const TriPiGrammarVocab *vocab,
    int32_t token_id
) {
    if (!st || !vocab || token_id < 0 || token_id >= vocab->vocab_size) return false;
    if (tripi_grammar_state_is_dead(st) || st->eos_committed) return false;

    uint8_t fl = vocab->tok_flags[token_id];
    if (fl & GVOCAB_FLAG_EOS) return st->cur.can_accept;
    if ((fl & GVOCAB_FLAG_SPECIAL) || vocab->tok_len[token_id] == 0u) return false;

    const uint8_t *bytes = vocab->pool + vocab->tok_off[token_id];
    uint32_t tlen = vocab->tok_len[token_id];
    if (!bs_test(&st->cur.first_bytes, bytes[0])) return false;

    GramScratch sc;
    memset(&sc, 0, sizeof(sc));
    const StackSet *src = &st->cur;
    StackSet *dst = &sc.roll_a;
    StackSet *alt = &sc.roll_b;
    bool ok = true;

    for (uint32_t i = 0u; i < tlen; i++) {
        TriPiGrammarStatus rc = step_stack_set_byte(st->g, &sc, src, bytes[i], dst);
        if (rc != TRIPI_GRAMMAR_OK || !ss_is_alive(dst)) {
            ok = false;
            break;
        }
        src = dst;
        StackSet *sw = dst;
        dst = alt;
        alt = sw;
    }
    scratch_free(&sc);
    return ok;
}

TriPiGrammarStatus tripi_grammar_allow_ctx_prepare(
    TriPiGrammarAllowCtx *ctx,
    TriPiGrammarState *st,
    const TriPiGrammarVocab *vocab
) {
    if (!ctx || !st || !vocab) return TRIPI_GRAMMAR_ERR_INVALID_ARG;
    memset(ctx, 0, sizeof(*ctx));
    ctx->state      = st;
    ctx->vocab      = vocab;
    ctx->vocab_size = vocab->vocab_size;

    if (tripi_grammar_state_is_dead(st) || st->eos_committed) {
        ctx->mask_bits   = NULL;
        ctx->n_allowed   = 0;
        ctx->last_status = TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
        return TRIPI_GRAMMAR_ERR_IMPOSSIBLE;
    }

    int32_t n_allowed = 0;
    TriPiGrammarStatus rc = TRIPI_GRAMMAR_OK;
    const uint64_t *bits = state_get_or_cache_mask(st, vocab, &n_allowed, &rc);
    ctx->mask_bits   = bits;
    ctx->n_allowed   = n_allowed;
    ctx->last_status = rc;
    return rc;
}

bool tripi_grammar_allow_token(int32_t token_id, void *user) {
    TriPiGrammarAllowCtx *ctx = (TriPiGrammarAllowCtx *)user;
    if (!ctx || token_id < 0) return false;
    if (!ctx->mask_bits) {
        if (ctx->last_status != TRIPI_GRAMMAR_OK || !ctx->state || !ctx->vocab) return false;
        if (tripi_grammar_allow_ctx_prepare(ctx, ctx->state, ctx->vocab) != TRIPI_GRAMMAR_OK) {
            return false;
        }
    }
    if (token_id >= ctx->vocab_size || !ctx->mask_bits) return false;
    return tripi_grammar_mask_test(ctx->mask_bits, token_id);
}
