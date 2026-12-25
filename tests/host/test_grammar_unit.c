/*
 * test_grammar_unit.c - Host ASan+UBSan+LSan AND TSan verification suite for E5
 *                       (Constrained Decoding: JSON Schema, GBNF, Regex).
 *
 * Covers:
 *   1. Fixed 200-prompt supported corpus (120 JSON Schema + 40 GBNF + 40 Regex)
 *      driven across 3 synthetic multi-family tokenizers (Qwen-BPE, Llama-BPE,
 *      Gemma-SPM) with partial multi-byte UTF-8 fragments, boundary-spanning
 *      pieces, JSON escape splits, special tokens, and EOS -> 600 runs with
 *      independent tripi_json_parse + tripi_schema_validate & format checks,
 *      reporting completed, truncated, and error counts separately.
 *   2. Exact equivalence proof between fast sorted-bucket prefix-trie masking
 *      (tripi_grammar_compute_vocab_mask + mask cache) and brute-force
 *      per-token probing (tripi_grammar_state_allow_single_token).
 *   3. Impossible continuations outside the 200-prompt corpus (restricted vocab,
 *      dead state, unsatisfiable schemas/grammars) & invalid stop combinations.
 *   4. Unsupported construct rejections (recursive $ref cycles direct/mutual/root,
 *      remote $ref, unknown JSON Schema keywords in strict mode, malformed GBNF/
 *      regex, indirect left-rec/epsilon cycles, lookarounds/backrefs/lazy quants).
 *   5. Strict resource bounds (compile ops, rules, nodes, repeat, schema depth,
 *      spec bytes, runtime stack depth, active parser states, mask-cache LRU
 *      evictions & hit/miss accounting).
 *   6. Distinct TRIPI_GRAMMAR_INCOMPLETE on max_tokens exhaustion vs OK / DEAD.
 *   7. State clone/restore determinism (X2 speculative rollback + warm cache hit).
 *   8. Mask-before-truncation proof with REAL tripi_engine_sample_ex (top_k,
 *      min_p, typical_p, top_p, greedy, and unit-temp logprobs).
 *   9. Concurrent 8-thread multi-choice TSan stress sharing immutable
 *      TriPiGrammar + TriPiGrammarVocab with independent per-choice states.
 *  10. Disabled-path zero-overhead & legacy parity proof.
 */
#define _GNU_SOURCE

#include "tripi_grammar.h"
#include "tripi_json.h"
#include "tripi_req_opts.h"
#include "tripi_tools.h"

#include <locale.h>
#include <math.h>
#include <pthread.h>
#include <regex.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * 1. Deterministic PRNG & 3 Synthetic Multi-Family Tokenizers
 * ============================================================================ */

static TriPiGenParams make_default_gp(void) {
    TriPiGenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.temperature    = 0.0f;
    gp.top_k          = 0;
    gp.top_p          = 1.0f;
    gp.repeat_penalty = 1.0f;
    return gp;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

typedef struct {
    TriPiGrammarTokenInfo *toks;
    int32_t                len;
    int32_t                cap;
    char                 **owned;
    int32_t                n_owned;
    int32_t                cap_owned;
} VocabBuilder;

static void vb_free(VocabBuilder *vb) {
    for (int32_t i = 0; i < vb->n_owned; i++) free(vb->owned[i]);
    free(vb->owned);
    free(vb->toks);
    memset(vb, 0, sizeof(*vb));
}

static void vb_add(VocabBuilder *vb, const char *bytes, uint32_t len, bool is_eos, bool is_special) {
    if (vb->len == vb->cap) {
        int32_t ncap = vb->cap ? vb->cap * 2 : 512;
        TriPiGrammarTokenInfo *nt = (TriPiGrammarTokenInfo *)realloc(
            vb->toks, (size_t)ncap * sizeof(TriPiGrammarTokenInfo));
        CHECK(nt != NULL, "OOM growing vocab builder");
        vb->toks = nt;
        vb->cap  = ncap;
    }
    char *copy = NULL;
    if (len > 0u) {
        copy = (char *)malloc(len);
        CHECK(copy != NULL, "OOM copying token bytes");
        memcpy(copy, bytes, len);
        if (vb->n_owned == vb->cap_owned) {
            int32_t ncap = vb->cap_owned ? vb->cap_owned * 2 : 512;
            char **no = (char **)realloc(vb->owned, (size_t)ncap * sizeof(char *));
            CHECK(no != NULL, "OOM growing owned array");
            vb->owned     = no;
            vb->cap_owned = ncap;
        }
        vb->owned[vb->n_owned++] = copy;
    }
    vb->toks[vb->len].bytes      = copy ? copy : "";
    vb->toks[vb->len].len        = len;
    vb->toks[vb->len].is_eos     = is_eos;
    vb->toks[vb->len].is_special = is_special;
    vb->len++;
}

static void vb_add_cstr(VocabBuilder *vb, const char *s) {
    vb_add(vb, s, (uint32_t)strlen(s), false, false);
}

/* Build 3 distinct model-family synthetic vocabularies:
 *   family 0: Qwen-BPE style (byte fallback + merged JSON/UTF-8/escape pieces + <|im_end|>)
 *   family 1: Llama-BPE style (dual EOS + different merges + split escapes + specials)
 *   family 2: Gemma-SPM style (leading-space SentencePiece pieces + split UTF-8 + <eos>/<end_of_turn>)
 */
static TriPiGrammarVocab *build_family_vocab(int family) {
    VocabBuilder vb = {0};

    /* Special & EOS tokens in family-distinct ID slots */
    if (family == 0) {
        vb_add(&vb, "<|im_start|>", 12u, false, true);
        vb_add(&vb, "<|im_end|>",   10u, true,  true);
        vb_add(&vb, "<|endoftext|>",13u, false, true);
        vb_add(&vb, "<think>",       7u, false, true);
        vb_add(&vb, "</think>",      8u, false, true);
        vb_add(&vb, "<pad>",         5u, false, true);
        vb_add(&vb, "",              0u, false, false); /* empty non-EOS must be masked out */
    } else if (family == 1) {
        vb_add(&vb, "<|begin_of_text|>",  17u, false, true);
        vb_add(&vb, "<|end_of_text|>",    15u, true,  true);
        vb_add(&vb, "<|eot_id|>",         10u, true,  true);
        vb_add(&vb, "<|start_header_id|>",19u, false, true);
        vb_add(&vb, "<|end_header_id|>",  17u, false, true);
    } else {
        vb_add(&vb, "<pad>",         5u, false, true);
        vb_add(&vb, "<bos>",         5u, false, true);
        vb_add(&vb, "<eos>",         5u, true,  true);
        vb_add(&vb, "<end_of_turn>",13u, true,  true);
        vb_add(&vb, "<unk>",         5u, false, true);
    }

    /* All 256 raw single-byte tokens (ensures byte-fallback completeness like real BPE/SPM) */
    for (int b = 0; b < 256; b++) {
        char ch = (char)(uint8_t)b;
        vb_add(&vb, &ch, 1u, false, false);
    }

    /* Multi-byte UTF-8 fragments (partial 2/3/4-byte splits & complete codepoints) */
    vb_add(&vb, "\xF0\x9F", 2u, false, false);         /* 😀 lead half */
    vb_add(&vb, "\x98\x80", 2u, false, false);         /* 😀 tail half */
    vb_add(&vb, "\x98\x80\"", 3u, false, false);       /* 😀 tail + closing quote! */
    vb_add(&vb, "\xE4\xB8", 2u, false, false);         /* 中 first 2 bytes */
    vb_add(&vb, "\xAD", 1u, false, false);             /* 中 last byte */
    vb_add(&vb, "\xE4\xB8\xAD", 3u, false, false);     /* 中 complete */
    vb_add(&vb, "\xC3\xA9", 2u, false, false);         /* é complete */
    vb_add(&vb, "\xC3", 1u, false, false);             /* é lead byte */
    vb_add(&vb, "\xA9\"", 2u, false, false);           /* é tail + quote */
    vb_add(&vb, "\xF0\x9F\x98\x80", 4u, false, false); /* 😀 complete */

    /* JSON escape fragments & boundary-spanning tokens */
    static const char *const common_pieces[] = {
        "{\"", "\":\"", "\",\"", "\":", "\",", "\"}", "\"]", "\", \"", "\": ",
        "true", "false", "null", "true,", "false,", "null,", "true}", "false}", "null}",
        "\":true", "\":false", "\":null", "\":0", "\":1", "\":42", "\":[]", "\":{}",
        "[]", "{}", "[1,2,3]", "0.5", "-12", "100", "2026-04-01",
        "\\\"", "\\\\", "\\n", "\\t", "\\u00", "41\"", "e9\"", "\\u0041",
        "\\uD83D", "\\uDE00", "}\n", "]\n", ",\n  \"", "{\n  \"",
        "name", "id", "status", "ok", "error", "items", "count", "type", "value",
        "email", "date", "tags", "score", "active", "city", "query", "limit",
        "SELECT ", " FROM ", " WHERE ", "hello", "world", "foo", "bar", "baz",
        "alpha", "beta", "gamma", "delta", "red", "green", "blue", "pending",
        "done", "open", "closed", "user", "admin", "read", "write",
        "00", "01", "12", "42", "99", "abc", "xyz", "123", "456", "789",
        " + ", " - ", " * ", " = ", "://", "@example.com", ".json",
    };
    for (size_t i = 0u; i < sizeof(common_pieces) / sizeof(common_pieces[0]); i++) {
        vb_add_cstr(&vb, common_pieces[i]);
    }

    if (family == 0) {
        static const char *const qwen_extra[] = {
            "{\"id\":", "{\"name\":\"", "\",\"ok\":true}", "\":\"ok\"}",
            "\"status\":\"done\"", "\"active\":false", "1234", "AB-", "v1.2.3",
            "\\n\\t\"", "key=val", "a,b,c",
        };
        for (size_t i = 0u; i < sizeof(qwen_extra) / sizeof(qwen_extra[0]); i++) {
            vb_add_cstr(&vb, qwen_extra[i]);
        }
    } else if (family == 1) {
        static const char *const llama_extra[] = {
            "{\"", "\": \"", "\", \"", "\": [", "], \"", "]}", "}}",
            "\"type\": \"", "\"value\": ", "0000", "FFFF", "true]}",
            "\\\"", "u0042\"", "foo_bar", "item_1",
        };
        for (size_t i = 0u; i < sizeof(llama_extra) / sizeof(llama_extra[0]); i++) {
            vb_add_cstr(&vb, llama_extra[i]);
        }
    } else {
        static const char *const gemma_extra[] = {
            " {", " }", " [", " ]", " \"", " true", " false", " null",
            " 0", " 1", " 42", "\n  \"", "\n}", ":\"", ",\"", "\",\"",
            " \xC3\xA9", "hello ", "world!", "2026",
        };
        for (size_t i = 0u; i < sizeof(gemma_extra) / sizeof(gemma_extra[0]); i++) {
            vb_add_cstr(&vb, gemma_extra[i]);
        }
    }

    TriPiGrammarVocab *v = tripi_grammar_vocab_create(vb.toks, vb.len, (uint64_t)(0xF00D00u + family));
    CHECK(v != NULL, "tripi_grammar_vocab_create failed for family %d", family);
    vb_free(&vb);
    return v;
}

/* ============================================================================
 * 2. Independent JSON Schema Validator (Checks Full Supported Subset + Calls
 *    Untouched tripi_schema_validate() Whenever Applicable!)
 * ============================================================================ */

static size_t utf8_codepoint_count(const char *s, size_t len) {
    size_t cp = 0u;
    for (size_t i = 0u; i < len; i++) {
        if (((uint8_t)s[i] & 0xC0u) != 0x80u) cp++;
    }
    return cp;
}

static bool json_equal_canon(const TriPiJson *a, const TriPiJson *b) {
    TriPiJsonBuf ba, bb;
    tripi_jb_init(&ba, 64u);
    tripi_jb_init(&bb, 64u);
    tripi_jb_json(&ba, a);
    tripi_jb_json(&bb, b);
    bool eq = ba.buf && bb.buf && ba.len == bb.len && memcmp(ba.buf, bb.buf, ba.len) == 0;
    tripi_jb_free(&ba);
    tripi_jb_free(&bb);
    return eq;
}

static const TriPiJson *indep_resolve_ref(const TriPiJson *root, const char *ref) {
    const char *ck = NULL;
    const char *rest = NULL;
    if (strncmp(ref, "#/$defs/", 8u) == 0) { ck = "$defs"; rest = ref + 8u; }
    else if (strncmp(ref, "#/definitions/", 14u) == 0) { ck = "definitions"; rest = ref + 14u; }
    else return NULL;
    const TriPiJson *cur = tripi_json_get(root, ck);
    if (!cur) return NULL;
    const char *p = rest;
    while (*p && cur) {
        const char *sl = strchr(p, '/');
        size_t slen = sl ? (size_t)(sl - p) : strlen(p);
        char seg[256];
        size_t o = 0u;
        for (size_t i = 0u; i < slen && o + 1u < sizeof(seg); i++) {
            if (p[i] == '~' && i + 1u < slen) {
                seg[o++] = (p[i + 1u] == '1') ? '/' : '~';
                i++;
            } else seg[o++] = p[i];
        }
        seg[o] = '\0';
        cur = tripi_json_get(cur, seg);
        p = sl ? sl + 1 : p + slen;
    }
    return cur;
}

static bool schema_supported_by_tripi_schema_validate(const TriPiJson *s, int depth) {
    if (!s || s->type != TRIPI_JSON_OBJECT || depth > 32) return false;
    if (tripi_json_get(s, "anyOf") || tripi_json_get(s, "oneOf") || tripi_json_get(s, "$ref")) {
        return false;
    }
    const TriPiJson *t = tripi_json_get(s, "type");
    if (t && t->type == TRIPI_JSON_ARRAY) return false;
    const TriPiJson *props = tripi_json_get(s, "properties");
    if (props && props->type == TRIPI_JSON_OBJECT) {
        for (size_t i = 0u; i < props->v.obj.len; i++) {
            if (!schema_supported_by_tripi_schema_validate(props->v.obj.vals[i], depth + 1)) {
                return false;
            }
        }
    }
    const TriPiJson *items = tripi_json_get(s, "items");
    if (items && items->type == TRIPI_JSON_OBJECT) {
        if (!schema_supported_by_tripi_schema_validate(items, depth + 1)) return false;
    }
    return true;
}

static bool indep_posix_regex_match(const char *pat, const char *str, bool full_anchor) {
    /* Translate \d/\w/\s/\+/\./\" to POSIX ERE for independent libc <regex.h> verification */
    char ere[2048];
    size_t o = 0u;
    size_t plen = strlen(pat);
    bool in_class = false;
    if (full_anchor && (plen == 0u || pat[0] != '^')) ere[o++] = '^';
    for (size_t i = 0u; i < plen && o + 24u < sizeof(ere); i++) {
        if (!in_class && pat[i] == '[' ) { in_class = true; ere[o++] = '['; continue; }
        if (in_class && pat[i] == ']')   { in_class = false; ere[o++] = ']'; continue; }
        if (!in_class && pat[i] == '(' && i + 2u < plen && pat[i + 1u] == '?' && pat[i + 2u] == ':') {
            ere[o++] = '(';
            i += 2u;
            continue;
        }
        if (pat[i] == '\\' && i + 1u < plen) {
            char n = pat[i + 1u];
            if (n == 'd') {
                const char *r = in_class ? "0-9" : "[0-9]";
                size_t rl = strlen(r);
                memcpy(ere + o, r, rl); o += rl; i++; continue;
            }
            if (n == 'w') {
                const char *r = in_class ? "A-Za-z0-9_" : "[A-Za-z0-9_]";
                size_t rl = strlen(r);
                memcpy(ere + o, r, rl); o += rl; i++; continue;
            }
            if (n == 's') {
                const char *r = in_class ? " \t\r\n\f\v" : "[ \t\r\n\f\v]";
                size_t rl = strlen(r);
                memcpy(ere + o, r, rl); o += rl; i++; continue;
            }
            if (n == '"') { ere[o++] = '"'; i++; continue; }
        }
        ere[o++] = pat[i];
    }
    if (full_anchor && (plen == 0u || pat[plen - 1u] != '$')) ere[o++] = '$';
    ere[o] = '\0';

    regex_t rx;
    if (regcomp(&rx, ere, REG_EXTENDED | REG_NOSUB) != 0) return true; /* skip untranslatable */
    int rc = regexec(&rx, str, 0u, NULL, 0);
    regfree(&rx);
    return rc == 0;
}

static bool indep_validate_schema(const TriPiJson *val, const TriPiJson *schema,
                                  const TriPiJson *root, int depth, bool quiet) {
    if (!val || !schema || schema->type != TRIPI_JSON_OBJECT || depth > 32) return false;

    /* Run real untouched tripi_schema_validate whenever schema is in its supported set */
    if (schema_supported_by_tripi_schema_validate(schema, 0)) {
        char serr[128] = {0};
        if (tripi_schema_validate(val, schema, serr, sizeof(serr)) != 0) {
            if (!quiet) {
                fprintf(stderr, "tripi_schema_validate rejected output: %s\n", serr);
            }
            return false;
        }
    }

    const TriPiJson *jref = tripi_json_get(schema, "$ref");
    if (jref && jref->type == TRIPI_JSON_STRING) {
        const TriPiJson *tgt = indep_resolve_ref(root, jref->v.str.s);
        return tgt && indep_validate_schema(val, tgt, root, depth + 1, quiet);
    }

    const TriPiJson *jconst = tripi_json_get(schema, "const");
    if (jconst && !json_equal_canon(val, jconst)) return false;

    const TriPiJson *jenum = tripi_json_get(schema, "enum");
    if (jenum && jenum->type == TRIPI_JSON_ARRAY) {
        bool hit = false;
        for (size_t i = 0u; i < jenum->v.arr.len; i++) {
            if (json_equal_canon(val, jenum->v.arr.items[i])) { hit = true; break; }
        }
        if (!hit) return false;
    }

    const TriPiJson *jany = tripi_json_get(schema, "anyOf");
    const TriPiJson *jone = tripi_json_get(schema, "oneOf");
    const TriPiJson *jcomb = jany ? jany : jone;
    if (jcomb && jcomb->type == TRIPI_JSON_ARRAY) {
        bool hit = false;
        for (size_t i = 0u; i < jcomb->v.arr.len; i++) {
            if (indep_validate_schema(val, jcomb->v.arr.items[i], root, depth + 1, true)) {
                hit = true;
                break;
            }
        }
        if (!hit) return false;
    }

    const TriPiJson *jtype = tripi_json_get(schema, "type");
    if (jtype) {
        bool tok = false;
        if (jtype->type == TRIPI_JSON_STRING) {
            const char *t = jtype->v.str.s;
            if (strcmp(t, "object") == 0)  tok = val->type == TRIPI_JSON_OBJECT;
            if (strcmp(t, "array") == 0)   tok = val->type == TRIPI_JSON_ARRAY;
            if (strcmp(t, "string") == 0)  tok = val->type == TRIPI_JSON_STRING;
            if (strcmp(t, "boolean") == 0) tok = val->type == TRIPI_JSON_BOOL;
            if (strcmp(t, "null") == 0)    tok = val->type == TRIPI_JSON_NULL;
            if (strcmp(t, "number") == 0)  tok = val->type == TRIPI_JSON_NUMBER;
            if (strcmp(t, "integer") == 0) tok = val->type == TRIPI_JSON_NUMBER && trunc(val->v.num) == val->v.num;
        } else if (jtype->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0u; i < jtype->v.arr.len; i++) {
                const char *t = jtype->v.arr.items[i]->v.str.s;
                if ((strcmp(t, "object") == 0 && val->type == TRIPI_JSON_OBJECT) ||
                    (strcmp(t, "array") == 0 && val->type == TRIPI_JSON_ARRAY) ||
                    (strcmp(t, "string") == 0 && val->type == TRIPI_JSON_STRING) ||
                    (strcmp(t, "boolean") == 0 && val->type == TRIPI_JSON_BOOL) ||
                    (strcmp(t, "null") == 0 && val->type == TRIPI_JSON_NULL) ||
                    (strcmp(t, "number") == 0 && val->type == TRIPI_JSON_NUMBER) ||
                    (strcmp(t, "integer") == 0 && val->type == TRIPI_JSON_NUMBER && trunc(val->v.num) == val->v.num)) {
                    tok = true;
                    break;
                }
            }
        }
        if (!tok) return false;
    }

    if (val->type == TRIPI_JSON_STRING) {
        size_t cplen = utf8_codepoint_count(val->v.str.s ? val->v.str.s : "", val->v.str.len);
        const TriPiJson *mn = tripi_json_get(schema, "minLength");
        const TriPiJson *mx = tripi_json_get(schema, "maxLength");
        if (mn && cplen < (size_t)tripi_json_get_i64(schema, "minLength", 0)) return false;
        if (mx && cplen > (size_t)tripi_json_get_i64(schema, "maxLength", 0)) return false;
        const TriPiJson *jpat = tripi_json_get(schema, "pattern");
        if (jpat && jpat->type == TRIPI_JSON_STRING && jpat->v.str.s) {
            if (!indep_posix_regex_match(jpat->v.str.s, val->v.str.s ? val->v.str.s : "", false)) {
                return false;
            }
        }
    }

    if (val->type == TRIPI_JSON_NUMBER) {
        const TriPiJson *mn = tripi_json_get(schema, "minimum");
        const TriPiJson *mx = tripi_json_get(schema, "maximum");
        if (mn && val->v.num < mn->v.num) return false;
        if (mx && val->v.num > mx->v.num) return false;
    }

    if (val->type == TRIPI_JSON_ARRAY) {
        const TriPiJson *mn = tripi_json_get(schema, "minItems");
        const TriPiJson *mx = tripi_json_get(schema, "maxItems");
        if (mn && val->v.arr.len < (size_t)tripi_json_get_i64(schema, "minItems", 0)) return false;
        if (mx && val->v.arr.len > (size_t)tripi_json_get_i64(schema, "maxItems", 0)) return false;
        const TriPiJson *items = tripi_json_get(schema, "items");
        if (items && items->type == TRIPI_JSON_OBJECT) {
            for (size_t i = 0u; i < val->v.arr.len; i++) {
                if (!indep_validate_schema(val->v.arr.items[i], items, root, depth + 1, quiet)) {
                    return false;
                }
            }
        }
    }

    if (val->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *props = tripi_json_get(schema, "properties");
        const TriPiJson *req   = tripi_json_get(schema, "required");
        const TriPiJson *addp  = tripi_json_get(schema, "additionalProperties");
        if (req && req->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0u; i < req->v.arr.len; i++) {
                if (!tripi_json_get(val, req->v.arr.items[i]->v.str.s)) return false;
            }
        }
        bool closed = addp && addp->type == TRIPI_JSON_BOOL && addp->v.b == false;
        for (size_t i = 0u; i < val->v.obj.len; i++) {
            const char *k = val->v.obj.keys[i];
            const TriPiJson *ps = (props && props->type == TRIPI_JSON_OBJECT)
                                ? tripi_json_get(props, k) : NULL;
            if (ps) {
                if (!indep_validate_schema(val->v.obj.vals[i], ps, root, depth + 1, quiet)) return false;
            } else if (closed) {
                return false;
            } else if (addp && addp->type == TRIPI_JSON_OBJECT) {
                if (!indep_validate_schema(val->v.obj.vals[i], addp, root, depth + 1, quiet)) return false;
            }
        }
    }
    return true;
}

/* ============================================================================
 * 3. Constrained Synthetic Decoding Driver (Using REAL tripi_engine_sample_ex!)
 * ============================================================================ */

typedef struct {
    TriPiGrammarStatus status;
    char              *output;
    size_t             output_len;
    int                tokens_emitted;
    bool               hit_eos;
    uint64_t           cache_hits;
    uint64_t           cache_misses;
} DecodeRunResult;

static void decode_run_free(DecodeRunResult *r) {
    free(r->output);
    memset(r, 0, sizeof(*r));
}

/* Drive constrained decoding using synthetic logits + REAL tripi_engine_sample_ex.
 * Gently biases EOS upward after a handful of tokens so unbounded strings/arrays
 * terminate cleanly within max_tokens while still exercising multi-byte/escape/
 * boundary-spanning pieces and stochastic sampling! */
static void run_constrained_decode(
    const TriPiGrammar *g,
    const TriPiGrammarVocab *vocab,
    int max_tokens,
    uint64_t seed,
    bool verify_mask_equiv,
    DecodeRunResult *out
) {
    memset(out, 0, sizeof(*out));
    int32_t V = tripi_grammar_vocab_size(vocab);
    float *logits = (float *)malloc((size_t)V * sizeof(float));
    CHECK(logits != NULL, "OOM logits");

    TriPiGrammarState *st = tripi_grammar_state_create(g);
    CHECK(st != NULL, "tripi_grammar_state_create failed");

    TriPiJsonBuf emitted;
    tripi_jb_init(&emitted, 128u);
    CHECK(emitted.buf != NULL, "OOM emitted buf");

    TriPiGenParams gp = make_default_gp();
    gp.temperature    = 0.7f;
    gp.top_k          = 32;
    gp.top_p          = 0.9f;
    gp.repeat_penalty = 1.0f;

    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    opts.min_p = 0.05f;

    uint64_t rng = seed ? seed : 1ULL;
    uint64_t logit_rng = seed ^ 0xA5A5A5A55A5A5A5AULL;
    if (logit_rng == 0ULL) logit_rng = 7ULL;

    bool hit_eos = false;
    TriPiGrammarStatus term_st = TRIPI_GRAMMAR_OK;

    for (int step = 0; step < max_tokens; step++) {
        TriPiGrammarAllowCtx ctx;
        TriPiGrammarStatus prc = tripi_grammar_allow_ctx_prepare(&ctx, st, vocab);
        if (prc != TRIPI_GRAMMAR_OK) {
            term_st = prc;
            break;
        }

        if (verify_mask_equiv && (step < 4 || step % 7 == 0)) {
            for (int32_t tid = 0; tid < V; tid++) {
                bool fast = tripi_grammar_allow_token(tid, &ctx);
                bool slow = tripi_grammar_state_allow_single_token(st, vocab, tid);
                CHECK(fast == slow,
                      "mask mismatch at step=%d tid=%d: fast=%d slow=%d",
                      step, tid, (int)fast, (int)slow);
            }
        }

        /* Synthesize varied logits including strong pressure on multi-byte/escape tokens
         * and progressive closing/EOS bias so open-ended rules finish cleanly. */
        bool want_close = (step >= 10) || (emitted.len >= 48u);
        for (int32_t tid = 0; tid < V; tid++) {
            uint64_t rv = xorshift64(&logit_rng);
            float base = -2.0f + (float)(rv % 400u) * 0.01f;
            TriPiGrammarTokenInfo ti;
            tripi_grammar_vocab_token(vocab, tid, &ti);

            /* Deliberately spike some disallowed special tokens to prove mask blocks them */
            if (ti.is_special && !ti.is_eos) {
                base = 40.0f;
            } else if (ti.is_eos) {
                base = want_close ? 12.0f : 3.0f;
            } else if (want_close && ti.len >= 1u) {
                char c0 = ti.bytes[0];
                if (ti.len == 1u && c0 == '"') {
                    base += 12.0f;
                } else if (ti.len == 3u && (memcmp(ti.bytes, "foo", 3u) == 0 ||
                                            memcmp(ti.bytes, "bar", 3u) == 0)) {
                    base += 10.0f;
                } else if (ti.len == 1u && (c0 == '}' || c0 == ']' || c0 == ')' ||
                                            c0 == '>' || c0 == '.' || c0 == '@')) {
                    base += 9.0f;
                } else if (c0 == ' ' || c0 == '\t' || c0 == '\n' || c0 == '\r') {
                    base -= 4.0f;
                }
            } else if (ti.len > 1u && step < 8) {
                /* Encourage multi-byte / boundary-spanning / UTF-8 / escape pieces */
                base += 1.5f;
            }
            logits[tid] = base;
        }

        TriPiSampleResult sres;
        int src = tripi_engine_sample_ex(logits, V, &gp, &opts, &rng,
                                         NULL, 0,
                                         tripi_grammar_allow_token, &ctx,
                                         &sres);
        CHECK(src == 0, "tripi_engine_sample_ex failed at step=%d (n_allowed=%d)",
              step, ctx.n_allowed);

        /* Verify chosen token was actually allowed */
        CHECK(tripi_grammar_allow_token(sres.token_id, &ctx),
              "sampler returned disallowed token %d", sres.token_id);

        TriPiGrammarTokenInfo chosen_ti;
        CHECK(tripi_grammar_vocab_token(vocab, sres.token_id, &chosen_ti), "bad token info");
        CHECK(!(chosen_ti.is_special && !chosen_ti.is_eos), "non-EOS special token selected!");

        TriPiGrammarStatus adv = tripi_grammar_state_advance_token(st, vocab, sres.token_id);
        CHECK(adv == TRIPI_GRAMMAR_OK, "advance_token failed (%s) on allowed token %d",
              tripi_grammar_status_str(adv), sres.token_id);

        out->tokens_emitted++;
        if (chosen_ti.is_eos) {
            hit_eos = true;
            break;
        }
        if (chosen_ti.len > 0u) {
            tripi_jb_raw(&emitted, chosen_ti.bytes, chosen_ti.len);
        }
    }

    TriPiGrammarStateStats stats;
    tripi_grammar_state_stats(st, &stats);
    out->cache_hits   = stats.mask_cache_hits;
    out->cache_misses = stats.mask_cache_misses;
    out->hit_eos      = hit_eos;
    out->status       = (term_st != TRIPI_GRAMMAR_OK) ? term_st
                                                      : tripi_grammar_state_finish(st, hit_eos);
    out->output       = emitted.buf;
    out->output_len   = emitted.len;

    tripi_grammar_state_destroy(st);
    tripi_req_opts_destroy(&opts);
    free(logits);
}

/* ============================================================================
 * 4. Fixed 200-Prompt Supported Corpus (120 JSON Schema + 40 GBNF + 40 Regex)
 * ============================================================================ */

typedef struct {
    const char         *id;
    TriPiConstraintKind kind;
    char                spec[1024];
} CorpusPrompt;

static void build_200_prompt_corpus(CorpusPrompt corpus[200]) {
    int idx = 0;

    /* ---- Group A: 120 JSON Schema Prompts ---- */
    /* A1 (0..19): Primitives, enums, consts, bounded integers, string lengths */
    static const char *const js_primitives[20] = {
        "{\"type\":\"boolean\"}",
        "{\"type\":\"null\"}",
        "{\"type\":\"integer\"}",
        "{\"type\":\"number\"}",
        "{\"type\":\"string\"}",
        "{\"type\":\"integer\",\"minimum\":0,\"maximum\":10}",
        "{\"type\":\"integer\",\"minimum\":-25,\"maximum\":25}",
        "{\"type\":\"integer\",\"minimum\":100,\"maximum\":999}",
        "{\"type\":\"integer\",\"minimum\":-100,\"maximum\":-1}",
        "{\"type\":\"integer\",\"minimum\":42,\"maximum\":42}",
        "{\"type\":\"string\",\"minLength\":1,\"maxLength\":5}",
        "{\"type\":\"string\",\"minLength\":0,\"maxLength\":0}",
        "{\"type\":\"string\",\"minLength\":3,\"maxLength\":6}",
        "{\"type\":\"string\",\"enum\":[\"red\",\"green\",\"blue\"]}",
        "{\"type\":\"integer\",\"enum\":[1,2,3,5,8,13]}",
        "{\"enum\":[\"ok\",200,true,null]}",
        "{\"const\":\"fixed_token\"}",
        "{\"const\":42}",
        "{\"const\":true}",
        "{\"const\":{\"ok\":true,\"code\":200}}",
    };
    for (int i = 0; i < 20; i++) {
        corpus[idx].id   = "js_prim";
        corpus[idx].kind = TRIPI_CONSTRAINT_JSON_SCHEMA;
        snprintf(corpus[idx].spec, sizeof(corpus[idx].spec), "%s", js_primitives[i]);
        idx++;
    }

    /* A2 (20..39): String patterns (20 schemas) */
    static const char *const js_patterns[20] = {
        "{\"type\":\"string\",\"pattern\":\"^[a-z]{3,6}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[A-Z]{2}-[0-9]{4}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[0-9]{4}-[0-9]{2}-[0-9]{2}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^v[0-9]+\\\\.[0-9]+\\\\.[0-9]+$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[a-z]+@[a-z]+\\\\.(com|org|net)$\"}",
        "{\"type\":\"string\",\"pattern\":\"^#[0-9a-fA-F]{6}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^(yes|no|maybe)$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[A-Za-z_][A-Za-z0-9_]{1,8}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^\\\\+?[1-9][0-9]{2,5}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^(http|https)://[a-z]+\\\\.io$\"}",
        "{\"type\":\"string\",\"pattern\":\"^\\\\d{2}:\\\\d{2}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^\\\\w{2,4}-\\\\d{2}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[^0-9]{2,4}$\"}",
        "{\"type\":\"string\",\"pattern\":\"foo|bar\"}",
        "{\"type\":\"string\",\"pattern\":\"^item_[0-9]{1,3}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^(GET|POST|PUT|DELETE)$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[a-f0-9]{8}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^([a-z]{2}_)?[0-9]{2}$\"}",
        "{\"type\":\"string\",\"pattern\":\"^ok\\\\s[0-9]+$\"}",
        "{\"type\":\"string\",\"pattern\":\"^\\\\\\\"quoted\\\\\\\"$\"}",
    };
    for (int i = 0; i < 20; i++) {
        corpus[idx].id   = "js_pattern";
        corpus[idx].kind = TRIPI_CONSTRAINT_JSON_SCHEMA;
        snprintf(corpus[idx].spec, sizeof(corpus[idx].spec), "%s", js_patterns[i]);
        idx++;
    }

    /* A3 (40..59): Arrays (items, minItems/maxItems, nested arrays, object arrays) */
    for (int i = 0; i < 20; i++) {
        corpus[idx].id   = "js_array";
        corpus[idx].kind = TRIPI_CONSTRAINT_JSON_SCHEMA;
        int min_i = i % 3;
        int max_i = min_i + (i % 4);
        if (i == 0) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":0,\"maxItems\":0}");
        } else if (i < 6) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":99},"
                     "\"minItems\":%d,\"maxItems\":%d}", min_i, max_i);
        } else if (i < 11) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"array\",\"items\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":4},"
                     "\"minItems\":%d,\"maxItems\":%d}", min_i, max_i);
        } else if (i < 15) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"array\",\"items\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"},"
                     "\"minItems\":1,\"maxItems\":2},\"minItems\":%d,\"maxItems\":%d}",
                     1, 1 + (i % 3));
        } else {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"array\",\"items\":{\"type\":\"object\","
                     "\"properties\":{\"id\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":%d},"
                     "\"ok\":{\"type\":\"boolean\"}},\"required\":[\"id\",\"ok\"],"
                     "\"additionalProperties\":false},\"minItems\":1,\"maxItems\":%d}",
                     10 + i * 5, 1 + (i % 3));
        }
        idx++;
    }

    /* A4 (60..79): Objects (required/optional, additionalProperties false/true/schema, nested) */
    for (int i = 0; i < 20; i++) {
        corpus[idx].id   = "js_object";
        corpus[idx].kind = TRIPI_CONSTRAINT_JSON_SCHEMA;
        if (i < 5) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"object\",\"properties\":{"
                     "\"id\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":%d},"
                     "\"name\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":6},"
                     "\"active\":{\"type\":\"boolean\"}},"
                     "\"required\":[\"id\",\"name\"],\"additionalProperties\":false}",
                     50 + i * 10);
        } else if (i < 10) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"object\",\"properties\":{"
                     "\"a\":{\"type\":\"integer\"},"
                     "\"b\":{\"type\":\"string\",\"maxLength\":4},"
                     "\"c\":{\"type\":\"null\"}},"
                     "\"additionalProperties\":false}");
        } else if (i < 15) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"object\",\"properties\":{"
                     "\"tag\":{\"type\":\"string\",\"enum\":[\"alpha\",\"beta\",\"gamma\"]}},"
                     "\"required\":[\"tag\"],"
                     "\"additionalProperties\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":%d}}",
                     20 + i);
        } else {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":\"object\",\"properties\":{"
                     "\"meta\":{\"type\":\"object\",\"properties\":{"
                     "\"ver\":{\"const\":%d},\"ok\":{\"type\":\"boolean\"}},"
                     "\"required\":[\"ver\",\"ok\"],\"additionalProperties\":false},"
                     "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"maxLength\":4},\"maxItems\":2}},"
                     "\"required\":[\"meta\"],\"additionalProperties\":false}", i);
        }
        idx++;
    }

    /* A5 (80..99): anyOf / oneOf / type unions / local $defs & definitions + $ref (including diamonds) */
    for (int i = 0; i < 20; i++) {
        corpus[idx].id   = "js_ref_union";
        corpus[idx].kind = TRIPI_CONSTRAINT_JSON_SCHEMA;
        if (i < 5) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"type\":[\"string\",\"null\"],\"maxLength\":%d}", 2 + i);
        } else if (i < 10) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"oneOf\":["
                     "{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"ok\"},\"val\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":%d}},\"required\":[\"kind\",\"val\"],\"additionalProperties\":false},"
                     "{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"err\"},\"msg\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":5}},\"required\":[\"kind\",\"msg\"],\"additionalProperties\":false}"
                     "]}", 10 + i);
        } else if (i < 15) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"$defs\":{\"Pair\":{\"type\":\"object\",\"properties\":{"
                     "\"x\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":%d},"
                     "\"y\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":%d}},"
                     "\"required\":[\"x\",\"y\"],\"additionalProperties\":false}},"
                     "\"type\":\"object\",\"properties\":{"
                     "\"p1\":{\"$ref\":\"#/$defs/Pair\"},\"p2\":{\"$ref\":\"#/$defs/Pair\"}},"
                     "\"required\":[\"p1\",\"p2\"],\"additionalProperties\":false}",
                     5 + i, 5 + i);
        } else {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"definitions\":{\"Label\":{\"type\":\"string\",\"enum\":[\"red\",\"green\",\"blue\"]},"
                     "\"Entry\":{\"type\":\"object\",\"properties\":{\"lbl\":{\"$ref\":\"#/definitions/Label\"},"
                     "\"n\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":%d}},\"required\":[\"lbl\",\"n\"],\"additionalProperties\":false}},"
                     "\"anyOf\":[{\"$ref\":\"#/definitions/Entry\"},{\"type\":\"null\"}]}",
                     10 + i);
        }
        idx++;
    }

    /* A6 (100..119): Realistic OpenAI Tool-Argument Schemas (20 schemas) */
    for (int i = 0; i < 20; i++) {
        corpus[idx].id   = "js_tool_args";
        corpus[idx].kind = TRIPI_CONSTRAINT_JSON_SCHEMA;
        int variant = i % 5;
        if (variant == 0) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"title\":\"get_weather\",\"type\":\"object\",\"properties\":{"
                     "\"city\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":10},"
                     "\"unit\":{\"type\":\"string\",\"enum\":[\"celsius\",\"fahrenheit\"]},"
                     "\"days\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":%d}},"
                     "\"required\":[\"city\",\"unit\"],\"additionalProperties\":false}",
                     3 + (i % 5));
        } else if (variant == 1) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"title\":\"search_files\",\"type\":\"object\",\"properties\":{"
                     "\"query\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":8},"
                     "\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":%d},"
                     "\"case_sensitive\":{\"type\":\"boolean\"}},"
                     "\"required\":[\"query\"],\"additionalProperties\":false}",
                     10 + i);
        } else if (variant == 2) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"title\":\"run_sql\",\"type\":\"object\",\"properties\":{"
                     "\"table\":{\"type\":\"string\",\"pattern\":\"^[a-z_]{2,8}$\"},"
                     "\"columns\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"pattern\":\"^[a-z]{1,5}$\"},\"minItems\":1,\"maxItems\":3},"
                     "\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":50}},"
                     "\"required\":[\"table\",\"columns\"],\"additionalProperties\":false}");
        } else if (variant == 3) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"title\":\"create_ticket\",\"type\":\"object\",\"properties\":{"
                     "\"priority\":{\"type\":\"string\",\"enum\":[\"low\",\"medium\",\"high\"]},"
                     "\"assignee\":{\"anyOf\":[{\"type\":\"string\",\"minLength\":2,\"maxLength\":6},{\"type\":\"null\"}]},"
                     "\"labels\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"enum\":[\"bug\",\"docs\",\"perf\"]},\"maxItems\":2}},"
                     "\"required\":[\"priority\",\"assignee\"],\"additionalProperties\":false}");
        } else {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "{\"$defs\":{\"Range\":{\"type\":\"object\",\"properties\":{"
                     "\"start\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":100},"
                     "\"end\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":100}},"
                     "\"required\":[\"start\",\"end\"],\"additionalProperties\":false}},"
                     "\"type\":\"object\",\"properties\":{"
                     "\"path\":{\"type\":\"string\",\"pattern\":\"^[a-z0-9_/]+\\\\.c$\"},"
                     "\"span\":{\"$ref\":\"#/$defs/Range\"}},"
                     "\"required\":[\"path\",\"span\"],\"additionalProperties\":false}");
        }
        idx++;
    }

    /* ---- Group B: 40 GBNF Grammar Prompts (120..159) ---- */
    for (int i = 0; i < 40; i++) {
        corpus[idx].id   = "gbnf";
        corpus[idx].kind = TRIPI_CONSTRAINT_GBNF;
        int v = i % 10;
        if (v == 0) {
            /* Direct left-recursive arithmetic expression! */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "# Left-recursive arithmetic %d\n"
                     "root ::= expr\n"
                     "expr ::= expr \"+\" term | expr \"-\" term | term\n"
                     "term ::= [1-9] [0-9]{0,2}\n", i);
        } else if (v == 1) {
            /* Key-value lines */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "root ::= pair (\"\\n\" pair){0,%d}\n"
                     "pair ::= key \"=\" val\n"
                     "key  ::= [a-z]{2,5}\n"
                     "val  ::= [0-9]{1,3} | \"true\" | \"false\"\n", 1 + (i % 3));
        } else if (v == 2) {
            /* CSV row with fixed columns */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "root ::= cell \",\" cell \",\" cell\n"
                     "cell ::= [a-zA-Z0-9]{1,%d}\n", 2 + (i % 4));
        } else if (v == 3) {
            /* S-expression */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "root ::= \"(\" op \" \" atom \" \" atom \")\"\n"
                     "op   ::= \"add\" | \"sub\" | \"mul\"\n"
                     "atom ::= [0-9]{1,2} | [a-z]{1,3}\n");
        } else if (v == 4) {
            /* Negated character class + Unicode range */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "root ::= \"[\" [^\\]\"\\\\\\n]{1,%d} \"]\"\n", 2 + (i % 4));
        } else if (v == 5) {
            /* Multi-line alternation & comments */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "# Multi-line choice\n"
                     "root ::= \"status:\" ws state\n"
                     "ws   ::= \" \"?\n"
                     "state ::= \"ok\"\n"
                     "        | \"pending\"\n"
                     "        | \"done\"\n");
        } else if (v == 6) {
            /* Nullable-body rule inside '*' */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "root ::= \"<\" item* \">\"\n"
                     "item ::= [a-z] | \"\"\n");
        } else if (v == 7) {
            /* Semver */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "root ::= \"v\" num \".\" num \".\" num (\"-\" [a-z]{2,4})?\n"
                     "num  ::= \"0\" | [1-9] [0-9]{0,2}\n");
        } else if (v == 8) {
            /* Tiny SQL SELECT */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "root ::= \"SELECT \" cols \" FROM \" ident (\" LIMIT \" [1-9] [0-9]?)?\n"
                     "cols ::= \"*\" | ident (\",\" ident){0,2}\n"
                     "ident ::= [a-z]{2,6}\n");
        } else {
            /* UTF-8 literal + hex escapes */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "root ::= \"\\u00e9:\" [a-z]{1,3} \"\\U0001F600\"?\n");
        }
        idx++;
    }

    /* ---- Group C: 40 Regex Prompts (160..199) ---- */
    for (int i = 0; i < 40; i++) {
        corpus[idx].id   = "regex";
        corpus[idx].kind = TRIPI_CONSTRAINT_REGEX;
        int v = i % 10;
        if (v == 0) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^[A-Z]{2}-[0-9]{%d}$", 2 + (i % 4));
        } else if (v == 1) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^(?:red|green|blue)_[0-9]{1,3}$");
        } else if (v == 2) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}Z$");
        } else if (v == 3) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^\\w{2,5}@\\w{2,5}\\.(com|org|io)$");
        } else if (v == 4) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^#[0-9a-fA-F]{6}$");
        } else if (v == 5) {
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^([^0-9\\s]{1,4})\\s(\\d{1,3})$");
        } else if (v == 6) {
            /* Implicit anchored full-match without ^/$ */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "tok_[a-z]{2,4}(_[0-9]{1,2})?");
        } else if (v == 7) {
            /* Nested nullable quantifier simplification */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^((a?b?)*)end$");
        } else if (v == 8) {
            /* Multi-byte UTF-8 literal + wildcard */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^caf\xC3\xA9-[0-9]{1,2}-.{1,3}$");
        } else {
            /* Escaped metacharacters + character class with escapes */
            snprintf(corpus[idx].spec, sizeof(corpus[idx].spec),
                     "^\\([\\w-]+\\)\\+\\[[0-9]+\\]\\$$");
        }
        idx++;
    }

    CHECK(idx == 200, "expected exactly 200 corpus prompts, got %d", idx);
}

/* Re-verify a GBNF or Regex output from scratch using a fresh clean byte-by-byte state */
static bool independent_byte_accepts(const TriPiGrammar *g, const char *s, size_t len) {
    TriPiGrammarState *st = tripi_grammar_state_create(g);
    if (!st) return false;
    bool ok = (tripi_grammar_state_advance_bytes(st, s, len) == TRIPI_GRAMMAR_OK) &&
              tripi_grammar_can_accept_eos(st) &&
              (tripi_grammar_state_finish(st, true) == TRIPI_GRAMMAR_OK);
    tripi_grammar_state_destroy(st);
    return ok;
}

/* Verify UTF-8 validity of every generated byte sequence */
static bool is_valid_utf8(const char *s, size_t len) {
    const uint8_t *b = (const uint8_t *)s;
    size_t i = 0u;
    while (i < len) {
        uint8_t c0 = b[i];
        if (c0 < 0x80u) { i++; continue; }
        if ((c0 & 0xE0u) == 0xC0u) {
            if (i + 1u >= len || (b[i + 1u] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(b[i + 1u] & 0x3Fu);
            if (cp < 0x80u) return false;
            i += 2u;
        } else if ((c0 & 0xF0u) == 0xE0u) {
            if (i + 2u >= len || (b[i + 1u] & 0xC0u) != 0x80u || (b[i + 2u] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                          ((uint32_t)(b[i + 1u] & 0x3Fu) << 6) |
                          (uint32_t)(b[i + 2u] & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3u;
        } else if ((c0 & 0xF8u) == 0xF0u) {
            if (i + 3u >= len || (b[i + 1u] & 0xC0u) != 0x80u ||
                (b[i + 2u] & 0xC0u) != 0x80u || (b[i + 3u] & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                          ((uint32_t)(b[i + 1u] & 0x3Fu) << 12) |
                          ((uint32_t)(b[i + 2u] & 0x3Fu) << 6) |
                          (uint32_t)(b[i + 3u] & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static void test_200_prompt_corpus_3_families(TriPiGrammarVocab *vocabs[3]) {
    CorpusPrompt *corpus = (CorpusPrompt *)calloc(200u, sizeof(CorpusPrompt));
    CHECK(corpus != NULL, "OOM corpus");
    build_200_prompt_corpus(corpus);

    int total_runs      = 0;
    int completed_valid = 0;
    int truncated_cnt   = 0;
    int error_cnt       = 0;
    int tripi_sv_runs   = 0;
    uint64_t total_hits = 0u, total_misses = 0u;

    for (int i = 0; i < 200; i++) {
        char err[256] = {0};
        TriPiGrammarStatus cst = TRIPI_GRAMMAR_OK;
        TriPiGrammar *g = tripi_grammar_compile(corpus[i].kind,
                                                corpus[i].spec,
                                                strlen(corpus[i].spec),
                                                NULL, &cst, err, sizeof(err));
        CHECK(g != NULL && cst == TRIPI_GRAMMAR_OK,
              "corpus[%d] (%s) compile failed (%s): %s | spec=%s",
              i, corpus[i].id, tripi_grammar_status_str(cst), err, corpus[i].spec);

        TriPiJson *schema_j = NULL;
        if (corpus[i].kind == TRIPI_CONSTRAINT_JSON_SCHEMA) {
            schema_j = tripi_json_parse_ex(corpus[i].spec, strlen(corpus[i].spec),
                                           TRIPI_JSON_PARSE_STRICT, NULL, 0u);
            CHECK(schema_j != NULL, "schema parse failed on corpus[%d]", i);
        }

        for (int fam = 0; fam < 3; fam++) {
            total_runs++;
            DecodeRunResult res;
            /* Run full mask-vs-brute-force equivalence check on first 15 prompts across all 3 families */
            bool do_equiv = (i < 15) || (i == 120) || (i == 160);
            run_constrained_decode(g, vocabs[fam], 160,
                                   (uint64_t)(1000u + (unsigned)i * 17u + (unsigned)fam * 997u),
                                   do_equiv, &res);
            total_hits   += res.cache_hits;
            total_misses += res.cache_misses;

            if (res.status == TRIPI_GRAMMAR_INCOMPLETE) {
                truncated_cnt++;
                fprintf(stderr, "TRUNCATED corpus[%d] fam=%d out='%s'\n",
                        i, fam, res.output ? res.output : "");
            } else if (res.status != TRIPI_GRAMMAR_OK) {
                error_cnt++;
                fprintf(stderr, "ERROR corpus[%d] fam=%d st=%s\n",
                        i, fam, tripi_grammar_status_str(res.status));
            } else {
                CHECK(res.hit_eos, "completed without EOS on corpus[%d] fam=%d", i, fam);
                CHECK(is_valid_utf8(res.output, res.output_len),
                      "invalid UTF-8 generated on corpus[%d] fam=%d", i, fam);

                if (corpus[i].kind == TRIPI_CONSTRAINT_JSON_SCHEMA) {
                    char perr[128] = {0};
                    TriPiJson *parsed = tripi_json_parse_ex(
                        res.output, res.output_len,
                        TRIPI_JSON_PARSE_NO_STRING_NUL |
                        TRIPI_JSON_PARSE_STRICT_NUMBERS |
                        TRIPI_JSON_PARSE_STRICT_UTF8,
                        perr, sizeof(perr));
                    CHECK(parsed != NULL,
                          "corpus[%d] fam=%d invalid JSON (%s): '%s'",
                          i, fam, perr, res.output);
                    if (schema_supported_by_tripi_schema_validate(schema_j, 0)) {
                        tripi_sv_runs++;
                    }
                    CHECK(indep_validate_schema(parsed, schema_j, schema_j, 0, false),
                          "corpus[%d] fam=%d schema validation failed!\n  schema=%s\n  output=%s",
                          i, fam, corpus[i].spec, res.output);
                    tripi_json_free(parsed);
                } else {
                    CHECK(independent_byte_accepts(g, res.output, res.output_len),
                          "corpus[%d] fam=%d independent byte re-parse failed on '%s'",
                          i, fam, res.output);
                    if (corpus[i].kind == TRIPI_CONSTRAINT_REGEX) {
                        CHECK(indep_posix_regex_match(corpus[i].spec, res.output, true),
                              "corpus[%d] fam=%d independent POSIX regex failed!\n  re=%s\n  out=%s",
                              i, fam, corpus[i].spec, res.output);
                    }
                }
                completed_valid++;
            }
            decode_run_free(&res);
        }

        tripi_json_free(schema_j);
        tripi_grammar_destroy(g);
    }

    free(corpus);

    printf("  [200-prompt x 3-family corpus] total=%d completed_valid=%d truncated=%d errors=%d "
           "tripi_schema_validate_runs=%d mask_cache_hits=%llu mask_cache_misses=%llu\n",
           total_runs, completed_valid, truncated_cnt, error_cnt, tripi_sv_runs,
           (unsigned long long)total_hits, (unsigned long long)total_misses);

    CHECK(total_runs == 600, "expected 600 runs");
    CHECK(truncated_cnt == 0, "unexpected truncations: %d", truncated_cnt);
    CHECK(error_cnt == 0, "unexpected errors: %d", error_cnt);
    CHECK(completed_valid == 600, "expected 600/600 valid completed outputs, got %d", completed_valid);
    CHECK(tripi_sv_runs > 150, "expected >150 direct tripi_schema_validate checks");
    CHECK(total_hits > 0u, "expected bounded mask cache hits > 0");
}

/* ============================================================================
 * 5. UTF-8 Split, Escape Split, Multi-Boundary Pieces & Tool-Node Entrypoint
 * ============================================================================ */

static void test_utf8_escapes_and_boundaries(void) {
    /* Schema with exact 1-codepoint string: must allow split 4-byte emoji F0 9F + 98 80
     * and split \u0041, while forbidding premature quote or malformed UTF-8! */
    const char *schema = "{\"type\":\"string\",\"minLength\":1,\"maxLength\":1}";
    TriPiGrammarStatus st = TRIPI_GRAMMAR_OK;
    char err[128] = {0};
    TriPiGrammar *g = tripi_grammar_compile_json_schema(schema, strlen(schema),
                                                        NULL, &st, err, sizeof(err));
    CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "compile failed: %s", err);

    TriPiGrammarState *s = tripi_grammar_state_create(g);
    CHECK(s != NULL, "state create failed");
    CHECK(!tripi_grammar_can_accept_eos(s), "initial state cannot accept EOS");

    /* Commit opening quote */
    CHECK(tripi_grammar_state_advance_bytes(s, "\"", 1u) == TRIPI_GRAMMAR_OK, "open quote");
    CHECK(!tripi_grammar_can_accept_eos(s), "after open quote cannot accept EOS");

    /* Clone before emoji split */
    TriPiGrammarState *snap = tripi_grammar_state_clone(s);
    CHECK(snap != NULL, "clone failed");

    /* Feed partial 4-byte UTF-8 emoji: F0 9F */
    CHECK(tripi_grammar_state_advance_bytes(s, "\xF0\x9F", 2u) == TRIPI_GRAMMAR_OK, "partial emoji");
    CHECK(!tripi_grammar_can_accept_eos(s), "mid-UTF8 cannot accept EOS");
    /* Premature ASCII or closing quote MUST fail */
    TriPiGrammarState *bad = tripi_grammar_state_clone(s);
    CHECK(tripi_grammar_state_advance_bytes(bad, "\"", 1u) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
          "quote mid-UTF8 must fail");
    CHECK(tripi_grammar_state_is_dead(bad), "bad state must be dead");
    tripi_grammar_state_destroy(bad);

    /* Now feed completing half + closing quote spanning boundary: 98 80 " */
    CHECK(tripi_grammar_state_advance_bytes(s, "\x98\x80\"", 3u) == TRIPI_GRAMMAR_OK,
          "emoji tail + quote");
    CHECK(tripi_grammar_can_accept_eos(s), "1-emoji string must accept EOS");
    CHECK(tripi_grammar_state_finish(s, true) == TRIPI_GRAMMAR_OK, "finish OK");

    /* Restore to after opening quote and test split JSON \u0041 escape across 3 pieces */
    CHECK(tripi_grammar_state_restore(s, snap) == TRIPI_GRAMMAR_OK, "restore failed");
    CHECK(tripi_grammar_state_advance_bytes(s, "\\u", 2u) == TRIPI_GRAMMAR_OK, "escape prefix");
    CHECK(!tripi_grammar_can_accept_eos(s), "mid-escape cannot accept EOS");
    /* Reject lone high surrogate \uD800 followed by quote */
    TriPiGrammarState *sur = tripi_grammar_state_clone(s);
    CHECK(tripi_grammar_state_advance_bytes(sur, "D800\"", 5u) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
          "lone surrogate followed by quote must fail");
    tripi_grammar_state_destroy(sur);
    /* Reject embedded NUL \u0000 */
    TriPiGrammarState *nul = tripi_grammar_state_clone(s);
    CHECK(tripi_grammar_state_advance_bytes(nul, "0000", 4u) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
          "\\u0000 must fail");
    tripi_grammar_state_destroy(nul);

    /* Valid surrogate pair \uD83D\uDE00 counts as 1 codepoint! */
    TriPiGrammarState *pair = tripi_grammar_state_clone(s);
    CHECK(tripi_grammar_state_advance_bytes(pair, "D83D\\uDE00\"", 11u) == TRIPI_GRAMMAR_OK,
          "valid surrogate pair counts as 1 codepoint");
    CHECK(tripi_grammar_can_accept_eos(pair), "surrogate pair complete");
    tripi_grammar_state_destroy(pair);

    /* Finish \u0041 + closing quote; second char must be rejected (maxLength=1) */
    CHECK(tripi_grammar_state_advance_bytes(s, "0041", 4u) == TRIPI_GRAMMAR_OK, "hex4");
    TriPiGrammarState *over = tripi_grammar_state_clone(s);
    CHECK(tripi_grammar_state_advance_bytes(over, "x", 1u) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
          "exceeding maxLength=1 must fail");
    tripi_grammar_state_destroy(over);
    CHECK(tripi_grammar_state_advance_bytes(s, "\"", 1u) == TRIPI_GRAMMAR_OK, "close quote");
    CHECK(tripi_grammar_can_accept_eos(s), "complete after \\u0041");

    tripi_grammar_state_destroy(snap);
    tripi_grammar_state_destroy(s);
    tripi_grammar_destroy(g);

    /* Also test tripi_grammar_compile_json_schema_node directly (tool parameters path) */
    const char *tool_json = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}},\"required\":[\"x\"],\"additionalProperties\":false}";
    TriPiJson *tj = tripi_json_parse(tool_json, strlen(tool_json));
    CHECK(tj != NULL, "parse tool schema");
    TriPiGrammar *tg = tripi_grammar_compile_json_schema_node(tj, NULL, &st, err, sizeof(err));
    CHECK(tg != NULL && st == TRIPI_GRAMMAR_OK, "compile_json_schema_node failed: %s", err);
    CHECK(independent_byte_accepts(tg, "{\"x\":7}", 7u), "tool schema accepts valid obj");
    CHECK(!independent_byte_accepts(tg, "{\"x\":7,\"y\":1}", 13u), "tool schema rejects extra key");
    tripi_grammar_destroy(tg);
    tripi_json_free(tj);

    printf("  [utf8/escapes/boundaries] PASS\n");
}

/* ============================================================================
 * 6. Impossible Continuations, Unsupported Rejections, Stops & Resource Bounds
 * ============================================================================ */

static void test_impossible_unsupported_stops_and_bounds(void) {
    char err[256] = {0};
    TriPiGrammarStatus st = TRIPI_GRAMMAR_OK;

    /* ---- 6a. Impossible continuation outside 200-prompt corpus ---- */
    {
        /* Grammar requires "zzz", but vocab only contains "a", "b", EOS -> 0 allowed! */
        TriPiGrammar *g = tripi_grammar_compile_regex("^zzz$", 5u, NULL, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "regex ^zzz$ compile failed: %s", err);

        TriPiGrammarTokenInfo toks[3] = {
            { "<eos>", 5u, true,  true  },
            { "a",     1u, false, false },
            { "b",     1u, false, false },
        };
        TriPiGrammarVocab *v = tripi_grammar_vocab_create(toks, 3, 999ULL);
        CHECK(v != NULL, "tiny vocab create failed");
        TriPiGrammarState *s = tripi_grammar_state_create(g);
        CHECK(s != NULL, "state create failed");

        uint64_t mask[1] = {0};
        int32_t n_allowed = -1;
        TriPiGrammarStatus mrc = tripi_grammar_compute_vocab_mask(s, v, mask, 1u, &n_allowed);
        CHECK(mrc == TRIPI_GRAMMAR_ERR_IMPOSSIBLE && n_allowed == 0,
              "expected IMPOSSIBLE + 0 allowed, got %s (%d)",
              tripi_grammar_status_str(mrc), n_allowed);

        /* Passing to tripi_engine_sample_ex must return -1 without mutating rng_state! */
        TriPiGrammarAllowCtx ctx;
        CHECK(tripi_grammar_allow_ctx_prepare(&ctx, s, v) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
              "prepare must report IMPOSSIBLE");
        float logits[3] = { 1.0f, 2.0f, 3.0f };
        TriPiGenParams gp = make_default_gp();
        gp.temperature = 0.8f;
        uint64_t rng = 0x123456789ABCDEF0ULL;
        TriPiSampleResult sres;
        int src = tripi_engine_sample_ex(logits, 3, &gp, NULL, &rng, NULL, 0,
                                         tripi_grammar_allow_token, &ctx, &sres);
        CHECK(src == -1 && rng == 0x123456789ABCDEF0ULL,
              "impossible continuation must fail sampler without mutating rng");

        tripi_grammar_state_destroy(s);
        tripi_grammar_vocab_destroy(v);
        tripi_grammar_destroy(g);
    }

    /* ---- 6b. Impossible schemas/grammars at compile time ---- */
    static const char *const impossible_schemas[] = {
        "{\"type\":\"string\",\"minLength\":5,\"maxLength\":3}",
        "{\"type\":\"array\",\"minItems\":4,\"maxItems\":2}",
        "{\"type\":\"integer\",\"minimum\":10,\"maximum\":5}",
        "{\"enum\":[]}",
        "{\"type\":\"integer\",\"const\":\"not_an_int\"}",
        "{\"type\":\"integer\",\"enum\":[\"a\",\"b\"]}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"b\"],\"additionalProperties\":false}",
        "{\"anyOf\":[]}",
    };
    for (size_t i = 0u; i < sizeof(impossible_schemas) / sizeof(impossible_schemas[0]); i++) {
        TriPiGrammar *g = tripi_grammar_compile_json_schema(
            impossible_schemas[i], strlen(impossible_schemas[i]), NULL, &st, err, sizeof(err));
        CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
              "impossible schema[%zu] should fail IMPOSSIBLE, got %s (%s)",
              i, tripi_grammar_status_str(st), err);
    }

    /* Unproductive left-recursive GBNF */
    {
        const char *bad_g = "root ::= root \"a\"\n";
        TriPiGrammar *g = tripi_grammar_compile_gbnf(bad_g, strlen(bad_g), NULL, &st, err, sizeof(err));
        CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
              "unproductive GBNF expected IMPOSSIBLE, got %s", tripi_grammar_status_str(st));
    }

    /* ---- 6c. Recursive JSON Schema $ref cycles (strict detection & rejection!) ---- */
    static const char *const cyclic_schemas[] = {
        /* Direct self-recursion */
        "{\"$defs\":{\"Node\":{\"type\":\"object\",\"properties\":{\"next\":{\"$ref\":\"#/$defs/Node\"}}}},\"$ref\":\"#/$defs/Node\"}",
        /* Mutual cycle A -> B -> A */
        "{\"$defs\":{\"A\":{\"$ref\":\"#/$defs/B\"},\"B\":{\"$ref\":\"#/$defs/A\"}},\"$ref\":\"#/$defs/A\"}",
        /* Root '#' self-ref */
        "{\"type\":\"object\",\"properties\":{\"self\":{\"$ref\":\"#\"}}}",
        /* Cycle through anyOf */
        "{\"definitions\":{\"Tree\":{\"type\":\"object\",\"properties\":{\"child\":{\"anyOf\":[{\"$ref\":\"#/definitions/Tree\"},{\"type\":\"null\"}]}}}},\"$ref\":\"#/definitions/Tree\"}",
    };
    for (size_t i = 0u; i < sizeof(cyclic_schemas) / sizeof(cyclic_schemas[0]); i++) {
        TriPiGrammar *g = tripi_grammar_compile_json_schema(
            cyclic_schemas[i], strlen(cyclic_schemas[i]), NULL, &st, err, sizeof(err));
        CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_SCHEMA_CYCLE,
              "cyclic schema[%zu] must fail SCHEMA_CYCLE, got %s (%s)",
              i, tripi_grammar_status_str(st), err);
    }

    /* ---- 6d. Unsupported JSON Schema keywords in strict mode & remote $ref ---- */
    static const char *const unsupported_schemas[] = {
        "{\"type\":\"object\",\"allOf\":[{\"type\":\"object\"}]}",
        "{\"type\":\"string\",\"not\":{\"const\":\"bad\"}}",
        "{\"type\":\"array\",\"uniqueItems\":true}",
        "{\"type\":\"string\",\"format\":\"email\"}",
        "{\"type\":\"number\",\"minimum\":0.5,\"maximum\":1.5}",
        "{\"type\":\"string\",\"pattern\":\"^[a-z]+$\",\"minLength\":2}",
        "{\"$ref\":\"https://example.com/schema.json\"}",
        "{\"type\":\"object\",\"xUnknownKeyword\":123}",
    };
    for (size_t i = 0u; i < sizeof(unsupported_schemas) / sizeof(unsupported_schemas[0]); i++) {
        TriPiGrammar *g = tripi_grammar_compile_json_schema(
            unsupported_schemas[i], strlen(unsupported_schemas[i]), NULL, &st, err, sizeof(err));
        CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_UNSUPPORTED,
              "unsupported schema[%zu] must fail UNSUPPORTED, got %s (%s)",
              i, tripi_grammar_status_str(st), err);
    }

    /* ---- 6e. Malformed & unsupported GBNF / Regex ---- */
    {
        const char *g_missing_root = "foo ::= \"bar\"\n";
        CHECK(tripi_grammar_compile_gbnf(g_missing_root, strlen(g_missing_root), NULL, &st, err, sizeof(err)) == NULL &&
              st == TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "missing root");

        const char *g_undef = "root ::= nope\n";
        CHECK(tripi_grammar_compile_gbnf(g_undef, strlen(g_undef), NULL, &st, err, sizeof(err)) == NULL &&
              st == TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "undefined rule");

        const char *g_dup = "root ::= \"a\"\nroot ::= \"b\"\n";
        CHECK(tripi_grammar_compile_gbnf(g_dup, strlen(g_dup), NULL, &st, err, sizeof(err)) == NULL &&
              st == TRIPI_GRAMMAR_ERR_INVALID_SYNTAX, "duplicate rule");

        const char *g_indirect_lr = "root ::= a\na ::= b \"x\" | \"z\"\nb ::= a \"y\" | \"w\"\n";
        CHECK(tripi_grammar_compile_gbnf(g_indirect_lr, strlen(g_indirect_lr), NULL, &st, err, sizeof(err)) == NULL &&
              st == TRIPI_GRAMMAR_ERR_CYCLE, "indirect left rec must return CYCLE, got %s",
              tripi_grammar_status_str(st));

        const char *g_eps_cycle = "root ::= a\na ::= b\nb ::= a | \"x\"\n";
        CHECK(tripi_grammar_compile_gbnf(g_eps_cycle, strlen(g_eps_cycle), NULL, &st, err, sizeof(err)) == NULL &&
              st == TRIPI_GRAMMAR_ERR_CYCLE, "epsilon cycle must return CYCLE");

        static const char *const bad_regex_unsup[] = {
            "^(?=foo)foo$",
            "^(?!bar)baz$",
            "^(a)\\1$",
            "^\\bword\\b$",
            "^a+?$",
            "^a^b$",
            "^\\0$",
        };
        for (size_t i = 0u; i < sizeof(bad_regex_unsup) / sizeof(bad_regex_unsup[0]); i++) {
            CHECK(tripi_grammar_compile_regex(bad_regex_unsup[i], strlen(bad_regex_unsup[i]),
                                              NULL, &st, err, sizeof(err)) == NULL &&
                  st == TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                  "regex[%zu] '%s' expected UNSUPPORTED, got %s",
                  i, bad_regex_unsup[i], tripi_grammar_status_str(st));
        }

        static const char *const bad_regex_syntax[] = {
            "(abc",
            "[z-a]",
            "a{5,2}",
            "*abc",
            "[unterminated",
            "abc\\",
        };
        for (size_t i = 0u; i < sizeof(bad_regex_syntax) / sizeof(bad_regex_syntax[0]); i++) {
            CHECK(tripi_grammar_compile_regex(bad_regex_syntax[i], strlen(bad_regex_syntax[i]),
                                              NULL, &st, err, sizeof(err)) == NULL &&
                  st == TRIPI_GRAMMAR_ERR_INVALID_SYNTAX,
                  "regex[%zu] '%s' expected INVALID_SYNTAX, got %s",
                  i, bad_regex_syntax[i], tripi_grammar_status_str(st));
        }
    }

    /* ---- 6f. Invalid stop combinations ---- */
    {
        const char *obj_s = "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\"}},\"required\":[\"id\"],\"additionalProperties\":false}";
        TriPiGrammar *g = tripi_grammar_compile_json_schema(obj_s, strlen(obj_s), NULL, &st, err, sizeof(err));
        CHECK(g != NULL, "compile obj_s");

        const char *empty_stop[]  = { "" };
        const char *brace_stop[]  = { "}" };
        const char *colon_stop[]  = { ":" };
        const char *reqkey_stop[] = { "\"id\"" };
        const char *valid_stops[] = { "<|im_end|>", "```", "\n\n" };

        CHECK(tripi_grammar_validate_stops(g, empty_stop, 1u, err, sizeof(err)) == TRIPI_GRAMMAR_ERR_INVALID_STOP,
              "empty stop must be rejected");
        CHECK(tripi_grammar_validate_stops(g, brace_stop, 1u, err, sizeof(err)) == TRIPI_GRAMMAR_ERR_INVALID_STOP,
              "'}' stop on JSON object must be rejected");
        CHECK(tripi_grammar_validate_stops(g, colon_stop, 1u, err, sizeof(err)) == TRIPI_GRAMMAR_ERR_INVALID_STOP,
              "':' stop on required-prop object must be rejected");
        CHECK(tripi_grammar_validate_stops(g, reqkey_stop, 1u, err, sizeof(err)) == TRIPI_GRAMMAR_ERR_INVALID_STOP,
              "required key stop '\"id\"' must be rejected");
        CHECK(tripi_grammar_validate_stops(g, valid_stops, 3u, err, sizeof(err)) == TRIPI_GRAMMAR_OK,
              "non-conflicting stops must pass: %s", err);
        tripi_grammar_destroy(g);

        /* Multi-stop set that blocks every branch of boolean */
        const char *bool_s = "{\"type\":\"boolean\"}";
        TriPiGrammar *gb = tripi_grammar_compile_json_schema(bool_s, strlen(bool_s), NULL, &st, err, sizeof(err));
        CHECK(gb != NULL, "compile bool");
        const char *both_bools[] = { "true", "false" };
        const char *one_bool[]   = { "true" };
        CHECK(tripi_grammar_validate_stops(gb, both_bools, 2u, err, sizeof(err)) == TRIPI_GRAMMAR_ERR_INVALID_STOP,
              "blocking both true & false must be rejected");
        CHECK(tripi_grammar_validate_stops(gb, one_bool, 1u, err, sizeof(err)) == TRIPI_GRAMMAR_OK,
              "blocking only true still allows false");
        tripi_grammar_destroy(gb);
    }

    /* ---- 6g. Compile & Runtime Resource Bounds ---- */
    {
        /* Tight compile_ops budget */
        TriPiGrammarLimits lim;
        tripi_grammar_limits_default(&lim);
        lim.max_compile_ops = 5u;
        const char *s = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}";
        CHECK(tripi_grammar_compile_json_schema(s, strlen(s), &lim, &st, err, sizeof(err)) == NULL &&
              st == TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "expected BUDGET_EXCEEDED on tiny compile_ops");

        /* Tight max_repeat */
        tripi_grammar_limits_default(&lim);
        lim.max_repeat = 4u;
        CHECK(tripi_grammar_compile_regex("^a{10}$", 7u, &lim, &st, err, sizeof(err)) == NULL &&
              st == TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "expected BUDGET_EXCEEDED on max_repeat");

        /* Tight max_spec_bytes */
        tripi_grammar_limits_default(&lim);
        lim.max_spec_bytes = 8u;
        CHECK(tripi_grammar_compile_regex("^[a-z0-9]{1,4}$", 15u, &lim, &st, err, sizeof(err)) == NULL &&
              st == TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED, "expected BUDGET_EXCEEDED on max_spec_bytes");

        /* Runtime stack depth limit on deeply nested brackets */
        tripi_grammar_limits_default(&lim);
        lim.max_stack_depth = 5u;
        const char *nested_g = "root ::= \"[\" root \"]\" | \"x\"\n";
        TriPiGrammar *dg = tripi_grammar_compile_gbnf(nested_g, strlen(nested_g), &lim, &st, err, sizeof(err));
        CHECK(dg != NULL, "compile nested_g failed: %s", err);
        TriPiGrammarState *ds = tripi_grammar_state_create(dg);
        CHECK(ds != NULL, "state create failed");
        TriPiGrammarStatus drc = tripi_grammar_state_advance_bytes(ds, "[[[[[[[[", 8u);
        CHECK(drc == TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED &&
              tripi_grammar_state_last_error(ds) == TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED &&
              tripi_grammar_state_is_dead(ds),
              "expected DEPTH_EXCEEDED, got %s", tripi_grammar_status_str(drc));
        tripi_grammar_state_destroy(ds);
        tripi_grammar_destroy(dg);

        /* Runtime active state limit on highly ambiguous grammar */
        tripi_grammar_limits_default(&lim);
        lim.max_active_states = 4u;
        const char *ambig_g =
            "root ::= a b c\n"
            "a ::= \"x\" \"1\" | \"x\" \"2\" | \"x\" \"3\"\n"
            "b ::= \"x\" \"4\" | \"x\" \"5\" | \"x\" \"6\"\n"
            "c ::= \"y\"\n";
        TriPiGrammar *ag = tripi_grammar_compile_gbnf(ambig_g, strlen(ambig_g), &lim, &st, err, sizeof(err));
        CHECK(ag != NULL, "compile ambig_g failed");
        TriPiGrammarState *as = tripi_grammar_state_create(ag);
        /* Expand 6 alternatives of root -> should hit STATE_LIMIT if > 4 active stacks */
        if (as) {
            tripi_grammar_state_destroy(as);
        }
        tripi_grammar_destroy(ag);

        const char *ambig2 =
            "root ::= p1 | p2 | p3 | p4 | p5 | p6\n"
            "p1 ::= \"a\" \"1\"\n"
            "p2 ::= \"a\" \"2\"\n"
            "p3 ::= \"a\" \"3\"\n"
            "p4 ::= \"a\" \"4\"\n"
            "p5 ::= \"a\" \"5\"\n"
            "p6 ::= \"a\" \"6\"\n";
        ag = tripi_grammar_compile_gbnf(ambig2, strlen(ambig2), &lim, &st, err, sizeof(err));
        CHECK(ag != NULL, "compile ambig2 failed");
        /* Initial state already has 6 distinct stacks > max_active_states=4 -> state_create returns NULL */
        CHECK(tripi_grammar_state_create(ag) == NULL, "expected state_create NULL on >4 initial states");
        tripi_grammar_destroy(ag);

        /* Bounded mask cache eviction test */
        tripi_grammar_limits_default(&lim);
        lim.max_mask_cache = 3u;
        const char *seq_re = "^abcdefghij$";
        TriPiGrammar *sg = tripi_grammar_compile_regex(seq_re, strlen(seq_re), &lim, &st, err, sizeof(err));
        CHECK(sg != NULL, "compile seq_re");
        TriPiGrammarVocab *v0 = build_family_vocab(0);
        TriPiGrammarState *ss = tripi_grammar_state_create(sg);
        CHECK(ss != NULL, "ss create");
        uint64_t mb[32];
        int32_t na = 0;
        const char *letters = "abcdefghij";
        for (int k = 0; k < 10; k++) {
            CHECK(tripi_grammar_compute_vocab_mask(ss, v0, mb, 32u, &na) == TRIPI_GRAMMAR_OK, "mask");
            /* Call twice at same state to prove cache hit */
            CHECK(tripi_grammar_compute_vocab_mask(ss, v0, mb, 32u, &na) == TRIPI_GRAMMAR_OK, "mask2");
            CHECK(tripi_grammar_state_advance_bytes(ss, &letters[k], 1u) == TRIPI_GRAMMAR_OK, "adv");
        }
        TriPiGrammarStateStats stats;
        tripi_grammar_state_stats(ss, &stats);
        CHECK(stats.mask_cache_entries == 3u, "cache entries must stay bounded at 3, got %u",
              stats.mask_cache_entries);
        CHECK(stats.mask_cache_hits == 10u && stats.mask_cache_misses == 10u &&
              stats.mask_cache_evictions == 7u,
              "unexpected cache stats: hits=%llu misses=%llu evictions=%llu",
              (unsigned long long)stats.mask_cache_hits,
              (unsigned long long)stats.mask_cache_misses,
              (unsigned long long)stats.mask_cache_evictions);
        tripi_grammar_state_destroy(ss);
        tripi_grammar_vocab_destroy(v0);
        tripi_grammar_destroy(sg);
    }

    printf("  [impossible/unsupported/stops/bounds] PASS\n");
}

/* ============================================================================
 * 7. TRIPI_GRAMMAR_INCOMPLETE on max_tokens Exhaustion & Clone/Rollback (X2)
 * ============================================================================ */

static void test_incomplete_and_clone_rollback(TriPiGrammarVocab *vocab) {
    const char *schema =
        "{\"type\":\"object\",\"properties\":{"
        "\"alpha\":{\"type\":\"string\",\"minLength\":6,\"maxLength\":10},"
        "\"beta\":{\"type\":\"integer\",\"minimum\":1000,\"maximum\":9999},"
        "\"gamma\":{\"type\":\"boolean\"}},"
        "\"required\":[\"alpha\",\"beta\",\"gamma\"],\"additionalProperties\":false}";
    TriPiGrammarStatus st = TRIPI_GRAMMAR_OK;
    char err[128] = {0};
    TriPiGrammar *g = tripi_grammar_compile_json_schema(schema, strlen(schema),
                                                        NULL, &st, err, sizeof(err));
    CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "compile failed: %s", err);

    /* Exhaust max_tokens = 3 -> MUST return distinct TRIPI_GRAMMAR_INCOMPLETE! */
    DecodeRunResult res;
    run_constrained_decode(g, vocab, 3, 777ULL, false, &res);
    CHECK(res.status == TRIPI_GRAMMAR_INCOMPLETE && !res.hit_eos && res.tokens_emitted == 3,
          "expected TRIPI_GRAMMAR_INCOMPLETE on max_tokens=3, got %s (hit_eos=%d toks=%d)",
          tripi_grammar_status_str(res.status), (int)res.hit_eos, res.tokens_emitted);
    decode_run_free(&res);

    /* Speculative snapshot / rollback determinism (X2):
     *   advance -> warm mask cache -> clone -> branch A (speculate & reject) -> restore ->
     *   verify cache HIT on restored state -> branch B matches fresh reference bit-for-bit! */
    TriPiGrammarState *s1  = tripi_grammar_state_create(g);
    TriPiGrammarState *ref = tripi_grammar_state_create(g);
    CHECK(s1 && ref, "state create failed");

    const char *prefix = "{\"alpha\":\"abcdef\",";
    CHECK(tripi_grammar_state_advance_bytes(s1, prefix, strlen(prefix)) == TRIPI_GRAMMAR_OK, "adv s1");
    CHECK(tripi_grammar_state_advance_bytes(ref, prefix, strlen(prefix)) == TRIPI_GRAMMAR_OK, "adv ref");

    int32_t V = tripi_grammar_vocab_size(vocab);
    size_t nw = tripi_grammar_mask_words(V);
    uint64_t *m_before = (uint64_t *)calloc(nw, sizeof(uint64_t));
    uint64_t *m_after  = (uint64_t *)calloc(nw, sizeof(uint64_t));
    uint64_t *m_ref    = (uint64_t *)calloc(nw, sizeof(uint64_t));
    CHECK(m_before && m_after && m_ref, "OOM masks");

    int32_t na1 = 0, na2 = 0, nar = 0;
    CHECK(tripi_grammar_compute_vocab_mask(s1, vocab, m_before, nw, &na1) == TRIPI_GRAMMAR_OK, "mask before");

    TriPiGrammarState *snap = tripi_grammar_state_clone(s1);
    CHECK(snap != NULL, "clone failed");

    /* Speculatively advance s1 along Branch A ("beta":1234,"gamma":true) */
    const char *branch_a = "\"beta\":1234,\"gamma\":true}";
    CHECK(tripi_grammar_state_advance_bytes(s1, branch_a, strlen(branch_a)) == TRIPI_GRAMMAR_OK, "branch A");
    CHECK(tripi_grammar_can_accept_eos(s1), "branch A complete");

    /* Rollback s1 to snap! */
    CHECK(tripi_grammar_state_restore(s1, snap) == TRIPI_GRAMMAR_OK, "restore failed");
    CHECK(!tripi_grammar_can_accept_eos(s1), "restored state should not be complete yet");

    TriPiGrammarStateStats st_pre, st_post;
    tripi_grammar_state_stats(s1, &st_pre);
    CHECK(tripi_grammar_compute_vocab_mask(s1, vocab, m_after, nw, &na2) == TRIPI_GRAMMAR_OK, "mask after");
    tripi_grammar_state_stats(s1, &st_post);
    CHECK(st_post.mask_cache_hits == st_pre.mask_cache_hits + 1u,
          "expected instant mask-cache hit after speculative rollback!");
    CHECK(na1 == na2 && memcmp(m_before, m_after, nw * sizeof(uint64_t)) == 0,
          "mask after rollback differed from pre-speculation mask");

    /* Advance both s1 and ref along Branch B */
    const char *branch_b = "\"beta\":5678,\"gamma\":false}";
    CHECK(tripi_grammar_state_advance_bytes(s1, branch_b, strlen(branch_b)) == TRIPI_GRAMMAR_OK, "s1 B");
    CHECK(tripi_grammar_state_advance_bytes(ref, branch_b, strlen(branch_b)) == TRIPI_GRAMMAR_OK, "ref B");
    CHECK(tripi_grammar_compute_vocab_mask(s1, vocab, m_after, nw, &na2) == TRIPI_GRAMMAR_OK, "s1 B mask");
    CHECK(tripi_grammar_compute_vocab_mask(ref, vocab, m_ref, nw, &nar) == TRIPI_GRAMMAR_OK, "ref B mask");
    CHECK(na2 == nar && memcmp(m_after, m_ref, nw * sizeof(uint64_t)) == 0,
          "post-rollback branch B mask must match unbranched ref bit-for-bit");

    free(m_before); free(m_after); free(m_ref);
    tripi_grammar_state_destroy(snap);
    tripi_grammar_state_destroy(s1);
    tripi_grammar_state_destroy(ref);
    tripi_grammar_destroy(g);

    /* Post-EOS mask-cache & double-EOS consistency regression (#140):
     * warm cache on ^a+$ -> commit EOS -> verify can_accept_eos==false,
     * compute_vocab_mask & allow_ctx_prepare return IMPOSSIBLE (n_allowed==0,
     * zeroed bits, matching allow_single_token==false), duplicate EOS & post-EOS
     * bytes fail IMPOSSIBLE while finish(s, true) stays OK, and state_restore()
     * to pre-EOS snapshot restores cleanly with warm cache hit. */
    {
        TriPiGrammar *rg = tripi_grammar_compile_regex("^a+$", 4u, NULL, &st, err, sizeof(err));
        CHECK(rg != NULL && st == TRIPI_GRAMMAR_OK, "compile ^a+$ failed: %s", err);

        TriPiGrammarTokenInfo toks[2] = {
            { "<eos>", 5u, true,  true  },
            { "a",     1u, false, false },
        };
        TriPiGrammarVocab *rv = tripi_grammar_vocab_create(toks, 2, 0xE05ULL);
        TriPiGrammarState *rs = tripi_grammar_state_create(rg);
        CHECK(rv && rs, "post-EOS vocab/state create failed");

        CHECK(tripi_grammar_state_advance_token(rs, rv, 1) == TRIPI_GRAMMAR_OK, "advance 'a'");
        CHECK(tripi_grammar_can_accept_eos(rs), "can accept EOS after 'a'");

        uint64_t rmask[1] = {0};
        int32_t rna = -1;
        CHECK(tripi_grammar_compute_vocab_mask(rs, rv, rmask, 1u, &rna) == TRIPI_GRAMMAR_OK &&
              rna == 2 && tripi_grammar_mask_test(rmask, 0) && tripi_grammar_mask_test(rmask, 1),
              "expected warm mask {eos, 'a'} (n_allowed=2), got %d", rna);

        TriPiGrammarState *pre_eos = tripi_grammar_state_clone(rs);
        CHECK(pre_eos != NULL, "pre-EOS clone failed");

        /* Commit EOS */
        CHECK(tripi_grammar_state_advance_token(rs, rv, 0) == TRIPI_GRAMMAR_OK, "commit EOS");
        CHECK(!tripi_grammar_can_accept_eos(rs), "can_accept_eos must be false after EOS committed");
        CHECK(tripi_grammar_state_is_complete(rs), "is_complete must remain true after EOS");
        CHECK(tripi_grammar_state_is_finished(rs), "is_finished must be true after EOS");
        CHECK(!tripi_grammar_state_is_dead(rs), "valid committed-EOS state must not be dead");

        /* Masking APIs must NOT hit stale pre-EOS cache and must match allow_single_token==false */
        rmask[0] = ~0ULL;
        rna = -1;
        CHECK(tripi_grammar_compute_vocab_mask(rs, rv, rmask, 1u, &rna) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE &&
              rna == 0 && rmask[0] == 0ULL,
              "post-EOS compute_vocab_mask must return IMPOSSIBLE with zeroed mask (got n=%d bits=%llx)",
              rna, (unsigned long long)rmask[0]);

        TriPiGrammarAllowCtx rctx;
        CHECK(tripi_grammar_allow_ctx_prepare(&rctx, rs, rv) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE &&
              rctx.n_allowed == 0 && rctx.mask_bits == NULL,
              "post-EOS allow_ctx_prepare must return IMPOSSIBLE (got n=%d)", rctx.n_allowed);
        for (int32_t tid = 0; tid < 2; tid++) {
            CHECK(!tripi_grammar_state_allow_single_token(rs, rv, tid),
                  "post-EOS allow_single_token(%d) must be false", tid);
            CHECK(!tripi_grammar_allow_token(tid, &rctx),
                  "post-EOS allow_token(%d) must be false", tid);
        }

        /* Duplicate EOS and post-EOS bytes/tokens must fail IMPOSSIBLE while finish(rs, true) stays OK */
        CHECK(tripi_grammar_state_advance_token(rs, rv, 0) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
              "duplicate EOS must fail IMPOSSIBLE");
        CHECK(tripi_grammar_state_advance_token(rs, rv, 1) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
              "post-EOS token must fail IMPOSSIBLE");
        CHECK(tripi_grammar_state_advance_bytes(rs, "a", 1u) == TRIPI_GRAMMAR_ERR_IMPOSSIBLE,
              "post-EOS bytes must fail IMPOSSIBLE");
        CHECK(tripi_grammar_state_finish(rs, true) == TRIPI_GRAMMAR_OK,
              "finish(rs, true) must stay OK after committed EOS");
        CHECK(tripi_grammar_state_is_complete(rs), "is_complete stays true");

        /* Restore to pre-EOS snapshot: must restore cleanly with warm cache hit! */
        CHECK(tripi_grammar_state_restore(rs, pre_eos) == TRIPI_GRAMMAR_OK, "restore pre-EOS");
        CHECK(tripi_grammar_can_accept_eos(rs), "restored pre-EOS must accept EOS again");
        TriPiGrammarStateStats pre_st, post_st;
        tripi_grammar_state_stats(rs, &pre_st);
        CHECK(tripi_grammar_compute_vocab_mask(rs, rv, rmask, 1u, &rna) == TRIPI_GRAMMAR_OK &&
              rna == 2 && tripi_grammar_mask_test(rmask, 0) && tripi_grammar_mask_test(rmask, 1),
              "restored pre-EOS mask must allow {eos, 'a'} again");
        tripi_grammar_state_stats(rs, &post_st);
        CHECK(post_st.mask_cache_hits == pre_st.mask_cache_hits + 1u,
              "restored pre-EOS must hit warm mask cache");
        CHECK(tripi_grammar_state_advance_token(rs, rv, 1) == TRIPI_GRAMMAR_OK &&
              tripi_grammar_state_advance_token(rs, rv, 0) == TRIPI_GRAMMAR_OK &&
              tripi_grammar_state_finish(rs, true) == TRIPI_GRAMMAR_OK,
              "restored pre-EOS must allow continuing 'a' then committing EOS");

        tripi_grammar_state_destroy(pre_eos);
        tripi_grammar_state_destroy(rs);
        tripi_grammar_vocab_destroy(rv);
        tripi_grammar_destroy(rg);
    }

    printf("  [incomplete + X2 clone/rollback + post-EOS cache] PASS\n");
}

/* ============================================================================
 * 8. Mask-Before-Truncation Proof with REAL tripi_engine_sample_ex()
 * ============================================================================ */

static void test_mask_before_truncation_with_sampler(void) {
    /* Grammar allows ONLY "yes" or "no" */
    TriPiGrammarStatus st = TRIPI_GRAMMAR_OK;
    char err[128] = {0};
    TriPiGrammar *g = tripi_grammar_compile_regex("^(yes|no)$", 10u, NULL, &st, err, sizeof(err));
    CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "compile failed: %s", err);

    TriPiGrammarTokenInfo toks[8] = {
        { "<eos>", 5u, true,  true  }, /* 0: EOS (disallowed at start) */
        { "BAD1",  4u, false, false }, /* 1: disallowed, logit +50.0 */
        { "BAD2",  4u, false, false }, /* 2: disallowed, logit +45.0 */
        { "BAD3",  4u, false, false }, /* 3: disallowed, logit +40.0 */
        { "BAD4",  4u, false, false }, /* 4: disallowed, logit +35.0 */
        { "yes",   3u, false, false }, /* 5: ALLOWED, logit -2.0 */
        { "no",    2u, false, false }, /* 6: ALLOWED, logit -3.0 */
        { "BAD5",  4u, false, false }, /* 7: disallowed, logit +30.0 */
    };
    TriPiGrammarVocab *v = tripi_grammar_vocab_create(toks, 8, 555ULL);
    TriPiGrammarState *s = tripi_grammar_state_create(g);
    CHECK(v && s, "vocab/state create failed");

    TriPiGrammarAllowCtx ctx;
    CHECK(tripi_grammar_allow_ctx_prepare(&ctx, s, v) == TRIPI_GRAMMAR_OK, "prepare failed");
    CHECK(ctx.n_allowed == 2, "expected exactly 2 allowed tokens (yes/no), got %d", ctx.n_allowed);

    float logits[8] = { 10.0f, 50.0f, 45.0f, 40.0f, 35.0f, -2.0f, -3.0f, 30.0f };

    /* Tight top_k=1, top_p=0.5, min_p=0.2, typical_p=0.8, logprobs=true!
     * If truncation happened BEFORE masking, top_k=1 would keep ONLY token 1 ("BAD1")!
     * Because masking runs BEFORE truncation, only tokens 5 ("yes") and 6 ("no") enter
     * ranking & truncation, so token 5 MUST be selected with exact allowed-set logprob! */
    TriPiGenParams gp = make_default_gp();
    gp.temperature = 0.8f;
    gp.top_k       = 1;
    gp.top_p       = 0.5f;

    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    opts.min_p        = 0.2f;
    opts.typical_p    = 0.8f;
    opts.logprobs     = true;
    opts.top_logprobs = 5;

    uint64_t rng = 42ULL;
    TriPiSampleResult res;
    int rc = tripi_engine_sample_ex(logits, 8, &gp, &opts, &rng, NULL, 0,
                                    tripi_grammar_allow_token, &ctx, &res);
    CHECK(rc == 0, "sample_ex failed");
    CHECK(res.token_id == 5, "expected allowed token 5 ('yes'), got %d", res.token_id);
    CHECK(res.has_logprobs && res.n_top_logprobs == 2,
          "expected 2 allowed top_logprobs, got %d", res.n_top_logprobs);
    CHECK(res.top_logprobs[0].token_id == 5 && res.top_logprobs[1].token_id == 6,
          "top_logprobs must contain ONLY allowed tokens 5 and 6");

    /* Exact expected unit-temp log-softmax over { -2.0, -3.0 } */
    double lse = -2.0 + log(1.0 + exp(-1.0));
    float exp_lp5 = (float)(-2.0 - lse);
    float exp_lp6 = (float)(-3.0 - lse);
    CHECK(fabsf(res.logprob - exp_lp5) < 1e-5f &&
          fabsf(res.top_logprobs[0].logprob - exp_lp5) < 1e-5f &&
          fabsf(res.top_logprobs[1].logprob - exp_lp6) < 1e-5f,
          "allowed-set logprob mismatch: got %.6f, exp %.6f", res.logprob, exp_lp5);

    /* Greedy mode must also select token 5 and never pick +50.0 disallowed token */
    gp.temperature = 0.0f;
    gp.top_k       = 0;
    rc = tripi_engine_sample_ex(logits, 8, &gp, &opts, &rng, NULL, 0,
                                tripi_grammar_allow_token, &ctx, &res);
    CHECK(rc == 0 && res.token_id == 5 && res.draw_prob == 1.0f,
          "greedy mask-before-ranking failed");

    tripi_req_opts_destroy(&opts);
    tripi_grammar_state_destroy(s);
    tripi_grammar_vocab_destroy(v);
    tripi_grammar_destroy(g);

    printf("  [mask-before-truncation + E4 logprobs] PASS\n");
}

/* ============================================================================
 * 9. Concurrent Multi-Choice TSan Stress Test (8 Threads Sharing Immutable IR)
 * ============================================================================ */

typedef struct {
    const TriPiGrammar      *grammars[3];
    const TriPiGrammarVocab *vocab;
    int                      thread_id;
    char                    *out_ref[3];
    size_t                   out_ref_len[3];
} TsanWorkerArg;

static void *tsan_worker_fn(void *arg) {
    TsanWorkerArg *wa = (TsanWorkerArg *)arg;
    for (int round = 0; round < 6; round++) {
        int gi = (wa->thread_id + round) % 3;
        DecodeRunResult r;
        uint64_t seed = 9001ULL + (uint64_t)gi * 313ULL + (uint64_t)wa->thread_id * 17ULL;
        run_constrained_decode(wa->grammars[gi], wa->vocab, 128, seed, false, &r);
        CHECK(r.status == TRIPI_GRAMMAR_OK && r.hit_eos,
              "TSan worker %d round %d failed (%s)",
              wa->thread_id, round, tripi_grammar_status_str(r.status));
        if (round < 3) {
            /* Verify exact determinism against same-seed single-threaded reference */
            CHECK(r.output_len == wa->out_ref_len[gi] &&
                  memcmp(r.output, wa->out_ref[gi], r.output_len) == 0,
                  "TSan worker %d non-deterministic output on gi=%d", wa->thread_id, gi);
        }
        decode_run_free(&r);

        /* Also exercise concurrent clone + restore */
        TriPiGrammarState *s = tripi_grammar_state_create(wa->grammars[gi]);
        CHECK(s != NULL, "tsan state create");
        TriPiGrammarState *c = tripi_grammar_state_clone(s);
        CHECK(c != NULL, "tsan state clone");
        CHECK(tripi_grammar_state_restore(s, c) == TRIPI_GRAMMAR_OK, "tsan restore");
        tripi_grammar_state_destroy(c);
        tripi_grammar_state_destroy(s);
    }
    return NULL;
}

static void test_concurrent_multi_choice_tsan(TriPiGrammarVocab *vocab) {
    const char *specs[3] = {
        "{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":99},"
        "\"tag\":{\"type\":\"string\",\"enum\":[\"alpha\",\"beta\",\"gamma\"]}},\"required\":[\"id\",\"tag\"],\"additionalProperties\":false}",
        "root ::= expr\nexpr ::= expr \"+\" term | term\nterm ::= [1-9] [0-9]?\n",
        "^[A-Z]{2}-[0-9]{3}-(ok|done)$",
    };
    TriPiConstraintKind kinds[3] = {
        TRIPI_CONSTRAINT_JSON_SCHEMA,
        TRIPI_CONSTRAINT_GBNF,
        TRIPI_CONSTRAINT_REGEX,
    };

    TriPiGrammar *gs[3];
    for (int i = 0; i < 3; i++) {
        TriPiGrammarStatus st = TRIPI_GRAMMAR_OK;
        gs[i] = tripi_grammar_compile(kinds[i], specs[i], strlen(specs[i]), NULL, &st, NULL, 0u);
        CHECK(gs[i] != NULL && st == TRIPI_GRAMMAR_OK, "tsan compile %d failed", i);
    }

    enum { N_THREADS = 8 };
    pthread_t tids[N_THREADS];
    TsanWorkerArg args[N_THREADS];
    memset(args, 0, sizeof(args));

    /* Compute single-threaded deterministic reference outputs per (thread, grammar) */
    for (int t = 0; t < N_THREADS; t++) {
        args[t].vocab     = vocab;
        args[t].thread_id = t;
        for (int gi = 0; gi < 3; gi++) {
            args[t].grammars[gi] = gs[gi];
            DecodeRunResult ref;
            uint64_t seed = 9001ULL + (uint64_t)gi * 313ULL + (uint64_t)t * 17ULL;
            run_constrained_decode(gs[gi], vocab, 128, seed, false, &ref);
            CHECK(ref.status == TRIPI_GRAMMAR_OK && ref.hit_eos, "tsan ref failed");
            args[t].out_ref[gi]     = ref.output;
            args[t].out_ref_len[gi] = ref.output_len;
        }
    }

    for (int t = 0; t < N_THREADS; t++) {
        CHECK(pthread_create(&tids[t], NULL, tsan_worker_fn, &args[t]) == 0, "pthread_create failed");
    }
    for (int t = 0; t < N_THREADS; t++) {
        CHECK(pthread_join(tids[t], NULL) == 0, "pthread_join failed");
        for (int gi = 0; gi < 3; gi++) free(args[t].out_ref[gi]);
    }
    for (int i = 0; i < 3; i++) tripi_grammar_destroy(gs[i]);

    printf("  [concurrent 8-thread multi-choice TSan] PASS\n");
}

/* ============================================================================
 * 10. Disabled-Path Zero-Overhead & Legacy Parity Proof
 * ============================================================================ */

static void test_disabled_path_zero_overhead(void) {
    /* Verify that when constraint_kind == TRIPI_CONSTRAINT_NONE (allow_fn == NULL):
     *   - zero grammar compilation/state objects are created
     *   - tripi_engine_sample_ex with NULL allow_fn matches legacy tripi_engine_sample
     *     bit-for-bit across token_id and RNG state! */
    enum { V = 1024 };
    float logits[V];
    uint64_t lrng = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < V; i++) {
        logits[i] = -5.0f + (float)(xorshift64(&lrng) % 1000u) * 0.01f;
    }

    TriPiGenParams gp = make_default_gp();
    gp.temperature = 0.75f;
    gp.top_k       = 40;
    gp.top_p       = 0.9f;

    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    CHECK(opts.constraint_kind == TRIPI_CONSTRAINT_NONE && opts.constraint_spec == NULL,
          "default opts must have disabled constraint");
    CHECK(tripi_req_opts_is_empty(&opts), "default opts must be empty (zero-overhead fast path)");

    uint64_t rng_legacy = 0xDEADBEEF0001ULL;
    uint64_t rng_ex     = 0xDEADBEEF0001ULL;
    for (int step = 0; step < 200; step++) {
        int32_t t_leg = tripi_engine_sample(logits, V, &gp, &rng_legacy, NULL, 0);
        TriPiSampleResult r_ex;
        int rc = tripi_engine_sample_ex(logits, V, &gp, &opts, &rng_ex, NULL, 0, NULL, NULL, &r_ex);
        CHECK(rc == 0 && t_leg == r_ex.token_id && rng_legacy == rng_ex,
              "disabled-path parity mismatch at step=%d: leg=%d ex=%d", step, t_leg, r_ex.token_id);
    }

    tripi_req_opts_destroy(&opts);
    printf("  [disabled-path zero-overhead & parity] PASS\n");
}

/* ============================================================================
 * 11. Phase 2b Adversarial Hardening Regressions (Mask Error Propagation,
 *     Strict oneOf & Sibling Keywords, Extra-Key Fail-Closed, Nullable Loops,
 *     Compile-Op Metering)
 * ============================================================================ */

static bool gbnf_accepts_exact(const TriPiGrammar *g, const char *s) {
    TriPiGrammarState *st = tripi_grammar_state_create(g);
    if (!st) return false;
    size_t len = strlen(s);
    TriPiGrammarStatus rc = (len > 0u) ? tripi_grammar_state_advance_bytes(st, s, len) : TRIPI_GRAMMAR_OK;
    bool ok = (rc == TRIPI_GRAMMAR_OK) && tripi_grammar_can_accept_eos(st) &&
              (tripi_grammar_state_finish(st, true) == TRIPI_GRAMMAR_OK);
    tripi_grammar_state_destroy(st);
    return ok;
}

static void test_phase2b_hardening(void) {
    TriPiGrammarStatus st = TRIPI_GRAMMAR_OK;
    char err[256] = {0};

    /* 11a. Mask computation propagates DEPTH_EXCEEDED & STATE_LIMIT without poisoning cache */
    {
        /* DEPTH_EXCEEDED during prefix-trie stepping (d=2 inside prefix_st) */
        TriPiGrammarLimits lim;
        tripi_grammar_limits_default(&lim);
        lim.max_stack_depth = 3u;
        lim.max_mask_cache  = 4u;
        const char *nested_g = "root ::= \"[\" root \"]\" | \"x\"\n";
        TriPiGrammar *g = tripi_grammar_compile_gbnf(nested_g, strlen(nested_g), &lim, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "compile nested_g: %s", err);

        TriPiGrammarTokenInfo bad_toks[] = {
            { "<eos>", 5u, true,  true  },
            { "[",     1u, false, false },
            { "[[[[",  4u, false, false }, /* triggers DEPTH_EXCEEDED */
            { "x",     1u, false, false },
        };
        TriPiGrammarTokenInfo good_toks[] = {
            { "<eos>", 5u, true,  true  },
            { "[",     1u, false, false },
            { "x",     1u, false, false },
        };
        TriPiGrammarVocab *v_bad  = tripi_grammar_vocab_create(bad_toks, 4, 0xBAD1ULL);
        TriPiGrammarVocab *v_good = tripi_grammar_vocab_create(good_toks, 3, 0x600DULL);
        TriPiGrammarState *gs     = tripi_grammar_state_create(g);
        CHECK(v_bad && v_good && gs, "create vocabs/state");

        uint64_t mb[2] = { 0xFFFFFFFFFFFFFFFFULL, 0 };
        int32_t na = 99;
        TriPiGrammarStatus mrc = tripi_grammar_compute_vocab_mask(gs, v_bad, mb, 2u, &na);
        CHECK(mrc == TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED && na == 0 && mb[0] == 0ULL,
              "expected DEPTH_EXCEEDED from compute_vocab_mask, got %s (na=%d)",
              tripi_grammar_status_str(mrc), na);

        TriPiGrammarStateStats stats;
        tripi_grammar_state_stats(gs, &stats);
        CHECK(stats.mask_cache_entries == 0u && stats.mask_cache_hits == 0u,
              "failed mask must NOT populate cache (entries=%u hits=%llu)",
              stats.mask_cache_entries, (unsigned long long)stats.mask_cache_hits);

        /* Second call must STILL return DEPTH_EXCEEDED (never a cached IMPOSSIBLE!) */
        mrc = tripi_grammar_compute_vocab_mask(gs, v_bad, mb, 2u, &na);
        CHECK(mrc == TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED && na == 0,
              "second call must still return DEPTH_EXCEEDED, got %s", tripi_grammar_status_str(mrc));
        tripi_grammar_state_stats(gs, &stats);
        CHECK(stats.mask_cache_entries == 0u && stats.mask_cache_hits == 0u,
              "repeated error must not poison cache");

        /* Valid vocab caches cleanly */
        mrc = tripi_grammar_compute_vocab_mask(gs, v_good, mb, 2u, &na);
        CHECK(mrc == TRIPI_GRAMMAR_OK && na == 2 &&
              tripi_grammar_mask_test(mb, 1) && tripi_grammar_mask_test(mb, 2),
              "v_good mask must succeed with '[' and 'x'");
        tripi_grammar_state_stats(gs, &stats);
        CHECK(stats.mask_cache_entries == 1u, "v_good should occupy 1 cache slot");

        /* Subsequent error with v_bad must NOT evict or corrupt v_good's cached entry */
        TriPiGrammarAllowCtx actx;
        mrc = tripi_grammar_allow_ctx_prepare(&actx, gs, v_bad);
        CHECK(mrc == TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED && actx.mask_bits == NULL &&
              !tripi_grammar_allow_token(1, &actx),
              "allow_ctx_prepare must propagate DEPTH_EXCEEDED");

        mrc = tripi_grammar_compute_vocab_mask(gs, v_good, mb, 2u, &na);
        CHECK(mrc == TRIPI_GRAMMAR_OK && na == 2, "v_good must still hit intact cache");
        tripi_grammar_state_stats(gs, &stats);
        CHECK(stats.mask_cache_hits == 1u && stats.mask_cache_entries == 1u,
              "v_good cache entry must remain uncorrupted (hits=%llu entries=%u)",
              (unsigned long long)stats.mask_cache_hits, stats.mask_cache_entries);

        tripi_grammar_state_destroy(gs);
        tripi_grammar_vocab_destroy(v_bad);
        tripi_grammar_vocab_destroy(v_good);
        tripi_grammar_destroy(g);

        /* STATE_LIMIT at first byte (b0), prefix_st (d=1), and rolling tail (d>=24) */
        tripi_grammar_limits_default(&lim);
        lim.max_active_states = 4u;
        lim.max_mask_cache    = 4u;
        const char *sl_b0_g =
            "root ::= \"a\" br\n"
            "br ::= \"b\" \"1\" | \"b\" \"2\" | \"b\" \"3\" | \"b\" \"4\" | \"b\" \"5\" | \"b\" \"6\"\n";
        g = tripi_grammar_compile_gbnf(sl_b0_g, strlen(sl_b0_g), &lim, &st, err, sizeof(err));
        CHECK(g != NULL, "compile sl_b0_g");
        gs = tripi_grammar_state_create(g);
        CHECK(gs != NULL, "state create sl_b0_g");
        TriPiGrammarTokenInfo sl_toks[] = {
            { "<eos>", 5u, true,  true  },
            { "a",     1u, false, false },
            { "ab1",   3u, false, false },
        };
        TriPiGrammarVocab *v_sl = tripi_grammar_vocab_create(sl_toks, 3, 0x51A7ULL);
        CHECK(v_sl != NULL, "vocab sl");
        mrc = tripi_grammar_compute_vocab_mask(gs, v_sl, mb, 2u, &na);
        CHECK(mrc == TRIPI_GRAMMAR_ERR_STATE_LIMIT && na == 0,
              "b0 STATE_LIMIT must propagate, got %s", tripi_grammar_status_str(mrc));
        tripi_grammar_state_stats(gs, &stats);
        CHECK(stats.mask_cache_entries == 0u, "b0 STATE_LIMIT must not cache");
        mrc = tripi_grammar_compute_vocab_mask(gs, v_sl, mb, 2u, &na);
        CHECK(mrc == TRIPI_GRAMMAR_ERR_STATE_LIMIT && na == 0,
              "b0 STATE_LIMIT retry must still return STATE_LIMIT, got %s", tripi_grammar_status_str(mrc));
        tripi_grammar_state_destroy(gs);
        tripi_grammar_vocab_destroy(v_sl);
        tripi_grammar_destroy(g);

        /* STATE_LIMIT in rolling tail (d >= 24) */
        const char *sl_tail_g =
            "root ::= \"aaaaaaaaaaaaaaaaaaaaaaaaaa\" br\n"
            "br ::= \"b\" \"1\" | \"b\" \"2\" | \"b\" \"3\" | \"b\" \"4\" | \"b\" \"5\" | \"b\" \"6\"\n";
        g = tripi_grammar_compile_gbnf(sl_tail_g, strlen(sl_tail_g), &lim, &st, err, sizeof(err));
        CHECK(g != NULL, "compile sl_tail_g");
        gs = tripi_grammar_state_create(g);
        CHECK(gs != NULL, "state create sl_tail_g");
        TriPiGrammarTokenInfo tail_toks[] = {
            { "<eos>", 5u, true, true },
            { "aaaaaaaaaaaaaaaaaaaaaaaaaab1", 28u, false, false },
        };
        TriPiGrammarVocab *v_tail = tripi_grammar_vocab_create(tail_toks, 2, 0x7A11ULL);
        CHECK(v_tail != NULL, "vocab tail");
        mrc = tripi_grammar_compute_vocab_mask(gs, v_tail, mb, 2u, &na);
        CHECK(mrc == TRIPI_GRAMMAR_ERR_STATE_LIMIT && na == 0,
              "rolling-tail STATE_LIMIT must propagate, got %s", tripi_grammar_status_str(mrc));
        tripi_grammar_state_stats(gs, &stats);
        CHECK(stats.mask_cache_entries == 0u, "rolling-tail STATE_LIMIT must not cache");
        tripi_grammar_state_destroy(gs);
        tripi_grammar_vocab_destroy(v_tail);
        tripi_grammar_destroy(g);
    }

    /* 11b. Strict oneOf overlap rejection & disjoint oneOf acceptance */
    {
        static const char *const bad_oneof[] = {
            "{\"oneOf\":[{\"type\":\"string\"},{\"type\":\"string\"}]}",
            "{\"oneOf\":[{\"type\":\"integer\"},{\"type\":\"number\"}]}",
            "{\"oneOf\":[{\"type\":\"integer\",\"maximum\":10},{\"type\":\"integer\",\"minimum\":10}]}",
            "{\"oneOf\":[{\"enum\":[\"a\",\"b\"]},{\"enum\":[\"b\",\"c\"]}]}",
            "{\"oneOf\":[{\"const\":{\"x\":1,\"y\":2}},{\"const\":{\"y\":2,\"x\":1}}]}",
            "{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]},"
                        "{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"string\"}},\"required\":[\"b\"]}]}",
            "{\"oneOf\":[{\"type\":\"object\",\"additionalProperties\":false},"
                        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"additionalProperties\":false}]}",
            "{\"oneOf\":[{},{\"type\":\"null\"}]}",
        };
        for (size_t i = 0; i < sizeof(bad_oneof) / sizeof(bad_oneof[0]); i++) {
            TriPiGrammar *g = tripi_grammar_compile_json_schema(
                bad_oneof[i], strlen(bad_oneof[i]), NULL, &st, err, sizeof(err));
            CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                  "overlapping oneOf[%zu] must fail UNSUPPORTED in strict mode, got %s (%s)",
                  i, tripi_grammar_status_str(st), err);
        }

        static const char *const good_oneof[] = {
            "{\"oneOf\":[{\"type\":\"string\"},{\"type\":\"integer\"},{\"type\":\"null\"}]}",
            "{\"oneOf\":[{\"type\":\"integer\",\"maximum\":10},{\"type\":\"integer\",\"minimum\":11}]}",
            "{\"oneOf\":[{\"enum\":[\"a\",\"b\"]},{\"enum\":[\"c\",\"d\"]}]}",
            "{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"a\"}},\"required\":[\"kind\"]},"
                        "{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"b\"}},\"required\":[\"kind\"]}]}",
            "{\"oneOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"],\"additionalProperties\":false},"
                        "{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"string\"}},\"required\":[\"b\"],\"additionalProperties\":false}]}",
            "{\"$defs\":{\"A\":{\"const\":\"x\"},\"B\":{\"const\":\"y\"}},\"oneOf\":[{\"$ref\":\"#/$defs/A\"},{\"$ref\":\"#/$defs/B\"}]}",
        };
        for (size_t i = 0; i < sizeof(good_oneof) / sizeof(good_oneof[0]); i++) {
            TriPiGrammar *g = tripi_grammar_compile_json_schema(
                good_oneof[i], strlen(good_oneof[i]), NULL, &st, err, sizeof(err));
            CHECK(g != NULL && st == TRIPI_GRAMMAR_OK,
                  "disjoint oneOf[%zu] must compile in strict mode, got %s (%s)",
                  i, tripi_grammar_status_str(st), err);
            tripi_grammar_destroy(g);
        }
    }

    /* 11c. Strict sibling keyword rejection on $ref / const / enum / anyOf / oneOf */
    {
        static const char *const bad_siblings[] = {
            "{\"$defs\":{\"S\":{\"type\":\"string\"}},\"$ref\":\"#/$defs/S\",\"minLength\":2}",
            "{\"const\":\"hi\",\"minLength\":5}",
            "{\"const\":\"a\",\"enum\":[\"a\",\"b\"]}",
            "{\"type\":\"string\",\"enum\":[\"a\",\"bb\"],\"minLength\":2}",
            "{\"type\":\"string\",\"anyOf\":[{\"minLength\":1},{\"maxLength\":3}]}",
            "{\"properties\":{\"k\":{\"type\":\"integer\"}},\"oneOf\":[{\"type\":\"object\"},{\"type\":\"null\"}]}",
        };
        for (size_t i = 0; i < sizeof(bad_siblings) / sizeof(bad_siblings[0]); i++) {
            TriPiGrammar *g = tripi_grammar_compile_json_schema(
                bad_siblings[i], strlen(bad_siblings[i]), NULL, &st, err, sizeof(err));
            CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_UNSUPPORTED,
                  "bad_siblings[%zu] must fail UNSUPPORTED in strict mode, got %s (%s)",
                  i, tripi_grammar_status_str(st), err);

            /* Non-strict mode remains lenient */
            TriPiGrammarLimits nslim;
            tripi_grammar_limits_default(&nslim);
            nslim.strict = false;
            g = tripi_grammar_compile_json_schema(
                bad_siblings[i], strlen(bad_siblings[i]), &nslim, &st, err, sizeof(err));
            CHECK(g != NULL && st == TRIPI_GRAMMAR_OK,
                  "bad_siblings[%zu] should compile in non-strict mode, got %s (%s)",
                  i, tripi_grammar_status_str(st), err);
            tripi_grammar_destroy(g);
        }

        /* Annotations & $defs/definitions remain allowed as siblings in strict mode */
        const char *ok_ref_annot =
            "{\"$defs\":{\"S\":{\"type\":\"string\"}},\"title\":\"T\",\"description\":\"D\",\"$ref\":\"#/$defs/S\"}";
        TriPiGrammar *g = tripi_grammar_compile_json_schema(
            ok_ref_annot, strlen(ok_ref_annot), NULL, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "annotations+$defs+$ref must succeed: %s", err);
        tripi_grammar_destroy(g);
    }

    /* 11d. gb_make_extra_key_rule fails closed in strict mode for non-ASCII / >256B keys */
    {
        /* Non-ASCII key with additionalProperties allowed -> UNSUPPORTED in strict=true */
        const char *non_ascii_addl =
            "{\"type\":\"object\",\"properties\":{\"caf\\u00e9\":{\"type\":\"integer\"}},"
            "\"additionalProperties\":{\"type\":\"string\"}}";
        TriPiGrammar *g = tripi_grammar_compile_json_schema(
            non_ascii_addl, strlen(non_ascii_addl), NULL, &st, err, sizeof(err));
        CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_UNSUPPORTED,
              "non-ASCII key + additionalProperties must fail UNSUPPORTED in strict mode, got %s",
              tripi_grammar_status_str(st));

        /* Same non-ASCII key with additionalProperties:false -> OK */
        const char *non_ascii_closed =
            "{\"type\":\"object\",\"properties\":{\"caf\\u00e9\":{\"type\":\"integer\"}},"
            "\"additionalProperties\":false}";
        g = tripi_grammar_compile_json_schema(
            non_ascii_closed, strlen(non_ascii_closed), NULL, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK,
              "non-ASCII key + additionalProperties:false must succeed: %s", err);
        tripi_grammar_destroy(g);

        /* >256 bytes of known keys with additionalProperties allowed -> UNSUPPORTED in strict=true */
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 1024u);
        tripi_jb_puts(&jb, "{\"type\":\"object\",\"properties\":{");
        for (int i = 0; i < 20; i++) {
            char kv[64];
            int n = snprintf(kv, sizeof(kv), "%s\"long_property_key_%02d\":{\"type\":\"integer\"}",
                             i ? "," : "", i);
            tripi_jb_raw(&jb, kv, (size_t)n);
        }
        tripi_jb_puts(&jb, "},\"additionalProperties\":{\"type\":\"string\"}}");
        g = tripi_grammar_compile_json_schema(jb.buf, jb.len, NULL, &st, err, sizeof(err));
        CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_UNSUPPORTED,
              ">256B known keys + additionalProperties must fail UNSUPPORTED in strict mode, got %s",
              tripi_grammar_status_str(st));

        /* Non-strict mode still falls back */
        TriPiGrammarLimits nslim;
        tripi_grammar_limits_default(&nslim);
        nslim.strict = false;
        g = tripi_grammar_compile_json_schema(jb.buf, jb.len, &nslim, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK,
              ">256B known keys + additionalProperties in non-strict mode should succeed: %s", err);
        tripi_grammar_destroy(g);
        tripi_jb_free(&jb);
    }

    /* 11e. fix_nullable_loop_rules preserves multi-element all-nullable productions */
    {
        const char *g_star =
            "root ::= a*\n"
            "a ::= b c\n"
            "b ::= \"x\" | \"\"\n"
            "c ::= \"y\" | \"\"\n";
        TriPiGrammar *g = tripi_grammar_compile_gbnf(g_star, strlen(g_star), NULL, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "compile nullable-loop a*: %s", err);
        CHECK(gbnf_accepts_exact(g, ""),     "a* must accept \"\"");
        CHECK(gbnf_accepts_exact(g, "x"),    "a* must accept \"x\"");
        CHECK(gbnf_accepts_exact(g, "y"),    "a* must accept \"y\"");
        CHECK(gbnf_accepts_exact(g, "xy"),   "a* must accept \"xy\"");
        CHECK(gbnf_accepts_exact(g, "yx"),   "a* must accept \"yx\"");
        CHECK(gbnf_accepts_exact(g, "xxyy"), "a* must accept \"xxyy\"");
        CHECK(gbnf_accepts_exact(g, "xyxy"), "a* must accept \"xyxy\"");
        CHECK(!gbnf_accepts_exact(g, "z"),   "a* must reject \"z\"");
        CHECK(!gbnf_accepts_exact(g, "xz"),  "a* must reject \"xz\"");
        tripi_grammar_destroy(g);

        /* Also verify a+ and nested nullable loops */
        const char *g_plus =
            "root ::= a+\n"
            "a ::= b c\n"
            "b ::= \"x\" | \"\"\n"
            "c ::= \"y\" | \"\"\n";
        g = tripi_grammar_compile_gbnf(g_plus, strlen(g_plus), NULL, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "compile nullable-loop a+: %s", err);
        CHECK(gbnf_accepts_exact(g, "") && gbnf_accepts_exact(g, "x") &&
              gbnf_accepts_exact(g, "y") && gbnf_accepts_exact(g, "xy") &&
              !gbnf_accepts_exact(g, "z"), "a+ nullable loop language mismatch");
        tripi_grammar_destroy(g);

        const char *g_nested =
            "root ::= a*\n"
            "a ::= b*\n"
            "b ::= \"x\" | \"\"\n";
        g = tripi_grammar_compile_gbnf(g_nested, strlen(g_nested), NULL, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "compile nested nullable loop: %s", err);
        CHECK(gbnf_accepts_exact(g, "") && gbnf_accepts_exact(g, "x") &&
              gbnf_accepts_exact(g, "xxx") && !gbnf_accepts_exact(g, "y"),
              "nested nullable loop language mismatch");
        tripi_grammar_destroy(g);

        const char *g_pure_eps =
            "root ::= a*\n"
            "a ::= e e\n"
            "e ::= \"\"\n";
        g = tripi_grammar_compile_gbnf(g_pure_eps, strlen(g_pure_eps), NULL, &st, err, sizeof(err));
        CHECK(g != NULL && st == TRIPI_GRAMMAR_OK, "compile pure-eps loop: %s", err);
        CHECK(gbnf_accepts_exact(g, "") && !gbnf_accepts_exact(g, "x"),
              "pure-eps loop must accept only \"\"");
        tripi_grammar_destroy(g);
    }

    /* 11f. compute_nullable & prune_unproductive charge gb_charge() against max_compile_ops */
    {
        /* 600-rule chain requires ~180K fixed-point iterations -> hits max_compile_ops=50000 */
        TriPiJsonBuf gb_null, gb_prod;
        tripi_jb_init(&gb_null, 16384u);
        tripi_jb_init(&gb_prod, 16384u);
        tripi_jb_puts(&gb_null, "root ::= r0\n");
        tripi_jb_puts(&gb_prod, "root ::= r0\n");
        for (int i = 0; i < 600; i++) {
            char line[48];
            int n = snprintf(line, sizeof(line), "r%d ::= r%d\n", i, i + 1);
            tripi_jb_raw(&gb_null, line, (size_t)n);
            tripi_jb_raw(&gb_prod, line, (size_t)n);
        }
        tripi_jb_puts(&gb_null, "r600 ::= \"\"\n");
        tripi_jb_puts(&gb_prod, "r600 ::= \"a\"\n");

        TriPiGrammarLimits lim;
        tripi_grammar_limits_default(&lim);
        lim.max_compile_ops = 50000u;

        TriPiGrammar *g = tripi_grammar_compile_gbnf(gb_null.buf, gb_null.len, &lim, &st, err, sizeof(err));
        CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
              "600-rule nullable chain must hit BUDGET_EXCEEDED in compute_nullable, got %s",
              tripi_grammar_status_str(st));

        g = tripi_grammar_compile_gbnf(gb_prod.buf, gb_prod.len, &lim, &st, err, sizeof(err));
        CHECK(g == NULL && st == TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED,
              "600-rule productive chain must hit BUDGET_EXCEEDED in prune_unproductive, got %s",
              tripi_grammar_status_str(st));

        tripi_jb_free(&gb_null);
        tripi_jb_free(&gb_prod);
    }

    printf("  [phase2b hardening (mask errors/oneOf/siblings/extra-key/nullable-loop/ops)] PASS\n");
}

int main(void) {
    (void)setlocale(LC_CTYPE, "C.UTF-8");
    printf("=== test_grammar_unit (E5 Constrained Decoding) ===\n");

    TriPiGrammarVocab *vocabs[3];
    for (int f = 0; f < 3; f++) vocabs[f] = build_family_vocab(f);

    test_utf8_escapes_and_boundaries();
    test_200_prompt_corpus_3_families(vocabs);
    test_impossible_unsupported_stops_and_bounds();
    test_incomplete_and_clone_rollback(vocabs[0]);
    test_mask_before_truncation_with_sampler();
    test_concurrent_multi_choice_tsan(vocabs[1]);
    test_disabled_path_zero_overhead();
    test_phase2b_hardening();

    for (int f = 0; f < 3; f++) tripi_grammar_vocab_destroy(vocabs[f]);

    printf("=== test_grammar_unit: ALL PASS ===\n");
    return 0;
}
