# Constrained Decoding (`docs/CONSTRAINED_DECODING.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md) · [Sampling & Logprobs](SAMPLING_AND_LOGPROBS.md) · [CI & Testing](CI_AND_TESTING.md)

This document specifies TriPi's bounded incremental byte-level constrained decoding engine (`csrc/tripi_grammar.h`, `csrc/tripi_grammar.c`, task **E5**), covering supported JSON Schema, GBNF, and Regex subsets, strict compile-time and runtime resource bounds, error and incomplete-output semantics, E4 mask-before-truncation integration, constrained tool-argument generation, and the CIX P1 (Sky1 / CD8180) 3-family board verification gate.

---

## 1. Architecture Overview

TriPi compiles all three constraint frontends—**JSON Schema**, **GBNF**, and **Regex**—directly into a single immutable byte-level pushdown CFG program (`TriPiGrammar`):

- **Immutable program & vocab index (`TriPiGrammar`, `TriPiGrammarVocab`):** Once constructed, both structures contain zero mutable state and may be shared concurrently across threads/choices without locks.
- **Native RFC-3629 byte-level UTF-8 compilation:** Every Unicode codepoint range (including negated classes `[^...]`, `.`, and JSON string characters) is compiled at build time into exact 1-to-4-byte RFC-3629 UTF-8 byte-range sequences, rejecting overlong encodings, UTF-16 surrogates (`U+D800..U+DFFF`), and codepoints `> U+10FFFF`.
- **Incremental token-boundary tracking:** Stepping byte-by-byte naturally tracks:
  - **Partial multi-byte UTF-8 fragments** (e.g., a 4-byte emoji split across `[F0 9F]` and `[98 80]`), forbidding premature EOS or illegal continuation bytes.
  - **Boundary-spanning token pieces** (e.g., `98 80 ","b":1}` completing a multi-byte character, closing a JSON string, and emitting the next property in one token).
  - **JSON string escapes** (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, non-NUL non-surrogate `\uXXXX`, and valid UTF-16 surrogate pairs `\uD800..\uDBFF\uDC00..\uDFFF`), including escapes split across multiple tokens.
  - **Special & EOS tokens:** Non-EOS special/control tokens and 0-byte non-EOS pieces are always masked out. EOS/EOT tokens are permitted **if and only if** `tripi_grammar_can_accept_eos(state)` is `true`.
- **Tail-call-optimized bounded pushdown state (`TriPiGrammarState`):** Right-recursive repetition rules (`*`, `+`, array/object item loops) execute in **O(1) stack depth** via tail-call replacement. Each active stack is compact (4 bytes per frame), sorted into canonical lexicographical order, and fingerprinted with a 64-bit hash.
- **Fast vocab masking + bounded per-state LRU mask cache:**
  1. `TriPiGrammarVocab` partitions normal tokens into 256 lexicographically sorted first-byte buckets plus an EOS list.
  2. `tripi_grammar_compute_vocab_mask()` visits **only** buckets present in the state's precomputed 256-bit `first_bytes` bitmap, advances byte `0` once per active bucket, shares prefix states across adjacent sorted tokens (implicit prefix-trie traversal), and skips dead subtrees in O(1).
  3. Computed vocab bitsets are stored in a per-state bounded LRU cache (`max_mask_cache` entries) keyed by **exact** `(vocab_id, vocab_size, hash, can_accept, canonical_stacks)` equality—preventing hash-collision unsoundness while giving O(1) hits on revisited states (inside strings, numbers, arrays, and X2 speculative rollbacks).
- **Per-choice snapshot & rollback (X2 readiness):** `tripi_grammar_state_clone()` creates an independent deep copy with zero aliased mutable state; `tripi_grammar_state_restore()` rolls back a choice state to a snapshot while preserving its warm mask cache. State advances **only** on committed bytes (`tripi_grammar_state_advance_bytes` / `tripi_grammar_state_advance_token`).

---

## 2. Supported Subsets & Explicit Rejections

### 2.1 JSON Schema (`TRIPI_CONSTRAINT_JSON_SCHEMA`)

Input schema JSON is parsed strictly (`TRIPI_JSON_PARSE_STRICT`: rejects duplicate keys, trailing data, embedded NULs, invalid UTF-8, and non-finite/leading-zero numbers).

| Keyword | Support | Behavior & Bounds |
| :--- | :--- | :--- |
| `type` | Supported | `"object"`, `"array"`, `"string"`, `"integer"`, `"number"`, `"boolean"`, `"null"`, or an array of valid type names (e.g., `["string", "null"]`). |
| `properties` | Supported | Emitted in declared schema order (O(K) linear suffix grammar; no duplicate declared keys; up to 256 properties per object). |
| `required` | Supported | Array of required property names. A required key forbidden by `additionalProperties: false` is rejected as `TRIPI_GRAMMAR_ERR_IMPOSSIBLE`. |
| `additionalProperties` | Supported | `true` (any JSON value), `false` (closed object), or a subschema object. Excludes known declared ASCII property names via a key-exclusion trie so extra keys cannot bypass property subschemas. |
| `items` | Supported | Subschema object (omitted = any JSON value). |
| `minItems`, `maxItems` | Supported | Non-negative integers `<= max_repeat`; `minItems > maxItems` rejected (`TRIPI_GRAMMAR_ERR_IMPOSSIBLE`). |
| `minLength`, `maxLength` | Supported | Non-negative Unicode codepoint counts `<= max_repeat`; `minLength > maxLength` rejected (`TRIPI_GRAMMAR_ERR_IMPOSSIBLE`). |
| `minimum`, `maximum` | Integer subset | Exact decimal-range compilation for `type: "integer"` (bounded to `±999,999,999,999,999`; `minimum > maximum` rejected as `IMPOSSIBLE`). Floating-point bounds on `type: "number"` are rejected in strict mode (`UNSUPPORTED`). |
| `enum`, `const` | Supported | Exact canonical JSON match (`tripi_jb_json`), filtered against `type` when present; empty/contradictory sets rejected as `IMPOSSIBLE`. |
| `pattern` | Supported | Compiled via the Regex subset in JSON-string-escaped mode (unanchored unless `^` / `$` are present). Combining `pattern` with non-trivial `minLength`/`maxLength` is rejected in strict mode (`UNSUPPORTED`). |
| `anyOf`, `oneOf` | Supported | Non-empty array of subschemas compiled as grammar alternation. Combining both `anyOf` and `oneOf` on the same node is rejected (`UNSUPPORTED`). Note: for overlapping `oneOf` branches, bounded CFG union guarantees matching at least one branch; disjoint/discriminated unions are exact. |
| `$defs`, `definitions`, `$ref` | Local acyclic | Local JSON Pointers `#/$defs/<name>` and `#/definitions/<name>` with RFC 6901 `~0`/`~1` unescaping and diamond DAG memoization. **Direct, mutual, and root (`#`) `$ref` cycles are strictly detected and rejected** (`TRIPI_GRAMMAR_ERR_SCHEMA_CYCLE`). Remote `$ref` URIs are rejected (`UNSUPPORTED`). |
| Annotations | Ignored safely | `$schema`, `$id`, `title`, `description`, `default`, `examples`, `$comment`, `readOnly`, `writeOnly`, `deprecated`. |
| Other keywords (`allOf`, `not`, `if`/`then`/`else`, `uniqueItems`, `format`, `multipleOf`, `patternProperties`, unknown keys) | **Rejected in strict mode** | Explicitly rejected with `TRIPI_GRAMMAR_ERR_UNSUPPORTED` naming the offending keyword (`limits.strict = true`, default). |

**Whitespace & numeric safety:** JSON Schema rules allow bounded RFC-8259 whitespace `[ \t\r\n]{0,8}` around structural delimiters (preventing degenerate infinite-space loops). Integer lexemes are bounded to 18 digits (always exact `int64_t`) and numbers to finite RFC-8259 precision/exponents (`[eE][+-]?[0-9]{1,2}`), guaranteeing every completed output parses cleanly under both `tripi_json_parse()` and `tripi_json_parse_ex(..., TRIPI_JSON_PARSE_STRICT_NUMBERS)`.

**Independent post-validation:** Existing `tripi_schema_validate()` in `csrc/tripi_tools.c` is retained completely untouched as an independent post-generation verification check.

### 2.2 GBNF (`TRIPI_CONSTRAINT_GBNF`)

Supports the documented llama.cpp-style Backus-Naur form subset:

- **Rules:** `<ident> ::= <expr>` where `<ident>` matches `[a-zA-Z_][a-zA-Z0-9_-]*`. Must define `root`. Duplicate definitions and undefined rule references are rejected (`TRIPI_GRAMMAR_ERR_INVALID_SYNTAX`). Multi-line rule bodies are supported.
- **Comments:** `#` through end of line (`\n`).
- **Operators:** Sequences, alternations `|` (including empty alternatives), grouping `(...)`.
- **Literals:** `"..."` with escapes `\"`, `\\`, `\n`, `\r`, `\t`, `\xHH`, `\uXXXX`, `\UXXXXXXXX`.
- **Character classes:** `[...]` and negated `[^...]` over full valid Unicode ranges (rejects inverted ranges `[z-a]` and empty classes).
- **Quantifiers:** `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}` (with `m <= n <= max_repeat`).
- **Recursion policy:** Direct left recursion (`expr ::= expr "+" term | term`) is automatically eliminated into tail-recursive right recursion (O(1) stack depth). Indirect left recursion and pure epsilon cycles are detected via compile-time nullable-prefix DAG verification and explicitly rejected (`TRIPI_GRAMMAR_ERR_CYCLE`). Unproductive rules without finite derivations are rejected (`TRIPI_GRAMMAR_ERR_IMPOSSIBLE`).
- **Rejected:** Lookahead/negation operators (`!`, `&`), embedded NUL bytes, and malformed syntax.

### 2.3 Regex (`TRIPI_CONSTRAINT_REGEX`)

Compiled with **anchored full-match semantics** (the entire generated output up to EOS must match the pattern):

- **Supported:** Optional leading `^` / trailing `$` anchors, UTF-8 literals, wildcard `.` (any valid Unicode codepoint except `\n` and NUL), character classes `[...]` and `[^...]`, shorthand classes `\d`, `\D`, `\w`, `\W`, `\s`, `\S`, escapes `\n`, `\r`, `\t`, `\f`, `\v`, `\xHH`, `\uXXXX` and escaped metacharacters, grouping `(...)` and non-capturing `(?:...)`, alternation `|`, quantifiers `*`, `+`, `?`, `{m}`, `{m,}`, `{m,n}`. Nested nullable quantifiers such as `((a?b?)*)` are epsilon-stripped during AST lowering so they compile cleanly without epsilon cycles.
- **Explicitly rejected (`TRIPI_GRAMMAR_ERR_UNSUPPORTED`):** Lookahead/lookbehind `(?=...)`, `(?!...)`, `(?<=...)`, `(?<!...)`, inline flags/named groups `(?...)`, backreferences `\1..\9`, `\0`, word boundaries `\b`/`\B`, lazy/possessive or chained quantifiers (`*?`, `+?`, `??`, `a**`), and mid-expression `^`/`$` anchors.

---

## 3. Strict Resource Bounds

Zero-initialized fields in `TriPiGrammarLimits` resolve to documented defaults; values above the hard ceiling are clamped to the hard ceiling so untrusted inputs cannot cause unbounded compilation or memory growth.

| Bound | Default | Hard Ceiling | Error on Breach |
| :--- | ---: | ---: | :--- |
| `max_spec_bytes` | 256 KiB | 1 MiB | `TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED` |
| `max_rules` | 4,096 | 16,384 | `TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED` |
| `max_nodes` | 65,536 | 262,144 | `TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED` |
| `max_compile_ops` | 200,000 | 1,000,000 | `TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED` |
| `max_repeat` | 256 | 1,024 | `TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED` |
| `max_schema_depth` | 32 | 64 | `TRIPI_GRAMMAR_ERR_BUDGET_EXCEEDED` |
| `max_stack_depth` | 64 | 256 | `TRIPI_GRAMMAR_ERR_DEPTH_EXCEEDED` |
| `max_active_states` | 256 | 1,024 | `TRIPI_GRAMMAR_ERR_STATE_LIMIT` |
| `max_mask_cache` | 64 | 512 | Bounded LRU eviction (tracked in `mask_cache_evictions`) |

---

## 4. Error, Incomplete & Stop-Validation Semantics

### Status Codes (`TriPiGrammarStatus`)

- `TRIPI_GRAMMAR_OK (0)`: Compilation succeeded, transition alive, or generation reached an accepting EOS.
- `TRIPI_GRAMMAR_INCOMPLETE (1)`: **Distinct non-error truncation status** returned by `tripi_grammar_state_finish(st, false)` when generation exhausts `max_tokens` while still in a valid live state without committing an accepting EOS. Callers must report truncations separately from valid completions and hard errors (and count them against strict task success).
- `TRIPI_GRAMMAR_ERR_IMPOSSIBLE (-6)`: Unsatisfiable grammar at compile time, dead continuation after invalid bytes/premature EOS, or **0 permitted tokens** in the active vocabulary (`n_allowed == 0` in `tripi_grammar_compute_vocab_mask` / `tripi_grammar_allow_ctx_prepare`). When 0 tokens are permitted, `tripi_engine_sample_ex()` returns `-1` without mutating `rng_state`.
- `TRIPI_GRAMMAR_ERR_INVALID_STOP (-7)`: Returned by `tripi_grammar_validate_stops()` for NULL/empty/oversized stop strings or any stop combination that precludes all valid accepting derivations (e.g., stop `"}"` or `"\"id\""` on a JSON object requiring `"id"`, or stops `["true", "false"]` on a boolean schema).
- Other explicit negative codes: `INVALID_ARG`, `INVALID_SYNTAX`, `UNSUPPORTED`, `SCHEMA_CYCLE`, `CYCLE`, `BUDGET_EXCEEDED`, `DEPTH_EXCEEDED`, `STATE_LIMIT`, `OOM`.

### Mask-Before-Truncation Contract (E4 Integration)

`tripi_grammar_allow_token(int32_t token_id, void *user)` conforms directly to E4's `TriPiSamplerAllowFn` signature and executes at **Stage 1** inside `tripi_engine_sample_ex()`—strictly **before** `repeat_penalty`, `logit_bias`, `presence_penalty`/`frequency_penalty`, unit-temperature `logprobs` normalization, and stochastic truncation (`top_k`, `min_p`, `typical_p`, `top_p`).

Consequently:
- A lower-logit grammar-valid token is always preserved even when higher-logit disallowed tokens would otherwise fill `top_k` or `top_p`.
- Reported `logprob` and `top_logprobs` normalize exclusively over grammar-allowed tokens.
- When no constraint is configured (`opts->constraint_kind == TRIPI_CONSTRAINT_NONE`, `allow_fn == NULL`), generation takes the untouched legacy/unconstrained path with zero grammar allocations or callbacks.

---

## 5. Constrained Tool-Argument Mode & P2 Wiring

- **Direct tool-schema compilation:** `tripi_grammar_compile_json_schema_node()` compiles an already-parsed OpenAI function `parameters` `TriPiJson` schema object directly into a `TriPiGrammar` without re-serializing JSON.
- **Prompt-only fallback preservation:** Existing `tripi_tools_apply_response_format()` prompt guidance remains intact for non-strict requests. Strict schema, GBNF, regex, and constrained tool-argument enforcement are exposed explicitly through P2 (`TriPiReqOptions.constraint_kind`, `constraint_spec`, `constraint_strict`).
- **Capability & speculation gating (E3):** Requests carrying strict grammar masks set `TRIPI_HEAD_REASON_STRICT_MASK`, which forces full-vocabulary logits (`TRIPI_HEAD_ROUTE_FULL_LOGITS`), rejects incapable backends (e.g., FLUNG) before emitting headers, and bypasses incompatible speculative routes (`TRIPI_SPEC_BYPASS_STRICT_MASK`) until X2 verifies per-position speculative grammar snapshot/rollback.

---

## 6. Verification & CIX P1 3-Family Board Gate

### Portable Host Verification (ASan + UBSan + LSan + TSan + Fuzz)

- `make test-grammar-unit`: Runs `tests/host/test_grammar_unit.c` under both **ASan+UBSan+LSan** and **TSan**, verifying:
  - Fixed **200-prompt supported corpus** (120 JSON Schema + 40 GBNF + 40 Regex, including tool-argument schemas) across **3 distinct synthetic multi-family tokenizers** (Qwen-BPE, Llama-BPE, Gemma-SPM = **600 runs**) with partial UTF-8 fragments, boundary-spanning pieces, JSON escape splits, special tokens, and EOS. Every completed JSON output is independently parsed and validated via untouched `tripi_schema_validate()` + full subset & POSIX ERE checks (`600/600` valid, `0` truncated, `0` errors).
  - Exact bit-for-bit equivalence between sorted-bucket prefix-trie masking and single-token probing.
  - Impossible continuations (outside the 200-prompt corpus), recursive `$ref` cycles, strict unknown-keyword rejections, invalid stop combinations, compile/runtime resource limits, distinct `TRIPI_GRAMMAR_INCOMPLETE` on `max_tokens` exhaustion, X2 clone/rollback determinism + warm mask-cache hit, E4 mask-before-truncation logprob proof, 8-thread TSan concurrency, and disabled-path zero-overhead parity.
- `make test-fuzz-corpus` / `make fuzz-smoke`: Replays and fuzzes `tests/fuzz/fuzz_grammar.c` against `tests/fuzz/corpus/grammar/` under ASan+UBSan+LSan and clang libFuzzer.
- `make ci-crosscheck`: Cross-compiles `csrc/tripi_grammar.c` for AArch64 (`cortex-a720`) with `-Wall -Wextra -Werror`.

### CIX P1 (Sky1 / CD8180) 3-Family Board Verification Gate

**Board status:** `PENDING` (host sanitizer, TSan, fuzz, and AArch64 cross-compile gates completed; live CIX P1 board measurements are not yet recorded).

Before promoting strict constrained decoding defaults on CIX P1 hardware, execute the following gate on a trusted CIX P1 board (with `./scripts/perf_mode.sh on` and exit trap `./scripts/perf_mode.sh off`):

1. **Build & strict board suite:** `make -j8 WERROR=1`, `make strict-test` (zero skips/failures), `make sanitize WERROR=1`.
2. **3-family 200-prompt constrained accuracy gate:** Run the fixed 200-prompt supported corpus across at least **3 capable model families** (e.g., Qwen3.5 / SmolSwarm-9B, Gemma-4 E2B, and Qwen3-30B-A3B or Llama-3 family) wired via P2. Report completed valid count, `TRIPI_GRAMMAR_INCOMPLETE` truncations, and hard errors separately, counting truncations and errors against success. Confirm impossible-continuation prompts outside the 200-prompt corpus fail cleanly with `TRIPI_GRAMMAR_ERR_IMPOSSIBLE`.
3. **Speculation compatibility check:** Verify no incompatible speculative draft/verify route runs while a strict mask is active (`TRIPI_SPEC_BYPASS_STRICT_MASK` incremented cleanly).
4. **Disabled-path regression gate (`<= 3%`):** Run paired ABBA/BAAB comparisons (`./build/tripi-bench --paired-ab ... --blocks 2 --aa-blocks 3` / dual-binary alternation) with constraints disabled versus the pre-E5 baseline and verify median default decode throughput and TTFT regressions are **<= 3%**.
