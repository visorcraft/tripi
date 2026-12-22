# TriPi Chat Templates & Bounded Jinja2 Dialect (`tripi-jinja-v1`)

[TriPi Documentation](README.md)

This guide specifies TriPi's embedded HuggingFace Transformers chat-template interpreter (`csrc/tripi_jinja.{h,c}`), the strictly bounded `tripi-jinja-v1` dialect, the inventory of verified real-world model templates, security and resource limits, multimodal rendering rules, prefix-cache digesting, and the `--template jinja` vs `--jinja` migration plan.

---

## 1. Design Principles

1. **Built-in renderers remain the default.** Existing CLI, OpenAI `/v1/*`, and Ollama `/api/*` defaults are unchanged. Embedded Jinja2 template execution is an **explicit opt-in** (`--template jinja`).
2. **Raw template source stays distinct from detected template ID.** `TriPiJinjaTemplateSource` stores the raw GGUF `tokenizer.chat_template` (or HuggingFace `tokenizer_config.json` `chat_template`) verbatim alongside — and separate from — the built-in `detected_name` (such as `"qwen35"`, `"llama3"`, `"gemma4"`).
3. **Fail closed on missing or unsupported templates.** Requesting `--template jinja` on a model without an embedded template returns `TRIPI_JINJA_ERR_MISSING_TEMPLATE`. Requesting unsupported Jinja2 syntax returns `TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX` at compile time rather than silently falling back or partially executing.
4. **Zero I/O, zero ambient state, zero `abort()`/`exit()`.** `tripi_jinja.c` performs no filesystem, environment, clock, socket, or subprocess operations. Time formatting (`strftime_now`) requires an explicitly injected deterministic UTC timestamp.

---

## 2. Validated HuggingFace Transformers Dialect (`tripi-jinja-v1`)

The interpreter pins HuggingFace Transformers' `ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)` semantics (verified byte-for-byte against `jinja2 3.1.6`).

### 2.1 Delimiters & Whitespace Control

| Feature | Behavior |
| :--- | :--- |
| Expression tag | `{{ expr }}`, with explicit whitespace stripping `{{-` / `-}}` |
| Statement tag | `{% stmt %}`, with `{%-` / `-%}` and `{%+` (disable `lstrip_blocks` for that tag) |
| Comment tag | `{# comment #}`, with `{#-` / `-#}` and `{#+` |
| `lstrip_blocks=True` | Strips leading spaces/tabs before a statement or comment tag that begins a line |
| `trim_blocks=True` | Strips one immediately following `\n` after a statement or comment tag |
| `keep_trailing_newline=False` | Normalizes `\r\n` / `\r` to `\n` and strips one single trailing `\n` from the source |

### 2.2 Statements & Scoping

- **Conditionals:** `{% if cond %} ... {% elif cond %} ... {% else %} ... {% endif %}` (shares enclosing scope, matching Jinja2).
- **Loops:** `{% for x in expr %} ... {% else %} ... {% endfor %}`, 2-variable tuple unpacking `{% for k, v in dict.items() %}`, optional filter `{% for x in expr if cond %}`, and loop controls `{% break %}` / `{% continue %}` (child scope per iteration).
  - Supported `loop` attributes: `loop.index`, `loop.index0`, `loop.revindex`, `loop.revindex0`, `loop.first`, `loop.last`, `loop.length`, `loop.previtem`, `loop.nextitem`.
- **Assignments:** `{% set name = expr %}`, mutable namespace mutation `{% set ns.attr = expr %}` (with `namespace(...)`), and block capture `{% set name %}...{% endset %}`.
- **Macros (bounded, non-recursive):** `{% macro name(a, b='default') %}...{% endmacro %}` supporting positional and keyword arguments. Direct or indirect macro recursion is detected immediately at runtime and rejected with `TRIPI_JINJA_ERR_DEPTH_EXCEEDED`.

### 2.3 Expressions & Operators

- **Literals:** single/double-quoted strings (with Python escapes `\\`, `\'`, `\"`, `\n`, `\r`, `\t`, `\b`, `\f`, `\0`, `\xHH`, `\uHHHH`, `\UHHHHHHHH`, and adjacent string literal concatenation), 64-bit signed integers, finite doubles, `true`/`True`, `false`/`False`, `none`/`None`, lists `[...]`, tuples `(...)`, dicts `{...}`.
- **Arithmetic & string ops:** `+`, `-`, `*` (including bounded string repetition), `/`, `//` (Python floor division toward $-\infty$), `%` (Python floor modulo), `~` (string concatenation), unary `+`/`-`. Overflow and divide-by-zero return `TRIPI_JINJA_ERR_RUNTIME` cleanly.
- **Comparisons & logic:** `==`, `!=`, `<`, `<=`, `>`, `>=` (including chained comparisons), `in`, `not in`, `and`, `or` (Python value short-circuit), `not`, ternary `a if cond else b`.
- **Access & slicing:** `.attr` lookup, `x[i]` subscript (negative index aware), and UTF-8 codepoint slicing `x[a:b]` / `x[a:b:step]` (including negative step `[::-1]`).

### 2.4 Allowlisted Tests (`is [not] <test>`)

Compile-time validated:
`defined`, `undefined`, `none`, `string`, `mapping`, `iterable`, `sequence`, `boolean`, `number`, `integer`, `float`, `true`, `false`, `odd`, `even`, `divisibleby`, `equalto`, `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `in`, `startingwith`, `endingwith`.

### 2.5 Allowlisted Filters (`| <filter>`)

Compile-time validated:
- **`tojson(ensure_ascii=False, indent=None, separators=None, sort_keys=False)`**: Matches HuggingFace Transformers `chat_template_utils.tojson` (`ensure_ascii=False` preserves UTF-8 without HTML-escaping `<>&'`; default separators `(", ", ": ")` without indent and `(",", ": ")` with indent; compact `[]`/`{}` even under `indent`; lowercase `\uXXXX` and UTF-16 surrogate pairs when `ensure_ascii=True`).
- **String & formatting:** `trim`, `strip`, `lower`, `upper`, `title`, `capitalize`, `replace`, `join`, `string`, `safe`.
- **Numeric & boolean:** `int`, `float`, `bool`, `abs`, `length` / `count`.
- **Fallback & collections:** `default` / `d` (with optional `boolean=True`), `selectattr`, `rejectattr`, `list`, `first`, `last`, `reverse`, `items`, `sort`, `map(attribute=...)`.

### 2.6 Allowlisted Methods & Global Functions

- **String methods:** `.strip()`, `.lstrip()`, `.rstrip()`, `.startswith()` (string or tuple of strings), `.endswith()` (string or tuple of strings), `.split()`, `.rsplit()`, `.replace()`, `.lower()`, `.upper()`, `.title()`, `.capitalize()`, `.find()`, `.join()`.
- **Dict / mapping methods:** `.get()`, `.items()`, `.keys()`, `.values()`.
- **Global functions:** `namespace(...)`, `dict(...)`, `range(...)` (capped by `max_loop_iters`), `raise_exception(msg)` (returns `TRIPI_JINJA_ERR_TEMPLATE_EXCEPTION`), and `strftime_now(fmt)` (pure-C deterministic UTC calendar formatter using `TriPiJinjaContext.unix_timestamp_utc`).

### 2.7 Explicitly Rejected Constructs

Rejected at compile time with `TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX`:
- Template loading / inheritance / side-effect tags: `include`, `extends`, `import`, `from`, `block`, `call`, `with`, `filter`, `autoescape`, `do`, `raw`, `trans`, `debug`.
- Python sandbox escape vectors: any dunder identifier or attribute (`__*`, such as `.__class__`, `.__mro__`, `.__globals__`, `.__subclasses__`).
- Dynamic/unvalidated calls: `open`, `eval`, `exec`, `lipsum`, `cycler`, `joiner`, indirect calls, mutating list/dict methods (`.append()`, `.pop()`, `.update()`, `.clear()`), unknown filters (e.g. `attr`, `xmlattr`), unknown tests (e.g. `callable`), list comprehensions, `*args`/`**kwargs`, `**` exponentiation, and `for ... recursive`.

---

## 3. Real Model Template Inventory

### 3.1 Verified Embedded Dialects (Byte-for-Byte Golden Parity)

All six HuggingFace Transformers chat-template dialects below are verified byte-for-byte against golden outputs produced by Python `jinja2 3.1.6` (`ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)`) in `tests/host/fixtures/jinja/` and `tests/host/test_jinja_unit.c`:

| # | Dialect / Model Family | Fixture(s) | Key Dialect Constructs Exercised |
| :-: | :--- | :--- | :--- |
| 1 | **Qwen2.5 / Qwen3** (ChatML + JSON tools) | `01_qwen25_chatml_tools`, `02_qwen25_chatml_no_tools` | `tojson`, `loop.index0`/`loop.last`, `messages[i±1]`, `tool_calls`, grouped `<tool_response>`, `{%-`/`-%}` |
| 2 | **Qwen3.5 / Qwen4** (Thinking + XML tools + VL) | `03_qwen35_thinking_xml_tools`, `04_qwen35_thinking_off_multimodal` | `namespace`, `messages[::-1]`, `{% break %}`, `enable_thinking is false`, `reasoning_content`, `</think>` split, `arguments \| items`, `<function=><parameter=>`, multimodal macro |
| 3 | **Llama-3.1 / 3.3** (Instruct + date + tools) | `05_llama31_instruct_tools`, `06_llama31_plain_chat` | `bos_token`, `strftime_now("%d %b %Y")`, `tojson(indent=4)`, slicing `messages[1:]`, `ipython` tool results, `{{-`/`-}}` |
| 4 | **Gemma-3 / Gemma-4** (Turns + system folding + VL) | `07_gemma3_gemma4_turns` | System-to-first-user folding, `assistant`->`model`, `loop.index0 % 2` alternation guard via `raise_exception`, `<start_of_image>` multimodal parts, `enable_thinking` |
| 5 | **Mistral / DeepSeek** (Tool calls + macros) | `08_mistral_deepseek_tools` | `selectattr`/`rejectattr`, `namespace`, `loop.previtem`/`loop.nextitem`/`loop.first`/`loop.last`, `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[TOOL_RESULTS]`, non-recursive `{% macro %}` |
| 6 | **SmolLM / ChatML-default** | `09_smollm_chatml_default_sys`, `10_smollm_empty_messages_else` | Default system prompt injection, `for ... else`, `default('') \| trim`, `trim_blocks`/`lstrip_blocks` without `-` markers |

### 3.2 Families Retaining Specialized Built-in Renderers

Models whose native prompt serialization is non-Jinja or coupled to specialized non-chat tokenization/conditioning keep their dedicated built-in paths when `--template` is not `jinja`:
- **PixelLM** (raw UTF-8 byte-identity prompt framing)
- **FLUNG** (specialized flow-matching framing)
- **GPT-OSS Harmony** / **Muse-Glimmer** (`--template harmony` / `--template muse-glimmer`, specialized channel/ATEM tool formats)
- **Anima / Ideogram4** (text-to-image diffusion pipelines, not chat templates)

If a candidate model embeds a `tokenizer.chat_template` that uses an unsupported Jinja2 construct (for example, a custom Python regex filter or recursive macro), `tripi_jinja_compile()` rejects it with `TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX` and the exact line/column/construct name; users retain the built-in template until that construct is evaluated and explicitly added.

---

## 4. Structured Context Inputs & Tool Argument Parsing

`TriPiJinjaContext` accepts either an OpenAI/HF `TriPiJson` messages array (`messages_json`) or a C `TriPiJinjaMessage` array (`messages`, `n_messages`), plus:

- **`messages`**: `role`, `content` (string, `null`, or multimodal part array), `tool_calls`, `tool_call_id`, `name`, `reasoning_content` (and extra message fields when provided via JSON).
  - **Tool-call argument parsing (`parse_tool_call_arguments = true` default):** OpenAI-style JSON-encoded strings in `tool_call.function.arguments` (or `tool_call.arguments`) are parsed into structured dicts before rendering so both `arguments | items` and `arguments | tojson` match HuggingFace Transformers. Pre-parsed JSON objects are preserved directly. Set `strict_tool_call_arguments = true` to reject malformed JSON strings with `TRIPI_JINJA_ERR_INVALID_ARG` (default `false` preserves the raw string).
- **`tools` & `tool_choice`**: Passed through as structured lists/dicts/strings.
- **`add_generation_prompt`**: Boolean (default `true`).
- **`bos_token` & `eos_token`**: Strings (undefined when `NULL`).
- **`enable_thinking`**: Tri-state (`-1` undefined, `0` `false`, `1` `true`) so templates checking `enable_thinking is defined and enable_thinking is false` behave identically to Transformers.
- **Deterministic time (`has_timestamp`, `unix_timestamp_utc`)**: Supplied explicitly for `strftime_now(fmt)`. Calling `strftime_now()` without `has_timestamp = true` fails with `TRIPI_JINJA_ERR_RUNTIME` rather than reading the wall clock.
- **`extra_vars_json`**: Optional JSON object of additional `chat_template_kwargs` (dunder keys and `messages` override are ignored).

---

## 5. Multimodal Rendering Rules

TriPi never silently serializes a multimodal content part array as raw Python dict repr (`[{'type': 'image', ...}]`) and never silently drops media parts:

1. **Multimodal-aware templates** (e.g. Qwen3.5, Gemma-3/4) branch on `message.content is string` vs `is iterable`, iterate the part list, and emit the model's vision placeholders (`<|vision_start|><|image_pad|><|vision_end|>`, `<start_of_image>`, etc.) plus text parts. `TriPiJinjaRenderResult.stats` reports `multimodal_parts_seen` and `multimodal_parts_rendered`.
2. **String-only templates** fail explicitly with `TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED` whenever a multimodal content part list:
   - is passed to a string method (`.strip()`, `.split()`, `.replace()`, etc.) or string filter (`| trim`, `| lower`, etc.),
   - is concatenated with a string via `+` or `~`,
   - is interpolated directly via `{{ message.content }}`, or
   - contains non-text media (`image`, `image_url`, `video`, `audio`) that the template silently ignores without iterating or indexing.

Callers (such as `tripi-server` / `tripi-cli`) surface `TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED` as an explicit client/capability error rather than silently splicing or dropping media.

---

## 6. Security & Resource Bounds

Every compile and execute phase runs inside a tracked memory pool (`JPool`) that enforces hard byte budgets and guarantees zero leaks on every error path.

### 6.1 Default Limits (`TriPiJinjaLimits`)

| Limit Field | Default | Enforced At | Error On Exceed |
| :--- | :---: | :--- | :--- |
| `max_source_bytes` | `128 KiB` | Compile | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |
| `max_ast_nodes` | `8,192` | Compile | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |
| `max_compile_mem_bytes` | `2 MiB` | Compile | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |
| `max_exec_mem_bytes` | `8 MiB` | Execute | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |
| `max_ops` | `200,000` | Execute | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |
| `max_loop_iters` | `10,000` | Execute (`for` / `range`) | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |
| `max_nesting_depth` | `32` | Compile & Execute + macro calls | `TRIPI_JINJA_ERR_DEPTH_EXCEEDED` |
| `max_output_bytes` | `1 MiB` | Execute | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |
| `max_macros` | `32` | Compile | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |
| `max_string_bytes` | `512 KiB` | Compile & Execute (`*`, `+`, `~`, `tojson`) | `TRIPI_JINJA_ERR_BUDGET_EXCEEDED` |

### 6.2 Structured Status Codes (`TriPiJinjaStatus`)

- `TRIPI_JINJA_OK`
- `TRIPI_JINJA_ERR_INVALID_ARG`
- `TRIPI_JINJA_ERR_MISSING_TEMPLATE`
- `TRIPI_JINJA_ERR_SYNTAX`
- `TRIPI_JINJA_ERR_UNSUPPORTED_SYNTAX`
- `TRIPI_JINJA_ERR_DEPTH_EXCEEDED`
- `TRIPI_JINJA_ERR_BUDGET_EXCEEDED`
- `TRIPI_JINJA_ERR_RUNTIME`
- `TRIPI_JINJA_ERR_TEMPLATE_EXCEPTION`
- `TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED`
- `TRIPI_JINJA_ERR_OOM`

---

## 7. Prefix-Cache Identity Digest (E2 v2)

`tripi_jinja_compute_digest()` computes a domain-separated, length-prefixed SHA-256 hex digest over:

1. Domain tag `"TRIPI_JINJA_CACHE_DIGEST"` and dialect version `TRIPI_JINJA_DIALECT_VERSION` (`"tripi-jinja-v1"`)
2. Canonical LF-normalized template source (with `keep_trailing_newline=False` normalization so CRLF/LF copies share cache keys)
3. `bos_token` and `eos_token` (distinguishing absent vs empty)
4. `enable_thinking` (tri-state) and `add_generation_prompt`
5. Canonical serialization of `tools_json`, `tool_choice_json`, and `extra_vars_json` (preserving dict key order because `tojson` preserves key order by default)
6. Deterministic UTC timestamp **when** `include_timestamp=true` or the template references `strftime_now` (so date-dependent templates like Llama-3.1 invalidate cleanly on date change while date-independent templates keep stable prefix-cache keys)

The optional `out_renderer_id` output formats `"jinja:<first-32-hex>"`, fitting directly inside `TriPiPromptPrepared.renderer_digest[96]` and `TriPiReqOptions.renderer_digest` for E2 v2 `compute_ctx_key` / `compute_prefix_key`.

---

## 8. Migration Plan: `--template jinja` vs Deprecated `--jinja`

`tripi_jinja_resolve_template_mode()` implements the staged migration required by P3 so existing `llama-server`-style launch scripts do not break unexpectedly:

| Invocation | Resolved Mode | Behavior |
| :--- | :--- | :--- |
| *(no flags)* | `TRIPI_TEMPLATE_MODE_BUILTIN` | Auto-detected built-in renderer (unchanged default). |
| `--template <name>` (`qwen35`, `llama3`, ...) | `TRIPI_TEMPLATE_MODE_BUILTIN` | Explicit built-in renderer. |
| `--jinja` *(legacy flag alone)* | `TRIPI_TEMPLATE_MODE_BUILTIN` | Preserves built-in rendering for drop-in compatibility and emits a deprecation notice directing users to `--template jinja`. |
| `--template jinja` | `TRIPI_TEMPLATE_MODE_JINJA` | Enables the validated embedded Jinja2 interpreter. Fails with `TRIPI_JINJA_ERR_MISSING_TEMPLATE` if no embedded template source is present. |
| `--template jinja --jinja` | `TRIPI_TEMPLATE_MODE_JINJA` | Enables embedded Jinja2 and emits a notice that `--jinja` is redundant/deprecated. |

**Future migration step:** Only after embedded templates across the supported model fleet are verified on CIX P1 hardware will `--jinja` be turned into a documented alias for `--template jinja` in a subsequent release note.

---

## 9. Verification & Fuzzing

- **Host unit & parity suite (ASan + UBSan + LSan):**
  ```bash
  make test-jinja-unit
  ```
- **Parser & evaluator fuzzing (`tests/fuzz/fuzz_jinja.c`, corpus in `tests/fuzz/corpus/jinja/`):**
  ```bash
  FUZZ_TARGETS=jinja bash tests/fuzz/run_fuzz_corpus.sh
  FUZZ_TARGETS=jinja bash tests/fuzz/run_fuzz_smoke.sh
  ```
- **AArch64 (Cortex-A720) cross-compilation check:**
  ```bash
  zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
      -Wall -Wextra -Werror -Wno-unused-function -I csrc \
      -c csrc/tripi_jinja.c -o /tmp/chk_tripi_jinja.o
  ```
