# TriPi Generation Compatibility Matrix

This document defines the authoritative generation feature, parameter validation, and model-family capability matrix across all TriPi inference surfaces on CIX P1 (Sky1 / CD8180) systems and portable host builds.

The same capability and validation rules are enforced programmatically by `csrc/tripi_gen_compat.{h,c}`, `csrc/tripi_head_select.{h,c}`, `csrc/tripi_req_opts.{h,c}`, `csrc/tripi_grammar.{h,c}`, `csrc/tripi_sampler_ext.{h,c}`, and `csrc/tripi_prompt.{h,c}` so that an equivalent seeded request over identical prompt token IDs produces bit-identical tokens and log-probabilities across CLI, C ABI, OpenAI, and Ollama surfaces.

Programmatic inspection of this matrix is available via `tripi_gen_compat_matrix_json()`.

---

## 1. Surface Compatibility Matrix

| Feature | CLI (`tripi-cli`) | C ABI (`libtripi_engine.so` v1.3) | OpenAI (`/v1/chat/completions`, `/v1/completions`) | Ollama (`/api/chat`, `/api/generate`) |
| --- | --- | --- | --- | --- |
| Greedy / `temperature`, `top_k`, `top_p`, `repeat_penalty`, `seed` | Supported | Supported (`TriPiAbiGenParams`) | Supported | Supported (`options.*`) |
| `min_p`, `typical_p` | `--min-p`, `--typical-p` | Supported (`TriPiAbiGenOptions` v1.3) | Supported (`min_p`, `typical_p`) | Supported (`options.min_p`, `options.typical_p`) |
| `presence_penalty`, `frequency_penalty`, `penalty_window` | `--presence-penalty`, `--frequency-penalty`, `--penalty-window` | Supported (`TriPiAbiGenOptions` v1.3) | Supported (`presence_penalty`, `frequency_penalty`, `penalty_window`) | Supported (`options.presence_penalty`, `options.frequency_penalty`, `options.repeat_last_n` / `options.penalty_window`) |
| `logit_bias` (up to 300 unique in-vocab IDs in `[-100, 100]`) | `--logit-bias <id>:<val>` (repeatable) | Supported (`TriPiAbiLogitBias[]`) | Supported (`logit_bias: {"<id>": <num>}`) | Supported (`options.logit_bias`) |
| Exact `logprobs` & `top_logprobs` (`0..20`) | `--logprobs <n>` | Supported (`logprobs`, `top_logprobs`, `logprob_cb`) | Chat: `logprobs: bool`, `top_logprobs: 0..20`; Completions: `logprobs: 0..20` or `bool` | Supported (`logprobs`, `top_logprobs` at top level or in `options`) |
| X2 DRY (`dry_multiplier`, `dry_base`, `dry_allowed_length`) | `--dry-multiplier`, `--dry-base`, `--dry-allowed-length` | Internal `TriPiReqOptions` | Opt-in fields (`dry_multiplier`, `dry_base`, `dry_allowed_length`) | Opt-in fields (top level or `options.*`) |
| X2 XTC (`xtc_probability`, `xtc_threshold`) | `--xtc-probability`, `--xtc-threshold` | Internal `TriPiReqOptions` | Opt-in fields (`xtc_probability`, `xtc_threshold`) | Opt-in fields (top level or `options.*`) |
| X2 Mirostat v2 (`mirostat_mode=2`, `mirostat_tau`, `mirostat_eta`) | `--mirostat 0\|2`, `--mirostat-tau`, `--mirostat-eta` | Internal `TriPiReqOptions` | Opt-in fields (`mirostat_mode`/`mirostat`, `mirostat_tau`, `mirostat_eta`) | Opt-in fields (top level or `options.mirostat`/`options.mirostat_mode`, `options.mirostat_tau`, `options.mirostat_eta`) |
| Strict JSON Schema (`E5`) | `--json-schema <path\|json>` | Internal `TriPiReqOptions` | `response_format: {type: "json_schema", json_schema: {..., strict: true}}` | `format: { ...schema object... }` |
| Strict JSON Object (`E5`) | `--json-schema '{"type":"object"}'` | Internal `TriPiReqOptions` | `response_format: {type: "json_object"}` (strict unless `strict: false`) | `format: "json"` |
| Prompt-only JSON Schema (legacy compatibility) | N/A | N/A | `response_format: {type: "json_schema", json_schema: {...}}` with `strict` absent or `false` | N/A |
| Strict GBNF Grammar (`E5`) | `--grammar <path\|gbnf>` | Internal `TriPiReqOptions` | Opt-in `grammar` string | Opt-in `grammar` string |
| Strict Anchored Regex (`E5`) | `--regex <pattern>` | Internal `TriPiReqOptions` | Opt-in `regex` string | Opt-in `regex` string |
| Strict Constrained Tool Arguments (`P2`) | Via prompt/tools API | Via `tripi_prompt_build_tool_grammar_schema()` | `tools[].function.strict: true` with forced `tool_choice` or `tool_choice: "required"` | `tools[].function.strict: true` with forced `tool_choice` or `tool_choice: "required"` |
| Per-request Speculation Policies | `--mtp`, `--pld`, `--drafter`, `--eagle3-spec`, `--no-spec` | `TriPiAbiGenParams` | Opt-in `mtp_policy`, `pld_policy`, `drafter_policy`, `eagle3_policy` (`auto\|off\|on`) | Opt-in `mtp_policy`, `pld_policy`, `drafter_policy`, `eagle3_policy` (top level or `options`) |
| Speculative Prefill Policy (`T1`) | `--spec-prefill-policy off\|auto\|adaptive` | Internal `TriPiReqOptions` | Opt-in `spec_prefill_policy` (`off\|auto\|adaptive`) | Opt-in `spec_prefill_policy` (top level or `options`) |
| Embedded Jinja2 Templates (`P3`) | `--chat --template jinja` (`--jinja` deprecated compatibility alias) | Via `TriPiPromptRequest` | Via server `--template jinja` / `TriPiPromptRequest` | Via server `--template jinja` / `TriPiPromptRequest` |

---

## 2. Model Family Capability Matrix

Derived authoritatively from `tripi_head_select_query_caps()`:

| Family | Arch Profiles | Full Logits | Pre-Rank Transforms (`logit_bias`, penalties, `min_p`, `typical_p`, X2) | Strict Grammar / Schema / Regex Mask (`E5`) | Exact Logprobs (`0..20`) | Supported Speculation Routes (when assets present) | Native Continuous Batching |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dense` | Llama, Qwen2/3, Mistral, DeepSeek, Dense-27B | Yes | Yes | Yes | Yes | `pld` (optional) | Single-stream (`B=1`) unless backend ops enable batch |
| `moe` | Qwen3-MoE, Qwen3.5-MoE, Mixtral, ERNIE, ZAYA1.5, LFM3 | Yes | Yes | Yes | Yes | `mtp`, `pld`, `drafter`, `zaya_sf` | Yes (`B=1..8`) |
| `qwen4` | Qwen4 Hybrid GDN/MoE | Yes | Yes | Yes | Yes | `mtp`, `pld`, `drafter` | Yes (`B=1..8`) |
| `gptoss` | gpt-oss MXFP4 MoE | Yes | Yes | Yes | Yes | `eagle3`, `pld` | Single-stream (`B=1`) |
| `gemma4` | Gemma-4 Split-NPU / PLE | Yes (direct + cached identity) | Yes | Yes | Yes | `drafter`, `pld`, `spec_prefill` | Yes (`B=1..8`) |
| `pixellm` | PixelLM-10M Byte-Level | Yes (native 257-way) | Yes | Yes (composed with RFC-3629 UTF-8 FSM) | Yes | `pld` (native) | Yes (`B=1..64`) |
| `nemotron_h` | Nemotron-H Hybrid Mamba-2 / MoE | Yes | Yes | Yes | Yes | None (`plain` decode) | Single-stream (`B=1`) |
| `flung` | FLUNG-8B Block Diffusion | **No** (block denoiser) | **No** (rejected pre-headers HTTP 400) | **No** (rejected pre-headers HTTP 400) | **No** (rejected pre-headers HTTP 400) | None (forced speculation rejected HTTP 400) | Single-stream (`B=1`) |

### Pre-Header Rejection Guarantee

Incapable families (such as `flung`) reject unsupported parameters (`logit_bias`, `presence_penalty`, `frequency_penalty`, `min_p`, `typical_p`, `logprobs`, `dry_multiplier`, `xtc_probability`, `mirostat_mode`, strict `response_format`, `grammar`, `regex`, or forced unsupported speculation routes) **before** sending HTTP response headers or starting prefill, returning HTTP `400` with `type: "invalid_request_error"`, `code: "unsupported_parameter"`, and the exact offending `param` name.

Plain requests carrying only accepted no-op defaults (`logit_bias: {}`, `presence_penalty: 0`, `frequency_penalty: 0`, `min_p: 0`, `typical_p: 1.0`, `logprobs: false`) remain accepted on all families including `flung`.

---

## 3. Parameter Validation & Default Preservation Table

| Parameter | Valid Range / Type | Accepted Default (No-Op) | Rejection HTTP Status & Rule |
| --- | --- | --- | --- |
| `min_p` | finite float in `[0.0, 1.0]` | `0.0` | `400 invalid_value` outside `[0.0, 1.0]` or non-finite |
| `typical_p` | finite float in `(0.0, 1.0]` | `1.0` (canonicalized to `0.0`) | `400 invalid_value` if `<= 0.0` or `> 1.0` |
| `presence_penalty` | finite float in `[-2.0, 2.0]` | `0.0` | `400 invalid_value` outside `[-2.0, 2.0]` |
| `frequency_penalty` | finite float in `[-2.0, 2.0]` | `0.0` | `400 invalid_value` outside `[-2.0, 2.0]` |
| `penalty_window` / `repeat_last_n` | integer in `[0, 131072]` | `0` (legacy 64-token window; `>64` uses O(1) `TriPiPenaltyWindow`) | `400 invalid_value` if `< 0` or `> 131072` |
| `logit_bias` | JSON object `{ "<id>": <num> }`; `<= 300` unique in-vocab IDs; finite `[-100, 100]` | `{}` or `null` | `400 invalid_value` on non-object, `>300` entries, non-integer key, duplicate numeric ID (`"01"` + `"1"`), out-of-vocab ID, or value outside `[-100, 100]` |
| `logprobs` | Chat: boolean; Completions: boolean or integer `0..20` | `false` (chat), `0` / `false` (completions) | `400 invalid_value` on invalid type or integer outside `0..20` |
| `top_logprobs` | integer in `[0, 20]`, **requires `logprobs=true`** | `0` | `400 invalid_value` if outside `[0, 20]` or if `top_logprobs > 0` without `logprobs=true` |
| `dry_multiplier` | finite float `>= 0.0` | `0.0` (off) | `400 invalid_value` if `< 0.0` or non-finite |
| `dry_base` | `0.0` (default `1.75`) or finite float `>= 1.0` | `0.0` | `400 invalid_value` if in `(0.0, 1.0)` or `< 0.0` |
| `dry_allowed_length` | integer in `[0, 100000]` | `0` (default `2`) | `400 invalid_value` outside range |
| `xtc_probability` | finite float in `[0.0, 1.0]` | `0.0` (off) | `400 invalid_value` outside `[0.0, 1.0]`; mutually exclusive with `mirostat_mode != 0` |
| `xtc_threshold` | finite float in `[0.0, 0.5]` (`> 0.0` when `xtc_probability > 0`) | `0.1` when `xtc_probability > 0` | `400 invalid_value` if `> 0.5`, `< 0.0`, or `<= 0.0` with active XTC |
| `mirostat_mode` / `mirostat` | `0` (off) or `2` (Mirostat v2) | `0` (or auto-promoted to `2` when `tau`/`eta > 0` and mode omitted) | `400 invalid_value` for mode `1` or out-of-range; mutually exclusive with `xtc_probability > 0` |
| `mirostat_tau`, `mirostat_eta` | finite float `>= 0.0` | `tau=5.0`, `eta=0.1` when active | `400 invalid_value` if `< 0.0` or non-finite |
| `mtp_policy`, `pld_policy`, `drafter_policy`, `eagle3_policy` | `"auto"` \| `"off"` \| `"on"` | `"auto"` (or engine default) | `400 invalid_value` on unknown string; `400 unsupported_parameter` if forced `"on"` on unsupported family or missing asset |
| `spec_prefill_policy` | `"off"` \| `"auto"` \| `"adaptive"` | `"auto"` | `400 invalid_value` on unknown string |
| `response_format` | `text`, `json_object`, `json_schema` | `text` | `400 invalid_value` on invalid schema/strict flag; `400 invalid_grammar` if strict schema compilation fails; mutually exclusive with `grammar`/`regex` |
| `grammar`, `regex` | non-empty UTF-8 string (`<= 64 KiB`) | unset | `400 invalid_grammar` on compile failure or stop-sequence conflict; mutually exclusive with each other and strict `response_format` |

### Retained Unsupported OpenAI Rejections

The following OpenAI request fields are intentionally **not** enabled and continue to return HTTP `400 unsupported_parameter` naming the exact field:
- `n` when `n != 1`
- `modalities` (non-null; except `["text"]` where applicable — rejected unconditionally in compat parser)
- `audio` (non-null)
- `prediction` (non-null)
- `best_of` (non-null)
- `echo: true` (completions)
- non-empty `suffix` (completions)

---

## 4. Canonical Sampling, Logprobs & Constrained Decoding Contract

### 4.1 Transform & Mask Order

When enabled, every decode step applies transforms in canonical E4/E5/X2 order:
1. **Strict grammar allow mask (`E5`)** — masks disallowed vocabulary IDs to `-INF` **before** any truncation (`top_k`, `top_p`, `min_p`, `typical_p`, XTC, Mirostat).
2. **Repeat penalty** over `penalty_window` (default `64`; `>64` backed by request-local O(1) `TriPiPenaltyWindow`).
3. **Additive `logit_bias`** (canonical sorted by `token_id`).
4. **Additive `presence_penalty` and `frequency_penalty`** over `penalty_window`.
5. **X2 DRY** (when `dry_multiplier > 0`).
6. **Logprob computation** (when `logprobs=true`): unit-temperature log-softmax over the allowed post-mask, post-transform distribution **before** truncation (`top_k`/`top_p`/`min_p`/`typical_p`).
7. **Truncation & draw** (`top_k`, `min_p`, `typical_p`, `top_p`, XTC or Mirostat v2, and seeded SplitMix64 sampling).

Grammar state and penalty history advance **only** on committed tokens — never on rejected speculative drafts or stripped stop tokens.

### 4.2 OpenAI Logprobs JSON Alignment

`tripi_openai_logprobs_format_nonstream()` and `tripi_openai_logprobs_format_stream_chunk()` emit OpenAI-compatible JSON:
- Non-streaming: `choices[].logprobs = {"content": [{"token": ..., "logprob": ..., "bytes": [...], "top_logprobs": [...]}]}`
- Streaming chunk delta: `choices[].logprobs = {"content": [...]}` (or `null` when a chunk emits no logprob entries)
- `bytes[]` always contains the exact raw unsigned byte values (`0..255`) contributed by that token, even when a multi-byte UTF-8 character (`€`, `😀`, etc.) spans multiple tokens; concatenating `bytes[]` across all emitted entries reproduces the exact stop-stripped UTF-8 output byte-for-byte.
- `token` is always RFC-8259 valid UTF-8 (substituting U+FFFD `"\uFFFD"` for lone incomplete UTF-8 lead/continuation fragments while preserving the exact raw byte in `bytes[]`).
- Matched stop sequences and EOS tokens are excluded from both output text and emitted `logprobs`.

### 4.3 Grammar Exhaustion (`finish_reason: "incomplete"`)

When strict grammar/JSON Schema/Regex generation reaches `max_tokens` or context exhaustion (or hits a stop string) before reaching an accepting EOS grammar state, `tripi_generate.c` reports `finish_reason = "incomplete"` (`TRIPI_FINISH_GRAMMAR_INCOMPLETE`) rather than `"length"` or `"stop"`, and `tripi_gen_compat_finish_reason_str()` preserves `"incomplete"` distinctly on all protocol surfaces.

### 4.4 Speculation Interaction & H3 Metrics

- By default, E3 capability-first speculation gating (`tripi_spec_gate_caps()`) bypasses speculation to exact plain decode whenever strict grammar masking, logprobs, pre-rank transforms, or stochastic sampling cannot be verified losslessly by the active drafter, and records the bypass reason cleanly.
- Opt-in tentative-snapshot speculative verification (`TRIPI_SPEC_VERIFY_EX=1`) routes verify-capable backends through X2 `tripi_spec_verify_ex()` with per-position `TriPiPenaltyWindow` O(1) snapshots and E5 `TriPiGrammarState` clone/rollback hooks, preserving bit-identical tokens, logprobs, and RNG states against plain M=1 execution.
- Exact sparse top-k acceleration (`tripi_sampler_sparse_topk_exact()`) activates automatically on hidden-row families when all active transforms are provably non-positive and falls back losslessly to full-vocab scan whenever the dominance bound does not hold.
- `tripi_gen_compat_record_h3_metrics()` forwards speculation bypass counts to H3 `tripi_speculation_bypass_total` and attaches `gen.spec_bypass_reason`, `gen.fallback_plain_steps`, `gen.fallback_plain_ms`, `gen.grammar_compile_ms`, `gen.grammar_mask_ms`, `gen.grammar_mask_calls`, and `gen.grammar_mask_cache` attributes to per-request OTLP spans.

---

## 5. Chat Template Modes (`--template jinja` vs `--jinja`)

- **Default (unchanged):** Built-in C templates (`chatml`, `qwen35`, `qwen4`, `gemma4`, `llama3`, `harmony`, etc.) remain the default for every model.
- **Explicit `--template jinja`:** Activates the embedded sandboxed Pure-C Jinja2 interpreter (`csrc/tripi_jinja.{h,c}`) using the raw GGUF `tokenizer.chat_template` string preserved by `tripi_prompt_model_ctx_from_info()`.
  - Missing `tokenizer.chat_template` or unsupported Jinja dialects fail clearly with an actionable error before inference.
  - Template source + rendering options (`enable_thinking`, `tools`, `tool_choice`, `bos_token`, `eos_token`, timestamp, `chat_template_kwargs`) are digested into `prep.renderer_digest` (`"jinja:<32-hex>"`) and incorporated into E2 v2 prefix-cache keys so cache entries never collide across template or option changes.
  - Multimodal messages are explicitly checked: templates that only handle string `message.content` fail cleanly with `TRIPI_JINJA_ERR_MULTIMODAL_UNSUPPORTED`, while multimodal-aware templates preserve media placeholders for embedding splicing.
- **Deprecated `--jinja`:** Preserves existing built-in template behavior without breaking legacy scripts and emits a deprecation notice directing users to `--template jinja`.

---

## 6. Server Integration Notes (Wave 7 Wiring)

`csrc/tripi_gen_compat.{h,c}` is designed to be linked directly into `tripi-server` alongside `tripi-cli` with zero changes to the generation core:
1. Replace inline OpenAI/Ollama unsupported-parameter checks with `tripi_gen_compat_parse_openai()` / `tripi_gen_compat_parse_ollama()` before writing HTTP headers; on `-1`, send `err.http_status` with `{error: {type, code, param, message}}`.
2. Attach `TriPiOpenAiLogprobsBuf` via `res.opts.logprob_sink = tripi_openai_logprobs_sink_cb` when `res.opts.logprobs` is true, and format responses with `tripi_openai_logprobs_format_nonstream()` or `tripi_openai_logprobs_format_stream_slice()`.
3. Normalize `finish_reason` with `tripi_gen_compat_finish_reason_str()` so `"incomplete"` propagates cleanly.
4. Forward fallback/mask telemetry via `tripi_gen_compat_record_h3_metrics(&metrics, &guard, &obs)`.
5. Optionally expose `tripi_gen_compat_matrix_json()` on `/props` or capability introspection routes.
6. For continuous multi-slot batching (`csrc/tripi_scheduler.c`), upgrade `sample_row_from_h()` from legacy `tripi_engine_sample()` to `tripi_engine_sample_ex()` + E5/X2/logprobs (or route requests requesting `min_p`, `typical_p`, `logprobs`, strict grammar, or X2 samplers through the single-stream `tripi_generate.c` path) so batched requests preserve 100% parity with single-stream generation.
