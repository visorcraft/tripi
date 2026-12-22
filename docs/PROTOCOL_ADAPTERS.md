# TriPi Protocol Adapters Specification

This document specifies TriPi's server-side wire protocol adapters for CIX P1 (Sky1 / CD8180) deployments:

1. **OpenAI Responses API** (`P5` stateless + `P6` opt-in tenant-owned continuation store) — `csrc/tripi_responses.{h,c}`, `csrc/tripi_response_store.{h,c}`
2. **Anthropic Messages & Token Counting API** (`P7`, pinned `2023-06-01` contract) — `csrc/tripi_anthropic.{h,c}`
3. **Gemini v1beta REST Adapter** (`P8`, pinned REST + SSE contract) — `csrc/tripi_gemini.{h,c}`

All adapters are **server-only** C11 modules (zero additions to `libtripi_engine.map`, zero `abort()`/`exit()` in library code) built over TriPi's shared runtime services:

- **Shared prompt preparation & counting (`P1`, `csrc/tripi_prompt.{h,c}`):** Every adapter lowers protocol-native requests into the same immutable `TriPiPromptRequest` -> `tripi_prompt_prepare()` / `tripi_prompt_count_only()` pipeline, decoupled tool-call parser (`--tool-parser`), split-prefix verification, and protocol-neutral `TriPiPromptExecOps` lifecycle.
- **Strict HTTP transport (`H1`/`H5`, `csrc/tripi_server_http.{h,c}`):** Pre-body header validation, bounded header/body ceilings, `X-Request-ID` propagation, `headers_sent` guard (never emitting a second HTTP response after stream headers commit), non-blocking backpressured SSE pumps, and clean client-disconnect cancellation.
- **Scoped authentication & tenant isolation (`H2`, `csrc/tripi_auth.{h,c}`):** Constant-time SHA-256 credential matching across all 64 key slots, credential conflict rejection, shared per-tenant RPM/TPM/concurrency quotas, and strict zero-plaintext retention.

---

## 1. Cross-Adapter Contract Summary

| Dimension | OpenAI Responses (`P5`/`P6`) | Anthropic Messages (`P7`) | Gemini v1beta (`P8`) |
|---|---|---|---|
| **Endpoints** | `POST /v1/responses`<br>`GET /v1/responses/{id}` (P6)<br>`DELETE /v1/responses/{id}` (P6) | `POST /v1/messages`<br>`POST /v1/messages/count_tokens` | `POST /v1beta/models/{model}:generateContent`<br>`POST /v1beta/models/{model}:streamGenerateContent`<br>`POST /v1beta/models/{model}:countTokens` |
| **Pinned contract** | OpenAI Responses v1 JSON + SSE | `anthropic-version: 2023-06-01` (required header) | Gemini `v1beta` REST (`?alt=sse` on stream) |
| **Auth headers** | `Authorization: Bearer` or `X-API-Key` | `x-api-key` or `Authorization: Bearer` (normalized; conflicts rejected 400) | `x-goog-api-key` or `Authorization: Bearer` (normalized; conflicts rejected 400; **URL `?key=` strictly rejected 400**) |
| **Token counting** | N/A (see `/tokenize` in P4) | `POST /v1/messages/count_tokens` -> `{"input_tokens": N}` | `POST /v1beta/models/{model}:countTokens` -> `{"totalTokens": N}` |
| **Prompt count parity** | Shared P1 `n_prompt` | `usage.input_tokens + usage.cache_read_input_tokens == count_tokens.input_tokens` | `usageMetadata.promptTokenCount == countTokens.totalTokens` |
| **Cached-token rule** | `input_tokens` (total), `input_tokens_details.cached_tokens` (subset); `total_tokens = input_tokens + output_tokens` | `input_tokens` = **uncached** input tokens; `cache_read_input_tokens` = cached tokens; never double-counted | `promptTokenCount` = total prompt tokens; `cachedContentTokenCount` = subset `<= promptTokenCount`; `totalTokenCount = promptTokenCount + candidatesTokenCount` |
| **Error envelope** | `{"error":{"message":...,"type":...,"param":...,"code":...}}` | `{"type":"error","error":{"type":"...","message":"..."}}` | `{"error":{"code":<int>,"message":"...","status":"<RPC_STATUS>"}}` |
| **Streaming framing** | SSE (`event:` + `data:`) | SSE (`event:` + `data:`) | SSE (`data: <GenerateContentResponse>\n\n`) |
| **Default persistence** | Stateless (`store` opt-in via `--responses-store-dir`) | Stateless | Stateless |

---

## 2. OpenAI Responses Adapter (`P5` / `P6`)

Full details live in `docs/RESPONSES_API.md`. Key pinned behaviors summarized for cross-protocol comparison:

- **Stateless path (`P5`):** Accepts `model`, `input` (string or array of message / `function_call` / `function_call_output` / `reasoning` items), `instructions`, `tools`, `tool_choice`, `parallel_tool_calls`, `max_output_tokens`, `temperature`, `top_p`, `stream`, `reasoning`, `text.format`, and `metadata`. Emits stable IDs (`resp_<hex>`, `msg_<hex>`, `rs_<hex>`, `fc_<hex>`, `call_<hex>`), consistent `output[]`, and strictly ordered Responses SSE events (`response.created` -> `response.in_progress` -> `response.output_item.added` -> `response.content_part.added` -> delta/done events -> `response.completed` / `response.incomplete` / `response.failed` / `response.cancelled`).
- **Opt-in continuation store (`P6`):** Disabled by default (`--responses-store-dir` unset). When enabled, honors per-request `store: false` opt-out, binds opaque response IDs to `(tenant_id, model_id, config_digest, parent_response_id, created_at, expires_at)`, enforces TTL and per-tenant/global byte quotas with crash-consistent atomic persistence, returns `404` on cross-tenant lookups without leaking ID existence, and reconstructs canonical conversation history for P1 exact split-prefix checkpoint reuse without duplicating tool results or persisting hidden reasoning / injected private recall as user text.
- **Explicit rejections (400):** `background: true`, unsupported `truncation` modes, hosted built-in tools (`file_search`, `web_search`, `code_interpreter`), remote media URLs (until `D6`), and `previous_response_id` when continuation storage is disabled.

---

## 3. Anthropic Messages & Counting Adapter (`P7`)

Implemented in `csrc/tripi_anthropic.{h,c}` over P1 (`tripi_prompt_prepare`, `tripi_prompt_count_only`, `tripi_prompt_exec_*`).

### 3.1 Pinned HTTP Headers & Credential Normalization

| Header | Requirement | Behavior |
|---|---|---|
| `anthropic-version` | **Required** on `/v1/messages` and `/v1/messages/count_tokens` | Must equal exact pinned value `2023-06-01`. Missing, duplicate, empty, or unsupported version returns HTTP `400` with `{"type":"error","error":{"type":"invalid_request_error","message":"..."}}`. |
| `anthropic-beta` | Optional; **rejected if non-empty** | Any beta flag (e.g., `pdfs-2024-09-25`, `interleaved-thinking-2025-05-14`, `prompt-caching-2024-07-31`, `computer-use-*`) or empty header is rejected pre-dispatch with `400 invalid_request_error` naming the unsupported feature. |
| `x-api-key` / `Authorization` | Required when `TriPiAuth` is active | Normalized identically to H2 SHA-256 digests. Duplicate headers or conflicting `x-api-key` vs `Authorization: Bearer` tokens are rejected pre-dispatch with `400 invalid_request_error`. Missing or invalid credentials return `401 authentication_error`. |
| `X-Request-ID` | Optional | Validated `[A-Za-z0-9._-]{1,64}` or server-generated; echoed on all final responses. |

### 3.2 Request Translation & Pre-Dispatch Validation

| Field | Supported | Pre-Dispatch Rejection (`400 invalid_request_error`) |
|---|---|---|
| `model` | Required non-empty string | Missing, non-string, embedded NUL, or unknown model (`404 not_found_error`) |
| `max_tokens` | Required positive exact integer `[1, 1048576]` on `/v1/messages`; optional on `/v1/messages/count_tokens` | Missing on `/v1/messages`, `<= 0`, fractional/float, non-number |
| `system` | String OR array of `{"type":"text","text":"...","cache_control"?:{"type":"ephemeral"}}` blocks | Non-text blocks (`document`, `image`), non-ephemeral `cache_control`, `cache_control.ttl` |
| `messages[]` | Alternating `user`/`assistant` messages (first must be `user`); string or content block array:<br>• `text`<br>• `image` (`source.type == "base64"`, `media_type` in `image/png`, `image/jpeg`, `image/gif`, `image/bmp`, valid bounded base64 -> `data:<mime>;base64,<data>`)<br>• `tool_use` (assistant: `id`, `name`, JSON object `input`)<br>• `tool_result` (user: `tool_use_id`, optional `is_error`, string or text/base64-image block array)<br>• Trailing plain-text `assistant` message lowered to P1 `assistant_prefill` | • `document` blocks (rejected until `D7`)<br>• Remote image sources `source.type == "url"` or `"file"` (rejected until `D6`)<br>• Unsupported image MIME types (e.g., `image/webp`) or corrupt base64<br>• `thinking` blocks (especially with `signature`) and `redacted_thinking` blocks<br>• `tool_use` in `user` or `tool_result` in `assistant`<br>• Unknown roles (`system`, `tool`) inside `messages[]` |
| `tools[]` | Custom function tools: `{"name", "description"?, "input_schema": {...}, "type"?: "custom"}` | Hosted/beta tools (`computer_*`, `bash_*`, `text_editor_*`, `web_search_*`), missing object `input_schema` |
| `tool_choice` | `{"type":"auto"}`, `{"type":"any"}`, `{"type":"none"}`, `{"type":"tool","name":"<fn>"}` + optional `disable_parallel_tool_use: bool` | Unknown `type`, `any`/`tool` with no declared tools, undeclared tool `name` |
| Sampling & stops | `temperature` `[0.0, 1.0]`, `top_p` `[0.0, 1.0]`, `top_k` integer `>= 0`, `stop_sequences[]` (bounded, clean strings) | Out-of-range, non-finite, fractional `top_k`, empty/NUL stop strings |
| `thinking` | `{"type":"disabled"}` | `{"type":"enabled", ...}` (signed extended thinking not supported) |
| Top-level beta fields | `metadata.user_id`, `service_tier` (`"auto"` / `"standard_only"`) | `mcp_servers`, `container`, `context_management`, unknown `service_tier` |

### 3.3 Non-Streaming Response, Usage & Stop Reasons

Non-streaming `POST /v1/messages` returns:

```json
{
  "id": "msg_0000000000000001",
  "type": "message",
  "role": "assistant",
  "content": [
    {"type": "text", "text": "..."},
    {"type": "tool_use", "id": "toolu_0000000000010000", "name": "read_file", "input": {"path": "VERSION"}}
  ],
  "model": "<served_model_id>",
  "stop_reason": "end_turn | max_tokens | stop_sequence | tool_use",
  "stop_sequence": null,
  "usage": {
    "input_tokens": 24,
    "cache_read_input_tokens": 18,
    "output_tokens": 9
  }
}
```

- **Stop reason precedence:** `length` -> `"max_tokens"`; parsed tool calls present -> `"tool_use"`; matched caller-supplied `stop_sequences` string -> `"stop_sequence"` (with `stop_sequence` set to the exact matched string); template EOT stop (e.g., `<|im_end|>`) or EOS -> `"end_turn"` (`stop_sequence: null`).
- **Cached-token non-double-counting:** `cache_read_input_tokens = clamp(cached_tokens, 0, prompt_tokens)` and `input_tokens = prompt_tokens - cache_read_input_tokens`, ensuring `input_tokens + cache_read_input_tokens == prompt_tokens` always.
- **Stable tool IDs:** `tool_use.id` uses deterministic `toolu_<12-hex-seq><4-hex-idx>` identifiers, and `tool_use.input` is always a parsed JSON object (`{}`).

### 3.4 Strictly Ordered SSE Event Sequence (`stream: true`)

| Order | SSE `event:` | Payload invariant |
|---:|---|---|
| 1 | `message_start` | `message.id` (`msg_*`), `content: []`, `stop_reason: null`, `usage` (`output_tokens: 0`) |
| 2 | `content_block_start` | Strictly monotonic 0-based `index`; `{"type":"text","text":""}` or `{"type":"tool_use","id":"toolu_*","name":"...","input":{}}` |
| 3 | `content_block_delta` | Same `index`; `{"type":"text_delta","text":"..."}` or `{"type":"input_json_delta","partial_json":"..."}` (supports arbitrary fragmentation across multiple events) |
| 4 | `content_block_stop` | Closes current `index` strictly before any next `content_block_start` or `message_delta` |
| 5 | `message_delta` | Final `delta.stop_reason`, `delta.stop_sequence`, and reconciled non-double-counted `usage` |
| 6 | `message_stop` | `{"type":"message_stop"}` (terminal normal event) |
| *Error* | `error` | Emitted only if a backend failure occurs **after** HTTP `200` headers commit; terminates stream immediately without sending a second HTTP status line or `message_stop`. |

### 3.5 `POST /v1/messages/count_tokens`

Runs the identical header validation, body validation, and translation path as `/v1/messages` (with `max_tokens` optional and `stream: true` rejected), then invokes P1 `tripi_prompt_count_only(..., TRIPI_COUNT_DYNAMIC_STATIC_ONLY, ...)`. Returns `{"input_tokens": N}` matching the exact `n_prompt` of `/v1/messages` without generating, archiving, mutating history, or charging output tokens.

### 3.6 Anthropic Error Status Mapping

| HTTP Status | Anthropic `error.type` |
|---:|---|
| 400 | `invalid_request_error` |
| 401 | `authentication_error` |
| 403 | `permission_error` |
| 404 | `not_found_error` |
| 413 | `request_too_large` |
| 429 | `rate_limit_error` |
| 500 | `api_error` |
| 503 / 529 | `overloaded_error` |

---

## 4. Gemini v1beta REST Adapter (`P8`)

Implemented in `csrc/tripi_gemini.{h,c}` over P1 (`tripi_prompt_prepare`, `tripi_prompt_count_only`, `tripi_prompt_exec_*`).

### 4.1 Pinned Endpoints, Credential Normalization & URL-Key Leak Prevention

Endpoints matched under `POST /v1beta/models/{model}:{action}` (splitting on the final `:` so tagged model names such as `qwen3:8b` work cleanly):

- `POST /v1beta/models/{model}:generateContent` — non-streaming JSON `GenerateContentResponse`
- `POST /v1beta/models/{model}:streamGenerateContent` (optional `?alt=sse`) — SSE stream of `data: <GenerateContentResponse>\n\n` frames
- `POST /v1beta/models/{model}:countTokens` — `{"totalTokens": N}` (accepts either top-level request fields or a `generateContentRequest` wrapper)

**Security invariants (enforced pre-dispatch, before reading large bodies):**
1. **No API keys in URLs:** Any request containing query parameter `key`, `api_key`, `apikey`, `access_token`, `token`, `x-goog-api-key`, `x_goog_api_key`, `auth`, or `authorization` (or a truncated query string) is immediately rejected with HTTP `400 INVALID_ARGUMENT`. The error message never echoes the rejected query string or key value.
2. **Redaction & log sanitization:** `tripi_gemini_redact_url()` replaces secret query values with `[REDACTED]` while preserving non-secret parameters like `alt=sse`; `tripi_gemini_sanitize_log_route()` strips query strings completely before structured logging.
3. **Header credential normalization:** `x-goog-api-key` and `Authorization: Bearer` are normalized identically into H2 SHA-256 digests (`TriPiAuth`). Duplicate `x-goog-api-key` headers or conflicting `x-goog-api-key` vs `Authorization: Bearer` tokens return `400 INVALID_ARGUMENT`. Raw header buffers are wiped (`secure_zero`) before request dispatch.

### 4.2 Request Translation & Pre-Dispatch Validation

| Field | Supported | Pre-Dispatch Rejection (`400 INVALID_ARGUMENT`) |
|---|---|---|
| `systemInstruction` | `{"parts":[{"text":"..."}]}` | Non-text parts (`inlineData`, `fileData`, `functionCall`, `functionResponse`) |
| `contents[]` | `role`: `"user"`, `"model"`, or omitted (defaults to `"user"`).<br>`parts[]`:<br>• `text`<br>• `inlineData` (`image/png`, `image/jpeg`, `image/gif`, `image/bmp`, valid bounded base64)<br>• `functionCall` (`model` role: `name`, optional object `args`, optional `id`)<br>• `functionResponse` (`user` role: `name`, object `response`, optional `id`, automatically correlated to prior `functionCall`s) | • `fileData` / remote URI media<br>• `audio/*`, `video/*`, or unsupported `inlineData` MIME types<br>• `videoMetadata`, `executableCode`, `codeExecutionResult` parts<br>• Unknown roles (`system`, etc.) or empty part objects |
| `tools[]` | `functionDeclarations[]` (`name`, optional `description`, optional `parameters` schema with automatic recursive Gemini OpenAPI uppercase type normalization: `OBJECT` -> `object`, `STRING` -> `string`, `INTEGER` -> `integer`, `NUMBER` -> `number`, `BOOLEAN` -> `boolean`, `ARRAY` -> `array`) | Hosted tools: `googleSearch`, `googleSearchRetrieval`, `codeExecution`, `urlContext`, `fileSearch` |
| `toolConfig.functionCallingConfig` | `mode`: `"AUTO"`, `"ANY"`, `"NONE"`, plus `allowedFunctionNames` (single-name `"ANY"` forces that function; multi-name filters declared tools) | Unknown mode, undeclared function in `allowedFunctionNames`, `"ANY"` without tools |
| `generationConfig` | `maxOutputTokens` `[1, 1048576]`, `temperature` `[0.0, 2.0]`, `topP` `[0.0, 1.0]`, `topK` integer `>= 0`, `stopSequences[]`, `seed` (exact 64-bit integer), `candidateCount: 1`, `responseMimeType` (`"text/plain"`, `"application/json"`), `responseSchema` (with `application/json`, normalized to JSON Schema) | `candidateCount != 1`, non-`TEXT` `responseModalities` (`AUDIO`, `IMAGE`), `speechConfig`, `thinkingConfig`, `mediaResolution`, `responseSchema` without `application/json`, invalid bounds |
| `safetySettings` | Omitted, empty `[]`, or explicit no-op thresholds (`BLOCK_NONE`, `OFF`, `HARM_BLOCK_THRESHOLD_UNSPECIFIED`) | Any non-default blocking rule (`BLOCK_LOW_AND_ABOVE`, `BLOCK_MEDIUM_AND_ABOVE`, `BLOCK_ONLY_HIGH`, or unknown threshold) |
| `cachedContent` | Unsupported | Any non-null `cachedContent` resource handle |

### 4.3 Non-Streaming, Streaming SSE & Usage Accounting

Non-streaming `:generateContent` returns:

```json
{
  "candidates": [
    {
      "content": {
        "role": "model",
        "parts": [
          {"text": "..."},
          {"functionCall": {"name": "get_weather", "args": {"city": "Berlin"}}}
        ]
      },
      "finishReason": "STOP",
      "index": 0
    }
  ],
  "usageMetadata": {
    "promptTokenCount": 50,
    "cachedContentTokenCount": 15,
    "candidatesTokenCount": 12,
    "totalTokenCount": 62
  },
  "modelVersion": "<served_model_id>"
}
```

- **`finishReason` mapping:** `length` -> `"MAX_TOKENS"`; `content_filter` / schema validation failure -> `"SAFETY"`; normal completion or function calls -> `"STOP"`.
- **Non-double-counting invariant:** `cachedContentTokenCount <= promptTokenCount` and `totalTokenCount == promptTokenCount + candidatesTokenCount` (never adding `cachedContentTokenCount` a second time).
- **Streaming SSE (`:streamGenerateContent?alt=sse`):** Emits incremental `data: <JSON>\n\n` text chunks, buffers fragmented tool JSON arguments into complete `{"functionCall":{"name":"...","args":{...}}}` parts in order (supporting multiple function calls per turn), and terminates with a final chunk carrying `finishReason` and `usageMetadata`. Post-header errors emit `data: {"error":{"code":...,"message":"...","status":"..."}}\n\n` without sending a second HTTP response.

### 4.4 Gemini Error Status Mapping

| HTTP Status | Gemini `error.status` |
|---:|---|
| 400 / 413 / 431 | `INVALID_ARGUMENT` |
| 401 | `UNAUTHENTICATED` |
| 403 | `PERMISSION_DENIED` |
| 404 | `NOT_FOUND` |
| 408 | `DEADLINE_EXCEEDED` |
| 429 | `RESOURCE_EXHAUSTED` |
| 500 | `INTERNAL` |
| 503 | `UNAVAILABLE` |

---

## 5. Client Compatibility Scope & Verification

Compatibility claims for these adapters are strictly scoped to the verified behaviors and recorded fixtures below — unsupported hosted, beta, remote-fetch, document, audio/video, and signed-thinking features are rejected explicitly before dispatch rather than silently ignored:

- **Host-native sanitizer suite (`make test-anthropic-gemini-unit`, ASan+UBSan+LSan + TSan):**
  - Real loopback `socketpair` HTTP/1.1 + SSE tests for both `POST /v1/messages`, `POST /v1/messages/count_tokens`, and `POST /v1beta/models/{model}:{generateContent,streamGenerateContent,countTokens}`.
  - Recorded trace replays exercising:
    1. **Claude Code** Anthropic Messages contract (`anthropic-version: 2023-06-01`, `system` text blocks with ephemeral `cache_control`, `Read`/`Bash` tool declarations, streaming `tool_use` -> `tool_result` multi-turn round trip, cached usage non-double-counting).
    2. **OpenCode Anthropic provider** contract (forced `tool_choice: {"type":"tool","name":...,"disable_parallel_tool_use":true}`, `tool_result` with `is_error: true` and block array content).
    3. **Pinned Gemini v1beta REST client** contract (`x-goog-api-key` / Bearer normalization, URL `?key=` rejection + log redaction, `systemInstruction`, uppercase OpenAPI schema normalization, multi-`functionCall` SSE streaming + `functionResponse` continuation, `responseMimeType`/`responseSchema`, `seed`, `stopSequences`, and `:countTokens` direct + `generateContentRequest` parity).
  - Concurrent 8-thread TSan stress sharing `TriPiAuth`, `TriPiPromptPrefixCache`, and both adapter contexts.
- **CIX P1 hardware status:** End-to-end live-model serving trials against real GGUF weights on CIX P1 hardware remain tracked separately in `docs/CI_AND_TESTING.md` (`PENDING` until recorded from a live CIX P1 run).
