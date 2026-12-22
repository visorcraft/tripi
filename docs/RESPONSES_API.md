# OpenAI Responses API & Continuation Store (`/v1/responses`)

[TriPi documentation](../README.md) · [Docs Index](README.md) · [Serving and multimodal inference](MULTIMODAL_AND_SERVING.md) · [CI and testing](CI_AND_TESTING.md)

TriPi implements the **OpenAI Responses API (`/v1/responses`)** in [`csrc/tripi_responses.h`](../csrc/tripi_responses.h) / [`csrc/tripi_responses.c`](../csrc/tripi_responses.c) (P5) alongside an **opt-in, durable, tenant-owned continuation store** in [`csrc/tripi_response_store.h`](../csrc/tripi_response_store.h) / [`csrc/tripi_response_store.c`](../csrc/tripi_response_store.c) (P6). Both modules are server-only (`tripi-server`), pure C11, contain zero `abort()`/`exit()` calls, and add zero exports to `csrc/exports/libtripi_engine.map`.

## Architecture & Shared Pipeline Integration

- **P1 shared prompt preparation (`csrc/tripi_prompt.{h,c}`):** All `/v1/responses` requests lower into `TriPiPromptRequest` and execute through the exact same renderer, tokenizer, decoupled tool parser (`--tool-parser`), thinking/reasoning splitter, and verified split-prefix checkpoint selector used by `/v1/chat/completions`, `/api/chat`, and `tripi-cli`.
- **P2 structured output & sampling hooks (`csrc/tripi_req_opts.h`):** `text.format` (`json_object` and `json_schema` with `strict`) populates both P1 `jresponse_format` validation and `TriPiReqOptions` (`TRIPI_CONSTRAINT_JSON_SCHEMA`, canonical schema JSON, `constraint_strict`), and `top_logprobs` populates `TriPiReqOptions.logprobs` / `top_logprobs`.
- **H1 HTTP framing & H2 tenant scoping (`csrc/tripi_server_http.{h,c}`, `csrc/tripi_auth.{h,c}`):** Pre-body framing, `X-Request-ID`, single-response `headers_sent` guards, OpenAI-shaped error envelopes, and authenticated tenant resolution apply uniformly.
- **P6 opt-in continuation store:** Disabled by default. When enabled via `--responses-store-dir <dir>` (or `TRIPI_RESPONSES_STORE_DIR`), enables `store`, `previous_response_id`, `GET /v1/responses/{id}`, and `DELETE /v1/responses/{id}`.

## Endpoints

| Method & Path | Mode | Description |
| :--- | :--- | :--- |
| `POST /v1/responses` | P5 (always available) + P6 (when store enabled) | Create a text, reasoning, multimodal-inline, structured-output, or tool-calling response (non-streaming JSON or strictly ordered SSE). |
| `GET /v1/responses/{id}` | P6 (store enabled) | Retrieve a tenant-owned persisted response JSON snapshot. Returns `404` for unknown, expired, or cross-tenant IDs (never leaking existence). Returns `400` (`response_store_disabled`) when the store is disabled. |
| `DELETE /v1/responses/{id}` | P6 (store enabled) | Delete a tenant-owned response (`{"id":"resp_...","object":"response.deleted","deleted":true}`), breaking continuation cleanly for that response and any descendants. Returns `404` for unknown or cross-tenant IDs. |

## Supported Request Parameters (`POST /v1/responses`)

| Parameter | Type | Behavior |
| :--- | :--- | :--- |
| `model` | `string` (required) | Target served model ID (resolved through single-model or S5 model lease context). |
| `input` | `string` \| `array` (required) | Plain user string or array of input items (up to 512 items):<br>• `message` (or shorthand `{role, content}` with `role` in `user`, `assistant`, `system`, `developer`; `content` string or parts `input_text`, `output_text`, `text`, `refusal`, or `input_image` with inline `data:...;base64,...` URI)<br>• `function_call` (`call_id`, `name`, `arguments`; adjacent calls coalesce into canonical assistant `tool_calls[]`)<br>• `function_call_output` (`call_id`, `output` string or `input_text` parts)<br>• `reasoning` (stateless echo accepted without `encrypted_content`; never injected as user text) |
| `instructions` | `string` \| `null` | System instructions prepended to the turn (inherited across P6 continuations when omitted on follow-up turns). |
| `tools` | `array` \| `null` | Function tool definitions (`type: "function"`, flat Responses shape `{type, name, description, parameters, strict}` or nested `{type, function: {...}}`). |
| `tool_choice` | `string` \| `object` \| `null` | `"auto"`, `"none"`, `"required"`, or `{"type":"function","name":"<fn>"}`. |
| `parallel_tool_calls` | `boolean` | Default `true`. Setting `false` caps output tool calls to `1`. |
| `max_output_tokens` | `integer >= 1` \| `null` | Output token cap (`gp.max_new`). Truncation maps to `status: "incomplete"`, `incomplete_details: {"reason":"max_output_tokens"}`. |
| `max_tool_calls` | `integer [1, 128]` | Optional cap on emitted tool calls. |
| `temperature` | `number [0.0, 2.0]` \| `null` | Sampling temperature (`<= 0` selects greedy decoding). |
| `top_p` | `number (0.0, 1.0]` \| `null` | Nucleus sampling threshold. |
| `top_logprobs` | `integer [0, 20]` \| `null` | Passed through to `TriPiReqOptions` (P2 hook). |
| `seed` | `uint64` \| `null` | Deterministic PRNG seed. |
| `stop` | `string` \| `string[]` | Optional custom stop sequences. |
| `stream` | `boolean` | Default `false`. When `true`, returns `Content-Type: text/event-stream` with strictly ordered OpenAI Responses SSE events. |
| `store` | `boolean` \| `null` | **Store disabled (default):** `false` or omitted runs statelessly (`store: false`); explicit `true` returns `400`.<br>**Store enabled:** `false` strictly opts out of persistence; `true` or omitted persists completed turns once. |
| `previous_response_id` | `string` \| `null` | **Store disabled:** returns `400`.<br>**Store enabled:** reconstructs verified tenant-owned ancestor history before P1 split-prefix selection. |
| `metadata` | `object` \| `null` | Up to 16 string key-value pairs (keys `<= 64` bytes, values `<= 512` bytes), echoed verbatim on the response object. |
| `reasoning` | `object` \| `null` | `{"effort": "none"|"minimal"|"low"|"medium"|"high"|"xhigh", "summary": "auto"|"concise"|"detailed"|null}`. Maps to P1 `enable_thinking` and `reasoning_obj_effort`. |
| `text` | `object` \| `null` | `text.format`: `{"type":"text"}`, `{"type":"json_object"}`, or `{"type":"json_schema","name":"...","schema":{...},"strict":true|false}`. Optional `text.verbosity` (`low`, `medium`, `high`). |
| `truncation` | `string` \| `null` | Only `"disabled"` (default) is supported. |
| `user` | `string` \| `null` | Optional non-authoritative caller tag (never overrides H2 authenticated tenant). |
| `service_tier` | `"auto"` \| `"default"` | Accepted; other values return `400`. |

## Stable Opaque IDs & Non-Streaming Response Object

All generated IDs are opaque lowercase hexadecimal identifiers derived from `/dev/urandom` mixed with SHA-256 and a monotonic counter:

- Response: `resp_<32 hex>`
- Reasoning item: `rs_<24 hex>`
- Assistant message item: `msg_<24 hex>`
- Function call item: `fc_<24 hex>`
- Function call `call_id`: `call_<24 hex>`

Non-streaming `POST /v1/responses` (and `GET /v1/responses/{id}`) returns a canonical OpenAI Response JSON object:

```json
{
  "id": "resp_...",
  "object": "response",
  "created_at": 1750000000,
  "status": "completed",
  "error": null,
  "incomplete_details": null,
  "instructions": "Use weather tool.",
  "max_output_tokens": 256,
  "model": "smolswarm-9b",
  "output": [
    {
      "id": "rs_...",
      "type": "reasoning",
      "status": "completed",
      "summary": [{"type": "summary_text", "text": "..."}]
    },
    {
      "id": "msg_...",
      "type": "message",
      "status": "completed",
      "role": "assistant",
      "content": [{"type": "output_text", "text": "...", "annotations": []}]
    },
    {
      "id": "fc_...",
      "type": "function_call",
      "status": "completed",
      "call_id": "call_...",
      "name": "get_weather",
      "arguments": "{\"city\":\"Paris\"}"
    }
  ],
  "parallel_tool_calls": true,
  "previous_response_id": null,
  "reasoning": {"effort": "high", "summary": "auto"},
  "store": false,
  "temperature": 0.7,
  "text": {"format": {"type": "text"}},
  "tool_choice": "auto",
  "tools": [],
  "top_p": 0.95,
  "truncation": "disabled",
  "usage": {
    "input_tokens": 42,
    "input_tokens_details": {"cached_tokens": 16},
    "output_tokens": 18,
    "output_tokens_details": {"reasoning_tokens": 6},
    "total_tokens": 60
  },
  "metadata": {}
}
```

Status mapping:

- `completed`: Normal stop (`stop`, `tool_calls`). `error: null`, `incomplete_details: null`.
- `incomplete`: Output hit `max_output_tokens` (`incomplete_details: {"reason":"max_output_tokens"}`) or failed `text.format` validation (`incomplete_details: {"reason":"content_filter"}`).
- `failed`: Execution error after streaming headers committed (`error: {"code":"...","message":"..."}`).
- `cancelled`: Generation cancelled (client disconnect, timeout, or explicit cancel).

## Streaming SSE Event Sequence (`stream: true`)

Every SSE frame carries matching `event: <type>` and `data: {"type":"<type>","sequence_number":<N>,...}` lines with strictly monotonic `sequence_number` (`0, 1, 2, ...`):

1. **Stream start:**
   - `response.created` (`status: "in_progress"`, `output: []`, `usage: null`)
   - `response.in_progress`
2. **Reasoning item (when thinking deltas are emitted):**
   - `response.output_item.added` (`rs_<hex>`, `status: "in_progress"`)
   - `response.reasoning_summary_part.added` (`summary_index: 0`)
   - `response.reasoning_summary_text.delta` (1+ chunks; fragmentation-safe)
   - `response.reasoning_summary_text.done`
   - `response.reasoning_summary_part.done`
   - `response.output_item.done` (`rs_<hex>`, `status: "completed"`)
3. **Assistant message item (when text deltas are emitted):**
   - `response.output_item.added` (`msg_<hex>`, `status: "in_progress"`)
   - `response.content_part.added` (`content_index: 0`)
   - `response.output_text.delta` (1+ chunks; fragmentation-safe)
   - `response.output_text.done`
   - `response.content_part.done`
   - `response.output_item.done` (`msg_<hex>`, `status: "completed"`)
4. **Function call item(s) (repeated per parallel call):**
   - `response.output_item.added` (`fc_<hex>`, `call_<hex>`, `name`, `status: "in_progress"`)
   - `response.function_call_arguments.delta` (1+ chunks; fragmentation-safe)
   - `response.function_call_arguments.done`
   - `response.output_item.done` (`fc_<hex>`, `status: "completed"`)
5. **Single terminal event (emitted at most once after all open items close):**
   - `response.completed` (full Response object with `output[]` and `usage`)
   - `response.incomplete` (with `incomplete_details`)
   - `response.failed` (emitted on mid-stream backend errors **after** headers; a second HTTP status line is **never** sent)
   - `response.cancelled` (emitted on programmatic cancellation; peer disconnect immediately cancels backend generation and tears down cleanly)

## Opt-In P6 Durable Continuation Store

### Configuration & Precedence

The continuation store is **OFF by default**. Configuration follows TriPi's standard precedence (`explicit CLI/API > config file > TRIPI_RESPONSES_* env > library default`):

| Option | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--responses-store-dir <dir>` | `TRIPI_RESPONSES_STORE_DIR` | unset (OFF) | Enables durable tenant-owned continuation storage under `<dir>` (mode `0700`). |
| TTL retention | `TRIPI_RESPONSES_TTL_SEC` | `86400` (24h, max 30d) | Expiration lifetime per persisted response. |
| Per-tenant byte quota | `TRIPI_RESPONSES_TENANT_MAX_BYTES` | `64 MiB` | Per-tenant FIFO eviction ceiling. |
| Global byte quota | `TRIPI_RESPONSES_GLOBAL_MAX_BYTES` | `512 MiB` | Global FIFO eviction ceiling across all tenants. |
| Max single record bytes | `TRIPI_RESPONSES_MAX_RECORD_BYTES` | `4 MiB` (hard cap `32 MiB`) | Maximum serialized record size; oversized records fail closed (`TOO_LARGE`) without evicting live data. |
| Max continuation depth | `TRIPI_RESPONSES_MAX_DEPTH` | `64` (hard cap `256`) | Maximum ancestor chain length enforced during reconstruction. |

### Persistence Format, Crash Consistency & Eviction

- Each completed response is stored as `<dir>/<response_id>.tresp` (mode `0600`) with a fixed 128-byte little-endian `TRSP0001` header carrying `format_version`, `created_at`, `expires_at`, monotonic `seq`, `payload_bytes`, `turn_tokens`, `payload_sha256`, and `header_sha256`.
- Writes are crash-consistent: write to sibling `.tmp.<id>.<pid>.<seq>`, `fsync(fd)`, `close(fd)`, atomic `rename()`, and `fsync(dir_fd)`. On startup/reopen, orphan `.tmp.*` files are swept and any corrupt/tampered `.tresp` files fail SHA-256 verification and are skipped fail-closed.
- FIFO eviction orders victims by persisted monotonic `seq`, preserving exact FIFO order across process restarts.
- Branching continuations (`A -> B` and `A -> C` referencing the same parent `A`) are immutable and independent.

### Reconstruction Validation Order (`tripi_response_store_reconstruct_chain`)

Before building the P1 prompt or selecting a split-prefix checkpoint, continuation reconstruction enforces every check in fail-closed order:

1. Response ID format validation (`resp_<16..64 lowercase hex>`, blocking path traversal).
2. Existence and **tenant ownership** first — cross-tenant IDs always return `404` (`response_not_found`), identical to missing IDs, never leaking existence, expiry, or model/config mismatch.
3. TTL expiration check (purging expired records).
4. Format version (`TRSP0001` v1) and full header + payload SHA-256 verification.
5. `model_id` and `config_digest` compatibility (`400 model_mismatch` / `400 config_mismatch`).
6. Ancestor walk integrity: cycle detection (`400 continuation_cycle`), depth bound (`400 continuation_depth_exceeded`), and every ancestor's existence (`400 broken_continuation_chain` after `DELETE` or eviction), tenant ownership, TTL, integrity, and model/config binding.
7. Cumulative history token budget check (`400 context_length_exceeded`).

Reconstructed history produces the **exact same canonical OpenAI message sequence, rendered prompt, token IDs, `prefix_len`, and `prefix_id`** as an explicit stateless full-history call across cold cache, warm cache, and process restart.

### Retention & Privacy Guarantees

- **Strict `store: false` opt-out:** Never writes to disk or index when `store: false` is requested.
- **Completed turns only:** Failed, incomplete, disconnected, or cancelled turns are **never** persisted.
- **No duplicate tool results:** Each turn persists only its own incremental delta messages. Idempotent resent `function_call_output` items for an already-answered `call_id` are deduplicated; conflicting outputs for an already-answered `call_id` are rejected with `400 duplicate_tool_output`.
- **No hidden reasoning or recall leakage:** Assistant hidden reasoning (`<think>...</think>`, `<thought>...</thought>`, `<reasoning>...</reasoning>`, `<|thought|>...<|/thought|>`, `<|channel>thought...<channel|>`) is preserved only in the `response_json` snapshot (`type: "reasoning"`) for `GET /v1/responses/{id}` and is **never** stored as user text or re-injected into canonical continuation history. P1 `recall_evidence` and provenance-tagged recall blocks (`<tripi_recall>...</tripi_recall>`, `<!-- tripi:recall:start -->...<!-- tripi:recall:end -->`, `[tripi:recall:begin]...[tripi:recall:end]`) are never stored in canonical user/assistant history.
- **Explicit store boundaries:** `DELETE /v1/responses/{id}` deletes only the continuation record in `--responses-store-dir` (breaking descendant continuations); it does not modify separate stores such as R3 episodic recall archives (`DELETE /v1/memory/session`), R4 resident MKKV pages, or R7 KV prefix checkpoints.

## Explicitly Unsupported Options (HTTP 400)

| Feature / Parameter | HTTP Status & Error Code | Reason |
| :--- | :--- | :--- |
| `background: true` | `400` `unsupported_parameter` (`background`) | Async background polling jobs are not implemented. |
| `truncation` != `"disabled"` (e.g. `"auto"`) | `400` `unsupported_value` (`truncation`) | Context truncation policy is handled separately (P4); default overflow rejection is preserved. |
| Hosted built-in tools (`file_search`, `web_search`, `web_search_preview`, `code_interpreter`, `computer_use_preview`, `image_generation`, `mcp`, `local_shell`) | `400` `unsupported_tool_type` (`tools` / `tool_choice`) | Only local client-executed `function` tools are supported. |
| Remote image URLs (`http://`, `https://`) or `file_id` in `input_image` | `400` `unsupported_media_source` (`input`) | Guarded remote media fetch (D6) and Files storage (D4) are not enabled here; use inline `data:...;base64,...` URIs. |
| `input_file`, `input_audio`, `audio` output | `400` `unsupported_content_type` / `unsupported_parameter` | Document/audio inputs and speech output are outside P5. |
| `conversation`, `prompt`, `item_reference` | `400` `unsupported_parameter` / `unsupported_item_type` | Use `previous_response_id` with P6 enabled or explicit `input[]`. |
| `encrypted_content` / `include: ["reasoning.encrypted_content"]` | `400` `unsupported_parameter` / `unsupported_value` | Signed/encrypted opaque reasoning blobs are not supported. |
| `store: true` or `previous_response_id` when `--responses-store-dir` is unset | `400` `unsupported_parameter` | Storage is strictly opt-in and disabled by default. |

## Tested Client / SDK Expectations & Verification

Compatibility is scoped to the wire contracts verified by the host unit & socketpair test suite (`tests/host/test_responses_unit.c`, matching OpenAI Python/Node SDK `responses.create` non-streaming/streaming parsers and Codex CLI stateless + `previous_response_id` function-call round-trip traces):

- **Verified on x86_64 host (ASan+UBSan+LSan & TSan) and AArch64 `zig cc` cross-compile (`cortex_a720`):**
  - `make test-responses-unit` (13 test groups covering P5 parsing/400 rejections, P2 `text.format` schema hooks, text/reasoning split, single & parallel function calls, 1-byte fragmented ordered SSE & multi-chunk tool args, error-after-headers, disconnect/cancel non-persistence, completed streaming persistence & persist-before-flush linearizability, P6 cold/warm/restart exact P1 prompt & split-prefix parity, `store: false`, TTL expiry, branching `A->B`/`A->C`, `DELETE`, model/config mismatch, cross-tenant `404` isolation, depth/cycle/token-budget/tamper/path-traversal guards, tool deduplication, privacy sanitization, FIFO byte quotas, and 8-thread TSan concurrency).
- **CIX P1 hardware end-to-end live-model serving verification:** `PENDING` (requires CIX P1 board build and live model weights per `docs/CI_AND_TESTING.md`).
