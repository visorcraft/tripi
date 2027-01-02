# Ollama-Compatible HTTP API (`tripi-server`)

[TriPi documentation](../README.md) · [Docs Index](README.md) · [Serving and multimodal inference](MULTIMODAL_AND_SERVING.md) · [Ollama Hub & Blobs](OLLAMA_HUB_AND_BLOBS.md)

`build/tripi-server` exposes an **Ollama-compatible HTTP API (`/api/*`)** alongside OpenAI (`/v1/*`, `/v1/responses`), Anthropic (`/v1/messages`), Gemini (`/v1beta/models/*`), llama-server (`/props`, `/slots`, `/tokenize`, `/detokenize`, `/infill`), and TriPi (`/health`, `/ready`, `/metrics`, `/metrics/prometheus`, `/v1/recall/*`) routes on the same listening port, sharing the same single-owner continuous batching scheduler (`TriPiScheduler`), multi-model lease manager (`TriPiModelManager`), split-prefix checkpoint cache, and hardware accelerators.

## Architecture

HTTP/1.0 and HTTP/1.1 incremental framing, chunked bodies, `100-Continue`, opt-in persistent `Keep-Alive`, CORS, pre-body authentication, and route dispatch live in [`csrc/tripi_server_http.h`](../csrc/tripi_server_http.h) / [`csrc/tripi_server_http.c`](../csrc/tripi_server_http.c) ([HTTP Transport](HTTP_TRANSPORT.md)). The Ollama protocol layer lives in [`csrc/tripi_ollama.h`](../csrc/tripi_ollama.h) / [`csrc/tripi_ollama.c`](../csrc/tripi_ollama.c) and lowers requests through the shared P1 prompt/tool pipeline (`csrc/tripi_prompt.{h,c}`), P2/E4/E5/X2 compatibility validator (`csrc/tripi_gen_compat.{h,c}`), and S5 model-scoped runtime router (`csrc/tripi_server_models.{h,c}`).

- **Coexistence:** OpenAI, Anthropic, Gemini, and Ollama clients can hit the same `tripi-server` instance concurrently and are scheduled together by `TriPiScheduler` with S1 tenant fairness and monotonic deadlines.
- **Error formatting:** `/api/*` endpoints return Ollama-formatted errors (`{"error":"<message>"}`); `/v1/*` endpoints return OpenAI error envelopes (`{"error":{"message":...,"type":...,"code":...}}`).
- **Authentication & Scopes (H2):** When `--auth-config <auth.json>` is configured, constant-time SHA-256 credentials (`Authorization: Bearer` or `X-API-Key`), CORS rules, and shared per-tenant RPM/concurrency/token quotas apply uniformly across `/api/*` and `/v1/*` (`GET /health` and `GET /ready` remain public). Legacy `--api-key <secret>` continues to authenticate inference/metrics routes but **never** elevates to admin model mutation ([Auth & Security](AUTH_AND_SECURITY.md)).
- **Model matching & S5 multi-model leases:** Requested model names resolve against configured `--models <catalog.json>` entries (or the legacy `-m` / `--alias` / GGUF basename) with an optional `:latest` tag stripped on either side.
- **Real `keep_alive` residency semantics (S6):** Catalog models default to a `300 s` idle TTL while single-model `-m` legacy entries default to pinned (`-1`). Positive `keep_alive` durations update idle expiry, `-1` pins against automatic eviction, and `0` marks sticky unload after the final active lease completes (rejecting new acquisitions during pending eviction and never evicting a replacement generation). Empty `prompt`/`messages` requests act as load/unload pings without running inference. In shared multi-tenant deployments, evicting or indefinitely pinning another tenant's runtime requires explicit policy/admin authorization.

## Supported Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /api/version` | Returns `{"version":"<TRIPI_VERSION>"}`. |
| `GET /api/tags` | Lists configured/loaded models from live `TriPiModelManager` snapshots without forcing lazy loads (`name`, `model`, `modified_at`, `size`, `digest`, `details`). |
| `GET /api/ps` | Reports currently resident models, `size_vram`, and `expires_at` derived from active S6 residency/TTL state. |
| `POST /api/show` | Returns `modelfile`, `parameters`, `template`, `details`, `model_info`, and `capabilities` (`completion`, plus `vision`, `tools`, or `embedding` according to model role) without forcing lazy loads. |
| `POST /api/generate` | Text and vision generation. Defaults to NDJSON streaming (`stream: true`, `Content-Type: application/x-ndjson`); supports `stream: false`, `raw`, `system`, `images` (base64 or `data:` URI), `options`, `format` (`"json"` or strict JSON Schema object via E5), `grammar`, `regex`, `think`, `logprobs`/`top_logprobs`, per-request speculation policies, and `keep_alive` load/unload pings. |
| `POST /api/chat` | Multi-turn chat completions. Defaults to NDJSON streaming (`stream: true`); supports `messages`, per-message `images`, `tools`, forced `tool_choice` forwarding, bidirectional `tool_calls` translation (JSON object `arguments` on the wire), `options`, `format`, `grammar`, `regex`, `think`, `keep_alive`, `conversation_id`, and Cortex-A520 `MongrelDB v0.72.2` (`v0.71.0+` C ABI) recall (`"use_recall": true\|false`, `"recall_budget_mode"`, `--recall-auto`, `--recall-arbiter`, opt-in `--episodic-archive`, emitting `X-TriPi-Recall-Sources` and `Access-Control-Expose-Headers: X-TriPi-Recall-Sources` on both streaming NDJSON and non-streaming responses). |
| `POST /api/embed` | Returns batched `embeddings` when routed to an explicit embedding-role model (V1 static or V2/V3 contextual; never silently falling back to hash vectors), or a clean Ollama-formatted HTTP `400` (`{"error":"this model does not support embeddings"}`) for generative models ([Embeddings & Encoders](EMBEDDINGS_AND_ENCODERS.md)). |
| `POST /api/embeddings` | Legacy single-prompt embedding endpoint sharing the same explicit-role contract and clean `400` rejection for generative models. |
| **Admin Hub & Blobs (S8 module)** | Admin-only content-addressed `HEAD/POST /api/blobs/{digest}`, `POST /api/create`, `POST /api/copy`, `DELETE /api/delete` (live-lease `409` guard + ref-counted blob GC), and default-OFF remote `POST /api/pull` & `POST /api/push` — see [Ollama Hub & Blobs](OLLAMA_HUB_AND_BLOBS.md). |

## Options Mapping

Fields inside `"options": { ... }` (and supported top-level P2/E4/E5/X2 extensions) map through the shared `tripi_gen_compat` validator ([Compatibility Matrix](COMPATIBILITY_MATRIX.md)):

| Ollama option / field | TriPi parameter | Notes |
| :--- | :--- | :--- |
| `temperature` | `gp.temperature` | `<= 0` selects deterministic greedy decoding |
| `top_k` / `top_p` | `gp.top_k` / `gp.top_p` | Standard sampling bounds |
| `min_p` / `typical_p` | `opts.min_p` / `opts.typical_p` | E4 probability controls (`min_p in [0,1]`, `typical_p in (0,1]`) |
| `repeat_penalty` | `gp.repeat_penalty` | Legacy repetition penalty |
| `presence_penalty` / `frequency_penalty` | `opts.presence_penalty` / `opts.frequency_penalty` | E4 penalties in `[-2, 2]` |
| `repeat_last_n` / `penalty_window` | `opts.penalty_window` | `0` = default 64 tokens; `> 64` uses O(1) `TriPiPenaltyWindow` (`<= 131072`) |
| `logit_bias` | `opts.logit_bias` | Up to 300 unique in-vocab IDs in `[-100, 100]` |
| `logprobs` / `top_logprobs` | `opts.logprobs` / `opts.top_logprobs` | Unit-temperature post-transform log-probabilities (`0..20`) |
| `dry_*` / `xtc_*` / `mirostat*` | X2 sampler options | Opt-in DRY, XTC, and Mirostat v2 (XTC and Mirostat mutually exclusive) |
| `format` / `grammar` / `regex` | E5 constrained decoding | `"json"` or JSON Schema object, GBNF grammar, or anchored regex (`finish_reason` / `done_reason` reports incomplete exhaustion) |
| `seed` | `gp.seed` | Non-negative integer |
| `num_predict` | `gp.max_new` | `-1` / `-2` map to model `tmax` |
| `num_ctx` | `gp.max_new` clamp | Clamped to loaded `tmax` |
| `stop` | `gp.stop_strings` | String or array of strings |
| `mtp_policy` / `pld_policy` / `drafter_policy` / `eagle3_policy` / `spec_prefill_policy` | Per-request speculation policies | `"auto" \| "off" \| "on"` (capability-gated before headers) |
| `tripi_priority` / `tripi_queue_timeout_ms` | S1 scheduler admission | Validated within server policy limits |
| `conversation_id` / `use_recall` / `recall_budget_mode` | R1/R2/R3 recall & archival | Propagated through preparation, submit, and post-commit R3 archival |

## Privacy, Retention, Operational Limits & Rollback

- **Privacy & Retention (R2/R3):** In scoped `--auth-config` mode, private recall and opt-in R3 episodic archival use server-derived `(tenant_id, conversation_id)` partitions and never leak tokens into shared L2 PLD; unscoped/shared writes are rejected with `403`. Sessions are logically erased immediately via `DELETE /v1/memory/session`.
- **Operational Limits:** Inherits H1/H5 transport ceilings (`64 KiB` headers, `32 MiB` default JSON body cap, chunked request bodies, opt-in `Keep-Alive` where NDJSON streams always close cleanly on completion/disconnect), S1 queue bounds (`--max-queued 1..256`, `--max-queued-per-tenant 1..64`), and S6 `--model-drain-timeout-ms` (default `30000 ms`).
- **Rollback:** Running `tripi-server -m <model>` without `--models`, `--auth-config`, `--recall-arbiter`, `--episodic-archive`, or `--http-keep-alive-ms` preserves the pinned single-model legacy Ollama behavior unchanged.

## Quick Examples

```bash
# Start tripi-server on Ollama's default port (or keep 8000):
./build/tripi-server -m /path/to/model.gguf --model-name qwen3.5 --port 11434

# Version and model listing
curl -s http://127.0.0.1:11434/api/version
curl -s http://127.0.0.1:11434/api/tags
curl -s http://127.0.0.1:11434/api/ps

# Streaming NDJSON generation (stream defaults to true)
curl -N http://127.0.0.1:11434/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5","prompt":"Write a haiku about silicon."}'

# Non-streaming chat with strict JSON format and options
curl -s http://127.0.0.1:11434/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5",
    "stream": false,
    "format": "json",
    "options": {"temperature": 0.2, "min_p": 0.05, "num_predict": 128},
    "messages": [{"role": "user", "content": "Return {\"ok\": true}"}]
  }'

# Vision chat (requires --mmproj)
B64=$(base64 -w0 frame.png)
curl -s http://127.0.0.1:11434/api/chat \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"qwen3.5\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Describe this image.\",\"images\":[\"$B64\"]}]}"

# Auto-recall chat (requires --index-dir <repo> --recall-auto or --recall-dir <db>; inspects X-TriPi-Recall-Sources)
curl -si http://127.0.0.1:11434/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5",
    "stream": false,
    "use_recall": true,
    "options": {"temperature": 0, "num_predict": 64},
    "messages": [{"role": "user", "content": "Which helper snaps a byte offset to a valid UTF-8 codepoint boundary?"}]
  }'
```

## Testing

Run the host-native sanitizer & TSan suites (part of the 90-entry `make ci-host` manifest):

```bash
make test-ollama-unit
make test-server-admin-unit
make test-ollama-hub-unit
```
