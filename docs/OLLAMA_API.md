# Ollama-Compatible HTTP API (`tripi-server`)

[TriPi documentation](../README.md) · [Docs Index](README.md) · [Serving and multimodal inference](MULTIMODAL_AND_SERVING.md)

`build/tripi-server` exposes an **Ollama-compatible HTTP API (`/api/*`)** alongside the existing OpenAI-compatible (`/v1/*`) and TriPi (`/health`, `/metrics`, `/v1/recall/*`) routes on the same listening port, sharing the same single-owner continuous batching scheduler (`TriPiScheduler`), split-prefix checkpoint cache, and hardware accelerators.

## Architecture

HTTP/1.1 framing, CORS, Bearer authentication, and route dispatch are separated into [`csrc/tripi_server_http.h`](../csrc/tripi_server_http.h) / [`csrc/tripi_server_http.c`](../csrc/tripi_server_http.c). The Ollama protocol layer lives in [`csrc/tripi_ollama.h`](../csrc/tripi_ollama.h) / [`csrc/tripi_ollama.c`](../csrc/tripi_ollama.c) and adapts requests/responses to the server's inference backend without duplicating scheduler or accelerator logic.

- **Coexistence:** OpenAI (`/v1/*`) and Ollama (`/api/*`) clients can hit the same `tripi-server` instance concurrently and are batched together by `TriPiScheduler`.
- **Error formatting:** `/api/*` endpoints return Ollama-formatted errors (`{"error":"<message>"}`); `/v1/*` endpoints continue returning OpenAI error envelopes (`{"error":{"message":...,"type":...,"code":...}}`).
- **Authentication:** When `--api-key <secret>` is configured, Bearer authentication applies uniformly to `/api/*` and `/v1/*` routes (while `GET /health` stays unauthenticated).
- **Model matching:** Requested model names match the served `--model-name`/`--alias` (or GGUF basename) with an optional `:latest` tag stripped on either side.

## Supported Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /api/version` | Returns `{"version":"<TRIPI_VERSION>"}`. |
| `GET /api/tags` | Lists the loaded model with `name`, `model`, `modified_at`, `size`, `digest`, and `details`. |
| `GET /api/ps` | Reports the active model, `size_vram`, and `expires_at` derived from the latest `keep_alive`. |
| `POST /api/show` | Returns `modelfile`, `parameters`, `template`, `details`, `model_info`, and `capabilities` (`completion`, plus `vision` when `--mmproj` is loaded and `tools` for chat models). |
| `POST /api/generate` | Text and vision generation. Defaults to NDJSON streaming (`stream: true`, `Content-Type: application/x-ndjson`); supports `stream: false`, `raw`, `system`, `images` (base64 or `data:` URI), `options`, `format` (`"json"` or JSON Schema object), `think`, and `keep_alive` load/unload pings. |
| `POST /api/chat` | Multi-turn chat completions. Defaults to NDJSON streaming (`stream: true`); supports `messages`, per-message `images`, `tools`, bidirectional `tool_calls` translation (JSON object `arguments` on the wire), `options`, `format`, `think`, `keep_alive`, and Cortex-A520 `MongrelDB v0.70.4` recall (`"use_recall": true|false` override or server-wide `--recall-auto` + `--recall-min-score`, emitting `X-TriPi-Recall-Sources` and `Access-Control-Expose-Headers: X-TriPi-Recall-Sources` on both streaming NDJSON and non-streaming responses). |
| `POST /api/embed` | Returns a clean Ollama-formatted HTTP 400 error (`{"error":"this model does not support embeddings"}`) for generative models, or batched `embeddings` when wired to an embedding backend. |
| `POST /api/embeddings` | Legacy single-prompt embedding endpoint; returns the same clean Ollama-formatted error for generative models. |

## Options Mapping

Fields inside `"options": { ... }` map to `TriPiGenParams`:

| Ollama option | TriPi parameter | Notes |
| :--- | :--- | :--- |
| `temperature` | `gp.temperature` | `<= 0` selects deterministic greedy decoding |
| `top_k` | `gp.top_k` | |
| `top_p` | `gp.top_p` | |
| `repeat_penalty` | `gp.repeat_penalty` | |
| `seed` | `gp.seed` | Non-negative integer |
| `num_predict` | `gp.max_new` | `-1` / `-2` map to model `tmax` |
| `num_ctx` | `gp.max_new` clamp | Clamped to loaded `tmax` |
| `stop` | `gp.stop_strings` | String or array of strings |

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

# Non-streaming chat with JSON format and options
curl -s http://127.0.0.1:11434/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5",
    "stream": false,
    "format": "json",
    "options": {"temperature": 0.2, "num_predict": 128},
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

Run the host-native unit and socketpair integration suite (ASan + UBSan + LSan and TSan):

```bash
make test-ollama-unit
```
