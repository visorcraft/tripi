# Serving and multimodal inference

[TriPi documentation](../README.md) · [Docs Index](README.md)

TriPi ships a standalone multi-protocol HTTP/1.1 + SSE/NDJSON server (`build/tripi-server`) supporting OpenAI (`/v1/*`, `/v1/responses`), Anthropic (`/v1/messages`), Gemini (`/v1beta/models/*`), llama-server conveniences (`/props`, `/slots`, `/tokenize`, `/detokenize`, `/infill`), and Ollama (`/api/*`) on one port. It coordinates all five CIX P1 hardware complexes: Direct-C `/dev/aipu` Zhouyi V3 NPU offload, Mali-G720 GPU LM heads and ViT vision projections, Linlon VPU hardware video decoding, 8x Cortex-A720 continuous batching (`B=1..8`, or `B=1..64` for `pixelLM-10M`) with lossless speculation and fairness scheduling (S1), multi-model catalog leases (S3-S5), `MongrelKV v1.3.0` (`MKKV` / `MHSP v3` persistent multimodal memory), and Cortex-A520 `MongrelDB v0.72.2` (`v0.71.0+` C ABI) long-context recall (R1-R3).

## Multi-Protocol Server (`build/tripi-server`)

| Binary / Flag | Best For | Requirements |
| :--- | :--- | :--- |
| **`./build/tripi-server -m <model>`** | Serving any supported GGUF or SafeTensors model across OpenAI, Responses, Anthropic, Gemini, Ollama, llama-server, image generation, embeddings, AI-text detection, and recall routes | Model checkpoint (NPU/GPU/VPU/MongrelDB optional) |
| **`--models <catalog.json>`** | Multi-model catalog (up to 32 entries) with shared RAM/device budgets, generation-checked leases, lazy loading, LRU/TTL eviction, and scoped `/v1/admin/*` lifecycle controls (S3–S6) | Validated strict JSON catalog |
| **`--auth-config <auth.json>` / `--api-key <key>`** | Scoped SHA-256 credentials (`inference`, `metrics`, `admin`), CORS controls, and shared per-tenant RPM/concurrency/token quotas (H2; mutually exclusive with legacy `--api-key`) | Strict JSON auth config ([Auth & Security](AUTH_AND_SECURITY.md)) |
| **`--lora <path[:scale]>` / `--lora-registry <cfg>`** | Universal startup runtime LoRA (up to 8 stacked PEFT/GGUF adapters) or authorized per-request LoRA selection with fail-closed SHA-256 verification and cache invalidation (S7, [LoRA Serving](LORA_SERVING.md)) | LoRA `.safetensors` / `.gguf` or adapter directory |
| **`--detect-heads <path> [--detect-meta <json>]`** | Enables `POST /v1/detect` AI-text classification (EcoSlop-9B `MultiScalePool` + 3 Platt-calibrated MLP heads) | `dualdet_v3.safetensors` (+ optional `meta.json`) |
| **`--npu-cache <dir>`** | Heterogeneous Zhouyi V3 NPU + Cortex-A720 execution via `libtripi_npu.so` (`tripi_moe.tnpu`, `tripi_dense27b.tnpu`, `tripi_gemma4_split.tnpu`, `tripi_anima.tnpu`) | Pre-packed NPU weight dir + `.tnpu` bundle |
| **`--max-batch <1..8>` / `--max-queued <1..256>`** | Continuous batching (`TriPiScheduler`) with immutable Split-Prefix & cross-process `--prefix-index-dir` (R7), tenant fairness/aging, monotonic queue expiry (`--queue-timeout-ms`), and backpressured SSE queues (S1); at `--max-batch 1` plain requests with no split-prefix / conversation / disk checkpoint opportunity run unchunked single-stream `tripi_generate` (same path as `tripi-cli` and multimodal) | Supported on MoE/ShortConv/GDN (including SmolSwarm-9B), Qwen4 (`B=1..8`), Gemma-4 (`B=1..8`), and `pixelLM-10M` (`B=1..64`); see [KV & Batching](KV_PRECISION_AND_BATCHING.md) |
| **`--mmproj <path> [--vpu]`** | Still-image (`image_url`) and hardware Linlon VPU video (`video_url`) multimodal VQA via `csrc/tripi_mm.c`, `libtripi_vision.so`, and `libtripi_vpu.so` (offline by default; see D6 for opt-in guarded remote fetch) | Model-matching `mmproj` GGUF (+ `/dev/video0` for `--vpu`) |
| **`--recall-dir` / `--index-dir` / `--recall-auto` / `--recall-bm25` / `--recall-arbiter` / `--episodic-archive`** | Persistent Cortex-A520 `MongrelDB v0.72.2` (`v0.71.0+` C ABI) recall, opt-in in-engine BM25 fusion (`--recall-bm25`, default OFF), opt-in R1 cost-aware arbitration (`off\|balanced\|strict`), R2 tenant/conversation isolation, opt-in R3 off-path episodic archive (`DELETE /v1/memory/session`), and stdio MCP (`scripts/tripi_recall_mcp.py`) | `libmongreldb.so` (`v0.71.0+` / `v0.72.2`) |
| **`--tls-cert` / `--tls-key` / `--http-keep-alive-ms`** | Runtime-loaded native OpenSSL TLS 1.2/1.3 with live cert rotation (H6), chunked request bodies, `100-Continue`, and opt-in HTTP/1.1 keep-alive (H5) | System `libssl`/`libcrypto` (for TLS only) |

### Launching the server

```bash
./build/tripi-server \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-gsq-rco-npu \
  --kv-type q8_0 --mtp --pld --max-batch 4 --tmax 8192 \
  --recall-dir ~/.cache/tripi/recall_db \
  --host 127.0.0.1 --port 8000
```

### Supported HTTP Endpoints (`tripi-server`)

All endpoints share one `TriPiHttpConn` incremental framing parser (`64 KiB` header cap, `32 MiB` default JSON body cap, `128`-entry route table with duplicate/shadow rejection), `X-Request-ID` echo, pre-body H2 authz/CORS, H3 single-observation metrics, and H4 lifecycle gating:

- **Liveness, Readiness, Observability & Admin (H3/H4/S6):**
  - `GET /health` (public liveness, version, capabilities, KV & RSS telemetry)
  - `GET /ready` (public readiness: `200` only in `READY` state, `503` during `STARTING`/`DRAINING`/`STOPPING`)
  - `GET /metrics` (JSON) and `GET /metrics/prometheus` (Prometheus `0.0.4`, monotonic TTFT/queue/ITL histograms, bounded labels; optional async OTLP tracing via `--otel-endpoint`; see [Observability](OBSERVABILITY.md))
  - `POST /v1/admin/drain`, `POST /v1/admin/resume`, `POST /v1/admin/models/{id}/unload`, `POST /v1/admin/models/{id}/reload` (requires `--enable-admin` and explicit H2 `admin` scope; legacy `--api-key` never elevates)
- **OpenAI Chat, Completions, Responses & Models (P1/P2/P5/P6/E4/E5/X1/X2/S5):**
  - `GET /v1/models` and `GET /v1/models/{id}` (live catalog + loaded runtime snapshots without triggering lazy loads)
  - `POST /v1/chat/completions` and `POST /v1/completions` (SSE + non-streaming, P1 unified prompt/tool pipeline with `--tool-parser auto|qwen35_xml|qwen4_json|qwen4_xml|chatml_json|glimmer_atem|none`, `--template jinja` P3 dialect, E4/X2 sampling (`min_p`, `typical_p`, `presence_penalty`, `frequency_penalty`, `penalty_window`, `logit_bias`, `logprobs`/`top_logprobs`, `DRY`, `XTC`, `Mirostat v2`), E5 strict JSON Schema/GBNF/Regex constrained decoding & constrained tool arguments, X1 bounded `n > 1`/`best_of` via `--max-n`/`--max-best-of`, multimodal `image_url`/`video_url`, `use_recall`/`recall_budget_mode`, `literal_hints`, `mongrel_kv_page_handle`/`mongrel_kv_v2_b64`, and `include_tripi_stats`; see [Compatibility Matrix](COMPATIBILITY_MATRIX.md))
  - `POST /v1/responses`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` (P5 stateless ordered SSE + opt-in P6 durable `previous_response_id` continuation store via `--responses-store-dir`; see [Responses API](RESPONSES_API.md))
- **Anthropic, Gemini, Ollama & llama-server Adapters (P4/P7/P8/S6):**
  - `POST /v1/messages` and `POST /v1/messages/count_tokens` (Anthropic `2023-06-01`, ordered SSE, tool use/results, counting; see [Protocol Adapters](PROTOCOL_ADAPTERS.md))
  - `POST /v1beta/models/{model}:{generateContent|streamGenerateContent|countTokens}` (Gemini REST adapter; URL query keys stripped from logs)
  - `GET /props`, `GET /slots` (scoped/redacted), `POST /tokenize`, `POST /detokenize`, `POST /infill` (built-in FIM + `--ctx-overflow` policies)
  - `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/generate`, `POST /api/chat`, `POST /api/embed`, `POST /api/embeddings` — see [Ollama API Reference](OLLAMA_API.md)
- **Embeddings, Images, Detection, Recall & Memory (V1–V3/R1–R6):**
  - `POST /v1/embeddings` and `POST /embedding` (explicit static V1 or contextual V2/V3 embedding role; returns `400` on generative models and never substitutes hash vectors; see [Embeddings & Encoders](EMBEDDINGS_AND_ENCODERS.md))
  - `POST /v1/images/generations` (Anima-Gem-2.9B and Ideogram 4; `b64_json` default, plus optional D4 `url` delivery & progressive previews)
  - `POST /v1/detect` (EcoSlop-9B single or batch up to 16 items, `<= 160,000` B, zero user-text logging)
  - `POST /v1/recall/{ingest,query,compress,range,reindex}`, `POST /v1/mongrelkv/pages`, `DELETE /v1/mongrelkv/pages/{handle}`, `DELETE /v1/memory/session` (R3 immediate logical erasure)
  - **MCP Server (`scripts/tripi_recall_mcp.py`):** Zero-dependency Python 3 stdlib stdio MCP server exposing `recall_search`, `recall_ingest`, `recall_compress`, `recall_read_range`, and `recall_reindex`.
- **Server-Linked Opt-In / Gated Service Modules:**
  - Ollama content-addressed blobs & hub (`HEAD/POST /api/blobs/{digest}`, `/api/create`, `/api/copy`, `/api/delete`, opt-in `/api/pull`, `/api/push`, S8 — [Ollama Hub & Blobs](OLLAMA_HUB_AND_BLOBS.md)), authenticated `/v1/files` & `/v1/batches` (D4) and guarded remote media fetch (D6, default OFF) ([Files, Batches & Media Fetch](FILES_BATCHES_AND_MEDIA_FETCH.md)), `/v1/images/edits` & `/v1/images/variations` (D5 — [Image Edits](IMAGE_EDITS_AND_VARIATIONS.md)), cross-encoder `/v1/rerank` & `/rerank` (V4 — [Rerank & Migration](RERANK_AND_RECALL_MIGRATION.md)), opt-in bounded PDF ingestion (`TRIPI_PDF_ENABLED=1`) & static Web UI (`webui/`, D7 — [Document Input & Web UI](DOCUMENT_INPUT_AND_WEBUI.md)), optional gRPC gateway (H6 — [TLS & gRPC](TLS_AND_GRPC.md)), and fail-closed audio/video prototypes (`/v1/audio/*`, X7/X8 — [Audio & Video Prototypes](AUDIO_AND_VIDEO_PROTOTYPES.md)).

### Explicitly Unsupported / Fail-Closed Capabilities

- `POST /v1/moderations` is not implemented (returns HTTP `404` `not_found`).
- Hosted OpenAI built-in tools (`file_search`, `web_search`, `code_interpreter`, `computer_use_preview`) and `background: true` return HTTP `400` `unsupported_tool_type` / `unsupported_parameter`.
- Incapable model families (such as `flung` block-diffusion for token-level logprobs/grammars/pre-rank transforms) reject unsupported parameters **before HTTP headers are sent** (`400 unsupported_parameter` naming the field).
- Unstaged/unverified checkpoints for audio ASR/TTS (X7), short video generation (X8), or trained image inpainting (D5) fail closed with typed errors rather than fabricating outputs.

### Privacy, Retention, Operational Limits & Rollback

| Area | Privacy & Retention Rules | Operational Limits | Rollback / Safe Disable |
| :--- | :--- | :--- | :--- |
| **R2 Scoped Recall** | Authenticated server-derived `scope_key` partitions per tenant/conversation; reserved `ep::` anti-forgery; private tokens never enter shared L2 PLD; unscoped/shared writes denied (`403`) in `--auth-config` mode. | `tenant_id <= 63` B, `conv_id <= 127` B; `X-Request-ID` & auth secrets never logged. | Remove `--recall-auto` / `--recall-dir` / `--index-dir`; legacy repo recall stays isolated from private partitions. |
| **R3 Episodic Archive** | Default **OFF** (`--episodic-archive`), per-request opt-out; strips only known provenance recall blocks; never archives rejected drafts, cancelled turns, or hidden reasoning; `DELETE /v1/memory/session` bumps `deletion_epoch` for immediate logical erasure (physical reclaim via compaction). Unaffected stores: R7 prefix checkpoints, R4 MKKV pages, P6 response store, trusted repo. | Logical pressure trigger `0.70`, tool trigger `2,048` chars, A520 queue `64` jobs / `8 MiB` (drop-oldest), per-session `256` docs / `64 MiB`, global `4,096` docs / `512 MiB`. | Omit `--episodic-archive`; existing chat & manual recall remain unchanged. |
| **P6 Response Store** | Default **OFF** (`--responses-store-dir`); `store: false` never writes; only completed turns persisted; hidden reasoning & recall blocks stripped from canonical history; cross-tenant `GET`/`DELETE` always returns `404`. | Default TTL `24 h` (max `30 d`), per-tenant `64 MiB`, global `512 MiB`, max record `4 MiB`, max depth `64`. | Unset `--responses-store-dir` / `TRIPI_RESPONSES_STORE_DIR` to return cleanly to stateless P5 mode. |
| **D4 Artifacts & Batches** | Tenant-owned random IDs (`file-*`/`img-*`/`batch-*`) strictly separated from model blobs; cross-tenant access denied (`403`/`404`); active-reader & batch-pin refcounts prevent mid-download unlink; batches bind immutable `(model_id, generation, weights_digest)`. | H7 `O(1)` `64 KiB` streaming buffer, `max_jsonl_line_bytes = 256 KiB`, `max_batch_items = 10,000`; active MIME types (`text/html`, `image/svg+xml`) rejected (`415`). | Keep default `response_format: "b64_json"` and preview hook OFF. |
| **D7 PDF & Web UI** | PDF extraction default **OFF** (`TRIPI_PDF_ENABLED=0`); treated as hostile data wrapped in nonce-bound non-executable fences; private chunks require R2 conversation scope (`pld_opt = NULL`); `webui/` stores bearer tokens strictly in closure memory (zero `localStorage`/cookies, zero `innerHTML`, strict CSP). | PDF caps: `16 MiB` file, `4,096` objects, depth `32`, `64` pages, `20x` expansion ratio, `200k` parse steps; encrypted & unsupported filters fail closed. | Leave `TRIPI_PDF_ENABLED=0`; do not mount `webui/`. |
| **HTTP, Scheduler & Leases** | Pre-body authz/CORS; constant-time SHA-256 credential matching; `SIGTERM -> SIGINT` graceful drain (`--shutdown-grace-ms`, default `30000 ms`, **never `SIGKILL`**). | `64 KiB` header cap, `32 MiB` default JSON body cap (`--max-body-mb 1..4096`), `128` routes, `256` default max conns, `--max-queued 1..256`, `--max-queued-per-tenant 1..64`, `--http-keep-alive-ms 0` (opt-in). | Set `--http-keep-alive-ms 0`, `--recall-arbiter off`, `--mongrelkv-auto-route off`, single `-m` legacy mode. |

### Continuous batching, Fairness, Split-Prefix Checkpoints & SSE Backpressure

`csrc/tripi_scheduler.{h,c}` runs a single-owner inference loop so no two threads ever race on accelerator handles or KV slots:
- **Capability-aware batching (`B=1..8`) & X3/X4 extensions:** Automatically caps `effective_B` from engine capabilities (MoE/ShortConv/GDN, Qwen4, and Gemma-4 expose up to `16` total slots across active batch + prefix cache, with `pixelLM-10M` supporting `B=1..64`). Request-selectable KV precision profiles (X3) and opt-in per-backend batching for streamed MoE, LoopRes, FLUNG, and multimodal prefill (X4) are documented in [KV Precision & Batching](KV_PRECISION_AND_BATCHING.md).
- **Centralized S1 admission, tenant fairness & monotonic expiry:** `tripi_scheduler_submit_ex()` enforces `--max-queued` (`1..256`), `--max-queued-per-tenant` (`1..64`), and `--queue-timeout-ms` (`0..300000`) with per-request `tripi_priority` / `tripi_queue_timeout_ms`, interactive priority + round-robin tenant fairness + batch anti-starvation aging, and an independent monotonic expiry timer returning `408`/`429`/`503` cleanly without leaking MKKV refs.
- **Immutable Split-Prefix, turn-boundary, async disk & R7 cross-process checkpoints:** Chat requests using recall follow `Stable system -> Stable history -> [Checkpoint under recall_digest=""] -> Retrieved passages -> Current user turn`. Multi-turn agent conversations reuse the longest exact-prefix checkpoint across turns without truncating recurrent state (`--ctx-checkpoints <n>`). `--checkpoint-dir` offloads SHA-256 + atomic write/`fsync` onto a `512 MiB` background worker with strictly causal `DiskCkptIndex`, and `--prefix-index-dir` (R7, `csrc/tripi_prefix_index.{h,c}`) coordinates restartable `.tpx2` checkpoints with exact token verification and `flock` cross-process reader leases (`256` entries / `2 GiB` default).
- **Non-blocking backpressured SSE queues:** Each streaming client owns a dual-refcounted chunk queue woken via `eventfd`, enforcing `--sse-high-water` (`64 KiB` pause), `--sse-hard-water` (`256 KiB` cancel), and `--sse-stall-ms` (`5000 ms` deadline) so one slow client cannot stall batch peers or block `SIGTERM` shutdown.
- **Consistent stop-string matching:** Direct generation, single-stream scheduled requests, continuous-batch requests, and migrated requests share `csrc/tripi_stop_match.c`, retaining at most `max_stop_len - 1` bytes across token boundaries.
- **Exclusive Mali-G720 vision barrier:** Multimodal requests wait for the scheduler to drain before running ViT projections on Mali-G720, preventing concurrent Vulkan contention with GPU LM heads.

### Offline repository indexer (`build/tripi-index`), Auto-Recall & Stdio MCP (`scripts/tripi_recall_mcp.py`)

Index an entire repository or document tree directly into a Cortex-A520 `MongrelDB v0.71.0` store (`TRM1` v2 checksummed sidecar persisting DF tables, chunk coordinates, file manifest, and tombstones) either offline via `build/tripi-index` or automatically on server startup via `--index-dir <path>` (deferred bulk flush indexes `172` C files / `7,720` chunks with `embed_dim=128` in `6.61 s` on CIX P1, and incremental `POST /v1/recall/reindex` skips `172` unchanged files in `4.50 ms`):

```bash
# Offline build and incremental refresh
./build/tripi-index --out ~/.cache/tripi/recall_db --overwrite \
  --embed-dim 128 --model /path/to/model.gguf /path/to/repo
./build/tripi-index --out ~/.cache/tripi/recall_db --update /path/to/repo

# One-flag server startup with automatic relevance-gated recall (OpenAI + Ollama + tool calling)
./build/tripi-server -m /path/to/model.gguf --index-dir /path/to/repo --recall-auto \
  --host 127.0.0.1 --port 8000

# Trigger incremental re-index after edits (tombstones modified/deleted files)
curl -s http://127.0.0.1:8000/v1/recall/reindex -H 'Content-Type: application/json' -d '{}'
```

When recall is active (`--recall-dir` / `--index-dir` with `--recall-auto` or per-request `"use_recall": true`), `tripi-server` decomposes identifier sub-tokens (`snake_case`, `CamelCase`, `UTF-8`), fuses FM-index + Sparse BM25 + HNSW candidates with multi-signal re-ranking and a casual-chat relevance cutoff (`--recall-min-score`, default `2.5`), restores post-stitch retrieval rank (`best_rank`, `hit_count`), packs spans under strict rank-weighted harmonic budgets (`<= max_chars` guaranteed, non-aborting line picker), budgets recall tokens against `min(tmax, effective_context_window) - base_prompt_tokens - gen_headroom` verified with `tripi_tok_encode` (preventing recall-induced HTTP 400 overflows), preserves the split-prefix checkpoint boundary (`recall_digest=""`), works alongside OpenAI/Ollama tool calling and `reasoning_effort`, and exposes injected sources via `X-TriPi-Recall-Sources` (`Access-Control-Expose-Headers`) and `tripi_stats.recall`. On live CIX P1 `scripts/run_agent_gauntlet.sh --recall-eval` (`SmolSwarm-9B + NPU`, `--tmax 2048`), this achieves **`100%` `recall_at_k`**, **`100%` `span_coverage`**, **`100%` HTTP 200**, and **`66.7%` `task_pass_rate`** (`2/3`).

Drop-in MCP client config for Claude Code, Cline, Codex, OpenCode, or Mindfall (exposes `recall_search`, `recall_ingest`, `recall_compress`, `recall_read_range`, `recall_reindex` using Python 3 stdlib only):

```json
{
  "mcpServers": {
    "tripi-recall": {
      "command": "python3",
      "args": ["/path/to/tripi/scripts/tripi_recall_mcp.py", "--url", "http://127.0.0.1:8000"]
    }
  }
}
```

## Four-accelerator vision pipeline

With `--mmproj` and `--vpu` (supported in both `build/tripi-cli` and `build/tripi-server` via [`csrc/tripi_mm.c`](../csrc/tripi_mm.c), [`csrc/tripi_vision.c`](../csrc/tripi_vision.c), and [`csrc/tripi_vpu.c`](../csrc/tripi_vpu.c)), the Linlon VPU decodes H.264/HEVC/IVF/MP4 frames into zero-copy `RGBM` DMA-BUF buffers, while still images (PNG/JPEG/BMP/PPM) decode natively via embedded `stb_image.h`. The Mali-G720 GPU and Cortex-A720 cores run the vision transformer (ViT) with GPU projections, ARMv9.2 `BFMMLA`, and two-query NEON attention (including sparse window attention, 1-indexed NORM 2D RoPE, and 3-layer `GELU_ERF` projection for Muse Glimmer 1.5 / SuperMuse, plus PrismML Inverse Hadamard Splice for Ternary Bonsai 2 Vision), feeding vision embeddings directly into `tripi_engine_prefill_embeds_ex()` across Gemma 4 E2B, NVIDIA Nemotron-3.5-Bolt-E4B, Qwen4, Qwen3.5, SmolSwarm-9B, Qwen3.8-27B, Ternary-Bonsai-2.5-27B, PrismML Ternary Bonsai 2 (2B/4B/9B) Vision, and Muse Glimmer 1.5 / SuperMuse Glimmer 1.5.

Full historical vision results live in [`bench/vision_vpu_results.json`](../bench/vision_vpu_results.json), [`bench/vqa_qwen4_server.json`](../bench/vqa_qwen4_server.json), and [`bench/vqa_gemma4_server.json`](../bench/vqa_gemma4_server.json).

- **Linlon VPU (`/dev/video0` `amvx`, H.264 -> 3-plane `RGBM` DMA-BUF):** **`0.32 ms` median warm frame** (`13.55-16.30 ms` cold open+decode), with zero-subprocess Annex-B H.264 SPS resolution probing, explicit `DMA_BUF_SYNC` state machine, and hardened `POLLERR` / `CLOCK_MONOTONIC` timeout handling in [`csrc/tripi_vpu.c`](../csrc/tripi_vpu.c).
- **TriPi Multi-Arch Vision Encoder ([`csrc/tripi_vision.c`](../csrc/tripi_vision.c) / `libtripi_vision.so`: Mali-G720 GPU offload + ARMv9.2 `BFMMLA` + 2-Query NEON Tiled ViT Attention):**
  - Gemma 4 E2B (`240x240` / `384x384`): **`142.5 ms`** (`-26.4%` vs 1-query) / **`430.3 ms`**
  - Qwen3.8-27B (`Q8_0` mmproj, `49` vis toks): **`347.9 ms`** (`6.01x` faster than CPU)
  - Qwen4-35B-A3B (`256x256`, `64` vis toks): **`420.2 ms`**
  - Qwen3.5-35B-A3B (`256x256`, `64` vis toks): **`420.7 ms`**
  - Ternary-Bonsai-2.5-27B (`F16` mmproj, `49` vis toks): **`547.1 ms`** (`2.48x` faster than CPU)
  - PrismML Ternary Bonsai 2 (2B / 4B / 9B) Vision (`mmproj-Q8_0`, `384x384`, `576` vis toks, Mali ViT `0.24` + Inverse Hadamard Splice): **`8.50 s`** (2B, `-9.6%`) / **`8.52 s`** (4B, `-10.4%`) / **`10.31 s`** (9B, `-8.6%`)
  - **Default Mali ViT fraction (`--vision-gpu-frac auto`, the default for `tripi-server` and `tripi-cli`):** `BF16` mmproj on CPUs with `BFMMLA` runs the ViT CPU-only (`v3.2.1` CIX P1: `2,504.5 ms` CPU vs `2,724.6 ms` with a `0.24` Mali split, `+8.8%`); every other mmproj format keeps the `0.24` Mali-G720 split. An explicit `--vision-gpu-frac <f>` (including `0.24` or `0`) always wins.
  - SuperMuse Glimmer 1.5 (`mmproj-BF16`, 50L ViT, `532x532`, `361` vis toks): **`14.64 s`** end-to-end (open + Mali GPU + `8x A720` `BFMMLA` encode + splice)

```bash
# Still-image or hardware Linlon VPU video VQA via tripi-cli:
./build/tripi-cli -m /path/to/gemma-4-E2B-it-Q8_0.gguf \
  --mmproj /path/to/mmproj-gemma-4-E2B-it-BF16.gguf \
  --image /path/to/frame.png --chat -p "Describe this image." -n 64

./build/tripi-cli -m /path/to/gemma-4-E2B-it-Q8_0.gguf \
  --mmproj /path/to/mmproj-gemma-4-E2B-it-BF16.gguf \
  --video /path/to/clip.h264 --vpu --max-frames 4 \
  --chat -p "What happens in this video?" -n 64
```

## Quantized KV cache, deterministic MoE, and GPU discovery

### Deterministic Small-M MoE Reduction & Multi-Instance V4 Runtime
- Disjoint per-assignment slot outputs (`M.sm_slot_out`, `Q4.thr_acc`) + strict router-rank reduction (`v2_moe_slot_reduce_task`, `TRIPI_SM_DET_REDUCE=1`, `TRIPI_SM_FUSED_SINGLE=0`) cut small-M MoE nondeterminism from `1,000 -> 1` unique output hashes / 1,000 runs while speeding up M=5 verify by `+1.0%` to `+2.7%` ([`bench/v4_moe_reduce_results.json`](../bench/v4_moe_reduce_results.json)).
- `libtripi_v4.so` ([`csrc/tripi_v4.h`](../csrc/tripi_v4.h)) provides explicit `TriPiRuntime`, `TriPiModel`, `TriPiWorkspace`, `TriPiSequence`, and `TriPiSnapshot` handles with zero singleton state, native `MXFP4` (`GGML_TYPE_MXFP4 = 39`), `FP8 E4M3`/`E5M2` LUTs, expanded and absorbed `MLA` forward kernels (`tripi_v4_mla_forward`), and generalized `TriPiVerifyTree` compaction across `f16`/`q8_0`/`q4_0`.

### Quantized `Q8_0`/`Q4_0` KV Cache
Measured on eight Cortex-A720 cores across 48-layer `Qwen3-30B-A3B-Q4_K_M.gguf` (`3,072 MiB` FP16 KV at 32K, [`bench/v43_large_kv_results.json`](../bench/v43_large_kv_results.json)):

| Keys / values | KV at 32K | Reduction | Top-1 | KL | dPPL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `q8_q8` | 1,632 MiB | 46.9% | 99.2% | 0.0070 | -3.44% |
| `q8_q4` | 1,248 MiB | 59.4% | 99.2% | 0.0124 | -2.71% |
| `q4_q4` | 864 MiB | 71.9% | | | +2.59% |

With `q8_q8`, 48-layer attention was `1.62x` faster at 16K (`324.97` vs `526.14 ms`) and `1.30x` faster at 32K (`644.86` vs `839.47 ms`). Native `Q8_0` KV + physically bounded ring caches in `libtripi_v4.so` also cut 32K KV RAM by `-46.88%` to `-95.85%` on `Qwen3.5-35B-A3B` (`26.56 MiB` bounded, KL `0.000112`) and `-50.2%` on `Qwen4-35B-A3B` (`418.35 MiB`, KL `0.000011`, [`bench/qwen_q8_kv_results.json`](../bench/qwen_q8_kv_results.json)).

### Mali-G720 GPU Discovery, Attention & Shared-Expert Audit
Runtime Vulkan 1.4 capability discovery (`Mali-G720 MC10`, `panvk`, `subgroup_size=16`, `VK_KHR_shader_integer_dot_product`) and Valhall shaders live in [`csrc/tripi_gpu_v4.inc`](../csrc/tripi_gpu_v4.inc) and [`shaders/`](../shaders/). Register-resident `vec4` attention shaders cut Mali-G720 32K FP16 attention latency `3.69x` (`170 -> 46.11 ms`, `0.0` max err), confirming 8x A720 NEON (`12.65 ms`) wins M=1 attention. Multi-layer async shared-expert A/B tests ([`bench/v43_gpu_shared_ab_results.json`](../bench/v43_gpu_shared_ab_results.json)) likewise confirmed 8x A720 CPU `shexp` wins on `pp512` and speculative verify due to LPDDR5 contention, so GPU attention and shared-expert offload remain opt-in while Mali-G720 stays enabled where it clearly wins (large-vocab LM heads and ViT vision).

## CIX P1 hardware assignments

| Complex | Configuration and work |
| :--- | :--- |
| Arm China Zhouyi V3 | 30 TOPS, 3 cores x 4 TECs via Direct-C `/dev/aipu` (`libtripi_npu.so`, `tripi-build-tnpu`, `tripi-pack-npu`). |
| Arm Mali-G720 Immortalis MC10 | Mainline Panthor and Mesa `panvk` Vulkan 1.4 (`libtripi_cix.so`, `libtripi_vision.so`) for LM heads and ViT vision. |
| 7 to 8 Armv9.2 Cortex-A720 cores | C11 NEON kernels (`libtripi_v4.so`, `libtripi_runtime_int.so`) using `SMMLA`, `USMMLA`, `BFMMLA`, `USDOT`, and `SDOT`. |
| 4 Cortex-A520 cores | `cpu1` handles Vulkan submission and coherent flag polling; `cpu2` handles async NPU submission; `cpu2..4` handle `MongrelDB v0.72.2` (`v0.71.0+` C ABI) recall (`libtripi_recall.so`) and `io_uring` NVMe streaming (`csrc/tripi_stream.c`). |
| Linlon VPU | The `amvx` V4L2 M2M driver exposes `/dev/video0` (`libtripi_vpu.so`) for zero-copy `RGBM` DMA-BUF video decode. |

## Runtime and build components

- [`csrc/`](../csrc/): C11 stack: shared libraries (`libtripi_engine.so.1`, `libtripi_runtime_int.so.1`, `libtripi_v4.so.1`, `libtripi_npu.so.1`, `libtripi_cix.so.1`, `libtripi_vision.so.1`, `libtripi_vpu.so.1`, `libtripi_recall.so.1`) and standalone binaries (`tripi-cli`, `tripi-server`, `tripi-index`, `tripi-pack-stream`, `tripi-pack-npu`, `tripi-build-tnpu`, `tripi-quantize`, `tripi-lora-train`, `tripi-capture-mkkv`, `tripi-test`, `tripi-bench`).
- [`shaders/`](../shaders/): 33 Valhall Mali-G720 GLSL compute shaders compiled by `Makefile` (`glslc` -> Vulkan 1.3 SPIR-V) for LM heads, Split-K FP16/Q8_0 attention, shared-expert SwiGLU FFN, cooperative GEMMs, Anima Flash-Attention, and BF16/INT8 vision projections.
- [`scripts/`](../scripts/): Bash installer ([`install.sh`](../scripts/install.sh)), peak clock manager ([`perf_mode.sh`](../scripts/perf_mode.sh)), portable CI manifest ([`ci_host_suites.sh`](../scripts/ci_host_suites.sh)), AArch64 cross-checker ([`ci_crosscheck.sh`](../scripts/ci_crosscheck.sh)), agentic gauntlet ([`run_agent_gauntlet.sh`](../scripts/run_agent_gauntlet.sh)), board probe harnesses (`run_panvk_splitk_probe.sh`, `run_gemma4_spec_prefill_probe.sh`, `run_mkkv_vs_text_probe.sh`, `run_embed_eval_probe.sh`, `run_deploy_validation.sh`, `run_t2_bottleneck_probe.sh`), and zero-dependency stdio MCP recall server ([`tripi_recall_mcp.py`](../scripts/tripi_recall_mcp.py)).
- [`driver/`](../driver/): Mainline Linux 6.19 Zhouyi V3 DT patch ([`sky1-zhouyi-6.19-dt.patch`](../driver/sky1-zhouyi-6.19-dt.patch)) and reload helper ([`reload_npu_driver.sh`](../driver/reload_npu_driver.sh)).
- [`bench/`](../bench/): Reproducible ARM64 JSON scoreboards and subsystem telemetry.
