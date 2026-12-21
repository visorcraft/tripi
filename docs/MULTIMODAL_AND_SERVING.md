# Serving and multimodal inference

[TriPi documentation](../README.md) · [Docs Index](README.md)

TriPi ships a standalone OpenAI- and Ollama-compatible HTTP/1.1 + SSE/NDJSON server (`build/tripi-server`). It coordinates all five CIX P1 hardware complexes: Direct-C `/dev/aipu` Zhouyi V3 NPU offload, Mali-G720 GPU LM heads and ViT vision projections, Linlon VPU hardware video decoding, 8x Cortex-A720 continuous batching (`B=1..8`, or `B=1..64` for `pixelLM-10M`) with lossless speculation, and Cortex-A520 `MongrelDB v0.70.4` long-context recall.

## OpenAI Server (`build/tripi-server`)

| Binary / Flag | Best For | Requirements |
| :--- | :--- | :--- |
| **`./build/tripi-server -m <model>`** | Serving any supported GGUF or SafeTensors model (Dense GQA, MoE, ShortConv, GDN, Qwen4, Gemma 4, Muse Glimmer 1.5, SmolSwarm-9B, EcoSlop-9B, Nemotron-Labs-Cascade-3-30B-A3B, FLUNG-8B, ZAYA1.5, `pixelLM-10M`, `Anima-Gem-2.9B`, Ideogram 4, gpt-oss) over `/v1/chat/completions`, `/v1/completions`, `/v1/images/generations`, `/v1/detect`, `/v1/models`, `/health`, `/metrics` | Model checkpoint (NPU/GPU/VPU/MongrelDB optional) |
| **`--lora <path[:scale]> [--lora-scale <f>]`** | Universal modular runtime LoRA loading (repeatable up to 8 stacked adapters; supports PEFT SafeTensors + `llama.cpp` GGUF LoRA with ARMv9.2 `BF16` `BFMMLA` acceleration across all CPU-capable GGUF families) | LoRA `.safetensors` / `.gguf` or adapter directory |
| **`--detect-heads <path> [--detect-meta <json>]`** | Enables `POST /v1/detect` AI-text classification (EcoSlop-9B `MultiScalePool` + 3 Platt-calibrated MLP heads) | `dualdet_v3.safetensors` (+ optional `meta.json`) |
| **`--npu-cache <dir>`** | Heterogeneous Zhouyi V3 NPU + Cortex-A720 execution via `libtripi_npu.so` (`tripi_moe.tnpu`, `tripi_dense27b.tnpu`, `tripi_gemma4_split.tnpu`, `tripi_anima.tnpu`) | Pre-packed NPU weight dir + `.tnpu` bundle |
| **`--max-batch <1..8>`** | Continuous batching (`TriPiScheduler` in `csrc/tripi_scheduler.c`) with immutable Split-Prefix checkpoints and non-blocking backpressured SSE queues | Supported on MoE/ShortConv/GDN (including SmolSwarm-9B), Qwen4 (`B=1..8`, up to 16 slots), and `pixelLM-10M` (`B=1..64`) |
| **`--mmproj <path> [--vpu]`** | Still-image (`image_url`) and hardware Linlon VPU video (`video_url`) multimodal VQA via `csrc/tripi_mm.c`, `libtripi_vision.so`, and `libtripi_vpu.so` | Model-matching `mmproj` GGUF (+ `/dev/video0` for `--vpu`) |
| **`--recall-dir <dir>` / `--index-dir <path>` / `--recall-auto`** | Persistent Cortex-A520 `MongrelDB v0.70.4` recall (`/v1/recall/{ingest,query,compress,range,reindex}`, incremental updates with tombstones, auto-injection on `/v1/chat/completions` & `/api/chat` with relevance cutoff `--recall-min-score`, `X-TriPi-Recall-Sources` header, tool-calling compatibility, and zero-dependency MCP server `scripts/tripi_recall_mcp.py`) | `libmongreldb.so` (`v0.70.4`) |

### Launching the server

```bash
./build/tripi-server \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-gsq-rco-npu \
  --kv-type q8_0 --mtp --pld --max-batch 4 --tmax 8192 \
  --recall-dir ~/.cache/tripi/recall_db \
  --host 127.0.0.1 --port 8000
```

Supported HTTP endpoints:
- `GET /health` (liveness, version, active accelerators, KV & RSS telemetry)
- `GET /v1/models` (OpenAI model metadata; `GET /v1/models/{id}` returns the served model, and chat requests reject `n` other than 1, `logprobs`, non-empty `logit_bias`, non-zero penalties, and the audio/modalities fields)
- `GET /metrics` (throughput, request/token totals, scheduler batch & prefix-cache hit/miss/eviction counters, SSE backpressure pauses/cancels, recall chunk count, RSS/HWM)
- `POST /v1/chat/completions` (streaming SSE + non-streaming, chat templates, OpenAI `tools` / `tool_choice` / `parallel_tool_calls` / `role:"tool"` / `tool_calls`, with Qwen3.5 XML for the Qwen3.5 family, Qwen4 JSON or XML for `Qwen4-35B-A3B` (with GGUF `tokenizer.chat_template` auto-detection routing `Qwen3.8-Flash-Next` to Qwen3.5 XML, overridable via `--template`), ChatML JSON, and ATEM XML `<atem:function_calls>` + Glimmer envelope routing `to=self`/`to=commentary`/`to=<tool>`/`to=user` with `reasoning_effort` for `muse-glimmer`, parsed for both non-streaming and SSE `delta.tool_calls`, `chat_template_kwargs.enable_thinking`, `stream_options.include_usage`, `<think>` reasoning split, multimodal `image_url`/`video_url`, optional `"use_recall": true`, optional `"include_tripi_stats": true` or `--include-tripi-stats`)
- `POST /v1/completions` (raw text completions, SSE + non-streaming)
- `POST /v1/images/generations` (OpenAI text-to-image generation for Anima-Gem-2.9B and Ideogram 4; returns `{"created":...,"data":[{"b64_json":"..."}]}` with base64-encoded PNG, supporting `prompt`, `negative_prompt`, `size`, `width`, `height`, `steps`, `cfg_scale`, `seed`, `sampler`, `teacache`, and `vae_tiling`)
- `POST /v1/detect` (AI-text and humanized-AI detection when `--detect-heads` is loaded, e.g., EcoSlop-9B `ecogpt/dualdet-v3-9b`; accepts single `{"text":"..."}` or batch `{"texts":[...]}` up to 16 items, enforces strict UTF-8 / `<= 24,000` UTF-16 units / `<= 4,000` words / `<= 160,000` request bytes (`413`), returns calibrated `label`, `p_human`, `p_ai`, `p_gz5_human`, `p_pg41_human`, `origin_probs`, `passes_*`, raw-input `text_sha256`, and never logs or echoes user text)
- `POST /v1/recall/ingest` (chunks UTF-8 text on Cortex-A520 cores with exact source byte/line coordinates into MongrelDB `v0.70.4` FM-index + Sparse BM25 + optional HNSW, and feeds L2 Repo-PLD)
- `POST /v1/recall/query` (microsecond-level FM-index exact substring + Sparse BM25 + Corpus-IDF distillation + optional HNSW hybrid RRF retrieval)
- `POST /v1/recall/compress` (archives oversized tool outputs in `ToolOutputArchive` and returns a compact preview + handle)
- `POST /v1/recall/range` (fetches an exact byte/line range from an archived tool output handle)
- `POST /v1/recall/reindex` (incrementally re-indexes `--index-dir` or an explicit `path`, skipping unchanged files and tombstoning modified/deleted files)
- **Auto-Recall & Source Transparency:** Pass `--index-dir <repo> --recall-auto` on `tripi-server` (or `--recall-dir <db>` / `--index-dir <repo>` on `tripi-cli`) to auto-inject relevant codebase/doc snippets on `/v1/chat/completions` and Ollama `/api/chat` (works alongside tool calling and `reasoning_effort`, skips casual chat below `--recall-min-score`, and emits `X-TriPi-Recall-Sources` + optional `tripi_stats.recall`).
- **MCP Server (`scripts/tripi_recall_mcp.py`):** Zero-dependency Python 3 stdlib stdio MCP server exposing `recall_search`, `recall_ingest`, `recall_compress`, `recall_read_range`, and `recall_reindex` to Claude Code, Cline, Codex, OpenCode, and Mindfall (`python3 scripts/tripi_recall_mcp.py --url http://127.0.0.1:8000`).
- **Ollama-compatible `/api/*` endpoints** (same port and scheduler): `GET /api/version`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/generate`, `POST /api/chat`, `POST /api/embed`, `POST /api/embeddings` — see [Ollama API Reference](OLLAMA_API.md).

Pass `--api-key <secret>` to enforce Bearer token authentication on all non-health routes. Stop the server cleanly with `SIGINT` or `SIGTERM` (`RC=0`, interrupts blocked HTTP reads and slow SSE drains cleanly). See [Quick Start](QUICKSTART.md) for `curl` examples.

### Not served

These OpenAI products are not implemented. `POST` or `GET` returns HTTP 404 with `{"error":{"type":"invalid_request_error","code":"not_found"}}`:

- `/v1/responses`
- `/v1/embeddings`
- `/v1/audio`
- `/v1/moderations`
- `/v1/files`
- `/v1/batches`

Pi and pi-swarm use `/v1/chat/completions` (`api: "openai-completions"`). `logprobs` and token-level grammars are also not served; a request that sets `logprobs` to true receives HTTP 400 `unsupported_parameter`.

### Continuous batching, Split-Prefix checkpoints, and SSE backpressure

`csrc/tripi_scheduler.{h,c}` runs a single-owner inference loop so no two threads ever race on accelerator handles or KV slots:
- **Capability-aware batching (`B=1..8`):** Automatically caps `effective_B` from engine capabilities (MoE/ShortConv/GDN and Qwen4 expose up to `16` total slots across active batch + prefix cache, with flattened prefill rows `<= 512` and speculative verify rows `draft_k + 1 <= 16`). Non-batchable paths (including NVMe streaming, LoopRes, FLUNG, and Gemma 4) run cleanly serialized at `B=1` without failing or leaking state; non-looping qwen35 dense-27B models (`num_loops <= 1`) are admitted by the generic path but have no `B>1` scoreboard target yet.
- **Adaptive coalescing:** Zero-millisecond idle stall when a request arrives to an empty queue, coalescing concurrent arrivals into the same decode/prefill step with batch-aware PLD speculation.
- **Immutable Split-Prefix, turn-boundary & async disk checkpoint cache (`v1.12.0`):** Chat requests using recall follow the exact prompt layout `Stable system -> Stable history -> [Checkpoint under recall_digest=""] -> Retrieved passages -> Current user turn`. Multi-turn agent conversations (including hybrid GDN models such as SmolSwarm-9B) reuse the longest exact-prefix checkpoint across turns without truncating recurrent state, transfer finished active slots to checkpoints with zero copy, and apply lineage-aware eviction so 4 concurrent agents supersede their own previous-turn checkpoints instead of evicting peers (`--ctx-checkpoints <n>`, `--alias <id>`, `--jinja`, `-np <n>`). When `--checkpoint-dir` is enabled, `TriPiScheduler` offloads SHA-256 hashing, atomic write, `fsync()`, and `rename()` onto a `512 MiB` byte-bounded background disk worker, maintains a strictly causal in-memory `DiskCkptIndex` (longest-complete-prefix lookup only, never suffix reuse) with save-in-flight coherence, and kicks off submit-time async disk pre-reads with `req_gen` stale discard on cancel.
- **Non-blocking backpressured SSE queues:** Each streaming client owns a dual-refcounted chunk queue woken via `eventfd`, enforcing configurable `--sse-high-water` (default `64 KiB` pause), `--sse-hard-water` (default `256 KiB` cancel), and `--sse-stall-ms` (default `5000 ms` deadline) so one slow client can never stall active batch peers or block `SIGTERM` shutdown.
- **Consistent stop-string matching:** Direct generation, single-stream scheduled requests, continuous-batch requests, and requests migrated mid-stream share one request-scoped matcher (`csrc/tripi_stop_match.c`). A request stops on the first complete occurrence of any configured stop string anywhere in decoded UTF-8 bytes, including mid-piece and across token boundaries, retaining at most `max_stop_len - 1` bytes between pieces (with zero allocation or scanning when no stop strings are active). The matching piece is withheld from streaming callbacks and SSE chunks; non-streaming JSON completions decode the recorded generated token IDs.
- **Exclusive Mali-G720 vision barrier:** Multimodal requests wait for the scheduler to drain before running ViT projections on Mali-G720, preventing concurrent Vulkan contention with GPU LM heads.

### Offline repository indexer (`build/tripi-index`), Auto-Recall & Stdio MCP (`scripts/tripi_recall_mcp.py`)

Index an entire repository or document tree directly into a Cortex-A520 `MongrelDB v0.70.4` store (`TRM1` v2 checksummed sidecar persisting DF tables, chunk coordinates, file manifest, and tombstones) either offline via `build/tripi-index` or automatically on server startup via `--index-dir <path>` (deferred bulk flush indexes `172` C files / `7,720` chunks with `embed_dim=128` in `6.61 s` on CIX P1, and incremental `POST /v1/recall/reindex` skips `172` unchanged files in `4.50 ms`):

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

With `q8_q8`, 48-layer attention was `1.62x` faster at 16K (`324.97` vs `526.14 ms`) and `1.30x` faster at 32K (`644.86` vs `839.47 ms`). Native `Q8_0` KV + physically bounded ring caches in `libtripi_v2.so` also cut 32K KV RAM by `-46.88%` to `-95.85%` on `Qwen3.5-35B-A3B` (`26.56 MiB` bounded, KL `0.000112`) and `-50.2%` on `Qwen4-35B-A3B` (`418.35 MiB`, KL `0.000011`, [`bench/qwen_q8_kv_results.json`](../bench/qwen_q8_kv_results.json)).

### Mali-G720 GPU Discovery, Attention & Shared-Expert Audit
Runtime Vulkan 1.4 capability discovery (`Mali-G720 MC10`, `panvk`, `subgroup_size=16`, `VK_KHR_shader_integer_dot_product`) and Valhall shaders live in [`csrc/tripi_gpu_v4.inc`](../csrc/tripi_gpu_v4.inc) and [`shaders/`](../shaders/). Register-resident `vec4` attention shaders cut Mali-G720 32K FP16 attention latency `3.69x` (`170 -> 46.11 ms`, `0.0` max err), confirming 8x A720 NEON (`12.65 ms`) wins M=1 attention. Multi-layer async shared-expert A/B tests ([`bench/v43_gpu_shared_ab_results.json`](../bench/v43_gpu_shared_ab_results.json)) likewise confirmed 8x A720 CPU `shexp` wins on `pp512` and speculative verify due to LPDDR5 contention, so GPU attention and shared-expert offload remain opt-in while Mali-G720 stays enabled where it clearly wins (large-vocab LM heads and ViT vision).

## CIX P1 hardware assignments

| Complex | Configuration and work |
| :--- | :--- |
| Arm China Zhouyi V3 | 30 TOPS, 3 cores x 4 TECs via Direct-C `/dev/aipu` (`libtripi_npu.so`, `tripi-build-tnpu`, `tripi-pack-npu`). |
| Arm Mali-G720 Immortalis MC10 | Mainline Panthor and Mesa `panvk` Vulkan 1.4 (`libtripi_cix.so`, `libtripi_vision.so`) for LM heads and ViT vision. |
| 7 to 8 Armv9.2 Cortex-A720 cores | C11 NEON kernels (`libtripi_v2.so`, `libtripi_v4.so`) using `SMMLA`, `USMMLA`, `BFMMLA`, `USDOT`, and `SDOT`. |
| 4 Cortex-A520 cores | `cpu1` handles Vulkan submission and coherent flag polling; `cpu2` handles async NPU submission; `cpu2..4` handle `MongrelDB v0.70.4` recall (`libtripi_recall.so`) and `io_uring` NVMe streaming (`csrc/tripi_stream.c`). |
| Linlon VPU | The `amvx` V4L2 M2M driver exposes `/dev/video0` (`libtripi_vpu.so`) for zero-copy `RGBM` DMA-BUF video decode. |

## Runtime and build components

- [`csrc/`](../csrc/): C11 stack: shared libraries (`libtripi_v2.so`, `libtripi_v4.so`, `libtripi_npu.so`, `libtripi_cix.so`, `libtripi_vision.so`, `libtripi_vpu.so`, `libtripi_recall.so`) and standalone binaries (`tripi-cli`, `tripi-server`, `tripi-index`, `tripi-pack-stream`, `tripi-pack-npu`, `tripi-build-tnpu`, `tripi-test`, `tripi-bench`).
- [`shaders/`](../shaders/): GLSL compute shaders compiled by `Makefile` (`glslc` -> Vulkan 1.3 SPIR-V) for Mali-G720 Valhall LM heads, Split-K FP16/Q8_0 attention, shared-expert SwiGLU FFN, cooperative GEMMs, and BF16/INT8 vision projections.
- [`scripts/`](../scripts/): Bash installer ([`install.sh`](../scripts/install.sh)), peak clock manager ([`perf_mode.sh`](../scripts/perf_mode.sh)), remote sync helper ([`sync_build.sh`](../scripts/sync_build.sh)), agentic gauntlet ([`run_agent_gauntlet.sh`](../scripts/run_agent_gauntlet.sh)), PanVK Split-K probe ([`run_panvk_splitk_probe.sh`](../scripts/run_panvk_splitk_probe.sh)), and zero-dependency stdio MCP recall server ([`tripi_recall_mcp.py`](../scripts/tripi_recall_mcp.py)).
- [`driver/`](../driver/): Mainline Linux 6.19 Zhouyi V3 DT patch ([`sky1-zhouyi-6.19-dt.patch`](../driver/sky1-zhouyi-6.19-dt.patch)) and reload helper ([`reload_npu_driver.sh`](../driver/reload_npu_driver.sh)).
- [`bench/`](../bench/): Reproducible ARM64 JSON scoreboards and subsystem telemetry.
