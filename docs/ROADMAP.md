# TriPi Release History & Engineering Record (`v1.0.0` - `v1.15.2`)

[TriPi documentation](../README.md) · [Docs Index](README.md)

TriPi `v1.15.2` is the current release of the C11 and Vulkan SPIR-V 5-complex inference engine for CIX P1 (CD8180 Sky1) systems, covering 32 board-verified models (`101` scoreboard targets) across OpenAI (`/v1/*`) and Ollama (`/api/*`) HTTP serving, PrismML Bonsai 2 (2B/4B/9B) Vision, LiquidAI LFM3-1.7B (`DFlash2 B=16`) & LFM3-VL-2B native C11 hybrid vision, NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_h_moe` Mamba-2 + ReLU² MoE + GQA with ARMv9.2 SDOT + Mali-G720 GPU LM head), Ideogram 4 (9.3B Single-Stream `BFMMLA` DiT + zero-copy `mmap`-borrowed Qwen3-VL-8B NF4 + `BFMMLA` FLUX.2 32-ch KL VAE), universal modular runtime LoRA loading, `EcoSlop-9B` AI-text detection (`POST /v1/detect`), `Anima-Gem-2.9B` `v3` Text-to-Image (`TNPU0005`), MKKV v1/v2 MongrelKV page capture/injection & request-scoped L2 `literal_hints` drafting, measured speculation auto-gate + shared right-censored adaptive draft width & engine-local `TriPiSpecEconPrior` (`+3.77%` CLI paired ABBA `verdict=keep`, `+4.52%` controlled same-engine warm ABBA `19.88 -> 20.78 tok/s`) + hardened tail-skipping MoE verify mask + streaming MoE pruning (`W1` + Rec #5), real runtime hardware placement probing & NPU DAG pipelining (`W2`/`W3b`), cost-aware NVMe/PLE admission + batched completion-driven `tripi_stream_wait_ready()` waves + lock-free `tripi_stream_expire_prefetch()` + synchronized multi-wave PLE `io_uring` & dynamic `O_DIRECT` bounce stride + chunked `MADV_POPULATE_READ` PLE prewarm + scan-resistant LFU + dual-size hot/cold MoE arena (`W10`), `512 MiB` byte-bounded async disk checkpoints & causal `DiskCkptIndex`, persistent `TRM1` v2 incremental Cortex-A520 recall (`--index-dir`/`--recall-auto`/`--recall-min-score`, Ollama `/api/chat` + tool-calling + `tripi-cli` recall, `POST /v1/recall/reindex`, `X-TriPi-Recall-Sources`, and zero-dependency stdio MCP server `scripts/tripi_recall_mcp.py`), atomic KV row compaction, Hadamard-rotated 3-bit/4-bit/K8V4 KV codec (`tripi_kv_hadamard`), consolidated `TriPiExecutor`/`TriPiArena`/`TriPiVkCommon` runtime services (`R8`), default `LTO=1` + PGO builds (`R3`), paired ABBA/BAAB benchmarking (`--aa-blocks 3`), live agentic coding gauntlet (`--recall-eval`), PanVK Split-K attention crossover probe, and `MongrelDB v0.70.4`. All core subsystems, hardware packers, multimodal pipelines, and out-of-core NVMe MoE streaming are unit-tested (24 host ASan/UBSan/LSan/TSan suites) and hardware-verified on CIX P1 (`make strict-test`, `make sanitize`).

---

## Shipped in `v1.0.0` (`BOARD-VERIFIED`)

### 1. Native C11 5-Complex Runtime
- **Native C11, GLSL SPIR-V & POSIX Shell Stack:** All runtime orchestration, GGUF parsing, tokenization, offline packers, continuous batching, OpenAI HTTP/SSE serving, verification tests, and benchmarks are written in native C11 (`csrc/`) + Vulkan GLSL SPIR-V (`shaders/`) + POSIX Bash (`scripts/`).
- **Zero-Copy GGUF Reader, Tokenizer & Persistent Pack Cache (`tripi_gguf.c`, `tripi_tokenizer.c`, `tripi_pack_cache.c`, `tripi_planner.c`):** Single and split-shard GGUF v2/v3 mmap reader (`10x-19.6x` faster open), native BPE / SPM-BPE / SentencePiece Viterbi tokenizer (`66-200 us` per 512 tokens, 100% token-ID parity), architecture-aware chat templates (`qwen35`, `qwen4`, `gemma4`, `llama3`, `ernie4_5`, `harmony`, ChatML), content-hashed `~/.cache/tripi/packs/*.tpack` cache (`0.05-0.30 s` warm loads), and CIX P1 core-topology + CMA/RAM planner.

### 2. Direct-C `/dev/aipu` Zhouyi V3 NPU & Offline Compilers
- **Direct `/dev/aipu` Binary Replay (`libtripi_npu.so`, `tripi_dense27b.c`, `tripi_gemma4.c`):** Supports `TNPU0001` (MoE `q4m`), `TNPU0002` (3-Way Dense-27B `q4t` / `tern`), and `TNPU0003` (4-Complex Gemma-4 E2B `q4t` / `rco` / `q8`) via 2 ping-pong SMMU slots, `SYNC_TO_GM` on-chip GM SRAM preload, `AIPU_IOCTL_WAIT_STATUS | BUSY_POLL`, and custom [`visorcraft/sky1-zhouyi-v3-driver`](https://github.com/visorcraft/sky1-zhouyi-v3-driver) burst reads.
- **Pure-C Packers & Graph Builder (`build/tripi-pack-npu`, `build/tripi-build-tnpu`):** Byte-exact offline packers for MoE `q4m` (`MiniCPM5-15B-A2.5B`, `Qwen3.5-35B-A3B`, `Qwen4-35B-A3B`), Dense-27B (`dense-q4t`, `dense-tern`), and Gemma-4 E2B (`gemma4-q4t`, `gemma4-rco`, `gemma4-q8`).

### 3. Multi-Architecture ARMv9.2 NEON, Ternary 27B & Mali-G720 GPU Kernels
- **ARMv9.2 `USMMLA`/`SMMLA`/`BFMMLA` + Ternary `TQ1_0`/`PQ2_0` + `F16`:** Full coverage across Dense GQA, Standard MoE, Hybrid ShortConv, Pre-Attention ReLU MoE, Gated DeltaNet + Full-Attn MoE, Qwen4 (4-stream HC + streaming NVMe 3-gram PLE + QSA), 27B Dense (`Qwen3.8-27B`, `PrismML Bonsai 2.5 27B`, `Loyal AI Loyal 6GB` with lossless `explicit-post` Hadamard sign folding and NEON `vcvt_f32_f16` linear kernels), Gemma 4 E2B, `MXFP4`, `FP8`, and `MLA`.
- **Deterministic Small-M MoE Reduction & Quantized KV (`tripi_kv.inc`):** Disjoint per-assignment slot outputs eliminate thread-order nondeterminism (`1,000 -> 1` unique output hashes); `Q8_0`/`Q4_0` KV cuts 32K KV RAM by `46.9%-71.9%` while accelerating attention `1.30x-1.62x`.
- **Vulkan 1.4 Mali-G720 GPU + Linlon VPU Multimodal (`libtripi_vision.so`, `tripi_vpu.c`, `tripi_mm.c`):** Cooperative GPU LM heads for wide vocabularies, GPU ViT encoding, and hardware `/dev/video0` H.264/HEVC/MP4 DMA-BUF video decode integrated into `tripi-cli` and `tripi-server`.

### 4. Speculative Decoding, Continuous Batching & Out-of-Core NVMe Streaming
- **Pure-C Speculation Suite (`tripi_pld.c`, `tripi_drafter.c`, `tripi_safetensors.c`):** Native C loaders and lossless verification for Two-Level L1+L2 PLD, Native MTP, Hybrid PLD+MTP, DSpark, DFlash/DFlash2 (auto `k=7` on 27B dense, `k<=5` on MoE), Eagle3, opt-in SoloSpec LoRA (`--solospec`), and 8-core NEON batched stochastic verification (`0.097 ms @ B=2`, `0.173 ms @ B=4`).
- **Continuous Batching & OpenAI HTTP/1.1 + SSE Server (`tripi_scheduler.c`, `tripi_server.c`):** Multi-slot `B=1..8` batching with split-prefix caching, SSE backpressure control, Bearer auth, `<think>` splitting, and `/metrics`.
- **Tiered NVMe MoE Streaming (`build/tripi-pack-stream`, `tripi_stream.c`):** Expert-major `.tstream` packer + `io_uring` `O_DIRECT` A520 prefetch engine running `gpt-oss-120b` (`4.25 tg64`), `Qwen3.8-Flash-Next` (`7.45 tg64`), and `Qwen3-235B-A22B` inside 32 GB RAM.

### 5. Bounded-KV (`19.12 MiB` @ 1M+) & Cortex-A520 `MongrelDB v0.70.0` Recall
- **Zero-SQLite Persistent Recall (`tripi_recall.c`, `tripi_recall_plan.c`, `build/tripi-index`):** Sparse BM25, FM-Index exact substring, and HNSW semantic recall running on idle Cortex-A520 cores (`0.068 ms` FM-Index, `0.111 ms` Sparse BM25, `20/20` exact hits) plus `/v1/recall/{ingest,query,compress,range}` HTTP endpoints and recall-aware split prefix caching (`-39.84%` Turn-2 TTFT).
- **RULER 128K Verified:** At constant `19.12 MiB` resident FP16 KV on Gemma 4 E2B, lifts 10-task live RULER 128K from `0.0%` KV-only to **`90.0%` strict** retrieval-only (`100.0%` with opt-in stats) and achieves **`84.64%` Track B** (`97.27%` non-aggregation) / **`97.69%` Track C** across `1,300` fresh unseen samples on all 13 official NVIDIA/RULER tasks.

### 6. Full `v1.0.0` Board Qualification
- **15-Model / 43-Target Scoreboard (`bench/scoreboard.json`):** `43/43` passed (`0` failures, `0` NPU fallbacks) at `2600 MHz`, including head-to-head PrismML Bonsai 2.5 27B vs Loyal AI Loyal 6GB (`25.45-25.57 pp512`, `9.00x` `llama.cpp`).
- **Automated Verification:** Clean `make clean && make -j8 all` (`0` compiler warnings), `make strict-test` (`24/24` PASS, `0` skipped, `0` failed), and `make sanitize` (ASan + UBSan clean).

---

## Shipped in `v1.0.1` - `v1.0.2` (`BOARD-VERIFIED`)

- **NPU Tooling, Prebuilt Bundles & Core Kernels:** Added 12 prebuilt weight-free `TNPU0001` (MoE) and `TNPU0002` (Dense-27B) release assets, GGUF-direct Gemma-4 `.tnpu` graph compilation (`tripi-build-tnpu --mode gemma4` without `.npz`), Dense-27B `tscale` enforcement, GQA M=1 Flash-Decoding (`1.8x-3.3x` faster attention at 4K-8K), A520 linear recall vectorization (`3.2x-4.1x`), and zero-alloc warm decode verification.

---

## Shipped in `v1.1.0` (`BOARD-VERIFIED`)

- **27B Ternary & Dense NPU+Spec Breakthrough (`+26%` to `+52%` GeoMean):** Phase-adaptive `7T <-> 8T` threading (`tripi_v2_set_active_threads` parking `cpu0` during NPU prefill and waking all 8 A720 cores for CPU decode/verify), calibrated speculation draft widths (`F8`), and 8-core ARMv9.2 ternary verification lift **Bonsai 2.5 27B** (`NPU + MTP`) `6.38 -> 8.55 tok/s` GeoMean (`+34.0%`, `math 9.37`, `pp512 25.59`), **Loyal 6GB** (`NPU + DFlash2`) `5.64 -> 8.47 tok/s` GeoMean (`+50.2%`, `math 10.23`, `pp512 25.51`), and **Qwen3.8-27B** (`NPU + GPU + DFlash2`) `4.30 -> 5.42 tok/s` GeoMean (`+26.0%`, `pp512 17.08`).
- **Built-in Auto-MTP Default, Fleet Speculation & Fused Top-K Logits:** `tripi-cli` and `tripi-server` now auto-enable lossless built-in GGUF MTP (Bonsai 2.5 `blk.64`, Qwen4 `blk.40`) on greedy `max_new > 1` runs (`--no-spec` disables; `--mtp` forces ON), with exact `"length"` vs `"stop"` `finish_reason` handling. Calibrated `drafter_k` lifts Gemma 4 E2B DSpark `+24.7%` to `+32.4%` (`42.47 / 38.07 / 28.29 tok/s`) and Qwen3-30B DSpark `+35.1%`; fused parallel `Q8_0` top-k logits (`TRIPI_W2_FUSED_TOPK=1`) lift sampled Gemma-4 decode `+10.2%` to `+16.8%` with exact parity.
- **Serving, Scheduler & Runtime Topology:** Mixed prefill/decode continuous batching, SSE lock/JSON cleanup, deterministic stochastic yield parity, tamper-checked persistent session checkpoints (`0.46 MiB`, exact cold restore), runtime ACPI/DT big/little CPU topology and GPU devfreq discovery (`perf_mode.sh` + runtime thread pinning), and verified multi-instance concurrent serving rules.
- **NVMe Streaming:** Dual-priority `demand_q`/`prefetch_q` `io_uring` scheduler with queued-prefetch promotion, `eventfd + IORING_OP_POLL_ADD` wakeup, and fail-closed CRC/I/O cache unmapping (`gpt-oss-120b` `+8.4% pp512` / `+9.9% tg64` to `4.67 tok/s`; `Qwen3.8-Flash-Next` `-4.6 GiB` RSS and `-15.6%` p99).
- **Vision, Quant Kernels, Hashing & Qwen4 Split:** Runtime-dispatched ARMv9 SHA2 crypto extensions (`8.7x-10.3x` faster SHA-256, `1,863 MiB/s`), parallel NEON vision quantization + clamping, fused RoPE + head-major KV packing, Mali-G720 `F16`/`Q8_0` vision offload (`-19.6%` Qwen3.8-F16, `-18.9%` Bonsai-Q8_0), `IQ1_M` / `Q2_K` SMMLA + fused Qwen3.5 GDN + Zhouyi V3 `dense-q4t` `SWIGLU_UPJ_V2` support, `prefill_q4_hetero` honoring `--split-e` (`+9.8%` Qwen4-35B-RCO prefill vs CPU), and CIX P1 simultaneous-load bandwidth planner (`B6`).
- **Build Graph, Shared-Library ABI, Relocatable Packaging & MongrelDB `v0.70.1`:** Object-file `-MMD -MP` build graph (`43` objects vs `99`, `0` warnings) with optional `ccache`, `SONAME` (`libtripi_*.so.1`) + load-time `tripi_v2_check_abi()`, `-fvisibility=hidden` + explicit linker `--version-script` export maps (zero symbol preemption), 11 orphan shaders pruned (`32` live), `$ORIGIN`-relative library/shader resolution + safe `make install`/`uninstall`, `MongrelDB v0.70.1`, `16/16` ASan+UBSan PASS, and `33/33` strict-board tests PASS.

---

## Shipped in `v1.2.0` (`BOARD-VERIFIED`)

- **Native LoopRes Recurrent-Depth Architecture (`sabicap/sabi-noema-1.5`, 96 Effective Layers):** Parses and validates `<arch>.loopres.*` GGUF metadata and FP32 router tensors (`loopres.*`), failing closed if metadata/tensors are invalid or present on an unsupported architecture so Pass 2 is never silently skipped.
- **FP32 Multi-Head Depth-Attention Router & `A_FULL` Virtual State Slots (`csrc/tripi_v2.c`):** Allocates separate Pass-2..R KV cache, ShortConv, and Gated DeltaNet states (`nl_mem = nl + (R-1)*(loop_end-loop_start)`) with full speculative snapshot, rollback, replay, tree-verify path compaction, and `Q8_0` KV reallocation support. Uses 4-token-per-weight-row tiled `a_q`/`b_q` query projections and linear `vld1q_f32_x4` value mixing.
- **3-Way Zhouyi V3 NPU + Mali-G720 GPU Head + Stock `Qwen3.8-27B-DFlash2` (`csrc/tripi_dense27b.c`):** Loops physical layers `[16..48)` across the existing 64-layer NPU WBUF (`6,016 MiB`, zero extra NPU RAM, collision-free `47 -> 16` ping-pong wrap, bit-compatible with Qwen3.8-27B's prebuilt weight-free `TNPU0002` graph) with exact post-Pass-`R` and post-exit aux hidden-state capture for zero-retraining `DFlash2` speculation (`10.12 tok/s pp512` plain / `10.00` spec, **`3.91* tok/s`** chat `tg128` GeoMean, **`5.05*`** math, `16/16` exact greedy parity).
- **Hardened Verification & Tooling:** LoopRes telemetry in `tripi-cli --inspect`, `tripi-server /health`, and `tripi-bench` (`sabi-noema-1.5-{cpu,accel}-{plain,spec}`), chunk-safe `tripi_v2_moe_get_last_x` for `n > 64` GPU-head prefills, fail-closed batch/slot/MoE-NPU guards, `17/17` `make sanitize` (ASan+UBSan) PASS, and `34/34` `make strict-test` PASS (`0` skipped, `0` failed).

---

## Shipped in `v1.3.0` (`BOARD-VERIFIED`)

- **Six-Model Architecture & 5-Complex Expansion (`22` Models / `63` Verified Targets):** Added native runtime, NPU packing/compilation, verification (`35/35` strict-board, `18/18` ASan+UBSan), and unified `tripi-bench` scoreboard coverage (`bench/scoreboard.json`, `63/63` PASS, `0` fallbacks) for **Matilda Quokka 1 (`40B`, `96L` + FP32 Affine Relay, `TNPU0002` + GPU Head)**, **Nanbeige4.3-3B (`22L` x2 Loop + SentencePiece BPE-by-score + `TNPU0002` + DFlash2)**, **LFM3-1.7B (7-tap ShortConv + SWA + scalar gate + partial RoPE)**, **NVIDIA Nemotron-3.5-Bolt-E4B-4GB (Gemma-4 E4B `TNPU0004` + `M=1..12` Valhall `Q4_g128` 3-way GPU Head + Vision + DFlash)**, **FLUNG-8B (TextDiT continuous-latent flow-matching block-diffusion `L=128` + `Q5_1`/`Q4_1` + balanced `flung-q4t` `TNPU0002`)**, and **ZAYA1.5-8B-Diffusion (`40L` `16E top-1` CCA + EDA + skip-expert + `TNPU0001` + GPU Head + opt-in lossless `single_forward`)**.

---

## Shipped in `v1.4.0` (`BOARD-VERIFIED`)

- **SmolSwarm-9B 3-Way Acceleration & `B=1..8` Batched Engine (`23` Models / `67` Targets):** Enabled continuous batching (`can_batch=true`), automatic `Q8_0` KV (`2,176 MiB` at `128K` context), balanced `TNPU0002` `npu-q4t` auto-discovery (`ff_npu=5632, attn_npu=4096, wo_npu=1536`), Mali-G720 GPU LM head, additive `tripi_engine_batch_forward` / `tripi_engine_head_batch_argmax` / `tripi_engine_batch_mtp_draft` APIs, and `mmproj-BF16.gguf` vision (`45.97 pp512`, `8.97` plain / `9.15*` PLD GeoMean, `23.20 agg tok/s` engine `B=4`).
- **OpenAI Tool Calling, Pi / `pi-swarm` Compatibility & 4-Agent Prefix-Checkpoint Serving:** Added `csrc/tripi_tools.{h,c}` for exact Qwen3.5/SmolSwarm `chat_template.jinja` rendering and non-streaming + SSE `delta.tool_calls` XML `<tool_call>` parsing, Pi provider flags (`--alias`, `--jinja`, `--ctx-checkpoints`, `-np`, `stream_options.include_usage`), and longest-prefix GDN+KV turn-boundary checkpoint reuse (`22.16 agg tok/s` at `B=4`, `7.7x-8.5x` faster Turn 2/3 TTFT, `2.30x` faster 4-agent wall time).
- **Codebase Modularization & Reliability Hardening:** Atomic crash-safe `tripi-pack-stream` publication (`csrc/tripi_io.c`), unified request-scoped stop-string matching (`csrc/tripi_stop_match.c`) across direct/scheduled/batched/migrated modes, shared speculative emission and isolated sampler (`csrc/tripi_sampler.c`), decomposed `tripi_engine_{backend,load}.c` / `tripi_generate.c` / `tripi_v2_{pack,attn}.c`, and modular `tests/test_*.c` verification (`47/47` `make strict-test`, `28/28` `make sanitize`, `0` ABI regressions, `0` repeatable regressions across all `63/63` prior fleet targets).

---

## Shipped in `v1.5.0` (`BOARD-VERIFIED`)

- **`summerAIO/pixelLM-10M` Tokenizer-Free Byte-Level Backend (`24` Models / `71` Targets):** Direct `model.safetensors` + `config.json` loading (`csrc/tripi_pixel.{h,c}`, `TRIPI_FAMILY_PIXELLM`), `24` virtual global KV layers + `6` local KV layers, load-time precomputed global AdaLN (`252 KiB`), persistent 8-core Cortex-A720 worker pool with `Q8_0` SDOT (`M=1`, global `W3` `K=1232 -> 1248` pad, `257 -> 264` masked channel heads), `I8MM SMMLA` stage-grouped continuous batching (`B=1..64`), adaptive byte-level PLD, identity byte tokenizer (`TRIPI_TOK_MODE_BYTES`, RFC-3629 UTF-8 FSM & SSE buffering), empty-prompt learned BOS, and `768`-byte context enforcement (`7,412 B/s` single-stream `Q8_0` = `1,853 tok-eq/s`, `18,144 agg B/s` `B=8` `I8MM` = `4,536 tok-eq/s`, `38 MiB` RSS).
- **Qwen JSON Tool Calls & OpenAI Chat Completions Compatibility:** Added JSON `<tool_call>` parsing and incremental SSE `delta.tool_calls` streaming alongside Qwen3.5 XML, Qwen4 (JSON default, XML opt-in) and ChatML JSON prompt renderers, `tool_call_id` result ordering, `tool_choice` enforcement + `parallel_tool_calls: false` early stop, top-level `reasoning_effort`, post-generation JSON Schema subset validation for `response_format` and `function.strict`, `prompt_tokens_details.cached_tokens` + separate SSE usage chunk, `GET /v1/models/{id}`, OpenAI error `code`/`param` on unsupported fields, `40/40` ASan+UBSan `make sanitize` PASS, and `61/61` `make strict-test` PASS (`0` ABI/perf regressions).

---

## Shipped in `v1.6.0` (`BOARD-VERIFIED`)

- **Muse Glimmer 1.5 30B Full 3-Way Acceleration & Serving (`25` Models / `75` Targets):** Added 52-layer `muse-glimmer` hybrid 3:1 SWA/NoPE gated-attention text engine with unit-weight embedding RMSNorm, sandwich post-norms (`1e-8`), `logit_scale=1/sqrt(26)`, `final_logit_softcapping=20.0`, 3-Way Zhouyi V3 NPU (`TNPU0002` `dense-q4t`, `0` fallbacks), Mali-G720 GPU LM Head, official DFlash-2 lossless speculation (`13.27 pp512`, `5.61* tok/s` GeoMean, `6.57*` math, `tau_gm=2.95`), `inkling2`/`llama4` BPE pre-tokenizer, byte-exact `chat_template.jinja` rendering (`reasoning_effort`, `esc()` neutralization), and non-streaming + SSE streaming ATEM XML tool calling (`65/65` `make strict-test`, `make sanitize` 100% PASS, `0` ABI/perf regressions).
- **25-Model Documentation Catalog (`docs/models/`) & CIX P1 Board-Agnostic Framing:** Shipped `docs/models/README.md` + 25 uniform 4-section per-model guides linked from `README.md`, `docs/QUICKSTART.md`, and enforced in `CONTRIBUTING.md`, with CIX P1 (Sky1) board-agnostic framing across user-facing docs.

---

## Shipped in `v1.7.0` (`BOARD-VERIFIED`)

- **`zamay/Anima-Gem-2.9B` Text-to-Image Engine, Zhouyi V3 `TNPU0005` & `BFMMLA` Wan 2.1 VAE (`26` Models / `78` Targets):** Added TriPi's first full text-to-image pipeline: direct C11 HF `tokenizer.json` loaders (Qwen2/3 BPE + T5 Unigram), `Qwen3-0.6B` (`cos=1.0000000`) + 6-layer `AnimaLLMAdapter` (`cos=1.0000000`), 40-layer `CosmosTransformer3DModel` DiT (`Q8_0`, `USMMLA Q4_t`, `BF16`, batched CFG, cached cross-attn K/V, FlowMatch Euler + 16-step DPM++ 2M + opt-in `--teacache`), Zhouyi V3 `TNPU0005` (`geoms=48,144,288`, `tile_m <= 288`, A520 ioctl pin + 8x A720, `0` fallbacks; `19.96 s/step` `512x512`, `3.54 GiB` HWM), opt-in Mali-G720 GPU FP16 Flash-Attention (`cos=1.000000`), exact `T=1` 2D-collapsed `BFMMLA` Wan 2.1 VAE (`113.6 s -> 7.51 s`, `15.1x` speedup, `cos=0.9999979`), zero-dep C11 PNG/Base64 encoder, `tripi-cli --image-out`, OpenAI `POST /v1/images/generations` (`b64_json`), and `docs/models/anima-gem-2.9b.md`.
- **MongrelDB `v0.70.2` Upgrade & Verification Gate:** Upgraded Cortex-A520 persistent recall to `MongrelDB v0.70.2` (`TRIPI_MONGRELDB_VERSION="0.70.2"`), verified `69/69` `make strict-test` PASS, `make sanitize` 100% PASS, `0` warnings, `0` ABI removals, and `0` regressions.

---

## Shipped in `v1.7.1` (`BOARD-VERIFIED`)

- **MongrelDB `v0.70.3` Upgrade:** Updated `TRIPI_MONGRELDB_VERSION` (`"0.70.3"`) and runtime/test/doc references to official `visorcraft/MongrelDB v0.70.3` (selective filtered ANN exact-scoring and columnar range visibility), verified on board with `recall_mongreldb_a520`, 128K needle rescue, and zero-regression benchmark checks.

---

## Shipped in `v1.7.2` (`BOARD-VERIFIED`)

- **SuperMuse Glimmer 1.5 & Full Muse Glimmer Vision Encoder (`27` Models / `82` Targets):** Added `TRIPI_VIS_ARCH_MUSE_GLIMMER` (50L ViT, dual temporal patch conv, half-pixel bilinear pos-embd, sparse `32x32` window attention, 1-indexed NORM 2D RoPE, NEON `GELU_ERF`, `K > 8192` `BFMMLA` fix for `FF=8960`, chunked Mali-G720 GPU co-execution, channel-outer pixel-shuffle, 3-layer `BF16` projector, aspect-preserving `muse_glimmer_grid_size()`, `<|image_start|>`/`<|image|>`/`<|image_end|>` splicing), fused multi-output attention linear batch (`v2_linear_multi_batch`), multi-cache `muse-glimmer` NPU auto-discovery, `gguf_is_2d()` trailing-unit-dim packer support, and `docs/models/supermuse-glimmer-1.5.md`. Board-verified on 32 GB CIX P1 (`70/70` `make strict-test`, `47/47` `make sanitize`, `0` compiler warnings, `0` NPU fallbacks): **`14.20 tok/s pp512`** (`+56.9%` vs CPU `9.05`), **`5.42* tok/s` chat `tg128` GeoMean** (`+159.3%` vs CPU `2.09`, **`6.71*`** math, `tau_gm=2.86`), live 50L ViT vision (`14.64 s` end-to-end on `512x512` PNG -> `532x532` `361` visual tokens), and `+1.6%` faster base `muse-glimmer-1.5-accel-spec` (`5.70*` GeoMean).

---

## Shipped in `v1.7.3` (`BOARD-VERIFIED`)

- **`qwen4exp` Chat Template Metadata Auto-Detection & `--template` Help (`#3`):** Added `tripi_chat_detect_template()` and `tripi_tok_default_template()` to inspect GGUF `tokenizer.chat_template` metadata for `arch=qwen4exp`, automatically routing `Qwen3.8-Flash-Next` to `qwen35` (preventing unclosed reasoning monologues from Qwen4's `Reasoning effort is set to off.` / `<think></think>` format) while keeping `Qwen4-35B-A3B` on `qwen4` unchanged. Propagated `default_template` through `TriPiEngineInfo`, `tripi-cli` (including `--inspect`), `tripi-server` (startup banner + routing), and `tripi-bench`, documented `--template` and `qwen35` in `tripi-server --help`, `tripi-cli --help`, and `csrc/tripi_tokenizer.h`, and added `qwen4exp_chat_template_detect` (`71/71` `make strict-test`, `48/48` `make sanitize`).

---

## Shipped in `v1.8.0` (`BOARD-VERIFIED`)

- **Universal Modular Runtime LoRA & EcoSlop-9B (`ecogpt/dualdet-v3-9b` by EcoGPT) AI-Text Detector (`28` Models / `87` Targets):** Added model-agnostic, format-agnostic runtime LoRA loading (`csrc/tripi_lora_types.h`, `csrc/tripi_lora.{h,c}`) supporting HuggingFace PEFT SafeTensors (`adapter_config.json`, `alpha_pattern`, `rslora`, automatic Qwen3.5 GDN V-head layout reordering) and `llama.cpp` GGUF LoRA adapters with multi-adapter stacking (up to 8 adapters via repeatable `--lora <path[:scale]>`) and ARMv9.2 `BF16` `BFMMLA` acceleration (`+11%` faster and `2x` smaller RAM than `F32`, only `3.4%` overhead vs offline-merged `Q8_0`) across `DENSE`, `MOE`/GDN/ShortConv, `QWEN4`, `GPTOSS`, and `FLUNG-8B`. Added pure-C11 `MultiScalePool` + 3 Platt-calibrated MLP heads (`csrc/tripi_detect.{h,c}`), `tripi_v2_moe_prefill_all_h()`, `--detect-heads`/`--detect-meta`, and `POST /v1/detect` (single + batch up to 16, strict UTF-8 / 24,000 UTF-16 / 4,000-word / `<= 160,000` byte validation, raw-input SHA-256, zero user-text logging). Board-verified on 32 GB CIX P1 (`75/75` `make strict-test`, `51/51` `make sanitize`, `0` compiler warnings, `0` NPU fallbacks, `8/8` label + `passes_both` agreement vs upstream PyTorch BF16): **`47.23 pp512`** / **`46.05 pp1536`** (`5.46 docs/min`, `3,485 MiB` RSS) on `accel-q4`, **`42.88` / `41.88 tok/s`** (`max |dp| = 0.0031`) on `cpu-q8`, **`41.41` / `40.53 tok/s`** (`max |dp| = 0.0026`) on `lora-q8`, and added `docs/models/ecoslop-9b.md`.

---

## Shipped in `v1.9.0` (`BOARD-VERIFIED`)

- **Ollama-Compatible HTTP API, 3 New Board-Verified Model Families (`31` Models), Efficiency Plan (`W1–W10` / `R1–R8`), & Peer-Reviewed Fault-Isolation Hardening:**
  - Exposed full Ollama-compatible `/api/*` endpoints (`/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/generate`, `/api/chat`, `/api/embed`, `/api/embeddings`) alongside OpenAI `/v1/*` on `tripi-server` via shared `tripi_server_http` and `TriPiScheduler`.
  - Board-verified **PrismML Bonsai 2 (2B/4B/9B) Vision** (`2B` `237.02 pp / 52.81 tg`, `4B` `89.02 pp / 25.17 tg`), **NVIDIA Nemotron-Labs-Cascade-3-30B-A3B** (`nemotron_h_moe` `Q4_K_M`: `2.44 pp64 / 2.31 tg128`, `<think>` + XML `<tool_call>`), and **Ideogram 4 NF4** (`9.3B` DiT + streaming 36-block/13-tap Qwen3-VL-8B NF4 + FLUX.2 32-ch KL VAE: `196,947 B` `256x256` RGB8 PNG, `10.5 GB` RSS).
  - Shipped W1 speculation auto-gate (`+21.4%` Qwen3-30B-A3B, `+15.6%` Nemotron Bolt E4B) + opt-in multi-width adaptive draft (`k=0..4`), W2 placement + W3b NPU DAG pipelining (`+9.1%` Muse Glimmer), W4 dense-27B continuous batching + PixelLM `B=64`, W8 Anima TeaCache, W9.1 batched top-k sampler, W10 cost-aware NVMe/PLE admission (`+1.2%` / `-759 MiB` RSS GPT-OSS), R3 LTO+PGO (`+5.9%` decode, `+26.8%` prefill, `-49.4%` `.text`), R8 runtime consolidation (`TriPiExecutor`/`TriPiArena`/`TriPiVkCommon`), paired ABBA/BAAB `--paired-ab` benchmarking, compile-only `scripts/run_agent_gauntlet.sh`, and `AGENTS.md`.
  - Closed all P0 correctness & fault-isolation blockers across 4 Codex peer-review passes (Qwen4 full-vocab CPU head fallback, authoritative callback `nt` range splitting, bounded `4.0 s`/`5.0 s` GPU waits with `gc_faulted`/`gpu_head_faulted`/`VisGpuCtx.faulted` quarantine and NPU doorbell draining, Ideogram 4 cross-component latent geometry / NF4 metadata / strict JSON config / 4 GiB encoder budget hardening). Verified on 32 GB CIX P1 (`77/77` `make strict-test`, `100%` `make sanitize`, 15/15 host ASan/UBSan/LSan/TSan suites).

---

## Shipped in `v1.10.0` (`BOARD-VERIFIED`)

- **Cascade-3 ARMv9.2 CPU SDOT (`4.82x`/`4.42x`) + Mali-G720 GPU LM Head (`+28.3%` over SDOT CPU) (`csrc/tripi_nh_quant.inc`, `csrc/tripi_nemotron_h.c`):** Added strict-C11 1-row and 4-row ARMv9.2 `vdotq_s32` quantized-activation matvec kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q4_0`, `Q8_0`), once-per-token MoE activation reuse, and optional Mali-G720 GPU LM head offload (`--gpu-head-frac 0.25`) with full-vocab CPU fallback (`TRIPI_NH_QUANT_ACT=0` preserves the exact FP32 activation reference). Board-verified on 32 GB CIX P1 (`Q4_K_M`): `tripi-bench` (CPU SDOT) `pp512 2.44 -> 11.77 tok/s (4.82x)` and `tg128 2.31 -> 10.20 tok/s (4.42x)`; paired 32-token CLI `2.19` (FP32 ref) -> `6.92` (SDOT CPU, `3.16x`) -> `8.88 tok/s` (`--gpu-head-frac 0.25`, `4.05x` vs FP32 ref / `+28.3%` over SDOT CPU, `32/32` bit-exact vs SDOT CPU).
- **W2 Real Runtime Phase Placement Probing & v2 Cache (`csrc/tripi_placement.{h,c}`, `csrc/tripi_engine_c.c`):** Wired `TRIPI_AUTOTUNE=1` (`tripi_placement_probe_phase`) into `tripi_engine_load` for real hardware timing of CPU vs NPU/GPU phases with positive NPU execution proof, strict 4/4 GPU decode completion checks, shared-executor single-instance lock isolation (`g_v2_pool_ref_mu`), explicit user NPU/GPU policy preservation, and hardware capability validation on v2 cache reload.
- **Opt-In Tail-Skipping Speculative MoE Mask (Rec #5, `csrc/tripi_spec_moe_mask.h`), Adaptive Draft Width Opt-In & Eagle3/PLD Accounting:** Added `TRIPI_SPEC_MOE_MASK` (`0` default; `=1` streaming, `=force` resident) setting low-confidence tail draft rows to `top_ids = -1, top_wts = 0.0f` with caller-owned replay above the authoritative LM head (`48/48` bit-exact on `Qwen3.5-35B-A3B-UD-IQ2_XXS` + DSpark at `thresh=0.10` and `0.95`). Made adaptive draft width (`k=0..4`) opt-in (`TRIPI_SPEC_ADAPT_K=1`), fixed PLD width attribution & Eagle3 post-emission accounting, capped streamed Eagle3 away from `k=2`, and set `--paired-ab` default `--aa-blocks 3` with inconclusive-verdict reporting.
- **W10 Background PLE Prewarm, Read-Only Telemetry & Default `LTO=1` (`csrc/tripi_stream.c`, `Makefile`):** Wired `admit_prewarm` background mmapped PLE page-cache prewarm with atomic stop, direct-I/O bounce-buffer serialization, `O(n log n)` prefill PLE chunk dedup, and read-only `-1.0` sentinel telemetry getters. Flipped `Makefile` release default to `LTO ?= 1` (`ZERO_WARNINGS` on ARM64 CIX P1, `77/77` `make strict-test`, `100%` `make sanitize`, 16/16 host ASan/UBSan/LSan/TSan suites).

---

## Shipped in `v1.11.0` (`BOARD-VERIFIED`)

- **Ideogram 4 `BFMMLA` DiT (`5.16x`) & FLUX.2 VAE (`22.67x`) Acceleration (`csrc/tripi_ideogram4.c`):** Persistent `I4ThreadPool`, 4-row × 8-token ARMv9.2 `BFMMLA` GEMM across all 7 linear weight dtypes with zero-division block-strided NF4 unpacking (`TRIPI_I4_FP32_REF=1` fallback), and L2-blocked threaded `BFMMLA` im2col Conv2D + threaded GroupNorm/Attention for FLUX.2 VAE. Board-verified on 32 GB CIX P1 (`256x256`): DiT `136.64 -> 26.49 s/step` (`5.16x`), VAE `58.10 -> 2.56 s` (`22.67x`), 1-step E2E `229.09 -> 54.81 s` (`4.18x`), `12,433 MiB` HWM (zero extra permanent weight RAM).
- **PrismML Ternary Bonsai 2 9B Vision (`csrc/tripi_bench.c`, `bench/scoreboard.json`):** Staged and benchmarked `Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf` + `mmproj-Q8_0` (`384x384` -> `576` vis / `622` tot tok, `runs=3`): CPU `11.27 s` ViT / `64.91 pp` / `15.85 tg128`; Accel-Spec (Mali ViT `0.24` + MTP) **`10.31 s` ViT (`-8.6%`)** / `64.08 pp` / **`25.87* tg128` (`+63.2%`, `tau=2.82`)** (`31` models / `96` targets in `bench/scoreboard.json`).
- **Hadamard-Rotated KV Codec (`csrc/tripi_kv_hadamard.{h,c}`):** Exported NEON+C11 FWHT (`TRIPI_KV_HAD4`, `TRIPI_KV_HAD3` 3-bit Gaussian Lloyd-Max `5.12x`, `TRIPI_KV_K8V4_HAD`) + exact BF16 recent-token ring (`TriPiKvHybridCache`, `219/219` ASan+UBSan+LSan PASS).
- **Opt-In Streaming MoE Pruning, Scan-Resistant LFU & Dual-Size Hot/Cold Arena (`csrc/tripi_moe_prune.h`, `csrc/tripi_stream.{h,c}`):** Strictly opt-in `TRIPI_MOE_PRUNE=singleton|safehighk` (`+7.6%` on forced-streamed `Qwen4-35B-A3B` `--stream --cache-gib 4 --mtp`, `TRIPI_SPEC_MOE_MASK=1` `100%` bit-exact), scan-resistant prefill LFU, and `tripi_stream_create_dual()` hot/cold arena preserving `312`-byte `TriPiStreamStats` ABI.
- **Live Agentic Coding Gauntlet & PanVK Split-K Crossover Probe (`scripts/run_agent_gauntlet.sh`, `scripts/run_panvk_splitk_probe.sh`):** Live CIX P1 gauntlet baseline (`3/3 PASS`, `43.31 s` on `SmolSwarm-9B-Q4_K_M + NPU` -> `bench/agent_gauntlet_baseline.json`) and live Mali-G720 MC10 (Mesa `26.2.8-2`) Split-K crossover sweep (`24/24` correct `max_abs_err <= 5e-6`, `f16 M=1` GPU wins at `2048`/`4096` `1.20x`/`1.63x`, CPU `1.10x–5.7x` faster at `M=4/8` & `q8_0` -> `bench/panvk_splitk_crossover.json`).

---

## Shipped in `v1.11.1` - `v1.11.4` (`BOARD-VERIFIED`)

- **Direct GGUF `Q4_K` / `Q6_K` Fused FP32 Logits & Top-K Kernels (`csrc/tripi_cix.{h,c}`, `csrc/tripi_gemma4.c`):** Added NEON `tripi_q4_k_fp32_logits`/`topk` and `tripi_q6_k_fp32_logits`/`topk` bound into `TriPiCixOps`, Gemma-4 bounded-KV prefix resume, opt-in `TRIPI_G4_PEN_SPEC=1`, and server `assistant_prefill` + `/health` KV telemetry.
- **MongrelDB `v0.70.4` Upgrade & `Anima-Gem-2.9B-v3` Default Auto-Detection:** Upgraded recall dependency to official `visorcraft/MongrelDB v0.70.4` (100% C FFI ABI compatible) and updated Anima-Gem-2.9B checkpoint discovery to prefer `Anima-Gem-2.9B-v3.safetensors` (`19.93 s/step` `512x512` `accel-q4`, `0` fallbacks, live BF16 parity `Q8 cos=0.999759`, `Q4_t cos=0.980994`).

---

## Shipped in `v1.12.0` - `v1.12.2` (`BOARD-VERIFIED`)

- **Hardened PLE `io_uring` Wave Loop, Dynamic `O_DIRECT` Bounce Stride, Chunked `MADV_POPULATE_READ` & Unified Multi-Slot Qwen4 PLE (`csrc/tripi_stream.c`, `csrc/tripi_qwen4.inc`):** Guarded `io_uring_get_sqe()` NULL returns, partial/error `io_uring_submit()`, `-EINTR` retries, CQE bounds, locked `ps->io_mu` around `ps->ring_ready` checks/teardown, replaced the hardcoded `8192`B `O_DIRECT` bounce stride with dynamic `slot_stride = align_up(rb + 4096, 4096)` + short-at-EOF handling, added cancellable chunked `MADV_POPULATE_READ` (`TRIPI_PLE_PREWARM_MODE=0/1/2`), and unified multi-slot `q4_ple_apply_multi()` with explicit error propagation.
- **Batched Completion-Driven Streamed MoE Waves & Exact Prefetch-Expiry Accounting (`csrc/tripi_stream.{h,c}`, `csrc/tripi_qwen4.inc`, `csrc/tripi_v2.c`, `csrc/tripi_gptoss.inc`):** Added `tripi_stream_wait_ready()`, compacted `active_ks` with adaptive `target_chunks` (`8`/`6`/`4` across `8x A720`), lock-free `pq_count_atomic` fast path + `cap_waiters`-gated `cv_done` wakeup in `tripi_stream_expire_prefetch()`, and exact `prefetch_issued`/`prefetch_requested_bytes` rollback (preserving `312`-byte `TriPiStreamStats` ABI). Clean idle paired A-B-B-A (`v1.11.4` → `v1.12.1`, `64/64` bit-exact): `Qwen3.8-Flash-Next` warm `pf0` **`+18.0%`** (`1.96 -> 2.32 tok/s`), `pf4` **`+2.9%`**; `Qwen4-35B-A3B` warm plain `pf4` **`+3.4%`**, warm MTP `pf4` **`+2.6%`** (`+11.6%` mean).
- **Speculative Economics Upgrade, Linear MoE Mask Hardening & Atomic KV Compaction (`v1.12.2`, `csrc/tripi_spec_econ.h`, `csrc/tripi_spec_moe_mask.h`, `csrc/tripi_generate.c`, `csrc/tripi_kv.{h,inc}`, `csrc/tripi_sequence.c`):** Fixed Qwen4 MTP terminal error checking, Eagle3 callback timing & cooperative yield, explicit pass classification (`WARMUP`/`TRANSITION`/`PROBE`/`STEADY`/`TRUNCATED`), shared right-censored acceptance with Beta(1,1) 1-SE `k=0` parking and engine-local `TriPiSpecEconPrior` reuse (`qwen3-30b-a3b-cpu-spec` paired ABBA **`+3.77%`** `verdict=keep`, controlled same-engine warm ABBA **`+4.52%`** `19.88 -> 20.78 tok/s`, `qwen4-35b-rco-cpu-spec` neutral `-0.08%` median), lossless MoE mask vs approximate pruning mutual exclusion & break-even `TriPiSpecMoeMaskEcon` gate, opt-in Qwen4 MTP margin calibration, and atomic overflow-safe KV row compaction (`77/77` `make strict-test`, `53/53` ARM64 `make sanitize`, 21 host sanitizer/TSan suites).
- **Token-Budgeted & Rank-Restored `--recall-dir` Packing + Gauntlet `--recall-eval` (`v1.12.2`, `csrc/tripi_recall_plan.{h,c}`, `csrc/tripi_server.c`, `scripts/run_agent_gauntlet.sh`):** Restored post-stitch retrieval rank (`best_rank`, `hit_count`), replaced equal `max_chars / ns` splitting with strict rank-weighted harmonic budgets + non-aborting IDF line picker, budgeted recall against `min(tmax, effective_context_window) - base_prompt_tokens - gen_headroom` verified with `tripi_tok_encode` (zero recall-induced HTTP 400 overflows), bounded raw-hits fallback, and added reproducible `--recall-eval` tasks to the agentic gauntlet.
- **Byte-Bounded Async Disk Checkpoints & Causal Prefix Index (`csrc/tripi_scheduler.c`):** Offloaded checkpoint SHA-256, atomic write, `fsync()`, and `rename()` onto a `512 MiB` byte-bounded background worker thread with strictly causal longest-complete-prefix `DiskCkptIndex`, save-in-flight coherence, and submit-time async pre-read with `req_gen` stale discard on cancel (`16/16` + 40-seed + TSan `0` races).
- **Ideogram 4 Zero-Copy `mmap` Borrow & `MADV_WILLNEED` Lookahead (`csrc/tripi_ideogram4.c`):** Alignment-checked `borrowed_weight` in the 36-block / 13-tap Qwen3-VL-8B streaming encoder + next-block `MADV_WILLNEED` lookahead cut CIX P1 peak RAM by **`-14.5%`** (`14,288 -> 12,214 MiB`, `-2.07 GiB`), 1-step E2E by **`-9.5%`** (`44.48 -> 40.23 s`), and 4-step by **`-13.3%`** (`124.00 -> 107.55 s`) with exact `196,947 B` PNG parity.

---

## Shipped in `v1.13.0` (`BOARD-VERIFIED`)

- **Persistent `TRM1` v2 Cortex-A520 Recall Usability Stack (`Tier 1–3`, `csrc/tripi_recall.c`, `csrc/tripi_recall_plan.{h,c}`, `csrc/tripi_server.c`, `csrc/tripi_server_http.{h,c}`, `csrc/tripi_ollama.{h,c}`, `csrc/tripi_index.c`, `csrc/tripi_cli.c`, `scripts/tripi_recall_mcp.py`):**
  - Added checksummed `TRM1` v2 sidecar persistence (DF tables, chunk coordinates, file manifest, and chunk tombstones), identifier sub-tokenization (`snake_case`, `CamelCase`, `UTF-8`), sub-token boundary matching, multi-signal top-K re-ranking, mixed symbol+NL query fusion, and deferred bulk `mdb_table_flush()` + A720 BPE tokenization affinity (`38.6x` faster cold `--index-dir csrc`: `254.96 s -> 6.61 s` for `172` files / `7,720` chunks, `embed_dim=128`; incremental `POST /v1/recall/reindex` in **`4.50 ms`**).
  - Wired `--index-dir <path>`, `--recall-auto`, `--recall-min-score <f>` (default `2.5` with casual single-word suppression), `POST /v1/recall/reindex`, `tripi-index --update`, `tripi-cli --recall-dir`/`--index-dir`, Ollama `/api/chat` recall, tool-calling + recall coexistence, `X-TriPi-Recall-Sources` (`Access-Control-Expose-Headers`) + `tripi_stats.recall`, and the zero-dependency stdio MCP server (`scripts/tripi_recall_mcp.py`, 5 tools).
  - Board-verified on 32 GB CIX P1 (`SmolSwarm-9B-Q4_K_M + NPU`, `--tmax 2048`): `--recall-eval` jumped to **`100%` `recall_at_k`**, **`100%` `span_coverage`**, **`100%` HTTP 200**, and **`66.7%` `task_pass_rate`** (`2/3`), alongside `22/22` host sanitizer/TSan suites, `77/77` `make strict-test`, and `53/53` `make sanitize`.

---

## Shipped in `v1.14.0` (`BOARD-VERIFIED`)

- **DFlash2 `B=16`, Native `LFM3-VL-2B` Hybrid Vision & Core Cross-Model Hardening (`32` Models / `101` Targets):**
  - Upgraded TriPi's native ARMv9.2 USMMLA DFlash2 engine to `DF_MAX_B=16` (`LFM3-1.7B-QAD-Q4_0`: `35.65 -> 67.86* tok/s`, **`+90.4%`**, `tau=3.63`, `36/36` bit-exact greedy parity) and added native C11 `LFM3-VL-2B` hybrid Conv2d + 2:1 GQA 2D RoPE vision + Mali-G720 GPU offload (`567.3 ms` ViT, `229.20 tok/s pp`, `51.48* tok/s tg128`).
  - Fixed global `M=1` vs `M>=4` attention parity (`V2_ATTN_TILE=128`, exact blockwise Q8_0 KV, divergent-SWA fallback, sparse FP16 gating), added DSO ABI v2 & `B=16` capability handshakes across all 4 optional DSOs, and standardized uniform Vulkan `.faulted` quarantine + transactional OOM cleanup.

---

## Shipped in `v1.15.0` - `v1.15.2`

- **MKKV v1/v2 MongrelKV Page Codec, Gemma-4 Bounded-KV Capture/Injection, L2 `literal_hints` & Tenant Isolation (`csrc/tripi_mkkv.{h,c}`, `csrc/tripi_mkkv_cache.{h,c}`, `csrc/tripi_gemma4.{h,c}`, `csrc/tripi_pld.{h,c}`, `csrc/tripi_generate.c`, `csrc/tripi_scheduler.{h,c}`, `csrc/tripi_server.c`):**
  - Added canonical zero-alloc MKKV v1/v2 wire parsing (`BF16`/`INT8_G32`/`INT4_G32`/mixed v2 `0xFF`, 8 layer scopes), strict finite/FP16-overflow validation, Gemma-4 proportional split-half RoPE rebasing, live `tripi_gemma4_inject_mkkv_v2()`/`tripi_gemma4_capture_mkkv_v2()`/`tripi_engine_generate_gemma4_from_kv()`, and `mongrel_kv_v2_b64` + `mongrel_kv_pos_offset` HTTP serving with `/health` capability advertisement and `make test-mkkv-unit` (24th host sanitizer suite).
  - Added `tripi_pld_propose_l2_only()` + request-scoped `literal_hints` JSON array support (`pld_l2_accepted` stats) and hardened SHA-256 auth-namespaced tenant/conversation prefix isolation (`tenant_id <= 63` B, `conversation_id <= 127` B).
  - Hardened (`v1.15.1`–`v1.15.2`): Gemma-4 `tail_aux_keep` prefill bounds & overflow-safe context clamping, offset-aware `tripi_mkkv_validate_numeric_at_offset()`, SHA-256 immutable conflict detection + zero-copy borrowed `TriPiMkkvCache` refs in `TriPiScheduler`, distinct MKKV OOM/507/400 HTTP status mapping (`TRIPI_MKKV_CACHE_ERR_OOM`), and fail-closed HTTP `tenant_hdr_truncated` / embedded-NUL / empty `Authorization:` & `X-Tenant-Id:` header boundary parsing with deferred leak-free ref acquisition.

---

## Future Hardware-Dependent Opportunities (`v1.16+`)
1. **Full Multi-GB DeepSeek/Kimi MLA Checkpoints & Trained EAGLE-3 Drafters:** Kernel, manifest, and optional `deepseek-mla-cpu-plain` `tripi-bench` target are shipped and ready; end-to-end throughput tuning activates as compatible checkpoints are staged on CIX P1 hardware.
2. **PanVK Driver Evolution:** Re-run `scripts/run_panvk_splitk_probe.sh` on future Mesa `panvk` releases to track Mali-G720 Split-K GPU attention crossover at `M >= 4` and `q8_0` KV.
