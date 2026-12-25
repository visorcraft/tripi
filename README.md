<p align="center"><img src="docs/assets/tripi-mascot-512.png" alt="TriPi mascot" width="220"></p>
<h1 align="center">TriPi</h1>

**Heterogeneous LLM inference engine for CIX P1 (Sky1 / CD8180) systems.**

TriPi coordinates all five hardware complexes on the CIX P1 SoC.
The Zhouyi V3 NPU and Cortex-A720 cores share model layers through direct `/dev/aipu` ioctls, the Mali-G720 GPU handles large vocabulary projections and vision, and the Linlon VPU decodes video.
Cortex-A520 cores handle async NPU submission, GPU submission, persistent MongrelDB session recall, and `io_uring` NVMe streaming.
Start with any supported GGUF, build with `make -j8`, and run directly from native binaries in `build/`.

## Start here

| I want to... | Guide |
| :--- | :--- |
| Browse the full documentation index (guides & archived reports) | [Documentation index](docs/README.md) |
| Build TriPi and send a first request | [Quick Start](docs/QUICKSTART.md) |
| Pick the optimal setup and commands for any supported model | [Model guides](docs/models/README.md) |
| Set up drivers, permissions, and clocks safely | [CIX P1 (Sky1) setup](docs/ORANGEPI6PLUS_SETUP.md) |
| Compare fleet benchmarks across supported models | [Benchmarks](docs/BENCHMARKS.md) |
| Understand the 19.12 MiB KV cache and RULER 128K | [Long context and recall](docs/LONG_CONTEXT_AND_RECALL.md) |
| Choose PLD, MTP, DFlash2, DSpark, or SoloSpec | [Speculative decoding](docs/SPECULATIVE_DECODING.md) |
| Run 120B to 235B MoE models on 32 GB | [NVMe streaming](docs/NVME_STREAMING.md) |
| Serve OpenAI & Ollama chat, completions, vision, image, detect, and recall over HTTP | [Multimodal inference and serving](docs/MULTIMODAL_AND_SERVING.md) · [Ollama API](docs/OLLAMA_API.md) |
| Explore CIX P1 kernels, Direct-C NPU, and memory layout | [Architecture](docs/ARCHITECTURE.md) |
| Build, test, and contribute safely (agent & contributor guide) | [AGENTS.md](AGENTS.md) |
| Run portable host CI, AArch64 cross-checks, and CIX P1 hardware gates | [CI, Testing & Hardware Gate](docs/CI_AND_TESTING.md) |
| Review release notes and version history | [Changelog](CHANGELOG.md) |
| Review engineering milestones and future work | [Roadmap](docs/ROADMAP.md) |
| Read the SGF and SoloSpec research audits | [Research notes](docs/RESEARCH_SGF_AND_SOLOSPEC.md) |

## Headline benchmarks

Measured on a 32 GB CIX P1 (Sky1 / CD8180, `./scripts/perf_mode.sh on`, isolated subprocess per target, **`32` models / `101` targets**, `0` skipped, `0` failed, `0` NPU fallbacks) via Pure-C `./build/tripi-bench` in [bench/scoreboard.json](bench/scoreboard.json). All rates report **medians** consistently in tokens per second (`pp512` = 512-token prompt, `tg` = generation, `*` = lossless speculative verification, `GeoMean` = 3-prompt chat `tg128` prose/code/math).

| Model | Best `pp512` (CPU -> Full Accel) | Warm TTFT | Best `tg` (Plain / Spec) | Accelerators & Memory (`RSS` + `WBUF`) |
| :--- | ---: | ---: | ---: | :--- |
| [**pixelLM-10M**](docs/models/pixellm-10m.md) `BF16` / `Q8_0` (SafeTensors, byte-level) | `4,726 B/s` (`pp6`, `14.9 KB/s` `pp512`) | `1.27 ms` | **`7,407.6 B/s`** (`1,851.9 tok-eq/s`, **`17,883.9 agg B/s`** `B=8`) | `8x A720` L3-resident (`38 MiB` RSS) |
| [ERNIE-4.5-0.3B-PT](docs/models/ernie-4.5-0.3b.md) `Q8_0` | `921.88` (CPU 6T) | `0.56 s` | **`90.63`** (`tg128`) | `6x A720` (`0.84 GiB`) |
| [Gemma 4 E2B-it](docs/models/gemma-4-e2b.md) (`fast` / `balanced` / `lossless`) | **`656.45`** / `613.89` / `464.62` | `0.78 s` | `27.52` / **`42.47*`** (`38.07*` bal / `28.29*` loss) | 4-Complex NPU (`408` jobs) + `7x A720` (`1.01 + 1.23 GiB`) |
| [**NVIDIA Nemotron-3.5-Bolt-E4B-4GB**](docs/models/nemotron-3.5-bolt-e4b.md) `Q4_K_M` | **`243.24`** (`198.12` spec) | `2.10 s` | `16.29` / **`20.77*`** GeoMean (DFlash `k=3`) | 4-Complex `TNPU0004` (`375` jobs) + Mali GPU Head + `7x A720` (`3.84 + 2.38 GiB`) |
| [**LFM3-1.7B**](docs/models/lfm3-1.7b.md) `QAD-Q4_0` + DFlash2 (`B=16`) | **`236.67`** (`233.14` spec) | `2.16 s` | **`67.86*`** (`+90.4%`, `tau=3.63`) | `8x A720` (`2.06 GiB`) |
| [**LFM3-VL-2B**](docs/models/lfm3-vl-2b.md) `QAD-Q4_0` + `mmproj-Q8_0` + DFlash2 | **`238.66`** (`567.3 ms` Mali ViT) | `0.83 s` (`384px`) | **`51.48*`** (`+44.0%`, `tau=2.57`) | `8x A720` + Mali ViT (`2.36 GiB`) |
| [**ZAYA1.5-8B-Diffusion**](docs/models/zaya1.5-8b-diffusion.md) `Q4_K_M` | **`169.70`** (`108.26` NPU+GPU) | `3.02 s` | **`29.38`** GeoMean (`26.86` NPU+GPU, `8.00*` `sf`) | `8x A720` / `TNPU0001` + GPU Head (`5.73 GiB`) |
| [LFM2-8B-A1B](docs/models/lfm2-8b-a1b.md) `Q4_K_M` | **`141.49`** med (`152.82` warm) | `3.64 s` | **`30.88`** med (`35.93` warm, `tg128`) | `8x A720` (`9.59 GiB`) |
| [MiniCPM5-15B-A2.5B](docs/models/minicpm5-15b-a2.5b.md) `Q4_K_M` | `101.95` -> **`123.76`** (`+21.4%`) | `4.14 s` | **`21.83`** (`tg128`) | Direct-C NPU (`54` jobs) + `8x A720` (`8.59 + 5.80 GiB`) |
| [Qwen3.5-35B-A3B](docs/models/qwen3.5-35b-a3b.md) `UD-IQ2_XXS` | **`107.71`** (`107.17` NPU) | `4.75 s` | **`17.34`** (`17.05` NPU, `Q8_0` KV) | Direct-C NPU (`40` jobs) + `8x A720` (`9.21 + 10.94 GiB`) |
| [Qwen4-35B-A3B `UD-IQ4_NL`](docs/models/qwen4-35b-a3b-iq4-nl.md) | `94.81` -> **`95.19`** (NPU) | `5.38 s` | `12.33` / **`13.96*`** (Auto-MTP) | Direct-C NPU (`40` jobs) + `8x A720` (`14.82 + 8.59 GiB`) |
| [Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS`](docs/models/qwen4-35b-a3b-iq3-xxs.md) | `81.25` (`77.19` NPU) | `6.30 s` | `12.25` / **`17.17*`** (PLD+MTP) | Direct-C NPU (`40` jobs, `-1.6 GiB` RSS) + `8x A720` |
| [Qwen4-35B-A3B `GSQ-RCO-IQ2_S`](docs/models/qwen4-35b-a3b-iq2-s.md) | `77.66` (`76.04` NPU) | `6.59 s` | `13.37` / **`15.02*`** (Auto-MTP) | Direct-C NPU (`40` jobs) + `8x A720` (`9.40 + 12.11 GiB`) |
| [SmallThinker-21B-A3B](docs/models/smallthinker-21b-a3b.md) `Q3_K_S` | `78.03` (CPU 8T) | `6.56 s` | **`16.58`** (`tg128`) | `8x A720` `Q3K_FAST` (`9.27 GiB`) |
| [**FLUNG-8B**](docs/models/flung-8b.md) `Q5_K_M` (Block-Diffusion `L=128`) | `73.40` -> **`76.09`** (NPU) | `6.73 s` PF | **`2.43`** CPU / `2.29` NPU GeoMean (`1.92` `tg128`, 32-step) | `TNPU0002` (`2,448` jobs) + `8x A720` (`6.25 GiB`) |
| [Qwen3-30B-A3B](docs/models/qwen3-30b-a3b.md) `Q4_K_M` | `73.86` (CPU 8T) | `6.93 s` | **`17.45`** (`tg128`) | `8x A720` `Q8_0` KV (`14.50 GiB`) |
| [**Nanbeige4.3-3B**](docs/models/nanbeige4.3-3b.md) `Q4_K_M` (`22L` x2 Loop) | `41.88` -> **`56.07`** (`+33.9%`, `55.62` spec) | `9.13 s` | `8.85` / **`13.77*`** GeoMean (`14.62*` math, NPU+GPU+DF2) | 3-Way NPU (`3,344` jobs) + Mali GPU Head + `7x A720` (`5.38 + 0.64 GiB`) |
| [**SmolSwarm-9B**](docs/models/smolswarm-9b.md) `Q4_K_M` (`32L` GDN 3:1 + Vision) | `31.78` -> **`45.97`** (`+44.7%`, `45.91` spec) | `11.14 s` | `8.97` / **`9.15*`** GeoMean (`9.54*` code, `23.20` B=4) | 3-Way NPU (`8,768` jobs) + Mali GPU Head + `Q8_0` KV (`3.82 + 1.56 GiB`) |
| [**EcoSlop-9B**](docs/models/ecoslop-9b.md) ([EcoGPT](https://ecogpt.com), AI Detector) | `32.71` -> **`47.23`** (`46.05` `pp1536`, `41.41` LoRA `Q8_0`) | `10.99 s/doc` | **`5.46 docs/min`** (`4.95` `Q8_0`, `4.78` LoRA `Q8_0`) | `TNPU0002` (`0` fb, `3.40 + 1.56 GiB`) or `8x A720` `Q8_0`/LoRA (`7.43-7.94 GiB`) |
| [**PrismML Bonsai 2.5 27B**](docs/models/bonsai-2.5-27b.md) (`PQ2_0-mtp`, 27B) | `17.58` -> **`25.58`** (NPU+MTP) | `20.01 s` | `5.33` / **`8.55*`** GeoMean (`9.37*` math, NPU+Auto-MTP) | 3-Way NPU (`2,240` jobs) + `7x/8x A720` (`7.36 + 3.13 GiB`) |
| [**Loyal AI Loyal 6GB**](docs/models/loyal-6gb.md) (`TQ1_0`, 27B) | `17.70` -> **`25.81`** (`25.47` spec) | `19.84 s` | `5.18` / **`8.47*`** GeoMean (**`10.23*`** math, NPU+DF2) | 3-Way NPU (`2,240` jobs) + `7x/8x A720` (`9.45 + 3.13 GiB`) |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) `UD-Q4_K_M` (27B) | `11.76` -> **`17.14`** (`+45.7%`) | `29.87 s` | `2.59` / **`5.42*`** GeoMean (`5.97*` math, NPU+GPU+DF2) | 3-Way NPU + Mali-G720 GPU Head (`11.78 + 5.88 GiB`) |
| [**Muse Glimmer 1.5 30B**](docs/models/muse-glimmer-1.5-30b.md) `INT4-Q4_K` (`52L` 3:1 SWA/NoPE) | `8.54` -> **`13.27`** (`+55.4%`, `13.23` spec) | `38.57 s` | `2.64` / **`5.61*`** GeoMean (**`6.57*`** math, NPU+GPU+DF2) | 3-Way NPU (`7,020` jobs) + Mali GPU Head + `Q8_0` KV (`14.74 + 6.80 GiB`) |
| [**SuperMuse Glimmer 1.5**](docs/models/supermuse-glimmer-1.5.md) `Q4_K_M` (`52L` + 50L ViT) | `9.05` -> **`14.20`** (`+56.9%`, `14.15` spec) | `36.06 s` | `2.41` / **`5.42*`** GeoMean (**`6.71*`** math, NPU+GPU+DF2) | 3-Way NPU (`7,228` jobs) + Mali Q8 GPU Head + `Q8_0` KV (`17.34 + 6.80 GiB`) |
| [**Sabi-Noema-1.5**](docs/models/sabi-noema-1.5.md) `Q4_K_M` (27B LoopRes `96L`) | `6.15` -> **`10.12`** (`10.00` spec, `+64.6%` vs CPU) | `50.57 s` | `1.79` / **`3.91*`** GeoMean (`5.05*` math, NPU+GPU+DF2) | 3-Way NPU (`9,408` jobs) + Mali GPU Head (`12.53 + 5.88 GiB`) |
| [**Matilda Quokka 1**](docs/models/matilda-quokka-1.md) `40B Q4_K_M` (`96L` + Relay) | `6.13` -> **`6.79`** (`+10.8%`) | `75.44 s` | `1.67` -> **`1.82`** GeoMean (`+9.0%`) | 3-Way NPU (`7,296` jobs) + Mali GPU Head (`19.41 + 3.94 GiB`) |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) `GSQ-RCO-Q2_0` (NVMe) | `15.02` (`16.65` best) | `34.51 s` | `7.33` (`tg64`, `io_uring`, `-15.6%` p99) | `8x A720` + A520 NVMe Stream (`5.53 GiB`) |
| [gpt-oss-120b](docs/models/gpt-oss-120b.md) `MXFP4` (NVMe) | `12.58` (`13.01` best) | `40.73 s` | **`4.67`** (`tg64`, `io_uring`) | `8x A720` + A520 NVMe Stream (`15.19 GiB`) |
| [**Anima-Gem-2.9B**](docs/models/anima-gem-2.9b.md) `Q4_t` / `Q8_0` (Text-to-Image) | `1.39 s` text encode | `19.96 s/step` (`512x512`) | **`580.5 s`** 28-step (`7.51 s` `BFMMLA` VAE) | `TNPU0005` (`53,760` jobs, `0` fb) + `8x A720` (`1.13 + 0.16 GiB`, `3.46 GiB` HWM) |
| [**Bonsai 2 (2B / 4B / 9B) Vision**](docs/models/bonsai-2-vision.md) `PQ2_0` + `mmproj-Q8_0` | **`326.32`** (2B) / **`124.34`** (4B) / **`64.91`** (9B) | **`8.50 / 8.52 / 10.31 s`** Mali ViT | **`62.54`** (2B) / **`36.40*`** (4B) / **`25.87*`** (9B MTP) | `8x A720` + Inverse Hadamard Splice + Mali ViT (`1.23 / 2.20 / 3.57 GiB`) |
| [**NVIDIA Nemotron-Labs-Cascade-3-30B-A3B**](docs/models/nemotron-cascade-3-30b-a3b.md) `Q4_K_M` (`52L` Mamba-2+MoE) | **`10.83`** (`11.77` peak, `4.82x` SDOT) | `47.3 s` (`pp512`) | **`9.65`** (`10.20` peak; `accel-plain` `gpu_head=0.25`) | `8x A720` SDOT + Mali GPU Head (`21.8 GiB` RSS, `73.12 MiB` KV) |
| [**Ideogram 4**](docs/models/ideogram-4.md) `NF4` (`9.3B` DiT + FLUX.2 VAE) | `15.7 s` txt+ld | **`22.47 s/step`** (`256px`, **`6.08x`**) | **`1.94 s` VAE** (**`29.92x`**), `40.2 s` 1-step E2E | `8x A720` `BFMMLA` + zero-copy `mmap` borrow (`11.93 GiB` HWM, `0` swap) |

Key architecture highlights on CIX P1 (Sky1):
- **Dual OpenAI (`/v1/*`) & Ollama (`/api/*`) Serving:** `build/tripi-server` serves OpenAI-compatible and Ollama-compatible (`/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/generate`, `/api/chat`, `/api/embed`, `/api/embeddings`) clients concurrently on one port via the shared `TriPiScheduler` continuous batcher, plus `POST /v1/images/generations` (Anima-Gem-2.9B & Ideogram 4) and `POST /v1/detect` (EcoSlop-9B).
- **Measured Efficiency & Shared Runtime Services (`W1–W10`, `R1–R8`, `v1.12.x–v1.14.0`):** DFlash2 `B=16` block-diffusion (`LFM3-1.7B`: **`67.86* tok/s`**, `+90.4%`, `36/36` bit-exact) + native C11 hybrid Conv2d/2:1-GQA `LFM3-VL-2B` vision (`567.3 ms` Mali ViT, `51.48* tok/s`) + full `M=1` vs `M>=4` attention parity (`V2_ATTN_TILE=128`, Q8_0, SWA) + DSO ABI v2/B=16 capability handshakes, automatic speculation economics governor (`TRIPI_SPEC_GATE=1`: `+21.4%` Qwen3-30B-A3B, `+15.6%` Nemotron Bolt E4B) + opt-in multi-width adaptive drafting with shared right-censored acceptance & engine-local `TriPiSpecEconPrior` (`TRIPI_SPEC_ADAPTIVE_K=1`: `+3.77%` CLI paired ABBA `verdict=keep`, `+4.52%` controlled same-engine warm ABBA `19.88 -> 20.78 tok/s`, `100%` bit-exact), hardened tail-skipping MoE mask (`TRIPI_SPEC_MOE_MASK=1` + break-even `TriPiSpecMoeMaskEcon`), and opt-in streaming MoE verify pruning (`TRIPI_MOE_PRUNE=singleton|safehighk`: `+7.6%` on forced-streamed Qwen4), W2 real runtime phase placement probing (`--placement-autotune`, v2 cache) + NPU DAG pipelining (`+9.1%` Muse Glimmer), W10 cost-aware NVMe/PLE admission + batched completion-driven `tripi_stream_wait_ready()` waves (`+18.0%` warm `Qwen3.8-Flash-Next` `pf0`, `+2.9%` `pf4`, `+3.4%` warm `Qwen4` `pf4`) + lock-free `tripi_stream_expire_prefetch()` + synchronized multi-wave PLE `io_uring` & dynamic `O_DIRECT` bounce stride + chunked `MADV_POPULATE_READ` PLE prewarm + scan-resistant prefill LFU + dual-size hot/cold MoE arena (`tripi_stream_create_dual`), `512 MiB` byte-bounded async disk checkpoints & causal `DiskCkptIndex`, persistent `TRM1` v2 incremental `--recall-dir`/`--index-dir` auto-recall (`--recall-auto`, `38.6x` faster cold indexing, `4.50 ms` reindex, `100%` `Recall@4`), Ideogram 4 zero-copy `mmap` borrow (`-14.5%` peak HWM, `-9.5%` 1-step E2E), Hadamard-rotated 3-bit/4-bit/K8V4 KV codec (`tripi_kv_hadamard`), `LTO=1` release default (`LTO=1 PGO=use`: `+5.9%` decode, `+26.8%` prefill, `-49.4%` `.text`), consolidated `TriPiExecutor`/`TriPiArena`/`TriPiVkCommon` (zero library `abort()`/`exit()`), fresh-process ABBA/BAAB `--paired-ab` benchmarking (`--aa-blocks 3` default), live agentic coding gauntlet (`scripts/run_agent_gauntlet.sh` + `--recall-eval`), and PanVK Split-K crossover probe (`scripts/run_panvk_splitk_probe.sh`).
- **Universal Modular Runtime LoRA & AI Detection (`POST /v1/detect`):** Repeatable `--lora <path[:scale]>` loads HuggingFace PEFT SafeTensors (`adapter_config.json`, `alpha_pattern`, `rslora`, automatic Qwen3.5 GDN V-head reordering) and `llama.cpp` GGUF LoRA adapters with multi-adapter rank stacking and ARMv9.2 `BF16` `BFMMLA` acceleration across all CPU-capable GGUF model families (`DENSE`, `MOE`/GDN/ShortConv, `QWEN4`, `GPTOSS`, `FLUNG`), running EcoSlop-9B ([`ecogpt/dualdet-v3-9b`](https://huggingface.co/ecogpt/dualdet-v3-9b) by [EcoGPT](https://ecogpt.com)) at `41.41 tok/s` (`3.4%` overhead vs offline-merged `Q8_0`, `max |dp| = 0.0026` vs PyTorch BF16) or `47.23 tok/s` on Zhouyi V3 NPU (`accel-q4`). Per-request memory-conditioned LoRA scale routing (`--lora-memory-scale`, `--lora-plain-scale`, optional JSON `"lora_scale"`, `/health` `supports_per_request_lora_scale`) switches scales at quiescent scheduler boundaries (see [LoRA Serving](docs/LORA_SERVING.md)); models without runtime `--lora` (including Gemma-4 fused TNPU graphs) fail closed.
- **5-complex execution:** Direct-C `/dev/aipu` bundles (`TNPU0001` MoE, `TNPU0002` Dense-27B / Muse Glimmer 1.5 / SmolSwarm-9B / EcoSlop-9B / Quokka / Nanbeige / FLUNG, `TNPU0003` Gemma-4 E2B, `TNPU0004` Gemma-4 E4B, `TNPU0005` Anima-Gem-2.9B DiT), Vulkan Mali-G720 GPU LM Head & ViT, Linlon VPU `/dev/video0` DMA-BUF hardware video decode, native DSpark/DFlash2/SoloSpec drafters, continuous batching (`tripi-server`), text-to-image generation (`POST /v1/images/generations`), persistent `.tpack` weight cache (`0.13-0.30 s` warm 27B load), runtime ACPI/DT CPU topology detection, and Cortex-A520 `MongrelDB v0.70.4` persistent `TRM1` v2 recall (`20.44 ms` microbench ingest, **`0.068 ms`** FM-Index, **`0.111 ms`** Sparse BM25, `6.61 s` cold `172`-file repo index, **`4.50 ms`** incremental `/v1/recall/reindex`, `--index-dir` + `--recall-auto` across OpenAI, Ollama `/api/chat`, tool calling, `tripi-cli`, and zero-dep stdio MCP `scripts/tripi_recall_mcp.py`).
- **6 GB Ternary 27B head-to-head (Loyal 6GB vs Bonsai 2.5 27B):** Both convert cleanly into TriPi's Wave 3.5 ternary CPU `USMMLA` and 3-Way Zhouyi V3 NPU kernels (`25.81` vs `25.73 tok/s pp512`). With phase-adaptive `7T <-> 8T` threading and 8-core ternary verify, both achieve peak prefill and peak decode in a single NPU+Spec run: **Bonsai 2.5** (`7.54 GB` disk) hits **`8.55*` GeoMean** (`9.37*` math, `25.59 pp512`) automatically via its built-in `blk.64` Auto-MTP head with zero extra drafter RAM, while **Loyal 6GB** (`6.16 GB` disk) hits **`8.47*` GeoMean** and **`10.23*` math** (`25.51 pp512`) with `Qwen3.8-27B-DFlash2`.
- **Startup & tokenization:** Fast mmap GGUF open, native BPE/SentencePiece tokenization (`17.5-200 us`), and Direct-C `.tnpu` binary replay cut cold-to-ready startup time cleanly.

For release notes and version-by-version changes, see [CHANGELOG.md](CHANGELOG.md). For complete Pure-C benchmark breakdowns and apples-to-apples `llama.cpp` / Google LiteRT-LM comparisons, see [Benchmarks](docs/BENCHMARKS.md).
At 128K context (`131,072` tokens, `19.12 MiB` resident FP16 KV), Cortex-A520 `MongrelDB v0.70.4` recall lifts historical 10-task (`N=1`/task) live Gemma 4 E2B RULER from `0.0%` KV-only to **`90.0%` strict** retrieval-only (`9/10` tasks at `100%`) and **`100.0%` strict** with the opt-in programmatic lexical counter (`--recall-corpus-stats`, default OFF; live `N >= 20`/task Pure-C LLM RULER 128K is `PENDING` Wave 6B). Separately, `no_llm` retrieval-only span coverage across all 13 official NVIDIA/RULER tasks (`1,300` unseen samples/seed, no LLM generation) reaches **`84.64%` Track B / `97.69%` Track C** on unseen seed `20261216` (`qa_1 80.0%`) and **`78.34%` Track B / `93.62%` Track C** on unseen seed `v441` (`qa_1 39.0%`) ([RULER 128K](docs/LONG_CONTEXT_AND_RECALL.md#ruler-128k-at-131072-tokens)).

## Choosing the right binary

| Goal | Command |
| :--- | :--- |
| Inspect GGUF metadata, architecture, and tensors | `./build/tripi-cli -m /path/to/model.gguf --inspect` |
| Generate text or chat interactively from a GGUF | `./build/tripi-cli -m /path/to/model.gguf --prompt "..." -n 128` |
| Run with Direct-C Zhouyi V3 NPU `.tnpu` bundle | `./build/tripi-cli -m /path/to/model.gguf --npu-cache /path/to/npu_dir` |
| Generate an image (PNG) with Anima-Gem-2.9B or Ideogram 4 | `./build/tripi-cli -m /path/to/model_dir --image-backend ideogram4 -p "..." --image-out out.png` |
| Run AI-text detection (EcoSlop-9B) or runtime LoRA | `./build/tripi-cli -m /path/to/model.gguf --lora /path/to/adapter.safetensors --detect-heads /path/to/dualdet_v3.safetensors -p "..."` |
| Start the OpenAI + Ollama HTTP/1.1 + SSE/NDJSON + Multimodal + Image + Detect + Auto-Recall server | `./build/tripi-server -m /path/to/model.gguf --index-dir . --recall-auto --host 127.0.0.1 --port 8000` |
| Index or incrementally update a repository in Cortex-A520 MongrelDB recall | `./build/tripi-index --out ~/.cache/tripi/recall_db --update .` |
| Connect Claude Code / Cline / Codex / OpenCode / Mindfall to TriPi recall via stdio MCP | `python3 scripts/tripi_recall_mcp.py --url http://127.0.0.1:8000` |
| Repack an MoE GGUF into `.tstream` for NVMe streaming | `./build/tripi-pack-stream /path/to/model.gguf -o /path/to/model_4k.tstream` |
| Pack MoE, Dense, FLUNG, Gemma 4, or Anima weights for Zhouyi V3 NPU | `./build/tripi-pack-npu --mode dense-tern -m /path/to/model.gguf -o /path/to/npu_dir` |
| Compile a `.tnpu` binary replay graph (`TNPU0001/2/3/4/5`) | `./build/tripi-build-tnpu --mode dense27b --cache /path/to/npu_dir` |
| Run the portable host verification manifest (98 entries: 84 Make targets + 3 Section-9 programs + 1 standalone ASan/UBSan + 10 dry runs) | `make ci-host` (or `bash scripts/ci_host_suites.sh`) |
| Run the AArch64 Cortex-A720 cross-check (`170` Makefile-derived TUs, `33` SPIR-V shaders, `25` public ABI symbols), doc-sync gate, and CI self-tests | `make ci-crosscheck`, `make check-docs`, and `make test-ci-gates` |
| Run the CIX P1 ARM64 hardware suite (79 registered cases, zero skips; does **not** run host suites) | `make strict-test` (and `make sanitize` for 55 board ASan/UBSan cases) |
| Run fleet benchmarks or paired ABBA/BAAB A/B comparisons | `make bench` or `./build/tripi-bench --paired-ab <target> --env-a "..." --env-b "..."` |

## Quick start

Read the [board safety rules](docs/ORANGEPI6PLUS_SETUP.md) before enabling peak clocks.
From the repository root, install system prerequisites, compile all C11 libraries, binaries, and Vulkan SPIR-V shaders, and verify the installation:

```bash
./scripts/install.sh
./scripts/perf_mode.sh on
make test
# Optional system install (relocatable via $ORIGIN rpath + share/tripi/shaders):
# sudo make install PREFIX=/usr/local
```

Replace the example path with your GGUF (for multi-shard GGUFs, pass the `-00001-of-NNNNN.gguf` shard):

```bash
model=/path/to/model.gguf
./build/tripi-cli -m "$model" --inspect
./build/tripi-cli -m "$model" --prompt "The capital of Portugal is" -n 64 --pld
```

Start the OpenAI- and Ollama-compatible HTTP/SSE server with automatic Cortex-A520 MongrelDB repo recall:

```bash
./build/tripi-server -m "$model" --tmax 8192 --kv-type q8_0 \
  --index-dir . --recall-auto \
  --host 127.0.0.1 --port 8000
```

### Direct-C NPU and NVMe streaming

For MoE models with a `.tnpu` binary replay pack:

```bash
./build/tripi-cli -m /path/to/Qwen4-35B-A3B-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-gsq-rco-npu --kv-type q8_0 --mtp --pld \
  --prompt "Write a C11 ring buffer." -n 128
```

For [out-of-core MoE models](docs/NVME_STREAMING.md) larger than RAM, pack experts once and stream via `io_uring` + `O_DIRECT` on Cortex-A520 cores:

```bash
./build/tripi-pack-stream /path/to/model.gguf -o /path/to/model_4k.tstream --align 4096
./build/tripi-cli -m /path/to/model.gguf --stream --tstream /path/to/model_4k.tstream \
  --cache-gib 18.0 --io-backend 0 --prefetch-mode 4 \
  --prompt "Explain memory ordering in ARMv9." -n 128
```

## Repository layout

- [csrc/](csrc/) contains the C11 inference engine, shared runtime services (`TriPiExecutor`, `TriPiArena`, `TriPiVkCommon`), GGUF and SafeTensors loaders (`pixelLM-10M`, `Anima-Gem-2.9B`, `Ideogram 4` 9.3B DiT + FLUX.2 VAE, `Nemotron-Labs-Cascade-3-30B-A3B` Mamba-2+MoE), BPE/SentencePiece tokenizer, Direct-C `/dev/aipu` NPU runtime, Vulkan Mali-G720 GPU runtime, `io_uring` NVMe streamer, MongrelDB recall engine, OpenAI + Ollama HTTP/1.1 + SSE/NDJSON server, offline packers, and benchmark suite (`tripi-bench`).
- [tests/](tests/) contains the modular verification suite linked into `tripi-test` (`79` registered CIX P1 board cases via `make test` / `make strict-test`, `55` filtered board ASan+UBSan cases via `make sanitize`) plus the separate `98`-entry portable host manifest in `tests/host/` (`make ci-host` / `scripts/ci_host_suites.sh`: `84` Make sanitizer/TSan/fuzz-corpus/ABI/packaging targets, `3` Section-9 programs, `1` standalone decode-accel build, and `10` dry runs). See [CI, Testing & Hardware Gate](docs/CI_AND_TESTING.md).
- [shaders/](shaders/) contains Valhall Mali-G720 GLSL compute shaders compiled to SPIR-V (`glslc`).
- [scripts/](scripts/) and [driver/](driver/) contain bash setup utilities, clock/governor scripts (`perf_mode.sh`), agentic coding gauntlet (`run_agent_gauntlet.sh`), PanVK Split-K crossover probe (`run_panvk_splitk_probe.sh`), zero-dependency stdio MCP recall server (`tripi_recall_mcp.py`), and `aipu.ko` driver patches.
- [bench/](bench/) stores verified ARM64 JSON benchmark scoreboards and telemetry.
- [docs/](docs/) contains architecture, setup, benchmark, per-model guides ([docs/models/](docs/models/)), long-context recall, speculative decoding, and NVMe streaming documentation.
- [recipes/](recipes/) holds Gemma-4 mixed-precision JSON quantization recipes (`recipes/rco_v*.json`) for `tripi-pack-npu --mode gemma4-rco --recipe <file>`.

## Key environment variables

Configuration follows one authoritative precedence order: **explicit CLI/API option > configuration file > `TRIPI_<AREA>_<NAME>` environment variable > architecture/library default** (see [CI, Testing & Hardware Gate](docs/CI_AND_TESTING.md#6-authoritative-configuration--feature-gating-policy)). Existing defaults are preserved; new behavior that changes results, resource use, or exposure is gated behind explicit opt-in options, while safety fixes apply unconditionally.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `TRIPI_SPV_DIR` / `TRIPI_LIB_DIR` | auto (`$ORIGIN`) | Override SPIR-V shader or shared-library lookup directory |
| `TRIPI_MODELS_DIR` | `~/ai_models` | Root directory for GGUF checkpoints and optional NPU `.tnpu` packs |
| `TRIPI_MONGRELDB_LIB` | `vendor/mongreldb/libmongreldb.so` | Path to optional `libmongreldb.so` (`MongrelDB v0.70.4`) for Cortex-A520 recall |
| `TRIPI_RECALL_CORPUS_STATS` | `0` | Opt-in programmatic lexical term counter (`--recall-corpus-stats`, default OFF; distinct from LLM-only aggregation) |
| `TRIPI_GLOBAL_KV_WINDOW` / `TRIPI_GLOBAL_KV_SINKS` | `2048` / `64` | Bounded-KV window and sink count (`19.12 MiB` @ 1M+ on Gemma 4 E2B) |
| `TRIPI_NPU_WAIT_STATUS` / `TRIPI_NPU_BUSY_POLL` | `1` / `1` | Enables single-ioctl completion wait on custom `aipu.ko` |
| `TRIPI_SPEC_GATE` / `TRIPI_SPEC_ADAPTIVE_K` | `1` / `0` | Measured speculation auto-gate (default ON) and opt-in multi-width adaptive draft (`k=0..4`) |
| `TRIPI_SPEC_MOE_MASK` / `TRIPI_SPEC_MOE_MASK_THRESH` | `0` / `0.10` | Experimental opt-in tail-skipping MoE mask (`1` streaming, `force` resident) with caller-owned replay |
| `TRIPI_MOE_PRUNE` | `0` | Opt-in lossy streaming MoE verify pruning (`singleton` or `safehighk`; leave `0` for bit-exact decoding) |
| `TRIPI_PLE_PREWARM_MODE` | `1` (`0`/`1`/`2`) | Chunked `MADV_POPULATE_READ` PLE prewarm mode (`0` off, `1` chunked default, `2` direct `madvise`) |
| `TRIPI_NH_QUANT_ACT` | `1` (ARMv9.2) / `0` | Cascade-3 SDOT quantized-activation matvecs (`0` restores strict FP32 activation reference) |
| `TRIPI_PLACEMENT_AUTOTUNE` | `0` | Enable W2 real runtime phase placement probing and v2 cache persistence (`1` / `--placement-autotune`) |
| `TRIPI_GPU_SHARED` | `0` | Opt-in Mali-G720 GPU shared-expert offload at `M=1` (default OFF on 8x A720) |

## Board safety

Never write to `/sys/class/devfreq/*aipu*` or use `kill -9` on a PanVK GPU process.
Restore normal clocks with `./scripts/perf_mode.sh off`.
See [Security and board safety](SECURITY.md) and [Contributing](CONTRIBUTING.md).

## License and attribution

Licensed under [Apache-2.0](LICENSE). TriPi builds on [visorcraft/sky1-zhouyi-v3-driver](https://github.com/visorcraft/sky1-zhouyi-v3-driver) (forked from Reonarudo/sky1-zhouyi-v3-driver), uses [visorcraft/MongrelDB](https://github.com/visorcraft/MongrelDB) `v0.70.4` for Cortex-A520 persistent long-context recall, and complements [visorcraft/orange-pi-6-plus-gpu](https://github.com/visorcraft/orange-pi-6-plus-gpu) and [visorcraft/orange-pi-6-plus-npu](https://github.com/visorcraft/orange-pi-6-plus-npu).
