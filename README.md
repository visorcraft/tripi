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

Measured on a 32 GB CIX P1 (Sky1 / CD8180, `./scripts/perf_mode.sh on`, isolated subprocess per target, **`37` models / `113` targets**: `96` live `v2.0.0` `runs=3` targets + `17` preserved historical targets, `0` skipped, `0` failed, `0` NPU fallbacks) via Pure-C `./build/tripi-bench` in [bench/scoreboard.json](bench/scoreboard.json). All rates report **medians** consistently (`pp512` = 512-token prompt, `tg` = generation, `*` = lossless speculative verification; `diverse_512` `runs=3` medians for `v2.0.0` targets, historical 3-prompt `GeoMean` marked `hist`).

| Model | Best `pp512` / Primary Rate | Warm TTFT / Latency | Best `tg` / Throughput | Accelerators & Memory (`RSS` + `WBUF`) |
| :--- | ---: | ---: | ---: | :--- |
| [**pixelLM-10M**](docs/models/pixellm-10m.md) `BF16` / `Q8_0` (SafeTensors, byte-level) | `3,537.9 B/s` (`pp6`) | `1.70 ms` | **`4,617.2 B/s`** (`1,154.3 tok-eq/s`, **`13,912.7 agg B/s`** `B=8`) | `8x A720` L3-resident (`52.1 MiB` RSS) |
| [ERNIE-4.5-0.3B-PT](docs/models/ernie-4.5-0.3b.md) `Q8_0` (+ LoRA Train) | **`862.73`** (CPU 6T) | `0.59 s` | **`88.76`** (`tg128`; LoRA `8.10 tok/s`, `7.16 s/step`) | `6x A720` (`0.87 GiB`; `0.42 GiB` train) |
| [Gemma 4 E2B-it](docs/models/gemma-4-e2b.md) (`fast` / `balanced` / `lossless`) | **`639.56`** / `601.61` / `456.45` | `0.80 s` | `27.73` / **`32.82*`** (`28.74*` bal / `24.05*` loss / `19.04` `B=4`) | 4-Complex NPU (`408` jobs) + `7x A720` (`1.02 + 1.23 GiB`) |
| [**NVIDIA Nemotron-3.5-Bolt-E4B-4GB**](docs/models/nemotron-3.5-bolt-e4b.md) `Q4_K_M` | **`234.80`** (`185.54` spec) | `2.18 s` | **`15.50`** (`14.28*` spec) | 4-Complex `TNPU0004` (`375` jobs) + Mali GPU Head + `7x A720` (`3.15 + 2.38 GiB`) |
| [**LFM3-1.7B**](docs/models/lfm3-1.7b.md) `QAD-Q4_0` + DFlash2 (`B=16`) | **`213.23`** (`211.76` spec) | `2.40 s` | **`63.65*`** (`+83.6%`, `tau=3.63`; `52.69*` `Q4_K_M`) | `8x A720` (`2.07 GiB`) |
| [**LFM3-VL-2B**](docs/models/lfm3-vl-2b.md) `QAD-Q4_0` + `mmproj-Q8_0` + DFlash2 | **`219.68`** (`613.6 ms` Mali ViT) | `0.86 s` (`384px`) | **`46.45*`** (`+39.0%`, `tau=2.49`) | `8x A720` + Mali ViT (`2.36 GiB`) |
| [**ZAYA1.5-8B-Diffusion**](docs/models/zaya1.5-8b-diffusion.md) `Q4_K_M` | **`158.92`** (`43.05` NPU+GPU) | `3.22 s` | **`27.42`** (`19.92` NPU+GPU, `13.30*` `sf`) | `8x A720` / `TNPU0001` + GPU Head (`5.62 GiB`) |
| [LFM2-8B-A1B](docs/models/lfm2-8b-a1b.md) `Q4_K_M` | **`151.41`** | `3.38 s` | **`35.37`** (`tg128`) | `8x A720` (`9.60 GiB`) |
| [MiniCPM5-15B-A2.5B](docs/models/minicpm5-15b-a2.5b.md) `Q4_K_M` | **`99.55`** (`94.23` NPU) | `5.14 s` | **`21.53`** NPU / `21.46` CPU (`tg128`) | Direct-C NPU (`54` jobs) + `8x A720` (`8.66 + 5.80 GiB`) |
| [Qwen3.5-35B-A3B](docs/models/qwen3.5-35b-a3b.md) `UD-IQ2_XXS` | **`106.11`** (`103.76` CPU, `79.42` NPU) | `4.83 s` | **`16.63`** NPU / `16.58` CPU (`Q8_0` KV) | Direct-C NPU (`40` jobs) + `8x A720` (`9.23 + 10.94 GiB`) |
| [Qwen4-35B-A3B `UD-IQ4_NL`](docs/models/qwen4-35b-a3b-iq4-nl.md) | **`89.79`** (`80.40` NPU) | `5.70 s` | **`12.05`** / `12.03*` (NPU+MTP) | Direct-C NPU (`40` jobs) + `8x A720` (`15.29 + 8.59 GiB`) |
| [Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS`](docs/models/qwen4-35b-a3b-iq3-xxs.md) | **`76.63`** (`74.70` spec) | `6.68 s` | **`12.02`** / `11.60*` (NPU+MTP) | Direct-C NPU (`40` jobs, `-1.7 GiB` RSS) + `8x A720` |
| [Qwen4-35B-A3B `GSQ-RCO-IQ2_S`](docs/models/qwen4-35b-a3b-iq2-s.md) | **`71.71`** (`61.79` NPU) | `7.14 s` | **`12.76`** / `12.52*` (NPU+MTP) | Direct-C NPU (`40` jobs) + `8x A720` (`10.58 + 12.11 GiB`) |
| [SmallThinker-21B-A3B](docs/models/smallthinker-21b-a3b.md) `Q3_K_S` | **`73.90`** (CPU 8T) | `6.93 s` | **`15.98`** (`tg128`) | `8x A720` `Q3K_FAST` (`9.23 GiB`) |
| [**FLUNG-8B**](docs/models/flung-8b.md) `Q5_K_M` (Block-Diffusion `L=128`) | `66.43` -> **`68.60`** (`69.00` 64-step) | `80.95 s` blk | **`1.74`** NPU / `1.71` CPU (32-step) | `TNPU0002` (`2,448` jobs) + `8x A720` (`6.24 GiB`) |
| [Qwen3-30B-A3B](docs/models/qwen3-30b-a3b.md) `Q4_K_M` | **`70.04`** (`69.67` plain) | `7.31 s` | **`16.69`** (`15.71*` DSpark, `tg128`) | `8x A720` `Q8_0` KV (`14.58 GiB`) |
| [**Nanbeige4.3-3B**](docs/models/nanbeige4.3-3b.md) `Q4_K_M` (`22L` x2 Loop) | `40.35` -> **`48.30`** (`+19.7%`, `47.45` plain) | `10.60 s` | `7.79` / **`10.51*`** CPU+DF2 (`8.00*` NPU+DF2) | 3-Way NPU (`528` jobs) + Mali GPU Head + `7x/8x A720` (`7.10 + 0.64 GiB`) |
| [**SmolSwarm-9B**](docs/models/smolswarm-9b.md) `Q4_K_M` (`32L` GDN 3:1 + Vision) | `27.53` -> **`40.74`** (`+48.0%`, `39.28` spec) | `12.57 s` | `7.20` / **`7.97*`** CPU+PLD (`6.37*` NPU+PLD, `23.20` `B=4`) | 3-Way NPU (`8,768` jobs) + Mali GPU Head + `Q8_0` KV (`3.91 + 1.56 GiB`) |
| [**EcoSlop-9B**](docs/models/ecoslop-9b.md) ([EcoGPT](https://ecogpt.com), *hist*) | `32.71` -> **`47.23`** (`46.05` `pp1536`, `41.41` LoRA `Q8_0`) | `10.99 s/doc` | **`5.46 docs/min`** (`4.95` `Q8_0`, `4.78` LoRA `Q8_0`) | `TNPU0002` (`0` fb, `3.40 + 1.56 GiB`) or `8x A720` `Q8_0`/LoRA (`7.43-7.94 GiB`) |
| [**PrismML Bonsai 2.5 27B**](docs/models/bonsai-2.5-27b.md) (`PQ2_0-mtp`, 27B) | `15.24` -> **`19.42`** (`19.40` spec) | `26.36 s` | `4.99` / **`6.67*`** CPU+MTP / **`6.42*`** NPU+MTP (`8.55*` hist GM) | 3-Way NPU (`2,240` jobs) + `7x/8x A720` (`7.36 + 3.13 GiB`) |
| [**Loyal AI Loyal 6GB**](docs/models/loyal-6gb.md) (`TQ1_0`, 27B) | `14.61` -> **`19.62`** (`25.47` hist DF2) | `26.10 s` | `4.79` plain (**`5.81*` / `8.47*`** hist DF2) | 3-Way NPU (`2,240` jobs) + `7x/8x A720` (`7.30 + 3.13 GiB`) |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) `UD-Q4_K_M` (*hist*) | `11.76` -> **`17.14`** (`+45.7%`) | `29.87 s` | `2.59` / **`5.42*`** GeoMean (`5.97*` math, NPU+GPU+DF2) | 3-Way NPU + Mali-G720 GPU Head (`11.78 + 5.88 GiB`) |
| [**Muse Glimmer 1.5 30B**](docs/models/muse-glimmer-1.5-30b.md) `INT4-Q4_K` (`52L`) | `7.63` -> **`13.30`** (`+74.3%`, `13.28` plain) | `38.49 s` | `2.59` / **`3.31*`** CPU+DF2 / **`3.21*`** NPU+DF2 (`5.61*` hist GM) | 3-Way NPU (`9,204` jobs) + Mali GPU Head + `Q8_0` KV (`14.32 + 6.80 GiB`) |
| [**SuperMuse Glimmer 1.5**](docs/models/supermuse-glimmer-1.5.md) `Q4_K_M` (`52L` + ViT) | `8.27` -> **`14.25`** (`+72.3%`, `13.97` spec) | `35.92 s` | `2.24` / **`2.98*`** NPU+GPU+DF2 (`+46.8%`, `5.42*` hist GM) | 3-Way NPU (`8,164` jobs) + Mali Q8 GPU Head + `Q8_0` KV (`17.28 + 6.80 GiB`) |
| [**Sabi-Noema-1.5**](docs/models/sabi-noema-1.5.md) `Q4_K_M` (27B LoopRes `96L`) | `5.38` -> **`9.22`** (`10.00` hist DF2) | `55.52 s` | `1.65` plain (**`3.62*` / `3.91*`** hist DF2) | 3-Way NPU (`14,400` jobs) + Mali GPU Head (`10.77 + 5.88 GiB`) |
| [**Matilda Quokka 1**](docs/models/matilda-quokka-1.md) `40B Q4_K_M` (`96L` + Relay) | `5.30` -> **`5.77`** (`+8.9%`) | `88.77 s` | **`1.59`** CPU (`1.44` NPU+GPU, `-2.7 GiB` host RSS) | 3-Way NPU (`7,296` jobs) + Mali GPU Head (`19.75 + 3.94 GiB`) |
| [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) `GSQ-RCO-Q2_0` (NVMe) | **`15.01`** | `34.11 s` | **`7.07`** (`tg64`, `io_uring`) | `8x A720` + A520 NVMe Stream (`13.67 GiB`) |
| [gpt-oss-120b](docs/models/gpt-oss-120b.md) `MXFP4` (NVMe, *hist*) | `12.58` (`13.01` best) | `40.73 s` | **`4.67`** (`tg64`, `io_uring`) | `8x A720` + A520 NVMe Stream (`15.19 GiB`) |
| [**Anima-Gem-2.9B**](docs/models/anima-gem-2.9b.md) `Q4_t` / `Q8_0` (T2I + Edit) | `1.44 s` text encode | **`19.45 s/step`** CPU (`20.19` NPU `Q4_t`) | **`553.5 s`** CPU / **`573.0 s`** NPU 28-step (`6.36 s` VAE; `86.9 s` edit) | `TNPU0005` (`53,760` jobs, `0` fb) + `8x A720` (`1.13 + 0.16 GiB`, `3.48 GiB` HWM) |
| [**Bonsai 2 (2B / 4B / 9B) Vision**](docs/models/bonsai-2-vision.md) `PQ2_0` + `mmproj` | **`299.31`** (2B) / **`116.18`** (4B) / **`57.88`** (9B) | **`1.36 / 1.40 / 1.61 s`** Mali ViT (`144` tok) | **`60.79`** (2B) / **`35.38*`** (4B) / **`22.40*`** (9B MTP) | `8x A720` + Inverse Hadamard Splice + Mali ViT (`1.10 / 2.04 / 3.35 GiB`) |
| [**NVIDIA Nemotron-Labs-Cascade-3-30B-A3B**](docs/models/nemotron-cascade-3-30b-a3b.md) `Q4_K_M` | **`14.19`** CPU / `14.12` GPU | `36.07 s` (`pp512`) | **`12.07`** CPU / `11.30` GPU (`tg128`) | `8x A720` SDOT + Mali GPU Head (`21.96 GiB` RSS, `73.12 MiB` KV) |
| [**Ideogram 4**](docs/models/ideogram-4.md) `NF4` (`9.3B` DiT + FLUX.2 VAE) | `9.41 s` txt+ld | **`23.72 s/step`** (`256px`, real 4-step) | **`2.36 s` VAE**, **`109.09 s`** 4-step E2E (`extrapolated=false`) | `8x A720` `BFMMLA` + zero-copy `mmap` borrow (`14.54 GiB` HWM, `0` swap) |
| [**Whisper (`small` / `large-v3-turbo`)**](docs/models/whisper.md) ASR | `5.0 s` audio (`80/128`-mel) | **`5.74 s`** (`small`) / `37.81 s` (`turbo`) | **`RTF=1.15`** (`0.87x RT`) / `RTF=7.56` (**`WER=0.000`**) | `8x A720` NEON (`1.12 / 1.81 GiB` RSS, `1.97 / 3.12 GiB` HWM) |
| [**Kokoro-82M**](docs/models/kokoro-82m.md) `24 kHz` Pure-C TTS | `7.975 s` audio (`af_heart`) | **`8.47 s`** synth | **`RTF=1.06`** (**`0.94x RT`**, zero-dep C11 G2P) | `8x A720` NEON (`383.6 MiB` RSS, `638.5 MiB` HWM) |
| [**Wan 2.1 1.3B T2V**](docs/models/wan21-t2v-1.3b.md) Text-to-Video | `256x160x5f` 4-step real | `14.10 s` UMT5 / `32.38 s` DiT / `3.77 s` VAE | **`50.26 s`** real clip (`extrapolated=false`, `0` swap) | `8x A720` phase-sequential (`11.70 GiB` HWM; `8.67/2.67/2.67 GiB` stages) |
| [**BGE-Small-EN-v1.5**](docs/models/bge-small-embed.md) BERT Embed | `seq=512, H=384` `F32` | `4,803.89 ms` | **`106.58 tok/s`** (`cos=1.000000` vs PyTorch) | `8x A720` NEON (`117.8 MiB` RSS, `121.2 MiB` HWM) |
| [**MS-MARCO MiniLM-L-6-v2**](docs/models/minilm-rerank.md) Cross-Encoder | `8` docs (`F32`) | **`306.97 ms`** (`38.37 ms/doc`) | **`26.06 docs/s`** (`max_diff=1.91e-11` vs PyTorch) | `8x A720` NEON (`72.5 MiB` RSS / HWM) |

Key architecture highlights on CIX P1 (Sky1):
- **Dual OpenAI (`/v1/*`) & Ollama (`/api/*`) Serving:** `build/tripi-server` serves OpenAI-compatible and Ollama-compatible (`/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/generate`, `/api/chat`, `/api/embed`, `/api/embeddings`) clients concurrently on one port via the shared `TriPiScheduler` continuous batcher, plus `POST /v1/images/generations` (Anima-Gem-2.9B & Ideogram 4) and `POST /v1/detect` (EcoSlop-9B).
- **Measured Efficiency & Shared Runtime Services (`W1–W10`, `R1–R8`, `v1.12.x–v1.14.0`):** DFlash2 `B=16` block-diffusion (`LFM3-1.7B`: **`67.86* tok/s`**, `+90.4%`, `36/36` bit-exact) + native C11 hybrid Conv2d/2:1-GQA `LFM3-VL-2B` vision (`567.3 ms` Mali ViT, `51.48* tok/s`) + full `M=1` vs `M>=4` attention parity (`V2_ATTN_TILE=128`, Q8_0, SWA) + DSO ABI v2/B=16 capability handshakes, automatic speculation economics governor (`TRIPI_SPEC_GATE=1`: `+21.4%` Qwen3-30B-A3B, `+15.6%` Nemotron Bolt E4B) + opt-in multi-width adaptive drafting with shared right-censored acceptance & engine-local `TriPiSpecEconPrior` (`TRIPI_SPEC_ADAPTIVE_K=1`: `+3.77%` CLI paired ABBA `verdict=keep`, `+4.52%` controlled same-engine warm ABBA `19.88 -> 20.78 tok/s`, `100%` bit-exact), hardened tail-skipping MoE mask (`TRIPI_SPEC_MOE_MASK=1` + break-even `TriPiSpecMoeMaskEcon`), and opt-in streaming MoE verify pruning (`TRIPI_MOE_PRUNE=singleton|safehighk`: `+7.6%` on forced-streamed Qwen4), W2 real runtime phase placement probing (`--placement-autotune`, v2 cache) + NPU DAG pipelining (`+9.1%` Muse Glimmer), W10 cost-aware NVMe/PLE admission + batched completion-driven `tripi_stream_wait_ready()` waves (`+18.0%` warm `Qwen3.8-Flash-Next` `pf0`, `+2.9%` `pf4`, `+3.4%` warm `Qwen4` `pf4`) + lock-free `tripi_stream_expire_prefetch()` + synchronized multi-wave PLE `io_uring` & dynamic `O_DIRECT` bounce stride + chunked `MADV_POPULATE_READ` PLE prewarm + scan-resistant prefill LFU + dual-size hot/cold MoE arena (`tripi_stream_create_dual`), `512 MiB` byte-bounded async disk checkpoints & causal `DiskCkptIndex`, persistent `TRM1` v2 incremental `--recall-dir`/`--index-dir` auto-recall (`--recall-auto`, `38.6x` faster cold indexing, `4.50 ms` reindex, `100%` `Recall@4`), Ideogram 4 zero-copy `mmap` borrow (`-14.5%` peak HWM, `-9.5%` 1-step E2E), Hadamard-rotated 3-bit/4-bit/K8V4 KV codec (`tripi_kv_hadamard`), `LTO=1` release default (`LTO=1 PGO=use`: `+5.9%` decode, `+26.8%` prefill, `-49.4%` `.text`), consolidated `TriPiExecutor`/`TriPiArena`/`TriPiVkCommon` (zero library `abort()`/`exit()`), fresh-process ABBA/BAAB `--paired-ab` benchmarking (`--aa-blocks 3` default), live agentic coding gauntlet (`scripts/run_agent_gauntlet.sh` + `--recall-eval`), and PanVK Split-K crossover probe (`scripts/run_panvk_splitk_probe.sh`).
- **Universal Modular Runtime LoRA & AI Detection (`POST /v1/detect`):** Repeatable `--lora <path[:scale]>` loads HuggingFace PEFT SafeTensors (`adapter_config.json`, `alpha_pattern`, `rslora`, automatic Qwen3.5 GDN V-head reordering) and `llama.cpp` GGUF LoRA adapters with multi-adapter rank stacking and ARMv9.2 `BF16` `BFMMLA` acceleration across all CPU-capable GGUF model families (`DENSE`, `MOE`/GDN/ShortConv, `QWEN4`, `GPTOSS`, `FLUNG`), running EcoSlop-9B ([`ecogpt/dualdet-v3-9b`](https://huggingface.co/ecogpt/dualdet-v3-9b) by [EcoGPT](https://ecogpt.com)) at `41.41 tok/s` (`3.4%` overhead vs offline-merged `Q8_0`, `max |dp| = 0.0026` vs PyTorch BF16) or `47.23 tok/s` on Zhouyi V3 NPU (`accel-q4`). Per-request memory-conditioned LoRA scale routing (`--lora-memory-scale`, `--lora-plain-scale`, optional JSON `"lora_scale"`, `/health` `supports_per_request_lora_scale`) switches scales at quiescent scheduler boundaries (see [LoRA Serving](docs/LORA_SERVING.md)); models without runtime `--lora` (including Gemma-4 fused TNPU graphs) fail closed.
- **5-complex execution:** Direct-C `/dev/aipu` bundles (`TNPU0001` MoE, `TNPU0002` Dense-27B / Muse Glimmer 1.5 / SmolSwarm-9B / EcoSlop-9B / Quokka / Nanbeige / FLUNG, `TNPU0003` Gemma-4 E2B, `TNPU0004` Gemma-4 E4B, `TNPU0005` Anima-Gem-2.9B DiT), Vulkan Mali-G720 GPU LM Head & ViT, Linlon VPU `/dev/video0` DMA-BUF hardware video decode, native DSpark/DFlash2/SoloSpec drafters, continuous batching (`tripi-server`), text-to-image generation (`POST /v1/images/generations`), persistent `.tpack` weight cache (`0.13-0.30 s` warm 27B load), runtime ACPI/DT CPU topology detection, and Cortex-A520 `MongrelDB v0.70.4` persistent `TRM1` v2 recall (`20.44 ms` microbench ingest, **`0.068 ms`** FM-Index, **`0.111 ms`** Sparse BM25, `6.61 s` cold `172`-file repo index, **`4.50 ms`** incremental `/v1/recall/reindex`, `--index-dir` + `--recall-auto` across OpenAI, Ollama `/api/chat`, tool calling, `tripi-cli`, and zero-dep stdio MCP `scripts/tripi_recall_mcp.py`).
- **6 GB Ternary 27B head-to-head (Loyal 6GB vs Bonsai 2.5 27B):** Both convert cleanly into TriPi's Wave 3.5 ternary CPU `USMMLA` and 3-Way Zhouyi V3 NPU kernels (`25.81` vs `25.73 tok/s pp512`). With phase-adaptive `7T <-> 8T` threading and 8-core ternary verify, both achieve peak prefill and peak decode in a single NPU+Spec run: **Bonsai 2.5** (`7.54 GB` disk) hits **`8.55*` GeoMean** (`9.37*` math, `25.59 pp512`) automatically via its built-in `blk.64` Auto-MTP head with zero extra drafter RAM, while **Loyal 6GB** (`6.16 GB` disk) hits **`8.47*` GeoMean** and **`10.23*` math** (`25.51 pp512`) with `Qwen3.8-27B-DFlash2`.
- **Startup & tokenization:** Fast mmap GGUF open, native BPE/SentencePiece tokenization (`17.5-200 us`), and Direct-C `.tnpu` binary replay cut cold-to-ready startup time cleanly.

For release notes and version-by-version changes, see [CHANGELOG.md](CHANGELOG.md). For complete Pure-C benchmark breakdowns and apples-to-apples `llama.cpp` / Google LiteRT-LM comparisons, see [Benchmarks](docs/BENCHMARKS.md).
At 128K context (`131,072` tokens, constant **`19.12 MiB`** resident FP16 KV), live `v2.0.0` Pure-C `Gemma 4 E2B` + Cortex-A520 `MongrelDB v0.70.4` RULER 128K (`N=20`/task, `160` samples × 3 tracks in [bench/ruler_128k_pure_c_live_v200.json](bench/ruler_128k_pure_c_live_v200.json)) improves 8-task macro accuracy from **`0.44%`** (Track A bounded-KV only) to **`77.19%`** (Track B retrieval-only LLM, **`100.0%`** across all 5 NIAH tasks) and **`89.47%`** (Track C with opt-in `--recall-corpus-stats` `programmatic_lexical_counter`, default OFF and explicitly distinct from LLM-only aggregation). Separately, `no_llm` retrieval-only span coverage across all 13 official NVIDIA/RULER tasks (`1,300` unseen samples/seed, no LLM generation) reaches **`84.64%` Track B / `97.69%` Track C** on unseen seed `20261216` (`qa_1 80.0%`) and **`78.34%` Track B / `93.62%` Track C** on unseen seed `v441` (`qa_1 39.0%`) ([RULER 128K](docs/LONG_CONTEXT_AND_RECALL.md#ruler-128k-at-131072-tokens)).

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
