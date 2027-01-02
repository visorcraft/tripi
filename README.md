<p align="center">
  <img src="docs/assets/tripi-mascot-512.png" alt="TriPi mascot" width="220" />
</p>

<h1 align="center">TriPi™</h1>

<p align="center">
  <b>Heterogeneous 5-complex AI inference engine in C11 and Vulkan SPIR-V for CIX P1 (Sky1 / CD8180) systems.</b>
  <br />
  8x Cortex-A720 NEON/i8mm/BF16 · 4x Cortex-A520 async offload · Direct-C Zhouyi V3 NPU · Mali-G720 Vulkan SPIR-V · Linlon VPU · OpenAI / Ollama / Anthropic / Gemini APIs · 19.12 MiB bounded KV + MongrelDB 128K+ recall · NVMe <code>io_uring</code> streaming · Vision, Image, Audio, Video, Embeddings &amp; LoRA · Stable C11 &amp; Python ABI
</p>

<p align="center">
  <a href="https://github.com/visorcraft/tripi/releases/latest"><img src="https://img.shields.io/github/v/release/visorcraft/tripi?sort=semver" alt="Latest release" /></a>
  <a href="https://github.com/visorcraft/tripi/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/visorcraft/tripi/ci.yml?branch=main&amp;label=Portable%20CI%20Gate" alt="Portable CI Gate" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/built%20with-C11%20%2B%20Vulkan%20SPIR--V-00599C" alt="Built with C11 + Vulkan SPIR-V" />
  <img src="https://img.shields.io/badge/target-CIX%20P1%20(ARMv9.2)-333333?logo=arm&amp;logoColor=white" alt="Target: CIX P1 (ARMv9.2)" />
</p>

---

## What is TriPi?

TriPi is a native C11 and Vulkan SPIR-V inference runtime engineered specifically for **CIX P1 (Sky1 / CD8180)** ARMv9.2 systems. Core execution requires no Python runtime — build with `make -j8` to run GGUF and SafeTensors models directly from native binaries in `build/`, or embed `libtripi_engine.so.1` through its frozen C11 ABI or zero-dependency Python `ctypes` package. **New to TriPi? Start with the [Quick Start](docs/QUICKSTART.md) or browse the [Documentation Index](docs/README.md).**

Instead of leaving silicon idle behind a single accelerator, TriPi coordinates all five hardware complexes on the CIX P1 SoC concurrently:

| Hardware Complex | Silicon | Role in TriPi |
| :--- | :--- | :--- |
| **Big CPU Cluster** | 8x Cortex-A720 (ARMv9.2 `i8mm`, `dotprod`, `bf16`) | Quantized GEMV/GEMM (`Q8_0`, `Q4_K`, `IQ2–IQ4`, `TQ1_0`/`PQ2_0` ternary, `MXFP4`, `NF4`), FlashDecoding attention, speculative verification, diffusion, speech, and encoder kernels |
| **Efficiency Cluster** | 4x Cortex-A520 | Asynchronous NPU and GPU job submission, `io_uring` + `O_DIRECT` NVMe expert streaming, and persistent `MongrelDB v0.72.2` (`v0.71.0+` C ABI) session & repository recall |
| **NPU** | Zhouyi V3 (`/dev/aipu`) | Zero-copy Direct-C `.tnpu` binary replay graphs sharing dense, MoE, Gemma 4, and DiT projections in parallel with CPU cores |
| **GPU** | Mali-G720 MC10 (Vulkan / PanVK) | Valhall SPIR-V compute shaders (`33` shaders) for large-vocabulary LM heads, vision encoders (ViT), and optional Split-K / shared-expert offload |
| **Video Engine** | Linlon VPU (`/dev/video0`) | Zero-copy V4L2 M2M hardware H.264/HEVC video input decoding to DMA-BUF frames for multimodal pipelines |

## Key capabilities

- **Execution, Quantization & Speculation:**
  - Native GGUF and SafeTensors support across dense, MoE, Gated DeltaNet, Mamba-2, LoopRes, block-diffusion, byte-level, and vision-language families (`37` verified models).
  - ARMv9.2 NEON (`SDOT`, `USMMLA`, `BFMMLA`), Direct-C `/dev/aipu` `.tnpu` replay bundles, Mali-G720 Vulkan SPIR-V kernels, runtime ACPI/DeviceTree topology detection, and fast-load `.tpack` weight caches.
  - Lossless speculative decoding (Two-Level PLD, Auto-MTP, DFlash2 `B=16`, DSpark, Eagle3, SoloSpec) governed by a measured-economics auto-gate (`TRIPI_SPEC_GATE=1`) plus opt-in adaptive draft width (`TRIPI_SPEC_ADAPTIVE_K=1`).
- **Serving, APIs & Operations:**
  - Single-binary HTTP/1.0 & HTTP/1.1 + SSE/NDJSON server (`tripi-server`) speaking **OpenAI** (`/v1/*`, `/v1/responses`, `/v1/files`, `/v1/batches`), **Ollama** (`/api/*` with `keep_alive` TTL residency & blob management), **Anthropic** (`/v1/messages`), **Gemini** (`/v1beta/models/*`), and **llama-server** (`/props`, `/slots`, `/tokenize`, `/infill`) concurrently.
  - Continuous batching with tenant fairness, multi-model catalog leases, sandboxed Jinja2 chat templates, constrained decoding (JSON Schema, GBNF, regex), extended samplers & exact logprobs, runtime-loaded OpenSSL TLS 1.2/1.3, SHA-256 auth & quotas, JSON/Prometheus metrics, optional OTLP tracing, static Web UI, gRPC gateway, and multi-board replica routing.
- **Multimodal — Vision, Image, Audio, Video, Embeddings & Detection:**
  - **Vision & Video Input:** Mali-G720 + CPU vision encoders (`LFM3-VL-2B`, `Bonsai 2 Vision`, `SuperMuse Glimmer 1.5`, `SmolSwarm-9B`) and Linlon VPU H.264/HEVC frame decode.
  - **Image & Video Generation:** Text-to-image, masked edits, and variations via `Anima-Gem-2.9B` (CPU & Zhouyi V3 NPU), text-to-image and `/v1/images/variations` via `Ideogram 4` (`9.3B` NF4 DiT + FLUX.2 VAE; built-in HTTP `/v1/images/edits` intentionally returns `HTTP 501`), plus phase-sequential `Wan 2.1 1.3B` text-to-video.
  - **Speech, Embeddings, Reranking & AI Detection:** Pure-C `Whisper` (`small` / `large-v3-turbo`) ASR, `Kokoro-82M` `24 kHz` TTS with zero-dep C11 G2P, bidirectional BERT embeddings (`BGE-Small-EN-v1.5`), cross-encoder reranking (`MS-MARCO MiniLM-L-6-v2`), and `EcoSlop-9B` AI-text detection (`POST /v1/detect`).
- **Long Context, NVMe Streaming & LoRA:**
  - Constant **`19.12 MiB`** bounded FP16 KV cache (`W=2048, S=64`) with automatic RoPE rebasing, Hadamard compressed KV (`3-bit`/`4-bit`/`K8V4`), `MongrelKV v1.3.0` (`MKKV` / `MHSP v3` persistent multimodal memory), and Cortex-A520 `MongrelDB v0.72.2` (`v0.71.0+` C ABI) persistent repository & session recall across CLI, HTTP/Ollama auto-recall, and a zero-dep stdio MCP server.
  - Out-of-core **120B–235B MoE NVMe streaming** on 32 GB RAM via 4K-aligned `.tstream` expert packs and asynchronous `io_uring + O_DIRECT` prefetching on Cortex-A520 cores.
  - Universal modular runtime **LoRA** (`--lora` for HuggingFace PEFT SafeTensors & GGUF adapters with ARMv9.2 `BFMMLA` acceleration and request-selected registry) plus offline frozen-backbone LoRA training (`tripi-lora-train`).
- **Native C11 ABI & Python Packaging:**
  - Shared `libtripi_engine.so.1` library exporting strictly `25` explicit public C11 ABI symbols (`sizeof(TriPiStreamStats) == 312`), relocatable `pkg-config` & CMake targets, `.deb` / tarball / ARM64 container builds, and a zero-dependency Python `ctypes` wheel (`bindings/python`).

## Quick start

Review the [board safety rules](docs/ORANGEPI6PLUS_SETUP.md) before enabling peak clocks. From the repository root on CIX P1 Linux, install prerequisites, build all binaries and Vulkan SPIR-V shaders, and run the hardware smoke check:

```bash
./scripts/install.sh
make -j8
./scripts/perf_mode.sh on
make test
# Optional relocatable system install:
# sudo make install PREFIX=/usr/local
```

Run a GGUF checkpoint from the CLI (for multi-shard GGUFs, pass the `-00001-of-NNNNN.gguf` shard):

```bash
model=/path/to/model.gguf
./build/tripi-cli -m "$model" --inspect
./build/tripi-cli -m "$model" --prompt "The capital of Portugal is" -n 64 --pld
```

Launch the dual OpenAI + Ollama server with automatic incremental Cortex-A520 repository recall:

```bash
./build/tripi-server -m "$model" --tmax 8192 --kv-type q8_0 \
  --index-dir . --recall-auto \
  --host 127.0.0.1 --port 8000
```

Run with a Direct-C Zhouyi V3 NPU `.tnpu` bundle or stream a 120B+ MoE model from NVMe:

```bash
# Direct-C NPU acceleration
./build/tripi-cli -m /path/to/Qwen4-35B-A3B-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-npu --kv-type q8_0 --mtp --pld \
  --prompt "Write a C11 ring buffer." -n 128

# Out-of-core NVMe streaming (pack once, stream via A520 io_uring + O_DIRECT)
./build/tripi-pack-stream /path/to/model.gguf -o /path/to/model_4k.tstream --align 4096
./build/tripi-cli -m /path/to/model.gguf --stream --tstream /path/to/model_4k.tstream \
  --cache-gib 18.0 --io-backend 0 --prefetch-mode 4 \
  --prompt "Explain memory ordering in ARMv9." -n 128
```

For full driver setup, permissions, packaging, and recipes, see [Quick Start](docs/QUICKSTART.md) and [CIX P1 (Sky1) Setup](docs/ORANGEPI6PLUS_SETUP.md).

## Benchmarks

Measured on a 32 GB CIX P1 (Sky1 / CD8180, `./scripts/perf_mode.sh on`, isolated subprocess per target, **`37` models / `113` targets** in [`bench/scoreboard.json`](bench/scoreboard.json): `96` live `runs=3` staged targets — `86` from `v2.0.0` + `10` refreshed post-fix in `v2.1.0` at `dee5e3c` — with `0` skipped, `0` failed, and `0` NPU fallbacks, plus `17` preserved historical targets; across all `118` registered entries in `csrc/tripi_bench.c`, `96` are staged and `22` are unstaged — `17` preserved historical and `5` never measured) via `./build/tripi-bench`. All rates report **medians** (`pp512` = 512-token prompt, `tg` = generation, `*` = lossless speculative verification); for causal before/after checks across commits, use `./build/tripi-bench --paired-ab`.

### Representative highlights

| Class & Model | Primary Rate / Prefill | Latency / TTFT | Decode / Output Throughput | Accelerators & Memory (`RSS` + `WBUF`) |
| :--- | ---: | ---: | ---: | :--- |
| **Small LLM:** [ERNIE-4.5-0.3B-PT](docs/models/ernie-4.5-0.3b.md) (`Q8_0`) | **`862.73 tok/s`** (`pp512`) | `0.59 s` | **`88.76 tok/s`** (`tg128`) | `6x A720` (`0.87 GiB`) |
| **4-Complex NPU (Plain):** [Gemma 4 E2B-it](docs/models/gemma-4-e2b.md) (`fast` plain) | **`658.15 tok/s`** (`pp512`) | `0.78 s` | **`27.57 tok/s`** (`tg128`) | 4-Complex NPU (`408` jobs) + `7x A720` (`1.02 + 1.23 GiB`) |
| **4-Complex NPU (Spec):** [Gemma 4 E2B-it](docs/models/gemma-4-e2b.md) (`fast` + DSpark) | `426.79 tok/s` (`pp512`) | `1.20 s` | **`42.25* tok/s`** (`tg128`, `tau=2.12`) | 4-Complex NPU (`205` jobs) + `7x A720` (`1.26 + 1.23 GiB`) |
| **Spec / Vision-Language:** [LFM3-1.7B](docs/models/lfm3-1.7b.md) / [LFM3-VL-2B](docs/models/lfm3-vl-2b.md) | **`211.76`** / **`218.15 tok/s`** | `0.87 s` (`613.6 ms` ViT) | **`63.65*`** / **`46.45* tok/s`** (DFlash2) | `8x A720` + Mali ViT (`2.07` / `2.36 GiB`) |
| **35B MoE (NPU):** [Qwen3.5-35B-A3B](docs/models/qwen3.5-35b-a3b.md) (`accel-plain`) | `79.42 tok/s` (`pp512`) | `6.45 s` | **`16.63 tok/s`** (`tg128`, `Q8_0` KV) | Direct-C NPU (`40` jobs) + `8x A720` (`9.23 + 10.94 GiB`) |
| **35B MoE (CPU):** [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b-iq4-nl.md) (`UD-IQ4_NL`, `cpu-plain`) | **`89.79 tok/s`** (`pp512`) | `5.70 s` | **`12.05 tok/s`** (`tg128`, `Q8_0` KV) | `8x A720` CPU-only (`15.46 GiB` RSS) |
| **27B Ternary Dense:** [Bonsai 2.5 27B](docs/models/bonsai-2.5-27b.md) (`PQ2_0-mtp`) | **`24.80 tok/s`** (`pp512`, NPU) | `20.65 s` | **`7.16*`** NPU / `6.67*` CPU (Auto-MTP) | 3-Way NPU (`2,240` jobs) + `7x/8x A720` (`7.22 + 3.13 GiB`) |
| **120B+ NVMe Stream:** [Qwen3.8-Flash-Next](docs/models/qwen3.8-flash-next.md) / [gpt-oss-120b](docs/models/gpt-oss-120b.md) *(hist)* | **`15.01`** / **`12.58 tok/s`** *(hist)* | `34.11` / `40.73 s` | **`7.07`** / **`4.67 tok/s`** *(hist)* (`tg64`, `io_uring`) | `8x A720` + A520 NVMe Stream (`13.67` / `15.19 GiB`) |
| **Image Gen:** [Ideogram 4](docs/models/ideogram-4.md) (`NF4`) / [Anima-Gem-2.9B](docs/models/anima-gem-2.9b.md) | `23.72 s/step` / `20.19 s/step` | `2.36 s` / `6.36 s` VAE | **`109.09 s`** (`256x256` 4-step) / **`573.01 s`** (`512x512` 28-step NPU) | `8x A720` `BFMMLA` (`14.54 GiB` HWM) / `TNPU0005` (`3.48 GiB` HWM) |
| **Speech (ASR & TTS):** [Whisper `small`](docs/models/whisper.md) / [Kokoro-82M](docs/models/kokoro-82m.md) | `5.0 s` / `7.975 s` audio | **`5.74 s`** / **`8.47 s`** | **`RTF=1.15`** (`0.87x`) / **`RTF=1.06`** (`0.94x RT`) | `8x A720` NEON (`1.12 GiB` / `383.6 MiB` RSS) |
| **Text-to-Video:** [Wan 2.1 1.3B T2V](docs/models/wan21-t2v-1.3b.md) (`256x160x5f`) | `14.10 s` UMT5 / `32.38 s` DiT | `3.77 s` 3D VAE | **`50.26 s`** real 4-step clip (`0` swap) | `8x A720` phase-sequential (`11.70 GiB` HWM) |
| **Embed & Rerank:** [BGE-Small-EN-v1.5](docs/models/bge-small-embed.md) / [MiniLM-L-6-v2](docs/models/minilm-rerank.md) | `seq=512` / `8` docs (`F32`) | `4,803.89 ms` / **`306.97 ms`** | **`106.58 tok/s`** (`cos=1.000000`) / **`26.06 docs/s`** | `8x A720` NEON (`117.8` / `72.5 MiB` RSS) |

**128K Long Context (RULER 128K):** With a constant **`19.12 MiB`** bounded FP16 KV cache (`W=2048, S=64`) and Cortex-A520 `MongrelDB v0.70.4` recall, live `v2.0.0` Pure-C `Gemma 4 E2B` (`131,072` tokens, `N=20`/task, `160` samples × 3 tracks in [`bench/ruler_128k_pure_c_live_v200.json`](bench/ruler_128k_pure_c_live_v200.json)) improves 8-task macro accuracy from **`0.44%`** (Track A bounded-KV only) to **`77.19%`** (Track B retrieval-only LLM; **`100.0%`** across all 5 NIAH tasks) and **`89.47%`** (Track C with opt-in `--recall-corpus-stats` `programmatic_lexical_counter`, default OFF and distinct from LLM-only aggregation). See [RULER 128K details](docs/LONG_CONTEXT_AND_RECALL.md#ruler-128k-at-131072-tokens).

- **[Full Benchmarks (`37` models / `113` targets)](docs/BENCHMARKS.md)** — complete scoreboards, paired ABBA/BAAB studies, and `llama.cpp` / Google LiteRT-LM comparisons
- **[Per-Model Guides (`37` models)](docs/models/README.md)** — optimal setup, flags, memory footprints, and gotchas for every supported model
- **[Raw Telemetry (`bench/scoreboard.json`)](bench/scoreboard.json)** — machine-readable ARM64 JSON scoreboards and RULER 128K logs

## CLI & tooling

| Binary / Tool | Purpose |
| :--- | :--- |
| `build/tripi-cli` | Inspect GGUF/SafeTensors checkpoints, run text/vision/image/audio/video/detect inference, NPU `.tnpu`, NVMe streaming, and runtime `--lora` |
| `build/tripi-server` | Multi-protocol HTTP/1.1 + SSE/NDJSON server (OpenAI, Ollama, Anthropic, Gemini, llama-server) with continuous batching, auto-recall, auth, TLS, and metrics |
| `build/tripi-index` | Build or incrementally update a persistent Cortex-A520 MongrelDB repository recall database |
| `build/tripi-pack-npu` | Pack MoE, Dense, FLUNG, Gemma 4, or Anima weights for Zhouyi V3 NPU offload |
| `build/tripi-build-tnpu` | Compile offline `.tnpu` binary replay graphs (`TNPU0001`–`TNPU0005`) |
| `build/tripi-pack-stream` | Repack MoE GGUF experts into 4K-aligned `.tstream` files for `io_uring + O_DIRECT` NVMe streaming |
| `build/tripi-lora-train` | Offline frozen-backbone LoRA fine-tuning on CIX P1 CPU cores |
| `build/tripi-quantize` | Direct HuggingFace SafeTensors-to-GGUF v3 conversion, `Q8_0`/`Q4_K` quantization, and importance-matrix calibration |
| `build/tripi-bench` | Fleet scoreboard runner (`make bench`) and paired ABBA/BAAB statistical A/B harness (`--paired-ab`) |
| [`scripts/tripi_recall_mcp.py`](scripts/tripi_recall_mcp.py) | Zero-dependency stdio MCP server exposing TriPi's Cortex-A520 recall index to coding agents |
| [`tools/grpc_gateway/`](tools/grpc_gateway/) | Optional authenticated gRPC gateway fronting `tripi-server` |

## Documentation

Browse the complete, categorized guide catalog in **[`docs/README.md`](docs/README.md)**:

- **Getting Started & Setup:** [Quick Start](docs/QUICKSTART.md) · [CIX P1 (Sky1) Setup](docs/ORANGEPI6PLUS_SETUP.md) · [Installation & Packaging](docs/INSTALLATION.md) · [ARM64 Containers](docs/CONTAINERS.md) · [HF Conversion & Quantization](docs/HF_CONVERSION_AND_QUANTIZE.md)
- **Benchmarks & Models:** [Benchmarks (`37` models / `113` targets)](docs/BENCHMARKS.md) · [Per-Model Guides (`37` models)](docs/models/README.md) · [Raw Telemetry (`bench/scoreboard.json`)](bench/scoreboard.json)
- **Serving, APIs & Multimodal:** [Multimodal & Serving](docs/MULTIMODAL_AND_SERVING.md) · [Ollama API](docs/OLLAMA_API.md) · [Responses API](docs/RESPONSES_API.md) · [Anthropic, Gemini & llama-server Adapters](docs/PROTOCOL_ADAPTERS.md) · [Compatibility Matrix](docs/COMPATIBILITY_MATRIX.md) · [Sampling & Logprobs](docs/SAMPLING_AND_LOGPROBS.md) · [Constrained Decoding](docs/CONSTRAINED_DECODING.md) · [Chat Templates & Jinja2](docs/TEMPLATES.md) · [LoRA Serving](docs/LORA_SERVING.md) · [Image Edits & Variations](docs/IMAGE_EDITS_AND_VARIATIONS.md) · [Audio & Video](docs/AUDIO_AND_VIDEO_PROTOTYPES.md) · [Embeddings & Encoders](docs/EMBEDDINGS_AND_ENCODERS.md) · [Auth & Quotas](docs/AUTH_AND_SECURITY.md) · [TLS & gRPC](docs/TLS_AND_GRPC.md) · [Observability](docs/OBSERVABILITY.md)
- **Long Context, Speculation & Streaming:** [Long Context & Persistent Recall](docs/LONG_CONTEXT_AND_RECALL.md) · [Speculative Decoding](docs/SPECULATIVE_DECODING.md) · [Speculative Prefill](docs/SPECULATIVE_PREFILL.md) · [Out-of-Core NVMe Streaming](docs/NVME_STREAMING.md) · [KV Precision & Batching](docs/KV_PRECISION_AND_BATCHING.md) · [Performance Tuning](docs/PERFORMANCE_TUNING.md)
- **Architecture, ABI & Testing:** [Architecture & Silicon](docs/ARCHITECTURE.md) · [Engine Isolation](docs/ENGINE_ISOLATION.md) · [C11 ABI Contract](docs/C_ABI.md) · [Python Bindings](docs/PYTHON.md) · [CI, Testing & Hardware Gate](docs/CI_AND_TESTING.md) · [Distributed Serving](docs/DISTRIBUTED_SERVING.md) · [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md)

## Testing & configuration

### Verification suites

Portable x86_64/ARM64 host verification executes the **`100`-entry portable host manifest** (100 entries: 86 Make targets, 3 Section-9 model programs, 1 standalone ASan/UBSan build, and 10 dry runs) separately from the CIX P1 hardware gate (`make strict-test`):

```bash
# 1. Portable host sanitizer/TSan manifest, doc-sync hygiene, and CI self-tests
make ci-host
make check-docs
make test-ci-gates

# 2. AArch64 cross-compilation check (170 C TUs, 33 Valhall SPIR-V shaders, 25 public ABI symbols)
make ci-crosscheck

# 3. CIX P1 ARM64 hardware gate (trusted board only; strict-test does not run host suites)
make -j8 WERROR=1
make strict-test        # 79 registered hardware cases, zero skips
make sanitize WERROR=1  # 55 board ASan + UBSan cases
```

See [CI, Testing & Hardware Gate](docs/CI_AND_TESTING.md) for the complete manifest and hardware gate record template.

### Key environment variables

Configuration follows one authoritative precedence order: **explicit CLI/API option > config file > `TRIPI_<AREA>_<NAME>` env > library default** ([configuration policy](docs/CI_AND_TESTING.md#6-authoritative-configuration--feature-gating-policy)).

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `TRIPI_MODELS_DIR` | `~/ai_models` | Root directory for model checkpoints and optional `.tnpu` packs |
| `TRIPI_SPV_DIR` / `TRIPI_LIB_DIR` | auto (`$ORIGIN`) | Override SPIR-V shader or shared-library search directory |
| `TRIPI_MONGRELDB_LIB` | `vendor/mongreldb/libmongreldb.so` | Path to optional `MongrelDB v0.72.2` (`v0.71.0+` C ABI) shared library for A520 recall |
| `TRIPI_GLOBAL_KV_WINDOW` / `TRIPI_GLOBAL_KV_SINKS` | `2048` / `64` | Bounded-KV window and sink count (`19.12 MiB` @ 1M+ on Gemma 4 E2B) |
| `TRIPI_RECALL_CORPUS_STATS` | `0` | Opt-in programmatic lexical term counter (`--recall-corpus-stats`, default OFF) |
| `TRIPI_SPEC_GATE` / `TRIPI_SPEC_ADAPTIVE_K` | `1` / `0` | Speculation auto-gate (default ON) and opt-in adaptive draft width (`k=0..4`) |
| `TRIPI_NPU_WAIT_STATUS` / `TRIPI_NPU_BUSY_POLL` | `1` / `1` | Single-ioctl NPU completion wait on custom `aipu.ko` |
| `TRIPI_PLACEMENT_AUTOTUNE` | `0` | Enable runtime phase placement probing and persistent cache (`--placement-autotune`) |
| `TRIPI_GPU_SHARED` | `0` | Opt-in Mali-G720 shared-expert offload at `M=1` (default OFF on 8x A720) |

## Repository layout

```text
tripi/
├── csrc/        # Core C11 engine, model backends, Direct-C NPU, Vulkan GPU, server, CLI, packers & bench
├── shaders/     # Valhall Mali-G720 GLSL compute shaders compiled to SPIR-V (glslc)
├── tests/       # CIX P1 board test suite (tripi-test) and portable host sanitizer suites (tests/host/)
├── bindings/    # Zero-dependency Python ctypes binding & PEP 427 wheel (bindings/python/)
├── packaging/   # pkg-config, CMake targets, .deb/tarball builders, systemd unit & ARM64 Dockerfile
├── tools/       # Optional authenticated gRPC gateway and multi-replica router
├── webui/       # Static zero-XSS Web UI for tripi-server
├── scripts/     # Install, clock control (perf_mode.sh), CI gates, probes, gauntlet & stdio MCP recall
├── driver/      # Zhouyi V3 aipu.ko patches and loader helpers
├── recipes/     # Gemma-4 mixed-precision JSON quantization recipes
├── bench/       # Verified ARM64 benchmark scoreboards (scoreboard.json) and RULER 128K telemetry
└── docs/        # Architecture, setup, API, benchmark, and 37 per-model guides (docs/models/)
```

## Board safety, contributing & license

> [!WARNING]
> **CIX P1 Hardware Safety Rules:**
> - **Never** write to `/sys/class/devfreq/*aipu*` (causes SoC/kernel lockup).
> - **Never** send `kill -9` (`SIGKILL`) to an active Mali-G720 PanVK GPU process; stop gracefully with `SIGINT` or `SIGTERM`.
> - Always restore normal clocks with `./scripts/perf_mode.sh off` after benchmarking.

See [SECURITY.md](SECURITY.md), [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), and [CHANGELOG.md](CHANGELOG.md).

Licensed under [Apache-2.0](LICENSE). **TriPi™** and the TriPi logo/mascot are trademarks of VisorCraft; Apache-2.0 does not grant trademark rights - see [`TRADEMARKS.md`](TRADEMARKS.md). TriPi builds on [visorcraft/sky1-zhouyi-v3-driver](https://github.com/visorcraft/sky1-zhouyi-v3-driver) (forked from Reonarudo/sky1-zhouyi-v3-driver), integrates [visorcraft/MongrelDB](https://github.com/visorcraft/MongrelDB) `v0.72.2` (`v0.71.0+` C ABI) for Cortex-A520 persistent long-context recall and [visorcraft/MongrelKV](https://github.com/visorcraft/MongrelKV) `v1.3.0` (`MKKV` / `MHSP v3`) for persistent KV and multimodal hybrid-state memory, and complements [visorcraft/orange-pi-6-plus-gpu](https://github.com/visorcraft/orange-pi-6-plus-gpu) and [visorcraft/orange-pi-6-plus-npu](https://github.com/visorcraft/orange-pi-6-plus-npu).
