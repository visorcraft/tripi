# TriPi

**100% Pure-C11 and Vulkan SPIR-V LLM inference engine for the Orange Pi 6 Plus.**

TriPi coordinates five hardware complexes on the CIX P1 (Sky1) SoC with zero Python dependencies at build time or runtime.
The Zhouyi V3 NPU and Cortex-A720 cores share model layers through direct `/dev/aipu` ioctls, the Mali-G720 GPU handles large vocabulary projections and vision, and the Linlon VPU decodes video.
Cortex-A520 cores handle async NPU submission, GPU submission, persistent MongrelDB session recall, and `io_uring` NVMe streaming.
Start with any supported GGUF, build with `make -j8`, and run directly from native binaries in `build/`.

## Start here

| I want to... | Guide |
| :--- | :--- |
| Build TriPi in Pure C and send a first request | [Quick Start](docs/QUICKSTART.md) |
| Set up drivers, permissions, and clocks safely | [Orange Pi 6 Plus setup](docs/ORANGEPI6PLUS_SETUP.md) |
| Compare Pure-C `v1.2.0`, `v1.1.0`, and `v1.0.0` 16-model and reference fleet benchmarks | [Benchmarks](docs/BENCHMARKS.md) |
| Understand the 19.12 MiB KV cache and RULER 128K | [Long context and recall](docs/LONG_CONTEXT_AND_RECALL.md) |
| Choose PLD, MTP, DFlash2, DSpark, or SoloSpec | [Speculative decoding](docs/SPECULATIVE_DECODING.md) |
| Run 120B to 235B MoE models on 32 GB | [NVMe streaming](docs/NVME_STREAMING.md) |
| Serve chat, completions, and recall over HTTP/SSE | [Multimodal inference and serving](docs/MULTIMODAL_AND_SERVING.md) |
| Explore CIX P1 kernels, Direct-C NPU, and memory layout | [Architecture](docs/ARCHITECTURE.md) |
| Review milestones and future work | [Roadmap](docs/ROADMAP.md) |
| Read the SGF and SoloSpec research audits | [Research notes](docs/RESEARCH_SGF_AND_SOLOSPEC.md) |

## Pure-C v1.2.0 Full 5-Complex headline results

Measured on the 32 GB Orange Pi 6 Plus (CIX P1 / CD8180, `./scripts/perf_mode.sh on`, isolated subprocess per target, `0` skipped, `0` failed, `0` NPU fallbacks) via `./build/tripi-bench` in [bench/v1.0.3_roadmap_final_scoreboard.json](bench/v1.0.3_roadmap_final_scoreboard.json), [bench/v1.0.3_27b_geomean_scoreboard.json](bench/v1.0.3_27b_geomean_scoreboard.json), [bench/sabi_noema_15_scoreboard.json](bench/sabi_noema_15_scoreboard.json), and [bench/sabi_noema_15_geomean_scoreboard.json](bench/sabi_noema_15_geomean_scoreboard.json). Rates are tokens per second (`pp512` = 512-token prompt, `tg` = generation, `*` = lossless speculative verification, `GeoMean` = 3-prompt chat `tg128` prose/code/math).

| Model | Best `pp512` (CPU -> Full Accel) | Warm TTFT | Best `tg` (Plain / Spec) | Accelerators & Memory (`RSS` + `WBUF`) |
| :--- | ---: | ---: | ---: | :--- |
| ERNIE-4.5-0.3B-PT `Q8_0` | `921.88` (CPU 6T) | `0.56 s` | **`90.63`** (`tg128`) | `6x A720` (`0.84 GiB`) |
| Gemma 4 E2B-it (`fast` / `balanced` / `lossless`) | **`656.45`** / `613.89` / `464.62` | `0.78 s` | `27.52` / **`42.47*`** (`38.07*` bal / `28.29*` loss) | 4-Complex NPU (`408` jobs) + `7x A720` (`1.01 + 1.23 GiB`) |
| LFM2-8B-A1B `Q4_K_M` | `152.82` warm (`141.49` med) | `3.35 s` | **`35.93`** warm (`30.88` med, `tg128`) | `8x A720` (`9.59 GiB`) |
| MiniCPM5-15B-A2.5B `Q4_K_M` | `101.95` -> **`123.76`** (`+21.4%`) | `4.14 s` | **`21.83`** (`tg128`) | Direct-C NPU (`54` jobs) + `8x A720` (`8.59 + 5.80 GiB`) |
| Qwen3.5-35B-A3B `UD-IQ2_XXS` | **`107.71`** (`107.17` NPU) | `4.75 s` | **`17.34`** (`17.05` NPU, `Q8_0` KV) | Direct-C NPU (`40` jobs) + `8x A720` (`9.21 + 10.94 GiB`) |
| Qwen4-35B-A3B `UD-IQ4_NL` | `94.81` -> **`95.19`** (NPU) | `5.38 s` | `12.33` / **`13.96*`** (Auto-MTP) | Direct-C NPU (`40` jobs) + `8x A720` (`14.82 + 8.59 GiB`) |
| Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS` | `81.25` (`77.19` NPU) | `6.30 s` | `12.25` / **`17.17*`** (PLD+MTP) | Direct-C NPU (`40` jobs, `-1.6 GiB` RSS) + `8x A720` |
| Qwen4-35B-A3B `GSQ-RCO-IQ2_S` | `77.66` (`76.04` NPU) | `6.59 s` | `13.37` / **`15.02*`** (Auto-MTP) | Direct-C NPU (`40` jobs) + `8x A720` (`9.40 + 12.11 GiB`) |
| SmallThinker-21B-A3B `Q3_K_S` | `78.03` (CPU 8T) | `6.56 s` | **`16.58`** (`tg128`) | `8x A720` `Q3K_FAST` (`9.27 GiB`) |
| Qwen3-30B-A3B `Q4_K_M` | `73.86` (CPU 8T) | `6.93 s` | **`17.45`** (`tg128`) | `8x A720` `Q8_0` KV (`14.50 GiB`) |
| **PrismML Bonsai 2.5 27B** (`PQ2_0-mtp`, 27B) | `17.58` -> **`25.73`** (`25.59` spec, `9.06x` `llama.cpp`) | `19.90 s` | `5.33` / **`8.55*`** GeoMean (`9.37*` math, NPU+Auto-MTP) | 3-Way NPU (`2,240` jobs) + `7x/8x A720` (`7.36 + 3.13 GiB`) |
| **Loyal AI Loyal 6GB** (`TQ1_0`, 27B) | `17.70` -> **`25.81`** (`25.51` spec, `9.09x` `llama.cpp`) | `19.84 s` | `5.18` / **`8.47*`** GeoMean (**`10.23*`** math, NPU+DF2) | 3-Way NPU (`2,240` jobs) + `7x/8x A720` (`9.66 + 3.13 GiB`) |
| Qwen3.8-27B `UD-Q4_K_M` (27B) | `11.76` -> **`17.14`** (`+45.7%`, `4.10x` `llama.cpp`) | `29.87 s` | `2.59` / **`5.42*`** GeoMean (`5.97*` math, NPU+GPU+DF2) | 3-Way NPU + Mali-G720 GPU Head (`12.42 + 5.88 GiB`) |
| **Sabi-Noema-1.5** `Q4_K_M` (27B LoopRes `96L`) | `6.15` -> **`10.12`** (`10.00` spec, `+64.6%` vs CPU) | `50.57 s` | `1.79` / **`3.91*`** GeoMean (`5.05*` math, NPU+GPU+DF2) | 3-Way NPU (`9,408` jobs) + Mali GPU Head (`12.53 + 5.88 GiB`) |
| Qwen3.8-Flash-Next `GSQ-RCO-Q2_0` (NVMe) | `15.02` (`16.65` best) | `34.51 s` | `7.33` (`tg64`, `io_uring`, `-15.6%` p99) | `8x A720` + A520 NVMe Stream (`5.53 GiB`) |
| gpt-oss-120b `MXFP4` (NVMe) | `12.58` (`13.01` best) | `40.73 s` | **`4.67`** (`tg64`, `io_uring`) | `8x A720` + A520 NVMe Stream (`15.19 GiB`) |

Key Pure-C `v1.2.0` architecture wins on Orange Pi 6 Plus:
- **Zero-Python 5-Complex unification:** Direct-C `/dev/aipu` bundles (`TNPU0001` MoE, `TNPU0002` Dense-27B, `TNPU0003` Gemma-4 E2B), Vulkan Mali-G720 GPU LM Head & ViT, Linlon VPU `/dev/video0` DMA-BUF hardware video decode, Pure-C DSpark/DFlash2/SoloSpec drafters, continuous batching (`tripi-server`), persistent `.tpack` weight cache (`0.13-0.30 s` warm 27B load), runtime ACPI/DT CPU topology detection, and Cortex-A520 `MongrelDB v0.70.1` recall (`20.44 ms` ingest, **`0.068 ms`** FM-Index, **`0.111 ms`** Sparse BM25, `20/20` hits).
- **6 GB Ternary 27B head-to-head (Loyal 6GB vs Bonsai 2.5 27B):** Both convert cleanly into TriPi's Wave 3.5 ternary CPU `USMMLA` and 3-Way Zhouyi V3 NPU kernels (`25.81` vs `25.73 tok/s pp512`). With `v1.1.0` phase-adaptive `7T <-> 8T` threading and 8-core ternary verify, both achieve peak prefill and peak decode in a single NPU+Spec run: **Bonsai 2.5** (`7.54 GB` disk) hits **`8.55*` GeoMean** (`9.37*` math, `25.59 pp512`) automatically via its built-in `blk.64` Auto-MTP head with zero extra drafter RAM, while **Loyal 6GB** (`6.16 GB` disk) hits **`8.47*` GeoMean** and **`10.23*` math** (`25.51 pp512`) with `Qwen3.8-27B-DFlash2`.
- **Startup & tokenization:** GGUF open is **10x to 19.6x faster**, BPE/SPM tokenization is **6.1x to 11.5x faster** (`66-200 us` for 512 tokens), and Direct-C `.tnpu` startup cuts NPU cold-to-ready time **2.94x** with zero TinyGrad/TinyJit compilation overhead.

### What's new in `v1.2.0`
- **Native LoopRes Recurrent-Depth Architecture (`sabicap/sabi-noema-1.5`):** Full fail-closed LoopRes `R=2` (`L16..48` -> `96` effective layers) across Pure-C CPU (`libtripi_v2.so`), 3-Way Zhouyi V3 NPU + Mali-G720 GPU Head (`csrc/tripi_dense27b.c`, zero extra WBUF RAM via `47 -> 16` ping-pong wrap, directly compatible with Qwen3.8-27B's weight-free `TNPU0002` graph), and stock `Qwen3.8-27B-DFlash2` speculation (`10.12 tok/s pp512` plain / `10.00` spec, **`3.91* tok/s`** chat `tg128` GeoMean, **`5.05*`** math, `16/16` exact greedy parity).
- **Tiled FP32 Depth-Attention Router & Hardened Verification:** 4-token-per-weight-row tiled `a_q`/`b_q` query projections, linear `vld1q_f32_x4` depth-attention value mixing, separate `A_FULL` virtual KV/GDN/conv state rollback and tree-verify replay, chunk-safe `tripi_v2_moe_get_last_x` for `n > 64` GPU-head prefills, fail-closed batch/slot/MoE-NPU guards, `17/17` ASan+UBSan PASS, and `34/34` strict-board tests PASS.

### Highlights from `v1.1.0` (vs `v1.0.0`)
- **27B Ternary & Dense NPU+Spec Breakthrough (`+26%` to `+52%` GeoMean):** Phase-adaptive `7T <-> 8T` threading (`F9`), calibrated draft widths (`F8`), and 8-core ternary verification eliminate the NPU-vs-decode trade-off: **Bonsai 2.5 27B** (`NPU + MTP`) jumps `6.38 ->` **`8.55 tok/s` GeoMean** (`+34.0%`, `math 9.37`, `pp512 25.59`), **Loyal 6GB** (`NPU + DFlash2`) jumps `5.64 ->` **`8.47 tok/s` GeoMean** (`+50.2%`, **`math 10.23`**, `pp512 25.51`), and **Qwen3.8-27B** (`NPU + GPU + DFlash2`) jumps `4.30 ->` **`5.42 tok/s` GeoMean** (`+26.0%`, `pp512 17.08`). Full `v1.0.0 -> v1.1.0` comparison in [Benchmarks](docs/BENCHMARKS.md#roadmap-final-fleet-comparison-v100-to-v110).
- **Fleet-Wide Speculation, Fused Top-K & Auto-MTP Defaults:** Calibrated `drafter_k` lifts **Gemma 4 E2B** DSpark **`+24.7%` to `+32.4%`** (`42.47 / 38.07 / 28.29 tok/s`) and **Qwen3-30B** DSpark **`+35.1%`**; fused parallel `Q8_0` top-k logits (`W2`) lift sampled Gemma-4 `+10.2%` to `+16.8%` with exact parity; `tripi-cli` and `tripi-server` now auto-enable lossless built-in GGUF MTP (e.g., Bonsai 2.5 `blk.64`, Qwen4 `blk.40`) on greedy requests (`--no-spec` disables).
- **Serving, Streaming, Vision/Hash & Runtime Kernel Upgrades:** Mixed prefill/decode continuous batching + tamper-checked persistent checkpoints (`0.46 MiB`), dual-priority `demand_q`/`prefetch_q` `io_uring` + `eventfd` NVMe streaming (`gpt-oss-120b` `+8.4% pp512` / `+9.9% tg64` to `4.67 tok/s`), ARMv9 `HWCAP_SHA2` (`8.7x-10.3x` SHA-256 at `1,863 MiB/s`), Mali-G720 `F16`/`Q8_0` vision offload (`-19.6%` Qwen3.8 / `-18.9%` Bonsai), `IQ1_M` / `Q2_K` SMMLA + fused GDN + GQA M=1 Flash-Decoding, and runtime ACPI/DT CPU topology auto-detection (`perf_mode.sh` + runtime core discovery).
- **Build Graph, Shared-Library ABI, Packaging & MongrelDB `v0.70.1`:** Object-file `-MMD -MP` build (`43` objects vs `99`, `0` warnings), `SONAME` + load-time `tripi_v2_check_abi()`, `-fvisibility=hidden` + explicit linker export maps (`0` symbol preemption), 11 orphan shaders pruned (`32` live), `$ORIGIN`-relative relocatable binaries + safe `make install`/`uninstall`, verified concurrent serving rules, and `MongrelDB v0.70.1`.

For the complete `v1.0.0 -> v1.1.0` 43-target comparison, preserved `v1.0.0` baseline matrix, Bonsai 2.5 vs Loyal 6GB breakdown, and `llama.cpp` / Google LiteRT-LM comparisons, see [Benchmarks](docs/BENCHMARKS.md).
At 128K context (`131,072` tokens, `19.12 MiB` resident FP16 KV), Cortex-A520 `MongrelDB v0.70.1` recall lifts Gemma 4 E2B from `0.0%` KV-only to **`90.0%` strict** retrieval-only (`9/10` tasks at `100%`) and **`100.0%` strict** with opt-in corpus statistics, and across all 13 official NVIDIA/RULER tasks (`1,300` fresh unseen samples) reaches **`84.64%` Track B** (`97.27%` non-aggregation) and **`97.69%` Track C** ([RULER 128K](docs/LONG_CONTEXT_AND_RECALL.md#ruler-128k-at-131072-tokens)).

## Choosing the right binary

| Goal | Command |
| :--- | :--- |
| Inspect GGUF metadata, architecture, and tensors | `./build/tripi-cli -m /path/to/model.gguf --inspect` |
| Generate text or chat interactively from a GGUF | `./build/tripi-cli -m /path/to/model.gguf --prompt "..." -n 128` |
| Run with Direct-C Zhouyi V3 NPU `.tnpu` bundle | `./build/tripi-cli -m /path/to/model.gguf --npu-cache /path/to/npu_dir` |
| Start the Pure-C OpenAI HTTP/1.1 + SSE + Multimodal + Recall server | `./build/tripi-server -m /path/to/model.gguf --host 127.0.0.1 --port 8000` |
| Index a repository into Cortex-A520 MongrelDB recall | `./build/tripi-index --out ~/.cache/tripi/recall_db .` |
| Repack an MoE GGUF into `.tstream` for NVMe streaming | `./build/tripi-pack-stream /path/to/model.gguf -o /path/to/model_4k.tstream` |
| Pack MoE or Dense-27B GGUF weights for Zhouyi V3 NPU | `./build/tripi-pack-npu --mode dense-tern -m /path/to/model.gguf -o /path/to/npu_dir` |
| Compile a `.tnpu` binary replay graph (`TNPU0001/2/3`) | `./build/tripi-build-tnpu --mode dense27b --cache /path/to/npu_dir` |
| Run the Pure-C automated verification suite (`34/34` strict board) | `make strict-test` |
| Run the Pure-C ARM64 fleet benchmark suite | `make bench` |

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

Start the Pure-C OpenAI-compatible HTTP/SSE server with optional Cortex-A520 MongrelDB recall:

```bash
./build/tripi-server -m "$model" --tmax 8192 --kv-type q8_0 \
  --recall-dir ~/.cache/tripi/recall_db \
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

- [csrc/](csrc/) contains the complete Pure-C11 inference engine, GGUF reader, BPE/SentencePiece tokenizer, Direct-C `/dev/aipu` NPU runtime, Vulkan Mali-G720 GPU runtime, `io_uring` NVMe streamer, MongrelDB recall engine, HTTP/1.1 + SSE server, offline packers, test suite (`tripi-test`), and benchmark suite (`tripi-bench`).
- [shaders/](shaders/) contains Valhall Mali-G720 GLSL compute shaders compiled to SPIR-V (`glslc`).
- [scripts/](scripts/) and [driver/](driver/) contain bash setup utilities, clock/governor scripts (`perf_mode.sh`), and `aipu.ko` driver patches.
- [bench/](bench/) stores verified ARM64 JSON benchmark scoreboards and telemetry.
- [docs/](docs/) contains architecture, setup, benchmark, long-context recall, speculative decoding, and NVMe streaming documentation.
- [recipes/](recipes/) holds Gemma-4 mixed-precision JSON quantization recipes (`recipes/rco_v*.json`) for `tripi-pack-npu --mode gemma4-rco --recipe <file>`.

## Key environment variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `TRIPI_SPV_DIR` / `TRIPI_LIB_DIR` | auto (`$ORIGIN`) | Override SPIR-V shader or shared-library lookup directory |
| `TRIPI_MODELS_DIR` | `~/ai_models` | Root directory for GGUF checkpoints and optional NPU `.tnpu` packs |
| `TRIPI_MONGRELDB_LIB` | `vendor/mongreldb/...` | Path to optional `libmongreldb.so` (`MongrelDB v0.70.1`) for Cortex-A520 recall |
| `TRIPI_GLOBAL_KV_WINDOW` / `TRIPI_GLOBAL_KV_SINKS` | `2048` / `64` | Bounded-KV window and sink count (`19.12 MiB` @ 1M+ on Gemma 4 E2B) |
| `TRIPI_NPU_WAIT_STATUS` / `TRIPI_NPU_BUSY_POLL` | `1` / `1` | Enables single-ioctl completion wait on custom `aipu.ko` |

## Board safety

Never write to `/sys/class/devfreq/*aipu*` or use `kill -9` on a PanVK GPU process.
Restore normal clocks with `./scripts/perf_mode.sh off`.
See [Security and board safety](SECURITY.md) and [Contributing](CONTRIBUTING.md).

## License and attribution

Licensed under [Apache-2.0](LICENSE). TriPi builds on [visorcraft/sky1-zhouyi-v3-driver](https://github.com/visorcraft/sky1-zhouyi-v3-driver) (forked from Reonarudo/sky1-zhouyi-v3-driver), uses [visorcraft/MongrelDB](https://github.com/visorcraft/MongrelDB) `v0.70.1` for Cortex-A520 persistent long-context recall, and complements [visorcraft/orange-pi-6-plus-gpu](https://github.com/visorcraft/orange-pi-6-plus-gpu) and [visorcraft/orange-pi-6-plus-npu](https://github.com/visorcraft/orange-pi-6-plus-npu).
