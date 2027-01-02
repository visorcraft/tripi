# TriPi CIX P1 Engine: Quick Start Guide

[TriPi documentation](../README.md) · [Docs Index](README.md)

Step-by-step guide to build, verify, and run **TriPi** (C11 + Vulkan SPIR-V) on **CIX P1 (Sky1 / CD8180)** systems.

> **Board Safety Rules (Read First):**
> 1. **NEVER** write to Zhouyi NPU devfreq sysfs (`/sys/class/devfreq/*aipu*`): firmware boots the NPU at full `1.2 GHz` automatically, and writing NPU devfreq nodes can hang the SoC.
> 2. **NEVER** `kill -9` (`SIGKILL`) a process using the Mali-G720 GPU (`panvk`/`panthor`): always stop CLI commands and servers gracefully with `Ctrl+C` (`SIGINT`) or `SIGTERM`.

---

## 1. Prerequisites

Plain CPU execution on the 8x Armv9.2 Cortex-A720 cores runs any supported GGUF or SafeTensors model out of the box with only `gcc` and `make`. Adding the optional Zhouyi V3 NPU driver, Mali-G720 PanVK Vulkan stack, Linlon VPU, `liburing`, and MongrelDB `v0.72.2` (`v0.71.0+` C ABI) unlocks full 5-complex heterogeneous acceleration.

| Component | Required? | Reference Configuration |
| :--- | :--- | :--- |
| **Board / CPU** | Required | CIX P1 / CD8180 Sky1 (8x A720 + 4x A520), 32-64 GB LPDDR5, active fan/heatsink |
| **Toolchain** | Required | `gcc` (Armv9.2 `i8mm`+`dotprod`), `make` |
| **GPU / Vulkan** | Recommended | Mainline `panthor` + Mesa `26.2.7+` `panvk` (`/dev/dri/renderD128`), `libvulkan-dev`, `glslc` |
| **NVMe io_uring** | Recommended | `liburing-dev` (enables `io_uring + O_DIRECT` out-of-core MoE streaming) |
| **Zhouyi V3 NPU Driver** | Optional (NPU offload) | [`visorcraft/sky1-zhouyi-v3-driver`](https://github.com/visorcraft/sky1-zhouyi-v3-driver) zero-copy `aipu.ko` (`/dev/aipu`) on Linux `6.19+` DT (`acpi=off`). Runtime inference only needs `aipu.ko` + a `.tnpu` bundle. |
| **Zhouyi V3 Toolchain (`libaiputoolchain.so`)** | Optional (building `.tnpu` bundles only) | Shipped at `/usr/share/cix/lib/onnxruntime/` by the aarch64 CIX vendor package `cix-npu-onnxruntime` (preinstalled in the official CIX Debian/Ubuntu image; requires sibling `libaipu_buildingtool.so` and `libaiputoolchain_core.so`, and does **not** link or require `libAIPUOGB.so.1`). Override with `ZHOUYI_TOOLCHAIN_DIR`. **Not required** for `tripi-cli`, `tripi-server`, `tripi-pack-npu`, or when using prebuilt weight-free MoE (`TNPU0001`), Dense/FLUNG (`TNPU0002`), and Anima-Gem-2.9B (`TNPU0005`) `.tnpu` release assets. Building Gemma 4 E2B (`TNPU0003`) and Nemotron-3.5-Bolt-E4B (`TNPU0004`) bundles locally does require `libaiputoolchain.so`. |
| **Linlon VPU** | Optional (hardware video) | `/dev/video0` (`amvx` V4L2 M2M) for zero-copy H.264/HEVC to `RGBM` DMA-BUF decode |
| **MongrelDB `v0.72.2`** | Optional (1M+ recall, `v0.71.0+` C ABI) | `libmongreldb.so` placed under `vendor/mongreldb/` or set via `TRIPI_MONGRELDB_LIB` |

Install OS build dependencies on CIX P1 Linux:

```bash
sudo apt update && sudo apt install -y \
  build-essential gcc make pkg-config \
  libvulkan-dev vulkan-tools glslc liburing-dev
```

For udev rules, `/dev/cpu_dma_latency`, `aipu.ko` installation (`./driver/reload_npu_driver.sh`), and troubleshooting, see [`docs/ORANGEPI6PLUS_SETUP.md`](ORANGEPI6PLUS_SETUP.md).

---

## 2. Build, Test & Peak Clocks

### Build and Test
Run the idempotent build script (compiles all SPIR-V shaders, shared C libraries, and standalone binaries, then runs `make test`):

```bash
./scripts/install.sh
```

Or drive `make` directly:

```bash
make clean && make -j8     # Compile all libraries, 33 SPIR-V shaders, and native binaries (LTO=1 default, 0 warnings; use LTO=0 for faster dev builds)
make test                  # Run the CIX P1 hardware verification binary (build/tripi-test; does NOT run host suites)
make strict-test           # Run all 79 registered CIX P1 board cases with zero skips allowed
make sanitize WERROR=1     # Build and run all 55 filtered ARM64 ASan + UBSan board checks
make bench                 # Run the 32-model / 101-target ARM64 benchmark suite (build/tripi-bench)

# Portable host verification (x86_64 or ARM64 Linux host — runs separately from make strict-test):
make ci-host               # Full 90-entry portable host manifest (76 Make targets + 3 Section-9 + 1 standalone + 10 dry runs; 12 fuzz corpora)
make ci-crosscheck         # AArch64 Cortex-A720 cross-compilation check (150 Makefile-derived TUs + 33 SPIR-V shaders)
make test-ci-gates         # Negative & safety self-tests (export hygiene, WERROR=1, empty filter fail, zero-SIGKILL teardown)
```

For C consumer installation (`pkg-config` / CMake), `.deb`/`.tar.gz` native packages (`make deb`, `make package`), non-`SIGKILL` `systemd` service setup, optional ARM64 containers, and the `bindings/python` wheel (`make wheel`), see [Installation](INSTALLATION.md), [Containers](CONTAINERS.md), [Python Binding](PYTHON.md), and [CI & Testing](CI_AND_TESTING.md).

Useful installer flags:

```bash
./scripts/install.sh --check-only   # Inspect toolchain, devices, and MongrelDB availability
./scripts/install.sh --skip-test    # Build without running make test
./scripts/install.sh --clean        # Clean build/ before rebuilding
```

### Enable Peak Performance Mode
Stock Linux boots with CPU boost off and Panthor GPU clocks down to `72 MHz` between bursts. Unlock peak clocks before benchmarking or serving:

```bash
./scripts/perf_mode.sh on
```

Restore power-saving defaults when finished:

```bash
./scripts/perf_mode.sh off
```

---

## 3. Running Models with `build/tripi-cli`

For model-specific optimal setup, NPU/NVMe prep, verified speed trade-offs, and gotchas across all 32 supported models, see the [Model guides](models/README.md).

All GGUF and SafeTensors loading, single/multi-shard mmap, BPE/SPM tokenization, chat templating, inference, speculative decoding, and Direct-C `/dev/aipu` NPU replay run inside native binaries in `build/`:

```bash
# 1. Inspect GGUF architecture, shards, tensors, and tokenizer (~10-65 ms)
./build/tripi-cli -m /path/to/model.gguf --inspect

# 2. Run single-prompt generation with chat template
#    (models with a built-in GGUF MTP head such as Bonsai 2.5 or Qwen4 auto-enable lossless MTP on greedy runs; pass --no-spec to disable)
./build/tripi-cli -m /path/to/model.gguf --chat \
  -p "What is the capital of Portugal?" -n 128

# 2b. Run pixelLM-10M directly from its SafeTensors directory or model.safetensors (tokenizer-free UTF-8 bytes)
./build/tripi-cli -m /path/to/pixellm-10m --pixel-quant q8 -p "Hello world" -n 120 --temp 0
./build/tripi-cli -m /path/to/pixellm-10m/model.safetensors --pixel-quant bf16 -p "" -n 120 --temp 0
./build/tripi-server -m /path/to/pixellm-10m --host 127.0.0.1 --port 8000 --max-batch 8 --pixel-quant q8

# 3. Run Qwen4-35B-A3B (2-shard split) with Direct-C /dev/aipu NPU + Q8_0 KV + Hybrid PLD+MTP
./build/tripi-cli \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-gsq-rco-npu \
  --kv-type q8_0 --mtp --pld --tmax 8192 \
  -p "Write a concise C binary search function." -n 128

# 4. Run Qwen3.5-35B-A3B with Bounded Q8_0 KV ring + Direct-C NPU + PLD
./build/tripi-cli \
  -m /path/to/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf \
  --npu-cache /path/to/qwen35-35b-a3b-npu \
  --kv-type q8_0 --kv-window 2048 --kv-sinks 64 --pld --tmax 16384 \
  -p "Explain cache locality on ARMv9 CPUs." -n 128

# 5. Run Sabi-Noema-1.5 (27B LoopRes R=2, 96 effective layers) with 3-Way NPU + GPU Head + Qwen3.8-27B DFlash2
./build/tripi-cli \
  -m /path/to/sabi-noema-1.5-Q4_K_M.gguf \
  --npu-cache /path/to/sabi-noema-1.5-npu-q4t \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --gpu-head-frac 0.25 --chat \
  -p "Write a C11 LRU cache." -n 128

# 6. Run Matilda Quokka 1 (40B, 96L + Relay) with 3-Way NPU + Mali-G720 GPU Head + Q8_0 KV
./build/tripi-cli \
  -m /path/to/Matilda-Quokka-1-40B-Q4_K_M.gguf \
  --npu-cache /path/to/matilda-quokka-1-npu-q4t \
  --kv-type q8_0 --gpu-head-frac 0.25 --chat \
  -p "Summarize ARMv9 memory ordering." -n 128

# 7. Run Nanbeige4.3-3B (22L x2 Loop) with 3-Way NPU + GPU Head + official DFlash2
./build/tripi-cli \
  -m /path/to/Nanbeige4.3-3B-Q4_K_M.gguf \
  --npu-cache /path/to/nanbeige4.3-3b-npu-ffn \
  --drafter /path/to/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --gpu-head-frac 0.40 --chat \
  -p "Write a C11 binary heap." -n 128

# 8. Run NVIDIA Nemotron-3.5-Bolt-E4B-4GB (TNPU0004) with DFlash k=3 (and optional --image)
./build/tripi-cli \
  -m /path/to/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf \
  --npu-cache /path/to/nemotron-3.5-bolt-e4b-npu-q4t \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 --chat -p "Explain speculative decoding." -n 128

# 9. Run FLUNG-8B (continuous-latent block-diffusion, L=128) with balanced TNPU0002 offload
./build/tripi-cli \
  -m /path/to/FLUNG-8B-5.6G-Q5_K_M.gguf \
  --npu-cache /path/to/flung-8b-npu-q4t \
  --flung-steps 32 --chat -p "Write a Python Fibonacci function." -n 128

# 10. Run LFM3-1.7B or ZAYA1.5-8B-Diffusion (CPU optimal; opt-in ZAYA single_forward via --draft-heads)
./build/tripi-cli -m /path/to/LFM3-1.7B-QAD-Q4_0.gguf --chat -p "Hello!" -n 128
./build/tripi-cli -m /path/to/Zaya1.5-8B-Diffusion-Q4_K_M.gguf --chat -p "Hello!" -n 128
# Optional lossless ZAYA1.5 parallel single_forward mode:
# ./build/tripi-cli -m /path/to/Zaya1.5-8B-Diffusion-Q4_K_M.gguf --draft-heads /path/to/draft-heads.safetensors --chat -p "Hello!" -n 128

# 11. Run SmolSwarm-9B (32L GDN 3:1 + Vision, auto Q8_0 KV) with 3-Way NPU + Mali-G720 GPU Head + PLD
./build/tripi-cli \
  -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  --npu-cache /path/to/smolswarm-9b/npu-q4t \
  --gpu-head-frac 0.25 --pld --tmax 131072 --chat \
  -p "Write a C function to reverse a linked list." -n 128
# Optional vision with mmproj-BF16.gguf:
./build/tripi-cli \
  -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  --mmproj /path/to/smolswarm-9b/mmproj-BF16.gguf \
  --image /path/to/image.png --chat -p "What text is shown in this image?" -n 64

# 12. Generate a 512x512 PNG with Anima-Gem-2.9B (40L Cosmos DiT + Wan 2.1 BFMMLA VAE)
./build/tripi-cli \
  -m /path/to/anima-gem-2.9b \
  --npu-cache /path/to/anima-gem-2.9b/npu_q4t --anima-quant q4 \
  --sampler dpmpp2m --steps 16 --cfg 4.5 --width 512 --height 512 --seed 42 \
  -p "masterpiece, best quality, a serene mountain lake at sunset" \
  --image-out output.png

# 13. Run EcoSlop-9B AI-text detection (merged NPU or zero-merge runtime LoRA) or universal --lora
./build/tripi-cli -m /path/to/ecoslop-9b/EcoSlop-9B-Q4_K_M.gguf \
  --detect-heads /path/to/ecoslop-9b/dualdet_v3.safetensors \
  --threads 7 -p "Document text to classify..."

# Zero-merge runtime LoRA (supports PEFT SafeTensors & GGUF LoRA, repeatable --lora <path[:scale]>):
./build/tripi-cli -m /path/to/ecoslop-9b/Qwen3.5-9B-Base-Q8_0.gguf \
  --lora /path/to/ecoslop-9b/dualdet_v3.safetensors \
  --detect-heads /path/to/ecoslop-9b/dualdet_v3.safetensors \
  --threads 8 -p "Document text to classify..."

# 14. Run PrismML Ternary Bonsai 2 (4B / 9B) Vision with Mali-G720 ViT offload + built-in MTP
./build/tripi-cli -m /path/to/Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf \
  --mmproj /path/to/Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf \
  --vision-gpu-frac 0.24 --image /path/to/photo.png \
  --threads 8 --tmax 4096 --chat -p "Describe this image in detail." -n 256

# 15. Run NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (ARMv9.2 SDOT + Mali-G720 GPU LM Head)
./build/tripi-cli -m /path/to/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf \
  --gpu-head-frac 0.25 --threads 8 --tmax 8192 --chat \
  -p "Explain Mamba-2 selective state spaces concisely." -n 128

# 16. Generate a 256x256 PNG with Ideogram 4 NF4 (9.3B BFMMLA DiT + FLUX.2 VAE)
./build/tripi-cli -m /path/to/ideogram-4-nf4 --image-backend ideogram4 \
  --width 256 --height 256 --steps 4 --seed 42 --threads 8 \
  -p "a warm-lit vintage brass lantern on a wooden desk" --image-out out.png

# 17. Ground CLI answers against a local repository with Cortex-A520 MongrelDB recall
#     (use --index-dir <repo> to auto-index incrementally, or --recall-dir <db> for an existing store;
#      logs `[tripi-cli] recall sources:` to stderr)
./build/tripi-cli -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  --npu-cache /path/to/smolswarm-9b/npu-q4t \
  --index-dir /path/to/repo --chat -n 64 --temp 0 \
  -p "Which helper snaps a byte offset to a valid UTF-8 codepoint boundary?"

# 18. Advanced sampling, exact logprobs, constrained decoding (JSON Schema/GBNF/Regex),
#     explicit embedded Jinja2 templates, and tool-parser selection (see docs/COMPATIBILITY_MATRIX.md)
./build/tripi-cli -m /path/to/model.gguf --chat --template jinja --tool-parser auto \
  --min-p 0.05 --presence-penalty 0.2 --frequency-penalty 0.1 --logit-bias 128:1.5 \
  --logprobs 5 --json-schema '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}' \
  -p "Return JSON status." -n 64

# 19. Offline HF SafeTensors conversion/quantization, frozen-backbone LoRA training & MKKV capture
./build/tripi-quantize inspect /path/to/hf-model-dir --json
./build/tripi-quantize convert /path/to/hf-model-dir -o /path/to/model-q8_0.gguf --type q8_0
./build/tripi-lora-train --help
./build/tripi-capture-mkkv --help
```

---

## 4. Packing Weights & NPU Bundles

### NVMe Streaming Expert Pack (`.tstream`)
Repack routed MoE experts into 4 KiB (or 2 MiB) aligned contiguous extents with CRC32C checksums using `<256 MiB` RAM:

```bash
./build/tripi-pack-stream /path/to/model.gguf -o /path/to/model_4k.tstream --align 4096
./build/tripi-cli -m /path/to/model.gguf --stream --tstream /path/to/model_4k.tstream \
  --cache-gib 16 --io-backend 0 --prefetch-mode 4 -n 128
```

### Zhouyi V3 NPU Weight Packs & `.tnpu` Bundles
Pack GGUF or SafeTensors weights for MoE, Dense, Gemma 4, FLUNG, or Anima (`build/tripi-pack-npu`), and synthesize `TNPU0001` (MoE), `TNPU0002` (Dense/FLUNG), `TNPU0003` (Gemma 4 E2B), `TNPU0004` (Nemotron-3.5-Bolt-E4B), or `TNPU0005` (Anima-Gem-2.9B) replay bundles (`build/tripi-build-tnpu`):

> **About `tripi-build-tnpu` and `libaiputoolchain.so`:** `tripi-build-tnpu` generates Zhouyi V3 OpenCL C kernels, VLIW GEMM assembly, ELF32 relocations, and fused TCB chains in C, and calls `btaipucc` / `btaipuas` inside the vendor aarch64 `libaiputoolchain.so` (shipped in `cix-npu-onnxruntime` at `/usr/share/cix/lib/onnxruntime/` on the CIX vendor Debian/Ubuntu image; `libAIPUOGB.so.1` is **not** required on aarch64; override directory via `ZHOUYI_TOOLCHAIN_DIR`). If you are on a mainline image without `cix-npu-onnxruntime`, you do **not** need `libaiputoolchain.so` for MoE (`TNPU0001`), Dense/FLUNG (`TNPU0002`), or Anima-Gem-2.9B (`TNPU0005`): download a matching weight-free `.tnpu.gz` from the GitHub release below. Gemma 4 E2B (`TNPU0003`) and Nemotron-3.5-Bolt-E4B (`TNPU0004`) embed their small 1D norm vectors inside the bundle, so build them locally with `libaiputoolchain.so` (or copy the generated bundle from a compatible CIX build environment); split Gemma 4 execution also requires `build/libtripi_cix.so`.

```bash
# 1. MoE q4m expert pack + TNPU0001 graph bundle (default --split-e is 128 for Qwen3.5/Qwen4/MiniCPM5;
#    for Qwen3-30B prebuilt assets use --split-e 64 or 80, or build locally for --split-e 128):
./build/tripi-pack-npu -m /path/to/model.gguf -o /path/to/model-npu --mode moe-q4m --split-e 128 --threads 8
./build/tripi-build-tnpu --mode moe --cache /path/to/model-npu

# 2. Dense-27B / SmolSwarm-9B (Qwen3.8-27B / SmolSwarm-9B dense-q4t, or Bonsai 2.5 / Loyal 6GB dense-tern) + TNPU0002 graph bundle:
#    SmolSwarm-9B (Q4_K_M, balanced 5632/4096/1536 split for single-stream + B=4 batched decode):
./build/tripi-pack-npu --mode dense-q4t -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  -o /path/to/smolswarm-9b/npu-q4t --ff-npu 5632 --attn-npu 4096 --wo-npu 1536
./build/tripi-build-tnpu --mode dense27b --cache /path/to/smolswarm-9b/npu-q4t --geoms 1,2,4,6,8,12,24,48,96
#    Qwen3.8-27B (Q4_K_M / Q4_K_S / etc.):
./build/tripi-pack-npu -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf -o /path/to/qwen38-npu \
  --mode dense-q4t --ff-npu 9984 --attn-npu 6144 --threads 8
./build/tripi-build-tnpu --mode dense27b --cache /path/to/qwen38-npu

#    Ternary-Bonsai-2.5-27B / Loyal 6GB (PQ2_0 / TQ1_0):
./build/tripi-pack-npu -m /path/to/loyal-6gb.gguf -o /path/to/loyal-npu \
  --mode dense-tern --ff-npu 8192 --attn-npu 8064 --wo-npu 2304 --threads 8
./build/tripi-build-tnpu --mode dense27b --cache /path/to/loyal-npu

# 3. Gemma 4 E2B (`TNPU0003`) or NVIDIA Nemotron-3.5-Bolt-E4B (`TNPU0004`) + split graph bundle:
#    (tripi-build-tnpu reads 1D norm/scale vectors directly from the source GGUF recorded in gemma4.json;
#     pass -m /path/to/gemma4.gguf if you moved the GGUF after packing)
./build/tripi-pack-npu -m /path/to/gemma-4-E2B-it-Q8_0.gguf -o /path/to/gemma4-npu --mode gemma4-q4t --gsq-clip
./build/tripi-build-tnpu --mode gemma4 --cache /path/to/gemma4-npu --split

# 4. Matilda Quokka 1 (40B), Nanbeige4.3-3B (22L x2 Loop), FLUNG-8B (TextDiT), and ZAYA1.5-8B:
./build/tripi-pack-npu -m /path/to/Matilda-Quokka-1-40B-Q4_K_M.gguf -o /path/to/quokka-npu \
  --mode dense-q4t --ff-npu 5376 --attn-npu 0 --wo-npu 0 --threads 8
./build/tripi-build-tnpu --mode dense27b --cache /path/to/quokka-npu

./build/tripi-pack-npu -m /path/to/Nanbeige4.3-3B-Q4_K_M.gguf -o /path/to/nanbeige-npu \
  --mode dense-q4t --ff-npu 6144 --attn-npu 0 --wo-npu 0 --threads 8
./build/tripi-build-tnpu --mode dense27b --cache /path/to/nanbeige-npu

./build/tripi-pack-npu -m /path/to/FLUNG-8B-5.6G-Q5_K_M.gguf -o /path/to/flung-npu \
  --mode flung-q4t --ff-npu 1536 --attn-npu 1536 --wo-npu 0 --threads 8
./build/tripi-build-tnpu --mode dense27b --cache /path/to/flung-npu

./build/tripi-pack-npu -m /path/to/Zaya1.5-8B-Diffusion-Q4_K_M.gguf -o /path/to/zaya-npu \
  --mode moe-q4m --split-e 8 --threads 8
./build/tripi-build-tnpu --mode moe --cache /path/to/zaya-npu

# 5. Muse Glimmer 1.5 30B (TNPU0002) and Anima-Gem-2.9B (TNPU0005):
./build/tripi-pack-npu -m /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -o /path/to/muse-glimmer-npu \
  --mode dense-q4t --ff-npu 11264 --attn-npu 4096 --wo-npu 3328 --threads 8
./build/tripi-build-tnpu --mode dense27b --cache /path/to/muse-glimmer-npu

./build/tripi-pack-npu --mode anima-q4t --npu-ratio 0.15 \
  -m /path/to/anima-gem-2.9b/Anima-Gem-2.9B-v3.safetensors -o /path/to/anima-gem-2.9b/npu_q4t
./build/tripi-build-tnpu --mode anima --cache /path/to/anima-gem-2.9b/npu_q4t --geoms 48,144,288
```

**Quantization independence & NPU packing notes:**
- **MoE (`--mode moe-q4m` / `TNPU0001`):** `tripi-pack-npu --mode moe-q4m` dequantizes any supported GGUF quantization (`IQ2_XXS`, `IQ3_XXS`, `Q4_K_S`, `Q4_K_M`, `IQ4_NL`, etc.) into the NPU's `q4m` weight format. The `tripi_moe.tnpu` graph contains **zero model weights** and works with any GGUF quant as long as the model geometry (`nl`, `H`, `FF`, `NE`, `TOPK`) and `--split-e` match. Supported TNPU0001 architectures: `qwen3moe`, `qwen35moe`, `qwen4exp`, `minicpm5_moe`, `zaya` (LFM2, SmallThinker, and gpt-oss run CPU / NVMe streaming).
- **Dense & FLUNG (`--mode dense-q4t` / `--mode dense-tern` / `--mode flung-q4t` / `TNPU0002`):** Covers Qwen3.5/Qwen3.8 27B (`nl=64, H=5120, FF=17408`), LoopRes variants such as `sabicap/sabi-noema-1.5` (96 effective layers across the same 64 physical layer buffers with zero extra WBUF RAM), Muse Glimmer 1.5 30B, SmolSwarm-9B, Matilda Quokka 1, Nanbeige4.3-3B, and FLUNG-8B. Always keep the default `--tscale f16` (the Zhouyi V3 VLIW GEMM kernels require `f16` scale tables). The `tripi_dense27b.tnpu` graph contains **zero model weights** and depends only on the packing geometry (`fmt`, `ff_npu`, `attn_npu`, `wo_npu`, `down_hadamard`).
- **Gemma 4 E2B (`TNPU0003`) & Nemotron-3.5-Bolt-E4B (`TNPU0004`):** Works on any supported Gemma 4 E2B or Nemotron-3.5-Bolt-E4B GGUF (`Q8_0`, `Q4_K_M`, `Q4_K_S`, etc.). `tripi-build-tnpu --mode gemma4` reads the small 1D norm/scale vectors directly from the source GGUF (no `.npz` files required). Because `tripi_gemma4_split.tnpu` embeds those model norm vectors, build it against your local GGUF (or transfer it from a compatible CIX build host); split mode also requires `build/libtripi_cix.so`.
- **Anima-Gem-2.9B (`--mode anima-q4t` / `--mode anima-q8` / `TNPU0005`):** Weight-free prebuilt release bundles (`geoms=48,144,288`) accelerate the 40-layer Cosmos DiT cooperatively with `8x Cortex-A720` (`0` fallbacks, `-62%` peak RAM in `Q4_t`). Anima also runs out of the box on CPU without NPU packing.
- **MiniCPM5-15B-A2.5B runtime split cap:** MiniCPM5 packs `112` or `128` experts into its NPU cache (`--split-e 112` or `128`), while its folded `TOPK=16 -> 8` runtime defaults to an effective NPU offload cap of `64` experts unless explicitly overridden with `--split-e <N>` on `tripi-cli` / `tripi-server`.
- On MoE models, the NPU accelerates prefill only (M=1 decode runs on the 8x A720 cores directly from the GGUF, so larger quants read more bytes per token and leave less RAM headroom for pinned NPU weight buffers). For Qwen3.5-35B-A3B specifically, pure 8-core CPU slightly edges out NPU+CPU (`107.71 tok/s` pp512 CPU vs `107.17 tok/s` NPU+CPU); the largest NPU gains are on Gemma 4 E2B, Nemotron-3.5-Bolt-E4B, Dense-27B/30B (Qwen3.8-27B, Muse Glimmer 1.5, Bonsai 2.5, Loyal 6GB), SmolSwarm-9B, and MiniCPM5-15B-A2.5B.
- MoE, Dense, and Anima fall back to CPU with a clear `stderr` warning and hint if `--npu-cache` is missing its `.tnpu` bundle or fails validation. Gemma 4 E2B / Nemotron-3.5-Bolt-E4B require a compatible `TNPU0003`/`TNPU0004` bundle and fail to load without one.

#### Supported NPU Models, Recommended Pack Flags & Prebuilt Weight-Free `.tnpu` Assets
Prebuilt, weight-free `TNPU0001` (MoE), `TNPU0002` (Dense-27B / Muse Glimmer 1.5 / SmolSwarm-9B / EcoSlop-9B / Quokka / Nanbeige / FLUNG), and `TNPU0005` (Anima-Gem-2.9B) bundles are attached to the [`v1.9.0` GitHub release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) (verified against `SHA256SUMS_tnpu.txt`). Match the exact `--split-e` (for MoE), `--ff-npu / --attn-npu / --wo-npu` (for Dense/FLUNG), or `--npu-ratio` (for Anima) you passed to `tripi-pack-npu`, decompress into your NPU cache directory, and run:

```bash
# Example (MoE):
gunzip -c tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split128.tnpu.gz \
  > /path/to/model-npu/tripi_moe.tnpu

# Example (Dense-27B Qwen3.8-27B):
gunzip -c tripi_dense27b_q4t_ff9984_attn6144_wo0_hdmd0.tnpu.gz \
  > /path/to/qwen38-npu/tripi_dense27b.tnpu
```

| Model Family (supported GGUF quants) | Packer Mode & Flags | Geometry (`nl / H / FF / NE / TOPK`) | Prebuilt Weight-Free Release Asset |
| :--- | :--- | :--- | :--- |
| **Qwen3.5-35B-A3B, Qwen4-35B-A3B** (low-RAM / Q4_K_S / Q4_K_M) | `moe-q4m --split-e 112` | `40 / 2048 / 512 / 256 / 8` (ladder `80..240`) | `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split112.tnpu.gz` |
| **Qwen3.5-35B-A3B, Qwen4-35B-A3B** (**packer default**) | `moe-q4m --split-e 128` | `40 / 2048 / 512 / 256 / 8` (ladder `64..288`) | `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split128.tnpu.gz` |
| **Qwen3.5-35B-A3B, Qwen4-35B-A3B** | `moe-q4m --split-e 144` | `40 / 2048 / 512 / 256 / 8` (ladder `80..304`) | `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split144.tnpu.gz` |
| **Qwen4-35B-A3B (`IQ2_S`), Qwen3.5-35B-A3B** | `moe-q4m --split-e 160` | `40 / 2048 / 512 / 256 / 8` (ladder `64..320`) | `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split160.tnpu.gz` |
| **Qwen4-35B-A3B (`GSQ-RCO`)** | `moe-q4m --split-e 176` | `40 / 2048 / 512 / 256 / 8` (ladder `64..352`) | `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split176.tnpu.gz` |
| **MiniCPM5-15B-A2.5B** (`TOPK=16` folds 2x into `K=8`) | `moe-q4m --split-e 112` | `27 / 2048 / 512 / 160 / 8 (16)` (`1` leading dense; ladder `64..288`) | `tripi_moe_minicpm5-15b_nl27_H2048_FF512_NE160_K8_split112.tnpu.gz` |
| **MiniCPM5-15B-A2.5B** (**packer default**) | `moe-q4m --split-e 128` | `27 / 2048 / 512 / 160 / 8 (16)` (`1` leading dense; ladder `80..304`) | `tripi_moe_minicpm5-15b_nl27_H2048_FF512_NE160_K8_split128.tnpu.gz` |
| **Qwen3-30B-A3B** | `moe-q4m --split-e 64` | `48 / 2048 / 768 / 128 / 8` (ladder `64..224`) | `tripi_moe_qwen3-30b_nl48_H2048_FF768_NE128_K8_split64.tnpu.gz` |
| **Qwen3-30B-A3B** | `moe-q4m --split-e 80` | `48 / 2048 / 768 / 128 / 8` (ladder `80..240`) | `tripi_moe_qwen3-30b_nl48_H2048_FF768_NE128_K8_split80.tnpu.gz` |
| **Qwen3.8-27B, Sabi-Noema-1.5 LoopRes** (`Q4_K_M`, `Q4_K_S`, etc.) | `dense-q4t --ff-npu 9984 --attn-npu 6144` | `64 / 5120 / 17408` (`wo_npu=0, hdmd=0`) | `tripi_dense27b_q4t_ff9984_attn6144_wo0_hdmd0.tnpu.gz` |
| **Qwen3.8-27B** (extended attn+wo split) | `dense-q4t --ff-npu 9984 --attn-npu 8064 --wo-npu 2304` | `64 / 5120 / 17408` (`wo_k=6144, hdmd=0`) | `tripi_dense27b_q4t_ff9984_attn8064_wo2304_hdmd0.tnpu.gz` |
| **Ternary-Bonsai-2.5-27B, Loyal 6GB** (`PQ2_0` / `TQ1_0`) | `dense-tern --ff-npu 8192 --attn-npu 8064 --wo-npu 2304` | `64 / 5120 / 17408` (`wo_k=6144, hdmd=1024`) | `tripi_dense27b_tern_ff8192_attn8064_wo2304_hdmd1024.tnpu.gz` |
| **Gemma 4 E2B** (`Q8_0`, `Q4_K_M`, `Q4_K_S`) | `gemma4-q4t` / `gemma4-rco` / `gemma4-q8` (`--gsq-clip`) | `35 / 1536 / 6144-12288 / PLE=256 / V=262144` | Build locally via `tripi-build-tnpu --mode gemma4 --cache <dir> --split` (`TNPU0003`) |
| **NVIDIA Nemotron-3.5-Bolt-E4B-4GB** (`Q4_K_M`, etc.) | `gemma4-q4t` | `42 (own=24) / 2560 / 10240 / PLE=256 / V=262144` | Build locally via `tripi-build-tnpu --mode gemma4 --cache <dir> --split` (`TNPU0004`) |
| **Matilda Quokka 1** (`40B`, `Q4_K_M`) | `dense-q4t --ff-npu 5376 --attn-npu 0 --wo-npu 0` | `96 / 5120 / 17408` (`4.03 GiB` WBUF) | `tripi_dense27b_quokka-40b_q4t_ff5376_attn0_wo0_hdmd0.tnpu.gz` |
| **Nanbeige4.3-3B** (`22L` x2 Loop, `Q4_K_M`) | `dense-q4t --ff-npu 6144 --attn-npu 0 --wo-npu 0` | `22 / 3072 / 10752` (`660 MiB` WBUF) | `tripi_dense27b_nanbeige43-3b_q4t_ff6144_attn0_wo0_hdmd0.tnpu.gz` |
| **FLUNG-8B** (`34L` TextDiT, `Q5_K_M` / `IQ4_XS`) | `flung-q4t --ff-npu 1536 --attn-npu 1536 --wo-npu 0` | `34 / 3584 / 9600` (`geoms=12,24,48,144`) | `tripi_dense27b_flung-8b_q4t_ff1536_attn1536_wo0_hdmd0.tnpu.gz` |
| **ZAYA1.5-8B-Diffusion** (`40L` MoE, `Q4_K_M`) | `moe-q4m --split-e 8` | `40 / 2048 / 2048 / 16 / 1` (`2.64 GiB` WBUF) | `tripi_moe_zaya15-8b_nl40_H2048_FF2048_NE16_K1_split8.tnpu.gz` |
| **SmolSwarm-9B / EcoSlop-9B** (`32L` GDN 3:1, `Q4_K_M`) | `dense-q4t --ff-npu 5632 --attn-npu 4096 --wo-npu 1536` | `32 / 4096 / 12288` (`1.60 GiB` WBUF) | `tripi_dense27b_smolswarm-9b_q4t_ff5632_attn4096_wo1536_hdmd0.tnpu.gz` |
| **Muse Glimmer 1.5 30B / SuperMuse Glimmer 1.5** (`52L` hybrid 3:1 SWA/NoPE, `INT4-Q4_K` / `Q4_K_M`) | `dense-q4t --ff-npu 11264 --attn-npu 4096 --wo-npu 3328` | `52 / 6656 / 19968` (`6.80 GiB` WBUF) | `tripi_dense27b_muse-glimmer-1.5_q4t_ff11264_attn4096_wo3328_hdmd0.tnpu.gz` |
| **Anima-Gem-2.9B** (`40L` Cosmos DiT, `Q4_t` NPU+CPU) | `anima-q4t --npu-ratio 0.15` | `40 / 2048 / 8192` (`geoms=48,144,288`, `166.9 MiB` WBUF) | `tripi_anima_q4t_nl40_H2048_FF8192_r15_g48_144_288.tnpu.gz` |
| **Anima-Gem-2.9B** (`40L` Cosmos DiT, `Q8_0` NPU+CPU) | `anima-q8 --npu-ratio 0.15` | `40 / 2048 / 8192` (`geoms=48,144,288`, `342.8 MiB` WBUF) | `tripi_anima_q8_nl40_H2048_FF8192_r15_g48_144_288.tnpu.gz` |

### Offline Cortex-A520 Repository Indexing (`build/tripi-index`)
Pre-index a code repository or document tree into a `MongrelDB v0.72.2` (`v0.71.0+` C ABI) store (with `TRM1` v2 metadata/DF/manifest/tombstone sidecar, optional HNSW embeddings, and Repo-PLD tokenization), and incrementally refresh only modified or deleted files with `--update`:

```bash
# Initial index build (deferred bulk flush: ~6.6 s for 172 C files / 7,720 chunks with edim=128)
./build/tripi-index --out ~/.cache/tripi/recall_db --overwrite --embed-dim 128 \
  --model /path/to/model.gguf /path/to/repo

# Fast incremental update (skips unchanged files via mtime+size/SHA-256, tombstones edited/deleted files)
./build/tripi-index --out ~/.cache/tripi/recall_db --update /path/to/repo
```

---

## 5. Serving Over HTTP/1.1 + SSE with `build/tripi-server`

Start the standalone multi-protocol HTTP/1.1 + SSE/NDJSON server serving OpenAI (`/v1/*`, `/v1/responses`), Anthropic (`/v1/messages`), Gemini (`/v1beta/models/*`), llama-server conveniences (`/props`, `/slots`, `/tokenize`, `/detokenize`, `/infill`), and Ollama (`/api/*`, see [Ollama API](OLLAMA_API.md)) concurrently on one port. Supports scoped authentication & shared tenant quotas (`--auth-config`, [Auth & Security](AUTH_AND_SECURITY.md)), multi-model catalog leases (`--models <catalog.json>`), lifecycle readiness & draining (`/ready`, `--shutdown-grace-ms`, `--enable-admin`), centralized queue fairness (`--max-queued`, `--max-queued-per-tenant`, `--queue-timeout-ms`), opt-in persistent HTTP keep-alive (`--http-keep-alive-ms`), runtime-loaded native TLS (`--tls-cert`/`--tls-key`), Prometheus `/metrics/prometheus` + opt-in OTLP tracing (`--otel-endpoint`), cross-process prefix checkpoints (`--prefix-index-dir`), request-selected LoRA (`--lora-registry`), `MongrelKV v1.3.0` (`MKKV` / `MHSP v3` multimodal hybrid-state persistence), and Cortex-A520 `MongrelDB v0.72.2` (`v0.71.0+` C ABI) auto-recall (`--index-dir <repo> --recall-auto`, opt-in `--recall-bm25` / `TRIPI_RECALL_BM25=1` [default OFF], opt-in `--recall-arbiter balanced|strict`, opt-in `--episodic-archive`, opt-in `--mongrelkv-auto-route` [legacy alias `--mkkv-auto-route`], canonical `POST /v1/mongrelkv/pages` [legacy `/v1/mkkv/pages` returns `404`]; pass `--max-body-mb 128` (`>= 64`) when serving `4,120`-token `int8` pages at `35.9 MB`, as the `32 MiB` default returns HTTP `413`):

```bash
./build/tripi-server \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-gsq-rco-npu \
  --kv-type q8_0 --mtp --pld --tmax 8192 \
  --index-dir /path/to/repo --recall-auto \
  --host 127.0.0.1 --port 8000
```

Smoke-test the running server:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/metrics/prometheus | head -n 20

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
    "max_tokens": 64,
    "temperature": 0.0,
    "stream": false
  }'

# OpenAI Responses API (/v1/responses) and Anthropic Messages (/v1/messages):
curl -s http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model":"default","input":"What is 2 + 2?","max_output_tokens":32,"temperature":0}'

curl -s http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"default","max_tokens":32,"messages":[{"role":"user","content":"Hello!"}]}'

# Ingest and query local Cortex-A520 MongrelDB recall:
curl -s http://127.0.0.1:8000/v1/recall/ingest \
  -H "Content-Type: application/json" \
  -d '{"doc_id":"notes.md","text":"Zhouyi V3 uses SMMU ping-pong slots for zero-copy MoE prefill."}'

curl -s http://127.0.0.1:8000/v1/recall/query \
  -H "Content-Type: application/json" \
  -d '{"query":"How does Zhouyi V3 handle MoE prefill?","top_k":4}'

# Incrementally re-index --index-dir after editing files (~4.5 ms when unchanged):
curl -s http://127.0.0.1:8000/v1/recall/reindex \
  -H "Content-Type: application/json" -d '{}'
```

Connect external coding agents (Claude Code, Cline, Codex, OpenCode, Mindfall) to the running server's recall endpoints via the zero-dependency stdio MCP server ([`scripts/tripi_recall_mcp.py`](../scripts/tripi_recall_mcp.py)):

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

Stop any running server gracefully with **`Ctrl+C`** (`SIGINT`) or `kill -TERM <pid>`, and **never `kill -9`**.

### Using TriPi with pi-swarm

`build/tripi-server` is a drop-in OpenAI-compatible backend for [Pi](https://github.com/earendil-works/pi) and [pi-swarm](https://github.com/huggingface/pi-swarm) running 4-agent SmolSwarm-9B teams with continuous batching, Zhouyi V3 NPU offload, Mali-G720 GPU LM head, Q8_0 KV cache, and multi-turn GDN+KV prefix checkpoints.

1. Start `tripi-server` on the board (with peak clocks enabled via `./scripts/perf_mode.sh on`):

```bash
./build/tripi-server \
  -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  --alias qwen3.5-9b --jinja --kv-type q8_0 --tmax 32768 \
  --gpu-head-frac 0.25 --max-batch 4 --ctx-checkpoints 8 --pld --force-batch \
  --host 127.0.0.1 --port 8080
```

2. Verify `/v1/models` and OpenAI tool calling:

```bash
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b",
    "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
    "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

3. Configure Pi (`~/.pi/agent/models.json`) and allow 4 active swarm turns (`~/.pi/agent/swarm.json`: `{"maxActiveTurns": 4}`):

```json
{
  "providers": {
    "llamacpp": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens",
        "thinkingFormat": "qwen-chat-template"
      },
      "models": [
        { "id": "qwen3.5-9b", "reasoning": true, "contextWindow": 32768, "maxTokens": 4096 }
      ]
    }
  }
}
```

4. Launch Pi (forward port `8080` via SSH if running Pi on a separate workstation) with thinking disabled for SmolSwarm-9B:

```bash
pi --provider llamacpp --model qwen3.5-9b --thinking off
```

Measured on 32 GB CIX P1 (`SmolSwarm-9B-Q4_K_M`, Zhouyi V3 NPU + Mali-G720 GPU head + Q8_0 KV, `perf_mode on`):
- Continuous batching aggregate decode: `8.68 tok/s` (`B=1`), `13.22 tok/s` (`B=2`), `22.16 tok/s` (`B=4`, `2.55x` scaling).
- 4-agent x 3-turn tool-calling session (`12/12` tool-call turns): Turn 2/3 mean TTFT drops from `30.3 s / 26.7 s` (`--ctx-checkpoints 0`) to `3.58 s / 3.47 s` (`--ctx-checkpoints 8`, `7.7x-8.5x` faster TTFT), cutting end-to-end 4-agent wall time from `209.9 s` to `91.4 s` (`2.30x` faster).

---

## 6. Environment Variables & Precedence

Configuration follows one authoritative precedence order: **explicit CLI/API argument > configuration file > `TRIPI_<AREA>_<NAME>` environment variable > architecture/library default** ([CI & Testing](CI_AND_TESTING.md#6-authoritative-configuration--feature-gating-policy)). New features that alter outputs, memory/accelerator usage, or network/storage exposure default **OFF** and can be rolled back immediately by omitting or unsetting their opt-in control.

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `TRIPI_MODELS_DIR` | `~/ai_models` | Root directory for GGUFs and NPU caches (used by `tripi-test` and `tripi-bench`) |
| `TRIPI_MONGRELDB_LIB` | `vendor/mongreldb/libmongreldb.so` | Path to `libmongreldb.so` (`MongrelDB v0.72.2`, `v0.71.0+` C ABI) for Cortex-A520 recall |
| `ZHOUYI_TOOLCHAIN_DIR` | `/usr/share/cix/lib/onnxruntime` | Directory containing `libaiputoolchain.so` (and sibling `libaipu_buildingtool.so`, `libaiputoolchain_core.so`) for offline `tripi-build-tnpu` synthesis only |
| `TRIPI_ANIMA_GPU_ATTN` | `0` | Set to `1` to enable opt-in Mali-G720 FP16 Flash-Attention for Anima-Gem-2.9B (defaults off; `8x A720` NEON Flash-Attention is faster at `512x512`) |
| `TRIPI_LORA_F32` | unset | Set to `1` to keep runtime LoRA matrices in `FP32` instead of the default ARMv9.2 `BF16` `BFMMLA` fast path |
| `TRIPI_SPEC_GATE` / `TRIPI_SPEC_ADAPTIVE_K` | `1` / `0` | Measured speculation auto-gate (default ON) and opt-in multi-width adaptive draft (`k=0..4`) with engine-local `TriPiSpecEconPrior` |
| `TRIPI_SPEC_VERIFY_EX` | `0` | Opt-in tentative-snapshot speculative verify with per-position grammar/penalty rollback (X2) |
| `TRIPI_SPEC_MOE_MASK` / `TRIPI_MOE_PRUNE` | `0` / `0` | Opt-in lossless tail-skipping MoE mask (`1`/`force`) and opt-in lossy streaming MoE verify pruning (`singleton`/`safehighk`, mutually exclusive) |
| `TRIPI_PLE_PREWARM_MODE` | `1` | Chunked `MADV_POPULATE_READ` PLE prewarm mode (`0` off, `1` chunked default, `2` direct `madvise`) |
| `TRIPI_NH_QUANT_ACT` | `1` (ARMv9.2) / `0` | Cascade-3 SDOT quantized-activation matvecs (`0` restores strict FP32 activation reference) |
| `TRIPI_PLACEMENT_AUTOTUNE` | `0` | Enable W2 real runtime phase placement probing and v2 cache persistence (`1` / `--placement-autotune`) |
| `TRIPI_RECALL_ARBITER` | `off` | Opt-in R1 cost-aware recall arbiter (`off \| balanced \| strict`; default `off`) |
| `TRIPI_MONGRELKV_AUTO_ROUTE` | `off` | Opt-in R6 proven-page MongrelKV auto-routing (`off \| shadow \| on`; legacy alias `TRIPI_MKKV_AUTO_ROUTE`; conflicting values fail closed) |
| `TRIPI_KV_PAGE_MODE` | `off` | Opt-in Wave 7B `M=1` CPU paged KV-selection experiment (`off \| shadow \| sparse`; default `off`). Closed / do not pursue: `12K–16K` `budget=0.20` lost byte-exact parity (`docs/KV_PAGE_SCORING.md` §9) |
| `TRIPI_RESPONSES_STORE_DIR` | unset (OFF) | Opt-in P6 durable tenant-owned `/v1/responses` continuation store directory |
| `TRIPI_PDF_ENABLED` / `TRIPI_MEDIA_FETCH_ENABLED` | `0` / `0` | Opt-in bounded PDF ingestion (D7) and guarded SSRF/pixel-bomb remote media fetch (D6); both strictly OFF by default |
