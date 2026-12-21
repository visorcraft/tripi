# Anima-Gem-2.9B (Text-to-Image)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | SafeTensors (`Anima-Gem-2.9B-v3.safetensors` `5.84 GB`, drop-in upgrade over `v2`; `Qwen3-0.6B` `1.19 GB`, Wan 2.1 16-ch VAE `254 MB`, HF `tokenizer.json`), runtime `Q8_0` (`--anima-quant q8`), `Q4_t` (`--anima-quant q4`, recommended with NPU), or `BF16` (`--anima-quant bf16`) |
| **Architecture / Params** | `anima-cosmos-2.9b` (40-layer `CosmosTransformer3DModel` DiT, `H=2048`, `FF=8192`, `NH=16`, `HD=128`, 3D spatial-temporal RoPE `rope_scale=[1,4,4]`, AdaLN-LoRA; `Qwen3-0.6B` + 6-layer `AnimaLLMAdapter` text encoder; Wan 2.1 `AutoencoderKLWan` `T=1` 2D-collapsed `BFMMLA` VAE decoder) |
| **RAM + NPU WBUF Footprint** | NPU+CPU `Q4_t` (recommended): `1,158.7 MiB` CPU weights + `166.9 MiB` WBUF (`3,543.9 MiB` peak HWM, `-62%` vs CPU `Q8_0`); NPU+CPU `Q8_0`: `2,207.3 + 342.8 MiB` (`4,565.1 MiB` HWM); CPU `Q8_0`: `2,550.0 + 0 MiB` (`9,370.4 MiB` HWM) |
| **NPU / Stream Prep** | Optional Zhouyi V3 `TNPU0005` (`tripi-pack-npu --mode anima-q4t` or `anima-q8` + prebuilt weight-free `tripi_anima_q4t_nl40_H2048_FF8192_r15_g48_144_288.tnpu.gz` / `tripi_anima_q8_nl40_H2048_FF8192_r15_g48_144_288.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0), or build locally with `tripi-build-tnpu --mode anima --geoms 48,144,288`); runs out of the box on `8x Cortex-A720` CPU without packing |
| **Samplers / API / Features** | `FlowMatchEulerDiscreteScheduler` (`--sampler euler`, `shift=3.0`, 28 steps default), 2nd-order `--sampler dpmpp2m` (16-step fast mode), opt-in `--teacache <thresh>`, optional `--vae-tiling`, OpenAI `POST /v1/images/generations` (`b64_json` PNG), zero-dep C11 PNG encoder |
| **Best Verified Latency** | `512x512`: **`19.96 s/step`** (`580.5 s` 28-step, `~340 s` 16-step `dpmpp2m`), **`7.51 s`** untiled `BFMMLA` VAE (`20.13 s` tiled), `1.39 s` text encode; `896x1152`: **`144.11 s/step`**, `79.26 s` tiled VAE; `53,760` NPU jobs / `0` fallbacks |

## Optimal Setup & Commands

### Preparation (Download + Optional `TNPU0005` Pack & Build)

Download `zamay/Anima-Gem-2.9B` assets (`Anima-Gem-2.9B-v3.safetensors`, `diffusers_merged/text_encoder/`, `diffusers_merged/tokenizer/`, `diffusers_merged/t5_tokenizer/`, `diffusers_merged/vae/`, and configs) into `/path/to/anima-gem-2.9b/`. TriPi automatically selects `Anima-Gem-2.9B-v3.safetensors` first (falling back to `v2`, `v1.1`, `v1`, or `--dit <file>` override). For Zhouyi V3 NPU + `8x Cortex-A720` acceleration (`0` fallbacks, `-62%` peak RAM), pack the DiT weights and either decompress the prebuilt weight-free `TNPU0005` bundle from the [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) or build it locally:

```bash
# Recommended Q4_t NPU+CPU pack (1,158.7 MiB CPU + 166.9 MiB WBUF, 19.96 s/step at 512x512)
./build/tripi-pack-npu --mode anima-q4t --npu-ratio 0.15 \
  -m /path/to/anima-gem-2.9b/Anima-Gem-2.9B-v3.safetensors \
  -o /path/to/anima-gem-2.9b/npu_q4t
# Option A (no vendor NPU compiler needed): decompress prebuilt release bundle
gunzip -c tripi_anima_q4t_nl40_H2048_FF8192_r15_g48_144_288.tnpu.gz \
  > /path/to/anima-gem-2.9b/npu_q4t/tripi_anima.tnpu
# Option B: compile locally with libaiputoolchain.so
# ./build/tripi-build-tnpu --mode anima --cache /path/to/anima-gem-2.9b/npu_q4t --geoms 48,144,288

# High-precision Q8_0 NPU+CPU pack (2,207.3 MiB CPU + 342.8 MiB WBUF, 22.41 s/step at 512x512)
./build/tripi-pack-npu --mode anima-q8 --npu-ratio 0.15 \
  -m /path/to/anima-gem-2.9b/Anima-Gem-2.9B-v3.safetensors \
  -o /path/to/anima-gem-2.9b/npu_q8
gunzip -c tripi_anima_q8_nl40_H2048_FF8192_r15_g48_144_288.tnpu.gz \
  > /path/to/anima-gem-2.9b/npu_q8/tripi_anima.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: NPU+CPU Q4_t with 16-step DPM++ 2M (~5.7 min total at 512x512)
./build/tripi-cli -m /path/to/anima-gem-2.9b \
  --npu-cache /path/to/anima-gem-2.9b/npu_q4t --anima-quant q4 \
  --sampler dpmpp2m --steps 16 --cfg 4.5 --width 512 --height 512 --seed 42 \
  -p "masterpiece, best quality, anime girl standing under cherry blossom trees at sunset" \
  --negative "blurry, lowres, bad anatomy" \
  --image-out output.png

# High-precision Q8_0 (28-step Euler default, near-lossless vs BF16: cos=0.999744)
./build/tripi-cli -m /path/to/anima-gem-2.9b \
  --npu-cache /path/to/anima-gem-2.9b/npu_q8 --anima-quant q8 \
  --sampler euler --steps 28 --cfg 4.5 --width 512 --height 512 --seed 42 \
  -p "a serene mountain lake at golden hour, cinematic lighting" \
  --image-out output_q8.png

# CPU-only Q8_0 without NPU packing (8x Cortex-A720)
./build/tripi-cli -m /path/to/anima-gem-2.9b --cpu-only --anima-quant q8 \
  --sampler dpmpp2m --steps 16 --width 512 --height 512 --seed 42 \
  -p "a serene mountain lake at golden hour" --image-out output_cpu.png
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/anima-gem-2.9b \
  --npu-cache /path/to/anima-gem-2.9b/npu_q4t --anima-quant q4 \
  --sampler dpmpp2m --steps 16 --cfg 4.5 \
  --host 127.0.0.1 --port 8000

# OpenAI-compatible image generation request (returns {"created":...,"data":[{"b64_json":"..."}]})
curl -s http://127.0.0.1:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a glowing lantern in a misty forest","size":"512x512","steps":16,"sampler":"dpmpp2m","seed":42}'
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `--runs 3`, `8x Cortex-A720` + A520 async NPU submitter + Zhouyi V3 `TNPU0005`, `shift=3.0`, `cfg=4.5`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | Load (ms) | Text (ms) | `512x512` Step | `512x512` 28-Step | `512x512` VAE (tiled) | `896x1152` Step | `896x1152` 28-Step | NPU Jobs / Fallbacks | Weights + WBUF (MiB) | Peak HWM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima-gem-2.9b-cpu-q8` | `8x A720` CPU `Q8_0` | `1,978.2` | `1,963.9` | `26.05 s` | `752.7 s` | `21.40 s` | `152.85 s` | `4,365.9 s` | `0 / 0` | `2,550.0 + 0` | `9,370.4` |
| `anima-gem-2.9b-accel-q8` | NPU+CPU `Q8_0` | `917.3` | `1,422.5` | `22.41 s` | `648.6 s` | `19.86 s` | `152.35 s` | `4,345.6 s` | `53,760 / 0` | `2,207.3 + 342.8` | `4,565.1` |
| `anima-gem-2.9b-accel-q4` | NPU+CPU `Q4_t` | **`468.9`** | **`1,386.7`** | **`19.96 s`** | **`580.5 s`** | **`20.13 s`** | **`144.11 s`** | **`4,115.8 s`** | **`53,760 / 0`** | **`1,158.7 + 166.9`** | **`3,543.9`** |

## Model-Specific Notes & Gotchas

- **Exact `T=1` Wan 2.1 `BFMMLA` VAE collapse:** For single-frame image decoding (`T=1`), `WanCausalConv3d` left-pads 2 zeros in time, so only the `k_t=2` slice multiplies the frame (`3x` fewer FLOPs, bit-exact `cos=0.999998` vs PyTorch 3D reference). Combined with ARMv9.2 `BFMMLA` (`vbfmmlaq_f32`), untiled `512x512` VAE decode runs in **`7.51 s`** (`20.13 s` tiled for lower peak RAM at `896x1152` / `1024x1024`).
- **Zhouyi V3 `TNPU0005` + `8x A720` cooperative N-split:** An A520 efficiency core submits async NPU ioctls (`geoms=48,144,288`, keeping `cs_bytes < 64 KiB` for exact `M>=512` parity: `NPU Q8 cos=0.999922`, `NPU Q4_t cos=0.985971` vs BF16) while all `8x A720` cores compute the complementary output channels with zero weight duplication and `0` fallbacks.
- **Mali-G720 GPU Flash-Attention & TeaCache (`v1.9.0`):** `8x Cortex-A720` head-major FP16-KV 4-query NEON Flash-Attention (`5.73 s/step` at `512x512`) remains the default at `512x512`. The W8 4-warp shared-KV `valhall_anima_attn.comp` shader (`TRIPI_ANIMA_GPU_ATTN=1`, `TRIPI_ANIMA_GPU_HEADS=4`, `cos=1.000000`) beat CPU on `256x256` 8-step `Q4` (`37.34 -> 36.59 s` total), and opt-in `TRIPI_ANIMA_TEACACHE=0.10` / `0.15` cuts DiT time by `-12.8%` / `-25.6%`.
- **Faster sampling with `dpmpp2m` & TeaCache:** `--sampler dpmpp2m --steps 16` cuts DiT wall time by `43%` vs 28-step Euler (`~320 s` vs `560 s` at `512x512`). Opt-in `--teacache <thresh>` (default `0.0` off) skips low-delta denoising steps (`0.05-0.08` recommended for fidelity; `0.15` achieves `2.0x` DiT speedup with stronger stylization).
- **Resolution & prompt parity:** `--width` and `--height` must be divisible by `16`. Both HuggingFace `tokenizer.json` loaders (Qwen3 byte-level BPE and T5 Unigram SentencePiece) achieve 100% exact token-ID parity, and blank/whitespace prompts produce exact zero embeddings matching upstream `pipeline.py`.
- **`Anima-Gem-2.9B-v3` default auto-detection (`v1.11.4`):** Checkpoint discovery prefers `Anima-Gem-2.9B-v3.safetensors` (falling back cleanly to `v2`/`v1.1`/`v1` or `--dit`), verified live on CIX P1 against a live `BF16` reference (`Q8 cos=0.999759`, `Q4_t cos=0.980994`, `512x512` `accel-q4` `19.93 s/step`, `0` fallbacks).
