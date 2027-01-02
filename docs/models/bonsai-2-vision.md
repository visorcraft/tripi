# PrismML Ternary Bonsai 2 (2B / 4B / 9B) Vision

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Variant | HuggingFace Repo | LLM Architecture (`qwen35`) | Hadamard `block_size` | Vision Encoder (`mmproj`) |
| :--- | :--- | :--- | ---: | :--- |
| **Bonsai 2 2B** | `prism-ml/Ternary-Bonsai-2-2B-gguf` | `24` layers (`18` GDN + `6` Full-Attn), `H=2048`, `FF=6144` | `512` (v2, explicit signs) | `24L` ViT (`H=1024`, `FF=4096`, `16` heads, `pdim=2048`, `331M`) |
| **Bonsai 2 4B** | `prism-ml/Ternary-Bonsai-2-4B-gguf` | `32` layers (`24` GDN + `8` Full-Attn), `H=2560`, `FF=9216` | `512` (v2, explicit signs, `gdn_v_grouped`) | `24L` ViT (`H=1024`, `FF=4096`, `16` heads, `pdim=2560`, `334M`) |
| **Bonsai 2 9B** | `prism-ml/Ternary-Bonsai-2-9B-gguf` | `32` layers (`24` GDN + `8` Full-Attn), `H=4096`, `FF=12288` | `4096` (v1, explicit signs, `gdn_v_grouped`) | `27L` ViT (`H=1152`, `FF=4304`, `16` heads, `pdim=4096`, `456M`) |

All three variants ship under **Apache 2.0** (Qwen3.5 base) with dedicated vision projectors in both **`Q8_0`** (recommended for CIX P1 RAM & bandwidth) and **`BF16`**. Best verified CIX P1 `runs=3` results (`384x384`, `144` vis tokens / `190` prompt tokens, Mali ViT `0.24` + built-in MTP): **2B** `1.36 s` ViT / **`299.31 pp`** / **`60.79 tg128`**, **4B** `1.40 s` ViT / **`116.18 pp`** / **`35.38* tg128`**, **9B** `1.61 s` ViT / **`57.88 pp`** / **`22.40* tg128`**.
- `Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf` / `Ternary-Bonsai-2-2B-mmproj-BF16.gguf`
- `Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf` / `Ternary-Bonsai-2-4B-mmproj-BF16.gguf`
- `Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf` / `Ternary-Bonsai-2-9B-mmproj-BF16.gguf`

## Architecture & Vision Pipeline Mapping

- **Projector Type:** `clip.projector_type = qwen3vl_merger` (`TRIPI_VIS_ARCH_QWEN3VL` in `csrc/tripi_vision.c` and `csrc/tripi_mm.c`).
- **Patch & Spatial Merge:** `patch_size = 16`, `spatial_merge_size = 2` (`step = 32 px`), temporal conv pair (`v.patch_embd.weight` + `v.patch_embd.weight.1`), `48x48` learned 2D position embeddings (`image_size = 768`, bilinearly resized for arbitrary aspect ratios), `clip.use_gelu = true`, `is_deepstack_layers = [false, ...]`.
- **Aspect-Ratio Smart Grid Sizing:** `tripi_mm_qwen3vl_grid_size()` preserves image aspect ratios aligned to `32 px` boundaries:
  - `detail="low"` -> `384 px` (`<= 144` vision tokens)
  - `detail="auto"` -> aspect-preserving up to `default_vision_size` (`768 px` -> `<= 576` vision tokens)
  - `detail="high"` -> `>= 768 px` (or configured `--vision-size`, up to `1024 px`)
- **PrismML Inverse Hadamard Splice:** `tripi_mm_apply_prism_inverse_hadamard()` applies normalized Sylvester Walsh-Hadamard (`block_size = 512` on 2B/4B, `4096` on 9B) followed by explicit `±1` sign multiplication to dequantized `token_embd.weight` text rows *before* splicing primal visual embeddings into `<|vision_start|><|image_pad|>...<|vision_end|>` slots.

## Optimal Setup & Commands (CIX P1)

### Recommended `tripi-cli` (Multimodal Image Input)

```bash
# Bonsai 2 4B PQ2_0 + Built-in MTP + Q8_0 Vision Projector
./build/tripi-cli \
  -m /path/to/Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf \
  --mmproj /path/to/Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf \
  --image /path/to/photo.png \
  --threads 8 --tmax 4096 --chat \
  -p "Describe this image in detail." -n 256

# Bonsai 2 9B PQ2_0 + Built-in MTP + Q8_0 Vision Projector + Mali-G720 ViT Offload
./build/tripi-cli \
  -m /path/to/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf \
  --mmproj /path/to/Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf \
  --vision-gpu-frac 0.24 \
  --image /path/to/chart.png \
  --threads 8 --tmax 4096 --chat \
  -p "Extract all values from this chart as JSON." -n 256
```

### Recommended `tripi-server` (OpenAI-Compatible Multimodal Endpoint)

```bash
./build/tripi-server \
  -m /path/to/Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf \
  --mmproj /path/to/Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf \
  --vision-gpu-frac 0.24 \
  --mtp --threads 8 --tmax 8192 \
  --host 127.0.0.1 --port 8000
```

## Model-Specific Notes & Gotchas

- **Prefer `mmproj-Q8_0.gguf` on CIX P1:** Cuts ViT memory footprint ~2x vs `BF16` (`~340 MiB` on 2B/4B, `~465 MiB` on 9B) and uses TriPi's native ARMv9.2 `Q8_0 x Q8_0` NEON kernels (`vis_linear`) with optional Mali-G720 GPU row-split offload (`--vision-gpu-frac 0.24`).
- **`BF16` mmproj defaults to CPU-only ViT:** With the default `--vision-gpu-frac auto`, `BF16` projectors on `BFMMLA` CPUs skip the Mali split because the `v3.2.1` CPU `BFMMLA` ViT is faster (`2,504.5` vs `2,724.6 ms` at `0.24` on CIX P1); pass `--vision-gpu-frac 0.24` to force the hybrid split.
- **Built-in MTP on 4B & 9B:** Use `Ternary-Bonsai-2-{4B,9B}-PQ2_0-MTP-Q8_0.gguf` for zero-extra-RAM greedy speculative decoding alongside vision prefill.
- **Verified CIX P1 Board Measurements (`32 GB CIX P1`, `8x Cortex-A720`, `./scripts/perf_mode.sh on`, `warmup_runs=1`, `runs=3`, `384x384` geometric-shapes image -> `144` visual tokens / `190` total prompt tokens, `mmproj-Q8_0`):**
  - **`tripi-bench --runs 3 --filter bonsai-2-` ([`bench/scoreboard.json`](../../bench/scoreboard.json), `LTO=1`, `gen=128`):**

    | Target | Mode | ViT Encode | Prefill (`pp`) | Decode (`tg128`) | End-to-End | RSS (MiB) |
    | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
    | `bonsai-2-2b-vision-cpu` | 2B `PQ2_0` + CPU ViT | `1.58 s` | **`299.31 tok/s`** | `60.23 tok/s` | `4.35 s` | `1,075.1` |
    | `bonsai-2-2b-vision-accel` | 2B `PQ2_0` + Mali ViT (`0.24`) | **`1.36 s` (`-13.8%`)** | `285.78 tok/s` | **`60.79 tok/s`** | **`4.14 s`** | `1,129.6` |
    | `bonsai-2-4b-vision-cpu` | 4B `PQ2_0` + CPU ViT | `1.62 s` | **`116.18 tok/s`** | `27.11 tok/s` | `7.90 s` | `1,805.2` |
    | `bonsai-2-4b-vision-accel-spec` | 4B `PQ2_0` + Mali ViT (`0.24`) + MTP | **`1.40 s` (`-13.7%`)** | `115.23 tok/s` | **`35.38* tok/s`** (`+30.5%`, `tau=2.40`) | **`6.64 s` (`-16.0%`)** | `2,084.8` |
    | `bonsai-2-9b-vision-cpu` | 9B `PQ2_0` + CPU ViT | `1.85 s` | **`57.88 tok/s`** | `15.31 tok/s` | `13.45 s` | `3,038.5` |
    | `bonsai-2-9b-vision-accel-spec` | 9B `PQ2_0` + Mali ViT (`0.24`) + MTP | **`1.61 s` (`-12.7%`)** | `57.29 tok/s` | **`22.40* tok/s`** (`+46.3%`, `tau=2.59`) | **`10.65 s` (`-20.8%`)** | `3,430.2` |

  - **Interactive `tripi-cli` & `tripi-server` VQA verification:** 2B (`1,204.7 MiB` RSS) and 4B (`1,921.7 MiB` RSS, `tripi-server /v1/chat/completions` `multimodal_ready=true, has_mtp=true`) accurately identify all 3 shapes (red circle, blue square, green rectangle on white background).
