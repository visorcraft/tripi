# PrismML Ternary Bonsai 2 (2B / 4B / 9B) Vision

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Variant | HuggingFace Repo | LLM Architecture (`qwen35`) | Hadamard `block_size` | Vision Encoder (`mmproj`) |
| :--- | :--- | :--- | ---: | :--- |
| **Bonsai 2 2B** | `prism-ml/Ternary-Bonsai-2-2B-gguf` | `24` layers (`18` GDN + `6` Full-Attn), `H=2048`, `FF=6144` | `512` (v2, explicit signs) | `24L` ViT (`H=1024`, `FF=4096`, `16` heads, `pdim=2048`, `331M`) |
| **Bonsai 2 4B** | `prism-ml/Ternary-Bonsai-2-4B-gguf` | `32` layers (`24` GDN + `8` Full-Attn), `H=2560`, `FF=9216` | `512` (v2, explicit signs, `gdn_v_grouped`) | `24L` ViT (`H=1024`, `FF=4096`, `16` heads, `pdim=2560`, `334M`) |
| **Bonsai 2 9B** | `prism-ml/Ternary-Bonsai-2-9B-gguf` | `32` layers (`24` GDN + `8` Full-Attn), `H=4096`, `FF=12288` | `4096` (v1, explicit signs, `gdn_v_grouped`) | `27L` ViT (`H=1152`, `FF=4304`, `16` heads, `pdim=4096`, `456M`) |

All three variants ship under **Apache 2.0** (Qwen3.5 base) with dedicated vision projectors in both **`Q8_0`** (recommended for CIX P1 RAM & bandwidth) and **`BF16`**. Best verified CIX P1 results (`384x384`, `576` vis tokens, Mali ViT `0.24` + built-in MTP): **2B** `8.50 s` ViT / **`326.32 pp`** / **`62.54 tg128`**, **4B** `8.52 s` ViT / **`124.34 pp`** / **`36.40* tg128`**, **9B** `10.31 s` ViT / **`64.91 pp`** / **`25.87* tg128`**.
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
- **Built-in MTP on 4B & 9B:** Use `Ternary-Bonsai-2-{4B,9B}-PQ2_0-MTP-Q8_0.gguf` for zero-extra-RAM greedy speculative decoding alongside vision prefill.
- **Verified CIX P1 Board Measurements (`32 GB CIX P1`, `8x Cortex-A720`, `./scripts/perf_mode.sh on`, `384x384` geometric-shapes image -> `576` visual tokens / `621–622` total prompt tokens, `mmproj-Q8_0`):**
  - **`tripi-bench --runs 3 --filter bonsai-2-` ([`bench/scoreboard.json`](../../bench/scoreboard.json), `LTO=1`, `gen=128`):**

    | Target | Mode | ViT Encode | Prefill (`pp`) | Decode (`tg128`) | End-to-End | RSS (MiB) |
    | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
    | `bonsai-2-2b-vision-cpu` | 2B `PQ2_0` + CPU ViT | `9.40 s` | **`326.32 tok/s`** | **`62.54 tok/s`** | `13.36 s` | `1,202` |
    | `bonsai-2-2b-vision-accel` | 2B `PQ2_0` + Mali ViT (`0.24`) | **`8.50 s` (`-9.6%`)** | `324.41 tok/s` | `62.35 tok/s` | **`12.45 s`** | `1,255` |
    | `bonsai-2-4b-vision-cpu` | 4B `PQ2_0` + CPU ViT | `9.51 s` | **`124.34 tok/s`** | `27.49 tok/s` | `19.06 s` | `1,970` |
    | `bonsai-2-4b-vision-accel-spec` | 4B `PQ2_0` + Mali ViT (`0.24`) + MTP | **`8.52 s` (`-10.4%`)** | `124.03 tok/s` | **`36.40* tok/s`** (`+32.4%`, `tau=2.35`) | **`16.99 s` (`-10.9%`)** | `2,257` |
    | `bonsai-2-9b-vision-cpu` | 9B `PQ2_0` + CPU ViT | `11.27 s` | **`64.91 tok/s`** | `15.85 tok/s` | `28.86 s` | `3,246` |
    | `bonsai-2-9b-vision-accel-spec` | 9B `PQ2_0` + Mali ViT (`0.24`) + MTP | **`10.31 s` (`-8.6%`)** | `64.08 tok/s` | **`25.87* tok/s`** (`+63.2%`, `tau=2.82`) | **`24.95 s` (`-13.5%`)** | `3,656` |

  - **Interactive `tripi-cli` & `tripi-server` VQA verification:** 2B (`1,204.7 MiB` RSS) and 4B (`1,921.7 MiB` RSS, `tripi-server /v1/chat/completions` `multimodal_ready=true, has_mtp=true`) accurately identify all 3 shapes (red circle, blue square, green rectangle on white background).
