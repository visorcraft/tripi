# PrismML Ternary Bonsai 2 (2B / 4B / 9B) Vision

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Variant | HuggingFace Repo | LLM Architecture (`qwen35`) | Hadamard `block_size` | Vision Encoder (`mmproj`) |
| :--- | :--- | :--- | ---: | :--- |
| **Bonsai 2 2B** | `prism-ml/Ternary-Bonsai-2-2B-gguf` | `24` layers (`18` GDN + `6` Full-Attn), `H=2048`, `FF=6144` | `512` (v2, explicit signs) | `24L` ViT (`H=1024`, `FF=4096`, `16` heads, `pdim=2048`, `331M`) |
| **Bonsai 2 4B** | `prism-ml/Ternary-Bonsai-2-4B-gguf` | `32` layers (`24` GDN + `8` Full-Attn), `H=2560`, `FF=9216` | `512` (v2, explicit signs, `gdn_v_grouped`) | `24L` ViT (`H=1024`, `FF=4096`, `16` heads, `pdim=2560`, `334M`) |
| **Bonsai 2 9B** | `prism-ml/Ternary-Bonsai-2-9B-gguf` | `32` layers (`24` GDN + `8` Full-Attn), `H=4096`, `FF=12288` | `4096` (v1, explicit signs, `gdn_v_grouped`) | `27L` ViT (`H=1152`, `FF=4304`, `16` heads, `pdim=4096`, `456M`) |

All three variants ship under **Apache 2.0** (Qwen3.5 base) with dedicated vision projectors in both **`Q8_0`** (recommended for CIX P1 RAM & bandwidth) and **`BF16`**:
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
- **Verified CIX P1 Board Measurements (`agent-orange`, `8x Cortex-A720`, `384x384` geometric-shapes PNG, `mmproj-Q8_0`):**
  - **Bonsai 2 2B (`Ternary-Bonsai-2-2B-PQ2_0.gguf` + `mmproj-Q8_0`, `0.88 GB`):** `tripi-cli` `load=88.1 ms`, ViT encode `11.22 s` (`606` tokens), **`pp=237.02 tok/s`**, **`dec=52.81 tok/s`**, `rss=1204.7 MiB` (accurately identified red circle, blue square, green rectangle on white background).
  - **Bonsai 2 4B (`Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf` + `mmproj-Q8_0`, `1.64 GB`):** `tripi-cli` `load=110.0 ms`, ViT encode `11.07 s` (`606` tokens), **`pp=89.02 tok/s`**, **`dec=25.17 tok/s`**, `rss=1921.7 MiB`; `tripi-server` (`/v1/chat/completions`, `multimodal_ready=true, has_mtp=true`) `wall=18.42 s` (`601` prompt / `40` completion tokens, exact 3-shape identification).
