# LFM3-VL-2B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `QAD-Q4_0` (`1.05 GB`) + `mmproj-LFM3-VL-2B-Q8_0.gguf` (`203 MB`) or `BF16` (`405 MB`) + `LFM3-VL-2B-DFlash2-Q4_K_M.gguf` (`206 MB`) |
| **Architecture / Params** | `lfm3` 24L text backbone (7-tap ShortConv + SWA/Full GQA + scalar `attn_gate`, `128K` vocab) + 14L hybrid vision encoder (`8×` gated 3×3 depthwise Conv2d + `6×` 2:1 GQA 2D RoPE Attention, `H=1024`, `16Q/8KV`, `patch=16`, `2×2` merge -> per-patch `LN(1e-6)` -> `GELU_ERF` MLP) |
| **RAM + NPU WBUF Footprint** | Plain: `1,402.1 MiB` (`1.37 GiB`) RSS; CPU+DFlash2: `2,348.5 MiB` (`2.29 GiB`) RSS; Mali GPU+DFlash2: `2,415.8 MiB` (`2.36 GiB`) RSS (`55.5 MiB` FP16 KV @ `tmax=4096`), `0 MiB` NPU WBUF |
| **Vision GPU Offload** | Native Mali-G720 Vulkan co-execution (`--vision-gpu 0.24`, `-19.3%` ViT encode latency: `760.7 -> 613.6 ms` @ `384×384`) |
| **Speculative Decoding** | Official `LFM3-VL-2B-DFlash2` (`B=16` block-diffusion drafter, optimal `k=3` -> `46.45* tok/s`, `+39.0%`, `tau=2.49`, 100% lossless verification) |
| **Serving APIs** | OpenAI `/v1/chat/completions` (`image_url` base64/data URI) and Ollama `/api/chat` (`images` base64), plus `tripi-cli --mmproj --image` |
| **Best Verified ViT / `pp` / `tg` (`runs=3`)** | **`613.6 ms`** Mali ViT (`144` vis tok @ `384px`) / **`219.68 tok/s`** `pp` / **`46.45* tok/s`** `tg128` (`+39.0%` vs `33.42` plain) |

## Optimal Setup & Commands

### Preparation

Download the target GGUF, vision projector (`mmproj`), and optional `B=16` DFlash2 drafter:
- `LFM3-VL-2B-QAD-Q4_0.gguf`
- `mmproj-LFM3-VL-2B-Q8_0.gguf` (compact, `203 MB`, supports Mali-G720 GPU co-execution) or `mmproj-LFM3-VL-2B-BF16.gguf` (`405 MB`, fastest CPU-only `BFMMLA` encode)
- `LFM3-VL-2B-DFlash2-Q4_K_M.gguf` (optional lossless speculative drafter, `+44%` decode throughput)

### Recommended `tripi-cli` (Multimodal + DFlash2)

```bash
./build/tripi-cli \
  -m /path/to/LFM3-VL-2B-QAD-Q4_0.gguf \
  --mmproj /path/to/mmproj-LFM3-VL-2B-Q8_0.gguf \
  --drafter /path/to/LFM3-VL-2B-DFlash2-Q4_K_M.gguf \
  --image /path/to/image.png \
  --threads 8 --tmax 4096 --chat \
  -p "Describe the geometric shapes and their colors in this image." -n 128
```

### Recommended `tripi-server` (OpenAI + Ollama Multimodal APIs)

```bash
./build/tripi-server \
  -m /path/to/LFM3-VL-2B-QAD-Q4_0.gguf \
  --mmproj /path/to/mmproj-LFM3-VL-2B-Q8_0.gguf \
  --drafter /path/to/LFM3-VL-2B-DFlash2-Q4_K_M.gguf \
  --threads 8 --tmax 4096 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `warmup_runs=1`, `runs=3`, `8x A720`, `384×384` image -> `144` vision tokens / `188–189` total prompt tokens, `tmax=4096`, `f16` KV `55.5 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | ViT Encode (`384px`) | `pp` (tok/s) | Warm TTFT | `tg128` (tok/s) | `tau` | E2E (ms) | RSS (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lfm3-vl-2b-vision-cpu` | `8x A720` CPU plain | `760.7 ms` | **`219.68`** | **`860.4 ms`** | `33.42` | `1.00` | `5,420.4` | `1,402.1` |
| `lfm3-vl-2b-vision-cpu-spec` | `8x A720` + DFlash2 (`k=3`) | `744.7 ms` | `210.58` | `897.5 ms` | `45.46*` (`+36.0%`) | `2.49` | `4,439.1` | `2,348.5` |
| `lfm3-vl-2b-vision-accel-spec` | `8x A720` + Mali GPU (`0.24`) + DFlash2 (`k=3`) | **`613.6 ms`** (`-19.3%`) | `218.15` | `866.4 ms` | **`46.45*`** (**`+39.0%`**) | **`2.49`** | **`4,217.8`** | `2,415.8` |

## Model-Specific Notes & Gotchas

- **Hybrid Conv2d + 2:1 GQA Vision Encoder:** LFM3-VL's 14-layer ViT alternates 8 gated 3×3 depthwise Conv2d blocks (`conv2d_in_proj` `[3H, H]` -> `first * third` -> zero-padded 3×3 depthwise spatial conv -> `* middle` -> `conv2d_out_proj`) with 6 2:1 GQA (`16` Q / `8` KV heads) 2D RoPE (`theta=1,000,000`) attention blocks and SwiGLU FFNs. TriPi implements all blocks natively in C11 NEON with L1-resident `[9, H]` transposed depthwise kernels and optional Mali-G720 GPU linear co-execution.
- **Dynamic Aspect-Ratio Grid Sizing:** `tripi_mm_lfm3vl_grid_size()` preserves image aspect ratios aligned to `32 px` (`patch=16 × merge=2`) with a `65,536`-pixel floor (`>= 64` visual tokens; `384×384` produces `144` visual tokens).
- **Pre-Merge LayerNorm Ordering:** The multimodal projector applies per-patch `LayerNorm(eps=1e-6)` *before* `2×2` raster-order spatial merging (`[n_out, 4*H]`), followed by `mm.0 -> GELU_ERF -> mm.2`.
- **Vision Token Delimiters:** Uses `<|vision_start|>` (`125009`), `<|image|>` (`125030`), and `<|vision_end|>` (`125010`), resolved automatically from the `lfm3` architecture profile and GGUF vocabulary.
