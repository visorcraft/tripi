# SuperMuse Glimmer 1.5

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | 2-shard GGUF `Q4_K_M` (`SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf` + `00002-of-00002.gguf`, `20.14 GB` total; `Q8_0` attn/embd/head, `Q4_K` FFN gate/up, 26L `Q6_K` + 26L `Q4_K` FFN down) + optional `mmproj-SuperMuse-Glimmer-1.5-BF16.gguf` (`3.85 GB`, 1.9B 50L ViT) + optional `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.88 GB`) |
| **Architecture / Params** | `muse-glimmer` (post-trained variant of `Muse-Glimmer-1.5-30B`; 52 layers, repeating 3:1 sliding-window `W=2048` RoPE `theta=500000` + full-attention NoPE, separate gated attention, sandwich post-norms `eps=1e-8`, `H=6656`, `FF=19968`, `NH=32`, `NKV=2`, `HD=128`, `V=202048` untied, `inkling2` BPE) |
| **RAM + NPU WBUF Footprint** | NPU+GPU+DFlash-2 (recommended): `17,693.8 MiB` (`17.28 GiB`) RSS + `6,968.0 MiB` (`6.80 GiB`) WBUF (`55.25 MiB` `Q8_0` KV @ `tmax=2048`, zero swap); CPU plain: `18,032.3 MiB` RSS; NPU+GPU plain: `12,141.0 + 6,968.0 MiB`; NPU+GPU + `mmproj` vision: `14,683.2 MiB` RSS |
| **NPU / Stream Prep** | Reuses prebuilt weight-free `tripi_dense27b_muse-glimmer-1.5_q4t_ff11264_attn4096_wo3328_hdmd0.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 11264 --attn-npu 4096 --wo-npu 3328` (auto-discovered as `supermuse-glimmer-1.5-npu-q4t` or `npu-q4t`) |
| **Drafter / Vision / Tools / Streaming** | Compatible with official `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (layers 0-43, embd, norms, head frozen; 100% lossless greedy verify), native `TRIPI_VIS_ARCH_MUSE_GLIMMER` 50L ViT + 3-layer `GELU_ERF` projector (`--mmproj mmproj-SuperMuse-Glimmer-1.5-BF16.gguf`, Mali-G720 GPU + 8x A720 `BFMMLA`), Mali-G720 `Q8` GPU Head (`--gpu-head-frac 0.25`), ATEM XML tool calling (`<atem:function_calls>`) + `reasoning_effort`, no NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | `8.27` CPU -> **`14.25 tok/s`** NPU+GPU (`+72.3%`, `13.97` spec) / **`35.92 s`** (`36.66 s` spec) / `2.24` plain, **`2.98* tok/s`** NPU+GPU+DF2 (`+46.8%` vs CPU plain, `tau=2.08`; `5.42*` historical chat GeoMean) |

## Optimal Setup & Commands

### Preparation (Pack + Reuse Prebuilt `TNPU0002`)

Download the 2-shard `SuperMuse-Glimmer-1.5-Q4_K_M` GGUF and optional `mmproj-SuperMuse-Glimmer-1.5-BF16.gguf` from `Jiunsong/SuperMuse-Glimmer-1.5-Uncensored-GGUF` (and optional `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from `meta-models/Muse-Glimmer-1.5-30B-GGUF`). Because the tensor geometry is identical to base [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md), you can decompress the same weight-free `TNPU0002` graph from the [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) with zero NPU compiler needed:

```bash
./build/tripi-pack-npu --mode dense-q4t \
  -m /path/to/supermuse-glimmer-1.5/SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf \
  -o /path/to/supermuse-glimmer-1.5-npu-q4t \
  --ff-npu 11264 --attn-npu 4096 --wo-npu 3328 --threads 8

# Option A (no vendor NPU compiler needed): decompress prebuilt release bundle
gunzip -c tripi_dense27b_muse-glimmer-1.5_q4t_ff11264_attn4096_wo3328_hdmd0.tnpu.gz \
  > /path/to/supermuse-glimmer-1.5-npu-q4t/tripi_dense27b.tnpu

# Option B: compile locally with libaiputoolchain.so
# ./build/tripi-build-tnpu --mode dense27b --cache /path/to/supermuse-glimmer-1.5-npu-q4t
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU + Mali-G720 Q8 GPU Head + DFlash-2 (pass shard 00001-of-00002)
./build/tripi-cli \
  -m /path/to/supermuse-glimmer-1.5/SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf \
  --npu-cache /path/to/supermuse-glimmer-1.5-npu-q4t \
  --drafter /path/to/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --kv-type q8_0 --gpu-head-frac 0.25 --threads 7 --tmax 4096 --chat \
  -p "Implement a C11 ring buffer with power-of-two capacity." -n 128

# Multimodal Vision (50L ViT + 3-layer GELU_ERF projector, aspect-preserving up to 896x896)
./build/tripi-cli \
  -m /path/to/supermuse-glimmer-1.5/SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf \
  --npu-cache /path/to/supermuse-glimmer-1.5-npu-q4t \
  --mmproj /path/to/supermuse-glimmer-1.5/mmproj-SuperMuse-Glimmer-1.5-BF16.gguf \
  --image /path/to/photo.jpg \
  --kv-type q8_0 --gpu-head-frac 0.25 --threads 7 --tmax 4096 --chat \
  -p "Describe this image in detail." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server \
  -m /path/to/supermuse-glimmer-1.5/SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf \
  --npu-cache /path/to/supermuse-glimmer-1.5-npu-q4t \
  --drafter /path/to/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj /path/to/supermuse-glimmer-1.5/mmproj-SuperMuse-Glimmer-1.5-BF16.gguf \
  --kv-type q8_0 --gpu-head-frac 0.25 --threads 7 --tmax 8192 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `diverse_512`, `tmax=2048`, `Q8_0` KV `55.25 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (`diverse_512`) | `tau` | NPU / GPU | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `supermuse-glimmer-1.5-cpu-plain` | `8x A720` CPU | `8.27` | `61.92 s` | `2.03` | `1.00` | `0 / 0` | `234 ms` | `18,032.3 + 0` |
| `supermuse-glimmer-1.5-cpu-spec` | CPU + DFlash-2 | `8.15` | `62.84 s` | `2.62*` (`+29.1%`) | `1.67` | `0 / 0` | `15.5 s` | `20,150.5 + 0` |
| `supermuse-glimmer-1.5-accel-plain` | 3-Way NPU+GPU (`0.25`) | **`14.25`** (`+72.3%`) | **`35.92 s`** | `2.24` (`+10.3%`) | `1.00` | `15,028 / 128` | `2.38 s` | `12,141.0 + 6,968.0` |
| `supermuse-glimmer-1.5-accel-spec` | NPU+GPU+DFlash-2 | `13.97` (`+68.9%`) | `36.66 s` | **`2.98*`** (`+46.8%`) | `2.08` | `8,164 / 62` | `26.5 s` | `17,693.8 + 6,968.0` |

Live multimodal vision (`mmproj-SuperMuse-Glimmer-1.5-BF16.gguf` on a `512x512` PNG -> `532x532` aspect-preserving `361` visual tokens, Mali-G720 GPU + 8x A720 `BFMMLA`): `14.64 s` end-to-end (`mmproj` open + 50L ViT encode + splice), `12.38 tok/s` prefill on `n=520` prompt tokens, `14,683.2 MiB` RSS.

## Model-Specific Notes & Gotchas

- **Mixed-precision `Q4_K_M` optimizations:** Unlike base `Muse-Glimmer-1.5-30B-INT4-Q4_K`, `SuperMuse-Glimmer-1.5-Q4_K_M` keeps `token_embd`, `output.weight` (`1.43 GB`), and all attention projections (`attn_{q,k,v,gate,output}`) in `Q8_0`, with 26 layers of `ffn_down` in `Q6_K`. TriPi fuses shared `Q8_0` activation quant+pack across `(attn_gate, attn_k, attn_v)` (and `attn_q` on CPU) via `v2_linear_multi_batch`, uses native `Q8` Mali-G720 GPU LM Head (`--gpu-head-frac 0.25`), and handles `Q6_K` `ffn_down` row-stride offsets cleanly (`ff_npu=11264` = 44 exact 256-element blocks).
- **Full 50-layer Muse Glimmer Vision Encoder (`TRIPI_VIS_ARCH_MUSE_GLIMMER`):** Implements `patch_embd.weight` + `weight.1` temporal sum, half-pixel (`align_corners=false`) bilinear `32x32` position embedding resize, sparse `32x32` window permutation with block-diagonal attention on 37/50 layers (global every 4th + last layer), 1-indexed NORM 2D RoPE (`theta=10000`), NEON `GELU_ERF`, `K > 8192` `BFMMLA` (`FF=8960`), chunked Mali-G720 GPU co-execution above 1,024 patches, channel-outer `2x2` pixel-shuffle, 3-layer `BF16` projector (`mm.0 -> mm.1 -> mm.2`), aspect-ratio-preserving `muse_glimmer_grid_size()`, and `<|image_start|>`/`<|image|>`/`<|image_end|>` token splicing.
- **2-shard split GGUF & cache isolation:** Always pass `SuperMuse-Glimmer-1.5-Q4_K_M-00001-of-00002.gguf`; TriPi opens shard 2 automatically. Auto-discovery checks `npu-q4t`, `supermuse-glimmer-1.5-npu-q4t`, and `muse-glimmer-1.5-npu-q4t` gated by `meta.json` `model_fingerprint`, so base and SuperMuse NPU caches never collide.
- **32 GB RAM headroom:** Keep `--kv-type q8_0` (`55.25 MiB` @ `tmax=2048`) and `--vision-size 448` (or `detail: "low"`) if running simultaneously with DFlash-2 and large images under tight RAM budgets.
