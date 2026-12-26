# ZAYA1.5-8B-Diffusion

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`5.61 GB` on disk); optional `draft-heads.safetensors` for opt-in `single_forward` diffusion |
| **Architecture / Params** | `zaya1` (8B MoE, 1.3B active: 40 layers, `H=2048`, `FF=2048`, `16E top-1` CCA+EDA+Skip MoE) |
| **RAM + NPU WBUF Footprint** | CPU plain (recommended): `5,870.7 MiB` (`5.73 GiB`) RSS + `0 MiB` WBUF; NPU+GPU: `5,950.5 MiB` RSS + `2,640.0 MiB` WBUF (`80.0 MiB` FP16 KV) |
| **NPU / Stream Prep** | Optional `tripi_moe_zaya15-8b_nl40_H2048_FF2048_NE16_K1_split8.tnpu.gz` (`--mode moe-q4m --split-e 8`); CPU-only is faster |
| **Drafter / Vision / Tools / Streaming** | Opt-in parallel `single_forward` via `--draft-heads /path/to/draft-heads.safetensors` (or `TRIPI_ZAYA_SF=1`); no vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | **`158.92 tok/s`** (CPU AR) / **`3.22 s`** / **`27.42 tok/s`** CPU AR (`19.92` NPU+GPU, `13.30*` `sf`) |

## Optimal Setup & Commands

### Preparation

Download `Zaya1.5-8B-Diffusion-Q4_K_M.gguf`. For best speed and lowest RAM, run directly on `8x Cortex-A720` CPU with no NPU pack.

Optional `TNPU0001` NPU pack (only if experimenting with NPU+GPU or `single_forward`):

```bash
./build/tripi-pack-npu -m /path/to/Zaya1.5-8B-Diffusion-Q4_K_M.gguf \
  -o /path/to/zaya1.5-8b-npu-q4m --mode moe-q4m --split-e 8 --threads 8
gunzip -c tripi_moe_zaya15-8b_nl40_H2048_FF2048_NE16_K1_split8.tnpu.gz \
  > /path/to/zaya1.5-8b-npu-q4m/tripi_moe.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: pure 8x A720 AR (169.70 pp512, 29.38 tok/s GeoMean, 0.37 s load)
./build/tripi-cli -m /path/to/Zaya1.5-8B-Diffusion-Q4_K_M.gguf \
  --threads 8 --tmax 2048 --chat \
  -p "Write a concise explanation of MoE routing." -n 128

# Optional lossless parallel single_forward diffusion mode
./build/tripi-cli -m /path/to/Zaya1.5-8B-Diffusion-Q4_K_M.gguf \
  --draft-heads /path/to/draft-heads.safetensors \
  --threads 8 --tmax 2048 --chat -p "Hello!" -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/Zaya1.5-8B-Diffusion-Q4_K_M.gguf \
  --threads 8 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `8x A720`, `tmax=2048`, `f16` KV `80.0 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (`diverse_512`) | `tau` | NPU / GPU | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zaya1.5-8b-cpu-plain` | `8x A720` AR | **`158.92`** | **`3.22 s`** | **`27.42`** | `1.00` | `0 / 0` | `443 ms` | `5,752.8 + 0` |
| `zaya1.5-8b-accel-plain` | `TNPU0001` + GPU Head (`0.50`) | `43.05` | `11.89 s` | `19.92` | `1.00` | `40 / 128` | `2,127 ms` | `5,673.4 + 2,640.0` |
| `zaya1.5-8b-accel-sf` | Opt-in `single_forward` | `42.87` | `11.94 s` | `13.30*` | `1.03` | `40 / 124` | `3,221 ms` | `5,846.8 + 2,640.0` |

## Model-Specific Notes & Gotchas

- **Why CPU AR beats NPU+GPU and `single_forward`:** Because ZAYA1.5 activates only `1` of `16` experts per token (`1.3B` active params), `8x A720` AR reads very little memory per token (`29.38 tok/s` GeoMean, `169.70 pp512`). Offloading to `TNPU0001` + Mali-G720 adds `2.64 GiB` WBUF and slows both prefill and decode.
- **`single_forward` is opt-in by design:** Parallel `single_forward` diffusion (`tau=1.77-1.95`) activates up to `~16x` more MoE experts per verify step on LPDDR5, dropping decode to `7.83-8.00* tok/s`. TriPi keeps it disabled unless `--draft-heads <path>` or `TRIPI_ZAYA_SF=1` is explicitly passed.
- **Fast startup:** CPU plain loads in `369 ms` vs `2.2-2.8 s` with NPU cache.
