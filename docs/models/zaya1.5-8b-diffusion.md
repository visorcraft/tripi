# ZAYA1.5-8B-Diffusion

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`5.61 GB` on disk); optional `draft-heads.safetensors` for opt-in `single_forward` diffusion |
| **Architecture / Params** | `zaya1` (8B MoE, 1.3B active: 40 layers, `H=2048`, `FF=2048`, `16E top-1` CCA+EDA+Skip MoE) |
| **RAM + NPU WBUF Footprint** | CPU plain (recommended for decode/RAM): `5,678.9 MiB` (`5.55 GiB`) RSS + `0 MiB` WBUF; NPU+GPU: `5,446.8 MiB` (`5.32 GiB`) RSS + `2,640.0 MiB` (`2.58 GiB`) WBUF (`80.0 MiB` FP16 KV) |
| **NPU / Stream Prep** | Optional `tripi_moe_zaya15-8b_nl40_H2048_FF2048_NE16_K1_split8.tnpu.gz` (`--mode moe-q4m --split-e 8`); NPU+GPU leads `pp512` (`+16.8%`), while CPU-only leads decode, load time, and RAM |
| **Drafter / Vision / Tools / Streaming** | Opt-in parallel `single_forward` via `--draft-heads /path/to/draft-heads.safetensors` (or `TRIPI_ZAYA_SF=1`); no vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | **`191.39 tok/s`** NPU+GPU (`163.88` CPU AR) / **`2.68 s`** (`3.12 s` CPU) / **`28.37 tok/s`** CPU AR (`26.44` NPU+GPU, `15.64*` `sf`) |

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
# Recommended: pure 8x A720 AR (163.88 pp512, 28.37 tok/s tg128, 209 ms load; add --npu-cache for 191.39 pp512)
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

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.1.0` at `dee5e3c`, `runs=3`, `8x A720`, `tmax=2048`, `f16` KV `80.0 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (`diverse_512`) | `tau` | NPU / GPU | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zaya1.5-8b-cpu-plain` | `8x A720` AR | `163.88` | `3.12 s` | **`28.37`** | `1.00` | `0 / 0` | `209 ms` | `5,678.9 + 0` |
| `zaya1.5-8b-accel-plain` | `TNPU0001` + GPU Head (`0.50`) | **`191.39`** (`+16.8%`) | **`2.68 s`** | `26.44` | `1.00` | `40 / 128` | `1,435 ms` | `5,446.8 + 2,640.0` |
| `zaya1.5-8b-accel-sf` | Opt-in `single_forward` | `187.66` | `2.73 s` | `15.64*` | `1.03` | `40 / 124` | `2,315 ms` | `5,814.1 + 2,640.0` |

## Model-Specific Notes & Gotchas

- **Prefill vs. decode trade-off:** With `v2.1.0`'s 512-bit AXI NEON burst reads on non-cacheable NPU DMA buffers, `TNPU0001` + Mali-G720 GPU head accelerates `pp512` by **`+16.8%`** over CPU AR (`191.39` vs `163.88 tok/s`, TTFT `2.68 s` vs `3.12 s`) and brings decode to `26.44 tok/s`. Because ZAYA1.5 activates only `1` of `16` experts per token (`1.3B` active params), pure `8x A720` CPU AR still leads decode throughput (`28.37 tok/s`), avoids the `2.58 GiB` NPU WBUF, and starts faster.
- **`single_forward` is opt-in by design:** Parallel `single_forward` diffusion activates up to `~16x` more MoE experts per verify step on LPDDR5, dropping `diverse_512` decode to `15.64* tok/s` (`tau=1.03`). TriPi keeps it disabled unless `--draft-heads <path>` or `TRIPI_ZAYA_SF=1` is explicitly passed.
- **Fast startup:** CPU plain loads in `209 ms` vs `1.44–2.31 s` with NPU cache.
