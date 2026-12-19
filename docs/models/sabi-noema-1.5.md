# Sabi-Noema-1.5

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`16.60 GB` on disk / `15.45 GiB`) |
| **Architecture / Params** | `qwen35` LoopRes `R=2` (27B physical, 64 physical layers looping `16..47` a second time through an FP32 8-head depth-attention router -> **96 effective layers**, `H=5120`, `FF=17408`) |
| **RAM + NPU WBUF Footprint** | NPU+GPU+DFlash2 (recommended): `12,831.6 MiB` (`12.53 GiB`) RSS + `6,016.0 MiB` (`5.88 GiB`) WBUF (`192.0 MiB` FP16 KV); CPU plain: `15,684.8 MiB` RSS |
| **NPU / Stream Prep** | Reuses Qwen3.8-27B's weight-free `tripi_dense27b_q4t_ff9984_attn6144_wo0_hdmd0.tnpu.gz` from [`v1.6.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.6.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 9984 --attn-npu 6144` |
| **Drafter / Vision / Tools / Streaming** | Stock `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (zero retraining, `16/16` exact greedy parity), Mali-G720 GPU Head (`--gpu-head-frac 0.25`), Qwen3.5 XML tool calling |
| **Best Verified `pp512` / Warm TTFT / `tg`** | `6.15` CPU -> **`10.12 tok/s`** NPU+GPU (`+64.6%`, `10.00` spec) / **`50.57 s`** (`51.20 s` spec) / `1.79` plain, **`3.91* tok/s`** GeoMean (**`5.05*`** math, NPU+GPU+DF2) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0002`)

```bash
./build/tripi-pack-npu -m /path/to/sabi-noema-1.5-Q4_K_M.gguf \
  -o /path/to/sabi-noema-1.5-npu-q4t --mode dense-q4t \
  --ff-npu 9984 --attn-npu 6144 --threads 8

gunzip -c tripi_dense27b_q4t_ff9984_attn6144_wo0_hdmd0.tnpu.gz \
  > /path/to/sabi-noema-1.5-npu-q4t/tripi_dense27b.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU + Mali-G720 GPU Head + Qwen3.8-27B DFlash2 (10.00 pp512, 3.91* GeoMean)
./build/tripi-cli -m /path/to/sabi-noema-1.5-Q4_K_M.gguf \
  --npu-cache /path/to/sabi-noema-1.5-npu-q4t \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --gpu-head-frac 0.25 --threads 7 --tmax 4096 --chat \
  -p "Write a C11 LRU cache." -n 128

# Math-heavy workload override (--drafter-k 7 reaches 5.57* tok/s on math)
./build/tripi-cli -m /path/to/sabi-noema-1.5-Q4_K_M.gguf \
  --npu-cache /path/to/sabi-noema-1.5-npu-q4t \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --drafter-k 7 --gpu-head-frac 0.25 --threads 7 --tmax 4096 --chat \
  -p "Derive the closed form for the sum of squares." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/sabi-noema-1.5-Q4_K_M.gguf \
  --npu-cache /path/to/sabi-noema-1.5-npu-q4t \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --gpu-head-frac 0.25 --threads 7 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `f16` KV `192.0 MiB`, `tg64` diverse / `tg128` chat GeoMean) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg64` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU / GPU | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sabi-noema-1.5-cpu-plain` | `8x A720` CPU | `6.15` | `83.21 s` | `1.70` | `1.71` | `1.71 / 1.72 / 1.71` (`1.00`) | `0 / 0` | `15,684.8 + 0` |
| `sabi-noema-1.5-cpu-spec` | CPU + DFlash2 (`k=3`) | `6.14` | `83.32 s` | `2.55*` | `2.88*` | `2.26 / 2.95 / 3.59` (`2.69`) | `0 / 0` | `17,788.2 + 0` |
| `sabi-noema-1.5-accel-plain` | 3-Way NPU+GPU (`0.25`) | **`10.12`** (`+64.6%`) | **`50.57 s`** | `1.79` | `1.79` | `1.75 / 1.76 / 1.86` (`1.00`) | `14,400 / 64` | `10,907.5 + 6,016.0` |
| `sabi-noema-1.5-accel-spec` | NPU+GPU+DFlash2 (`k=3`) | **`10.00`** (`+62.6%`) | `51.20 s` | **`3.62*`** | **`3.91*`** (`+129%`) | **`3.11 / 3.80 / 5.05`** (`2.66`) | `9,408 / 26` | `12,831.6 + 6,016.0` |

## Model-Specific Notes & Gotchas

- **Zero extra NPU WBUF for 96 effective layers:** LoopRes loops physical layers `16..47` a second time with separate Pass-2 KV and Gated DeltaNet states (`192.0 MiB` KV vs `128.0 MiB` on Qwen3.8-27B), reusing the exact same 64-layer `6,016 MiB` NPU WBUF and `TNPU0002` binary as [Qwen3.8-27B](qwen3.8-27b.md).
- **Fail-closed LoopRes verification:** TriPi never silently skips Pass 2; if LoopRes router tensors are malformed, loading fails cleanly.
- **Auto `k=3` vs `--drafter-k 7`:** Auto `k=3` wins overall GeoMean (`+7.6%` vs `k=5`, `+8.0%` vs `k=7`), while `--drafter-k 7` reaches `5.57* tok/s` on math-heavy prompts.
- **Single-stream serving:** Dense-27B LoopRes runs cleanly serialized at `B=1` in `tripi-server`.
