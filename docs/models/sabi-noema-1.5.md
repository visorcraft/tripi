# Sabi-Noema-1.5

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`16.60 GB` on disk / `15.45 GiB`) |
| **Architecture / Params** | `qwen35` LoopRes `R=2` (27B physical, 64 physical layers looping `16..47` a second time through an FP32 8-head depth-attention router -> **96 effective layers**, `H=5120`, `FF=17408`) |
| **RAM + NPU WBUF Footprint** | NPU+GPU+DFlash2 (recommended): `12,831.6 MiB` (`12.53 GiB`) RSS + `6,016.0 MiB` (`5.88 GiB`) WBUF (`192.0 MiB` FP16 KV); CPU plain: `15,684.8 MiB` RSS |
| **NPU / Stream Prep** | Reuses Qwen3.8-27B's weight-free `tripi_dense27b_q4t_ff9984_attn6144_wo0_hdmd0.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 9984 --attn-npu 6144` |
| **Drafter / Vision / Tools / Streaming** | Stock `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (zero retraining, `16/16` exact greedy parity), Mali-G720 GPU Head (`--gpu-head-frac 0.25`), Qwen3.5 XML tool calling |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | `5.38` CPU -> **`9.22 tok/s`** NPU+GPU (`+71.4%`, `v2.0.0` `runs=3`) / **`55.52 s`** / `1.65` CPU plain (`3.62*` `diverse_512` / `3.91*` historical DFlash2 GeoMean) |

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

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `f16` KV `192.0 MiB`, `diverse_512` `tg64`) from [`bench/scoreboard.json`](../../bench/scoreboard.json) (`2` live `v2.0.0` `runs=3` plain targets + `2` preserved historical DFlash2 targets).

| Target | Mode | Provenance | `pp512` (tok/s) | Warm TTFT | `tg64` (`diverse_512`) | `tau` | NPU / GPU | RSS + WBUF (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sabi-noema-1.5-cpu-plain` | `8x A720` CPU | `v2.0.0` (`runs=3`) | `5.38` | `95.12 s` | `1.65` | `1.00` | `0 / 0` | `15,724.1 + 0` |
| `sabi-noema-1.5-cpu-spec` | CPU + DFlash2 (`k=3`) | v1 hist (`runs=2`, GM `2.88*`) | `6.14` | `83.32 s` | `2.55*` | `2.42` | `0 / 0` | `17,788.2 + 0` |
| `sabi-noema-1.5-accel-plain` | 3-Way NPU+GPU (`0.25`) | `v2.0.0` (`runs=3`) | `9.22` | `55.52 s` | `1.11` | `1.00` | `14,400 / 64` | `11,025.2 + 6,016.0` |
| `sabi-noema-1.5-accel-spec` | NPU+GPU+DFlash2 (`k=3`) | v1 hist (`runs=2`, GM `3.91*`) | `10.00` | `51.20 s` | `3.62*` | `2.52` | `9,408 / 26` | `12,831.6 + 6,016.0` |

## Model-Specific Notes & Gotchas

- **Zero extra NPU WBUF for 96 effective layers:** LoopRes loops physical layers `16..47` a second time with separate Pass-2 KV and Gated DeltaNet states (`192.0 MiB` KV vs `128.0 MiB` on Qwen3.8-27B), reusing the exact same 64-layer `6,016 MiB` NPU WBUF and `TNPU0002` binary as [Qwen3.8-27B](qwen3.8-27b.md).
- **Fail-closed LoopRes verification:** TriPi never silently skips Pass 2; if LoopRes router tensors are malformed, loading fails cleanly.
- **Auto `k=3` vs `--drafter-k 7`:** Auto `k=3` wins overall GeoMean (`+7.6%` vs `k=5`, `+8.0%` vs `k=7`), while `--drafter-k 7` reaches `5.57* tok/s` on math-heavy prompts.
- **Single-stream serving:** Dense-27B LoopRes runs cleanly serialized at `B=1` in `tripi-server`.
