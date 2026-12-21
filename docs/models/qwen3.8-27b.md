# Qwen3.8-27B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `UD-Q4_K_M` (`16.56 GB` on disk; `Q4_K_S` and other Qwen3.8-27B quants also supported) |
| **Architecture / Params** | `qwen35` (27B dense hybrid: 64 layers = 48 GDN + 16 Gated Full-Attn, `H=5120`, `FF=17408`) |
| **RAM + NPU WBUF Footprint** | NPU+GPU+DFlash2 (recommended): `12,062.0 MiB` (`11.78 GiB`) RSS + `6,016.0 MiB` (`5.88 GiB`) WBUF (`128.0 MiB` FP16 KV); CPU plain: `15,319.6 MiB` RSS |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_q4t_ff9984_attn6144_wo0_hdmd0.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 9984 --attn-npu 6144` |
| **Drafter / Vision / Tools / Streaming** | `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (recommended, auto `k=3`), Mali-G720 GPU Head (`--gpu-head-frac 0.25`), vision (`--mmproj`, `347.9 ms` ViT), Qwen3.5 XML tool calling, opt-in `--solospec` |
| **Best Verified `pp512` / Warm TTFT / `tg`** | `11.76` CPU -> **`17.14 tok/s`** NPU+GPU (`+45.7%`, `4.10x` `llama.cpp`) / **`29.87 s`** (`29,867.87 ms`) / `2.59` plain, **`5.42* tok/s`** GeoMean (**`5.97*`** math, NPU+GPU+DF2) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0002`)

```bash
./build/tripi-pack-npu -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  -o /path/to/qwen3.8-27b-npu-q4t --mode dense-q4t \
  --ff-npu 9984 --attn-npu 6144 --threads 8

gunzip -c tripi_dense27b_q4t_ff9984_attn6144_wo0_hdmd0.tnpu.gz \
  > /path/to/qwen3.8-27b-npu-q4t/tripi_dense27b.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU + Mali-G720 GPU Head + DFlash2 (17.14 pp512, 5.42* GeoMean, 5.97* math)
./build/tripi-cli -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --npu-cache /path/to/qwen3.8-27b-npu-q4t \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --gpu-head-frac 0.25 --threads 7 --tmax 4096 --chat \
  -p "Implement a lock-free SPSC ring buffer in C11." -n 128

# CPU-only + DFlash2 alternative (no NPU pack, 4.54* GeoMean)
./build/tripi-cli -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --threads 8 --tmax 4096 --chat -p "Implement a lock-free SPSC ring buffer in C11." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --npu-cache /path/to/qwen3.8-27b-npu-q4t \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --gpu-head-frac 0.25 --threads 7 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `f16` KV `128.0 MiB`, `tg64` diverse / `tg128` chat GeoMean) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg64` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU / GPU | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.8-27b-cpu-plain` | `8x A720` CPU | `11.76` | `43.55 s` | `2.50` | `2.51` | `2.51 / 2.52 / 2.51` (`1.00`) | `0 / 0` | `15,319.6 + 0` |
| `qwen3.8-27b-cpu-spec` | CPU + DFlash2 | `11.70` | `43.75 s` | `3.41*` | `4.54*` | `4.16 / 4.78 / 4.72` (`2.79`) | `0 / 0` | `17,301.8 + 0` |
| `qwen3.8-27b-accel-plain` | 3-Way NPU+GPU (`0.25`) | **`17.14`** (`+45.7%`) | `29.88 s` | `2.52` | `2.59` | `2.59 / 2.59 / 2.58` (`1.00`) | `9,600 / 64` | `10,210.4 + 6,016.0` |
| `qwen3.8-27b-accel-spec` | NPU+GPU+DFlash2 | **`17.14`** (`+45.7%`) | **`29.87 s`** | **`4.40*`** | **`5.42*`** | **`4.77 / 5.60 / 5.97`** (`2.62`) | `5,248 / 28` | `12,062.0 + 6,016.0` |

## Model-Specific Notes & Gotchas

- **Dual-Phase NPU + Mali-G720 GPU Head + DFlash2:** Lifts `pp512` by `+45.7%` (`11.76 -> 17.14 tok/s`) and chat `tg128` GeoMean by `+116%` (`2.51 -> 5.42* tok/s`) while cutting host RSS by `~5.2 GiB` vs CPU+DFlash2 (`17.30 -> 12.06 GiB` + `5.88 GiB` WBUF).
- **DFlash2 over SoloSpec:** Auto-calibrated DFlash2 beats SoloSpec on LPDDR5 (`5.42*` GeoMean vs `4.86*` best SoloSpec chain) because Two-Pass SoloSpec reads the 16 GB weights twice per round ([Speculative Decoding](../SPECULATIVE_DECODING.md)).
- **Extended NPU split option:** A second prebuilt asset (`tripi_dense27b_q4t_ff9984_attn8064_wo2304_hdmd0.tnpu.gz`) is also available if you pack with `--attn-npu 8064 --wo-npu 2304`.
- **Vision:** Verified with `Q8_0` `mmproj` (`347.9 ms` for `49` vision tokens, `6.01x` faster than CPU).
- **Single-stream serving & W4 `B=4/8` batching:** Dense-27B runs cleanly serialized at `B=1` in `tripi-server` (and `B=1` + DFlash2 remains fastest for interactive latency). `qwen3.8-27b-{cpu,accel}-batch{4,8}` batching was also board-verified cleanly in 32 GB RAM (`128 MiB` KV, `14.8–15.4 GiB` RSS, `0` fallbacks).
- **W3b NPU DAG pipelining & `TRIPI_NPU_SMALL_M`:** W3b NPU DAG pipelining cuts exposed NPU wait by **`-3.3%`** (`8,412.9 -> 8,134.3 ms`, `0` fallbacks), while `TRIPI_NPU_SMALL_M=0` stays default OFF (`0.0%` delta on Dense-27B).
