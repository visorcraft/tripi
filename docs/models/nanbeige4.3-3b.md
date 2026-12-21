# Nanbeige4.3-3B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`2.79 GB` on disk) |
| **Architecture / Params** | `nanbeige` (3B looped transformer: 22 physical layers x 2 loops = 44 effective layers + inter-loop norm, `H=3072`, `FF=10752`) |
| **RAM + NPU WBUF Footprint** | NPU+GPU+DFlash2 (recommended): `5,510.7 MiB` (`5.38 GiB`) RSS + `660.0 MiB` (`0.64 GiB`) WBUF; NPU+GPU plain: `3,023.4 + 660.0 MiB` (`352.0 MiB` FP16 KV) |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_nanbeige43-3b_q4t_ff6144_attn0_wo0_hdmd0.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 6144 --attn-npu 0 --wo-npu 0` |
| **Drafter / Vision / Tools / Streaming** | Official DFlash2 (`Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`), Mali-G720 GPU Head (`--gpu-head-frac 0.40`), no vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | `41.88` CPU -> **`56.07 tok/s`** NPU+GPU (`+33.9%`, `55.62` spec) / **`9.13 s`** (`9,132.03 ms`) / `8.85` plain, **`13.77* tok/s`** GeoMean (**`14.62*`** math, NPU+GPU+DF2) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0002`)

```bash
./build/tripi-pack-npu -m /path/to/Nanbeige4.3-3B-Q4_K_M.gguf \
  -o /path/to/nanbeige4.3-3b-npu-ffn --mode dense-q4t \
  --ff-npu 6144 --attn-npu 0 --wo-npu 0 --threads 8

gunzip -c tripi_dense27b_nanbeige43-3b_q4t_ff6144_attn0_wo0_hdmd0.tnpu.gz \
  > /path/to/nanbeige4.3-3b-npu-ffn/tripi_dense27b.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU FFN + Mali-G720 GPU Head (0.40) + DFlash2 (55.62 pp512, 13.77* GeoMean)
./build/tripi-cli -m /path/to/Nanbeige4.3-3B-Q4_K_M.gguf \
  --npu-cache /path/to/nanbeige4.3-3b-npu-ffn \
  --drafter /path/to/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --gpu-head-frac 0.40 --threads 7 --tmax 4096 --chat \
  -p "Write a C11 binary heap." -n 128

# CPU-only + DFlash2 alternative (no NPU pack required, 12.31* GeoMean)
./build/tripi-cli -m /path/to/Nanbeige4.3-3B-Q4_K_M.gguf \
  --drafter /path/to/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --threads 8 --tmax 4096 --chat -p "Write a C11 binary heap." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/Nanbeige4.3-3B-Q4_K_M.gguf \
  --npu-cache /path/to/nanbeige4.3-3b-npu-ffn \
  --drafter /path/to/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --gpu-head-frac 0.40 --threads 7 --tmax 4096 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `f16` KV `352.0 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU / GPU | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nanbeige-3b-cpu-plain` | `8x A720` CPU | `41.88` | `12.22 s` | `8.38` | `8.85` | `8.87 / 8.85 / 8.83` (`1.00`) | `0 / 0` | `4,948.4 + 0` |
| `nanbeige-3b-cpu-spec` | CPU + DFlash2 | `41.69` | `12.28 s` | `9.49*` | `12.31*` | `9.33 / 13.85 / 14.44` (`3.06`) | `0 / 0` | `7,254.2 + 0` |
| `nanbeige-3b-accel-plain` | 3-Way NPU+GPU (`0.40`) | **`56.07`** (`+33.9%`) | **`9.13 s`** | `7.79` | `8.30` | `8.36 / 8.30 / 8.23` (`1.00`) | `6,116 / 128` | `3,023.4 + 660.0` |
| `nanbeige-3b-accel-spec` | NPU+GPU+DFlash2 | **`55.62`** (`+33.4%`) | `9.21 s` | `8.36*` | **`13.77*`** (`+55.6%`) | **`12.83 / 13.91 / 14.62`** (`2.73`) | `3,344 / 65` | `5,510.7 + 660.0` |

## Model-Specific Notes & Gotchas

- **FFN-only NPU split (`660 MiB` WBUF):** Packing only FFN (`--ff-npu 6144 --attn-npu 0 --wo-npu 0`) reuses the same 22 physical layer buffers across both recurrent loops with zero extra WBUF, boosting `pp512` by `+33.9%` (`41.88 -> 56.07 tok/s`) and cutting host RSS by `1.9 GiB` (`4,948 -> 3,023 MiB`).
- **Pair NPU+GPU with DFlash2:** Without DFlash2, NPU+GPU plain decode (`8.30 tok/s`) trails CPU plain (`8.85 tok/s`); adding `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` turns NPU+GPU into the clear winner at **`13.77* tok/s`** GeoMean (`+55.6%` over CPU plain, **`14.62*`** on math).
- **Use `--gpu-head-frac 0.40` and `--threads 7`:** Leaves one Cortex-A720 core free for async NPU/GPU submission while offloading 40% of the vocabulary projection to Mali-G720.
- **W2 phase placement & W3b NPU DAG pipelining (`v1.9.0`):** Routing `M=1` plain decode to `8x A720` with NPU DAG pipelining lifted `nanbeige-3b-accel-plain` decode by **`+3.1%`** (`7.79 -> 8.03 tok/s`, `wait=29.6 ms`, `0` fallbacks).
