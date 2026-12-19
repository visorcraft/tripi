# Matilda Quokka 1

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`24.33 GB` on disk) |
| **Architecture / Params** | `quokka` (40B dense hybrid: 96 layers = GDN + Gated Full-Attn + FP32 Affine Relay, `H=5120`, `FF=17408`) |
| **RAM + NPU WBUF Footprint** | NPU+GPU (recommended): `19,871.3 MiB` (`19.41 GiB`) RSS + `4,032.0 MiB` (`3.94 GiB`) WBUF (`102.0 MiB` `Q8_0` KV); CPU plain: `23,027.6 MiB` (`22.49 GiB`) RSS |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_quokka-40b_q4t_ff5376_attn0_wo0_hdmd0.tnpu.gz` from [`v1.7.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.7.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 5376 --attn-npu 0 --wo-npu 0` |
| **Drafter / Vision / Tools / Streaming** | Mali-G720 GPU Head (`--gpu-head-frac 0.35`, or `0.25`), optional `--pld`, no vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | `6.13` CPU -> **`6.79 tok/s`** NPU+GPU (`+10.8%`) / **`75.44 s`** (`75,436.77 ms`) / `1.67` CPU -> **`1.82 tok/s`** GeoMean (`+9.0%`) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0002`)

```bash
./build/tripi-pack-npu -m /path/to/Matilda-Quokka-1-40B-Q4_K_M.gguf \
  -o /path/to/matilda-quokka-1-npu-q4t --mode dense-q4t \
  --ff-npu 5376 --attn-npu 0 --wo-npu 0 --threads 8

gunzip -c tripi_dense27b_quokka-40b_q4t_ff5376_attn0_wo0_hdmd0.tnpu.gz \
  > /path/to/matilda-quokka-1-npu-q4t/tripi_dense27b.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU FFN + Mali-G720 GPU Head + Q8_0 KV (6.79 pp512, 1.82 GeoMean, -3.1 GiB RSS)
./build/tripi-cli -m /path/to/Matilda-Quokka-1-40B-Q4_K_M.gguf \
  --npu-cache /path/to/matilda-quokka-1-npu-q4t \
  --kv-type q8_0 --gpu-head-frac 0.35 --threads 7 --tmax 4096 --chat \
  -p "Summarize ARMv9 memory ordering." -n 128

# CPU-only alternative (22.5 GiB RSS, 0.28 s load)
./build/tripi-cli -m /path/to/Matilda-Quokka-1-40B-Q4_K_M.gguf \
  --kv-type q8_0 --threads 8 --tmax 4096 --chat \
  -p "Summarize ARMv9 memory ordering." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/Matilda-Quokka-1-40B-Q4_K_M.gguf \
  --npu-cache /path/to/matilda-quokka-1-npu-q4t \
  --kv-type q8_0 --gpu-head-frac 0.35 --threads 7 --tmax 4096 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `Q8_0` KV `102.0 MiB`, `tg64` diverse / `tg128` chat GeoMean) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg64` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math | NPU / GPU | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `quokka-40b-cpu-plain` | `8x A720` CPU (`Q8_0` KV) | `6.13` | `83.50 s` | `1.67` | `1.67` | `1.68 / 1.65 / 1.68` | `0 / 0` | `23,027.6 + 0` |
| `quokka-40b-accel-plain` | 3-Way NPU+GPU (`0.35`) | **`6.79`** (`+10.8%`) | **`75.44 s`** | **`1.81`** | **`1.82`** (`+9.0%`) | `1.83 / 1.82 / 1.83` | `7,296 / 64` | `19,871.3 + 4,032.0` |

## Model-Specific Notes & Gotchas

- **32 GB RAM budgeting:** At `24.33 GB` on disk, keeping `--ff-npu 5376 --attn-npu 0 --wo-npu 0` drops host RSS by `3.1 GiB` (`23,028 -> 19,871 MiB` + `4,032 MiB` WBUF = `23.3 GiB` total), leaving ~7 GiB headroom for OS, KV, and buffers.
- **Always use `--kv-type q8_0`:** Keeps 96-layer KV compact (`102.0 MiB` at `tmax=2048`).
- **Both prefill and decode improve on NPU+GPU:** Unlike smaller models where NPU only helps prefill, Quokka's 96 layers benefit on both `pp512` (`+10.8%`) and `tg128` GeoMean (`+9.0%`) with `--gpu-head-frac 0.35` and `--threads 7`.
- **Single-stream serving:** Runs serialized at `B=1` in `tripi-server`.
