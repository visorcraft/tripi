# PrismML Bonsai 2.5 27B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `PQ2_0-mtp` (`7.49 GB` on disk, 2.125 bpw Wave 3.5 ternary + PrismML Hadamard + built-in `blk.64` MTP) |
| **Architecture / Params** | `qwen35` (27B dense hybrid: 64 layers = 48 GDN + 16 Gated Full-Attn, `H=5120`, `FF=17408`) |
| **RAM + NPU WBUF Footprint** | NPU+MTP (recommended): `7,532.0 MiB` (`7.36 GiB`) RSS + `3,200.0 MiB` (`3.13 GiB`) WBUF (`128.0 MiB` FP16 KV); CPU+MTP: `7,648.5 MiB` RSS |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_tern_ff8192_attn8064_wo2304_hdmd1024.tnpu.gz` from [`v1.7.2` release](https://github.com/visorcraft/tripi/releases/tag/v1.7.2) + `tripi-pack-npu --mode dense-tern --ff-npu 8192 --attn-npu 8064 --wo-npu 2304` |
| **Drafter / Vision / Tools / Streaming** | Built-in `blk.64` Auto-MTP (auto-enabled on greedy runs, zero extra RAM) or optional `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`, vision (`--mmproj`, `547.1 ms` ViT), Qwen3.5 XML tool calling |
| **Best Verified `pp512` / Warm TTFT / `tg`** | `17.58` CPU -> **`25.58 tok/s`** NPU+MTP (`25.73` peak, `9.06x` `llama.cpp`) / **`20.01 s`** (`19.90 s` peak) / `5.33` plain, **`8.55* tok/s`** GeoMean (**`9.37*`** math, NPU+Auto-MTP) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0002`)

```bash
./build/tripi-pack-npu \
  -m /path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf \
  -o /path/to/bonsai25-27b-npu-tern --mode dense-tern \
  --ff-npu 8192 --attn-npu 8064 --wo-npu 2304 --threads 8

gunzip -c tripi_dense27b_tern_ff8192_attn8064_wo2304_hdmd1024.tnpu.gz \
  > /path/to/bonsai25-27b-npu-tern/tripi_dense27b.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU + Built-in Auto-MTP (25.58 pp512, 8.55* GeoMean, 9.37* math)
./build/tripi-cli -m /path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf \
  --npu-cache /path/to/bonsai25-27b-npu-tern \
  --mtp --threads 7 --tmax 4096 --chat \
  -p "Prove that sqrt(2) is irrational." -n 128

# Low-RAM CPU-only + Built-in Auto-MTP (0 MiB WBUF, 0.14 s load, 8.27* GeoMean)
./build/tripi-cli -m /path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf \
  --mtp --threads 8 --tmax 4096 --chat \
  -p "Prove that sqrt(2) is irrational." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf \
  --npu-cache /path/to/bonsai25-27b-npu-tern \
  --mtp --threads 7 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `f16` KV `128.0 MiB`, `tg64` diverse / `tg128` chat GeoMean) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg64` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU Jobs | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bonsai-27b-cpu-plain` | `8x A720` CPU | `17.58` | `29.12 s` | `5.28` | `5.33` | `5.33 / 5.33 / 5.33` (`1.00`) | `0` | `7,161.2 + 0` |
| `bonsai-27b-cpu-spec` | CPU + Auto-MTP | `17.52` | `29.22 s` | `7.37*` | `8.27*` | `7.73 / 8.00 / 9.14` (`2.39`) | `0` | `7,648.5 + 0` |
| `bonsai-27b-cpu-dflash2` | CPU + DFlash2 | `17.44` | `29.35 s` | **`7.74*`** | `8.41*` | `7.41 / 8.74 / 9.19` (`2.48`) | `0` | `9,530.0 + 0` |
| `bonsai-27b-accel-plain` | 3-Way NPU | `25.27` | `20.26 s` | `5.19` | `5.32` | `5.33 / 5.32 / 5.32` (`1.00`) | `2,240` | `7,027.7 + 3,200.0` |
| `bonsai-27b-accel-spec` | 3-Way NPU + Auto-MTP | **`25.58`** | **`20.01 s`** | `7.57*` | **`8.55*`** | **`8.18 / 8.16 / 9.37`** (`2.46`) | `2,240` | `7,532.0 + 3,200.0` |
| `bonsai-27b-accel-dflash2` | 3-Way NPU + DFlash2 | `25.42` | `20.14 s` | `7.41*` | `8.37*` | `7.38 / 8.73 / 9.10` (`2.48`) | `2,240` | `9,297.3 + 3,200.0` |

## Model-Specific Notes & Gotchas

- **Built-in `blk.64` Auto-MTP wins overall:** Greedy `tripi-cli` / `tripi-server` runs automatically enable the built-in `blk.64` MTP head (`8.55*` GeoMean, `9.37*` math, `7.36 + 3.13 GiB` RAM+WBUF) with zero extra drafter download or RAM (`--no-spec` disables it).
- **Phase-adaptive `7T <-> 8T` threading:** TriPi automatically runs 7 CPU threads during NPU prefill (`25.58 tok/s`) and switches to 8-core ARMv9.2 `USMMLA` ternary verify during decode (`8.55* tok/s`), eliminating the old NPU-vs-decode trade-off.
- **Always keep `--tscale f16`:** The Zhouyi V3 VLIW GEMM kernels require `f16` scale tables (the default in `tripi-pack-npu`).
- **Comparison with [Loyal AI Loyal 6GB](loyal-6gb.md):** Bonsai 2.5 (`7.49 GB`) wins overall speculative GeoMean via its built-in MTP head (`8.55*` vs `8.47*`), while Loyal 6GB (`6.16 GB`) saves `18%` disk and reaches `10.23* tok/s` on math with external `Qwen3.8-27B-DFlash2`.
- **Single-stream serving:** Dense-27B runs cleanly serialized at `B=1` in `tripi-server`.
