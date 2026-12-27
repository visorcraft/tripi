# PrismML Bonsai 2.5 27B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `PQ2_0-mtp` (`7.49 GB` on disk, 2.125 bpw Wave 3.5 ternary + PrismML Hadamard + built-in `blk.64` MTP) |
| **Architecture / Params** | `qwen35` (27B dense hybrid: 64 layers = 48 GDN + 16 Gated Full-Attn, `H=5120`, `FF=17408`) |
| **RAM + NPU WBUF Footprint** | NPU+MTP (recommended): `7,398.2 MiB` (`7.22 GiB`) RSS + `3,200.0 MiB` (`3.13 GiB`) WBUF (`128.0 MiB` FP16 KV); CPU+MTP: `7,619.6 MiB` RSS |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_tern_ff8192_attn8064_wo2304_hdmd1024.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode dense-tern --ff-npu 8192 --attn-npu 8064 --wo-npu 2304` |
| **Drafter / Vision / Tools / Streaming** | Built-in `blk.64` Auto-MTP (auto-enabled on greedy runs, zero extra RAM) or optional `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`, vision (`--mmproj`, `547.1 ms` ViT), Qwen3.5 XML tool calling |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | `15.24` CPU -> **`24.80 tok/s`** NPU+MTP (`24.76` NPU plain) / **`20.65 s`** / `5.17` NPU plain, **`7.16*`** NPU+MTP (`6.67*` CPU+MTP; `8.55*` historical chat GeoMean) |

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
# Recommended: 3-Way NPU + Built-in Auto-MTP (24.80 pp512, 7.16* diverse_512 tg64; 8.55* v1.1.0 chat GeoMean)
./build/tripi-cli -m /path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf \
  --npu-cache /path/to/bonsai25-27b-npu-tern \
  --mtp --threads 7 --tmax 4096 --chat \
  -p "Prove that sqrt(2) is irrational." -n 128

# Low-RAM CPU-only + Built-in Auto-MTP (0 MiB WBUF, 15.08 pp512, 6.67* diverse_512 tg64)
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

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `f16` KV `128.0 MiB`, `diverse_512` `tg64`) from [`bench/scoreboard.json`](../../bench/scoreboard.json) (`4` live `runs=3` targets — `v2.1.0` at `dee5e3c` for NPU accel, `v2.0.0` for CPU — `+ 2` preserved historical DFlash2 targets).

| Target | Mode | Provenance | `pp512` (tok/s) | Warm TTFT | `tg64` (`diverse_512`) | `tau` | NPU Jobs | RSS + WBUF (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bonsai-27b-cpu-plain` | `8x A720` CPU | `v2.0.0` (`runs=3`) | `15.24` | `33.60 s` | `4.99` | `1.00` | `0` | `7,179.3 + 0` |
| `bonsai-27b-cpu-spec` | CPU + Auto-MTP | `v2.0.0` (`runs=3`) | `15.08` | `33.96 s` | `6.67*` | `2.17` | `0` | `7,619.6 + 0` |
| `bonsai-27b-cpu-dflash2` | CPU + DFlash2 (`k=3`) | v1 hist (`runs=2`, GM `8.41*`) | `17.44` | `29.35 s` | `7.74*` | `2.33` | `0` | `9,530.0 + 0` |
| `bonsai-27b-accel-plain` | 3-Way NPU | `v2.1.0` (`runs=3`) | `24.76` | `20.68 s` | `5.17` | `1.00` | `2,240` | `6,955.3 + 3,200.0` |
| `bonsai-27b-accel-spec` | 3-Way NPU + Auto-MTP | `v2.1.0` (`runs=3`) | **`24.80`** | **`20.65 s`** | **`7.16*`** | `2.10` | `2,240` | `7,398.2 + 3,200.0` |
| `bonsai-27b-accel-dflash2` | 3-Way NPU + DFlash2 (`k=3`) | v1 hist (`runs=2`, GM `8.37*`) | `25.42` | `20.14 s` | `7.41*` | `2.25` | `2,240` | `9,297.3 + 3,200.0` |

## Model-Specific Notes & Gotchas

- **Built-in `blk.64` Auto-MTP wins overall:** Greedy `tripi-cli` / `tripi-server` runs automatically enable the built-in `blk.64` MTP head (**`7.16*`** NPU / `6.67*` CPU on `runs=3` `diverse_512` `tg64`, `8.55*` historical `v1.1.0` chat GeoMean, `7.22 + 3.13 GiB` RAM+WBUF) with zero extra drafter download or RAM (`--no-spec` disables it).
- **Phase-adaptive `7T <-> 8T` threading:** TriPi automatically runs 7 CPU threads during NPU prefill (**`24.76–24.80 tok/s`** in `v2.1.0` `runs=3`) and switches to 8-core ARMv9.2 `USMMLA` ternary verify during decode, avoiding NPU-vs-decode contention.
- **Always keep `--tscale f16`:** The Zhouyi V3 VLIW GEMM kernels require `f16` scale tables (the default in `tripi-pack-npu`).
- **Comparison with [Loyal AI Loyal 6GB](loyal-6gb.md):** Bonsai 2.5 (`7.49 GB`) wins overall speculative GeoMean via its built-in MTP head (`8.55*` vs `8.47*`), while Loyal 6GB (`6.16 GB`) saves `18%` disk and reaches `10.23* tok/s` on math with external `Qwen3.8-27B-DFlash2`.
- **Single-stream serving:** Dense-27B runs cleanly serialized at `B=1` in `tripi-server`.
