# Loyal AI Loyal 6GB

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `TQ1_0` (`6.16 GB` on disk; `explicit-post` Hadamard signs folded losslessly into `PQ2_0` trits at load/pack time, cached in `~/.cache/tripi/packs/`) |
| **Architecture / Params** | `qwen35` (27B dense hybrid: 64 layers = 48 GDN + 16 Gated Full-Attn, `H=5120`, `FF=17408`) |
| **RAM + NPU WBUF Footprint** | NPU+DFlash2 (recommended): `9,672.7 MiB` (`9.45 GiB`) RSS + `3,200.0 MiB` (`3.13 GiB`) WBUF (`128.0 MiB` FP16 KV); NPU plain: `7,630.2 + 3,200.0 MiB` |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_tern_ff8192_attn8064_wo2304_hdmd1024.tnpu.gz` from [`v1.7.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.7.0) + `tripi-pack-npu --mode dense-tern --ff-npu 8192 --attn-npu 8064 --wo-npu 2304` |
| **Drafter / Vision / Tools / Streaming** | External `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` (no built-in MTP head), Qwen3.5 XML tool calling, no NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | `17.70` CPU -> **`25.81 tok/s`** NPU (`25.47` spec, `9.09x` `llama.cpp`) / **`19.84 s`** (`19,835.07 ms`) / `5.18` plain, **`8.47* tok/s`** GeoMean (**`10.23*`** math, NPU+DF2) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0002`)

```bash
./build/tripi-pack-npu -m /path/to/loyal-6gb.gguf \
  -o /path/to/loyal-6gb-npu-tern --mode dense-tern \
  --ff-npu 8192 --attn-npu 8064 --wo-npu 2304 --threads 8

gunzip -c tripi_dense27b_tern_ff8192_attn8064_wo2304_hdmd1024.tnpu.gz \
  > /path/to/loyal-6gb-npu-tern/tripi_dense27b.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU + Qwen3.8-27B DFlash2 (25.47 pp512, 8.47* GeoMean, 10.23* math)
./build/tripi-cli -m /path/to/loyal-6gb.gguf \
  --npu-cache /path/to/loyal-6gb-npu-tern \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --threads 7 --tmax 4096 --chat \
  -p "Solve x^2 - 5x + 6 = 0 and verify both roots." -n 128

# Low-RAM CPU-only + DFlash2 (0 MiB WBUF, 0.99 s load, 8.42* GeoMean)
./build/tripi-cli -m /path/to/loyal-6gb.gguf \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --threads 8 --tmax 4096 --chat \
  -p "Solve x^2 - 5x + 6 = 0 and verify both roots." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/loyal-6gb.gguf \
  --npu-cache /path/to/loyal-6gb-npu-tern \
  --drafter /path/to/Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --threads 7 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `f16` KV `128.0 MiB`, `tg64` diverse / `tg128` chat GeoMean) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg64` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU Jobs | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `loyal-6gb-cpu-plain` | `8x A720` CPU | `17.70` | `28.93 s` | `5.11` | `5.18` | `5.19 / 5.18 / 5.18` (`1.00`) | `0` | `7,873.1 + 0` |
| `loyal-6gb-cpu-spec` | CPU + DFlash2 | `17.53` | `29.21 s` | `5.80*` | `8.42*` | `7.21 / 8.04 / 10.29` (`2.60`) | `0` | `10,192.7 + 0` |
| `loyal-6gb-accel-plain` | 3-Way NPU | **`25.81`** | **`19.84 s`** | `5.11` | `5.17` | `5.17 / 5.17 / 5.17` (`1.00`) | `2,240` | `7,630.2 + 3,200.0` |
| `loyal-6gb-accel-spec` | 3-Way NPU + DFlash2 | `25.47` | `20.10 s` | **`5.81*`** | **`8.47*`** | **`6.93 / 8.56 / 10.23`** (`2.62`) | `2,240` | `9,672.7 + 3,200.0` |

## Model-Specific Notes & Gotchas

- **Lossless Hadamard folding & `.tpack` cache:** TriPi folds Loyal 6GB's `explicit-post` Hadamard signs into `TQ1_0 -> PQ2_0` trits on first open and caches the packed weights in `~/.cache/tripi/packs/`, cutting subsequent CPU opens to `~0.42 s`.
- **Shares the exact same `TNPU0002` binary as Bonsai 2.5:** Both models use `tripi_dense27b_tern_ff8192_attn8064_wo2304_hdmd1024.tnpu.gz` (`--tscale f16`).
- **No built-in MTP head:** Loyal 6GB strips `blk.64` to fit in `6.16 GB` on disk (`18.3%` smaller than [PrismML Bonsai 2.5 27B](bonsai-2.5-27b.md)). Pair it with `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` for **`8.47* tok/s`** GeoMean and **`10.23* tok/s`** on math (`tau_gm=2.62`).
- **Single-stream serving:** Dense-27B runs cleanly serialized at `B=1` in `tripi-server`.
