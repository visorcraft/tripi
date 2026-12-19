# LFM3-1.7B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `QAD-Q4_0` (`1.05 GB`, recommended) or `Q4_K_M` (`1.10 GB`) |
| **Architecture / Params** | `lfm3` (1.7B, 24 layers: 7-tap ShortConv + SWA/Full GQA + scalar `attn_gate`, `65K` vocab) |
| **RAM + NPU WBUF Footprint** | `QAD-Q4_0`: `1,154.0 MiB` (`1.13 GiB`) RSS; `Q4_K_M`: `2,156.7 MiB` (`2.11 GiB`) RSS (`31.5 MiB` FP16 KV @ `tmax=2048`), `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | None (CPU-only `8x Cortex-A720` is optimal) |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld`, no NPU/GPU offload needed, no vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`239.15 tok/s`** (`QAD-Q4_0`) / **`2.14 s`** (`2,140.94 ms`) / **`36.39 tok/s`** GeoMean (`33.50` `Q4_K_M`) |

## Optimal Setup & Commands

### Preparation

Download `LFM3-1.7B-QAD-Q4_0.gguf` (preferred over `Q4_K_M` for higher speed and half the RSS) or `LFM3-1.7B-Q4_K_M.gguf`. No NPU pack is required.

### Recommended `tripi-cli`

```bash
./build/tripi-cli -m /path/to/LFM3-1.7B-QAD-Q4_0.gguf \
  --threads 8 --tmax 2048 --chat \
  -p "Explain ShortConv layers in hybrid language models." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/LFM3-1.7B-QAD-Q4_0.gguf \
  --threads 8 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x A720`, `tmax=2048`, `f16` KV `31.5 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Quant | `pp512` (tok/s) | Warm TTFT | `tg128` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lfm3-1.7b-qad-cpu-plain` | `QAD-Q4_0` | **`239.15`** | **`2.14 s`** | **`35.93`** | **`36.39`** | `36.38 / 36.43 / 36.35` | `109 ms` | `1,154.0 + 0` |
| `lfm3-1.7b-q4km-cpu-plain` | `Q4_K_M` | `209.77` | `2.44 s` | `33.09` | `33.50` | `33.56 / 33.47 / 33.46` | `123 ms` | `2,156.7 + 0` |

## Model-Specific Notes & Gotchas

- **Prefer `QAD-Q4_0` over `Q4_K_M`:** `QAD-Q4_0` is `+14.0%` faster on `pp512` (`239.15` vs `209.77 tok/s`), `+8.6%` faster on `tg128` GeoMean (`36.39` vs `33.50 tok/s`), and uses nearly `1 GiB` less RSS (`1,154 MiB` vs `2,157 MiB`) because `Q4_0` maps directly to compact ARMv9.2 dot-product layouts.
- **Why CPU-only wins:** With a compact `65K` vocabulary and 1.7B parameters, `8x Cortex-A720` saturates memory bandwidth cleanly with `0.11 s` cold load time, avoiding GPU head and NPU setup overhead.
- **Tiny KV footprint:** Hybrid 7-tap ShortConv + SWA/Full GQA keeps KV at `31.5 MiB` (`f16`) at `tmax=2048`.
