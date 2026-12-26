# LFM3-1.7B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `QAD-Q4_0` (`1.05 GB`, recommended) or `Q4_K_M` (`1.10 GB`) + optional `LFM3-1.7B-DFlash2-Q4_K_M.gguf` (`206 MB`) |
| **Architecture / Params** | `lfm3` (1.7B, 24 layers: 7-tap ShortConv + SWA/Full GQA + scalar `attn_gate`, `128K` vocab) |
| **RAM + NPU WBUF Footprint** | `QAD-Q4_0`: `1,167.0 MiB` plain / `2,111.0 MiB` + DFlash2; `Q4_K_M`: `2,169.0 MiB` plain / `3,110.0 MiB` + DFlash2 (`31.5 MiB` FP16 KV @ `tmax=2048`), `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | None (CPU-only `8x Cortex-A720` + DFlash2 `B=16` is optimal) |
| **Drafter / Vision / Tools / Streaming** | Official `LFM3-1.7B-DFlash2` (`B=16`, optimal `k=3`, 100% bit-exact greedy parity) + optional `--pld`; see [LFM3-VL-2B](lfm3-vl-2b.md) for vision |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | **`213.23 tok/s`** (`QAD-Q4_0`) / **`2.40 s`** / **`63.65* tok/s`** (`+83.6%` w/ DFlash2 `k=3`, `tau=3.63`; **`52.69*`** on `Q4_K_M`) |

## Optimal Setup & Commands

### Preparation

Download `LFM3-1.7B-QAD-Q4_0.gguf` (preferred over `Q4_K_M` for higher speed and half the RSS) or `LFM3-1.7B-Q4_K_M.gguf`, plus the official `LFM3-1.7B-DFlash2-Q4_K_M.gguf` (`B=16` block-diffusion drafter) for nearly `2×` lossless speculative decode speed. No NPU pack is required.

### Recommended `tripi-cli`

```bash
./build/tripi-cli -m /path/to/LFM3-1.7B-QAD-Q4_0.gguf \
  --drafter /path/to/LFM3-1.7B-DFlash2-Q4_K_M.gguf \
  --threads 8 --tmax 2048 --chat \
  -p "Explain ShortConv layers in hybrid language models." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/LFM3-1.7B-QAD-Q4_0.gguf \
  --drafter /path/to/LFM3-1.7B-DFlash2-Q4_K_M.gguf \
  --threads 8 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `8x A720`, `tmax=2048`, `f16` KV `31.5 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Quant / Mode | `pp512` (tok/s) | Warm TTFT | `tg128` (`diverse_512`) | `tau` | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `lfm3-1.7b-qad-cpu-plain` | `QAD-Q4_0` plain | **`213.23`** | **`2.40 s`** | `34.66` | `1.00` | `1,167.6 + 0` |
| `lfm3-1.7b-qad-cpu-spec` | `QAD-Q4_0` + DFlash2 (`k=3`) | `211.76` | `2.42 s` | **`63.65*`** (**`+83.6%`**) | **`3.63`** | `2,122.2 + 0` |
| `lfm3-1.7b-q4km-cpu-plain` | `Q4_K_M` plain | `195.08` | `2.62 s` | `31.70` | `1.00` | `2,171.7 + 0` |
| `lfm3-1.7b-q4km-cpu-spec` | `Q4_K_M` + DFlash2 (`k=3`) | `198.12` | `2.58 s` | **`52.69*`** (**`+66.2%`**) | **`3.02`** | `3,114.9 + 0` |

## Model-Specific Notes & Gotchas

- **DFlash2 `B=16` Full-Block Speculative Decoding:** TriPi's native ARMv9.2 USMMLA DFlash2 engine supports full `B=16` block-diffusion drafting (2× 8-row tiles) while auto-selecting `k=3` (`M=4` verification) on dense models. Preserving full 16-token noncausal block attention inside the drafter yields `tau=3.63` and **`67.86* tok/s`** (`+90.4%`, `1.90×` speedup) on `QAD-Q4_0` with **36/36 bit-exact greedy parity** across prose, code, math, and raw prompts (`k=3, 7, 9, 15`).
- **Prefer `QAD-Q4_0` over `Q4_K_M`:** `QAD-Q4_0` is `+14.3%` faster on `pp512`, `+22.1%` faster on speculative `tg128` (`67.86*` vs `55.57* tok/s`), and uses ~`1 GiB` less RSS (`1,167` vs `2,169 MiB` plain) because `Q4_0` maps directly to compact ARMv9.2 dot-product layouts.
- **Why CPU-only wins:** With a `128K` vocabulary and 1.7B parameters, `8x Cortex-A720` saturates memory bandwidth cleanly with `0.11 s` cold load time, avoiding GPU head and NPU setup overhead.
- **Tiny KV footprint:** Hybrid 7-tap ShortConv + SWA/Full GQA keeps KV at `31.5 MiB` (`f16`) at `tmax=2048`.
