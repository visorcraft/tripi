# LFM2-8B-A1B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`5.04 GB` on disk; prepacked `.tpack` cache for `87 ms` warm loads) |
| **Architecture / Params** | `lfm2moe` (8B total / 1B active MoE + ShortConv hybrid) |
| **RAM + NPU WBUF Footprint** | `9,815.9 MiB` (`9.59 GiB`) RSS (`24.0 MiB` FP16 KV @ `tmax=2048`), `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | None (CPU-only `8x Cortex-A720` with prepacked `Q4_g32`/`Q8_i8mm4` + LPT) |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld` (`1.10x-2.34x` lossless on repetitive/edit prompts), continuous batching (`--max-batch 4`), no vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`152.82 tok/s`** warm (`141.49` med) / **`3.35 s`** warm (`3.64 s` med) / **`35.93 tok/s`** warm (`30.88` med, `tg128`) |

## Optimal Setup & Commands

### Preparation

Download `LFM2-8B-A1B-Q4_K_M.gguf`. On first run, TriPi writes a persistent `.tpack` weight cache under `~/.cache/tripi/packs/`, cutting subsequent loads to `~87 ms`.

### Recommended `tripi-cli`

```bash
./build/tripi-cli -m /path/to/LFM2-8B-A1B-Q4_K_M.gguf \
  --threads 8 --tmax 4096 --pld --chat \
  -p "Write a C11 ring buffer with power-of-two capacity." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/LFM2-8B-A1B-Q4_K_M.gguf \
  --threads 8 --tmax 8192 --max-batch 4 --pld \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x A720`, `tmax=2048`, `f16` KV `24.0 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Class | `pp512` Med / Best (tok/s) | Warm TTFT | `tg128` Med / Best (tok/s) | `tau` | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lfm2-8b-a1b-cpu-plain` | `cpu-plain` | `141.49` / **`152.82`** | `3.64 s` (`3.35 s` warm) | `30.88` / **`35.93`** | `1.00` | `87 ms` | `9,815.9 + 0` |

## Model-Specific Notes & Gotchas

- **Cold vs warm page-cache variance:** In `bench/scoreboard.json` (`runs=2`), run 1 hit cold page cache (`tg_min=25.83 tok/s`), while warm run 2 hit **`35.93 tok/s`** and **`152.82 tok/s` `pp512`**. Steady-state serving matches the warm run.
- **CPU-only architecture:** `lfm2moe` is not a `TNPU0001` NPU target; its `1B` active parameters and ShortConv layers run fastest on `8x Cortex-A720` with packed `v2_moe_sm_task` kernels.
- **Adaptive PLD:** Adding `--pld` gives `1.10x-2.34x` lossless speedup on code editing and structured outputs with automatic backoff on open-ended prose.
- **Tiny KV footprint:** ShortConv layers require no KV cache, keeping total KV at just `24.0 MiB` (`f16`) at `tmax=2048`.
- **W2 runtime placement probing & R8 neutrality (`v1.9.0`–`v1.10.0`):** Verified live with `--placement-autotune` (`TRIPI_PLACEMENT_AUTOTUNE=1`, `src=probe` -> v2 cache `src=cache` hit -> `STATIC` override cleanly ignores cache) and R8 runtime consolidation neutrality (`+1.1%` prefill / `+0.8%` decode).
