# SmallThinker-21B-A3B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q3_K_S` (`9.43 GB` on disk; prepacked `.tpack` cache for `212 ms` warm loads) |
| **Architecture / Params** | `smallthinker` (21B total / 3B active MoE with early pre-attention routing) |
| **RAM + NPU WBUF Footprint** | `9,494.3 MiB` (`9.27 GiB`) RSS (`208.0 MiB` FP16 KV @ `tmax=2048`), `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | None (CPU-only `8x Cortex-A720` compact 4-row `Q3K_FAST` + LPT + L2 prefetch) |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld`, continuous batching (`--max-batch 4`), no NPU/vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | **`73.90 tok/s`** (`8x A720`) / **`6.93 s`** (`6,928.32 ms`) / **`15.98 tok/s`** (`tg128`) |

## Optimal Setup & Commands

### Preparation

Download `SmallThinker-21B-A3B-Instruct.Q3_K_S.gguf`. On first run, TriPi builds a compact 4-row `Q3K_FAST` `.tpack` weight cache (`+5.45%` RAM, bit-exact), cutting subsequent loads to `~212 ms`.

### Recommended `tripi-cli`

```bash
./build/tripi-cli -m /path/to/SmallThinker-21B-A3B-Instruct.Q3_K_S.gguf \
  --threads 8 --tmax 4096 --chat \
  -p "Explain how early pre-attention routing hides MoE latency." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/SmallThinker-21B-A3B-Instruct.Q3_K_S.gguf \
  --threads 8 --tmax 8192 --kv-type q8_0 --max-batch 4 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `8x A720`, `tmax=2048`, `f16` KV `208.0 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Class | Threads | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smallthinker-21b-cpu-plain` | `cpu-plain` | `8` | **`73.90`** | **`6.93 s`** | **`15.98`** | `1.00` | `240 ms` | `9,449.2 + 0` |

## Model-Specific Notes & Gotchas

- **CPU-only `Q3K_FAST` kernel:** `smallthinker` is not a `TNPU0001` NPU target; TriPi's bit-exact compact 4-row `Q3K_FAST` kernel with early pre-attention routing and L2 prefetch delivers `78.03 pp512` (`4.73x` stock `llama.cpp`) and `16.58 tg128` on `8x A720`.
- **KV cache sizing:** `f16` KV takes `208.0 MiB` at `tmax=2048` (`~832 MiB` at `8192`); pass `--kv-type q8_0` when serving long contexts or batched streams.
- **No external drafter required:** Pair with `--pld` for structured/code-editing prompts; leave plain for general reasoning.
