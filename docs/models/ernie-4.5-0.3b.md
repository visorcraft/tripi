# ERNIE-4.5-0.3B-PT

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q8_0` (`0.39 GB` on disk; `Q4_K_M` also supported) |
| **Architecture / Params** | `ernie4_5` (0.3B dense GQA, `6x Cortex-A720` optimal thread count) |
| **RAM + NPU WBUF Footprint** | `861.0 MiB` (`0.84 GiB`) RSS (`36.0 MiB` FP16 KV @ `tmax=2048`), `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | None (CPU-only `SMMLA` / `USMMLA` with zero-copy fused QKV and NEON RoPE) |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld` (or external drafter `Q4_K_M -> Q8_0`), no vision/tool-calling/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`921.88 tok/s`** / **`0.56 s`** (`555.39 ms`) / **`90.63 tok/s`** (`tg128`, CPU `6T`) |

## Optimal Setup & Commands

### Preparation

Download `ERNIE-4.5-0.3B-PT-Q8_0.gguf` (no NPU pack or `.tstream` file required).

### Recommended `tripi-cli`

```bash
./build/tripi-cli -m /path/to/ERNIE-4.5-0.3B-PT-Q8_0.gguf \
  --threads 6 --tmax 2048 --chat \
  -p "Explain cache locality on ARMv9 CPUs." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/ERNIE-4.5-0.3B-PT-Q8_0.gguf \
  --threads 6 --tmax 4096 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `tmax=2048`, `f16` KV, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Class | Threads | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ernie-4.5-0.3b-cpu-plain` | `cpu-plain` | `6` | **`921.88`** | **`0.56 s`** (`555.39 ms`) | **`90.63`** | `1.00` | `256 ms` | `861.0 + 0` |

## Model-Specific Notes & Gotchas

- **Use 6 threads (`--threads 6`), not 8:** At 0.3B parameters, each layer matvec is small enough that 8-thread barrier overhead slows decode down; 6 Cortex-A720 threads is the measured sweet spot (`921.88 pp512`, `90.63 tg128`).
- **KV cache type:** Keep default `f16` KV (`36.0 MiB` at `tmax=2048`); KV bandwidth is negligible at this size.
- **Fast cold start:** Loads from mmap GGUF in `256 ms` with `488.8 us` tokenization for 512 tokens, making it ideal as a lightweight local utility model or external drafter test target.
- **CPU-only by design:** No NPU bundle is needed because the full 0.3B model runs well above `90 tok/s` on Cortex-A720 NEON alone.
