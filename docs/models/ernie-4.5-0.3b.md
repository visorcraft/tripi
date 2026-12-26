# ERNIE-4.5-0.3B-PT

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q8_0` (`0.39 GB` on disk; `Q4_K_M` also supported) |
| **Architecture / Params** | `ernie4_5` (0.3B dense GQA, `6x Cortex-A720` optimal thread count) |
| **RAM + NPU WBUF Footprint** | Inference: `887.4 MiB` (`0.87 GiB`) RSS (`36.0 MiB` FP16 KV @ `tmax=2048`), `0 MiB` NPU WBUF; Offline LoRA Train (`r=8`): `426.8 MiB` RSS (`37.8 MiB` working RAM) |
| **NPU / Stream Prep** | None (CPU-only `SMMLA` / `USMMLA` with zero-copy fused QKV and NEON RoPE) |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld` (or external drafter `Q4_K_M -> Q8_0`), offline frozen-backbone LoRA trainer (`build/tripi-lora-train`), no vision/tool-calling/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`862.73 tok/s`** / **`0.59 s`** (`593.46 ms`) / **`88.76 tok/s`** (`tg128`, CPU `6T`, `runs=3`); LoRA Train (`seq=58, r=8`): **`7,159.76 ms/step`** (`8.10 tok/s`, loss `5.1974 -> 4.8181`) |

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

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `runs=3`, `tmax=2048`, `f16` KV, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Class | Threads | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ernie-4.5-0.3b-cpu-plain` | `cpu-plain` | `6` | **`862.73`** | **`0.59 s`** (`593.46 ms`) | **`88.76`** | `1.00` | `183 ms` | `887.4 + 0` |

Offline frozen-backbone LoRA training (`build/tripi-lora-train`, `runs=3`, `warmup_runs=1`, `seq_len=58`, `r=8`, `626,688` trainable params):

| Target | Class | Threads | Load (ms) | Step Med (ms) | Throughput (tok/s) | Loss (`first -> last`) | Working / Peak HWM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `ernie-0.3b-lora-train` | `cpu-lora-train` | `6` | `33.54` | **`7,159.76`** | **`8.10`** | `5.1974 -> 4.8181` | `37.8 / 426.8` |

## Model-Specific Notes & Gotchas

- **Use 6 threads (`--threads 6`), not 8:** At 0.3B parameters, each layer matvec is small enough that 8-thread barrier overhead slows decode down; 6 Cortex-A720 threads is the measured sweet spot (`862.73 pp512`, `88.76 tg128`).
- **Real offline LoRA training (`tripi-lora-train`):** Verified live on CIX P1 (`r=8`, 8 steps in `39.94 s`, `0.399 GiB` peak `VmHWM`, `0 kB` swap, held-out val NLL `5.2505 -> 2.2795`, PEFT reload via `tripi-cli --lora`).
- **KV cache type:** Keep default `f16` KV (`36.0 MiB` at `tmax=2048`); KV bandwidth is negligible at this size.
- **Fast cold start:** Loads from mmap GGUF in `183 ms`, making it ideal as a lightweight local utility model, external drafter test target, or LoRA training smoke model.
- **CPU-only by design:** No NPU bundle is needed because the full 0.3B model runs near `89 tok/s` on Cortex-A720 NEON alone.
