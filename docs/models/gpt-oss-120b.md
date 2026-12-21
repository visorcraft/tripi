# gpt-oss-120b

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `MXFP4` (`63.39 GB` on disk, `GGML_TYPE_MXFP4 = 39`) + `.tstream` NVMe expert pack |
| **Architecture / Params** | `gpt-oss` (117B total / 5.1B active MoE: 36 layers, `128E top-4`, `2.07x` larger than 32 GB RAM) |
| **RAM + NPU WBUF Footprint** | `15,552.0 MiB` (`15.19 GiB`) RSS in `tripi-bench` (`--cache-gib 14.0`), up to `22.9 GiB` HWM with `18 GiB` cache; `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | Required `tripi-pack-stream` -> `.tstream` (`--align 4096`) for Cortex-A520 `io_uring + O_DIRECT` NVMe streaming |
| **Drafter / Vision / Tools / Streaming** | NVMe streaming (`--stream --tstream <file> --cache-gib 14 --io-backend 0 --prefetch-mode 2`), optional Eagle3 (`--eagle3-spec`, slower under NVMe I/O), no vision |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`12.58 tok/s`** (`13.01` best; `28.05` warmed 22.9 GiB study) / **`40.73 s`** / **`4.67 tok/s`** (`tg64`, `io_uring`, `pf2_markov`) |

## Optimal Setup & Commands

### Preparation (Pack `.tstream` for NVMe Streaming)

```bash
./build/tripi-pack-stream /path/to/gpt-oss-120b-MXFP4.gguf \
  -o /path/to/gpt-oss-120b_4k.tstream --align 4096
```

### Recommended `tripi-cli`

```bash
# Recommended: NVMe io_uring + O_DIRECT + Markov prefetch (mode 2), plain decode (4.67 tok/s)
./build/tripi-cli -m /path/to/gpt-oss-120b-MXFP4.gguf \
  --stream --tstream /path/to/gpt-oss-120b_4k.tstream \
  --cache-gib 14 --io-backend 0 --prefetch-mode 2 \
  --threads 8 --tmax 4096 --chat \
  -p "Explain how io_uring reduces syscall overhead for NVMe streaming." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/gpt-oss-120b-MXFP4.gguf \
  --stream --tstream /path/to/gpt-oss-120b_4k.tstream \
  --cache-gib 14 --io-backend 0 --prefetch-mode 2 \
  --threads 8 --tmax 4096 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x A720` + Cortex-A520 `io_uring` NVMe streaming, `tmax=2048`, `cache=14 GiB`, `prefetch_mode=2`, `tg64`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` Med / Best (tok/s) | Warm TTFT | `tg64` Med (tok/s) | `tau` | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-oss-120b-stream-plain` | NVMe `io_uring` (`pf2_markov`) | `12.58` / **`13.01`** | **`40.73 s`** | **`4.67`** | `1.00` | `1,979 ms` | `15,552.0 + 0` |
| `gpt-oss-120b-stream-spec` | NVMe + Eagle3 (`Q8_0`) | `7.15` / `7.22` | `71.74 s` | `1.52*` | `2.48` | `2,566 ms` | `15,417.1 + 0` |

## Model-Specific Notes & Gotchas

- **Use plain NVMe streaming, not Eagle3:** Under NVMe streaming (`~0.647 GB/tok` SSD reads), Eagle3 multi-token verification activates far more unique experts per step, saturating SSD I/O and dropping throughput from **`4.67 tok/s`** to `1.52* tok/s` (`pp512` `12.58 -> 7.15`).
- **Use `--prefetch-mode 2` (`pf2_markov`):** Best prefetch policy for `gpt-oss-120b` (`77.7%` cache hit rate, `62-65%` of sustained PCIe Gen4 x4 SSD ceiling). Increase `--cache-gib` up to `18.0` on a dedicated 32 GB board for `4.78-4.96 tok/s` decode and `28.05 tok/s` warmed `pp512` ([NVMe Streaming](../NVME_STREAMING.md)).
- **Do not use `mmap` fallback:** `io_uring + O_DIRECT` (`--io-backend 0`) delivers `9.39x` the `pp512` rate and `8.00x` the decode rate of `mmap_madvise` with `8.81 GiB` lower RSS.
- **Single-stream serving:** NVMe-streamed models run serialized at `B=1` in `tripi-server`.
- **Batched completion-driven waves, W10 cost gate & Eagle3 hardening (`v1.9.0`–`v1.12.2`):** W10 cost-aware streaming admission improved throughput by **`+1.2%`** while saving **`-759 MiB` RSS** with 100% exact parity. Streamed `M=1` execution uses `tripi_stream_wait_ready()` and lock-free `tripi_stream_expire_prefetch()` with exact prefetch-expiry accounting while preserving bit-exact ascending router-rank FP32 reduction. In `v1.12.2`, streamed Eagle3 is capped at `k <= 1` with exact callback timing and cooperative `yield_fn` (though plain `--prefetch-mode 2` remains optimal under NVMe streaming).
