# Qwen3.8-Flash-Next

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | 2-shard GGUF `GSQ-RCO-Q2_0` (`37.62 GB` primary shard / `66.4 GB` total with 51.2B 3-gram PLE) + `.tstream` NVMe expert pack |
| **Architecture / Params** | `qwen4exp` (125B + 51.2B 3-gram PLE MoE: 48 layers, `512E top-10`, `2.17x` larger than 32 GB RAM) |
| **RAM + NPU WBUF Footprint** | `5,662.2 MiB` (`5.53 GiB`) RSS in `tripi-bench` (`--cache-gib 14.0`, `28.88 MiB` `Q8_0` KV), up to `24.37 GiB` HWM with full cache warmup; `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | Required `tripi-pack-stream` -> `.tstream` (`--align 4096`) for Cortex-A520 `io_uring + O_DIRECT` NVMe streaming |
| **Drafter / Vision / Tools / Streaming** | NVMe streaming (`--stream --tstream <file> --cache-gib 14 --io-backend 0 --prefetch-mode 4`), `64-256 MiB` resident PLE cache, Qwen3.5/Qwen3.8 XML tool calling & chat template (auto-detected from GGUF metadata) |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`15.02 tok/s`** (`16.65` best; `20.16` in warmed 24 GiB streaming study) / **`34.51 s`** / **`7.33 tok/s`** (`tg64`, `io_uring`, `-15.6%` p99; `7.50` warmed) |

## Optimal Setup & Commands

### Preparation (Pack `.tstream` for NVMe Streaming)

Keep both GGUF shards in the same directory and pack routed experts once into a 4 KiB-aligned `.tstream` file (uses `<256 MiB` RAM):

```bash
./build/tripi-pack-stream \
  /path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
  -o /path/to/qwen38-flash-next_4k.tstream --align 4096
```

### Recommended `tripi-cli`

```bash
./build/tripi-cli \
  -m /path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
  --stream --tstream /path/to/qwen38-flash-next_4k.tstream \
  --cache-gib 14 --io-backend 0 --prefetch-mode 4 \
  --kv-type q8_0 --threads 8 --tmax 4096 --chat \
  -p "Explain memory ordering in ARMv9." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server \
  -m /path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
  --stream --tstream /path/to/qwen38-flash-next_4k.tstream \
  --cache-gib 14 --io-backend 0 --prefetch-mode 4 \
  --kv-type q8_0 --threads 8 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x A720` + Cortex-A520 `io_uring` NVMe streaming, `tmax=2048`, `Q8_0` KV `28.88 MiB`, `cache=14 GiB`, `prefetch_mode=4`, `64 MiB` PLE cache, `tg64`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` Med / Best (tok/s) | Warm TTFT | `tg64` Med (tok/s) | `tau` | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.8-flash-stream-plain` | NVMe `io_uring` (`mode=4`) | `15.02` / **`16.65`** | **`34.51 s`** | **`7.33`** | `1.00` | `415 ms` | `5,662.2 + 0` |

## Model-Specific Notes & Gotchas

- **Keep both GGUF and `.tstream` on fast NVMe:** `tripi-pack-stream` leaves the original GGUF intact for pinned dense/shared weights, routers, and heads while streaming routed experts from the 4 KiB-aligned `.tstream` file via `io_uring + O_DIRECT` with ARMv9.2 `__crc32cd` verification.
- **Prefetch mode & PLE cache:** `--prefetch-mode 4` uses confidence-gated transition prefetch with strict quarantine isolation (`-15.6%` p99 latency). With a 256 MiB PLE cache and warm expert cache (`~24 GiB` HWM), decode reaches `7.50 tok/s` (`99.2%` expert hit rate, `100%` PLE hit rate, `0.6%` I/O stall; see [NVMe Streaming](../NVME_STREAMING.md)).
- **Always pass `--kv-type q8_0`:** Keeps KV at `28.88 MiB` at `tmax=2048`, preserving RAM budget for the expert cache.
- **Single-stream serving:** NVMe-streamed models run serialized at `B=1` in `tripi-server`.
- **Chat template auto-detection (`arch=qwen4exp`):** Although `Qwen3.8-Flash-Next` shares `general.architecture = "qwen4exp"` with `Qwen4-35B-A3B`, TriPi automatically inspects the GGUF `tokenizer.chat_template` metadata and selects the `qwen35` chat/XML-tool template (`<think>\n\n</think>\n\n` with no `Reasoning effort is set to off.` system injection). You can still override it explicitly with `--template <name>` in both `tripi-cli` and `tripi-server`.
- **Async I/O pipeline, batched completion-driven waves & cold PLE prewarm (`v1.12.0`–`v1.12.2`):** Uses synchronized multi-wave `io_uring` PLE fetches, dynamic `O_DIRECT` bounce-slot strides, batched completion-driven `tripi_stream_wait_ready()` expert waves with compacted `active_ks` and adaptive `target_chunks` (`8`/`6`/`4` across all `8x A720` cores), and lock-free `tripi_stream_expire_prefetch()` with exact `prefetch_issued`/`prefetch_requested_bytes` rollback. In clean idle paired A-B-B-A verification (`--stream --cache-gib 14`, `-n 64`, `64/64` bit-exact), `v1.12.1` improved warm `pf0` decode by **`+18.0%`** (`1.96 -> 2.32 tok/s`, prefill `+1.0%`) and `pf4` decode by **`+2.9%`** (`1.47 -> 1.51 tok/s`) vs `v1.11.4`. In `v1.12.2` true cold-cache (`drop_caches` before every run, mirrored `0,1,2,2,1,0`, `--ple-cache-mb 64`), chunked `MADV_POPULATE_READ` (`TRIPI_PLE_PREWARM_MODE=1`, default) measured `427.7 ms` load and **`9,737.7 ms ±3 ms`** cold prefill (`MODE=2` `9,776.3 ms`, **`32/32` bit-exact** across all 6 cold runs).
