# Streaming MoE experts from NVMe

[TriPi documentation](../README.md) · [Docs Index](README.md)

On a 32 GB CIX P1 system, TriPi ran models roughly 2x to 3x larger than memory by keeping frequently used experts in RAM and reading the rest from SSD. The largest file was 85.7 GB. The [experiment log](../bench/nvme_streaming_experiment_log.md) records the controlled comparisons and the reported ratios against 30.6 GiB usable RAM.

## Pack and run

The [repacker](../csrc/tripi_pack_stream.c) (`build/tripi-pack-stream`) leaves the GGUF intact. Allow disk space for a separate `.tstream` file. Keep both files available at runtime.

```bash
./build/tripi-pack-stream /path/to/model.gguf -o /path/to/model_4k.tstream --align 4096
./build/tripi-cli -m /path/to/model.gguf --stream --tstream /path/to/model_4k.tstream \
  --cache-gib 18 --io-backend 0 --prefetch-mode 4
```

The example sets an 18 GiB expert cache and enables Early-Router. Choose the budget after accounting for shared weights, KV and runtime buffers. The best prefetch mode depends on the model.

## How the cache works

Each expert occupies a contiguous 4 KiB-aligned extent containing gate, up and down weights. Prefill processes experts in waves to reuse loaded weights across tokens.

| Tier | Contents |
| :--- | :--- |
| A | Pinned dense and shared weights, routers and heads. |
| B | Prewarmed RAM cache with frequency and recency (LFU + LRU) eviction. |
| C | NVMe backing store with dedicated Cortex-A520 `io_uring + O_DIRECT` workers. |

In the [gpt-oss-120b backend comparison](../bench/gpt_oss_120b_backend_ab.json), direct I/O delivered 9.39x the `pp512` rate and 8.00x the decode rate of `mmap_madvise` with 8.81 GiB lower RSS.

### Correctness gate

ARMv9.2 `__crc32cd` checks data integrity. Under a 6 GiB cap, [forced Qwen4-35B-A3B streaming](../bench/qwen4_streaming_results.json) matched resident execution on 1,020/1,020 tokens with `max_abs_diff = 0.0`. The Top-1 column below compares against a different engine and measures a separate form of agreement.

## Results on the 32 GB board

Rates are tokens per second for 512-token prefill and generation. The stock baseline uses memory mapping.

| Target Model (>RAM on 32 GB CIX P1) | Size / RAM Ratio | Stock `llama.cpp` mmap (`pp512` / `tg`) | **`TriPi NVMe Stream`** (`pp512` / `tg`) | Speedup (`pp512` / `tg`) | Top-1 vs `llama.cpp` | Hit Rate / I/O Stall / Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`gpt-oss-120b`** (`MXFP4`, 117B / 5.1B active, 36L 128E top-4) | `63.4 GB` (`2.07x`) | `13.48 / 2.11` *(stock `--repack 1` OOMs. `pp4096 = 10.14`)* | **`28.05 / 4.78-4.96`** (`pp4096 = 23.75`) | **`2.08x / 2.26x`** | `45/48` (`93.8%`, `KL=0.124`) | `77.7%` hit (`pf2_markov`), `70.6%` stall, `0.647 GB/tok`, `22.9 GiB` HWM (`62-65%` of sustained SSD ceiling) |
| **`Qwen3.8-Flash-Next`** (`GSQ-RCO Q2_0`, 125B + 51.2B 3-gram PLE, 48L 512E top-10) | `66.4 GB` (`2.17x`) | `6.48 / 4.40` *(`pp4096` >600s timeout)* | **`20.16 / 7.50`** (`pp4096 = 18.62`) | **`3.11x / 1.71x`** | **`48/48` (`100.0%`, `KL=0.009`)** | `99.2%` expert hit (`pf2_stat_ple`), `100%` PLE hit, `0.6%` stall, `0.013 GB/tok`, `24.37 GiB` HWM |
| **`Qwen3-235B-A22B`** (`Q2_K`, 235B / 22B active, 94L 128E top-8) | `85.7 GB` (`2.80x`) | `2.93 / 0.84` (`27.55 GiB` RSS, `468k` faults) | **`6.12 / 1.96`** (`2.52` code, `pp4096 = 4.84`) | **`2.09x / 2.33x`** | `35/36` (`97.2%`, `KL=0.050`) | `94.7%` hit (`pf1_early_router`, `88.4%` P/R), `36.6%` stall, `21.60 GiB` HWM (`76%` of peak SSD ceiling) |

Archived runs cover [gpt-oss-120b](../bench/gpt_oss_120b_streaming_results.json), [Qwen3.8-Flash-Next](../bench/qwen38_flash_next_streaming_results.json) and [Qwen3-235B-A22B](../bench/qwen3_235b_a22b_streaming_results.json).

## Prefetching and SSD limits

[PCIe Gen4 x4 measurements](../bench/nvme_fio_phase0.json) reached 6.39 GB/s sequential and 6.16 GB/s random with 1M direct reads. Divide bandwidth by bytes read per token to estimate an I/O ceiling. Unused speculative reads count against that budget.

- **gpt-oss-120b** performed best with `pf2_markov`. At 0.647 GB/token the peak ceiling is 9.52 tok/s. Sustained A520 throughput of 4.96 GB/s lowers it to 7.67 tok/s.
- **Qwen3.8-Flash-Next** uses online PLE-trigram statistics (`pf2_stat_ple`) to predict next-layer experts. A bounded, exact two-way cache holds rows from the 51.2B 3-gram PLE table. Enabling 256 MiB raised decode from 6.95 to 7.50 tok/s (+7.9%). On [resident Qwen4](../bench/qwen4_resident_ple_cache_ab.json) this optional cache improved cold prefill by 2.36%.
- **Qwen3-235B-A22B** benefits from Early-Router (`pf1`), which predicts the next layer’s experts without history. At 2.392 GB/token the peak ceiling is 2.58 tok/s. Prefetch precision and recall both reached 88.4%.
- **Confidence-gated transition prefetch (`prefetch_mode=4`) & strict quarantine telemetry ([`bench/stream_prefetch_v2_results.json`](../bench/stream_prefetch_v2_results.json)):** `csrc/tripi_stream.c` enforces strict quarantine isolation (speculative prefetches never evict proven hot main-partition experts) and separates ready prefetch hits, in-flight prefetch hits, residual wait time, and wasted prefetch bytes. In a strictly isolated cold-store A/B on `Qwen3.5-35B-A3B` (`2.0 GiB` cache, `2,438/10,240` experts, `10%` quarantine, `bit_exact=true` across all modes), confidence-gated `prefetch_mode=4` (`min_prob=0.25`) reached **`7.057 tok/s`** (`+6.7%` vs `6.614 tok/s` off and `+7.7%` vs `6.552 tok/s` `mode1_early_router`), while `min_prob=0.50` reached **`6.875 tok/s`** (`+4.0%`) with **`4.20 GB`** NVMe read (`4.8%` less I/O than `4.41 GB` with prefetch off).
- **W10 Cost-Aware Prefetch & PLE Cache Admission (`v1.9.0`, `csrc/tripi_stream_policy.{h,c}`):** Evaluates conditional prefetch economics against real measured exposed I/O stall (bypassing during wide `n<=128` prefill and keeping exact route invariance). On `gpt-oss-120b` streaming, W10 improves throughput by **`+1.2%`** while saving **`759 MiB` RSS**. Explicit user `--ple-cache-mb <MiB>` overrides auto-rejection while preserving RAM and table-size safety ceilings (`TRIPI_PLE_CACHE_FORCE=0` restores strict auto gating).
- **W10 Background PLE Prewarm & Telemetry Hardening (`v1.10.0`, `csrc/tripi_stream.{h,c}`):** Wires `admit_prewarm` / `prewarm_rows` to a bounded background page-cache prewarm worker with `_Atomic int prewarm_stop` cancellation, page-aligned `madvise()`, `O(n log n)` deduplicated advisory chunk prefetch (`tripi_stream_ple_prefetch_chunk`, capped at 256 rows and skipped on `O_DIRECT`), `io_mu` serialization on direct-I/O bounce buffers, rolling stall window reset (`tripi_stream_reset_stall_window`), and read-only `-1.0` telemetry getters that preserve `pending_unacked_bytes` and measured `io_stall_frac`.
- **Scan-Resistant Prefill LFU & Dual-Size Hot/Cold MoE Arena (`v1.11.0`, `csrc/tripi_stream.{h,c}`):** Wide prefill waves (`bypass_cache == 1`) bypass decode LFU hit-counter inflation so one-off prefill scans cannot evict hot decode experts. For mixed-precision hot/cold expert packs, additive `tripi_stream_create_dual()` partitions the RAM cache into a hot slot pool and a compact cold slot pool (with automatic compact-to-hot fallback, staging spill on oversubscribed batches, and preserved `312`-byte `TriPiStreamStats` ABI). On forced-streamed `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`--stream --cache-gib 4 --mtp`), opt-in `TRIPI_MOE_PRUNE=singleton` lifted decode by **`+7.6%`** (`6.84` vs `6.36 tok/s` warm baseline, deterministic) while `TRIPI_SPEC_MOE_MASK=1` confirmed `100%` bit-exactness (`6.03 tok/s`, kept opt-in default OFF).
- **Batched Completion-Driven Waves, Synchronized PLE `io_uring` & Chunked `MADV_POPULATE_READ` (`v1.12.0`–`v1.12.2`, `csrc/tripi_stream.{h,c}`, `csrc/tripi_qwen4.inc`, `csrc/tripi_v2.c`, `csrc/tripi_gptoss.inc`):** `tripi_stream_wait_ready()` drains all currently ready missed experts in one mutex acquisition and dispatches them together in a single `v2_parallel()` pair (with compacted `active_ks` and adaptive `target_chunks` `8`/`6`/`4` in `q4_moe_m1_task` so zero jobs are skipped and all `8x A720` cores stay saturated), while preserving bit-exact ascending router-rank FP32 reduction. `tripi_stream_expire_prefetch()` uses a lock-free `pq_count_atomic` fast path, `cap_waiters`-gated `cv_done` wakeup, and rolls back `prefetch_issued`/`prefetch_requested_bytes` for unsubmitted expired items. Multi-wave (>64 row) PLE `io_uring` fetches lock `ps->io_mu` before checking `ps->ring_ready` (preventing concurrent teardown races), size `O_DIRECT` bounce slots dynamically via `slot_stride = align_up(rb + 4096, 4096)` with valid short-at-EOF handling, stop/join prewarm workers before reinit, and support cancellable chunked `MADV_POPULATE_READ` (`TRIPI_PLE_PREWARM_MODE=0/1/2`, `TRIPI_PLE_PREWARM_CHUNK_MB`, `EINVAL`/`ENOSYS` fallback, `O_DIRECT` skip; true cold-cache `drop_caches` mirrored `0,1,2,2,1,0` on `Qwen3.8-Flash-Next`: `MODE=1` `9,737.7 ms ±3 ms` cold prefill, `32/32` bit-exact across all 6 cold runs). Clean idle A-B-B-A (`v1.11.4` → `v1.12.1`, `64/64` bit-exact): `Qwen3.8-Flash-Next` warm `pf0` **`+18.0%`** (`1.96 -> 2.32 tok/s`), `pf4` **`+2.9%`**; `Qwen4-35B-A3B` warm plain `pf4` **`+3.4%`**, warm MTP `pf4` **`+2.6%`** (`+11.6%` mean).

## What failed

Co-activation permutation (`--perm`) disrupted sequential block ordering and cut decode by 11.6% (8.25 to 7.29 tok/s).

Lossless Mali-G720 rANS compression would need 15% savings to break even. Order-0 entropy savings were below 10% for all five formats tested (`IQ4_XS`, `Q4_K`, `Q5_K`, `MXFP4` and `Q2_0`).
