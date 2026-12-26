# Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | 2-shard GGUF `GSQ-RCO-IQ3_XXS` (`15.54 GB` primary shard) |
| **Architecture / Params** | `qwen4exp` (35B total / 3B active hybrid GDN + Full-Attn MoE + streaming PLE + built-in `blk.40` MTP head: 40 layers, `H=2048`, `FF=512`, `NE=256`, `TOPK=8`) |
| **RAM + NPU WBUF Footprint** | CPU plain: `11,003.3 MiB` (`10.75 GiB`) RSS; CPU+Spec: `11,763.1 MiB` (`11.49 GiB`) RSS + `0 MiB` WBUF; NPU plain: `9,310.9 MiB` (`-1.7 GiB` RSS vs CPU) + `13,600.0 MiB` WBUF (`24.07-26.48 MiB` `Q8_0` KV) |
| **NPU / Stream Prep** | Optional prebuilt `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split176.tnpu.gz` (or `split128`) from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode moe-q4m --split-e 176` |
| **Drafter / Vision / Tools / Streaming** | Built-in `blk.40` Auto-MTP + `--pld` (Hybrid PLD+MTP), Qwen4 JSON/XML tool calling, vision (`--mmproj`, `420.2 ms` ViT), continuous batching (`B=4` reaches `28.52 agg tok/s`), Cortex-A520 MongrelDB recall + L2 Repo-PLD |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | **`76.63 tok/s`** (CPU plain, `74.70` CPU+Spec, `58.16` NPU) / **`6.68 s`** (`6,681.59 ms`) / **`12.02 tok/s`** (CPU plain, `11.60*` NPU+MTP `tau=1.84`) |

## Optimal Setup & Commands

### Preparation

Keep both shards (`-00001-of-00002.gguf` and `-00002-of-00002.gguf`) in the same directory. CPU + Hybrid PLD+MTP delivers the fastest decode (`17.17* tok/s`) and `177 ms` load time with zero NPU WBUF.

Optional `TNPU0001` NPU pack (reduces host RSS by `1.6 GiB` and accelerates diverse-prompt prefill):

```bash
./build/tripi-pack-npu \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -o /path/to/qwen4-gsq-rco-npu --mode moe-q4m --split-e 176 --threads 8

gunzip -c tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split176.tnpu.gz \
  > /path/to/qwen4-gsq-rco-npu/tripi_moe.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 8x A720 CPU + Q8_0 KV + Hybrid PLD+MTP (17.17* tok/s, 11.3 GiB RSS, 0.18 s load)
./build/tripi-cli \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --kv-type q8_0 --mtp --pld --threads 8 --tmax 8192 --chat \
  -p "Write a concise C binary search function." -n 128

# Optional Direct-C NPU + Q8_0 KV + Hybrid PLD+MTP
./build/tripi-cli \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-gsq-rco-npu \
  --kv-type q8_0 --mtp --pld --threads 8 --tmax 8192 --chat \
  -p "Write a concise C binary search function." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --kv-type q8_0 --mtp --pld --max-batch 4 --tmax 8192 \
  --recall-dir ~/.cache/tripi/recall_db \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `8x A720`, `tmax=2048`, `Q8_0` KV, `64 MiB` resident PLE cache, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | NPU Jobs | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4-35b-rco-cpu-plain` | `8x A720` CPU | **`76.63`** | **`6.68 s`** | **`12.02`** | `1.00` | `0` | `359 ms` | `11,003.3 + 0` |
| `qwen4-35b-rco-cpu-spec` | CPU + Hybrid PLD+MTP | `74.70` | `6.85 s` | `11.35*` | `1.37` | `0` | `225 ms` | `11,763.1 + 0` |
| `qwen4-35b-rco-accel-plain` | Direct-C NPU | `58.16` | `8.80 s` | `11.81` | `1.00` | `40` | `12,113 ms` | `9,310.9 + 13,600.0` |
| `qwen4-35b-rco-accel-spec` | NPU + Hybrid PLD+MTP | `57.77` | `8.86 s` | `11.60*` | `1.84` | `40` | `7,489 ms` | `11,087.7 + 13,600.0` |
| `qwen4-35b-rco-gpu-shared-m1` | Opt-in GPU Shared-Exp `M=1` | `74.52` | `6.87 s` | `11.38` | `1.00` | `0` | `596 ms` | `11,086.0 + 0` |

## Model-Specific Notes & Gotchas

- **Choosing between the three Qwen4-35B-A3B quants:**
  - [**`UD-IQ4_NL`**](qwen4-35b-a3b-iq4-nl.md): Highest weight precision and fastest `pp512` (`95.19 tok/s`), `15.76 GiB` CPU RSS.
  - **`GSQ-RCO-IQ3_XXS` (this page):** Best decode throughput (`17.17* tok/s` CPU+PLD+MTP, `tau=2.95`) and balanced `11.54 GiB` RSS; best default Qwen4 quant for interactive coding and agent serving.
  - [**`GSQ-RCO-IQ2_S`**](qwen4-35b-a3b-iq2-s.md): Lowest RAM footprint (`10.33 GiB` CPU RSS) with `15.02* tok/s` NPU+MTP+PLD.
- **CPU+Spec beats NPU+Spec on `diverse_512`:** CPU Hybrid PLD+MTP reaches `17.17* tok/s` (`tau=2.95`) with `0.18 s` startup and zero NPU WBUF. Add `--recall-dir` for L2 Repo-PLD (`+11.0%` code mean, up to `15.82 tok/s` on repo-backed edits).
- **Q8_0 KV recommended:** `--kv-type q8_0` keeps 32K KV at `418.35 MiB` (`-50.2%` vs FP16, `KL 0.000011`).
- **Tool calling:** Defaults to Qwen4 JSON tool-call formatting in `tripi-server`; pass `chat_template_kwargs.tool_call_format: "xml"` if a client expects XML.
- **Forced-streamed & multi-slot PLE upgrades (`v1.12.0`–`v1.12.2`):** Multi-slot serving (`q4_ple_apply_multi`) shares the bounded PLE cache, deduplication, and batched `io_uring` ring with explicit error propagation. Default-ON `TRIPI_SPEC_GATE=1` lifts `qwen4-35b-rco-accel-spec` by **`+11.9%`** (`11.61 -> 12.99 tok/s`, beating plain `12.29`). Under forced NVMe streaming (`--stream --cache-gib 4 --prefetch-mode 4`, `-n 64`, `64/64` bit-exact vs `v1.11.4`), batched completion-driven `tripi_stream_wait_ready()` + exact prefetch-expiry accounting lifted warm plain decode by **`+3.4%`** (`6.26 -> 6.47 tok/s`) and warm MTP decode by **`+2.6%`** (`6.09 -> 6.25 tok/s`, `+11.6%` mean), while strictly opt-in lossy `TRIPI_MOE_PRUNE=singleton` reached **`6.84 tok/s`** (**`+7.6%`** vs `6.36 tok/s` warm baseline, default OFF for bit-exact decoding). In `v1.12.2`, cross-model `TRIPI_SPEC_ADAPTIVE_K=1` ABBA on `qwen4-35b-rco-cpu-spec` measured neutral (`12.56` vs `12.50 tok/s`, `-0.08%` median, `verdict=inconclusive`, zero regression on already-tuned MTP `k=3`), and live streamed MTP margin profiling (`TRIPI_MTP_CONF_PROF=1`, `64/64` bit-exact with `TRIPI_SPEC_MOE_MASK_MTP=0/1`) confirmed strong `2.8x–280x` margin separation (`d0 4.12/1.46`, `d1 5.63/0.02`, `d2 4.67/1.40`).
