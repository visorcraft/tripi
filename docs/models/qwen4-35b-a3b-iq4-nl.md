# Qwen4-35B-A3B (`UD-IQ4_NL`)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | 2-shard GGUF `UD-IQ4_NL` (`21.58 GB` primary shard / `33.1 GB` total with streaming PLE) |
| **Architecture / Params** | `qwen4exp` (35B total / 3B active hybrid GDN + Full-Attn MoE + streaming PLE + built-in `blk.40` MTP head: 40 layers, `H=2048`, `FF=512`, `NE=256`, `TOPK=8`) |
| **RAM + NPU WBUF Footprint** | CPU plain: `15,760.3 MiB` (`15.39 GiB`) RSS; NPU+Spec (`split112`): `15,177.2 MiB` (`14.82 GiB`) RSS + `8,800.0 MiB` (`8.59 GiB`) WBUF (`24.07-26.47 MiB` `Q8_0` KV) |
| **NPU / Stream Prep** | Prebuilt `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split112.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode moe-q4m --split-e 112` |
| **Drafter / Vision / Tools / Streaming** | Built-in `blk.40` Auto-MTP (`--mtp`, auto-enabled on greedy runs) + `--pld`, Qwen4 JSON (or XML) tool calling, vision (`--mmproj`, `420.2 ms` ViT @ `256x256`), continuous batching (`--max-batch 4`) |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | **`89.79 tok/s`** (CPU plain, `80.40` NPU) / **`5.70 s`** / **`12.05 tok/s`** plain, `12.03*` NPU+MTP+PLD |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0001`)

Keep both shards (`-00001-of-00002.gguf` and `-00002-of-00002.gguf`) in the same directory and pass shard 1 to TriPi. Use `--split-e 112` so RSS + WBUF (`23.4 GiB` combined) fits comfortably in 32 GB RAM:

```bash
./build/tripi-pack-npu \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  -o /path/to/qwen4-35b-a3b-iq4nl-npu112 --mode moe-q4m --split-e 112 --threads 8

gunzip -c tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split112.tnpu.gz \
  > /path/to/qwen4-35b-a3b-iq4nl-npu112/tripi_moe.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: Direct-C NPU (split112) + Q8_0 KV + Hybrid MTP+PLD (95.19 pp512, 13.96* tg128)
./build/tripi-cli \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-35b-a3b-iq4nl-npu112 \
  --kv-type q8_0 --mtp --pld --threads 8 --tmax 8192 --chat \
  -p "Write a C11 ring buffer." -n 128

# Low-RAM CPU-only + Hybrid MTP+PLD (0 MiB WBUF, 0.25 s load)
./build/tripi-cli \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --kv-type q8_0 --mtp --pld --threads 8 --tmax 8192 --chat \
  -p "Write a C11 ring buffer." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-35b-a3b-iq4nl-npu112 \
  --kv-type q8_0 --mtp --pld --max-batch 4 --tmax 8192 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `8x A720`, `tmax=2048`, `Q8_0` KV, `64 MiB` resident PLE cache, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | NPU Jobs | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4-35b-iq4nl-cpu-plain` | `8x A720` CPU | **`89.79`** | **`5.70 s`** | **`12.05`** | `1.00` | `0` | `287 ms` | `15,831.3 + 0` |
| `qwen4-35b-iq4nl-accel-spec` | NPU (`split112`) + MTP + PLD | `80.40` | `6.37 s` | `12.03*` | `1.08` | `40` | `5,865 ms` | `15,661.0 + 8,800.0` |

## Model-Specific Notes & Gotchas

- **Choosing between the three Qwen4-35B-A3B quants:**
  - **`UD-IQ4_NL` (this page):** Highest weight precision (`21.58 GB` active / `33.1 GB` total) and fastest `pp512` (`95.19 tok/s`), using `14.82 + 8.59 GiB` RAM+WBUF.
  - [**`GSQ-RCO-IQ3_XXS`**](qwen4-35b-a3b-iq3-xxs.md): Best overall decode speed (`17.17* tok/s` CPU+MTP+PLD) and `~4.2 GiB` lower RSS than `UD-IQ4_NL`.
  - [**`GSQ-RCO-IQ2_S`**](qwen4-35b-a3b-iq2-s.md): Smallest footprint (`10.09 GiB` CPU RSS, `9.40 + 12.11 GiB` NPU) with `15.02* tok/s` NPU+MTP+PLD.
- **Built-in Auto-MTP (`blk.40`):** Greedy `tripi-cli` and `tripi-server` runs auto-enable lossless MTP with zero extra drafter download; pass `--no-spec` to disable or `--mtp --pld` for hybrid PLD+MTP.
- **Streaming PLE table:** Qwen4 streams its per-layer embedding table from disk with a `64 MiB` resident PLE cache, keeping host RSS under `15.8 GiB` despite the `33.1 GB` 2-shard checkpoint.
- **Tool calling:** `tripi-server` uses Qwen4 JSON tool-call formatting by default (or `chat_template_kwargs.tool_call_format: "xml"` for XML).
- **Use `--split-e 112` on 32 GB boards:** Higher `--split-e` values (`160`/`176`) push combined RSS + WBUF too close to the 32 GB limit on `UD-IQ4_NL`.
- **Shared `qwen4exp` PLE & MTP hardening (`v1.12.0`–`v1.12.2`):** Shares the unified multi-slot PLE cache (`q4_ple_apply_multi`), synchronized multi-wave PLE `io_uring` + dynamic `O_DIRECT` bounce stride + chunked `MADV_POPULATE_READ` prewarm (`TRIPI_PLE_PREWARM_MODE=1`, explicit `--ple-cache-mb` respected), checked MTP error propagation, and batched completion-driven `tripi_stream_wait_ready()` waves when run with `--stream`.
