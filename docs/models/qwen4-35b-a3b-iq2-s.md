# Qwen4-35B-A3B (`GSQ-RCO-IQ2_S`)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | 2-shard GGUF `UD-IQ2_S` / `GSQ-RCO-IQ2_S` (`14.02 GB` primary shard) |
| **Architecture / Params** | `qwen4exp` (35B total / 3B active hybrid GDN + Full-Attn MoE + streaming PLE + built-in `blk.40` MTP head: 40 layers, `H=2048`, `FF=512`, `NE=256`, `TOPK=8`) |
| **RAM + NPU WBUF Footprint** | CPU plain: `10,334.6 MiB` (`10.09 GiB`) RSS; NPU+Spec (`split160`): `9,623.2 MiB` (`9.40 GiB`) RSS + `12,400.0 MiB` (`12.11 GiB`) WBUF (`24.07-26.47 MiB` `Q8_0` KV) |
| **NPU / Stream Prep** | Prebuilt `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split160.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode moe-q4m --split-e 160` |
| **Drafter / Vision / Tools / Streaming** | Built-in `blk.40` Auto-MTP + `--pld`, Qwen4 JSON/XML tool calling, vision (`--mmproj`), continuous batching (`--max-batch 4`) |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`77.66 tok/s`** (CPU plain, `76.04` NPU) / **`6.59 s`** (`6,592.53 ms`) / `13.37` plain, **`15.02* tok/s`** (`tg128`, NPU + Auto-MTP + PLD, `tau=2.40`) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0001`)

Keep both shards (`-00001-of-00002.gguf` and `-00002-of-00002.gguf`) in the same directory and pass shard 1 to TriPi:

```bash
./build/tripi-pack-npu \
  -m /path/to/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  -o /path/to/qwen4-35b-a3b-iq2s-npu160 --mode moe-q4m --split-e 160 --threads 8

gunzip -c tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split160.tnpu.gz \
  > /path/to/qwen4-35b-a3b-iq2s-npu160/tripi_moe.tnpu
```

### Recommended `tripi-cli`

```bash
# Direct-C NPU (split160) + Q8_0 KV + Hybrid MTP+PLD (15.02* tok/s)
./build/tripi-cli \
  -m /path/to/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-35b-a3b-iq2s-npu160 \
  --kv-type q8_0 --mtp --pld --threads 8 --tmax 8192 --chat \
  -p "Explain ARMv9 memory ordering." -n 128

# Low-RAM CPU-only + Hybrid MTP+PLD (10.1 GiB RSS, 0.24 s load)
./build/tripi-cli \
  -m /path/to/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  --kv-type q8_0 --mtp --pld --threads 8 --tmax 8192 --chat \
  -p "Explain ARMv9 memory ordering." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-35b-a3b-iq2s-npu160 \
  --kv-type q8_0 --mtp --pld --max-batch 4 --tmax 8192 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x A720`, `tmax=2048`, `Q8_0` KV, `64 MiB` resident PLE cache, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | NPU Jobs | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4-35b-iq2s-cpu-plain` | `8x A720` CPU | **`77.66`** | **`6.59 s`** | `13.37` | `1.00` | `0` | `243 ms` | `10,334.6 + 0` |
| `qwen4-35b-iq2s-accel-spec` | NPU (`split160`) + MTP + PLD | `76.04` | `6.73 s` | **`15.02*`** | `2.40` | `40` | `8,083 ms` | `9,623.2 + 12,400.0` |

## Model-Specific Notes & Gotchas

- **Choosing between the three Qwen4-35B-A3B quants:**
  - [**`UD-IQ4_NL`**](qwen4-35b-a3b-iq4-nl.md): Highest weight precision and fastest `pp512` (`95.19 tok/s`), `15.76 GiB` CPU RSS.
  - [**`GSQ-RCO-IQ3_XXS`**](qwen4-35b-a3b-iq3-xxs.md): Fastest speculative decode (`17.17* tok/s` CPU+PLD+MTP) and best accuracy-per-byte balance.
  - **`GSQ-RCO-IQ2_S` (this page):** Lowest disk and host RAM footprint (`10.09 GiB` CPU RSS, `9.40 GiB` RSS with NPU) and fastest plain CPU decode among the three (`13.37 tok/s`), leaving maximum headroom for large contexts or co-hosted services.
- **Built-in Auto-MTP (`blk.40`):** Auto-enables on greedy runs; combine `--mtp --pld` for `tau=2.40` (`15.02* tok/s`).
- **Q8_0 KV & tool calling:** Always pass `--kv-type q8_0`. `tripi-server` defaults to Qwen4 JSON tool-call format (or `chat_template_kwargs.tool_call_format: "xml"`).
- **Shared `qwen4exp` PLE & MTP hardening (`v1.12.0`–`v1.12.2`):** Shares the unified multi-slot PLE cache (`q4_ple_apply_multi`), synchronized multi-wave PLE `io_uring` + dynamic `O_DIRECT` bounce stride + chunked `MADV_POPULATE_READ` prewarm (`TRIPI_PLE_PREWARM_MODE=1`, explicit `--ple-cache-mb` respected), checked MTP error propagation, and batched completion-driven `tripi_stream_wait_ready()` waves when run with `--stream`.
