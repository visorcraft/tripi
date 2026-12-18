# pixelLM-10M

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | SafeTensors (`model.safetensors` + `config.json`), runtime `Q8_0` (`--pixel-quant q8`, recommended) or `BF16` (`--pixel-quant bf16`); no GGUF conversion required |
| **Architecture / Params** | `pixellm` (10.30M tokenizer-free UTF-8 byte-level looped Video-DiT x PixelOmni, 768-byte max context) |
| **RAM + NPU WBUF Footprint** | `38.2 MiB` RSS (`Q8_0` `B=1`), `38.6 MiB` RSS (`Q8_0` `B=8`), `28.3 MiB` RSS (`BF16`), `5.26 MiB` KV per stream, `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | None (L3-resident `8x Cortex-A720` NEON beats GPU/NPU dispatch latency across `B=1..64`) |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld` (helps repetitive loops; falls back on non-repetitive prose), continuous batching (`--max-batch 8`), no vision/tool-calling/NVMe streaming |
| **Best Verified `pp` / Warm TTFT / `tg`** | `4,725.56 B/s` (`pp6`, `14.9 KB/s` `pp512`) / `1.27 ms` / **`7,407.60 B/s`** (`1,851.9 tok-eq/s`, `B=1`) and **`17,883.89 agg B/s`** (`4,471.0 tok-eq/s`, `B=8`) |

## Optimal Setup & Commands

### Preparation

No packing or GGUF conversion is needed. Place `model.safetensors` and `config.json` in a model directory (e.g., `/path/to/pixellm-10m/`).

### Recommended `tripi-cli`

```bash
# Peak single-stream Q8_0 SDOT (~7,408 B/s, 38 MiB RSS)
./build/tripi-cli -m /path/to/pixellm-10m --pixel-quant q8 \
  -p "Hello world" -n 120 --temp 0

# Strict BF16 reference parity mode (28 MiB RSS)
./build/tripi-cli -m /path/to/pixellm-10m/model.safetensors --pixel-quant bf16 \
  -p "Hello world" -n 120 --temp 0
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/pixellm-10m \
  --pixel-quant q8 --max-batch 8 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x A720`, `768`-byte max context, `tg120`) from [`bench/scoreboard.json`](../../bench/scoreboard.json). Rates for `pixelLM-10M` are in **bytes/s** (`~4 B/tok` for token-equivalent throughput).

| Target | Class | `pp` (B/s) | Warm TTFT | `tg120` Med (B/s) | `tau` | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pixellm-10m-bf16` | `cpu-bf16` | `3,239.40` | `1.86 ms` | `4,915.80` | `5.50` | `22 ms` | `28.3 + 0` |
| `pixellm-10m-q8` | `cpu-plain` | `4,725.56` | `1.27 ms` | **`7,407.60`** | `5.71` | `32 ms` | `38.2 + 0` |
| `pixellm-10m-q8-pld` | `cpu-spec` | `4,992.50` | `1.21 ms` | `5,787.38` | `3.87` | `32 ms` | `40.2 + 0` |
| `pixellm-10m-q8-batch8` | `cpu-batch8` | `4,747.04` | `1.26 ms` | **`17,883.89`** | `8.00` | `47 ms` | `38.6 + 0` |

## Model-Specific Notes & Gotchas

- **Why CPU-only is optimal:** Active `Q8_0` weights (`~7.4 MiB`) and BF16 KV fit entirely inside CIX P1's `12 MiB` shared L3 cache. Mali-G720 dispatch overhead (`~2.42 ms/patch`) and `/dev/aipu` submit latency exceed the entire `0.80 ms/patch` A720 latency, so keeping the model on `8x A720` wins across `B=1..64` while leaving GPU and NPU idle.
- **Tokenizer-free UTF-8 bytes:** Prompts and outputs operate directly on raw UTF-8 bytes (including empty prompts `-p ""`, multilingual text, emoji, and embedded `0x00`), with a fixed `768`-byte maximum context (`5.26 MiB` KV per stream).
- **PLD trade-off:** `--pld` lifts repetitive byte loops (e.g., katakana loops up to `7,501 B/s`), but adds slight overhead on non-repetitive prose (`5,787.38 B/s` vs `7,407.60 B/s` plain). Leave `--pld` off for general generation.
- **Continuous batching:** `tripi-server --max-batch 8` uses `Q8_0` I8MM batched kernels to scale aggregate decode to `17,883.89 B/s` with virtually unchanged RSS (`38.6 MiB`).
