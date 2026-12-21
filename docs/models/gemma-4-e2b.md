# Gemma 4 E2B-it

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q8_0` (`4.97 GB` source) packed to 3 NPU tiers: `fast` (`gemma4-q4t --gsq-clip`, 4.125 bpw), `balanced` (`gemma4-rco`, 4.6 bpw), `lossless` (`gemma4-q8`, Q8_0) |
| **Architecture / Params** | `gemma4` (35 layers, `H=1536`, `FF=6144-12288`, `PLE=256`, `V=262144`, bounded global KV) |
| **RAM + NPU WBUF Footprint** | `fast`: `1,032.6 + 1,256.0 MiB` (`1,285.8 + 1,256.0 MiB` w/ DSpark); `balanced`: `1,107.6 + 1,374.0 MiB`; `lossless`: `1,751.3 + 2,448.0 MiB` (`19.12 MiB` bounded FP16 KV) |
| **NPU / Stream Prep** | Local `tripi-pack-npu` + `tripi-build-tnpu --mode gemma4 --split` (`TNPU0003`; requires `libaiputoolchain.so` and `build/libtripi_cix.so`) |
| **Drafter / Vision / Tools / Streaming** | DSpark (`gemma-4-E2B-it-dspark-Q8_0.gguf`, auto `k=3`), vision (`--mmproj mmproj-gemma-4-E2B-it-BF16.gguf` + `--image`/`--video --vpu`), Cortex-A520 MongrelDB 128K recall |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`656.45 tok/s`** (`fast` plain) / **`0.78 s`** (`779.96 ms`) / **`42.47* tok/s`** (`fast` + DSpark, `38.07*` balanced, `28.29*` lossless) |

## Optimal Setup & Commands

### Preparation (Pack + Build `TNPU0003`)

Gemma 4 E2B embeds its small 1D norm/scale vectors inside `tripi_gemma4_split.tnpu`, so build the `TNPU0003` bundle locally against your GGUF:

```bash
# Fast tier (4.125 bpw q4t + GSQ clip, highest speed)
./build/tripi-pack-npu -m /path/to/gemma-4-E2B-it-Q8_0.gguf \
  -o /path/to/gemma4-e2b-npu-q4t --mode gemma4-q4t --gsq-clip
./build/tripi-build-tnpu --mode gemma4 --cache /path/to/gemma4-e2b-npu-q4t --split

# Balanced tier (mixed-precision RCO recipe from recipes/rco_v*.json)
./build/tripi-pack-npu -m /path/to/gemma-4-E2B-it-Q8_0.gguf \
  -o /path/to/gemma4-e2b-npu-rco --mode gemma4-rco --recipe recipes/rco_v5.json
./build/tripi-build-tnpu --mode gemma4 --cache /path/to/gemma4-e2b-npu-rco --split

# Lossless tier (Q8_0, KL=0.000)
./build/tripi-pack-npu -m /path/to/gemma-4-E2B-it-Q8_0.gguf \
  -o /path/to/gemma4-e2b-npu-q8 --mode gemma4-q8
./build/tripi-build-tnpu --mode gemma4 --cache /path/to/gemma4-e2b-npu-q8 --split
```

### Recommended `tripi-cli`

```bash
# Fast tier with 4-Complex NPU + Mali-G720 GPU Head + DSpark (42.47* tok/s)
./build/tripi-cli -m /path/to/gemma-4-E2B-it-Q8_0.gguf \
  --npu-cache /path/to/gemma4-e2b-npu-q4t \
  --drafter /path/to/gemma-4-E2B-it-dspark-Q8_0.gguf \
  --threads 7 --tmax 4096 --chat \
  -p "Explain bounded KV caches in 3 bullet points." -n 128

# Multimodal still-image or Linlon VPU hardware video VQA
./build/tripi-cli -m /path/to/gemma-4-E2B-it-Q8_0.gguf \
  --mmproj /path/to/mmproj-gemma-4-E2B-it-BF16.gguf \
  --image /path/to/frame.png --chat -p "Describe this image." -n 64
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/gemma-4-E2B-it-Q8_0.gguf \
  --npu-cache /path/to/gemma4-e2b-npu-q4t \
  --drafter /path/to/gemma-4-E2B-it-dspark-Q8_0.gguf \
  --recall-dir ~/.cache/tripi/recall_db \
  --threads 7 --tmax 4096 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `7x A720`, `tmax=4096`, `f16` bounded KV `19.12 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Tier & Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | NPU Jobs | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma4-fast-accel-plain` | `fast` NPU+GPU | **`656.45`** | **`0.78 s`** | `27.52` | `1.00` | `408` | `850 ms` | `1,032.6 + 1,256.0` |
| `gemma4-fast-accel-spec` | `fast` NPU+GPU+DSpark | `406.97` | `1.26 s` | **`42.47*`** | `2.15` | `202` | `842 ms` | `1,285.8 + 1,256.0` |
| `gemma4-balanced-accel-plain` | `balanced` NPU | `613.89` | `0.83 s` | `25.62` | `1.00` | `408` | `812 ms` | `1,107.6 + 1,374.0` |
| `gemma4-balanced-accel-spec` | `balanced` NPU+DSpark | `396.23` | `1.29 s` | `38.07*` | `2.05` | `211` | `850 ms` | `1,366.4 + 1,374.0` |
| `gemma4-lossless-accel-plain` | `lossless` NPU | `464.62` | `1.10 s` | `16.84` | `1.00` | `408` | `1,304 ms` | `1,751.3 + 2,448.0` |
| `gemma4-lossless-accel-spec` | `lossless` NPU+DSpark | `291.71` | `1.76 s` | `28.29*` | `2.12` | `205` | `1,459 ms` | `2,278.3 + 2,448.0` |

## Model-Specific Notes & Gotchas

- **NPU bundle required:** Unlike MoE and Dense-27B models, Gemma 4 E2B requires a compatible `TNPU0003` split bundle (`tripi_gemma4_split.tnpu`) and `build/libtripi_cix.so` for accelerated execution; it fails to load if `--npu-cache` is missing its bundle.
- **DSpark `k=3` auto-calibration:** Speculative decoding automatically selects `k=3` (`M=4` NPU graph), lifting `tg128` by `+54%` on `fast` (`27.52 -> 42.47* tok/s`) and `+68%` on `lossless` (`16.84 -> 28.29* tok/s`). Note that `pp512` is lower when DSpark is loaded because the drafter also prefills the prompt.
- **19.12 MiB bounded KV + 128K recall:** Default `TRIPI_GLOBAL_KV_WINDOW=2048` / `TRIPI_GLOBAL_KV_SINKS=64` keeps KV flat at `19.12 MiB` even at 128K-1M+ tokens. Pair with `--recall-dir` (Cortex-A520 `MongrelDB v0.70.4`) for `90.0%-100.0%` strict 128K retrieval ([Long Context & Recall](../LONG_CONTEXT_AND_RECALL.md)).
- **Single-stream serving:** Gemma 4 runs cleanly serialized at `B=1` inside `tripi-server`.
- **Vision & VPU:** Still images (`240x240` in `142.5 ms`, `384x384` in `430.3 ms`) and Linlon VPU H.264/HEVC video (`0.32 ms` warm frame) run natively with `--mmproj` and `--vpu`.
- **W2 `AUTO` placement, bounded-KV resume & penalty spec (`v1.9.0`–`v1.11.4`):** Default `AUTO` placement keeps the `TNPU0003` split NPU enabled automatically on CLI/server runs without requiring `--npu-force`. Supports bounded-KV prefix resume and opt-in `TRIPI_G4_PEN_SPEC=1` (speculative decoding with repetition penalty); `TRIPI_NPU_SMALL_M=0` remains default OFF.
