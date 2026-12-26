# Muse Glimmer 1.5 30B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `INT4-Q4_K` (`15.69 GB` / `14.61 GiB` on disk) + optional `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.88 GB` / `1.75 GiB`) |
| **Architecture / Params** | `muse-glimmer` (30B dense hybrid: 52 layers, repeating 3:1 sliding-window `W=2048` RoPE `theta=500000` + full-attention NoPE, separate gated attention, sandwich post-norms, `H=6656`, `FF=19968`, `NH=32`, `NKV=2`, `HD=128`, `V=202048` untied, `inkling2` BPE) |
| **RAM + NPU WBUF Footprint** | NPU+GPU+DFlash2 (recommended): `14,666.4 MiB` (`14.32 GiB`) RSS + `6,968.0 MiB` (`6.80 GiB`) WBUF (`55.25 MiB` `Q8_0` KV @ `tmax=2048`, zero swap); CPU plain: `14,423.3 MiB` RSS; NPU plain: `9,504.2 + 6,968.0 MiB` |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_muse-glimmer-1.5_q4t_ff11264_attn4096_wo3328_hdmd0.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 11264 --attn-npu 4096 --wo-npu 3328` (or build locally with `tripi-build-tnpu --mode dense27b`, auto-discovered as `muse-glimmer-1.5-npu-q4t`) |
| **Drafter / Vision / Tools / Streaming** | Official DFlash-2 (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 100% lossless greedy parity), native `TRIPI_VIS_ARCH_MUSE_GLIMMER` 50L ViT vision (`--mmproj mmproj-*.gguf`, see also [SuperMuse Glimmer 1.5](supermuse-glimmer-1.5.md)), Mali-G720 GPU Head (`--gpu-head-frac 0.12`), ATEM XML tool calling (`<atem:function_calls>`) + `reasoning_effort` (`low`/`medium`/`high`/`xhigh`), no NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | `7.63` CPU -> **`13.30 tok/s`** NPU+GPU+DF2 (`+74.3%`, `13.28` plain) / **`38.49 s`** (`38.55 s` plain) / `2.59` plain, **`3.31* tok/s`** CPU+DF2 / **`3.21* tok/s`** NPU+GPU+DF2 (`diverse_512`; `5.61*` historical chat GeoMean) |

## Optimal Setup & Commands

### Preparation (Pack + Build `TNPU0002`)

Download `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` and `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from `meta-models/Muse-Glimmer-1.5-30B-GGUF`, pack the NPU weights, and either decompress the prebuilt weight-free `TNPU0002` bundle from the [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) or compile it locally:

```bash
./build/tripi-pack-npu --mode dense-q4t \
  -m /path/to/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -o /path/to/muse-glimmer-1.5-npu-q4t \
  --ff-npu 11264 --attn-npu 4096 --wo-npu 3328 --threads 8

# Option A (no vendor NPU compiler needed): decompress prebuilt release bundle
gunzip -c tripi_dense27b_muse-glimmer-1.5_q4t_ff11264_attn4096_wo3328_hdmd0.tnpu.gz \
  > /path/to/muse-glimmer-1.5-npu-q4t/tripi_dense27b.tnpu

# Option B: compile locally with libaiputoolchain.so
# ./build/tripi-build-tnpu --mode dense27b --cache /path/to/muse-glimmer-1.5-npu-q4t
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU + Mali-G720 GPU Head + DFlash-2 (13.23 pp512, 5.61* GeoMean, 6.57* math)
./build/tripi-cli \
  -m /path/to/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --npu-cache /path/to/muse-glimmer-1.5-npu-q4t \
  --drafter /path/to/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --kv-type q8_0 --gpu-head-frac 0.12 --threads 7 --tmax 4096 --chat \
  -p "Implement a C11 ring buffer with power-of-two capacity." -n 128

# Low-RAM CPU-only + DFlash-2 (0 MiB WBUF, 4.34* GeoMean, 5.39* math)
./build/tripi-cli \
  -m /path/to/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --drafter /path/to/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --kv-type q8_0 --threads 8 --tmax 4096 --chat \
  -p "Implement a C11 ring buffer with power-of-two capacity." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server \
  -m /path/to/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --npu-cache /path/to/muse-glimmer-1.5-npu-q4t \
  --drafter /path/to/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --kv-type q8_0 --gpu-head-frac 0.12 --threads 7 --tmax 8192 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `diverse_512`, `tmax=2048`, `Q8_0` KV `55.25 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (`diverse_512`) | `tau` | NPU / GPU | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `muse-glimmer-1.5-cpu-plain` | `8x A720` CPU | `7.63` | `67.14 s` | `2.51` | `1.00` | `0 / 0` | `158 ms` | `14,423.3 + 0` |
| `muse-glimmer-1.5-cpu-spec` | CPU + DFlash-2 | `7.45` | `68.73 s` | **`3.31*`** | `2.23` | `0 / 0` | `20.0 s` | `17,392.8 + 0` |
| `muse-glimmer-1.5-accel-plain` | 3-Way NPU+GPU (`0.12`) | `13.28` (`+74.0%`) | `38.55 s` | `2.59` | `1.00` | `15,028 / 128` | `3.22 s` | `9,504.2 + 6,968.0` |
| `muse-glimmer-1.5-accel-spec` | NPU+GPU+DFlash-2 | **`13.30`** (`+74.3%`) | **`38.49 s`** | `3.21*` | `1.79` | `9,204 / 72` | `25.1 s` | `14,666.4 + 6,968.0` |

## Model-Specific Notes & Gotchas

- **3-Way NPU + GPU Head + DFlash-2 wins across the board:** Combining `TNPU0002` (`ff_npu=11264, attn_npu=4096, wo_npu=3328`, `0` NPU fallbacks) with Mali-G720 GPU LM Head (`--gpu-head-frac 0.12` on the `202,048 x 6,656` untied head) and official DFlash-2 lifts `pp512` by **`+55%`** (`8.54 -> 13.23 tok/s`) and chat `tg128` GeoMean by **`+112.5%`** (`2.64 -> 5.61* tok/s`, peaking at **`6.57* tok/s`** on math) while cutting host RSS by `~5.0 GiB` vs CPU+DFlash-2 (`20,070 -> 15,090 MiB` + `6,968 MiB` WBUF).
- **Auto-discovery & `Q8_0` KV:** TriPi auto-discovers `muse-glimmer-1.5-npu-q4t` under `TRIPI_MODELS_DIR` and keeps `Q8_0` KV compact at `55.25 MiB` (`tmax=2048`) thanks to `NKV=2` GQA and 3:1 sliding-window attention (`W=2048`).
- **`inkling2` tokenizer & ATEM XML tool calling:** Uses the native `inkling2` (`o200k`-style) BPE pre-tokenizer (`11/11` exact HF token-ID parity), byte-exact `chat_template.jinja` rendering with `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, default `xhigh`), and non-streaming + incremental SSE ATEM XML (`<atem:function_calls>`) tool-call parsing with Glimmer envelope routing (`to=self`, `to=commentary`, `to=<tool>`, `to=user`).
- **Load time:** Cold `cpu-plain` opens in `126 ms`, while loading the `1.75 GiB` DFlash-2 drafter takes `~11.7 s` (`~15.4 s` total with NPU); keep `tripi-server` resident to amortize startup.
- **Single-stream serving:** Dense-30B runs cleanly serialized at `B=1` in `tripi-server`.
- **W2 phase placement & W3b NPU DAG pipelining (`v1.9.0`):** Routing regressing `M=1` plain decode to `8x A720` while keeping Zhouyi V3 NPU prefill + DAG pipelining lifted `muse-glimmer-1.5-accel-plain` decode by **`+9.1%`** (`2.42 -> 2.64 tok/s`, beating CPU plain `2.62 tok/s`, `0` fallbacks); fused attention batching (`v1.7.2`) also lifted `accel-spec` to `5.70*` GeoMean.
