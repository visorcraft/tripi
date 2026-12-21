# NVIDIA Nemotron-3.5-Bolt-E4B-4GB

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`6.18 GB` on disk) packed via `gemma4-q4t` (`TNPU0004`) |
| **Architecture / Params** | `gemma4` (Gemma-4 E4B family: 42 layers, `own=24`, `H=2560`, `FF=10240`, `PLE=256`, `V=262144`) |
| **RAM + NPU WBUF Footprint** | Plain: `3,927.5 MiB` (`3.84 GiB`) RSS + `2,442.0 MiB` (`2.38 GiB`) WBUF; DFlash `k=3`: `5,226.6 MiB` RSS + `2,442.0 MiB` WBUF (`55.5 MiB` FP16 KV) |
| **NPU / Stream Prep** | Local `tripi-pack-npu --mode gemma4-q4t` + `tripi-build-tnpu --mode gemma4 --split` (`TNPU0004`) |
| **Drafter / Vision / Tools / Streaming** | Official DFlash (`Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf`, `--drafter-k 3`), vision (`proj_dim=2560` via `--mmproj` + `--image`), no NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | **`243.24 tok/s`** (plain) / **`2.10 s`** (`2,104.89 ms`) / `16.29` plain, **`20.77* tok/s`** GeoMean (`21.92*` prose, DFlash `k=3`) |

## Optimal Setup & Commands

### Preparation (Pack + Build `TNPU0004`)

```bash
./build/tripi-pack-npu -m /path/to/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf \
  -o /path/to/nemotron-3.5-bolt-e4b-npu-q4t --mode gemma4-q4t --gsq-clip
./build/tripi-build-tnpu --mode gemma4 \
  --cache /path/to/nemotron-3.5-bolt-e4b-npu-q4t --split
```

### Recommended `tripi-cli`

```bash
# Peak decode: 4-Complex TNPU0004 + Mali-G720 GPU Head + DFlash k=3 (20.77* tok/s GeoMean)
./build/tripi-cli -m /path/to/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf \
  --npu-cache /path/to/nemotron-3.5-bolt-e4b-npu-q4t \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 --threads 7 --tmax 4096 --chat \
  -p "Explain speculative decoding." -n 128

# Peak prefill without drafter (243.24 tok/s pp512, 2.10 s TTFT)
./build/tripi-cli -m /path/to/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf \
  --npu-cache /path/to/nemotron-3.5-bolt-e4b-npu-q4t \
  --threads 7 --tmax 4096 --chat \
  -p "Explain speculative decoding." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf \
  --npu-cache /path/to/nemotron-3.5-bolt-e4b-npu-q4t \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 --threads 7 --tmax 4096 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `7x A720`, `tmax=4096`, `f16` KV `55.5 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU Jobs | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nemotron-bolt-e4b-accel-plain` | `TNPU0004` + GPU Head | **`243.24`** | **`2.10 s`** | `15.86` | `16.29` | `16.35 / 16.24 / 16.27` (`1.00`) | `375` | `3,927.5 + 2,442.0` |
| `nemotron-bolt-e4b-accel-spec` | `TNPU0004` + GPU + DFlash `k=3` | `198.12` | `2.58 s` | `15.09*` | **`20.77*`** | **`21.92 / 20.90 / 19.57`** (`1.69`) | `247` | `5,226.6 + 2,442.0` |

## Model-Specific Notes & Gotchas

- **Generalized `TNPU0004` pipeline:** Runs on TriPi's 4-Complex Gemma-4 E4B NPU bundle (`42L`, `own=24`, `H=2560`, `2.38 GiB` WBUF) paired with the `Q4_g128` 3-way Mali-G720 GPU LM head automatically enabled by the Gemma-4 split runtime (leave `--gpu-head-frac` at default `0.0`).
- **Pass `--drafter-k 3` for DFlash:** DFlash `k=3` lifts chat `tg128` GeoMean by `+27.5%` (`16.29 -> 20.77* tok/s`, peaking at `21.92* tok/s` on prose) at `~1.3 GiB` extra RSS and a modest `pp512` trade-off (`243.24 -> 198.12 tok/s`).
- **Default-ON W1 Speculation Auto-Gate (`TRIPI_SPEC_GATE=1`):** Automatically backs off drafting on low-acceptance `diverse_512` turns, lifting `nemotron-bolt-e4b-accel-spec` by **`+15.6%`** (`14.97 -> 17.31 tok/s`, beating plain `15.86 tok/s`) with 100% lossless greedy parity.
- **Cold load time:** Expect `~12.0 s` cold load plain (`~15.2 s` with DFlash BF16) due to the `2.38 GiB` NPU WBUF and `V=262144` GPU head setup; `tripi-server` amortizes this across requests.
- **Vision support:** Verified `proj_dim=2560` vision encoding via `--mmproj` and `--image`.
- **Single-stream serving:** Uses the Gemma-4 NPU path and runs serialized at `B=1` in `tripi-server`.
