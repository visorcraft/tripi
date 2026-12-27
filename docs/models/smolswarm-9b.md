# SmolSwarm-9B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`5.68 GB` on disk; `Q8_0` also supported at `4.58 tok/s` CPU plain) |
| **Architecture / Params** | `qwen35` (9B hybrid: 32 layers = 24 GDN + 8 Gated Full-Attn 3:1, `H=4096`, `FF=12288`) |
| **RAM + NPU WBUF Footprint** | NPU+GPU+PLD (recommended): `3,965.3 MiB` (`3.87 GiB`) RSS + `1,600.0 MiB` (`1.56 GiB`) WBUF (`34.0 MiB` `Q8_0` KV @ `tmax=2048`, `2.125 GiB` @ 128K); CPU plain: `5,154.2 MiB` (`5.03 GiB`) RSS |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_smolswarm-9b_q4t_ff5632_attn4096_wo1536_hdmd0.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 5632 --attn-npu 4096 --wo-npu 1536` |
| **Drafter / Vision / Tools / Streaming** | Two-Level `--pld`, Mali-G720 GPU Head (`--gpu-head-frac 0.25`), vision (`--mmproj mmproj-BF16.gguf`), Qwen3.5 XML tool calling, continuous batching (`--max-batch 4 --ctx-checkpoints 8` for `pi-swarm` -> `23.20 agg tok/s`) |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | `31.40` CPU -> **`44.72 tok/s`** NPU+GPU (`+42.4%`) / **`11.45 s`** / **`8.34* tok/s`** NPU+PLD (`8.18` NPU plain, `7.97*` CPU+PLD, `23.20 agg` `B=4`) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0002`)

```bash
./build/tripi-pack-npu --mode dense-q4t \
  -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  -o /path/to/smolswarm-9b/npu-q4t \
  --ff-npu 5632 --attn-npu 4096 --wo-npu 1536 --threads 8

gunzip -c tripi_dense27b_smolswarm-9b_q4t_ff5632_attn4096_wo1536_hdmd0.tnpu.gz \
  > /path/to/smolswarm-9b/npu-q4t/tripi_dense27b.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 3-Way NPU + Mali-G720 GPU Head + Q8_0 KV + PLD (44.72 pp512 / 8.18 tg128 plain; 44.63 pp512 / 8.34* tg128 NPU+PLD)
./build/tripi-cli -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  --npu-cache /path/to/smolswarm-9b/npu-q4t \
  --gpu-head-frac 0.25 --kv-type q8_0 --pld --threads 7 --tmax 32768 --chat \
  -p "Write a C function to reverse a linked list." -n 128

# Multimodal OCR / VQA with mmproj-BF16.gguf
./build/tripi-cli -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  --mmproj /path/to/smolswarm-9b/mmproj-BF16.gguf \
  --image /path/to/image.png --chat -p "What text is shown in this image?" -n 64
```

### Recommended `tripi-server` (4-Agent `pi-swarm` Ready)

```bash
./build/tripi-server -m /path/to/smolswarm-9b/SmolSwarm-9B-Q4_K_M.gguf \
  --npu-cache /path/to/smolswarm-9b/npu-q4t \
  --alias qwen3.5-9b --jinja --kv-type q8_0 --tmax 32768 \
  --gpu-head-frac 0.25 --max-batch 4 --ctx-checkpoints 8 --pld --force-batch \
  --threads 7 --host 127.0.0.1 --port 8080
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.1.0` at `dee5e3c` for `cpu-plain`/`accel-plain`/`accel-spec` and `v2.0.0` for `cpu-spec`, `runs=3`, `tmax=2048`, `Q8_0` KV `34.0 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (`diverse_512`) | `tau` | NPU / GPU | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smolswarm-9b-cpu-plain` | `8x A720` CPU | `31.40` | `16.31 s` | `7.63` | `1.00` | `0 / 0` | `91 ms` | `5,154.2 + 0` |
| `smolswarm-9b-cpu-spec` | CPU + PLD (`v2.0.0`) | `27.09` | `18.90 s` | `7.97*` (`+4.5%`) | **`1.19`** | `0 / 0` | `107 ms` | `5,250.5 + 0` |
| `smolswarm-9b-accel-plain` | 3-Way NPU+GPU | **`44.72`** (`+42.4%`) | **`11.45 s`** | `8.18` (`+7.2%`) | `1.00` | `8,768 / 128` | `1,028 ms` | `3,905.7 + 1,600.0` |
| `smolswarm-9b-accel-spec` | 3-Way NPU+GPU+PLD | `44.63` (`+42.1%`) | `11.47 s` | **`8.34*`** (`+9.3%`) | `1.12` | `7,872 / 114` | `1,022 ms` | `3,965.3 + 1,600.0` |

## Model-Specific Notes & Gotchas

- **Auto `Q8_0` KV & 128K context:** Only `8` of `32` layers hold KV, so even 128K context (`--tmax 131072 --kv-type q8_0`) needs only `2,176 MiB` KV and `6,064 MiB` total RSS with `0` NPU fallbacks.
- **No embedded MTP layer:** Published `SmolSwarm-9B-{Q4_K_M,Q8_0}.gguf` files ship 427 tensors (no `blk.32` MTP head), so speculative runs use lossless Two-Level PLD (`--pld`, reaching `9.54* tok/s` on code and `10.86* tok/s` on repetitive refactoring).
- **4-Agent `pi-swarm` serving:** With `--max-batch 4 --ctx-checkpoints 8 --force-batch`, aggregate decode scales to **`22.16-23.20 agg tok/s`** (`B=4`), and `50.76 MiB` serialized GDN+KV turn-boundary checkpoints cut Turn 2/3 TTFT by `7.7x-8.5x` (`30.3 s -> 3.58 s`). See [Quick Start](../QUICKSTART.md#using-tripi-with-pi-swarm) for the full `pi` client config.
- **Vision:** Verified with `mmproj-BF16.gguf` (`43.14 tok/s` prefill on `603` tokens, `7.96 tok/s` decode, `0` NPU fallbacks).
- **Live Agentic Coding Gauntlet & `--recall-eval` (`v1.11.0`–`v1.13.0`):** Passed **`3/3` PASS** in `43.31 s` total on the live agentic coding gauntlet (`scripts/run_agent_gauntlet.sh`, [`bench/agent_gauntlet_baseline.json`](../../bench/agent_gauntlet_baseline.json)). On live `--recall-eval` (`tripi-server --npu-cache npu-q4t --tmax 2048 --index-dir csrc --recall-auto` over `172` indexed `csrc/` files / `7,720` chunks, `embed_dim=128`, cold index `6.61 s`, incremental `POST /v1/recall/reindex` `4.50 ms`), persistent `TRM1` v2 sidecar + sub-tokenization + multi-signal re-ranking + token-budgeted packing delivered **`100%` HTTP 200** (`3/3`, zero HTTP 400s at `1,034.7` avg injected tokens), **`100%` `recall_at_k`** (up from `0.0%` in `v1.12.2`), **`100%` `span_coverage`** (up from `66.7%`), and **`66.7%` `task_pass_rate`** (`2/3`, up from `0.0%`).
