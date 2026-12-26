# Qwen3-30B-A3B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`18.56 GB` on disk; prepacked `.tpack` cache for `233 ms` warm loads) |
| **Architecture / Params** | `qwen3moe` (30B total / 3B active MoE: 48 layers, `H=2048`, `FF=768`, `NE=128`, `TOPK=8`) |
| **RAM + NPU WBUF Footprint** | CPU plain: `14,848.6 MiB` (`14.50 GiB`) RSS (`102.0 MiB` `Q8_0` KV @ `tmax=2048`); CPU+DSpark: `15,421.8 MiB` RSS; `0 MiB` NPU WBUF |
| **NPU / Stream Prep** | Optional prebuilt `tripi_moe_qwen3-30b_nl48_H2048_FF768_NE128_K8_split64.tnpu.gz` (or `split80.tnpu.gz`) from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode moe-q4m --split-e 64` |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld` (adaptive WYN/PLD) or DSpark (`drafters/qwen3-30b-dspark`), continuous batching (`--max-batch 4`), no vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | **`70.04 tok/s`** (CPU+DSpark, `69.67` CPU plain) / **`7.31 s`** / **`16.69 tok/s`** (`tg128` plain, `15.71*` DSpark) |

## Optimal Setup & Commands

### Preparation

Download `Qwen3-30B-A3B-Q4_K_M.gguf`. CPU-only with `--kv-type q8_0` is the recommended configuration (`14.50 GiB` RSS, `233 ms` warm `.tpack` load).

Optional `TNPU0001` NPU pack (for prefill offload when RAM allows):

```bash
./build/tripi-pack-npu -m /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  -o /path/to/qwen3-30b-npu --mode moe-q4m --split-e 64 --threads 8
gunzip -c tripi_moe_qwen3-30b_nl48_H2048_FF768_NE128_K8_split64.tnpu.gz \
  > /path/to/qwen3-30b-npu/tripi_moe.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 8x A720 CPU + Q8_0 KV (17.45 tg128, 14.50 GiB RSS, 0.23 s load)
./build/tripi-cli -m /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  --kv-type q8_0 --threads 8 --tmax 8192 --chat \
  -p "Explain GQA memory bandwidth savings on ARMv9." -n 128

# Optional adaptive PLD for code-editing / structured prompts
./build/tripi-cli -m /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  --kv-type q8_0 --pld --threads 8 --tmax 8192 --chat \
  -p "Refactor this C function." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  --kv-type q8_0 --pld --max-batch 4 --tmax 16384 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `8x A720`, `tmax=2048`, `Q8_0` KV `102.0 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3-30b-a3b-cpu-plain` | `8x A720` CPU (`Q8_0` KV) | `69.67` | `7.35 s` | **`16.69`** | `1.00` | `253 ms` | `14,927.8 + 0` |
| `qwen3-30b-a3b-cpu-spec` | CPU + DSpark (`k=2`) | **`70.04`** | **`7.31 s`** | `15.71*` | `1.19` | `4,949 ms` | `15,035.9 + 0` |

## Model-Specific Notes & Gotchas

- **Always enable `--kv-type q8_0`:** Across all 48 attention layers, `Q8_0` KV cuts 32K KV RAM by `-46.9%` (`3,072 -> 1,632 MiB`, `99.2%` Top-1, `KL 0.0070`) and speeds up attention by `1.30x-1.62x` at 16K-32K context.
- **Plain CPU vs DSpark vs PLD:** On `diverse_512`, plain CPU (`17.45 tok/s`) outperforms DSpark (`13.17* tok/s`, `tau=1.79`) and loads `28x` faster (`233 ms` vs `6.52 s`). Use `--pld` when editing code or structured documents (`20.80* tok/s` on repetitive prompts).
- **Prebuilt NPU asset split cap:** Use `--split-e 64` or `--split-e 80` to match the prebuilt release `.tnpu.gz` assets (or run `tripi-build-tnpu --mode moe` locally for `--split-e 128`).
- **Default-ON W1 Speculation Auto-Gate & `LTO=1` (`v1.9.0`–`v1.10.0`):** `TRIPI_SPEC_GATE=1` (default ON) lifts `qwen3-30b-a3b-cpu-spec` by **`+21.4%`** (`13.23 -> 16.06 tok/s`, `pass_p50 135.4 -> 57.5 ms`, 100% lossless greedy parity) on low-acceptance turns. Release builds default to `LTO=1` (`73.98 pp512 / 17.55 tg128` verified neutral vs `LTO=0`).
- **Opt-in Adaptive-`k` & engine-local `TriPiSpecEconPrior` (`v1.12.2`):** With `TRIPI_SPEC_ADAPTIVE_K=1` on `qwen3-30b-a3b-cpu-spec` (`--blocks 4 --aa-blocks 3`), shared right-censored acceptance + Beta 1-SE parking lifted paired ABBA decode by **`+3.77%` mean / `+4.43%` median** (`15.85 -> 16.44 tok/s`, `95% CI [+1.48%, +6.06%]`, **`verdict=keep`**; `+3.71%` `asym`). In controlled same-engine `tripi-server` ABBA (`--max-prefix-slots 0`, `0,1,1,0` × 5 reqs), warm requests #2–5 gained **`+4.52%`** (`19.88 -> 20.78 tok/s`, steady `20.23 -> 21.05`, **`100%` bit-exact** across all 20 requests).
