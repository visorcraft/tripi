# Qwen3.5-35B-A3B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `UD-IQ2_XXS` (`10.66 GB` on disk; other `qwen35moe` quants such as `Q4_K_M` also supported) |
| **Architecture / Params** | `qwen35moe` (35B total / 3B active hybrid GDN + Full-Attn MoE: 40 layers, `H=2048`, `FF=512`, `NE=256`, `TOPK=8`) |
| **RAM + NPU WBUF Footprint** | CPU plain: `9,719.3 MiB` (`9.49 GiB`) RSS; NPU plain: `9,450.4 MiB` (`9.23 GiB`) RSS + `11,200.0 MiB` (`10.94 GiB`) WBUF (`21.25 MiB` `Q8_0` KV) |
| **NPU / Stream Prep** | Optional prebuilt `tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split128.tnpu.gz` (or `split112`/`144`/`160`) from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode moe-q4m --split-e 128` |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld` or DSpark (`jinzex/DSpark`), Qwen3.5 XML tool calling, vision (`--mmproj`, `420.7 ms` ViT @ `256x256`), continuous batching (`B=4` reaches `31.16 agg tok/s`) |
| **Best Verified `pp512` / Warm TTFT / `tg` (`runs=3`)** | **`106.11 tok/s`** (`gpu-shared-m1`, `105.32` CPU+DSpark, `103.76` CPU plain) / **`4.83 s`** / **`16.63 tok/s`** (NPU plain, `16.58` CPU plain, `Q8_0` KV) |

## Optimal Setup & Commands

### Preparation

Download `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf`. CPU-only is recommended for lowest RAM and fastest startup (`254 ms` warm `.tpack` load).

Optional `TNPU0001` NPU pack (for diverse long-prompt prefill offload):

```bash
./build/tripi-pack-npu -m /path/to/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf \
  -o /path/to/qwen35-35b-a3b-npu --mode moe-q4m --split-e 128 --threads 8
gunzip -c tripi_moe_qwen35-qwen4-35b_nl40_H2048_FF512_NE256_K8_split128.tnpu.gz \
  > /path/to/qwen35-35b-a3b-npu/tripi_moe.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: 8x A720 CPU + Q8_0 KV + PLD (103.76 pp512, 16.58 tg128 CPU plain, 9.49 GiB RSS)
./build/tripi-cli -m /path/to/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf \
  --kv-type q8_0 --pld --threads 8 --tmax 8192 --chat \
  -p "Explain cache locality on ARMv9 CPUs." -n 128

# Optional bounded Q8_0 KV ring + Direct-C NPU
./build/tripi-cli -m /path/to/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf \
  --npu-cache /path/to/qwen35-35b-a3b-npu \
  --kv-type q8_0 --kv-window 2048 --kv-sinks 64 --pld --tmax 16384 --chat \
  -p "Explain cache locality on ARMv9 CPUs." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf \
  --kv-type q8_0 --pld --max-batch 4 --tmax 16384 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `v2.0.0`, `runs=3`, `8x A720`, `tmax=2048`, `Q8_0` KV `21.25 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | NPU Jobs | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.5-35b-a3b-cpu-plain` | `8x A720` CPU | `103.76` | `4.93 s` | `16.58` | `1.00` | `0` | `291 ms` | `9,719.3 + 0` |
| `qwen3.5-35b-a3b-cpu-spec` | CPU + DSpark | `105.32` | `4.86 s` | `15.31*` | `1.19` | `0` | `5,896 ms` | `10,269.4 + 0` |
| `qwen3.5-35b-a3b-accel-plain` | Direct-C NPU | `79.42` | `6.45 s` | **`16.63`** | `1.00` | `40` | `8,899 ms` | `9,450.4 + 11,200.0` |
| `qwen3.5-35b-a3b-accel-spec` | NPU + DSpark | `77.31` | `6.62 s` | `14.75*` | `1.27` | `40` | `9,767 ms` | `11,127.1 + 11,200.0` |
| `qwen3.5-35b-a3b-gpu-shared-m1` | Opt-in GPU Shared-Exp `M=1` | **`106.11`** | **`4.83 s`** | `13.42` | `1.00` | `0` | `590 ms` | `10,005.0 + 0` |

## Model-Specific Notes & Gotchas

- **CPU vs NPU trade-off:** Pure `8x A720` CPU (`qwen3.5-35b-a3b-cpu-plain`) beats NPU+CPU on `pp512` (`103.76` vs `79.42 tok/s`) and virtually ties `tg128` (`16.58` vs `16.63 tok/s`) on `UD-IQ2_XXS` while saving `10.94 GiB` of NPU WBUF RAM and `~8.6 s` of NPU open time.
- **Drafter choice:** DSpark (`k=2`) shines on math/structured prompts (up to `22.21 tok/s` math in historical `v1.x` runs), but on `v2.0.0` `diverse_512` prose (`tau=1.19`, `15.31*` CPU / `14.75*` NPU) plain CPU (`16.58 tok/s`) or `--pld` is faster and uses zero extra drafter RAM.
- **Always use `--kv-type q8_0`:** Cuts 32K KV RAM to `26.56 MiB` bounded (`KL 0.000112`) and keeps `tmax=2048` KV at `21.25 MiB`.
- **Tool calling & vision:** Supports Qwen3.5 XML tool calling in `tripi-server` and multimodal vision (`--mmproj`, `420.7 ms` ViT @ `256x256`).
- **Continuous batching:** `B=4` NEON decode reaches `31.16 agg tok/s` (`2.21x` scaling). Static `--max-batch 8` scales monotonically to `28.42 agg tok/s` greedy (`25.25` sampled), so `TRIPI_SCHED_ADAPTIVE_B=0` and `TRIPI_GPU_SHARED=0` stay default OFF (`8x A720` CPU shared-expert beats M=1 GPU offload).
- **W1 Speculation Auto-Gate, `LTO=1 + PGO=use` & opt-in MoE mask (`v1.9.0`–`v1.10.0`):** Default-ON `TRIPI_SPEC_GATE=1` lifts `cpu-spec` by **`+5.1%`** (`15.78 -> 16.59`) and `accel-spec` by **`+10.0%`** (`15.16 -> 16.68`) on low-acceptance turns. Building with `LTO=1 PGO=use` boosts `UD-IQ2_XXS` by **`+26.8%` prefill** (`25.23 -> 31.99 tok/s`) and **`+5.9%` decode** (`13.35 -> 14.14 tok/s`, `-49.4%` `.text`, exact greedy & seeded-stochastic parity). Opt-in `TRIPI_SPEC_MOE_MASK` was verified **`48/48` bit-exact** with DSpark at `thresh=0.10` and `0.95` (kept default OFF).
