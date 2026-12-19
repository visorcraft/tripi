# MiniCPM5-15B-A2.5B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q4_K_M` (`9.12 GB` on disk) |
| **Architecture / Params** | `minicpm5_moe` (15B total / 2.5B active MoE: 27 layers, `1` leading dense + 26 MoE, `H=2048`, `FF=512`, `NE=160`, `TOPK=16` folded 2x into `K=8`) |
| **RAM + NPU WBUF Footprint** | CPU plain: `8,923.4 MiB` RSS; NPU (`split112`): `8,798.9 MiB` (`8.59 GiB`) RSS + `5,940.0 MiB` (`5.80 GiB`) WBUF (`56.0 MiB` FP16 KV) |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_moe_minicpm5-15b_nl27_H2048_FF512_NE160_K8_split112.tnpu.gz` (or `split128.tnpu.gz`) from [`v1.5.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.5.0) + `tripi-pack-npu --mode moe-q4m --split-e 112` |
| **Drafter / Vision / Tools / Streaming** | Optional `--pld` (two-level prompt lookup), continuous batching (`--max-batch 4`), no vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | `101.95` CPU -> **`123.76 tok/s`** NPU (`+21.4%`) / **`4.14 s`** (`4,137.15 ms`) / **`21.83 tok/s`** (`tg128`) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0001`)

```bash
./build/tripi-pack-npu -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  -o /path/to/minicpm5-15b-npu112 --mode moe-q4m --split-e 112 --threads 8

# Use prebuilt weight-free release asset (or build locally with tripi-build-tnpu --mode moe)
gunzip -c tripi_moe_minicpm5-15b_nl27_H2048_FF512_NE160_K8_split112.tnpu.gz \
  > /path/to/minicpm5-15b-npu112/tripi_moe.tnpu
```

### Recommended `tripi-cli`

```bash
# Recommended: Direct-C Zhouyi V3 NPU prefill (+21.4% pp512) + 8x A720 decode
./build/tripi-cli -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --npu-cache /path/to/minicpm5-15b-npu112 --split-e 64 \
  --threads 8 --tmax 4096 --chat \
  -p "Explain how folded TOPK=16 MoE routing works." -n 128

# Low-RAM CPU-only alternative (zero NPU WBUF, 0.15 s load)
./build/tripi-cli -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --threads 8 --tmax 4096 --chat -p "Hello!" -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --npu-cache /path/to/minicpm5-15b-npu112 --split-e 64 \
  --threads 8 --tmax 8192 --max-batch 4 \
  --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x A720`, `tmax=2048`, `f16` KV `56.0 MiB`, `tg128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Warm TTFT | `tg128` Med (tok/s) | `tau` | NPU Jobs | Load | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `minicpm5-15b-cpu-plain` | `8x A720` CPU | `101.95` | `5.03 s` | `21.80` | `1.00` | `0` | `155 ms` | `8,923.4 + 0` |
| `minicpm5-15b-accel-plain` | Direct-C NPU (`split=64`) | **`123.76`** (`+21.4%`) | **`4.14 s`** | **`21.83`** | `1.00` | `54` | `6,104 ms` | `8,798.9 + 5,940.0` |
| `minicpm5-15b-accel-spec` | Direct-C NPU + PLD | `122.57` | `4.18 s` | `21.61*` | `1.06` | `54` | `3,392 ms` | `8,906.4 + 5,940.0` |

## Model-Specific Notes & Gotchas

- **Packed vs runtime `--split-e`:** MiniCPM5 packs `112` or `128` experts into its NPU cache (`tripi-pack-npu --split-e 112` or `128`), while its folded `TOPK=16 -> 8` runtime defaults to an effective NPU offload cap of `64` experts (`--split-e 64`) for optimal CPU/NPU load balance.
- **NPU accelerates prefill only:** On MoE models, the Zhouyi V3 NPU runs prefill (`+21.4%` `pp512`, cutting warm TTFT from `5.03 s` to `4.14 s`) while `M=1` decode runs on `8x A720` directly from the GGUF (`21.83 tok/s`).
- **PLD behavior:** On non-repetitive prose (`diverse_512`), `--pld` has `tau=1.06` and near-neutral throughput (`21.61` vs `21.83 tok/s`); enable `--pld` when serving code-editing or repetitive workloads.
- **Graceful fallback:** If `--npu-cache` is omitted or invalid, MiniCPM5 falls back cleanly to `8x A720` CPU (`101.95 pp512`, `21.80 tg128`).
