# FLUNG-8B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `Q5_K_M` (`5.59 GB` on disk; `IQ4_XS` also supported) |
| **Architecture / Params** | `flung` (8B 34-layer TextDiT continuous-latent flow-matching block-diffusion, `L=128` tokens/block, `H=3584`, `FF=9600`) |
| **RAM + NPU WBUF Footprint** | CPU plain: `6,572.7 MiB` (`6.42 GiB`) RSS; NPU (`flung-q4t`): `6,395.7 MiB` (`6.25 GiB`) RSS (`505.75 MiB` `Q8_0` KV @ `tmax=2048`) |
| **NPU / Stream Prep** | Prebuilt weight-free `tripi_dense27b_flung-8b_q4t_ff1536_attn1536_wo0_hdmd0.tnpu.gz` from [`v1.7.3` release](https://github.com/visorcraft/tripi/releases/tag/v1.7.3) + `tripi-pack-npu --mode flung-q4t --ff-npu 1536 --attn-npu 1536 --wo-npu 0` |
| **Drafter / Vision / Tools / Streaming** | Native block-diffusion (`--flung-steps 32` default or `64` for higher quality; early stable-stop lifts chat GeoMean); no external drafter/vision/NVMe streaming |
| **Best Verified `pp512` / Warm TTFT / `tg`** | `73.40` CPU -> **`76.09 tok/s`** NPU (`+3.7%`) / **`6.73 s`** PF (`73.54 s` to 128-tok block) / **`2.43 tok/s`** CPU GeoMean (`2.29` NPU GeoMean, **`1.92`** `tg128` 32-step) |

## Optimal Setup & Commands

### Preparation (Pack + Prebuilt `TNPU0002`)

```bash
./build/tripi-pack-npu -m /path/to/FLUNG-8B-5.6G-Q5_K_M.gguf \
  -o /path/to/flung-8b-npu-q4t --mode flung-q4t \
  --ff-npu 1536 --attn-npu 1536 --wo-npu 0 --threads 8

gunzip -c tripi_dense27b_flung-8b_q4t_ff1536_attn1536_wo0_hdmd0.tnpu.gz \
  > /path/to/flung-8b-npu-q4t/tripi_dense27b.tnpu
```

### Recommended `tripi-cli`

```bash
# Balanced TNPU0002 offload (16% NPU / 84% CPU, 32-step block diffusion)
./build/tripi-cli -m /path/to/FLUNG-8B-5.6G-Q5_K_M.gguf \
  --npu-cache /path/to/flung-8b-npu-q4t --kv-type q8_0 \
  --flung-steps 32 --threads 8 --tmax 2048 --chat \
  -p "Write a Python Fibonacci function." -n 128

# CPU-only alternative (2.43 tok/s chat GeoMean, no NPU pack needed)
./build/tripi-cli -m /path/to/FLUNG-8B-5.6G-Q5_K_M.gguf \
  --kv-type q8_0 --flung-steps 32 --threads 8 --tmax 2048 --chat \
  -p "Write a Python Fibonacci function." -n 128
```

### Recommended `tripi-server`

```bash
./build/tripi-server -m /path/to/FLUNG-8B-5.6G-Q5_K_M.gguf \
  --npu-cache /path/to/flung-8b-npu-q4t --kv-type q8_0 \
  --flung-steps 32 --threads 8 --tmax 2048 --host 127.0.0.1 --port 8000
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x A720`, `tmax=2048`, `Q8_0` KV `505.75 MiB`, `L=128`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `pp512` (tok/s) | Prefill / Block TTFT | `tg128` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU Jobs | RSS (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flung-8b-cpu-plain` | CPU 32-step | `73.40` | `6.98 s` PF / `76.09 s` blk | `1.85` | **`2.43`** | `2.24 / 2.20 / 2.91` (`4.40`) | `0` | `6,572.7` |
| `flung-8b-accel-plain` | `TNPU0002` 32-step | **`76.09`** (`+3.7%`) | **`6.73 s`** PF / **`73.54 s`** blk | **`1.92`** (`+3.8%`) | `2.29` | `2.31 / 2.25 / 2.31` (`4.04`) | `2,448` | `6,395.7` |
| `flung-8b-accel-64step` | `TNPU0002` 64-step | `75.99` | `6.74 s` PF / `130.05 s` blk | `1.04` | `1.39` | `1.23 / 1.25 / 1.74` (`2.45`) | `4,284` | `6,483.3` |

## Model-Specific Notes & Gotchas

- **Block-diffusion latency profile:** FLUNG-8B emits an entire `128`-token block after running 32 (or 64) ODE denoising passes. Prompt prefill takes `6.73 s` (`76.09 tok/s` on NPU), while total time to the first completed 128-token block is `73.54 s` at 32 steps (`130.05 s` at 64 steps).
- **Early stable-stop:** On chat prompts, FLUNG stops denoising early once latents stabilize, lifting effective throughput from `1.85-1.92 tok/s` (`diverse_512`) to `2.29-2.43 tok/s` GeoMean (`2.91 tok/s` on math).
- **Balanced `16% NPU / 84% CPU` split:** Keep `--ff-npu 1536 --attn-npu 1536 --wo-npu 0` (matching the prebuilt `geoms=12,24,48,144` `TNPU0002` asset); larger NPU splits stall on `M=128` denoising passes.
- **KV cache & load time:** Always pass `--kv-type q8_0` (`505.75 MiB` KV at `tmax=2048`). Cold load is `~6.4-6.8 s`.
