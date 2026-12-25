# TriPi Model Guides

[TriPi Documentation](../../README.md) | [Docs Index](../README.md) | [Quick Start](../QUICKSTART.md) | [Benchmarks](../BENCHMARKS.md)

Per-model setup, NPU/NVMe preparation, verified 32 GB CIX P1 (`Sky1 / CD8180`, LPDDR5, `./scripts/perf_mode.sh on`) speed trade-offs from [`bench/scoreboard.json`](../../bench/scoreboard.json) (**`32` models / `101` targets**), and model-specific gotchas for all 32 supported models.

All rates report **medians** in tokens per second (`*` = lossless speculative verification, `GeoMean` = 3-prompt chat `tg128` across prose, code, and math; `pixelLM-10M` reports generated UTF-8 bytes per second; `Anima-Gem-2.9B` reports diffusion step and 28-step image latency; `EcoSlop-9B` reports classification prefill and docs/min throughput; `Bonsai 2 Vision` reports Mali/CPU ViT encode plus multimodal prefill/decode; `Ideogram 4` reports `256px` DiT step, VAE, and 1-step E2E latency).

| Model | Quant / Format | Best `pp512` | Warm TTFT | Best `tg` | RAM (`RSS` + `WBUF`) | Recommended Mode |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| [pixelLM-10M](pixellm-10m.md) | SafeTensors `Q8_0` / `BF16` | `4,725.6 B/s` (`pp6`) | `1.27 ms` | **`7,407.6 B/s`** (`17,883.9 B=8`) | `38.2 MiB` | `8x A720` `Q8_0` SDOT (`--pixel-quant q8`) |
| [ERNIE-4.5-0.3B-PT](ernie-4.5-0.3b.md) | GGUF `Q8_0` | **`921.88`** | `0.56 s` | **`90.63`** (`tg128`) | `0.84 GiB` | `6x A720` CPU plain (`--threads 6`) |
| [Gemma 4 E2B-it](gemma-4-e2b.md) | GGUF `Q8_0` -> `TNPU0003` (`fast`/`bal`/`loss`) | **`656.45`** | `0.78 s` | **`42.47*`** (`tg128`) | `1.01 + 1.23 GiB` | 4-Complex `TNPU0003` `fast` + DSpark (`k=3`) |
| [NVIDIA Nemotron-3.5-Bolt-E4B-4GB](nemotron-3.5-bolt-e4b.md) | GGUF `Q4_K_M` -> `TNPU0004` | **`243.24`** | `2.10 s` | **`20.77*`** GeoMean | `3.84 + 2.38 GiB` | 4-Complex `TNPU0004` + GPU Head + DFlash (`k=3`) |
| [LFM3-1.7B](lfm3-1.7b.md) | GGUF `QAD-Q4_0` (`Q4_K_M`) + DFlash2 (`B=16`) | **`236.67`** | `2.16 s` | **`67.86*`** (`+90.4%`, `tau=3.63`) | `1.14 / 2.06 GiB` | `8x A720` CPU + DFlash2 (`k=3`) |
| [LFM3-VL-2B](lfm3-vl-2b.md) | GGUF `QAD-Q4_0` + `mmproj-Q8_0` + DFlash2 | **`238.66`** (`567.3 ms` Mali ViT) | `0.83 s` (`384px`) | **`51.48*`** (`+44.0%`, `tau=2.57`) | `2.36 GiB` | `8x A720` + Mali ViT (`0.24`) + DFlash2 (`k=3`) |
| [ZAYA1.5-8B-Diffusion](zaya1.5-8b-diffusion.md) | GGUF `Q4_K_M` | **`169.70`** | `3.02 s` | **`29.38`** GeoMean | `5.73 GiB` | `8x A720` CPU AR plain |
| [LFM2-8B-A1B](lfm2-8b-a1b.md) | GGUF `Q4_K_M` | **`141.49`** med (`152.82` warm) | `3.64 s` | **`30.88`** med (`35.93` warm) | `9.59 GiB` | `8x A720` CPU (+ optional `--pld`) |
| [MiniCPM5-15B-A2.5B](minicpm5-15b-a2.5b.md) | GGUF `Q4_K_M` | **`123.76`** | `4.14 s` | **`21.83`** (`tg128`) | `8.59 + 5.80 GiB` | Direct-C `TNPU0001` (`split112`, `--split-e 64`) |
| [Qwen3.5-35B-A3B](qwen3.5-35b-a3b.md) | GGUF `UD-IQ2_XXS` | **`107.71`** | `4.75 s` | **`17.34`** (`tg128`) | `9.52 GiB` (`9.21 + 10.94` NPU) | `8x A720` CPU + `Q8_0` KV (+ `--pld`) |
| [Qwen4-35B-A3B (`UD-IQ4_NL`)](qwen4-35b-a3b-iq4-nl.md) | 2-shard GGUF `UD-IQ4_NL` | **`95.19`** | `5.38 s` | **`13.96*`** (`tg128`) | `14.82 + 8.59 GiB` | Direct-C `TNPU0001` (`split112`) + `Q8_0` KV + MTP+PLD |
| [Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`)](qwen4-35b-a3b-iq3-xxs.md) | 2-shard GGUF `GSQ-RCO-IQ3_XXS` | **`81.25`** | `6.30 s` | **`17.17*`** (`tg128`) | `11.27 GiB` (`9.16 + 13.28` NPU) | `8x A720` CPU + `Q8_0` KV + Hybrid PLD+MTP |
| [Qwen4-35B-A3B (`GSQ-RCO-IQ2_S`)](qwen4-35b-a3b-iq2-s.md) | 2-shard GGUF `UD-IQ2_S` | **`77.66`** | `6.59 s` | **`15.02*`** (`tg128`) | `9.40 + 12.11 GiB` | Direct-C `TNPU0001` (`split160`) + `Q8_0` KV + MTP+PLD |
| [SmallThinker-21B-A3B](smallthinker-21b-a3b.md) | GGUF `Q3_K_S` | **`78.03`** | `6.56 s` | **`16.58`** (`tg128`) | `9.27 GiB` | `8x A720` CPU `Q3K_FAST` |
| [FLUNG-8B](flung-8b.md) | GGUF `Q5_K_M` (Block-Diff `L=128`) | **`76.09`** | `6.73 s` PF | **`2.43`** CPU / `2.29` NPU GM | `6.25 GiB` | `TNPU0002` (`1536/1536/0`) + `Q8_0` KV, 32-step |
| [Qwen3-30B-A3B](qwen3-30b-a3b.md) | GGUF `Q4_K_M` | **`73.86`** | `6.93 s` | **`17.45`** (`tg128`) | `14.50 GiB` | `8x A720` CPU + `Q8_0` KV (+ `--pld`) |
| [Nanbeige4.3-3B](nanbeige4.3-3b.md) | GGUF `Q4_K_M` (`22L` x2 Loop) | **`56.07`** | `9.13 s` | **`13.77*`** GeoMean | `5.38 + 0.64 GiB` | 3-Way `TNPU0002` FFN + GPU Head (`0.40`) + DFlash2 |
| [SmolSwarm-9B](smolswarm-9b.md) | GGUF `Q4_K_M` (`32L` GDN 3:1 + Vision) | **`45.97`** | `11.14 s` | **`9.15*`** GM (`23.20` `B=4`) | `3.89 + 1.56 GiB` | 3-Way `TNPU0002` + GPU Head (`0.25`) + `Q8_0` KV + PLD |
| [EcoSlop-9B](ecoslop-9b.md) ([EcoGPT](https://ecogpt.com)) | GGUF `Q4_K_M` / `Q8_0` or Base + `--lora` | **`47.23`** (`46.05` `pp1536`) | `10.99 s/doc` | **`5.46 docs/min`** (`41.41` LoRA `Q8_0`) | `3.40 + 1.56 GiB` (`7.43` `Q8_0`) | `TNPU0002` `accel-q4` or `Q8_0` / BF16 `--lora` + `POST /v1/detect` |
| [PrismML Bonsai 2.5 27B](bonsai-2.5-27b.md) | GGUF `PQ2_0-mtp` (Ternary) | **`25.58`** (`25.73` peak) | `20.01 s` | **`8.55*`** GeoMean (`9.37*` math) | `7.36 + 3.13 GiB` | 3-Way `TNPU0002` (`dense-tern`) + Built-in Auto-MTP |
| [Loyal AI Loyal 6GB](loyal-6gb.md) | GGUF `TQ1_0` (Ternary) | **`25.81`** | `19.84 s` | **`8.47*`** GM (**`10.23*`** math) | `9.45 + 3.13 GiB` | 3-Way `TNPU0002` (`dense-tern`) + `Qwen3.8-27B` DFlash2 |
| [Qwen3.8-27B](qwen3.8-27b.md) | GGUF `UD-Q4_K_M` | **`17.14`** | `29.87 s` | **`5.42*`** GeoMean (`5.97*` math) | `11.78 + 5.88 GiB` | 3-Way `TNPU0002` + GPU Head (`0.25`) + DFlash2 |
| [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md) | GGUF `INT4-Q4_K` (`52L` 3:1 SWA/NoPE) | **`13.27`** (`13.23` spec) | `38.57 s` | **`5.61*`** GeoMean (**`6.57*`** math) | `14.74 + 6.80 GiB` | 3-Way `TNPU0002` + GPU Head (`0.12`) + DFlash-2 |
| [SuperMuse Glimmer 1.5](supermuse-glimmer-1.5.md) | 2-shard GGUF `Q4_K_M` (`52L` + 50L ViT) | **`14.20`** (`14.15` spec) | `36.06 s` | **`5.42*`** GeoMean (**`6.71*`** math) | `17.34 + 6.80 GiB` | 3-Way `TNPU0002` + GPU Head (`0.25`) + DFlash-2 + `--mmproj` |
| [Sabi-Noema-1.5](sabi-noema-1.5.md) | GGUF `Q4_K_M` (LoopRes `96L`) | **`10.12`** | `50.57 s` | **`3.91*`** GeoMean (`5.05*` math) | `12.53 + 5.88 GiB` | 3-Way `TNPU0002` + GPU Head (`0.25`) + `Qwen3.8-27B` DFlash2 |
| [Matilda Quokka 1](matilda-quokka-1.md) | GGUF `40B Q4_K_M` (`96L` + Relay) | **`6.79`** | `75.44 s` | **`1.82`** GeoMean | `19.41 + 3.94 GiB` | 3-Way `TNPU0002` FFN + GPU Head (`0.35`) + `Q8_0` KV |
| [Qwen3.8-Flash-Next](qwen3.8-flash-next.md) | 2-shard GGUF `GSQ-RCO-Q2_0` + `.tstream` | **`15.02`** (`16.65` best) | `34.51 s` | **`7.33`** (`tg64`) | `5.53 GiB` (`14 GiB` cache) | A520 NVMe `io_uring` (`--prefetch-mode 4`) + `Q8_0` KV |
| [gpt-oss-120b](gpt-oss-120b.md) | GGUF `MXFP4` + `.tstream` | **`12.58`** (`13.01` best) | `40.73 s` | **`4.67`** (`tg64`) | `15.19 GiB` (`14 GiB` cache) | A520 NVMe `io_uring` (`--prefetch-mode 2`) plain |
| [Anima-Gem-2.9B](anima-gem-2.9b.md) | SafeTensors `Q4_t` / `Q8_0` -> `TNPU0005` | `1.39 s` text | `19.96 s/step` (`512x512`) | **`580.5 s`** 28-step (`7.51 s` VAE) | `1.13 + 0.16 GiB` (`3.46 GiB` HWM) | `TNPU0005` + `8x A720` `Q4_t` (`--sampler dpmpp2m`) |
| [Bonsai 2 (2B / 4B / 9B) Vision](bonsai-2-vision.md) | GGUF `PQ2_0` + `mmproj-Q8_0` / `BF16` | **`326.32`** (2B) / **`124.34`** (4B) / **`64.91`** (9B) | `8.50 / 8.52 / 10.31 s` Mali ViT (`384px`) | **`62.54`** (2B) / **`36.40*`** (4B) / **`25.87*`** (9B MTP) | `1.23 / 2.20 / 3.57 GiB` | `8x A720` + Inverse Hadamard Splice + Mali ViT (`0.24`) + MTP |
| [NVIDIA Nemotron-Labs-Cascade-3-30B-A3B](nemotron-cascade-3-30b-a3b.md) | GGUF `Q4_K_M` (`nemotron_h_moe` 52L) | **`10.83`** (`11.77` peak, `4.82x` SDOT) | `47.3 s` (`pp512`) | **`9.65`** (`10.20` peak; `accel-plain` `gpu_head=0.25`) | `21.8 GiB` (`73.12 MiB` KV) | `8x A720` ARMv9.2 SDOT + Mali GPU Head (`--gpu-head-frac 0.25`) |
| [Ideogram 4](ideogram-4.md) | SafeTensors `NF4` / `FP8` (34L DiT + FLUX.2 VAE) | `15.7 s` txt+ld | **`22.47 s/step`** (`256px`, **`6.08x`**) | **`1.94 s` VAE** (**`29.92x`**), `40.2 s` 1-step E2E | `11.93 GiB` HWM (`0` swap) | `8x A720` `BFMMLA` + zero-copy `mmap` borrow |
