# TriPi benchmarks on CIX P1 (Sky1)

[TriPi documentation](../README.md) · [Docs Index](README.md)

Compare [EcoSlop-9B](#ecoslop-9b-ecogptdualdet-v3-9b-ai-detector--universal-runtime-lora), [SuperMuse Glimmer 1.5](#supermuse-glimmer-15-52l-q4_k_m--50l-vit-vision--3-way-npu--dflash-2), [Anima-Gem-2.9B](#anima-gem-29b-40l-cosmos-dit-text-to-image--zhouyi-v3-tnpu0005--wan-21-bfmmla-vae), [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-52l-31-swarope--fullnope--3-way-npu--dflash-2), [pixelLM-10M](#pixellm-10m-1030m-tokenizer-free-byte-level-looped-video-dit-x-pixelomni-safetensors), [SmolSwarm-9B](#smolswarm-9b-32l-gdn-31--gated-full-attn--vision--b4-batched), the [Six-Model Expansion Scoreboard](#six-model-expansion-scoreboard-quokka-40b-nanbeige43-lfm3-nemotron-bolt-e4b-flung-8b-zaya15), [Roadmap Final Fleet Comparison (`v1.0.0 -> v1.1.0`)](#roadmap-final-fleet-comparison-v100-to-v110), [Sabi-Noema-1.5 LoopRes 96L](#sabi-noema-15-27b-loopres-r2-96-effective-layers), the [Pure-C v1.0.0 Full 5-Complex 15-model scoreboard](#pure-c-v100-full-5-complex-15-model-scoreboard-preserved-baseline), and the [Bonsai 2.5 27B vs Loyal 6GB head-to-head](#prismml-bonsai-25-27b-vs-loyal-ai-loyal-6gb) with the [reference 13-model llama.cpp comparison](#reference-13-model-llamacpp-comparison), then check [Gemma against LiteRT-LM](#gemma-4-e2b-versus-google-litert-lm), [27B dense models](#cooperative-inference-on-27b-dense-models) or [two concurrent agents](#two-concurrent-agents). Separate experiments use different prompts and configurations, so their rates can differ from the headline run.

All measurements below were collected on a 32 GB CIX P1 (Sky1 / CD8180) system (Orange Pi 6 Plus reference board) with `./scripts/perf_mode.sh on`. For models larger than RAM, see [NVMe streaming](NVME_STREAMING.md). For long prompts, see [RULER 128K](LONG_CONTEXT_AND_RECALL.md). For statistically rigorous fresh-process A/B comparisons with interleaved ABBA/BAAB ordering, default 3-pair A/A noise calibration, 95% Student-t CI, and phase breakdown, run `./build/tripi-bench --paired-ab <target> --env-a "..." --env-b "..."`.

## `v1.12.0`–`v1.14.0` Additions (LFM3-1.7B DFlash2 `B=16`, LFM3-VL-2B Vision, Async I/O Pipeline, Adaptive-`k` Prior Reuse, Ideogram 4 Zero-Copy `mmap` & Tier 1–3 Auto-Recall)

Clean idle paired A-B-B-A verification (`LTO=1` + `liburing` builds, `./scripts/perf_mode.sh on`, 100% bit-exact parity across all suites):

| Model / Mode | Measured Result (`CIX P1`) | Notes |
| :--- | :--- | :--- |
| **Adaptive-`k` (`TRIPI_SPEC_ADAPTIVE_K=1`, `v1.12.2`)** (`qwen3-30b-a3b-cpu-spec`, `--blocks 4 --aa-blocks 3`) | `15.85` → **`16.44 tok/s`** (**`+3.77%` mean / `+4.43%` median**, `sym`) / **`+3.71%`** (`asym`) | **`verdict=keep`** (`95% CI [+1.48%, +6.06%]`, AA noise `0.69%`, `prompt_hash_match=true`); shared right-censored acceptance + Beta 1-SE parking + engine-local `TriPiSpecEconPrior` |
| **Same-Engine `spec_prior` ABBA (`v1.12.2`)** (`Qwen3-30B-A3B + dspark`, `tripi-server --max-prefix-slots 0`) | Warm reqs #2–5: `19.88` → **`20.78 tok/s`** (**`+4.52%`**, steady `20.23 → 21.05`, **`+4.1%`**) | Controlled ABBA (`0,1,1,0` × 5 reqs, `100%` bit-exact across all 20 reqs); isolates `spec_prior` reuse from OS warmup |
| **Cross-Model Adaptive-`k` ABBA (`v1.12.2`)** (`qwen4-35b-rco-cpu-spec`, `--blocks 3 --aa-blocks 3`) | `12.56` vs `12.50 tok/s` (**`-0.49%` mean / `-0.08%` median**, `95% CI [-1.69%, +0.70%]`) | `verdict=inconclusive` (`prompt_hash_match=true`, AA SD `0.59%`); zero regression on already-tuned MTP `k=3` (confirms keeping `TRIPI_SPEC_ADAPTIVE_K` opt-in) |
| **Cold-Cache PLE `MADV_POPULATE_READ` (`v1.12.2`)** (`Qwen3.8-Flash-Next`, `drop_caches` before every run) | `MODE=1` (default): `427.7 ms` load / **`9,737.7 ms ±3 ms`** cold prefill (`MODE=2`: `9,776.3 ms`) | Mirrored `0,1,2,2,1,0` (`32/32` bit-exact across all 6 cold runs); neutral vs `MODE=2` with lowest jitter |
| **Live `--recall-eval` & Tier 1–3 Recall (`v1.13.0`)** (`SmolSwarm-9B + NPU`, `--tmax 2048`, `--index-dir csrc --recall-auto`, `172` files / `7,720` chunks) | **`100%` `recall_at_k`** (`0%` → `100%`), **`100%` `span_coverage`** (`66.7%` → `100%`), **`100%` HTTP 200**, **`66.7%` `task_pass_rate`** (`2/3`); cold index **`6.61 s`** (`38.6x`), `POST /v1/recall/reindex` **`4.50 ms`** | `TRM1` v2 sidecar + sub-tokenization + multi-signal re-ranking + deferred bulk flush + casual cutoff (`min_score=2.50`, `avg_injected_tokens=1,034.7`, `embed_dim=128`); verified across OpenAI, Ollama `/api/chat`, tool calling, `tripi-cli`, and `scripts/tripi_recall_mcp.py` |
| **LFM3-1.7B + DFlash2 `B=16` (`v1.14.0`)** (`QAD-Q4_0` & `Q4_K_M`, `8x A720`, `k=3`, `diverse_512`) | `QAD-Q4_0`: **`67.86* tok/s`** (**`+90.4%`**, `1.90×` vs `35.65` plain, `tau=3.63`); `Q4_K_M`: **`55.57* tok/s`** (**`+67.7%`** vs `33.14` plain, `tau=3.02`) | Full 16-token noncausal block-diffusion USMMLA (`2×` 8-row tiles) + `V2_ATTN_TILE=128` / Q8_0 / SWA attention parity (`36/36` bit-exact greedy parity across `k=3, 7, 9, 15`) |
| **LFM3-VL-2B Vision + DFlash2 `B=16` (`v1.14.0`)** (`QAD-Q4_0` + `mmproj-Q8_0`, `384×384` -> `144` vis tok) | Mali GPU ViT **`567.3 ms`** (`-17.0%` vs `683.9 ms` CPU), `pp` **`229.20 tok/s`**, `tg128` **`51.48* tok/s`** (**`+44.0%`** vs `35.74` plain, `tau=2.57`), E2E **`3.86 s`** | Native C11 hybrid `8×` gated 3×3 depthwise Conv2d + `6×` 2:1 GQA 2D RoPE ViT + pre-merge `LN(1e-6)` + `GELU_ERF` MLP + Mali-G720 GPU offload (`0.24`); verified OpenAI & Ollama multimodal HTTP 200 |
| **Qwen4 MTP Margin Profiling (`v1.12.2`)** (`Qwen4-35B-A3B` streamed, `TRIPI_MTP_CONF_PROF=1`) | `d0` **`4.12` acc vs `1.46` rej** (`81.0%`), `d1` **`5.63` vs `0.02`** (`93.8%`), `d2` **`4.67` vs `1.40`** (`73.3%`) | `TRIPI_SPEC_MOE_MASK_MTP=0/1` ABBA `64/64` bit-exact across all 4 runs (`2.8x–280x` margin separation) |
| [**Ideogram 4 NF4**](models/ideogram-4.md) (`ideogram-4-nf4-cpu`, `256x256`) | **`22.47 s/step`** DiT (**`-15.3%`**, **`6.08x`** vs `v1.10.0`) / **`1.94 s`** VAE (**`-24.2%`**, **`29.92x`**) / **`40.23 s`** 1-step E2E (**`-9.5%`**, **`5.69x`**) | Zero-copy `mmap` weight borrow + `MADV_WILLNEED` lookahead on 36-block Qwen3-VL-8B; **`12,214 MiB` HWM** (**`-14.5%` / `-2.07 GiB`** peak RAM vs `v1.11.4`), 4-step `124.00 -> 107.55 s` (`-13.3%`), exact `196,947 B` PNG |
| [**Qwen3.8-Flash-Next**](models/qwen3.8-flash-next.md) (`--stream --cache-gib 14`, `pf0`, warm) | Decode `1.96` → **`2.32 tok/s`** (**`+18.0%`**) / Prefill `8.23` → **`8.32 tok/s`** (**`+1.0%`**) | `64/64` bit-exact; batched `tripi_stream_wait_ready()` + compacted `active_ks` + adaptive `target_chunks` |
| [**Qwen3.8-Flash-Next**](models/qwen3.8-flash-next.md) (`--stream --cache-gib 14`, `pf4`) | Decode `1.47` → **`1.51 tok/s`** (**`+2.9%`**) | `64/64` bit-exact; lock-free `tripi_stream_expire_prefetch()` + exact `prefetch_issued`/`prefetch_requested_bytes` rollback |
| [**Qwen4-35B-A3B**](models/qwen4-35b-a3b-iq3-xxs.md) (`--stream --cache-gib 4`, plain `pf4`) | Warm decode `6.26` → **`6.47 tok/s`** (**`+3.4%`**, `+21.1%` mean) / Warm prefill **`+1.9%`** | `64/64` bit-exact; unified multi-slot `q4_ple_apply_multi()` + batched completion-driven waves |
| [**Qwen4-35B-A3B**](models/qwen4-35b-a3b-iq3-xxs.md) (`--stream --cache-gib 4`, MTP `pf4`) | Warm decode `6.09` → **`6.25 tok/s`** (**`+2.6%`**, **`+11.6%`** mean) / Prefill **`+0.5%`** | `64/64` bit-exact (`TRIPI_SPEC_GATE=0`) |

## `v1.11.0` Additions (Ideogram 4 `BFMMLA` `5.16x`/`22.67x`, Bonsai-2 9B Vision, Live Gauntlet & PanVK Split-K Probe)

Measured on 32 GB CIX P1 (`Sky1`, `8x Cortex-A720`, `1000 MHz` Mali-G720, `./scripts/perf_mode.sh on`, `LTO=1`; **`31` models / `96` targets** in [`bench/scoreboard.json`](../bench/scoreboard.json), `0` skipped, `0` failed):

| Model / Probe | Measured Result (`CIX P1`) | Notes |
| :--- | :--- | :--- |
| [**Ideogram 4 NF4**](models/ideogram-4.md) (`ideogram-4-nf4-cpu`, `256x256`) | **`26.49 s/step`** DiT (**`5.16x`**) / **`2.56 s`** VAE (**`22.67x`**) / **`54.81 s`** 1-step E2E (**`4.18x`**) | Historical `v1.11.0` baseline (`12,433 MiB` HWM); superseded by `v1.12.0` zero-copy `mmap` borrow above (`22.47 s/step`, `1.94 s` VAE, `40.23 s` E2E, `12,214 MiB` HWM) |
| [**Bonsai 2 9B Vision**](models/bonsai-2-vision.md) (`bonsai-2-9b-vision-cpu`, `384px`) | `11.27 s` ViT / **`64.91 pp`** (`622` tok) / `15.85 tg128` (`e2e 28.86 s`, `3,246 MiB` RSS) | `PQ2_0-MTP` + `mmproj-Q8_0` (`576` visual tokens, `runs=3`) |
| [**Bonsai 2 9B Vision**](models/bonsai-2-vision.md) (`bonsai-2-9b-vision-accel-spec`) | **`10.31 s` ViT (`-8.6%`)** / `64.08 pp` / **`25.87* tg128`** (`+63.2%`, `tau=2.82`, `e2e 24.95 s`) | Mali-G720 ViT (`0.24`) + built-in Auto-MTP (`3,656 MiB` RSS) |
| **Live Agentic Coding Gauntlet** ([`bench/agent_gauntlet_baseline.json`](../bench/agent_gauntlet_baseline.json)) | **`3/3 PASS`** (`43.31 s` total: `13.93 s` / `19.18 s` / `10.19 s`) | `SmolSwarm-9B-Q4_K_M` + Zhouyi V3 NPU via `tripi-server` `v1.11.0` (`run_agent_gauntlet.sh`) |
| **PanVK Split-K Attention Crossover** ([`bench/panvk_splitk_crossover.json`](../bench/panvk_splitk_crossover.json)) | **`24/24` correct** (`max_abs_err <= 5e-6`); `f16 M=1` GPU wins at `2048`/`4096` (`1.20x`/`1.63x`) | Mali-G720 MC10 (Mesa `26.2.8-2`) vs `8x A720` FlashDecoding (`NH=32, NKV=8, HD=128`); CPU stays `1.10x–5.7x` faster at `M=4/8` & `q8_0` (`3.4x–5.7x` on all except `q8_0 M=8 ctx=2048`) |
| **NVMe-Streamed MoE Mask & Prune A/B** (`Qwen4-35B-A3B`, `--stream --cache-gib 4 --mtp`) | `TRIPI_MOE_PRUNE=singleton`: **`6.84 tok/s`** (**`+7.6%`** vs `6.36` warm); `TRIPI_SPEC_MOE_MASK=1`: `100%` bit-exact (`6.03`) | Both strictly opt-in (default OFF); `safehighk`: `6.17 tok/s` (`tau=2.86`) |

## `v1.10.0` Additions (Cascade-3 CPU SDOT `4.4x–4.8x` + Mali GPU Head `+28%`, W2 Runtime Probing, `LTO=1` Default)

Measured on 32 GB CIX P1 (`Sky1`, `8x Cortex-A720`, `32 GB LPDDR5`, `./scripts/perf_mode.sh on`):

| Model / Optimization | Measured Result (`CIX P1`) | Notes |
| :--- | :--- | :--- |
| [**NVIDIA Nemotron-Labs-Cascade-3-30B-A3B**](models/nemotron-cascade-3-30b-a3b.md) (`Q4_K_M`, 52L) | **`10.83 pp512`** (`10.96` best) / **`9.65 tg128`** (`9.80` best, `accel-plain`, `gpu_head=0.25`) | `tripi-bench` `runs=3` (`cpu-plain`: `10.60 pp512 / 9.43 tg128`, peak `11.77 / 10.20`; `gpu_head_dispatches=128`, `21.8 GiB` RSS, `73.12 MiB` KV) |
| **Cascade-3 3-Way Paired 32-tok CLI** (`Q4_K_M`) | FP32 ref `2.19` -> SDOT CPU `6.92` (`3.16x`) -> SDOT+Mali GPU (`0.25`) **`8.88 tok/s`** (`4.05x`) | `32/32` bit-exact SDOT CPU vs Mali GPU head (`0.25`) & GPU-failure CPU fallback; `TRIPI_NH_QUANT_ACT=0` preserves strict FP32 ref |
| **W2 Runtime Placement Probing** (`--placement-autotune`, v2 cache) | `LFM2-8B-A1B`: `src=probe` -> `src=cache` hit -> `STATIC` ignores cache | Positive NPU `jobs_completed` + strict 4/4 GPU decode proofs + `g_v2_pool_ref_mu` isolation |
| **Release `LTO ?= 1` Default** (`Makefile`) | `Qwen3-30B-A3B`: `73.98 pp / 17.55 tg` vs `LTO=0` `74.20 / 17.53` (`0` warnings) | Neutral on `Qwen3-30B-A3B`; `+7.0% pp / +0.8% dec` on `Qwen3.5-35B-A3B` (`+26.8% / +5.9%` with `PGO=use`) |
| **Opt-In Adaptive-`k` & Tail-Skipping MoE Mask** (`--paired-ab`, `aa=3`) | Adaptive-`k`: `-0.96%` (inconclusive); MoE mask: `-0.15%` (inconclusive on resident) | Both kept opt-in default OFF; `Qwen3.5-35B-A3B` Rec #5 skip-tail verified `48/48` bit-exact (`thresh=0.10` & `0.95`) |

### `v1.10.0` `tripi-bench` Scoreboard Additions (`31` Models / `94` Targets in [`bench/scoreboard.json`](../bench/scoreboard.json))

Isolated subprocesses (`LTO=1`, `./scripts/perf_mode.sh on`, `0` skipped, `0` failed):

| Target | Mode | Prefill / ViT / Step | Decode / VAE / E2E | RSS / HWM (MiB) |
| :--- | :--- | :--- | :--- | ---: |
| `nemotron-cascade-3-30b-a3b-cpu-plain` | `8x A720` SDOT (`Q8_0` KV) | `10.60 pp512` (`10.81` best) | `9.43 tg128` (`9.60` best, `p50=104.3 ms`) | `22,361` |
| `nemotron-cascade-3-30b-a3b-accel-plain` | `8x A720` SDOT + Mali GPU Head (`0.25`) | **`10.83 pp512`** (`10.96` best) | **`9.65 tg128`** (`9.80` best, `p50=102.6 ms`, `128` GPU disp) | `22,372` |
| `bonsai-2-2b-vision-cpu` | `PQ2_0` + `mmproj-Q8_0` CPU ViT (`384px`) | `9.40 s` ViT / **`326.32 pp`** (`621` tok) | **`62.54 tg128`** (`e2e 13.36 s`) | `1,202` |
| `bonsai-2-2b-vision-accel` | `PQ2_0` + `mmproj-Q8_0` Mali ViT (`0.24`) | **`8.50 s` ViT (`-9.6%`)** / `324.41 pp` | `62.35 tg128` (**`e2e 12.45 s`**) | `1,255` |
| `bonsai-2-4b-vision-cpu` | `PQ2_0-MTP` + `mmproj-Q8_0` CPU ViT | `9.51 s` ViT / **`124.34 pp`** (`622` tok) | `27.49 tg128` (`e2e 19.06 s`) | `1,970` |
| `bonsai-2-4b-vision-accel-spec` | `PQ2_0-MTP` + Mali ViT (`0.24`) + Auto-MTP | **`8.52 s` ViT (`-10.4%`)** / `124.03 pp` | **`36.40* tg128`** (`+32.4%`, `tau=2.35`, **`e2e 16.99 s`**) | `2,257` |
| `ideogram-4-nf4-cpu` | `9.3B` NF4 DiT + Qwen3-VL-8B + FLUX.2 VAE (`256px`) | **`136.64 s/step`** DiT (`34.31 s` txt+ld) | **`58.10 s` VAE** (`196,947 B` PNG, `4s=639.0 s`) | `12,760` HWM |

## `v1.9.0` Additions (Bonsai 2 Vision, Cascade-3, Ideogram 4 NF4, & Efficiency Wins)

Measured on 32 GB CIX P1 (`Sky1`, `8x Cortex-A720`, `32 GB LPDDR5`) against real checkpoints:

| Model / Optimization | Measured Result (`CIX P1`) | Notes |
| :--- | :--- | :--- |
| [**Bonsai 2 2B Vision**](models/bonsai-2-vision.md) (`PQ2_0` + `mmproj-Q8_0`) | **`237.02 pp`** / **`52.81 tg`** (`11.22 s` ViT, `1,204.7 MiB` RSS) | `384x384` PNG (`606` tokens), exact 3-shape ID |
| [**Bonsai 2 4B Vision**](models/bonsai-2-vision.md) (`PQ2_0-MTP` + `mmproj-Q8_0`) | **`89.02 pp`** / **`25.17 tg`** (`11.07 s` ViT, `1,921.7 MiB` RSS) | OpenAI `/v1/chat/completions` & CLI verified |
| [**NVIDIA Nemotron-Labs-Cascade-3-30B-A3B**](models/nemotron-cascade-3-30b-a3b.md) (`Q4_K_M`, 52L) | **`2.44 pp64`** / **`2.31 tg128`** (`17.85 GiB` RSS, `73.12 MiB` KV) | Native Mamba-2 + ReLU² MoE + GQA, `<think>` parsed |
| [**Ideogram 4 NF4**](models/ideogram-4.md) (`9.3B` DiT + FLUX.2 VAE) | **`196,947 B`** `256x256` RGB8 PNG (`10.5 GB` RSS, `0` swap) | `~18 s` streaming Qwen3-VL-8B + `158.7 s/step` DiT + `97.1 s` VAE |
| **W1 Speculation Auto-Gate** (`TRIPI_SPEC_GATE=1`) | **`+21.4%`** Qwen3-30B-A3B / **`+15.6%`** Nemotron Bolt E4B | Measured committed-token governor, 100% lossless |
| **W2 Placement + W3b NPU DAG Pipelining** | **`+9.1%`** Muse Glimmer 1.5 | Explicit phase placement + multi-job NPU DAG |
| **W10 Cost-Aware Streaming Admission** | **`+1.2%`** throughput / **`-759 MiB` RSS** on `gpt-oss-120b` | Unbiased conditional prefetch + measured exposed I/O |
| **R3 LTO + PGO Build Target** | **`+5.9%`** decode / **`+26.8%`** prefill / **`-49.4%` `.text`** | Compiler profile-guided optimization on ARMv9.2 |

## EcoSlop-9B (`ecogpt/dualdet-v3-9b` AI Detector + Universal Runtime LoRA)

Measured on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `2600 MHz` big cores, isolated subprocess per target, `runs=3`, `5/5` PASS, `0` skipped, `0` failed, `0` NPU fallbacks) via `./build/tripi-bench --filter ecoslop-9b` in [`bench/scoreboard.json`](../bench/scoreboard.json) (`28` models / `87` targets total; upstream model [`ecogpt/dualdet-v3-9b`](https://huggingface.co/ecogpt/dualdet-v3-9b) by [EcoGPT](https://ecogpt.com); `dense-q4t` `TNPU0002` `ff_npu=5632, attn_npu=4096, wo_npu=1536` for `accel-q4`, ARMv9.2 `BF16` `BFMMLA` runtime LoRA for `lora-q8`/`lora-q4`):

| Target | Mode | `pp512` (tok/s) | `pp1536` (tok/s) | `head` (`512` / `1536`) | `doc` (`512` / `1536`) | `docs/min` (`512` / `1536`) | Parity vs BF16 (`max \|dp\|`) | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ecoslop-9b-accel-q4` | Merged `Q4_K_M` + NPU | **`47.23`** (`+44.4%`) | **`46.05`** | `154.1 / 429.3 ms` | **`10.99 / 33.79 s`** | **`5.46 / 1.78`** | `0.0384` (`mean 0.0100`, 8/8 exact) | **`3,485.0 + 1,600.0`** |
| `ecoslop-9b-cpu-q8` | Merged `Q8_0` CPU | `42.88` | `41.88` | `179.8 / 516.9 ms` | `12.12 / 37.19 s` | `4.95 / 1.61` | **`0.0031`** (8/8 exact) | `7,612.6 + 0` |
| `ecoslop-9b-lora-q8` | Unmerged `Q8_0` + BF16 LoRA | `41.41` | `40.53` | `149.1 / 439.5 ms` | `12.54 / 38.39 s` | `4.78 / 1.56` | **`0.0026`** (8/8 exact) | `8,129.0 + 0` |
| `ecoslop-9b-cpu-q4` | Merged `Q4_K_M` CPU | `32.71` | `32.17` | `154.1 / 414.0 ms` | `15.81 / 48.16 s` | `3.80 / 1.25` | `0.0117` (8/8 exact) | `4,670.6 + 0` |
| `ecoslop-9b-lora-q4` | Unmerged `Q4_K_M` + BF16 LoRA | `31.37` | `30.83` | `150.6 / 416.7 ms` | `16.47 / 50.23 s` | `3.64 / 1.19` | `0.0084` (8/8 exact) | `5,129.7 + 0` |

- **BF16 `BFMMLA` runtime LoRA overhead:** On unmerged `Qwen3.5-9B-Base` GGUFs, applying all 248 rank-32 LoRA pairs at runtime adds only `3.4%` (`Q8_0`: `41.41` vs `42.88 tok/s`) to `4.1%` (`Q4_K_M`: `31.37` vs `32.71 tok/s`) overhead vs offline-merged GGUFs while staying `+11%` faster than `F32` LoRA (`40.7` vs `36.7 tok/s` at `L=1536`, `0.0001` probability delta).

## SuperMuse Glimmer 1.5 (52L Q4_K_M + 50L ViT Vision + 3-Way NPU + DFlash-2)

Measured on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `2600 MHz` big cores, `1000 MHz` Mali-G720 GPU, isolated subprocess per target, `runs=3`, `4/4` PASS, `0` skipped, `0` failed, `0` NPU fallbacks) via `./build/tripi-bench --runs 3 --geomean --filter supermuse-glimmer-1.5` in [`bench/scoreboard.json`](../bench/scoreboard.json) (`27` models / `82` targets total; 2-shard `20.14 GB` `Q4_K_M`, `Q8_0` KV `55.25 MiB` @ `tmax=2048`, `dense-q4t` `TNPU0002` with `ff_npu=11264, attn_npu=4096, wo_npu=3328`, Mali-G720 `Q8` `gpu_head_frac=0.25`, zero-shot `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`):

| Target | `pp512` (tok/s) | Warm TTFT | `tg128` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU / GPU | RSS + WBUF (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `supermuse-glimmer-1.5-cpu-plain` (`8x A720`) | `9.05` | `56.57 s` | `2.09` | `2.09` | `2.09 / 2.10 / 2.08` (`1.00`) | `0 / 0` | `18,151.5 + 0` |
| `supermuse-glimmer-1.5-cpu-spec` (CPU + DFlash-2) | `9.05` | `56.59 s` | `3.04*` | `4.24*` (`+102.9%`) | `3.39 / 4.39 / 5.12` (`2.93`) | `0 / 0` | `24,707.6 + 0` |
| `supermuse-glimmer-1.5-accel-plain` (3-Way NPU+GPU) | **`14.20`** (`+56.9%`) | **`36.06 s`** | `2.38` | `2.41` (`+15.3%`) | `2.41 / 2.41 / 2.40` (`1.00`) | `15,028 / 128` | `12,086.5 + 6,968.0` |
| `supermuse-glimmer-1.5-accel-spec` (NPU+GPU+DFlash-2) | **`14.15`** (`+56.4%`) | `36.17 s` | **`4.48*`** | **`5.42*`** (`+159.3%`) | **`4.47 / 5.29 / 6.71`** (`2.86`) | `7,228 / 53` | `17,752.3 + 6,968.0` |

- **Live 50-layer ViT Vision (`mmproj-SuperMuse-Glimmer-1.5-BF16.gguf`):** Encodes a `512x512` PNG at aspect-preserving `532x532` (`361` visual tokens) in `14.64 s` end-to-end (`mmproj` open + Mali-G720 GPU + 8x A720 `BFMMLA` ViT encode + splice), `12.38 tok/s` prefill on `n=520` prompt tokens, `14,683.2 MiB` RSS.

## Anima-Gem-2.9B (40L Cosmos DiT Text-to-Image + Zhouyi V3 `TNPU0005` + Wan 2.1 `BFMMLA` VAE)

Measured on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `2600 MHz` big cores, isolated subprocess per target, `runs=3`, `3/3` PASS, `0` skipped, `0` failed, `0` NPU fallbacks) via `./build/tripi-bench --runs 3 --filter anima-gem-2.9b` in [`bench/scoreboard.json`](../bench/scoreboard.json) (`26` models / `78` targets total; `TNPU0005` `geoms=48,144,288` + `8x Cortex-A720` + A520 async NPU submitter; untiled `512x512` `BFMMLA` VAE runs in `7.51 s`):

| Target | Mode | Load (ms) | Text (ms) | `512x512` Step | `512x512` 28-Step | `512x512` VAE (tiled) | `896x1152` Step | `896x1152` 28-Step | NPU Jobs / Fallbacks | Weights + WBUF (MiB) | Peak HWM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anima-gem-2.9b-cpu-q8` | `8x A720` CPU `Q8_0` | `1,978.2` | `1,963.9` | `26.05 s` | `752.7 s` | `21.40 s` | `152.85 s` | `4,365.9 s` | `0 / 0` | `2,550.0 + 0` | `9,370.4` |
| `anima-gem-2.9b-accel-q8` | NPU+CPU `Q8_0` | `917.3` | `1,422.5` | `22.41 s` | `648.6 s` | `19.86 s` | `152.35 s` | `4,345.6 s` | `53,760 / 0` | `2,207.3 + 342.8` | `4,565.1` |
| `anima-gem-2.9b-accel-q4` | NPU+CPU `Q4_t` | **`468.9`** | **`1,386.7`** | **`19.96 s`** | **`580.5 s`** | **`20.13 s`** | **`144.11 s`** | **`4,115.8 s`** | **`53,760 / 0`** | **`1,158.7 + 166.9`** | **`3,543.9`** |

## Muse Glimmer 1.5 30B (52L 3:1 SWA+RoPE / Full+NoPE + 3-Way NPU + DFlash-2)

Measured on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `2600 MHz` big cores, `1000 MHz` Mali-G720 GPU, isolated subprocess per target, `runs=3`, `4/4` PASS, `0` skipped, `0` failed, `0` NPU fallbacks) via `./build/tripi-bench --runs 3 --geomean --filter muse-glimmer-1.5` in [`bench/scoreboard.json`](../bench/scoreboard.json) (`Q8_0` KV `55.25 MiB` @ `tmax=2048`, `dense-q4t` `TNPU0002` with `ff_npu=11264, attn_npu=4096, wo_npu=3328`, Mali-G720 `gpu_head_frac=0.12`, official `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` with 100% lossless greedy parity):

| Target | `pp512` (tok/s) | Warm TTFT | `tg128` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU Jobs / GPU | RSS + WBUF (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `muse-glimmer-1.5-cpu-plain` (`8x A720`) | `8.54` | `59.97 s` | `2.62` | `2.64` | `2.64 / 2.64 / 2.64` (`1.00`) | `0 / 0` | `14,432.4 + 0` |
| `muse-glimmer-1.5-cpu-spec` (CPU + DFlash-2) | `8.45` | `60.58 s` | `3.76*` | `4.34*` | `3.51 / 4.31 / 5.39` (`2.84`) | `0 / 0` | `20,070.0 + 0` |
| `muse-glimmer-1.5-accel-plain` (3-Way NPU+GPU) | **`13.27`** (`+55.4%`) | **`38.57 s`** | `2.42` | `2.53` | `2.43 / 2.58 / 2.58` (`1.00`) | `15,028 / 128` | `9,402.0 + 6,968.0` |
| `muse-glimmer-1.5-accel-spec` (NPU+GPU+DFlash-2) | **`13.23`** (`+54.9%`) | `38.70 s` | **`4.67*`** | **`5.61*`** (`+112.5%`) | **`4.92 / 5.46 / 6.57`** (`2.95`) | `7,020 / 51` | `15,089.9 + 6,968.0` |

## pixelLM-10M (10.30M Tokenizer-Free Byte-Level Looped Video-DiT x PixelOmni, SafeTensors)

Measured on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `2600 MHz` big cores, isolated subprocess per target, `runs=3`, `4/4` PASS, `0` skipped, `0` failed) via `./build/tripi-bench --runs 3 --filter pixellm-10m` in [`bench/scoreboard.json`](../bench/scoreboard.json) (direct `model.safetensors` + `config.json` loading with no GGUF conversion, `768`-byte max context, `5.26 MiB` KV per stream, primary metric **generated `bytes/s`**, secondary metric token-equivalent/s at `~4 B/tok`):

| Target | Mode | `pp` (`B/s`) | Warm TTFT | `tg120` Median (`bytes/s`) | Best (`bytes/s`) | Token-Eq/s (`~4 B/tok`) | RSS (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pixellm-10m-bf16` | `8x A720` BF16 (`B=1`) | `3,239.4` | `1.86 ms` | `4,915.8` | `4,919.5` | `1,228.9` | `28.5` |
| `pixellm-10m-q8` | `8x A720` `Q8_0` SDOT (`B=1`) | `4,725.6` | `1.27 ms` | **`7,407.6`** | **`7,477.5`** | **`1,851.9`** | `38.0` |
| `pixellm-10m-q8-pld` | `8x A720` `Q8_0` + PLD (`B=1`) | `4,992.5` | `1.21 ms` | `5,787.4` | `5,791.0` | `1,446.8` | `40.2` |
| `pixellm-10m-q8-batch8` | `8x A720` `Q8_0` I8MM (`B=8`) | `4,747.0` | `1.26 ms` | **`17,883.9 agg`** | **`17,912.3 agg`** | **`4,471.0`** | `38.6` |

Additional pixelLM-10M board characterization (`perf_mode.sh on`, `8x A720`, `Q8_0` unless noted):
- **PyTorch BF16 parity & `Q8_0` quality:** Strict BF16 matches PyTorch `global_h`/`pctx` to `0.0000` max diff, `0.12500` worst first-step logit diff across 17 reference traces (EN/JA/ZH/FR/emoji/code, all `len % 6` alignments, empty prompt, embedded `0x00`), held-out byte NLL `2.839582` vs PyTorch `2.838433`. `Q8_0` (with global `W3` `K=1232 -> 1248` zero-padding and `257 -> 264` masked channel heads) holds NLL `2.837501` (`0.0021` delta vs BF16).
- **Worker scaling (`B=1`, `plen=48`, `gen=120`):** BF16 scales from `1,271 B/s` (`1t`) to `2,195` (`2t`), `3,334` (`4t`), `4,281` (`6t`), `4,771` (`7t`), and `4,973 B/s` (`8t`). `Q8_0` SDOT scales from `1,674 B/s` (`1t`) to `3,126` (`2t`), `5,401` (`4t`), `6,452` (`6t`), `6,999` (`7t`), and `7,489 B/s` (`8t`).
- **Continuous batching scaling (wall time incl. prefill, `plen=48`, `gen=120/stream`):** `5,918` (`B=1`), `7,477` (`B=2`), `10,845` (`B=4`), `12,870` (`B=8`), `14,589` (`B=16`), `15,166` (`B=32`), and `15,108 agg B/s` (`B=64`); pure decode at `B=8` reaches `17,883.9 agg B/s`.
- **Prompt lengths, multilingual, & PLD:** Prefill reaches `14,373-14,940 prompt B/s` at `plen=512` (`34-36 ms` TTFT); empty prompt (`plen=0`) decodes at `7,403 B/s` (`7,501 B/s` with PLD at `77.1%` acceptance on repetitive katakana loops), and JA/ZH/FR/emoji/code prompts sustain `7,196-7,471 B/s`. On non-repetitive prose (`pixellm-10m-q8-pld`), adaptive PLD falls back cleanly (`5,787 B/s`).
- **Hardware placement (CPU vs GPU/NPU):** All active `Q8_0` weights (`~7.4 MiB`) plus BF16 KV fit inside CIX P1's `12 MiB` shared L3 cache. Because Mali-G720 coherent dispatch overhead (`16.1 us` x `~150` dependent projections/patch = `2.42 ms/patch`) and Zhouyi V3 `/dev/aipu` submit latency exceed the entire `0.80 ms/patch` A720 latency, L3-resident Cortex-A720 NEON wins across `B=1..64` while keeping GPU and NPU idle.

## SmolSwarm-9B (32L GDN 3:1 + Gated Full-Attn + Vision + B=4 Batched)

Measured on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `2600 MHz` big cores, `1000 MHz` Mali-G720 GPU, isolated subprocess per target, `4/4` PASS, `0` skipped, `0` failed, `0` NPU fallbacks) via `./build/tripi-bench --runs 1 --geomean --filter smolswarm-9b` in [`bench/scoreboard.json`](../bench/scoreboard.json) (`Q8_0` KV auto-default, `dense-q4t` `TNPU0002` with `ff_npu=5632, attn_npu=4096, wo_npu=1536`, Mali-G720 `gpu_head_frac=0.25`):

| Target | `pp512` (tok/s) | Warm TTFT | `tg128` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU Jobs / GPU | RSS + WBUF (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smolswarm-9b-cpu-plain` (`Q8_0` KV) | `31.78` | `16.11 s` | `7.66` | `7.67` | `7.69 / 7.69 / 7.61` (`1.00`) | `0 / 0` | `5,185 + 0` |
| `smolswarm-9b-cpu-spec` (CPU + PLD) | `31.79` | `16.11 s` | `8.12*` | `7.71*` | `7.69 / 7.89 / 7.56` (`1.03`) | `0 / 0` | `5,248 + 0` |
| `smolswarm-9b-accel-plain` (3-Way NPU+GPU) | **`45.97`** (`+44.7%`) | **`11.14 s`** | `8.89` (`+16.1%`) | `8.97` (`+16.9%`) | `8.98 / 8.97 / 8.96` (`1.00`) | `8,768 / 128` | `3,912 + 1,600` |
| `smolswarm-9b-accel-spec` (3-Way NPU+GPU+PLD) | **`45.91`** (`+44.5%`) | `11.15 s` | **`9.37*`** (`+22.3%`) | **`9.15*`** (`+19.3%`) | `8.90 / 9.54 / 9.01` (`1.05`) | `8,064 / 117` | `3,984 + 1,600` |

Additional SmolSwarm-9B engine measurements (`SmolSwarm-9B-Q4_K_M.gguf` unless noted):
- **3-Way NPU + Mali-G720 GPU Head + PLD:** Rebalancing `TNPU0002` to `ff_npu=5632, attn_npu=4096, wo_npu=1536` cuts exposed NPU wait by `~5x` (`2.72 s -> 0.54 s`), lifting `pp512` by `+44.7%` (`31.78 -> 45.97 tok/s`), chat `tg128` GeoMean by `+19.3%` (`7.67 -> 9.15* tok/s`, `10.86* tok/s` on repetitive code-refactoring prompts), and reducing host RSS by `1.27 GiB` (`5,185 -> 3,912 MiB` + `1,600 MiB` WBUF). Published `SmolSwarm-9B-{Q4_K_M,Q8_0}.gguf` files ship 427 tensors (no embedded `blk.32` MTP layer), so `*-spec` uses lossless Two-Level PLD (`--pld`).
- **Q4_K_M vs Q8_0 (CPU plain, `8x A720`):** `Q4_K_M` runs `7.67 tok/s` in `5,116 MiB` RSS vs `Q8_0` at `4.58 tok/s` in `8,301 MiB` RSS.
- **Batched `B=4` decode & GDN+KV turn checkpoints (`tripi_engine_batch_forward`):** `20.08 agg tok/s` on CPU (100% bit-exact vs single-stream) and **`23.20 agg tok/s`** on NPU+GPU (`3.03x` single-stream CPU plain), with `50.76 MiB` serialized GDN+KV turn-boundary checkpoints and exact rollback on partial verify.
- **128K context (`--tmax 131072 --kv-type q8_0`):** Only `8` of `32` layers hold KV, requiring `2,176 MiB` (`2.125 GiB`) KV and `6,064 MiB` total RSS (`0` NPU fallbacks).
- **Vision (`mmproj-BF16.gguf`):** `43.14 tok/s` prefill (`603` tokens), `7.96 tok/s` decode, `0` NPU fallbacks, exact OCR on `smolswarm-banner.png`.
- **4-Agent OpenAI Team Serving (`tripi-server --max-batch 4 --ctx-checkpoints 4`, NPU+GPU, `Q8_0` KV):** Concurrent decode scales from `8.68 tok/s` (`B=1`) to `13.22` (`B=2`) and **`22.16 agg tok/s`** (`B=4`, `2.55x`). Across a 4-agent x 3-turn tool-calling benchmark (`12/12` tool calls), GDN+KV turn-boundary prefix reuse cuts Turn 2/3 TTFT from `30.3 s / 26.7 s` to `3.58 s / 3.47 s` (**`8.46x / 7.70x`** faster) and total end-to-end wall time from `209.9 s` to `91.4 s` (**`2.30x`** faster).

## Six-Model Expansion Scoreboard (Quokka 40B, Nanbeige4.3, LFM3, Nemotron Bolt E4B, FLUNG-8B, ZAYA1.5)

Measured on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `2600 MHz` big cores, `1000 MHz` Mali-G720 GPU, isolated subprocess per target, `16/16` PASS, `0` skipped, `0` failed, `0` NPU fallbacks) via `./build/tripi-bench --runs 1 --geomean` in [`bench/scoreboard.json`](../bench/scoreboard.json):

| Target | `pp512` (tok/s) | Warm TTFT | `tg` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU Jobs / GPU | RSS + WBUF (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `quokka-40b-cpu-plain` (`96L`, `Q8_0` KV) | `6.13` | `83.50 s` | `1.67` (`tg64`) | `1.67` | `1.68 / 1.65 / 1.68` (`1.00`) | `0 / 0` | `23,028 + 0` |
| `quokka-40b-accel-plain` (3-Way NPU+GPU) | **`6.79`** (`+10.8%`) | **`75.44 s`** | **`1.81`** (`tg64`) | **`1.82`** (`+9.0%`) | `1.83 / 1.82 / 1.83` (`1.00`) | `7,296 / 64` | `19,871 + 4,032` |
| `nanbeige-3b-cpu-plain` (`22L` x2 Loop) | `41.88` | `12.22 s` | `8.38` (`tg128`) | `8.85` | `8.87 / 8.85 / 8.83` (`1.00`) | `0 / 0` | `4,948 + 0` |
| `nanbeige-3b-cpu-spec` (CPU + DFlash2) | `41.69` | `12.28 s` | `9.49*` | `12.31*` | `9.33 / 13.85 / 14.44` (`3.06`) | `0 / 0` | `7,254 + 0` |
| `nanbeige-3b-accel-plain` (3-Way NPU+GPU) | **`56.07`** (`+33.9%`) | **`9.13 s`** | `7.79` | `8.30` | `8.36 / 8.30 / 8.23` (`1.00`) | `6,116 / 128` | `3,023 + 660` |
| `nanbeige-3b-accel-spec` (NPU+GPU+DF2) | **`55.62`** (`+33.4%`) | `9.21 s` | `8.36*` | **`13.77*`** (`+55.6%`) | **`12.83 / 13.91 / 14.62`** (`2.73`) | `3,344 / 65` | `5,511 + 660` |
| `lfm3-1.7b-qad-cpu-plain` (`QAD-Q4_0`) | **`236.67`** | **`2.16 s`** | `35.65` | `36.39` | `36.38 / 36.43 / 36.35` (`1.00`) | `0 / 0` | `1,167 + 0` |
| `lfm3-1.7b-qad-cpu-spec` (+DFlash2 `k=3`) | `233.14` | `2.20 s` | **`67.86*`** (`+90.4%`) | — | `diverse_512` (`tau=3.63`) | `0 / 0` | `2,111 + 0` |
| `lfm3-1.7b-q4km-cpu-plain` (`Q4_K_M`) | `207.03` | `2.47 s` | `33.14` | `33.50` | `33.56 / 33.47 / 33.46` (`1.00`) | `0 / 0` | `2,169 + 0` |
| `lfm3-1.7b-q4km-cpu-spec` (+DFlash2 `k=3`) | `204.61` | `2.50 s` | **`55.57*`** (`+67.7%`) | — | `diverse_512` (`tau=3.02`) | `0 / 0` | `3,110 + 0` |
| `nemotron-bolt-e4b-accel-plain` (`TNPU0004`) | **`243.24`** | **`2.10 s`** | `15.86` | `16.29` | `16.35 / 16.24 / 16.27` (`1.00`) | `375 / 3-way` | `3,928 + 2,442` |
| `nemotron-bolt-e4b-accel-spec` (+DFlash `k=3`) | `198.12` | `2.58 s` | `15.09*` | **`20.77*`** (`+27.5%`) | **`21.92 / 20.90 / 19.57`** (`1.69`) | `247 / 3-way` | `5,227 + 2,442` |
| `flung-8b-cpu-plain` (32-step `L=128`) | `73.40` | `6.98 s` PF | `1.85` | **`2.43`** | `2.24 / 2.20 / 2.91` (`4.40`) | `0 / 0` | `6,573 + 0` |
| `flung-8b-accel-plain` (32-step, `TNPU0002`) | **`76.09`** (`+3.7%`) | **`6.73 s`** PF | **`1.92`** (`+3.8%`) | `2.29` | `2.31 / 2.25 / 2.31` (`4.04`) | `2,448 / 0` | `6,396 + 0` |
| `flung-8b-accel-64step` (64-step, `TNPU0002`) | `75.99` | `6.74 s` PF | `1.04` | `1.39` | `1.23 / 1.25 / 1.74` (`2.45`) | `4,284 / 0` | `6,483 + 0` |
| `zaya1.5-8b-cpu-plain` (`8x A720` AR) | **`169.70`** | **`3.02 s`** | **`28.92`** | **`29.38`** | **`29.52 / 29.33 / 29.29`** (`1.00`) | `0 / 0` | `5,871 + 0` |
| `zaya1.5-8b-accel-plain` (`TNPU0001`+GPU AR) | `108.26` | `4.73 s` | `26.65` | `26.86` | `27.13 / 26.88 / 26.58` (`1.00`) | `40 / 128` | `5,950 + 2,640` |
| `zaya1.5-8b-accel-sf` (opt-in `single_forward`) | `108.49` | `4.72 s` | `8.00*` | `7.83*` | `7.41 / 7.82 / 8.30` (`1.77`) | `40 / 66` | `6,024 + 2,640` |

Notes on the 6-model measurements:
- **Matilda Quokka 1 (`40B`, `96L` + FP32 Affine Relay):** 3-Way NPU (`dense-q4t`, `ff_npu=5376`) + Mali-G720 GPU head accelerates both prefill (`+10.8%` to `6.79 pp512`) and decode (`+9.0%` to `1.82 tok/s` GeoMean) while dropping host RSS by `3.1 GiB` (`23.0 -> 19.9 GiB` + `4.0 GiB` WBUF) so the full 40B model runs cleanly inside 32 GB RAM.
- **Nanbeige4.3-3B (`22L` x2 Loop + DFlash2):** FFN-only NPU pack (`ff_npu=6144`, `660 MiB` WBUF) + Mali-G720 GPU head + official `Nanbeige4.3-3B-DFlash2` speeds up `pp512` by `+33.9%` (`41.88 -> 56.07`) and chat `tg128` GeoMean by `+55.6%` (`8.85 -> 13.77*`, `14.62*` math).
- **LFM3-1.7B (`QAD-Q4_0` + DFlash2 `B=16`):** Runs `236.67 pp512` (`2.16 s` TTFT) and `35.65 tok/s` plain (`1.14 GiB` RSS), accelerating to **`67.86* tok/s`** (`+90.4%`, `tau=3.63`, 36/36 bit-exact greedy parity) with `LFM3-1.7B-DFlash2-Q4_K_M` (`k=3`); CPU-only is optimal due to its `128K` vocabulary and compact 1.7B footprint. See also [LFM3-VL-2B](models/lfm3-vl-2b.md) (`567.3 ms` Mali-G720 ViT + `51.48* tok/s` decode).
- **NVIDIA Nemotron-3.5-Bolt-E4B-4GB (`TNPU0004` + Vision + DFlash):** Runs on TriPi's generalized 4-Complex Gemma-4 E4B NPU bundle (`42L`, `own=24`, `H=2560`, `2.44 GiB` WBUF) with `Q4_g128` 3-way GPU LM head (`243.24 pp512` plain; `20.77* tok/s` GeoMean with DFlash `k=3`, `+27.5%` vs plain) and verified `proj_dim=2560` vision encoding.
- **FLUNG-8B (Continuous-Latent Flow-Matching Block-Diffusion `L=128`):** Emits an entire `128`-token block after 32 or 64 ODE denoising passes (`6.73 s` 512-token prompt prefill; `73.5 s` total to first completed 128-token block at 32 steps). A balanced 16% NPU / 84% CPU `TNPU0002` split (`ff_npu=1536, attn_npu=1536, wo_npu=0`) accelerates prefill (`+3.7%` to `76.09`) and `diverse_512` block throughput (`+3.8%` to `1.92 tok/s`), while early stable-stop lifts chat GeoMean to `2.29-2.43 tok/s`.
- **ZAYA1.5-8B-Diffusion (`40L`, `16E top-1` CCA+EDA+Skip MoE):** Because only 1.3B parameters are active per token (`16E top-1`), pure `8x A720` AR (`169.70 pp512`, `29.38 tok/s` GeoMean, `3.02 s` TTFT) beats both `TNPU0001` (`split_e=8`) + GPU head (`26.86 tok/s`) and opt-in `single_forward` parallel diffusion (`8.00* tok/s`, `tau=1.95`, which activates ~16x more experts per step). `single_forward` is therefore opt-in via `--draft-heads` or `TRIPI_ZAYA_SF=1`.

## Roadmap Final Fleet Comparison (`v1.0.0` to `v1.1.0`)

Measured after a clean `make -j8` build on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `2600 MHz` big cores, `1000 MHz` Mali-G720 GPU, isolated subprocess per target, `0` skipped, `0` failed, `0` NPU fallbacks) in [`bench/scoreboard.json`](../bench/scoreboard.json) (43 targets, `runs=2`, `--include-streaming`, plus 14 27B chat `tg128` GeoMean targets across prose, code, and math), compared against the `v1.0.0` release baselines:

### 27B Dense & Ternary Geomean Comparison (`v1.0.0 -> v1.1.0`)

Phase-adaptive `7T <-> 8T` threading (`F9`), calibrated draft widths (`F8`), and 8-core ARMv9.2 ternary verification eliminate the previous NPU-vs-decode trade-off on 27B models:

| Target | `v1.0.0` `pp512` | `v1.1.0` `pp512` | `v1.0.0` `tg128` GM | `v1.1.0` `tg128` GM (`Δ`) | Prose / Code / Math | RSS + WBUF (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bonsai-27b-accel-spec` (NPU + MTP) | `25.25` | **`25.59`** | `6.38*` | **`8.55*`** (**`+34.0%`**) | `8.18 / 8.16 / 9.37` | `7,535 + 3,200` |
| `loyal-6gb-accel-spec` (NPU + DFlash2) | `25.24` | **`25.51`** | `5.64*` | **`8.47*`** (**`+50.2%`**) | `6.93 / 8.56 / 10.23` | `9,896 + 3,200` |
| `loyal-6gb-cpu-spec` (CPU + DFlash2) | `17.55` | `17.17` | `6.49*` | **`8.42*`** (**`+29.7%`**) | `7.21 / 8.04 / 10.29` | `10,224 + 0` |
| `bonsai-27b-cpu-dflash2` (CPU + DFlash2) | `17.44` | `17.44` | `6.34*` | **`8.41*`** (**`+32.6%`**) | `7.41 / 8.74 / 9.19` | `9,134 + 0` |
| `bonsai-27b-accel-dflash2` (NPU + DFlash2) | `25.10` | **`25.45`** | `5.51*` | **`8.37*`** (**`+51.9%`**) | `7.38 / 8.73 / 9.10` | `8,598 + 3,200` |
| `bonsai-27b-cpu-spec` (CPU + MTP) | `17.41` | `17.15` | `8.23*` | **`8.27*`** (`+0.5%`) | `7.73 / 8.00 / 9.14` | `7,625 + 0` |
| `bonsai-27b-accel-plain` (NPU plain) | `25.15` | **`25.73`** | `4.95` | **`5.32`** (**`+7.5%`**) | `5.33 / 5.32 / 5.32` | `7,036 + 3,200` |
| `loyal-6gb-accel-plain` (NPU plain) | `25.45` | **`25.76`** | `4.76` | **`5.17`** (**`+8.6%`**) | `5.17 / 5.17 / 5.17` | `7,599 + 3,200` |
| `qwen3.8-27b-accel-spec` (NPU+GPU+DF2) | `16.65` | **`17.08`** | `4.30*` | **`5.42*`** (**`+26.0%`**) | `4.77 / 5.60 / 5.97` | `12,721 + 6,016` |
| `qwen3.8-27b-cpu-spec` (CPU + DF2) | `11.54` | **`11.70`** | `4.01*` | **`4.54*`** (**`+13.2%`**) | `4.16 / 4.78 / 4.72` | `17,722 + 0` |

### Key Fleet-Wide Deltas (`diverse_512`, `runs=2`)

| Target | `v1.0.0` `pp512` -> `v1.1.0` | `v1.0.0` `tg` -> `v1.1.0` (`Δ`) | Notes |
| :--- | ---: | ---: | :--- |
| `gemma4-fast-accel-spec` (DSpark) | `419.74 -> 406.97` | `34.06 ->` **`42.47`** (**`+24.7%`**) | `F8` auto `k=3` (`M=4` NPU graph) |
| `gemma4-balanced-accel-spec` (DSpark) | `397.19 -> 396.23` | `29.12 ->` **`38.07`** (**`+30.7%`**) | `F8` auto `k=3` |
| `gemma4-lossless-accel-spec` (DSpark) | `292.63 -> 291.71` | `21.37 ->` **`28.29`** (**`+32.4%`**) | `F8` auto `k=3` (100% bit-exact) |
| `qwen3-30b-a3b-cpu-spec` (DSpark) | `72.67 ->` **`73.86`** | `9.75 ->` **`13.17`** (**`+35.1%`**) | `F8` auto `k=2` + `F22` GQA |
| `qwen3.5-35b-a3b-cpu-spec` (DSpark) | `112.19 -> 107.71` | `14.07 ->` **`15.55`** (**`+10.5%`**) | `F8` auto `k=2` + `F22` GQA |
| `qwen3.5-35b-a3b-accel-spec` (NPU+DSpark) | `103.69 ->` **`107.17`** | `14.00 ->` **`14.97`** (**`+6.9%`**) | `F8` auto `k=2` + NPU prefill |
| `gpt-oss-120b-stream-plain` (NVMe) | `11.60 ->` **`12.58`** (`+8.4%`) | `4.25 ->` **`4.67`** (**`+9.9%`**) | `F18` priority `io_uring` + `eventfd` |
| `ernie-4.5-0.3b-cpu-plain` | `921.90 -> 921.88` | `85.66 ->` **`90.63`** (**`+5.8%`**) | `F13` trie + `F22` GQA |
| `qwen3-30b-a3b-cpu-plain` | `73.12 -> 71.78` | `16.55 ->` **`17.45`** (**`+5.4%`**) | `F22` GQA (`+35.4%` at 4K ctx) |
| `minicpm5-15b-accel-plain` | `120.76 ->` **`123.76`** | `21.08 ->` **`21.83`** (**`+3.6%`**) | `F22` GQA + Direct-C NPU |
| `qwen3.8-flash-stream-plain` (NVMe) | `14.28 ->` **`15.02`** (`+5.2%`) | `7.45 -> 7.33` (`-1.6%`) | `-4.6 GiB` RSS (`5.53 GiB`), `-15.6%` p99 |

Variance and regression notes:
- **`lfm2-8b-a1b-cpu-plain` (`tg 35.80 -> 30.88` median):** Cold page-cache run 1 (`tg_min=25.83`) averaged into `runs=2`; warm run 2 hit **`35.93 tok/s`** (`+0.3%` vs `v1.0.0`'s `35.82`).
- **`qwen4-35b-iq4nl-accel-spec` (`tg 15.37 -> 13.96`):** `pp512` improved (`94.50 -> 95.19`) and `pass_p50_ms` was unchanged (`138.8 ms`), while `tau_med` shifted `2.153 -> 1.954` on one tie-break (`qwen4-35b-rco-accel-spec` and `qwen4-35b-iq2s-accel-spec` held identical `tau_med` `1.924` and `2.396`).
- **Reversibility toggles for changed defaults:** `--drafter-k 7` (reverts `F8`), `TRIPI_SCHED_MIXED_PF_CHUNK=511` (reverts `F16`), `TRIPI_STREAM_F18=0` (reverts `F18`), `TRIPI_SHA256_SCALAR=1` (reverts `F10`), `TRIPI_VIS_GPU_F16=0` / `TRIPI_VIS_GPU_Q80=0` (reverts `F11`), `TRIPI_F9_PHASE_THREADS=0` (reverts `F9`), `TRIPI_W2_FUSED_TOPK=0` (reverts `W2`), and `--no-spec` (disables automatic built-in MTP in `tripi-cli`/`tripi-server`).

## Sabi-Noema-1.5 (27B LoopRes R=2, 96 Effective Layers)

`sabicap/sabi-noema-1.5` (`Q4_K_M`, `15.45 GiB`) fine-tunes Qwen3.8-27B with LoopRes recurrent-depth routing (`R=2`, looping physical middle layers `16..47` a second time through a trained FP32 8-head depth-attention router with separate `A_FULL` Pass-2 KV and Gated DeltaNet states -> `96` effective layers). TriPi enforces LoopRes fail-closed (never silently skipping Pass 2), reuses the exact 64-layer Zhouyi V3 NPU WBUF (`6,016 MiB`, zero extra NPU memory, bit-compatible with Qwen3.8-27B's weight-free `TNPU0002` graph), and pairs directly with the stock `Qwen3.8-27B-DFlash2` drafter without retraining (`16/16` exact greedy parity).

Measured on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, isolated subprocess per target, `0` skipped, `0` failed, `0` NPU fallbacks) in [`bench/scoreboard.json`](../bench/scoreboard.json) (`diverse_512`, `runs=2`, and 3-prompt chat `tg128` GeoMean across prose, code, and math):

| Target | `pp512` (tok/s) | Warm TTFT | `tg64` (`diverse_512`) | `tg128` GeoMean | Prose / Code / Math (`tau_gm`) | NPU Jobs / GPU | RSS + WBUF (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sabi-noema-1.5-cpu-plain` (`8x A720`) | `6.15` | `83.21 s` | `1.70` | `1.71` | `1.71 / 1.72 / 1.71` (`1.00`) | `0 / 0` | `15,685 + 0` |
| `sabi-noema-1.5-cpu-spec` (CPU + DFlash2 `k=3`) | `6.14` | `83.32 s` | `2.55*` | `2.88*` | `2.26 / 2.95 / 3.59` (`2.69`) | `0 / 0` | `17,788 + 0` |
| `sabi-noema-1.5-accel-plain` (3-Way NPU+GPU) | **`10.12`** | **`50.57 s`** | `1.79` | `1.79` | `1.75 / 1.76 / 1.86` (`1.00`) | `14,400 / 64` | `10,908 + 6,016` |
| `sabi-noema-1.5-accel-spec` (3-Way NPU+GPU+DF2 `k=3`) | **`10.00`** | **`51.20 s`** | **`3.62*`** | **`3.91*`** | **`3.11 / 3.80 / 5.05`** (`2.66`) | `9,408 / 26` | `12,832 + 6,016` |
| *Ref: `qwen3.8-27b-accel-spec` (64L, NPU+GPU+DF2 `k=3`)* | `17.08` | `29.98 s` | `3.95*` | `5.42*` | `4.77 / 5.60 / 5.97` (`2.55`) | `5,888 / 28` | `12,721 + 6,016` |

- **3-Way NPU + Mali-G720 GPU Head + DFlash2** speeds up `pp512` by **`+64.6%`** (`6.15 -> 10.12 tok/s` plain, `10.00` spec) and chat `tg128` GeoMean by **`+129%`** over CPU plain (`1.71 -> 3.91* tok/s`, **`+35.8%`** over CPU+DFlash2 `2.88* tok/s`) while reducing host RSS by `2.8 GiB` (`15.3 -> 12.5 GiB` + `5.88 GiB` NPU WBUF).
- **Auto `drafter_k=3` (`M=4`) vs wider blocks:** Empirical sweep across prose/code/math confirmed auto `k=3` wins GeoMean (`+7.6%` vs `k=5`, `+8.0%` vs `k=7`), while `--drafter-k 7` reaches `5.57* tok/s` on math-heavy prompts.

## Pure-C v1.0.0 Full 5-Complex 15-Model Scoreboard (Preserved Baseline)

Measured on 32 GB CIX P1 (Sky1 / CD8180, `./scripts/perf_mode.sh on`, `2600 MHz` big cores, `1000 MHz` Mali-G720 GPU, isolated subprocess per target) using [`csrc/tripi_bench.c`](../csrc/tripi_bench.c). All **43 targets across 15 models** passed with **`0` failures and `0` NPU fallbacks** (latest fleet values live in [`bench/scoreboard.json`](../bench/scoreboard.json)).

| Target | Track | Load | Cold TTFT | `pp512` med | Warm TTFT | `tg` med (`GeoMean`) | `tau` | NPU Jobs / GPU | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ernie-4.5-0.3b-cpu-plain` | `cpu-plain` | `0.17 s` | `0.75 s` | `921.90` | `0.56 s` | `85.66` (`tg128`) | `1.00` | `0 / 0` | `852 + 0` |
| `lfm2-8b-a1b-cpu-plain` | `cpu-plain` | `0.05 s` | `3.39 s` | `155.42` | `3.29 s` | `35.80` (`tg128`) | `1.00` | `0 / 0` | `9,779 + 0` |
| `smallthinker-21b-cpu-plain` | `cpu-plain` | `0.16 s` | `7.81 s` | `77.62` | `6.60 s` | `16.52` (`tg128`) | `1.00` | `0 / 0` | `9,503 + 0` |
| `minicpm5-15b-cpu-plain` | `cpu-plain` | `0.08 s` | `5.24 s` | `104.59` | `4.90 s` | `21.04` (`tg128`) | `1.00` | `0 / 0` | `9,061 + 0` |
| `minicpm5-15b-accel-plain` | `accel-plain` | `5.51 s` | `9.93 s` | **`120.76`** | `4.24 s` | **`21.08`** (`tg128`) | `1.00` | `54 / 0` | `8,843 + 5,940` |
| `minicpm5-15b-accel-spec` | `accel-spec` | `3.45 s` | `7.70 s` | **`122.00`** | `4.20 s` | `20.56*` (`tg128`) | `1.01` | `54 / 0` | `8,901 + 5,940` |
| `qwen3-30b-a3b-cpu-plain` | `cpu-plain` | `0.78 s` | `9.64 s` | `73.12` | `7.00 s` | `16.55` (`tg128`) | `1.00` | `0 / 0` | `14,893 + 0` |
| `qwen3-30b-a3b-cpu-spec` (DSpark) | `cpu-spec` | `3.90 s` | `13.03 s` | `72.67` | `7.05 s` | `9.75*` (`tg128`) | `1.95` | `0 / 0` | `14,807 + 0` |
| `qwen3.5-35b-a3b-cpu-plain` | `cpu-plain` | `6.49 s` | `12.75 s` | `110.31` | `4.64 s` | `16.99` (`tg128`) | `1.00` | `0 / 0` | `9,740 + 0` |
| `qwen3.5-35b-a3b-cpu-spec` (DSpark) | `cpu-spec` | `4.90 s` | `11.49 s` | **`112.19`** | `4.56 s` | `14.07*` (`tg128`) | `2.27` | `0 / 0` | `10,255 + 0` |
| `qwen3.5-35b-a3b-accel-plain` | `accel-plain` | `10.36 s` | `15.47 s` | `105.14` | `4.87 s` | **`17.01`** (`tg128`) | `1.00` | `40 / 0` | `9,403 + 11,200` |
| `qwen3.5-35b-a3b-accel-spec` (DSpark) | `accel-spec` | `18.69 s` | `23.95 s` | `103.69` | `4.94 s` | `14.00*` (`tg128`) | `2.27` | `40 / 0` | `10,291 + 11,200` |
| `qwen4-35b-rco-cpu-plain` | `cpu-plain` | `0.28 s` | `8.17 s` | `81.02` | `6.32 s` | `12.13` (`tg128`) | `1.00` | `0 / 0` | `11,355 + 0` |
| `qwen4-35b-rco-cpu-spec` (PLD+MTP) | `cpu-spec` | `0.18 s` | `6.78 s` | `79.87` | `6.41 s` | **`17.26*`** (`tg128`) | `2.95` | `0 / 0` | `11,542 + 0` |
| `qwen4-35b-rco-accel-plain` | `accel-plain` | `14.02 s` | `20.86 s` | `76.08` | `6.73 s` | `11.85` (`tg128`) | `1.00` | `40 / 0` | `9,377 + 13,600` |
| `qwen4-35b-rco-accel-spec` (MTP) | `accel-spec` | `7.68 s` | `14.93 s` | `75.94` | `6.74 s` | `11.65*` (`tg128`) | `1.92` | `40 / 0` | `10,940 + 13,600` |
| `qwen4-35b-iq2s-cpu-plain` | `cpu-plain` | `0.28 s` | `8.26 s` | `77.84` | `6.58 s` | `13.25` (`tg128`) | `1.00` | `0 / 0` | `10,368 + 0` |
| `qwen4-35b-iq2s-accel-spec` (MTP) | `accel-spec` | `8.62 s` | `16.52 s` | `75.58` | `6.77 s` | **`15.09*`** (`tg128`) | `2.40` | `40 / 0` | `9,746 + 12,400` |
| `qwen4-35b-iq4nl-cpu-plain` | `cpu-plain` | `0.24 s` | `8.49 s` | `95.01` | `5.39 s` | `12.20` (`tg128`) | `1.00` | `0 / 0` | `15,784 + 0` |
| `qwen4-35b-iq4nl-accel-spec` (MTP) | `accel-spec` | `8.03 s` | `14.73 s` | `94.50` | `5.42 s` | **`15.37*`** (`tg128`) | `2.15` | `40 / 0` | `15,125 + 8,800` |
| `qwen3.8-27b-cpu-plain` | `cpu-plain` | `0.27 s` | `48.33 s` | `11.68` | `43.82 s` | `2.46` (`tg64`) | `1.00` | `0 / 0` | `15,183 + 0` |
| `qwen3.8-27b-cpu-spec` (DFlash2 `k=7`) | `cpu-spec` | `0.47 s` | `49.72 s` | `11.54` | `44.37 s` | `2.75*` (**`4.01*`** GM) | `3.34` | `0 / 0` | `17,220 + 0` |
| `qwen3.8-27b-accel-plain` | `accel-plain` | `5.53 s` | `36.01 s` | **`16.82`** | `30.44 s` | `2.29` (`tg64`) | `1.00` | `9,600 / 64` | `10,331 + 6,016` |
| `qwen3.8-27b-accel-spec` (DFlash2 `k=7`) | `accel-spec` | `6.99 s` | `38.44 s` | **`16.65`** | `30.75 s` | `3.36*` (**`4.30*`** GM) | `3.01` | `4,992 / 28` | `12,458 + 6,016` |
| `bonsai-27b-cpu-plain` | `cpu-plain` | `0.13 s` | `29.77 s` | `17.56` | `29.16 s` | `5.16` (**`5.23`** GM) | `1.00` | `0 / 0` | `7,167 + 0` |
| `bonsai-27b-cpu-spec` (MTP `k=3`) | `cpu-spec` | `0.15 s` | `29.53 s` | `17.41` | `29.40 s` | `7.32*` (**`8.23*`** GM) | `2.39` | `0 / 0` | `7,657 + 0` |
| `bonsai-27b-cpu-dflash2` (`k=7`) | `cpu-spec` | `0.36 s` | `29.85 s` | `17.44` | `29.36 s` | `6.19*` (**`6.34*`** GM) | `2.87` | `0 / 0` | `9,562 + 0` |
| `bonsai-27b-accel-plain` | `accel-plain` | `2.29 s` | `22.83 s` | **`25.15`** | `20.36 s` | `4.88` (**`4.95`** GM) | `1.00` | `2,240 / 0` | `7,030 + 3,200` |
| `bonsai-27b-accel-spec` (MTP `k=3`) | `accel-spec` | `1.77 s` | `22.18 s` | **`25.25`** | `20.28 s` | `5.71*` (**`6.38*`** GM) | `2.39` | `5,952 / 0` | `5,638 + 3,200` |
| `bonsai-27b-accel-dflash2` (`k=7`) | `accel-spec` | `2.43 s` | `22.95 s` | **`25.10`** | `20.40 s` | `5.24*` (**`5.51*`** GM) | `2.83` | `5,184 / 0` | `9,370 + 3,200` |
| `loyal-6gb-cpu-plain` | `cpu-plain` | `0.30 s` | `29.98 s` | `17.63` | `29.04 s` | `5.01` (**`5.08`** GM) | `1.00` | `0 / 0` | `7,873 + 0` |
| `loyal-6gb-cpu-spec` (DFlash2 `k=7`) | `cpu-spec` | `0.51 s` | `29.78 s` | `17.55` | `29.17 s` | `4.12*` (**`6.49*`** GM) | `3.08` | `0 / 0` | `10,312 + 0` |
| `loyal-6gb-accel-plain` | `accel-plain` | `2.05 s` | `22.21 s` | **`25.45`** | `20.12 s` | `4.70` (**`4.76`** GM) | `1.00` | `2,240 / 0` | `7,727 + 3,200` |
| `loyal-6gb-accel-spec` (DFlash2 `k=7`) | `accel-spec` | `2.72 s` | `23.13 s` | **`25.24`** | `20.29 s` | `3.67*` (**`5.64*`** GM) | `3.04` | `2,368 / 0` | `10,055 + 3,200` |
| `gemma4-fast-accel-plain` | `accel-plain` | `0.86 s` | `2.00 s` | **`665.42`** | `0.77 s` | `27.81` (`tg128`) | `1.00` | `408 / 0` | `1,031 + 0` |
| `gemma4-fast-accel-spec` (DSpark) | `accel-spec` | `0.85 s` | `2.17 s` | `419.74` | `1.22 s` | **`34.06*`** (`tg128`) | `2.54` | `175 / 0` | `1,282 + 0` |
| `gemma4-balanced-accel-plain` | `accel-plain` | `0.80 s` | `1.84 s` | **`620.55`** | `0.83 s` | `26.06` (`tg128`) | `1.00` | `408 / 0` | `1,107 + 0` |
| `gemma4-balanced-accel-spec` (DSpark) | `accel-spec` | `0.84 s` | `2.23 s` | `397.19` | `1.29 s` | **`29.12*`** (`tg128`) | `2.19` | `199 / 0` | `1,363 + 0` |
| `gemma4-lossless-accel-plain` | `accel-plain` | `1.32 s` | `2.87 s` | **`460.02`** | `1.11 s` | `16.78` (`tg128`) | `1.00` | `408 / 0` | `1,752 + 0` |
| `gemma4-lossless-accel-spec` (DSpark) | `accel-spec` | `1.33 s` | `3.18 s` | `292.63` | `1.75 s` | **`21.37*`** (`tg128`) | `2.35` | `187 / 0` | `2,289 + 0` |
| `gpt-oss-120b-stream-plain` (NVMe) | `cpu-plain` | `2.10 s` | `72.03 s` | `11.60` | `44.53 s` | `4.25` (`tg64`) | `1.00` | `0 / 0` | `15,552 + 0` |
| `gpt-oss-120b-stream-spec` (Eagle3) | `cpu-spec` | `2.69 s` | `75.57 s` | `6.88` | `74.59 s` | `1.49*` (`tg64`) | `2.48` | `0 / 0` | `15,534 + 0` |
| `qwen3.8-flash-stream-plain` (NVMe) | `cpu-plain` | `0.44 s` | `40.38 s` | `14.28` | `35.91 s` | `7.45` (`tg64`) | `1.00` | `0 / 0` | `10,536 + 0` |

**Cortex-A520 Pure-C MongrelDB `v0.70.0` Recall (`tripi-bench`):** `80` chunks (`79.8 KB`) ingested in **`20.44 ms`**, FM-Index average query **`0.068 ms`** (`20/20` exact hits), Sparse BM25 average query **`0.111 ms`** (`20/20` exact hits).

## PrismML Bonsai 2.5 27B vs Loyal AI Loyal 6GB

Both models compress the 27B hybrid GDN + Full-Attention `Qwen3.5/3.8-27B` architecture into 6 to 7.5 GB ternary GGUFs (`64` layers: `48` Gated DeltaNet + `16` Gated Full-Attention, `H=5120`, `FF=17408`). TriPi folds Loyal 6GB's `explicit-post` Hadamard signs losslessly into `TQ1_0 -> PQ2_0` trits at load/pack time (cached in `~/.cache/tripi/packs/` for `0.30 s` warm opens) and runs both on the exact same Wave 3.5 `PQ2_0` ARMv9.2 `USMMLA` CPU kernels and `dense-tern` Zhouyi V3 NPU bundles (`ff=8192`, `attn=8064/6144`, `wo=2304`, `0` fallbacks). Latest 27B numbers live in [`bench/scoreboard.json`](../bench/scoreboard.json) (chat `tg128` reasoning-off GeoMean across prose, code, and math at `2600 MHz`).

| Model & Configuration | Disk GGUF | `pp512` (tok/s) | Warm TTFT | `tg128` GeoMean | Prose (`tau`) | Code (`tau`) | Math (`tau`) | RSS + WBUF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Loyal 6GB** CPU Plain (`8x A720`) | `6.16 GB` | `17.63` | `29.04 s` | `5.08` | `5.09` (`1.00`) | `5.08` (`1.00`) | `5.07` (`1.00`) | `7.69 GiB` |
| **Loyal 6GB** 3-Way NPU Plain | `6.16 GB` | **`25.45`** (`25.57` 2-run) | **`20.12 s`** | `4.76` | `4.77` (`1.00`) | `4.77` (`1.00`) | `4.76` (`1.00`) | `7.55 + 3.13 GiB` |
| **Loyal 6GB** CPU + DFlash2 (`k=7`) | `6.16 GB` | `17.55` | `29.17 s` | **`6.49*`** (`3.08`) | `5.25*` (`2.44`) | `6.30*` (`2.95`) | **`8.25*`** (`3.85`) | `10.07 GiB` |
| **Loyal 6GB** 3-Way NPU + DFlash2 (`k=7`) | `6.16 GB` | `25.24` | `20.29 s` | **`5.64*`** (`3.04`) | `4.53*` (`2.40`) | `5.47*` (`2.89`) | **`7.24*`** (`3.85`) | `9.82 + 3.13 GiB` |
| **Bonsai 2.5 27B** CPU Plain (`8x A720`) | `7.54 GB` | `17.56` | `29.16 s` | **`5.23`** | `5.24` (`1.00`) | `5.23` (`1.00`) | `5.22` (`1.00`) | `7.00 GiB` |
| **Bonsai 2.5 27B** 3-Way NPU Plain | `7.54 GB` | **`25.15`** (`25.39` 2-run) | `20.36 s` | `4.95` | `4.96` (`1.00`) | `4.95` (`1.00`) | `4.94` (`1.00`) | `6.87 + 3.13 GiB` |
| **Bonsai 2.5 27B** CPU + DFlash2 (`k=7`) | `7.54 GB` | `17.44` | `29.36 s` | `6.34*` (`2.87`) | `5.31*` (`2.35`) | `6.85*` (`3.10`) | `7.01*` (`3.17`) | `9.34 GiB` |
| **Bonsai 2.5 27B** 3-Way NPU + DFlash2 (`k=7`) | `7.54 GB` | `25.10` | `20.40 s` | `5.51*` (`2.83`) | `4.43*` (`2.23`) | `6.10*` (`3.10`) | `6.19*` (`3.17`) | `9.15 + 3.13 GiB` |
| **Bonsai 2.5 27B** CPU + Native MTP (`k=3`) | `7.54 GB` | `17.41` | `29.40 s` | **`8.23*`** (`2.39`) | **`7.70*`** (`2.23`) | **`7.96*`** (`2.31`) | **`9.11*`** (`2.65`) | **`7.48 GiB`** |
| **Bonsai 2.5 27B** 3-Way NPU + Native MTP (`k=3`) | `7.54 GB` | **`25.25`** | **`20.28 s`** | `6.38*` (`2.39`) | `5.68*` (`2.12`) | `6.31*` (`2.35`) | `7.25*` (`2.70`) | `5.51 + 3.13 GiB` |
| *Ref: Qwen3.8-27B `UD-Q4_K_M` NPU+GPU + DFlash2* | `16.56 GB` | `16.65` | `30.75 s` | `4.30*` (`3.01`) | `3.54*` (`2.44`) | `4.66*` (`3.26`) | `4.84*` (`3.34`) | `12.17 + 5.88 GiB` |
| *Ref: Stock `llama.cpp` 8T (`Q2_0`, external)* | `~9.6 GB` | `2.84` | `180.56 s` | `2.49` (`tg64`) | N/A | N/A | N/A | N/A |

Head-to-head takeaways:
- **Prefill (`pp512`):** Virtual tie with Loyal 6GB edging ahead by `+0.7% to +1.2%` (`25.45-25.57` vs `25.15-25.39 tok/s` on 3-Way Zhouyi V3 NPU, **`8.96x-9.00x`** faster than stock `llama.cpp` `Q2_0`).
- **Plain decode:** Bonsai 2.5 leads by `+3.0%` (`5.23` vs `5.08 tok/s`) because Loyal 6GB stores `96` GDN `ssm_alpha`/`ssm_beta` matrices in `F16` and `output.weight` in `Q3_K` instead of `PQ2_0`.
- **Same-drafter `DFlash2` (`k=7`):** **Loyal 6GB wins** (`6.49*` vs `6.34*` CPU GeoMean, **`8.25*`** vs `7.01*` math) because its predictions stay closer to the upstream `Qwen3.8-27B` teacher (`tau = 3.08` vs `2.87`, math `tau = 3.85` vs `3.17`) while taking **`18.3%` less disk space** (`6.16 GB` vs `7.54 GB`).
- **Overall speculative decode:** **Bonsai 2.5 wins** (`8.23*` GeoMean, **`9.11*` math**, only `7.48 GiB` RSS) because it retains the built-in `blk.64` MTP draft layer that Loyal 6GB strips to fit under 6.2 GB.

## Pure-C baseline 9-target scoreboard (archived)

Measured on 32 GB CIX P1 (Sky1 / CD8180, `./scripts/perf_mode.sh on`, 3 runs per model) using [`csrc/tripi_bench.c`](../csrc/tripi_bench.c) (`make bench`).

| Model / Configuration | Load | Tok512 | `pp512` avg (best) | TTFT | `tg128` avg (best) | `tau` | KV MiB | RSS MiB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ernie-4.5-0.3b-q8` (CPU) | `0.20 s` | `2,367 us` | `1,156.14` (`1,165.72`) | `442.9 ms` | `88.10` (`88.29`) | `1.000` | `36.0` | `853` |
| `lfm2-8b-a1b-q4km` (CPU) | `7.28 s` | `172 us` | `153.56` (`154.12`) | `3,334.3 ms` | `35.67` (`35.75`) | `1.000` | `24.0` | `10,344` |
| `smallthinker-21b-q3ks` (CPU) | `13.01 s` | `932 us` | `79.01` (`79.31`) | `6,480.5 ms` | `16.62` (`16.64`) | `1.000` | `208.0` | `11,825` |
| `qwen3-30b-a3b-q4km` (CPU + PLD) | `0.51 s` | `66 us` | `70.16` (`79.46`) | `7,588.1 ms` | `20.80*` (`21.73*`) | `1.984` | `192.0` | `15,804` |
| `qwen3.5-35b-a3b-cpu` (`Q8_0` KV + PLD) | `5.74 s` | `70 us` | **`114.94`** (`116.02`) | `4,455.1 ms` | **`21.94*`** (`22.24*`) | `1.608` | `21.2` | `10,405` |
| `qwen3.5-35b-a3b-npu` (Direct-C NPU + `Q8_0` KV + PLD) | `15.58 s` | `1,051 us` | `107.21` (`107.84`) | `4,775.9 ms` | `21.93*` (`22.48*`) | `1.716` | `21.2` | `10,139` |
| `qwen4-35b-a3b-cpu-hyb` (2-shard, `Q8_0` KV + Hybrid PLD/MTP) | `0.26 s` | `74 us` | `79.76` (`80.93`) | `6,422.0 ms` | **`18.47*`** (`18.64*`) | `3.231` | `26.5` | `12,154` |
| `qwen4-35b-a3b-npu-hyb` (Direct-C NPU + `Q8_0` KV + Hybrid PLD/MTP) | `14.40 s` | `182 us` | `75.11` (`76.32`) | `6,818.0 ms` | `17.85*` (`21.08*`) | `3.818` | `26.5` | `10,567` |
| `qwen3.5-35b-stream-2g` (NVMe `io_uring_direct`, 2 GiB cache, `mode=4`) | `5.87 s` | `70 us` | `83.66` (`94.81`) | `6,372.6 ms` | `9.85` (`12.43`, `tg64`) | `1.000` | `21.2` | `5,330` |

**Cortex-A520 Pure-C MongrelDB `v0.70.0` Recall (`tripi-bench`):** `80` chunks (`79.8 KB`) ingested in **`13.72 ms`**, FM-Index average query **`0.068 ms`** (`20/20` exact hits), Sparse BM25 average query **`0.110 ms`** (`20/20` exact hits).

### Where Pure C speeds up TriPi vs where LPDDR5 is the ceiling

- **GGUF open & header parse (`10x to 19.6x` faster):** `csrc/tripi_gguf.c` maps tensors with zero heap object creation (`877 ms -> 64 ms` on Qwen3.5-35B; `0.26 s` split 2-shard load on Qwen4-35B).
- **Tokenization (`6.1x to 11.5x` faster):** `csrc/tripi_tokenizer.c` encodes 512 tokens in `66 to 172 us` on Qwen/LFM2 BPE with 100% exact token-ID parity.
- **Direct-C `/dev/aipu` NPU cold-to-ready startup (`2.94x` faster):** Replaying `.tnpu` bundles in `libtripi_npu.so` cuts Qwen4-35B NPU cold-to-ready time from `16.37 s` (Python + TinyGrad + TinyJit warmup) down to `5.57 s` warm / `14.40 s` cold (`14.26 GB` `.tnpu` + GGUF mmap) with 100% bit-exact parity.
- **Why NPU `pp512` sits slightly below CPU on `tripi-bench`'s prompt:** `tripi-bench` builds its 512-token prompt by repeating one ~100-word technical paragraph 5 times. That concentrates routing onto fewer active experts, which pure CPU skips dynamically while the NPU executes its fixed minimum ladder rung (`160` / `208` slots). On diverse real prompts where all 256 experts activate, the 3-way NPU+CPU split overtakes CPU while also saving **`1.59 GiB` host RSS** on Qwen4 (`12,154 -> 10,567 MiB`).
- **Raw `tg128` decode throughput:** Matrix-vector decode was already >99.9% native C (`libtripi_v2.so`) and remains bounded by LPDDR5-6400 memory bandwidth (`~102.4 GB/s` theoretical, `~70.2 GB/s` empirical). Removing Python eliminates interpreter/GIL jitter and startup overhead while pushing `Qwen3.5-35B-A3B` CPU `pp512` to a new high (`114.94 avg / 116.02 best tok/s`).

## Reference 13-model llama.cpp comparison

We measured all 13 configurations on 32 GB CIX P1 (Sky1 / CD8180, LPDDR5, `4096` ctx, reasoning off, `./scripts/perf_mode.sh on`, isolated subprocess per model). Latest TriPi fleet JSON lives in [`bench/scoreboard.json`](../bench/scoreboard.json) and subsystem telemetry in [`bench/`](../bench/).

Rates are tokens per second. `pp512` measures prompt processing for 512 tokens and `tg` measures generation. An asterisk marks [speculative decoding](SPECULATIVE_DECODING.md). The two speedups use the same order. HWM means peak resident memory.

| Model | Stock `llama.cpp` 8T (pp512 / tg) | TriPi (pp512 / tg) | Speedup (pp512 / tg) |
| :--- | ---: | ---: | ---: |
| Gemma 4 E2B-it (`fast`, `4.125 bpw`, KL=0.14) | `182.00 / 21.97` (`Q4_K_M`) | `741.95 / 88.47*` | `4.08x / 4.03x*` |
| Gemma 4 E2B-it (`balanced`, `4.6 bpw`, KL=0.023) | `182.00 / 21.97` (`Q4_K_M`) | `683.66 / 84.11*` | `3.76x / 3.83x*` |
| Gemma 4 E2B-it (`lossless`, `Q8_0`, KL=0.000) | `251.10 / 15.40` (`Q8_0`) | `509.07 / 62.64*` | `2.03x / 4.07x*` |
| Ternary-Bonsai-2.5-27B | `2.84 / 2.49` (`Q2_0`) | `25.36 / 11.34*` | `8.93x / 4.55x*` |
| Qwen3.8-27B | `4.18 / 2.41` (`UD-Q4_K_M`) | `17.13 / 7.41*` | `4.10x / 3.07x*` |
| Qwen3.5-35B-A3B UD-IQ2_XXS | `33.46 / 14.13` | `111.49 / 20.28*` | `3.33x / 1.44x*` |
| Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS | `31.60 / 11.40` | `86.55 / 17.61*` | `2.74x / 1.54x*` |
| Qwen4-35B-A3B UD-IQ4_NL | `49.17 / 10.47` | `99.35 / 18.85*` | `2.02x / 1.80x*` |
| SmallThinker-21B-A3B Q3_K_S | `18.14 / 14.84` | `85.85 / 19.10` | `4.73x / 1.29x` |
| Qwen3-30B-A3B Q4_K_M | `33.10 / 17.42` | `85.53 / 18.45` | `2.58x / 1.06x` |
| LFM2-8B-A1B Q4_K_M | `95.02 / 35.99` | `159.36 / 40.11*-85.45*` | `1.68x / 1.11x-2.37x*` |
| ERNIE-4.5-0.3B-PT Q4_K_M | `355.52 / 119.32` | `877.18 / 142.23` | `2.47x / 1.19x` |
| ERNIE-4.5-0.3B-PT Q8_0 | `464.37 / 92.43` | `1,165.01 / 99.91` | `2.51x / 1.08x` |

Speculative runs used 100% lossless target verification. See the [backend breakdowns](#backend-and-workload-breakdowns) for plain rates and the drafter used by each model.

## Gemma 4 E2B versus Google LiteRT-LM

The [head-to-head run](../bench/litert_lm_op6p_results.json) used the same board with different weight formats and thread counts.

| Engine (on the same 32 GB CIX P1 board) | Weight Quality | `256t` / `512t` / `1024t` Prefill | Plain Decode | Speculative Decode |
| :--- | :--- | ---: | ---: | ---: |
| **Google `LiteRT-LM` CPU** (`4T`, stock) | Lossier 2/4/8-bit mix | `- / - / 100.3` | `18.8 tok/s` | N/A |
| **Google `LiteRT-LM` CPU** (`7T` YNNPACK + MTP) | Lossier 2/4/8-bit mix | `160.1 / - / 137.0` | `22.9 tok/s` | `62.6 tok/s` (`256t`), `59.4` (`1024t`) |
| **`llama.cpp` KleidiAI** (`8T`, `Q4_K_M`) | `Q4_K_M` | `210.2 / 182.0 / -` | `21.97 tok/s` | N/A |
| **`TriPi` (`fast` `q4t-hgsq0`)** | **4.125-bit `Q4_g128` + HGSQ** (`0.14 KL`) | **`811.4`** / **`742.5`** / **`623.1`** | **`31.3 tok/s`** | **`79.4-96.4 tok/s`** |

- `TriPi` beats Google's own `LiteRT-LM` (7T YNNPACK + MTP) on 32 GB CIX P1 by `5.07x` on `256t` prefill (`811.4` vs `160.1`), `4.55x` on `1024t` prefill (`623.1` vs `137.0`), `1.37x` on plain decode (`31.3` vs `22.9`), and `1.49x` on speculative decode, using higher-precision 4.125-bit weights.

## Backend and workload breakdowns

These are the configurations behind the 13 rows above. Rates are in tok/s. Aggregate throughput (`agg`) combines all requests in batch `B`. Geometry-specific results and speedups apply to the named workload.

### Gemma 4 E2B-it (`fast`, `4.125 bpw`, KL=0.14)

5-Complex Hetero (Zhouyi V3 NPU + Mali-G720 GPU + 7x A720 + A520 MongrelDB HNSW + Linlon VPU + DSpark/LiteTree)

`812.66` @ 256t, `120.8` math, `108.8` edit, `81.0` geo6, `30.5` plain. **`94.3` agg `B=2`** *(math `5.50x`)*

### Gemma 4 E2B-it (`balanced`, `4.6 bpw`, KL=0.023)

4-Complex Hetero (Zhouyi V3 NPU + Mali-G720 GPU + 7x A720 + DSpark)

`721.13` @ 256t, `114.2` math, `78.8` geo6, `28.8` plain

### Gemma 4 E2B-it (`lossless`, `Q8_0`, KL=0.000)

4-Complex Hetero (Zhouyi V3 NPU + Mali-G720 GPU + 7x A720 + DSpark)

`531.05` @ 256t, `90.9` math, `59.5` geo6, `17.6` plain

### Ternary-Bonsai-2.5-27B (`PQ2_0-mtp`, `2.125 bpw`, `7.29 GiB` HWM)

3-Way Three-Phase Hetero (Wave 3.5 Lossless `tern` NPU `ff=8192+attn=8064/6144+wo=2304` || 7x A720 `PQ2_0` USMMLA + Mali-G720 GPU Head + MTP/DFlash2 + VPU/GPU ViT)

**`13.57` code**, `13.34` math DFlash2 `k=7`. `11.25` MTP `k=3`. `4.59` hetero / `5.22` CPU plain *(code `5.45x`)*

### Qwen3.8-27B (`UD-Q4_K_M`, `16.56 GB`, `12.84 GiB` HWM)

3-Way Dual-Phase Hetero (`q4t` NPU `ff=9984+attn=6144` || 7x A720 `Q4_K` M16 USMMLA + Mali-G720 GPU Head + MTP/DFlash2 + VPU/GPU ViT)

**`8.64` code**, `7.90` math DFlash2 `k=7`. `5.51` MTP `k=3`. `2.31` plain *(code `3.59x`)*

### Qwen3.5-35B-A3B UD-IQ2_XXS (`qwen35moe`, `split_e=144`, `11.47 GiB` HWM)

3-Way Hetero (NPU Dynamic Ladder `[0..144)` || 8x A720 L1-Fused GDN + Continuous Batching + `jinzex/DSpark`)

`22.21` math DSpark `k=5`, `14.20` plain. **`31.16` agg `B=4` NEON** *(`B=4` `2.21x`)*

### Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (`qwen4exp`, `split_e=128`, `13.06 GiB` HWM)

5-Complex Hetero (Streaming NVMe PLE + L1-Tiled GDN + NPU Ladder `[0..128)` || 8x A720 + Native MTP `blk.40` + HTTP Linlon VPU/GPU ViT)

`18.38` math MTP `k=3`, `10.92` plain. **`28.52` agg `B=4`** *(`B=4` `2.50x`)*

### Qwen4-35B-A3B UD-IQ4_NL (`qwen4exp`, `33.1 GB` → **`17.25 GiB` HWM**)

3-Way Hetero (Streaming PLE + NPU `[0..112)` || 8x A720 `M16` `Q4_K`/`Q5_K`/`IQ4_NL` + LPT + Deterministic `M=1` + MTP)

`19.79` math MTP `k=3`, `10.39` plain

### SmallThinker-21B-A3B Q3_K_S (`smallthinker`, `13.26 GiB` HWM)

8x A720 Compact 4-Row `Q3K_FAST` (`+5.45%` RAM, bit-exact) + LPT + Early Pre-Attn Routing & L2 Prefetch

Generation used 128 tokens (`tg128`).

### Qwen3-30B-A3B Q4_K_M (`qwen3moe`, `17.22 GiB` HWM)

8x A720 `M16` `Q4_K` USMMLA + LPT (or NPU `[0..32)` 3-Way) + Mali-G720 GPU Head + Adaptive WYN/PLD

`Q8_0` 32K KV `-46.9%` RAM, `1.30x-1.62x` faster attn

### LFM2-8B-A1B Q4_K_M (`lfm2moe`, `10.14 GiB` HWM)

8x A720 ShortConv + Prepacked `Q4_g32`/`Q8_i8mm4` + LPT + Packed `v2_moe_sm_task` + Adaptive PLD/Self-Spec

`36.48` plain. **`1.10x-2.34x`** lossless PLD

### ERNIE-4.5-0.3B-PT Q4_K_M (`ernie4_5`, `0.57 GiB` HWM)

8x A720 `USMMLA`/`SMMLA` + Zero-Copy Fused QKV + NEON NORM RoPE & Head Argmax

Generation used 128 tokens (`tg128`).

### ERNIE-4.5-0.3B-PT Q8_0 (`ernie4_5`, `0.93 GiB` HWM)

8x A720 `SMMLA` + Zero-Copy Fused QKV + NEON NORM RoPE & Head Argmax

Generation used 128 tokens (`tg128`).

## Cooperative inference on 27B dense models

The archived runs are in [`bench/bonsai25_27b_results.json`](../bench/bonsai25_27b_results.json) and [`bench/qwen38_27b_results.json`](../bench/qwen38_27b_results.json).

### Dual-Phase NPU and CPU Execution

Across all 64 layers (48 GDN + 16 Gated Full-Attn), the Zhouyi V3 NPU computes `attn_gate [6144, 5120]` / `attn_q[:6144]` concurrently with 7x A720 QKV/Conv1D/L2-norm, then computes `ffn[0..ff_npu)` concurrently with 7x A720 `ffn[ff_npu..17408)`.

Both phases share the same 2-slot ping-pong SMMU buffers with zero extra `slot_map` calls and 7-core `MT_NORMAL_NC` burst reads (`13-16 ms` merge).

### Ternary-Bonsai-2.5-27B (Wave 3.5)

Lossless `PQ2_0-mtp` uses 2.125 bpw with PrismML Hadamard transforms.

- `pp512`: **`25.51 tok/s` (`20.07 s`)** (`+26.7%` vs Wave 1 `20.13 tok/s`. **`8.98x` stock `llama.cpp` `2.84 tok/s`**. `4.34x` fewer AIPU IRQs `29,184 → 6,720`), `pp2048 = 23.89 tok/s`, all-geometry `cos = 0.999915-0.999989` lossless parity.
  Wave 3.5 combines DMA-fused `had_sw_a32d_nrb_src` (`6.0x` faster), geometry-adaptive `attn_npu` (`8064` @ `M>=24` / zero-copy `6144` prefix @ `M<24`), Dual-WO `wo_npu=2304`, hybrid `groupsched` (`M=16/48`) + `zip` (`M<=8`), L1-fused SwiGLU+Hadamard+pack (`TRIPI_PQ48_BLOCK=64`), and 32-row L1-tiled GDN recurrence (`TRIPI_GDN_TILE=32`, also ported bitwise-exact to `Qwen4-35B-A3B` for `77.41 → 78.12 tok/s` 3-way `PP512`).
- `tg128` Plain: **`5.22 tok/s`** (8x A720 CPU `PQ2_0`) / **`4.78 tok/s`** (7x A720 hetero, `M=1` verify latency cut `-35.1%` from `341.2 → 221.5 ms`), **`2.09x` `llama.cpp`** (`2.49`) and **`2.49x` NPU-only** (`2.1`).
- `tg128` Built-in MTP (`k=3`): **`11.59 tok/s` GeoMean** (**`12.29` math**, **`12.01` code**, `10.52` prose. `+11.2%` vs Wave 1 `10.42`), beating Samsung Galaxy S26 Ultra Hexagon NPU (`8.79 tok/s`) by `+31.9%`.
- `tg128` Official `Qwen3.8-27B-DFlash2` (`k=7`): **`11.21 tok/s` GeoMean** (**`13.50-14.24` code**, **`13.18` math**), **`4.50x` GeoMean / `5.72x` code** faster than `llama.cpp`.
- 4-Accelerator Vision VQA: Linlon VPU `62.5 ms` (`RGBM`) → Mali-G720 GPU ViT **`547.1 ms`** (`49` vis toks), Peak RSS/HWM **`7.49 / 8.08 GiB`**.

### Qwen3.8-27B (UD-Q4_K_M, 16.56 GB)

- `pp512`: **`17.18 tok/s`** (`29.81 s`), **`4.11x` `llama.cpp` (`4.18 tok/s`)** and **`10.74x` NPU-only (`1.6 tok/s`)**.
- Built-in MTP (`k=3`): **`5.78 tok/s` GeoMean** (`6.33` code, `5.65` math, `5.40` prose) with **exact greedy parity**.
- Official `Qwen3.8-27B-DFlash2` (`k=7` + PLD, default fastest): **`7.70 tok/s` GeoMean** (**`8.96` code**, **`8.23` math**, `6.20` prose), **exact greedy parity**, **`3.18x` Plain (`2.42 tok/s`)**, **`3.20x` `llama.cpp` (`2.41 tok/s`)**, and **`3.50x`** NPU-only DFlash2 (`2.20 tok/s`).
- 4-Accelerator Vision VQA: Linlon VPU `23.79 ms` → Mali-G720 GPU ViT **`347.9 ms`** (`6.01x` faster than CPU F16), Peak RSS **`15.67 GiB`**.

See the [SoloSpec comparison](SPECULATIVE_DECODING.md) for the adapter-only alternative.

## Two concurrent agents

We ran the unmodified [`github.com/Weschera/qwen4-mac-agents`](https://github.com/Weschera/qwen4-mac-agents) `bench.py --generic` (two concurrent agents, 6 rounds each = 12 `read_file` tool calls + 12 strict `json_schema` evals = 24 graded turns) against TriPi's continuous-batched Qwen4 agent server (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, streaming NVMe PLE, continuous-batching scheduler `--max-batch 4 --coalesce-ms 15`, 8-slot prefix cache + 4 live decode slots for KV+QSA+GDN+Conv+PLE+MTP, batched MTP `blk.40` + lossless structured speculation).

Full JSONs in [`bench/weschera_qwen4_agents_results.json`](../bench/weschera_qwen4_agents_results.json) and [`bench/qwen4_batched_dflash2_results.json`](../bench/qwen4_batched_dflash2_results.json).

| System & Engine | Hardware Class | Agent Wall Time | Accuracy | Prefix Reuse | Peak Memory |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **TriPi Continuous Batched (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`)** | **32 GB CIX P1 (Sky1 / CD8180)** | **`47.49 s`** *(was `53.17 s` serialized)* | **`24/24`** | **`78.2%`** (`8,700 / 11,130`, `avg_pf_B=1.92`, `avg_ver_B=1.87`) | **`13.88 GiB`** |
| `mlx-exl3` (`2.65bpw EXL3` + disk Engram) | Apple M4 Mac mini (24 GB, ~$800) | `33.42 s` | `24/24` | `72.7%` (`8,257 / 11,364`) | `<24 GiB` |
| `mlx-exl3` (`2.65bpw EXL3` + disk Engram) | Apple M4 Max Mac Studio (128 GB, ~$4,000+) | `9.77 s` | `24/24` | `72.7%` | `18.39 GiB` |
| `MLX-Serve 26.12.2` (`oQ4e-mtp`) | Apple M4 Max Mac Studio (128 GB) | `9.27 s` | `24/24` | N/A | `37.16 GiB` |
| `oMLX 0.8.5` (`oQ4e-mtp`) | Apple M4 Max Mac Studio (128 GB) | `7.80 s` | `24/24` | N/A | `36.98 GiB` |

## Continuous batching

- **Continuous Batched Qwen4-35B-A3B Aggregate Decode (`n_gen=128`, `14.46 GiB` Peak HWM, 1-thread bit-exact parity verified):**
  - Plain batched: `B=1` `12.19 tok/s` → `B=2` **`17.32 tok/s`** (`8.66/req`) → `B=4` **`23.03 tok/s`** (`5.76/req`, `1.89x`).
  - Batched Native MTP `blk.40` (`k=2/3`): `B=1` `17.45 / 19.55 tok/s` → `B=2` **`24.35 tok/s`** (`12.18/req`, `acc=0.797`) → `B=4` **`28.52 tok/s`** (`7.13/req`, `acc=0.687`, **`2.39x`** over `B=1` plain, beating official `RadixArk/Qwen4-35B-A3B-Dflash2` `18.51 tok/s` by `+54%` on `GSQ-RCO-IQ3_XXS`).

## NEON stochastic verification

- **Vectorized 8-Core NEON Batched Stochastic Speculative Verify (`tripi_v2_verify_stochastic_batch_f16`, `V=248,320-262,144`, `FP16/FP32`, `k=3/7`, `sparse16`, C/NEON analog of `jundot/omlx#6203`):**
  - `Qwen4-35B-A3B` (`V=248,320`, `topk=20, top_p=0.95`): **`0.097 ms` @ `B=2`** (**`5.88x`** faster than Apple M5 Ultra `0.57 ms`, `4.02x` M4 Max `0.39 ms`), **`0.173 ms` @ `B=4`** (**`2.66x`** M5 Ultra `0.46 ms`, `2.37x` M4 Max `0.41 ms`), **`0.627 ms` @ `B=8`**.
  - **Fleet-Wide Rollout (live-verified on 32 GB CIX P1):**
    - **`Qwen3.5-35B-A3B` ([`csrc/tripi_moe_batch.inc`](../csrc/tripi_moe_batch.inc), [`bench/qwen35_batch_bench.json`](../bench/qwen35_batch_bench.json)):** `B=1` `16.45 tok/s` (`64/64` exact parity) → `B=2` **`21.53 agg tok/s`** (`1.31x`) → `B=4` Greedy **`30.76 agg tok/s`** (`1.87x`) → **`B=4` Stochastic NEON (`T=0.7, p=0.9, k=40`) `31.16 agg tok/s` (`1.89x`, `0.161 ms/step` NEON verify)**.
    - **`Gemma 4 E2B` OpenAI Server ([`bench/gemma4_batch_bench.json`](../bench/gemma4_batch_bench.json)):** `B=1` warm `71.37 tok/s` (`0.092 s` TTFT) → **`B=2` Greedy `94.27 agg tok/s`** (`47.13/req`, `1.32x`) → **`B=4` Greedy `74.20 agg tok/s`** → **`B=4` Shared-System-Prefix `55.60 agg tok/s`** (`83`-token prefix reuse, `4/4` distinct answers). Stochastic `B=1..4` `100%` seed parity (`154/154` NEON calls, `0` NumPy fallbacks), with `V=262,144` NEON microbench at **`0.088 / 0.092 / 0.161 ms`** (`B=1/2/4` FP16, **`45x-79x`** faster than NumPy. `0.096 ms` FP32 `B=1` = **`114.1x`** faster).

## Fleet optimization pass

The [optimization log](../bench/fleet_top10_opt_results.json) tracks changes relative to earlier TriPi builds.

- **SmallThinker-21B-A3B `Q3_K_S`**: Hoisted half-outer `Q3_K` (`31.06 → 69.77`), LPT active-expert scheduling (`-> 81.28`), compact 4-row bit-exact `Q3K_FAST` (`+5.45%` RAM, `-> 85.99 tok/s pp512`, **`2.77x`** vs prior TriPi / **`4.74x`** vs `llama.cpp`), and early pre-attention routing + L2 expert prefetch (`tg128` `14.94 → 19.07 tok/s`, **`+27.6%`**, `32/32` exact).
- **Qwen4-35B-A3B `UD-IQ4_NL`**: `M16` `Q4_K`/`Q5_K` USMMLA + bit-exact `M16` `IQ4_NL` SMMLA + LPT + deterministic `Q4.thr_acc[k]` `M=1` reduction lifted `pp512` `57.81 → 90.78 tok/s` (`94.58` peak, **`+57%..+64%`**) and native `MTP k=3` GeoMean `16.74 → 21.82 tok/s` (**`+30.3%`**, `WYN r=6 + MTP k=3 = 22.28` / `25.20` code, `verify_match=True`).
- **Qwen3-30B-A3B `Q4_K_M`**: `M16` `Q4_K` USMMLA + LPT lifted CPU+GPU `pp512` `55.16 → 86.24 tok/s` (**`+56.3%`**, beating old 3-way hetero `66.72` while saving ~8 GB NPU RAM) and rebalanced 3-way `split_e=32` `65.13 → 84.48 tok/s`. `tg128` reached `18.15 tok/s` (`18.04` PLD / `17.80` WYN+PLD exact with wall-time adaptive controller).
- **LFM2-8B-A1B `Q4_K_M`**: LPT lifted `pp512` `143.38 → 159.31 tok/s` (`+11.1%`). Packed `v2_moe_sm_task` lifted `code_edit` PLD `37.85 → 41.14 tok/s` (`1.16x`) and `open_ended` PLD/self-spec to `75.10-83.11 tok/s` (`2.08x-2.30x`).
- **ERNIE-4.5-0.3B (`Q4_K_M` / `Q8_0`)**: NEON NORM RoPE, zero-copy fused QKV (`q_stride`), NEON `vmaxq_f32` LM-head argmax fast-skip, and parallel prefill prep lifted `Q8_0` `pp512` `1,101.8 → 1,167.1 tok/s` (`+5.9%`, `tg128` `100.5` @ `nt=6`) and `Q4_K_M` `pp512` `840.8 → 881.8 tok/s` (`+4.9%`, `tg128` `142.6` packed / `145.4` native M1).
- *Hardware-Verified Rejection:* Fused whole-expert singletons (`TRIPI_SM_FUSED_SINGLE=1`) regressed LFM2, Qwen3, and Qwen4 verify due to coarse tail stragglers and was locked to default `0`.
