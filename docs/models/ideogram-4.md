# Ideogram 4 (9.3B Single-Stream DiT Text-to-Image)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Weights / Format** | Gated HuggingFace SafeTensors: [`ideogram-ai/ideogram-4-fp8`](https://huggingface.co/ideogram-ai/ideogram-4-fp8) (weight-only FP8 `E4M3FN` + per-row float32 `weight_scale`) and [`ideogram-ai/ideogram-4-nf4-diffusers`](https://huggingface.co/ideogram-ai/ideogram-4-nf4-diffusers) (bitsandbytes `NF4` 4-bit NormalFloat + blockwise `absmax`), plus BF16/F16/F32 SafeTensors and GGUF v2/v3 (`Q8_0`/`Q4_0`) |
| **Licensing** | **Inference code:** Apache 2.0 (`github.com/ideogram-oss/ideogram4` & TriPi `csrc/tripi_ideogram4.{h,c}`). **Model weights:** **Ideogram Non-Commercial Model Agreement** (gated HF access; non-commercial research & evaluation only — review upstream `model_licenses/LICENSE-IDEOGRAM-4-NON-COMMERCIAL` before downloading or deploying) |
| **Architecture / Params** | `Ideogram4Transformer`: **9.3B** single-stream DiT (`34` layers, `emb_dim=4608`, `num_heads=18`, `head_dim=256`, `intermediate=12288` SwiGLU MLP, `adaln_dim=512`, QK-RMSNorm `eps=1e-5`, 3D interleaved MRoPE `rope_theta=5,000,000`, `mrope_section=(24,20,20)`); **Text Encoder:** `Qwen3-VL-8B-Instruct` (text-only, 13-layer hidden-state tap `{0,3,6,9,12,15,18,21,24,27,30,33,35}`, `53,248`-d projected to `4608`); **VAE:** FLUX.2 32-ch KL AutoEncoder (`8x` spatial, `2x2` patching -> `128` latent ch) |
| **Samplers / Presets** | Euler flow-matching with resolution-aware `LogitNormalSchedule` (`mean = mu + 0.5 * ln(H*W / 512^2)`, `logsnr in [-15, 18]`), **asymmetric CFG** (image-only unconditional branch, optional dedicated `unconditional_transformer`), named presets `V4_DEFAULT_20` (20 steps, `mu=0.0, std=1.75`), `V4_QUALITY_48` (48 steps, `mu=0.0, std=1.5`), `V4_TURBO_12` (12 steps, `mu=0.5, std=1.75`), opt-in TeaCache step skipping, zero-dep C11 PNG export |
| **CIX P1 Footprint** | Native on-the-fly dequant keeps weights compact in unified RAM: **NF4** `~4.7 GB` per DiT (`~9.4 GB` cond+uncond, `~14.5 GB` total with Qwen3-VL-8B NF4 + FLUX.2 VAE — fits comfortably in 32 GB CIX P1); **FP8** `~9.3 GB` per DiT (`~18.6 GB` cond+uncond; sequential text-encode -> offload -> DiT recommended on 32 GB) |
| **Native C Implementation** | `csrc/tripi_ideogram4.h`, `csrc/tripi_ideogram4.c`, host test suite `tests/host/test_ideogram4.c` |

## Licensing & Gated Download

Ideogram 4 separates its code and weight licenses:

1. **Code (Apache 2.0):** The reference PyTorch specification at [`github.com/ideogram-oss/ideogram4`](https://github.com/ideogram-oss/ideogram4) and TriPi's native C11 implementation (`csrc/tripi_ideogram4.h`, `csrc/tripi_ideogram4.c`) are licensed under Apache 2.0.
2. **Weights (Ideogram Non-Commercial Model Agreement):** The official HuggingFace checkpoints (`ideogram-ai/ideogram-4-fp8` and `ideogram-ai/ideogram-4-nf4-diffusers`) are **gated** and governed by the **Ideogram Non-Commercial Model Agreement**. You must accept the agreement on HuggingFace and authenticate with `hf auth login` before downloading weights. TriPi never bundles or mocks checkpoint weights.

```bash
# Authenticate after accepting the Ideogram Non-Commercial Model Agreement on HF
huggingface-cli login

# Recommended for 32 GB CIX P1: NF4 4-bit checkpoint
huggingface-cli download ideogram-ai/ideogram-4-nf4-diffusers \
  --local-dir /path/to/ideogram-4-nf4

# Higher precision (FP8 E4M3FN, per-row float32 scales)
huggingface-cli download ideogram-ai/ideogram-4-fp8 \
  --local-dir /path/to/ideogram-4-fp8
```

Expected diffusers-layout directory structure:

```text
/path/to/ideogram-4-nf4/
  transformer/                  # Conditional Ideogram4Transformer shards (.safetensors)
  unconditional_transformer/    # Optional unconditional Ideogram4Transformer for asymmetric CFG
  text_encoder/                 # Qwen3-VL-8B-Instruct (text-only)
  tokenizer/                    # Qwen3-VL tokenizer
  vae/diffusion_pytorch_model.safetensors  # FLUX.2 32-ch KL VAE
```

## Recommended `tripi-cli` & `tripi-server`

```bash
# Recommended CLI: 9.3B NF4 BFMMLA DiT + zero-copy mmap Qwen3-VL-8B + FLUX.2 VAE (256x256)
./build/tripi-cli -m /path/to/ideogram-4-nf4 --image-backend ideogram4 \
  --width 256 --height 256 --steps 4 --seed 42 --threads 8 \
  -p "a warm-lit vintage brass lantern on a wooden desk" --image-out out.png

# Recommended Server: OpenAI POST /v1/images/generations
./build/tripi-server -m /path/to/ideogram-4-nf4 --image-backend ideogram4 \
  --threads 8 --host 127.0.0.1 --port 8000

curl -s http://127.0.0.1:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a warm-lit vintage brass lantern on a wooden desk","size":"256x256","steps":4,"seed":42}'
```

## Verified Architecture & Math

Every operator in `csrc/tripi_ideogram4.c` is verified directly against `ideogram-oss/ideogram4`:

- **13-Layer Qwen3-VL Feature Conditioning (`tripi_i4_concat_qwen3_layers`):** Extracts hidden states from layers `(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)`, stacks to `(13, L, 4096)`, permutes to `(L, 4096, 13)` (interleaved `h * 13 + tap_idx` ordering matching `torch.permute(stacked, (1, 2, 3, 0))`), zeros non-LLM positions, applies `llm_cond_norm` (`RMSNorm`, `eps=1e-6`), and projects via `llm_cond_proj` (`53248 -> 4608`).
- **Single-Stream Sequence & 3D Interleaved MRoPE (`tripi_i4_mrope_compute`):** Concatenates `[text_tokens, image_tokens]` with role embeddings (`embed_image_indicator[0]` for text, `[1]` for image). Text positions are `(i, i, i)`; image patch grid positions are `(65536, r + 65536, c + 65536)` to keep them disjoint from text (`IMAGE_POSITION_OFFSET = 65536`). Interleaved MRoPE (`rope_theta = 5,000,000`, `mrope_section = (24, 20, 20)`) assigns `h` frequencies to `idx ≡ 1 (mod 3)` for `idx < 60` and `w` frequencies to `idx ≡ 2 (mod 3)` for `idx < 60`, with half-split rotary application after QK-RMSNorm (`eps=1e-5`).
- **Transformer Block (`tripi_i4_dit_block_forward`):** Timestep `t ∈ [0, 1]` is scaled by `1e4`, embedded via sinusoidal + 2-layer SiLU MLP (`t_embedding`) and `silu(adaln_proj(t_cond))` (`512`-d). Each block projects `adaln_input` to `4 * 4608` (`scale_msa, gate_msa, scale_mlp, gate_mlp`), applies `1 + scale` and `tanh(gate)`, uses both pre- and post-RMSNorms (`attention_norm1/2`, `ffn_norm1/2`, `eps=1e-5`), block-diagonal `segment_ids` attention masking, and SwiGLU MLP (`w2(silu(w1(x)) * w3(x))`, `intermediate=12288`).
- **Final Layer & Latent Unpatching:** `Ideogram4FinalLayer` applies affine-free `LayerNorm(eps=1e-6)`, multiplies by `1 + adaln_modulation(silu(adaln_input))`, projects `4608 -> 128`, applies the exact 128-channel `LATENT_SCALE`/`LATENT_SHIFT` from `latent_norm.py`, and unpatchifies `2x2` patches (`128 -> 32` ch) into the FLUX.2 32-ch KL VAE decoder (`post_quant_conv`, `conv_in`, `mid` ResNet+Attn+ResNet, 4 upsample stages with `ch=128`, `ch_mult=[1,2,4,4]`, `GroupNorm(32, eps=1e-6)` + SiLU).
- **Asymmetric CFG & Logit-Normal Euler Sampler:** Loops `i = num_steps - 1` down to `0` using Acklam `ndtri` logit-normal timesteps. The conditional branch runs `[text_tokens, image_tokens]`, while the unconditional branch runs **image tokens only** (no text tokens) through `unconditional_transformer` (or falls back to `conditional_transformer` if only one transformer is loaded), combining `v = gw_i * pos_v + (1 - gw_i) * neg_v`.

## CIX P1 Acceleration & TeaCache Tuning

- **Compact Native Weight Storage, ARMv9.2 `BFMMLA` & Zero-Copy `mmap` Borrow (`v1.11.0`–`v1.12.0`):** `I4Linear` retains weights in native FP8 `E4M3FN` (1 B/param + per-row F32 scale) or bitsandbytes `NF4` (0.5 B/param + blockwise absmax) and executes on a persistent `I4ThreadPool` using 4-row × 8-token ARMv9.2 `BFMMLA` GEMM (`tripi_bfmmla_4rows_m8`) with a zero-division block-strided NF4 unpacker (zero extra permanent weight RAM; set `TRIPI_I4_FP32_REF=1` for FP32 reference fallback). In `v1.12.0`, the 36-block / 13-tap Qwen3-VL-8B streaming encoder borrows weights directly from the active `mmap` archive (`borrowed_weight` + alignment check, eliminating ~4.2 GB of redundant copy churn) with page-aligned next-block `MADV_WILLNEED` lookahead, reducing peak RAM by **`-14.5%`** (`-2.07 GiB` HWM) and 1-step E2E wall time by **`-9.5%`** (`40.23 s`, 4-step `-13.3%` to `107.55 s`) vs `v1.11.4`. The FLUX.2 32-ch KL VAE uses L2-blocked threaded `BFMMLA` im2col Conv2D plus threaded GroupNorm and spatial self-attention.
- **32 GB CIX P1 Memory Strategy:**
  - **NF4 (`ideogram-4-nf4-diffusers`):** Run Qwen3-VL-8B first to produce `[L_text, 53248]` conditioning features, release the text encoder, then keep conditional + unconditional DiT (`~9.4 GB`) and FLUX.2 VAE (`~335 MB`) resident in unified RAM.
  - **FP8 (`ideogram-4-fp8`):** Release Qwen3-VL-8B before loading DiT (`~9.3 GB` per transformer); if memory is tight, share `conditional_transformer` for the image-only unconditional branch (`uncond_dit = NULL`) to halve DiT RAM to `~9.3 GB`.
  - **NPU / GPU Offload:** The `4608`-wide GEMMs (`qkv`, `o`, `w1/w2/w3`) align cleanly with 64-byte / 128-byte tile boundaries for Zhouyi V3 `TNPU0005` cooperative N-split alongside `8x Cortex-A720` NEON cores, while `1024x1024` (`64x64 = 4096` image tokens) attention benefits from tiled FP16 Flash-Attention on `8x A720` or Mali-G720 PanVK.
- **TeaCache Step Skipping (`teacache_thresh`):**
  - `0.0` (default): Exact upstream trajectory (no skipped steps).
  - `0.05 – 0.08`: Recommended quality-preserving speedup (~1.3x–1.6x faster DiT on `V4_DEFAULT_20` / `V4_QUALITY_48`); first and final polish steps are always computed.
  - `0.12 – 0.18`: Aggressive speedup (~1.8x–2.2x) for rapid drafting with `V4_TURBO_12`.

## Verified CIX P1 Board Measurements (`ideogram-4-nf4-diffusers`)

Verified end-to-end on a 32 GB CIX P1 (`Sky1`, `8x Cortex-A720`, `32 GB LPDDR5`) against real gated `ideogram-ai/ideogram-4-nf4-diffusers` weights (`16.12 GB`, 27/27 SHA-256 verified files) using native C11 streaming Qwen3-VL-8B NF4 text encoder (36 executed transformer blocks with 13 retained activation taps) + NF4 split-QKV 9.3B DiT + FLUX.2 32-ch KL VAE (`--width 256 --height 256 --steps 4 --seed 42 --threads 8`):

| Metric | Measured (`CIX P1`, `tripi-bench` `v2.0.0`, `warmup=1`, `runs=3`, `LTO=1`, `8x A720 BFMMLA`) | Notes |
| :--- | ---: | :--- |
| **Scoreboard Target** | `ideogram-4-nf4-cpu` | [`bench/scoreboard.json`](../../bench/scoreboard.json) (`./scripts/perf_mode.sh on`, real 4-step `extrapolated=false`) |
| **Output PNG** | `196,947 B` (`256x256` RGB8) | Valid finite non-blank warm-toned RGB (`R=81.7±15.7`, `G=57.4±13.1`, `B=38.8±10.7`), deterministic across runs |
| **Qwen3-VL-8B NF4 Text Encode + Pipeline Load** | **`9.41 s`** (`9,406.38 ms`) | 36 executed transformer blocks / 13 retained activation taps; zero-copy `mmap` weight borrow + `MADV_WILLNEED` lookahead, unmapped before DiT load |
| **9.3B NF4 DiT (cond+uncond CFG)** | **`23.72 s/step`** (`23,724.39 ms/step`, 4 real steps measured) | Persistent `I4ThreadPool` + 4×8 `BFMMLA` GEMM (`10,285.1 MiB` weights, `3,662.6 MiB` steady RSS / `14,887.3 MiB` peak HWM, zero swap) |
| **FLUX.2 32-ch KL VAE Decode** | **`2.36 s`** (`2,355.75 ms`, `256x256`) | L2-blocked threaded `BFMMLA` im2col Conv2D + threaded GroupNorm/Attn; FLUX.2 VAE encoder verified on CIX P1 Gate 4 (`cos=0.999982`) |
| **Real 4-Step End-to-End Wall** | **`109.09 s`** (`109,089.73 ms`, `PNG 0.65 ms`) | Real measured 4-step median across `runs=3` with zero linear step extrapolation (`extrapolated=false`) |

## Host Unit Tests

```bash
cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
  -I csrc tests/host/test_ideogram4.c csrc/tripi_ideogram4.c csrc/tripi_png.c csrc/tripi_json.c \
  -lm -lpthread -o /tmp/test_ideogram4 && /tmp/test_ideogram4
```
