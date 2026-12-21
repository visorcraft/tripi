# NVIDIA Nemotron-Labs-Cascade-3-30B-A3B

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Upstream / License** | `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (HF `NemotronHForCausalLM`, OpenMDW 1.1) |
| **GGUF Architecture** | `nemotron_h_moe` (30B total / ~3B active hybrid Mamba-2 + ReLU2 Sparse MoE + Partial-RoPE GQA) |
| **Layer Pattern (52L)** | `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` (`23` Mamba-2 `M`, `23` Sparse MoE `E`, `6` GQA Attention `*`) |
| **Core Dimensions** | `H=2688`, `V=131072`, `context_length=1048576`, `rms_norm_eps=1e-5` |
| **Mamba-2 SSM (`M`, 23L)** | `conv_kernel=4`, `state_size=128`, `n_groups=8`, `inner_size=4096` (`64` heads × `64` dim), `SiLU`, grouped gated RMSNorm |
| **Sparse MoE (`E`, 23L)** | `128` routed experts (`top-6`, `moe_ff=1856`, non-gated `ReLU²`, sigmoid + `e_score_correction_bias`, `norm_topk_prob=true`, `scale=2.5`) + `1` shared expert (`shared_ff=3712`, `ReLU²`) |
| **GQA Attention (`*`, 6L)** | `32` Q heads, `2` KV heads, `head_dim=128`, partial NeoX RoPE (`rope_dim=84`, `rope_theta=10000`), no FFN on `*` layers |
| **GGUF Quant Footprint** | `~18–22 GiB` (`Q4_K_S` / `Q4_K_M` / `IQ4_XS`); `Cha0tikdxv/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M-GGUF` is `22.83 GiB` (`24.52 GB` mixed `Q4_K`/`Q5_0`/`Q8_0`) |
| **Runtime State + KV** | Constant `47.7 MiB` Mamba-2 state (`46.0 MiB` SSM + `1.7 MiB` conv1d) + only `6.0 KiB/tok` FP16 KV (`3.2 KiB/tok` `Q8_0` KV) |
| **Chat / Reasoning / Tools** | `<\|im_start\|>`/`<\|im_end\|>`, `<think>...</think>`, XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` |

## Verified GGUF Tensor Mapping

Verified directly against `Cha0tikdxv/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M-GGUF` (`401` tensors, GGUF v3, `general.architecture = nemotron_h_moe`):

| Scope | GGUF Tensor Name | GGML Shape (`ne0, ne1, ne2`) | Notes |
| :--- | :--- | :--- | :--- |
| Global | `token_embd.weight` | `[2688, 131072]` | Token embeddings |
| Global | `output_norm.weight` | `[2688]` | Final RMSNorm |
| Global | `output.weight` | `[2688, 131072]` | LM head (untied) |
| Mamba-2 (`M`) | `blk.{i}.attn_norm.weight` | `[2688]` | Pre-SSM RMSNorm |
| Mamba-2 (`M`) | `blk.{i}.ssm_in.weight` | `[2688, 10304]` | Packed `[z(4096), x(4096), B(1024), C(1024), dt(64)]` |
| Mamba-2 (`M`) | `blk.{i}.ssm_conv1d.weight` / `.bias` | `[4, 6144]` / `[6144]` | Depthwise causal conv1d on `[x, B, C]` |
| Mamba-2 (`M`) | `blk.{i}.ssm_dt.bias` | `[64]` | Added before `softplus(dt + dt_bias)` |
| Mamba-2 (`M`) | `blk.{i}.ssm_a` / `blk.{i}.ssm_d` | `[1, 64]` / `[1, 64]` | `ssm_a` is stored pre-negated (`-exp(A_log) < 0`) |
| Mamba-2 (`M`) | `blk.{i}.ssm_norm.weight` | `[512, 8]` | Grouped gated RMSNorm (`8` groups × `512`) |
| Mamba-2 (`M`) | `blk.{i}.ssm_out.weight` | `[4096, 2688]` | Output projection |
| Sparse MoE (`E`) | `blk.{i}.attn_norm.weight` | `[2688]` | Pre-MoE RMSNorm |
| Sparse MoE (`E`) | `blk.{i}.ffn_gate_inp.weight` | `[2688, 128]` | Router logits (`sigmoid`) |
| Sparse MoE (`E`) | `blk.{i}.exp_probs_b.bias` | `[128]` | `e_score_correction_bias` (selection only; weights stay unbiased) |
| Sparse MoE (`E`) | `blk.{i}.ffn_up_exps.weight` | `[2688, 1856, 128]` | 3D stacked routed up-proj (`ReLU²`, non-gated) |
| Sparse MoE (`E`) | `blk.{i}.ffn_down_exps.weight` | `[1856, 2688, 128]` | 3D stacked routed down-proj |
| Sparse MoE (`E`) | `blk.{i}.ffn_up_shexp.weight` | `[2688, 3712]` | Shared expert up-proj (`ReLU²`, non-gated) |
| Sparse MoE (`E`) | `blk.{i}.ffn_down_shexp.weight` | `[3712, 2688]` | Shared expert down-proj |
| Attention (`*`) | `blk.{i}.attn_norm.weight` | `[2688]` | Pre-attention RMSNorm (layers `5, 12, 19, 26, 33, 42`) |
| Attention (`*`) | `blk.{i}.attn_q.weight` | `[2688, 4096]` | 32 Q heads × 128 dim (first `84` dims rotated via NeoX RoPE) |
| Attention (`*`) | `blk.{i}.attn_k.weight` / `attn_v.weight` | `[2688, 256]` | 2 KV heads × 128 dim (`16:1` GQA ratio) |
| Attention (`*`) | `blk.{i}.attn_output.weight` | `[4096, 2688]` | Attention output projection |

## CIX P1 Optimal Acceleration Strategy

Cascade-3-30B-A3B is uniquely well-suited to 32 GB CIX P1 (8× Cortex-A720 + 4× Cortex-A520 + Mali-G720 GPU + Zhouyi V3 NPU):

1. **Memory Budget (`~18–23 GiB` total RSS on 32 GB CIX P1):**
   - **Weights:** `~18–22 GiB` (`Q4_K_S` / `Q4_K_M` / `IQ4_XS` GGUF, mmap'd zero-copy via `tripi_gguf.h`).
   - **Mamba-2 State (Constant `O(1)`):** `23 × (64 × 64 × 128 × 4 B + 3 × 6144 × 4 B) = 47.7 MiB` at any sequence length up to 1M tokens.
   - **Attention KV Cache (Tiny — only 6 layers, 2 KV heads):**
     - `FP16` KV: `6.0 KiB/tok` (`48 MiB` @ 8K, `192 MiB` @ 32K, `768 MiB` @ 128K).
     - `Q8_0` KV (`TRIPI_NH_KV_Q8_0`): `3.19 KiB/tok` (`25.5 MiB` @ 8K, `102 MiB` @ 32K, `408 MiB` @ 128K).
2. **CPU (8× Cortex-A720 ARMv9.2 SDOT + NEON) — Primary Decode & Hybrid Engine:**
   - Native implementation in [`csrc/tripi_nemotron_h.c`](../../csrc/tripi_nemotron_h.c) and [`csrc/tripi_nh_quant.inc`](../../csrc/tripi_nh_quant.inc) uses a persistent pthread pool + ARMv9.2 `SDOT` 4-row quantized-activation kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q4_0`, `Q8_0`; default ON on ARMv9.2, set `TRIPI_NH_QUANT_ACT=0` for strict FP32 reference activations):
     - **Mamba-2 selective scan:** Contiguous `[n_heads, head_dim, state_size=128]` layout keeps each head's `32 KiB` state L1-resident; fused NEON FMA updates `S = dA * S + (dt * x) * B` and accumulates `y = S · C` in a single pass across `64` heads in parallel.
     - **Sparse MoE (`top-6` of `128`, non-gated `ReLU²`):** Only `2` projections per expert (`up` + `down`, no `gate` tensor) cuts per-expert FLOPs and memory bandwidth by `33%` vs SwiGLU MoEs. Dedicated MoE activation scratch (`scratch_q8k_moe`/`scratch_q80_moe`) quantizes `scratch_norm` once per token and reuses it across the router, all 6 routed `up` projections, and the shared expert `up` projection.
     - **Partial-RoPE GQA:** Only `84/128` dims rotated; `Q8_0` KV cache halves KV bandwidth at long context.
3. **Mali-G720 GPU LM Head Offload:**
   - `output.weight` is `[2688, 131072]` (`~372 MiB` at `Q8_0`), making it the largest single matvec on `M=1` decode. Body/head separation (`tripi_nh_normalize_output` + `tripi_nh_head_slice`) eliminates redundant full-vocab logits on prefill/body steps and enables Mali-G720 Vulkan LM head offload via `--gpu-head-frac 0.25` (with automatic full-vocabulary CPU fallback on GPU error/timeout).

## Recommended `tripi-cli` & `tripi-server`

```bash
# Recommended CLI: 8x A720 ARMv9.2 SDOT + Mali-G720 GPU LM Head (10.83 pp512, 9.65 tg128)
./build/tripi-cli -m /path/to/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf \
  --gpu-head-frac 0.25 --threads 8 --tmax 8192 --chat \
  -p "Explain Mamba-2 selective state spaces concisely." -n 128

# Recommended Server: OpenAI (/v1/*) + Ollama (/api/*) with <think> & XML tool parsing
./build/tripi-server -m /path/to/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf \
  --gpu-head-frac 0.25 --threads 8 --tmax 8192 --host 127.0.0.1 --port 8000
```

## Native C API & Usage

Include [`csrc/tripi_nemotron_h.h`](../../csrc/tripi_nemotron_h.h):

```c
TriPiGguf *g = tripi_gguf_open("/path/to/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf");
TriPiNemotronHOpts opts = {
    .max_seq_len = 32768,
    .n_threads   = 8,
    .kv_type     = TRIPI_NH_KV_Q8_0,
    .chunk_size  = 128,
};
char err[256];
TriPiNemotronH *m = tripi_nh_open_gguf(g, &opts, err, sizeof(err));

/* Prefill + M=1 decode */
int32_t next_tok = 0;
tripi_nh_prefill(m, prompt_ids, n_prompt, NULL, &next_tok);
tripi_nh_decode_step(m, next_tok, logits_buf, &next_tok);

/* Checkpoint & restore (preserves Mamba-2 conv/SSM state + Attention KV cache) */
TriPiNemotronHState *ckpt = tripi_nh_state_save(m);
tripi_nh_state_restore(m, ckpt);
tripi_nh_state_free(ckpt);

tripi_nh_close(m);
tripi_gguf_close(g);
```

### Thinking & XML Tool Calling

Cascade-3 uses `<|im_start|>`/`<|im_end|>` chat framing, `<think>...</think>` reasoning blocks, and XML tool calls:

```xml
<think>
The user wants Tokyo weather. I should call get_weather.
</think>
<tool_call>
<function=get_weather>
<parameter=city>
Tokyo
</parameter>
</function>
</tool_call>
```

Use `tripi_nh_format_chat()` to format prompts (with `enable_thinking=true/false` and optional `<tools>` XML) and `tripi_nh_parse_response()` to extract `thinking`, `content`, and structured `tool_calls[]` (with `function_name` and `params[]`).

## Verified CIX P1 Board Measurements (`Q4_K_M`, 22.83 GiB)

Verified end-to-end on a 32 GB CIX P1 (`Sky1`, `8x Cortex-A720`, `32 GB LPDDR5`, `./scripts/perf_mode.sh on`) against `Cha0tikdxv/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M-GGUF` (`24,515,137,440 B`, SHA-256 `b19cc414...`):

- **`tripi-bench --runs 3 --filter nemotron-cascade-3-30b-a3b` (`bench/scoreboard.json`, `LTO=1`, `8x A720` ARMv9.2 SDOT):**
  - `nemotron-cascade-3-30b-a3b-cpu-plain`: **`pp512 = 10.60 tok/s`** (`best 10.81`; peak single-run `11.77`, `4.82x` vs `v1.9.0` scalar `2.44`), **`tg128 = 9.43 tok/s`** (`best 9.60`; peak single-run `10.20`, `4.42x` vs `v1.9.0` scalar `2.31`), `pass_p50 = 104.27 ms`, `kv = 73.12 MiB`, `rss = 22,361 MiB`.
  - `nemotron-cascade-3-30b-a3b-accel-plain` (`--gpu-head-frac 0.25`, `gpu_head_dispatches = 128`): **`pp512 = 10.83 tok/s`** (`best 10.96`), **`tg128 = 9.65 tok/s`** (`best 9.80`), `pass_p50 = 102.56 ms`, `kv = 73.12 MiB`, `rss = 22,372 MiB`.
- **3-way paired 32-token CLI comparison (same binary & prompt):**
  - Strict FP32 activation reference (`TRIPI_NH_QUANT_ACT=0 --gpu-head-frac 0.0`): `2.19 tok/s`
  - Default SDOT CPU (`gpu_head_policy=OFF`, zero extra flags): **`6.92 tok/s`** (**`3.16x`** vs FP32 ref; agrees on first `17/32` tokens within expected Q8_K/Q8_0 activation quantization tolerance)
  - SDOT + Mali-G720 GPU LM head (`--gpu-head-frac 0.25`): **`8.88 tok/s`** (**`4.05x`** vs FP32 ref, `+28.3%` vs SDOT CPU, **`32/32` bit-exact identical output** vs SDOT CPU; GPU-failure fallback verified `32/32` bit-exact with `gpu_head_dispatches=0`)
- **`tripi-cli --chat` & `tripi-server` (`/v1/chat/completions`, `/api/chat`):** Coherent multi-sentence generation (`arch=nemotron_h_moe`, `effective_nl=52`) with `<think>` reasoning cleanly parsed into `reasoning_content` and XML `<tool_call>` support.

## Verification (Host Unit Tests)

```bash
cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
   -Icsrc tests/host/test_nemotron_cascade3.c csrc/tripi_nemotron_h.c \
   csrc/tripi_gguf.c csrc/tripi_hash.c -lm -lpthread -o /tmp/test_nemotron_cascade3
/tmp/test_nemotron_cascade3
```

Tests cover:
1. 52-layer pattern detection (`M`, `E`, `*`) from both `hybrid_override_pattern` and GGUF `feed_forward_length`/`head_count_kv` arrays.
2. Mamba-2 causal `conv1d` + selective scan recurrence + grouped gated RMSNorm against double-precision reference and bit-exact state reset.
3. ReLU² Sparse MoE sigmoid router + `e_score_correction_bias` + `norm_topk_prob` + `routed_scaling_factor=2.5`.
4. Partial NeoX RoPE (`84/128`) and GQA attention.
5. End-to-end synthetic mini `nemotron_h_moe` prefill vs M=1 decode parity, state checkpoint save/restore, and multi-threaded `Q8_0` KV parity.
6. Cascade-3 chat formatter, `<think>`, and `<tool_call>` XML parser.
