# HuggingFace SafeTensors Conversion & Quantization (`tripi-quantize`)

TriPi provides a pure-C11, zero-Python HuggingFace SafeTensors validator, load-plan API (`csrc/tripi_hf_convert.{h,c}`), and standalone CLI tool (`tripi-quantize`) for converting verified dense HuggingFace model directories into GGUF v3 files and applying deterministic block quantization with optional importance-matrix (`imatrix`) calibration and mixed-precision JSON recipes.

## Security & Declarative Schema Guarantees

- **`trust_remote_code` is strictly forbidden:** `tripi_hf_open()` performs pure declarative JSON and SafeTensors schema validation and never loads or executes model-provided Python or binary code. Any `config.json` containing a non-null `auto_map` field is rejected immediately.
- **Strict allowlist validation:** Unknown architectures, unmapped or auxiliary tensors (such as QKV biases on dense GQA, MoE experts, or unrecognized weights), shape mismatches, unsupported weight dtypes (`I32`, `I64`, `I8`, `U8`, `BOOL`), path-traversal shard references in `model.safetensors.index.json`, missing shards, duplicate tensors across shards, and truncated/corrupt JSON or SafeTensors headers fail cleanly before any output file is published.
- **Shared validation & load-plan API:** Both direct SafeTensors inspection/loading (`tripi_hf_open`, `tripi_hf_config`, `tripi_hf_tokenizer`, `tripi_hf_tensor_at`, `tripi_hf_find_by_gguf`) and the streaming GGUF v3 converter (`tripi_hf_convert_to_gguf`) share the exact same validation, tensor-mapping, and RoPE permutation logic.

## Supported Architectures & Tensor Mapping

| HF Architecture (`config.json`) | GGUF `general.architecture` | RoPE Layout | Q/K Row Permutation | Notes |
|---|---|---|---|---|
| `Qwen3ForCausalLM` | `qwen3` | NEOX (split-half) | None | Optional paired per-layer `q_norm`/`k_norm`, supports `NH * HD != H`, tied or untied `lm_head.weight` |
| `LlamaForCausalLM` | `llama` | NORM (interleaved) | `q_proj` & `k_proj` rows permuted HF split-half -> GGUF NORM | Tied or untied `lm_head.weight`, BPE or Unigram/SPM tokenizers |
| `Qwen2ForCausalLM` | `qwen2` | NEOX (split-half) | None | Bias-free dense GQA (`attention_bias: false`; QKV-biased checkpoints are rejected cleanly) |

### Tensor Name Mapping

| HuggingFace SafeTensors Name | GGUF v3 Tensor Name | GGUF Dimensions (`[d0, d1]`) |
|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | `[H, vocab_size]` |
| `model.layers.L.input_layernorm.weight` | `blk.L.attn_norm.weight` | `[H]` |
| `model.layers.L.post_attention_layernorm.weight` | `blk.L.ffn_norm.weight` | `[H]` |
| `model.layers.L.self_attn.q_norm.weight` | `blk.L.attn_q_norm.weight` | `[HD]` (optional, paired across all layers) |
| `model.layers.L.self_attn.k_norm.weight` | `blk.L.attn_k_norm.weight` | `[HD]` (optional, paired across all layers) |
| `model.layers.L.self_attn.q_proj.weight` | `blk.L.attn_q.weight` | `[H, NH * HD]` |
| `model.layers.L.self_attn.k_proj.weight` | `blk.L.attn_k.weight` | `[H, NKV * HD]` |
| `model.layers.L.self_attn.v_proj.weight` | `blk.L.attn_v.weight` | `[H, NKV * HD]` |
| `model.layers.L.self_attn.o_proj.weight` | `blk.L.attn_output.weight` | `[NH * HD, H]` |
| `model.layers.L.mlp.gate_proj.weight` | `blk.L.ffn_gate.weight` | `[H, FF]` |
| `model.layers.L.mlp.up_proj.weight` | `blk.L.ffn_up.weight` | `[H, FF]` |
| `model.layers.L.mlp.down_proj.weight` | `blk.L.ffn_down.weight` | `[FF, H]` |
| `model.norm.weight` | `output_norm.weight` | `[H]` |
| `lm_head.weight` | `output.weight` | `[H, vocab_size]` (omitted when `tie_word_embeddings: true` and absent) |

## Supported Formats & Quantization

- **Input SafeTensors dtypes:** `F32`, `F16`, `BF16` (single `model.safetensors` or sharded via `model.safetensors.index.json`).
- **Output GGUF v3 tensor types:**
  - `auto` (`hf-to-gguf` / `inspect-hf`): preserves each tensor's native `F32`/`F16`/`BF16` dtype for bit-exact unquantized round-trips.
  - `f32`, `f16`, `bf16`: unquantized IEEE-754 / bfloat16 conversion with deterministic round-to-nearest-even.
  - `q8_0`: deterministic GGML `Q8_0` (`34 B / 32 weights`, FP16 scale + 32 `int8_t` quants). 1D norms remain `F32`.
  - `q4_k`: deterministic GGML `Q4_K` (`144 B / 256 weights`, FP16 `d`/`dmin` + packed 6-bit sub-block scales/mins + 4-bit unsigned nibbles matching `tripi_gguf.c` and `tripi_quant.inc`). 1D norms remain `F32`.
- **Bounded streaming memory:** Both `hf-to-gguf` and `quantize` stream tensors sequentially in bounded row chunks (`<= 1 MiB` output chunk + one FP32 working row), keeping peak working memory strictly bounded regardless of total checkpoint size, and issue `POSIX_FADV_DONTNEED` on completed source GGUF tensors.
- **Deterministic output:** Canonical tensor ordering, deterministic scalar rounding, and deterministic block search guarantee byte-identical outputs across repeated runs.

## CLI Usage (`tripi-quantize`)

```bash
# Inspect and validate an HF SafeTensors directory (text or JSON)
./build/tripi-quantize inspect-hf /path/to/hf-model
./build/tripi-quantize inspect-hf /path/to/hf-model --outtype q4_k --recipe recipe.json --json

# Unquantized HF SafeTensors -> GGUF v3 (bit-exact native dtype preservation)
./build/tripi-quantize hf-to-gguf /path/to/hf-model /path/to/model-native.gguf

# Direct HF SafeTensors -> Q8_0 or Q4_K GGUF v3
./build/tripi-quantize hf-to-gguf /path/to/hf-model /path/to/model-q8_0.gguf --outtype q8_0
./build/tripi-quantize hf-to-gguf /path/to/hf-model /path/to/model-q4_k.gguf --outtype q4_k \
    --recipe recipe.json --imatrix imatrix.json

# GGUF -> Quantized / Mixed-Precision GGUF v3
./build/tripi-quantize quantize /path/to/model-f16.gguf /path/to/model-q8_0.gguf q8_0
./build/tripi-quantize quantize /path/to/model-f16.gguf /path/to/model-mixed.gguf \
    --recipe recipe.json --imatrix imatrix.dat
```

## Importance Matrix (`--imatrix`) & Mixed-Precision Recipes (`--recipe`)

### Mixed-Precision JSON Recipe Schema

Compatible with TriPi's RCO/GSQ recipe concepts while keeping the specialized Gemma-4 NPU validator in `tripi_pack_npu.c` untouched:

```json
{
  "name": "qwen3_balanced_q4k",
  "description": "Q4_K bulk MLP with Q8_0 embeddings, head, attention, and sensitive L0 down projection",
  "default": "q4_k",
  "embd": "q8_0",
  "head": "q8_0",
  "by_linear": {
    "qkv": "q8_0",
    "o": "q8_0",
    "gu": "q4_k",
    "dn": "q4_k"
  },
  "overrides": {
    "L0_dn": "q8_0",
    "blk.0.ffn_up.weight": "f16"
  }
}
```

Precedence (highest to lowest):
1. Exact GGUF tensor name in `overrides` (e.g. `blk.0.ffn_up.weight`)
2. Layer shorthand in `overrides` (`L<layer>_<role>`, supporting `q`, `k`, `v`, `qkv`, `o`, `gate`, `up`, `gu`, `down`, `dn`)
3. Global role (`embd` / `head`) or `by_linear` role (`q`/`k`/`v`/`qkv`/`o`/`gate`/`up`/`gu`/`down`/`dn`)
4. Recipe `default`
5. CLI `--outtype`

1D norm tensors remain `F32` during quantization; attempting to block-quantize a 1D tensor via `overrides` is rejected cleanly.

### Importance Matrix Formats (`--imatrix`)

`tripi_imatrix_load()` auto-detects and validates:
- **JSON:** `{"version": 1, "ncall": N, "tensors": {"blk.0.ffn_down.weight": {"values": [...], "ncall": N}}}` or flat `{"blk.0.ffn_down.weight": [...]}` (all values finite and `>= 0`).
- **Binary:** Standard llama.cpp legacy `imatrix.dat` (`int32 n_entries`, repeated `[name_len, name, ncall, nval, float[nval]]` + optional trailing dataset footer) and magic-prefixed TriPi `TPIM` v1 binary files.

During `Q8_0` and `Q4_K` quantization, per-input-channel importance weights are verified to match the tensor's exact `K` dimension (`dims[0]`) and minimize importance-weighted reconstruction MSE.

## Atomic Output Guarantees

Every GGUF v3 write streams into a unique sibling temporary file (`<out>.tmp.<pid>.<seq>`, created with `O_CREAT | O_EXCL | O_WRONLY`), calls `fsync()` + checked `close()`, and atomically publishes `<out>` via `rename()`. Any validation error, non-finite weight, `--max-output-bytes` cap breach, `write()` error, `fsync()` error, or `rename()` error immediately closes and unlinks the temporary file, guaranteeing that:
- Zero partial or corrupt file becomes visible at `<out>`.
- Any pre-existing file at `<out>` remains untouched on failure.
- No orphaned `.tmp.*` files remain after failure.

## CIX P1 Hardware Verification & Parity Workflow

Host unit tests verify synthetic fixtures under ASan+UBSan+LSan; real model quality, parity, and throughput **must** be measured on CIX P1 (Sky1 / CD8180) hardware before promoting any converted or quantized checkpoint:

1. **Build cleanly on CIX P1:**
   ```bash
   make -j8 WERROR=1
   ```
2. **Inspect & convert a licensed dense Qwen3 / Llama checkpoint:**
   ```bash
   ./build/tripi-quantize inspect-hf "$HF_MODEL_DIR"
   ./build/tripi-quantize hf-to-gguf "$HF_MODEL_DIR" /tmp/model-f16.gguf --outtype f16
   ./build/tripi-quantize quantize /tmp/model-f16.gguf /tmp/model-q8_0.gguf q8_0
   ./build/tripi-quantize quantize /tmp/model-f16.gguf /tmp/model-q4_k.gguf q4_k \
       --recipe "$RECIPE_JSON" --imatrix "$IMATRIX_FILE"
   ```
3. **Verify tokenizer identity, layer/final logits, perplexity, and KL divergence:**
   Run the reference evaluation harness (see `docs/EVALUATION.md`) comparing the unquantized converted GGUF (`f16`/`bf16`), `q8_0`, and `q4_k`/recipe outputs against pinned reference logits on the same token IDs and data split. Record pre-declared tolerances, reference hashes, artifact sizes, peak RSS, and measured deviations.
4. **Measure CIX P1 prefill and decode throughput:**
   Use `./scripts/perf_mode.sh on` (with an exit trap to restore `./scripts/perf_mode.sh off`), run paired comparisons on fixed prompts and seeds, and record real measured results only. Do not publish unmeasured or host-extrapolated board numbers.
