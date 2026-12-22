# Embeddings & Bidirectional Encoders

[TriPi documentation](../README.md) · [Docs Index](README.md)

TriPi cleanly separates three distinct embedding and encoder roles across CIX P1 (Sky1 / CD8180) systems so clients never receive silent hash fallbacks, unverified hidden-state garbage, or mislabeled causal vectors:

| Role | Label | Implementation | Backing Model | Default HTTP Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `TRIPI_EMBED_ROLE_NONE` | `"none"` | Generic generative models | Chat/completion LLMs | **HTTP 400** on `/v1/embeddings`, `/embedding`, `/api/embed`, `/api/embeddings` |
| `TRIPI_EMBED_ROLE_STATIC` (V1) | `"static"` | `csrc/tripi_embed_static.{h,c}` | Checked `token_embd.weight` lookup + signed JL fold + L2 norm | Explicit `"embedding_role": "static"` |
| `TRIPI_EMBED_ROLE_CONTEXTUAL` (V2) | `"contextual"` | `csrc/tripi_embed.{h,c}` | Verified contextual transformer (e.g. Qwen3-Embedding-0.6B) | Explicit `"embedding_role": "contextual"` |
| Bidirectional Encoder (V7) | `"contextual"` (via V2 bridge) / standalone | `csrc/tripi_bert_enc.{h,c}` | True unmasked bidirectional BERT / RoBERTa / XLM-R (`bge-m3`) | Demonstrated CPU modes (`cpu_fp32`, `cpu_f16`, `cpu_q8_0`) |

> [!IMPORTANT]
> Public embedding endpoints **never** silently fall back to hash vectors (`tripi_recall_embed_hash` remains strictly confined to internal recall indexing/querying). Missing matrices, out-of-range token IDs, zero/degenerate/non-finite norms, unwritten hidden buffers, and unsupported reduced dimensions fail explicitly with deterministic error codes.

---

## 1. Static Token-Table Embeddings (V1 — `tripi_embed_static.{h,c}`)

The V1 static provider exposes an explicit `TRIPI_EMBED_ROLE_STATIC` model ID backed by a validated GGUF `token_embd.weight` tensor:

- Supports checked portable dequantization across `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `TQ1_0`, `MXFP4`, `Q2_0`, and `PQ2_0`.
- Enforces the documented first-256-token truncation policy (or `truncate: false` rejection), deterministic signed Johnson-Lindenstrauss folding to documented dimensions, and unit L2 normalization.
- Rejects zero, near-zero (`<= 1e-12`), or non-finite norms with HTTP `422` (`TRIPI_EMBED_ERR_DEGENERATE_NORM`), budget/product overflows with HTTP `413`, unknown models with HTTP `404`, and generic generative models with HTTP `400`.
- Reused directly by V2 for `TriPiEmbedRole`, `TriPiEmbedRequest`, `TriPiEmbedResponse`, status mapping, IEEE-754 little-endian base64 float32 serialization, and OpenAI / Ollama JSON response formatting.

---

## 2. Genuine Contextual Embeddings (V2 — `tripi_embed.{h,c}`)

### 2.1 GGUF Architecture & Metadata Verification (`tripi_embed_inspect_gguf`)

Before loading a contextual embedding model, `tripi_embed_inspect_gguf()` inspects and validates:

- **Recognized architectures:** `qwen3`, `qwen2`, `bert`, `nomic-bert`, and `xlm-roberta` / `roberta` (unknown architectures are rejected with an explicit diagnostic).
- **Pooling type:** `last_token` (`eos`), `mean` (attention-masked), `cls` (position 0), and `max`. Checkpoints declaring `pooling_type = rank` are explicitly identified as reranker heads (`is_reranker = true`) and rejected as vector embedders.
- **BOS/EOS & special token policy:** Reads `tokenizer.ggml.{bos,eos,padding,cls,sep}_token_id` and `add_{bos,eos,sep}_token`. For `qwen3` / `qwen2` last-token pooling (such as `Qwen3-Embedding-0.6B`), `add_bos = false`, `add_eos = true`, and a valid `eos_token_id` is required so the pooled position is always the trailing EOS hidden state.
- **Instruction prefix template:** Reads `tripi.embed.instruction_template` / `<arch>.embed.instruction_template` / `tokenizer.embed_template` (defaulting to `"Instruct: {task}\nQuery: {query}"` for Qwen3-Embedding query inputs while leaving raw documents unprefixed).
- **Attention, RoPE, Q/K-norm & final norm:** Verifies layer count, hidden width, `NH`/`NKV`/`HD`, causality flags, RoPE type/frequency (`NEOX` with `1e6` base for Qwen3-Embedding), `blk.0.attn_{q,k}_norm.weight` presence, QKV bias absence on `qwen2` dense GQA files, `output_norm.weight` / final LayerNorm presence, and tensor quantization dtypes.
- **Inspection never proves runtime hidden states:** `TriPiEmbedModelMeta::hidden_state_verified` is **always** `false` after `tripi_embed_inspect_gguf()` alone.

### 2.2 Hidden-Buffer Sentinel Verification (`0x7FC0BEEF`)

`TRIPI_CAP_LOGITS` (or even `TRIPI_CAP_PREFILL`) on a backend descriptor **never** proves that a backend actually writes final hidden states into the caller's `out_hidden` buffer.

Before **every** `forward_hidden` / `prefill` call — including startup probes (`tripi_embed_provider_verify_sentinel_probe`) — `tripi_embed.c` pre-fills every element of the hidden output buffer with the unmistakable quiet-NaN bit pattern `0x7FC0BEEF` (`TRIPI_EMBED_SENTINEL_U32`). Immediately after the backend returns, `tripi_embed_verify_sentinel()` verifies every single element:

- If **any** float still equals `0x7FC0BEEF`, the call fails cleanly with `TRIPI_EMBED_CTX_ERR_SENTINEL` (HTTP `500`), reporting the exact count and first unwritten index rather than returning stale memory or NaNs.
- If **any** overwritten float is `NaN` or `±Inf`, the call fails cleanly with `TRIPI_EMBED_CTX_ERR_NONFINITE` (HTTP `422`).
- Only after every element passes sentinel verification does `hidden_state_verified` become `true`.

### 2.3 Pooling & Matryoshka (MRL) Rules

1. Hidden states are pooled in `double` precision (`last_token`, attention-masked `mean`, `cls`, or attention-masked `max`).
2. **Matryoshka reduced dimensions:** Requesting `dimensions < hidden_dim` is allowed **only** when the model explicitly declares Matryoshka support (`mrl_supported = true`) and `dimensions` falls inside `allowed_dims[]` (or `[mrl_min_dim, hidden_dim]`). Otherwise, the request fails immediately with `TRIPI_EMBED_ERR_DIM_UNSUPPORTED` (**HTTP `400`**).
3. When allowed, TriPi slices the pooled vector prefix `pooled[0 .. out_dim - 1]` and **L2 re-normalizes over the truncated prefix** (rejecting zero/degenerate norms with HTTP `422`).

### 2.4 Dedicated Single-Owner Worker (`TriPiEmbedOwner`)

Contextual transformer backends carry mutable KV/scratch state and are not safe for concurrent direct invocation. `TriPiEmbedOwner` wraps a `TriPiEmbedProvider` on a single dedicated worker thread with:

- **Bounded admission queue** (`max_queue_depth`, default 64, cap 1024): rejects excess arrivals immediately with `TRIPI_EMBED_CTX_ERR_QUEUE_FULL` (HTTP `503`).
- **Deep-copied request isolation:** All input strings and token-ID arrays are cloned on submit so concurrent callers can safely release or mutate their buffers.
- **Deterministic output ordering:** Multi-input requests (`1`, `8`, `32`, … inputs) always emit vectors at exact matching indices `0 .. n_inputs - 1`.
- **Cooperative cancellation:** Queued jobs unlink immediately without invoking the backend; in-flight multi-input jobs check an atomic cancellation flag before every input item and abort cleanly.
- **Clean drain/join shutdown:** `tripi_embed_owner_shutdown(owner, drain)` either drains queued work (`drain = true`) or cancels remaining queued jobs (`drain = false`) and joins the worker thread cleanly with zero leaks.

---

## 3. Genuine Bidirectional BERT / RoBERTa / XLM-R Encoder (V7 — `tripi_bert_enc.{h,c}`)

A causal decoder that exposes all hidden rows is **not** a bidirectional encoder: causal attention prevents earlier tokens from attending to later tokens. `csrc/tripi_bert_enc.{h,c}` implements a genuine, validated pure-C11 bidirectional transformer encoder:

- **Supported families:** `bert` (`[CLS]`/`[SEP]`, WordPiece `##` greedy longest-match, segment `token_type_ids`, 0-based learned positions), `roberta`, and `xlm-roberta` / `bge-m3` (`<s>`/`</s>`, SentencePiece Unigram Viterbi with `▁` normalization, `pos_offset = pad_id + 1` or 0-based GGUF-remapped positions).
- **Config validation:** `tripi_bert_validate_config()` rejects causal configurations (`is_bidirectional == false`), misaligned Q8_0 dimensions, out-of-range special token IDs, and invalid `layer_norm_eps`.
- **True unmasked bidirectional self-attention:** Every active query position `i` attends to **all** active keys `j ∈ [0, S)` — both past (`j <= i`) and future (`j > i`). Padded positions (`attention_mask[j] == 0`) receive `-inf` attention logits so padding tokens never influence non-pad hidden states or pooled outputs.
- **Encoder block:** Post-norm `LayerNorm(x + W_o(Attn(x)))`, exact (`erf`) or tanh-approximate GELU FFN, and post-norm `LayerNorm(h1 + FFN(h1))`.
- **Pooling & normalization:** `CLS`, attention-masked `MEAN`, and attention-masked `MAX` pooling with optional L2 normalization.
- **V2 interoperability:** `tripi_bert_enc_forward_hidden_cb()` matches `TriPiEmbedBackendOps::forward_hidden` directly, enabling bidirectional BERT/XLM-R models to run behind V2's sentinel verifier, `TriPiEmbedOwner`, and OpenAI/Ollama JSON endpoints.

### 3.1 Capability Metadata (Demonstrated Modes Only)

`tripi_bert_query_caps()` / `tripi_bert_enc_caps()` reports **only** demonstrated execution modes:

| Execution Mode | Status | Notes |
| :--- | :--- | :--- |
| `cpu_fp32` (`TRIPI_BERT_DTYPE_F32`) | **Demonstrated** | Reference pure-C11 CPU path; validated against independent float64 reference (`max_err < 1e-5`, cosine `> 0.999999`). |
| `cpu_f16` (`TRIPI_BERT_DTYPE_F16`) | **Demonstrated** | Portable IEEE-754 half-precision weights with float64 inner-product accumulation. |
| `cpu_q8_0` (`TRIPI_BERT_DTYPE_Q8_0`) | **Demonstrated** | GGML 32-element Q8_0 block matvec (`H` and `FF` multiples of 32). |
| `npu` (Zhouyi V3 `/dev/aipu`) | **Unverified / OFF** | `npu_verified = false`, `npu_enabled = false`. Must remain disabled until post-CPU-parity CIX P1 board qualification. |
| `gpu` (Mali-G720 PanVK) | **Unverified / OFF** | `gpu_verified = false`. |

> [!NOTE]
> The roughly `667 tok/s` (`192 ms` per 128-token text on 8 threads) `bge-m3` Q8_0 CPU figure recorded in [CIX Sky1 ACPI Field Test Report](SKY1_ACPI_TEST_REPORT.md) is a **historical** reference for that specific workload and build. Any TriPi encoder performance claim must be re-measured locally on CIX P1 hardware using identical checkpoints, sequence lengths, and thread counts.

---

## 4. Portable Host Verification

Run the sanitizer suites (ASan+UBSan+LSan and TSan) plus the dry-run probe on any x86_64 or ARM64 host:

```bash
make test-embed-static-unit
make test-embed-contextual-unit
make test-bert-encoder-unit
bash scripts/run_embed_eval_probe.sh --dry-run
```

---

## 5. CIX P1 Reference Parity & Benchmark Instructions (Board Status: `PENDING`)

Execute real contextual embedding and bidirectional encoder measurements on a trusted CIX P1 (Sky1 / CD8180) board only, with peak clocks managed safely via `perf_mode.sh`:

```bash
# 1. Inspect and verify pinned Qwen3-Embedding-0.6B GGUF + cosine/rank parity + 1/8/32 input benchmarks
#    (automatically wraps ./scripts/perf_mode.sh on/off with EXIT/INT/TERM trap and graceful SIGTERM/SIGINT teardown)
bash scripts/run_embed_eval_probe.sh \
    --model /path/to/Qwen3-Embedding-0.6B-Q8_0.gguf \
    --ref-vectors /path/to/qwen3_embed_0.6b_ref.json \
    --batch-sizes 1,8,32 \
    --dims 1024,512,256,128,64,32 \
    --out bench/embed_eval_probe.json
```

### Board Qualification Status

| Target / Experiment | Hardware Status | Predeclared Gate |
| :--- | :--- | :--- |
| `Qwen3-Embedding-0.6B` (V2 GGUF load + `0x7FC0BEEF` sentinel + reference cosine/rank) | **`PENDING`** | `min_cosine >= 0.995` (Q8_0) / `>= 0.999` (F16), `spearman_rho >= 0.99`, `top1_match == 1.0` |
| `Qwen3-Embedding-0.6B` 1 / 8 / 32 input throughput (serialized vs kernel-batched) | **`PENDING`** | Report serialized single-owner throughput separately from actual kernel batching |
| `bge-m3` / `xlm-roberta` / `bert` (V7 CPU parity & local throughput re-measurement) | **`PENDING`** | Match reference checkpoint at identical sequence length & thread count; re-measure locally before NPU trial |
| Zhouyi V3 NPU encoder graph packing & crossover | **`PENDING`** (`npu_verified=false`) | Gated strictly behind V7 CPU parity and S2 device isolation |
