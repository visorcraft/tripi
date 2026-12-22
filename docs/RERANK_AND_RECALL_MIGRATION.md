# Embedding Batching, Cross-Encoder Reranking & Recall Vector Migration

[TriPi documentation](../README.md) · [Docs Index](README.md) · [Embeddings & Encoders](EMBEDDINGS_AND_ENCODERS.md)

This document specifies TriPi's **V3** micro-batched embedding scheduler & co-residency admission, **V4** reference-scored cross-encoder reranking runtime and API, and **V5** versioned recall vector identity & atomic side-by-side migration workflow for CIX P1 (Sky1 / CD8180) systems.

---

## 1. Embedding Micro-Batching & Co-Residency (V3 — `csrc/tripi_embed_batch.{h,c}`)

### 1.1 Bounded Compatible Micro-Batch Splitting & Fair Interleaving

Multi-input embedding requests (16, 32, 64+ inputs) are split into bounded micro-batches respecting native backend slot limits (`max_batch_slots`, default `4`, hard cap `64`), aggregate token caps (`max_batch_tokens`), and optional sequence-length compatibility windows (`max_seq_len_delta`).

- **Two-level fair round-robin scheduling:**
  1. **Across tenants:** Active tenant queues rotate round-robin on every slot pick so a heavy tenant submitting large arrays or multiple concurrent requests cannot monopolize slots or starve competing tenants.
  2. **Across jobs within a tenant:** Concurrent jobs inside the same tenant rotate fairly so a single-input interactive request completes immediately without waiting behind remaining passes of a 32- or 64-input batch.
  3. **Compatibility anti-starvation:** If a tenant is skipped because its next sequence length exceeds `max_seq_len_delta` for the current pass, the scheduler pins the next pass start cursor to that skipped tenant so it runs on the very next pass.
- **Per-input metadata & sentinel invariants:**
  - Every micro-batch slot preserves its exact `token_ids`, binary `attention_mask`, `seq_len`, `active_len`, authoritative `pool_pos` (`last_active` for `LAST`, `0` for `CLS`, `-1` for `MEAN`/`MAX`), and original caller index (`orig_index`).
  - Before every backend call, every active hidden buffer is pre-filled with the V2 quiet-NaN sentinel `0x7FC0BEEF` (`TRIPI_EMBED_SENTINEL_U32`) and verified element-by-element afterwards.
  - Per-slot sentinel, non-finite, or degenerate-norm errors are isolated to the affected job without poisoning unrelated jobs sharing the same micro-batch.
- **Cooperative cancellation:** `tripi_embed_batch_cancel()` sets an atomic flag checked before preparation and between every micro-batch pass, halting remaining passes immediately without memory leaks.

### 1.2 Separate Serial vs. True Kernel-Batched Telemetry

`TriPiEmbedBatchTelemetry` maintains two completely disjoint `TriPiEmbedThroughputStats` records:

| Telemetry Record | Execution Path | Purpose |
| :--- | :--- | :--- |
| `serial_stats` | `TRIPI_EMBED_BATCH_EXEC_SERIAL` (or `AUTO` without `forward_batch_hidden`) | Measures single-owner serialized throughput (`1` slot per backend call). |
| `kernel_batch_stats` | `TRIPI_EMBED_BATCH_EXEC_KERNEL_BATCH` (or `AUTO` with `forward_batch_hidden`) | Measures true kernel-batched throughput (`passes`, `multi_slot_passes`, `max_slots_used`, `avg_slots_per_pass`, `inputs_per_sec`, `tokens_per_sec`). |

Serialized single-owner runs and true kernel-batched passes are never added together or reported under a single ambiguous throughput counter.

### 1.3 Optional `--embed-model` Co-Residency Admission (`tripi_embed_coresidency_check`)

Co-residing an embedding model alongside a primary generation model on shared unified memory is **opt-in** and defaults fail-safe to **dedicated mode** (`TRIPI_EMBED_RESIDENCY_DEDICATED`):

1. **Opt-in & role gate:** Requires `enable_coresidency == true` and an explicit embedding model role (`TRIPI_MODEL_ROLE_EMBED` or `TRIPI_MODEL_ROLE_EMBED_STATIC`).
2. **RAM + loading-peak + headroom budget (`TriPiModelManager`):** Sums existing reserved bytes with the embedding model's full `TriPiModelMemEstimate` loading peak (`tripi_model_mem_estimate_peak`). Refuses co-residency if peak exceeds `ram_budget_bytes` (`TRIPI_EMBED_CORES_DENIED_RAM_BUDGET`) or if remaining RAM falls below `max(server_headroom_bytes, min_headroom_bytes)` (`TRIPI_EMBED_CORES_DENIED_HEADROOM`).
3. **Accelerator exclusivity & quarantine (`TriPiDeviceLeaseRegistry`):** Enforces S2 device isolation rules. Multiple CPU-only models may co-reside safely (`TRIPI_DEV_POLICY_CPU`), whereas requesting any accelerator domain (`NPU`, `GPU`, `VPU`) while a primary model holds an exclusive accelerator lease or while deferred Vulkan teardown is active fails back to dedicated mode (`TRIPI_EMBED_CORES_DENIED_ACCEL_CONFLICT`). Quarantined domains are unconditionally refused (`TRIPI_EMBED_CORES_DENIED_DEV_QUARANTINED`).

---

## 2. Reference-Scored Cross-Encoder Reranking (V4 — `csrc/tripi_rerank.{h,c}`)

> [!IMPORTANT]
> TriPi **never** substitutes embedding cosine similarity for a trained cross-encoder score. Calling the reranker or `/v1/rerank` with an embedding-only role (`TRIPI_RERANK_ROLE_EMBED_ONLY`, `TRIPI_MODEL_ROLE_EMBED`, `TRIPI_MODEL_ROLE_EMBED_STATIC`, `TRIPI_EMBED_ROLE_STATIC`, or `TRIPI_EMBED_ROLE_CONTEXTUAL`) fails closed with `TRIPI_RERANK_ERR_EMBED_NOT_RERANKER` (**HTTP 400**).

### 2.1 Documented Scoring Modes & Reference Math

All score conversions execute in `double` precision with numerically stable exponentials and strict fail-closed rejection (`TRIPI_RERANK_ERR_NONFINITE`, HTTP `422`) on any `NaN` or `±Inf` logit:

| Mode | Enum | Reference Formula (`TRIPI_RERANK_NORM_PROBABILITY`) | Raw Mode (`TRIPI_RERANK_NORM_RAW_LOGIT`) |
| :--- | :--- | :--- | :--- |
| 1-logit classification head | `TRIPI_RERANK_SCORE_CLS_SIGMOID` | `sigmoid(z / T)` | `z` |
| 2-class classification head | `TRIPI_RERANK_SCORE_CLS_SOFTMAX2` | `softmax([z_neg, z_pos])[1] = sigmoid((z_pos - z_neg) / T)` | `z_pos - z_neg` |
| Generative yes/no label-logit | `TRIPI_RERANK_SCORE_LABEL_YESNO` | `sigmoid((log P(yes) - log P(no)) / T)` (via full-vocab logsumexp or direct `[no, yes]` logits) | `log P(yes) - log P(no)` |

### 2.2 Pair Formatting, Query-Preserving Truncation & Stable Tie Ordering

- **Pair formatting (`tripi_rerank_prepare_pair_tokens` & `tripi_rerank_format_pair_text`):**
  - `BERT`: `[CLS] + query + [SEP] + doc + [SEP]` with `token_type_ids = 0` for query and `1` for document.
  - `RoBERTa` / `XLM-R`: `<s> + query + </s> + </s> + doc + </s>` with `token_type_ids = 0`.
  - `Causal`: `prefix_ids + query + sep_ids + doc + suffix_ids`.
- **Query-preserving truncation:** Framing tokens are reserved first; query tokens are preserved intact up to `max_query_tokens` (defaulting to full content budget before any query token is cut), and document tokens consume the remaining budget (truncated first). Text formatting snaps truncation strictly to valid UTF-8 codepoint boundaries.
- **Deterministic tie ordering:** Results sort by `(relevance_score DESC, original_index ASC)` before applying `top_n`. Exact ties always preserve original input order.

### 2.3 Native Backend Hooks

- **Bidirectional encoder hook (`tripi_rerank_bert_score_fn`):** Drives `TriPiBertEncoder` (`csrc/tripi_bert_enc.h`) with `l2_normalize = false` (classification heads project unnormalized pooled hidden states) and projects through the trained `[num_classes, hidden_dim]` linear head in `double` precision.
- **Causal label-logit hook (`tripi_rerank_causal_score_fn`):** Tokenizes `prefix + query + sep + doc + suffix` via `TriPiTokenizer`, applies query-preserving truncation, evaluates full-vocabulary logits via `TriPiRerankCausalLogitsFn` (with an optional inline `TriPiEngine` adapter when `tripi_engine_c.h` is included), and computes exact `log P(yes)` and `log P(no)` via double-precision logsumexp.

### 2.4 Cohere / Jina-Compatible `/v1/rerank` & `/rerank` JSON API

`tripi_rerank_handle_json()` enforces strict JSON parsing (`TRIPI_JSON_PARSE_STRICT`, rejecting duplicate keys, unknown fields, embedded NULs, invalid UTF-8, and trailing garbage):

- **Request fields:** `model`, `query` (required non-empty), `documents` (required non-empty array of strings or `{"text": "..."}` objects), `top_n` (optional positive integer), `return_documents` (optional boolean, default `false`), `max_chunks_per_doc` (optional integer; `1` accepted, `< 1` rejected as `400`, `> 1` explicitly rejected with `TRIPI_RERANK_ERR_UNSUPPORTED_OPTION` / `400`).
- **Bounds & cancellation:** Enforces `max_documents`, `max_query_bytes`, `max_doc_bytes`, and `max_total_bytes` (returning HTTP `413` on overflow), checks cooperative `cancel_fn` before every document (returning HTTP `499` on cancellation), and emits Cohere/Jina-compatible `results[{index, relevance_score, document?}]`, `meta`, and `usage`.

---

## 3. Recall Vector Identity & Atomic Side-by-Side Migration (V5 — `csrc/tripi_recall_migrate.{h,c}`)

### 3.1 Complete Vector-Index Identity Header (`tripi_recall_vec_identity_t`)

Every versioned recall generation persists `vec_identity.json` with an embedded `identity_sha256` integrity checksum covering `schema_version` and all **7 identity fields**:

1. `provider_kind`: `legacy_hash`, `static_table`, `contextual_decoder`, or `bert_encoder`
2. `model_weights_sha256`: 64-character lowercase hex SHA-256 of model weights
3. `tokenizer_sha256`: 64-character lowercase hex SHA-256 of tokenizer metadata/vocabulary
4. `vector_dim`: exact embedding dimensionality (`1 .. 65536`)
5. `pooling_rule`: `hash`, `mean`, `cls`, `last`, or `max`
6. `instruction_prefix_sha256`: SHA-256 of the exact indexing/query instruction prefix (empty prefix hashes `""`)
7. `normalization_mode`: `l2` or `none`

`tripi_recall_vec_identity_compare()` and `tripi_recall_vec_check_compatible()` fail closed on **any** single-field mismatch (`TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH`), returning an exact `TRIPI_RECALL_MISMATCH_*` bitmask. Vectors from incompatible models, dimensions, pooling rules, tokenizers, instruction prefixes, or normalization modes are never mixed silently.

### 3.2 Legacy Store Detection

`tripi_recall_detect_store_kind()` classifies pre-V5 stores lacking `vec_identity.json` as:

- `TRIPI_RECALL_STORE_LEGACY_HASH` (e.g., `tripi_recall_meta.bin` / legacy MongrelDB files without static marker)
- `TRIPI_RECALL_STORE_LEGACY_STATIC` (legacy store with `embed_gguf.meta` / `static_embed.meta` / `tripi_recall_static.bin`)

Both set `requires_explicit_rebuild = true` and are rejected fail-closed (`TRIPI_RECALL_MIG_ERR_LEGACY_REBUILD_REQUIRED`) by compatibility checks and snapshot readers until migrated explicitly.

### 3.3 Atomic Side-by-Side Rebuild, R2 Scope Isolation & Instant Rollback

`tripi_recall_migrate.c` links **only** `tripi_json.c` and `tripi_hash.c` (zero `libtripi_engine.so` dependency). `tripi_recall_migrate_run()` invokes an isolated `TriPiRecallMigrateEncoderFn` callback so offline indexing (`tripi-index`) or sidecar embedding workers never block a live generation owner.

On-disk generation layout under `<index_root>`:

```text
<index_root>/
  current_gen.json                  # Atomically renamed active/previous generation pointer
  .migrate.lock                     # Writer-only flock serialization (readers are lock-free)
  staging/
    stage-000002-<pid>-<seq>/       # Isolated build workspace; deleted on abort/failure
  gens/
    gen-000001/                     # Immutable published generation (retained for rollback & old readers)
      vec_identity.json
      manifest.json
      partitions/
        repo/vectors.trv            # Trusted repository partition (trailing SHA-256)
        scopes/<scope_key>/vectors.trv  # Server-derived R2 tenant & conversation partitions
    gen-000002/                     # New immutable generation
      ...
```

**Migration & safety protocol:**

1. **R2 scope preservation:** Source documents (explicitly supplied or extracted directly from the active generation via `read_from_active_gen = true`) are partitioned strictly by server-derived 32-hex R2 scope keys (`REPO`, `TENANT`, `CONVERSATION`). Forged `ep::` prefixes in non-episodic documents and episodic records in `REPO` scope are rejected with `TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION`.
2. **Pre-swap verification:** Before renaming `current_gen.json`, the staged generation is reloaded and verified for:
   - exact identity match & `identity_sha256` checksum,
   - per-scope and total record count equality,
   - `.trv` binary SHA-256 checksums and scope-key binding integrity,
   - vector finiteness (`isfinite`) and L2 unit norm (`|norm - 1.0| <= 1e-3` when `L2`),
   - reference retrieval sanity probes (`sanity_probes[]` or automatic per-scope self-retrieval verification).
3. **Crash & interrupted-rebuild safety:** Any cancellation, encoder error, non-finite/bad-norm output, sanity probe failure, or interruption before `rename(current_gen.json.tmp, current_gen.json)` leaves the live `current_gen.json` and active `gens/gen-<old>/` 100% untouched.
4. **Lock-free concurrent reader safety & instant rollback:** `TriPiRecallVecReader` reads `current_gen.json` atomically via a single open file descriptor and pins its immutable `gens/gen-NNNNNN/` path. Because prior generations are preserved immutably on disk, in-flight readers continue querying safely across swaps and rollbacks (`tripi_recall_migrate_rollback()`), while newly opened readers immediately see the swapped generation.

---

## 4. Verification & Hardware Qualification

### 4.1 Portable Host Verification (ASan + UBSan + LSan + TSan + ARM64 Cross-Check)

```bash
# Host sanitizer verification (ASan+UBSan+LSan and TSan):
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
    tests/host/test_rerank_migrate_unit.c \
    csrc/tripi_embed_batch.c csrc/tripi_rerank.c csrc/tripi_recall_migrate.c \
    csrc/tripi_embed.c csrc/tripi_embed_static.c csrc/tripi_bert_enc.c \
    csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_device_lease.c \
    csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
    -lm -pthread -o /tmp/tripi_test_rerank_migrate_asan && \
    ASAN_OPTIONS="detect_leaks=1:halt_on_error=1" /tmp/tripi_test_rerank_migrate_asan && \
    rm -f /tmp/tripi_test_rerank_migrate_asan

# AArch64 Cortex-A720 cross-compile check:
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc \
    -c csrc/tripi_embed_batch.c -o /tmp/chk_eb.o && \
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc \
    -c csrc/tripi_rerank.c -o /tmp/chk_rr.o && \
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc \
    -c csrc/tripi_recall_migrate.c -o /tmp/chk_rm.o && \
rm -f /tmp/chk_eb.o /tmp/chk_rr.o /tmp/chk_rm.o
```

### 4.2 CIX P1 Hardware Qualification Status (`PENDING`)

| Track / Experiment | Board Status | Predeclared CIX P1 Gate |
| :--- | :--- | :--- |
| V3: 16/32-input micro-batching vs. serial single-owner throughput & `--embed-model` co-residency RSS/TTFT | **`PENDING`** | Report serial vs. kernel-batched tok/s separately; retain dedicated mode if co-residency hurts chat TTFT/p95 or exceeds RAM headroom |
| V4: Pinned cross-encoder (`bge-reranker-v2-m3` / `Qwen3-Reranker`) reference score parity & NDCG/MRR | **`PENDING`** | Match reference cross-encoder scores within quantization tolerance; never substitute embedding cosine |
| V5: Live R1 recall-eval-matrix comparison (legacy hash vs. migrated contextual vectors, build cost & query tail) | **`PENDING`** | Compare R1 matrix, RAM, migration duration, and p95 query latency before changing default recall vector provider |
