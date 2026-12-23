# TriPi Request-Selected LoRA Serving (`docs/LORA_SERVING.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md) · [Auth & Security](AUTH_AND_SECURITY.md)

This guide specifies TriPi's safe request-selected LoRA serving layer (`csrc/tripi_lora_registry.{h,c}`, task **S7**) on **CIX P1 (Sky1 / CD8180)** and portable host verification targets.

---

## 1. Architecture Overview

TriPi separates static adapter loading (`csrc/tripi_lora.{h,c}`, PEFT SafeTensors and GGUF LoRA stacking up to `TRIPI_MAX_LORAS = 8`) from multi-tenant server selection and lifecycle management (`TriPiLoraRegistry` and `TriPiLoraOwnerCtx`):

- **Bounded registry (`TRIPI_LORA_REG_MAX_ADAPTERS = 64`):** Stores immutable adapter metadata per slot: unique ID (`[A-Za-z0-9][A-Za-z0-9._-]{0,62}`, never containing `+`), optional bound `base_model_id`, validated absolute filesystem path (rejecting relative paths and `..` traversal), immutable 64-hex SHA-256 weight digest, default scale, positive RAM cost, authorized tenant allowlist, and required auth scopes.
- **LRU RAM budget (`ram_budget_bytes`):** Tracks resident adapter bytes under lock. Loading an unloaded adapter evicts only idle (`refcount == 0`) adapters in strict least-recently-used order, running teardown outside the registry lock. When active pinned adapters prevent fitting a new selection within budget, acquisition fails cleanly with HTTP `400`.
- **Immutable digest verification:** When `verify_digest_on_load` is enabled, the registry computes `tripi_sha256_file_full()` outside the lock before invoking the weight loader and rejects tampered files with `TRIPI_LORA_REG_ERR_DIGEST_MISMATCH` (`500`).

---

## 2. Supported & Excluded Family Combinations

Request-selected runtime LoRA requires CPU projection hooks (`tripi_v2_*_set_lora` / `tripi_flung_set_lora`). Eligibility is enforced via `tripi_lora_check_family_support()` **before** loading or attaching weights:

| Model Family / Execution Path | Runtime Request-Selected LoRA | Reason / Guidance |
| :--- | :---: | :--- |
| Dense GQA (`TRIPI_FAMILY_DENSE`, CPU projections) | **Supported** | Supports single and stacked PEFT SafeTensors / GGUF LoRA adapters (`<= 8`). |
| MoE / GDN / ShortConv (`TRIPI_FAMILY_MOE`, CPU projections) | **Supported** | Supports Q/K/V/O, GDN, ShortConv, FFN, and shared-expert LoRA slots on CPU path. |
| Qwen4 (`TRIPI_FAMILY_QWEN4`, CPU projections) | **Supported** | Supported via `tripi_v2_q4_set_lora()` on CPU projection path. |
| gpt-oss (`TRIPI_FAMILY_GPTOSS`, CPU projections) | **Supported** | Supported via `tripi_v2_gptoss_set_lora()` on CPU projection path. |
| FLUNG (`TRIPI_FAMILY_FLUNG`, CPU projections) | **Supported** | Supported via `tripi_flung_set_lora()`. |
| **Gemma-4 (`TRIPI_FAMILY_GEMMA4`)** | **Excluded (HTTP 400)** | Runs fused Zhouyi V3 TNPU0003/TNPU0004 binary graphs; use an offline-merged GGUF. |
| **PixelLM (`TRIPI_FAMILY_PIXELLM`)** | **Excluded (HTTP 400)** | Specialized byte-level backend without runtime LoRA hooks. |
| **Nemotron-H (`TRIPI_FAMILY_NEMOTRON_H`)** | **Excluded (HTTP 400)** | Mamba-2 SSM / hybrid backend without runtime LoRA hooks. |
| **Dense-27B NPU path (`is_dense27b_npu == true`)** | **Excluded (HTTP 400)** | Fused NPU projection path; switch to CPU projection path or offline-merged GGUF until path-specific NPU LoRA exists. |

> [!NOTE]
> Pure base-model requests (`n_items == 0`, no adapters selected) remain unconditionally allowed on every family, including Gemma-4, PixelLM, Nemotron-H, and dense-27B NPU.

---

## 3. Authentication, Authorization & Selection Syntax

Adapter resolution (`tripi_lora_registry_resolve()`) executes **strictly after** H2 principal authentication (`TriPiAuthMode` / `TriPiAuthPrincipal`). Unauthenticated callers cannot probe adapter IDs or trigger weight loads.

### Supported Selection Forms

1. **Inline `base+adapter` syntax** in `"model"`:
   - Single adapter (uses registered `default_scale`): `"model": "qwen3-8b+sql-v1"`
   - Ordered multi-adapter stack (`<= 8`): `"model": "qwen3-8b+sql-v1+style-v2"`
2. **Structured `adapters` array** alongside base `"model"`:
   ```json
   {
     "model": "qwen3-8b",
     "adapters": [
       {"id": "sql-v1", "scale": 0.8},
       {"id": "style-v2", "scale": 1.0}
     ]
   }
   ```

### Ambiguity, Validation & HTTP Status Matrix

| Condition | Status Code | `TriPiLoraRegStatus` |
| :--- | :---: | :--- |
| Valid selection (or pure base model) | `200` | `TRIPI_LORA_REG_OK` |
| Unload / unregister requested while active leases hold adapter | `202` | `TRIPI_LORA_REG_DEFERRED` |
| Dual selector (`base+adapter` AND `adapters[]`), or catalog model ID collides with `base+adapter` | `400` | `TRIPI_LORA_REG_ERR_AMBIGUOUS` |
| Duplicate adapter ID, empty segment, invalid scale (`<= 0`, `> max_scale`, `NaN`/`Inf`), base mismatch | `400` | `TRIPI_LORA_REG_ERR_INVALID` |
| RAM budget exceeded even after evicting all idle adapters | `400` | `TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED` |
| Unsupported family (Gemma-4, PixelLM, Nemotron-H, dense-27B NPU) | `400` | `TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY` |
| Missing or invalid credentials when auth is enabled | `401` | `TRIPI_LORA_REG_ERR_UNAUTHENTICATED` |
| Authenticated tenant or scope not permitted for any selected adapter | `403` | `TRIPI_LORA_REG_ERR_FORBIDDEN` |
| Unknown or removing adapter ID | `404` | `TRIPI_LORA_REG_ERR_NOT_FOUND` |
| Adapter currently pending unload (`UNLOAD_PENDING`) | `409` | `TRIPI_LORA_REG_ERR_UNLOADING` |
| Owner non-quiescent (requests in flight) or registry shutting down | `503` | `TRIPI_LORA_REG_ERR_NOT_QUIESCENT` / `SHUTDOWN` |
| On-disk SHA-256 mismatch, weight load error, or attach failure | `500` | `TRIPI_LORA_REG_ERR_DIGEST_MISMATCH` / `LOAD_FAILED` / `ATTACH_FAILED` |

---

## 4. Cache Partitioning & MKKV Page Invalidation

Each resolved `TriPiLoraSelection` computes three deterministic SHA-256 digests:

- **`adapter_digest`**: ordered hash over `(id, sha256_hex)` (empty `""` for base model).
- **`adapter_scale_digest`**: ordered hash over `(id, sha256_hex, canonical_f32_le(scale))` (empty `""` for base model).
- **`canonical_sorted_digest`**: order-independent sorted diagnostic digest over `(id, sha256_hex, canonical_f32_le(scale))`.

### Integration Rules

1. **E2 v2 `ctx_key` & `prefix_key` partitioning:** Calling `tripi_lora_selection_apply_req_opts(&sel, &req_opts)` populates `TriPiReqOptions.adapters` in exact selection order using `"<id>:<sha256_hex>"` and canonical float32 scales.
   - Base-model requests (`n_items == 0`) leave `opts.adapters` empty and produce byte-identical v2 keys to legacy unadapted runs.
   - Any difference in adapter IDs, weight digests, composition order (`A+B` vs `B+A`), or scales (`1.0` vs `0.5`) yields distinct `ctx_key` and `prefix_key` values, preventing cross-adapter KV checkpoint reuse.
2. **Dependent cache invalidation:** Whenever `tripi_lora_owner_switch_quiescent()` switches to a different adapter selection (or rolls back after an attach failure), it sets `*out_caches_invalidated = true` so the scheduler invalidates dependent KV, prefix, and logit caches.
3. **Automatic MKKV disable (`disable_mkkv_reuse`):** Whenever `sel->n_items > 0`, `sel->disable_mkkv_reuse` is set to `true` and `tripi_lora_selection_compatible_with_mkkv()` returns `false`. Resident MKKV pages captured without active LoRA weights are never injected into LoRA-adapted execution.

---

## 5. Batching Compatibility, Refcounted Leases & Quiescent Switching

- **Strict batching rule (`tripi_lora_can_batch_together` / `tripi_lora_can_batch_leases`):** Continuous batching may group two requests **only** when their adapter sets are **byte-identical** — identical adapter count, IDs, composition order, immutable SHA-256 weight digests, canonical float32 scales, and (at the lease level) loaded generations.
- **Refcounted in-flight leases (`tripi_lora_registry_acquire` / `release`):** Every request acquires a `TriPiLoraLease` holding `refcount` on all selected adapters across queueing, prefill, decode, and cancellation.
  - Calling `tripi_lora_registry_unload()` or `tripi_lora_registry_unregister()` while `refcount > 0` transitions the slot to `UNLOAD_PENDING` / `REMOVING` (blocking new acquisitions) and **defers** weight teardown until the final active lease calls `tripi_lora_registry_release()`, eliminating use-after-free races.
- **Quiescent owner boundary (`TriPiLoraOwnerCtx`):** `tripi_lora_owner_switch_quiescent()` switches the active adapter binding on an engine only when `in_flight_requests == 0`. Switching to an identical selection is a zero-cost no-op that preserves caches. If backend attachment fails, the owner immediately detaches back to a clean base-model state with zero dangling handles.

---

## 6. Verification

```bash
# Host-native ASan+UBSan+LSan + TSan suite:
make test-lora-registry-unit

# AArch64 (CIX P1 Cortex-A720) cross-compile spot check:
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc \
    -c csrc/tripi_lora_registry.c -o /tmp/chk_lora_registry.o && rm -f /tmp/chk_lora_registry.o
```

---

## 7. Per-Request Memory-Conditioned LoRA Scale Routing (`7ab0dab`)

For single-adapter runtime `--lora` deployments that want full adapter strength when memory context is present and a lighter scale on plain chat requests (for example, `1.0` with memory vs `0.5` plain):

- **CLI flags (both default to `1.0`, finite range `[0.0, 16.0]`):**
  - `--lora-memory-scale <f>` — applied when memory/recall context is injected (`mongrel_kv_v2_b64`, `mongrel_kv_page_handle`, auto-MKKV binding, or recall injection on OpenAI/Ollama/protocol routes).
  - `--lora-plain-scale <f>` — applied to plain requests without memory context (and `/infill`).
- **Optional per-request JSON override:** `"lora_scale": <f>` (finite `[0.0, 16.0]`) on OpenAI and Ollama request bodies. Returns HTTP `400` if invalid, combined with `adapters` / `base+adapter`, or sent to a model without runtime `--lora`.
- **Health capability fields (`GET /health`):** exposes `"supports_per_request_lora_scale"` (`true` iff the primary model has runtime `--lora`), `"lora_memory_scale"`, and `"lora_plain_scale"`.
- **Quiescent switching & isolation:** `tripi_scheduler.c` keeps `sched_req_adapters_match()` strict across canonical float32 scales (`+0.0f == -0.0f`), drains active batches before admitting a different scale, and invokes `tripi_engine_set_lora_scale_mult()` only at quiescent boundaries (single-stream launch or `n_active == 0 -> 1`). Backends (`dense`, `moe`, `qwen4`, `gptoss`, `flung`) skip LoRA matmuls completely when `scale_mult == 0.0f` and run the exact unscaled path when `scale_mult == 1.0f`.
- **Fail-closed hardware caveat:** Models without runtime `--lora` — explicitly including **Gemma-4 (`TNPU0003/TNPU0004` fused Zhouyi V3 NPU graphs)** — reject `--lora-memory-scale` / `--lora-plain-scale` at startup (exit `2`) and per-request `"lora_scale"` with HTTP `400`. Use an offline-merged GGUF or a CPU projection backend when per-request scaling is required.
