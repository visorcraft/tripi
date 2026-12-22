# KV Precision Profiles & Per-Backend Continuous Batching (X3 & X4)

This document specifies TriPi's request-selectable KV cache precision profiles (`csrc/tripi_kv_profile.{h,c}`), per-backend continuous batching coordinators (`csrc/tripi_batch_backends.{h,c}`), and opt-in routing-history expert prefetching (`csrc/tripi_stream_policy.{h,c}`) for CIX P1 (Sky1 / CD8180) deployments.

---

## 1. X3: Request-Selectable KV Precision & Heterogeneous Slot Allocation

### 1.1 Allocation-Time vs. Per-Slot Configuration Inventory

TriPi separates immutable model/backend KV geometry from request-selectable per-slot layout parameters (`tripi_kv_profile_param_inventory()`):

| Parameter | Scope | Affects Checkpoint Digest | Must Match to Co-Batch | Notes |
|---|---|---|---|---|
| `model_id`, `n_layers`, `n_swa_layers`, `kv_heads`, `head_dim`, `recurrent_state_bytes` | Allocation-time | Yes | Yes | Fixed by loaded model weights and architecture. |
| `fixed_graph_restricted`, `fixed_graph_flags` | Allocation-time | Yes | Yes | Static compiled graphs (for example, Gemma-4 `.tnpu` fixed KV rings) lock all per-slot KV parameters to `fixed_profile`. |
| `codec` (`F16`, `Q8_0`, `K8V4_HAD`, `HAD4`, `HAD3`) | Per-slot (locked on fixed-graph) | Yes | Yes | Must satisfy backend `supported_codec_mask` and `head_dim` divisibility/power-of-two requirements. |
| `tmax` | Per-slot (locked on fixed-graph) | Yes | By default (`allow_mixed_tmax_batch=false`) | Logical context ceiling per slot; validated against `alloc.max_tmax`. |
| `swa_window`, `sink_tokens` | Per-slot (locked on fixed-graph) | Yes | Yes | `sink_tokens < swa_window` when `swa_window > 0`, and `sink_tokens < tmax`. |
| `recent_bf16_cap` | Per-slot (locked on fixed-graph) | Yes | Yes | Exact BF16 recent-token ring paired with Hadamard cold archives (`K8V4_HAD`, `HAD4`, `HAD3`). |
| `profile_name` | Per-slot | No | No | Human-readable label only. |

### 1.2 Supported Codecs & Checked Per-Slot Sizing

`tripi_kv_profile_slot_bytes()` uses overflow-checked arithmetic for every multiplication, addition, and 64-byte alignment step (returning `TRIPI_KV_ERR_OVERFLOW` on overflow):

| Codec | K Storage / Head | V Storage / Head | `head_dim` Requirement |
|---|---|---|---|
| `F16` | `2 * D` bytes | `2 * D` bytes | `D > 0` |
| `Q8_0` | `(D / 32) * 34` bytes | `(D / 32) * 34` bytes | `D % 32 == 0` |
| `K8V4_HAD` | `(D / 32) * 34` bytes (`Q8_0`) | `(D / 32) * 18` bytes (`HAD4`) | `D >= 32` and power of two |
| `HAD4` | `(D / 32) * 18` bytes | `(D / 32) * 18` bytes | `D >= 32` and power of two |
| `HAD3` | `2 + ceil(3 * D / 8)` bytes | `2 + ceil(3 * D / 8)` bytes | `D >= 32` and power of two |

For SWA layers (`swa_window > 0`), physical storage is bounded by `min(tmax, swa_window + sink_tokens)` rows. Per-slot recurrent state (`recurrent_state_bytes` for GDN/ShortConv/Mamba) is reserved alongside attention KV.

### 1.3 Fixed-Graph Restrictions, Preallocated Dispatch & Heterogeneous Slot Pool

- **Fixed-graph rejection:** When `alloc.fixed_graph_restricted` or `TRIPI_KV_FIXED_GRAPH_*` is set (such as Gemma-4 `.tnpu` static compiled rings), `tripi_kv_profile_validate()`, `tripi_kv_profile_select_prealloc()`, and `tripi_kv_slot_pool_alloc()` fail closed with `TRIPI_KV_ERR_FIXED_GRAPH` on any attempt to alter `codec`, `tmax`, `swa_window`, `sink_tokens`, `recent_bf16_cap`, or `layout_flags`.
- **Preallocated profile dispatch (`tripi_kv_profile_select_prealloc`):** Matches a request's `required_tmax`, codec preference (`strict_codec` or fallback), window/sink requirements, and optional byte budget to the tightest compatible preallocated profile with deterministic tie breaking.
- **Heterogeneous per-slot allocator (`TriPiKvSlotPool`):**
  - Reserves checked bytes against a hard `budget_bytes` ceiling with mutex synchronization and generation-tagged `TriPiKvSlotHandle` handles (rejecting stale/double frees with `TRIPI_KV_ERR_STALE`).
  - Backing allocation happens before mutating reservation counters or slot entries so budget OOM and OS allocation failures **never half-allocate** or perturb live slots.
  - `tripi_kv_slot_pool_advance()` enforces `cur_pos + add_tokens <= tmax` (`TRIPI_KV_ERR_BOUNDS`).
  - `tripi_kv_slot_pool_rollback()` enforces `target_pos <= cur_pos` and rejects rollbacks into non-sink tokens already evicted by an active SWA ring (`TRIPI_KV_ERR_EVICTED`).

### 1.4 Layout-Aware Batching & Checkpoint Identity

- **Co-batching (`tripi_kv_profiles_batch_compatible`):** Two slots can co-batch only when both validate and agree on `codec`, `swa_window`, `sink_tokens`, `recent_bf16_cap`, `layout_flags`, `layout_version`, and (unless `allow_mixed_tmax_batch` is enabled on a dynamic non-fixed-graph backend) `tmax`.
- **Checkpoint identity (`tripi_kv_profile_identity_hash` / `tripi_kv_profile_ckpt_compatible`):** Computes a canonical SHA-256 digest (`tripi.kv.layout.v1`) over model geometry, fixed-graph flags, codec, `tmax`, SWA window, sink count, `recent_bf16_cap`, and layout flags. Cross-layout restores (any differing field or tampered digest) are rejected fail-closed.

---

## 2. X4: Per-Backend Continuous Batching & Routing-History Prefetch

### 2.1 Capability & Eligibility Gate (`tripi_batch_backend_eligible`)

Continuous batching progresses one proven backend and batch cap (`B = 2 -> 4 -> 8`) at a time. `tripi_batch_backend_eligible()` enforces fail-closed restrictions before admitting any `B > 1` batch:

- Rejects `has_mkkv == true` (`TRIPI_BATCH_REJECT_MKKV_ACTIVE`) — MKKV-injected requests stay single-stream (`B = 1`).
- Rejects `has_literal_hints == true` (`TRIPI_BATCH_REJECT_LITERAL_HINT`) — literal-hint requests stay single-stream (`B = 1`).
- Rejects `has_mixed_kv_layout == true` (`TRIPI_BATCH_REJECT_MIXED_KV_LAYOUT`).
- Rejects unproven fixed-graph batches (`TRIPI_BATCH_REJECT_FIXED_GRAPH`) and unproven batched speculative verification (`TRIPI_BATCH_REJECT_SPEC_UNVERIFIED`).
- Validates backend-specific geometry (`n_experts`/`top_k` for NVMe-MoE, `num_loops >= 2` for LoopRes, `block_size`/`flow_steps >= 2` for FLUNG, `proj_dim`/`patch_step` for multimodal prefill) and proven `backend_max_batch` in `{1, 2, 4, 8}`.

### 2.2 Per-Backend Coordinators

1. **NVMe-Streamed MoE (`TriPiMoeBatchCoord`):**
   - Each slot owns strictly isolated `in_act`, `out_act`, and `partial_acts[top_k * hidden_dim]` buffers (zero shared mutable per-sequence activations).
   - Resident expert entries maintain cross-slot reference counts (`pin_count`) and slot pin masks (`pin_slot_mask`) so releasing slot A never evicts an expert still pinned by slot B. Under full pin pressure, partial pins unwind atomically (`TRIPI_BATCH_ERR_PIN_PRESSURE`).
   - `tripi_moe_batch_schedule_reads()` deduplicates overlapping experts across `B = 2, 4, 8` slots and emits sorted unique uncached reads.
   - `tripi_moe_batch_execute_layer()` accepts experts in any NVMe completion order into per-slot partial buffers and reduces strictly in canonical `k = 0 .. top_k - 1` order, matching `B = 1` bit-for-bit.

2. **Opt-In Routing-History Expert Prefetch (`TriPiRoutingPrefetcher` in `tripi_stream_policy.{h,c}`):**
   - **Default OFF** (`cfg.enabled = 0`; opt in via config or `TRIPI_STREAM_ROUTING_PREFETCH=1`).
   - Tracks bounded per-`(slot, layer)` history rings and decayed cross-layer/temporal co-occurrence tables.
   - Enforces a strict **demand-starvation guard**: defers all speculative prefetches whenever `demand_pending > 0` or queue occupancy reaches `total_qd - demand_headroom_qd`.
   - Applies a waste-ratio circuit breaker and tracks `prefetches_useful`, `prefetches_wasted`, `demand_stalls`, `demand_stall_ns`, `demand_guard_deferrals`, and `cache_pollution_events` in `TriPiRoutingPrefetchStats` (kept strictly outside the ABI-frozen 312-byte `TriPiStreamStats`).

3. **LoopRes (`TriPiLoopResBatchCoord`):**
   - Owns per-sequence `hidden`, `residual_bank[1 + R * num_sb]`, `kv_buf`, `recurrent_state`, and explicit checkpoint snapshots.
   - Executes ragged batches wave-by-wave across loop passes `0 .. R - 1` with bit-exact parity against serialized `B = 1` execution.
   - Explicit `snapshot()` / `rollback()` and mid-pass cancellation (`TRIPI_BATCH_ERR_CANCELLED`) restore exact pre-token/pre-checkpoint KV, recurrent, residual, and hidden state without perturbing surviving batch slots.

4. **FLUNG (`TriPiFlungBatchCoord`):**
   - Isolates per-sequence `flow_step`, SplitMix64 `rng_state`, owned `x_t` / `hint` latents, and per-sequence stopping (`stable_stop`, `stop_id`, `total_steps`, cancellation).
   - `tripi_flung_batch_slots_compatible()` and `tripi_flung_batch_group_compatible()` co-batch only active unstopped sequences with matching `(flow_step, total_steps, block_size, kv_type)`, preserving exact per-seed isolated parity.

5. **Multimodal Prefill (`TriPiMmPrefillBatchCoord`):**
   - Validates non-overlapping placeholder token spans, embedding offsets, `patch_step` alignment, and per-span SHA-256 `media_digest`.
   - Separates pure-text inputs from media inputs and groups media batches only when `(n_spans, img_w, img_h, n_frames, n_tokens)` match.
   - Keys the projection cache by SHA-256 over `(tenant_id, arch, proj_dim, patch_step, img_w, img_h, n_frames, n_tokens, media_digest)` to prevent cross-image and cross-tenant cache collisions.
   - **Vision-GPU Quarantine Gate:** When `vision_gpu_faulted == true`, GPU projection is skipped completely and all affected inputs run full CPU projection. If a GPU projection fails mid-batch, `vision_gpu_faulted` latches `true`, all partial GPU outputs are wiped without caching, and full CPU projection executes for every affected span in the batch.

---

## 3. Verification

Run the standalone host sanitizer suites (ASan+UBSan+LSan and TSan), existing stream-policy regression suite, and AArch64 cross-compilation checks:

```bash
# 1. X3 + X4 host unit suite under ASan + UBSan + LSan
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
    tests/host/test_kv_batch_unit.c csrc/tripi_kv_profile.c \
    csrc/tripi_batch_backends.c csrc/tripi_stream_policy.c csrc/tripi_hash.c \
    -pthread -lm -o /tmp/tripi_test_kv_batch_asan && \
    ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
    UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
    /tmp/tripi_test_kv_batch_asan && rm -f /tmp/tripi_test_kv_batch_asan

# 2. X3 + X4 host unit suite under TSan
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
    tests/host/test_kv_batch_unit.c csrc/tripi_kv_profile.c \
    csrc/tripi_batch_backends.c csrc/tripi_stream_policy.c csrc/tripi_hash.c \
    -pthread -lm -o /tmp/tripi_test_kv_batch_tsan && \
    TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
    /tmp/tripi_test_kv_batch_tsan && rm -f /tmp/tripi_test_kv_batch_tsan

# 3. Existing stream policy suite (verifies 312-byte TriPiStreamStats & zero regressions)
make test-stream-policy-unit

# 4. AArch64 Cortex-A720 cross-compile checks (zero warnings under -Werror)
for f in csrc/tripi_kv_profile.c csrc/tripi_batch_backends.c csrc/tripi_stream_policy.c; do
    zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
        -Wall -Wextra -Werror -Wno-unused-function -I csrc \
        -c "$f" -o "/tmp/chk_$(basename "$f" .c)_$$.o" && \
    rm -f "/tmp/chk_$(basename "$f" .c)_$$.o"
done
```
