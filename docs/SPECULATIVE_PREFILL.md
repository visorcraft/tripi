# Speculative Prefill Economics & Cost Attribution (T1)

[TriPi Documentation](README.md) | [Gemma 4 E2B Guide](models/gemma-4-e2b.md) | [Benchmarks](BENCHMARKS.md)

## Overview

On CIX P1 (Sky1 / CD8180) with Gemma-4 E2B (`TNPU0003` 4-complex split NPU + Mali-G720 GPU head + 7x Cortex-A720) and the Pure-C DSpark external drafter, speculative decoding delivers a large decode throughput win on long responses (`tg128`), while incurring extra prefill work (full-depth auxiliary hidden-state tail capture + drafter context priming) before the first emitted token (`TTFT`).

### Historical Reference Baseline (Warm 512-Token Prompt)

Recorded two-run medians on matching model and prompt hashes (`bench/scoreboard.json`; **must be reproduced on the current build**):

| Target (`fast` tier, warm 512-token prompt) | Prefill (`pp512`) | Warm TTFT | Decode (`tg128`) |
| :--- | ---: | ---: | ---: |
| `gemma4-fast-accel-plain` | `656.45 tok/s` | `779.96 ms` | `27.52 tok/s` (`36.337 ms/tok`) |
| `gemma4-fast-accel-spec` (DSpark) | `406.97 tok/s` | `1,259.41 ms` | `42.47 tok/s` (`23.546 ms/tok`) |

The `479.45 ms` TTFT delta captures all differences across the prefill paths (reduced KV-only prefix ratio, full-depth tail execution, auxiliary capture, synchronization, and DSpark priming) and must be profiled before attributing cost to any single stage.

---

## Break-Even Mathematical Model

For a request emitting $N \ge 1$ total output tokens (with token 1 included in TTFT):

$$T_{\text{plain}}(N) \approx \text{TTFT}_{\text{plain}} + \frac{N - 1}{\text{decode\_tps}_{\text{plain}}}$$

$$T_{\text{spec}}(N) \approx \text{TTFT}_{\text{spec}} + \frac{N - 1}{\text{decode\_tps}_{\text{spec}}}$$

Let $\Delta_{\text{overhead}} = \text{TTFT}_{\text{spec}} - \text{TTFT}_{\text{plain}}$ (ms) and per-token decode savings:

$$s = \frac{1000}{\text{decode\_tps}_{\text{plain}}} - \frac{1000}{\text{decode\_tps}_{\text{spec}}} \quad (\text{ms/tok})$$

Speculation wins on total completion time iff $(N - 1) \cdot s > \Delta_{\text{overhead}}$, giving the break-even token threshold:

$$N^* = \left\lceil 1 + \frac{\Delta_{\text{overhead}}}{s} \right\rceil$$

Using the historical 512-token reference:
- $\Delta_{\text{overhead}} = 1259.41 - 779.96 = 479.45\text{ ms}$
- $s = 36.3372 - 23.5460 = 12.7912\text{ ms/tok}$
- Additional decode steps $= 479.45 / 12.7912 \approx 37.48$
- Total break-even output length $N^* = \lceil 38.48 \rceil = \mathbf{39\text{ tokens}}$

When `max_new` is insufficient to amortize priming overhead (`overhead_ms > (max_new - 1) * savings_ms_per_tok`), the request can be routed to plain mode **before** incurring full-depth tail capture and drafter priming. Because `max_new` is only an upper bound, `adaptive` mode optionally applies a conservative realized-length estimator trained online from scalar output counts only.

---

## Non-Overlapping Phase Cost Attribution

`TriPiSpecPrefillProfile` (`csrc/tripi_spec_prefill.h`, `csrc/tripi_spec_prefill.c`) uses an **exclusive phase stack** (`tripi_spec_prefill_phase_push` / `tripi_spec_prefill_phase_pop`) to attribute wall time across disjoint buckets without double counting nested phases:

| Bucket | Meaning |
| :--- | :--- |
| `prefix_restore_ms` | Scheduler KV prefix restore before uncached prefill |
| `kv_only_prefix_ms` | DP KV-only (`L0..own_lim-1`) prefix chunks |
| `full_depth_tail_ms` | Full-depth (`L0..nl-1`) tail chunks / L14→L34 continuation (excludes nested aux capture and sync) |
| `aux_capture_ms` | Auxiliary hidden-state gather (`g4_gather_aux_rows`) |
| `target_head_ms` | Target LM head (3-way NPU+GPU+CPU argmax, fused top-k, or full logits) |
| `drafter_priming_ms` | External drafter context ingest (`tripi_drafter_step_linear` with `do_draft == 0`) |
| `sync_ms` | Cache clean/inval, chain wait (`fn_chain_wait`), head wait (`fn_head_wait`), and barriers |
| `verification_ms` | Target verify batch execution during speculative decode |
| `rollback_ms` | Speculative rollback / `tripi_gemma4_commit_pos` / state restore |

Alongside the disjoint phase buckets, the profile records:
- `ttft_ms` (T1 − T0), `t2_minus_t1_ms` (T2 − T1), and `total_completion_ms` (Tend − T0)
- `logical_prompt_tokens`, `cached_prefix_tokens`, `uncached_prompt_tokens`, `kv_only_tokens`, `full_depth_tokens`
- `requested_tail_aux`, `effective_tail_aux`, and `actual_aux_rows` (exact clamped row count)
- `decoded_tokens`, `drafted_tokens`, `accepted_tokens`, `committed_tokens`, `verify_passes`, `acceptance_rate`, `committed_toks_per_pass`
- `peak_rss_bytes` and `peak_memory_bytes`

**Zero-Overhead Disabled Contract:** Passing `NULL` for the profile pointer (the default on `TriPiGemma4Runner`) takes a single null-pointer check and performs zero `clock_gettime()` calls, zero allocations, and zero extra work.

---

## `TRIPI_G4_TAIL_AUX` Semantics & Sweep Methodology

`TRIPI_G4_TAIL_AUX` controls how many trailing uncached prompt tokens run through the full 35-layer path to feed DSpark auxiliary hidden states (default: `128`):

- **`TRIPI_G4_TAIL_AUX=0` requests the full available prompt where legal** (all uncached tokens within drafter context headroom `dr_tmax - max_new - 32` run full-depth). It is **not** a zero-cost tail.
- When the uncached prompt exceeds drafter headroom, `tripi_spec_prefill_plan_tail_aux()` clamps `effective_tail_aux` identically to `csrc/tripi_generate.c` (`dr_cap_t = max(32, dr_tmax - max_new - 32)`, capped to `[32, 256]` on full-prompt overflow).
- When `uncached_prompt_tokens <= requested_tail_aux`, all uncached tokens run full-depth (`kv_only_prefix_rows == 0`, `actual_aux_rows == uncached_prompt_tokens`).
- All sweep runs (`{32, 64, 128, 256, 0}`) record the exact `actual_aux_rows` after clamping while preserving chunk planning (`tripi_gemma4_plan_kv_chunks`), bounds checks, position offsets, and fallback paths.

---

## Opt-In Policy Controls & Precedence

All T1 pre-priming optimizations are **strictly opt-in** so default behavior remains unchanged pending CIX P1 hardware evidence:

| Control | Values | Default | Behavior |
| :--- | :--- | :--- | :--- |
| `TRIPI_SPEC_PREFILL_POLICY` | `off` \| `auto` \| `adaptive` | `off` | `off`: legacy behavior with zero break-even overhead. `auto`: routes to plain before priming when `overhead_ms > (max_new - 1) * savings_ms_per_tok`. `adaptive`: adds conservative online realized-length estimation. |
| `TRIPI_SPEC_PRIMING_MODE` | `eager` \| `reduced_tail` \| `deferred_after_t1` | `eager` | Selects eager priming, KV-only prefix + reduced tail priming, or deferred priming after emitting verified T1 (always evaluated jointly with `T2 - T1` and total completion time!). |
| `TRIPI_G4_TAIL_AUX` | `0` or positive int | `128` | Trailing aux rows captured for Gemma-4 drafter (`0` = full prompt where legal). |

### Authoritative Precedence

1. **Hard eligibility & global disable:** `!drafter_loaded`, `!backend_compatible`, `spec_disable_all`, or `max_new <= 1` always run plain.
2. **Explicit per-request / user choices:** `drafter_policy == TRIPI_POLICY_OFF` or `TriPiReqOptions.spec_prefill_mode == TRIPI_SPEC_PREFILL_OFF` always run plain; `drafter_policy == TRIPI_POLICY_ON` or `spec_prefill_mode == TRIPI_SPEC_PREFILL_ON` always run speculative prefill (when eligible).
3. **Policy `off` (default):** Preserves legacy behavior with zero break-even overhead.
4. **Decode governor coordination (`TRIPI_SPEC_GATE`):** If `TRIPI_SPEC_GATE=0` (economics gate explicitly disabled), prefill economics gating does not suppress speculation. If the decode governor already parked speculation (`decode_gate_off_prior` or non-positive decode savings), prefill routes directly to plain before priming.
5. **Break-even routing (`auto` / `adaptive`):** Routes to plain before priming when overhead cannot be amortized; otherwise primes and runs speculative decode.

### Privacy & State Isolation Invariant

`TriPiSpecPrefillPolicy` is strictly engine-private and stores **only** model/drafter SHA-256 fingerprints and scalar EWMA timings/token counts. It **never** retains prompt text, token IDs, or user content. Switching model or drafter identity cleanly resets the EWMA without cross-model contamination.

---

## Validated Drafter-State Reuse Safety Rules

`TriPiDrafterReuseKey` and `tripi_drafter_reuse_is_compatible()` enforce strict safety invariants before any cached drafter KV state may be reused across requests or turns:

1. **Target KV alone is NEVER valid drafter state:** `drafter_state_captured` must be `true`; a target KV checkpoint alone is unconditionally rejected (`TRIPI_DRAFTER_REUSE_ERR_NO_DRAFTER_STATE`).
2. **Target verification precedes all speculative output:** Both cached and request keys must have `target_verified == true`. No speculative token may ever precede target verification.
3. **Exact multi-key match required:**
   - `model_fp`, `drafter_fp`, and `tokenizer_fp` (non-empty exact SHA-256 match)
   - `tenant_scoped` and `tenant_id` (cross-tenant or scoped/unscoped mismatch rejected; scoped mode with empty tenant fails closed)
   - `prefix_token_digest` (SHA-256 over exact prefix token IDs)
   - `kv_pos`, `drafter_ctx_len`, `drafter_pos_offset == kv_pos - drafter_ctx_len`, `tail_aux_rows`, `kv_rebase_count`, `aux_layer_hash`
   - `rollback_epoch` (monotonic epoch incremented on every rollback, reset, rebase, or invalidation)
4. **Fail-closed reset on ANY mismatch:** `tripi_drafter_reuse_validate_or_reset()` invalidates the cached key, clears digests/flags, increments `rollback_epoch`, signals `need_reset = true`, and falls back to the known-good fresh priming path.

---

## CIX P1 Board Benchmarking & Promotion Gate

Use `scripts/run_gemma4_spec_prefill_probe.sh` to validate plans on a host and execute reproducible sweeps on a CIX P1 board:

```bash
# Portable host dry-run validation (emits full plan, clamping, and historical break-even check; no hardware required)
bash scripts/run_gemma4_spec_prefill_probe.sh --dry-run

# Live CIX P1 board sweep (automatically runs ./scripts/perf_mode.sh on with EXIT/INT/TERM trap restoring off)
TRIPI_MODELS_DIR=/path/to/models bash scripts/run_gemma4_spec_prefill_probe.sh \
  --tier fast --blocks 2 --aa-blocks 3 --runs 3 \
  --out bench/gemma4_spec_prefill_probe.json
```

### Board Safety Rules

- Live runs enable peak clocks via `./scripts/perf_mode.sh on` and always restore default clocks via an `EXIT INT TERM` trap running `./scripts/perf_mode.sh off`.
- Never write to `/sys/class/devfreq/*aipu*`.
- Subprocess timeout teardown uses bounded `SIGTERM` followed by bounded `SIGINT` only; on hang the harness reports the live PID, marks `board_unsafe`, and halts remaining hardware tests without force-killing a potentially PanVK-active process.
- Never fabricate measurements; host dry-runs emit `"measured": false` and `"status": "PENDING_BOARD_RUN"`.

### Promotion Gate Criteria

No default (`TRIPI_SPEC_PREFILL_POLICY=off`, `TRIPI_G4_TAIL_AUX=128`, `TRIPI_SPEC_PRIMING_MODE=eager`) may change until live CIX P1 paired ABBA/BAAB measurements demonstrate:

1. **Deterministic token parity** against the verified baseline and clean rollback on every mismatch/cancellation.
2. **Zero disabled-path overhead** (`TRIPI_SPEC_PREFILL_POLICY=off` and `prof == NULL`).
3. **Paired ABBA/BAAB win exceeding A/A measurement noise** without material p95 latency or quality regression.
4. **Joint `T2 - T1` and total completion time verification** so deferred priming cannot masquerade as a speedup via lower TTFT alone.
5. **Combined fast-path experimental target:** `>= 500 tok/s` `pp512` and `>= 40 tok/s` `tg128` in the same PP512/TG128 run (`600 tok/s` `pp512` stretch target). A verified short-answer routing policy may promote independently if it meets gates 1–4 even if the combined throughput stretch target is not met.
