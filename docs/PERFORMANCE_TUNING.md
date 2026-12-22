# Single-Stream Performance Tuning, Speculation Economics & Local Adaptation (T2 & X6)

This guide documents TriPi's board-agnostic methodology for **single-stream bottleneck profiling (T2)**, **speculative decoding economics & confidence-based tree pruning (X6)**, **offline frozen-backbone LoRA adaptation (X6)**, **bounded post-commit recall utility prediction (X6)**, and **live MKKV v2 page capture (R5)** on **CIX P1 (Sky1 / CD8180)** systems (`8x Cortex-A720 + 4x Cortex-A520 + Zhouyi V3 NPU + Mali-G720 GPU + Linlon VPU`, 32 GB LPDDR5).

> [!IMPORTANT]
> Portable x86_64 host tests validate mathematical parity, memory bounds, thread safety, and AArch64 cross-compilation only. Live CIX P1 board measurements below (marked `MEASURED`) were captured on a 32 GB CIX P1 (Sky1 / CD8180) system with `./scripts/perf_mode.sh on` (and restored via `off`); unexecuted classes remain strictly `PENDING`. Never fabricate or extrapolate board measurements.

---

## 1. T2 Single-Stream Bottleneck Profiling Methodology

T2 profiles three representative single-stream (`B=1`) model classes under matched uncached prompt lengths (`PP512`) and output budgets (`TG128`), comparing plain decode against each class's best verified speculative path via interleaved **ABBA/BAAB paired blocks** with **A/A noise calibration**:

1. **Dense model (`B=1` bandwidth-bound baseline):** e.g., `smolswarm-9b-cpu-plain` vs `smolswarm-9b-cpu-spec` (or 27B dense targets such as `bonsai-27b-cpu-plain` / `bonsai-27b-cpu-dflash2` and `qwen3.8-27b-cpu-plain` / `qwen3.8-27b-cpu-spec`).
2. **Resident MoE model (`B=1` sparse active-parameter baseline):** e.g., `qwen4-35b-rco-cpu-plain` vs `qwen4-35b-rco-cpu-spec`.
3. **Heterogeneous accelerated model (Zhouyi V3 NPU + Mali-G720 GPU + Cortex-A720 CPU):** e.g., `gemma4-fast-accel-plain` vs `gemma4-fast-accel-spec`.

### 1.1 Running the T2 Bottleneck Probe

```bash
# Portable host dry run (validates ABBA/BAAB plan, attribution math, and prior-failure audit; never writes bench/):
bash scripts/run_t2_bottleneck_probe.sh --dry-run

# Live CIX P1 board run (automatically enables perf_mode.sh on and restores off via EXIT/INT/TERM trap):
bash scripts/run_t2_bottleneck_probe.sh --blocks 2 --aa-blocks 3 --runs 3
```

### 1.2 Attribution & Decision Matrix

For every target, `scripts/run_t2_bottleneck_probe.sh` ranks:
- **Phase costs (ms / prompt tok and ms / committed output tok):** prefill, decode, draft, verify, rollback, exposed I/O, and NPU exposed wait.
- **Memory-bandwidth traffic:** bytes per committed token (`est_mb_per_tok * 1048576`), effective LPDDR5 throughput (`GB/s`), and utilization against the board's practical CPU streaming ceiling (~76 GB/s).
- **Placement idle-wait attribution:** fraction of decode wall time spent waiting on an asymmetric device (`npu_exposed_wait_ms` vs CPU/GPU completion).

| Observed Dominant Bottleneck | First Controlled Trial | Promotion Criterion |
|---|---|---|
| CPU unpacking, GEMM, or intermediate copy | Fuse one hot dequantization, packing, or reduction step into its ARMv9.2 NEON kernel (`tripi_v2.c` / backend kernels). | Measurably fewer cycles/bytes and repeatable paired E2E gain with exact numerical parity. |
| Placement idle-wait (`>= 15%` decode time) | Extend `tripi_placement` probes for the affected phase and geometry; adjust one split or overlap boundary at a time. | Lower exposed wait across repeated ABBA blocks, intact timeout quarantine, zero added contention. |
| Dense decode saturates LPDDR5 (`>= 70%` ceiling) | Measure bytes/committed-tok and evaluate a compatible lower-traffic layout or calibrated quantization recipe. | Higher committed tok/s meeting declared KL/Top-1 quality gates with conversion cost reported. |

### 1.3 Prior Failed Experiments Audit (Do Not Repeat Blindly)

Before proposing a new T2 kernel or placement trial, verify what has changed relative to documented regressions in `bench/iterations.jsonl`:

| Iter | Failed Trial | Measured Outcome | Prerequisite Before Retrying |
|---:|---|---|---|
| 6 | 11-thread pool adding 4x Cortex-A520 to decode GEMM | Verify regressed `-36%` (`80.3 -> 131.3 ms`) due to A520 straggling + L3/DRAM contention | Dynamic work-stealing on compute-bound, cache-isolated phases only |
| 18 | 7x Cortex-A720 NEON attention vs Zhouyi V3 NPU FP16 FMAE/FMAO | CPU compute (`9.62 ms`) + sync (`~3.5 ms`) lost to NPU (`9.99–10.51 ms`) | Context exceeding NPU LSRAM tiling efficiency or saturated NPU |
| 19 | Post-hoc GeGLU `down_proj` 64-elem block sparsity (`thresh=0.15`) | Only `2.3%` blocks skipped; branch check added `+0.6..3.1 ms` and diverged outputs | Activation-trained structured sparsity (`>40%` zero blocks) |
| 28 | 4-bit `Q4_g64` 256-dim 262K MTP drafter head | Cut draft `9.2 -> 5.2 ms`, but `-18..21%` acceptance reduced net tok/s | QAT or mixed-precision hot vocabulary rows preserving acceptance |
| 34 | Shifting Gemma-4 `q4t` `down_proj` NPU split `12 -> 24` waves | `+6.66 ms` NPU wait (2nd wave) outweighed `-2.64 ms` CPU savings (`+4 ms` net) | Single-wave fused NPU `down_proj` kernel or smaller `K` |
| 48 | PTQ `2.125 bpw` ternary on bottom-5 Gemma-4 `gu` layers | KL degraded `0.151 -> 0.233`, cutting prose acceptance (`43.77 -> 36.01 tok/s`) | Calibrated QAT/V6 ternary weights passing KL/Top-1 gates |
| 50 | Dual even/odd int32 accumulators in `Q4_g128` NEON kernel | Increased register spills (`24 -> 32`), regressing M=4 and M=8 | Already superseded by single-nibble `sb=0..3` kernel (iter 51) |

### 1.4 T2 Hardware Measurement Record (CIX P1, `0c34462`)

Measured with `scripts/run_t2_bottleneck_probe.sh` (`blocks=1, aa_blocks=1, runs=2`, `PP512/TG128`, `RC=0`, `./scripts/perf_mode.sh on` restored `off`):

| Model Class | Plain Target (`B=1`) | Spec Target (`B=1`) | Plain `pp` / `tg` (tok/s) | Spec `pp` / `tg` (tok/s) | Effective LPDDR5 (Plain / Spec) | NPU Exposed Wait | Dominant Bottleneck | Status |
|---|---|---|---:|---:|---:|---:|---|---|
| Dense (`aa_noise=0.131%`) | `smolswarm-9b-cpu-plain` | `smolswarm-9b-cpu-spec` | `30.97` / `7.63` (`4,861.28 MB/tok`) | `31.14` / `8.50` (`tau=1.187`, `4,095.73 MB/tok`) | `36.22 GB/s (47.7%)` / `34.00 GB/s (44.7%)` | `0.0 ms` (CPU) | CPU matvec + DRAM bandwidth (`itl_p50=130.54 / p95=135.22 ms` plain; `p95=199.23 ms` spec) | **`MEASURED`** |
| Resident MoE | `qwen4-35b-rco-cpu-plain` | `qwen4-35b-rco-cpu-spec` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Accelerated (4-complex, `aa_noise=0.107%`) | `gemma4-fast-accel-plain` | `gemma4-fast-accel-spec` | `664.54` / `28.04` (`2,051.06 MB/tok`) | `429.77` / **`42.60`** (`tau=2.117`, `1,241.70 MB/tok`, `-39.5%` traffic/tok) | **`56.16 GB/s (73.9%)`** / **`51.66 GB/s (68.0%)`** | `0.0 ms` (`408` / `205` NPU jobs) | Plain decode saturates LPDDR5 (`73.9%` of 76 GB/s ceiling, `itl_p50=35.52 / p95=35.72 ms`); DSpark cuts traffic `-39.5%` (`+51.9%` `tg`, `itl_p95=50.43 ms`) | **`MEASURED`** |

---

## 2. X6 Speculation Economics, Tree Pruning & Literal Hints

Implemented in `csrc/tripi_spec_study.h` and `csrc/tripi_spec_study.c`:

- **Unified 7-Method Economics Comparator (`TriPiSpecMethod`):** Evaluates `PLAIN`, `PLD`, `PLD_LITERAL_HINTS`, `MTP`, `DSPARK`, `DFLASH2`, and `EAGLE3` on matched prompts and output budgets, integrating T1 speculative prefill priming costs (`TriPiSpecPrefillCost` from `tripi_spec_prefill.h`). Reports committed-token wall time (`ms/tok`), rejected work ratio (`rejected / drafted`), p95 pass latency, break-even output token threshold, decode speedup, end-to-end speedup, and `PLD_LITERAL_HINTS` uplift over bare `PLD`.
- **Confidence-Based Adaptive Tree Pruning (`tripi_spec_prune_tree_by_conf`):** Propagates cumulative path confidence along topological draft trees, prunes nodes below per-position (`min_token_conf`) or cumulative (`min_cum_conf`) floors, enforces hard verification budgets (`max_verify_nodes`) while preserving parent closure, and maps surviving nodes to the tightest legal verify geometry (`tripi_spec_recommend_verify_geom`).

### 2.1 X6 Speculation Sweep Hardware Record (CIX P1)

| Method | Target / Asset | Prefill Priming Overhead (ms) | Decode `ms/committed_tok` | Rejected Work Ratio | Break-Even Tokens | E2E Speedup vs Plain | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `plain` | Matched target baseline | `0.0` | `PENDING` | `0.0` | `1` | `1.00x` | `PENDING` |
| `pld` | Prompt Lookup Decoding | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `pld_literal_hints` | Authorized repo spans + tool output | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `mtp` | Native MTP heads | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `dspark` | Gemma-4 DSpark drafter | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `dflash2` | DFlash2 block-diffusion drafter | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| `eagle3` | Trained EAGLE-3 drafter | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

---

## 3. X6 Offline Frozen-Backbone LoRA Trainer & Resource Envelopes

Implemented in `csrc/tripi_lora_train.h`, `csrc/tripi_lora_train.c`, and standalone CLI `csrc/tripi_lora_train_tool.c`:

- **Pre-Allocation Resource Budgeter (`tripi_lora_train_budget`):** Computes exact FP32 parameter (`A [r, K]`, `B [N, r]`), gradient (`dA`, `dB`), AdamW optimizer state (`m`, `v` — `4x` parameter footprint), forward/backward activation scratch, frozen backbone weight footprint, and output SafeTensors file bytes *before* allocating. Plans exceeding `max_ram_bytes` fail closed before any heap allocation.
- **Exact Analytic Backward & AdamW:** Computes `y = W_frozen * x + scale * B * (A * x)` (supporting standard `alpha / r` and rsLoRA `alpha / sqrt(r)`), MSE and numerically stable cross-entropy loss, exact analytic `dA`/`dB`/`dx`, global L2 gradient clipping, and deterministic AdamW with constant/linear/cosine LR schedules. Includes `tripi_lora_train_gradcheck()` verifying central finite-difference parity (`max rel err < 1e-4`).
- **Validated PEFT SafeTensors Export:** Writes standard PEFT SafeTensors (`base_model.model.model.layers.<L>.<mod>.lora_A.weight` and `.lora_B.weight` plus `__metadata__` carrying `alpha`/`rank`) via atomic `temp + fsync + rename`, reloadable directly by `tripi_lora_open_buffer()` (`csrc/tripi_lora.h`) for inference serving (S7).

### 3.1 Single-Layer Frozen-Backbone LoRA Resource Envelopes (FP32 Adapter + AdamW)

| Projection Geometry (`K x N`) | Rank `r` | Batch `B` | Trainable + AdamW State (`4x` params) | Activation Scratch | Output SafeTensors | Frozen FP32 Backbone | Total Peak Working RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1536 x 1536` (Gemma-4 E2B attn) | 8 | 16 | `384 KiB` | `580 KiB` | `~97 KiB` | `9.0 MiB` | `~10.0 MiB` |
| `1536 x 6144` (Gemma-4 E2B FFN) | 16 | 16 | `1.88 MiB` | `1.69 MiB` | `~481 KiB` | `36.0 MiB` | `~39.6 MiB` |
| `4096 x 4096` (9B–27B attn) | 16 | 16 | `2.00 MiB` | `1.50 MiB` | `~513 KiB` | `64.0 MiB` | `~67.5 MiB` |
| `4096 x 14336` (27B FFN) | 32 | 16 | `9.00 MiB` | `4.00 MiB` | `~2.25 MiB` | `224.0 MiB` | `~237.0 MiB` |

*(When the frozen backbone is quantized to Q4/Q8, pass `frozen_weight_bytes_override` to account for the actual quantized memory footprint.)*

---

## 4. X6 Bounded Post-Commit Recall Utility Predictor

Implemented in `csrc/tripi_spec_study.h` / `csrc/tripi_spec_study.c` (`TriPiRecallUtilityModel`):

- **Strictly Post-Commit Updates:** `tripi_recall_utility_update()` requires `phase == TRIPI_RECALL_PHASE_POST_COMMIT`. Calls during speculative drafting (`TRIPI_RECALL_PHASE_SPEC_DRAFT`) or recurrent state rollback (`TRIPI_RECALL_PHASE_RECURRENT_ROLLBACK`) are rejected fail-closed with zero weight mutation and counted in `rejected_non_commit_updates`.
- **Strict Tenant Isolation & Zero Text Retention:** Stores only 8 scalar numeric weights + bias per tenant in a bounded LRU-capped slot table (checked against `max_memory_bytes` before allocation). No prompt text or identifiers are stored, and updates for tenant A never influence predictions for tenant B.
- **Instant Erasure:** `tripi_recall_utility_erase_tenant()` scrubs tenant weights and metadata via volatile zeroing and immediately restores predictions for that tenant to the neutral untrained prior (`0.5`).

---

## 5. R5 Standalone Live MKKV v2 Capture Helper (`tripi-capture-mkkv`)

Implemented in `csrc/tripi_capture_mkkv_tool.c`:

- Wraps `tripi_gemma4_open()`, `tripi_gemma4_prefill()`, and `tripi_gemma4_capture_mkkv_v2()` to capture real live DMA KV ring blobs into validated MKKV v2 files (self-checked with `tripi_mkkv_parse()` + `tripi_mkkv_validate_numeric()`, written atomically via temp+fsync+rename).
- Matches the exact `--capture-helper` contract of `scripts/run_mkkv_vs_text_probe.sh` (`--model`, `--npu-cache`, `--scope-id`, `--quant-v2`, `--n-tokens`, `--prefix-text`, `--out`), emitting `prefix_tokens`, `rendered_prefix_tokens`, and `capture_ms` JSON on stdout.
- **CIX P1 Live Verification (`0c34462`, `MEASURED`):** Standalone `./build/tripi-capture-mkkv` on `Nemotron-3.5-Bolt-E4B` (`own_lim=24`, live Zhouyi V3 NPU) succeeded (`RC=0`) capturing `scope_id=0 (FULL_0_23)`, `quant_v2=2 (INT8_G32)`, `128` tokens across `24` layers into a self-validated `3,899,988`-byte (`3.8 MiB`) blob in `1,446.58 ms` (`prefill=634.35 ms`, `encode=812.22 ms`). `scripts/run_mkkv_vs_text_probe.sh` pre-captures all planned blobs before launching `tripi-server` so `/dev/aipu` CMA allocations never overlap.

```bash
# Example CIX P1 board invocation paired with R5 probe:
bash scripts/run_mkkv_vs_text_probe.sh \
    --model /path/to/gemma-4-E4B-it-Q8_0.gguf \
    --npu-cache /path/to/gemma4-e4b-npu \
    --capture-helper ./build/tripi-capture-mkkv
```

---

## 6. Board Safety Checklist (CIX P1)

- Never write to `/sys/class/devfreq/*aipu*`.
- Never send forced termination (`kill -9`) to potentially PanVK-active GPU/server processes; always use graceful `SIGTERM` -> bounded grace -> `SIGINT` -> bounded grace -> halt with `board_unsafe` leaving any hung PID untouched.
- Always restore normal clocks via `./scripts/perf_mode.sh off` (`EXIT`/`INT`/`TERM` trap installed in `scripts/run_t2_bottleneck_probe.sh`).
