# Min-Max KV-Page Scoring & Paged CPU Decode Selection Design for CIX P1

[TriPi documentation](../README.md) · [Docs Index](README.md)

> **Status:** Wave 7A/7B Implemented & Measured on CIX P1 — **Strictly Opt-In (`default OFF`)**. **Closed / do not pursue.** `5.6K` (`bf3d553`) and `12K–16K` (`239a100`) board results are `MEASURED`. Do not re-run these probes, budget sweeps, `64K` extensions, scorer follow-ons, or Wave 8A/8B expansions of this road. Do not promote `budget=0.20` or `0.50`. Long context stays on bounded KV + MongrelDB recall.
> **Scope:** Hardware-physics audit, mathematical analysis, risk ledger, minimal C11 API (`csrc/tripi_kv_page.{h,c}`), and live CIX P1 (Sky1 / CD8180) silicon results for TriPi's **min-max KV-page scoring and paged CPU decode selection** stack (`8× Cortex-A720 + 4× Cortex-A520 + Zhouyi V3 NPU + Mali-G720 MC10 + 32 GiB LPDDR5-6400 + local PCIe Gen4 ×4 NVMe`).

---

## 1. Executive Summary

Long-context CPU decode on **CIX P1 (Sky1 / CD8180)** runs over a **unified `30.6 GiB` usable LPDDR5-6400 fabric** (`~70.2 GB/s` empirical multi-master ceiling), **`~4.96 GB/s`** sustained Cortex-A520 `io_uring + O_DIRECT` local NVMe bandwidth at `1 MiB` transfers (`6.39 GB/s` seq / `6.16 GB/s` random `1 MiB` in `bench/nvme_fio_phase0.json`), and heterogeneous fixed-graph accelerators (Zhouyi V3 NPU `.tnpu` bundles and PanVK GPU kernels) alongside TriPi's existing `19.12 MiB` Bounded-KV + Cortex-A520 MongrelDB `v0.70.4` recall stack (`100%` 10-task RULER 128K on Gemma-4 E2B).

When pure-GQA models such as `Qwen3-30B-A3B` decode at long context (`4K–64K+`) over full linear KV caches in RAM, reading every KV row on every token saturates unified LPDDR5 bandwidth. Three candidate architectural layers were evaluated for TriPi:
1. **Component A:** Stateless min-max KV-page scoring (`16`-token pages, FP32 `kmin`/`kmax`, heuristic GQA query pooling, deterministic sink/recent/partial-tail pinning, branchless ARM64 NEON scoring) plus opt-in `M=1` paged CPU decode attention.
2. **Component B:** Compute-slack / NVMe retrieval bandwidth budgeting for selective cold-KV restoration.
3. **Component C:** A 64-byte cache-line segmented hybrid radix-tree + hash-table persistent prefix index with `1 MiB` coalescing extents.

**Architectural Verdict (tightened after independent read-only adversarial codebase review — see §8; closed after Wave 7B board results in §9):**
- **NO-GO** for building a monolithic Wave 7 across all three components (page scoring + runtime NVMe budgeter + 64B segmented radix index + NVMe KV storage).
- **GO, then closed:** a **small, stateless, independently testable Component A CPU decode-visibility experiment** (`csrc/tripi_kv_page.{h,c}` + host sanitizer/TSan tests + shadow-mode attention-mass measurement on `Qwen3-30B-A3B` CPU `Q8_0` `M=1` linear full KV) answered the decisive question:
  > *Can heuristic KV-page skipping cut real CIX P1 long-context LPDDR5 decode attention reads enough to deliver a measurable end-to-end speedup without unacceptable quality loss?*
- **Answer:** decode speedup is real (`5.6K` `+57.6%` byte-exact; `12K–16K` `budget=0.20` ~`2.0×`), and quality fails at `12K–16K`. Full-budget sparse stayed byte-exact, so selection is the break. **Do not pursue this road further.**

| Component | Fit on CIX P1 / TriPi | Decision | Hard Constraints |
| :--- | :--- | :---: | :--- |
| **Component A:** Cheap ARM64 NEON KV-page scoring (`16t` pages, `kmin`/`kmax`, GQA pooled `q` heuristic, deterministic pins) | **Measured heuristic; quality fails at `12K–16K`** on CPU-attention pure-GQA decode (`Qwen3-30B-A3B` native `F16`/`Q8_0`) | **Closed (Wave 7A/7B done)** | Explicitly a **heuristic** (pooled `q` + cross-head sum is NOT a per-head attention upper bound). Keep default `off`. Do not pursue further. |
| **Component B:** Compute-slack / NVMe bandwidth retrieval budgeting (fair-share allocator, `>0.95 -> 1.0` bypass, floor) | **Unproven on CIX P1** (single-request hybrid models like `SmolSwarm-9B` do not stall NVMe even at 128K; dependency chain exposes first scored layer; `W10` contention) | **Closed with this road** | Wave 7B did not prove quality-adjusted value at `12K–16K`. Do not start NVMe KV restore from these results. Hard-disable whenever `W10` weight streaming is active on the same physical SSD; preserve `sizeof(TriPiStreamStats) == 312`. |
| **Component C:** 64B hybrid radix-tree + high-fanout hash table + 1 MiB coalescing extent allocator | **Premature** (R7 `tripi_prefix_index.{h,c}` is not yet wired into `tripi_scheduler.c`; no production trace proving checkpoint duplication or lookup bottleneck) | **Cut from Wave 7 (Wave 8+ Reference Spec)** | Wire and measure existing R7 first. If ever built, requires a transactional `reserve -> write+checksum -> publish -> lease -> retire -> reclaim` protocol, full v2 identity + `TriPiKvPageCompat`, exact token verification, and exclusion of recurrent models from fixed-512t boundaries. |
| **Gemma-4 Zhouyi V3 NPU sparse page holes** | **Incompatible / Negative ROI** | **Explicit Non-Goal** | `gattn_part_f16` (`csrc/tripi_g4_kernels.c`) operates on contiguous ranges + scalar `kv_min_pos` (`91b7923`) under a `32 KiB` LSRAM ceiling; Gemma-4 E2B + A520 MongrelDB already achieves `100%` 10-task RULER 128K in `19.12 MiB` KV. |
| **Qwen4 QSA replacement / Recurrent skipping** | **Regressive / Invalid** | **Explicit Non-Goal** | Never replace Qwen4's trained QSA indexer (`csrc/tripi_qwen4.inc:1625`); never selectively skip or reset GDN, ShortConv, Mamba-2, or CCA recurrent state. |

---

## 2. Hardware Physics on CIX P1 (Sky1 / CD8180)

### 2.1 System Parameters & Design Implications

| Dimension | CIX P1 (Sky1 / CD8180) Hardware Reality | Implication for TriPi Paged KV Selection |
| :--- | :--- | :--- |
| **Compute Engines** | `8× Cortex-A720` (`2.2–2.6 GHz`) + `Zhouyi V3 NPU` (`19 GB/s`, 12 TECs) + `Mali-G720 MC10` (`46.8–55.9 GB/s`) | Per-layer prefill compute intervals are long enough that several hybrid models never saturate local NVMe at `B=1`. |
| **Main Memory** | **`30.6 GiB` usable unified LPDDR5-6400** (`~70.2 GB/s` empirical multi-master ceiling) | Reading `32K–64K` full KV from RAM during CPU decode directly contends for LPDDR5 bandwidth. Skipping KV reads in RAM is testable independently of NVMe. |
| **Local Storage** | Local PCIe Gen4 ×4 NVMe (`6.39 GB/s` seq, `6.16 GB/s` random `1 MiB` `O_DIRECT`, **`~4.96 GB/s`** sustained A520 `io_uring` at large reads) | `6.16 GB/s` is a `1 MiB` measurement (`bench/nvme_fio_phase0.json`), **not** a scattered `17 KiB` page-read measurement. Single SSD is shared with `W10` weight streaming (`csrc/tripi_stream.c`). |
| **Scoring Cores** | `8× Cortex-A720` (`fp16/i8mm/dotprod/sve2`) + `4× Cortex-A520` (`1.8 GHz`) sharing `12 MiB` L3 | Scoring latency on CIX P1 must be measured directly against LPDDR5 read traffic, heap selection overhead, and thread dispatch cost (never assumed to stay L3-resident). |
| **Existing Long-Context & Prefix Stack** | Bounded-KV (`19.12 MiB` KV) + A520 MongrelDB `v0.70.4` (`100%` 10-task RULER 128K) + `tripi_kv_hadamard` + scheduler `.tckp` (`--checkpoint-dir`) + standalone unwired R7 `tripi_prefix_index` + Gemma-4 MKKV | Any paged KV-selection feature must cleanly separate **attention visibility**, **physical RAM residency**, and **NVMe retrieval** rather than conflating them. |

### 2.2 Separate Three Independent Architectural Concerns

A critical design discipline on CIX P1 is **never** conflating three distinct mechanisms:
1. **Attention visibility (Wave 7 scope):** Keeping full linear KV buffers allocated in RAM while skipping unranked KV pages inside CPU attention (`csrc/tripi_v2_attn.c`). Cuts LPDDR5 attention traffic only; does **not** reduce RAM footprint.
2. **Physical RAM residency (Wave 8+ only):** Replacing linear `[tmax, NKV, kv_hb]` allocations (`csrc/tripi_v2.c`) with a logical-to-physical paged KV allocator, per-sequence ownership, batch slot mapping, and rollback. Only this yields RAM savings.
3. **NVMe selective retrieval (Wave 8+ only):** Offloading evicted KV segments to NVMe and streaming selected pages back into RAM under bandwidth budgeting. Requires proving a real restore bottleneck and scattered-read NVMe throughput first.

### 2.3 Bandwidth & Layer-Interval Estimates on CIX P1

Using verified `bench/scoreboard.json` `pp_med_tps` values, exact binary sizes (`1 KiB = 1,024 B`, `1 MiB = 1,048,576 B`, `1 GiB = 1,073,741,824 B`, `64K = 65,536`, `128K = 131,072`), and `Q8_0` (`34 B / 32 dims`):

| Model (`bench/scoreboard.json` Target) | Attention Layers | KV Size / Tok / Layer (`Q8_0` / `F16`) | Total Full-Attn KV @ `64K` (`128K`) | Mean Layer Interval @ `n_new=64` *(Upper Bound Only!)* | Naive Per-Layer Demand @ `64K` (`128K`) | Realistic CIX P1 Verdict |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **`Qwen3-30B-A3B`** (`qwen3-30b-a3b-cpu-plain`, `pp512 = 71.78 tok/s`; `cpu-spec = 73.86`) | `48` full GQA (`NKV=4, HD=128`) | `1,088 B` (`Q8_0`) / `2,048 B` (`F16`) | `Q8_0`: **`3.1875 GiB`** (`6.375 GiB`)<br>`F16`: **`6.00 GiB`** (`12.00 GiB`) | `18.58 ms/L` | `Q8_0`: **`3.84`** (`7.68`) GB/s<br>`F16`: **`7.23`** (`14.45`) GB/s | **Primary Wave 7B CPU decode-visibility target** (48 homogeneous GQA layers, zero recurrence). NVMe restore stalls at `128K` `Q8_0`, `>=64K` `F16`, or `B>=2`—deferred to Wave 8. |
| **`SmolSwarm-9B`** (`smolswarm-9b-accel-plain`, `pp512 = 45.97`; `cpu-plain = 31.78`) | `8` full GQA (`NKV=4, HD=256`) + `24` GDN | `2,176 B` (`Q8_0`) | **`1.0625 GiB`** (`2.125 GiB`) + fixed GDN state | `173.9 ms` (`accel`) / `251.7 ms` (`cpu`) between full-attn layers | `Q8_0`: **`0.82`** (`1.64`) GB/s (`accel`) | **No single-request NVMe stall even at 128K!** Earlier draft erred `4×` by dividing by 32 layers instead of 8 full-attn intervals. Recurrent GDN blocks segmented restore. |
| **`Muse Glimmer 1.5 30B`** (`muse-glimmer-1.5-accel-plain`, `pp512 = 13.27`; `cpu-plain = 8.54`) | `13` full **NoPE** (`NKV=2, HD=128`) + `39` SWA (`W=2048`) | `544 B` (`Q8_0`) / `1,024 B` (`F16`) | `Q8_0`: **`0.4316 GiB`** (`0.8633 GiB`) + fixed SWA | `371.0 ms` (`accel`) / `576.5 ms` (`cpu`) between NoPE layers | `Q8_0`: **`0.10`** (`0.19`) GB/s (`accel`) | **NVMe never stalls at B=1.** Candidate for Wave 8+ in-RAM NoPE decode visibility only after Qwen3 proves value. |
| **`Gemma-4 E2B`** (`gemma4-fast-accel-plain`, `pp512 = 656.45`) | `3` global owners (`own_lim=15`, `NKV=1, HD=512`, `W=2048` default) + `12` SWA | `2,048 B` (`F16`) | `12.375 MiB` global + `6.75 MiB` local = **`19.125 MiB`** bounded | N/A (bounded ring stays in RAM) | N/A | **Explicit Non-Goal for NPU:** Static `.tnpu` `gattn_part_f16` has no page table; `19.12 MiB` KV + MongrelDB already achieves 100% 10-task RULER 128K. |
| **`Gemma-4 E4B / Bolt`** (`nemotron-bolt-e4b-accel-plain`, `pp512 = 243.24`) | `4` global owners (`FA_5_11_17_23`, `own_lim=24`, `NKV=2, HD=512`) + `20` SWA | `4,096 B` (`F16`) | `35.25 MiB` bounded (`1.0 GiB` unbounded @ `64K`) | N/A (NPU bounded ring) | N/A | **Explicit Non-Goal for NPU:** Same `.tnpu` contiguous-range restriction + shared consumer layers `L24..41`. |
| **`Qwen4-35B-A3B`** (`qwen4-35b-rco-cpu-plain`, `pp512 = 81.25`; `accel-plain = 77.19`) | `10` **QSA** + `30` GDN | `Q8_0` KV + `idx_k_pool` | Native trained QSA sparse above `>= 2052` visible tokens | N/A | Native QSA already selects `<= 2048 + kpool` cells | **Do NOT use Component A:** Never replace Qwen4's trained `idx_q_w`/`idx_k_w` indexer (`csrc/tripi_qwen4.inc:1625-1926`). |
| **`gpt-oss-120b` / `Qwen3-235B` (`--stream`)** | Pure/hybrid GQA | NVMe SSD **62%–76% saturated** by `W10` weights | `~3–10 GiB` | Weight-I/O bound | Contends directly with `W10` `demand_q` | **Hard-disable NVMe KV offload** whenever `W10` weight streaming uses the same physical SSD. |

> [!WARNING]
> **Why mean per-layer duration is NOT true available retrieval slack (`t_slack`):**
> A request does **not** stall "iff `kv_bytes_per_layer / mean_layer_time > BW_share`". At any **scored** layer `l`, the query `q_l` is computed only after layer `l`'s upstream norm, Q projection, and RoPE—immediately before layer `l`'s attention! Therefore, the preceding layer `l-1`'s duration is **not** available overlap slack for layer `l`'s selection-dependent reads; layer `l`'s scoring + NVMe fetch sits **directly on the critical path**! Lookahead overlap exists only for *subsequent* reused layers (`l+1 .. l+5`), which must still fetch all 5 reused layers' KV inside their respective per-layer compute intervals while accounting for summary reads, queueing, read amplification, completion publication, and LPDDR5 interference. Any Wave 8 budgeter must profile actual **selection-ready-to-attention-consume slack** per model on CIX P1, not mean prefill duration.

---

## 3. Component A — Min-Max KV-Page Scoring & ARM64 NEON Fast Path

### 3.1 Mathematical Reality: Heuristic Ranking, NOT a Per-Head Upper Bound

Component A summarizes each committed 16-token KV page by its elementwise coordinate minima and maxima (`kmin`, `kmax`) and computes a coordinatewise box score against a GQA-grouped mean-pooled query vector `q_pool[NKV, HD]` summed across all KV heads (`E = NKV * HD`):

$$q_{\text{pool}}[\text{kvh}, d] = \frac{1}{n_q \cdot \text{gqa}} \sum_{t=0}^{n_q - 1} \sum_{g=0}^{\text{gqa}-1} q[t,\; \text{kvh}\cdot\text{gqa} + g,\; d]$$

$$\text{score}(p) = \sum_{e=0}^{E-1} \max\!\Big(q_{\text{pool}}[e] \cdot k_{\min}[p, e],\; q_{\text{pool}}[e] \cdot k_{\max}[p, e]\Big)$$

**CRITICAL MATHEMATICAL CLARIFICATION (Do Not Overclaim):**
1. The coordinatewise box formula is a valid upper bound **ONLY for the exact single query vector `q_vec` supplied to the scorer** against enclosing key extrema in exact arithmetic (`score(q_vec, p) >= max_{t in p} dot(q_vec, k_t)`).
2. **It is NOT an upper bound on individual query-head or individual-token attention logits after GQA/token mean pooling or cross-head summation!**
   - *Counterexample (GQA head cancellation):* For 1 KV head, 2 query heads (`q0 = +100`, `q1 = -100`), and `k = +1`: `q_pool = 0`, so `page_score = 0` even though head 0's true attention dot product is `+100`!
   - *Counterexample (cross-KV-head cancellation):* Summing per-KV-head scores lets KV head A (`+50`) cancel KV head B (`-50`), ranking a critical page near zero.
   - Because TriPi computes independent per-query-head logits, softmax maxima, denominators, and outputs (`csrc/tripi_v2_attn.c:363-424`), Component A must be documented and evaluated strictly as a **heuristic page-ranking function**.
3. **Attention scaling:** Standard GQA scales logits by `1/sqrt(HD)` (a positive constant within one homogeneous layer that preserves ranking), whereas CCA uses per-head temperature scaling (`csrc/tripi_v2.c:7950-7974`). Raw box scores are never directly comparable across heterogeneous layers or interpretable as attention probabilities.
4. **Validation requirement:** Unit tests verify the exact box-bound property **for the exact vector supplied to the scorer** (within a documented FP32 accumulation tolerance), while Wave 7B **shadow mode** measures **actual per-head retained softmax probability mass** on real `Qwen3-30B-A3B` inference before enabling any sparse attention kernel!

### 3.2 Summary Precision, Rounding Soundness & `Q8_0` Arithmetic

- **Wave 7A/7B Reference Summary Format — FP32 (`key_min_f32[E]`, `key_max_f32[E]`):**
  - Why FP32 first? Storing FP16 extrema widened with FP32 `nextafterf` is **mathematically broken** (for example, `1.0001f` rounds down to FP16 `1.0000`, and `nextafterf(1.0001f, +INFINITY)` is `1.0001001f` which *still* rounds down to FP16 `1.0000 < 1.0001f`!).
  - At `32K` tokens (`2,048` pages) on `Qwen3-30B-A3B` (`E = 512`), FP32 summaries occupy `2,048 × 2 × 512 × 4 B = 8.0 MiB` per scored layer (`64 MiB` across `8` scored layers @ `stride=6`)—tiny compared to `3.1875 GiB` `Q8_0` KV (`~2.0%`), while completely eliminating FP16 rounding errors and FP16 overflow edge cases during Wave 7 validation!
  - If profiling later justifies halving summary bandwidth via FP16 storage (Wave 7B+/8), outward rounding MUST step in the **FP16 bit representation itself** (checking `(float)h < val` → increment FP16 magnitude toward `+∞`; `(float)h > val` → step toward `-∞`, rejecting non-finite/overflowing extrema!).
- **Native `Q8_0` Arithmetic Consistency (`csrc/tripi_v2_attn.h:221-255`):**
  - Build summaries strictly from the **actual quantized KV representation consumed by attention** (`v2_kv_dequant_head_q8_0()` for `Q8_0`, `(float)(__fp16)` for `F16`)—never from pre-quantization FP32 keys!
  - Note a subtle FP rounding difference: `v2_dot_f32_q8_0()` accumulates `sum(q * (float)qs)` per 32-element block and multiplies by `dh` once, whereas `v2_kv_dequant_head_q8_0()` multiplies each element by `dh` first. Therefore, exact bitwise inequality (`score >= dot`) cannot be asserted across different accumulation orders; tests check exactness up to a documented FP32 ULP tolerance and validate accumulation overflow (checking finiteness of both inputs AND pooled/accumulated outputs).
- **Wave 7 Supported KV Formats — Native v2 `F16` and `Q8_0` ONLY:**
  - `csrc/tripi_v2_attn.c` dispatches solely on `kv_type == 0` (`F16`) and `kv_type == 1` (`Q8_0`).
  - MKKV `INT4_G32`/`INT8_G32` (`csrc/tripi_mkkv.c`, separate scale arrays) and Hadamard `HAD3`/`HAD4`/`K8V4_HAD` (`csrc/tripi_kv_hadamard.h`, FWHT rotation + BF16 recent-token ring) have distinct layouts and domain semantics and are **explicitly rejected in Wave 7** (not conflated into a fake universal `K_page[16, NKV, kv_head_bytes]` layout!).
  - *Wave 8+ note for Hadamard KV:* `K8V4_HAD` keeps keys in unrotated `Q8_0` (compatible with primal summaries), whereas `HAD3`/`HAD4` store FWHT-rotated keys (`H·k`) requiring matching query/summary domain tags (`PRIMAL` vs `FWHT`, fail-closed on mismatch) and accounting for the BF16 recent-token ring transition. Computing primal summaries before lossy Hadamard quantization does NOT guarantee enclosure of reconstructed keys, and whether FWHT loosens or tightens coordinatewise extrema depends on the key distribution.

### 3.3 ARM64 NEON Scoring Kernel & Determinism Guarantees

For any finite ordered extrema (`kmin[e] <= kmax[e]`, validated at summary build and checked against NaN/Inf), the sign-select identity holds:
$$\max(q \cdot k_{\min},\; q \cdot k_{\max}) = q \cdot \begin{cases} k_{\max} & q \ge 0 \\ k_{\min} & q < 0 \end{cases}$$

Precomputing a per-element sign mask `uint32_t q_neg_mask[E]` (`q_pool[e] < 0.0f ? 0xFFFFFFFFu : 0u`) **once per scored layer** allows the ARM64 NEON inner loop over FP32 summaries to execute branchlessly with `vbslq_f32` + `vfmaq_f32`:

```c
/* Portable scalar reference (authoritative on x86_64 host & ARM64 validation) */
float acc = 0.0f;
for (uint32_t e = 0; e < E; e++) {
    float q = q_pool[e];
    float k = (q < 0.0f) ? p_kmin[e] : p_kmax[e];
    acc += q * k;
}

/* ARM64 NEON fast path over FP32 summaries (E = NKV * HD, multiple of 8): */
float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
for (uint32_t e = 0; e < E; e += 8) {
    float32x4_t k0 = vbslq_f32(vld1q_u32(q_neg_mask + e),     vld1q_f32(p_kmin + e),     vld1q_f32(p_kmax + e));
    float32x4_t k1 = vbslq_f32(vld1q_u32(q_neg_mask + e + 4), vld1q_f32(p_kmin + e + 4), vld1q_f32(p_kmax + e + 4));
    acc0 = vfmaq_f32(acc0, vld1q_f32(q_pool + e),     k0);
    acc1 = vfmaq_f32(acc1, vld1q_f32(q_pool + e + 4), k1);
}
float score = vaddvq_f32(vaddq_f32(acc0, acc1));
```

- **Honest performance & determinism note:**
  - Do **not** assume unmeasured L3 residency (`8–16 MiB` of summaries at 32K–128K competes with weights/activations for CIX P1's `12 MiB` shared L3, and scanning `4 MiB` in `100 µs` already implies `~41.9 GB/s` effective throughput excluding query pooling, heap selection, and dispatch!). Measure real scoring + selection µs on CIX P1 (see §9 for live `bf3d553` measurements).
  - Because NEON `vfmaq_f32` + pairwise horizontal reduction (`vaddvq_f32`) differs in rounding order from left-to-right scalar summation, NEON and scalar scores are **numerically close (within FP32 tolerance), NOT guaranteed bit-identical**, and near-tied pages at the top-K boundary can occasionally swap between scalar and NEON. Both implementations use deterministic `(score desc, page_id asc)` tie-breaking within a single binary.
  - Fail-closed validation checks finiteness of `q_pool`, `kmin`, `kmax`, `kmin <= kmax`, and finite final score (never silently masking corrupted extrema).

### 3.4 Exact Pinning, Partial Pages, Causal Visibility & RoPE / Topology Caveats

1. **Exact Pinning & Budget Arithmetic:**
   - Given `n_full_pages = seq_len / 16` full 16-token pages and `tail_rem = seq_len % 16` valid tokens in the active trailing partial page:
     - **Trailing partial page (`tail_rem > 0`):** ALWAYS kept **unconditionally dense** (only tokens `[n_full_pages * 16 .. seq_len)` are attended; padding slots `[seq_len .. (n_full_pages + 1) * 16)` are **never** visible!).
     - **Mandatory pinned full pages:** Unique union of `sink_pages = [0 .. min(pin_sink_pages, n_full_pages))` and `recent_pages = [max(0, n_full_pages - pin_recent_pages) .. n_full_pages)`. Overlapping sink/recent intervals are deduplicated (never double-counted!).
     - **Budget semantics:** For Wave 7 in-RAM attention visibility, target count is `k_target = ceil(budget * n_full_pages)`. Let `n_pinned = |union(sink_pages, recent_pages)|`. If `k_target <= n_pinned`, select the exact `n_pinned` mandatory pages (never dropping a mandatory pin) and report **both** `requested_budget` and `effective_selected_frac = n_selected / n_full_pages` (e.g., on 32 pages with 12 pins and `budget = 0.20`, `effective_selected_frac = 12/32 = 37.5%`). For Wave 8+ remote retrieval with `local_mask`, count resident pages separately and report `effective_remote_fetch_frac` independently of `effective_selected_frac`.
     - Note: TriPi's verified `S=64` sink optimum comes from Gemma-4 bounded-KV (`docs/LONG_CONTEXT_AND_RECALL.md`) and serves only as a sensible starting point (`pin_sink_pages = 4`) for Qwen3—not a proven optimum for sparse Qwen3 attention.

2. **Causal Visibility, Future-Query Leakage & Speculative Rollback:**
   - **Future-query leakage trap:** Pooling queries across an entire prefill chunk (`M > 1`) makes earlier tokens' page selections depend on **future** tokens in the chunk, breaking strict causal equivalence and contaminating teacher-forced perplexity evaluation and speculative verification (where rejected draft tokens could alter target page selection!).
   - **Speculative rollback trap (`csrc/tripi_v2.c`):** Pure-GQA speculative rollback does zero state restore because overwritten KV suffixes are simply ignored via sequence length. If uncommitted speculative tokens updated `kmin`/`kmax` extrema, rejecting those tokens **cannot** undo the extremum update without recomputing the entire page!
   - **Hard Wave 7 Rules:**
     1. Never summarize uncommitted/speculative tokens (build summaries only for committed full 16-token pages, tagged with `(page_gen, valid_tokens)`).
     2. Restrict Wave 7B live sparse attention strictly to **single-token decode (`M == 1`, `attn_mode == 0`, linear full KV, single request, no speculative verification, no continuous batching, no SWA/ring wrap, no RoPE rebase)**!

3. **RoPE & Hybrid Layer Topology Caveats:**
   - **Conditional RoPE (`L->use_rope`):** Most TriPi backends (`tripi_v2.c`, `tripi_qwen4.inc`, `tripi_g4_kernels.c`, `tripi_nemotron_h.c`) store post-RoPE keys, **except** layers with `L->use_rope == 0` (e.g., `Muse Glimmer 1.5` full-attention NoPE layers).
   - **RoPE rebasing & ring overwrite invalidation:** Rotation `R(Δ)` does not commute with elementwise `min`/`max`, and ring-buffer overwrites invalidate cached page extrema even when `pos_offset == 0`. Therefore, Wave 7 **rejects bounded/ring KV (`kv_ring_cap > 0`) and rebased KV** completely; summaries bind `(page_gen, valid_tokens)` rather than a lone `rebase_epoch`.
   - **Query pooling cancellation:** Mean-pooling post-RoPE queries across multiple tokens cancels high-frequency rotary channels (even 16 tokens span multiple cycles of the fastest rotary frequency, so no multi-token window is "RoPE-safe"!). On `M == 1` decode in Wave 7B, `n_q == 1`, so only GQA head pooling (`gqa = 8` on Qwen3-30B) occurs—isolating GQA head pooling cleanly from multi-token RoPE phase cancellation!
   - **No generic layer scheduler in Wave 7A:** Hybrid architectures carry complex invariants that a flat `layer_kind[]` enum cannot capture (e.g., LoopRes virtual-layer pass boundaries `nl_mem = nl + (R-1)*core_len`, CCA `is_conv == 3` owning BOTH recurrent state and KV cache, Gemma-4 metadata-driven owner/consumer sharing at `csrc/tripi_gemma4.c:1720-1759`, Qwen4's native QSA threshold `(pos0 + n) > (idx_top_k + kpool - 1)` i.e. `>= 2052` visible tokens plus trailing partial pool at `csrc/tripi_qwen4.inc:1626-1926`, and Mamba-2 / GDN / ShortConv recurrent layers). Wave 7B targets **one known-compatible model (`Qwen3-30B-A3B`: 48 homogeneous full-GQA layers)** explicitly; additional models enter only in Wave 8+ with backend-specific eligibility contracts.

---

## 4. Component B — Compute-Slack / NVMe Retrieval Budgeting (Closed with this road)

Component B stayed out of Wave 7. Wave 7B then failed the `12K–16K` quality gate, so this NVMe restore road is **closed**. Do not implement Component B from the KV-page results. Below is the retained architectural specification and risk ledger.

### 4.1 Quality Risk & Fail-Closed Budget Policy

Because GQA-pooled min-max page scoring is an approximate heuristic (§3.1), aggressive page skipping can drop tail attention heads, miss long-range needles, or degrade multi-step reasoning and coding accuracy—exceeding TriPi's strict `<= 1.0 pp` quality-regression gate used for opt-in promotions (R5/R6). TriPi therefore enforces a conservative, fail-closed budget policy:

| Budget `b` (`TRIPI_KV_PAGE_BUDGET`) | Policy & Risk Assessment |
| :---: | :--- |
| **`1.00`** | Full-page dense parity validation mode (`0` pages skipped; verifies zero-overhead paged kernel correctness against dense `v2_run_attn`). |
| **`0.50`** | Measured at `12K` on `Qwen3-30B-A3B`: one retrieval prompt stayed byte-exact, and shadow `worst_min=0.0014` still dropped a head. **Not a promotion candidate.** Do not widen the feature from this budget. |
| **`0.20`** *(Opt-In Default)* | Default budget only when a user explicitly sets `TRIPI_KV_PAGE_MODE=sparse`. `5.6K` was byte-exact; `12K–16K` lost byte-exact parity. **Do not promote. Must remain opt-in (`default off`).** |
| **`0.10`** *(Hard Minimum)* | Lowest permitted opt-in budget; high risk of missed needles and single-head softmax collapse on needle-in-a-haystack or multi-hop reasoning tasks. |
| **`< 0.10`** | **Forbidden** (`TRIPI_KV_PAGE_BUDGET < 0.10` or `> 1.00` or non-finite is rejected fail-closed, disabling KV-page selection cleanly). |

### 4.2 Mode 1 (`PREFILL_SELECTIVE` + Backfill) vs. Mode 2 (`SPARSE_DECODE`) — Exact State Semantics

> [!CAUTION]
> **Critical Correction (Mode 1 Backfill Does NOT Restore Exact Dense State!):**
> Once selective prefill omits a relevant KV page, the attention output for the new prefill tokens diverges, altering the residual stream, later layers' Q/K/V vectors, early decode tokens, and any downstream recurrent state. Streaming the omitted historical KV pages back from NVMe during decode restores only the historical KV bytes—it **cannot** undo the altered new-token K/V or generated tokens! Furthermore, exposing asynchronously arriving pages as NVMe reads finish makes output depend on storage timing (nondeterministic across runs).

| State Property | Mode 1: `PREFILL_SELECTIVE` + Decode Backfill | Mode 2: `SPARSE_DECODE` (Fixed Subset) |
| :--- | :--- | :--- |
| **Exact dense equivalence after completion?** | **NO** (historical bytes restored, but new prefill/early decode K/V + downstream recurrent state already diverged) | **NO** (permanently decodes over selected subset) |
| **Allowed to publish into exact prefix/checkpoint caches?** | **NO** (`disable_checkpoint_save = true` mandatory unless affected suffix is replayed from an exact checkpoint!) | **NO** (`disable_checkpoint_save = true` mandatory! Enforced via `v2_moe_kv_page_is_approx()` in `csrc/tripi_moe_batch.inc`.) |
| **Determinism requirement** | Must define explicit step-boundary page publication, generation counters, cancellation, and fixed decode attention policy while backfill is in flight. | Deterministic for a fixed selection (`page_ids`) on `M=1` decode. |
| **RAM footprint** | Requires full KV RAM once backfill completes. | Reduces RAM **only** if paired with a true sparse paged KV allocator (not linear KV!). |

### 4.3 Retrieval Budgeter Edge Cases, `Q8_0` `O_DIRECT` Alignment & `W10` Contention (Wave 8 Requirements)

Before implementing any Wave 8 runtime retrieval budgeter or NVMe KV reader, five concrete engineering gaps must be closed:
1. **Scattered `Q8_0` Page `O_DIRECT` Misalignment:** On `Qwen3-30B-A3B`, one 16-token `Q8_0` page is `16 × 1,088 B = 17,408 B` (`17 KiB = 4.25 × 4 KiB`; K and V are `8.5 KiB` each). Successive pages start at `0, 1024, 2048, 3072 mod 4096`—so arbitrary sparse selections **cannot** be issued as directly 4 KiB-aligned `O_DIRECT` reads without either padding each page to `20 KiB` (`+17.65%` I/O amplification) or issuing aligned covering reads with bounce/scatter. Actual scattered `17 KiB` / `20 KiB` `io_uring + O_DIRECT` NVMe throughput on CIX P1 must be measured (never inferred from `1 MiB` `fio` benchmarks!).
2. **`W10` Contention Hard Rule:** `csrc/tripi_stream.c` prioritizes `demand_q` over its own `prefetch_q`, NOT over an external NVMe KV `io_uring` ring—submitted KV I/Os cannot be preempted by a later weight stall reading, and `tripi_stream_recent_io_stall_frac()` returns **`-1.0`** during warmup (`csrc/tripi_stream.c:2297-2307`), so checking `> 0.15` alone wrongly treats unknown load as idle! **Rule:** Hard-disable NVMe KV offload whenever `W10` weight streaming is active on the same **physical** NVMe device (a separate logical volume on the same SSD still shares the controller/flash!). Preserve `sizeof(TriPiStreamStats) == 312` unconditionally.
3. **Concurrent Admission & Re-Budgeting Edge Cases:** A Wave 8 budgeter must explicitly handle: (a) zero remote pages (empty plan, no division); (b) zero total demand / invalid or zero `t_slack` / NaN-Inf inputs (reject fail-closed); (c) zero available BW (pause/reject); (d) floor or `> 0.95` full-fetch bypass oversubscription (permitting overshoot conflicts with strict W10 isolation unless explicitly admitted); (e) unused bandwidth redistribution when per-request caps bind; (f) duplicate `request_id` rejection and exactly-once release on cancellation; (g) **mid-flight re-budgeting** (when Request B arrives after Request A received 100%, Request A's ongoing layer retrievals must dynamically contract to avoid 150% link oversubscription); and (h) separating **RAM capacity (bytes)** from **DRAM/NVMe bandwidth (bytes/sec)**.

---

## 5. Component C — 64-Byte Hybrid Radix-Tree + Hash-Table Index (Cut from Wave 7, Wave 8+ Spec)

### 5.1 Honest Codebase Audit of R7 (`tripi_prefix_index`) vs. `tripi_scheduler.c`

An essential finding from inspecting the live tree:
- `csrc/tripi_prefix_index.{h,c}` (R7: immutable `<prefix_key>.tpx2` files, `max_entries = 256`, `max_bytes = 2 GiB`, full v2 context keys, exact token check, payload SHA-256, cross-process `flock` reader leases) **exists, is linked in `Makefile`, and passes host sanitizer/TSan tests (`test-prefix-index-unit`)**.
- **HOWEVER, `tripi_prefix_index_*` currently has ZERO production callers in `csrc/tripi_scheduler.c` or `csrc/tripi_server.c`!** Instead, `tripi_scheduler.c` runs its own separate `TCKP0001` `.tckp` disk checkpoint store under `--checkpoint-dir` (`--prefix-cache-dir` does not exist).
- **Engineering consequence:** Building a **third** prefix/checkpoint storage system (Component C) before wiring R7 into `tripi_scheduler.c` and measuring actual checkpoint duplication, hit rates, and lookup latency on real workloads would be premature over-engineering. Component C is **cut from Wave 7**.

### 5.2 Reference Specification (If Wave 8+ Traces Prove a Segmented Index Is Needed)

If production traces after R7 integration demonstrate real multi-turn duplication (`8K+10K+12K` monolithic `.tpx2` bloat) or lookup bottlenecks, the Wave 8+ segmented index must satisfy **all five** hardened invariants below:

1. **Verified 64-Byte Cache-Line Node & 16-Byte Edge Layout (Alignment-Fixed & Compile-Tested):**
   Ordering all 64-bit fields first eliminates the 4-byte internal alignment hole that caused an earlier draft's struct to bloat to `128 B` and fail `_Static_assert`:

   ```c
   #include <stdalign.h>
   #include <stdint.h>

   /* Exact 64-byte single-cache-line hybrid radix node.
    * Verified on both x86_64 gcc -std=c11 -Wpedantic -Werror and AArch64 zig cc.
    * Must be allocated from a 64-byte-aligned arena; NEVER persist raw pointers/padding. */
   typedef struct TriPiKvPageIndexNode {
       _Alignas(64) uint64_t child_hash[2]; /*  0..15 (16 B): two inline child hashes */
       uint64_t child_node[2];              /* 16..31 (16 B): two inline child node IDs */
       uint64_t spill_ht;                   /* 32..39  (8 B): high-fanout hash-table handle */
       uint32_t edge_off;                   /* 40..43  (4 B): compressed edge start index */
       uint32_t edge_len;                   /* 44..47  (4 B): number of 512t segments on edge */
       uint32_t edge_cap;                   /* 48..51  (4 B): allocated edge pool capacity */
       uint32_t ref_count;                  /* 52..55  (4 B): active pin/lease count */
       uint32_t write_cursor;               /* 56..59  (4 B): leaf write progress */
       uint16_t child_count;                /* 60..61  (2 B): 0..2 inline or 0xFFFF spilled */
       uint16_t flags;                      /* 62..63  (2 B): node state flags */
   } TriPiKvPageIndexNode;
   _Static_assert(sizeof(TriPiKvPageIndexNode) == 64u, "TriPiKvPageIndexNode must be exactly 64 bytes");
   _Static_assert(_Alignof(TriPiKvPageIndexNode) == 64u, "TriPiKvPageIndexNode must be 64-byte aligned");

   /* Exact 16-byte compressed edge entry.
    * extent_info packing [chunk_off_1mb:36b | n_chunks_1mb:16b | flags:12b]
    * MUST use checked bounds validation (n_chunks > 0, <= 65535, chunk_off <= (1ULL<<36)-1,
    * no overflow against container limit). */
   typedef struct TriPiKvPageIndexEdge {
       uint64_t group_hash;                 /*  0..7   (8 B): low 64b of chained SHA-256 H_k */
       uint64_t extent_info;                /*  8..15  (8 B): packed 1 MiB extent descriptor */
   } TriPiKvPageIndexEdge;
   _Static_assert(sizeof(TriPiKvPageIndexEdge) == 16u, "TriPiKvPageIndexEdge must be exactly 16 bytes");
   ```

2. **Transactional Publication, Cross-Process Leases & Payload Authentication (Fixes P0.7):**
   - **Never** publish an extent before its payload is written and checksummed! Enforce a strict 6-state lifecycle: `reserve_extent -> write_payload_and_header + payload_SHA256 + fsync -> atomic_publish -> acquire_lease -> retire -> reclaim`.
   - Authenticate **both** exact token arrays AND KV payload bytes (SHA-256 / CRC32C), never relying on token digests alone for payload integrity.
   - Do **not** rely on per-bucket rwlocks alone to protect edge split, node merge, spill-table resize, or extent free-list mutation; use a clearly ordered tree/allocator lock hierarchy (or start with immutable segment files like R7 before adopting a mutable reusable-offset container where process-local refcounts cannot protect cross-process readers!).
3. **Complete Identity & Read/Publish Separation (Fixes P0.8):**
   - Root disjoint trees by authenticated full v2 `ctx_key_hex` (derived strictly from validated scheduler state, never trusting arbitrary unauthenticated empty tenant/conversation IDs) **plus** an extended `TriPiKvPageCompat` tuple (binding virtual-layer map, summary format/domain, page layout, and exact vs. approximate provenance).
   - **Never** overload `TRIPI_STATE_OPT_NO_PREFIX_REUSE` to block checkpoint publishing on sparse runs (it alters `ctx_key_hex` and suppresses context-key creation in `csrc/tripi_scheduler.c:5127-5143`); keep **read-lookup authorization** and **`disable_checkpoint_save`** strictly separate!
4. **Honest Verification Memory & I/O Cost (Fixes P1.12):**
   - At `40,000` segments (`~1 TB`), raw nodes (`2.44 MiB`) + edges (`0.61 MiB`) + 256-bit digests (`1.22 MiB`) are small (`~4.3 MiB`), **but** keeping exact 512-token arrays (`2 KiB`/seg) in RAM adds **`78.13 MiB`** (`156.25 MiB` for full 4 KiB headers), whereas keeping them on disk adds up to `256` header reads (`1 MiB`) per `128K` prefix lookup! A real Wave 8+ design must budget this explicitly (and use an augmented tree/interval index if `O(log E)` first-fit extent coalescing is needed, since a bare sorted free-list does not give `O(log E)` first-fit).
5. **Recurrent Models Excluded from Fixed-512t Segmented Storage (Fixes P1.11):**
   - Turn boundaries rarely fall on 512-token multiples (e.g., token `1,137` cannot be represented by `n_matched_segments * 512`), and a checkpointed leaf becomes an internal node when extended by a later turn (and could be merged away on delete unless pinned). Hybrid recurrent models (`GDN`, `ShortConv`, `Mamba-2`) remain on exact whole-position checkpoints (R7 `.tpx2`) rather than fixed-512t segmented trees.

---

## 6. Explicit "Don't Jump the Gun" Risk & Non-Goal Analysis

### 6.1 Where Paged KV Skipping Does NOT Fit TriPi Today

1. **Gemma-4 Zhouyi V3 NPU Static Graphs (`csrc/tripi_gemma4.c`, `csrc/tripi_g4_kernels.c`, `csrc/tripi_npu.c`, commit `91b7923`):**
   - `gattn_part_f16` (`csrc/tripi_g4_kernels.c:1259–1471`) drives DMA fills using runtime block lengths and addresses over **contiguous** logical token ranges (`[min_pos .. sink_eff)` and `[lo .. pos + r0 + mr)`), indexed via per-owner scalar lower bounds `kv_min_pos[32]` (`posb[16..47]`, added in `91b7923`), tree-specific RoPE position offsets (`csrc/tripi_g4_kernels.c:1162`), and metadata-driven KV owner mappings (`csrc/tripi_gemma4.c:1720–1759`) inside a tight `32 KiB` per-TEC LSRAM budget (`32,704 B` ceiling on `HD=512, M=8` `ALT_KV`).
   - Current `.tnpu` graphs expose **no indirect page table** and no separation between logical RoPE position `pos` and physical KV slot count (`T = pos + r0 + mr - lo`). Packing sparse pages into `[0..K*16)` without redesigning the kernel would attend over zeroed slots (re-introducing the `q·0 = 0` softmax dilution fixed in `91b7923`).
   - Moreover, KV-shared consumer layers (`L15..34` on E2B, `L24..41` on E4B) attend over owner KV caches (`L0..14` / `L0..23`) using *different* query vectors than the owner layer.
   - Finally, **Gemma-4 E2B + Cortex-A520 MongrelDB `v0.70.4` already achieves `100%` (10/10) live RULER 128K** (with `19.12 MiB` bounded KV RAM alongside `~4.49 GiB` total process HWM and the compact A520 recall index, `docs/LONG_CONTEXT_AND_RECALL.md`). Sparse NPU attention is an **explicit non-goal**.
2. **Recurrent State Layers (`GDN`, `ShortConv`, `Mamba-2`, `CCA`):** Must never be page-scored, selectively skipped, or heuristically reset. Note that `CCA` (`is_conv == 3`, `csrc/tripi_v2.c`) maintains **both** recurrent conv state and KV cache.
3. **Qwen4 Native QSA (`csrc/tripi_qwen4.inc`):** Already executes trained 4-token pooled sparse selection when `(pos0 + n) > (idx_top_k + kpool - 1)` (`>= 2,052` visible tokens, retaining the trailing incomplete pool). Never downgrade QSA to uncalibrated `kmin`/`kmax`.
4. **Mali-G720 GPU Attention (`csrc/tripi_gpu_v4.inc:384–406`):** `tripi_gpu_attn_run()` derives tile count directly from `pos0 + M` with contiguous `HOST_COHERENT` KV buffers and no page-table push constants. Excluded from Wave 7.
5. **Single-SSD Contention with `W10` Weight Streaming (`csrc/tripi_stream.c`):** Hard-disable NVMe KV storage whenever `W10` is active on the same physical SSD.
6. **Speculative Verification, Continuous Batching & Bounded/Rebased KV:** Excluded from Wave 7 until explicit commit/rollback and page-generation contracts exist.
7. **Default-On Activation:** Incompatible with heuristic quality risks on sensitive long-context tasks. `12K–16K` CIX P1 evaluation is closed: `budget=0.20` lost byte-exact parity, and `12K` `budget=0.50` still dropped a head. Strictly opt-in (`default OFF`). Do not re-run the closed probes. Do not pursue this road further.

---

## 7. Lean Wave 7 Scope, Minimal C11 API & Evidence-Gated Wave 8 Plan

### 7.1 Wave 7A — Standalone Stateless Scoring & Selection Library (`csrc/tripi_kv_page.{h,c}`)

Wave 7A builds **only Component A** as a small, stateless, zero-dependency internal C11 library (no `tripi_prefix_index.h`, no `tripi_req_opts.h`, no CLI/server flags, no `libtripi_engine.map` exports, no changes to `VERSION` or `TriPiStreamStats`, zero `abort()`/`exit()`):

| Capability | Wave 7A Scope |
| :--- | :---: |
| Portable scalar page extrema (`F16` and `Q8_0` native v2 rows → **FP32** reference summaries, `1..16` tokens) | **Build** |
| Per-query single-head box scoring + GQA mean-pooled heuristic scoring (scalar reference + ARM64 NEON fast path) | **Build** |
| Deterministic top-K page selection with deduplicated sink/recent/trailing-partial pinning + effective fraction reporting | **Build** |
| Shadow-mode per-head retained softmax mass & cross-layer overlap diagnostics | **Build (Wave 7B)** |
| Opt-in `M=1` paged CPU decode hook (`TRIPI_KV_PAGE_MODE=off\|shadow\|sparse`, default `off`) | **Build (Wave 7B)** |
| Generic multi-architecture layer scheduler | **Cut** |
| Runtime NVMe retrieval budgeter | **Closed with this road** |
| 64B radix tree, extent allocator, persistent NVMe store & backfill | **Cut from Wave 7** |

**Wave 7A/7B C11 API (`csrc/tripi_kv_page.h`):**

```c
#ifndef TRIPI_KV_PAGE_H
#define TRIPI_KV_PAGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define TRIPI_KV_PAGE_TOKENS         16u
#define TRIPI_KV_PAGE_OK              0
#define TRIPI_KV_PAGE_ERR_INVALID   (-1)
#define TRIPI_KV_PAGE_ERR_OOM       (-2)
#define TRIPI_KV_PAGE_ERR_NONFINITE (-3)
#define TRIPI_KV_PAGE_ERR_CORRUPT   (-4) /* inverted kmin > kmax or FP32 overflow */

/* Caller-owned FP32 summary metadata for one committed KV page (1..16 tokens):
 * summary layout is [kmin[NKV * HD] | kmax[NKV * HD]] (stride = 2 * NKV * HD floats). */
typedef struct {
    uint32_t valid_tokens; /* 1..TRIPI_KV_PAGE_TOKENS (0 = invalid/empty) */
    uint32_t page_gen;     /* monotonic generation tag bound to committed KV page */
} TriPiKvPageMeta;

typedef struct {
    uint32_t n_full_pages;
    uint32_t n_pinned_unique;
    uint32_t n_selected;
    float    requested_budget;
    float    effective_selected_frac; /* n_selected / n_full_pages */
} TriPiKvPageSelectStats;

typedef struct {
    uint32_t n_heads;
    uint32_t seq_len;
    uint32_t n_selected_full_pages;
    uint32_t n_tail_tokens;
    float    min_mass;
    float    p5_mass;
    float    median_mass;
    float    mean_mass;
    uint32_t worst_head;
} TriPiKvPageRetainedMass;

typedef struct {
    uint32_t n_a;
    uint32_t n_b;
    uint32_t n_intersection;
    uint32_t n_union;
    float    jaccard;
    float    recall_a_in_b;
} TriPiKvPageOverlapStats;

int tripi_kv_page_summarize_f16(
    const uint16_t *k_rows_f16, uint32_t n_toks, uint32_t nkv, uint32_t hd,
    float *out_kmin_f32, float *out_kmax_f32);

int tripi_kv_page_summarize_q8_0(
    const uint8_t *k_rows_q8, uint32_t n_toks, uint32_t nkv, uint32_t hd,
    float *out_kmin_f32, float *out_kmax_f32);

int tripi_kv_page_pool_query_gqa_m1(
    const float *q_m1, uint32_t nh, uint32_t nkv, uint32_t hd, float *out_q_pool);

int tripi_kv_page_score_f32_scalar(
    const float *q_vec, const float *page_summaries_f32,
    uint32_t n_pages, uint32_t nkv, uint32_t hd, float *out_scores);

int tripi_kv_page_score_f32(
    const float *q_vec, const float *page_summaries_f32,
    uint32_t n_pages, uint32_t nkv, uint32_t hd, float *out_scores);

int tripi_kv_page_select_full(
    const float *scores, uint32_t n_full_pages, float budget,
    uint32_t pin_sink_pages, uint32_t pin_recent_pages,
    uint32_t *out_page_ids, uint32_t out_cap,
    TriPiKvPageSelectStats *out_stats);

int tripi_kv_page_measure_retained_mass_logits(
    const float *dense_logits, uint32_t nh, uint32_t seq_len,
    const uint32_t *selected_full_pages, uint32_t n_selected_full,
    float *out_per_head_mass_opt, TriPiKvPageRetainedMass *out_summary);

int tripi_kv_page_measure_retained_mass(
    const float *q_m1, const void *k_cache, int kv_type,
    uint32_t seq_len, uint32_t nh, uint32_t nkv, uint32_t hd, float scale,
    const uint32_t *selected_full_pages, uint32_t n_selected_full,
    float *out_per_head_mass_opt, TriPiKvPageRetainedMass *out_summary);

int tripi_kv_page_overlap(
    const uint32_t *pages_a, uint32_t n_a,
    const uint32_t *pages_b, uint32_t n_b,
    TriPiKvPageOverlapStats *out_stats);

#endif /* TRIPI_KV_PAGE_H */
```

**Mandatory Wave 7A/7B Host Tests (`tests/host/test_kv_page_unit.c`, registered in `Makefile` + `scripts/ci_host_suites.sh` under ASan + UBSan + LSan + TSan, plus `make ci-crosscheck` ARM64 compile):**
- Page lengths `1..16`, empty inputs, invalid dimensions, checked size arithmetic.
- Exact extrema on representable `F16` and `Q8_0` inputs; exact box bound for the supplied vector `q_vec` (within documented FP32 ULP tolerance for `Q8_0`).
- Signed zero, NaN, `±Inf`, inverted `kmin > kmax`, and pooling/accumulation overflow fail-closed checks.
- Opposing GQA query heads (`q0 = +100, q1 = -100`) explicitly testing heuristic cancellation behavior and shadow-mode retained-mass detection.
- Negative scores, deterministic tied rankings, overlapping sink/recent pins, budgets below mandatory pin count, and selection parity against an independent full-sort reference.
- Scalar vs. ARM64 NEON numerical comparison and direct `v2_run_attn_m1_paged` vs. dense `v2_run_attn` parity (`-DTRIPI_KV_PAGE_TEST_V2_ATTN`) on AArch64.

### 7.2 Wave 7B — One Model, One Backend, One Operation (Shadow Mode First!)

Target strictly **one clean control**: **`Qwen3-30B-A3B` · CPU (`csrc/tripi_v2_attn.c`) · native `Q8_0` KV · single-token decode (`M == 1`, `attn_mode == 0`) · linear full KV**.

**Environment controls (strictly opt-in, default `off`):**
- `TRIPI_KV_PAGE_MODE=off|shadow|sparse` (default `off`)
- `TRIPI_KV_PAGE_BUDGET` (`[0.10, 1.00]`, default `0.20`)
- `TRIPI_KV_PAGE_STRIDE` (`[1, 128]`, default `6`)
- `TRIPI_KV_PAGE_PIN_SINK` (`[0, 1024]`, default `4`)
- `TRIPI_KV_PAGE_PIN_RECENT` (`[0, 1024]`, default `8`)
- `TRIPI_KV_PAGE_LOG_EVERY` (`[1, 1000000]`, default `64` decode steps for `[kv-page-shadow:...]` telemetry)

**Hard Wave 7B restrictions:** Single request; no speculative decoding; no continuous batching; no SWA or bounded KV; no ring rebasing; no exact checkpoint publication (`v2_moe_kv_page_is_approx()` fail-closed gate); no NVMe reads; no NPU/GPU changes; full linear KV allocation retained; dense fallback on any unsupported condition.

1. **Step 1 — Shadow Mode (Before Enabling Sparse Attention):**
   Compute page rankings alongside unchanged dense `v2_run_attn()` (`csrc/tripi_v2_attn.c:511-555`, the real optimized grouped `G=2/4/8` + split-K M=1 baseline!) and measure:
   - **Actual retained softmax probability mass per query head** (min, p5, median across heads — directly catching catastrophic single-head omissions caused by GQA pooling!).
   - **Cross-layer selection overlap** across `l, l+1 .. l+5` (empirically validating or rejecting every-6th-layer reuse on Qwen3-30B!).
   - **Scoring + selection latency** on CIX P1 across target context lengths.
2. **Step 2 — Opt-In Paged CPU Decode Attention (`v2_run_attn_m1_paged`):**
   The `5.6K` and `12K–16K` board measurements in §9 completed this step and closed it. Do not extend the matrix to `64K` or `128K`. Historical plan:
   - Full-budget (`b = 1.0`) output agreement against dense `v2_run_attn()`.
   - Isolated attention duration **and** end-to-end decode tokens/s (respecting Amdahl's law: e.g., a `5×` speedup on a `20%` attention share is only `1.19×` E2E before scoring overhead!).
   - Continuation KL, perplexity, and statistically powered long-context retrieval/reasoning evaluation (not a 10-task pass/fail demo).

### 7.3 Wave 8 — Three Independent, Evidence-Gated Expansions

Each Wave 8 expansion requires its own independent empirical justification (a faster in-RAM CPU decode kernel does **not** automatically justify building a multi-process NVMe storage engine!):

| Wave 8 Expansion | Independent Evidence Gate Required Before Implementation |
| :--- | :--- |
| **8A. Additional CPU models** (`Muse Glimmer 1.5` NoPE, `SmolSwarm-9B` / `Qwen3.8-27B` full-attn layers, `Nemotron-Cascade-3` 6 GQA layers) | **Closed / do not pursue.** Wave 7B `Qwen3-30B-A3B` gained decode speed at `12K–16K`, and `budget=0.20` lost byte-exact parity. |
| **8B. NVMe selective restore & compute-slack budgeter** | **Closed with this road.** Wave 7B did not prove quality-adjusted value. Do not start NVMe KV restore from these results. |
| **8C. Segmented persistent prefix index (Component C)** | Wire existing R7 (`csrc/tripi_prefix_index.{h,c}`) into `tripi_scheduler.c` first; require real production checkpoint traces demonstrating material multi-turn duplication or lookup latency bottlenecks, plus full transactional publication/reclamation protocol (§5.2). |

---

## 8. Independent Adversarial Design Audit Findings & Resolution

An independent read-only adversarial review was executed against this design specification and 13 core TriPi source files (`tripi_gemma4.c`, `tripi_g4_kernels.c`, `tripi_v2_attn.c`, `tripi_v2.c`, `tripi_stream.c`, `tripi_stream_policy.c`, `tripi_prefix_index.c`, `tripi_mkkv_route.c`, `tripi_mkkv.c`, `tripi_kv_hadamard.h`, `tripi_qwen4.inc`, `tripi_scheduler.c`, and `AGENTS.md`). Every valid P0, P1, and P2 finding was incorporated into the design and implementation:

| ID | Severity | Audit Finding | Resolution in This Design |
| :---: | :---: | :--- | :--- |
| **P0.1** | **P0** | Proposed `TriPiKvPageIndexNode` had 4 B internal padding + `aligned(64)` → `sizeof == 128`, failing `_Static_assert(sizeof == 64)` under GCC. | Reordered fields (64-bit fields first, `_Alignas(64)` on first member) and compile-verified `sizeof == 64 && _Alignof == 64` on both x86_64 `gcc -std=c11 -Wpedantic -Werror` and AArch64 `zig cc`; **cut Component C from Wave 7** (§5.2). |
| **P0.2** | **P0** | Claimed upper bound is mathematically false after GQA/token mean pooling (`q0=+100, q1=-100 -> q_pool=0`) and cross-head summation. | Explicitly reframed Component A as a **heuristic page-ranking function** (box bound holds only for the exact supplied single-head vector); added Wave 7B **shadow-mode per-head retained softmax mass** measurement (§3.1, §7.2). |
| **P0.3** | **P0** | `nextafterf` FP32 widening does not preserve FP16 outward bounds; `Q8_0` block-scaled dot vs. dequantized rounding differs. | Switched Wave 7A/7B reference summaries to **FP32** (eliminating FP16 rounding bugs); documented true FP16-bit outward stepping for Wave 8+ and FP32 ULP tolerances + overflow validation (§3.2, §7.1). |
| **P0.4** | **P0** | Partial pages (`1..15t`), causal visibility, and future-query leakage from chunk pooling were underspecified. | Restricted Wave 7B strictly to **`M == 1`, `attn_mode == 0` single-token decode** with trailing partial page kept unconditionally dense; banned multi-token query pooling across causal boundaries (§3.4, §7.2). |
| **P0.5** | **P0** | Mode 1 decode backfill cannot restore exact dense state (new prefill/early decode K/V + recurrent state already diverged) and introduces storage-timing nondeterminism. | Marked **both** Mode 1 and Mode 2 approximate from the first selective step, banned publishing their state into exact checkpoints (`v2_moe_kv_page_is_approx()`), and deferred Mode 1 backfill to Wave 8+ with explicit publication/determinism contracts (§4.2). |
| **P0.6** | **P0** | Pure-GQA speculative rollback assumes zero mutable page-summary state; rejected tokens cannot undo `kmin`/`kmax` extrema updates. | Banned summarizing uncommitted/speculative tokens (page summaries built on committed full pages only) and disabled paged KV selection during speculative verification, tree decoding, and continuous batching in Wave 7 (§3.4, §6.1). |
| **P0.7** | **P0** | Component C lacked transactional `reserve -> write+checksum -> publish -> lease -> retire -> reclaim`, cross-process container reclamation, and KV payload authentication. | **Cut Component C from Wave 7**; specified full 6-stage transactional lifecycle, payload integrity checks, and lock hierarchy as Wave 8+ preconditions (§5.2). |
| **P0.8** | **P0** | Context isolation depends on authenticated non-empty identities; `TriPiPrefixCompat` misses KV-page layout fields; `TRIPI_STATE_OPT_NO_PREFIX_REUSE` suppresses lookup keys in `tripi_scheduler.c:5127-5143`. | Separated read-lookup authorization from `disable_checkpoint_save`, required scheduler-derived authenticated identity + extended `TriPiKvPageCompat` for Wave 8+ (§5.2). |
| **P1.1** | **P1** | R7 `tripi_prefix_index.{h,c}` is linked/tested but **not** wired into `tripi_scheduler.c` (which uses `.tckp` under `--checkpoint-dir`; `--prefix-cache-dir` does not exist). | Corrected R7 status honestly; required wiring/profiling R7 before justifying any third prefix index (§5.1, §7.3). |
| **P1.2–P1.3** | **P1** | Arithmetic errors in crossover table (`SmolSwarm-9B` `4×` interval error, GiB/MiB rounding, `bench/scoreboard.json` provenance) + mean layer time != true selection-to-attention slack. | Recomputed all binary KV sizes and `bench/scoreboard.json` rates accurately (`Qwen3` `3.1875/6.375 GiB` @ `71.78 tok/s`; `SmolSwarm` `173.9 ms` / `0.82–1.64 GB/s` → no single-request NVMe stall) and added explicit dependency-chain `t_slack` warning (§2.3). |
| **P1.4** | **P1** | `Q8_0` 16-token page (`17,408 B = 17 KiB`) is not 4 KiB aligned (`+17.65%` if padded to 20 KiB); `6.16 GB/s` was measured at `1 MiB`, not `17 KiB`. | Documented exact `17 KiB` misalignment and required direct `17/20 KiB` scattered `O_DIRECT` measurements as a Wave 8B gate (§4.3, §7.3). |
| **P1.5–P1.6** | **P1** | Conflated `Q8_0`/`INT4_G32`/`Hadamard` KV layouts and conflated sparse attention visibility with 5× physical RAM reduction. | Restricted Wave 7 to native v2 `F16`/`Q8_0` only (§3.2); explicitly separated **attention visibility**, **physical RAM residency**, and **NVMe retrieval** (§2.2). |
| **P1.7–P1.8** | **P1** | Retrieval budgeter left concurrency/re-budgeting edge cases undefined; `tripi_stream_recent_io_stall_frac()` returns `-1.0` during warmup so `> 0.15` alone cannot guard `W10`. | Deferred retrieval budgeter to Wave 8B with all edge cases enumerated; mandated hard-disabling NVMe KV whenever `W10` uses the same physical SSD (§4.3). |
| **P1.9–P1.12** | **P1** | Generic layer scheduler missed LoopRes/CCA/Gemma-4 metadata; `rebase_epoch` insufficient & multi-token query windows not RoPE-safe; recurrent turns aren't 512t multiples; Component C omitted `78.13 MiB` exact-token verification cost. | Dropped generic layer scheduler from Wave 7A (§3.4, §7.1); bound summaries to `(page_gen, valid_tokens)` and rejected ring/rebased KV; excluded recurrent models from fixed-512t indexing (§5.2); documented exact `78.13 MiB` / `1 MiB`-per-128K verification cost (§5.2). |
| **P1.13** | **P1** | Single Wave 7B→8 gate bundled 3 independent hypotheses, ignored Amdahl's law, and lacked statistical power. | Split Wave 8 into 3 independent evidence-gated expansions (8A/8B/8C), mandated E2E decode + Amdahl accounting and statistically powered eval (§7.2, §7.3). |
| **P2.1–P2.8** | **P2** | Tightened Gemma-4 DMA/tree-RoPE wording, Qwen4 QSA `>= 2052` threshold, premature NEON latency/determinism claims, pin/budget union math, checked 36/16/12 extent bounds, conservative opt-in budget floors, and minimal API surface. | Corrected every technical detail, trimmed Wave 7A/7B API to minimal stateless `tripi_kv_page.h`, and clearly separated TriPi measurements from Wave 8 hypotheses throughout (§3–§7). |

---

## 9. Wave 7B Live CIX P1 Silicon Results (`bf3d553`, `MEASURED`)

Executed on a 32 GB CIX P1 (Sky1 / CD8180) system under `./scripts/perf_mode.sh on` (with `EXIT`/`INT`/`TERM` trap restoring `perf_mode.sh off`, verified `schedutil` / `72 MHz` idle GPU, zero AIPU devfreq writes, zero `SIGKILL`):

- **Native ARM64 Cortex-A720 Verification (`bf3d553`, GCC 16.2.0 `-mcpu=cortex-a720+fp16+bf16+i8mm+dotprod -Werror`):**
  - `make test-kv-page-unit`: **`951` passed, `0` failed** under both ASan+UBSan+LSan and TSan.
  - Native NEON `tests/host/test_kv_page_unit.c -DTRIPI_KV_PAGE_TEST_V2_ATTN` (ASan+UBSan+LSan): **`1,142` passed, `0` failed** verifying the real Cortex-A720 NEON box scorer and `v2_run_attn_m1_paged` vs. dense `v2_run_attn`.
- **Live `Qwen3-30B-A3B-Q4_K_M` CPU `M=1` Linear Full `Q8_0` KV Trial (`--cpu-only --kv-type q8_0 --kv-window 0 --no-spec --threads 8 --tmax 6144 --temp 0.0`, `n_prompt=5,600`, `n_gen=58`, `kv=306.0 MiB`, 2 planted needles at positions ~30 & ~2,800):**

| Mode (`TRIPI_KV_PAGE_*`) | Prefill (`tok/s`) | Decode (`tok/s`) | Speedup vs. Dense | Output Parity (`58/58` tokens) |
| :--- | ---: | ---: | ---: | :--- |
| `MODE=off` (dense baseline) | `24.65` | `9.76` | `1.000×` | Reference (both start & mid needles exact) |
| `MODE=shadow BUDGET=0.20 STRIDE=6` | `25.35` | `0.34` *(diagnostic scan)* | N/A | **Byte-exact match** |
| `MODE=sparse BUDGET=1.00 STRIDE=6` | `25.35` | `9.90` | `1.014×` | **Byte-exact match** (zero overhead) |
| `MODE=sparse BUDGET=0.20 STRIDE=6` | `25.35` | **`15.38`** | **`+57.6%` (`1.576×`)** | **Byte-exact match** (both needles exact) |

- **Shadow-Mode Diagnostics (`evals=2,736`, `steps=57`, `pins=4/8`, `stride=6`):**
  - Retained softmax probability mass across heads: `avg_med=0.9606`, `avg_p5=0.8034`, `avg_min=0.6962`, `worst_min=0.0006`.
  - Cross-layer selection overlap (`n=2,280`): `jac_avg=0.4850`, `jac_min=0.1667`, `rec_avg=0.6445`.
  - Cortex-A720 NEON page-scoring latency (`n=456`): **`avg=127.6 µs`**, **`max=183.0 µs`** (`~1.02 ms/token` across `8` anchor layers).
- **Status & Policy:** `TRIPI_KV_PAGE_MODE` remains strictly opt-in (`default off`). Do not promote `budget=0.20`.

### 9.1 `12K–16K` scaling (`239a100`, `MEASURED`, closed)

Same CIX P1 board, `./scripts/perf_mode.sh on` then `off`, `Qwen3-30B-A3B-Q4_K_M`, `--cpu-only --kv-type q8_0 --kv-window 0 --no-spec --threads 8 --temp 0.0`, `n_gen=58`. CPU prefill dominated wall time: `12K` ~`15 min` per pass (`~13.5 tok/s`), `16K` ~`26 min` per pass (`~10.6 tok/s`).

| Length | Mode | Prefill (`tok/s`) | Decode (`tok/s`) | Speedup vs. Dense | Byte-exact vs. dense |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `12,308` | `MODE=off` | `13.49` | `6.10` | `1.000×` | Reference |
| `12,308` | `MODE=shadow BUDGET=0.20` | `13.62` | `0.16` *(diagnostic)* | N/A | **Yes** |
| `12,308` | `MODE=sparse BUDGET=1.00` | `13.62` | `6.30` | `1.033×` | **Yes** |
| `12,308` | `MODE=sparse BUDGET=0.20` | `13.64` | **`12.39`** | **`2.03×`** | **No** |
| `16,403` | `MODE=off` | `10.64` | `5.39` | `1.000×` | Reference |
| `16,403` | `MODE=shadow BUDGET=0.20` | `10.64` | `0.12` *(diagnostic)* | N/A | **Yes** |
| `16,403` | `MODE=sparse BUDGET=1.00` | `10.62` | `5.13` | `0.952×` | **Yes** |
| `16,403` | `MODE=sparse BUDGET=0.20` | `10.64` | **`11.16`** | **`2.07×`** | **No** |

- Full-budget sparse stayed byte-exact, so `v2_run_attn_m1_paged` is not the quality break. Page selection is.
- `12K` shadow `budget=0.20`: `avg_med=0.9580`, `avg_p5=0.8082`, `avg_min=0.7128`, `worst_min=0.0037`, score `avg=254.2 µs`.
- `16K` shadow `budget=0.20`: `avg_med=0.9612`, `avg_p5=0.8190`, `avg_min=0.7269`, `worst_min=0.0022`, score `avg=333.3 µs`.
- The `58`-token needle check was too short for a retrieval verdict: dense `12K` emitted only the start code, and dense `16K` emitted neither.

### 9.2 `12K` `budget=0.50` retrieval follow-up (`239a100`, `MEASURED`, closed)

Same model and CPU flags, plus `--chat`, `n_gen<=192`. Dense `2K` calibration emitted both needles in `29` tokens (`START=ALPHA-NEEDLE-7F3A`, `MID=BRAVO-NEEDLE-91C2`).

| Mode (`12,303` prompt tokens) | Prefill (`tok/s`) | Decode (`tok/s`) | Needles | Byte-exact vs. dense |
| :--- | ---: | ---: | :--- | :--- |
| `MODE=off` | `13.64` | `6.57` | both | Reference |
| `MODE=shadow BUDGET=0.50` | `13.63` | `0.15` | both | **Yes** |
| `MODE=sparse BUDGET=0.50` | `13.61` | `8.61` (`1.31×`) | both | **Yes** |

- Shadow `budget=0.50`: `avg_med=0.9789`, `avg_p5=0.8686`, `avg_min=0.7878`, **`worst_min=0.0014`**, score `avg=267.8 µs`.
- `budget=0.50` recovered this one `12K` retrieval prompt and still dropped a head. That meets the stop-widening rule.
- `16K` `budget=0.50` was started and then cancelled during dense prefill. No `16K` `budget=0.50` numbers exist. Do not restart that pass: `12K` already failed the head-mass gate. At `budget=0.20`, both `12K` and `16K` lost byte-exact parity, and `16K` worst-head mass was lower (`0.0022` vs `0.0037`).

**Closed policy:** leave the feature in tree, default `off`. Do not promote `0.20` or `0.50`. Do not pursue this road further: no re-runs, no budget sweeps, no `64K` extension, no scorer follow-on, no Wave 8A/8B. Long context stays on bounded KV + MongrelDB recall (`docs/LONG_CONTEXT_AND_RECALL.md`).
