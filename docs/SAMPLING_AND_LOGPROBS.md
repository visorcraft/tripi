# Sampling Controls & Exact Log-Probability Reporting (`docs/SAMPLING_AND_LOGPROBS.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md) · [C ABI](C_ABI.md)

This document specifies TriPi's canonical sampling transform order, stochastic truncation policy (`top_k`, `min_p`, `typical_p`, `top_p`), legacy Case B fallback preservation, exact unit-temperature log-probability scoring policy, CLI / C ABI v1.3 interfaces, and model-family capability matrix on CIX P1 (Sky1 / CD8180) systems and portable host targets.

---

## 1. Legacy Default Path Preservation (A4 Compatibility)

When a request uses only legacy `TriPiGenParams` (with `opts == NULL` or empty default `TriPiReqOptions`), TriPi routes generation through the frozen legacy sampler entry points (`tripi_engine_sample`, `tripi_engine_sample_topk`, `tripi_canonicalize_sampler`) in [`csrc/tripi_sampler.c`](../csrc/tripi_sampler.c):

- **Byte- and RNG-draw-compatible:** All 137 frozen A4 golden vectors in `tests/host/fixtures/sampler_goldens_v1.dat` (verified by `make test-sampler-golden`) reproduce bit-for-bit across token selection and final SplitMix64 `rng_state`.
- **Preserved Case B fallback at defaults:** On the legacy `tripi_engine_sample()` full-vocabulary path (`top_k == 0`, `0 < top_p < 1`), a fast 256-candidate probe checks whether the cumulative nucleus probability reaches `top_p`. If the nucleus requires more than 256 candidates (e.g., high-entropy nearly uniform vocabularies), the legacy path preserves its original **Case B fallback** (drawing from the full temperature-scaled distribution in ascending ID order).
- **Exact extended path (`tripi_engine_sample_ex` / `tripi_engine_sample_topk_ex`):** Activated whenever any E4/E5 extension is configured (`min_p > 0`, `0 < typical_p < 1`, `presence_penalty != 0`, `frequency_penalty != 0`, `penalty_window > 0`, `n_logit_biases > 0`, `logprobs == true`, or an allowed-token mask). The extended path **never** takes the lossy Case B fallback: it handles arbitrary explicit `top_k > 256` and exact nuclei exceeding 256 candidates by collecting and sorting the surviving candidates in float64.

---

## 2. Canonical Pre-Ranking Transform Order

In `tripi_engine_sample_ex()`, pre-ranking transforms are applied **once per token** in a fixed, strictly documented order **before** any candidate ranking, log-probability scoring, or stochastic truncation:

| Stage | Control | Range / Bounds | Exact Transform Rule |
| :---: | :--- | :--- | :--- |
| **1** | **Allowed-token mask** (`allow_fn`) | Optional callback (E5 hook / PixelLM RFC-3629 UTF-8 FSM) | Invoked once per vocabulary ID `i`. Disallowed tokens are forced to `-Inf` and excluded from ranking, log-softmax, and sampling. If all tokens are disallowed, sampling fails (`-1`) without mutating `rng_state`. |
| **2** | **Repeat penalty** (`repeat_penalty`, `penalty_window`) | `repeat_penalty > 1.0001` active; `penalty_window` in `[0, 131072]` (`0` = default **64** most recent generated tokens) | For each token ID appearing at least once in the active window (ignoring `NaN`): `z = (z > 0) ? (z / rp) : (z * rp)`. |
| **3** | **Logit bias** (`logit_biases`) | Up to **300** unique in-vocabulary token IDs (`0 <= id < vocab`), finite values in `[-100.0, 100.0]` | Canonicalized into strictly ascending `token_id` order once; duplicate IDs, out-of-range IDs, non-finite values, and mismatched pointer/count pairs are rejected before any lookup or RNG draw. For each matching finite/infinite non-`NaN` logit: `z = z + bias`. |
| **4** | **Presence & frequency penalties** (`presence_penalty`, `frequency_penalty`, `penalty_window`) | Finite values in `[-2.0, 2.0]`; window `0` = default **64** | For each token ID with occurrence count `c > 0` in the active window (ignoring `NaN`): `z = z - (presence_penalty + frequency_penalty * c)`. |

> **Why pre-ranking order matters:** Applying `repeat_penalty` before `logit_bias` and additive penalties (`presence_penalty`, `frequency_penalty`) ensures user logit biases are never silently rescaled by multiplicative repetition penalties, and masked tokens can never be resurrected by biases or penalties.

### Validation & Fail-Closed Rules

All parameter validation occurs before candidate ranking and before consuming any RNG draw (`*rng_state` is untouched on failure):

- Non-finite (`NaN` / `±Inf`) values in `temperature`, `top_p`, `repeat_penalty`, `min_p`, `typical_p`, `presence_penalty`, `frequency_penalty`, or any `logit_bias` entry are rejected.
- `min_p` must lie in `[0.0, 1.0]` (`0.0` = disabled).
- `typical_p` must lie in `[0.0, 1.0]` in struct storage (`0.0` or `1.0` = disabled; CLI `--typical-p` accepts `(0.0, 1.0]`).
- `presence_penalty` and `frequency_penalty` must lie in `[-2.0, 2.0]` (`0.0` = disabled).
- `penalty_window` must lie in `[0, 131072]` (`0` = default 64).
- `top_logprobs` must lie in `[0, 20]` and requires `logprobs == true`.
- `logprob_sink` (or ABI `logprob_cb`) requires `logprobs == true`.
- `tripi_engine_sample_topk_ex()` rejects full-vocabulary pre-ranking controls (`logit_biases`, `presence_penalty`, `frequency_penalty`, `penalty_window > 0`) whenever `n_top < vocab`, because an outsider token outside the truncated top-k slice could win after transforms (enforced at routing time by E3 head selection).

---

## 3. Deterministic Total Order (`NaN`, `±Inf`, Ties)

Both `csrc/tripi_sampler.c` and `eng_extract_topk_from_logits()` in `csrc/tripi_engine_c.c` share one inline comparator `tripi_sampler_cand_worse(va, ia, vb, ib)` (in `csrc/tripi_req_opts.h`), guaranteeing identical candidate ordering across CPU full-row sampling, top-k extraction, and greedy selection:

$$\text{+Inf (asc ID)} \succ \text{finite descending (asc ID on ties, } +0.0 == -0.0\text{)} \succ \text{-Inf (asc ID)} \succ \text{NaN (asc ID)}$$

- Exact value ties (including `+0.0f` vs `-0.0f`) always break deterministically by **ascending `token_id`**.
- **Zero-mass rows** (all allowed logits `-Inf` or `NaN`): deterministically select the highest-ranked token under `tripi_sampler_cand_worse` (lowest `-Inf` ID if any `-Inf` exists, else lowest `NaN` ID), consume 1 SplitMix64 draw when `temperature > 1e-6f` (0 draws when greedy), report `draw_prob = 1.0f`, and report `logprob = -INFINITY`.

---

## 4. Stochastic Truncation Pipeline & Interaction Policy

When `temperature <= 1e-6f` (**greedy**), TriPi performs exact argmax over the transformed allowed row with **zero RNG draws** and `draw_prob = 1.0f`.

When `temperature > 1e-6f` (**sampled**), TriPi runs the following deterministic float64 pipeline with exact renormalization between active truncation stages:

```text
transformed allowed logits z[i]
  │
  ├─► 1. top_k      (exact top-k by cand_worse; supports arbitrary k > 256; k == 0 or k >= n_allowed keeps all)
  ├─► 2. softmax    p_i = exp((z_i - z_max) / T) / sum_j exp((z_j - z_max) / T)  [float64]
  ├─► 3. min_p      keep rank 0 and all i with p_i >= min_p * p_max; renormalize surviving probs
  ├─► 4. typical_p  compute entropy H = -sum(p_i * ln(p_i)), rank by | -ln(p_i) - H | asc
  │                 (tie-break: higher logit z_i, then lower token_id), keep smallest prefix
  │                 with cumulative prob >= typical_p, restore descending (z, -id) order, renormalize
  ├─► 5. top_p      in descending (z, -id) order, keep smallest prefix with cumulative prob >= top_p
  │                 (exact sort beyond 256 candidates when nucleus > 256)
  └─► 6. draw       single SplitMix64 uniform u in [0, 1), report draw_prob = p_chosen / sum_survivors
```

### Interaction & Edge-Case Details

- **`min_p` in both branches (including full-vocab final scan):**
  - When `top_k > 0` or `typical_p < 1.0` or `top_p < 1.0`, `min_p` filters temperature-scaled probabilities directly before `typical_p` and `top_p`. Because `p_i / p_max == exp((z_i - z_max) / T)` is scale-invariant, `min_p` retains the exact same threshold set relative to `z_max`.
  - When `top_k == 0`, `typical_p == 1.0`, and `top_p == 1.0`, `min_p` is strictly enforced inside the streaming full-vocabulary final scan (`0..vocab-1`), accumulating only surviving tokens with `p_i >= min_p * p_max` (always keeping `best_id` and all ties at `z_max`) so no sub-threshold tail token can ever be drawn without sorting the entire vocabulary.
- **`min_p` + `top_p` interaction:** `min_p` runs first, removing low-probability tail tokens relative to the peak `p_max`, and the surviving distribution is **renormalized** before `top_p` cuts the cumulative nucleus. Ties at the peak (`z_i == z_max`) always satisfy `p_i == p_max >= min_p * p_max` even at `min_p == 1.0`.
- **`typical_p` ordering:** Runs after `min_p` and before `top_p`. Entropy `H` and normalized surprisal deviations `d_i = | -ln(p_i) - H |` are computed in float64 on the post-`min_p` renormalized probabilities. Ties in `d_i` break by descending logit `z_i` then ascending `token_id`. After selecting the typical prefix (always keeping at least 1 token), surviving candidates are restored to canonical descending `(z, -id)` order and renormalized before `top_p` and drawing.
- **Top-k vs full-vocab RNG parity:** For any `1 <= k < vocab`, `tripi_engine_sample_ex()` and `tripi_engine_sample_topk_ex()` (given the exact descending top-k pairs) run the identical `sample_sorted_cands_ex()` kernel and produce bit-identical `token_id`, `draw_prob`, and final `rng_state`.

---

## 5. Exact Log-Probability Scoring Policy

When `logprobs == true` (`top_logprobs` in `0..20`), TriPi computes chosen-token and bounded top-alternative log probabilities from the **exact same transformed logit row** used to choose the token:

- **Scoring point:** Exact float64 **unit-temperature (`T = 1.0`) log-softmax** computed **AFTER** allowed-token masking and all pre-ranking logit transforms (`repeat_penalty`, `logit_bias`, `presence_penalty`, `frequency_penalty`), and **BEFORE** stochastic truncation (`top_k`, `min_p`, `typical_p`, `top_p`).
- **Greedy output included:** Even when `temperature == 0.0` (greedy), `logprob` reports the true unit-temperature log-softmax probability of the argmax token (e.g., `-0.1234`), while `draw_prob` remains `1.0f`.
- **Distinct draw probability:** `draw_prob` always records the actual post-truncation temperature-scaled draw probability (or `1.0f` for greedy / degenerate rows) and is kept strictly separate from `exp(logprob)`.
- **Non-finite limiting semantics:**
  - If `m >= 1` allowed tokens have `+Inf`, each `+Inf` token receives exact limiting log-probability `-ln(m)` (`0.0f` when `m == 1`), and all finite / `-Inf` tokens receive `-INFINITY`.
  - If all allowed tokens are `-Inf` or `NaN` (zero mass), all reported logprobs are `-INFINITY`.
  - Top alternatives (`top_logprobs[0..n-1]`, `n <= min(20, n_allowed)`) are strictly ordered by `tripi_sampler_cand_worse` (descending transformed logit, ascending `token_id` on ties).

### Stream Delivery & Alignment (`TriPiLogprobSink`)

Legacy `TriPiTokenCallback` (`(token_id, utf8_piece, piece_len, user)`) is **completely unchanged**. Per-token probability records are delivered through the optional `opts->logprob_sink` callback (`TriPiTokenLogprob`: `token_id`, `utf8_bytes`, `utf8_len`, `logprob`, `draw_prob`, `top_alternatives[]`, `n_top_alternatives`):

- **UTF-8 buffering alignment:** Multi-token UTF-8 characters (e.g., a 4-byte emoji split across two BPE tokens `[F0 9F]` and `[98 80]`) buffer pending token logprob entries in emission order and flush them once the completed character is released past the stop-string lookback window. Each token carries its exact decoded byte delta so concatenating `utf8_bytes` across committed events matches the emitted text stream.
- **Stop-string stripping:** Tokens that belong to a matched stop string (including multi-token or split-UTF-8 stop sequences) are discarded from the pending queue and are **never** delivered to `logprob_sink`.
- **EOS & cancellation:** Stop/EOS tokens are excluded from `logprob_sink`. Returning non-zero from `logprob_sink` cancels generation cleanly (`finish_reason = "cancelled"`).

---

## 6. CLI Flags & Public C ABI v1.3 Surface

### CLI (`tripi-cli`)

All flags lower into validated `TriPiReqOptions` (rejecting invalid syntax, out-of-range values, duplicate bias IDs, or non-finite numbers with exit code `2`):

| Flag | Validation | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--min-p <f>` | Finite float in `[0.0, 1.0]` | `0.0` (off) | Relative probability floor after temperature scaling |
| `--typical-p <f>` | Finite float in `(0.0, 1.0]` | `1.0` (off) | Locally typical sampling threshold |
| `--presence-penalty <f>` | Finite float in `[-2.0, 2.0]` | `0.0` (off) | Additive once-per-token penalty over window |
| `--frequency-penalty <f>` | Finite float in `[-2.0, 2.0]` | `0.0` (off) | Additive per-occurrence penalty over window |
| `--penalty-window <n>` | Integer in `[0, 131072]` | `0` (64) | Recent generated token window |
| `--logit-bias <id>:<val>` | Repeatable; `id >= 0`, `id < vocab`, finite `val` in `[-100, 100]`, ≤ 300 unique IDs | none | Rejects duplicates & OOB IDs before inference |
| `--logprobs <n>` | Integer in `[0, 20]` | off | Enables `logprobs` + `n` top alternatives (`--bench` emits `"logprobs":[...]`; interactive prints summary to stderr) |

### C ABI v1.3 (`csrc/tripi_engine_abi.h`, `libtripi_engine.so.1`)

- `TRIPI_ENGINE_ABI_MINOR` bumped to `3u` (`TRIPI_ENGINE_ABI_V1_3 = 0x00010003u`), keeping all v1.0, v1.1, and v1.2 layouts, padding, and symbols **100% frozen**.
- `TriPiAbiGenOptions` expanded cleanly via size-stamped prefixing from `64` bytes (`TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE`) to `128` bytes (`TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE`, zero padding on LP64 x86_64 and AArch64):
  - Offsets `0..63`: unchanged (`struct_size`, `abi_version`, `flags`, `reserved[6]`).
  - Offsets `64..127`: `min_p`, `typical_p`, `presence_penalty`, `frequency_penalty`, `penalty_window`, `top_logprobs`, `logprobs`, `n_logit_biases`, `logit_biases`, `logprob_cb`, `logprob_user`, `reserved_v1_3` (must be `0`).
- `tripi_abi_gen_options_default_sized()` supports `16` (header), `64` (v1.1/v1.2), and `128` (v1.3) milestones without writing past caller capacity.
- Existing v1.0, v1.1, and v1.2 binaries continue running unmodified against the v1.3 DSO.

---

## 7. Model-Family Capability Matrix

Head selection (`csrc/tripi_head_select.c`, E3) enforces capability checks **before** inference begins:

| Model Family | Extended Sampler Controls (`min_p`, `typical_p`, `logit_bias`, `pres`/`freq`, `window`) | Exact `logprobs` + `top_logprobs` (`0..20`) | Speculative Decoding Interaction | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Dense GQA** (`dense`) | Full-row exact | Full-row exact | Plain exact steps when extended controls or `logprobs` active | Full FP32 logits row via `tripi_engine_logits()` |
| **MoE** (`moe`, Qwen3/3.5, MiniMax, etc.) | Full-row exact | Full-row exact | MTP/PLD/SoloSpec/Zaya gated off when pre-ranking transforms, masks, or `logprobs` active | Full FP32 logits row; GPU/NPU head bypassed cleanly |
| **Qwen4** (`qwen4exp`) | Full-row exact | Full-row exact | Hybrid PLD+MTP gated off when exact full-row required | Full FP32 logits row |
| **GptOss** (`gptoss`) | Full-row exact | Full-row exact | EAGLE-3/PLD gated off when exact full-row required | Full FP32 logits row |
| **Gemma-4** (`gemma4`) | Full-row exact | Full-row exact | Fused top-k and DSpark/drafter bypassed when full-row required; direct `out_logits_opt` used | Cached logits row validated by `(slot_id, pos, seq_gen)` |
| **Nemotron-H** (`nemotron_h`) | Full-row exact | Full-row exact | Plain exact steps | Full FP32 logits row via `tripi_nh_logits_from_hidden()` |
| **PixelLM** (`pixellm`, 257-way byte) | Full-row exact (257-way) | Full-row exact (257-way) | Byte-level exact path | RFC-3629 8-state UTF-8 allow mask runs in stage 1 (`allow_fn`), preserving byte/EOS=256 rules |
| **FLUNG** (`flung`, masked diffusion) | **Rejected pre-inference** (unsupported) | **Rejected pre-inference** (unsupported) | Diffusion loop unchanged for default requests | Fails fast before emission naming the family and unsupported parameter |
| **Dynamic / Synthetic Descriptors** | Full-row exact when `TRIPI_CAP_LOGITS` set; rejected otherwise | Full-row exact when `TRIPI_CAP_LOGITS` set; rejected otherwise | Follows descriptor capability flags | Checked prior to prefill/decode |

---

## 8. Verification

```bash
# Frozen A4 137-case legacy golden verification (ASan+UBSan+LSan):
make test-sampler-golden

# E4 extended sampler & logprobs unit suite (10,000 randomized float64 ref checks,
# V=4096 exact nucleus > 256, k=300, NaN/Inf/tie reconciliation, UTF-8/stop sink alignment):
make test-sampler-controls-unit

# E2 request-options, E3 head selection, ABI v1.3 compat/smoke, and Python ctypes conformance:
make test-req-opts-unit test-head-select-unit test-abi-compat test-abi-smoke test-python-abi-unit
```
