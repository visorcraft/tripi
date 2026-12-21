# Speculative decoding and SoloSpec

[TriPi documentation](../README.md) · [Docs Index](README.md)

A drafter proposes tokens. The target checks them in a batch and commits the accepted path. The gain depends on how much work each accepted token saves. On Qwen3.8-27B, DFlash2 reaches **7.70 tok/s**. With just a SoloSpec adapter, the best tested chain reaches **4.86 tok/s**, 2.01x plain generation.

## Choosing a drafter

| Method | How it proposes tokens |
| :--- | :--- |
| Prompt lookup decoding (PLD) | Two-Level hash-indexed drafter (`csrc/tripi_pld.c`) reusing continuations from local prompt/output history (L1) and optional A520-indexed repo spans (L2). |
| Native multi-token prediction (MTP) | Uses a built-in GGUF prediction head (e.g., Bonsai 2.5 `blk.64`, Qwen4 `blk.40`). Auto-enabled by default on greedy `tripi-cli` / `tripi-server` runs (`--no-spec` disables, `--mtp` forces ON, `--mtp --pld` combines with PLD). |
| Eagle3 | Eagle3 speculative verification path (`--eagle3-spec` in `csrc/tripi_engine_c.c` + `csrc/tripi_gptoss.inc`). |
| DFlash / DFlash2 | Separate lightweight drafters (`csrc/tripi_dflash2.inc`), including `z-lab/Qwen3.8-27B-DFlash2` for 27B models, plus official drafters for Muse Glimmer 1.5 30B, Nanbeige4.3-3B, and NVIDIA Nemotron-3.5-Bolt-E4B. |
| DSpark | Gemma uses tree proposals with prompt lookup (`csrc/tripi_dflash2.inc`). Qwen3.5 uses `jinzex/DSpark`. |
| Watch-Your-Norms (WYN) | Self-speculation skips selected layers for the draft. |
| External GGUF | A second model shares the `libtripi_v4.so` runtime after tokenizer and memory checks. |
| SoloSpec | A LoRA adapter lets the target generate its own proposals (available opt-in via `--solospec`; DFlash2 remains faster on LPDDR5). |

## Verification, measured auto-gate (`W1`), and adaptive draft width

Tree Verify (`TriPiVerifyTree` in [`csrc/tripi_spec.inc`](../csrc/tripi_spec.inc)) checks branching proposals and compacts the accepted KV path in `O(1)` for `f16`, `q8_0` and `q4_0`, backed by atomic KV row compaction (`tripi_kv_cache_compact_rows` / `tripi_sequence_compact_tree` with overflow-safe prefix-copy bounds as of `v1.12.2`).

- **Measured Speculation Auto-Gate (`TRIPI_SPEC_GATE=1`, default ON since `v1.9.0`):** `csrc/tripi_spec_econ.h` measures committed tokens/ms against a plain-decode baseline and automatically backs off drafting (with exponential re-probe spacing) whenever speculation costs more time than it saves. On CIX P1 hardware this lifts `Qwen3-30B-A3B` by **`+21.4%`** and `Nemotron-3.5-Bolt-E4B` by **`+15.6%`** on low-acceptance turns while preserving 100% lossless greedy parity. Set `TRIPI_SPEC_GATE=0` for deterministic fixed-pass tests.
- **Multi-Width Adaptive Draft Controller (`TRIPI_SPEC_ADAPTIVE_K=1`, opt-in; upgraded in `v1.12.2`):** Extends `TriPiSpecEcon` to select per-step draft width `k ∈ {0..4}` by maximizing measured committed tokens/ms using shared right-censored acceptance across widths, Beta(1,1) 1-SE `k=0` parking, explicit pass classification (`TriPiSpecPassKind`: `WARMUP`/`TRANSITION`/`PROBE`/`STEADY`/`TRUNCATED`), engine-local `TriPiSpecEconPrior` persistence across requests, source-isolated full-width accounting (PLD widths excluded from adaptive-`k` attribution), automatic streamed Eagle3 `k <= 1` capping, Qwen4 checked `tripi_engine_step_ex()` error propagation, and exact Eagle3 `yield_fn` / callback timing / terminal-emit and pure-PLD accounting. On CIX P1 hardware (`v1.12.2`), `TRIPI_SPEC_ADAPTIVE_K=1` lifts `qwen3-30b-a3b-cpu-spec` CLI paired ABBA (`--blocks 4 --aa-blocks 3`) by **`+3.77%` mean / `+4.43%` median** (`15.85 -> 16.44 tok/s`, `95% CI [+1.48%, +6.06%]`, **`verdict=keep`**; `+3.71%` `asym`), lifts controlled same-engine warm `tripi-server` ABBA (`--max-prefix-slots 0`, `0,1,1,0` × 5 reqs) by **`+4.52%`** (`19.88 -> 20.78 tok/s`, steady `20.23 -> 21.05 tok/s` `+4.1%`, **`100%` bit-exact** across all 20 requests), and measures neutral on already-tuned `qwen4-35b-rco-cpu-spec` MTP `k=3` (`12.56` vs `12.50 tok/s`, `-0.49%` mean / `-0.08%` median, `verdict=inconclusive`, zero regression).
- **Experimental Tail-Skipping Speculative MoE Mask (`TRIPI_SPEC_MOE_MASK`, opt-in, default OFF since `v1.10.0`; hardened in `v1.12.2`):** [`csrc/tripi_spec_moe_mask.h`](../csrc/tripi_spec_moe_mask.h) tracks the running product of draft survival probabilities (`TRIPI_SPEC_MOE_MASK_THRESH`, default `0.10`) and skips low-confidence tail MoE rows (`-1` / `0.0f`) in `tripi_v2.c` and `tripi_qwen4.inc`, paired with caller-owned unmasked replay above the authoritative LM head whenever the exact prefix survives. `v1.12.2` enforces strict mutual exclusion with approximate `tripi_moe_prune_strided()` (including during unmasked replay), `NE > 0` and Dense-27B bypass cleanup, route-telemetry hygiene, a break-even `TriPiSpecMoeMaskEcon` gate (`0.05` hysteresis), and opt-in Qwen4 MTP margin profiling/gating (`TRIPI_MTP_CONF_PROF=1`, `TRIPI_SPEC_MOE_MASK_MTP=1`; live streamed `Qwen4-35B-A3B` profile confirmed `2.8x–280x` margin separation: `d0 4.12/1.46` (`81.0%`), `d1 5.63/0.02` (`93.8%`), `d2 4.67/1.40` (`73.3%`), **`64/64` bit-exact** across `MASK_MTP=0/1`). Set `=1` for NVMe-streamed MoE or `=force` for resident benchmarking (verified `48/48` bit-exact on `Qwen3.5-35B-A3B` `UD-IQ2_XXS` + DSpark under both `thresh=0.10` and `0.95`, and `100%` bit-exact on forced-streamed `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` `--stream --cache-gib 4 --mtp` at `6.03 tok/s` vs `6.36 tok/s` warm baseline — confirming default OFF when `tau=3.32` is already high).
- **Opt-In Lossy Streaming MoE Verify Pruning (`TRIPI_MOE_PRUNE`, default OFF):** [`csrc/tripi_moe_prune.h`](../csrc/tripi_moe_prune.h) provides two strictly opt-in lossy speed modes for NVMe-streamed MoE verify passes (`TRIPI_MOE_PRUNE=singleton` for verify-consensus singleton-tail pruning, `TRIPI_MOE_PRUNE=safehighk` for distance-decaying asymmetric draft routing). Anchor row `0` is always kept exact, experts shared by `>= 2` verify rows are always preserved, and surviving weights are renormalized. On CIX P1 forced-streamed `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`--stream --cache-gib 4 --mtp`), `singleton` reached **`6.84 tok/s`** (**`+7.6%`** vs `6.36 tok/s` warm baseline, deterministic, `tau=3.15`, `233/292` prefix chars matched), while `safehighk` measured `6.17 tok/s` (`tau=2.86`). Leave unset / `0` for bit-exact decoding.

See [batched stochastic verification](BENCHMARKS.md#neon-stochastic-verification) for sampling results.

### Two-Level PLD and Hybrid PLD+MTP

[`csrc/tripi_pld.c`](../csrc/tripi_pld.c) and [`csrc/tripi_engine_c.c`](../csrc/tripi_engine_c.c) implement a zero-allocation Two-Level Prompt Lookup Drafter (L1 local context + L2 A520 corpus blocks separated by `-1` sentinels) and Hybrid PLD+MTP drafting:

```bash
# PLD on Qwen3.5-35B-A3B
./build/tripi-cli -m /path/to/Qwen3.5-35B-A3B.gguf --kv-type q8_0 --pld --prompt "..." -n 128

# Hybrid PLD + Native MTP on Qwen4-35B-A3B
./build/tripi-cli -m /path/to/Qwen4-35B-A3B-00001-of-00002.gguf --kv-type q8_0 --mtp --pld --prompt "..." -n 128
```

In `bench/scoreboard.json`, `Qwen4-35B-A3B` Hybrid PLD+MTP reaches **`17.17* tok/s` (`tau=2.95`)** (`17.26* tok/s` in the preserved `v1.0.0` baseline) on diverse prose (up to `18.64-21.08* tok/s` on structured prompts).

Historical draft-cost and Repo-PLD measurements on 32 GB CIX P1:
- **Draft-cost & Adaptive Skipping ([`bench/v4_draft_cost_results.json`](../bench/v4_draft_cost_results.json)):** `100% EXACT` greedy parity across all workloads; `PromptLookupDrafter` reaches **`124.05 tok/s` (`1.284x`)** on `open_ended` and **`94.71 tok/s` (`1.049x`)** with adaptive skipping on `code_edit`, while external draft verification (`ERNIE Q4_K_M -> Q8_0`) reaches `4.70 acc/pass` exact parity.
- **Two-Level Repo-PLD ([`bench/phase2_3_fleet_recall_results.json`](../bench/phase2_3_fleet_recall_results.json), `min_ngram=3`, `k=6`, `96` tokens):** On `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, L2 indexed corpus tokens lifted the code mean from **`11.88 -> 13.18 tok/s` (`+11.0%`)** and jumped a bounded-outline implementation task (`bounded_kv_outline_edit`) from `12.21` plain / `11.76` L1-only to **`15.82 tok/s` (`1.295x` vs plain, `+34.5%` vs L1)** with `0` false L2 proposals on the negative prose control.

## SoloSpec on Qwen3.8-27B (research evaluation)

SoloSpec was evaluated against `nvidia/Qwen3.8-27B-SoloSpec` (184.5 MB BF16 LoRA adapter) with C, NEON, and Zhouyi V3 NPU kernels, automatically permuting GDN V-heads on `linear_attn.out_proj.lora_A` from Hugging Face to GGUF order.

The [evaluation](../bench/solospec_qwen38_results.json), [compact sweep](../bench/solospec_qwen38_compact_sweep.json) and [One-Pass sweep](../bench/solospec_qwen38_onepass_sweep.json) cover 21 configurations with **100% exact greedy parity**. The confirmation runs generated 64 tokens per prompt on UD-Q4_K_M with a 13.58 GiB high-water mark. Rates are tok/s. Acceptance counts tokens per round.

| Configuration | Code / prose / math | Accepted | Three trial geometric means | Geometric mean |
| :--- | ---: | ---: | ---: | ---: |
| `w8_carry` | 5.04 / 5.01 / 4.55 | 5.84 | 4.83 / 4.86 / 4.86 | 4.86 |
| `b8_dw8` | 4.85 / 4.83 / 4.42 | 5.86 | 4.69 / 4.7 / 4.7 | 4.70 |
| `terminal_4_4` | 3.95 / 3.61 / 4.35 | 3.19 | 3.96 / 3.96 / 3.96 | 3.96 |
| `prefix_4_8_lorap` | 3.41 / 3.40 / 3.12 | 2.89 | 3.27 / 3.31 / 3.31 | 3.31 |

For the same workloads, plain decode reached 2.42 tok/s, native MTP (`k=3`) 5.78 and DFlash2 (`k=7` + PLD) 7.70. See the [27B comparison](BENCHMARKS.md#cooperative-inference-on-27b-dense-models).

### Two-Pass

The width-8 chain carries the top 8 candidates forward as a soft distribution. It finishes 36.9% below DFlash2. LiteTree uses a single verification pass through Tree-GDN and Tree-FullAttn followed by path KV compaction. Compact `b8_dw8` (`draft_width=8`) is 2.35x faster than the stock `W_draft=32` configuration, which pads to `M=48` and reaches 2.00 tok/s.

### One-Pass packed forward

Both layouts used the Two-Pass LoRA zero-shot. TriPi's `terminal_4_4` packs verification and draft lanes into `M=8` for 1.64x plain speed. The zero-fallback `prefix_4_8_lorap` uses `M=12` for 1.37x plain speed.

### Why DFlash2 remains the default

Two-Pass reads all 16 GB of weights twice per round on a 102 GB/s LPDDR5 system. That takes about 1.06 s. One-Pass saves a read, but wider packs cross NPU tile boundaries.

| Zhouyi V3 rows per pass | Time |
| ---: | ---: |
| 8 | 0.52 s |
| 12 | 0.76 s |
| 24 | 1.46 s |

At `M >= 12`, the projected ceiling is about 6.0 to 6.8 tok/s even with a dedicated One-Pass-trained adapter. This is an estimate. The [research audit](RESEARCH_SGF_AND_SOLOSPEC.md) gives the design background.
