# External Research Audits: Semantic Gravity Fields (SGF) & NVIDIA SoloSpec vs TriPi CIX P1 Engine

[TriPi documentation](../README.md) · [Docs Index](README.md)

Technical architecture audits comparing the full papers (`arXiv:2612.17084` and `NVlabs/SoloSpec`) directly against the TriPi CIX P1 Engine codebase.

*Note: This is an archived pre-`v1.0.0` research audit referencing legacy prototype file paths (such as `tripi/engine.py` and `tripi/dflash2.py`); the shipped implementations live in [`csrc/`](../csrc/).*

---

## Part 1: Semantic Gravity Fields (`arXiv:2612.17084`, `@swarogan`)

# SGF vs TriPi CIX P1 Engine

**Verdict: This is a compelling direction for long-context agent scaling on the Orange Pi 6 Plus. It is not the missing piece for short-context inference speed.**

I read the complete 27-page paper, including the limitations, reproducibility disclosures and appendices, and compared it against the five requested TriPi files at commit `7c02343`. I also checked the v2 model loaders and benchmark infrastructure.

My assessment is that we should build an independent, open-source bounded-context implementation optimized for TriPi. There is a particularly good architectural fit with Gemma 4 E2B. However, I would avoid committing to reproducing SGF itself.

The paper demonstrates an interesting system. It withholds enough of that system to make faithful reproduction impossible from the publication alone.

## Executive summary

| Question | Assessment |
|---|---|
| Does SGF actually bound resident KV memory? | Yes, according to the reported measurements. |
| Does it preserve the entire history exactly? | No. It combines lossy KV compression with selective external memory. |
| Is the exact algorithm published? | Partially. Important selection rules, budgets and configuration are withheld. |
| Does it accelerate 256-token inference? | No meaningful opportunity. |
| Could it accelerate 4K inference? | Modestly, under an efficient implementation. |
| Could it accelerate 32K inference? | Substantially. An optimistic TriPi model suggests **3.28× cold prefill and 2.06× plain decode** with a 2K global KV budget. |
| Could TriPi support 1M+ tokens? | Architecturally feasible with bounded memory and approximate recall. Quality remains unproven. |
| Can the three spare A520s help? | Yes, especially for indexing, disk access and asynchronous memory maintenance. |
| Should we build it? | Yes, as an opt-in long-context engine with independent mechanisms and benchmarks. |

The performance projections below are calculated from TriPi's existing measurements. They are not new hardware benchmarks.

---

# 1. What the SGF paper actually discloses

**Paper:** *Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*, Curtis Siemens, SemGrav Inc., arXiv:2612.17084.

The first page explicitly states that **the method is patent pending**.

The implementation combines three mechanisms:

1. Fixed-budget KV compression.
2. Bounded rotary position remapping.
3. Selective text storage and reconstruction of historical KV entries.

The third mechanism is particularly important when interpreting the benchmark results.

## 1.1 How large is the resident field?

The paper discloses its measured memory footprint and positional geometry. It does **not** disclose the exact number of physical KV entries in each tier.

| Parameter | Disclosed value |
|---|---:|
| Gemma 4 E2B layers | 35 |
| KV-owning layers | 15 |
| KV-sharing layers | 20 |
| Sliding-window KV owners | 12 |
| Global KV owners | 3 |
| Native sliding window | 512 tokens |
| Maximum presented RoPE position | 1,071 |
| Presented position range | 0–1,071 |
| Median resident state | 18.4–18.7 MB |
| Maximum including orbital RAM caches | 24.9 MB |
| Additional orbital working buffers | Up to 157 MB |
| llama.cpp compute buffers | 967 MB |
| Exact gist-well count | Undisclosed |
| Exact anchor, bridge and global window sizes | Undisclosed |
| Exact recalled KV capacity | Undisclosed |

Source: §§3.1–3.2, Table 3 and the discussion on page 13.

### Can we infer the number of slots?

Approximately, with significant qualification.

For Gemma 4 E2B, the three global KV owners require:

```text
3 layers × 1 KV head × 512 dimensions × K/V × 2 bytes
= 6,144 bytes per token
= 6 KiB per token
```

The paper separately describes approximately 12 MB of measured sliding-window allocation in its equal-memory streaming baseline.

Using that figure as a rough proxy:

```text
(18.5 MB - 12 MB) / 6,144 ≈ 1,058 global KV-equivalent rows
```

That is consistent with a roughly 1K-scale field and the disclosed positional range.

It is **not proof of a 1,024-slot configuration**. SGF also stores centroids, mass, positions, topic information and other bookkeeping. Its sliding allocation may differ from the streaming baseline. Multiple entries can also occupy fractional positions.

The only defensible conclusion is that the implementation operates with a roughly 19 MB resident state and a 1,072-position read frame. The physical slot breakdown remains unknown.

## 1.2 The resident field

The model attends over:

```text
[Anchor] [Gist wells] [Recalled KV] [Bridge] [Window] [Current token]
```

| Region | Purpose |
|---|---|
| Anchor | Permanent exact leading content, normally system instructions. |
| Gist wells | Compressed representations of historical tokens. |
| Recalled pool | Temporary KV reconstructed for the current turn. |
| Bridge | Recently expired tokens awaiting batch compression. |
| Window | Exact recent history. |
| Current token | Normal causal generation. |

On E2B, only the three global KV-owning layers require this field. The twelve sliding owners retain ordinary exact rings.

That is almost ideal for TriPi.

## 1.3 How the compression works

Each compressed entry, called a *well*, stores:

- A key centroid \(\kappa\).
- A value centroid \(\nu\).
- A mass \(M\).
- A representative historical position \(p\).
- Attention activity and topic bookkeeping.

### Step 1. Remove positional rotation

The paper stores and merges keys before RoPE.

\[
K_{\mathrm{pre}}=R(-p)K_{\mathrm{post}}
\]

This is important. Averaging keys that have already been rotated at unrelated positions mixes positional phases with content.

The inverse rotation is mathematically straightforward. Finite-precision storage and quantization still introduce numerical error.

### Step 2. Absorb expired tokens

Tokens move from the exact window into the bridge.

When the bridge fills, the system filters punctuation, special tokens and other attention-sink candidates. Remaining tokens become individual wells.

### Step 3. Merge wells to stay within budget

For an ordinary merge, the paper publishes the exact arithmetic:

\[
M'=M_i+M_j
\]

\[
\kappa'=\frac{M_i\kappa_i+M_j\kappa_j}{M'}
\]

\[
\nu'=\frac{M_i\nu_i+M_j\nu_j}{M'}
\]

\[
p'=\frac{M_ip_i+M_jp_j}{M'}
\]

Candidate pairs can come from anywhere in the field.

The main selection criterion is distance between pre-RoPE key centroids. Additional terms:

- Protect recently attended entries.
- Penalize merging already-heavy entries.
- Preserve distinctions between topics.
- Protect content associated with the current conversation.
- Replace stale or attention-monopolizing entries.
- Sometimes preserve a sharper young entry instead of averaging it into an older centroid.

**The complete merge-cost function is withheld.**

That is a major missing implementation detail. The weighted-average arithmetic is easy. Deciding which entries can safely be averaged determines much of the quality.

### Step 4. Adjust attention for mass

A well representing many tokens receives an additive attention-logit bias that increases with its mass.

A natural independent implementation would consider:

\[
s_i=\frac{QK_i^\top}{\sqrt d}+\log M_i
\]

This follows from the fact that \(M\) identical keys contribute \(M e^s\) to the softmax denominator.

The paper does not confirm that its actual bias is precisely \(\log M\). It only describes a mass-dependent bias.

There is also a fundamental mathematical limitation. A centroid cannot generally preserve the attention contribution of dissimilar keys for every possible future query. The approximation becomes increasingly lossy as the field compresses more history.

## 1.4 How it gets past the trained context

This is one of the strongest disclosed ideas.

SGF separates true chronological position from the position presented to the model.

For E2B, every presented position stays between 0 and 1,071 even after millions of input tokens.

Conceptually:

```text
True history
0 ------------------------------------------------------ 4,194,304

Model-visible coordinates
0 ---------------------------------------------------------- 1,071
| Anchor | Compressed history | Recalled | Bridge | Recent | Q |
```

With anchor length \(A\), span \(S\), window \(W\) and bridge \(B\), the gist range is:

\[
g_{\mathrm{far}}=A
\]

\[
g_{\mathrm{near}}=A+S-W-B-1
\]

Wells are positioned by normalized historical age, followed by a minimum-spacing pass to avoid clustering.

The anchor stays at the beginning. The recent window remains geometrically contiguous with the query. Once saturated, the query is pinned to the end of the frame.

Keys are re-rotated as needed:

\[
K_{\mathrm{new}}=R(p_{\mathrm{new}}-p_{\mathrm{stored}})K_{\mathrm{stored}}
\]

This allows the model to operate using familiar relative positional distances.

It does not give E2B genuine dense attention over four million tokens. It gives E2B a bounded, compressed representation of that history.

---

# 2. Orbital memory is doing substantial work

This is the part of the paper I would be most cautious about overlooking.

## 2.1 What gets stored on disk?

SGF stores selected **text statements**, rather than complete historical KV tensors.

Each record can contain:

- The statement itself.
- Its true chronological position.
- The original user-turn text.
- A preceding context span.
- The date it was stated.
- Links to newer and retired versions of the fact.

The system uses admission gates, including model surprisal, to determine which statements deserve preservation.

The admission rules and thresholds are withheld.

Records move between RAM and disk under configured budgets. The paper reports that actual paging starts beyond approximately 512K tokens.

## 2.2 How recall works

Before feeding the new user question:

1. Skip unnecessary conversational follow-ups.
2. Identify candidates sharing content words with the question.
3. Consider word rarity, attention, record links, timestamps and update history.
4. Read applicable paged records.
5. Select relevant statements.
6. Reconstruct their KV entries.
7. Insert those entries behind the recent window.
8. Process the user's question and generate the answer.
9. Remove the recalled entries at the next turn.

The reconstruction uses a **second llama.cpp context sharing the same model weights**.

It prefills:

```text
[System prompt]
[Original preceding text]
[Selected record in its original user-turn markup]
```

Only the selected record's KV rows are retained. Its keys are repositioned into the active attention frame.

This is clever because disk storage is much smaller than retaining historical KV and the recalled records receive contextually informed representations.

There is still real inference work involved in rebuilding those records.

### Is this prompt-side or KV-side recall?

The paper explicitly describes **KV-side insertion**.

It does not paste recalled text into the user's prompt. Nevertheless, the system performs query-dependent record selection and a separate text-prefill operation.

Functionally, this is a retrieval-augmented inference architecture implemented inside the cache runtime.

The distinction matters because:

- The visible prompt remains unchanged.
- Recalled material can be assigned special positional geometry.
- The system still performs retrieval and additional model computation.
- The model receives information selected specifically for the question.

The paper does not establish that KV-side injection is superior to inserting the same selected records as ordinary prompt text.

## 2.3 Long-document special handling

For long single-message inputs, SGF:

- Separates the document body from the final question.
- Processes the body in chunks.
- Builds a per-document statement store.
- Runs recall against the final question.
- Feeds the question last.

It also constructs a **word-frequency summary record** for questions about aggregate word counts.

This is highly relevant to interpreting RULER. The system has additional machinery specifically capable of helping aggregation and retrieval tasks.

---

# 3. What performance did the paper actually measure?

The authors used:

- NVIDIA RTX 5070 Ti, 16 GB.
- Ryzen 7 5800X3D.
- 64 GB DDR4-3600.
- Gemma 4 E2B instruction-tuned Q8_0 GGUF.
- Modified llama.cpp runtime.

These results cannot be directly transplanted to TriPi's Q4 heterogeneous execution pipeline.

## 3.1 Complete RULER and prefill results

From Tables 1, 3 and 4.

| Context | Full KV RULER | SGF RULER | Streaming RULER | Full prefill tok/s | SGF prefill tok/s |
|---:|---:|---:|---:|---:|---:|
| 4K | 90.3 | **91.4** | 33.7 | 25,196 | 995 |
| 8K | **86.8** | 83.4 | 22.7 | 25,720 | 915 |
| 16K | 85.3 | **88.3** | 16.5 | 21,316 | 885 |
| 32K | 82.2 | **86.2** | 12.6 | 15,196 | 870 |
| 64K | 78.2 | **85.4** | 9.7 | 9,406 | 838 |
| 128K | 72.5 | **87.1** | 10.6 | 5,284 | 796 |
| 256K | N/A | 83.0 | N/A | N/A | 722 |
| 512K | N/A | 84.6 | N/A | N/A | 770 |
| 1M | N/A | 86.3 | N/A | N/A | 757 |
| 2M | N/A | 80.7 | N/A | N/A | 853 |
| 4M | N/A | 82.4 | N/A | N/A | 850 |

The quality numbers are genuinely interesting.

The speed numbers deserve equal prominence.

| Context | SGF prefill slowdown |
|---:|---:|
| 4K | **25.3× slower** |
| 8K | **28.1× slower** |
| 32K | **17.5× slower** |
| 128K | **6.64× slower** |

Full KV wins on speed at every tested length where both implementations run.

## 3.2 Decode throughput and latency

| Workload | Full KV | SGF |
|---|---:|---:|
| RULER 4K | 190 tok/s | 51–53 tok/s |
| RULER 128K | 131 tok/s | 51–53 tok/s |
| RULER 1M | N/A | 51–53 tok/s |
| RULER 2M | N/A | 50.7 tok/s |
| RULER 4M | N/A | ~51 tok/s |
| Sampled 20,000-turn E2B conversation | N/A | 54.2 tok/s |
| Greedy deep4y conversation | N/A | 65–67 tok/s |

At 4K, SGF takes roughly 19–20 ms per generated token, compared with 5.26 ms for full KV.

The authors report:

- Approximately 11.3 ms per model forward pass.
- Approximately 7 ms of SGF work per token.
- Approximately 3.3 ms extra CPU sampling overhead.
- End-of-answer orbital writes rising from 40 ms at 128K to 800 ms at 4M.

There is an internal timing-accounting ambiguity here. Adding 11.3 + 7 + 3.3 gives 21.6 ms, equivalent to 46.3 tok/s, whereas sampled throughput is reported as 54.2 tok/s. Likewise, the first two terms alone imply 54.6 tok/s rather than 65–67.

There may be overlap or different measurement boundaries. The paper does not reconcile them sufficiently for an accurate porting estimate.

Reported total sample times are also substantial:

| Context | SGF wall time |
|---:|---:|
| 512K | ~8–21 minutes |
| 1M | ~17–33 minutes |
| 2M | ~33–47 minutes |
| 4M | ~65–95 minutes |

The achievement is bounded memory and relatively stable throughput as history grows.

## 3.3 Memory measurements

| Context | Full KV | SGF resident | Including RAM caches, max | Disk median / max |
|---:|---:|---:|---:|---:|
| 4K | 31 MB | 18.4 MB | 22.0 MB | 0.04 / 0.05 MB |
| 8K | 56 MB | 18.5 MB | 22.6 MB | 0.10 / 0.12 MB |
| 16K | 106 MB | 18.5 MB | 23.4 MB | 0.20 / 0.25 MB |
| 32K | 207 MB | 18.5 MB | 23.5 MB | 0.40 / 0.48 MB |
| 64K | 408 MB | 18.4 MB | 23.3 MB | 0.79 / 0.98 MB |
| 128K | 810 MB | 18.6 MB | 23.7 MB | 1.6 / 2.0 MB |
| 256K | 1.6 GB | 18.5 MB | 23.3 MB | 3.2 / 3.7 MB |
| 512K | 3.2 GB | 18.6 MB | 24.1 MB | 6.3 / 7.3 MB |
| 1M | 6.4 GB | 18.7 MB | 24.6 MB | 7.3 / 13.2 MB |
| 2M | 12.9 GB | 18.6 MB | 24.8 MB | 7.3 / 26.2 MB |
| 4M | 25.8 GB | 18.6 MB | 24.9 MB | 7.3 / 52.4 MB |

The headline 19 MB excludes the additional 157 MB of recall scratch space, model compute buffers and weights.

At 4M, the reported cache-related resident maximum plus recall scratch allowance is approximately **182 MB**.

Still impressive, but a different figure from the headline.

Also, the RULER disk sizes reflect highly repetitive synthetic inputs. A million tokens of distinct source code, terminal output and tool responses may have very different storage characteristics.

---

# 4. Evaluation caveats and red flags

I would classify the paper as promising empirical evidence with limited reproducibility.

## 4.1 Eight of thirteen RULER tasks are needle retrieval

At 4M, the breakdown is:

| Task group | SGF score |
|---|---:|
| Eight needle tasks, average | 99.4 |
| Variable tracking | 32 |
| Common words | 38 |
| Frequent words | 87 |
| QA 1 | 80 |
| QA 2 | 40 |
| Overall | **82.4** |

Remove the eight needle tasks and the remaining five average:

\[
(32+38+87+80+40)/5=\mathbf{55.4}
\]

At 1M, the equivalent non-needle average is 65.4.

The system is very good at synthetic retrieval. Its general long-context reasoning performance is less convincing.

## 4.2 There is no field-only RULER ablation

This is the largest scientific limitation.

The authors do not report:

- Compressed field alone.
- Orbital recall alone.
- Recent window plus orbital recall.
- The same selected records inserted as prompt text.
- A comparable lexical retrieval baseline.
- An equal-budget merging implementation.
- An ablation without word-frequency summaries.

Consequently, we cannot determine how much of the reported 86.3 at 1M comes from merged KV and how much comes from the retrieval subsystem.

It is entirely plausible that a simpler architecture could capture much of the benefit.

## 4.3 Benchmark development and sample reuse

The main evaluation uses just five samples per task, or 65 samples per length.

The authors developed orbital recall using earlier RULER runs. The generator uses a fixed seed, and some development samples recur in the evaluation.

Their larger unseen-sample evaluation is more informative:

| Context | Full KV | SGF |
|---:|---:|---:|
| 8K, 195 unseen samples | **85.4** | 82.0 |
| 32K, 195 unseen samples | 80.9 | **82.0** |

The intervals overlap.

That supports approximate parity at those lengths. It does not establish a decisive quality advantage.

The same five QA questions are also reused at different context lengths.

## 4.4 RULER-specific behavior

The paper acknowledges several artifacts:

- Correct answers rejected because of punctuation.
- Models copying the worked example instead of answering.
- Repeated QA questions.
- Multi-query failures caused by missing recalled records.
- Word-frequency summaries calculated during ingestion.
- Question-tail separation before recall.

One punctuation correction alone raises full KV by approximately 1.5 points at three lengths.

There is no evidence here of deliberate cheating. There is considerable scope for benchmark-specific optimization, particularly in a retrieval system whose admission and scoring rules are unavailable.

## 4.5 The 20,000-turn demonstration is a stability test

The E2B run processed 8,363,577 tokens with:

- Approximately 19.1 MB resident state.
- 54.2 tok/s average decode.
- No detected loops.
- An estimated 4% failure rate.

Orbital memory and recall were disabled.

That establishes useful evidence for runtime stability. It does not establish reliable eight-million-token factual memory.

The failure estimate comes from manually inspecting 40 automatically flagged turns, with five judged genuine failures. Unflagged turns were not equivalently audited.

## 4.6 The conversation results are more relevant to agents

The authors' deep4y benchmark contains 5,906 turns and 424 factual questions.

| Metric | Thinking on | Thinking off |
|---|---:|---:|
| Correct answers | 301/424 | 230/424 |
| Accuracy | **71.0%** | **54.2%** |
| Right value delivered by recall | 333/424 | 333/424 |
| Facts at least two years old | 11/26 | 11/26 |
| Competing historical values | 152/234 | 110/234 |

Recall supplied the correct value in 78.5% of cases.

The oldest facts achieved just 42.3% answer accuracy in either mode.

The first simulated year was used for development, and later years also received fixes after an initial evaluation.

For an autonomous coding agent, these figures argue strongly for retaining authoritative external records of decisions, code changes, tool results and current project state.

## 4.7 Patent and reproducibility

Sections 1, 10 and 11 explicitly withhold:

- Source code.
- Complete merge-cost function.
- Orbital admission gates.
- Recall ranking arithmetic.
- Most configuration values.
- Memory files.
- Orbital recall logs.
- Internal event logs and metrics.

The authors describe releasing plans, hashes, answers and performance measurements, and offer third-party runs or NDA access.

That permits some auditing of the reported results. It does not permit independent reconstruction of the mechanism or verification of all recall attribution claims.

I assessed the supplied paper itself and have not independently audited the supplementary package or verified the patent application and its claims.

---

# 5. Why TriPi is unusually well positioned

The existing TriPi architecture already implements several pieces of the required infrastructure.

## 5.1 Gemma 4 E2B's KV-sharing architecture

From `docs/ARCHITECTURE.md` and `tripi/engine.py`:

```text
35 transformer layers
│
├── L0–L14: 15 KV owners
│   ├── 12 local owners, HD=256, W=512
│   └── L4, L9, L14 global owners, HD=512
│
└── L15–L34: 20 KV-sharing layers
```

We only need to bound **three independent growing KV caches**.

All shared consumers would automatically read the compressed global state through the existing `KV_SRC` mapping.

The engine already does this in `tripi/engine.py:1982–2000`:

```python
Kc, Vc = self.cache[self.c.KV_SRC[l]]
```

The shared layers still execute their attention during decode, so the performance benefit extends beyond the three owners.

## 5.2 Exact TriPi KV memory arithmetic

TriPi currently uses:

```python
GN.ring_rows = lambda c, _m=max_m: c.W + _m + 16
```

With `max_m=48`, the physical local ring is 576 rows.

Source: `tripi/engine.py:785–794`, `:958`, `:1053–1101`.

### FP16

Local allocation:

\[
12\times576\times256\times2\times2
=7,077,888\text{ bytes}
=6.75\text{ MiB}
\]

Global allocation:

\[
3\times N\times512\times2\times2=6144N
\]

Therefore:

\[
\boxed{\text{TriPi FP16 KV}=6.75\text{ MiB}+6144N\text{ bytes}}
\]

### INT8

TriPi's actual INT8 format includes 32 bytes of scale and padding per vector.

\[
12\times576\times(256+32)\times2
=3.796875\text{ MiB}
\]

\[
3\times N\times(512+32)\times2=3264N
\]

Therefore:

\[
\boxed{\text{TriPi INT8 KV}=3.796875\text{ MiB}+3264N\text{ bytes}}
\]

These are cache tensor sizes, excluding allocation alignment, RoPE tables, scratch space and metadata. The engine allocates against configured `tmax`, so a larger configured context reserves correspondingly more memory even on a short prompt.

| Context capacity | Current FP16 KV | Current INT8 KV | Bounded FP16, 2K global rows |
|---:|---:|---:|---:|
| 256 | 8.25 MiB | 4.59 MiB | 8.25 MiB used-equivalent* |
| 1K | 12.75 MiB | 6.98 MiB | 12.75 MiB used-equivalent* |
| 2K | 18.75 MiB | 10.17 MiB | 18.75 MiB |
| 4K | 30.75 MiB | 16.55 MiB | 18.75 MiB |
| 8K | 54.75 MiB | 29.30 MiB | 18.75 MiB |
| 16K | 102.75 MiB | 54.80 MiB | 18.75 MiB |
| 32K | 198.75 MiB | 105.80 MiB | 18.75 MiB |
| 128K | 774.75 MiB | 411.80 MiB | 18.75 MiB |
| 1M | 6,150.75 MiB | 3,267.80 MiB | 18.75 MiB |
| 4M | 24,582.75 MiB | 13,059.80 MiB | 18.75 MiB |

\* A preallocated 2K implementation would reserve the full 18.75 MiB.

Interestingly, **TriPi could hold 2,048 ordinary FP16 global KV rows plus its existing local rings in 18.75 MiB**, before adding compression metadata.

The equivalent INT8 implementation needs approximately 10.17 MiB.

This is already a good starting point for an independent architecture.

---

# 6. Quantifying the performance opportunity on CIX P1

The central distinction is between reducing attention work and reducing total model execution time.

Bounded KV eliminates the continued growth of global attention. It does not eliminate:

- Weight streaming.
- QKV projections.
- FFN execution.
- PLE.
- LM head computation.
- Local sliding attention.
- CPU/NPU synchronization.
- Speculative draft generation.
- Expert routing.

## 6.1 Exact theoretical attention reduction

For dense causal prefill of \(N\) tokens, the number of global attention query-key pairs per head is:

\[
P_{\mathrm{full}}=\frac{N(N+1)}{2}
\]

For a hard budget \(C\), counting the current position within the budget:

\[
P_{\mathrm{bounded}}=
\begin{cases}
N(N+1)/2&N\le C\\
CN-C(C-1)/2&N>C
\end{cases}
\]

Decode global attention scales approximately as \(N/C\) after saturation.

For a 2,048-row budget:

| Context | Global prefill work reduction | Global decode scan reduction |
|---:|---:|---:|
| 256 | 1× | 1× |
| 1K | 1× | 1× |
| 2K | 1× | 1× |
| 4K | 1.33× | 2× |
| 8K | 2.29× | 4× |
| 16K | 4.27× | 8× |
| 32K | 8.26× | 16× |
| 128K | 32.25× | 64× |
| 1M | 256.25× | 512× |

These are exact logical attention-work ratios under the specified budget. They are not end-to-end throughput multipliers.

## 6.2 TriPi cold prefill projections

The repository's measurements in `README.md:40–50` establish a useful performance curve.

| Context | Measured cold TTFT | Measured prefill |
|---:|---:|---:|
| 256 | 0.339 s | 756.1 tok/s |
| 1K | 1.643 s | 623.1 tok/s |
| 2K | 3.765 s | 544.0 tok/s |
| 4K | 9.023 s | 454.0 tok/s |
| 8K | 24.07 s | 340.3 tok/s |
| 16K | 71.58 s | 228.9 tok/s |
| 32K | 236.69 s | 138.4 tok/s |

I fitted a simple long-context cost model to the measured 8K and 32K results:

\[
T(N)=aN+b\frac{N(N+1)}{2}
\]

The resulting coefficients are:

```text
a = 1.509734 ms per input token
b = 0.348712 µs per unit of growing history
```

As a check, this predicts approximately 71.54 seconds at 16K, against the measured 71.58 seconds, and 9.11 seconds at 4K, against 9.023 seconds.

It fits the long-context region remarkably well. It should not be extrapolated backwards to 256 tokens because the local sliding cache has not saturated there.

Replace the growing-history term with the bounded attention formula.

### Optimistic 2K global KV budget

| Context | Current tok/s | Projected tok/s | Projected TTFT | Speedup |
|---:|---:|---:|---:|---:|
| 256 | 756.1 | 756.1 | 0.339 s | 1.00× |
| 1K | 623.1 | 623.1 | 1.643 s | 1.00× |
| 2K | 544.0 | 544.0 | 3.765 s | 1.00× |
| 4K | 454.0 | 488.9 | 8.38 s | 1.08× |
| 8K | 340.3 | 468.5 | 17.49 s | 1.38× |
| 16K | 228.9 | 458.9 | 35.71 s | 2.00× |
| 32K | 138.4 | **454.2** | **72.14 s** | **3.28×** |
| 128K | Unmeasured | ~451 | ~291 s | N/A |
| 1M | Unmeasured | ~450 | ~38.9 min | N/A |
| 4M | Unmeasured | ~450 | ~2.59 hours | N/A |

These figures assume the existing attention kernels retain their efficiency and compression, indexing, recall and position maintenance add zero exposed latency.

They are optimistic engineering targets.

### Budget sensitivity

| Global budget | FP16 cache tensors | 32K projected prefill | 32K cold time | 1M projected cold time |
|---:|---:|---:|---:|---:|
| 1,024 | 12.75 MiB | 537 tok/s | 61.0 s | 32.6 min |
| 2,048 | 18.75 MiB | 454 tok/s | 72.1 s | 38.9 min |
| 4,096 | 30.75 MiB | 351 tok/s | 93.3 s | 51.3 min |
| Current unbounded | 198.75 MiB at 32K | 138.4 tok/s | 236.7 s | Unmeasured |

I would start with the 4K version for quality preservation, then evaluate 2K.

### How much maintenance overhead can we afford?

Using the 2K design:

| Context | Maximum additional average work per input token before losing the prefill gain |
|---:|---:|
| 4K | ~0.16 ms |
| 8K | ~0.80 ms |
| 16K | ~2.19 ms |
| 32K | ~5.02 ms |

This explains why the implementation strategy matters so much.

At 4K, almost any expensive compression mechanism will consume the theoretical gain.

At 32K, there is substantial room for asynchronous processing.

For example, if exposed maintenance costs an additional 0.5 ms per input token, the projected 32K result falls from 454 to approximately 363 tok/s. That remains about 2.62× faster than today's baseline.

Applying the paper's reported 7 ms per-token overhead directly would be inappropriate because it measures a different hardware platform and execution phase. It does illustrate why a naive port could easily lose performance.

## 6.3 Decode projections

The existing TriPi engine provides an unusually useful calibration.

`tripi/engine.py:2263–2278` contains the long-context router prior:

```python
return b0 + (0.00000125 * gm_) * max(0, p_ - 64)
```

The measured attention growth is approximately **1.25 µs per historical token per verification row**.

Independently fitting the measured plain `M=1` results at 8K and 32K gives:

\[
T_{\mathrm{M1}}(N)\approx33.604+0.001252N
\]

with time in milliseconds.

This predicts 18.48 tok/s at 16K, compared with the measured 18.5 tok/s.

### Plain autoregressive decode

| Context | Existing M=1 | Projected M=1 with 2K cap | Speedup |
|---:|---:|---:|---:|
| 256 | 30.6 | 30.6 | 1.00× |
| 2K | 27.5 | ~27.5 | 1.00× |
| 4K | ~25.8 estimated | 27.65 | 1.07× |
| 8K | 22.8 | 27.65 | 1.21× |
| 16K | 18.5 | 27.65 | 1.49× |
| 32K | 13.4 | **27.65** | **2.06×** |
| 128K–1M | Unmeasured | ~27.65 | N/A |

At 32K, bounding the history at 2K removes approximately 38.46 ms of modeled attention latency per ordinary decode step.

Even with an additional 5 ms of exposed maintenance per token, that would yield approximately 24.3 tok/s.

### Speculative DSpark decode

This is where the potential becomes more interesting.

Current measurements:

- 256 tokens: 79.4–92.8 tok/s depending on configuration and workload.
- 1K: 66.9 tok/s on the reported coding workload.
- 2K: roughly 55+ tok/s.
- 4K: 47.8 tok/s on the reported coding workload.
- 32K: 12.93 tok/s GeoMean with `[1,4,8]` routing.

The router's latency prior implies the following history-dependent savings at 32K with a 2K cap:

| Verification geometry | Modeled latency removed per verification |
|---:|---:|
| M=1 | 38.4 ms |
| M=4 | 153.6 ms |
| M=8 | 307.2 ms |

That could restore the economic benefit of larger speculative verification batches.

I would set **40–55 tok/s at 32K** as an ambitious experimental target for bounded speculative decode, conditional on retaining acceptance rates and low maintenance overhead.

That would represent roughly 3.1–4.3× today's 32K result.

This is less certain than the M=1 projection. A compressed target context can change token distributions, DSpark's draft quality and the number of accepted tokens per verification. The short-context and long-context benchmark workloads also differ.

The repository has already demonstrated this danger with aggressive weight quantization reducing speculative throughput despite improving standalone speed.

## 6.4 Short context remains a different problem

At 256 tokens, the global KV payload is only 1.5 MiB.

The global history-dependent term in the existing router model represents roughly 0.24–0.32 ms of a roughly 32.7 ms plain decode step.

Even eliminating that term completely would save approximately 1% of the step.

There is no compression algorithm that can remove enough historical attention at 256 tokens to explain a large throughput increase.

For short-context performance, TriPi should continue prioritizing:

- Weight streaming and effective bandwidth.
- DSpark acceptance rate.
- Speculative verification geometry.
- LM head execution.
- NPU scheduling and synchronization.
- CPU/NPU/GPU overlap.
- Prefix reuse and prompt lookup.

The paper changes none of those underlying constraints.

---

# 7. Impact on TriPi v2 MoE models

This may be the larger opportunity in terms of memory.

The relevant implementation is `csrc/tripi_v2.c:1711–1759`. It allocates independent FP16 KV caches for attention layers, while ShortConv and Gated DeltaNet layers receive dedicated recurrent state.

The model distinctions are documented in `tripi/models/moe.py:1–7` and the actual dimensions are loaded from GGUF metadata at `:40–57`.

I cross-checked the dimensions against the published [Qwen3-30B-A3B configuration](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json), [Qwen3.5-35B-A3B configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/main/config.json) and [LFM2-8B-A1B configuration](https://huggingface.co/LiquidAI/LFM2-8B-A1B/raw/main/config.json).

## 7.1 Exact FP16 KV requirements

The general formula is:

\[
B_{\mathrm{token}}=
L_{\mathrm{attention}}\times H_{\mathrm{KV}}\times D_{\mathrm{head}}\times4
\]

| Model | Attention layers | KV heads | Head dimension | Growing FP16 KV/token |
|---|---:|---:|---:|---:|
| Gemma 4 E2B | 3 global owners | 1 | 512 | 6 KiB |
| Qwen3-30B-A3B | 48 | 4 | 128 | **96 KiB** |
| Qwen3.5-35B-A3B | 10 | 2 | 256 | **20 KiB** |
| LFM2-8B-A1B | 6 | 8 | 64 | **12 KiB** |

### Growing KV tensor memory

| Model | 256t | 4K | 32K | 128K | 1M | Bounded 2K |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 E2B | 1.5 MiB | 24 MiB | 192 MiB | 768 MiB | 6 GiB | 12 MiB |
| Qwen3-30B | 24 MiB | 384 MiB | **3 GiB** | 12 GiB | **96 GiB** | **192 MiB** |
| Qwen3.5-35B | 5 MiB | 80 MiB | 640 MiB | 2.5 GiB | 20 GiB | 40 MiB |
| LFM2-8B | 3 MiB | 48 MiB | 384 MiB | 1.5 GiB | 12 GiB | 24 MiB |

These figures exclude fixed local rings, recurrent states, scratch space and model weights. The 1M figures are hypothetical dense-cache requirements, beyond native context limits.

### Qwen3-30B-A3B

**Highest absolute memory opportunity.**

At 32K, a 2K global cap would remove:

```text
3,072 MiB - 192 MiB = 2,880 MiB
```

That is 2.8125 GiB saved at 32K alone.

It would also remove 93.75% of the logical historical KV scan at that length.

The downside is that Qwen3 has 48 attention layers and 192 layer-head combinations requiring management. A sophisticated per-head merge implementation is substantially more expensive here than on E2B.

The current three-way hetero path already leaves attention on the A720s. See `tripi/models/qwen3_moe_hetero.py`. This makes a CPU-side bounded-attention prototype practical.

### Qwen3.5-35B-A3B

**Particularly attractive for persistent agents.**

The architecture has:

- 30 Gated DeltaNet layers.
- 10 gated full-attention layers.

The DeltaNet state is already fixed-size. Bounding the remaining ten attention caches would make its principal historical state independent of conversation length.

Under the published dimensions and current C allocation, the GDN and convolution state itself occupies approximately 62.8 MiB. Add a 2K FP16 attention cache of 40 MiB for approximately 103 MiB of combined persistent sequence state, excluding other buffers.

However, special care is needed with:

- Partial RoPE.
- Gated attention output.
- Recurrent state rollback.
- Reconstructing recalled records without polluting live DeltaNet state.

### LFM2-8B-A1B

**Potentially the easiest v2 prototype.**

It has:

- 18 ShortConv layers.
- Six full-attention layers.
- Eight KV heads per attention layer.
- Small recurrent state.

A 2K cap reduces growing KV from 384 MiB at 32K to 24 MiB.

Its ShortConv state is only about 0.28 MiB under the current allocation.

It provides a useful intermediate experiment between Gemma's three global owners and Qwen3's 48 attention layers.

## 7.2 Theoretical bandwidth opportunity

`docs/ARCHITECTURE.md` reports a simultaneous empirical bandwidth ceiling of approximately 70.2 GB/s.

At 32K, the minimum time to stream one complete copy of the growing FP16 KV payload at that optimistic bandwidth is:

| Model | Full 32K KV | Bounded 2K KV | Ideal single-scan time saved |
|---|---:|---:|---:|
| Gemma 4 E2B | 192 MiB | 12 MiB | 2.69 ms |
| Qwen3-30B | 3,072 MiB | 192 MiB | **43.02 ms** |
| Qwen3.5-35B | 640 MiB | 40 MiB | 8.96 ms |
| LFM2-8B | 384 MiB | 24 MiB | 5.38 ms |

Actual attention may reread data across query heads, partitions or shared layers, and operates below the aggregate physical bandwidth ceiling. Weight traffic also competes for the same memory system.

This is a bandwidth calculation, not a measured latency prediction.

For the v2 models, we need context-length sweeps before predicting end-to-end tok/s. The existing short-context scoreboard does not establish an adequate long-context cost curve.

For example, at 32K with a 2K cap, Amdahl's law gives:

| Current fraction of decode time spent on growing attention | Ideal overall decode speedup |
|---:|---:|
| 20% | 1.23× |
| 40% | 1.60× |
| 60% | 2.29× |
| 80% | 4.00× |
| 90% | 6.40× |

Qwen3-30B is the strongest candidate for large improvements once its KV traffic becomes dominant.

---

# 8. Proposed TriPi bounded-context architecture

I would implement this as an independent engine feature, keeping the existing exact inference path intact.

## 8.1 Start with a simpler architecture

```text
                         Incoming turn
                               │
                               ▼
                    Session memory manager
                       │              │
                       │              ▼
                       │      A520 background workers
                       │      ├── Record extraction
                       │      ├── Lexical indexing
                       │      ├── Disk persistence
                       │      └── Retrieval candidates
                       │              │
                       ▼              ▼
                  Recall preparation / KV reconstruction
                               │
                               ▼
              ┌─────────────────────────────────────┐
              │         Bounded global KV           │
              │                                     │
              │ System | History | Recall | Recent  │
              └─────────────────────────────────────┘
                               │
                               ▼
                       Existing NPU kernels
                               │
                       Existing DSpark verifier
                               │
                     Commit accepted tokens
                               │
                     Background maintenance
```

My initial experimental budgets would be:

| Region | 2K configuration | 4K configuration |
|---|---:|---:|
| Pinned system content | 128 | 256 |
| Historical representatives | 640 | 1,280 |
| Retrieved records | 256 | 512 |
| Exact recent history | 1,024 | 2,048 |
| **Total** | **2,048** | **4,096** |

These are proposed TriPi budgets, not inferred SGF parameters.

Additional transient rows would be reserved for prefill batches and speculative verification. Any oversized system prompt would require a larger budget or explicit fallback.

I would initially use retained historical representatives or block selection rather than implementing SGF's undisclosed centroid heuristics.

## 8.2 A520 allocation

The hardware topology described in `docs/ARCHITECTURE.md` is favorable.

| CPU | Current primary role | Proposed memory role |
|---|---|---|
| cpu0, A720 | NPU host and IRQ | Unchanged |
| cpu5–11, A720 | Main inference workers | Unchanged |
| cpu1, A520 | Vulkan submit helper | Unchanged |
| cpu2, A520 | Available by default | Statement extraction and indexing |
| cpu3, A520 | Available by default | History compaction and record ranking |
| cpu4, A520 | Available by default | Disk I/O, prefetch and persistence |

There is an important configuration caveat.

`csrc/tripi_cix.c:3744–3781` already supports optional A520 participation:

```text
TRIPI_A520_PREP=2
TRIPI_A520_HEAD=1
```

Those modes compete with the proposed worker allocation. The default modes leave the three cores available, but we should integrate ownership into the existing scheduler.

### Can three A520s actually keep up?

At 450 input tok/s, three 1.8 GHz cores provide approximately:

\[
\frac{3\times1.8\times10^9}{450}
=12\text{ million aggregate core cycles per input token}
\]

That is a meaningful budget for:

- Token and statement bookkeeping.
- Hash-based indexing.
- Sparse lexical scoring.
- Batched disk writes.
- Low-dimensional similarity calculations.
- Background compaction.

It is a poor fit for brute-force exact global clustering at every token.

For example, comparing one new E2B key against 1,024 candidates across three 512-dimensional global owners requires approximately:

\[
3\times1024\times512=1.57\text{ million dimensions}
\]

At 450 tok/s, this is about 708 million dimension comparisons per second, before implementing topic protection or other merge terms.

Recomputing every possible pair after each insertion would be much more expensive.

Use cheap candidate generation, block-level maintenance and bounded queues. Avoid any algorithm that requires an exhaustive all-pairs search in the decode critical path.

## 8.3 Disk recall design

For an open-source first implementation, I would use:

- An append-only session record store.
- SQLite FTS5 or a compact inverted index.
- Explicit source, timestamp, role and version fields.
- Sparse lexical matching and exact identifier lookup.
- Links between superseded records.
- A capped RAM index and disk quota.
- Asynchronous writes and batched checkpoints.

For coding agents, records should include:

- User constraints.
- Decisions and rationale.
- File paths and symbols.
- Tool outputs.
- Test failures.
- Relevant code excerpts.
- Commit identifiers.
- Current versus superseded implementation decisions.

One advantage over the paper's approach is that coding-agent inputs naturally contain structured signals that can guide memory admission without running an additional language model.

The system must also distinguish trusted instructions from retrieved tool output and stale historical content. Recalling arbitrary historical KV into a privileged position can otherwise make instruction provenance difficult to enforce.

## 8.4 The critical TriPi advantage and the critical conflict

TriPi's KV-only prefill is unusually useful for recall reconstruction.

`tripi/engine.py:2863–2898` already executes only the necessary layers to populate KV for prefix tokens:

```python
self.forward(
    ch + [ch[-1]] * (cm - a),
    pos0 + c0,
    head=False,
    end_layer=kv_end,
    kv_stop_last=ksl,
)
```

This means we can potentially reconstruct historical KV without executing all 35 layers or computing the full vocabulary head.

That is a substantial advantage.

However, **SGF uses model surprisal for record admission**.

True token surprisal requires the model's predicted probability for the observed token. TriPi's fast KV-only prefill intentionally skips the later layers and vocabulary head needed to calculate that probability.

A literal implementation of that gate would undermine one of TriPi's biggest prefill optimizations.

My recommendation is to preserve KV-only prefill and use independent memory admission signals:

- Rare identifiers.
- Numbers and dates.
- User decisions.
- Structural boundaries.
- Changes to previously stored values.
- Selective sampling of model confidence where useful.
- Cheap hidden-state novelty measures, if justified by experiments.

Do not compute full-vocabulary logits for every historical token merely to decide whether to remember it.

## 8.5 Recall latency is a real bottleneck

Even if disk retrieval is effectively free, reconstructed historical KV consumes prefill time.

At 450–550 tok/s, the approximate reconstruction cost is:

| Total tokens re-prefilled | Added compute time |
|---:|---:|
| 64 | 116–142 ms |
| 128 | 233–284 ms |
| 256 | 465–569 ms |
| 512 | 0.93–1.14 s |
| 1,024 | 1.86–2.28 s |

These totals must include the required preceding context and system content, unless those are reused.

Compare that against TriPi's existing warm prefix performance:

- 256-token warm TTFT: 76–125 ms.
- 4K warm TTFT: 116–343 ms.
- 32K warm TTFT: 1.148 seconds.

An unconditional 256-token recall operation could make short, warm agent turns several times slower.

The A520s can prepare candidates and retrieve text. They cannot independently provide free E2B reconstruction while the NPU executes the main model.

Recall should therefore be:

- Conditional.
- Budgeted.
- Cached when appropriate.
- Prefetched during tool execution when possible.
- Measured separately from decode throughput.

---

# 9. Concrete changes required in TriPi

## `tripi/engine.py`

Required changes:

- Separate true session position from physical cache length.
- Introduce bounded global allocations.
- Preserve the existing local rings.
- Manage independently versioned recalled and historical regions.
- Add commit and rollback semantics.
- Route according to physical attention length.

The current implementation assumes:

```python
assert pos + m <= self.tmax
```

Source: `tripi/engine.py:2606`.

It also writes positions and tree metadata through `self.posb`, and maintains historical token lists for prefix matching.

A million-token session cannot remain genuinely bounded if `_prefix_ids`, `committed_kv_ids`, RoPE tables and historical draft state continue growing indefinitely.

We need separate counters for:

```text
logical_position
physical_kv_length
rope_position
committed_position
memory_epoch
```

Prefix-cache validation must include the memory epoch and active recalled content. Matching token IDs alone is insufficient once the historical representation changes.

## `tripi/npu_kernels.py`

The existing FP16 writer at `:441–465` does this:

```c
int kv_pos = pos0 + t;
int rope_pos = pos0 + (tree ? (idx[2 + t] >> 16) : t);
```

Keys are normalized, rotated and written directly into the cache.

The attention reader at `:920–943` similarly derives its scan length and rotary position from the current position.

We need to separate these concepts.

Proposed implementation:

1. Maintain a compact, contiguous physical historical KV buffer.
2. Store unrotated source keys for entries that may move.
3. Rebuild rotated historical keys in batches.
4. Execute attention against contiguous prepared rows.
5. Keep the exact recent window on the existing fast path.
6. Add optional historical-entry bias before online softmax if a merging design is justified.

Preserve:

```text
TRIPI_ATTN_FAST_HIST
TRIPI_ATTN_ALT_KV
```

The historical fast path and alternating DMA pipeline are too valuable to sacrifice for pointer-heavy per-entry retrieval inside the NPU kernel.

The corresponding CT and INT8 variants at `:1005`, `:1088`, `:2513` and `:2567` would eventually need equivalent support.

I would implement FP16 first.

## `csrc/tripi_cix.c`

There is already a useful primitive:

```c
tripi_kv_compact_f16(...)
```

Source: `csrc/tripi_cix.c:46–80`.

It performs cache-line invalidation, ordered copying, data-cache cleaning and synchronization for speculative tree compaction.

That provides a practical pattern for safely managing CPU modifications to NPU-visible DDR.

I would introduce a separate bounded-memory worker subsystem with:

- A bounded producer-consumer queue.
- Immutable snapshots of committed rows.
- Double-buffered historical state.
- Explicit publication barriers.
- Generation counters.
- Backpressure and fallback handling.

The background workers must never update a KV buffer while the NPU is consuming it.

## `csrc/tripi_v2.c`

The main integration points are:

| Location | Current behavior |
|---|---|
| `:1232` | `v2_attn_task`, CPU attention over historical KV |
| `:1711–1759` | MoE KV and recurrent state allocation |
| `:1810–1818` | KV import/export helpers |
| `:2671–2688` | RoPE application and FP16 cache writes |
| `:3121–3142` | Parallel heterogeneous KV preparation |
| `:3195–3202` | Heterogeneous attention dispatch |

The CPU attention implementation makes it easier to prototype segmented historical attention and alternate positional mappings.

One architectural obstacle is:

```c
static V2Moe M;
```

The current runtime uses global model execution state.

A second independent recall context sharing weights will require separating immutable model weights from per-session state, or providing explicit save/restore of isolated scratch and recurrent state.

This is especially important for Qwen3.5.

---

# 10. DSpark and prefix caching are the hardest integration risks

TriPi already has an advanced speculative execution pipeline. Bounded memory must work with it.

## 10.1 Never compress speculative tokens prematurely

The engine executes branches containing unaccepted tokens and later compacts the accepted path.

Only committed tokens may enter:

- Historical compression.
- Persistent records.
- Topic statistics.
- Retrieval indices.
- Permanent position advancement.

Otherwise, rejected speculative branches contaminate future generations.

The correct sequence is:

```text
Snapshot bounded state
        ↓
Draft speculative tree
        ↓
Verify candidate rows
        ↓
Compact accepted path
        ↓
Commit accepted tokens
        ↓
Schedule historical maintenance
```

The existing commit sequence around `tripi/engine.py:2449–2463` is the natural insertion point.

## 10.2 Draft and target model disagreement

Some draft paths read target KV directly, including L13 local and L14 global caches. Other paths use separate auxiliary state.

Changing the target's historical attention can change speculative acceptance even when raw verification becomes much faster.

We must measure:

- Accepted tokens per verification.
- Draft latency.
- Verification latency.
- Router geometry selection.
- Greedy target parity against nonspeculative bounded execution.
- Task completion quality.

## 10.3 Do not destroy warm prefix reuse

The existing prefix cache already achieves spectacular improvements on repeated conversations.

A bounded design should retain stable committed history across turns and reconstruct only the changed state.

If every recall operation forces an entire multi-thousand-token prefix to be rebuilt, the implementation has failed one of TriPi's most important use cases.

---

# 11. Clean-room and patent considerations

We can design an independent implementation using publicly documented concepts:

- Sliding-window caches.
- Attention sinks.
- Fixed-budget retention.
- Blockwise compression.
- Pre-RoPE key storage.
- Position rebasing.
- Sparse lexical retrieval.
- Episodic text storage.
- KV reconstruction.

The SGF paper itself cites earlier work covering many of these components, including AsymKV, KVSlimmer, ReAttention, InfLLM and EM-LLM.

I would keep the first TriPi design clearly independent:

| Component | Proposed TriPi approach |
|---|---|
| Historical compression | Blockwise retention and independently designed summarization |
| Selection | Explicit bounded scoring with published parameters |
| Position management | Independent local-coordinate rebasing |
| External memory | Versioned text records with lexical search |
| Admission | Structured agent events and inexpensive novelty heuristics |
| Recall | Compare prompt insertion and isolated KV reconstruction |
| Evaluation | Public ablations and reproducible benchmarks |

The paper's patent-pending declaration deserves attention. Independent implementation alone cannot establish freedom to operate. We would need to examine the actual patent claims when available before making a legal assessment.

There is no need to depend on SemGrav's private implementation, NDA access or withheld configuration to begin useful research.

---

# 12. Recommended implementation roadmap

## Phase 1: Establish the performance ceiling

Implement an experimental bounded exact window:

- Preserve the system prefix.
- Retain 2K or 4K recent global KV.
- Maintain existing local rings.
- Rebase positions consistently.
- Disable semantic merging and disk recall.
- Benchmark ordinary decode first.

This establishes the physically achievable speedup independently of memory quality.

Expected experimental targets:

| Benchmark | Current | Initial target |
|---|---:|---:|
| 256t prefill | 756 tok/s | No regression |
| 4K prefill | 454 tok/s | No regression in exact mode |
| 32K cold prefill | 138.4 tok/s | 320–450 tok/s |
| 32K plain decode | 13.4 tok/s | 24–28 tok/s |
| 32K FP16 target KV | 198.75 MiB | 19–31 MiB plus metadata |

## Phase 2: Add persistent recall

Implement the A520 workers and indexed session store.

Compare:

1. Full KV.
2. Bounded window only.
3. Bounded window plus retrieved prompt text.
4. Bounded window plus reconstructed KV.

This directly answers one of the largest unanswered questions in the paper.

## Phase 3: Add historical KV compression

Experiment with independently designed approaches:

- Retention based on attention statistics.
- Adjacent block merging.
- Similarity-based historical representatives.
- Pre-RoPE centroid storage.
- Mass-adjusted attention.

Require each additional mechanism to justify its latency and quality cost.

## Phase 4: Restore full speculative execution

Integrate:

- DSpark transactional commit.
- Draft state rebasing.
- Memory-aware prefix caching.
- Physical-length router calibration.
- INT8 KV.
- Warm multi-turn execution.

## Phase 5: Extend to v2 MoE models

My priority order:

1. **Gemma 4 E2B** for the smallest experimental surface.
2. **LFM2-8B-A1B** for hybrid CPU attention.
3. **Qwen3-30B-A3B** for the largest absolute memory savings.
4. **Qwen3.5-35B-A3B** for long-running hybrid recurrent agents.

## Required evaluation

Beyond RULER, I would include:

- Fresh random seeds.
- LongMemEval and LoCoMo.
- Repository-scale code navigation.
- Multi-file refactoring tasks.
- Superseded requirements and stale facts.
- Exact identifier and error-message retrieval.
- Long tool-output histories.
- Multi-hop dependencies.
- Long-running conversations with delayed factual checks.

Performance measurements should include cold TTFT, warm TTFT, steady decode, retrieval latency, write latency, p95 turn latency, RAM, disk growth, background CPU utilization and speculative acceptance.

The existing `bench/long_ctx_agent_bench.py`, `bench/long_ctx_eval.py`, `bench/prefix_cache_bench.py`, `bench/spec_32k_eval.py` and `bench/tripi_v2_scoreboard.py` provide good starting points.

---

# Final verdict

### Is SGF the missing piece for 100–150 tok/s short-context Gemma decode?

**No.**

At 256 tokens, historical attention is already a tiny fraction of TriPi's execution time. Weight bandwidth, speculative acceptance and verification efficiency remain the dominant opportunities.

### Is it a missing architectural capability for long-context TriPi agents?

**Yes.**

The combination of three global KV owners, existing local rings, KV-only prefill, direct NPU DDR access, native cache compaction and three available efficiency cores makes the CIX P1 an unusually attractive platform for this work.

The realistic opportunity is:

| Capability | Current TriPi | Bounded-context research target |
|---|---:|---:|
| Gemma 32K cold prefill | 138.4 tok/s | 320–450 tok/s |
| Gemma 32K plain decode | 13.4 tok/s | 24–28 tok/s |
| Gemma 32K speculative decode | 12.93 tok/s | 40–55 tok/s, conditional |
| Gemma 1M FP16 KV | ~6 GiB theoretical | ~19–31 MiB plus metadata |
| Qwen3-30B 1M FP16 KV | 96 GiB theoretical | 192–384 MiB plus metadata |
| Persistent agent history | Context-limited | Potentially millions of tokens with approximate recall |

The most important engineering insight is that **we do not need to reproduce Semantic Gravity Fields to capture its primary systems benefit**.

Build bounded attention first. Measure the speed ceiling. Add inexpensive persistent recall. Then determine experimentally whether semantic KV merging delivers enough additional quality to justify its complexity.

That path preserves TriPi's existing short-context performance while opening a credible route toward million-token, locally executed agents on the Orange Pi 6 Plus.

---

## Part 2: NVIDIA SoloSpec (`NVlabs/SoloSpec`, `@plotarmordev`)

# SoloSpec × TriPi CIX P1: Architecture and silicon-fit audit

I read the full 27-page extracted SoloSpec paper, including its appendices and ablations, both supplied configuration files, and inspected the requested TriPi implementation files. I also checked the v2 MoE model implementations and benchmark snapshots.

## Executive verdict

**Keep DSpark for Gemma 4 E2B. Pursue SoloSpec-style self-speculation for the large MoEs. Port the acceptance and tree improvements independently to both.**

The most important finding is that TriPi has already independently implemented several of the architectural ideas that make SoloSpec successful. Your existing DSpark engine is a much stronger starting point than the standard speculative decoding baselines in NVIDIA's paper.

| SoloSpec innovation | Fit for Gemma 4 E2B | Fit for large MoEs | Training required |
|---|---|---|---|
| Full-body two-pass LoRA drafting | Poor | Promising | Yes |
| One-pass verify + draft | Potentially excellent | Very high potential | Preferably dedicated LoRA |
| Prediction carry | Good experiment | High | Optional experiment, recommended for full benefit |
| Expected-accepted-length objective | High for future drafter training | High | Yes |
| LiteTree learned rescoring | Good, partially implemented already | High | Small scorer only |
| Block-shared expert routing | N/A | **Excellent** | No for experimentation |
| Draft-only layer skipping | Good for a future self-drafter | **Excellent** | Recommended |
| Draft-only lower precision | Already partly exploited | Good | No |
| Sparse draft attention | Moderate | Good at long context | No |

My assessment of the achievable outcomes is:

- **Gemma 4 E2B:** Improving the existing DSpark stack is the highest-return near-term direction. A full second pass through E2B is unlikely to justify replacing a 3.89 ms drafter.
- **Large MoEs:** SoloSpec supplies a credible architecture for introducing speculative decoding without training a separate billion-parameter drafter for every model.
- **2× MoE decoding:** A worthwhile engineering target, contingent on controlling verification cost.
- **3× MoE decoding:** A stretch target requiring unusually good acceptance, expert locality, or a highly successful one-pass implementation. NVIDIA's own MoE results do not establish this as generally achievable.

The distinction between draft expert traffic and **verification expert traffic** is absolutely critical on the P1.

---

# 1. How SoloSpec actually achieves 3.65×–3.73×

## 1.1 Where the headline numbers come from

The paper's highest average speedups come from **trained one-pass adapters on DGX Spark**, particularly for large dense models.

From Appendix C, Table 6, at temperature 1:

| Model | Best relevant external drafter | Two-pass SoloSpec | One-pass SoloSpec |
|---|---:|---:|---:|
| Qwen3.8-27B | 2.90× DFlash2 | 3.32× | **3.65×** |
| Gemma-4-31B | 2.39× DFlash | 2.72× | **3.73×** |
| Qwen3.6-35B-A3B | 1.39× MTP | **1.52×** | Not evaluated with dedicated adapter |
| Gemma-4-26B-A4B | 1.28× DFlash | **1.69×** | Not evaluated with dedicated adapter |
| Nemotron-3.5-Lightning | 1.13× DSpark | **1.38×** | Not evaluated |
| DiffusionGemma-26B | 1.39× native lossy diffusion | **1.86×** | Not evaluated |

For Gemma-4-31B, relative to DFlash:

\[
\frac{3.73}{2.39}=\boxed{1.56\times}
\]

Relative to its fastest released exact alternative, MTP at 2.47×, the improvement is approximately 1.51×.

These are batch-one decode measurements excluding prefill. DGX Spark's geometric mean covers 16K, 32K and 128K workloads. The main sampling configuration is temperature 1, top-k 20, top-p 0.95.

**The headline speedup is the result of both better proposals and cheaper block execution.**

### The fundamental performance equation

Let:

- \(T_1\) be ordinary autoregressive latency per token.
- \(T_D\) be draft latency.
- \(T_V\) be verification latency.
- \(T_O\) be scheduling, sampling and commit overhead.
- \(A\) be mean committed tokens per iteration, including the bonus token.

Then:

\[
\boxed{
S=\frac{A\,T_1}{T_D+T_V+T_O}
}
\]

Equivalently, expressing costs in equivalent AR steps:

\[
S=\frac{A}{c_D+c_V+c_O}
\]

This is SoloSpec Equation 6, extended to expose overhead.

NVIDIA reports that SoloSpec accepts **1.3–2.3× as many tokens per verification** as the fastest released external drafter.

It can afford a more expensive draft because it commits substantially more tokens. One-pass then attacks the cost of producing those proposals.

---

## 1.2 Attention-only LoRA self-drafting

SoloSpec turns the frozen target model into a block-diffusion drafter using a relatively small set of trainable low-rank projections.

For an original weight matrix \(W\):

\[
W_D=W+\frac{\alpha}{r}BA
\]

Where:

- \(W\) remains frozen.
- \(A\) and \(B\) are trained low-rank matrices.
- \(r\) is the LoRA rank.
- \(\alpha/r\) controls the update scale.

The same underlying model operates in two modes.

```text
                   COMMITTED PREFIX KV
                           │
             ┌─────────────┴─────────────┐
             │                           │
         DRAFT MODE                  VERIFY MODE
         LoRA enabled                LoRA disabled
         Bidirectional               Causal / ancestry
             │                           │
       [P M M M M M M M]           [P a b c d e f g]
             │                           │
       Parallel predictions          Exact target logits
             │                           │
             └──────────► Commit ◄───────┘
```

`P` is the pending token from the previous iteration. `M` represents a mask token or carried soft embedding.

For a block of width 8, one draft pass proposes seven future tokens simultaneously.

### Why adapt attention?

The pretrained model already contains its language knowledge, reasoning ability and expert specializations.

The adapter teaches it how to use those capabilities when future positions are unknown and the current block is processed bidirectionally.

The paper adapts different projections depending on the architecture.

| Target | Adapted projections |
|---|---|
| Gemma 4 | Q, K, V, O |
| Qwen3.8 two-pass | Attention O and GDN output |
| Qwen3.6 MoE | Q, K, V, O and all GDN projections |
| Nemotron-3.5 | Q, K, V, O and Mamba input/output |
| Inkling-2-Mini | Seven attention-related projections |

The experts, routers, normal MLPs, token embeddings and LM head remain frozen.

For hybrid architectures, the phrase *attention-only LoRA* therefore includes appropriate recurrent-layer projections.

### The KV cache advantage

Both modes consume the target's committed prefix cache.

The two-pass drafter temporarily writes its speculative KV into slots that the verifier subsequently overwrites. It does not maintain another context-length-dependent KV cache.

For hybrid models, drafting must also leave the committed recurrent state untouched.

This is particularly valuable on a 32 GB unified-memory machine.

### What your supplied adapter actually contains

The supplied `solospec_adapter_config.json` specifies:

```json
{
  "base_model_name_or_path": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
  "r": 512,
  "lora_alpha": 1024,
  "lora_dropout": 0.0,
  "bias": "none"
}
```

The target module expression selects:

```text
q_proj
k_proj
v_proj
o_proj
in_proj
out_proj
```

under the model's mixer layers.

This is a Nemotron-specific attention plus Mamba adapter, with an update scale of 2.

The paper reports training this adapter with approximately 293M parameters and compressing it through SVD to rank 256 and approximately 146M served parameters.

**This adapter cannot be directly loaded onto Gemma E2B, Qwen3, Qwen3.5, SmallThinker or LFM2.** Those targets have different weights and projection structures.

The supplied JSON files describe the configuration. They do not contain the learned adapter or LiteTree weights.

### Train wide, serve narrow

One particularly useful result is that training at rank 512 and compressing through SVD outperforms training directly at the deployment rank.

On the Qwen3.5-9B ablation:

- Direct rank-32 training improved accepted length by 3.5% against the reference.
- Rank-512 training compressed to rank 32 improved it by 10.5%.
- Adapting all attention and GDN projections improved acceptance by 9.6% at rank 128.

For TriPi, this suggests training generously off-device and aggressively compressing the serving adapter.

---

# 2. Prediction carry: recycling rejected computation

This is one of the most interesting portable ideas.

Ordinary speculative decoding discards the rejected suffix after the first mismatch.

Suppose the drafter produces:

```text
Pending: The

Draft:   cat  is  sitting  on  a  wooden  chair
Verify:  cat  is  sleeping ...
```

The verifier computed distributions for every row, including rows beyond the rejection.

Some of those predictions remain informative despite being conditioned on an incorrect speculative prefix.

SoloSpec retains those distributions.

## 2.1 How `carry_top_k` works

Your configuration contains:

```json
"carry_top_k": 8
```

For each usable rejected row, SoloSpec:

1. Extracts the verifier's top-eight token probabilities.
2. Renormalizes those probabilities.
3. Looks up their token embeddings.
4. Computes a weighted embedding mixture.
5. Shifts the carried rows by the committed length.
6. Uses mask embeddings for positions without carry information.

Mathematically:

\[
\tilde{x}_j=
\sum_{v\in\operatorname{TopK}(p_{a+j})}
\pi_{a+j}(v)E[v]
\]

where \(a\) is the committed length and \(\pi\) is the renormalized distribution.

The next drafting canvas becomes something like:

```text
[sleeping] [soft prediction] [soft prediction] [MASK] [MASK] ...
```

This lets the next bidirectional pass refine a partially predicted continuation.

### Why soft predictions matter

A hard rejected token represents a potentially misleading commitment.

A soft mixture retains uncertainty. Nearby plausible words can coexist in the embedding, allowing the model to revise them against the corrected prefix.

The paper reports:

| Carry strategy | Result |
|---|---|
| No carry | Reference |
| Drafter's own distributions | Roughly half the verifier-carry improvement |
| Verifier soft top-k | **2–4% higher accepted length** |
| Verifier top-8 training ablation | +3.3% accepted length |

The 12% carry improvement shown in Figure 11a is a particular Qwen coding serving configuration. The broader ablations support a more conservative expectation.

## 2.2 How this maps onto TriPi

TriPi already carries verifier-derived auxiliary hidden states into DSpark.

In `tripi/engine.py:2425`, the accepted tree path is selected and its hidden states appended through:

```python
pending_aux_list.append(self.aux_hidden_rows(m_ver, path))
```

For linear verification:

```python
pending_aux_list.append(self.aux_hidden(m_ver, a))
```

The rejected suffix is discarded.

Meanwhile, [csrc/tripi_dflash2.inc](../csrc/tripi_dflash2.inc) initializes future draft positions from the fixed mask embedding:

```c
for (int b = 1; b < B; b++)
    memcpy(DF.x_buf + (size_t)b * H,
           DF.emb_mask, (size_t)H * 4);
```

That is an obvious experimental insertion point for prediction carry.

### The cheap version I would try first

Avoid immediately implementing full heterogeneous verifier top-8 extraction.

Test these progressively:

| Experiment | Additional work | Training |
|---|---|---|
| Reuse rejected verifier argmax as candidate hints | Very small | None |
| Reuse DSpark's own top-k candidates | Small | None |
| Blend rejected token embeddings with mask embeddings | Small | None for experiment |
| Extract full verifier top-8 and construct soft embeddings | Moderate | Recommended |
| Retrain DSpark with carry-aware inputs | Larger | Yes |

A simple experimental blend is:

\[
x_j=(1-\beta)E_{\text{mask}}
+\beta\sum_v\pi_j(v)E[v]
\]

Sweep \(\beta\) from zero upward to determine whether the existing checkpoint tolerates the input distribution change.

For tree verification, carry alignment must follow the selected path and an explicitly chosen continuation. Physical tree row order does not correspond directly to sequence position.

### P1-specific cost

For E2B, with \(H=1536\), seven positions and eight candidates:

\[
7\times8\times1536\times2
=172,032\text{ bytes}
\]

That is only 168 KiB of FP16 embedding reads.

The expensive part is extracting the global verifier top-k from the split 262,144-token LM head.

TriPi currently optimizes away most of that output through local argmax reductions.

The right implementation is local top-k reduction on each device followed by a small CPU merge. Materializing the full vocabulary logits on the host would undermine the existing optimization.

---

# 3. Expected-accepted-length training objective

This is the most important training insight in the paper.

Standard distillation optimizes individual token predictions. Speculative decoding cares about how long a correctly predicted **prefix** survives.

If the first token is rejected, every perfect prediction following it has little immediate value.

## 3.1 Acceptance probability

Under classical rejection sampling:

\[
\alpha_j=1-\operatorname{TV}(p_j,q_j)
\]

Where:

\[
\operatorname{TV}(p,q)=
\frac12\sum_v|p(v)-q(v)|
\]

The probability of reaching position \(j\) is characterized by the cumulative product of preceding acceptance probabilities.

The expected number of accepted draft tokens is:

\[
E[L]=
\sum_{j=1}^{B-1}
\prod_{k=1}^{j}\alpha_k
\]

Including the guaranteed correction or bonus token:

\[
E[A]=1+E[L]
\]

### Why this changes the optimization

Consider four draft positions.

| Drafter | Conditional acceptance probabilities | Expected committed tokens |
|---|---|---:|
| A | 0.99, 0.95, 0.80, 0.60 | 4.13 |
| B | 0.60, 0.80, 0.95, 0.99 | 2.99 |

Both have the same arithmetic mean acceptance probability.

Drafter A produces approximately 38% more committed tokens because its strongest predictions come first.

## 3.2 SoloSpec's loss

The original recipe combines TV loss with teacher argmax cross-entropy.

\[
\mathcal L=
\sum_{j\in\mathcal A}
e^{-\gamma j}
\left[
2.7\,\operatorname{TV}(p_j,q_j)
+0.3\,\operatorname{CE}(p_j,q_j)
\right]
\]

Here, \(\mathcal A\) contains:

- The accepted prefix.
- The first rejected position.

The rejected tail is excluded.

The improved expected-length loss is:

\[
\boxed{
\mathcal L_{EL}
=
1-\frac{1}{|\mathcal A|}
\sum_{j\in\mathcal A}
\prod_{\substack{k\in\mathcal A\\k\le j}}
(1-\operatorname{TV}(p_k,q_k))
}
\]

It replaces the TV component using the same 2.7 coefficient. Cross-entropy remains, with optional position decay.

The effect is to prioritize positions that are likely to be reached and whose acceptance exposes additional useful predictions.

This is a training surrogate derived from rejection sampling. The exact served tree sample-and-match objective differs, but the surrogate still proved useful.

### Paper ablations

| Training change | Accepted-length effect |
|---|---:|
| CE only | −5.4% |
| TV only | −5.1% |
| EL + CE, full recipe | **+2.9%** |
| KL-based alternatives | −3.4% to −9.6% |
| Supervise rejected suffix | **−27.8%** |
| Reasoning traces, thinking enabled | +3.5% |
| Greedy teacher rollouts | +2.5% |

The rejected-tail result is especially instructive. The suffix is useful as **input information** for the next draft, while being harmful as direct supervision for the current drafter.

## 3.3 TriPi has independently implemented the inference equivalent

Look at `tripi/engine.py:2396`:

```python
cum = 1.0
etok = [1.0]

for p in probs:
    pc = max(1e-4, min(1.0, float(p)))
    cum *= pc
    etok.append(etok[-1] + cum)
```

And for trees:

```python
e_m = 1.0 + sum(probs_t[1:gm])
t_m = ema_draft + _get_ver(pos, gm)
rate = e_m / max(1e-6, t_m)
```

This is conceptually the same expected-prefix-survival calculation, already incorporated into a hardware-aware throughput optimizer.

SoloSpec optimizes it during training. TriPi optimizes it during scheduling.

**Combining both is an excellent future training direction.**

For a P1-specific drafter, I would additionally evaluate an objective approximating:

\[
\max_\phi
\frac{E[A_\phi]}
{T_D(\phi)+T_V(M,\text{context},U)}
\]

where \(U\) estimates expert traffic for MoE verification.

---

# 4. LiteTree: how much is genuinely new for TriPi?

## 4.1 The problem LiteTree solves

Parallel diffusion drafting produces one marginal distribution per future position.

Suppose the first two distributions contain:

```text
Position 1: sat, is, ran
Position 2: on, a, down
```

The correct ranking at position two depends strongly on position one.

```text
sat → on
is  → a
ran → down
```

A tree built purely from independent marginal distributions cannot properly capture that dependency.

LiteTree learns a compact parent-conditioned correction.

## 4.2 The learned scoring function

For draft depth \(j\), parent candidate \(s\) and child \(c\):

\[
S_j(c|s)=
\log\operatorname{softmax}_c
\left[
\tau_{j,s}\ell_{j,c}
+b_{j,s,c}
+m_j(x_s,c)
\right]
\]

The three terms are:

1. **Learned temperature** to recalibrate the original draft logits.
2. **MLP bias** conditioned on neighboring draft distributions, depth, parent rank and hidden features.
3. **Bilinear embedding match** between the parent and candidate, modulated by the draft hidden state.

From Appendix A.2:

| Component | Configuration |
|---|---|
| Candidate count | Usually 20 |
| MLP | One hidden layer, width 512 |
| Hidden-state projection | 32 dimensions |
| Bilinear match | Rank 512 |
| Head size | Approximately 2.5–8.7M parameters |
| Logged training steps | 131K–400K |
| Training duration | 8–20 minutes on one GPU, after log collection |

The tree expands best-first using cumulative path log-probability.

Training supervises every served verifier node, weighted by its probability of being reached.

An extra output class represents verifier probability mass outside the candidate set.

## 4.3 The sampling hedge

This is a particularly clever zero-additional-training component.

The verifier uses Gumbel sampling:

\[
x=\arg\max_v[\log p(v)+G_v]
\]

The random noise is keyed by request seed, position and token.

The drafter can calculate the same noise before verification and bias its candidate selection toward tokens that are likely to win the upcoming verifier sample.

The hedged proposal distribution is:

\[
\pi'=(1-w)\pi+
w\,\operatorname{softmax}(\log\pi+G)
\]

The paper commonly uses \(w=0.5\).

Your supplied configuration instead specifies:

```json
{
  "litetree_enabled": true,
  "litetree_num_drafts": 7,
  "litetree_num_candidates": 20,
  "litetree_bigram_entries_per_token": 8,
  "litetree_nucleus_top_p": 0.95,
  "litetree_sampled_token_weight": 0.7
}
```

This is an important distinction between the supplied runtime configuration and the paper's standard experimental settings.

The hedge changes which candidates receive verification budget. The final sampling decision still comes from the target.

It requires sample-and-match and consistently keyed randomness. It should not be combined blindly with a rejection sampler that assumes independent proposal randomness.

For TriPi's current greedy path, this hedge offers no direct benefit.

## 4.4 The important discovery in TriPi

**TriPi already has a close architectural relative of LiteTree.**

In `tripi/dflash2.py:375`, DSpark loads:

```text
markov_w1.weight
markov_w2.weight
ConfidenceHead
32K draft-to-target vocabulary mapping
```

In [csrc/tripi_dflash2.inc](../csrc/tripi_dflash2.inc#L1744), TriPi constructs a best-first speculative tree using parent-conditioned Markov logits.

Around [line 1853](../csrc/tripi_dflash2.inc#L1853), the engine additionally computes:

```c
float cf = df_dspark_conf(bi, DF.out_toks[exp_n]);
```

It then applies a calibrated logistic model using features including:

- Confidence logit.
- Top-1 versus top-2 margin.
- Tree depth.
- Whether the parent is a side branch.
- Parent confidence.
- Candidate logit gap and rank.

You also already have an offline calibration harness:

`bench/dspark_tree_cal.py`

| Capability | TriPi DSpark | SoloSpec LiteTree |
|---|---|---|
| Parent-conditioned predictions | Yes | Yes |
| Learned confidence | Yes | Yes |
| Best-first expansion | Yes | Yes |
| Acceptance calibration | Yes | Yes |
| Ancestry-masked verification | Yes | Yes |
| Selected-path KV compaction | Yes | Yes |
| Hidden-modulated candidate embedding match | Partial architectural overlap | Yes |
| Reach-weighted distribution supervision | Limited | Yes |
| Shared-noise sampling hedge | No | Yes |
| Candidate width | Currently capped at 4 in C tree expansion | Usually 20 |

NVIDIA's LiteTree gains of 2–11% are measured against its own earlier tree construction. Applying those gains directly on top of TriPi's existing calibrated Markov tree would overestimate the likely improvement.

### What I would port

Extend the existing calibrated tree scorer with:

- Candidate log-probability information from adjacent depths.
- Parent and child embedding compatibility.
- A small projection of the current DSpark hidden state.
- Reach-weighted training on real verifier outcomes.
- Explicit missing-candidate probability.

Start with a compact 32–128-dimensional scorer.

A full 8.7M-parameter FP16 head would occupy 17.4 MB. At 48 GB/s, even one ideal weight stream costs about 0.36 ms, comparable to a large fraction of TriPi's existing 0.59 ms tree stage.

A smaller scorer is preferable unless the measured acceptance gain pays for that traffic.

---

# 5. Lossy drafting under exact verification

This is the central opportunity for edge inference.

The verifier defines the output distribution. The drafter can be aggressively approximated.

```text
Draft:
    lower precision
    fewer layers
    fewer experts
    sparse attention
    approximate predictions

Verify:
    original target weights
    original routing
    original causal dependencies
    original attention and state semantics
```

All approximations influence proposal quality and speed. The target remains responsible for the committed output.

## 5.1 Lower-precision draft weights

NVIDIA used NVFP4 draft copies while preserving higher-precision verifier weights.

Reported gains:

- Qwen3.8 FP8 verifier with NVFP4 draft copies gained approximately 12%.
- Nemotron-3.5 gained approximately 5% with lower-precision draft attention.
- Runtime LoRA application cost 0–3% compared with merged adapters on the tested GPUs.

The memory tradeoff matters.

For Qwen3.8, the full low-precision draft copy required approximately 13.6 GiB. The runtime adapter alone required only 0.19 GiB in the cited configuration.

For Nebmotron-3.5, Appendix D discloses that the RTX implementation actually loaded a second 20.1 GB draft copy alongside the 20.6 GB target.

That particular deployment strategy is unsuitable for the 32 GB Orange Pi.

### TriPi mapping

TriPi already has the appropriate building blocks:

- Q4_g128.
- Q4_g32.
- Q8.
- IQ2 and Q3 expert kernels.
- Existing experiments with ternary quantization.
- Separate draft head and body formats.

The architecture documentation records that aggressive Q2 ternary target quantization raised ordinary decode speed while reducing speculative throughput.

That motivates a better experiment: apply aggressive quantization exclusively to the drafting path and preserve the original target verifier.

There is less room to reduce precision on Qwen3.5's existing `UD-IQ2_XXS` expert weights. There, shared routing and draft depth reduction are more attractive.

---

## 5.2 Block-shared MoE expert routing

**This is the most silicon-relevant innovation in the entire paper for TriPi v2.**

### The problem

Suppose one token selects eight experts from 128.

One ordinary AR step reads eight expert sets per layer.

Eight independently routed draft rows may require dozens of different experts.

Even a perfectly optimized grouped GEMM still has to obtain the weights of those distinct experts.

NVIDIA measured the following for Gemma-4-26B:

| Routing mode | Distinct experts per layer |
|---|---:|
| Single AR token | 8 |
| 32-row native verification | 43 |
| Draft with per-token top-4 | 22 |

Nemotron and Qwen3.6 go further by selecting one shared set for the entire **draft block**.

### The actual algorithm

Let \(\rho_{i,e}\) be the router probability for expert \(e\) at draft row \(i\).

First, aggregate router probabilities across the block:

\[
s_e=
\frac{\sum_i\nu_i\rho_{i,e}}
{\sum_i\nu_i}
+b_e+\delta_e
\]

Then select:

\[
\mathcal S=\operatorname{TopK}_{K_e}(s)
\]

All draft rows use this same expert set.

Each row retains its individual mixture weights:

\[
\tilde{\rho}_{i,e}=
\frac{\rho_{i,e}^{\eta}}
{\sum_{e'\in\mathcal S}\rho_{i,e'}^{\eta}}
\]

NVIDIA uses \(\eta=0.8\).

The shared set reduces weight traffic. The row-specific gates preserve some specialization.

### Your downloaded configuration gives the exact policy

```json
"moe_routing": "shared",
"moe_top_k": 6,
"moe_shared_row_weights": [0, 10, 8, 7, 6, 5, 4, 3],
"moe_shared_reserved": [
  [1, 2],
  [0, 2],
  [2, 1],
  [3, 1]
],
"moe_shared_weight_power": 0.8
```

Interpretation:

| Row | Role | Pooling weight | Reserved experts |
|---:|---|---:|---:|
| 0 | Pending token | 0 | 2 |
| 1 | First draft | 10 | 2 |
| 2 | Second draft | 8 | 1 |
| 3 | Third draft | 7 | 1 |
| 4 | Fourth draft | 6 | 0 |
| 5 | Fifth draft | 5 | 0 |
| 6 | Sixth draft | 4 | 0 |
| 7 | Seventh draft | 3 | 0 |

The reservation policy protects the positions most important to accepted length.

Duplicate reserved experts are deduplicated, and the aggregate pool fills the remaining slots.

For six experts and eight draft rows, the entire draft layer can read the same number of unique expert weights as one AR step, while processing eight different activation rows.

NVIDIA measured approximately **17% net throughput improvement** for Nemotron. Reverting to per-token draft routing improved accepted length by approximately 3%, yet reduced throughput by 13–15%.

This illustrates exactly why optimizing acceptance alone is insufficient.

### Why TriPi is unusually well positioned

Inspect historical pre-`v2.0.0` `csrc/tripi_v2.c:1830`.

`v2_moe_route_task()` already:

1. Computes router logits.
2. Applies softmax or sigmoid.
3. Adds router bias for selection.
4. Extracts token-specific top-k experts.
5. Optionally normalizes their weights.

Then `tripi_v2_moe_run_experts_batch()` (pre-`v2.0.0` `csrc/tripi_v2.c:2337`) already groups tokens by expert using:

```c
int32_t counts[512] = {0};
int32_t exp_off[513];
```

It constructs per-expert token lists and runs grouped expert kernels.

**The major missing piece is the shared draft router. The underlying grouped execution machinery exists.**

A draft-only routing mode could:

```text
Compute normal router scores for every draft row
        ↓
Pool scores and reserve important experts
        ↓
Choose one shared expert set
        ↓
Generate per-row normalized gate weights
        ↓
Populate existing top_ids and top_wts arrays
        ↓
Reuse tripi_v2_moe_run_experts_batch()
```

One advantage on Cortex-A720 is the resulting dense row occupancy.

Instead of running dozens of expert operations with one or two assigned tokens, you can run six or eight expert operations with complete M=8 activation tiles.

That improves both memory utilization and i8mm efficiency.

---

## 5.3 Draft-only layer skipping

The supplied configuration lists:

```json
"skip_layers": [
  "model.layers.2",
  "model.layers.3",
  "model.layers.6",
  "model.layers.8",
  "model.layers.10",
  "model.layers.15",
  "model.layers.16",
  "model.layers.17",
  "model.layers.20",
  "model.layers.21",
  "model.layers.23",
  "model.layers.24"
]
```

That is twelve skipped layers.

An important qualification is that the paper does not provide a general ablation isolating this exact twelve-layer configuration. It should be treated as a supplied checkpoint-specific deployment policy.

The clearest directly measured example in the paper is Inkling-2-Mini.

Its ordinary execution visits 48 layers because its 12-layer core loops three times.

The draft executes the core only once:

- 48 layer visits become 24.
- Draft rows share eight experts.
- Drafting costs 2.5 ms.
- Verification and acceptance cost 11.5 ms.
- SoloSpec achieves 2.25× AR on RTX compared with DSpark's 1.80×.

### TriPi opportunity

For a 48-layer Qwen3-30B model, evaluate draft variants retaining:

| Draft layers | Fraction retained | Ideal reduction in layer-dependent work |
|---:|---:|---:|
| 48 | 100% | 0% |
| 36 | 75% | 25% |
| 32 | 67% | 33% |
| 24 | 50% | 50% |
| 16 | 33% | 67% |

These percentages describe layer-dependent work only. Embedding, LM head, adapters, scheduling and any remaining cache traffic still have to be paid.

The correct skip pattern should be chosen through sensitivity measurements and accepted-length evaluation.

For hybrid architectures, skipping recurrent layers requires a carefully defined draft state path.

### Gemma E2B has an interesting special case

TriPi already knows that:

- Layers 0–14 own KV.
- Layers 15–34 reuse earlier KV.
- The later layers include very expensive FFNs.

Your KV-only prefill optimization exploits this structure.

For a future E2B self-drafter, I would investigate a trained path that uses the KV-owning trunk plus a selected subset of the later shared-KV layers.

The existing KV-only prefill path itself cannot generate reliable draft logits. Its exactness applies to prefix cache construction, and it deliberately omits the computation needed for full target predictions.

---

## 5.4 Sparse draft attention

At long context, reading the full KV cache twice becomes prohibitively expensive.

SoloSpec's solution is to collect attention statistics during exact verification.

For each key tile, the verifier records its largest attention logit.

The subsequent draft attends only to:

- An initial sink tile.
- The highest-scoring historical tiles.
- The latest 2,048 tokens.

Typical configurations are:

\[
128\times32+2048=6144
\]

or:

\[
64\times64+2048=6144
\]

plus the sink tile.

| Context | Approximate historical draft attention retained |
|---:|---:|
| 8K | 75% |
| 16K | 37.5% |
| 32K | 18.75% |
| 128K | 4.69% |

NVIDIA reports 8–35% faster decoding at 128K, with accepted-length changes within 7%.

At 32K, the benefit was 5–10% for dense models and less than 2% for the four MoE targets.

### TriPi fit

Your architecture already contains sophisticated long-context attention optimizations:

- `TRIPI_ATTN_FAST_HIST`
- `TRIPI_ATTN_ALT_KV`
- INT8 KV.
- Context-bucketed geometry scheduling.

Adding verifier-side tile statistics and draft-only sparse gathers would make sense for a future self-drafter.

For the current DSpark model, the benefit is less certain because it has its own attention structure and sliding-window behavior. The attention statistics need to transfer usefully between the target and drafter.

The verifier must retain its original attention semantics.

---

# 6. ONE-PASS SoloSpec: the most ambitious opportunity

This is the part of the paper that most directly attacks the P1's memory bandwidth limitation.

## 6.1 Two-pass versus one-pass

Ordinary two-pass self-speculation does this:

```text
Iteration N

Read target weights → Draft block
Read target weights → Verify block
Commit

Iteration N+1

Read target weights → Draft block
Read target weights → Verify block
```

One-pass SoloSpec instead packs verification and drafting into different rows of a single forward traversal.

```text
Iteration N

┌──────────────────────────────────────────────┐
│          One traversal of model layers       │
│                                              │
│  P  V1 V2 V3 V4 V5 V6 V7 │ D1 D2 D3 ... D7  │
│  └──── Exact verification ─┘ └── Drafting ─┘ │
│          LoRA OFF              LoRA ON       │
└──────────────────────────────────────────────┘
                      │
            Commit verified prefix
                      │
          Retain next usable proposals
                      │
                  Repeat
```

The verifier rows process the current proposal.

The draft rows simultaneously refine and extend an unverified continuation.

The next iteration's draft is therefore produced before the current iteration's acceptance outcome is known.

## 6.2 Attention mask structure

For a simplified chain with three proposals, the attention mask can be represented as follows.

| Query ↓ / Key → | Prefix | P | V1 | V2 | V3 | D1 | D2 | D3 |
|---|---|---|---|---|---|---|---|---|
| P | ✓ | ✓ | | | | | | |
| V1 | ✓ | ✓ | ✓ | | | | | |
| V2 | ✓ | ✓ | ✓ | ✓ | | | | |
| V3 | ✓ | ✓ | ✓ | ✓ | ✓ | | | |
| D1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| D2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| D3 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

The exact verification rows never attend to draft rows.

Draft rows have broader access, including one another.

After verification, the engine retains the usable draft rows beyond the committed prefix.

## 6.3 Why it works

For conventional dense weights, a shared base GEMM can execute all rows together:

\[
Y_{\text{base}}=XW
\]

Then only draft rows receive the LoRA correction:

\[
Y_D\leftarrow Y_D+
\frac{\alpha}{r}(X_DA^T)B^T
\]

Verification rows retain their original outputs.

The same frozen FFN weights can be streamed across both row groups.

This is particularly attractive on a bandwidth-bound machine, provided widening the matrix does not push execution too far into the compute-bound regime.

### The measured tradeoff

NVIDIA explicitly reports that one-pass accepts fewer tokens per iteration.

It wins by reducing block cost to **44–77% of the two-pass block cost**.

From Table 1:

| Target | GPU | Two-pass | One-pass | Improvement |
|---|---|---:|---:|---:|
| Qwen3.8-27B | RTX PRO 6000 | 3.07× | 3.15× | 3% |
| Qwen3.8-27B | GB300 | 2.45× | 3.51× | **43%** |
| Qwen3.8-27B | DGX Spark | 3.32× | 3.65× | 10% |
| Gemma-4-31B | RTX PRO 6000 | 2.82× | 2.98× | 6% |
| Gemma-4-31B | GB300 | 3.26× | 3.50× | 7% |
| Gemma-4-31B | DGX Spark | 2.72× | 3.66× | **34%** |

The 3.66× figure here is from the matched comparison without LiteTree. Table 6 reports 3.73× for the final configuration.

### The checkpoint caveat

Appendix E.3 is essential.

Using a conventional two-pass adapter unchanged in the one-pass schedule produced:

- Approximately equal performance on Gemma-4-31B.
- 7–13% lower throughput on the Qwen targets.
- **27–28% lower throughput on the Gemma MoE targets.**

Training specifically for one-pass improved Gemma-4-31B by 15–21% over reusing the two-pass adapter under the same schedule.

So the one-pass schedule is technically usable with an existing two-pass checkpoint, but the major performance gains depend on learning to draft under uncertain, unverified context.

---

# 7. P1 silicon-fit audit: Gemma 4 E2B

## 7.1 Actual TriPi baseline

From [bench/iter200_milestone.json](../bench/iter200_milestone.json) and [docs/ARCHITECTURE.md](ARCHITECTURE.md):

| Metric | TriPi fast tier |
|---|---:|
| Plain decode | 30.55 tok/s |
| Plain latency | 32.73 ms |
| Packed NPU target weights | 1.18 GB |
| DSpark body | 2.23 ms |
| DSpark 32K LM head | 1.07 ms |
| Markov tree construction | 0.59 ms |
| **Total draft** | **3.89 ms** |
| Tree geometric mean, two workloads | 79.38 tok/s |
| Tree geometric mean, three workloads | 92.81 tok/s |
| Six workloads with PLD4 | 87.61 tok/s |
| Held-out four workloads | 59.93 tok/s |

The core benchmark results include:

| Workload | Throughput | Tokens per pass | Implied iteration time |
|---|---:|---:|---:|
| Fibonacci | 100.37 | 4.70 | 46.83 ms |
| Sky explanation | 62.78 | 2.75 | 43.80 ms |
| Math | 126.89 | 6.35 | 50.04 ms |

TriPi is already achieving roughly 2.6–3.0× ordinary decoding on its established short-context workload mixes.

Its external drafter costs:

\[
\frac{3.89}{32.73}=0.119
\]

Only **0.119 AR steps**.

That is extremely difficult for a full-model self-drafter to compete with.

## 7.2 The bandwidth arithmetic

The relevant P1 characteristics are:

| Resource | Performance |
|---|---:|
| LPDDR5 theoretical | 102.4 GB/s |
| Empirical simultaneous multi-master ceiling | 70.2 GB/s |
| Measured heterogeneous decode roofline | 47.7 GB/s |
| NPU Q8 streaming | Approximately 19 GB/s |
| Mali coherent reads | 46.8 GB/s |
| NPU global SRAM | 4 MiB |
| CPU | Eight Cortex-A720 with i8mm |

The NPU's 30 TOPS cannot remove the cost of streaming large weight matrices.

Using the 1.18 GB packed target footprint as a first-order full-stream estimate:

| Assumed effective BW | Ideal time to read 1.18 GB |
|---|---:|
| 102.4 GB/s | 11.52 ms |
| 70.2 GB/s | 16.81 ms |
| 47.7 GB/s | 24.74 ms |

These are indicative bandwidth calculations, not measured SoloSpec draft latencies. Actual traffic depends on the weights used, placement, replication, cache behavior and head execution.

Even the theoretical 102.4 GB/s estimate is almost three times the entire existing DSpark pass.

At the measured 47.7 GB/s roofline, a 3.89 ms draft budget permits approximately:

\[
47.7\times0.00389
=\boxed{185.6\text{ MB}}
\]

For a self-drafter to fit that budget, it would have to eliminate approximately 84% of the 1.18 GB stream, before accounting for additional compute or KV traffic.

**A conventional full-body two-pass SoloSpec implementation is a poor replacement for DSpark on E2B.**

## 7.3 How much more acceptance would it need?

Assume a representative 44 ms verification stage, close to TriPi's M=8 scheduling prior.

| Drafter | Draft time | Total iteration | AL needed for 90 tok/s | AL needed for 100 tok/s |
|---|---:|---:|---:|---:|
| Current DSpark | 3.89 ms | 47.89 ms | 4.31 | 4.79 |
| Optimistic self-drafter | 17 ms | 61 ms | 5.49 | 6.10 |
| Full-stream self-drafter | 25 ms | 69 ms | 6.21 | 6.90 |
| Near-AR self-drafter | 33 ms | 77 ms | 6.93 | 7.70 |

At M=8, the maximum committed length is eight.

A 33 ms self-drafter would need nearly perfect acceptance to sustain 100 tok/s.

That is an unattractive tradeoff, especially on general-language workloads where the current DSpark acceptance is substantially lower.

## 7.4 One-pass is more interesting

For E2B, one-pass avoids a separate full-weight traversal if the kernels successfully share base-weight reads.

But increased row width has a real cost.

TriPi's geometry timing priors (`tripi/engine.py:2267`) include approximately:

| Geometry | Short-context prior |
|---:|---:|
| M=1 | 33 ms |
| M=4 | 37 ms |
| M=8 | 44 ms |
| M=12 | 64.5 ms |

The measured full-35-layer M=48 body takes 144.67 ms even without the LM head.

This shows that TriPi's width-cost curve is far from perfectly flat.

A naive implementation packing eight verification rows and seven draft rows produces 15 physical rows. That sacrifices the highly optimized M=8 execution geometry.

### My preferred P1 one-pass geometries

| Physical rows | Verification rows | Draft rows | Purpose |
|---:|---:|---:|---|
| 8 | 4 | 4 | Initial bandwidth-sharing experiment |
| 8 | 5 | 3 | Favor exact verification |
| 12 | 6 | 6 | Balanced wider experiment |
| 12 | 8 | 4 | Preserve a useful verification tree |
| 16 | 8 | 8 | Only after dedicated kernel optimization |

These are proposed P1 experiments rather than configurations reported in the paper.

For an M=8 packed traversal costing 44 ms before additional adapter overhead:

- Four committed tokens yield 90.9 tok/s.
- Five yield 113.6 tok/s.
- Six yield 136.4 tok/s.

A four-row verifier is capped at four committed tokens, which means that configuration has little headroom against the current DSpark baseline. The wider verifier configurations are therefore particularly important.

The existing engine also caps its tree at 12 nodes and encodes ancestry masks in a 16-bit field. Both the packed-mask ABI and kernel logic would need consideration before scaling up.

### E2B recommendation

I would keep the current architecture and target:

1. Better conditional tree scoring.
2. Prediction-carry experiments.
3. Improved PLD and DSpark candidate integration.
4. Long-context adaptive drafting.
5. A separate one-pass research branch only when an appropriate trained adapter exists.

A reasonable engineering objective is a further **3–10% improvement** on the existing six-workload throughput, subject to benchmarking. That is a target, not a measured prediction.

---

# 8. Large MoEs: where SoloSpec becomes strategically important

The four model names were missing from your message. I identified them using `tripi/models/moe.py` and [bench/tripi_v2_results.json](../bench/tripi_v2_results.json).

## 8.1 Actual baseline and target throughput

| Model | Quantization | Measured AR | AR latency | 2× target | 3× target |
|---|---|---:|---:|---:|---:|
| Qwen3-30B-A3B | Q4_K_M | 17.84 | 56.05 ms | 35.68 | 53.52 |
| Qwen3.5-35B-A3B | UD-IQ2_XXS | 16.24 | 61.58 ms | 32.48 | 48.72 |
| SmallThinker-21B-A3B | Q3_K_S | 14.94 | 66.93 ms | 29.88 | 44.82 |
| LFM2-8B-A1B | Q4_K_M | 36.82 | 27.16 ms | 73.64 | 110.46 |

These are repository benchmark averages. The 2× and 3× columns are arithmetic targets.

The models differ substantially in their implementation requirements.

| Model | Structure | Main speculative challenge |
|---|---|---|
| Qwen3-30B | 48 layers, 128 experts, top-8 | Expert union and bandwidth |
| Qwen3.5-35B | 30 GDN + 10 attention, 256 experts, top-8 | Recurrent rollback plus expert traffic |
| SmallThinker-21B | 52 layers, pre-attention routing, ReLU MoE, SWA | Routing and Q3 execution |
| LFM2-8B | 18 ShortConv + 6 GQA, 22 MoE layers | Convolution-state rollback |

---

## 8.2 Quantifying the expert-union explosion

For \(E\) experts, \(k\) active experts per token and \(M\) independently routed rows, a useful reference estimate is:

\[
\boxed{
E[U]=E\left[1-\left(1-\frac{k}{E}\right)^M\right]
}
\]

This is an independent-uniform routing model. Real language-model routing can exhibit substantial correlation, specialization and concentration.

| Architecture | AR | M=4 | M=8 | M=16 | M=32 |
|---|---:|---:|---:|---:|---:|
| 128 experts, top-8 | 8 | 29.1 | 51.6 | 82.4 | 111.8 |
| 256 experts, top-8 | 8 | 30.5 | 57.4 | 102.0 | 163.3 |
| 128 experts, top-6 | 6 | 22.4 | 40.8 | 68.6 | 100.5 |
| Shared top-8 draft | 8 | 8 | 8 | 8 | 8 |
| Shared top-6 draft | 6 | 6 | 6 | 6 | 6 |

For Qwen3-30B at M=8:

\[
\frac{51.6}{8}=6.45
\]

Potentially 6.45× the expert weight traffic of a single AR step.

For Qwen3.5-35B at M=16:

\[
\frac{102}{8}=12.75
\]

The paper's actual Gemma MoE measurement of 43 experts at M=32 is much lower than the uniform estimate of 111.8, demonstrating why TriPi needs its own routing traces.

Nevertheless, even 43 versus eight represents 5.375× the AR expert-union count.

### What shared routing fixes

For a draft block with eight rows and eight shared experts:

\[
51.6\rightarrow8
\]

This represents an approximately **84.5% reduction in distinct draft expert weights** under the uniform Qwen3 example.

At 16 rows:

\[
82.4\rightarrow8
\]

Approximately 90.3% fewer distinct draft expert weights.

Those are potentially enormous savings on the draft side.

The verifier still needs its native expert set.

---

## 8.3 The critical limitation: verification remains expensive

This is the most important qualification to the proposed 2–3× MoE acceleration.

**Applying shared routing to exact verification would change the target model.**

The verifier must preserve every row's original routed experts and their corresponding weights.

If ordinary verification wants 30 different experts, the engine must compute those 30 experts or an exactly equivalent result.

One-pass can avoid redundant reads between the draft and verifier. It cannot automatically remove the verifier's inherent expert-union cost.

For a shared draft expert set \(S_D\) and native verification union \(S_V\):

\[
U_{\text{one-pass}}
=
|S_V\cup S_D|
\]

\[
=
|S_V|+|S_D|-|S_V\cap S_D|
\]

For example:

| Component | Unique experts |
|---|---:|
| Native verification | 24 |
| Shared draft routing | 8 |
| Overlap | 6 |
| Separate traversal total | 32 |
| Fused traversal total | 26 |

That is an 18.75% reduction in expert weight reads relative to the separate traversals.

It still costs 3.25× the expert weights of an ordinary eight-expert AR step.

### A potentially valuable TriPi-specific extension

During one-pass execution, bias the draft expert selection toward experts already selected by the verification rows:

\[
s'_e=s_e+\lambda\,\mathbf1[e\in S_V]
\]

Alternatively, impose a budget:

```text
Shared draft experts: 8
Maximum additional distinct experts: 2
Prefer experts already active in verification
Reserve important early-row experts
```

This is an extension I would investigate beyond NVIDIA's published approach.

It exploits the intrinsic advantage of computing both row groups within the same layer.

The draft becomes deliberately aware of the weights that the verifier already has to fetch.

Because the adjustment applies exclusively to the draft rows, exact verification can be retained.

---

# 9. Quantitative feasibility of 2×–3× MoE decoding

## 9.1 The required block cost

A useful design table is:

\[
c_{\text{block,max}}=\frac{A}{S_{\text{target}}}
\]

| Mean committed tokens | Maximum block cost for 2× | Maximum block cost for 3× |
|---:|---:|---:|
| 4 | 2.00 AR steps | 1.33 AR steps |
| 5 | 2.50 AR steps | 1.67 AR steps |
| 6 | 3.00 AR steps | 2.00 AR steps |
| 7 | 3.50 AR steps | 2.33 AR steps |
| 8 | 4.00 AR steps | 2.67 AR steps |

For Qwen3-30B, with a 56.05 ms AR step:

| Accepted length | Maximum total block latency for 2× | For 3× |
|---:|---:|---:|
| 4 | 112.1 ms | 74.7 ms |
| 5 | 140.1 ms | 93.4 ms |
| 6 | 168.2 ms | 112.1 ms |
| 7 | 196.2 ms | 130.8 ms |

A practical 2× design point would therefore be:

> Commit approximately six tokens in a combined draft, verification and commit budget of 168 ms.

The corresponding 3× design point must do the same work in only 112 ms.

## 9.2 What the paper achieved on comparable architectures

NVIDIA's measured two-pass MoE costs are approximately 3.2–3.7 equivalent AR steps.

Its representative RTX accepted lengths are:

| Model | Approximate AL | Speedup |
|---|---:|---:|
| Nemotron-3.5 | 4.4 | 1.31× |
| Gemma-4-26B-A4B | 5.6 | 1.57× |
| Qwen3.6-35B-A3B | 5.6 | 1.60× |
| Inkling-2-Mini | 4.6 | 2.25× |

The Inkling result benefits substantially from reducing the repeated core loop.

There is no dedicated trained one-pass MoE result in this paper establishing 3× acceleration.

## 9.3 A first-order P1 traffic model

Define:

- \(f\) as the fraction of ordinary AR weight-streaming cost attributable to routed experts.
- \(U\) as distinct experts read during verification.
- \(k\) as the native per-token expert count.

An idealized bandwidth model is:

\[
c_V\approx(1-f)+f\frac{U}{k}
\]

This assumes perfect weight reuse and unchanged effective bandwidth. It omits extra attention computation, quantization conversion, scheduling and sampling costs.

For an illustrative \(f=0.60\), \(k=8\):

| Distinct verifier experts | Ideal verifier cost | Maximum speedup at AL=6, free draft |
|---:|---:|---:|
| 12 | 1.30 | 4.62× |
| 16 | 1.60 | 3.75× |
| 20 | 1.90 | 3.16× |
| 24 | 2.20 | 2.73× |
| 32 | 2.80 | 2.14× |
| 40 | 3.40 | 1.76× |
| 52 | 4.30 | 1.40× |

This table shows why the first benchmark should measure actual expert unions at M=4, 8, 12 and 16.

If the verifier itself requires more than three AR-equivalent steps, committing six tokens cannot deliver 2× unless hardware parallelization reduces effective latency.

## 9.4 Combining shared routing and layer skipping

Using the same illustrative \(f=0.60\), an idealized draft cost is:

\[
c_D\approx
r_L\left[
(1-f)+f\frac{K_D}{k}
\right]+c_{\text{extra}}
\]

where \(r_L\) is retained layer fraction and \(K_D\) is the shared draft expert count.

Suppose:

- Native router selects eight experts.
- Draft router shares six experts.
- Draft retains 50% of layers.

Then:

\[
c_D\approx0.5(0.4+0.6\times0.75)
\]

\[
\boxed{c_D\approx0.425}
\]

That is approximately 23.8 ms of layer-dependent draft cost on Qwen3-30B before additional overhead.

Compare that with a native M=8 draft under the independent routing example:

\[
c_D\approx0.4+0.6\times6.45=4.27
\]

The modeled reduction in layer-related draft traffic is approximately tenfold.

Again, this is an illustrative model. It is not a measured P1 speedup.

## 9.5 Concrete engineering scenarios

The following scenarios combine verifier cost, draft cost and overhead. They are constructed feasibility examples.

| Scenario | AL | Total AR-equivalent cost | Speedup | Qwen3-30B throughput |
|---|---:|---:|---:|---:|
| Expensive verification | 4.5 | 3.80 | 1.18× | 21.1 tok/s |
| Shared routing + partial draft | 5.0 | 3.10 | 1.61× | 28.8 tok/s |
| Strong draft + well-grouped verifier | 5.5 | 2.75 | **2.00×** | **35.7 tok/s** |
| Successful one-pass fusion | 5.5 | 2.25 | **2.44×** | **43.6 tok/s** |
| Exceptional locality and acceptance | 6.0 | 2.00 | **3.00×** | **53.5 tok/s** |

My recommended development targets are:

| Model | Initial useful target, 1.5× | Strong target, 2× | Stretch target, 2.5× |
|---|---:|---:|---:|
| Qwen3-30B | 26.8 | 35.7 | 44.6 |
| Qwen3.5-35B | 24.4 | 32.5 | 40.6 |
| SmallThinker-21B | 22.4 | 29.9 | 37.4 |
| LFM2-8B | 55.2 | 73.6 | 92.1 |

These are targets for the engineering program. The available measurements cannot establish them as expected benchmark results.

---

# 10. How I would implement this in TriPi v2

## Phase 1: Build the exact MoE verifier first

This can begin without training a single adapter.

The existing v2 engine provides:

- Batched transformer forward.
- Grouped expert execution.
- Token-level routing.
- ShortConv and GDN execution.
- Quantized expert kernels.
- Partial NPU offloading for Qwen3.
- Mali GPU head support.

However, `tripi_v2_moe_prefill()` (pre-`v2.0.0` `csrc/tripi_v2.c:2797`) currently computes the LM head only for the final row.

That is insufficient for speculative verification.

I would introduce APIs along these lines:

```c
tripi_v2_moe_verify_chain(...)
tripi_v2_moe_verify_tree(...)
tripi_v2_moe_commit_path(...)
tripi_v2_moe_restore_state(...)
tripi_v2_moe_route_shared(...)
tripi_v2_moe_get_route_stats(...)
```

The first deliverable should support:

- M=2, 4 and 8 causal verification.
- Batched LM head for every verification row.
- Greedy comparison and bonus token.
- Exact KV commit.
- Per-layer expert-union statistics.
- Per-layer timing.
- State rollback where applicable.

Use PLD and known continuations as the initial proposal source.

This establishes the actual hardware ceiling before investing in LoRA training.

### A crucial correctness issue

The existing v2 engine uses different execution paths for M=1 and M>1.

At pre-`v2.0.0` `csrc/tripi_v2.c:2727`:

- M=1 uses specialized work-stealing expert kernels.
- M>1 uses grouped batched kernels.

`tripi/models/moe.py:140` also permits different packed representations for batched attention and expert execution.

These paths can produce slightly different numerical results due to representation conversion, quantization and reduction ordering.

The current benchmark snapshot verifies first-token agreement on a short parity prompt. It does not establish full speculative-verifier parity.

For a lossless implementation, I would require extensive comparison against the existing AR target, including the target's actual quantized execution semantics.

---

## Phase 2: Instrument expert locality

At the point where the current grouped expert executor has populated `counts[]`, collect:

```c
int unique = 0;

for (int e = 0; e < NE; e++) {
    unique += counts[e] != 0;
}
```

Additional metrics should include:

```text
unique_experts
expert_assignments
tokens_per_active_expert
expert_weight_bytes
maximum_expert_occupancy
native_vs_shared_overlap
expert_kernel_ms
router_ms
attention_ms
head_ms
```

Use the actual gate, up and down strides to calculate bytes. This matters because Q4_K, Q6_K, Q3_K and IQ2 weights have different per-expert footprints.

The current `v2_moe_batch_task()` (pre-`v2.0.0` `csrc/tripi_v2.c:2157`) also processes expert assignments in groups of four or eight rows. Consequently, an expert with more assigned rows can require multiple passes through its kernel. Counting unique experts alone may underestimate real traffic.

I would measure both the unique union and effective weight reads.

---

## Phase 3: Add zero-training PLD to v2

TriPi already has a production-quality 3-gram lookup mechanism in `tripi/engine.py:2286`.

Use it for:

- Repeated code.
- Editing.
- RAG extraction.
- Structured JSON.
- Tool responses.
- Repeated conversation fragments.

This gives the v2 verifier an immediately useful proposal source without a model-specific drafter.

It also enables realistic testing of the M-width latency curve.

If an oracle supplying perfect proposals cannot produce 2× for a particular geometry, training a better drafter cannot fix that geometry's verification economics.

For example, at M=8:

\[
S_{\text{oracle}}=\frac{8T_1}{T_V(8)}
\]

With Qwen3-30B:

\[
T_V(8)>224.2\text{ ms}
\]

would rule out 2× at that width even with perfect proposals and zero drafting cost.

This benchmark should precede adapter training.

---

## Phase 4: Train Qwen3-30B first

I would prioritize the models in this order:

| Priority | Model | Reason |
|---:|---|---|
| 1 | **Qwen3-30B-A3B** | Conventional GQA, no recurrent rollback, existing heterogeneous expert engine |
| 2 | **SmallThinker-21B-A3B** | Conventional attention with interesting pre-attention routing opportunities |
| 3 | **LFM2-8B-A1B** | Smaller training target, manageable ShortConv rollback |
| 4 | **Qwen3.5-35B-A3B** | High strategic value, most complex GDN state management |

Qwen3.5 could move earlier if a suitable model-matched trained adapter becomes available.

### Suggested initial Qwen3 training recipe

| Parameter | Initial experiment |
|---|---|
| Target | Frozen Qwen3-30B-A3B |
| Adapter | Q/K/V/O |
| Training rank | 256 or 512 |
| Serving rank | SVD to 64/128/256 |
| Block size | 8 and 16 |
| Draft routing | Shared top-8, then top-6 |
| Carry | Top-8 |
| Objective | EL + CE |
| Draft depth | 48, 36, 32, 24 |
| Verification | Native routing, full layers |
| Workloads | Coding, editing, reasoning, RAG, JSON, general language |

The training loop should mirror the deployed draft restrictions. Appendix D reports that NVIDIA trained some adapters under their served draft routing.

I would train a two-pass version first to establish acceptance and a one-pass version after measuring the P1 execution geometry.

---

## Phase 5: Fuse verification and drafting

### Cortex-A720

Use the existing i8mm kernels to process combined blocks of verifier and draft activations.

For each layer:

1. Compute common frozen projections.
2. Apply low-rank corrections only to draft rows.
3. Run mixed causal and bidirectional attention.
4. Compute native verifier routes.
5. Compute shared draft routes.
6. Group both row classes by expert.
7. Run each required expert over its assigned rows.
8. Preserve exact verifier outputs and provisional draft outputs separately.

The existing expert grouping machinery is an excellent foundation.

### Zhouyi V3 NPU

The NPU is most useful where work is predictable and rows are sufficiently populated.

Candidate uses include:

- Large shared dense projections.
- Shared expert computation with regular M=8 layouts.
- Repeated fused gate/up/down operations.
- Larger common FFN work across verification and draft rows.

The current Qwen3 heterogeneous path in `tripi/models/qwen3_moe_hetero.py` already partitions experts between CPU and NPU during prefill.

Its `step()` delegates to the CPU model, so the existing heterogeneous prefill speed should not be interpreted as proof that small speculative blocks will efficiently use the NPU.

A draft block sharing only six or eight experts may be particularly suitable for specialized NPU graphs, but dispatch, slot packing and synchronization must be benchmarked.

### Mali-G720 PanVK

I would prioritize:

- Multi-row LM head.
- Local top-k extraction.
- Large common dense projection work.
- Possibly fused low-rank corrections.

TriPi's coherent GPU memory path and low-latency submission mechanisms are useful here.

Small, irregular expert operations and individual LiteTree expansions are more naturally handled by the A720s.

### Avoid a second full model copy

For 32 GB machines, the preferred representation is:

```text
One copy of frozen target experts
One copy of frozen target dense weights where practical
Compact LoRA factors
Optional separate adapted attention projections
Small temporary draft activation buffers
Shared committed KV
```

Duplicating all expert weights to obtain a cheap draft format would undermine a major advantage of self-speculation.

---

# 11. Hybrid-state correctness: the hardest implementation challenge

Conventional attention-only models can often roll back speculative work by shortening the effective KV length and overwriting rejected slots.

This is insufficient for recurrent architectures.

## LFM2 ShortConv

At pre-`v2.0.0` `csrc/tripi_v2.c:2562`, LFM2 updates the two previous convolution states in-place.

If eight tokens are verified and only three are committed, the resulting convolution state corresponds to eight processed positions.

The engine must instead retain the state after the accepted path.

A practical implementation can preserve:

- Initial convolution state.
- Per-row convolution inputs.
- The last two relevant inputs of the accepted continuation.

For trees, each node must inherit the appropriate convolution history from its ancestors.

## Qwen3.5 Gated DeltaNet

At pre-`v2.0.0` `csrc/tripi_v2.c:2590`, the engine maintains both:

```c
M.conv_state[l]
M.gdn_state[l]
```

The GDN state is updated recurrently across tokens.

A naive snapshot of every full state for every speculative node could create substantial memory bandwidth overhead.

Candidate approaches include:

- Checkpointed state updates.
- Stored per-token transition parameters.
- Replay of accepted recurrent updates.
- Branch-specific temporary state for small trees.

I would initially restrict Qwen3.5 verification to short chains.

Only after measuring the rollback cost would I introduce ancestry-aware recurrent trees.

The draft state must never overwrite the committed verifier state, even when both row groups execute in one physical forward traversal.

---

# 12. Ranked top four highest-ROI ideas

My ranking combines portability, implementation effort, likely P1 benefit and applicability across the existing model portfolio.

## 🥇 1. Block-shared MoE drafting with layer skipping

**Highest strategic ROI for the large MoEs.**

Why:

- Directly attacks scarce DDR bandwidth.
- Turns irregular expert microbatches into well-filled i8mm tiles.
- Reuses existing grouped expert infrastructure.
- Makes model-specific self-drafting feasible without a separate large drafter.
- Can exploit the NPU's regular execution strengths.

Immediately implementable without training:

- Router pooling.
- Expert reservation.
- Gate renormalization.
- Expert-union instrumentation.
- Draft-only skip maps.
- Verification-aware draft expert selection experiments.

A useful parallel bidirectional drafter will still require an appropriate trained checkpoint.

The principal success metric should be **committed tokens per gigabyte of DRAM traffic**.

---

## 🥈 2. LiteTree-style enhancement of the existing Markov tree

**Highest near-term ROI for Gemma E2B.**

TriPi already has most of the infrastructure:

- Native C/NEON execution.
- Markov conditioning.
- Confidence prediction.
- Acceptance calibration.
- Best-first tree expansion.
- Exact ancestry masks.
- KV compaction.
- Offline training and evaluation harness.

The next improvement is a better scoring function.

I would start by augmenting `bench/dspark_tree_cal.py` and the corresponding C scorer with richer parent-conditioned features.

No target LoRA is required.

A compact scorer trained from logged verifier outcomes could deliver useful gains without touching the NPU target model.

**Initial engineering target:** 2–6% net throughput improvement, requiring validation against the already strong calibrated baseline.

---

## 🥉 3. One-pass simultaneous verification and drafting

**Highest long-term architecture upside.**

This is the best chance of making a self-drafter competitive with the existing tiny DSpark model on E2B, and of reducing redundant weight traffic on MoEs.

The P1-specific variant should favor:

- Physical M=8 and M=12.
- Combined frozen-weight GEMMs.
- Draft-row-only LoRA corrections.
- Native verifier routing.
- Draft expert sets biased toward the verifier's current expert union.
- Exact separation of committed and provisional state.

No-training work can begin immediately with synthetic mixed-row kernel benchmarks.

Meaningful generation performance will probably require a dedicated one-pass adapter.

This is the most technically demanding item on the list.

---

## 4. Prediction carry with expected-length optimization

**Best complementary improvement across both external and self-drafting architectures.**

Immediate experiments:

- Retain rejected argmax candidates.
- Reuse draft top-k predictions.
- Blend carried embeddings with masks.
- Incorporate carried predictions into tree candidate scoring.
- Measure the benefit before implementing expensive global verifier top-k.

For future training:

- Carry verifier soft top-8.
- Optimize expected accepted length.
- Train on online draft–verify rollouts.
- Supervise only reachable positions and the first rejection.
- Compress the trained adapter by SVD.

The paper supports a modest but valuable accepted-length improvement from carry, plus a separate approximately 3% gain from the EL objective under its full training recipe.

A 3% acceptance improvement on a 48 ms iteration allows approximately 1.44 ms of additional work before breaking even. That is the appropriate cost budget for evaluating the feature.

---

# 13. Recommended development sequence

| Stage | Work | Training needed | Primary success criterion |
|---|---|---|---|
| 1 | Instrument v2 expert unions and byte traffic | No | Actual M=1/2/4/8/12/16 cost curves |
| 2 | Implement exact multi-row MoE verification | No | AR parity and measured oracle speedup |
| 3 | Port PLD to v2 | No | Useful speedup on repetitive workloads |
| 4 | Extend DSpark tree calibration | Small scorer only | Higher held-out throughput |
| 5 | Experiment with prediction carry | No initially | Acceptance gain exceeds overhead |
| 6 | Implement shared routing and layer-skip draft kernels | No for kernel benchmarking | Low draft AR-equivalent cost |
| 7 | Train Qwen3-30B SoloSpec-style adapter | Yes | AL ≥5 with competitive draft latency |
| 8 | Implement fused mixed-row one-pass execution | Dedicated adapter recommended | Combined iteration ≤2.5 AR steps at AL=5 |
| 9 | Extend to ShortConv and GDN architectures | Yes | Exact recurrent rollback |

## Final assessment

SoloSpec validates the underlying philosophy of TriPi's existing speculative engine remarkably well.

TriPi already understands that the objective is:

\[
\boxed{
\text{Throughput}=
\frac{\text{Expected committed tokens}}
{\text{Total iteration latency}}
}
\]

You have implemented this through acceptance-calibrated Markov trees, hardware-aware geometry selection, PLD and heterogeneous verification.

NVIDIA contributes three particularly valuable extensions to that foundation:

1. **Teach the target itself to generate high-quality parallel proposals using compact adapters.**
2. **Make only the proposal computation aggressively approximate, particularly its expert routing and layer depth.**
3. **Share the weight traversal between exact verification and the next round of drafting.**

For **Gemma 4 E2B**, I would defend the existing 3.89 ms DSpark architecture and selectively incorporate SoloSpec's scoring and carry innovations.

For **Qwen3-30B, Qwen3.5-35B, SmallThinker and LFM2**, I would build a shared, exact v2 speculative verification subsystem immediately, with Qwen3-30B as the first self-drafting target.

The decisive experiment is measuring how cheaply TriPi can verify four to eight native-routed MoE tokens. Once that is known, the latency and acceptance requirements for a genuinely lossless 2×–3× system become measurable engineering constraints.

---

*Sources reviewed: SoloSpec §§2–8 and Appendices A–E, including Tables 1–14, both supplied SoloSpec JSON configurations, [ARCHITECTURE.md](ARCHITECTURE.md), `tripi/engine.py`, `tripi/dflash2.py`, [tripi_dflash2.inc](../csrc/tripi_dflash2.inc), pre-`v2.0.0` `csrc/tripi_v2.c`, the v2 model registry and implementations, and both benchmark snapshots. All proposed P1 SoloSpec performance figures are analytical estimates or engineering targets. No new hardware benchmarks were run and no repository files were modified.*
