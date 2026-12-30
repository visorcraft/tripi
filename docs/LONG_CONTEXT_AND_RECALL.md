# Long Context, Bounded KV & Persistent Recall

[TriPi documentation](../README.md) · [Docs Index](README.md)

TriPi keeps attention memory fixed as the session grows. The default `W_global=2048, S=64` reserves 64 positions for the start of the prompt and keeps recent tokens in the remaining slots. Cortex-A520 cores retrieve older passages with MongrelDB v0.71.0 using a persistent `TRM1` v2 sidecar (DF tables, chunk coordinates, file manifest, and tombstones), identifier sub-tokenization (`snake_case`, `CamelCase`, `UTF-8`), multi-signal top-K re-ranking with mixed symbol+NL fusion and a casual-chat relevance floor (`--recall-min-score 2.5`), canonical coordinate span stitching with post-stitch retrieval rank & corroboration restoration (`best_rank`, `hit_count`), strict rank-weighted token-budgeted distillation (`tripi_recall_compute_budget()` / `tripi_recall_pack_user_turn_ex()` verified against `min(tmax, effective_context_window)` so recall never triggers HTTP 400 overflows), and budgeted multi-hop planning. For global word-frequency and occurrence-count questions that sparse top-k retrieval alone cannot solve, TriPi provides an explicit opt-in **programmatic lexical term counter** (`--recall-corpus-stats` / `TRIPI_RECALL_CORPUS_STATS=1`, **default OFF** across CLI and server; distinct from LLM-only aggregation and explicitly tagged `"mode": "programmatic_lexical_counter"` in prompt output and JSON telemetry). Newly created stores on MongrelDB `v0.71.0` also maintain a dedicated nullable `bm25_text` column (`MDB_INDEX_BM25`) for **opt-in in-engine BM25 fusion** via `mongreldb_table_search_v2` (`--recall-bm25` / `TRIPI_RECALL_BM25=1`, **default OFF** across CLI and server so existing C Sparse-BM25 + FM-index + HNSW weights and legacy pre-`0.71.0` stores remain unchanged). `scripts/run_agent_gauntlet.sh --recall-eval` provides reproducible retrieval-quality evaluation (live CIX P1 `SmolSwarm-9B + NPU` at `--tmax 2048` with `--index-dir csrc --recall-auto` over `172` files / `7,720` chunks, `embed_dim=128`: cold index **`6.61 s`**, incremental `POST /v1/recall/reindex` **`4.50 ms`**, **`100%` HTTP 200**, **`100%` `recall_at_k`**, **`100%` `span_coverage`**, and **`66.7%` `task_pass_rate`** (`2/3`)).

## Where the 19.12 MiB goes

Only 15 layers own KV. The remaining 20 share it. Each FP16 key and value uses 2 bytes per element.

| Layers | Physical allocation | Resident KV |
| :--- | :--- | ---: |
| 12 local, 1 KV head, window 512 | 12 × 576 rows × 256 × 2 × 2 B | 6.75 MiB |
| 3 global (L4, L9, L14), 1 KV head | 3 × 2112 rows × 512 × 2 × 2 B | 12.38 MiB |

Global KV costs 6 KiB/token. The 2112 rows include 64 extra slots for prefill, separate from the sinks inside the window. The exact sum is 6.75 + 12.375 = 19.125 MiB. The benchmark rounds the global allocation and total independently to 12.38 and 19.12 MiB. This is the KV allocation alone, 321x smaller than the reported unbounded 6.15 GiB at 1M tokens.

### Automatic RoPE rebasing

As the position approaches the 36,864-entry rotary embedding table, `tripi_kv_rebase_f16` rotates recent keys back by the position shift. It preserves the first 64 sinks and resets the physical position to 2048. The [architecture guide](ARCHITECTURE.md) records a 119.7 ms rebase. Logical positions can reach 1,048,576+ without expanding the ring.

## Window and sink choices

The eight window settings and four sink settings share one default point, giving 11 distinct configurations.

Controlled 8-point resident FP16 KV RAM gamut (`8.62 → 204.75 MiB`) + 4-point sink ablation (`S in {0, 16, 64, 128}`) at real `32,768`-token non-repetitive codebase/docs context (isolated subprocess per point, exact full-vocab `262,144`-row softcapped `PPL` / `KL` / `Top-1` vs unbounded `32K`, and 7-depth needles from `-250t` to `-24,000t`). Full JSON in [`bench/bounded_kv_gamut_results.json`](../bench/bounded_kv_gamut_results.json).

| Config (`W_global`, `Sinks`) | Resident KV (`@1M` bounded) | Cold 32K PF (`TTFT`) | Plain `M=1` | Spec Decode | Cont. PPL (`dPPL`) | KL vs 32K | Top-1 | Native 7-Needle | + MongrelDB A520 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W256_S64` | `8.62 MiB` | `628.8 tok/s` (`52.1 s`) | `29.23 tok/s` | `54.99 tok/s` | `10.745` (`+354.3%`) | `1.553` | `69.3%` | `0/7` | **`7/7`** |
| `W512_S64` | `10.12 MiB` | `594.6 tok/s` (`55.1 s`) | `28.89 tok/s` | `53.70 tok/s` | `10.515` (`+344.6%`) | `1.580` | `69.8%` | `1/7` | **`7/7`** |
| `W1024_S64` | `13.12 MiB` | `538.5 tok/s` (`60.9 s`) | `28.45 tok/s` | `51.29 tok/s` | `6.680` (`+182.4%`) | `1.265` | `75.0%` | `2/7` | **`7/7`** |
| **`W2048_S64` (Pareto Default)** | **`19.12 MiB`** | **`452.2 tok/s`** (`72.5 s`, **`3.37x`**) | **`27.93 tok/s`** (**`2.06x`**) | **`45.78 tok/s`** (**`3.42x`**) | **`2.682`** (**`+13.4%`**) | **`0.581`** | **`88.0%`** | `3/7` | **`7/7`** |
| `W4096_S64` | `31.12 MiB` | `349.2 tok/s` (`93.9 s`) | `25.71 tok/s` | `39.11 tok/s` | `2.941` (`+24.4%`) | `0.379` | `90.6%` | `4/7` | **`7/7`** |
| `W8192_S64` *(Quality Tier)* | `55.12 MiB` | `245.8 tok/s` (`133.4 s`) | `23.03 tok/s` | `30.05 tok/s` | `2.584` (`+9.3%`) | `0.296` | `91.7%` | `5/7` | **`7/7`** |
| `W16384_S64` | `103.12 MiB` | `168.5 tok/s` (`194.6 s`) | `18.74 tok/s` | `20.43 tok/s` | `2.488` (`+5.2%`) | `0.094` | `94.8%` | `6/7` | **`7/7`** |
| `unbounded_32k` *(Ref)* | `204.75 MiB` *(6.15 GiB @ 1M)* | `134.2 tok/s` (`244.3 s`) | `13.59 tok/s` | `13.38 tok/s` | `2.365` (`+0.0%`) | `0.000` | `100.0%` | `7/7` | **`7/7`** |

### Below `19.12 MiB`

Reducing the global window below `2048` increased continuation perplexity sharply (`dPPL = +182.4%` at `13.12 MiB`, `+344.6%` at `10.12 MiB`, `+354.3%` at `8.62 MiB`).

Adding just **`+6.0 MiB`** from `13.12 → 19.12 MiB` drops `dPPL` by **`13.6x`** (`+182.4% → +13.4%`), halves `KL` (`1.265 → 0.581`), and lifts Top-1 agreement **`+13.0 pts`** (`75.0% → 88.0%`).

### Above `19.12 MiB`

Moving from `19.12 → 55.12 MiB` (`W=8192`, `2.88x` RAM) reduces prefill by **45.6%** (`452.2 → 245.8 tok/s`) and speculative decode by **34.4%** (`45.78 → 30.05 tok/s`, as `M=8` attention time rises from `72.2 → 139.9 ms`) to recover only `0.098` PPL (`2.682 → 2.584`).

With unbounded `32K` (`204.75 MiB`), `M=8` verification takes `409.3 ms` (`5.67x` slower), reducing speculative decode to `13.38 tok/s`.

### Sink ablation at W=2048

| Sinks | PPL | Change | KL | Top-1 | Native | With recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.341 | +41.3% | 0.838 | 83.8% | 3/7 | 7/7 |
| 16 | 2.729 | +15.4% | 0.625 | 87.5% | 3/7 | 7/7 |
| 64 | 2.682 | +13.4% | 0.581 | 88.0% | 3/7 | 7/7 |
| 128 | 2.900 | +22.6% | 0.564 | 88.0% | 3/7 | 7/7 |

Removing sinks roughly triples the perplexity penalty (+41.3% versus +13.4%). At 128 sinks, fewer positions remain for recent tokens. Among the tested settings, 64 sinks gave the lowest PPL and 88.0% Top-1 agreement.

Keep the default for general sessions. Set `TRIPI_GLOBAL_KV_WINDOW=8192` for the 55.12 MiB tier if you need KL < 0.30, dPPL < 10% or 5/7 native recall without retrieval.

## Opt-In Programmatic Corpus Statistics (`--recall-corpus-stats`)

Global word-frequency and occurrence-count queries (e.g., RULER `cwe` / `fwe`) cannot be answered by sparse top-K passage retrieval alone because no small subset of chunks contains the full corpus histogram. TriPi wires `tripi_stats_top_terms()` and `tripi_stats_term_count()` (`csrc/tripi_recall.c`) into `csrc/tripi_recall_plan.c` behind an explicit opt-in **programmatic lexical term counter** that is **strictly OFF by default** across both `tripi-cli` and `tripi-server`:

- **Explicit opt-in & precedence (`CLI > env > default OFF`):** Enable via `--recall-corpus-stats` (disable explicitly with `--no-recall-corpus-stats`) or `TRIPI_RECALL_CORPUS_STATS=1`. When disabled (default), zero stats sidecars are written, prompt packing ignores frequency queries, and `POST /v1/recall/query` with `{"corpus_stats": true}` fails closed with `HTTP 400`.
- **Distinct from LLM-only aggregation (explicit provenance tagging):** Every prompt injection, CLI stderr log, and HTTP JSON payload labels results explicitly as **`mode: "programmatic_lexical_counter"`**, **`distinct_from_llm_aggregation: true`**, and **`source: "tripi_stats_top_terms"`** (`tripi_stats.recall.corpus_stats_used`, `corpus_stats_mode`, `corpus_stats_total_terms`, `corpus_stats_distinct_terms`; `/health` exposes `"recall_corpus_stats": true|false`). Benchmark reports must never conflate Track C (programmatic lexical counter ON) with Track B (retrieval-only, LLM aggregation).
- **Scope isolation & checksummed persistence:** Each R2 `(tenant_id, conversation_id)` partition maintains its own isolated `tripi_stats_t` histogram; when enabled, counts persist atomically to a checksummed `tripi_corpus_stats.bin` (`TCS1` v1) sidecar alongside `TRM1`.

```bash
# CLI: opt-in programmatic lexical term counter (default OFF)
./build/tripi-cli -m /path/to/model.gguf --recall-dir /path/to/store \
  --recall-corpus-stats --chat -n 128 -p "What are the 10 most frequent words in the indexed corpus?"

# Server: opt-in programmatic lexical term counter + explicit JSON query
./build/tripi-server -m /path/to/model.gguf --index-dir /path/to/repo \
  --recall-auto --recall-corpus-stats --host 127.0.0.1 --port 8000

curl -s http://127.0.0.1:8000/v1/recall/query \
  -H "Content-Type: application/json" \
  -d '{"query":"most common words","corpus_stats":true,"top_k":10}'
```

## RULER 128K at 131,072 tokens

### Historical 10-Task Live LLM Evaluation (`N=1` / Task)

The historical [3-track evaluation](../bench/ruler_128k_results_v2.json) (and [v1 baseline](../bench/ruler_128k_results.json)) ran `N=1` sample per task across ten tasks (`10` samples total) at `131,072` tokens on `Gemma 4 E2B (fast)` with `thinking=False` and automatic RoPE rebasing (`3` rebases in `0.38-0.58 s`, ~`0.16%` overhead), snapshotting the exact `19.12 MiB` FP16 KV state (~12 ms) so all three tracks ran from bit-identical 128K KV state:

1. **Track A (Bounded-KV Only, `19.12 MiB`):** No recall. Tests what survives inside the 2,048-token global window plus 64 sinks.
2. **Track B (Retrieval-Only A520):** `MongrelDB v0.71.0` with native C BM25 corpus-IDF weighting, domain-separated hyphenated compound/UUID hashing, canonical `uint32` coordinate stitching (`neighbor_tokens=48`), corpus-IDF salient sentence distillation, and budgeted multi-hop bridge planning (`--recall-corpus-stats` OFF).
3. **Track C (Retrieval + Opt-In Programmatic Lexical Counter):** Track B plus `--recall-corpus-stats` (`mode="programmatic_lexical_counter"`, distinct from LLM-only aggregation), which activates only on explicit global frequency or count queries (`stats=False` on the other 9 tasks).

**Sustained 128K Systems Performance:** **`453.8-456.8 tok/s`** prefill (`455.6 tok/s` mean, `286.9-288.8 s`), constant **`19.12 MiB`** resident FP16 KV (`+0.50 MiB` canonical `uint32` token store and ~2-3 MiB A520 DF/frequency tables at 128K), **`4.49 GiB`** peak RSS/HWM (unchanged from v1), **`158-267 ms`** exposed A520 flush after async overlap during prefill, **`8.2-29.6 ms`** A520 query latency, and **`39-59 tok/s`** DSpark decode on multi-token answers. Both substring and strict whole-token scoring agree identically across every task.

| RULER 128K Category (`131,072` tokens) | Bounded-KV Only | v1 Baseline | Track B: Retrieval-Only A520 | Track C: + Opt-In A520 Stats | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Retrieval (NIAH, 7 tasks avg)** | `0.0%` | `85.7%` | **`100.0%`** (`7/7` strict) | **`100.0%`** (`7/7` strict) | Coordinate stitching fixed `d80` (`5274` → `5274018`) |
| **Multi-Hop Variable Tracking (`vt_multihop`)** | `0.0%` | `25.0%` | **`100.0%`** (`4/4` strict) | **`100.0%`** (`4/4` strict) | Salient distillation cut recall noise `1,137` → `129` tokens (`thinking=False`) |
| **Multi-Document 2-Hop QA (`qa_multihop`)** | `0.0%` | `100.0%` | **`100.0%`** (`1/1` strict) | **`100.0%`** (`1/1` strict) | Corpus-IDF 2-hop recall in `110` tokens (`15.6 ms`) with no distractor stoplists |
| **Aggregation (`cwe_aggregation`)** | `0.0%` | `0.0%` | `0.0%` (`0/10` strict) | **`100.0%`** (`10/10` strict) | Single-pass C counter (`20.1 ms`, `136` tokens, `59.0 tok/s` decode) |
| **Overall 10-Task Macro Average** | **`0.0%`** | `72.5%` | **`90.0%`** (`90.0%` strict) | **`100.0%`** (`100.0%` strict) | Constant `19.12 MiB` KV, `455.6 tok/s` prefill, `4.49 GiB` HWM |

### What changed between v1 (`72.5%`) and v2 (`90.0%` / `100.0%`)

- **Canonical coordinate stitching ([`csrc/tripi_recall_plan.c`](../csrc/tripi_recall_plan.c)):** Merges overlapping 128-token chunk hits into half-open token intervals clipped to document boundaries and decodes once from the canonical `uint32` token stream (`0.50 MiB` at 128K), eliminating mid-word and mid-number splits (`niah_single_2_d80`: `0/1` -> `1/1`).
- **Native C BM25 corpus-IDF + salient distillation ([`csrc/tripi_recall.c`](../csrc/tripi_recall.c), [`csrc/tripi_recall_plan.c`](../csrc/tripi_recall_plan.c)):** Tracks per-term chunk document frequency in `libtripi_recall.so` for exact BM25 IDF query weighting, filters domain filler terms automatically by corpus DF (`>5%` of chunks) without benchmark-specific stoplists, and distills stitched spans to high-IDF anchor sentences plus novel adjacent prose sentences (`vt_multihop`: `1,137` -> `129` tokens, `25%` -> `100%` strict without enabling thought channels).
- **Opt-in single-pass A520 corpus statistics (`tripi_stats_*` in [`csrc/tripi_recall.c`](../csrc/tripi_recall.c), [`csrc/tripi_recall_plan.c`](../csrc/tripi_recall_plan.c)):** Streams UTF-8 text once with a 128-byte boundary carry buffer for bit-exact, tenant-isolated global word-frequency and count queries (`cwe_aggregation`: `0/10` -> `10/10` strict when opted in, zero effect on non-frequency queries).

### Individual task scores (131,072 tokens)

| Task | Track A (KV Only) | Track B (Retrieval Only) | Track C (+ Opt-In Stats) | Recall Tokens | A520 Query | Prefill |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `niah_single_1` | 0.0% | 100.0% (1/1) | 100.0% (1/1) | 46 | 8.15 ms | 456.8 tok/s |
| `niah_single_2_d20` | 0.0% | 100.0% (1/1) | 100.0% (1/1) | 46 | 12.74 ms | 456.6 tok/s |
| `niah_single_2_d50` | 0.0% | 100.0% (1/1) | 100.0% (1/1) | 46 | 13.05 ms | 456.6 tok/s |
| `niah_single_2_d80` | 0.0% | 100.0% (1/1) | 100.0% (1/1) | 49 | 13.10 ms | 456.6 tok/s |
| `niah_multikey_2` | 0.0% | 100.0% (1/1) | 100.0% (1/1) | 647 | 29.55 ms | 456.6 tok/s |
| `niah_multivalue` | 0.0% | 100.0% (4/4) | 100.0% (4/4) | 159 | 21.78 ms | 455.4 tok/s |
| `niah_multiquery` | 0.0% | 100.0% (4/4) | 100.0% (4/4) | 161 | 20.37 ms | 453.9 tok/s |
| `vt_multihop` | 0.0% | 100.0% (4/4) | 100.0% (4/4) | 129 | 13.74 ms | 453.8 tok/s |
| `cwe_aggregation` | 0.0% | 0.0% (0/10) | 100.0% (10/10) | 152 / 136 | 27.73 / 20.12 ms | 454.9 tok/s |
| `qa_multihop` | 0.0% | 100.0% (1/1) | 100.0% (1/1) | 110 | 15.56 ms | 455.2 tok/s |

Historical 128K evaluation JSONs are archived in [`bench/ruler_128k_results_v2.json`](../bench/ruler_128k_results_v2.json).

### Live Pure-C LLM RULER 128K Evaluation (`v2.0.0`, `N=20` / Task, `160` Samples × 3 Tracks)

To replace the historical `N=1` pilot with statistically powered end-to-end Pure-C LLM measurements, TriPi `v2.0.0` (`26bde22`) ran **live Pure-C `tripi-server` RULER 128K** across `N=20` fresh `131,072`-token samples per task (`160` samples × `3` tracks = `480` live end-to-end generations, `base_seed=20261226`, `temperature=0.0`, `thinking=false`, `max_recall_tokens=768`) on CIX P1 silicon using `Gemma-4-E2B-it-Q4_K_M` + Zhouyi V3 NPU `q4t-hgsq0` + `DSpark-Q8_0` + Cortex-A520 `MongrelDB v0.70.4` with constant **`19.12 MiB`** resident FP16 KV (`global_kv_window=2048`, `global_kv_sinks=64`). Full per-sample JSON is recorded in [`bench/ruler_128k_pure_c_live_v200.json`](../bench/ruler_128k_pure_c_live_v200.json):

| Task (`N=20`, `131,072` tok) | Category | Track A (`no_recall`) | Track B (`a520_retrieval`) | Track B Avg Ingest / Query | Track C (`+corpus-stats`) | Track C Stats Fired |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `niah_single_1` | `retrieval` | `0.0%` | **`100.0%`** | `761.2 ms` / `4.87 ms` | **`100.0%`** | `0.0%` |
| `niah_single_2` | `retrieval` | `0.0%` | **`100.0%`** | `2,096.3 ms` / `6.11 ms` | **`100.0%`** | `0.0%` |
| `niah_multikey_2` | `retrieval` | `0.0%` | **`100.0%`** | `2,104.2 ms` / `10.36 ms` | **`100.0%`** | `0.0%` |
| `niah_multivalue` | `retrieval` | `0.0%` | **`100.0%`** | `2,099.7 ms` / `6.72 ms` | **`100.0%`** | `0.0%` |
| `niah_multiquery` | `retrieval` | `0.0%` | **`100.0%`** | `2,093.3 ms` / `6.68 ms` | **`98.75%`** | `0.0%` |
| `vt_multihop` | `multihop_tracing` | `0.0%` | **`52.5%`** partial (`5.0%` strict `all_match` `1/20`, `25.0%` 1-rd) | `2,044.6 ms` / `17.05 ms` | **`52.5%`** (`5.0%` strict `1/20`) | `0.0%` |
| `cwe_aggregation` | `aggregation` | `3.5%` | `0.0%` | `440.5 ms` / `5.17 ms` | **`99.5%`** (`programmatic_lexical_counter`) | **`100.0%`** |
| `qa_multihop` | `qa` | `0.0%` | **`65.0%`** (`20.0%` 1-rd) | `2,031.6 ms` / `17.11 ms` | **`65.0%`** | `0.0%` |
| **8-Task Macro Average** | **all 4 categories** | **`0.44%`** | **`77.19%`** | — | **`89.47%`** | `100%` CWE / `0%` other 7 |

#### Category Breakdown (`bench/ruler_128k_pure_c_live_v200.json`, `N=20` / Task)

| RULER 128K Category | Track A (`no_recall`) | Track B (`a520_retrieval`, LLM-only) | Track C (`+corpus-stats`, `programmatic_lexical_counter`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Retrieval (5 NIAH tasks)** | `0.0%` | **`100.0%`** | **`99.75%`** | `100/100` Track B samples exact (`4.87–10.36 ms` A520 query) |
| **Multi-Hop Tracing (`vt_multihop`)** | `0.0%` | **`52.5%`** partial (`5.0%` strict `1/20`) | **`52.5%`** partial (`5.0%` strict `1/20`) | `+27.5 pts` partial-credit gain over 1-round retrieval (`25.0%`); strict `all_match` (`4/4` variables) is **`5.0%`** (`1/20`) |
| **Aggregation (`cwe_aggregation`)** | `3.5%` | `0.0%` | **`99.5%`** | Opt-in `--recall-corpus-stats` (`mode="programmatic_lexical_counter"`, `distinct_from_llm_aggregation=true`) |
| **Multi-Hop QA (`qa_multihop`)** | `0.0%` | **`65.0%`** | **`65.0%`** | `+45.0 pts` over 1-round retrieval (`20.0%`) |
| **Overall 8-Task Macro Average** | **`0.44%`** | **`77.19%`** | **`89.47%`** | Constant **`19.12 MiB`** FP16 KV across all `131,072`-token prompts |

> [!NOTE]
> Track C explicitly reports `mode="programmatic_lexical_counter"` and `distinct_from_llm_aggregation=true` in both prompt blocks and JSON telemetry, firing on `100.0%` of `cwe_aggregation` prompts and `0.0%` of the other 7 tasks. Track B (`77.19%`) is the pure retrieval + LLM-only baseline with `--no-recall-corpus-stats`.

## Retrieval-Only Coverage (`no_llm`, No LLM Generation) — Unseen Blind 13-Task 128K Seeds

> [!IMPORTANT]
> The table below measures **`no_llm` retrieval-span coverage only** (`blind_a520_retrieval_only_coverage_no_llm` — checking whether retrieved spans contain the ground-truth answer/gold documents **without** running an LLM forward pass). These numbers are strictly separated from live end-to-end LLM RULER accuracy above.

Each run evaluates all 13 official NVIDIA/RULER task schemas (`100` fresh `131,072`-token samples per task = `1,300` samples per seed) using real Paul Graham essays, SQuAD v2, and HotpotQA supporting facts. After auditing the initial blind baseline ([`bench/ruler_13task_128k_v440_blind.json`](../bench/ruler_13task_128k_v440_blind.json)) and fixing all five TriPi-side retrieval gaps, the retrieval planner was evaluated on **both** locked unseen blind seeds — **`20261216`** ([`bench/ruler_13task_128k_p1_unseen_20261216.json`](../bench/ruler_13task_128k_p1_unseen_20261216.json)) and **`v441`** ([`bench/ruler_13task_128k_v441_unseen_blind.json`](../bench/ruler_13task_128k_v441_unseen_blind.json)):

| `no_llm` Retrieval Coverage (`1,300` samples/seed, `13` tasks) | Initial Blind Baseline (`v440`) | Unseen Blind Seed `20261216` | Unseen Blind Seed `v441` |
| :--- | ---: | ---: | ---: |
| **Track B (Retrieval-Only A520) Macro Coverage** | `70.74%` (`63.46%` all-match) | **`84.64%`** (`82.08%` all-match) | **`78.34%`** (`77.08%` all-match) |
| **Track C (+ Opt-In Programmatic Counter) Macro Coverage** | `78.28%` (`71.15%` all-match) | **`97.69%`** (`97.00%` all-match) | **`93.62%`** (`92.46%` all-match) |
| `niah_single_1` / `single_2` / `single_3` | `100.0%` / `100.0%` / `100.0%` | `100.0%` / `100.0%` / `100.0%` | `100.0%` / `100.0%` / `100.0%` |
| `niah_multikey_1` / `multikey_2` / `multikey_3` | `100.0%` / `40.0%` / `55.0%` | `100.0%` / `100.0%` / `100.0%` | `100.0%` / `100.0%` / `100.0%` |
| `niah_multivalue` / `niah_multiquery` | `100.0%` / `99.50%` | `99.75%` / `99.75%` | `99.50%` / `100.0%` |
| `vt` (5-variable multi-hop tracking) | `81.0%` (`5.0%` all-5) | `100.0%` (`100.0%` all-5) | `100.0%` (`100.0%` all-5) |
| `cwe` (Track B -> Track C programmatic counter) | `2.00%` -> `100.0%` | `2.70%` -> `100.0%` | `0.80%` -> `100.0%` |
| `fwe` (Track B -> Track C programmatic counter) | `0.67%` -> `0.67%` | `27.67%` -> `100.0%` | `0.67%` -> `100.0%` |
| `qa_1` (SQuAD v2 128K, strict doc+answer) | `66.0%` (`72.0%` doc) | **`80.0%`** (`90.0%` doc, `83.0%` ans) | **`39.0%`** (`44.0%` doc, `44.0%` ans) |
| `qa_2` (HotpotQA 2-hop 128K, both docs) | `75.5%` (`61.0%` both) | **`90.5%`** (`83.0%` both) | **`78.5%`** (`65.0%` both) |

**Seed variance note (`20261216` vs `v441`):** Both unseen blind seeds achieve `99.5%–100.0%` across all 9 NIAH + variable-tracking tasks and `100.0%` on `cwe`/`fwe` only when the opt-in programmatic lexical counter (Track C) is enabled (`0.67%–27.67%` retrieval-only Track B). On open-domain QA, lexical-only BM25 shows strong seed sensitivity — dropping on `v441` from `80.0%` to **`39.0%`** on `qa_1` (`44.0%` gold-doc) and `90.5%` to **`78.5%`** on `qa_2` (`65.0%` both docs) when SQuAD/Hotpot questions paraphrase entities with low lexical overlap, lowering overall `v441` Track B macro coverage to **`78.34%`** (`93.62%` Track C). Hybrid semantic HNSW embeddings + cross-encoder reranking address low-lexical-overlap QA (see below).

## Persistent recall on three Cortex-A520 cores

The [lexical benchmark](../bench/mongrel_v069_a520_results.json), [semantic benchmark](../bench/semantic_hnsw_gemma4_results.json), [SQuAD Hybrid HNSW A/B](../bench/squad_hybrid_hnsw_ab_results.json), and [fleet recall benchmark](../bench/phase2_3_fleet_recall_results.json) use MongrelDB v0.70.4 without SQLite.

### Lexical Sparse/FM-Index

Lexical search recovered **`7/7` needles across all 11 configurations** (`2.22 ms` median query) with Global Index v8 lazy `SparseIndex`/`FmIndex`, LZ4 `.sr` checkpoints, `history_retention_epochs=0` WAL pruning (`_wal/` = `62 B`), `32K → 512K` cold reopen `18-190 ms`, and `22k+ ch/s` native C ingest ([`csrc/tripi_recall.c`](../csrc/tripi_recall.c)).

### Semantic HNSW Vector Recall (real Gemma 4 E2B hidden states on A520)

TriPi stores mean-pooled, L2-normalized, PCA-debiased hidden states into MongrelDB's native HNSW index alongside Sparse/FM-Index (RRF hybrid fusion).

On live 32K Gemma 4 E2B Layer-34 (`--debias-pcs 4`) zero-keyword-overlap paraphrase needles: **`sparse 0/7 → ann 5/7 @5` (`3/7 @3`, `2/7 @1`, `100%` exact-cosine HNSW fidelity)** in **`2.42 ms` p50** on Cortex-A520 (`3.59 MiB` disk, `62 B` WAL), plus `3/3 @3` lexical controls (`7/7 @1` on synthetic 32K semantic clusters in `2.75 ms`). On a live 32K real SQuAD v2 A/B ([`bench/squad_hybrid_hnsw_ab_results.json`](../bench/squad_hybrid_hnsw_ab_results.json), 203 documents, 20 questions), both Lexical-Only (`43.4 ms`) and Hybrid HNSW (`91.3 ms`) achieve **`100.0%` gold-doc recall** and **`90.0%` strict doc+answer match**.

## Fleet-wide repository indexing, Auto-Recall, HTTP/Ollama/CLI & Stdio MCP

Cortex-A520 recall (`csrc/tripi_recall_plan.c` + `libtripi_recall.so` + `libmongreldb.so`) is built directly into `./build/tripi-server`, `./build/tripi-cli`, and `./build/tripi-index`, with a zero-dependency Python 3 stdlib stdio MCP bridge (`scripts/tripi_recall_mcp.py`):

```bash
# Start the server with automatic incremental repo indexing & relevance-gated auto-recall
# (works across OpenAI /v1/chat/completions, Ollama /api/chat, and tool calling;
#  skips casual chat below --recall-min-score 2.5 and emits X-TriPi-Recall-Sources)
./build/tripi-server -m /path/to/model.gguf \
  --index-dir /path/to/repo --recall-auto \
  --host 127.0.0.1 --port 8000

# Ingest, query, or incrementally re-index via HTTP
curl -s http://127.0.0.1:8000/v1/recall/ingest \
  -H "Content-Type: application/json" \
  -d '{"doc_id":"architecture","text":"TriPi runs C11 with Direct-C NPU replay."}'

curl -s http://127.0.0.1:8000/v1/recall/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Direct-C NPU replay","top_k":3}'

curl -s http://127.0.0.1:8000/v1/recall/reindex \
  -H "Content-Type: application/json" -d '{}'

# Or ground tripi-cli directly against an indexed repository
./build/tripi-cli -m /path/to/model.gguf --recall-dir /path/to/repo/.tripi-recall \
  --chat -n 64 --temp 0 -p "Which helper snaps a byte offset to a valid UTF-8 codepoint boundary?"
```

Measured on 32 GB CIX P1 ([`bench/scoreboard.json`](../bench/scoreboard.json), [`bench/iterations.jsonl`](../bench/iterations.jsonl), [`bench/phase2_3_fleet_recall_results.json`](../bench/phase2_3_fleet_recall_results.json), [`bench/semantic_recall_results.json`](../bench/semantic_recall_results.json)):
- **Pure-C `v1.0.0` A520 recall microbench (`tripi-bench`):** `80` chunks (`79.8 KB`) ingested in **`20.44 ms`**, FM-Index query **`0.068 ms`** (`20/20`), Sparse BM25 query **`0.111 ms`** (`20/20`).
- **Incremental repository indexing & `TRM1` v2 sidecar (`MongrelDB v0.71.0`, deferred bulk flush):** Cold `--index-dir csrc` (`172` files, `7,720` chunks, `embed_dim=128` HNSW + BPE tokenization) completes in **`6.61 s`** (`38.6x` faster than per-file flushing), incremental `POST /v1/recall/reindex` across `172` unchanged files finishes in **`4.50 ms`** (`mtime+size` fast path + SHA-256 fallback + chunk tombstones on modified/deleted files), and `tripi-index --update` provides the same incremental refresh offline.
- **Live `--recall-eval` & Tier 1–3 E2E (`SmolSwarm-9B + NPU`, `--tmax 2048`):** Persistent `TRM1` v2 DF/coordinate sidecar, identifier sub-tokenization, sub-token boundary matching, and mixed symbol+NL fusion lift `--recall-eval` to **`100%` `recall_at_k`**, **`100%` `span_coverage`**, **`100%` HTTP 200** (`avg_injected_tokens = 1,034.7`), and **`66.7%` `task_pass_rate`** (`2/3`), while `--recall-auto` skips casual greetings with zero false-positive injections and exposes `X-TriPi-Recall-Sources` + `tripi_stats.recall` across OpenAI `/v1/chat/completions` (including tool calling), Ollama `/api/chat` (streaming & non-streaming), `tripi-cli --recall-dir`, and `scripts/tripi_recall_mcp.py` (`recall_search`, `recall_ingest`, `recall_compress`, `recall_read_range`, `recall_reindex`).
- **Local GGUF semantic hybrid recall:** Embedding chunks and queries locally with `ERNIE-4.5-0.3B-PT-Q8_0.gguf` (`0.328 s` load, `256`-dim) lifted paraphrase + exact-symbol recall from `3/4` sparse-only to **`4/4` hybrid** while keeping exact symbol queries protected (`2/2` top-1).
- **A520 tool-output compression:** **`94.63%`** character reduction (`49,810 -> 2,675 chars`) in **`14.16 ms`** average archive + ingest, keeping `3/3` failure/traceback lines and `3/3` exact line-range recoveries.
- **Recall-aware split prefix caching:** On live `ERNIE-4.5-0.3B-PT-Q8_0` (`--kv-type q8_0` + `MongrelDB v0.71.0`), attaching recalled passages to the latest user turn and checkpointing pre-recall boundaries under `recall_digest=""` preserved **`80` cached system-prefix tokens** across completely different recall contexts, cutting Turn-2 TTFT by **`39.84%`** (`1,432.8 -> 862.0 ms`).

## Cost-Aware Adaptive Recall Arbiter (R1)

To avoid spending recall query latency and extra prefill tokens on casual acknowledgements, trivial formatting turns, low-signal noisy hits, or facts already verbatim in the active conversation window, [`csrc/tripi_recall_arbiter.h`](../csrc/tripi_recall_arbiter.h) and [`csrc/tripi_recall_arbiter.c`](../csrc/tripi_recall_arbiter.c) implement a server-only cost-aware recall arbiter hooked at `server_prepare_recall_for_json_msgs` for **both** OpenAI (`/v1/chat/completions`) and Ollama (`/api/chat`) through the shared [`csrc/tripi_prompt.c`](../csrc/tripi_prompt.c) pipeline.

### Controls & Precedence

Configuration follows `explicit per-request override > CLI > env > default`, preserving existing default behavior (`off`):

| Control | Values | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--recall-arbiter` (`TRIPI_RECALL_ARBITER`) | `off \| balanced \| strict` | `off` | `off` preserves legacy auto-recall behavior unchanged |
| `--recall-min-score <f>` | float `>= 0` | `2.5` (`balanced`), `3.5` (`strict`) | Explicit floor override shared with the arbiter |
| Request `use_recall` | `true \| false` | inherit `--recall-auto` | Explicit `true` bypasses pre-skip/floor/overlap within H2 auth & hard context limits |
| Request `recall_budget_mode` | `auto \| skip \| compact \| medium \| full` | `auto` | Explicit `full` forces full `tripi_recall_compute_budget` within auth & hard context limits; `compact` caps at `<= 256` extra tokens; `medium` caps at `<= 512` extra tokens |

> [!NOTE]
> In scoped multi-tenant authentication mode (`--auth-config`), shared/unscoped repository writes and legacy shared recall remain fail-closed (`HTTP 403`), while private retrieval and episodic archival operate strictly inside R2 server-derived `(tenant_id, conversation_id)` partitions (see [R2 Tenant & Conversation Isolation](#tenant--conversation-isolation-r2) below).

```bash
# Opt-in balanced cost-aware recall arbitration alongside incremental repo indexing
./build/tripi-server -m /path/to/model.gguf \
  --index-dir /path/to/repo --recall-auto --recall-arbiter balanced \
  --host 127.0.0.1 --port 8000
```

### Two-Stage Decision & Per-Tier Utility Architecture

1. **Pre-search fast skip (zero extra tokenization, zero store lookup):** Before extra recall token counting or MongrelDB retrieval runs, `balanced` and `strict` skip high-confidence acknowledgements (`"ok"`, `"thanks!"`, `"looks good"`, `"got it"`, `"lgtm"`) and trivial formatting turns (`"format that as json"`, `"make it shorter"`, `"convert to markdown"`). Queries containing short identifiers (`snake_case`, `camelCase`, `ALL_CAPS`, dot-members, unknown single tokens), file paths or build filenames (`csrc/...`, `Makefile`), code syntax, error numbers/codes (`ENOENT`, `HTTP 403`, `0x1F`, `rc=-1`), non-English UTF-8 text, or explicit overrides (`use_recall=true` / `recall_budget_mode="full"`) are **strictly protected** from pre-search skipping.
2. **Post-search calibrated filtering:** After retrieval, hits are filtered against calibrated score floors (`2.5` balanced / `3.5` strict), cross-document score separation margins (`0.25` balanced / `0.50` strict — protected when a case-sensitive exact identifier matches or same-document hits corroborate), multi-document diversity, and bounded case-sensitive answer-line overlap against the visible active window (default `80%` configurable tuning threshold over the tail `64 KiB` / `512` lines). A bare symbol mention in the visible window **never** satisfies answer-line overlap, and case differences in code lines are strictly preserved.
3. **Per-tier utility scoring with sunk-search accounting:** For `skip` (`0`), `compact` (`<= 256` extra tokens), `medium` (`<= 512` extra tokens), and `full` (within `tripi_recall_compute_budget`), the arbiter estimates incremental evidence value per tier and subtracts incremental packing and prefill cost using per-model prefill EWMA (learned from observed uncached prefill timings) and expected prefix reuse probability. Predicted query latency is used before search while measured query latency is used strictly for EWMA learning and reporting — once search has executed, its latency is treated as **sunk cost** and never subtracted from post-search tier utility. The chosen tier is packed, re-rendered, and token-recounted against exact token/character caps, headroom, and UTF-8 codepoint boundaries while keeping the pre-recall split-prefix checkpoint (`recall_digest=""`) unchanged.

### Observability & False-Skip Accounting

- **Per-request `tripi_stats.recall`:** Exposes `injected`, `top_score`, `query_ms`, `sources`, `arbiter_mode`, `reason`, `budget_tier`, `visible_overlap`, `score_margin`, `injected_tokens`, `search_executed`, and `false_skip_tracked`.
- **Bounded server metrics (`GET /metrics` & `GET /metrics/prometheus`):** Mirrors query duration (`tripi_recall_query_duration_seconds`), hits/misses, skips, and single-counted `tripi_recall_injected_tokens_total` into H3 `TriPiMetrics`, plus dedicated bounded arbiter series (`tripi_recall_arbiter_decisions_total{reason=...}`, `tripi_recall_arbiter_tier_total{tier=...}`, `tripi_recall_arbiter_false_skips_total{phase="pre_search|post_search"}`, `tripi_recall_arbiter_prefill_ewma_seconds`). False skips are tracked uniformly whether a skip occurred before or after store lookup.

### R1 Promotion Gate & Verification Status

Promoting `--recall-arbiter balanced` beyond opt-in requires paired CIX P1 board measurements on both **`SmolSwarm-9B`** and **`Gemma-4 E2B`** comparing `off`, `balanced`, `strict`, and disabled-retrieval controls:

| Gate Criterion | Target | Status (`bf3d553` CIX P1 Probe) |
| :--- | :--- | :--- |
| Host unit verification (`test-recall-arbiter-unit`, ASan+UBSan+LSan + TSan) | 100% pass (overrides, fast-skip protection, floors/margins/overlap, all 4 tiers, sunk-search, bad timings, UTF-8/token caps, metrics, TSan stress) | **PASS** (host-verified) |
| `Gemma-4 E2B` (`Q8_0` + NPU + DSpark, `csrc/` `259` files / `14,136` chunks, `embed_dim=0`, `--recall-eval-matrix --max-tokens 96`, all HTTP 200) | `>= 95%` fewer false-positive/redundant injections, `>= 15%` lower median TTFT, `0.0 pts` quality/Recall@K loss | **MEASURED (`bf3d553`) — KEEP `off` DEFAULT:** `arbiter=off` `auto` `14/16` (`pos=6/8=75.0%`, `cov=1.00`, `avg_inj=876.0 tok`, `ttft=2,331.8 ms`); `balanced` `auto` skipped `16/16` (`neg_inj=0/8`, `ttft=706.8 ms` `-69.7%`, but `pos=3/8=37.5%` regressed); `explicit` `balanced`/`strict` `13/16` (`pos=5/8=62.5%`, `cov=0.9375`, `ttft=1,009.1`/`832.9 ms` `-56.0%`/`-63.7%`, `-83.9%`/`-88.4%` injected tokens). |
| `SmolSwarm-9B` paired R0/R1 matrix & recalibrated `embed_dim=128` threshold sweep | Zero quality regression across both target models | **PENDING** (CIX P1 board follow-up required) |

**R1 Gate Verdict (`bf3d553`):** **Keep `--recall-arbiter off` as the default.** On the `14,136`-chunk sparse+FM (`embed_dim=0`) index, post-search relevance scores fall below the initial `balanced`/`strict` thresholds (causing `16/16` post-search skips in `auto` mode), while explicit-mode compact/medium tiers cut TTFT by `56%–64%` at `0.9375` coverage. Keep opt-in until score calibration and `SmolSwarm-9B` paired checks pass the zero-regression gate.

## Hadamard-Rotated Compressed KV Codec (`tripi_kv_hadamard`)

For ultra-long-context sessions where uncompressed FP16 KV memory becomes the bottleneck, [`csrc/tripi_kv_hadamard.h`](../csrc/tripi_kv_hadamard.h) and [`csrc/tripi_kv_hadamard.c`](../csrc/tripi_kv_hadamard.c) provide an exported C11/NEON Hadamard-rotated KV compression library (`TriPiKvFormat`: `TRIPI_KV_HAD4`, `TRIPI_KV_HAD3`, and mixed `TRIPI_KV_K8V4_HAD`) paired with an exact BF16 recent-token ring (`TriPiKvHybridCache`):

- **Orthogonal FWHT (`tripi_fwht_inplace`):** Power-of-two normalized Fast Walsh-Hadamard Transform spreads channel outliers uniformly before quantization (`+12.37 dB` SQNR over plain `Q4_0` on 50× outlier channels).
- **3-bit Gaussian Lloyd-Max (`TRIPI_KV_HAD3`):** Optimal 8-level scalar quantizer (`50 B/head` at `D=128`, `5.12x` vs FP16, `14.73 dB` Gaussian SQNR) alongside 4-bit `TRIPI_KV_HAD4` (`72 B/head`, `3.56x`) and `TRIPI_KV_K8V4_HAD`.
- **Hybrid BF16 Recent-Token Ring (`TriPiKvHybridCache`):** Keeps the newest window (e.g., `2,048` tokens) exact in BF16 while older tokens spill into rotated quantized storage, supporting single-query / single-output rotated-domain attention, speculative rollback, and tree KV compaction (host-verified `219/219` ASan+UBSan+LSan via `make test-kv-hadamard-unit`).

## Resident MKKV Pages vs. Warm Text Recall Experiment (R5)

Because `tripi_gemma4_inject_mkkv_v2()` detaches, resets, and clears active KV rows before writing an injected page—and [`csrc/tripi_scheduler.c`](../csrc/tripi_scheduler.c) excludes MKKV-injected requests from normal split-prefix reuse and continuous batching—a resident compressed KV page is only worth routing automatically when it measurably beats **warm text recall with real split-prefix caching** on real CIX P1 hardware without degrading answer quality.

[`scripts/run_mkkv_vs_text_probe.sh`](../scripts/run_mkkv_vs_text_probe.sh) implements the reproducible R5 controlled experiment with both a portable host `--dry-run` validator (verifiable on x86_64 without model weights; never fabricates numbers or writes `bench/mkkv_vs_text_probe.json`) and live CIX P1 hardware mode (`./scripts/perf_mode.sh on` with an `EXIT/INT/TERM` trap restoring `off`, graceful `SIGTERM -> SIGINT` timeout teardown only, zero AIPU devfreq writes, and sequential pre-capture via `tripi-capture-mkkv` / `tripi_gemma4_capture_mkkv_v2` **before** launching `tripi-server` so `/dev/aipu` CMA never double-allocates).

### Experimental Design & Sweep Matrix

- **Arms & controls:**
  1. **No-recall control:** Verifies that the target facts are not answerable without external memory.
  2. **Arm A (warm text recall):** Real split-prefix hits on the stable system/history boundary with retrieved text attached to the latest user turn, using identical evidence, answer budget (`max_tokens=128`), and deterministic greedy decoding (`temperature=0`).
  3. **Arm B (resident MKKV + verified remaining tail):** Pre-uploaded resident `mongrel_kv_page_handle` plus only the exact verified remaining tail tokens (zero duplicated prefix text). Equivalent replacement cells verify bit-exact SHA-256 equality between captured page prefix tokens and rendered prompt prefix tokens.
- **Cold & warm turns with ABBA/BAAB interleaving:** Alternates `ABBA`/`BAAB` blocks after `AA` noise calibration blocks, measuring **cold Turn 1** and **warm repeated follow-up turns** separately.
- **Sweep space (`36` cells) & explicit impossible-size skips:**
  - Token lengths: `{128, 256, 512, 1024}`
  - Quantizations: `{BF16, INT8_G32, INT4_G32}`
  - Scopes & offsets: `FULL_0_23@0`, `TOP_17_23@0`, and `FA_5_11_17_23@64`
  - Impossible ring, layer, capture, or upload cells are skipped with explicit logged reasons—including `n_tokens > local_kv_ring` (`1024 > 576` for local-layer scopes), `FULL_0_23` `512`-token `BF16` base64 JSON upload (`~39.15 MiB`) exceeding the default `32 MiB` `--max-body-mb` cap, and `own_lim`/global-layer layout mismatches (e.g., Gemma-4 E2B `own_lim=15, swa_stride=5` vs Bolt-42L `own_lim=24, swa_stride=6` scopes).
- **Strict separation of approximate retrieval:** Partial-layer (`TOP_17_23@0`) and nonzero-offset global-only (`FA_5_11_17_23@64`) results are reported strictly separately as **approximate retrieval** (`missing_history_not_restored=true`, `eligible_for_r6_auto_route=false`). Current injection clears rows `[0..pos_offset)` and all local SWA rings, so earlier attention history is **never** credited as restored even with valid proportional RoPE rebasing.
- **Non-double-counted telemetry:** Records `query_ms`, `capture_ms`, `upload_ms`, `amortized_setup_ms_per_turn`, `residency_hit_rate`, `dequant_ms` (nested inside `inject_total_ms`, paired with `inject_other_ms = max(0, inject_total_ms - dequant_ms)`), `tail_prefill_ms`, `queue_wait_ms`, `ttft_ms`, `decode_ms`, `tg128_tps`, `e2e_ms`, `lost_checkpoint_benefit_ms`, `lost_batching_benefit_ms`, `rss_mib`/`hwm_mib`, concurrency, A/A noise, IQR spread, and exact-match QA.

### Pre-Declared R5 Go/No-Go Gate & Status

| Gate Criterion | Requirement | Status |
| :--- | :--- | :--- |
| Portable `--dry-run` harness validation | Exit 0, valid JSON, zero fabricated metrics, exact/approx separation, explicit skips | **PASS** (host-verified) |
| Live Gemma-4 E2B layout guard (`own_lim=15, swa_stride=5`) | Skip all `0..23` Bolt-42L scopes cleanly with `layer_out_of_range_for_own_lim` / `global_layer_layout_mismatch` | **`MEASURED` (`0c34462`)** — `RC=0`, `verdict=NO_GO_RETAIN_MANUAL_ONLY` |
| Standalone live Zhouyi V3 NPU page capture (`tripi-capture-mkkv` on `Nemotron-3.5-Bolt-E4B`, `own_lim=24`) | Capture & self-validate real DMA KV blob (`tripi_mkkv_parse` + numeric validation) | **`MEASURED` (`0c34462`)** — `RC=0`, `scope_id=0 (FULL_0_23)`, `INT8_G32`, `128t`, `24` layers, `3,899,988 B` (`3.8 MiB`), `capture=1,446.58 ms` (`prefill=634.35 ms`, `encode=812.22 ms`) |
| Exact-replacement latency gain vs. Arm A (cold Turn 1 **and** warm repeated turns, `Bolt-E4B`) | `>= 15%` lower median E2E **OR** `>= 25%` lower median TTFT on verified `FULL_0_23@0` | **PENDING** (`scripts/run_mkkv_vs_text_probe.sh` reordered to pre-capture before launching `tripi-server`; paired Arm A vs. Arm B run queued; keep `--mongrelkv-auto-route off`) |
| Exact-match QA preservation (pre-declared strata, `n >= 24`) | `<= 1.0 pp` exact-match QA loss vs. Arm A | **PENDING** (paired Bolt-E4B board run queued) |
| Approximate modes (`TOP_17_23`, nonzero-offset `FA_5_11_17_23`) | Strictly excluded from R6 promotion gate pending independent semantic proof | **ENFORCED** |

```bash
# Host dry-run validation (no weights required; never writes bench/mkkv_vs_text_probe.json)
bash scripts/run_mkkv_vs_text_probe.sh --dry-run

# Live CIX P1 board experiment (writes bench/mkkv_vs_text_probe.json upon completion)
bash scripts/run_mkkv_vs_text_probe.sh \
  --model /path/to/gemma4.gguf --npu-cache /path/to/gemma4-npu \
  --capture-helper /path/to/capture_mkkv_helper --out bench/mkkv_vs_text_probe.json
```

## Automatic Resident-Page Routing (R6, Opt-In)

[`csrc/tripi_mkkv_route.h`](../csrc/tripi_mkkv_route.h) and [`csrc/tripi_mkkv_route.c`](../csrc/tripi_mkkv_route.c) implement the server-only opt-in automatic resident-page router (canonical `--mongrelkv-auto-route` / `--mongrelkv-auto-route-shadow`, `TRIPI_MONGRELKV_AUTO_ROUTE=off|shadow|on`, default **`off`**; legacy `--mkkv-auto-route` / `--mkkv-auto-route-shadow` / `TRIPI_MKKV_AUTO_ROUTE` aliases remain accepted; never exported in `libtripi_engine.map`; Tier-1 C symbols/metrics `tripi_mkkv_*` remain frozen).

### Safety, Provenance & Capacity Guarantees

1. **Opt-in default `off` + shadow comparison:** Default execution never auto-routes resident pages. `--mongrelkv-auto-route-shadow` (alias `--mkkv-auto-route-shadow`) evaluates every gate and logs shadow comparisons against R5 outcomes (`tripi_mkkv_auto_route_shadow_r5_total`) without retaining page references or mutating request execution.
2. **Server-verified provenance only (R4 invariant):** Automatic lookup uses `tripi_mkkv_cache_lookup_auto_by_doc()` keyed on authenticated `(tenant_id, doc_id, ctx_compat_sha256, compatible_prefix_sha256)`. Client-uploaded pages (`TRIPI_MKKV_PROV_CLIENT_UNTRUSTED`) and forged metadata claims are rejected and never auto-routed.
3. **Proven zero-offset scopes only:** Restricted strictly to `TRIPI_MKKV_ROUTE_ALLOWED_FULL_ZERO_OFFSET` (`FULL_0_23` complete 24-layer prefix at `pos_offset == 0`) and `TRIPI_MKKV_ROUTE_ALLOWED_FA_5_11_17_23_ZERO` (Bolt global-only `FA_5_11_17_23`, layers `[5, 11, 17, 23]`, mask `0x00820820`, at `pos_offset == 0` — probing all 8 uniform and mixed-v2 quant masks including `INT8_G32|INT4_G32` `l23q8_restq4` filtered strictly by `allowed_quant_mask`) with bit-exact rendered prefix token verification, exact scope/layer-mask/head-dim validation, and non-empty remaining tail (`tail_tokens >= 1`). Unproven partial-layer scopes (`TOP_17_23`), **nonzero-offset** pages (`pos_offset > 0`), Gemma-4 E2B (`own_lim < 24`), mismatched fingerprints, and untrusted client uploads remain unconditionally excluded / fail-closed from automatic selection.
4. **Pre-merge exclusion & checked capacity arithmetic:** Executed **before** merging recall text, falling back cleanly to text recall on explicit manual MKKV handles/blobs, multimodal media, count-only requests, unauthorized/non-dominant multi-doc candidates, or incompatible options (active LoRA adapters, grammar/JSON schema/regex constraints, beam search / multi-choice, literal hints). All capacity checks use overflow-safe `uint64_t` arithmetic verifying `offset + page <= local_kv_ring` (for `FULL_0_23`; global-only `FA_5_11_17_23` is bounded instead by `max_global_page_tokens`, default `8192`, without `local_kv_ring` truncation), `offset + page + tail <= kv_window` (when bounded), strict `offset + page + tail < global_kv_ring`, and strict `< tmax` with positive generation room (`max_new >= 1`, `offset + page + tail + max_new <= tmax`).
5. **Opportunity-cost gate & single-owner lifecycle:** Compares gross prefill savings against dequant/inject overhead, lost split-prefix checkpoint reuse, lost checkpoint-save value, continuous-batching drain cost, and queue delay; falls back to warm text recall whenever warm text wins. When routed, binds one retained `TriPiMkkvPageRef *` via `TriPiMkkvRouteBinding` with `disable_prefix_reuse=true`, `disable_checkpoint_save=true`, and `skip_recall_text_merge=true` (zero duplicated text, zero missing history), guarantees idempotent leak-free release on rejected submit / queue deadline / client disconnect, and enforces a post-mutation clean-state reset guard (`tripi_mkkv_route_binding_prepare_fallback_retry()`) permitting retry **only before the first output token is emitted**.

### Rollback to Manual Handles

Automatic routing is strictly additive and can be rolled back immediately with zero data migration:

- **Disable active routing:** Remove `--mongrelkv-auto-route` (or legacy `--mkkv-auto-route`) or set `TRIPI_MONGRELKV_AUTO_ROUTE=off` (or switch to `--mongrelkv-auto-route-shadow` to keep collecting shadow diagnostics without affecting serving latency).
- **Manual MKKV API remains intact:** Explicit `POST /v1/mongrelkv/pages`, `DELETE /v1/mongrelkv/pages/{handle}`, `mongrel_kv_page_handle`, and inline `mongrel_kv_v2_b64` continue to work identically regardless of R5/R6 state, and explicit manual handles always take precedence over automatic routing.

## Tenant & Conversation Isolation (R2)

[`csrc/tripi_recall_plan.h`](../csrc/tripi_recall_plan.h) / [`csrc/tripi_recall_plan.c`](../csrc/tripi_recall_plan.c) and [`csrc/tripi_recall.c`](../csrc/tripi_recall.c) enforce hard partition isolation before any candidate selection across sparse BM25, FM-Index, HNSW, reranking, neighbor stitching, range reads, metadata, compression, indexing, and deletion:

- **Server-derived partitions:** Private stores bind strictly to authenticated `TriPiRecallScope` (`TRIPI_RECALL_SCOPE_TENANT` or `TRIPI_RECALL_SCOPE_CONVERSATION`, `tenant_id <= 63` B, `conv_id <= 127` B) with server-derived SHA-256 `scope_key` (never client-chosen paths). Legacy callers (`TRIPI_RECALL_SCOPE_REPO`) exclude private entries unconditionally.
- **Reserved `ep::` anti-forgery & PLD privacy:** Ordinary ingest, imported filenames, and D7 PDF labels attempting to forge `ep::` are rejected (`403`). Private chunks and compressed tool outputs are never added to shared L2 PLD (`pld_opt = NULL`).
- **Verification:** Verified under ASan+UBSan+LSan and TSan via `make test-recall-isolation-unit` (4 concurrent tenants with overlapping identifiers and 2 conversations per tenant across reload).

## Off-Path Episodic Archival & Erasure (R3)

[`csrc/tripi_episodic_archive.h`](../csrc/tripi_episodic_archive.h) / [`csrc/tripi_episodic_archive.c`](../csrc/tripi_episodic_archive.c) archive committed turns and oversized tool outputs off the inference critical path into R2 per-conversation partitions (`ep::<scope_key[:16]>::<turn_key>`):

- **Controls & Triggers:** Strictly **OFF by default** (`--episodic-archive`), with per-request opt-out (`archive_opt_out`) and explicit authenticated `conversation_id` across OpenAI and Ollama. Triggers on logical history pressure (`--episodic-pressure-ratio`, default `0.70` of the positive effective context limit — **never** inferred from physical KV ring wrap) and oversized tool outputs (`--episodic-tool-chars`, default `2,048` UTF-8 codepoints).
- **Provenance & Content Filtering:** Captures immutable original spans prior to augmentation, strips only known provenance-tagged recall blocks, deduplicates resent multi-turn histories by `(scope_key, turn_or_tool_id, content_sha256)`, and strictly refuses to archive rejected drafts, incomplete tool calls, failed/cancelled turns, repeated injected evidence, or hidden reasoning (`<think>`, `<thought>`, `<reasoning>`). A bounded recent journal (`32` turns / `2 MiB` per session) preserves turns dropped before pressure triggers; turns evicted from the journal require resent history.
- **Background Worker & Quotas:** Dedicated Cortex-A520 worker (`tripi_pin_recall_a520`) with bounded async queue (`64` jobs / `8 MiB`, drop-oldest with exact loss counters), batch sync after `8` writes or `2 s` idle, per-session FIFO caps (`256` docs / `64 MiB`), and global FIFO caps (`4,096` docs / `512 MiB`) with atomic FNV-64 metadata persistence.
- **Immediate Logical Erasure vs. Compaction (`DELETE /v1/memory/session`):** Atomically increments the session's `deletion_epoch` (invalidating queued and in-flight writes with zero resurrection), tombstones indexed documents, clears the recent journal, scoped tool-archive refs, and dependent search caches. Physical disk reclamation runs via `tripi_episodic_compact_session()`. **Unaffected separate stores:** R7 KV prefix checkpoints, R4 resident MKKV pages, P6 `/v1/responses` continuation store, and trusted repository recall.
- **Rollback & Verification:** Omit `--episodic-archive` to disable completely. Host-verified via `make test-episodic-archive-unit` (ASan+UBSan+LSan + TSan, 12-turn recovery, wipe-vs-write race); CIX P1 board live decode-overhead gate is `PENDING`.

## Trusted MKKV Provenance (R4) & Cross-Process Prefix Index (R7)

- **R4 Trusted Provenance (`csrc/tripi_mkkv_cache.{h,c}`):** Extends `POST /v1/mongrelkv/pages` with immutable `doc_id` and `compatible_prefix_sha256` metadata bound to model, tokenizer, adapter, template, tenant, revision, prefix digest, and position policy. Only server-captured provenance qualifies for R6 automatic lookup; client-supplied digests remain manual-only and are rejected for auto-route (`make test-mkkv-unit` ASan+TSan).
- **R7 Cross-Process Prefix Index (`--prefix-index-dir`, `csrc/tripi_prefix_index.{h,c}`):** Coordinates restartable, self-contained `.tpx2` checkpoints (`384`-byte checksummed header + exact token sequence + SHA-256 payload) over full E2 v2 context identity across processes using `flock` reader leases, atomic rename publication, orphan `.tmp.*` sweeping, and bounded quotas (`256` entries / `2 GiB` default), falling back cleanly to ordinary recompute on miss or corruption (`make test-prefix-index-unit` ASan+TSan+multi-process `fork()`).

## Recall Vector Migration (V5) & KV-Page Scoring Wave 7A/7B Experiment

- **V5 Recall Vector Migration (`csrc/tripi_recall_migrate.{h,c}`):** Persists embedding provider, weights, tokenizer, dimension, pooling, instruction, and normalization identity per recall index, detects legacy static/hash stores, and performs side-by-side rebuilds with atomic swap and rollback ([Rerank & Recall Migration](RERANK_AND_RECALL_MIGRATION.md)).
- **KV-Page Scoring Wave 7A/7B (`csrc/tripi_kv_page.{h,c}`, `csrc/tripi_v4_attn.c`, [KV-Page Scoring Design](KV_PAGE_SCORING.md)):** Strictly opt-in (`TRIPI_KV_PAGE_MODE=off|shadow|sparse`, default **`off`**) stateless FP32 min-max KV-page heuristic scorer (`16`-token pages, `kmin`/`kmax`, deterministic sink + recent + partial-tail pinning, branchless ARM64 NEON fast path) and shadow-mode per-head retained softmax mass measurement scoped strictly to `M == 1` linear full KV (`F16`/`Q8_0`, single-stream, non-speculative, non-bounded/non-rebased). Verified on host & native ARM64 (`make test-kv-page-unit` `951` ASan/TSan + `1,142` NEON checks) and live CIX P1 silicon. At `bf3d553`, `Qwen3-30B-A3B-Q4_K_M` `n_prompt=5,600`: `sparse BUDGET=0.20` decode **`+57.6%`** (`9.76 -> 15.38 tok/s`) with **`58/58` byte-exact parity**. At `239a100`, `12K–16K` `budget=0.20` roughly doubled decode (`12K` `6.10 -> 12.39 tok/s`, `16K` `5.39 -> 11.16 tok/s`) and **lost byte-exact parity**; full-budget sparse stayed byte-exact. A `12K` `budget=0.50` retrieval follow-up stayed byte-exact on one needle prompt (`6.57 -> 8.61 tok/s`) and still dropped a head (`worst_min=0.0014`). These probes are `MEASURED` and closed: keep default **`off`**, do not promote `budget=0.20` or `0.50`, do not re-run them, and do not pursue this road further. Long context stays on bounded KV + MongrelDB recall. Roll back immediately by unsetting `TRIPI_KV_PAGE_MODE` or setting `TRIPI_KV_PAGE_MODE=off`.

## Privacy, Retention & Rollback Summary

| Mechanism | Scope & Privacy Boundary | Retention / Erasure Control | Safe Rollback |
| :--- | :--- | :--- | :--- |
| **R2 Scoped Recall** | Server-derived `(tenant_id, conv_id)` partition; `ep::` reserved; zero shared PLD | Scoped document delete / tombstones | Disable `--recall-auto` / `--recall-dir` |
| **R3 Episodic Archive** | Private `ep::` partition; zero drafts / cancelled turns / hidden reasoning | `DELETE /v1/memory/session` (immediate logical) + compaction (physical) | Omit `--episodic-archive` (default OFF) |
| **R4 / R6 MKKV Pages** | Tenant-scoped immutable pages; R6 requires server provenance + zero-offset `FULL_0_23@0` or Bolt global-only `FA_5_11_17_23@0` | `DELETE /v1/mongrelkv/pages/{handle}` / cache drain | Set `TRIPI_MONGRELKV_AUTO_ROUTE=off` (default) |
| **R7 Prefix Index** | Full E2 v2 context + tenant/adapter/template identity + exact token check | Quota eviction respecting `flock` leases | Omit `--prefix-index-dir` (uses recompute) |
| **KV-Page Scoring Wave 7A/7B** | In-RAM decode visibility only (`M=1` linear `F16`/`Q8_0`); zero cross-request sharing | Ephemeral per-sequence page summaries | Set `TRIPI_KV_PAGE_MODE=off` (default) |
