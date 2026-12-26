# MS-MARCO MiniLM-L-6-v2 (Cross-Encoder Reranker)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `F32` (`ms-marco-MiniLM-L-6-v2-f32.gguf`, `91.3 MB`; `F16` and `Q8_0` BERT cross-encoders also supported) |
| **Architecture / Params** | `bert-rerank` (`22.7M` 6-layer bidirectional cross-encoder, `H=384`, `12` heads, `pooler.dense + tanh()` + classification head `num_classes=1`; `csrc/tripi_rerank.{h,c}` + `csrc/tripi_bert_enc.{h,c}`) |
| **RAM Footprint** | `72.5 MiB` RSS / `72.5 MiB` peak HWM (`8x Cortex-A720`) |
| **NPU / Stream Prep** | None (pure-C11 ARMv9.2 NEON on `8x Cortex-A720`) |
| **API Features** | `POST /v1/rerank` and `POST /rerank` (`--model-role rerank`), joint `(query, document)` cross-attention scoring, deterministic sorting, `top_n` truncation, optional document return |
| **Best Verified Throughput (`runs=3`)** | **`306.97 ms`** for `8` documents (**`38.37 ms/doc`**, **`26.06 docs/s`**); `max_abs_diff = 1.91e-11` vs PyTorch `AutoModelForSequenceClassification` |

## Optimal Setup & Commands

### Preparation

Place `ms-marco-MiniLM-L-6-v2-f32.gguf` under `$TRIPI_MODELS_DIR/rerankers/ms-marco-MiniLM-L-6-v2/` (or pass its path directly with `-m` or inside a multi-model `--models-config` catalog).

### Recommended `tripi-server`

```bash
# Standalone cross-encoder reranking server
./build/tripi-server -m /path/to/ms-marco-MiniLM-L-6-v2-f32.gguf \
  --model-role rerank --threads 8 \
  --host 127.0.0.1 --port 8000

# Rerank candidate passages (supported on both /v1/rerank and /rerank)
curl -s http://127.0.0.1:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ms-marco-MiniLM-L-6-v2",
    "query": "What is the capital of France?",
    "documents": [
      "Bananas are yellow tropical fruit.",
      "Paris is the capital and largest city of France.",
      "Rust compiles to native machine code."
    ],
    "top_n": 2
  }'
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x Cortex-A720`, `warmup_runs=1`, `runs=3`, `8` candidate documents) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | Docs | Load (ms) | Rerank Med (ms) | ms / Doc | Docs / s | RSS / Peak HWM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `minilm-rerank` | `8x A720` NEON `F32` | `8` | `26.72` | **`306.97`** | **`38.37`** | **`26.06`** | `72.5 / 72.5` |

## Model-Specific Notes & Gotchas

- **Exact PyTorch sequence-classification parity:** Gate 3 live silicon verification on CIX P1 confirmed **`max_abs_diff = 1.91e-11`** against `transformers.AutoModelForSequenceClassification` (with `pooler.dense + tanh()` activation), ranking the relevant Paris document at `0.999773` vs `0.000015` for distractors on both `/v1/rerank` and `/rerank`.
- **Co-residency with chat + embedding models:** Requiring only `72.5 MiB` RSS and `26.7 ms` load time, `ms-marco-MiniLM-L-6-v2` runs smoothly alongside both a primary LLM and `bge-small-en-v1.5` in a single multi-model `tripi-server` catalog.
- **Role safety:** Non-reranker embedding models are rejected fail-closed (`HTTP 400`) on `/v1/rerank` to prevent silent garbage scores. See [Rerank & Recall Migration](../RERANK_AND_RECALL_MIGRATION.md).
