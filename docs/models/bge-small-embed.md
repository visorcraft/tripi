# BGE-Small-EN-v1.5 (NEON Bidirectional BERT Embeddings)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | GGUF `F32` (`bge-small-en-v1.5-f32.gguf`, `133 MB`; `F16` and `Q8_0` BERT/XLM-R GGUFs also supported) |
| **Architecture / Params** | `bert` (`33.4M` bidirectional WordPiece encoder, `12` layers, `H=384`, `12` heads, max `512` tokens; `csrc/tripi_bert_enc.{h,c}` with ARMv9.2 NEON `F32`/`F16`/`Q8_0` SDOT + `TriPiExecutor` parallelism) |
| **RAM Footprint** | `117.8 MiB` RSS / `121.2 MiB` peak HWM (`8x Cortex-A720`) |
| **NPU / Stream Prep** | None (pure-C11 ARMv9.2 NEON bidirectional encoder on `8x Cortex-A720`) |
| **API / Recall Features** | OpenAI `POST /v1/embeddings` and Ollama `POST /api/embed` (`--model-role embed`, L2-normalized vectors, micro-batching, recall vector migration via `/v1/admin/recall/migrate`) |
| **Best Verified Throughput (`runs=3`)** | **`106.58 tok/s`** (`4,803.89 ms` median at full `seq_len=512`, `H=384`, `cos = 1.000000` vs PyTorch `transformers.AutoModel`) |

## Optimal Setup & Commands

### Preparation

Download `bge-small-en-v1.5-f32.gguf` (or convert any HuggingFace BERT/XLM-R encoder to GGUF with `build/tripi-quantize`).

### Recommended `tripi-server`

```bash
# Standalone embedding server (strict bidirectional encoder role)
./build/tripi-server -m /path/to/bge-small-en-v1.5-f32.gguf \
  --model-role embed --threads 8 \
  --host 127.0.0.1 --port 8000

# OpenAI-compatible embeddings request
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-small-en-v1.5","input":["A cat sits on a mat.","A kitten rests on a rug.","Quantum chromodynamics."]}'

# Ollama-compatible embeddings request (cosine 1.000000 parity with /v1/embeddings)
curl -s http://127.0.0.1:8000/api/embed \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-small-en-v1.5","input":["A cat sits on a mat."]}'
```

## Mode & Speed Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, `8x Cortex-A720`, `warmup_runs=1`, `runs=3`, full `seq_len=512`, `H=384`, `neon_simd=true`) from [`bench/scoreboard.json`](../../bench/scoreboard.json).

| Target | Mode | `seq_len` / `H` | Load (ms) | Embed Med (ms) | Throughput (tok/s) | RSS / Peak HWM (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `bge-small-embed` | `8x A720` NEON `F32` | `512` / `384` | `83.18` | `4,803.89` | **`106.58`** | `117.8 / 121.2` |

## Model-Specific Notes & Gotchas

- **Bit-exact PyTorch parity on CIX P1:** Gate 3 live silicon verification against `transformers.AutoModel` confirmed **`cos = 1.000000`** across all test sentences, strict unit L2 norms (`[1.0, 1.0, 1.0]`), semantic ordering (`cos(cat, kitten) = 0.7610 > cos(cat, QCD) = 0.3571`), and `cos = 1.000000` agreement between `/v1/embeddings` and `/api/embed`.
- **Fail-closed role enforcement:** Bidirectional BERT/XLM-R models load cleanly under `--model-role embed` (or via a multi-model `--models-config` catalog alongside a chat LLM and cross-encoder reranker) and refuse cross-encoder `/v1/rerank` requests with `HTTP 400` instead of returning nonsensical scores.
- **Tiny footprint for co-residency:** At `117.8 MiB` RSS (`83.2 ms` load), `bge-small-en-v1.5` co-resides effortlessly alongside 9B–35B chat models on 32 GB CIX P1 boards. See [Embeddings & Encoders](../EMBEDDINGS_AND_ENCODERS.md).
