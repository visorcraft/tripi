# EcoSlop-9B (`ecogpt/dualdet-v3-9b`)

[Model Index](README.md) | [TriPi Documentation](../../README.md)

**Upstream Model & Attribution:** Built by **[EcoGPT](https://ecogpt.com)** and released as [`ecogpt/dualdet-v3-9b`](https://huggingface.co/ecogpt/dualdet-v3-9b) (Qwen3.5-9B-Base + rank-32 LoRA + `MultiScalePool` + 3 calibrated MLP classification heads for AI-text & humanized-AI detection).

## At-a-Glance Card

| Property | Value |
| :--- | :--- |
| **Quant / Format** | Offline-merged GGUF `Q8_0` (`9.11 GiB`, accuracy reference) & `Q4_K_M` (`5.43 GiB`, NPU-accelerated), OR unmerged `Qwen3.5-9B-Base` GGUF + runtime `--lora dualdet_v3.safetensors` (`587 MiB`) |
| **Architecture / Params** | `qwen35` (9B hybrid: 32 layers = 24 GDN + 8 Gated Full-Attn 3:1, `H=4096`, `FF=12288`) + `MultiScalePool` (`attn_pool`, `mean_pool`, `last_pool`, `fuse`) + 3 MLP heads (`head_gz5`, `head_pg41`, `head_origin`) with Platt calibration |
| **RAM + NPU WBUF Footprint** | NPU `accel-q4` (fastest): `3,485.0 MiB` (`3.40 GiB`) RSS + `1,600.0 MiB` (`1.56 GiB`) WBUF; Merged `cpu-q8` (highest accuracy): `7,612.6 MiB` RSS; Runtime LoRA `lora-q8`: `8,129.0 MiB` RSS |
| **NPU / Stream Prep** | Reuses prebuilt weight-free `tripi_dense27b_smolswarm-9b_q4t_ff5632_attn4096_wo1536_hdmd0.tnpu.gz` from [`v1.9.0` release](https://github.com/visorcraft/tripi/releases/tag/v1.9.0) + `tripi-pack-npu --mode dense-q4t --ff-npu 5632 --attn-npu 4096 --wo-npu 1536` |
| **Serving / Runtime LoRA** | Pure-C `POST /v1/detect` endpoint (single `text` or batch `texts[1..16]`, strict UTF-8 / 24,000 UTF-16 units / 4,000-word validation, `<= 160,000` bytes, raw-input SHA-256, never logs/echoes user text) + universal BF16 BFMMLA runtime `--lora` |
| **Best Verified `pp512` / `pp1536` / Throughput** | **`47.23 tok/s`** (`pp512`) / **`46.05 tok/s`** (`pp1536`) NPU `accel-q4` (**`5.46 docs/min`** @ 512 tok, `10.99 s/doc`) | `42.88` / `41.88 tok/s` `cpu-q8` (`max |dp| = 0.0031` vs BF16) | `41.41` / `40.53 tok/s` `lora-q8` (`max |dp| = 0.0026` vs BF16) |

## Optimal Setup & Commands

### 1. Download Upstream Adapter & Heads (`ecogpt/dualdet-v3-9b`)

Download `dualdet_v3.safetensors`, `meta.json`, and `adapter_config.json` from [`ecogpt/dualdet-v3-9b`](https://huggingface.co/ecogpt/dualdet-v3-9b) into `/path/to/ecoslop-9b/`.

- **Zero-merge path (recommended for quick start):** Download an unmerged `Qwen3.5-9B-Base` GGUF (`Q8_0` or `Q4_K_M`) and pass `--lora /path/to/ecoslop-9b/dualdet_v3.safetensors --detect-heads /path/to/ecoslop-9b/dualdet_v3.safetensors`. TriPi automatically applies the Qwen3.5 GDN V-head layout transform and converts LoRA matrices to `BF16` for hardware `BFMMLA` acceleration (`41.41 tok/s` on `Q8_0`, within `3.4%` of offline-merged `Q8_0`).
- **Offline-merged + NPU path (recommended for maximum throughput & lowest RAM):** Fold the 248 LoRA pairs (`scale = 64 / 32 = 2.0`) into `Qwen/Qwen3.5-9B-Base`, convert to GGUF (`Q8_0` or `Q4_K_M`), and pack the Zhouyi V3 NPU cache for `Q4_K_M`:

```bash
./build/tripi-pack-npu --mode dense-q4t \
  -m /path/to/ecoslop-9b/EcoSlop-9B-Q4_K_M.gguf \
  -o /path/to/ecoslop-9b/npu-q4t \
  --ff-npu 5632 --attn-npu 4096 --wo-npu 1536 --threads 8

gunzip -c tripi_dense27b_smolswarm-9b_q4t_ff5632_attn4096_wo1536_hdmd0.tnpu.gz \
  > /path/to/ecoslop-9b/npu-q4t/tripi_dense27b.tnpu
```

### 2. Recommended `tripi-cli`

```bash
# Fastest & lowest RAM: Merged Q4_K_M + Zhouyi V3 NPU (47.23 pp512, 3.40 GiB RSS)
./build/tripi-cli -m /path/to/ecoslop-9b/EcoSlop-9B-Q4_K_M.gguf \
  --detect-heads /path/to/ecoslop-9b/dualdet_v3.safetensors \
  --threads 7 -p "Paste or pipe document text here..."

# Highest accuracy reference: Merged Q8_0 CPU (42.88 pp512, max |dp| = 0.0031 vs BF16)
./build/tripi-cli -m /path/to/ecoslop-9b/EcoSlop-9B-Q8_0.gguf \
  --detect-heads /path/to/ecoslop-9b/dualdet_v3.safetensors \
  --threads 8 -p "Paste or pipe document text here..."

# Zero-merge runtime LoRA on unmerged Qwen3.5-9B-Base Q8_0 (41.41 pp512, max |dp| = 0.0026 vs BF16)
./build/tripi-cli -m /path/to/ecoslop-9b/Qwen3.5-9B-Base-Q8_0.gguf \
  --lora /path/to/ecoslop-9b/dualdet_v3.safetensors \
  --detect-heads /path/to/ecoslop-9b/dualdet_v3.safetensors \
  --threads 8 -p "Paste or pipe document text here..."
```

### 3. Recommended `tripi-server` (`POST /v1/detect`)

```bash
./build/tripi-server -m /path/to/ecoslop-9b/EcoSlop-9B-Q4_K_M.gguf \
  --detect-heads /path/to/ecoslop-9b/dualdet_v3.safetensors \
  --threads 7 --host 127.0.0.1 --port 8080

# Single document
curl -s http://127.0.0.1:8080/v1/detect \
  -H 'Content-Type: application/json' \
  -d '{"text":"Document text to classify..."}'

# Batch (up to 16 texts)
curl -s http://127.0.0.1:8080/v1/detect \
  -H 'Content-Type: application/json' \
  -d '{"texts":["First passage...","Second passage..."]}'
```

## Mode, Speed & Accuracy Trade-Offs

Verified on 32 GB CIX P1 (`./scripts/perf_mode.sh on`, 3 isolated runs/target) from [`bench/scoreboard.json`](../../bench/scoreboard.json), with parity measured against the upstream PyTorch BF16 reference across 8 diverse fixtures (`L = 23..1536` tokens).

| Target | Mode | `pp512` (tok/s) | `pp1536` (tok/s) | `head` (`512` / `1536`) | `doc` (`512` / `1536`) | `docs/min` (`512` / `1536`) | Parity vs BF16 (`max \|dp\|`) | RSS + WBUF (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ecoslop-9b-accel-q4` | Merged `Q4_K_M` + NPU | **`47.23`** (`+44.4%`) | **`46.05`** | `154.1 / 429.3 ms` | **`10.99 / 33.79 s`** | **`5.46 / 1.78`** | `0.0384` (`mean 0.0100`, 8/8 exact) | **`3,485.0 + 1,600.0`** |
| `ecoslop-9b-cpu-q8` | Merged `Q8_0` CPU | `42.88` | `41.88` | `179.8 / 516.9 ms` | `12.12 / 37.19 s` | `4.95 / 1.61` | **`0.0031`** (8/8 exact) | `7,612.6 + 0` |
| `ecoslop-9b-lora-q8` | Unmerged `Q8_0` + BF16 LoRA | `41.41` | `40.53` | `149.1 / 439.5 ms` | `12.54 / 38.39 s` | `4.78 / 1.56` | **`0.0026`** (8/8 exact) | `8,129.0 + 0` |
| `ecoslop-9b-cpu-q4` | Merged `Q4_K_M` CPU | `32.71` | `32.17` | `154.1 / 414.0 ms` | `15.81 / 48.16 s` | `3.80 / 1.25` | `0.0117` (8/8 exact) | `4,670.6 + 0` |
| `ecoslop-9b-lora-q4` | Unmerged `Q4_K_M` + BF16 LoRA | `31.37` | `30.83` | `150.6 / 416.7 ms` | `16.47 / 50.23 s` | `3.64 / 1.19` | `0.0084` (8/8 exact) | `5,129.7 + 0` |

## Model-Specific Notes & Gotchas

- **Zero double-application on merged GGUFs:** `--detect-heads dualdet_v3.safetensors` loads only the 24 `pool.*` and `head_*` tensors and ignores the 496 LoRA tensors, so offline-merged `EcoSlop-9B-{Q8_0,Q4_K_M}.gguf` never double-applies LoRA. Only pass `--lora` when running on an unmerged `Qwen3.5-9B-Base` GGUF.
- **Automatic NPU bypass with runtime LoRA:** When `--lora` is active, TriPi automatically bypasses packed NPU caches (because NPU weights do not include dynamic LoRA deltas) and runs the backbone on CPU with `BF16` `BFMMLA` LoRA acceleration (`+11%` faster and `2x` smaller LoRA RAM than `F32`, within `0.0001` probability difference). Set `TRIPI_LORA_F32=1` to force `F32` LoRA math.
- **Privacy & input validation:** `POST /v1/detect` enforces strict UTF-8 (rejects surrogates and overlong encodings), `<= 24,000` UTF-16 code units, `<= 4,000` words, and `<= 160,000` request bytes (`413`), hashes the raw unstripped input to `text_sha256`, and never logs or echoes user text.
