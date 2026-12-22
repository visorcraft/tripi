# TriPi Reference Evaluation Harness (`scripts/eval/`)

Portable accuracy, perplexity, aligned logit/KL divergence, and `lm-eval-harness` verification tooling for CIX P1 (Sky1 / CD8180) inference validation (Roadmap Task A6).

## Design Principle: Strict Separation of Host vs. Board Measurements

Every evaluation artifact explicitly records its `measurement_origin`:

- `"host_reference"`: Portable host reference traces (FP32 reference runtime, analytical checks, or host-only verification).
- `"board_tripi_engine"`: Real CIX P1 TriPi engine measurements collected via `board_eval_driver.py` against `tripi-cli` or `tripi-server`.
- `"board_tripi_driver_dry_run"`: Command and manifest dry-run plans (all runtime metrics explicitly `null`).

Host reference checks and real CIX P1 hardware measurements are never conflated or substituted for one another, and unavailable metrics (such as raw logit rows on endpoints that do not yet expose them) are reported explicitly as `null` / `"unavailable"`.

## Components

1. **[ref_eval.py](ref_eval.py)** (Portable host verifier, Python 3 stdlib only):
   - **`ppl`**: Computes IEEE-754 float64 log-sum-exp perplexity over strided, overlap-masked causal LM logit traces, enforcing finite logits and emitting a canonical SHA-256 reference hash.
   - **`compare`**: Verifies tokenizer identity (`tokenizer_id`, `tokenizer_sha256`, `vocab_size`, `bos_token_id`, `eos_token_id`, `add_bos`), exact token alignment, BOS placement, and mask alignment before measuring per-row `max_abs_logit_diff`, `mean_abs_logit_diff`, `rmse`, `mean_kl_fwd`, `max_kl_fwd`, `mean_kl_rev`, `mean_jsd`, `min_cosine`, `top1_agreement`, `top5_overlap`, and perplexity deviation against pre-declared tolerances.
   - **`verify-windows`**: Checks strided causal context window partitioning (`1 <= stride < context_len`), proving every target token in `token_ids[1:]` is scored exactly once with overlapping prefix targets masked (`-100`).
   - **`TriPiLmEvalAdapter`**: Portable `lm-eval-harness` adapter implementing `loglikelihood`, `loglikelihood_rolling`, and `generate_until` with BOS validation, context/continuation alignment, continuation-only masking, and optional native `lm_eval.api.model.LM` wrapping (`create_native_lm_eval_model`).

2. **[board_eval_driver.py](board_eval_driver.py)** (Separate CIX P1 TriPi hardware driver):
   - Drives real `tripi-cli` (`tokenize`, `prefill`, `step`, `accel`) and `tripi-server` (`batch`) runs using the exact pinned `prompt_text` and `token_ids` from the evaluation manifest.
   - Verifies TriPi's live tokenization matches the pinned reference `token_ids` bit-for-bit before passing.
   - Enforces CIX P1 safety: never sends `SIGKILL` (`kill -9`) to potentially PanVK-active processes and never writes to `/sys/class/devfreq/*aipu*`.

## Pre-Declared Tolerance Profiles

Tolerances are declared **before** comparing candidate outputs against a pinned FP32 reference:

| Profile | `max_abs_logit_diff` | `mean_kl` | `max_kl` | `ppl_rel_diff` | `top1_agreement` | `min_cosine` |
|---|---:|---:|---:|---:|---:|---:|
| `fp32_ref` | `1e-4` | `1e-6` | `1e-5` | `1e-4` | `1.00` | `0.99999` |
| `bf16` | `0.15` | `0.01` | `0.05` | `0.01` | `0.98` | `0.999` |
| `q8_0` | `0.25` | `0.02` | `0.10` | `0.02` | `0.95` | `0.998` |
| `q4_k_m` | `1.00` | `0.15` | `0.75` | `0.05` | `0.85` | `0.990` |
| `iq2_iq3` | `2.00` | `0.35` | `1.50` | `0.12` | `0.75` | `0.975` |

Override any threshold explicitly with `--tolerances-json <file.json>`.

## Usage

```bash
# 1. Verify strided causal window coverage
python3 scripts/eval/ref_eval.py verify-windows --seq-len 2048 --context-len 512 --stride 256

# 2. Compute portable perplexity and canonical reference hash
python3 scripts/eval/ref_eval.py ppl --trace ref_trace.json --out ref_ppl.json

# 3. Compare a candidate trace against a pinned reference under a declared profile
python3 scripts/eval/ref_eval.py compare --ref ref_trace.json --cand cand_trace.json \
    --profile q8_0 --out compare_report.json

# 4. Dry-run CIX P1 board driver plan
python3 scripts/eval/board_eval_driver.py --manifest manifest.json --mode prefill --dry-run

# 5. Verify live CIX P1 tokenization and prefill/step/accel/batch execution
python3 scripts/eval/board_eval_driver.py --manifest manifest.json --mode tokenize \
    --cli ./build/tripi-cli --model /path/to/model.gguf
python3 scripts/eval/board_eval_driver.py --manifest manifest.json --mode step \
    --cli ./build/tripi-cli --model /path/to/model.gguf --max-new 32
python3 scripts/eval/board_eval_driver.py --manifest manifest.json --mode accel \
    --cli ./build/tripi-cli --model /path/to/model.gguf --npu-cache /path/to/npu_dir
python3 scripts/eval/board_eval_driver.py --manifest manifest.json --mode batch \
    --server-url http://127.0.0.1:8080 --batch-size 4

# 6. Run portable host unit suite
bash tests/host/test_eval_harness_unit.sh
```

## Promotion Gate

Before promoting new quantized kernels, model conversions, or trained drafters/adapters on CIX P1:
1. Pin model, tokenizer SHA-256, dataset split, and tolerance profile.
2. Verify exact token alignment on CIX P1 via `board_eval_driver.py --mode tokenize`.
3. Capture real board outputs (`prefill`, `step`, `batch`, `accel`) and compare aligned logits/perplexity against the pinned reference using `ref_eval.py compare`, storing both reference hashes and measured deviations.
