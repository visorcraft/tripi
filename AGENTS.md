# TriPi Agent & Contributor Guide (`AGENTS.md`)

TriPi is a C11 and Vulkan SPIR-V heterogeneous 5-complex inference engine for CIX P1 (Sky1 / CD8180) systems (8x Cortex-A720 + 4x Cortex-A520 + Zhouyi V3 NPU + Mali-G720 GPU + Linlon VPU).

## Repository Layout

- `csrc/`: Core C11 inference engine, shared runtime services (`tripi_executor`, `tripi_arena`, `tripi_vk_common`, `tripi_placement`, `tripi_spec_econ`, `tripi_spec_moe_mask.h`, `tripi_moe_prune.h`, `tripi_stream_policy`, `tripi_kv_hadamard`, `tripi_mkkv`), GGUF/SafeTensors loaders, model backends (`tripi_v4_*`, `tripi_gemma4`, `tripi_nemotron_h`, `tripi_nh_quant.inc`, `tripi_flung`, `tripi_pixel.c`, `tripi_anima_dit`, `tripi_anima_vae`, `tripi_anima_text`, `tripi_ideogram4`, `tripi_lora`, `tripi_detect`), Direct-C `/dev/aipu` NPU runtime (`tripi_npu.c`, `tripi_npu_core.c`, `tripi_anima_npu.c`), Vulkan Mali-G720 runtime (`tripi_cix`, `tripi_gpu_v4.inc`, `tripi_vision`), HTTP/1.1 + SSE/NDJSON server (`tripi_server`, `tripi_server_app`, `tripi_server_http`, `tripi_ollama`), CLI (`tripi_cli`), packers (`tripi_pack_npu`, `tripi_pack_stream`, `tripi_build_tnpu`), and benchmark runner (`tripi_bench`).
- `shaders/`: Valhall Mali-G720 GLSL compute shaders compiled to SPIR-V (`glslc`).
- `tests/`: Modular hardware verification suite (`tripi-test`, `make strict-test`, `make sanitize`).
- `tests/host/`: Host-native (x86_64/ARM64) sanitizer test suites (ASan + UBSan + LSan + TSan).
- `scripts/`: Setup, clock/governor control (`perf_mode.sh`), agentic coding gauntlet (`run_agent_gauntlet.sh`), PanVK Split-K attention crossover probe (`run_panvk_splitk_probe.sh`), and zero-dependency stdio MCP recall server (`tripi_recall_mcp.py`).
- `docs/` & `docs/models/`: Board-agnostic CIX P1 architecture, quickstart, benchmark, Ollama API, and per-model guides (`37` models / `113` targets in `bench/scoreboard.json`).
- `bench/`: Verified ARM64 benchmark scoreboards (`scoreboard.json`) and experiment logs (`iterations.jsonl`).
- `recipes/` & `driver/`: Gemma-4 mixed-precision JSON recipes and `aipu.ko` patches.

## Build & Verification Commands

### Host-Native Verification (ASan + UBSan + LSan + TSan)
Run the full **100-entry portable host verification manifest** (`86` Make targets + `3` Section-9 programs from `tests/host/run_section9_models.sh` + `1` standalone decode-acceleration sanitizer build + `10` dry runs) via `make ci-host` (`bash scripts/ci_host_suites.sh`), doc-sync hygiene via `make check-docs` (`python3 scripts/ci_check_docs.py`), and CI gate negative/safety self-tests via `make test-ci-gates` (`bash tests/host/test_ci_gates.sh`). Note that `make strict-test` executes **only** the CIX P1 hardware binary (`tripi-test`) and does **not** run host suites.

```bash
# Preferred manifest runner (reports all 100 entries separately, sanitizer modes, skips, and live tripi-test inventory):
make ci-host
make check-docs
make test-ci-gates

# Equivalent explicit commands:
make test-cascade-hybrid-unit test-qwen4-hybrid-unit test-hybridstate-route-unit \
     test-cascade-server-renderer test-r8-unit test-wire-models \
     test-stream-policy-unit test-spec-econ-unit \
     test-placement-unit test-ollama-unit test-registry-unit test-abi-smoke \
     test-abi-compat test-multi-instance test-npu-core-unit test-tnpu-small-m \
     test-sched-unit test-spec-moe-mask-unit test-kv-hadamard-unit test-kv-compact-unit \
     test-recall-pack-unit test-moe-prune-unit test-gauntlet-unit test-recall-mcp-unit \
     test-lfm3-vl-unit test-minicpmv47-unit test-mkkv-unit test-sampler-golden test-api-transcript-goldens \
     test-eval-harness-unit test-fuzz-corpus test-strict-cfg-unit \
     test-safetensors-portable-unit test-req-opts-unit test-http-framing-unit \
     test-python-abi-unit test-model-catalog-unit test-hf-quantize-unit \
     test-prompt-unit test-auth-unit test-metrics-unit test-server-lifecycle-unit \
     test-head-select-unit test-model-leases-unit test-spec-prefill-unit \
     test-recall-arbiter-unit test-sampler-controls-unit test-sched-fairness-unit \
     test-embed-static-unit test-recall-isolation-unit test-prefix-index-unit \
     test-packaging-unit test-server-models-unit test-grammar-unit \
     test-sampler-ext-unit test-episodic-archive-unit test-mkkv-route-unit \
     test-jinja-unit test-server-admin-unit test-gen-compat-unit \
     test-upload-unit test-tls-unit test-responses-unit \
     test-anthropic-gemini-unit test-fim-ctx-unit test-lora-registry-unit \
     test-embed-contextual-unit test-bert-encoder-unit test-container-unit \
     test-kv-batch-unit test-ollama-hub-unit test-kv-page-unit \
     test-rerank-migrate-unit test-artifacts-fetch-unit test-fanout-unit \
     test-image-edits-unit test-pdf-webui-unit test-deploy-validation-unit \
     test-perf-spec-train-unit test-distributed-unit test-audio-video-unit \
     test-whisper-kokoro-unit test-wan21-unit \
     test-v4-families-unit test-server-e2e-unit test-mm-mhsp-v3-unit
bash tests/host/run_section9_models.sh
bash scripts/run_agent_gauntlet.sh --dry-run
bash scripts/run_agent_gauntlet.sh --recall-eval --dry-run
bash scripts/run_agent_gauntlet.sh --recall-eval-matrix --dry-run
bash scripts/run_panvk_splitk_probe.sh --dry-run
bash scripts/run_gemma4_spec_prefill_probe.sh --dry-run
bash scripts/run_mkkv_vs_text_probe.sh --dry-run
bash scripts/run_embed_eval_probe.sh --dry-run
bash scripts/run_deploy_validation.sh --dry-run
bash scripts/run_t2_bottleneck_probe.sh --dry-run
PYTHONDONTWRITEBYTECODE=1 python3 tools/replica_router/router.py --probe-economics --json
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Icsrc tests/host/test_decode_accel_unit.c csrc/tripi_sampler.c \
    -lm -o /tmp/test_decode_accel_unit && /tmp/test_decode_accel_unit && rm -f /tmp/test_decode_accel_unit
```

### ARM64 Cross-Compile Check (on x86_64 host)
Note: x86_64 runs portable host tests and AArch64 cross-checks only (`170` Makefile-derived C translation units, `33` Valhall SPIR-V shaders, AArch64 `-Wl,--no-undefined` cross-link, and 100% ELF reachability); unconditional NEON and ARM FP16 paths preclude treating x86_64 as a production build.
```bash
# Full Makefile-derived AArch64 cross-check (with .inc dependency awareness and unique /tmp outputs):
make ci-crosscheck

# Single-file spot check:
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Wno-unused-function -I csrc -c <file.c> -o /tmp/chk_<unique>.o
```

### CIX P1 Hardware Build & Gate (ARM64)
Execute on a trusted CIX P1 (Sky1 / CD8180) board and record status (`PENDING` / `FAILED` / `MEASURED`) using the template in `docs/CI_AND_TESTING.md`. `csrc/tripi_test.c` has `79` live registered cases (`32` model-dependent); a registration count never establishes a passing board run. Keep `TRIPI_MODELS_DIR=/nonexistent` strictly local to `anima_dit_unit` in `Makefile`'s `sanitize` target.
```bash
make -j8 WERROR=1        # Release build with opt-in -Werror (LTO=1 default; LTO=0 for fast dev builds; PGO=gen/use supported)
make strict-test         # CIX P1 hardware verification suite ONLY (zero skipped/failed; --filter asserts nonzero selection)
make sanitize WERROR=1   # ARM64 ASan + UBSan suite (55 filtered cases)
make bench               # Fleet benchmark scoreboard
./build/tripi-bench --paired-ab <target> --env-a "..." --env-b "..." --blocks 2 --aa-blocks 3
```

## Critical ABI, Concurrency & Safety Invariants

1. **Versioning & Public ABI:**
   - Keep `VERSION` and `csrc/tripi_version.h` (`TRIPI_VERSION_MAJOR/MINOR/PATCH`, `TRIPI_VERSION`) strictly synchronized.
   - Preserve the `312`-byte `TriPiStreamStats` ABI layout (compile-time asserted).
   - Keep `csrc/exports/libtripi_engine.map` strictly at the `25` explicit public `tripi_engine_abi.h` symbols: never add wildcards (`*`) or internal/test symbols (`for_test`, `tripi_eng_*`). Verify via `make test-abi-smoke` and `make check-docs`.
2. **Runtime Services & Concurrency:**
   - Prefer shared `TriPiExecutor`, `TriPiArena`, and `TriPiVkCommon` services; never call `abort()` or `exit()` from library code.
   - Preserve lock and affinity contracts: per-context `TriPiCixCtx` mutexes `ctx->pool_mu` (held across `tripi_head_launch()` -> `tripi_head_wait()`) and `ctx->shb_mu` (shared-expert GPU bank lifecycle) in `csrc/tripi_cix.c`, plus per-executor affinity table (`ex->aff_mu` / `ex->aff_entries`) in `csrc/tripi_executor.c`.
   - Callback-supplied `nt` is authoritative in `tripi_executor_split_range(ex, tid, nt, ...)` / `tripi_v4_split_range_nt(rt, tid, nt, ...)`; `nt <= 1` must short-circuit to `[0, total)` without consulting global pool state.
3. **Fault Isolation & Timeout Quarantine:**
   - GPU head failure (`gid[i] < 0`) must fall back to full-vocab CPU scan (`0..vocab`), never a partial CPU slice.
   - Mid-chain GPU errors/timeouts (bounded at `4.0 s`, strictly below the `10 s` default NPU deadline) must set `ctx->gc_faulted = 1` on `TriPiCixCtx` and drain remaining NPU doorbells without scattering or reusing uncertain GPU buffers.
   - GPU head timeouts (`5.0 s`) must set `ctx->gpu_head_faulted = 1` on `TriPiCixCtx` and check quarantine before writing `ctx->b_xq.map`/`ctx->b_xs.map`.
   - Vision GPU fence/reset/timeout failures (`5.0 s`) must set `gpu->faulted = 1`, skip GPU mirroring/submission on subsequent calls, and fall back to full CPU projection.
4. **CIX P1 Board Safety Rules:**
   - **Never** write to `/sys/class/devfreq/*aipu*` (causes kernel lockup).
   - **Never** send `kill -9` (`SIGKILL`) to an active PanVK GPU process. Subprocess server teardown (`test_stop_server_safe` in `csrc/tripi_test.c`) must send `SIGTERM` -> bounded grace wait -> `SIGINT` -> bounded second wait -> on hang report live PID, fail the case, mark `g_board_unsafe`, and stop dependent hardware tests while leaving the process running.
   - Always restore normal clocks with `./scripts/perf_mode.sh off` after benchmarking.
   - Keep untrusted PR code strictly off CIX P1 hardware runners.
5. **Configuration Precedence & Feature Gating:**
   - Expose one authoritative option per behavior using `explicit CLI/API > config file > TRIPI_<AREA>_<NAME> env > arch/library default` (see `docs/CI_AND_TESTING.md`).
   - Preserve existing defaults; gate new behavior that alters results, resource use, or exposure behind opt-in controls. Safety fixes apply unconditionally.
6. **Documentation & Release Hygiene:**
   - Keep all public documentation CIX P1 (Sky1 / CD8180) board-agnostic; avoid referencing internal hostnames or over-mentioning a single SBC brand.
   - Never fabricate weights, mocks, or benchmark numbers.
   - **Closed KV-Page Scoring road (do not re-run, do not pursue):** Wave 7B `Qwen3-30B-A3B` CPU `Q8_0` board results are recorded in `docs/KV_PAGE_SCORING.md` §9. The experiment answered its question: sparse decode can be faster, and GQA-pooled min-max page scoring is not quality-safe at `12K–16K`. Keep `TRIPI_KV_PAGE_MODE` default `off`. Do **not** promote `TRIPI_KV_PAGE_BUDGET=0.20` or `0.50`. Do **not** repeat the `5.6K` / `12K–16K` probes, the `budget=0.50` retrieval follow-up, budget sweeps, `64K` extensions, per-head scorer follow-ons, or Wave 8A/8B expansions of this road. `12K` `budget=0.20` lost byte-exact parity; `12K` `budget=0.50` recovered one retrieval prompt and still dropped a head (`worst_min=0.0014`). The unfinished `16K` `budget=0.50` pass was cancelled; do not restart it. Long context stays on the existing bounded-KV + MongrelDB recall stack (`docs/LONG_CONTEXT_AND_RECALL.md`). Leave the opt-in code in tree. CPU `O(N^2)` prefill is ~15 min per `12K` pass and ~26 min per `16K` pass. `tripi-cli` checks `SIGINT`/`SIGTERM` only on decode tokens, so a mid-prefill stop cannot wait for graceful cancel.
   - **Mandatory Scoreboard & Catalog Update for New/Optimized Models:** Whenever a new model achieves optimal performance, always add its `tripi-bench` target(s) in `csrc/tripi_bench.c`, run them on CIX P1 hardware (`./scripts/perf_mode.sh on`, then `off`), merge the live JSON output into `bench/scoreboard.json` (keeping `total_models` and `total_targets` synchronized), and update `docs/models/<slug>.md`, `docs/models/README.md`, `docs/BENCHMARKS.md`, and `README.md`.
   - Sign all commits and release tags with GPG (`git commit -S`, `git tag -s`) and verify `git diff --check` before pushing.
