# TriPi Agent & Contributor Guide (`AGENTS.md`)

TriPi is a C11 and Vulkan SPIR-V heterogeneous 5-complex inference engine for CIX P1 (Sky1 / CD8180) systems (8x Cortex-A720 + 4x Cortex-A520 + Zhouyi V3 NPU + Mali-G720 GPU + Linlon VPU).

## Repository Layout

- `csrc/`: Core C11 inference engine, shared runtime services (`tripi_executor`, `tripi_arena`, `tripi_vk_common`, `tripi_placement`, `tripi_spec_econ`, `tripi_spec_moe_mask.h`, `tripi_moe_prune.h`, `tripi_stream_policy`, `tripi_kv_hadamard`, `tripi_mkkv`), GGUF/SafeTensors loaders, model backends (`tripi_v2`, `tripi_qwen4.inc`, `tripi_gptoss.inc`, `tripi_gemma4`, `tripi_nemotron_h`, `tripi_nh_quant.inc`, `tripi_flung`, `tripi_pixellm`, `tripi_anima`, `tripi_ideogram4`, `tripi_lora`, `tripi_detect`), Direct-C `/dev/aipu` NPU runtime (`tripi_npu_core`, `tripi_npu_moe`, `tripi_npu_dense27b`, `tripi_npu_gemma4`, `tripi_npu_anima`), Vulkan Mali-G720 runtime (`tripi_cix`, `tripi_gpu_v4.inc`, `tripi_vision`), HTTP/1.1 + SSE/NDJSON server (`tripi_server`, `tripi_server_http`, `tripi_ollama`), CLI (`tripi_cli`), packers (`tripi_pack_npu`, `tripi_pack_stream`, `tripi_build_tnpu`), and benchmark runner (`tripi_bench`).
- `shaders/`: Valhall Mali-G720 GLSL compute shaders compiled to SPIR-V (`glslc`).
- `tests/`: Modular hardware verification suite (`tripi-test`, `make strict-test`, `make sanitize`).
- `tests/host/`: Host-native (x86_64/ARM64) sanitizer test suites (ASan + UBSan + LSan + TSan).
- `scripts/`: Setup, clock/governor control (`perf_mode.sh`), agentic coding gauntlet (`run_agent_gauntlet.sh`), PanVK Split-K attention crossover probe (`run_panvk_splitk_probe.sh`), and zero-dependency stdio MCP recall server (`tripi_recall_mcp.py`).
- `docs/` & `docs/models/`: Board-agnostic CIX P1 architecture, quickstart, benchmark, Ollama API, and per-model guides (32 models).
- `bench/`: Verified ARM64 benchmark scoreboards (`scoreboard.json`) and experiment logs (`iterations.jsonl`).
- `recipes/` & `driver/`: Gemma-4 mixed-precision JSON recipes and `aipu.ko` patches.

## Build & Verification Commands

### Host-Native Verification (ASan + UBSan + LSan + TSan)
Run all 24 host test suites from the repo root:

```bash
make test-r8-unit test-wire-models test-stream-policy-unit test-spec-econ-unit \
     test-placement-unit test-ollama-unit test-registry-unit test-abi-smoke \
     test-multi-instance test-npu-core-unit test-tnpu-small-m test-sched-unit \
     test-spec-moe-mask-unit test-kv-hadamard-unit test-kv-compact-unit \
     test-recall-pack-unit test-moe-prune-unit test-gauntlet-unit test-recall-mcp-unit \
     test-lfm3-vl-unit test-mkkv-unit
bash tests/host/run_section9_models.sh
bash scripts/run_agent_gauntlet.sh --dry-run
bash scripts/run_agent_gauntlet.sh --recall-eval --dry-run
bash scripts/run_panvk_splitk_probe.sh --dry-run
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Icsrc tests/host/test_decode_accel_unit.c csrc/tripi_sampler.c \
    -lm -o /tmp/test_decode_accel_unit && /tmp/test_decode_accel_unit && rm -f /tmp/test_decode_accel_unit
```

### ARM64 Cross-Compile Check (on x86_64 host)
```bash
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Wno-unused-function -I csrc -c <file.c> -o /tmp/chk.o
```

### CIX P1 Hardware Build & Gate (ARM64)
```bash
make -j8                 # Standard release build (LTO=1 default; pass LTO=0 for fast dev builds, PGO=gen/use supported)
make strict-test         # Full CIX P1 hardware verification suite (zero skipped/failed)
make sanitize            # ARM64 ASan + UBSan suite
make bench               # Fleet benchmark scoreboard
./build/tripi-bench --paired-ab <target> --env-a "..." --env-b "..." --blocks 2 --aa-blocks 3
```

## Critical ABI, Concurrency & Safety Invariants

1. **Versioning & Public ABI:**
   - Keep `VERSION` and `csrc/tripi_version.h` (`TRIPI_VERSION_MAJOR/MINOR/PATCH`, `TRIPI_VERSION`) strictly synchronized.
   - Preserve the `312`-byte `TriPiStreamStats` ABI layout (compile-time asserted).
   - Keep `csrc/exports/libtripi_engine.map` explicit: never add wildcards (`*`) or internal/test symbols (`for_test`, `tripi_eng_*`). Verify via `make test-abi-smoke`.
2. **Runtime Services & Concurrency:**
   - Prefer shared `TriPiExecutor`, `TriPiArena`, and `TriPiVkCommon` services; never call `abort()` or `exit()` from library code.
   - Preserve lock and TLS contracts: `g_cix_pool_mu` (held across `tripi_head_launch()` -> `tripi_head_wait()`), `g_shb_mu` (shared-expert GPU bank lifecycle), and per-executor TLS affinity table (`g_exec_tls_aff`) in `csrc/tripi_executor.c`.
   - Callback-supplied `nt` is authoritative in `v2_split_range(tid, nt, ...)`; `nt <= 1` must short-circuit to `[0, total)` without consulting global pool state.
3. **Fault Isolation & Timeout Quarantine:**
   - GPU head failure (`gid[i] < 0`) must fall back to full-vocab CPU scan (`0..vocab`), never a partial CPU slice.
   - Mid-chain GPU errors/timeouts (bounded at `4.0 s`, strictly below the `10 s` default NPU deadline) must set `S.gc_faulted = 1` and drain remaining NPU doorbells without scattering or reusing uncertain GPU buffers.
   - GPU head timeouts (`5.0 s`) must set `S.gpu_head_faulted = 1` and check quarantine before writing `S.b_xq.map`/`S.b_xs.map`.
   - Vision GPU fence/reset/timeout failures (`5.0 s`) must set `gpu->faulted = 1`, skip GPU mirroring/submission on subsequent calls, and fall back to full CPU projection.
4. **CIX P1 Board Safety Rules:**
   - **Never** write to `/sys/class/devfreq/*aipu*` (causes kernel lockup).
   - **Never** send `kill -9` to an active PanVK GPU process.
   - Always restore normal clocks with `./scripts/perf_mode.sh off` after benchmarking.
5. **Documentation & Release Hygiene:**
   - Keep all public documentation CIX P1 (Sky1 / CD8180) board-agnostic; avoid referencing internal hostnames or over-mentioning a single SBC brand.
   - Never fabricate weights, mocks, or benchmark numbers.
   - **Mandatory Scoreboard & Catalog Update for New/Optimized Models:** Whenever a new model achieves optimal performance, always add its `tripi-bench` target(s) in `csrc/tripi_bench.c`, run them on CIX P1 hardware (`./scripts/perf_mode.sh on`, then `off`), merge the live JSON output into `bench/scoreboard.json` (keeping `total_models` and `total_targets` synchronized), and update `docs/models/<slug>.md`, `docs/models/README.md`, `docs/BENCHMARKS.md`, and `README.md`.
   - Sign all commits and release tags with GPG (`git commit -S`, `git tag -s`) and verify `git diff --check` before pushing.
