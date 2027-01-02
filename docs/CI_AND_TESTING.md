# CI, Testing & CIX P1 Hardware Gate

This guide defines the authoritative portable verification manifest, AArch64 cross-compilation gate, read-only PR CI workflow, configuration precedence rules, safe board teardown contract, and CIX P1 hardware gate record format for **TriPi**.

---

## 1. Portable vs. CIX P1 Hardware Verification

TriPi separates **portable host verification** from **CIX P1 (Sky1 / CD8180) hardware verification**:

- **Portable x86_64 CI is NOT a production build.** Unconditional ARMv9.2 NEON and ARM FP16 code paths in the core runtime preclude treating x86_64 compilation or tests as a production target. x86_64 runners execute portable sanitizer/TSan host unit tests, ABI/export checks, dry runs, and AArch64 (`cortex_a720`) cross-compilation checks only.
- **`make strict-test` does NOT run host suites.** `make strict-test` executes `./build/tripi-test --strict-board` (the native ARM64 CIX P1 hardware & model verification binary) and fails if any registered case skips. Portable host sanitizer and TSan suites run separately via `make ci-host` (`bash scripts/ci_host_suites.sh`).
- **A live registration count cannot establish a passing board result.** `scripts/ci_host_suites.sh` inspects `csrc/tripi_test.c` to report live registration counts and model-dependent inventory (`79` registered cases at baseline), while explicitly marking board execution status as pending until measured on CIX P1 hardware.
- **Untrusted PR code never runs on hardware runners.** Pull requests run exclusively on read-only GitHub-hosted portable runners (`.github/workflows/ci.yml`). Real CIX P1 hardware gates run only via manual or trusted maintainer execution.

---

## 2. Authoritative Host Verification Manifest (`make ci-host`)

Run the complete portable host manifest from the repository root:

```bash
make ci-host
# equivalent to (runs min(4, nproc) jobs in parallel with deterministic manifest ordering;
# override via --jobs N or TRIPI_CI_JOBS=N, or use --jobs 1 for serial execution):
bash scripts/ci_host_suites.sh
```

`scripts/ci_host_suites.sh` verifies `VERSION` / `csrc/tripi_version.h` sync, explicit `csrc/exports/*.map` hygiene across all `8` DSO export maps (strictly `25` public symbols in `csrc/exports/libtripi_engine.map`), bidirectional manifest completeness against `Makefile` (+ `mk/*.mk`) and `tests/host/run_section9_models.sh`, and `TRIPI_MODELS_DIR=/nonexistent` locality (strictly local to `anima_dit_unit` in `mk/sanitize.mk`'s `sanitize` target, never exported globally). It runs and reports all **100 manifest entries** separately with sanitizer mode tracking and unexpected-skip detection:

### 2.1 Make Host Targets (86 Entries)

| # | Make Target | Sanitizer / Verification Mode |
|---:|---|---|
| 1 | `test-cascade-hybrid-unit` | ASan + UBSan + LSan (Cascade 3 `CHSP` v1 hybrid-state codec, validation, restore & attention-only zeroing) |
| 2 | `test-qwen4-hybrid-unit` | ASan + UBSan + LSan (Qwen4 `MHSP` v1 hybrid-state codec, validation, restore & `qsa_only` zeroing) |
| 3 | `test-hybridstate-route-unit` | ASan + UBSan + LSan, TSan (bounded tenant-scoped hybrid page cache, `256 MiB` load cap, admission, lease & shutdown guards) |
| 4 | `test-cascade-server-renderer` | ASan + UBSan + LSan (Cascade server renderer contract, unique prefix locator, token SHA-256 & cache copy isolation) |
| 5 | `test-r8-unit` | ASan + UBSan + LSan, TSan |
| 6 | `test-wire-models` | ASan + UBSan + LSan |
| 7 | `test-stream-policy-unit` | ASan + UBSan + LSan, TSan (`+liburing` variant when `<liburing.h>` present; required in CI via `--require-uring`) |
| 8 | `test-spec-econ-unit` | ASan + UBSan + LSan |
| 9 | `test-placement-unit` | ASan + UBSan + LSan |
| 10 | `test-ollama-unit` | ASan + UBSan + LSan, TSan |
| 11 | `test-registry-unit` | ASan + UBSan + LSan, TSan |
| 12 | `test-abi-smoke` | Release + ASan + UBSan + LSan (`libtripi_engine.so.1` SONAME, `$ORIGIN` RPATH, staged install/uninstall, external client, v1.0 legacy binary compat) |
| 13 | `test-abi-compat` | ASan + UBSan + LSan (frozen v1.0 LP64 layout/padding + v1.1 versioned options) |
| 14 | `test-multi-instance` | ASan + UBSan + LSan, TSan |
| 15 | `test-npu-core-unit` | ASan + UBSan + LSan, TSan |
| 16 | `test-tnpu-small-m` | ASan + UBSan + LSan |
| 17 | `test-sched-unit` | ASan + UBSan + LSan (40-seed differential sweep), TSan |
| 18 | `test-spec-moe-mask-unit` | ASan + UBSan + LSan |
| 19 | `test-kv-hadamard-unit` | ASan + UBSan + LSan |
| 20 | `test-kv-compact-unit` | ASan + UBSan + LSan |
| 21 | `test-recall-pack-unit` | ASan + UBSan + LSan |
| 22 | `test-moe-prune-unit` | ASan + UBSan + LSan |
| 23 | `test-gauntlet-unit` | Shell / Python 3 mock HTTP + CLI harness |
| 24 | `test-recall-mcp-unit` | Shell / Python 3 stdio JSON-RPC MCP harness |
| 25 | `test-lfm3-vl-unit` | ASan + UBSan + LSan |
| 26 | `test-mkkv-unit` | ASan + UBSan + LSan, TSan (MKKV v1/v2 wire, trusted provenance, secondary index, ref-counted drain) |
| 27 | `test-sampler-golden` | ASan + UBSan + LSan (137 pointer-free sampler goldens from unchanged `tripi_sampler.c`) |
| 28 | `test-api-transcript-goldens` | ASan + UBSan + LSan (CLI/OpenAI/Ollama transcript goldens) |
| 29 | `test-eval-harness-unit` | Shell / Python 3 (`scripts/eval/ref_eval.py` & `board_eval_driver.py`) |
| 30 | `test-fuzz-corpus` | ASan + UBSan + LSan (12 parser corpora: json, mkkv, gguf, safetensors, http, catalog, auth, grammar, jinja, upload, manifest, pdf) |
| 31 | `test-strict-cfg-unit` | ASan + UBSan + LSan (`tripi_strict_cfg` strict JSON config reader) |
| 32 | `test-safetensors-portable-unit` | ASan + UBSan + LSan (portable IEEE-754 FP16 & st/lora/detect buffer opens) |
| 33 | `test-req-opts-unit` | ASan + UBSan + LSan, TSan (`TriPiReqOptions`, v2 keys, MKKV transfer, disjoint batches) |
| 34 | `test-http-framing-unit` | ASan + UBSan + LSan, TSan (`TriPiHttpParser`, chunked bodies, `100-Continue`, opt-in keep-alive, idle eviction, pre-body authz) |
| 35 | `test-python-abi-unit` | Host + AArch64 layout probe, PEP 427 wheel outside-tree install, ctypes ABI v1.0/v1.2 |
| 36 | `test-model-catalog-unit` | ASan + UBSan + LSan (strict owned 32-model catalog parser & legacy synthesis) |
| 37 | `test-hf-quantize-unit` | ASan + UBSan + LSan (HF SafeTensors validator, GGUF v3 converter, Q8_0/Q4_K/imatrix/recipes) |
| 38 | `test-prompt-unit` | ASan + UBSan + LSan, TSan (shared prompt prep, `--tool-parser`, split-prefix verification, count-only) |
| 39 | `test-auth-unit` | ASan + UBSan + LSan, TSan (strict auth config, constant-time digests, CORS, shared tenant quotas, recall guard) |
| 40 | `test-metrics-unit` | ASan + UBSan + LSan, TSan (Prometheus 0.0.4, JSON `/metrics`, bounded cardinality, opt-in OTLP exporter) |
| 41 | `test-server-lifecycle-unit` | ASan + UBSan + LSan, TSan (`STARTING`/`READY`/`DRAINING`/`STOPPING`, `/ready`, loopback SSE/NDJSON drain & grace) |
| 42 | `test-head-select-unit` | ASan + UBSan + LSan, TSan (family-by-phase head routing, capability-first spec gate, Gemma-4 cache identity, PixelLM 257-way) |
| 43 | `test-model-leases-unit` | ASan + UBSan + LSan, TSan (generation-checked leases, RAM/device admission, LRU/TTL eviction, reload/shutdown stress) |
| 44 | `test-spec-prefill-unit` | ASan + UBSan + LSan (Gemma-4 speculative prefill cost attribution, break-even policy, drafter reuse safety) |
| 45 | `test-recall-arbiter-unit` | ASan + UBSan + LSan, TSan (R1 cost-aware recall arbiter, visible-window overlap, 4-tier EWMA utility, H3 metrics) |
| 46 | `test-sampler-controls-unit` | ASan + UBSan + LSan (E4 repeat/bias/presence/frequency/`min_p`/`typical_p`/`top_p` 10k float64 parity, exact logprobs) |
| 47 | `test-sched-fairness-unit` | ASan + UBSan + LSan, TSan (S1 centralized admission, tenant fairness/aging, independent monotonic expiry timer) |
| 48 | `test-embed-static-unit` | ASan + UBSan + LSan, TSan (V1 checked static embeddings across 13 GGML types, explicit role, zero silent hash fallback) |
| 49 | `test-recall-isolation-unit` | ASan + UBSan + LSan, TSan (R2 partitioned tenant/conversation stores, `ep::` guard, PLD privacy scrub) |
| 50 | `test-prefix-index-unit` | ASan + UBSan + LSan, TSan, multi-process `fork()` (R7 cross-process longest-prefix `.tpx2` index, leases & quotas) |
| 51 | `test-packaging-unit` | Dual-prefix `pkg-config` + CMake consumer, install/uninstall symmetry, `.deb`/`.tar.gz`, systemd board safety |
| 52 | `test-server-models-unit` | ASan + UBSan + LSan, TSan (S5 model-scoped runtime routing, lease drain, MKKV/Ollama isolation, 32-model metrics) |
| 53 | `test-grammar-unit` | ASan + UBSan + LSan, TSan (E5 JSON Schema/GBNF/Regex constrained decoding, 200-prompt x 3-family corpus, rollback) |
| 54 | `test-sampler-ext-unit` | ASan + UBSan + LSan (X2 extended penalty window, DRY/XTC/Mirostat v2, exact sparse top-k, speculative verify) |
| 55 | `test-episodic-archive-unit` | ASan + UBSan + LSan, TSan (R3 off-path episodic archive, provenance filter, wipe-vs-write race, 12-turn recovery) |
| 56 | `test-mkkv-route-unit` | ASan + UBSan + LSan, TSan (R5/R6 proven-page MKKV auto-route, provenance/overflow guards, shadow mode, dry-run probe) |
| 57 | `test-jinja-unit` | ASan + UBSan + LSan (P3 bounded HuggingFace Jinja2 chat-template interpreter, 6-dialect parity fixtures, cache digest) |
| 58 | `test-server-admin-unit` | ASan + UBSan + LSan, TSan (S6 real Ollama residency/TTL, scoped `/v1/admin/*` ops, R3/R6 CLI wiring) |
| 59 | `test-gen-compat-unit` | ASan + UBSan + LSan, TSan (P2 unified OpenAI/Ollama/CLI validation, logprobs, E5/X2/P3 generate/prompt wiring) |
| 60 | `test-upload-unit` | ASan + UBSan + LSan, TSan (H7 streaming authenticated O(1)-RSS upload sink, atomic quota/SHA-256 commit, orphan sweep) |
| 61 | `test-tls-unit` | ASan + UBSan + LSan, TSan (H6 runtime-loaded OpenSSL TLS 1.2/1.3, monotonic live cert rotation, gRPC gateway self-test) |
| 62 | `test-responses-unit` | ASan + UBSan + LSan, TSan (P5 stateless `/v1/responses` + P6 durable tenant-owned continuation store, linearizable stream persist) |
| 63 | `test-anthropic-gemini-unit` | ASan + UBSan + LSan, TSan (P7 Anthropic Messages + counting, P8 Gemini v1beta adapter, H2 quotas, recorded traces) |
| 64 | `test-fim-ctx-unit` | ASan + UBSan + LSan, TSan (P4 `/props`, redacted `/slots`, `/tokenize`/`/detokenize`, built-in FIM, context overflow policies) |
| 65 | `test-lora-registry-unit` | ASan + UBSan + LSan, TSan (S7 authorized request-selected LoRA registry, fail-closed SHA-256, E2 keys, deferred unload) |
| 66 | `test-embed-contextual-unit` | ASan + UBSan + LSan, TSan (V2 contextual embeddings, `0x7FC0BEEF` hidden sentinel check, Matryoshka, `TriPiEmbedOwner`) |
| 67 | `test-bert-encoder-unit` | ASan + UBSan + LSan, TSan (V7 true bidirectional BERT/XLM-R encoder, float64 parity, pad-mask invariance, causal GGUF reject) |
| 68 | `test-container-unit` | Shell / container packaging (D3 ARM64 Dockerfile, PID 1 SIGTERM forwarder, GPU-free guards, zero-SIGKILL teardown) |
| 69 | `test-kv-batch-unit` | ASan + UBSan + LSan, TSan (X3 request-selectable KV profiles, X4 per-backend batching & routing prefetch) |
| 70 | `test-ollama-hub-unit` | ASan + UBSan + LSan, TSan (S8 Ollama content-addressed blobs, manifest GC, live-lease protection, opt-in remote hub) |
| 71 | `test-kv-page-unit` | ASan + UBSan + LSan, TSan (Wave 7A min-max KV-page scorer/selector & Wave 7B opt-in M=1 paged/shadow CPU attention) |
| 72 | `test-rerank-migrate-unit` | ASan + UBSan + LSan, TSan (V3 embed micro-batching/co-residency, V4 cross-encoder rerank, V5 recall vector migration) |
| 73 | `test-artifacts-fetch-unit` | ASan + UBSan + LSan, TSan (D4 authenticated `/v1/files` & `/v1/batches`, D6 guarded media fetch & SSRF/pixel-bomb limits) |
| 74 | `test-fanout-unit` | ASan + UBSan + LSan, TSan (X1 bounded `n>1`/`best_of` fan-out, H2 aggregate ceilings, Wave 6/R7 server & scheduler wiring) |
| 75 | `test-image-edits-unit` | ASan + UBSan + LSan, TSan (D5 image conditioning, masked latent edits/variations, streaming multipart, D4 artifact URLs) |
| 76 | `test-pdf-webui-unit` | ASan + UBSan + LSan, TSan (D7 bounded opt-in PDF extraction, R2 scoped chunks, zero-XSS static Web UI security audit) |
| 77 | `test-deploy-validation-unit` | Bash + C S3/H2 ASan+UBSan+LSan + loopback E2E (D8 deployment validation harness, secret redaction, zero-SIGKILL teardown) |
| 78 | `test-perf-spec-train-unit` | ASan + UBSan + LSan, TSan (X6 offline frozen-backbone LoRA trainer, 7-method spec study, tenant-scoped recall utility) |
| 79 | `test-distributed-unit` | ASan + UBSan + LSan, TSan, Python 3 (X5 `TCXT0001` HMAC checkpoint transfer manifest, loopback multi-replica HTTP/SSE router) |
| 80 | `test-audio-video-unit` | ASan + UBSan + LSan, TSan (X7 separate ASR/TTS prototypes, X8 video LPDDR5 memory budgeter & Linlon input-only guard) |
| 81 | `test-whisper-kokoro-unit` | ASan + UBSan + LSan, TSan (Whisper 80/128-mel ASR & Kokoro-82M 24 kHz TTS runtime unit suites) |
| 82 | `test-wan21-unit` | ASan + UBSan + LSan, TSan (Wan 2.1 1.3B T2V DiT + 3D VAE + video-generation pipeline unit suite) |
| 83 | `test-v4-families-unit` | ASan + UBSan + LSan, TSan (19 portable `libtripi_v4` TUs, 13 family/pack/attn/KV/stream suites) |
| 84 | `test-server-e2e-unit` | ASan + UBSan + LSan, TSan (83 real TUs, loopback HTTP + native OpenSSL TLS + Phase 5 E2E harness over `TriPiServerApp`) |
| 85 | `test-minicpmv47-unit` | ASan + UBSan + LSan (MiniCPM-V-4.7-1B ABI v3, LLaVA-UHD slice planner, synthetic mmproj validation, Canvas M-RoPE, `TNPU0002` dense-q8) |
| 86 | `test-mm-mhsp-v3-unit` | ASan + UBSan + LSan, TSan (Suite 3 `MHSP v3` multimodal persistence, Arms A/B/C/D, canonical 32B `media_digest`, sequential multi-image extension, idempotent `X-TriPi-Hybrid-Renew`) |

### 2.2 Section 9 Model Host Programs (3 Separate Entries from `tests/host/run_section9_models.sh`)

| # | Entry | Sanitizer Mode |
|---:|---|---|
| 87 | `section9:test_bonsai2_vision` | ASan + UBSan + LSan (`-std=c11 -O2 -Wall -Wextra -Werror`) |
| 88 | `section9:test_nemotron_cascade3` | ASan + UBSan + LSan (`-std=c11 -O2 -Wall -Wextra -Werror`) |
| 89 | `section9:test_ideogram4` | ASan + UBSan + LSan (`-std=c11 -O2 -Wall -Wextra -Werror`) |

### 2.3 Standalone Decode-Acceleration Sanitizer Build (1 Entry)

| # | Entry | Sanitizer Mode |
|---:|---|---|
| 90 | `standalone:test_decode_accel_unit` | ASan + UBSan + LSan (`tests/host/test_decode_accel_unit.c` + `csrc/tripi_sampler.c`) |

### 2.4 Script Dry Runs (10 Separate Entries)

| # | Entry | Command |
|---:|---|---|
| 91 | `dry-run:agent-gauntlet` | `bash scripts/run_agent_gauntlet.sh --dry-run` |
| 92 | `dry-run:agent-gauntlet-recall-eval` | `bash scripts/run_agent_gauntlet.sh --recall-eval --dry-run` |
| 93 | `dry-run:agent-gauntlet-recall-eval-matrix` | `bash scripts/run_agent_gauntlet.sh --recall-eval-matrix --dry-run` |
| 94 | `dry-run:panvk-splitk-probe` | `bash scripts/run_panvk_splitk_probe.sh --dry-run` |
| 95 | `dry-run:gemma4-spec-prefill-probe` | `bash scripts/run_gemma4_spec_prefill_probe.sh --dry-run` |
| 96 | `dry-run:mkkv-vs-text-probe` | `bash scripts/run_mkkv_vs_text_probe.sh --dry-run` |
| 97 | `dry-run:embed-eval-probe` | `bash scripts/run_embed_eval_probe.sh --dry-run` |
| 98 | `dry-run:deploy-validation` | `bash scripts/run_deploy_validation.sh --dry-run` |
| 99 | `dry-run:t2-bottleneck-probe` | `bash scripts/run_t2_bottleneck_probe.sh --dry-run` |
| 100 | `dry-run:replica-router-economics` | `PYTHONDONTWRITEBYTECODE=1 python3 tools/replica_router/router.py --probe-economics --json` |

### 2.5 Doc-Sync Hygiene & CI Gate Negative / Safety Self-Tests

Run `make check-docs` (`python3 scripts/ci_check_docs.py`) to verify live synchronization between code/JSON truth and public docs (`100` host manifest entries, `79` `tripi-test` registrations, `55` `mk/sanitize.mk` filters, `25` public symbols in `csrc/exports/libtripi_engine.map`, `37` models / `113` targets in `bench/scoreboard.json`, verbatim LiteRT-LM metrics and zero legacy Python tables in `docs/BENCHMARKS.md`, live Pure-C RULER 128K `0.44%` / `77.19%` / `89.47%` plus dual-seed `20261216` + `v441` `no_llm` reporting in `docs/LONG_CONTEXT_AND_RECALL.md`, zero internal hostnames / private LAN URLs in public docs and `bench/` JSONs, and `VERSION` == `csrc/tripi_version.h`).

Run `make test-ci-gates` (`bash tests/host/test_ci_gates.sh`) to verify that gates fail on:
- Missing Make test targets (across `Makefile` and `mk/*.mk`) or missing Section-9 programs
- Unintended exports across all `8` `csrc/exports/*.map` files vs `Makefile`'s `LIB_NAMES` (wildcards in `libtripi_engine.map`, `libtripi_runtime_int.map`, or `libtripi_v4.map`, bare catch-all `*;`, `*_for_test`, `tripi_eng_*`, `tripi_server_*`, `tripi_sched_*`, missing `local: *;`, or missing map files)
- Compiler errors and `--werror` diagnostics in `scripts/ci_crosscheck.sh`
- `Makefile` `WERROR=1` immediate-expansion wiring into `CFLAGS`, `SAN_FLAGS`, `PROV_CFLAGS`, and all 5 build stamps
- Empty `--filter` board test selection in `csrc/tripi_test.c`
- Hung server teardown leaving the live PID running (zero `SIGKILL`), marking `g_board_unsafe`, and halting dependent hardware tests
- `--require-shaders` missing shader compiler or broken Valhall GLSL shaders (`glslc` and `glslangValidator` fallback)
- `--cross-link` unresolved DSO symbols (`-Wl,--no-undefined`), 0-symbol version scripts, or undefined exported symbols
- `--check-reachability` un-allowlisted dead `.o` modules, phantom `kCanonicalRoutes[]` entries, or invalid allowlist phase tags
- `scripts/ci_check_docs.py` doc-sync regressions (injected internal hostname, LiteRT-LM metric mismatch, or manifest-count drift)

---

## 3. AArch64 Cross-Compilation, Cross-Link, Shader & Reachability Gate (`make ci-crosscheck`)

```bash
make ci-crosscheck
# With strict warnings-as-errors (runs --require-shaders --cross-link --check-reachability via CROSSCHECK_FLAGS):
make WERROR=1 ci-crosscheck
# In CI with target-compatible headers required:
bash scripts/ci_crosscheck.sh --werror --require-vulkan --require-uring --require-shaders --cross-link --check-reachability
```

`scripts/ci_crosscheck.sh`:
- Derives all C translation units dynamically from `Makefile` and included `mk/*.mk` (`170` Makefile-derived C translation units across CLI, server + `tripi_server_app.c`, scheduler, V4, runtime_int, engine, offline packers/tools, benchmarks, `tests/test_abi_client.c`, and `tests/*.c`).
- Scans transitive `#include` edges for every `csrc/*.inc` file so `.inc` changes map cleanly to every parent translation unit (`--changed <file>` expands `.inc` edits automatically).
- Compiles each TU with `zig cc -target aarch64-linux-gnu.2.35 -mcpu=cortex_a720 -std=gnu11 -O2 -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -I csrc -c <file.c> -o <unique.o>` into isolated unique object paths under `/tmp`.
- Stages arch-independent `<vulkan/vulkan.h>` and `<liburing.h>` headers when present (never exposing x86_64 glibc headers) and compiles all `33/33` `shaders/*.comp` Valhall SPIR-V shaders via `glslc` with `glslangValidator -V --target-env vulkan1.3` fallback (failing hard when `--require-shaders` is set and no compiler is available).
- With `--cross-link`, links AArch64 DSOs with `-Wl,--no-undefined` and `--version-script`, audits dynamic symbols, and cross-links binaries against the freshly linked DSOs.
- With `--check-reachability`, runs ELF symbol-graph reachability from `main()` across `tripi-server`/`tripi-cli`/`tripi-bench`/`tripi-index` and verifies `kCanonicalRoutes[]` in `csrc/tripi_metrics.c` against active `tripi_http_router_add*` registrations using the phase-tagged allowlist `scripts/ci_reachability_allowlist.json`.
- Explicitly enumerates every unavailable platform-only check and every runtime hardware check that requires native ARM64 / CIX P1 verification. Any compiler, shader, cross-link, or reachability error fails the job.

### Opt-in `WERROR=1` in `Makefile`

`Makefile` wires `WERROR ?= 0` into `WERROR_FLAGS` **before** immediate (`:=`) expansion of `BASE_CFLAGS`, `CFLAGS`, `PROV_CFLAGS`, `SAN_FLAGS`, and content-sensitive stamps (`CFLAGS_STAMP`, `PICFLAGS_STAMP`, `PROV_STAMP`, `SANFLAGS_STAMP`, `SANPIC_STAMP`). Toggling `WERROR=0` / `WERROR=1` automatically invalidates stamps and triggers exact rebuilds:

```bash
make -j8 WERROR=1              # Warning-free native ARM64 release build
make sanitize WERROR=1         # Warning-free native ARM64 ASan+UBSan build & suite
```

---

## 4. Read-Only PR CI (`.github/workflows/ci.yml`)

`.github/workflows/ci.yml` enforces:
- Read-only permissions (`permissions: contents: read`; never `pull_request_target`).
- Automatic cancellation of obsolete portable jobs (`concurrency.cancel-in-progress: true`).
- Reproducible caching only: the pinned Zig toolchain and KhronosGroup `glslang 16.7.0` tarballs verified by SHA-256 checksum (no mutable `build/` or cross-PR `ccache` reuse).
- Jobs:
  1. `hygiene-and-abi`: `git diff --check`, `make check-version`, explicit 8-map export-contract check (`--check-exports`), manifest completeness check (`--check-manifest-only`), automated doc-sync gate (`python3 scripts/ci_check_docs.py`), `make test-abi-smoke`.
  2. `host-manifest`: installs `build-essential`, `liburing-dev`, `libssl-dev`, and `python3`, and runs `bash scripts/ci_host_suites.sh --require-uring --json /tmp/ci_host_report.json` on `ubuntu-24.04` (covering all **100** entries, including `test-fuzz-corpus` across all **12** deterministic parser corpora and `test-server-e2e-unit` loopback HTTP + OpenSSL TLS).
  3. `aarch64-crosscheck`: installs `libvulkan-dev` and `liburing-dev` plus pinned SHA-256 verified KhronosGroup `glslang 16.7.0` (supporting `GL_EXT_integer_dot_product` for all `33/33` Valhall SPIR-V shaders), runs `bash scripts/ci_crosscheck.sh --werror --require-vulkan --require-uring --require-shaders --cross-link --check-reachability --json /tmp/ci_crosscheck_report.json`, and runs `bash tests/host/test_ci_gates.sh`.

Where native ARM64 cloud runners (such as `ubuntu-24.04-arm`) are available, run the same portable `scripts/ci_host_suites.sh` manifest natively on ARM64 for host-side ARM64 coverage while keeping untrusted PRs strictly off CIX P1 hardware runners.

> [!NOTE]
> **Upstream ARMv9.2 BTI + GCC 16 `libtsan.so.2` Toolchain Caveat:** On ARMv9.2 BTI-enabled Cortex-A720 silicon running Debian GCC 16 (`16.2.0-8`), both `libc.so.6` and `libtsan.so.2` carry `AArch64 feature: BTI, PAC, GCS`, and `libtsan.so.2`'s `__tsan::call_pthread_cancel_with_cleanup` interceptor tail-branches into BTI-protected `libc.so.6!__sigsetjmp+0x0` (`bti c`, `0xd503245f`), raising `SIGILL` (`ILL_ILLOPC`, exit `132`) whenever any TSan-instrumented test invokes `pthread_cond_wait()` (observed identically on both `test-fanout-unit` and `test-sched-fairness-unit`, while ARM64 ASan+UBSan+LSan passes `6/6` and `7/7`, x86_64 TSan passes 100%, and ARM64 TSan passes on suites not calling `pthread_cond_wait()`). Do not work around `pthread_cond_wait()` in library or test code; keep TSan coverage enforced on x86_64 CI and non-BTI/patched-`libtsan` ARM64 toolchains.

---

## 5. Safe Board Teardown & Nonzero Filter Selection

### 5.1 Never `SIGKILL` Potentially GPU-Active Processes

On CIX P1 (Mali-G720 PanVK / Panthor), `kill -9` (`SIGKILL`) against an active GPU process can wedge the Panthor MCU until reboot. All server-spawning test cases (`tests/test_serving.c`, `tests/test_anima_serve.c`) use the shared `test_stop_server_safe()` helper in `csrc/tripi_test.c`:

1. Send `SIGTERM` and wait through a bounded grace period (`5000 ms` with margin).
2. If still alive, log a warning, send `SIGINT`, and wait through a bounded second period (`3000 ms`).
3. If still alive after both waits:
   - **Never send `SIGKILL`.**
   - Report the live PID and `[BOARD-UNSAFE]` diagnostic to `stderr`.
   - Fail the active test case.
   - Set `g_board_unsafe = true` and `g_board_unsafe_pid = pid` so `tripi-test` stops executing all remaining dependent hardware tests and exits non-zero, leaving the hung process running for safe inspection or reboot.

Audit summary of existing launchers and scripts:
- `tests/test_serving.c`: removed unconditional `SIGKILL` fallback and unbounded `waitpid`; all server shutdowns use `test_stop_server_safe()`.
- `tests/test_anima_serve.c`: replaced unbounded `waitpid` calls with `test_stop_server_safe()`.
- `scripts/run_agent_gauntlet.sh`: uses `Popen` + `SIGTERM` + 15 s wait (never `SIGKILL`).
- `scripts/run_panvk_splitk_probe.sh`: only timeouts read-only info utilities (`dpkg-query`, `vulkaninfo`); Vulkan probe runs in-process.
- `tests/host/mutate.sh`: CPU-only host scheduler test mutants (no GPU/NPU hardware).
- `tests/host/test_ci_gates.sh`: enforces a static check confirming zero `SIGKILL` / `kill -9` escalations in `tests/*.c`, `csrc/tripi_test.c`, and `scripts/*.sh`.

### 5.2 Nonzero Board Test Filter Selection

In `csrc/tripi_test.c`, passing `--filter <substring>` (or `make test FILTER=<substring>`, e.g., `FILTER=json_`, `FILTER=tool_`, or future `FILTER=grammar_`) asserts that at least one registered test case matched. If `matched == 0` (or `--filter` is empty/missing its argument), `tripi-test` prints an error to `stderr` and exits `1` so typos can never produce a false green run.

---

## 6. Authoritative Configuration & Feature Gating Policy

Every runtime, model, serving, or request behavior has **one authoritative option** following TriPi's existing `TriPiResolvedConfig` (`csrc/tripi_config.h`) and CLI conventions:

### Precedence Order (Highest to Lowest)

1. **Explicit per-request / CLI / public ABI argument** (e.g., `--kv-type`, `--tmax`, `--threads`, request JSON fields, versioned ABI options) — provenance: `explicit`
2. **Configuration file entry** (for auth, model catalog, and service configs when enabled via strict JSON config reader) — provenance: `config`
3. **Environment variable (`TRIPI_<AREA>_<NAME>`)** (e.g., `TRIPI_MODELS_DIR`, `TRIPI_KV_TYPE`, `TRIPI_SPEC_GATE`, `TRIPI_PLACEMENT_AUTOTUNE`) — provenance: `env`
4. **Architecture / library default** — provenance: `default`

### Compatibility & Rollout Rules

- **Preserve existing defaults.** Existing single-model CLI, server, OpenAI/Ollama endpoints, and public ABI callers retain identical behavior when new options are omitted.
- **Gate new behavior explicitly.** Any feature that changes generation outputs, memory/accelerator resource use, latency trade-offs, or network/API exposure must ship behind an explicit opt-in CLI flag / config key / `TRIPI_<AREA>_<NAME>` toggle until hardware gates justify promotion.
- **Safety fixes apply unconditionally.** Memory-safety fixes, ABI/bounds checks, timeout quarantine, authentication hardening, and PanVK/NPU board-safety fixes (such as removing `SIGKILL` escalation and asserting nonzero filter selection) apply unconditionally with no opt-out flag required.

---

## 7. CIX P1 Manual / Trusted Hardware Gate Record Template

Record every CIX P1 (Sky1 / CD8180) hardware verification run using the status enum below. **Never fabricate, copy forward across code revisions, or infer a `MEASURED` status from host tests or registration counts.**

Status values:
- `PENDING` — Not yet executed on CIX P1 hardware for this exact revision.
- `FAILED` — Executed on CIX P1 hardware and failed build warnings, test assertions, skips in strict mode, sanitizer checks, or board-safety checks.
- `MEASURED` — Executed cleanly on CIX P1 hardware for this exact commit SHA with recorded raw counts and device stack provenance.

### Hardware Gate Record Template

```yaml
# Copy and fill in on a trusted CIX P1 (Sky1 / CD8180) board after running:
#   make clean && make -j8 WERROR=1
#   make strict-test
#   make sanitize WERROR=1
hardware_gate_record:
  status: PENDING # Allowed values: PENDING | FAILED | MEASURED
  date_utc: "<YYYY-MM-DDTHH:MM:SSZ or PENDING>"
  git_commit: "<full 40-char SHA>"
  git_dirty: false
  version: "2.1.0"
  board_profile: "CIX P1 (Sky1 / CD8180), 32 GB RAM"
  software_stack:
    kernel: "<uname -srm>"
    gcc: "<gcc --version | head -n1>"
    mesa_panvk: "<dpkg-query -W -f='${Version}' mesa-vulkan-drivers>"
    aipu_driver: "<modinfo/dmesg aipu.ko version>"
    mongreldb: "0.71.0"
  gates:
    release_build_werror:
      command: "make clean && make -j8 WERROR=1"
      status: PENDING # PENDING | FAILED | MEASURED
      warnings: null
    strict_board_suite:
      command: "make strict-test"
      status: PENDING # PENDING | FAILED | MEASURED
      registered_cases: 79
      passed: null
      skipped: null
      failed: null
      board_unsafe: false
    board_sanitize_suite:
      command: "make sanitize WERROR=1"
      status: PENDING # PENDING | FAILED | MEASURED
      filtered_cases: 55
      passed: null
      failed: null
    host_manifest_arm64:
      command: "bash scripts/ci_host_suites.sh --require-uring"
      status: PENDING # PENDING | FAILED | MEASURED
      passed: null
      total: 100
  untested_paths:
    - "<explicitly enumerate any models/devices/features not exercised>"
  notes: "<link to logs or paired-ab artifacts; confirm ./scripts/perf_mode.sh off restored>"
```

### Current Gate Status (Waves 1–8 & KV-Page Scoring Wave 7A/7B)

| Revision | Scope | Portable x86_64 Gate (`ci-host` + `ci-crosscheck` + `test-ci-gates`) | CIX P1 Hardware Gate (`make -j8 WERROR=1`, `strict-test`, `sanitize`) | Notes |
|---|---|---|---|---|
| `v1.15.2` (Baseline) | Verified `32`-model / `101`-target scoreboard (`bench/scoreboard.json`) | `MEASURED` | `MEASURED` (`v1.15.2` release) | `0` skipped, `0` failed, `0` NPU fallbacks across 32 models / 101 targets. |
| `bf3d553` (Waves 1–7A + KV-Page Scoring Wave 7A/7B) | Full ARM64 GCC 16.2.0 `WERROR=1`, `strict-test`, `sanitize`, native ARM64 NEON/ABI/packaging/container suites, live KV-Page Scoring Wave 7B & R0/R1 probes | `MEASURED` | `MEASURED` (**`0` warnings** across 33 shaders / 8 libs / 15 binaries; **`79/79`** `strict-test`; **`55/55`** `sanitize`; `0` `[BOARD-UNSAFE]`) | Native ARM64 `test-kv-page-unit` (`951` ASan/TSan + `1142` NEON `v2_run_attn_m1_paged`), `test-abi-smoke`, `test-abi-compat`, `test-python-abi-unit` (`13/13`), `test-packaging-unit` (`20/20`), `test-container-unit` (`18/18`) PASS; live KV-Page Scoring Wave 7B `+57.6%` byte-exact decode (`9.76 -> 15.38 tok/s`); R1 gate keeps `--recall-arbiter off` default. |
| `0c34462` / `c2bb782` (Waves 1–8 + KV-Page Scoring Wave 7A/7B) | Full ARM64 GCC 16.2.0 core gate, native ARM64 Wave 7B+8 & KV-page NEON suites, live D8, T2, and R5/NPU capture probes (`90`-entry `ci-host`, `12` fuzz corpora, `150`-TU `ci-crosscheck`, `33` SPIR-V shaders, `22/22` `test-ci-gates`) | `MEASURED` (`90/90` host + `142/142` cross-check + `22/22` CI gates) | `MEASURED` (**`79/79`** `strict-test`, **`55/55`** `sanitize WERROR=1` `0` warnings, **`0`** `[BOARD-UNSAFE]`, `33/33` shaders / `8/8` DSOs / `16/17` binaries `WERROR=1`, `6/7` native ARM64 Wave 7B+8 suites + `c2bb782` `test-kv-page-unit` `951/951` ASan/TSan & `1,142/1,142` NEON, **D8 7/7** live 2-CPU-model, **T2** Gemma-4 E2B & SmolSwarm-9B, standalone **Bolt-E4B** `tripi-capture-mkkv` live NPU, **Gemma-4 E2B** R5 layout guard) | Two TriPi board defects fixed off `c2bb782`: (A) GCC 16 LTO `-Werror=alloc-size-larger-than=` guard in `csrc/tripi_fanout.c`, and (C) `scripts/run_mkkv_vs_text_probe.sh` pre-capture before `tripi-server` launch to prevent `/dev/aipu` CMA double-allocation. Native ARM64 TSan `SIGILL` on `test-fanout-unit` (`pthread_cond_wait`) was diagnosed as an upstream Debian GCC 16 (`16.2.0-8`) BTI `libtsan.so.2` -> `libc.so.6!__sigsetjmp+0x0` (`bti c`) toolchain defect (see Section 4 note; `test-fanout-unit` passes `6/6` ARM64 ASan+UBSan+LSan and `6/6` x86_64 TSan). Confirmation re-run of fixes A & C + paired Bolt-E4B R5 Arm A/B sweep remain `PENDING`. |
| `b62d287c616669f51d040af47c5020fcdc205dba` (`v1.16.2` recall + `mongrelkv` aliases) | Dynamic `df_tab` growth, per-file rerank diversity damping, `strict` arbiter cold-start calibration, canonical `--mongrelkv-auto-route*` / `TRIPI_MONGRELKV_AUTO_ROUTE` aliases & Tier-2 doc updates | `MEASURED` (`90/90` `ci-host`, `ci-crosscheck` PASS, `22/22` `test-ci-gates`, `test-abi-smoke` ALL PASS, GitHub Actions Portable CI Gate green `17m15s`) | `MEASURED` (`Linux 6.19.0-sky1-latest.r5 aarch64`, `gcc 16.2.0`, `mesa-vulkan-drivers=26.2.8-2`, AIPU KMD `v1.0.0`, `libmongreldb.so` SHA-256 `83555633...`: `make -j8 WERROR=1` **`0` warnings**; **`79/79`** `strict-test`, `0` skipped, `0` failed, `0` `[BOARD-UNSAFE]`; **`55/55`** `sanitize WERROR=1` `0` compiler warnings; native ARM64 `test-recall-pack-unit`, `test-recall-isolation-unit`, `test-recall-arbiter-unit`, `test-mkkv-route-unit` incl. TSan, and `test-abi-smoke` ALL PASS) | Live CIX P1 smoke (`--max-body-mb 128 --mongrelkv-auto-route-shadow`, `perf_mode.sh on/off`, graceful `SIGTERM`, `0` stray procs): `tripi-index --embed-dim 128` (`2` chunks, `5.41 ms`); `tripi-capture-mkkv` (`FULL_0_23`, `INT8_G32`, `128t`, `24L`, `3,899,988 B`, `prefill=585.308 ms`, `encode=786.216 ms`, `capture=1,371.524 ms`); `/health` `200` (`mkkv_auto_route="shadow"`), legacy `POST /v1/mkkv/pages` `404`, binary `POST /v1/mongrelkv/pages` `200` (`client_untrusted`, `auto_routable=false`), idempotent `DELETE` `200` (`true`/`false`), `POST /v1/recall/query` `200` (`6.277 ms`, `count=1`). Clocks restored (`schedutil` / `simple_ondemand` `72 MHz`). |
| `8c411fc8d268b532b88a88edc9f6b2c61598a273` / `239a100806bfa5f2ea56e0c194be350818abf9fc` (`v1.16.2` final tag gate) | Full 90-entry ARM64 `ci_host_suites.sh --require-uring` + 3 host fixes (`tripi_paths.h` fail-closed explicit `lib_dir`, `tripi_embed_batch.c` bounded `snprintf`, `run_r8_unit.sh` `-lvulkan` + `test_r8_runtime.c` live Vulkan acceptance) + live NPU `35.9 MB` `413`-vs-`200` & `--recall-eval` / `--recall-eval-matrix` gauntlets | `MEASURED` (`8c411fc` GitHub Actions Portable CI Gate `success`; x86_64 `test-r8-unit`, `test-multi-instance`, `test-rerank-migrate-unit`, `ci-crosscheck`, `22/22` `test-ci-gates`, `test-abi-smoke`, `check-version` ALL PASS; `239a100` x86_64 `test-r8-unit` ASan+UBSan+LSan & TSan `7/7` PASS) | `MEASURED` (`8c411fc` CIX P1 `make -j8 WERROR=1` **`0` warnings**, **`79/79`** `strict-test` `0` skipped / `0` failed / `0` `[BOARD-UNSAFE]`, **`55/55`** `sanitize WERROR=1` **`0` warnings**; full ARM64 `ci_host_suites.sh --require-uring` `liburing.h=True`, `0` unexpected skips: baseline `b62d287` `68/90` passed + `19` Debian GCC `16.2.0-8` ARM64 BTI `libtsan.so.2` TSan-only `SIGILL` (`Error 132`) + `3` real host defects, all `3` re-verified `100%` PASS on ARM64 ASan+UBSan+LSan at `8c411fc`/`239a100` (`test-multi-instance`, `test-rerank-migrate-unit` `266/266`, `test-r8-unit` `7/7` w/ live PanVK) hitting the same TSan-only BTI `SIGILL` (`22/90` TSan-only, `0` TriPi defects)) | Live CIX P1 boundary & recall extras (`perf_mode.sh on/off`, graceful `SIGTERM`, `0` stray procs, clocks restored to `schedutil` / `simple_ondemand`): `35,860,596 B` (`4,120t`, `fa_5_11_17_23`, `int8_g32`) binary `POST /v1/mongrelkv/pages` returned **`HTTP 413`** at default `--max-body-mb 32` and **`HTTP 200`** (`client_untrusted`, `auto_routable=false`) + `DELETE` **`HTTP 200`** (`deleted=true`) at `--max-body-mb 64`. `tripi-index --embed-dim 128` (`355` files, `16,521` chunks, `19.74 s`); live `--recall-eval` (`Nemotron-3.5-Bolt-E4B-Q4_K_M`, `--recall-auto`): `recall_at_k=1.0`, `span_coverage=1.0`, `http_200_rate=1.0`, `avg_injected_tokens=928.67` (`1/3` strict verbatim identifier check due to base-model paraphrasing); live `--recall-eval-matrix` (`48/48` turns, `all_http_200=true`, **`pass=true`**): `disabled 0.625` (`0.0` cov, `383.83 ms` TTFT) vs `auto 0.750` (`0.625` cov, `272.80 ms` query, `5,356.27 ms` TTFT) vs `explicit 0.750` (`0.9375` cov, `198.92 ms` query, `5,229.80 ms` TTFT; `negative_injection_rate=1.0` with default `--recall-arbiter off`). |
| `440e97959f3ba15f312e41c79c2f00dfa74001bf` (`v1.17.0` Cascade 3 `CHSP` v1 + Qwen4 `MHSP` v1) | Hybrid-state `CHSP` v1 / `MHSP` v1 codecs, bounded tenant-scoped page cache (`256 MiB` `/v1/hybridstate/{cascade|qwen4}/load` cap), `/health` hybrid capability flags, `tripi_stats.renderer_digest`/`prompt_sha256`, `B=1` exclusive-lease scheduler restore/reset, `libtripi_v2.so` `tripi_v2_q4_mhsp_validate` export fix, and `94`-entry portable host manifest | `MEASURED` (`94/94` `ci-host` at `3715990` + `export-check`/`test-abi-smoke`/`test-abi-compat`/`test-qwen4-hybrid-unit` at `440e979`; `144/144` AArch64 TUs + `33/33` SPIR-V shaders + `16/16` `.inc` files `ci-crosscheck`, `0` failed; `22/22` `test-ci-gates`) | `MEASURED` (`Linux 6.19.0-sky1-latest.r5 aarch64`, `gcc (Debian 16.2.0-8) 16.2.0`, `mesa-vulkan-drivers=26.2.8-2`: `make clean && make -j8 WERROR=1` **`0` warnings**, all 5 `mhsp` symbols exported in `build/libtripi_v2.so`; **`79/79`** `strict-test`, `0` skipped, `0` failed, `0` `[BOARD-UNSAFE]`; **`55/55`** `sanitize WERROR=1` **`0` warnings**; native ARM64 `test-cascade-hybrid-unit` `230/230`, `test-qwen4-hybrid-unit` PASS, `test-hybridstate-route-unit` `127/127`, `test-cascade-server-renderer` PASS, `test-abi-smoke` PASS, `test-mkkv-route-unit` PASS incl. TSan; `0` stray procs) | Synthetic unit & codec coverage verified across x86_64 and CIX P1. Live real-weights Cascade 3 / Qwen4 capture→restore parity subsequently verified in `v1.17.1`. |
| `v1.17.1` (post-`9040a2c` live hybrid-state fixes) | `eng_tensor_eff_ndims()` trailing-singleton 4D GGUF check (`d8f2f97`), Cascade 3 streaming UTF-8 capture split + synthetic BOS skip (`9040a2c`), and 4 Qwen4 `MHSP` v1 live-capture/MTP/isolation fixes | `MEASURED` (host ASan+UBSan+LSan `qwen4_hybrid_unit`, `cascade_hybrid_unit 230/230`, `hybridstate_route_unit 127/127`, `test_cascade_server_renderer ok (1)-(7)`, `packaging`/`python-abi`/`recall-mcp`/`container` units; `ci-crosscheck` `144/144` AArch64 TUs + `33/33` SPIR-V shaders; `check-version` PASS) | `MEASURED` (CIX P1 `make -j8 WERROR=1` **`0` warnings**, graceful `SIGTERM`, `0` stray procs: Cascade 3 `CHSP` v1 `Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf` ASCII+UTF-8 HTTP `200`, `50,061,996 B`, `n_pos=37`, `LOAD 563.8 ms`, `COLD 25,742.0 ms` vs `WARM 12,389.7 ms` = **`2.08×`**, `cold == warm`, cross-tenant `400`, `DELETE 200`; Qwen4 `MHSP` v1 `Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf` ASCII+UTF-8 HTTP `200`, `67,058,316 B`, `n_pos=38`, `LOAD 576.2 ms`, `COLD 3,218.2 ms` vs `WARM 2,677.5 ms` = **`1.20×`**, `cold == warm`, cross-tenant `400`, `DELETE 200`) | Both live real-weights hybrid-state capture→load→warm parity→tenant-isolation→delete smokes PASS on CIX P1. |
| `v2.0.0` (Phases 0–6B — Gates 1–4 + Live `runs=3` Scoreboard & Live `N=20`/Task Pure-C RULER 128K) | Unified `libtripi_v4.so.1` runtime (`libtripi_v2` removed), `25`-symbol `libtripi_engine.so.1` + `libtripi_runtime_int.so.1`, Phase 4 real NEON BERT embeddings (`cos=1.000000`) & cross-encoder rerank (`max_diff=1.91e-11`), Phase 5 gRPC HTTP/2 gateway, cross-replica `TCXT0001` checkpoint transfer, image edits/variations, offline LoRA trainer, Whisper ASR (`WER=0.000`), Kokoro-82M TTS, Wan 2.1 1.3B T2V (`0` allowlisted reachability, `53/53` `kCanonicalRoutes`), opt-in `--recall-corpus-stats`, `tripi-bench` `runs >= 3` + 8 Phase 4B/5 targets, Phase 6B hardware fixes (`f3f6ea3`, `edc0a2e`, `26bde22`), and `scripts/ci_check_docs.py` (`98` host manifest, `170` AArch64 TUs, `33` shaders) | `MEASURED` (`make ci-host` **`98/98`**, `make check-docs` **`8/8`**, `make test-ci-gates` **`48/48`**, `make WERROR=1 ci-crosscheck` **`0` warnings / `33/33` shaders / `0` allowlisted reachability**) | `MEASURED` (CIX P1 `Linux 6.19.0-sky1-latest.r5 aarch64`, `GCC 16.2.0 -flto=auto`, Mesa `26.2.8-2`: **Gate 1–2** `2448649` `make -j8 WERROR=1` `0` warnings, `79/79` `strict-test`, `56/56` `sanitize WERROR=1`, live 2-model concurrent serving; **Gate 3** `1cfd963` `79/79` `strict-test`, BERT `cos=1.000000`, MiniLM `max_diff=1.91e-11`, files/batches/WebUI/PDF/Ollama Hub/R2+R3 MCP; **Gate 4** `82a2d6e` `79/79` `strict-test`, gRPC HTTP/2, 2-replica `TV4S`+`MKKV`, Anima Wan 2.1 VAE `cos=0.999998` + edits/variations & Ideogram 4 FLUX.2 VAE `cos=0.999982` + variations (built-in HTTP edits `501`), LoRA train `ERNIE` & `SmolSwarm-9B` GDN BPTT, Kokoro+Whisper `WER=0.000`, Wan 2.1 T2V `11.13 GiB` HWM `0` swap; **Phase 6B** `26bde22` `make -j8 WERROR=1` `0` warnings, **`96/96`** live staged `runs=3` targets PASS / `0` failed merged into `37`-model / `113`-target `bench/scoreboard.json`, live `N=20`/task Pure-C RULER 128K `0.44%` -> `77.19%` -> `89.47%` in `bench/ruler_128k_pure_c_live_v200.json`) | All 3 Phase 6B hardware findings resolved and re-verified on silicon (`f3f6ea3` DFlash2 `K=131072` & `minilm-rerank` path; `edc0a2e` CPU NEON drafter lease gating `9/9` PASS; `26bde22` Glimmer decode NPU placement `-5.3` to `-6.0 GiB` RSS, zero swap, `27x` recovery + recall scope `-ENOSPC`/`507`). Clocks restored (`12 schedutil`), `0` stray processes. |
| `v2.1.0` (`dee5e3c` CIX P1 gate & 40-block ABBA recovery) | Opt-in hybrid-state v2 `recurrent_quant` (`int8_g32`/`bf16`), RC #1–#4 throughput fixes (512-bit AXI NEON burst DMA loads, caller pinning, static fixed-width slice binding, single-dispatch atomic `DfBarrier`), explicit `118`-symbol `libtripi_cix.map`, security/loader/recall/server hardening, and 10-target CIX P1 scoreboard refresh (`37` models / `113` targets) | `MEASURED` (`make ci-host` **`98/98`**, `make check-docs` **`8/8`**, `make test-ci-gates` **`58/58`**, `make WERROR=1 ci-crosscheck` **`0` warnings / `33/33` shaders / `0` unreachable**) | `MEASURED` (CIX P1 `dee5e3c`, GCC `16.2.0-8 -O3 -flto=auto`, `shaderc 2026.5-1`, Python `3.14.10`: `make clean && make -j8 WERROR=1` **`0` warnings** across all `8` DSOs; `libtripi_cix.so.1` `118` symbols / `0` `tripi_executor_*` overlap; `TRIPI_V4_2.1` verified; `80` 512-bit NEON `ld1` AXI burst loads verified in LTO disassembly; `make strict-test` **`79/79`** PASS `0` skipped / `0` failed; `make sanitize WERROR=1` **`56/56`** PASS `0` warnings; native ARM64 `test-abi-smoke`, `test-python-abi-unit` `15/15`, `test-packaging-unit` `24/24` PASS) | Controlled 40-block interleaved `A, B, B, A` (`v1.16.2` `2f6ecaa` vs `dee5e3c`, `--runs 3 --prompt-len 512`, `perf_mode.sh on`, `100%` matching `prompt_hash`, `0` NPU fallbacks) confirmed all 4 throughput regressions eliminated (ZAYA1.5-8B `accel-plain` `43.05 -> 191.39` PP & `19.92 -> 26.44` TG; Gemma 4 E2B `fast` spec `32.82* -> 42.25*` TG; SmolSwarm-9B `accel-plain` `4.95 -> 8.18` TG & `accel-spec` `6.37* -> 8.34*` TG; Bonsai 2.5 27B `accel-spec` `19.40 -> 24.80` PP & `6.42* -> 7.16*` TG). Clocks restored (`12/12 schedutil`, GPU `simple_ondemand 72 MHz`), `0` lingering processes. |
