# Changelog

All notable changes to TriPi are documented in this file.

## [3.3.0] - 2027-01-02

### Added
- **MHSP v3 Persistent Multimodal Memory & Arms A/B/C/D (`csrc/tripi_qwen4_mhsp.{h,c}`, `csrc/tripi_v4_moe.c`, `csrc/tripi_mm.{h,c}`, `csrc/tripi_scheduler.c`, `csrc/tripi_server_app.c`, `csrc/tripi_cli.c`, `tests/host/test_mm_mhsp_v3_unit.c`):**
  - Added additive 272-byte `MongrelKV v1.3.0` `MHSP v3` multimodal hybrid-state page support (44-byte `[228..272)` extension block carrying `mrope_delta`, `mrope_sec`, `mm_flags`, `next_image_idx`, and canonical 32-byte `media_digest`) with dynamic `header_bytes` validation, full 32-byte `mmproj` SHA-256 binding, single-pass `v4_moe` M-RoPE restore, and fail-closed `HAS_CANVAS_MROPE` rejection on non-canvas families while keeping `MHSP v1/v2` (228 B) and `csrc/exports/libtripi_engine.map` (25 public symbols) frozen.
  - Added `multimodal_prefix` capture on `/v1/hybridstate/qwen4/capture`, idempotent `X-TriPi-Hybrid-Renew` lease renewal without `lease_count` leakage, off-scheduler payload validation, and `/v1/chat/completions` suffix-only restore, zero-ViT full-media match, and sequential multi-image extension with exact gap-marker and BPE boundary guards.
  - Added Arm A/B/C controls (`TRIPI_MM_VISION_CACHE=0`, `--no-vision-cache`, per-request `disable_vision_cache`, per-item `vision_cache_hits`/`vision_cache_misses` counters, and RAM-only `TriPiV4MoeSlot` M-RoPE checkpointing bounded by `--max-prefix-slots`) plus `test-mm-mhsp-v3-unit` (ASan+UBSan+LSan + TSan), expanding the portable host manifest to `100` entries.

### Performance
- **`tripi-server --max-batch 1` Single-Stream Text Routing (`csrc/tripi_scheduler.c`, `tests/host/test_sched_unit.c`):**
  - Plain text requests on a batch-capable backend at an effective batch cap of 1 (`--max-batch 1` or a backend cap of 1) now run unchunked single-stream `tripi_generate` like `tripi-cli` and multimodal requests, instead of the chunked `B=1` batch path (`665.32` vs `723.79-749.02 tok/s` `PP512` on CIX P1, `+12.7%` peak text HTTP prefill). Requests that can hit or seed the split-prefix, conversation, disk checkpoint, or cross-process prefix index caches stay on the batch path, `--force-batch` still wins, and `--max-batch > 1` routing is unchanged.
- **Auto Mali ViT Fraction for `BF16` mmproj (`csrc/tripi_mm.{h,c}`, `csrc/tripi_server_app.c`, `csrc/tripi_cli.c`, `tests/host/test_bonsai2_vision.c`):**
  - `--vision-gpu-frac` now defaults to `auto`: `BF16` ViT weights on CPUs with `BFMMLA` run CPU-only (CIX P1: `0.24` Mali split regressed `BF16` ViT `+8.8%`, `2,504.5 -> 2,724.6 ms`), and every other mmproj format keeps the `0.24` Mali-G720 split. Explicit `--vision-gpu-frac <f>` values are never rewritten. `TriPiMmInfo` reports the resolved `vis_gpu_frac`, `vis_gpu_frac_auto`, and `vit_weight_type`.

### Fixed
- **Fail-Closed `--vision-gpu-frac` Parsing & Non-Finite Resolver Guard (`csrc/tripi_server_app.c`, `csrc/tripi_mm.{h,c}`, `tests/host/test_bonsai2_vision.c`, `tests/host/test_server_e2e_unit.c`):**
  - Added strict `server_parse_cli_vis_gpu_frac()` accepting `"auto"` or a finite float in `[0.0, 1.0]` and exiting `2` on missing arguments, negative values (including `-0.0`), `NaN`/`Inf`, `> 1.0`, leading whitespace, or trailing garbage.
  - Hardened `tripi_mm_resolve_vis_gpu_frac()`, `tripi_mm_open()`, and `server_factory_resolve_domains()` to fail closed to `0.0f` on non-finite inputs and normalize `-0.0f` to `+0.0f` so resolver, `TriPiMmInfo`, and GPU-vision domain leases agree across all IEEE-754 inputs.

### Changed
- **Ecosystem Documentation Alignment (`README.md`, `docs/`):**
  - Updated live integration documentation to reference `MongrelDB v0.72.2` (`v0.71.0+` C ABI) and `MongrelKV v1.3.0` (`MHSP v3`) while preserving historical dated benchmark records verbatim.

## [3.2.1] - 2027-01-02

### Performance
- **Anima-Gem-2.9B Tiers 1-3 & Cortex-A720 / Zhouyi V3 NPU Polish (`csrc/tripi_anima_npu.{h,c}`, `csrc/tripi_anima_dit.c`, `csrc/tripi_anima_text.c`, `csrc/tripi_anima_vae.c`, `tests/host/test_anima_wan21_opt_unit.c`):**
  - Added O(1) NPU `graph_lut` dispatch, `TRIPI_ANIMA_NPU_MODE=auto|on|off` auto-gating (eliminating low-share Q8 sync-tile overhead while preserving full NPU Q4_t and opt-in Q8 acceleration), parallel cache maintenance + whole-M Q4_t prequant, zero-spill `8x8` BFMMLA/Q4_t M-panel microkernels, 2D-blocked Flash attention (`BQ=32, BK=64` BFMMLA + FP32) with pre-transposed V, Cortex-A720 big-core pinning, persistent `TriPiExecutor` for the Qwen3 + Adapter text encoder, and 2D-blocked parallel VAE mid-attention + L1-hot direct BF16 conv packing.
  - Accelerated CIX P1 `anima-gem-2.9b-cpu-q8` (`512x512`: `18.88 -> 12.39 s/step`, `1.523x`; `896x1152`: `136.15 -> 64.39 s/step`, `2.114x`; text encode `4.751x`), `anima-gem-2.9b-accel-q8` (`1.739x` / `2.274x`), `anima-gem-2.9b-accel-q4` (`512x512`: `19.45 -> 10.58 s/step`, `1.838x`; `896x1152`: `138.78 -> 58.42 s/step`, `2.376x` with `0` fallbacks at `3.62 GiB` HWM), and `anima-edit` (`84.99 -> 54.67 s`, `1.555x`) at `53.37 dB` PSNR (`cos=0.999949`).
- **Wan 2.1 1.3B Text-to-Video Tiers 1-3 (`csrc/tripi_wan21.c`, `csrc/tripi_wan21_vae.c`, `tests/host/test_wan21_unit.c`, `tests/host/run_anima_wan21_opt_unit.sh`):**
  - Added 3-level `(MC=32, NC=32, KC=1024)` L2-blocked zero-spill `8x8` BFMMLA, persistent `WanDitWorkspace`, pre-transposed head-major `WanCrossKvCache`, 2D-blocked Flash SDPA, `B=2` batched CFG (`TRIPI_WAN21_BATCH_CFG`), parallel tiled UMT5 attention, single-dispatch fused causal Conv3d with L1-hot 1x1/3x3 packing, and parallel 2D-blocked 3D VAE mid-attention.
  - Accelerated CIX P1 `wan21-1.3b-t2v` (`256x160x5f`, 4 steps) E2E from `52.03 s` to `22.38 s` (`2.325x`, `-29.65 s`: UMT5 `2.283x`, DiT `2.519x`, Causal 3D VAE `1.476x`) at `48.40 dB` PSNR (`cos=0.999954`).

## [3.2.0] - 2027-01-02

### Added
- **Native MiniCPM-V-4.7-1B Support, Full-Vocab DSpark & `qwen35` MHSP (`csrc/tripi_mm.{h,c}`, `csrc/tripi_vision.{h,c}`, `csrc/tripi_v4_moe.c`, `csrc/tripi_drafter.c`, `csrc/tripi_npu.c`, `scripts/convert_minicpmv47_gguf.py`, `tests/host/test_minicpmv47_unit.c`):**
  - Added native `MiniCPM-V-4.7-1B` multimodal support (nearest-bucket 2D ViT positional embeddings, intra-ViT 2x2 window-attention merger, canvas M-RoPE, `TNPU0002` dense-Q8 NPU packing, and full-vocab lossless DSpark speculation).
  - Enabled linear GDN + Full-Attention `v4_moe` (`qwen35`) MHSP v1/v2 capture and restore with per-layer presence enforcement and `tripi_stats.hybrid_state_inject_ms` telemetry.
- **Zero-ABI-Break Per-Phase Prefill/Decode Thread Overrides (`csrc/tripi_engine_c.c`, `csrc/tripi_generate.c`, `csrc/tripi_dense27b.{h,c}`, `csrc/tripi_server_models.c`, `csrc/tripi_cli.c`, `csrc/exports/libtripi_runtime_int.map`):**
  - Added strict fail-closed `TRIPI_PREFILL_THREADS` / `TRIPI_DECODE_THREADS` environment variables, `--prefill-threads` / `--decode-threads` CLI flags, catalog JSON `prefill_threads` / `decode_threads` overrides, and internal runtime APIs (`tripi_engine_{set,get}_phase_threads`, `tripi_dense27b_set_phase_threads`) across `v4`, `v4_moe`, Dense-27B (preserving baseline `coop_threads` across lazy attach), and Zaya NPU speculative verify paths while keeping `libtripi_engine.map` frozen at 25 public symbols.
- **MongrelKV v1.2.0 Upgrade & ARM64 Hardware CRC32 (`csrc/tripi_mkkv.{h,c}`, `csrc/tripi_mkkv_cache.{h,c}`, `csrc/tripi_ckpt_transfer.c`):**
  - Added ARM64 hardware IEEE-802.3 `__crc32d` fast path and upgraded to MongrelKV v1.2.0 (`scope_id=9` MLA `k_pe`-only FP64 RoPE rebase with bit-invariant `c_kv`, FWHT modes `4..=7`, and `captured_token_origin` domain isolation across `ctx_compat_sha256` and scheduler checkpoints).
  - Raised default ARM64/NPU MKKV byte caps (`512 MiB` blob / `2 GiB` decoded) with fail-closed `TRIPI_MKKV_MAX_*` / `MONGRELKV_MAX_*` overrides and exact minimum byte hints in ceiling and HTTP 507 errors.

### Performance
- **`v4` / `v4_moe` PP512 Tiers 1-3 & Cortex-A720 Q8 SMMLA Polish (`csrc/tripi_v4_gdn.c`, `csrc/tripi_v4_qwen4.c`, `csrc/tripi_v4_attn.c`, `csrc/tripi_v4_moe.c`, `csrc/tripi_v4_dense.c`, `csrc/tripi_executor.c`, `csrc/tripi_engine_load.c`):**
  - Added chunked WY/UT matrix-form GDN prefill (`B=32`), GQA-shared blocked online-softmax causal SDPA (`Q_BLK=8, KV_BLK=32`), prefill-only lossless `Q8_I8MM4` dense FFN packing, L1D/L2 N-blocked `M=32/64` zero-spill Q8 SMMLA panels, fused SwiGLU-to-Q8 quantization, parallel fused `residual_add + rmsnorm`, and lock-free `cfg_seq` executor seqlock dispatch.
  - Lifted `MiniCPM-V-4.7-1B` `Q8_0` 8T CIX P1 `PP512` from `585.11` to `749.30 tok/s` (`+28.06%`, `683.3 ms`) with full bit-exact greedy parity.
- **Whisper & Kokoro-82M Audio Tiers 1-3 (`csrc/tripi_whisper.c`, `csrc/tripi_kokoro.c`, `tests/host/test_{whisper,kokoro}_kernels_parity.c`):**
  - Added L1/L2-blocked FP32/BF16 BFMMLA and hoisted `Q8_0` I8MM GEMM/Conv1d, Flash encoder attention, cross-KV reuse for `lang=auto`, opt-in `TRIPI_WHISPER_AUDIO_CTX=auto`, direct reflected-pad polyphase ConvTranspose1d, channel-parallel fused AdaIN + SIMD Snake1D, parallel BiLSTM and STFT/iSTFT, and exact FP32 acoustic frontend with BF16 ISTFTNet vocoder.
  - Achieved `7.99x` speedup on Kokoro-82M (`8,546.08 -> 1,069.98 ms`, `7.45x RT`, `40.25 dB` SNR, `cos=0.999953`) and `4.94x-6.23x` default BF16 / `13.50x-20.30x` `Q8_0` I8MM / `24.01x-38.15x` `CTX=auto` speedups on Whisper Small and Large-v3-Turbo on CIX P1 with 100% byte-identical transcripts.
- **Gemma-4 Continuous-Batch & Gemma4V ViT Tiers 1-3 (`csrc/tripi_gemma4.c`, `csrc/tripi_g4_kernels.c`, `csrc/tripi_vision.c`, `tests/host/test_gemma4_vit_opt_unit.c`):**
  - Added incremental dirty-row KV save, shared-prefix skip, 4T parallel KV transfers, resident-first slot ordering, batched `PLE(M=B)` and `HEAD(M=B)`, double-buffered Zhouyi V3 LSRAM kernels, LRU packed BF16 ViT weight cache, L2 M-blocking, 4-query attention, and fused post-norm residual adds.
  - Lifted Gemma-4 `E2B-it` `B=4` `TG128` throughput by `1.28x-1.33x` (`20.70 -> 26.43` / `19.07 -> 25.27 tok/s`) and `Gemma4V` ViT by `1.20x-1.24x` (`384px`: `402.60 -> 334.43 ms`; `512px`: `1,007.79 -> 816.07 ms`) on CIX P1 with 100% greedy token parity.
- **Ideogram 4 (`9.3B` NF4 DiT) Tiers 1-3 & Hardware Polish (`csrc/tripi_ideogram4.c`, `tests/host/test_ideogram4.c`):**
  - Added parallel AdaLN/SwiGLU/norms/QKV-MRoPE, reusable DiT and Qwen3-VL workspaces, cached text conditioning and MRoPE, Cortex-A720 big-core pinning, zero-copy `mmap` archive with validated borrowed NF4 absmax, fused aligned-64 NF4-to-BF16 NEON dequant, L2-blocked `8x8` BFMMLA GEMM, and balanced Flash attention.
  - Cut 4-step `256x256` CIX P1 E2E generation from `105.88 s` to `41.84 s` (`2.531x`, `-60.5%`) and peak HWM by `-4.19 GiB` (`14,905.9 -> 10,611.1 MiB`, `44.39 dB` PSNR).

### Fixed
- **Cross-Engine Parity, Disk Confinement & Memory Safety (`csrc/tripi_mkkv_cache.c`, `csrc/tripi_mm.c`, `csrc/tripi_scheduler.c`, `csrc/tripi_server_app.c`, `csrc/tripi_vision.c`):**
  - Hardened confined MKKV disk loading with `O_PATH|O_DIRECTORY|O_NOFOLLOW` ancestor walks (preserving execute-only `0711`/`0111` ancestor traversal), atomic `openat(..., O_NOFOLLOW)` leaf open, strict `.manifest.json` + `.raw` sidecar validation, and stat-hit digest verification.
  - Fixed streaming `/v1/completions` `cached_tokens` and multi-choice fanout usage reporting, decoupled GPU vision leases from GPU head policy, added scoped Cortex-A720 caller affinity pinning around vision encoding, added white alpha-compositing (`tripi_mm_composite_rgba_white_inplace` / `tripi_mm_decode_rgb8_memory`) for RGBA/LA/tRNS/GIF ViT inputs, and fixed a GCC 15 `-Werror=use-after-free` in `tripi_mm_splice_prompt_ex`.

## [3.1.0] - 2027-01-01

### Added
- **TOCTOU-Safe Stat-Verified Hydrated-First MKKV Fast Path (`csrc/tripi_mkkv_cache.{h,c}`, `tests/host/test_mkkv_unit.c`):**
  - Added `tripi_mkkv_cache_get_or_hydrate_path`, bounded path-metadata LRU control (`tripi_mkkv_cache_set_path_meta_limit`), and explicit invalidation helpers (`tripi_mkkv_cache_path_meta_{clear,wipe_tenant,wipe_path}`) with component-wise `O_NOFOLLOW` confinement, `(dev, ino, size, mtime, ctime)` verification, constant-time CRC32/SHA-256 pin checks, fail-closed stale eviction, and opt-in `TRIPI_MKKV_STRICT_DISK_REVERIFY=1` / `MONGRELKV_STRICT_DISK_REVERIFY=1` fallback.
  - Sized the default hydrated FP16 page cache (`TRIPI_MKKV_HYDRATED_DEFAULT_MAX_BYTES`) to `512 MiB` and expanded `TriPiMkkvHydratedStats` telemetry with path-metadata and stat fast-path counters.

## [3.0.2] - 2026-12-31

### Added & Fixed
- **MongrelKV `generic_global` (`scope_id=8`) & Gemma 4 30L/60L/E2B Support (`csrc/tripi_mkkv.{h,c}`, `csrc/tripi_gemma4.{h,c}`, `csrc/tripi_ckpt_transfer.c`, `csrc/tripi_mkkv_route.{h,c}`):**
  - Standardized `generic_global` (`scope_id=8`) with fail-closed global-layer coverage validation for Gemma 4 30L/60L/E2B and lifted the 64-layer limit with auto-router and `captured_token_origin` RoPE delta support.
- **Gemma 4 F2 SWA Rollback, Request Pinning & Hydrated FP16 Cache (`csrc/tripi_gemma4.c`, `csrc/tripi_mkkv.{h,c}`, `csrc/tripi_mkkv_cache.{h,c}`, `csrc/tripi_scheduler.{h,c}`, `csrc/tripi_server_app.c`):**
  - Fixed Gemma 4 F2 sliding-window attention (SWA) DMA rollback on injection failure.
  - Added CRC32/SHA-256 request pinning, O(1) numeric-scan skip, and a bounded hydrated FP16 LRU cache with unit coverage in `tests/host/test_mkkv_unit.c` and `tests/host/test_mkkv_route_unit.c`.

## [3.0.1] - 2026-12-31

### Performance & Fixed
- **MongrelKV / MHSP / CHSP Fast-Load & Direct KV Staging (`csrc/tripi_hash.c`, `csrc/tripi_mkkv.c`, `csrc/tripi_mkkv_cache.c`, `csrc/tripi_hybrid_cache.{h,c}`, `csrc/tripi_qwen4_mhsp.c`, `csrc/tripi_gemma4.c`):**
  - Accelerated SHA-256 (`8.26×`) and eliminated redundant page/blob re-hashing across MKKV and hybrid cache PUT/lookup paths (`5.96×–7.32×` faster cache PUT, `2.8×–5.2×` faster MHSP/MKKV validation).
  - Replaced intermediate FP32 scratch unpacking with direct-to-native KV staging and reduced redundant DMA cache maintenance on Gemma 4 injection (`2.73×–3.22×` faster `gemma4_inject`, `-43%` DMA clean volume) with zero public ABI changes and bit-exact numeric parity.
  - Added regression and parity coverage in `tests/host/test_mkkv_unit.c` and `tests/host/test_qwen4_hybrid_unit.c` (all 12 host suites passing under GCC 16 and Clang 23 ASan/UBSan/LSan/TSan + ARM64 cross-compile).

## [3.0.0] - 2026-12-30

First major release aligning TriPi with **MongrelKV™ `v1.0.0`**, **Mindfall™ `v1.0.0`**, and **MongrelDB™ `v0.71.0`** (including opt-in in-engine BM25 recall fusion).

### Added
- **Opt-In MongrelDB `v0.71.0` In-Engine BM25 Recall Fusion (`csrc/tripi_recall.{h,c}`, `csrc/tripi_recall_plan.{h,c}`, `csrc/tripi_backend_bind.{h,c}`, `csrc/tripi_server_app.{h,c}`, `csrc/tripi_cli.c`):**
  - Newly created recall stores on MongrelDB `v0.71.0` maintain a dedicated nullable `bm25_text` column (`id=8`) with `MDB_INDEX_BM25` (`mongreldb_schema_add_index_v4`), persisted via `TRM1` v2 metadata (`TRIPI_RECALL_META_FLAG_HAS_BM25`) with automatic read-only probing when a sidecar is absent.
  - Added additive `libtripi_recall.so` symbols (`tripi_recall_ctx_has_bm25`, `tripi_recall_bulk_load_{flat,scoped}_v2`, `tripi_recall_query_{flat,scoped}_v2`) and `TriPiRecallStore` controls (`tripi_recall_store_set_bm25`, `tripi_recall_store_set_bm25_weight`, `tripi_recall_store_bm25_enabled`, `tripi_recall_store_has_bm25_index`) with UTF-8/NUL query sanitization, scoped private partition propagation, and fail-closed `-ENOTSUP` on legacy pre-`0.71.0` stores/libraries.
  - Wired opt-in `--recall-bm25` / `--no-recall-bm25` (`TRIPI_RECALL_BM25=1`, default **OFF**) into `tripi-server` (advertising `"recall_bm25"` in `/health`) and `tripi-cli`, keeping existing v1 `mongreldb_table_search` Sparse + FM-index + HNSW weights and latency completely unchanged by default.
- **Governance & Trademark Policy (`LICENSE`, `TRADEMARKS.md`, `README.md`):** Updated `LICENSE` to canonical OSI Apache-2.0 text and added `TRADEMARKS.md` covering TriPi™ branding alongside Apache-2.0 code licensing.

### Changed
- **MongrelDB `v0.71.0` Upgrade (`csrc/tripi_version.h`, recall sources, scripts, tests, docs):** Bumped `TRIPI_MONGRELDB_VERSION` from `"0.70.4"` to `"0.71.0"` and updated runtime, test, and documentation references while preserving historical `v2.0.0` RULER 128K artifact records.

### Verification
- **Host CI Gates (x86_64, `WERROR=1`):** `make check-version`, `make check-docs` (`8/8`), `tests/host/test_ci_gates.sh` (`58/58`, incl. `8/8` export maps & AArch64 cross-link), `test-recall-pack-unit` (`191` checks incl. `test_opt_in_recall_bm25`), `test-recall-isolation-unit` (`2,422` checks ASan+TSan incl. legacy `-ENOTSUP`), `test-episodic-archive-unit` (`609` checks ASan+TSan), `test-recall-arbiter-unit` (`173` checks), `test-recall-mcp-unit`, `test-abi-smoke`, `test-abi-compat`, `test-python-abi-unit`, `test-packaging-unit`, `test-container-unit`, and `test-server-e2e-unit` (`1,405` checks ASan+TSan) ALL PASS.
- **CIX P1 ARM64 Hardware Verification (`libmongreldb.so` `v0.71.0`, GCC 16.2.0 `WERROR=1`):** `0` warnings across all DSOs and binaries; `tripi-test` `recall_mongreldb_a520` (with live `MDB_INDEX_BM25` + `mongreldb_table_search_v2` toggle & query), `recall_linear_concurrent_f3`, and `recall_affinity_policy` PASS; paired 40-query × 19,982-chunk A/B benchmark confirmed default OFF leads overall MRR (`0.8383` at `6.19 ms` p50 vs `0.8342` at `7.97 ms` p50 with `--recall-bm25`, while `--recall-bm25` `w=0.5` lifts exact-symbol Hit@1 to `10/10`).

## [2.1.0] - 2026-12-27

### Added
- **Opt-In Hybrid-State v2 Recurrent Quantization Capture (`csrc/tripi_nemotron_h.{h,c}`, `csrc/tripi_qwen4_mhsp.{h,c}`, `csrc/tripi_v4_qwen4.c`, `csrc/tripi_engine_c.c`, `csrc/tripi_server_app.c`, `csrc/exports/libtripi_{v4,runtime_int}.map`):** Added exported `_ex` capture entry points (`tripi_nh_chsp_{size,serialize}_ex`, `tripi_q4_mhsp_{size,serialize}_ex`, `tripi_v4_q4_slot_mhsp_{size,serialize}_ex`, `tripi_engine_{nh_chsp,q4_mhsp}_{size,serialize}_ex`) and an opt-in `"recurrent_quant"` (`"fp32"` default, `"int8_g32"`, `"bf16"`) capture selector on `POST /v1/hybridstate/{cascade,qwen4}/capture` advertising `X-TriPi-Hybrid-Recurrent-Quant`, while preserving all v1 FP32 defaults and the `25`-symbol public `libtripi_engine.map` ABI.

### Fixed
- **NPU/CPU & Speculative Drafter Throughput Regression Fixes (`csrc/tripi_v4_moe.c`, `csrc/tripi_v4_qwen4.c`, `csrc/tripi_v4_pack.c`, `csrc/tripi_runtime.c`, `csrc/tripi_executor.c`, `csrc/tripi_cix.c`, `csrc/tripi_dflash2.inc`, `tests/host/test_v4_families_unit.c`):**
  - Restored explicit AArch64 512-bit AXI burst reads (`vld1q_f32_x4` + 16B tail + portable scalar fallback) across all non-cacheable `aipu.ko` NPU DMA read paths in `csrc/tripi_v4_moe.c`, `csrc/tripi_v4_qwen4.c`, and `csrc/tripi_v4_pack.c`, and parallelized `tripi_v4_moe_merge_npu_delta_layer()` over rows `n > 1` with a single-row / `nt <= 1` fast path.
  - Restored caller thread pinning to `cpu_ids[0]` in `tripi_runtime_create()` (respecting `TRIPI_NO_PIN`) with LIFO/FIFO multi-instance restoration (`V4TlsPinState`) in `tripi_runtime_restore_caller_affinity()` and `tripi_runtime_destroy()`, keeping `ecfg.pin_caller = false` for unpinned multi-tenant server scheduling and preserving caller affinity across `pin_caller=false` executor teardowns.
  - Bound static `slice == worker_tid` execution (eliminating dynamic `next_slice++` shuffling and caller slice stealing) for non-nested fixed-width `!slot->is_range` dispatches in `csrc/tripi_executor.c`, preserving dynamic work-stealing for `tripi_executor_dispatch_parallel()`, nested dispatches, and under-provisioned pools.
  - Restored single-dispatch execution with a cache-line-isolated C11 sense-reversing atomic spin barrier (`DfBarrier`) across `driver_run_dflash2()` (~65 dispatches to 1) and `driver_run_zaya_draft()` (~18 dispatches to 1), wrapped synchronous `TriPiCixCtx` executor entry points in scoped `TriPiExecAffGuard` caller pinning to `ctx->cpu_ids[0]`, clamped `cix_exec_nt()` against both active and spawned threads, and added Suite 14 (`14a`–`14e`) regression tests in `tests/host/test_v4_families_unit.c`.
- **Hybrid-State v2, MHSP/CHSP, Checkpoint Transfer & Export-Map Hygiene (`csrc/tripi_ckpt_transfer.{h,c}`, `csrc/tripi_qwen4_mhsp.{h,c}`, `csrc/tripi_nemotron_h.{h,c}`, `csrc/exports/libtripi_cix.map`):**
  - Delegated `tripi_ckpt_hybrid_page_inspect()` envelope decoding to `tripi_hybrid_envelope_recurrent_quant()`, enforced `last_hidden_valid == 1` on CHSP pages, derived overflow-safe expanded FP32 recurrent state sizes so compressed v2 (`int8_g32` / `bf16`) pages verify cleanly against `expect->dst_alloc->recurrent_state_bytes`, and cleared stale `TRIPI_CKPT_FLAG_HAS_ADAPTERS` / adapter digests when sealing adapter-free pages into reused manifests.
  - Enforced canonical `row->layer_id == i` (and explicit trailing MTP row placement) in `mhsp_view_check()` and `mhsp_parse()`, eliminating stack-allocated `seen_id[4096]` arrays and preventing layer-permutation corruption; propagated `err`/`err_cap` diagnostics in `tripi_nh_chsp_serialize_ex()` and added Int8Group32/BF16 overflow boundary unit tests.
  - Replaced the wildcard `tripi_*;` export in `csrc/exports/libtripi_cix.map` with an explicit `118`-symbol non-wildcard table with zero overlap against `libtripi_runtime_int.map`.
- **Core Loaders, Anima DiT/NPU, KV Hadamard, NVMe `io_uring`, LoRA Trainer & Wan 2.1 Output Isolation (`csrc/tripi_anima_dit.c`, `csrc/tripi_anima_npu.c`, `csrc/tripi_whisper.c`, `csrc/tripi_kokoro.c`, `csrc/tripi_kv_hadamard.{h,c}`, `csrc/tripi_stream.c`, `csrc/tripi_lora_train.c`, `csrc/tripi_wan21.c`, `csrc/tripi_video_gen.c`):**
  - Converted `anima_run_linear_npu()` to return explicit error status, executing CPU fallback only when full CPU weights exist and propagating fatal NPU errors cleanly across all 6 DiT block call sites without exposing partial/uninitialized buffers.
  - Added architectural caps, pre-narrowing `int64_t`/`uint64_t` validation, and `__builtin_mul_overflow` guards across Whisper GGUF/SafeTensors and Kokoro BiLSTM/Conv/config loaders; hardened `tripi_anima_npu.c` opens (`O_RDONLY | O_NONBLOCK | O_CLOEXEC`, `S_ISREG`, `snprintf` truncation) and DMA tile/buffer capacity validation; enforced exact norm/bias tensor sizes, checked wide arithmetic, and pre-allocation `ram_cap` gating in `tripi_lora_train.c`.
  - Made `tripi_kv_hybrid_init_ex()` transactional (preserving existing cache/side-state on failure, unmapping all 6 old buffers on replace, and keeping `calloc`/`free` outside `g_hybrid_ext_lock`), drained `io_uring_queue_exit()` before waking waiters on terminal `io_uring` errors in `tripi_stream.c`, and isolated Wan 2.1 `png_sequence` outputs into unique per-job/per-run subdirectories with partial-output cleanup on cancel or failure.
- **Recall Integrity, Server Admission, Video Tenant Isolation, Responses `429` & Router Header Hygiene (`csrc/tripi_recall_plan.{h,c}`, `csrc/tripi_server_app.c`, `csrc/tripi_server_routes_video.c`, `csrc/tripi_prompt.{h,c}`, `csrc/tripi_responses.c`, `tools/replica_router/router.py`):**
  - Preserved exact root-relative `doc_id`s on subpath reindexes (`tripi_recall_store_index_path_under_root()` / `tripi_recall_plan_reindex_scoped_under_root()`), rejected `prune=true` on subpaths (`HTTP 400`), switched to atomic post-bulk-load tombstoning, looped exact `fread` reads, decoupled `prune_missing` from `overwrite`, propagated `-errno` sync/flush errors (`HTTP 507`/`500`), and added `camelCase` boundary matching to `tool_name_has_token()`.
  - Validated imported checkpoint CHSP/MHSP pages via `tripi_hybrid_admit_page()` against the leased runtime codec and adapter digest before caching (`HTTP 422` on malformed/poisoned pages), unified tenant resolution and authentic originating principal tracking across all 4 video endpoints, surfaced quota/backpressure rejections on `POST /v1/responses` as `HTTP 429` + `Retry-After` (`tripi_prompt_exec_submit_ex()`), and enforced strict `x-tripi-tenant` / `x-goog-api-key` validation, canonical header stripping, and log redaction in `tools/replica_router/router.py`.
- **Benchmark Telemetry & Documentation Truth Sync (`csrc/tripi_bench.c`, `bench/scoreboard.json`, `README.md`, `docs/BENCHMARKS.md`, `docs/models/`, `docs/IMAGE_EDITS_AND_VARIATIONS.md`, `docs/ROADMAP.md`, `docs/CI_AND_TESTING.md`):**
  - Aligned PixelLM default `req_prompt` (`6`) and computed `prompt_len_matched` truthfully in `csrc/tripi_bench.c`, refreshed `bench/scoreboard.json` (`37` models / `113` targets, `tripi_version: "2.1.0"`) and model guides with verbatim post-fix `runs=3` CIX P1 records across all 10 re-measured targets, and reconciled Ideogram 4 HTTP status (`variations` live, built-in HTTP `edits` `HTTP 501`) and closed KV-Page Scoring Wave 7B records across docs.

### Benchmarks & Verification
- **Refreshed CIX P1 `runs=3` Scoreboard & Controlled 40-Block Interleaved ABBA Recovery (`dee5e3c`, identical compiled C11/SPIR-V code to `v2.1.0`, `perf_mode.sh on`, `--runs 3 --prompt-len 512`, `0` NPU fallbacks):**
  - `zaya1.5-8b-accel-plain`: `pp512` **`43.05 -> 191.39 tok/s`** (**`+344.6%`**, beating `v1.16.2` by `+79.7%` in ABBA mean) and `tg128` **`19.92 -> 26.44 tok/s`** (`+32.7%`); `zaya1.5-8b-accel-sf`: `pp512` **`42.87 -> 187.66 tok/s`** and `tg128` `13.30* -> 15.64* tok/s`; `zaya1.5-8b-cpu-plain`: `158.92 -> 163.88` PP / `27.42 -> 28.37` TG.
  - `gemma4-fast-accel-spec`: `tg128` **`32.82* -> 42.25* tok/s`** (**`+28.7%`**, `tau=2.12`, beating `v1.16.2` `42.07` ABBA mean) and `pp512` **`392.35 -> 426.79 tok/s`**; `gemma4-fast-accel-plain`: `pp512` **`639.56 -> 658.15 tok/s`** (`0.78 s` TTFT) / `27.57` TG.
  - `smolswarm-9b-accel-plain`: `tg128` **`4.95 -> 8.18 tok/s`** (**`+65.3%`**) and `pp512` **`40.74 -> 44.72 tok/s`**; `smolswarm-9b-accel-spec`: `tg128` **`6.37* -> 8.34* tok/s`** (**`+30.9%`**) and `pp512` **`39.28 -> 44.63 tok/s`**; `smolswarm-9b-cpu-plain`: `27.53 -> 31.40` PP / `7.20 -> 7.63` TG.
  - `bonsai-27b-accel-plain`: `pp512` **`19.42 -> 24.76 tok/s`** (`+27.5%`) / `tg64` **`4.94 -> 5.17 tok/s`**; `bonsai-27b-accel-spec`: `pp512` **`19.40 -> 24.80 tok/s`** (`+27.8%`) / `tg64` **`6.42* -> 7.16* tok/s`** (`+11.5%`, `pass_p50` `297.05 -> 297.04 ms` parity vs `v1.16.2`).
- **CIX P1 Hardware Gate (`MEASURED` at `dee5e3c`, GCC `16.2.0-8 -O3 -flto=auto`, `shaderc 2026.5-1`):** `make clean && make -j8 WERROR=1` (**`0` warnings** across all `8` DSOs; `118`-symbol `libtripi_cix.so.1` with `0` `tripi_executor_*` overlap; `TRIPI_V4_2.1` verified; `80` 512-bit NEON `ld1` AXI burst loads verified in LTO disassembly), `make strict-test` (**`79/79`** PASS, `0` skipped, `0` failed), `make sanitize WERROR=1` (**`56/56`** PASS, `0` warnings), and native ARM64 `test-abi-smoke`, `test-python-abi-unit` (`15/15`), and `test-packaging-unit` (`24/24`) ALL PASS.

---

## [2.0.2] - 2026-12-27

### Fixed
- **ARM64 GCC 16 LTO `WERROR=1` Compatibility (`csrc/third_party/stb_image.h`):** Replaced `stb_image`'s stack-address GIF EOI sentinel (`(stbi_uc *)s`) with a static sentinel object (`&stbi__gif_eoi_marker`), eliminating a GCC 16 `-flto=auto` `-Werror=return-local-addr` failure in `tripi_stbi_load_from_memory()` (`libtripi_runtime_int.so.1`) while preserving `STB_IMAGE_STATIC` symbol isolation.
- **Scheduler Drain-Accounting Ordering (`csrc/tripi_scheduler.c`, `tests/host/test_sched_fairness_unit.c`):** Committed `sched_q_mark_finished_locked()` (tenant `active_count--`), slot release/prefix-cache transfer, and terminal counters under `s->mu` strictly *before* publishing `r->done = true` and broadcasting `r->done_cv` in `req_finish_ex()`, decremented `s->stats.active_requests` in `sched_finish_active_slot()`, and kept the detached-cancel `in_flight_cancels` barrier held until after `r->done` is signaled. Eliminated the drain-accounting race observed under TSan in `test-sched-fairness-unit`.
- **Race-Free Safe-Teardown Signal Harness (`tests/host/test_ci_gates.sh`):** Replaced `write('R')` + `pause()` in safe-teardown self-tests `5a` (`term_ok`) and `5b` (`int_ok`) with POSIX `sigprocmask(SIG_BLOCK)` + `sigsuspend()` and verified `5a` exits cleanly on `SIGTERM` without `SIGINT` escalation.

---

## [2.0.1] - 2026-12-27

### Added
- **Parallel Host CI Execution (`scripts/ci_host_suites.sh`):** Added `--jobs N` / `-j N` CLI flag and `TRIPI_CI_JOBS` environment override (default `min(4, os.cpu_count() or 1)`, `--jobs 1` for serial) using `concurrent.futures.ThreadPoolExecutor` with per-entry isolated `TMPDIR`s, serialized `/tmp/tripi_deploy_val.*` lock guard, heavy-pole-first scheduling, and 100% deterministic manifest-ordered stdout and JSON reporting across all `98` entries.
- **Post-`v2.0.0` Memory, Hybrid-State & Recall Foundations (`b0aa93d`, `ddadf9d`, `d32dee2`):** Added Hadamard 4-in-1 KV compression, lazy anonymous KV `mmap`, Bolt `FA_5_11_17_23` global-only zero-offset MKKV auto-routing (`TRIPI_MKKV_ROUTE_ALLOWED_FA_5_11_17_23_ZERO`), server-owned leased persistent hybrid handles (`X-TriPi-Hybrid-Lease` / `X-TriPi-Hybrid-Revoke`, zero-copy `TriPiHybridPageRef`), and Stage-0 typed recall pointer stubs with ephemeral vs. persistent invalidation.

### Security & Stability
- **ABI, KV Hadamard, Hybrid Cache, Recall Invalidation & Scheduler Remediation (`csrc/tripi_kv_hadamard.{h,c}`, `csrc/exports/libtripi_v4.map`, `csrc/tripi_hybrid_cache.{h,c}`, `csrc/tripi_recall_plan.{h,c}`, `csrc/tripi_episodic_archive.c`, `csrc/tripi_scheduler.c`):**
  - Restored `TriPiKvHybridCache` to exact `v2.0.0` `152`-byte LP64 layout (`_Static_assert`) and legacy `sink_cap = 0` behavior via a lock-free `atomic_flag` side-state table, moved the 4 post-`v2.0.0` `libtripi_v4` symbols into `TRIPI_V4_2.1`, unified NEON/scalar `NaN`/`±Inf` block zeroing + FP16 subnormal rounding in `kv_quant_had4_rotated()`/`kv_fp32_to_fp16()`.
  - Accounted global and per-tenant retired bytes in `tripi_hybrid_cache_put_ex()` with overflow-checked arithmetic, bounded `tenant_gens` (`1024`), added `tripi_hybrid_cache_set_lease_ttl_ms()` (wired with default `300000` ms / `TRIPI_HYBRID_LEASE_TTL_MS`), and added family-checked `tripi_hybrid_cache_release_or_delete_family()` (wired into `DELETE /v1/hybridstate/{cascade,qwen4}/pages/*` returning `HTTP 409` on cross-family mismatch).
  - Bounded `snprintf` truncation in `tripi_tool_archive_compress_scoped_ex()`, hardened `tripi_tool_obs_type_infer()` to token-boundary matching, added `tripi_recall_path_within_root()` and `tripi_tool_archive_invalidate_persistent_ex()` (wired into `handle_recall_reindex()` and `tripi_episodic_on_repo_reindex()` so invalidated persistent tool docs are purged from `ToolOutputArchive`, MongrelDB `srv->recall`, and episodic search cache while preserving ephemeral snapshots), and fixed `tripi_scheduler.c` slot-release state on LoRA sync failure.
- **Core Loader, NPU/GPU/VPU, NVMe Stream, Executor & Visibility Hardening (`csrc/tripi_ideogram4.c`, `csrc/tripi_whisper.c`, `csrc/tripi_npu*.c`, `csrc/tripi_anima_npu.c`, `csrc/tripi_executor.c`, `csrc/tripi_stream.c`, `csrc/tripi_cix.c`, `csrc/tripi_gpu_v4.inc`, `csrc/tripi_vision.c`, `csrc/tripi_vpu.c`, `csrc/tripi_device_lease.c`, `csrc/tripi_wan21.c`, `csrc/tripi_mm.{h,c}`):**
  - Hardened Ideogram 4 GGUF/SafeTensors, Whisper GGUF, Gemma-4 single-open `.tnpu`, and Anima `TNPU0005` validation with overflow-checked extents, duplicate-key rejection, `O_NONBLOCK|O_CLOEXEC` + `S_ISREG` checks, and `pthread_create()` failure fallback.
  - Snapshotted `TriPiExecutor` weights per dispatch frame, fixed `io_uring` CQE short-read 4K-aligned bounce handling and terminal error waiter draining, checked all CIX/Vision allocations and signed dimension math, added atomic quarantine/stats/mutex guards across NPU/VPU/GPU/Wan 2.1, and isolated `stb_image` behind `STB_IMAGE_STATIC` + `tripi_stbi_*` exports.
- **Server Security, Auth/Quotas, Live Protocol Headers, Router & Gateway Remediation (`csrc/tripi_server_app.c`, `csrc/tripi_auth.{h,c}`, `csrc/tripi_server_http.{h,c}`, `csrc/tripi_anthropic.c`, `csrc/tripi_gemini.c`, `csrc/tripi_server_routes_*.c`, `csrc/tripi_media_fetch.c`, `csrc/tripi_ollama_hub.c`, `tools/replica_router/router.py`, `tools/grpc_gateway/`, `webui/`, `scripts/tripi_recall_mcp.py`):**
  - Gated `/v1/recall/reindex` and `/v1/internal/checkpoints/{export,import}` as `TRIPI_AUTH_ROUTE_ADMIN`, enforced `--index-dir` canonical confinement + subpath `prune` rejection + MCP absolute-path rejection, required replay-window `timestamp_ms` on checkpoint export, and eliminated an MKKV export length use-after-release.
  - Wired real `x-goog-api-key`, `anthropic-version`, `anthropic-beta`, protocol-specific pre-body error envelopes, unified `LEGACY_KEY + X-Tenant-Id` resolution, per-tenant RPM/quota enforcement across recall/hybridstate/audio/video/images/batches/count-tokens, bounded DNS resolver concurrency (`16`) & multipart/PDF part caps, O(1)-RAM `/v1/files` spool deferral, verified tenant-bound replica router checkpointing + connection/body bounds, proto3 `optional float` gRPC greedy `temperature=0.0` + bounded reads, and WebUI OpenAI `{type:"file"}` parts + `X-Conversation-Id`.

### Fixed
- **Packaging & License Hygiene (`Makefile`, `packaging/build_deb.sh`, `packaging/package_tarball.sh`, `packaging/Dockerfile.arm64`, `bindings/python/`):**
  - Installed static Web UI assets (`webui/{index.html,app.js,style.css}`) into `$(DESTDIR)$(DATADIR)/webui` (`$(PREFIX)/share/tripi/webui`, matching `TRIPI_INSTALL_DATADIR/webui` in `csrc/tripi_server_routes_files.c`) across `make install`/`uninstall`, `.deb`, release tarballs, and `packaging/Dockerfile.arm64`, with full staging and uninstall verification in `tests/host/test_packaging_unit.sh`.
  - Resolved Python wheel license conflict in `bindings/python/pyproject.toml` and `bindings/python/build_wheel.py` (`MIT` -> `Apache-2.0`, matching root `LICENSE`).
- **Build Hygiene (`Makefile`, `tests/host/test_ci_gates.sh`):**
  - Guarded parse-time `$(shell $(call UPDATE_STAMP,...))` writes in `Makefile` against `make -n` dry-runs (`MAKE_DRY_RUN`) and non-build goals so `make -n` creates zero files or directories (verified by `test_ci_gates.sh`).
  - Added `csrc/tripi_v4_families.h` to installed `PUB_HDRS` so all exported `TriPi::v4` family APIs ship with an installed standalone header.
  - Added `-Wl,--no-undefined` to `LINK_SHLIB` for release DSOs (gated off for `-fsanitize=` builds).
  - Synced `test-hybridstate-route-unit` TSan coverage in `scripts/ci_host_suites.sh` and `docs/CI_AND_TESTING.md`.
- **Benchmark Truth & Documentation Sync (`README.md`, `AGENTS.md`, `docs/`):**
  - Split mixed highlight rows in `README.md` (separating Gemma-4 `fast` plain vs. spec, Qwen3.5 `accel-plain` vs. Qwen4 `UD-IQ4_NL` CPU-only), tagged `gpt-oss-120b` as `(hist)`, specified `256x256` 4-step on Ideogram 4, and clarified `0 skipped` applies to the `96` staged targets alongside `17` preserved historical and `5` unstaged registry entries.
  - Reconciled `docs/BENCHMARKS.md` prose bullets and `docs/models/{bonsai-2.5-27b,smolswarm-9b,qwen3.5-35b-a3b}.md` CLI comments with live `v2.0.0` `runs=3` medians in `bench/scoreboard.json`, noted the unrecorded `npu_jobs: 0` scheduler-batch telemetry counter on `gemma4-*-accel-batch4`, and added an honest `v2.0.0` vs. historical `v1.x` delta summary.
  - Updated `docs/C_ABI.md` to live ABI **v1.3** (`128 B` `TriPiAbiGenOptions` and E4 sampler/logprob types), updated `docs/LONG_CONTEXT_AND_RECALL.md` for `FA_5_11_17_23` auto-routing and `vt_multihop` strict `all_match` (`5.0%`, `1/20`) alongside partial credit (`52.5%`), converted 8 broken pre-`v2.0.0` `../csrc/tripi_v2.c` links in `docs/RESEARCH_SGF_AND_SOLOSPEC.md` to backticked historical references, updated stale layout filenames/symbols in `AGENTS.md`, and documented explicit scope boundaries for PDF (`docs/DOCUMENT_INPUT_AND_WEBUI.md`), Ollama Hub (`docs/OLLAMA_HUB_AND_BLOBS.md`), Audio WAV/PCM (`docs/AUDIO_AND_VIDEO_PROTOTYPES.md`), and Ideogram 4 `HTTP 501` (`docs/IMAGE_EDITS_AND_VARIATIONS.md`).

---

## [2.0.0]

TriPi `v2.0.0` completes Phases 0–6 of the `v2.0` architectural unification, security hardening, multimodal/audio/video expansion, and live CIX P1 (Sky1 / CD8180) hardware verification (`37` models / `113` targets in `bench/scoreboard.json`, `98` portable host manifest entries, `170` AArch64 cross-check TUs, `33` Valhall SPIR-V shaders, strictly `25` public ABI symbols in `libtripi_engine.so.1`, and `0` allowlisted reachability items).

### Added
- **Phase 3 — Unified Handle-Based `libtripi_v4.so.1` Runtime & Narrow `25`-Symbol Public ABI:**
  - Replaced legacy global/TLS-bound `libtripi_v2` with explicit handle-based `TriPiRuntime` + `libtripi_v4.so.1` (`354` explicit non-wildcard symbols) across Dense, MoE, ShortConv, GDN, LoopRes, ZAYA, Qwen4, GPT-OSS/Eagle3, and continuous batching, split internal sibling exports into `libtripi_runtime_int.so.1` (zero wildcards), narrowed `csrc/exports/libtripi_engine.map` to strictly the `25` public `tripi_engine_abi.h` symbols, added work-stealing `TriPiExecutor`, `TriPiVkContext`, per-domain device leases, and `test-v4-families-unit`.
- **Phase 4 — Real NEON BERT Embeddings, Cross-Encoder Reranking, Hardened HTTP/TLS Hub & Fetch, WebUI/PDF & Scoped Recall:**
  - Added ARMv9.2 NEON (`F32`/`F16`/`Q8_0` SDOT) multi-threaded bidirectional BERT/XLM-R encoder (`csrc/tripi_bert_enc.{h,c}`) and cross-encoder reranker (`csrc/tripi_rerank.{h,c}`, `pooler.dense + tanh()`), live-verified on CIX P1 (`bge-small-en-v1.5`: `106.58 tok/s`, `cos=1.000000` vs PyTorch; `ms-marco-MiniLM-L-6-v2`: `306.97 ms` / 8 docs, `26.06 docs/s`, `max_abs_diff=1.91e-11` vs PyTorch).
  - Implemented real pinned-IP HTTP/1.1 + OpenSSL TLS clients with SNI/hostname preservation and fail-closed SSRF guards for `csrc/tripi_ollama_hub.{h,c}` and `csrc/tripi_media_fetch.{h,c}`; mounted `/v1/files`, `/v1/batches`, zero-XSS static WebUI, `--enable-pdf`, `--enable-ollama-hub`, `/v1/admin/kv-profile`, `/v1/admin/recall/migrate`, and R2/R3 tenant/conversation-isolated recall + stdio MCP.
- **Phase 5 — Real gRPC HTTP/2 Gateway, Cross-Replica Checkpoint Transfer, Image Edits, Offline LoRA Training & Audio/Video (`0` Allowlisted Reachability):**
  - Added real `grpcio` HTTP/2+Protobuf gateway (`--check-proto-sync`, `Health`, `Ready`, unary `Generate`, streaming `GenerateStream`, mid-stream cancel).
  - Wired opt-in `--enable-ckpt-transfer` (`POST /v1/internal/checkpoints/{export,import}`) for HMAC-authenticated `TCXT0001` transfer across `v4` `TriPiSnapshot` (`TV4S` v1), Gemma-4 `MKKV` v2, and Cascade 3 `CHSP` / Qwen4 `MHSP` v1.
  - Added Wan 2.1 and FLUX.2 VAE encoders (`cos=0.999998` and `0.999982` vs PyTorch FP32) and wired `POST /v1/images/{edits,variations}` with exact unmasked region preservation (`MAE=0.00`).
  - Added real offline frozen-backbone LoRA trainer (`build/tripi-lora-train`, Dense GQA + Hybrid GDN chunked BPTT) verified on CIX P1 (`ERNIE-4.5-0.3B` `0.399 GiB` HWM, val NLL `5.25 -> 2.28`; `SmolSwarm-9B` `4.91 GiB` HWM `0` swap, val NLL `6.06 -> 5.14`, PEFT reload via `tripi-cli --lora`).
  - Added pure-C11 Whisper ASR (`whisper-small` 80-mel `RTF=1.15`, `whisper-large-v3-turbo` 128-mel `RTF=7.56`, `WER=0.000`), Kokoro-82M 24 kHz TTS with zero-dep C11 English G2P (`RTF=1.06`, `0.94x RT`), and phase-sequential Wan 2.1 1.3B T2V (`256x160x5f` 4-step in `50.26 s`, `11.70 GiB` peak HWM, `0` swap), wired into `POST /v1/audio/{transcriptions,translations,speech}`, `POST/GET/DELETE /v1/videos/generations*`, CLI `--transcribe`/`--speak`/`--video-out`, `test-whisper-kokoro-unit`, `test-wan21-unit`, and loopback E2E Suites M/N/O/P (`98` host manifest entries, `53/53` `kCanonicalRoutes[]`, empty `scripts/ci_reachability_allowlist.json`).
- **Phase 6A–6B — Opt-In `--recall-corpus-stats`, Live `runs=3` Scoreboard (`37` Models / `113` Targets), Live `N=20`/Task Pure-C RULER 128K & Automated Doc-Sync CI Gate:**
  - Wired `tripi_stats_top_terms()` / `tripi_stats_term_count()` behind opt-in `--recall-corpus-stats` / `TRIPI_RECALL_CORPUS_STATS` (default OFF, fail-closed `HTTP 400` when OFF, scope-isolated per R2 partition with `TCS1` v1 persistence, explicitly tagged `mode="programmatic_lexical_counter"` / `distinct_from_llm_aggregation=true`).
  - Upgraded `csrc/tripi_bench.c` to enforce `runs >= 3`, add untimed warmup on vision/diffusion/audio/video/embed/rerank/LoRA targets, eliminate Ideogram 4 and Anima 896 VAE linear extrapolations, mark non-default regressing comparison tracks, and add 8 new Phase 4B/5 targets (`whisper-small`, `whisper-large-v3-turbo`, `kokoro-82m`, `wan21-1.3b-t2v`, `anima-edit`, `bge-small-embed`, `minilm-rerank`, `ernie-0.3b-lora-train`).
  - Merged `96/96` live `runs=3` CIX P1 targets (`0` failed, `0` NPU fallbacks) + `17` preserved historical targets into `bench/scoreboard.json` (`37` models / `113` targets), added 5 new model guides (`docs/models/{whisper,kokoro-82m,wan21-t2v-1.3b,bge-small-embed,minilm-rerank}.md`), and recorded genuine `N=20`/task (`160` samples × 3 tracks) live Pure-C LLM RULER 128K in `bench/ruler_128k_pure_c_live_v200.json` (**`0.44%`** Track A -> **`77.19%`** Track B retrieval-only, `100.0%` across all 5 NIAH tasks -> **`89.47%`** Track C with opt-in `programmatic_lexical_counter`, constant `19.12 MiB` KV).
  - Added zero-dependency `scripts/ci_check_docs.py` (`make check-docs`), wired into `.github/workflows/ci.yml` and self-tested in `tests/host/test_ci_gates.sh`.

### Fixed
- **Phase 6B Live Hardware Regression Fixes (`f3f6ea3`, `edc0a2e`, `26bde22`):**
  - Widened DFlash2 `aux`/`attn` `K` cap to `131,072` and added `rerankers/ms-marco-MiniLM-L-6-v2/` path alias in `csrc/tripi_bench.c` (`f3f6ea3`).
  - Removed spurious `TRIPI_LEASE_DEV_GPU_AUX` gating for CPU NEON DFlash2/DSpark drafters in `csrc/tripi_engine_c.c` and `csrc/tripi_model_manager.c`, restoring `9/9` CPU-spec and vision-spec drafter targets (`edc0a2e`).
  - Restored `muse-glimmer` `TRIPI_PHASE_DECODE` NPU placement in `csrc/tripi_placement.c` (`use_npu=true, gpu_head_frac=0.25f, n_threads=7`), cutting host RSS by `-5.3` to `-6.0 GiB` with zero swap thrashing and recovering `supermuse-glimmer-1.5-accel-spec` decode `27x` (`0.11 -> 2.98* tok/s`), and mapped recall `TRIPI_RECALL_MAX_SCOPES` exhaustion cleanly to `-ENOSPC` / `HTTP 507` (`26bde22`).
- **Phase 0–2 Hardening Foundation:** Builds directly on `v1.18.0` (Phase 0 CI gates & loopback E2E), `v1.19.0` (Phase 1 HTTP/CORS/auth/TLS/loader/scheduler/GPU/NPU/shader hardening), and `v1.20.0` (Phase 2 CSPRNG, keyed SipHash-2-4, Jinja/Grammar/PDF/Media/Upload/Artifact hardening).

### Changed
- **Documentation & Benchmark Hygiene:** Purged all retired pre-Pure-C legacy Python benchmark numbers from `docs/BENCHMARKS.md` and `README.md`, aligned the LiteRT-LM table verbatim with `bench/litert_lm_op6p_results.json`, separated CPU-vs-CPU from heterogeneous `llama.cpp` rows, separated `no_llm` dual-seed retrieval coverage (`20261216` & `v441`) from live `N=20`/task Pure-C LLM RULER 128K (`bench/ruler_128k_pure_c_live_v200.json`), and enforced zero internal hostnames or private LAN URLs across all public docs and `bench/` JSON files.

### Verification
- **CIX P1 Hardware Gates 1–4 & Phase 6B (`MEASURED`, GCC 16.2.0 `-O3 -flto=auto`, Mesa `26.2.8-2`, `Linux 6.19.0-sky1-latest.r5 aarch64`):**
  - Clean `make -j8 WERROR=1` (`0` warnings, `33/33` shaders, `8/8` DSOs with zero `libtripi_v2.so`, `12/12` binaries), `make strict-test` (**`79/79`** PASS, `0` skipped, `0` failed), `make sanitize WERROR=1` (**`56/56`** PASS, `0` warnings), Gates 1–4 live multimodal/embed/rerank/gRPC/2-replica/edits/LoRA-train/audio/video E2E ALL PASS, **`96/96`** live staged `runs=3` `tripi-bench` targets PASS (`0` failed), and `480` live `131,072`-token Pure-C RULER 128K generations PASS (`0` stray processes, clocks restored to `12 schedutil`).
- **Portable Host & AArch64 Cross-Check (`MEASURED`):** `make check-version`, `make check-docs` (`8/8`), `make test-ci-gates` (`48/48`), `make test-packaging-unit`, `make test-python-abi-unit`, `make WERROR=1 ci-crosscheck` (`0` warnings, `33/33` shaders, `100%` reachability with empty allowlist), and `98/98` `make ci-host` manifest.

---

## v1.20.0

### Security
- **Phase 2a — CSPRNG, Keyed SipHash-2-4 & JSON/Loader Hash-Flood Hardening (`csrc/tripi_siphash.h`, `csrc/tripi_hash.{h,c}`, `csrc/tripi_json.c`, `csrc/tripi_gguf.c`, `csrc/tripi_safetensors.c`):**
  - Added pure-C11/C++-compatible header-only `csrc/tripi_siphash.h` providing `tripi_csprng_bytes()` (`getrandom` -> `/dev/urandom` `O_CLOEXEC` -> monotonic/PID/ASLR fallback), exact Aumasson-Bernstein `tripi_siphash24()`, `tripi_siphash24_random_key()`, and lock-free TSan-safe `tripi_siphash24_proc()`.
  - Migrated JSON strict-key `KeySet`, GGUF KV/tensor hash tables, and SafeTensors tensor hash tables from unkeyed FNV-1a to per-parse/per-open random-keyed `tripi_siphash24()`, hardened `tripi_json_parse_file()` with `O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK` + `fstat(S_ISREG)` + `fdopen`, hardened `tripi_sha256_file_{full,fast}()` with `O_CLOEXEC | O_NONBLOCK` + `fstat(S_ISREG)`, and lifted the JSON `parse_number()` limit from 128 to 4096 chars.
- **Phase 2b — Jinja2 & Constrained-Decoding Grammar DoS/Correctness Hardening (`csrc/tripi_jinja.c`, `csrc/tripi_grammar.c`):**
  - Eliminated $O(N \times M)$ string search/replace/split/strip traps in `csrc/tripi_jinja.c` (linear `memmem` + reverse Two-Way `memrmem_twoway` + 256-bit strip LUT + `exec_charge_bytes()`), added CSPRNG-keyed SipHash-2-4 indexing for `JVal` dicts/namespaces with `exec_tick()` metering on JSON conversion, moved lexer token arrays into `JPool` (`max_compile_mem_bytes`) and honored `lim.max_string_bytes`, and canonical-sorted JSON keys with depth `> 64` rejection in `tripi_jinja_compute_digest()`.
  - Propagated `OOM`/`DEPTH_EXCEEDED`/`STATE_LIMIT` out of `step_stack_set_byte()` without mask-cache poisoning in `csrc/tripi_grammar.c`, widened `TriPiGrammarVocab.tok_off` to `size_t`, enforced strict-mode sibling-keyword rejection / sound `oneOf` pairwise disjointness / non-ASCII `gb_make_extra_key_rule()` fail-closed checks, metered `compute_nullable()`/`prune_unproductive()`/`check_no_nullable_prefix_cycles()`, fixed multi-element nullable-loop projection (`build_nonempty_rule()`), failed closed on OOM in `tripi_grammar_validate_stops()`, and migrated grammar hash tables to keyed SipHash-2-4.
- **Phase 2c — PDF, Image-Edit & Media-Fetch Hardening (`csrc/tripi_pdf.c`, `csrc/tripi_image_edit.c`, `csrc/tripi_media_fetch.{h,c}`):**
  - Enforced cumulative xref-stream object budgets, per-page `/Contents` object-number deduplication, duplicate dictionary key rejection (including `#XX` aliases), and CSPRNG 128-bit fence nonces + Unicode BiDi/zero-width stripping + split-delimiter neutralization in `csrc/tripi_pdf.c`.
  - Added DEFLATE block/empty-block/step caps, pre-allocation `idat_total` working-memory accounting, header CTL rejection, and RFC 2046 multipart trailing-LWS parsing in `csrc/tripi_image_edit.c`.
  - Rewrote `csrc/tripi_media_fetch.c` HTTP/1.x response header parsing (`tripi_media_fetch_parse_response_headers()`) rejecting NULs/bare CR-LF/obs-fold/duplicate CL-TE/ambiguous framing + `user_agent` CTL checks, replaced blocking DNS resolution with `CLOCK_MONOTONIC` bounded/cancellable `tripi_media_fetch_resolve_bounded()`, added TOCTOU-free `openat(O_DIRECTORY|O_NOFOLLOW)` `tripi_media_fetch_open_local_guarded()`, and capped animated GIF/WebP frame & cumulative pixels and PNG metadata chunks.
- **Phase 2d — Upload & Artifact Store Hardening (`csrc/tripi_upload.{h,c}`, `csrc/tripi_artifacts.{h,c}`):**
  - Switched temp filenames and artifact/batch IDs to 128-bit `tripi_csprng_bytes()`, added startup disk quota & catalog persistence scan across restarts in `tripi_upload_store_create()`, reclaimed idle tenant slots in both stores, aligned chunked upload parsing & all 26 forbidden trailers with `csrc/tripi_server_http.c` (blocking 1-byte-chunk amplification), migrated batch `custom_id` dedup to keyed SipHash-2-4, moved batch JSONL assembly strictly off-mutex, failed hard with cleanup on ID-collision/quota errors using `link()`+`unlink()`, and hardened `art_paths_overlap()` with canonical ancestor `realpath()` + lexical normalization.
- Added 15 new fuzz corpus seeds across `grammar`, `jinja`, `pdf`, and `upload` plus comprehensive ASan/UBSan/LSan/TSan regression suites (including `test_d6_phase2c_hardening`, 15/15 in `test-artifacts-fetch-unit`).

---

## v1.19.0

### Security
- **Phase 1.1 & 1.2 — HTTP, CORS, Auth, Server Hardening & Direct OpenSSL TLS (`csrc/tripi_server_http.{h,c}`, `csrc/tripi_auth.c`, `csrc/tripi_server_lifecycle.{h,c}`, `csrc/tripi_server_app.c`, `csrc/tripi_tls.{h,c}`):**
  - Removed all hardcoded `Access-Control-Allow-Origin: *` headers and routed `OPTIONS` preflight through `tripi_auth_eval_cors_preflight_parts()` (defaulting CORS to disabled in authenticated `LEGACY_KEY`/`SCOPED` modes and exact localhost-only echo with `Vary: Origin` in `NONE` mode; never emitting wildcard `*` on errors or unauthorized origins).
  - Hardened HTTP framing & routing: parsed `X-TriPi-Tenant` alongside `X-Tenant-Id` (rejecting conflicts/duplicates with `400`), rejected `origin_dup`/`origin_truncated` (`400`) and `query_truncated` (`414 URI Too Long`), hardened `is_valid_header_block()` and `status_text`/`content_type` against CR/LF/CTL injection, eliminated `ct_streq()` early length-mismatch timing leaks, enforced cumulative chunked wire-byte and chunk-count (`65536`) caps, and enforced total response write deadlines.
  - Enforced `tripi_auth_tenant_id_valid()` across all auth modes, flagged/normalized traversal and encoding hazards (`%2e%2e`, `//`, `\\`, `%2f`, `%5c`, `%00`) in `tripi_auth_classify_route()`, and replaced the 60s tumbling rate-limit window with a 600-slot sliding-window ring buffer.
  - Wired `TriPiHttpConnPool` high-water idle eviction into plaintext and TLS serve loops, replaced silent `INADDR_ANY` bind fallback with strict `getaddrinfo()` binding and `getsockname()`/`inet_ntop()` logging, switched all server JSON parse sites to `TRIPI_JSON_PARSE_STRICT` (preserving OpenAI-SDK optional fields), fixed double-counted queue rejections/timeouts, removed plaintext `api_key` storage after auth init (with CLI deprecation warning), and minimized unauthenticated `/health` to liveness-only when authentication is enabled while preserving full capability auto-discovery on `/health` in `auth=none` mode and on authenticated `/health`, `/props`, and `/v1/models`.
  - Replaced the 2-thread + `socketpair` TLS bridge with single-thread direct `TriPiTransport` inside `TriPiHttpConn` (marking connections active only after TLS handshake completes), defaulted TLS client `verify_peer = true` with SNI (`SSL_set_tlsext_host_name`), hostname/IP verification (`SSL_set1_host` / `X509_VERIFY_PARAM_set1_ip_asc`), default CA paths, `OSSL_OP_NO_RENEGOTIATION`, pre-call `ERR_clear_error()`, full chain/expiry validation, and fixed the `override_ssl` `dlopen` handle leak.

### Fixed
- **Phase 1.3a — GGUF/SafeTensors Loader & Scheduler Concurrency Hardening (`csrc/tripi_gguf.{h,c}`, `csrc/tripi_safetensors.c`, `csrc/tripi_scheduler.c`):**
  - Fixed `tripi_gguf_alloc_f32_transpose()` heap buffer overflow (`ndims == 2` + checked overflow math), added checked overflow math across GGUF shard/allocation paths, added standard GGML scalar types `I8`/`I16`/`I32`/`I64`/`F64` (`24..28`), rejected zero-dim / unknown `ggml_type` / non-block-aligned tensors / duplicate KV keys / duplicate tensor names, enforced a `256 MiB` cumulative metadata allocation cap, and opened GGUF & SafeTensors files with `O_RDONLY | O_CLOEXEC | O_NONBLOCK` + `fstat` `S_ISREG`/`S_ISDIR` (blocking FIFOs/devices/sockets TOCTOU-free while preserving symlinked shards and HuggingFace Hub caches).
  - Added strict RFC 3629 UTF-8 validation, duplicate tensor name rejection, and `snprintf`/`vsnprintf` truncation checks in `csrc/tripi_safetensors.c`; added 9 new GGUF & SafeTensors fuzz corpus seeds.
  - Fixed all 15 unlocked `s->active[i]` mutations in `sched_step_pixellm_batch()` via locked `sched_finish_active_slot()`, fixed the `tripi_scheduler_stop()`/`destroy()` vs in-flight `submit_ex()` race (`n_pending == 0` & `in_flight_cancels == 0` wait), and switched `wake_cv`/`drain_cv` and `pthread_cond_timedwait` deadlines to `CLOCK_MONOTONIC`.
- **Phase 1.3b — Core v2/Qwen4/GptOss/Engine Memory Safety & Race Fixes (`csrc/tripi_v2.c`, `csrc/tripi_v2_attn.c`, `csrc/tripi_v2_internal.h`, `csrc/tripi_qwen4.inc`, `csrc/tripi_gptoss.inc`, `csrc/tripi_moe_batch.inc`, `csrc/tripi_engine_load.c`, `csrc/tripi_engine_c.c`, `csrc/tripi_pixel.c`):**
  - Moved multi-MiB and fixed-size worker stack buffers in `v2_moe_batch_task`, `q4_moe_batch_task`, `tripi_gptoss.inc`, `tripi_v2_moe_mtp_*`, and state paths into dynamically sized 64-byte-aligned heap scratch.
  - Added full init spec and `tok`/`pos` bounds checks, guarded `(gdn_dconv - 1)`/`(ple_conv_k - 1)` underflow and `v2_validate_batch_slots` shift UB, checked all heap allocations with clean OOM rollback (fixing `realloc` clobbers and unchecked `pthread_create()`), replaced over-aligned `calloc()` of v2 contexts with 64-byte `posix_memalign` + `memset`, and restored `prev_abuf` in context destructors.
  - Synchronized Flash-Decode `g_v2_fd_{o,m,l}` via `g_v2_fd_mu` (strict lock order `g_v2_fd_mu -> g_v2_dispatch_mu`) and fixed static lazy-init races via `_Atomic` and `pthread_once`.
- **Phase 1.3c — CIX P1 GPU/NPU/Gemma-4/V3-ASM/Stream Hardening & Valhall Shaders (`csrc/tripi_cix.c`, `csrc/tripi_gpu_v4.inc`, `csrc/tripi_dflash2.inc`, `csrc/tripi_gemma4.c`, `csrc/tripi_npu.c`, `csrc/tripi_npu_core.c`, `csrc/tripi_v3_asm.c`, `csrc/tripi_stream.c`, `shaders/valhall_head_q4_g128_m8.comp`, `shaders/valhall_vis_bf16.comp`):**
  - Added leaf `g_vk_q_mu` queue synchronization (lock order `g_cix_pool_mu -> g_shb_mu -> g_vk_q_mu`), mutex-protected `tripi_init_pool()` with checked allocations/threads, moved `h_norm` off stack, hardened GPU fault quarantine (`S.gc_faulted`, `G_SHB.faulted`) and `v4_gpu_find_mem_type()` error checks, guarded cache-maintenance overflow, and used 64-byte `posix_memalign` for `DFlash2State`/`ZayaDraftState`.
  - Added missing cache clean after `stage_q8_rows_fallback` in `csrc/tripi_gemma4.c`, checked NPU `pthread_create()` / align-up wraparound / reloc & init bounds, verified `.shstrtab` NUL-termination & alignment in `csrc/tripi_v3_asm.c`, fixed `g_crc32c_tab` lazy-init & slot-count truncation in `csrc/tripi_stream.c`, guarded all-NaN subgroups in `shaders/valhall_head_q4_g128_m8.comp`, and replaced divergent early returns with subgroup-uniform guards in `shaders/valhall_vis_bf16.comp`.

---

## v1.18.0

### Added
- **Phase 0 CI Hardening, Build Modularization, and Host Loopback Server E2E Harness:**
  - **Enforced AArch64 Cross-Link, Shader, Reachability & 8-Map Export Gates (`.github/workflows/ci.yml`, `scripts/ci_crosscheck.sh`, `scripts/ci_host_suites.sh`, `scripts/ci_reachability_allowlist.json`, `tests/host/test_ci_gates.sh`):**
    - Upgraded `scripts/ci_crosscheck.sh` with `--require-shaders` (compiling all `33/33` Valhall SPIR-V shaders via `glslc` or `glslangValidator -V --target-env vulkan1.3`), `--cross-link` (linking AArch64 DSOs with `-Wl,--no-undefined` & `--version-script` and cross-linking binaries against them), and `--check-reachability` (ELF symbol-graph reachability from `main()` across `tripi-server`/`tripi-cli`/`tripi-bench`/`tripi-index` plus `kCanonicalRoutes[]` audit against active `tripi_http_router_add*` registrations with phase-tagged allowlist `scripts/ci_reachability_allowlist.json`).
    - Extended `scripts/ci_host_suites.sh --check-exports` to audit all `8` `csrc/exports/*.map` files against `Makefile`'s `LIB_NAMES`, added recursive `Makefile` + `mk/*.mk` manifest loading, removed redundant `fuzz-corpus-replay` CI job, and enabled `WERROR` + full cross-link/reachability/shader checks in PR CI.
  - **Modular Makefile, Parallel-Safe Host Tests, Sanitize Parity & Packaging Hygiene (`Makefile`, `mk/host_tests.mk`, `mk/sanitize.mk`, `csrc/tripi_recall.{h,c}`, `packaging/TriPiConfig.cmake.in`, `packaging/Dockerfile.arm64`):**
    - Modularized `Makefile` into root `Makefile` + `mk/host_tests.mk` + `mk/sanitize.mk`; isolated all host test builds into per-target `mktemp -d` directories under `build/host-tests/` with `EXIT` cleanup traps and replaced literal `cc` invocations with `$(CC)`.
    - Restored release vs sanitize parity (`-DTRIPI_QUANT_USE_COMMON` in `$(SAN_PIC)/%.o` and stamps, linking `tripi_quant_common.o` into `libtripi_vision.so`), added dedicated `tripi-abi-test` / `tripi-abi-test-san` binaries linked strictly against `-ltripi_engine`, and split `BINS` vs `TOOL_BINS` (`install-tools` / `uninstall` symmetry).
    - Added self-contained public `csrc/tripi_recall.h`, exported `tripi_recall_abi_version()` with `TRIPI_RECALL_API` visibility, probed `tripi_recall.h` in `TriPiConfig.cmake.in`, and parameterized `packaging/Dockerfile.arm64` from `ARG TRIPI_PREFIX`.
  - **Reusable `tripi_server_app` Library & Real Loopback HTTP/TLS E2E Harness (`csrc/tripi_server_app.{h,c}`, `csrc/tripi_server.c`, `tests/host/test_server_e2e_unit.c`, `tests/host/run_server_e2e_unit.sh`):**
    - Extracted `TriPiServerApp` library API and server implementation into `csrc/tripi_server_app.{h,c}` with a thin `csrc/tripi_server.c` CLI entrypoint.
    - Added `test-server-e2e-unit` unconditionally to the **95-entry** portable host verification manifest (`81` Make targets + `3` Section-9 + `1` standalone + `10` dry runs), exercising 50 real TUs over loopback HTTP and native OpenSSL TLS under both ASan+UBSan+LSan and TSan.

### Fixed
- Guarded `optimize("no-schedule-insns")` in `csrc/tripi_quant.inc` with `#if defined(__GNUC__) && !defined(__clang__)` and added an empty statement after `vis_gemm_fallback:` in `csrc/tripi_vision.c` for clean Clang/`zig cc` `-Werror` cross-compilation.

---

## v1.17.1

### Fixed
- **Qwen4 (`qwen4exp`, `MHSP` v1) live hybrid-state capture, MTP state, and tenant isolation:**
  - Fixed `eng_q4_mhsp_scratch_free()` in `csrc/tripi_engine_c.c` to treat empty-after-reset scratch slots (`tripi_v2_q4_slot_get_pos(...) <= 0`) as free instead of rejecting `0`.
  - Refreshed `eng->h_nextn_buf` via `tripi_v2_q4_get_h_nextn(-1, eng->h_nextn_buf)` before `tripi_v2_q4_slot_save(...)` in `tripi_engine_q4_mhsp_size()` and `tripi_engine_q4_mhsp_serialize()`, and zeroed `eng->h_nextn_buf` in `tripi_engine_q4_mhsp_reset_slot()`.
  - Set `sl->mtp_pos = n_pos;` in `tripi_v2_q4_slot_save()` (`csrc/tripi_qwen4.inc`) so captured slots satisfy the `mtp_pos == n_pos` MHSP invariant.
  - Zeroed `Q4.idx_k_raw[l]` in `tripi_v2_q4_reset_kv()` and zeroed layer `il = s->nl`'s `k_cache`, `v_cache`, `idx_k_raw`, and `idx_k_pool` in `tripi_v2_q4_mtp_reset()` so prior-tenant MTP/indexer data never leaks into captured pages.
- **Cascade 3 (`nemotron_h_moe`, `CHSP` v1) live capture prefix-split & GGUF layout fixes (included since `v1.17.0`):**
  - `d8f2f97`: Added `eng_tensor_eff_ndims()` in `csrc/tripi_engine_c.c` to accept trailing-singleton 4D GGUF padding without altering SHA-256 fingerprints.
  - `9040a2c`: Used persistent `TriPiStreamDecoder` with buffer-saturation guard, synthetic leading-BOS `skip_bos = 1`, `pending_len == 0` guard, and full-prefix SHA-256 during Cascade 3 `CHSP` v1 capture splitting (`tests/host/test_cascade_server_renderer.c` `ok (7)`).

### Verification
- **CIX P1 Live Real-Weights Hybrid-State Smokes (`make -j8 WERROR=1`, `0` warnings, `SIGTERM`, `0` stray procs):**
  - **Cascade 3 `CHSP` v1 (`Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf`, `9040a2c`):** ASCII & UTF-8 separator capture HTTP `200` (`50,061,996 B`, `n_pos=37`), `LOAD` `563.8 ms`, `COLD` `25,742.0 ms` vs `WARM` `12,389.7 ms` (**`2.08×` faster**, `cold == warm`), cross-tenant `400`, `DELETE` `200`.
  - **Qwen4 `MHSP` v1 (`Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf`):** ASCII & UTF-8 separator capture HTTP `200` (`67,058,316 B`, `n_pos=38`), `LOAD` `576.2 ms`, `COLD` `3,218.2 ms` vs `WARM` `2,677.5 ms` (**`1.20×` faster**, `cold == warm`), cross-tenant `400`, `DELETE` `200`.

---

## v1.17.0

### Added
- **Cascade 3 (`nemotron_h_moe`, `CHSP` v1) and Qwen4 (`qwen4exp`, `MHSP` v1) hybrid-state serving substrate:**
  - Added self-describing `CHSP` v1 (`csrc/tripi_nemotron_h.{h,c}`) and `MHSP` v1 (`csrc/tripi_qwen4_mhsp.{h,c}`, `csrc/tripi_qwen4.inc`) binary page codecs with full geometry, `tmax`, model/tokenizer/adapter fingerprint validation, `qsa_only` zeroing, and `last_hidden` capture/restore.
  - Added bounded tenant-scoped hybrid page cache (`csrc/tripi_hybrid_cache.{h,c}`) with per-route `256 MiB` load cap on `/v1/hybridstate/{cascade|qwen4}/load` (keeping ordinary JSON routes at `32 MiB`), full codec validation prior to cache admission, shutdown guard, and `DELETE` cleanup.
  - Added HTTP routes `/v1/hybridstate/{cascade|qwen4}/{capture,load,pages/*}` with overflow-safe `generation_budget` checks, byte-exact rendered prefix verification, bounded post-parse `family` validation, real loaded adapter fingerprints, and `X-TriPi-Hybrid-Handle` / `X-TriPi-Hybrid-Model` headers.
  - Added `/health` capability flags (`supports_cascade_hybrid_state`, `supports_qwen4_hybrid_state`, model/tokenizer fingerprints; `MKKV` flags remain Gemma-4 only), `tripi_stats.renderer_digest` / `prompt_sha256`, scheduler exclusive-lease restore/reset (`B=1` enforced, prefix reuse and speculation disabled on hybrid turns), and `4` new host unit suites (`94`-entry portable host manifest).

---

## v1.16.2

### Changed
- **Renamed `/v1/mkkv/pages` to `/v1/mongrelkv/pages`:**
  - Updated HTTP route registration, model-scoped delete path parser, Prometheus route normalization, host unit tests, probe script, and serving documentation to use `/v1/mongrelkv/pages` and `/v1/mongrelkv/pages/{id}` canonically.

---

## v1.16.1

### Added
- **Per-Request Memory-Conditioned LoRA Scale Routing (`7ab0dab`):**
  - Added `tripi_lora_apply_f32_scaled` and runtime scale setters across dense, MoE, Qwen4, gpt-oss, and FLUNG backends; exported `tripi_engine_set_lora_scale_mult` and `tripi_engine_get_lora_scale_mult` (failing closed when `!has_lora` and `scale != 1.0`).
  - Synced active LoRA scale at quiescent scheduler boundaries (guarded on `has_lora`) with error reporting via `out_scale_failed`.
  - Added `--lora-memory-scale`, `--lora-plain-scale`, optional request JSON `lora_scale`, and `/health` capability fields; fail closed for Gemma-4 fused TNPU graphs.
  - Added host unit tests in `tests/host/test_safetensors_portable_unit.c` and `tests/host/test_sched_unit.c` (group 12).

---

## v1.16.0

### Added
- **Foundations, Portable CI, Frozen C ABI & Fuzzing (Waves 1–2: `A1`–`A7`, `E1`, `E2`, `S2`, `D1`):**
  - Expanded portable host verification (`scripts/ci_host_suites.sh`, `make ci-host`) to **90 entries** (`76` Make ASan/UBSan/LSan/TSan targets + `3` Section-9 programs + `1` standalone decode-accel build + `10` dry runs), added `scripts/ci_crosscheck.sh` (`150` Makefile-derived AArch64 `cortex_a720` TUs + `33` Valhall SPIR-V shaders), opt-in `WERROR=1`, read-only PR CI (`.github/workflows/ci.yml`), `make test-ci-gates` (`22/22` negative/safety self-tests), zero-`SIGKILL` safe board teardown (`test_stop_server_safe`), and nonzero `--filter` enforcement.
  - Froze ABI v1.0 LP64 contracts (`csrc/tripi_engine_abi.{h,c}`, `sizeof(TriPiStreamStats) == 312`, explicit `csrc/exports/libtripi_engine.map` with `342` symbols) with versioned v1.1 sized options, v1.2 narrow tokenizer wrappers (`bindings/python` ctypes wheel via `make wheel`), and v1.3 sampler/logprob options (`docs/C_ABI.md`, `docs/PYTHON.md`).
  - Added 137 pointer-free sampler goldens & API transcripts (`A4`), `csrc/tripi_strict_cfg.{h,c}` + **12 deterministic parser fuzz corpora** (`A5`), portable SafeTensors FP16 buffer replay (`A7`), reference eval harness (`scripts/eval/`, `A6`), pre-allocation GGUF architecture layout validation (`E1`), immutable `TriPiReqOptions` & versioned v2 cache keys (`E2`), and TLS/global device-lease isolation (`csrc/tripi_device_lease.{h,c}`, `docs/ENGINE_ISOLATION.md`, `S2`).
- **Production HTTP Transport, Scoped Auth, Observability, Fairness & Multi-Model Serving (Waves 2–6: `H1`–`H7`, `S1`, `S3`–`S8`):**
  - Separated incremental HTTP/1.0+1.1 framing (`TriPiHttpConn`, chunked bodies, `Expect: 100-continue`, opt-in `--http-keep-alive-ms`, pre-body authz, `X-Request-ID`, `H1`/`H5`, `docs/HTTP_TRANSPORT.md`), strict `--auth-config` SHA-256 credentials + inference/metrics/admin scopes + CORS + shared tenant quotas (`H2`, `docs/AUTH_AND_SECURITY.md`), single-observation `TriPiMetrics` + `/metrics/prometheus` + opt-in async OTLP (`H3`, `docs/OBSERVABILITY.md`), `STARTING`/`READY`/`DRAINING`/`STOPPING` lifecycle + `/ready` + bounded grace shutdown (`H4`), runtime-loaded OpenSSL TLS 1.2/1.3 with live cert rotation + optional gRPC gateway (`H6`, `docs/TLS_AND_GRPC.md`), and `O(1)`-RSS streaming upload sink (`H7`).
  - Centralized scheduler queue admission, tenant fairness/aging, and independent monotonic expiry (`S1`); added 32-model catalog parser (`S3`), generation-checked leases with RAM/device admission and LRU/TTL eviction (`S4`), model-scoped server routing (`S5`), real Ollama `keep_alive` TTL residency + scoped `/v1/admin/*` controls (`S6`), authorized request-selected LoRA registry (`S7`, `docs/LORA_SERVING.md`), and admin-only Ollama content-addressed blobs, manifest GC & default-OFF remote hub (`S8`, `docs/OLLAMA_HUB_AND_BLOBS.md`).
- **Unified Prompts, Generation Controls, Constrained Decoding, Templates & Protocol Adapters (Waves 2–7: `P1`–`P8`, `E3`–`E5`, `X1`–`X4`):**
  - Added shared `csrc/tripi_prompt.{h,c}` preparation + `--tool-parser` + count-only (`P1`), authoritative head routing & capability-first spec gate (`E3`), E4 sampler controls (`min_p`, `typical_p`, presence/frequency penalties, `logit_bias`, exact unit-temp `logprobs`, `docs/SAMPLING_AND_LOGPROBS.md`), X2 extended samplers (`DRY`, `XTC`, `Mirostat v2`, sparse top-k, opt-in `TRIPI_SPEC_VERIFY_EX=1`), bounded E5 JSON Schema/GBNF/Regex constrained decoding (`docs/CONSTRAINED_DECODING.md`), unified P2 generation compat (`docs/COMPATIBILITY_MATRIX.md`), bounded X1 `n > 1`/`best_of` fan-out, and explicit `--template jinja` sandboxed `tripi-jinja-v1` interpreter (`P3`, `docs/TEMPLATES.md`).
  - Added OpenAI `/v1/responses` + opt-in `TRSP0001` durable continuation store (`P5`/`P6`, `docs/RESPONSES_API.md`), Anthropic `/v1/messages` + counting (`P7`), Gemini `/v1beta/models/*` (`P8`), llama-server `/props`, `/slots`, `/tokenize`, `/detokenize`, built-in FIM `/infill` & context overflow policies (`P4`, `docs/PROTOCOL_ADAPTERS.md`), request-selectable KV profiles (`X3`), and per-backend continuous batching for streamed MoE, LoopRes, FLUNG & multimodal prefill (`X4`, `docs/KV_PRECISION_AND_BATCHING.md`).
- **Adaptive Recall, Episodic Archive, MKKV Provenance/Routing, Prefix Index & KV-Page Scoring Wave 7A/7B (Waves 1–7: `R0`–`R7`, `KV-Page 7A/7B`):**
  - Added `--recall-eval-matrix` (`R0`), opt-in cost-aware `tripi_recall_arbiter.{h,c}` (`R1`), partitioned tenant/conversation recall isolation & `ep::` anti-forgery (`R2`), opt-in A520 off-path episodic archive + `DELETE /v1/memory/session` (`R3`), trusted MKKV provenance (`R4`), `scripts/run_mkkv_vs_text_probe.sh` + `tripi-capture-mkkv` (`R5`), opt-in `--mkkv-auto-route` / `--mkkv-auto-route-shadow` (`R6`), restartable cross-process `.tpx2` prefix index (`--prefix-index-dir`, `R7`), and opt-in **KV-Page Scoring Wave 7A/7B** stateless FP32 min-max KV-page heuristic scorer + `TRIPI_KV_PAGE_MODE=off|shadow|sparse` `M=1` CPU paged decode-selection experiment (`csrc/tripi_kv_page.{h,c}`, `docs/KV_PAGE_SCORING.md`).
- **HF Conversion/Quantization, Embeddings, Reranking, Packaging, Artifacts, PDF/WebUI & Experiments (Waves 1–8: `V1`–`V7`, `T1`–`T2`, `X5`–`X8`, `D2`–`D8`):**
  - Added `tripi-quantize` HF SafeTensors converter/quantizer (`V6`, `docs/HF_CONVERSION_AND_QUANTIZE.md`), explicit static (`V1`), contextual (`V2`), and micro-batched (`V3`) embeddings, cross-encoder `/v1/rerank` (`V4`), atomic recall vector migration (`V5`), and true bidirectional BERT/XLM-R encoder (`V7`, `docs/EMBEDDINGS_AND_ENCODERS.md`, `docs/RERANK_AND_RECALL_MIGRATION.md`).
  - Added Gemma-4 speculative prefill cost attribution (`T1`, `docs/SPECULATIVE_PREFILL.md`), single-stream bottleneck probe (`T2`), offline frozen-backbone LoRA trainer (`tripi-lora-train`) + 7-method spec study (`X6`, `docs/PERFORMANCE_TUNING.md`), relocatable `pkg-config`/CMake + `make deb`/`package` + non-`SIGKILL` systemd unit (`D2`, `docs/INSTALLATION.md`), ARM64 container & PID 1 forwarder (`D3`, `docs/CONTAINERS.md`), authenticated `/v1/files` & model-bound `/v1/batches` (`D4`) + default-OFF SSRF/pixel-bomb media fetch (`D6`, `docs/FILES_BATCHES_AND_MEDIA_FETCH.md`), image conditioning/edits/variations (`D5`, `docs/IMAGE_EDITS_AND_VARIATIONS.md`), default-OFF bounded PDF extractor + zero-XSS static `webui/` (`D7`, `docs/DOCUMENT_INPUT_AND_WEBUI.md`), two-model deployment validation harness (`D8`, `docs/DEPLOYMENT_VALIDATION.md`), multi-replica router + `TCXT0001` HMAC checkpoint transfer manifest (`X5`, `docs/DISTRIBUTED_SERVING.md`), and fail-closed ASR/TTS prototypes + short-video LPDDR5 memory budgeter (`X7`/`X8`, `docs/AUDIO_AND_VIDEO_PROTOTYPES.md`).

### Fixed
- **Gemma-4 MKKV Visibility, Literal-Hint Speculation, RFC 4648 Base64 & Board Hardening:** Enforced per-layer `kv_min_pos` visibility masking, rebase/tree-mask clamping, full-depth MKKV prefill, request-local `hint_pld` indexing, IEEE-754 bounds & canonical RFC 4648 base64 padding, binary `application/octet-stream` MKKV PUT, and ARM64 build/TLS/shutdown/metrics fixes; fixed `recall_compute_embed` double-free (`V1`).

### Verification
- **Portable Host & AArch64 Cross-Check (`MEASURED` on `c2bb782` / `6c408bf`):** `make ci-host` (**`90/90`** entries: `76` Make sanitizer/TSan targets + `3` Section-9 + `1` standalone + `10` dry runs), `12` fuzz corpora (`202` seeds + `1,320,640` libFuzzer runs), `make ci-crosscheck` (`142/142` compiled AArch64 TUs + `33` SPIR-V shaders, `0` orphans), `make test-ci-gates` (**`22/22`**), `make check-version`, `git diff --check`, and `0` broken local Markdown links across all docs.
- **CIX P1 Hardware Gate (`MEASURED` on `6c408bf` — Waves 1–8 + KV-Page Scoring Wave 7A/7B):** Native ARM64 GCC 16.2.0 `make -j8 WERROR=1` (**`0` warnings** across `33/33` shaders, `8/8` DSOs, and `17/17` binaries including `build/tripi-server`, `build/tripi-test`, `build/tripi-lora-train`, and `build/tripi-capture-mkkv`), `make strict-test` (**`79/79`**, `0` skipped/failed, `0` `[BOARD-UNSAFE]`), `make sanitize WERROR=1` (**`55/55`**, `0` warnings), native ARM64 NEON/ABI/Python/packaging/container & Wave 7B+8 suites PASS (`test-fanout-unit` `6/6` ARM64 ASan+UBSan+LSan PASS; ARM64 TSan `SIGILL` caveat documented in `docs/CI_AND_TESTING.md`), live **KV-Page Scoring Wave 7B** `Qwen3-30B-A3B` (`n_prompt=5,600`) **`+57.6%`** decode speedup (`9.76 -> 15.38 tok/s`, `58/58` byte-exact, `127.6 us` avg scoring), live **D8** 2-CPU-model validation (**`7/7`** PASS, `forced_kill_used=false`, `board_unsafe=false`), live **T2** bottleneck probes (`Gemma-4 E2B` & `SmolSwarm-9B`), live **Bolt-E4B R5** pre-capture probe (`RC=0`, `0` CMA `SLOT_ALLOC` errors, `4/4` QA parity, warm TTFT `-22.22%`, warm E2E `-8.87%`, `NO_GO_RETAIN_MANUAL_ONLY` at 128t), and live **R0/R1** `Gemma-4 E2B` matrix confirming `--recall-arbiter off` default. The verified `v1.15.2` `32`-model / `101`-target `bench/scoreboard.json` remains intact.

---

## v1.15.2

### Fixed
- **Distinct MKKV Cache OOM vs. Capacity/Validation HTTP Status Codes (`csrc/tripi_mkkv_cache.{h,c}`, `csrc/tripi_server.c`):** Added `TRIPI_MKKV_CACHE_ERR_OOM` (`-4`) on allocation failure in `tripi_mkkv_cache_put()` and mapped `handle_mkkv_page_put()` explicitly to HTTP `507 Insufficient Storage` (`ERR_FULL`), `500 Internal Server Error` (`ERR_OOM`), and `400 Bad Request` (`ERR_INVALID`).
- **Empty-Value `Authorization:` / `X-Tenant-Id:` Header Boundary Handling (`csrc/tripi_server_http.c`):** Changed `llen > 14` / `llen > 12` to `llen >= 14` / `llen >= 12` in `tripi_http_read_request()` so empty-value `Authorization:` and `X-Tenant-Id:` headers are parsed and enforced consistently instead of being skipped.

---

## v1.15.1

### Fixed
- **Gemma-4 Auxiliary Prefill Bounds & Context Clamping (`csrc/tripi_gemma4.{h,c}`, `csrc/tripi_engine_c.c`, `csrc/tripi_generate.c`):** Added `tail_aux_keep` to `tripi_gemma4_prefill_embeds()` with strict `aux_written + a <= aux_cap_check` enforcement in `g4_prefill_impl()`, guarded `gp.max_new` and `resume_pos + n_prompt` against integer overflow while clamping `max_new` to remaining context, validated `aux_rows` bounds and `tripi_drafter_step_linear()` errors, and disabled drafting gracefully when `aux_rows == 0`.
- **Offset-Aware MKKV Validation & Zero-Copy Resident Page Cache (`csrc/tripi_mkkv.{h,c}`, `csrc/tripi_mkkv_cache.{h,c}`, `csrc/tripi_gemma4.{h,c}`, `csrc/tripi_scheduler.{h,c}`, `csrc/exports/libtripi_engine.map`, `Makefile`, `tests/host/test_mkkv_unit.c`, `tests/test_mkkv_npu_semantic.c`):** Added and exported `tripi_mkkv_validate_numeric_at_offset()`, `tripi_gemma4_global_rope_dim()`, and `tripi_gemma4_rope_theta_global()` to validate post-RoPE FP16 bounds at `pos_offset` using the active model's global RoPE parameters prior to scheduling; hardened `TriPiMkkvCache` with SHA-256 content-digest immutable conflict detection, idempotent puts, distinct error codes (`INVALID`/`FULL`/`CONFLICT`), and pinned-entry preservation under eviction; and added zero-copy borrowed reference handoff (`mkkv_v2_ref` / `mkkv_v2_ref_release`) in `TriPiScheduler`.
- **Fail-Closed HTTP Tenant/Header Validation & Leak-Free MKKV Ref Lifecycle (`csrc/tripi_server.c`, `csrc/tripi_server_http.{h,c}`, `csrc/tripi_ollama.{h,c}`):** Rejected truncated `X-TriPi-Tenant-Id` headers (`tenant_hdr_truncated`) and embedded-NUL JSON strings across `tenant_id`, `conversation_id`, and `mongrel_kv_page_handle`, and deferred resident MKKV cache ref acquisition until after prompt rendering and multimodal/capacity checks so early error exits cannot leak pinned cache entries.

---

## v1.15.0

### Added
- **Canonical MKKV v1/v2 MongrelKV Page Codec, Strict Validator & Proportional RoPE Rebaser (`csrc/tripi_mkkv.{h,c}`, `csrc/exports/libtripi_engine.map`, `tests/host/test_mkkv_unit.c`, `Makefile`):** Added zero-alloc MKKV v1/v2 wire parsing (`BF16`, `INT8_G32`, `INT4_G32`, mixed v2 quant `0xFF`, 8 layer scopes `FULL_0_23`..`TOP_11_23`), fail-closed finite/FP16-overflow validation (`tripi_mkkv_validate_numeric`), Gemma-4 proportional split-half RoPE rebasing (`tripi_mkkv_rebase_proportional_rope_f32`), IEEE-754 FP16 ring-buffer dequantization, canonical v2 encoding, explicit ABI exports (9 symbols), and `make test-mkkv-unit` (24th host ASan+UBSan+LSan suite).
- **Live Gemma-4 Bounded-KV MKKV Capture/Injection & From-KV Generation (`csrc/tripi_gemma4.{h,c}`, `csrc/tripi_generate.c`, `csrc/tripi_scheduler.{h,c}`, `csrc/tripi_server.c`, `csrc/tripi_stop_match.h`, `tests/test_mkkv_npu_semantic.c`, `tests/test_engine_spec.c`):** Added `tripi_gemma4_inject_mkkv_v2()`, `tripi_gemma4_capture_mkkv_v2()`, and `tripi_engine_generate_gemma4_from_kv()`; wired `mongrel_kv_v2_b64` and `mongrel_kv_pos_offset` request handling into `tripi-server` with base64/wire/numeric/SWA-offset/multimodal/ring-capacity fail-closed HTTP 400 validation, `/health` `supports_mongrel_kv_v2` capability advertisement, and response telemetry (`mongrel_kv_injected`, `mkkv_tokens`, `mkkv_dequant_ms`, `mkkv_inject_ms`).
- **Request-Scoped `literal_hints` & L2-Only Prompt-Lookup Drafting (`csrc/tripi_pld.{h,c}`, `csrc/tripi_generate.c`, `csrc/tripi_scheduler.{h,c}`, `csrc/tripi_server.c`, `csrc/tripi_stop_match.h`):** Added `tripi_pld_propose_l2_only()` probing pinned/published L2 corpus snapshots without L1 prompt echoes, request-scoped `literal_hints` JSON array support (up to 64 strings, `<= 256` bytes each, tokenized into flat `-1`-delimited hint blocks), `/health` `supports_literal_hints` advertisement, and `pld_l2_accepted` response stats.

### Security / Fixed
- **Hardened Tenant & Conversation Prefix Isolation (`csrc/tripi_server.c`):** Enforced strict length bounds (`tenant_id <= 63` bytes, `conversation_id <= 127` bytes) and SHA-256 auth-namespaced tenant keys (`auth_<ahash>_<thash>`) so authenticated clients cannot collide across prefix-cache slots.

---

## v1.14.0

### Added
- **DFlash2 Block-Size-16 (`B=16`) Speculative Decoding (`csrc/tripi_dflash2.inc`, `csrc/tripi_drafter.c`, `csrc/tripi_generate.c`):** Upgraded TriPi's native ARMv9.2 USMMLA DFlash2 engine from `DF_MAX_B=8` to `DF_MAX_B=16` (2× 8-row tiles across quantization, GEMM, KV cache, RoPE tables, and top-K head scan) while preserving full 16-token noncausal block-diffusion attention by default (opt-in `TRIPI_DFLASH_TRUNC_BLOCK=1`). On CIX P1 (`./scripts/perf_mode.sh on`, `k=3`), `LFM3-1.7B-QAD-Q4_0` accelerates from `35.65` → **`67.86* tok/s`** (**`+90.4%`**, `1.90×`, `tau=3.63`) and `LFM3-1.7B-Q4_K_M` from `33.14` → **`55.57* tok/s`** (**`+67.7%`**, `tau=3.02`) with **`36/36` bit-exact greedy parity** across prose, code, math, and raw prompts (`k=3, 7, 9, 15`).
- **LFM3-VL-2B Native C11 Hybrid Vision Encoder & Multimodal DFlash2 (`csrc/tripi_vision.{h,c}`, `csrc/tripi_mm.{h,c}`, `csrc/tripi_bench.c`):** Added `TRIPI_VIS_ARCH_LFM3VL` implementing LFM3-VL's 14-layer hybrid vision encoder (`8×` gated 3×3 depthwise Conv2d with L1-resident `[9, H]` NEON kernels + `6×` 2:1 GQA 2D RoPE attention + SwiGLU SiLU FFN + per-patch `LayerNorm(1e-6)` before 2×2 merge -> `GELU_ERF` MLP), dynamic aspect-ratio grid sizing (`tripi_mm_lfm3vl_grid_size`), `lfm3` vision token resolution (`125009`/`125030`/`125010`), and Mali-G720 GPU offload (`--vision-gpu 0.24`). Verified on CIX P1: **`567.3 ms`** Mali-G720 ViT (`-17.0%` vs `683.9 ms` CPU @ `384×384`), **`229.20 tok/s`** `pp`, **`51.48* tok/s`** `tg128` (`+44.0%`, `tau=2.57`), accurate VQA, and live OpenAI `/v1/chat/completions` + Ollama `/api/chat` HTTP 200.
- **Production-Kernel & Host Regression Tests (`tests/test_glimmer.c`, `tests/host/test_lfm3_vl_unit.c`, `csrc/tripi_test.c`, `Makefile`):** Added `test-lfm3-vl-unit` (23rd host suite) plus ARM64 production-kernel tests `lfm3vl_vision_parity` and `v2_attn_parity` (wired into `make strict-test` and `make sanitize`).

### Fixed
- **Full `M=1` vs `M>=4` Attention Parity Across All Models (`csrc/tripi_v2_attn.{h,c}`, `csrc/tripi_qwen4.inc`):** Aligned `V2_ATTN_TILE` with `V2_F22_TILE` (`128`), matched 2-accumulator FP16 dot reduction, per-query causal `q_tlen` vector/scalar exp split, and per-query `w >= 1e-12f` V-accumulation gates; switched `M>=4` Q8_0 KV attention to exact blockwise `v2_dot4_f32_q8_0` / `v2_axpyG_f32_q8_0`; added divergent-SWA left-boundary single-query fallback; and aligned sparse FP16 `w < 1e-12f` gating in `q4_sparse_attn_task()`.
- **DSO ABI v2 & Capability Handshakes (`csrc/tripi_vision.{h,c}`, `csrc/tripi_cix.h`, `csrc/tripi_dflash2.inc`, `csrc/tripi_vpu.{h,c}`, `csrc/tripi_recall.c`, `csrc/tripi_backend_bind.{h,c}`, `csrc/tripi_drafter.c`):** Added mandatory `TRIPI_VISION_ABI_VERSION` (`0x00020000u`) handshake for `libtripi_vision.so`, `tripi_cix_abi_version()` + `tripi_dflash2_max_block_size()` capability negotiation preventing `B=16` dispatch to older `B=8` CIX DSOs, and `tripi_vpu_abi_version()` / `tripi_recall_abi_version()` exports across all 4 optional DSOs.
- **Global Vulkan Fault Quarantine, Input Validation & Transactional OOM Safety (`csrc/tripi_vision.c`, `csrc/tripi_mm.c`, `csrc/tripi_cix.c`, `csrc/tripi_gpu_v4.inc`, `csrc/tripi_dflash2.inc`, `csrc/tripi_bench.c`):** Added uniform `.faulted` quarantine on Vulkan command-buffer/submit/fence failures across vision, GPU head, `G_ATTN`, `G_SH`, `G_SHB`, and `G_ANIMA_ATTN`; validated vision GQA/head-dim/Conv2d/projector tensors and fused compact GQA QKV (`H + 2*kv_dim`); moved `w9_buf` out of stack into lazy `VisScratch`; hardened dimension validation and transactional OOM cleanup in `tripi_dflash2_init_ex()`, `tripi_dspark_init()`, `tripi_zaya_draft_init()`, `tripi_mtp_full_init()`, and `alloc_copy64()`; added strict benchmark attachment checks in `tripi-bench`; and fixed `65K -> 128K` LFM3 vocab typos in docs.

---

## v1.13.0

### Added
- **Persistent `TRM1` v2 Metadata, DF, Manifest & Tombstone Sidecar (`csrc/tripi_recall_plan.{h,c}`, `csrc/tripi_backend_bind.{h,c}`, `csrc/tripi_recall.c`):** Added atomic FNV-1a64-checksummed `<db_dir>/tripi_recall_meta.bin` (`TRM1` v2, backwards-compatible with v1) persisting DF tables (`tripi_recall_export_df`/`tripi_recall_import_df`), chunk coordinates, file manifests (`mtime+size` fast path + SHA-256 fallback), and chunk tombstones (`tripi_recall_store_delete_doc()`, `tripi_recall_store_index_path()`).
- **Identifier Sub-Tokenization, Sub-Token Boundary Matching & Multi-Signal Re-Ranking (`csrc/tripi_recall.c`, `csrc/tripi_recall_plan.c`):** Added `fnv1a_plain_lower()` (bit-exact with `mongreldb_sparse_encode_text_v1`), `extract_ident_subtokens()` (`snake_case`, `CamelCase`, `<alpha>-<digits>` such as `UTF-8 → utf8`), sub-word hash embeddings, `mem_contains_subtok_ci()` for short `< 5`-char terms, lowest-DF `pick_fm_pattern()`, mixed symbol+NL query fusion, and multi-signal `tripi_recall_rerank_hits()`.
- **Auto-Recall Across OpenAI, Ollama, Tool Calling & CLI (`csrc/tripi_server.c`, `csrc/tripi_server_http.{h,c}`, `csrc/tripi_ollama.{h,c}`, `csrc/tripi_index.c`, `csrc/tripi_cli.c`):** Added `tripi-server --index-dir <path>`, `--recall-auto`, `--recall-min-score <f>` (default `2.5` with casual single-word suppression), `POST /v1/recall/reindex`, `tripi-index --update`, `tripi-cli --recall-dir`/`--index-dir`/`--recall-top-k`/`--recall-min-score`, Ollama `/api/chat` `"use_recall"` & auto-recall, tool-calling + recall coexistence, `X-TriPi-Recall-Sources` (`Access-Control-Expose-Headers`), `tripi_stats.recall`, and `/health` + `/metrics` auto-recall telemetry.
- **Zero-Dependency Stdio MCP Recall Server (`scripts/tripi_recall_mcp.py`, `tests/host/test_recall_mcp_unit.sh`, `Makefile`):** Added Python 3 stdlib JSON-RPC 2.0 MCP server exposing `recall_search`, `recall_ingest`, `recall_compress`, `recall_read_range`, and `recall_reindex`, plus `make test-recall-mcp-unit` (22nd host test suite).

### Changed
- **38.6× Faster Cold `--index-dir` Indexing (`csrc/tripi_recall_plan.c`, `csrc/tripi_server.c`):** Deferred redundant per-file `mdb_table_flush()` calls inside `tripi_recall_store_index_path()` (flushing once in `tripi_recall_store_sync()`) and restored Cortex-A720 affinity for BPE chunk tokenization during startup bulk indexing, cutting cold `csrc/` indexing (`172` files / `7,720` chunks, `embed_dim=128` HNSW) from `254.96 s` → **`6.61 s`** (server ready in `9 s`), with incremental `POST /v1/recall/reindex` across `172` unchanged files in **`4.50 ms`**.

### Verification
- **Live CIX P1 `--recall-eval` & Tier 1–3 E2E (`SmolSwarm-9B-Q4_K_M` + Zhouyi V3 NPU, `--tmax 2048`):** **`100%` `recall_at_k`** (up from `0%`), **`100%` `span_coverage`** (up from `66.7%`), **`100%` HTTP 200** (`avg_injected_tokens=1,034.7`, zero HTTP 400s), **`66.7%` `task_pass_rate`** (`2/3`, up from `0%`), zero false-positive injections on casual greetings (`"Hello! Reply with one word: hi."`, `recall_auto_skips=1`), verified tool calling + recall, Ollama `/api/chat` streaming & non-streaming, live stdio MCP, graceful `SIGTERM`, and grounded `tripi-cli --recall-dir` (`tripi_utf8_snap_boundary`).
- **CIX P1 Hardware & Host Gate:** `22/22` host ASan+UBSan+LSan+TSan suites PASS (`test_recall_pack_unit` 76 checks, `test_ollama_unit` ASan+TSan, `test_recall_mcp_unit`, `test_abi_smoke`), Zig ARM64 `-Werror` clean, CIX P1 `make -j8` (`LTO=1`, 0 warnings), `make strict-test` (**`77/77`**), `make sanitize` (**`53/53`**), `sizeof(TriPiStreamStats) == 312`, `csrc/exports/libtripi_engine.map` unchanged.

---

## v1.12.2

### Fixed
- **PLE `io_uring` Synchronization, Dynamic `O_DIRECT` Bounce Stride & Safe Reinit (`csrc/tripi_stream.c`, `tests/host/test_stream_policy_unit.c`, `tests/host/run_stream_policy_unit.sh`):** Fixed the `ring_ready` check race by locking `ps->io_mu` before reading `ps->ring_ready` (with clean fallback to `exact_pread_aligned()` when torn down), replaced the hardcoded `8192`-byte `O_DIRECT` bounce stride with dynamic `slot_stride = align_up(rb + 4096, 4096)` + valid short-at-EOF handling, and hardened `tripi_stream_ple_init()` to stop/join any active prewarm thread and clear `n_buckets`/`cap_mask` under consistent `mu -> io_mu` lock order. Added ASan+UBSan+LSan + TSan coverage for both `pread` and `liburing` paths (`25/25 x 4`).
- **Atomic KV Row Compaction & Prefix-Copy Bounds (`csrc/tripi_kv.h`, `csrc/tripi_kv.inc`, `csrc/tripi_sequence.c`, `tests/host/test_kv_compact_unit.c`):** Replaced overflowing `base_pos + n_keep` checks with subtraction bounds, pre-validated strictly increasing non-negative offsets across all layers before mutating any row (zero mutation on invalid/overlapping input such as `[1, 0]`), and enforced `n_tokens <= src->position` in `tripi_kv_cache_copy_prefix()` (`71/71` ASan+UBSan).
- **Speculative Generation Correctness (`csrc/tripi_generate.c`):** Switched Qwen4 MTP's terminal context-limit step to checked `tripi_engine_step_ex()`, subtracted separate callback emission latency from Eagle3's `pass_ms` fed into `spec_econ` while adding the missing cooperative `yield_fn` check, aligned pure-PLD `ph_eff_k` and proposal-lookup timing, and separated verified/committed/accepted/emitted counts so truncated or cancelled passes never over-credit throughput economics.
- **Built-In `--recall-dir` Rank Restoration, Relevance-Weighted Packing & Token-Headroom Budgeting (`csrc/tripi_recall_plan.{h,c}`, `csrc/tripi_server.c`, `tests/host/test_recall_pack_unit.c`):** Preserved `best_rank` (`min orig_idx`) and `hit_count` across coordinate-stitched chunks and re-sorted spans by `(best_rank ASC, idf_score DESC, hit_count DESC)`, replaced equal `max_chars / ns` splitting with strict rank-weighted harmonic budgeting (`<= max_chars` guaranteed even when `ns * 160 > max_chars`), fixed the IDF line picker to skip oversized code lines rather than breaking early (with UTF-8-safe single-line truncation and OOM-safe `realloc`), budgeted recall against `min(tmax, effective_context_window) - base_prompt_tokens - gen_headroom` verified via `tripi_tok_encode` (eliminating recall-induced HTTP 400 overflows), and bounded the raw-hits fallback (`54/54` ASan+UBSan).

### Added
- **Upgraded Opt-In Adaptive Draft-Width Controller & Engine-Local Cost Reuse (`csrc/tripi_spec_econ.h`, `csrc/tripi_engine_priv.h`, `csrc/tripi_engine_c.c`, `csrc/tripi_generate.c`, `tests/test_spec_econ.c`, `tests/host/test_multi_instance.c`):** Added explicit `TriPiSpecPassKind` (`WARMUP`, `TRANSITION`, `PROBE`, `STEADY`, `TRUNCATED`) excluding bidirectional transition passes, preserved re-probe history, fixed global-argmax hysteresis, added shared right-censored per-request acceptance (`s`, `t = s + (s < k)`) with iterative geometric `E_k` and smoothed Beta(1,1) 1-SE `k=0` parking (`TRIPI_SPEC_ADAPTIVE_EMA=sym|asym`), and added engine-local `TriPiSpecEconPrior` (`spec_prior_mu`) reuse across requests. Paired ABBA on CIX P1 (`qwen3-30b-a3b-cpu-spec`, `--blocks 4 --aa-blocks 3`): **`+3.77%` mean / `+4.43%` median** (`sym`, `95% CI [+1.48%, +6.06%]`, **`verdict=keep`**) and **`+3.71%`** (`asym`, `verdict=keep`); controlled same-engine ABBA (`--max-prefix-slots 0`, `Qwen3-30B-A3B + dspark`) lifted warm requests #2–5 **`+4.52%`** (`19.88 -> 20.78 tok/s`, steady `20.23 -> 21.05`, `100%` bit-exact across 20 reqs), while cross-model `qwen4-35b-rco-cpu-spec` measured neutral (`-0.08%` median, zero regression).
- **Hardened Linear MoE Verify Masking & Opt-In Qwen4 MTP Margin Calibration (`csrc/tripi_spec_moe_mask.h`, `csrc/tripi_qwen4.inc`, `csrc/tripi_v2.c`, `csrc/tripi_engine_c.c`, `csrc/tripi_generate.c`, `tests/host/test_spec_moe_mask_unit.c`):** Enforced strict mutual exclusion between lossless tail masking (including exact replay) and approximate `tripi_moe_prune_strided()`, gated mask admission on `NE > 0` with Dense-27B bypass cleanup, protected route telemetry from speculative/masked/replay rows, added measured break-even replay admission (`TriPiSpecMoeMaskEcon`), and added opt-in Qwen4 MTP margin profiling/calibration (`TRIPI_MTP_CONF_PROF=1` / `TRIPI_SPEC_MOE_MASK_MTP=1`, `97/97` ASan+UBSan, `48/48` bit-exact across 22 streamed MoE runs).
- **Bounded Chunked `MADV_POPULATE_READ` PLE Prewarm & Gauntlet Retrieval Eval (`csrc/tripi_stream.c`, `scripts/run_agent_gauntlet.sh`, `tests/host/test_gauntlet_unit.sh`):** Added cancellable chunked `MADV_POPULATE_READ` (`TRIPI_PLE_PREWARM_MODE=0/1/2`, `TRIPI_PLE_PREWARM_CHUNK_MB`, `EINVAL`/`ENOSYS` fallback, unaligned-end coverage, `O_DIRECT` skip, `32/32` bit-exact across all 3 modes) and opt-in `scripts/run_agent_gauntlet.sh --recall-eval` for reproducible retrieval-quality evaluation.
- **CIX P1 Hardware Gate (`v1.12.2`):** `make -j8` (`LTO=1`, `liburing`), `make strict-test` (**`77/77`**, `0` skipped/failed), `make sanitize` (**`53/53`**, `0` errors), and `21` host ASan+UBSan+LSan+TSan suites all PASS (`sizeof(TriPiStreamStats) == 312`, `csrc/exports/libtripi_engine.map` unchanged).

---

## v1.12.1

### Fixed
- **Batched Completion-Driven Streamed MoE Waves & Adaptive Chunking (`csrc/tripi_stream.{h,c}`, `csrc/tripi_qwen4.inc`, `csrc/tripi_v2.c`, `csrc/tripi_gptoss.inc`):** Added `tripi_stream_wait_ready()` to drain all currently completed missed experts in a single mutex acquisition and dispatch them together in one `v2_parallel()` pair instead of 1 expert per barrier, plus compacted `active_ks` and adaptive `target_chunks` (`8`/`6`/`4` for `1`/`2`/`3+` active experts) in `q4_moe_m1_task` so zero jobs are skipped and all 8 Cortex-A720 cores stay saturated.
- **Exact Prefetch-Expiry Accounting, Lock-Free Fast Path & Stall-Window Calibration (`csrc/tripi_stream.c`):** Added lock-free `pq_count_atomic` fast-path skip and `cap_waiters`-gated `cv_done` wakeup in `tripi_stream_expire_prefetch()`, rolled back `prefetch_issued` and `prefetch_requested_bytes` for unsubmitted expired prefetches so they neither trip the low-hit suppression cliff nor inflate `TriPiStreamPolicy` read-amp budgets, and reset `win_batch_stall_ns` on `tripi_stream_begin_batch()` with a `2.0 s` idle-gap threshold.
- **CIX P1 Idle Paired A/B Verification (`v1.11.4` → `v1.12.1`, 64/64 bit-exact across all suites):** Flipped `Qwen3.8-Flash-Next` (`--stream --cache-gib 14`) `pf4` decode from `-10.64%` to **`+2.93%`** (`1.47 → 1.51 tok/s`) and warm `pf0` decode to **`+17.95%`** (`1.96 → 2.32 tok/s`); `Qwen4-35B-A3B` (`--stream --cache-gib 4`) plain `pf4` **`+21.06%`** (`+3.4%` warm) and MTP `pf4` **`+11.55%`** (`+2.6%` warm).

---

## v1.12.0

### Added
- **Completion-Driven Streamed MoE `M=1` Execution & Obsolete Prefetch Expiration (`csrc/tripi_stream.{h,c}`, `csrc/tripi_gptoss.inc`, `csrc/tripi_v2.c`, `csrc/tripi_qwen4.inc`):** Added `tripi_stream_wait_next()` so each missed NVMe-streamed MoE expert executes as soon as its individual slot finishes instead of waiting on a full batch barrier, while preserving bit-exact ascending router-rank FP32 reduction (`32/32` bit-exact parity verified on CIX P1 for `Qwen4-35B-A3B` plain & MTP and `Qwen3.8-Flash-Next`) and the `312`-byte `TriPiStreamStats` ABI. Added `tripi_stream_expire_prefetch()` to drop obsolete unsubmitted queued speculative reads once exact routing for a layer is known without cancelling in-flight `O_DIRECT` I/O.
- **Byte-Bounded Async Disk Checkpoints & Causal Prefix Index (`csrc/tripi_scheduler.c`, `tests/host/test_sched_unit.c`):** Offloaded disk checkpoint SHA-256 hashing, atomic write, `fsync()`, and rename onto a `512 MiB` byte-bounded background worker thread; added an in-memory strictly causal longest-complete-prefix `DiskCkptIndex` (prefix-only, never suffix reuse), save-in-flight coherence, and submit-time async disk pre-read + SHA-256 verification with `req_gen` stale discard on cancel.
- **Ideogram 4 Zero-Copy `mmap` Borrow & `MADV_WILLNEED` Lookahead (`csrc/tripi_ideogram4.c`):** Added alignment-checked `borrowed_weight` support (`i4_load_linear_from_archive_ex`) for the 36-block / 13-tap Qwen3-VL-8B streaming text encoder (eliminating ~4.2 GB of per-block `malloc`/`memcpy`/`free` churn) plus page-aligned next-block `MADV_WILLNEED` lookahead, reducing CIX P1 `text_and_load_ms` by `-14.1%` (`25721.32 -> 22104.66 ms`) and peak RAM `hwm_mib` by `-506 MiB` (`12433.0 -> 11927.1 MiB`) with exact `png_bytes=196947` parity.

### Fixed
- **Hardened PLE `io_uring` Wave Loop & Unified Multi-Slot Qwen4 PLE (`csrc/tripi_stream.c`, `csrc/tripi_qwen4.inc`):** Guarded `io_uring_get_sqe()` NULL returns, checked partial/error `io_uring_submit()`, retried `-EINTR` on submit/wait, bounds-checked CQE indices, advanced waves by `n_sqe`, and tore down/reset the persistent ring on uncertain submission/completion errors. Unified multi-slot `q4_ple_apply_multi()` with `tripi_stream_ple_prefetch_chunk()` + `tripi_stream_ple_fetch_raw()` + `q4_ple_deq_task()` with explicit error propagation through `tripi_v2_q4_batch_forward()`.

---

## v1.11.4

### Added
- **Anima-Gem-2.9B `v3` Default Auto-Detection (`csrc/tripi_anima_dit.c`, `csrc/tripi_anima_text.c`, `csrc/tripi_ideogram4.c`, `csrc/tripi_bench.c`, `tests/test_anima_dit.c`, `tests/host/test_wire_models.c`, `docs/`):** Updated Anima-Gem-2.9B checkpoint discovery, adapter lookup, Ideogram-4 exclusion, benchmark runner, and docs to prefer `Anima-Gem-2.9B-v3.safetensors` (falling back cleanly to `v2` / `v1.1` / `v1` or `--dit` override), with live CIX P1 `v3` BF16-ref NPU+CPU parity verification (`Q8` `cos=0.999759`, `Q4_t` `cos=0.980994`, `256x256 B=2 M=512` `cos=0.999940` / `0.998990`, `19.93 s/step` `512x512` `accel-q4` with `0` fallbacks).

---

## v1.11.3

### Added
- **Direct GGUF `Q6_K` Fused FP32 Logits & Top-K Kernels (`csrc/tripi_cix.{h,c}`, `csrc/tripi_backend_bind.{h,c}`, `csrc/tripi_gemma4.c`, `tests/test_quant.c`):** Added NEON `tripi_q6_k_fp32_logits` and `tripi_q6_k_fp32_topk` kernels bound into `TriPiCixOps` and wired into `TriPiGemma4Runner`, with parity tests against `tripi_v2_dequant_rows_f32`.

### Changed
- **Gemma-4 Penalized Speculative Verify Opt-In (`csrc/tripi_generate.c`):** Gated Gemma-4 deterministic repeat-penalized speculative verify behind `TRIPI_G4_PEN_SPEC=1` so `Q4_K`/`Q6_K` full-vocab CPU scans keep the faster `M=1` fused NEON top-k default.

---

## v1.11.2

### Changed
- **MongrelDB `v0.70.4` Upgrade (`csrc/tripi_version.h`, recall sources, tests, docs):** Updated `TRIPI_MONGRELDB_VERSION` and runtime/documentation references from `0.70.3` to official `visorcraft/MongrelDB v0.70.4` (hardened bitmap visibility across recovery/spill/checkpoint open/pin rebuild, snapshot-keyed RLS caching, and visibility-ordered native query limits; 100% C FFI ABI compatible, live-verified against `libmongreldb.so` `v0.70.4`).

---

## v1.11.1

### Added
- **Direct GGUF `Q4_K` Fused FP32 Logits & Top-K Kernels (`csrc/tripi_cix.{h,c}`, `csrc/tripi_backend_bind.{h,c}`, `tests/test_quant.c`):** Added NEON `tripi_q4_k_fp32_logits` and `tripi_q4_k_fp32_topk` kernels bound into `TriPiCixOps`, with parity tests against `tripi_v2_dequant_rows_f32`.
- **Gemma-4 Bounded-KV Prefix Resume & Deterministic Repeat-Penalized Speculation (`csrc/tripi_gemma4.{h,c}`, `csrc/tripi_engine_c.{h,c}`, `csrc/tripi_generate.c`, `csrc/tripi_scheduler.c`, `csrc/tripi_stop_match.h`, `csrc/exports/libtripi_engine.map`):**
  - Added single-stream bounded-KV prefix checkpoint save/load/detach (`tripi_gemma4_slot_save_live`, `tripi_gemma4_slot_load_live`, `tripi_gemma4_slot_detach_active`, `tripi_gemma4_phys_pos`, `tripi_gemma4_phys_offset`, `tripi_gemma4_rebase_count`) and `tripi_engine_generate_gemma4_resume()` wired into `TriPiScheduler`.
  - Added deterministic repeat-penalized decode and speculative verification (`tripi_gemma4_head_last_topk`, `tripi_gemma4_step_penalized`, `tripi_gemma4_verify_batch_penalized`) plus `gemma4_logits_ready` invalidation across reset, head, and batched forward paths.
  - Added configurable `--global-win 2048|4096|8192` to `csrc/tripi_build_tnpu.c` for Gemma-4 `.tnpu` graph builds.
- **Server `/health` KV Metadata & `assistant_prefill` (`csrc/tripi_server.c`):** Added `assistant_prefill` string support to `/v1/chat/completions`, and exposed `global_kv_window`, `global_kv_sinks`, `global_kv_ring`, `effective_context_window`, `has_fused_topk`, and `supports_assistant_prefill` on `/health`.

### Fixed
- **Repository Hygiene (`.gitignore`):** Added `build-san/` to `.gitignore`.

---

## v1.11.0

### Added
- **Ideogram 4 `BFMMLA` DiT & FLUX.2 VAE Acceleration (`csrc/tripi_ideogram4.c`, `tests/host/test_ideogram4.c`):**
  - Replaced per-matmul `pthread_create`/`pthread_join` with a persistent `I4ThreadPool` (`n_threads <= 1` inline), vectorized all 7 DiT linear weight dtypes (`NF4`, `FP8`, `BF16`, `F16`, `Q8_0`, `Q4_0`, `F32`) with 4-row × 8-token ARMv9.2 `BFMMLA` GEMM (`tripi_bfmmla_4rows_m8`) and a zero-division block-strided NF4 unpacker (zero extra permanent weight RAM; `TRIPI_I4_FP32_REF=1` preserves FP32 reference), and accelerated FLUX.2 32-ch KL VAE decoding with L2-blocked threaded `BFMMLA` im2col Conv2D plus threaded GroupNorm and spatial attention.
  - Verified on 32 GB CIX P1 (`ideogram-4-nf4-cpu`, `256x256`, `LTO=1`, `./scripts/perf_mode.sh on`): DiT drops from **`136.64 -> 26.49 s/step` (`5.16x` faster)**, FLUX.2 VAE drops from **`58.10 -> 2.56 s` (`22.67x` faster)**, and 1-step E2E drops from **`229.09 -> 54.81 s` (`4.18x` faster)** at `12,433 MiB` HWM (`min_cos=0.999996` linear / `cos=0.999920` VAE vs FP32 reference).
- **PrismML Ternary Bonsai 2 9B Vision (`csrc/tripi_bench.c`, `bench/scoreboard.json`, `docs/models/bonsai-2-vision.md`):**
  - Staged and benchmarked `Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf` + `Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf` (`384x384` -> `576` visual / `622` total tokens, `runs=3`) on 32 GB CIX P1: `bonsai-2-9b-vision-cpu` reaches `11.27 s` ViT / `64.91 pp` / `15.85 tg128` (`3,246 MiB` RSS), and `bonsai-2-9b-vision-accel-spec` (Mali-G720 ViT `0.24` + built-in MTP) reaches **`10.31 s` ViT (`-8.6%`)** / `64.08 pp` / **`25.87* tg128` (`+63.2%`, `tau=2.82`)** (`3,656 MiB` RSS). Expanded `bench/scoreboard.json` to **`31` models / `96` targets** (`0` skipped, `0` failed) and added `optional_staged` quiet-skip support (including `deepseek-mla-cpu-plain`).
- **Hadamard-Rotated Compressed KV Codec (`csrc/tripi_kv.h`, `csrc/tripi_kv_hadamard.{h,c}`, `csrc/exports/libtripi_v2.map`, `tests/host/test_kv_hadamard_unit.c`):**
  - Added additive `TriPiKvFormat` enums (`TRIPI_KV_HAD4=3`, `TRIPI_KV_HAD3=4`, `TRIPI_KV_K8V4_HAD=5`), NEON+C11 normalized orthogonal FWHT (`tripi_fwht_inplace`), exact `N(0,1)` 3-bit Lloyd-Max (`50 B/head` at `D=128`, `5.12x` vs FP16, `14.73 dB` Gaussian SQNR), `HAD4` (`72 B/head`, `+12.37 dB` SQNR over plain `Q4_0` on 50× outlier channels), and `TriPiKvHybridCache` (exact BF16 recent-token ring + single-Q/single-O rotated-domain attention + rollback + tree compaction; `219/219` ASan+UBSan+LSan PASS).
- **Opt-In Streaming MoE Pruning, Scan-Resistant LFU & Dual-Size Hot/Cold Arena (`csrc/tripi_moe_prune.h`, `csrc/tripi_stream.{h,c}`, `csrc/tripi_v2.c`, `csrc/tripi_qwen4.inc`, `tests/host/test_moe_prune_unit.c`):**
  - Added strictly opt-in `TRIPI_MOE_PRUNE=0|singleton|safehighk` (anchor row `0` exact, consensus `>= 2` rows preserved, weights renormalized) wired into streaming verify paths; CIX P1 forced-streamed `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`--stream --cache-gib 4 --mtp`) measured **`+7.6%`** (`6.84` vs `6.36 tok/s` warm baseline, deterministic) for `singleton` and `100%` bit-exact parity for `TRIPI_SPEC_MOE_MASK=1`.
  - Added scan-resistant prefill LFU (`bypass_cache == 1` skips decode LFU inflation) and additive `tripi_stream_create_dual()` dual-size hot/cold arena with compact->hot fallback, staging spill, no-deadlock fail-clean oversubscription handling, and preserved `312`-byte `TriPiStreamStats` ABI.
- **Live Agentic Coding Gauntlet Baseline & PanVK Split-K Attention Crossover Probe (`scripts/run_agent_gauntlet.sh`, `tests/host/test_gauntlet_unit.sh`, `scripts/run_panvk_splitk_probe.sh`, `bench/agent_gauntlet_baseline.json`, `bench/panvk_splitk_crossover.json`):**
  - Hardened `run_agent_gauntlet.sh` (`--timeout`, `/health` metadata & auto-model resolution, accurate timeout latency, PanVK-safe graceful `SIGTERM` on CLI timeout) with local mock-server unit test (`test_gauntlet_unit.sh`) and captured live CIX P1 `v1.11.0` baseline on `SmolSwarm-9B-Q4_K_M + NPU` (**`3/3 PASS`**, `43.31 s` total).
  - Added `run_panvk_splitk_probe.sh` and measured live Mali-G720 MC10 (Mesa `26.2.8-2`) vs 8x Cortex-A720 FlashDecoding across `f16`/`q8_0`, `M ∈ {1,4,8}`, `ctx ∈ {2048..16384}` (**`24/24` correct**, `max_abs_err <= 5e-6`; `f16 M=1` GPU wins at `2048`/`4096` `1.20x/1.63x`, CPU stays `1.10x–5.7x` faster at `M=4/8` and `q8_0`).

### Fixed
- **Peer-Review Hardening (Codex Review):** Resolved dual-arena / `bypass_cache` batch oversubscription deadlock (`tripi_stream.c`), compact-slot `desc_required_bytes` bounds validation (`max(aligned_bytes, total_bytes)`), `i4_conv2d_chw` worker OOM error propagation and `nt <= 64` clamp (`tripi_ideogram4.c`), `tripi_kv_hadamard.h` `PUB_HDRS` installation (`Makefile`), and full-output `max_abs_err` gating in `run_panvk_splitk_probe.sh`. Expanded host sanitizer coverage to **19 suites** (ASan+UBSan+LSan+TSan) alongside `77/77` CIX P1 `make strict-test` and `100%` `make sanitize`.

---

## v1.10.0

### Added
- **Cascade-3 ARMv9.2 SDOT 4-Row Vectorization & Optional Mali-G720 GPU LM Head (`csrc/tripi_nh_quant.inc`, `csrc/tripi_nemotron_h.{h,c}`, `csrc/tripi_engine_c.c`, `csrc/tripi_placement.c`):**
  - Added strict-C11 quantized-activation 1-row and 4-row ARMv9.2 `SDOT` kernels (`Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q4_0`, `Q8_0`) with portable scalar references, dedicated MoE activation scratch (`scratch_q8k_moe`/`scratch_q80_moe`) for true once-per-token reuse across router + all routed experts + shared expert, body/head separation (`tripi_nh_normalize_output`, `tripi_nh_head_slice`, `tripi_nh_output_tensor_name`) eliminating redundant full-vocab logits on prefill/body steps, and Mali-G720 GPU LM head offload (`--gpu-head-frac 0.25`) with full-vocabulary CPU fallback.
  - Verified on 32 GB CIX P1 (`Q4_K_M`, `22.83 GiB`): `tripi-bench nemotron-cascade-3-30b-a3b-cpu-plain` jumps from `2.44 -> 11.77 tok/s` (`4.82x`) on `pp512` and `2.31 -> 10.20 tok/s` (`4.42x`) on `tg128` (`pass_p50 = 96.91 ms`, `73.12 MiB` KV). On 3-way paired 32-token CLI runs: FP32 reference (`TRIPI_NH_QUANT_ACT=0 --gpu-head-frac 0.0`) `2.19 tok/s` -> SDOT CPU default `6.92 tok/s` (`3.16x`, agrees on first `17/32` tokens within expected Q8_K/Q8_0 activation quantization tolerance) -> SDOT + Mali-G720 GPU head (`--gpu-head-frac 0.25`) `8.88 tok/s` (`4.05x` vs FP32, `+28.3%` vs SDOT CPU, `32/32` bit-exact vs SDOT CPU). Set `TRIPI_NH_QUANT_ACT=0` for strict FP32 reference activations.
- **W2 Real Runtime Phase Placement Probing & v2 Cache (`csrc/tripi_placement.{h,c}`, `csrc/tripi_engine_c.c`):**
  - Implemented real phase-aware median-of-3 prefill/decode runtime probing (`--placement-autotune` / `TRIPI_PLACEMENT_AUTOTUNE=1`) with positive NPU `jobs_completed` and strict `4/4` GPU decode completion proofs, `g_v2_pool_ref_mu` shared-executor probe isolation, `TRIPI_PLACEMENT_CACHE_VERSION = 2` with `probed_phase_mask` + live capability validation + partial-cache completion, explicit NPU/GPU policy preservation, `nemotron_h_moe` static policy rows, and consistent `eng_phase_threads()` application across `DENSE`, `MOE`, `QWEN4`, `GPTOSS`, and both heterogeneous prefill paths.
- **Experimental Opt-In Tail-Skipping Speculative MoE Mask (`csrc/tripi_spec_moe_mask.h`, `csrc/tripi_v2.c`, `csrc/tripi_qwen4.inc`, `csrc/tripi_generate.c`, `tests/host/test_spec_moe_mask_unit.c`):**
  - Added `TRIPI_SPEC_MOE_MASK` (default OFF `0`; `=1` streaming MoE, `=force` resident benchmarking, `TRIPI_SPEC_MOE_MASK_THRESH` default `0.10`) using running-product draft survival probabilities to skip low-confidence tail MoE rows (`-1` / `0.0f`) with caller-owned unmasked replay above the authoritative LM head. Verified `48/48` bit-exact on `Qwen3.5-35B-A3B` (`UD-IQ2_XXS` + DSpark) under both `thresh=0.10` and aggressive `thresh=0.95`.
- **W10 Background PLE Page-Cache Prewarm & Advisory Chunk Prefetch (`csrc/tripi_stream.{h,c}`, `csrc/tripi_engine_load.c`):**
  - Wired `admit_prewarm` / `prewarm_rows` to a bounded background prewarm worker with `_Atomic int prewarm_stop` cancellation, page-aligned `madvise()`, `O(n log n)` deduplicated advisory chunk prefetch (capped at 256 rows and skipped under `O_DIRECT`), and `io_mu` serialization around direct-I/O bounce buffers.

### Changed
- **Release Build Defaults to `LTO ?= 1` (`Makefile`):** Standard CIX P1 release builds now default to link-time optimization (`LTO=1`, `0` compiler warnings; iter 207: `+7.0%` prefill / `+0.8%` decode on `Qwen3.5-35B-A3B` for `LTO=1` alone and `+26.8%` prefill / `+5.9%` decode / `-49.4%` `.text` with `LTO=1 PGO=use`; iter 213: neutral `73.98 / 17.55` vs `74.20 / 17.53` on `Qwen3-30B-A3B`). Pass `LTO=0` for fast development rebuilds.
- **Additive `libtripi_v2.so.1` ABI Surface:** Exposed `tripi_v2_{moe,q4}_set_next_verify_keep_rows`, `tripi_stream_ple_set_mmap`, `tripi_stream_ple_apply_prewarm`, `tripi_stream_ple_prefetch_chunk`, and `tripi_stream_reset_stall_window` on `libtripi_v2.so.1` while keeping `csrc/exports/libtripi_engine.map` unchanged (`make test-abi-smoke` clean, `312`-byte `TriPiStreamStats` preserved).
- **`--paired-ab` Default Calibration:** Tightened `--aa-blocks` default to `3` in `tripi-bench` for calibrated noise floors.

### Fixed
- **Peer-Review Correctness & Concurrency Hardening (Multi-Pass Codex Review):**
  - Fixed GPT-OSS physical routing stride (`GO_MAX_TOPK = 16`, with GPT-OSS masking kept disabled pending non-KV snapshot support), removed hidden CPU-head replay inside `verify_batch` so replay decisions use the authoritative head, added full `spec_gids_valid()` `[0, vocab)` output checks across all verify paths, added OOM guard in `tripi_v2_q4_verify_batch`, and made `v2_sm_det_reduce_enabled()` atomic (`_Atomic int`).
  - Eliminated uninitialized `out_winner` read in `tripi_placement_probe_phase()`, fixed `STATIC` mode / unknown-architecture `AUTO` regressions, moved `run_gpu_head_dispatches++` after successful GPU `head_wait`, and zero-initialized `TriPiPixelInfo`/`TriPiFlungInfo`/`TriPiDrafterInfo` for zero-warning `LTO=1` builds.
  - Fixed read-only stream telemetry getters (`tripi_v2_{moe,q4,gptoss}_get_stream_policy_stats`) to pass sentinel `-1.0` so stats queries never clear `pending_unacked_bytes` or clobber measured `io_stall_frac`, and reset the rolling stall window on all 3 backend `reset_prefetch_stats` paths.
  - Fixed Eagle3 early-termination accounting so accepted draft tokens vs bonus emission are resolved before Eagle3/PLD/economics commit, preserved actual executed `ph_eff_k` across adaptive-width updates, isolated PLD widths from adaptive-`k` attribution, and capped streamed Eagle3 automatic width at `k <= 1`.
  - Expanded host sanitizer coverage to **16 suites** (`test_placement_unit` 62/62, `test_stream_policy_unit` 13/13 ASan+TSan, `test_nemotron_cascade3` 158/158, `test_spec_moe_mask_unit` 29/29, `test_wire_models` including injected `gid[0]=-1` GPU failure full-vocab CPU recovery) alongside `77/77` `make strict-test` and `100%` `make sanitize` on CIX P1.

---

## v1.9.0

### Added
- **Ollama-Compatible HTTP API (`/api/*`) Alongside OpenAI (`/v1/*`) (`csrc/tripi_server_http.{h,c}`, `csrc/tripi_ollama.{h,c}`, `docs/OLLAMA_API.md`, `tests/host/test_ollama.c`):**
  - Separated HTTP/1.1 transport, CORS, Bearer auth, and routing into `tripi_server_http.{h,c}` and exposed full Ollama-compatible `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/generate`, `/api/chat`, `/api/embed`, and `/api/embeddings` routes on the same listening port and `TriPiScheduler` continuous batcher as OpenAI `/v1/*`.
  - Supports NDJSON streaming (`stream: true` default), non-streaming JSON, vision `images[]`, bidirectional `tool_calls` translation, `format` (`"json"` / JSON Schema), `think`, `keep_alive`, and model `:latest` tag matching.
- **Three Newly Board-Verified Model Families (31 Models Total):**
  - **PrismML Ternary Bonsai 2 (2B / 4B / 9B) Vision (`csrc/tripi_mm.c`, `csrc/tripi_vision.c`, `docs/models/bonsai-2-vision.md`):** Wired `qwen3vl_merger` vision encoding (`mmproj-Q8_0` / `BF16`) with aspect-preserving `32 px` grid sizing and PrismML inverse Walsh-Hadamard splice (`block_size=512` on 2B/4B, `4096` on 9B). Verified on 32 GB CIX P1 (`384x384` PNG): **2B** `237.02 pp / 52.81 tg` (`1,204.7 MiB` RSS), **4B** `89.02 pp / 25.17 tg` (`1,921.7 MiB` RSS).
  - **NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_h_moe`, `csrc/tripi_nemotron_h.{h,c}`, `docs/models/nemotron-cascade-3-30b-a3b.md`):** Native C11 52-layer hybrid engine (`23` Mamba-2 SSM + `23` non-gated `ReLU²` Sparse MoE `128x6` with sigmoid router + `e_score_correction_bias` + `6` partial-RoPE `84/128` GQA attention layers) wired across engine, registry (`TRIPI_FAMILY_NEMOTRON_H`), CLI, OpenAI, Ollama, and `tripi-bench` with `<think>` and XML `<tool_call>` parsing. Verified on 32 GB CIX P1 (`Q4_K_M`, `22.83 GiB`): `2.44 pp64 / 2.31 tg128` (`17.85 GiB` RSS, `73.12 MiB` KV).
  - **Ideogram 4 (`9.3B` Single-Stream DiT + FLUX.2 32-ch KL VAE, `csrc/tripi_ideogram4.{h,c}`, `docs/models/ideogram-4.md`):** Native C11 34-layer single-stream DiT (fused & diffusers split-QKV `to_q`/`to_k`/`to_v`/`to_out.0`, NF4/FP8/BF16/F16/F32/GGUF on-the-fly dequant, 3D interleaved MRoPE, asymmetric CFG, logit-normal Euler sampler, TeaCache), streaming 36-block / 13-tap Qwen3-VL-8B NF4 text encoder (unmapped before DiT load), and FLUX.2 32-ch KL VAE with batch-norm latent denormalization; wired to CLI `--image-backend ideogram4` and `POST /v1/images/generations`. Verified on 32 GB CIX P1 against gated `ideogram-ai/ideogram-4-nf4-diffusers`: valid `256x256` RGB8 PNG (`196,947 B`, `10.5 GB` peak RSS).
- **Efficiency Plan & Runtime Consolidation (`W1–W10`, `R1–R8`):**
  - **W1 Speculation Auto-Gate & Adaptive Draft Width (`csrc/tripi_spec_econ.h`, `csrc/tripi_generate.c`):** Measured committed-token economics governor (`TRIPI_SPEC_GATE=1` default: `+21.4%` Qwen3-30B-A3B, `+15.6%` Nemotron Bolt E4B) plus opt-in multi-width adaptive drafting (`TRIPI_SPEC_ADAPTIVE_K=1`, `k=0..4`) with source-isolated full-width accounting.
  - **W2 Hardware Placement & W3b NPU DAG Pipelining (`csrc/tripi_placement.{h,c}`, `csrc/tripi_npu_core.c`):** Explicit phase placement policy (`gemma4`, `gemma3n`, `qwen35 Q8`, `quokka`, `qwen3moe`, `eng->model_fp` fingerprint) and multi-job NPU DAG pipelining (`+9.1%` on Muse Glimmer 1.5).
  - **W3a/W5b, W4, W8, W9.1, W10:** FP32-scale Q8_0 parity fix for opt-in GPU shared-expert (`TRIPI_GPU_SHARED=1`, default OFF), dense-27B continuous batching + `pixelLM-10M` `B=64` scheduler admission, Anima TeaCache step skipping, batched top-k sampler parity (`1,728` configs bit-exact), and W10 cost-aware NVMe/PLE admission (`csrc/tripi_stream_policy.{h,c}`) with unbiased conditional prefetch math, real measured exposed I/O stall, and explicit `--ple-cache-mb` precedence (`+1.2%` / `-759 MiB` RSS on GPT-OSS streaming).
  - **R1–R8 Shared Runtime Services & LTO+PGO:** Consolidated `TriPiExecutor` (`csrc/tripi_executor.{h,c}`), `TriPiArena` (`csrc/tripi_arena.{h,c}`), and `TriPiVkCommon` (`csrc/tripi_vk_common.{h,c}`, zero library `abort()`/`exit()`), plus LTO+PGO build support (`+5.9%` decode, `+26.8%` prefill, `-49.4%` `.text`).
  - **Benchmarking & Quality Gates (`csrc/tripi_bench.c`, `scripts/run_agent_gauntlet.sh`):** Added fresh-process interleaved ABBA/BAAB `--paired-ab` benchmarking with default 3-pair A/A noise calibration, 95% Student-t CI, non-empty prompt hash verification across A/A and A/B samples, and per-phase timing breakdown; added safe compile-only `scripts/run_agent_gauntlet.sh` and comprehensive `AGENTS.md`.

### Fixed
- **P0 Correctness & Fault-Isolation Hardening (4-pass Codex Peer Review):**
  - **Qwen4 Speculative GPU-Head Fallback:** When `head_wait()` reports any `gid[i] < 0`, fall back to full-vocab CPU `tripi_v2_q4_head_batch_slice(0..vocab)` on existing `h_all` rows instead of accepting a partial CPU slice.
  - **V2 & Executor Range Splitting:** Made callback-supplied `nt` authoritative in `v2_split_range(tid, nt, ...)` (`nt <= 1` returns `[0, total)` without consulting global pool state) and guarded `tripi_executor_split_range()` against mismatched `nt != active_threads`.
  - **Mid-Chain GPU Failure & Bounded Waits (`csrc/tripi_cix.c`, `csrc/tripi_vision.c`, `csrc/tripi_gpu_v4.inc`):** On mid-chain GPU error/timeout (bounded at `4.0 s`, below the `10 s` NPU deadline), quarantine `S.gc_faulted = 1` and drain remaining NPU doorbells so the NPU graph finishes cleanly without stranding; bound GPU head fence/flag waits at `5.0 s`, quarantine `S.gpu_head_faulted = 1` *before* writing GPU input buffers; check `== VK_SUCCESS` + `5.0 s` timeout + quarantine (`gpu->faulted = 1`) with full CPU fallback in `tripi_vision.c`; wrap command-buffer and fence calls with `VK_CHECK_RET` in `tripi_gpu_v4.inc`.
  - **Ideogram 4 Hardening (`csrc/tripi_ideogram4.{h,c}`, `csrc/tripi_server.c`):** Enforced cross-component latent geometry validation (`in_channels == ae_channels * patch_size^2`, overflow-checked) on merged and caller-supplied configs, strict JSON config parsing, mandatory Qwen3-VL `q_norm`/`k_norm`, NF4 `quant_state.bitsandbytes__nf4` / `quant_map` / finite `absmax` validation (rejecting `nested_absmax`/FP4), worker OOM propagation & safe `pthread_join`, VAE partial-construction cleanup, FLUX.2 BN finite/non-negative checks, 4 GiB total encoder scratch cap, Qwen2/GPT-2 BPE pre-tokenization + greedy `added_tokens` + strict unknown-symbol rejection, and typed `TRIPI_I4_ERR_UNSUPPORTED` (`-2`) HTTP 501 mapping.
  - **Telemetry & Affinity (`csrc/tripi_generate.c`, `csrc/tripi_executor.c`, `csrc/tripi_engine_load.c`):** Included streaming-store `ple_io_ns`/`ple_bytes_read` in phase stats, subtracted post-prefill NPU exposed-wait baseline from decode telemetry, checked and logged `tripi_stream_ple_init()` failures, and scoped per-thread caller affinity masks by monotonic `uint64_t exec_id`.

---

## v1.8.0

### Added
- **Universal & Modular Runtime LoRA Engine (`csrc/tripi_lora_types.h`, `csrc/tripi_lora.{h,c}`, `csrc/tripi_v2.{h,c}`, `csrc/tripi_qwen4.inc`, `csrc/tripi_gptoss.inc`, `csrc/tripi_flung.{h,c}`, `csrc/tripi_engine_c.{h,c}`, `csrc/tripi_engine_backend.c`, `csrc/tripi_{cli,server}.c`):**
  - Added model-agnostic, format-agnostic runtime LoRA loading supporting both HuggingFace PEFT SafeTensors (`adapter_config.json`, `alpha_pattern`, `use_rslora`, 9 prefix families, cross-architecture module aliases, generic directory auto-discovery) and `llama.cpp` GGUF LoRA adapters (auto-detected by `"GGUF"` magic, auto-promoting fused `ffn_up [2*FF, H]` to `FFN_GATE_UP`).
  - Added multi-adapter rank stacking (`tripi_lora_open_stack` via `A=vstack`, `B=hstack`) and repeatable `--lora <path[:scale]>` + `--lora-scale <float>` CLI/server flags (`TRIPI_MAX_LORAS = 8`).
  - Wired shared `V2LoraRuntime` across all CPU-capable GGUF model families (`DENSE`, `MOE`/ShortConv/GDN/Full-Attn/Dense-FFN/Shared-Expert, `QWEN4`, `GPTOSS`, and `FLUNG-8B`) with automatic NPU cache bypass when runtime LoRA is active, automatic Qwen3.5 GDN V-head layout reordering for PEFT SafeTensors adapters on tiled-V GGUFs, and ARMv9.2 `BF16` `BFMMLA` LoRA acceleration (`+11%` faster and `2x` smaller LoRA RAM than `F32`, `TRIPI_LORA_F32=1` opt-out).
- **EcoSlop-9B (`ecogpt/dualdet-v3-9b` by [EcoGPT](https://ecogpt.com)) AI-Text Detector & `POST /v1/detect` (`csrc/tripi_detect.{h,c}`, `csrc/tripi_v2.{h,c}`, `csrc/tripi_{cli,server,bench}.c`, `tests/test_detect.c`, `docs/models/ecoslop-9b.md`):**
  - Added pure-C11 `MultiScalePool` (`attn_proj` + softmax + `mean`/`last` concat + `fuse`) and 3 MLP classification heads (`head_gz5`, `head_pg41`, `head_origin`) with Platt calibration, weight-stationary NEON 4x4 tiled attention scoring (`BT=128` L3 tiling), parallel `LayerNorm`, and 4-row tiled NEON GEMV.
  - Added `--detect-heads <safetensors|dir>` and `--detect-meta <meta.json>` to `tripi-cli` and `tripi-server`, plus `POST /v1/detect` supporting single `text` or batch `texts[1..16]`, strict UTF-8 / surrogate / 24,000 UTF-16 code-unit / 4,000-word validation, `<= 160,000` byte request limit (`413`), raw unstripped SHA-256 hashing (`text_sha256`), and zero user-text logging.
  - Added `tripi_v2_moe_prefill_all_h()` / `tripi_engine_prefill_all_h_ex()` to return all-token RMSNormed hidden states `[L, H]` cleanly across merged CPU, Zhouyi V3 NPU (`TNPU0002`), and runtime-LoRA backbones.
  - Verified against upstream PyTorch BF16 reference across 8 fixtures (`L=23..1536`): `ecoslop-9b-cpu-q8` `max |dp| = 0.0031`, `ecoslop-9b-lora-q8` `max |dp| = 0.0026`, `ecoslop-9b-cpu-q4` `max |dp| = 0.0117`, `ecoslop-9b-lora-q4` `max |dp| = 0.0084`, `ecoslop-9b-accel-q4` `mean |dp| = 0.0100` (`max 0.0384`, `8/8` label + `passes_both` exact, `0` NPU fallbacks).
  - Appended 5 verified `ecoslop-9b-*` targets to `bench/scoreboard.json` (`28` models / `87` targets): `47.23 pp512` / `46.05 pp1536` (`5.46 docs/min` @ 512 tok, `3,485 MiB` RSS) on `accel-q4`, `42.88` / `41.88 tok/s` on `cpu-q8`, and `41.41` / `40.53 tok/s` (`3.4%` overhead vs merged) on `lora-q8`.
  - Added `detect_pool_heads_unit`, `lora_qwen35_runtime_parity`, `lora_universal_modular`, and `detect_ecoslop_9b_board` to `tripi-test` and `make sanitize` (`75/75` `make strict-test` PASS, `51/51` `make sanitize` PASS, `0` warnings), and added `docs/models/ecoslop-9b.md`.

---

## v1.7.3

### Fixed
- **`qwen4exp` Chat Template Auto-Detection for `Qwen3.8-Flash-Next` & `--template` CLI/Server Documentation (`#3`, `csrc/tripi_tokenizer.{h,c}`, `csrc/tripi_engine_c.{h,c}`, `csrc/tripi_{cli,server,bench}.c`, `tests/test_smol_serve.c`):**
  - Added `tripi_chat_detect_template()` and `tripi_tok_default_template()` to inspect GGUF `tokenizer.chat_template` metadata when `general.architecture == "qwen4exp"`, automatically selecting `qwen35` for `Qwen3.8-Flash-Next` (`<think>\n\n</think>\n\n`, no `Reasoning effort is set to off.` injection, Qwen3.5 XML tool format) while preserving `qwen4` for `Qwen4-35B-A3B` and explicit `--template` overrides.
  - Propagated `default_template` through `TriPiEngineInfo` into `tripi-cli` (`--chat`, multimodal prompts, and `--inspect` JSON `"chat_template"`), `tripi-server` (tool routing, chat rendering, prefix checkpoint identity, and startup banner `template=...`), and `tripi-bench` (`--geomean`).
  - Documented `--template <name>` in `tripi-server --help` and added `qwen35` (plus all supported template names) to `tripi-cli --help` and `csrc/tripi_tokenizer.h`.
  - Added `qwen4exp_chat_template_detect` unit + real-GGUF regression tests in `tests/test_smol_serve.c` (registered in `tripi-test` and `make sanitize`) and updated `docs/models/qwen3.8-flash-next.md`.

---

## v1.7.2

### Added
- **SuperMuse Glimmer 1.5 & Full Muse Glimmer Vision Encoder (`csrc/tripi_vision.{h,c}`, `csrc/tripi_mm.c`, `csrc/tripi_v2.c`, `csrc/tripi_engine_backend.c`, `csrc/tripi_bench.c`, `tests/test_glimmer.c`, `docs/models/supermuse-glimmer-1.5.md`):**
  - Added full `TRIPI_VIS_ARCH_MUSE_GLIMMER` (`4`) vision encoder in `libtripi_vision.so` for `mmproj-SuperMuse-Glimmer-1.5-BF16.gguf` (and base `Muse-Glimmer-1.5-30B` vision projectors): dual temporal patch conv (`patch_w0 + patch_w1`), half-pixel (`align_corners=false`) bilinear position embedding resize, sparse `32x32` window permutation with block-diagonal attention on 37/50 layers (global every 4th + last layer), 1-indexed NORM 2D RoPE (`theta=10000`), vectorized NEON `GELU_ERF` (`vis_gelu_erf_f32x4`), channel-outer `2x2` pixel-shuffle (`c * 4 + s`), and 3-layer `BF16` projector (`mm.0 -> mm.1 -> mm.2`) with Mali-G720 GPU offload.
  - Removed the `K <= 8192` `BFMMLA` cap in `vis_gemm_task()` so `FF=8960` `ff_down` runs on the ARMv9.2 `BFMMLA` 4-row x 16-token fast kernel, and added chunked Mali-G720 GPU co-execution in `vis_linear_ex()` (plus shared Q/K/V chunking in `tripi_vision_encode()`) for images exceeding `gpu->max_tokens` (`1024`).
  - Wired `csrc/tripi_mm.c` for `muse-glimmer*` `projector_type`, 3-layer `mm.0/mm.1/mm.2` loading, aspect-ratio-preserving `muse_glimmer_grid_size()`, and `<|image_start|>` (`200080`) / `<|image|>` (`200090`) / `<|image_end|>` (`200081`) vision token splicing.
  - Added `v2_linear_multi_batch()` in `csrc/tripi_v2.c` to fuse shared activation quant+pack and thread barriers across `(attn_gate, attn_k, attn_v)` (NPU path) and `(attn_q, attn_gate, attn_k, attn_v)` (CPU path) when formats match, accelerating `SuperMuse-Glimmer-1.5-Q4_K_M` `Q8_0` attention projections with 100% bit-exact parity.
  - Extended `tripi_eng_discover_dense27b_cache()` in `csrc/tripi_engine_backend.c` to check `npu-q4t`, `supermuse-glimmer-1.5-npu-q4t`, and `muse-glimmer-1.5-npu-q4t` gated by exact `meta.json` `model_fingerprint`, and added `gguf_is_2d()` in `csrc/tripi_pack_npu.c` so `llama-gguf-split` 4D trailing-unit-dimension tensors `(K, N, 1, 1)` pack cleanly.
  - Appended 4 verified `supermuse-glimmer-1.5-*` targets to `bench/scoreboard.json` (`27` models / `82` targets, `78/78` prior preserved verbatim): `14.20 tok/s pp512` (`+56.9%` vs CPU `9.05`), `5.42* tok/s` chat `tg128` GeoMean (`+159.3%` vs CPU `2.09`, peaking at `6.71* tok/s` math, `tau_gm=2.86`, `0` NPU fallbacks), live 50L ViT vision verified end-to-end (`14.64 s` on `512x512` PNG -> `532x532` `361` visual tokens), `70/70` `make strict-test` PASS, `47/47` `make sanitize` PASS, and added `docs/models/supermuse-glimmer-1.5.md`.

---

## v1.7.1

### Changed
- **MongrelDB `v0.70.3` Upgrade (`csrc/tripi_version.h`, recall sources, tests, docs):** Updated `TRIPI_MONGRELDB_VERSION` and runtime/documentation references from `0.70.2` to official `visorcraft/MongrelDB v0.70.3` (selective filtered ANN exact-scoring and columnar range visibility).

---

## v1.7.0

### Added
- **Anima-Gem-2.9B Text-to-Image Engine, Zhouyi V3 `TNPU0005` NPU & Wan 2.1 `BFMMLA` VAE (`csrc/tripi_png.{h,c}`, `csrc/tripi_anima.h`, `csrc/tripi_anima_text.c`, `csrc/tripi_anima_vae.c`, `csrc/tripi_anima_dit.{h,c}`, `csrc/tripi_anima_npu.{h,c}`, `shaders/valhall_anima_attn.comp`, `tests/test_anima_{pipe,dit,serve}.c`):**
  - Added zero-dependency C11 PNG encoder (1ch/3ch/4ch, RFC 1950/1951 zlib + IEEE CRC32 + Adler32) and RFC 4648 Base64 encoder/decoder.
  - Added direct C11 HuggingFace `tokenizer.json` loaders for Qwen2/3 byte-level BPE and T5 Unigram SentencePiece (`100%` exact token-ID parity), `Qwen3-0.6B` SafeTensors text encoder (`cos=1.0000000`), and 6-layer `AnimaLLMAdapter` (`cos=1.0000000`).
  - Added Wan 2.1 `AutoencoderKLWan` `T=1` 2D-collapsed decoder (`k_t=2` exact temporal slice collapse, `cos=0.999998` vs PyTorch 3D reference) accelerated with ARMv9.2 `BFMMLA` (`512x512` untiled `7.51 s`, `20.13 s` tiled).
  - Added 40-layer `CosmosTransformer3DModel` DiT with `Q8_0` (`cos=0.999811`), `Q4_t` ARMv9.2 `USMMLA` (`cos=0.981762`), and `BF16` paths, batched CFG (`B=2`), `FlowMatchEulerDiscreteScheduler` (`shift=3.0`), `--sampler dpmpp2m`, opt-in `--teacache`, Zhouyi V3 `TNPU0005` (`--mode anima-q8` / `anima-q4t`, `--geoms 48,144,288`, `0` fallbacks, `NPU Q8 cos=0.999922`, `NPU Q4_t cos=0.985971` at `M=512`), and opt-in Mali-G720 GPU FP16 Flash-Attention (`TRIPI_ANIMA_GPU_ATTN=1`, `cos=1.000000`).
  - Wired `tripi-cli` (`--image-out`, `--negative`, `--width`, `--height`, `--steps`, `--cfg`, `--shift`, `--seed`, `--sampler`, `--anima-quant`, `--teacache`, `--dit`, `--vae-tiling`, `--inspect`) and `tripi-server` (`POST /v1/images/generations` returning `b64_json` PNG, `GET /v1/models`, `GET /health`).
  - Appended 3 `anima-gem-2.9b-*` targets to `bench/scoreboard.json` (`26` models / `78` targets, `75/75` prior preserved verbatim; `anima-gem-2.9b-accel-q4`: `19.96 s/step`, `580.5 s` 28-step at `512x512`, `3.54 GiB` HWM, `53,760` NPU jobs, `0` fallbacks) and added `docs/models/anima-gem-2.9b.md`.

### Changed
- **MongrelDB `v0.70.2` Upgrade (`csrc/tripi_version.h`, `csrc/tripi_{index,recall,recall_plan,server,test}.{c,h}`, `scripts/install.sh`, `tests/test_{mm_recall,npu}.c`, docs):** Updated `TRIPI_MONGRELDB_VERSION` and runtime/documentation references from `0.70.1` to official `visorcraft/MongrelDB v0.70.2`.

---

## v1.6.0

### Added
- **Muse Glimmer 1.5 30B (`muse-glimmer`) Engine, 3-Way Zhouyi V3 NPU, Mali-G720 GPU Head & DFlash-2 (`csrc/tripi_v2.{h,c}`, `csrc/tripi_dense27b.c`, `csrc/tripi_pack_npu.c`, `csrc/tripi_dflash2.inc`, `csrc/tripi_bench.c`, `tests/test_glimmer.c`):**
  - Added full 52-layer `muse-glimmer` text inference (`H=6656`, `FF=19968`, `NH=32`, `NKV=2`, `HD=128`, `V=202048` untied, unit-weight token embedding RMSNorm, 3:1 sliding-window `W=2048` RoPE `theta=500000` + full-attention NoPE, separate gated attention, sandwich post-norms with `1e-8` eps, `logit_scale=1/sqrt(26)`, and `final_logit_softcapping=20.0`).
  - Added 3-Way Zhouyi V3 NPU (`TNPU0002` `dense-q4t`, `ff_npu=11264, attn_npu=4096, wo_npu=3328`, `0` NPU fallbacks), Mali-G720 GPU LM Head (`gpu_head_frac=0.12`), and official DFlash-2 speculative decoding (`DF_MAX_H=8192`, 100% lossless greedy parity).
  - Appended 4 `muse-glimmer-1.5-*` targets to `bench/scoreboard.json` (`25` models / `75` targets): `13.27 pp512` (`+55.4%` vs CPU), `5.61* tok/s` chat `tg128` GeoMean (`6.57*` math, `5.46*` code, `4.92*` prose, `tau_gm=2.95`) on 3-Way NPU+GPU+DFlash-2.
- **`inkling2` Pre-Tokenizer, Muse Glimmer Chat Template & ATEM XML Tool Calling (`csrc/tripi_tokenizer.{h,c}`, `csrc/tripi_tools.{h,c}`, `csrc/tripi_server.c`, `tests/test_glimmer_tools.c`):**
  - Added `inkling2` / `llama4` (`o200k`-style) BPE pre-tokenizer (`11/11` exact HF token-ID parity), byte-exact Muse Glimmer `chat_template.jinja` rendering (`reasoning_effort` `low`/`medium`/`high`/`xhigh`, control-sequence escaping, `tool_choice`, `response_format`), and non-streaming + incremental SSE ATEM XML (`<atem:function_calls>`) tool-call and envelope (`to=self`/`to=commentary`/`to=<tool>`/`to=user`) parsing.
- **25-Model Catalog (`docs/models/`) & CIX P1 Board-Agnostic Documentation:**
  - Added `docs/models/README.md` and 25 uniform 4-section per-model guides covering all `75/75` scoreboard targets, linked from `README.md`, `docs/QUICKSTART.md`, and enforced via a new model checklist in `CONTRIBUTING.md`.
  - Updated top-level and model documentation to frame TriPi cleanly for CIX P1 (Sky1 / CD8180) systems generally.

---

## v1.5.0

### Added
- **`summerAIO/pixelLM-10M` Tokenizer-Free Byte-Level Backend & Full Integration (`csrc/tripi_pixel.{h,c}`, `csrc/tripi_pixel_{q8,batch}.inc`, `csrc/tripi_tokenizer.c`, `csrc/tripi_engine_c.c`, `csrc/tripi_generate.c`, `csrc/tripi_scheduler.c`, `csrc/tripi_cli.c`, `csrc/tripi_server.c`, `csrc/tripi_bench.c`, `tests/test_pixel.c`, `tests/test_pixel_wire.c`):**
  - Added `TRIPI_FAMILY_PIXELLM` with direct `model.safetensors` + `config.json` loading (directory or file path detected before GGUF open), `24` virtual global KV layers + `6` local KV layers, load-time global AdaLN precomputation (`252 KiB` FP32), per-patch batched local AdaLN, exact 8-state RFC-3629 UTF-8 FSM (`EOS=256`), empty-prompt learned BOS, and embedded `0x00` support.
  - Added persistent 8-core Cortex-A720 worker pool with `Q8_0` SDOT (`M=1`, global `W3` `K=1232 -> 1248` padding, `257 -> 264` masked channel heads), `I8MM SMMLA` stage-grouped continuous batching (`B=1..64`), and adaptive byte-level PLD with exact KV rollback.
  - Added identity byte tokenizer adapter (`TRIPI_TOK_MODE_BYTES`, `0..255` + `EOS=256`, length-aware decode, raw UTF-8 pass-through with no invented chat template, RFC-3629 UTF-8 SSE buffering with trailing incomplete byte drop), `768`-byte context limit validation in `tripi-cli` / `tripi-server`, and `--pixel-quant <auto|bf16|q8>` / `--pixel-strict` options.
  - Added 4 `tripi-bench` targets (`pixellm-10m-{bf16,q8,q8-pld,q8-batch8}`) merged into `bench/scoreboard.json` (`24` models, `71` targets): `4,915.8 B/s` (`1,228.9 tok-eq/s`) BF16, **`7,407.6 B/s`** (`1,851.9 tok-eq/s`) `Q8_0` SDOT, and **`17,883.9 agg B/s`** (`4,471.0 tok-eq/s`) `B=8` `I8MM SMMLA` in `38-40 MiB` RSS.
- **Qwen JSON Tool Calls & OpenAI Chat Completions Compatibility (`csrc/tripi_tools.{h,c}`, `csrc/tripi_server.c`, `csrc/tripi_scheduler.{h,c}`, `csrc/tripi_generate.c`, `tests/test_smol_serve.c`):**
  - Added JSON `<tool_call>` parsing and incremental SSE `delta.tool_calls` streaming alongside Qwen3.5 XML, plus Qwen4 (JSON default, XML opt-in) and ChatML JSON prompt renderers with `tripi_tools_route` dispatch and `tool_call_id` response ordering.
  - Added `tool_choice` enforcement (`required` prompt directive, named-call result filtering, and `parallel_tool_calls: false` post-closer early stop), top-level `reasoning_effort`, post-generation JSON Schema subset validation for `response_format` and `function.strict`, `prompt_tokens_details.cached_tokens` with a separate streaming `usage` chunk, `GET /v1/models/{id}`, and OpenAI error `code`/`param` reporting for unsupported fields.

---

## v1.4.0

### Added
- **SmolSwarm-9B (`qwen35` 32L GDN 3:1 + Vision) 3-Way NPU+GPU & `B=1..8` Batched Engine (`csrc/tripi_engine_c.h`, `csrc/tripi_engine_c.c`, `csrc/tripi_dense27b.c`, `csrc/tripi_moe_batch.inc`, `tests/test_smol_engine.c`):**
  - Enabled continuous batching (`can_batch=true`) and automatic `Q8_0` KV (`2,176 MiB` at `128K` context across the 8 full-attention layers) for `qwen35` dense hybrid models, plus auto-discovery of `npu-q4t` `TNPU0002` bundles (`ff_npu=5632, attn_npu=4096, wo_npu=1536`).
  - Added additive engine-level batch APIs (`tripi_engine_batch_forward`, `tripi_engine_head_batch_argmax`, `tripi_engine_batch_mtp_draft`) backed by NPU-cooperative `tripi_dense27b_batch_forward` and Mali-G720 GPU head batch argmax (`23.20 agg tok/s` at `B=4` vs `20.08` CPU, with `50.76 MiB` GDN+KV turn-boundary checkpoints and exact rollback).
  - Added 4 `tripi-bench` targets (`smolswarm-9b-{cpu-plain,cpu-spec,accel-plain,accel-spec}`) to `bench/scoreboard.json` (`23` models, `67` targets): `45.97 pp512` (`+44.7%`), `8.97` plain / `9.15*` PLD GeoMean (`+19.3%`, `0` NPU fallbacks), and verified `mmproj-BF16.gguf` vision (`43.14 pp` / `7.96 tg`).
- **OpenAI Tool Calling, Pi / `pi-swarm` Compatibility & 4-Agent Prefix-Checkpoint Serving (`csrc/tripi_tools.c`, `csrc/tripi_server.c`, `csrc/tripi_scheduler.c`, `csrc/tripi_json.c`, `tests/test_smol_serve.c`):**
  - Added OpenAI `tools`, `tool_choice`, `parallel_tool_calls`, `role: "tool"`, and structured non-streaming `tool_calls` / SSE `delta.tool_calls` (`finish_reason: "tool_calls"`) support with exact Qwen3.5/SmolSwarm `chat_template.jinja` rendering and schema-aware XML `<tool_call>` parsing.
  - Added Pi provider flags (`--alias`, `--jinja`, `--ctx-checkpoints`, `-np`, `chat_template_kwargs.enable_thinking`, `stream_options.include_usage`) and longest-prefix GDN+KV turn-boundary checkpoint reuse with lineage-aware eviction (`22.16 agg tok/s` at `B=4` `2.55x`, Turn 2/3 TTFT `30.3 s / 26.7 s -> 3.58 s / 3.47 s`, 4-agent wall time `209.9 s -> 91.4 s` `2.30x`).

### Changed
- **Consistent Stop-String Matching Across Execution Modes (`csrc/tripi_stop_match.c`, `csrc/tripi_engine_c.c`, `csrc/tripi_scheduler.c`):** Direct single-stream generation and scheduled batched/migrated generation now share one request-scoped stop-string matcher. Stop strings match on the first complete occurrence anywhere in decoded bytes (including mid-piece and across token boundaries) while retaining at most `max_stop_len - 1` bytes between pieces and skipping allocation/scanning when no stops are active. As before, the matching piece is withheld from streaming token callbacks and SSE chunks, while non-streaming responses decode the recorded token IDs.
- **Crash-Safe Stream Pack Publication & Codebase Modularization (`csrc/tripi_io.c`, `csrc/tripi_engine_{backend,load}.c`, `csrc/tripi_generate.c`, `csrc/tripi_v2_{pack,attn}.c`, `tests/test_*.c`):** `tripi-pack-stream` now checks payload `fsync`/close and atomically publishes manifests via temp file + rename; shared A520 affinity, monotonic timing, ARM BFMMLA, CIX quant, Vulkan bench setup, and Zhouyi V3 kernel fragments; decomposed `tripi_engine_c.c`, `tripi_v2.c`, and `tripi_test.c` into modular units and `tests/test_*.c` suites (`47/47` `make strict-test` PASS, `28/28` `make sanitize` PASS, `0` ABI regressions, and `0` repeatable benchmark regressions across all `63/63` prior fleet targets).

---

## v1.3.0

### Added
- **Six New Model Architectures & 5-Complex Acceleration:**
  - **Matilda Quokka 1 (`40B`, `96L` hybrid GDN + Gated-Attn + FP32 Affine Relay):** Full GGUF loader, post-L43 FP32 affine relay (`tripi_v2.c`), 3-Way Zhouyi V3 NPU (`dense-q4t`, `ff_npu=5376`) + Mali-G720 GPU LM Head + 7x/8x A720 execution (`6.79 pp512` `+10.8%`, `1.82 tok/s` chat `tg128` GeoMean `+9.0%`, `-3.1 GiB` host RSS).
  - **Nanbeige4.3-3B (`22L` `num_loops=2` + inter-loop norm -> `44` effective layers):** Native 2-loop dense execution, exact max-heap SentencePiece BPE-by-score tokenizer (`csrc/tripi_tokenizer.c`), 3-Way Zhouyi V3 NPU FFN pack (`ff_npu=6144`) + Mali-G720 GPU LM Head + official `Nanbeige4.3-3B-DFlash2` speculation (`56.07 pp512` `+33.9%`, `13.77* tok/s` chat `tg128` GeoMean `+55.6%`, `14.62*` math).
  - **LFM3-1.7B (`24L` hybrid 7-tap ShortConv + SWA/Full GQA):** 7-tap ShortConv state kernel, sandwich norms, scalar `attn_gate`, partial RoPE (`rope_freqs.weight`), and `QAD-Q4_0` (`239.15 pp512`, `36.39 tok/s` GeoMean, `1.15 GiB` RSS) / `Q4_K_M` (`209.77 / 33.50`) / `Q8_0` support.
  - **NVIDIA Nemotron-3.5-Bolt-E4B-4GB (`42L` Gemma-4 E4B `TNPU0004` + Vision + DFlash):** Generalized `TNPU0004` Gemma-4 E4B NPU bundle (`42L`, `own=24`, `H=2560`, `FF=10240`, `PLE=256`, `vsame=false`, `softcap=30.0`), 3-way `Q4_g128` NPU+GPU+CPU LM head (`M=1..12`), `proj_dim=2560` vision pipeline, and native `DFlash` drafter (`243.24 pp512` plain, `20.77* tok/s` chat `tg128` GeoMean with DFlash `k=3`).
  - **FLUNG-8B (`34L` TextDiT Continuous-Latent Flow-Matching Block-Diffusion):** Dedicated semi-autoregressive block-diffusion engine (`csrc/tripi_flung.c`, `L=128` latent blocks, 32/64-step ODE denoising with early stable-stop), `Q5_1`/`Q4_1` quant kernels, and balanced `flung-q4t` Zhouyi V3 NPU offload (`ff_npu=1536, attn_npu=1536, wo_npu=0`: `76.09 pp512`, `1.92 tok/s` `tg128` NPU / `2.43` CPU GeoMean).
  - **ZAYA1.5-8B-Diffusion (`40L` `16E top-1` CCA + EDA + Skip-Expert MoE):** Compressed Convolutional Attention (CCA), pre-folded residual scaling, nonlinear cross-layer EDA router with 17th skip-expert class (`169.70 pp512`, `29.38 tok/s` GeoMean CPU), `TNPU0001` NPU prefill offload (`split_e=8`) + Mali-G720 GPU LM head (`26.86 tok/s`), and opt-in lossless `single_forward` parallel diffusion (`8.00* tok/s`, `tau=1.95`, `--draft-heads` / `TRIPI_ZAYA_SF=1`).
- **Verification & Benchmarks:** Added `six_models_architectures` test (`18/18` ASan+UBSan `make sanitize` PASS, `35/35` `make strict-test` PASS), consolidated all fleet scoreboards into a single canonical `bench/scoreboard.json` (`22` models, `63/63` targets PASS, `0` skipped, `0` failed, `0` NPU fallbacks), and added comma-separated `--filter` support to `tripi-bench`.

### Fixed
- **Zhouyi V3 `pnss_nrb` / `pnap_nrb` VLIW Loop-Unroll Blowup (`csrc/tripi_g4_kernels.c`):** Vectorized `pnss_nrb` to 6 `float8` registers with `NOUNROLL`, preventing LLVM 11 assembly blowup (`120K -> ~200` lines), fixing `M=48` Nemotron Bolt prefill and vision output.
- **Gemma-4 Cold 3-Way LM Head & `M=9..12` Guard (`csrc/tripi_gemma4.c`, `csrc/tripi_cix.c`):** Switched `q4t` cold LM head initialization to `tripi_head_init_q4_g128_3way` (full `M=1..12` Valhall `Q4_g128` 3-way GPU head with coherent flag-spin), added `M=9..12` CPU-folding for legacy `Q8_0` GPU heads, and guarded `S.cbs[M] != VK_NULL_HANDLE` in `tripi_head_launch`/`tripi_head_wait`.
- **ZAYA1.5 `single_forward` RoPE Offset (`csrc/tripi_engine_c.c`):** Fixed relative vs absolute `pos_arr` passed into `tripi_v2_moe_set_solospec_mask`.
- **CLI Lazy NPU Telemetry (`csrc/tripi_cli.c`):** Refreshed `tripi_engine_info()` after generation so `--bench` JSON reports lazy-initialized `has_npu` accurately.

---

## v1.2.0

### Added
- **Native LoopRes Recurrent-Depth Architecture (`sabicap/sabi-noema-1.5`):** Full fail-closed LoopRes `R=2` (`L16..48` -> `96` effective layers) across CPU (`libtripi_v2.so`), 3-Way Zhouyi V3 NPU + Mali-G720 GPU Head (`csrc/tripi_dense27b.c`, zero extra WBUF RAM via `47 -> 16` ping-pong wrap, directly compatible with Qwen3.8-27B's weight-free `TNPU0002` graph), and stock `Qwen3.8-27B-DFlash2` speculation (`10.12 tok/s pp512` plain / `10.00` spec, `3.91* tok/s` chat `tg128` GeoMean, `5.05*` math, `16/16` exact greedy parity).
- **Tiled FP32 Depth-Attention Router & Hardened Verification:** 4-token-per-weight-row tiled `a_q`/`b_q` query projections, linear `vld1q_f32_x4` depth-attention value mixing, separate `A_FULL` virtual KV/GDN/conv state rollback and tree-verify replay, chunk-safe `tripi_v2_moe_get_last_x` for `n > 64` GPU-head prefills, fail-closed batch/slot/MoE-NPU guards, `17/17` ASan+UBSan PASS, and `34/34` strict-board tests PASS.

---

## v1.1.0

### Performance
- **27B Ternary & Dense NPU+Spec Breakthrough (`+26%` to `+52%` GeoMean):** Phase-adaptive `7T <-> 8T` threading (`F9`), calibrated draft widths (`F8`), and 8-core ternary verification eliminate the NPU-vs-decode trade-off:
  - **Bonsai 2.5 27B** (`NPU + MTP`): `6.38 -> 8.55 tok/s` GeoMean (`+34.0%`, `math 9.37`, `pp512 25.59`).
  - **Loyal 6GB** (`NPU + DFlash2`): `5.64 -> 8.47 tok/s` GeoMean (`+50.2%`, `math 10.23`, `pp512 25.51`).
  - **Qwen3.8-27B** (`NPU + GPU + DFlash2`): `4.30 -> 5.42 tok/s` GeoMean (`+26.0%`, `pp512 17.08`).
- **Fleet-Wide Speculation, Fused Top-K & Auto-MTP Defaults:** Calibrated `drafter_k` lifted **Gemma 4 E2B** DSpark `+24.7%` to `+32.4%` (`42.47 / 38.07 / 28.29 tok/s`) and **Qwen3-30B** DSpark `+35.1%`; fused parallel `Q8_0` top-k logits (`W2`) lifted sampled Gemma-4 `+10.2%` to `+16.8%` with exact parity; `tripi-cli` and `tripi-server` now auto-enable lossless built-in GGUF MTP (Bonsai 2.5 `blk.64`, Qwen4 `blk.40`) on greedy requests (`--no-spec` disables).

### Added & Changed
- **Serving, Streaming, Vision/Hash & Runtime Kernel Upgrades:** Mixed prefill/decode continuous batching + tamper-checked persistent checkpoints (`0.46 MiB`), dual-priority `demand_q`/`prefetch_q` `io_uring` + `eventfd` NVMe streaming (`gpt-oss-120b` `+8.4% pp512` / `+9.9% tg64` to `4.67 tok/s`), ARMv9 `HWCAP_SHA2` (`8.7x-10.3x` SHA-256 at `1,863 MiB/s`), Mali-G720 `F16`/`Q8_0` vision offload (`-19.6%` Qwen3.8 / `-18.9%` Bonsai), `IQ1_M` / `Q2_K` SMMLA + fused GDN + GQA M=1 Flash-Decoding, and runtime ACPI/DT CPU topology auto-detection (`perf_mode.sh` + runtime core discovery).
- **Build Graph, Shared-Library ABI, Packaging & MongrelDB `v0.70.1`:** Object-file `-MMD -MP` build (`43` objects vs `99`, `0` warnings), `SONAME` + load-time `tripi_v2_check_abi()`, `-fvisibility=hidden` + explicit linker export maps (`0` symbol preemption), 11 orphan shaders pruned (`32` live), `$ORIGIN`-relative relocatable binaries + safe `make install`/`uninstall`, verified concurrent serving rules, and `MongrelDB v0.70.1`.

---

## v1.0.1 - v1.0.2

- **NPU Tooling, Prebuilt Bundles & Core Kernels:** Added 12 prebuilt weight-free `TNPU0001` (MoE) and `TNPU0002` (Dense-27B) release assets, GGUF-direct Gemma-4 `.tnpu` graph compilation (`tripi-build-tnpu --mode gemma4` without `.npz`), Dense-27B `tscale` enforcement, GQA M=1 Flash-Decoding (`1.8x-3.3x` faster attention at 4K-8K), A520 linear recall vectorization (`3.2x-4.1x`), and zero-alloc warm decode verification.

---

## v1.0.0

- **Initial Public Release:** Standalone C11 + Vulkan SPIR-V 5-complex inference runtime for Orange Pi 6 Plus (CIX P1 / Sky1), covering 15 models / 43 verified benchmark targets (`0` failures, `0` NPU fallbacks), Direct-C `/dev/aipu` Zhouyi V3 NPU replay (`TNPU0001/2/3`), Mali-G720 GPU LM head & ViT, Linlon VPU video decode, `io_uring` NVMe streaming (`gpt-oss-120b`, `Qwen3.8-Flash-Next`), bounded `19.12 MiB` KV + Cortex-A520 MongrelDB recall (`90.0%-100.0%` RULER 128K), continuous batching HTTP/SSE server, and offline NPU/stream packers.
