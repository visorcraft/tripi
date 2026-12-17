# TriPi `v1.0.0`: Initial Release & Engineering Record

TriPi `v1.0.0` is the initial public release of the 100% Pure-C11 and Vulkan SPIR-V 5-complex LLM inference engine for the Orange Pi 6 Plus (CIX P1 / CD8180 Sky1 SoC). All core subsystems, hardware packers, upstream ecosystem integrations (`MongrelDB v0.70.1`, `sky1-zhouyi-v3-driver`), multimodal vision/video pipelines, out-of-core NVMe MoE streaming, and 15-model / 43-target benchmarks are unit-tested and hardware-verified on the board.

---

## Shipped in `v1.0.0` (`BOARD-VERIFIED`)

### 1. 100% Pure-C11 Zero-Python 5-Complex Runtime
- **Zero Python Anywhere in Repository (`0` `.py` files):** All runtime orchestration, GGUF parsing, tokenization, offline packers, continuous batching, OpenAI HTTP/SSE serving, verification tests, and benchmarks are written in native C11 (`csrc/`) + Vulkan GLSL SPIR-V (`shaders/`) + POSIX Bash (`scripts/`).
- **Zero-Copy GGUF Reader, Tokenizer & Persistent Pack Cache (`tripi_gguf.c`, `tripi_tokenizer.c`, `tripi_pack_cache.c`, `tripi_planner.c`):** Single and split-shard GGUF v2/v3 mmap reader (`10x-19.6x` faster open), native BPE / SPM-BPE / SentencePiece Viterbi tokenizer (`66-200 us` per 512 tokens, 100% token-ID parity), architecture-aware chat templates (`qwen35`, `qwen4`, `gemma4`, `llama3`, `ernie4_5`, `harmony`, ChatML), content-hashed `~/.cache/tripi/packs/*.tpack` cache (`0.05-0.30 s` warm loads), and CIX P1 core-topology + CMA/RAM planner.

### 2. Direct-C `/dev/aipu` Zhouyi V3 NPU & Offline Compilers
- **Direct `/dev/aipu` Binary Replay (`libtripi_npu.so`, `tripi_dense27b.c`, `tripi_gemma4.c`):** Supports `TNPU0001` (MoE `q4m`), `TNPU0002` (3-Way Dense-27B `q4t` / `tern`), and `TNPU0003` (4-Complex Gemma-4 E2B `q4t` / `rco` / `q8`) via 2 ping-pong SMMU slots, `SYNC_TO_GM` on-chip GM SRAM preload, `AIPU_IOCTL_WAIT_STATUS | BUSY_POLL`, and custom [`visorcraft/sky1-zhouyi-v3-driver`](https://github.com/visorcraft/sky1-zhouyi-v3-driver) burst reads.
- **Pure-C Packers & Graph Builder (`build/tripi-pack-npu`, `build/tripi-build-tnpu`):** Byte-exact offline packers for MoE `q4m` (`MiniCPM5-15B-A2.5B`, `Qwen3.5-35B-A3B`, `Qwen4-35B-A3B`), Dense-27B (`dense-q4t`, `dense-tern`), and Gemma-4 E2B (`gemma4-q4t`, `gemma4-rco`, `gemma4-q8`).

### 3. Multi-Architecture ARMv9.2 NEON, Ternary 27B & Mali-G720 GPU Kernels
- **ARMv9.2 `USMMLA`/`SMMLA`/`BFMMLA` + Ternary `TQ1_0`/`PQ2_0` + `F16`:** Full coverage across Dense GQA, Standard MoE, Hybrid ShortConv, Pre-Attention ReLU MoE, Gated DeltaNet + Full-Attn MoE, Qwen4 (4-stream HC + streaming NVMe 3-gram PLE + QSA), 27B Dense (`Qwen3.8-27B`, `PrismML Bonsai 2.5 27B`, `Loyal AI Loyal 6GB` with lossless `explicit-post` Hadamard sign folding and NEON `vcvt_f32_f16` linear kernels), Gemma 4 E2B, `MXFP4`, `FP8`, and `MLA`.
- **Deterministic Small-M MoE Reduction & Quantized KV (`tripi_kv.inc`):** Disjoint per-assignment slot outputs eliminate thread-order nondeterminism (`1,000 -> 1` unique output hashes); `Q8_0`/`Q4_0` KV cuts 32K KV RAM by `46.9%-71.9%` while accelerating attention `1.30x-1.62x`.
- **Vulkan 1.4 Mali-G720 GPU + Linlon VPU Multimodal (`libtripi_vision.so`, `tripi_vpu.c`, `tripi_mm.c`):** Cooperative GPU LM heads for wide vocabularies, GPU ViT encoding, and hardware `/dev/video0` H.264/HEVC/MP4 DMA-BUF video decode integrated into `tripi-cli` and `tripi-server`.

### 4. Speculative Decoding, Continuous Batching & Out-of-Core NVMe Streaming
- **Pure-C Speculation Suite (`tripi_pld.c`, `tripi_drafter.c`, `tripi_safetensors.c`):** Native C loaders and lossless verification for Two-Level L1+L2 PLD, Native MTP, Hybrid PLD+MTP, DSpark, DFlash/DFlash2 (auto `k=7` on 27B dense, `k<=5` on MoE), Eagle3, opt-in SoloSpec LoRA (`--solospec`), and 8-core NEON batched stochastic verification (`0.097 ms @ B=2`, `0.173 ms @ B=4`).
- **Continuous Batching & OpenAI HTTP/1.1 + SSE Server (`tripi_scheduler.c`, `tripi_server.c`):** Multi-slot `B=1..8` batching with split-prefix caching, SSE backpressure control, Bearer auth, `<think>` splitting, and `/metrics`.
- **Tiered NVMe MoE Streaming (`build/tripi-pack-stream`, `tripi_stream.c`):** Expert-major `.tstream` packer + `io_uring` `O_DIRECT` A520 prefetch engine running `gpt-oss-120b` (`4.25 tg64`), `Qwen3.8-Flash-Next` (`7.45 tg64`), and `Qwen3-235B-A22B` inside 32 GB RAM.

### 5. Bounded-KV (`19.12 MiB` @ 1M+) & Cortex-A520 `MongrelDB v0.70.1` Recall
- **Zero-SQLite Persistent Recall (`tripi_recall.c`, `tripi_recall_plan.c`, `build/tripi-index`):** Sparse BM25, FM-Index exact substring, and HNSW semantic recall running on idle Cortex-A520 cores (`0.068 ms` FM-Index, `0.111 ms` Sparse BM25, `20/20` exact hits) plus `/v1/recall/{ingest,query,compress,range}` HTTP endpoints and recall-aware split prefix caching (`-39.84%` Turn-2 TTFT).
- **RULER 128K Verified:** At constant `19.12 MiB` resident FP16 KV on Gemma 4 E2B, lifts 10-task live RULER 128K from `0.0%` KV-only to **`90.0%` strict** retrieval-only (`100.0%` with opt-in stats) and achieves **`84.64%` Track B** (`97.27%` non-aggregation) / **`97.69%` Track C** across `1,300` fresh unseen samples on all 13 official NVIDIA/RULER tasks.

### 6. Full `v1.0.0` Board Qualification
- **15-Model / 43-Target Scoreboard (`bench/v1_pure_c_full_scoreboard.json`, `bench/bonsai25_vs_loyal6gb_scoreboard.json`):** `43/43` passed (`0` failures, `0` NPU fallbacks) at `2600 MHz`, including head-to-head PrismML Bonsai 2.5 27B vs Loyal AI Loyal 6GB (`25.45-25.57 pp512`, `9.00x` `llama.cpp`).
- **Automated Verification:** Clean `make clean && make -j8 all` (`0` compiler warnings), `make strict-test` (`24/24` PASS, `0` skipped, `0` failed), and `make sanitize` (ASan + UBSan clean).

---

## Shipped in `v1.0.1` - `v1.0.3` (`BOARD-VERIFIED`)

- **`v1.0.1` - `v1.0.2` (NPU Tooling, Prebuilt Bundles & Core Kernels):** Added prebuilt weight-free `TNPU0001` (MoE) and `TNPU0002` (Dense-27B) release assets, GGUF-direct Gemma-4 `.tnpu` graph compilation (`tripi-build-tnpu --mode gemma4` without `.npz`), Dense-27B `tscale` enforcement, GQA M=1 Flash-Decoding (`1.8x-3.3x` faster attention at 4K-8K), A520 linear recall vectorization (`3.2x-4.1x`), and zero-alloc warm decode verification.
- **`v1.0.3` (Serving, Streaming, Vision/Hash & Phase-Adaptive Threading):**
  - **Serving & Scheduler:** Mixed prefill/decode continuous batching, SSE lock/JSON cleanup, deterministic stochastic yield parity, and tamper-checked persistent session checkpoints (`0.46 MiB`, exact cold restore).
  - **NVMe Streaming:** Dual-priority `demand_q`/`prefetch_q` `io_uring` scheduler with queued-prefetch promotion, `eventfd + IORING_OP_POLL_ADD` wakeup, and fail-closed CRC/I/O cache unmapping (`gpt-oss-120b` `+2.5%` decode / `-9.4%` p99; `Qwen3.8-Flash-Next` `-15.6%` p99).
  - **Vision & Hashing:** Runtime-dispatched ARMv9 SHA2 crypto extensions (`8.7x-10.3x` faster SHA-256, `1,863 MiB/s`), parallel NEON vision quantization + clamping, fused RoPE + head-major KV packing, and Mali-G720 `F16`/`Q8_0` vision offload (`-19.6%` Qwen3.8-F16, `-18.9%` Bonsai-Q8_0 at `256x256`, higher `Q8_0` fidelity vs unquantized `F16`).
  - **Phase-Adaptive Threading, Qwen4 Split & Fused Top-K Logits:** Zero-overhead `tripi_v2_set_active_threads` (`7T` NPU prefill <-> `8T` CPU M=1 decode) recovers `cpu0` (2.6 GHz) for Dense-27B CPU decode (`+5.6%` Bonsai 2.5 `4.86 -> 5.13 tok/s`, `+7.8%` Loyal 6GB `4.62 -> 4.98 tok/s`, exact parity), `prefill_q4_hetero` honors `--split-e` (`+9.8%` Qwen4-35B-RCO prefill vs CPU at `split_e=64`), and fused parallel `Q8_0` top-k logits (`TRIPI_W2_FUSED_TOPK=1`) accelerate sampled Gemma-4 E2B decode `+10.2%` (`k=40`) to `+16.8%` (`k=256`) with exact seeded parity.
  - **Build Graph, Shared-Library ABI & Relocatable Packaging:** Object-file `-MMD -MP` build graph with optional `ccache`, `SONAME` (`libtripi_*.so.1`) + load-time `tripi_v2_check_abi()`, `-fvisibility=hidden` + explicit linker `--version-script` export maps (zero symbol preemption), 11 orphan shaders pruned, `$ORIGIN`-relative library/shader resolution + `make install`/`uninstall`, verified concurrent serving rules, and `33/33` strict-board tests + `16/16` ASan+UBSan sanitizer tests.

---

## Future Hardware-Dependent Opportunities (`v1.1+`)
1. **Full Multi-GB DeepSeek/Kimi MLA Checkpoints & Trained EAGLE-3 Drafters:** Kernel and manifest infrastructure is shipped and verified; end-to-end throughput tuning activates as compatible checkpoints are staged on Orange Pi 6 Plus.
2. **PanVK Driver Evolution:** Re-evaluate Mali-G720 Split-K GPU attention crossover on future Mesa `panvk` releases and larger `M >= 4` batched decode regimes.
3. **NPU Adaptive Verify Thresholds for Ternary 27B:** Auto-route `M <= 4` ternary MTP verify to 8x A720 `USMMLA` while keeping `M >= 8` prefill and DFlash2 on 3-Way Zhouyi V3 NPU for combined peak `pp512` (`25.4+ tok/s`) and peak `MTP` decode (`8.2+ tok/s`).
