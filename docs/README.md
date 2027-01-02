# TriPi Documentation Index

[README](../README.md) · [Quick Start](QUICKSTART.md) · [Benchmarks](BENCHMARKS.md) · [Model Guides (37 Models)](models/README.md)

Complete guide index for **TriPi™** (`v3.3.0`), a C11 and Vulkan SPIR-V 5-complex inference engine for **CIX P1 (Sky1 / CD8180)** systems.

## Benchmarks, Models & Telemetry

| Resource | What You Will Find |
| :--- | :--- |
| [Fleet Benchmarks (`37` models / `113` targets)](BENCHMARKS.md) | Verified CIX P1 `runs=3` scoreboards, paired ABBA/BAAB comparisons, live `--recall-eval`, and `llama.cpp` / Google LiteRT-LM reference comparisons. |
| [Per-Model Guides (`37` models)](models/README.md) | Per-model setup, NPU/NVMe preparation, verified speed/RAM trade-offs, and model-specific gotchas for every supported checkpoint. |
| [`bench/scoreboard.json`](../bench/scoreboard.json) | Machine-readable ARM64 JSON scoreboard covering all `37` models / `113` targets (`96` live `runs=3` — `86` `v2.0.0` + `10` refreshed `v2.1.0` — `+ 17` historical targets). |
| [`bench/ruler_128k_pure_c_live_v200.json`](../bench/ruler_128k_pure_c_live_v200.json) | Live `v2.0.0` Pure-C `Gemma 4 E2B` + Cortex-A520 `MongrelDB v0.70.4` RULER 128K evaluation (`0.44%` -> `77.19%` Track B / `89.47%` Track C). |
| [`bench/litert_lm_op6p_results.json`](../bench/litert_lm_op6p_results.json) | Apples-to-apples Google LiteRT-LM CPU/PanVK reference measurements on CIX P1 hardware. |

## Getting Started, Packaging & Hardware Setup

| Guide | What You Will Find |
| :--- | :--- |
| [Quick Start Guide](QUICKSTART.md) | Prerequisites, build/test commands (`make ci-host`, `make ci-crosscheck`, `make strict-test`), peak clocks (`perf_mode.sh`), `tripi-cli` & `tripi-server` examples, NPU/NVMe packing, repo indexing, and environment variables. |
| [CIX P1 (Sky1) OS, Driver & Hardware Setup](ORANGEPI6PLUS_SETUP.md) | Kernel/driver verification, mandatory board safety rules, udev permissions, CPU/GPU clock configuration, 12-core topology, and troubleshooting. |
| [Installation, C Consumer Packaging & Native Service](INSTALLATION.md) | Relocatable `pkg-config` and CMake imported targets, `make install`/`uninstall`, `.deb` & tarball packaging (`make deb`, `make package`), and non-`SIGKILL` `systemd` service configuration. |
| [ARM64 Container Packaging & Non-SIGKILL Safety](CONTAINERS.md) | Optional ARM64 container image (`packaging/Dockerfile.arm64`), Mesa/PanVK & `/dev/aipu` compatibility, PID 1 `SIGTERM` forwarder, GPU-free fallback, and orchestrator non-`SIGKILL` checklist. |
| [HuggingFace SafeTensors Conversion & Quantization](HF_CONVERSION_AND_QUANTIZE.md) | Zero-code-execution SafeTensors validation, direct HF-to-GGUF v3 conversion, `tripi-quantize` (`Q8_0`/`Q4_K`), importance-matrix calibration, and mixed-precision recipes. |

## Core Inference, Generation & Multimodal Serving

| Guide | What You Will Find |
| :--- | :--- |
| [Serving & Multimodal Inference](MULTIMODAL_AND_SERVING.md) | OpenAI `/v1/*`, Responses, Anthropic, Gemini, Ollama, continuous batching & tenant fairness, multi-model leases, split-prefix & async/cross-process checkpoints, auto-recall, stdio MCP, vision/VPU, LoRA, `/v1/detect`, privacy/retention, limits, and rollback. |
| [Generation Compatibility Matrix](COMPATIBILITY_MATRIX.md) | Authoritative surface (`tripi-cli`, C ABI v1.3, OpenAI, Ollama) and model-family capability matrix, parameter validation bounds, pre-header rejection rules, and canonical transform/mask ordering. |
| [Sampling Controls & Exact Log-Probabilities](SAMPLING_AND_LOGPROBS.md) | Authoritative head selection, `min_p`, `typical_p`, presence/frequency penalties, `logit_bias`, exact unit-temperature `logprobs`/`top_logprobs`, and extended samplers (DRY, XTC, Mirostat v2, sparse top-k, tentative speculative verify). |
| [Constrained Decoding (JSON Schema, GBNF & Regex)](CONSTRAINED_DECODING.md) | Bounded incremental recognizer for JSON Schema, GBNF, and anchored regex, UTF-8 boundary tracking, constrained tool arguments, and `"incomplete"` exhaustion reporting. |
| [Chat Templates & Bounded Jinja2 Dialect](TEMPLATES.md) | Built-in architecture templates, explicit `--template jinja` sandboxed `tripi-jinja-v1` interpreter, cache digest binding, multimodal checks, and `--jinja` compatibility deprecation. |
| [Request-Selected LoRA Serving](LORA_SERVING.md) | Universal runtime LoRA loading, bounded adapter registry (`--lora-registry`), authorized composition, fail-closed SHA-256 verification, cache invalidation, and per-family support rules. |
| [Image Conditioning, Edits & Variations](IMAGE_EDITS_AND_VARIATIONS.md) | Masked latent blending vs. trained inpainting capability matrix, EXIF orientation, streaming multipart parsing, `/v1/images/edits`, `/v1/images/variations`, and authenticated artifact URL delivery. |
| [Document Input (PDF) & Static Web UI](DOCUMENT_INPUT_AND_WEBUI.md) | Default-OFF pure-C11 bounded anti-zip-bomb PDF extractor (`csrc/tripi_pdf.{h,c}`), tenant-scoped chunking, non-executable provenance framing, and zero-XSS static Web UI (`webui/`). |
| [Audio (Whisper ASR & Kokoro TTS) & Short Video (Wan 2.1 T2V)](AUDIO_AND_VIDEO_PROTOTYPES.md) | Audio/video frontend contracts, fail-closed capability gates, unified LPDDR5 short-video memory budgeter, and Linlon VPU input-only guard backing live Pure-C [Whisper ASR](models/whisper.md), [Kokoro-82M `24 kHz` TTS](models/kokoro-82m.md), and [Wan 2.1 `1.3B` T2V](models/wan21-t2v-1.3b.md). |

## API Protocols, Transport, Security & Operations

| Guide | What You Will Find |
| :--- | :--- |
| [Ollama-Compatible HTTP API](OLLAMA_API.md) | `/api/*` endpoints, real `keep_alive` TTL residency & eviction, scoped auth, options mapping, embeddings, vision, tool calling, and `/api/chat` recall. |
| [Ollama Model Blobs, Manifests & Remote Hubs](OLLAMA_HUB_AND_BLOBS.md) | Admin-only content-addressed `/api/blobs/{digest}`, `/api/create`, `/api/copy`, `/api/delete` with live-lease `409` protection & ref-counted GC, and default-OFF remote `/api/pull` & `/api/push`. |
| [OpenAI Responses API & Continuation Store](RESPONSES_API.md) | Stateless `POST /v1/responses` ordered SSE & item lifecycles plus opt-in durable tenant-owned `previous_response_id` continuation store (`TRSP0001`, retention, privacy, and crash recovery). |
| [Protocol Adapters (Anthropic, Gemini & llama-server)](PROTOCOL_ADAPTERS.md) | Anthropic `/v1/messages` & `/v1/messages/count_tokens`, Gemini `/v1beta/models/*`, and llama-server `/props`, `/slots`, `/tokenize`, `/detokenize`, built-in FIM `/infill`, and context overflow policies. |
| [HTTP/1.0 & HTTP/1.1 Transport Guide](HTTP_TRANSPORT.md) | Strict incremental framing (`TriPiHttpConn`), pre-body authz, chunked request bodies, `Expect: 100-continue`, opt-in persistent `Keep-Alive`, and connection lifecycle/drain. |
| [Authentication, Authorization, CORS & Tenant Quotas](AUTH_AND_SECURITY.md) | Strict `--auth-config` JSON schema, constant-time SHA-256 key digests, inference/metrics/admin scopes, CORS controls, and shared per-tenant RPM/concurrency/token quotas. |
| [Native TLS & Optional gRPC Transport](TLS_AND_GRPC.md) | Runtime-loaded OpenSSL TLS 1.2/1.3 (`dlopen`, zero mandatory core dep), monotonic live certificate rotation, and optional authenticated gRPC gateway. |
| [Observability, Metrics & OTLP Tracing](OBSERVABILITY.md) | Single-observation request accounting, JSON `/metrics`, Prometheus `0.0.4` `/metrics/prometheus`, monotonic TTFT/queue/ITL histograms, bounded label cardinality, and opt-in async OTLP tracing. |
| [Authenticated Artifacts, `/v1/files`, `/v1/batches` & Media Fetch](FILES_BATCHES_AND_MEDIA_FETCH.md) | Streaming `O(1)`-RSS uploads, tenant-owned `/v1/files`, durable model-bound `/v1/batches`, and default-OFF SSRF/pixel-bomb-guarded remote media fetch. |
| [End-to-End Deployment Validation Runbook](DEPLOYMENT_VALIDATION.md) | Packaged two-model catalog validation harness (`scripts/run_deploy_validation.sh`), secret-redacted evidence bundles, non-`SIGKILL` teardown checks, and CIX P1 milestone template. |
| [Multi-Board Distributed Serving & Checkpoint Transfer](DISTRIBUTED_SERVING.md) | Authenticated multi-replica router (`tools/replica_router/router.py`), `TCXT0001` HMAC-authenticated checkpoint transfer manifest, and transfer-vs-recompute economics probe. |

## Long Context, Recall, Embeddings & KV Memory

| Guide | What You Will Find |
| :--- | :--- |
| [Long Context, Bounded KV & Persistent Recall](LONG_CONTEXT_AND_RECALL.md) | `19.12 MiB` bounded KV (`W=2048, S=64`), RULER 128K, Cortex-A520 `MongrelDB v0.72.2` (`v0.71.0+` C ABI) `TRM1` v2 recall, cost-aware recall arbiter, tenant/conversation isolation, off-path episodic archive & erasure, `MongrelKV v1.3.0` (`MKKV` / `MHSP v3`) provenance/probe/auto-route, cross-process prefix index, Hadamard KV, and KV-Page Scoring record. |
| [KV Precision Profiles & Per-Backend Batching](KV_PRECISION_AND_BATCHING.md) | Request-selectable KV precision/context profiles & checkpoint layout identity, plus per-backend continuous batching for streamed MoE, LoopRes, FLUNG, and multimodal prefill. |
| [Min-Max KV-Page Scoring & Paged CPU Decode Selection](KV_PAGE_SCORING.md) | Closed experiment record: FP32 KV-page min-max heuristic scorer, `12K–16K` quality findings, default-off `TRIPI_KV_PAGE_MODE`, and why long context remains on bounded-KV + MongrelDB recall. |
| [Embeddings & Bidirectional Encoders](EMBEDDINGS_AND_ENCODERS.md) | Checked explicit static embedding role, contextual embedding runtime with hidden-state sentinel verification, and true bidirectional BERT/XLM-R encoder. |
| [Embedding Batching, Reranking & Recall Migration](RERANK_AND_RECALL_MIGRATION.md) | Embedding micro-batching & co-residency admission, cross-encoder `/v1/rerank` & `/rerank`, and atomic side-by-side recall vector migration with rollback. |

## Performance, Speculation & NVMe Streaming

| Guide | What You Will Find |
| :--- | :--- |
| [Speculative Decoding & SoloSpec](SPECULATIVE_DECODING.md) | Two-Level PLD, Auto-MTP, DFlash2 (`B=16`), DSpark, Eagle3, SoloSpec, measured auto-gate, adaptive-`k` with `TriPiSpecEconPrior`, and MoE verify masking/pruning. |
| [Speculative Prefill Economics & Cost Attribution](SPECULATIVE_PREFILL.md) | Gemma-4 E2B speculative prefill overhead attribution, break-even output-length policy, drafter-state reuse safety, and `scripts/run_gemma4_spec_prefill_probe.sh`. |
| [Performance Tuning, Speculation Economics & Local Adaptation](PERFORMANCE_TUNING.md) | Single-stream bottleneck profiling (`scripts/run_t2_bottleneck_probe.sh`), 7-method speculation study, offline frozen-backbone LoRA trainer (`tripi-lora-train`), and consented utility study. |
| [Out-of-Core NVMe MoE Streaming](NVME_STREAMING.md) | `.tstream` packing, Cortex-A520 `io_uring + O_DIRECT` streaming, cost-aware admission/prewarm, completion-driven waves, and 120B–235B benchmarks on 32 GB RAM. |

## Architecture, ABI, Testing & Engineering Record

| Guide | What You Will Find |
| :--- | :--- |
| [Architecture & Silicon Characterization](ARCHITECTURE.md) | CIX P1 5-complex hardware topology, Zhouyi V3 NPU / Mali-G720 / Cortex-A720 / Cortex-A520 / Linlon VPU execution, shared-library ABI/packaging, and multi-instance serving rules. |
| [Engine Isolation, Device Ownership & Teardown](ENGINE_ISOLATION.md) | Complete TLS/global state inventory, pre-attach device lease enforcement (`csrc/tripi_device_lease.{h,c}`), architecture layout validation, model catalog/leases, and timeout quarantine matrix. |
| [C ABI Contract & Evolution Policy](C_ABI.md) | Frozen v1.0 LP64 layouts, `sizeof(TriPiStreamStats) == 312`, explicit `libtripi_engine.map` hygiene (`25` public symbols), v1.1 sized options, v1.2 tokenizer wrappers, and v1.3 sampler/logprob options. |
| [Python Binding & Wheel Packaging](PYTHON.md) | Zero-dependency `ctypes` binding (`bindings/python`), `make wheel` PEP 427 packaging, `libtripi_engine.so.1` discovery, ABI negotiation, and C-parity layout verification. |
| [CI, Testing & CIX P1 Hardware Gate](CI_AND_TESTING.md) | 98-entry portable host manifest (`make ci-host`), 12 fuzz corpora, 170-TU AArch64 cross-check (`make ci-crosscheck`), 33 SPIR-V shaders, CI gate self-tests (`make test-ci-gates`), safe board teardown, configuration precedence, and hardware gate record template. |
| [Release History & Roadmap](ROADMAP.md) | Complete `v1.0.0`–`v2.0.0` engineering record, delivered milestones, and hardware qualification gates. |
| [Changelog](../CHANGELOG.md) | Version-by-version release notes including `v2.1.0` / `v2.0.2` / `v2.0.1` throughput and hardening releases and the `v2.0.0` release summary. |
| [Contributing](../CONTRIBUTING.md) · [Agent Guide](../AGENTS.md) · [Security](../SECURITY.md) | Contributor standards, 98-entry portable host manifest, CIX P1 hardware gate, ABI invariants, and security/hardware safety policy. |

## Archived Research Audits & Field Reports

| Report | Scope & Status |
| :--- | :--- |
| [External Research Audits: SGF & SoloSpec](RESEARCH_SGF_AND_SOLOSPEC.md) | Deep design evaluation of Semantic Gravity Fields (SGF) and NVIDIA SoloSpec on CIX P1. |
| [Binary Duplication Audit](R2_DUPLICATION_AUDIT.md) | Archived `.inc` symbol duplication measurement (`5954300`) that guided shared-library deduplication and `LTO=1`. |
| [CIX Sky1 ACPI Field Test Report](SKY1_ACPI_TEST_REPORT.md) | Archived Dec 2026 CIX Sky1 (`acpi=force`, kernel `7.4.0-rc7`) field report with resolution status note for `v1.0.1+`. |
