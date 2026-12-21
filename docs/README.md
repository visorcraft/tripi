# TriPi Documentation Index

[TriPi Documentation](../README.md)

Complete guide index for **TriPi** (`v1.13.0`), a C11 and Vulkan SPIR-V 5-complex inference engine for **CIX P1 (Sky1 / CD8180)** systems.

## Getting Started & Hardware Setup

| Guide | What You Will Find |
| :--- | :--- |
| [Quick Start Guide](QUICKSTART.md) | Prerequisites, build/test commands, peak clocks (`perf_mode.sh`), `tripi-cli` & `tripi-server` examples, NPU/NVMe packing, repo indexing, `pi-swarm`, and environment variables. |
| [CIX P1 (Sky1) OS, Driver & Hardware Setup](ORANGEPI6PLUS_SETUP.md) | Kernel/driver verification, mandatory board safety rules, udev permissions, CPU/GPU clock configuration, 12-core topology, and troubleshooting. |
| [Model Guides Catalog (31 Models)](models/README.md) | Per-model setup, NPU/NVMe prep, verified [`bench/scoreboard.json`](../bench/scoreboard.json) speed/RAM trade-offs, and gotchas for all 31 supported models. |

## Serving, Recall & Inference Features

| Guide | What You Will Find |
| :--- | :--- |
| [Serving & Multimodal Inference](MULTIMODAL_AND_SERVING.md) | OpenAI `/v1/*` HTTP/SSE server, continuous batching, split-prefix & async disk checkpoints, auto-recall, stdio MCP (`scripts/tripi_recall_mcp.py`), vision/VPU, universal `--lora`, `/v1/detect`, and quantized KV. |
| [Ollama-Compatible HTTP API](OLLAMA_API.md) | `/api/*` endpoints (`/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/generate`, `/api/chat`, `/api/embed`), options mapping, vision, tool calling, and `/api/chat` recall. |
| [Long Context, Bounded KV & Persistent Recall](LONG_CONTEXT_AND_RECALL.md) | `19.12 MiB` bounded KV (`W=2048, S=64`), RULER 128K evaluation, Cortex-A520 `MongrelDB v0.70.4` `TRM1` v2 incremental recall, auto-recall, MCP, and `tripi_kv_hadamard`. |
| [Speculative Decoding & SoloSpec](SPECULATIVE_DECODING.md) | Two-Level PLD, Auto-MTP, DFlash2, DSpark, Eagle3, SoloSpec, W1 auto-gate, adaptive-`k` with `TriPiSpecEconPrior`, and MoE verify masking/pruning. |
| [Out-of-Core NVMe MoE Streaming](NVME_STREAMING.md) | `.tstream` packing, Cortex-A520 `io_uring + O_DIRECT` streaming, W10 admission/prewarm, completion-driven waves, and 120B–235B benchmarks on 32 GB RAM. |

## Architecture, Benchmarks & Engineering Record

| Guide | What You Will Find |
| :--- | :--- |
| [Architecture & Silicon Characterization](ARCHITECTURE.md) | CIX P1 5-complex hardware topology, Zhouyi V3 NPU / Mali-G720 / Cortex-A720 / Cortex-A520 / Linlon VPU execution, shared-library ABI/packaging, and multi-instance serving rules. |
| [Benchmarks](BENCHMARKS.md) | Verified 31-model / 96-target CIX P1 scoreboards, paired ABBA/BAAB comparisons, live `--recall-eval`, and `llama.cpp` / LiteRT-LM reference comparisons. |
| [Release History & Roadmap](ROADMAP.md) | Complete `v1.0.0`–`v1.13.0` engineering record and `v1.14+` hardware-dependent roadmap. |
| [Changelog](../CHANGELOG.md) | Version-by-version release notes. |
| [Contributing](../CONTRIBUTING.md) · [Agent Guide](../AGENTS.md) · [Security](../SECURITY.md) | Contributor standards, 22 host sanitizer/TSan suites, CIX P1 hardware gate, ABI invariants, and security/hardware safety policy. |

## Archived Research Audits & Field Reports

| Report | Scope & Status |
| :--- | :--- |
| [External Research Audits: SGF & SoloSpec](RESEARCH_SGF_AND_SOLOSPEC.md) | Deep design evaluation of Semantic Gravity Fields (SGF) and NVIDIA SoloSpec on CIX P1. |
| [R2 Binary Duplication Audit](R2_DUPLICATION_AUDIT.md) | Archived step-0 `.inc` symbol duplication measurement (`5954300`) that guided `R2`/`R3` (`LTO=1`). |
| [CIX Sky1 ACPI Field Test Report](SKY1_ACPI_TEST_REPORT.md) | Archived Dec 2026 Orion O6N (`acpi=force`, kernel `7.4.0-rc7`) field report with resolution status note for `v1.0.1+`. |
