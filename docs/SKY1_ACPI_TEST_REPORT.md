# Test report: TriPi and the Zhouyi V3 driver on a CIX Sky1 board booted with ACPI

[TriPi documentation](../README.md) · [Docs Index](README.md)

> **Archived Field Report (2026-12-16, TriPi `ae398ba`):** The MoE NPU questions raised below (`tripi-build-tnpu --mode moe`, prebuilt weight-free `.tnpu` release bundles, and clear `stderr` diagnostics when `tripi_npu_validate_dir()` fails) were resolved in `v1.0.1+`; see [Quick Start](QUICKSTART.md#zhouyi-v3-npu-weight-packs--tnpu-bundles).

Results from testing TriPi and `sky1-zhouyi-v3-driver` on an Orion O6N (CIX Sky1, 12 cores) running a mainline-based 7.4.0-rc7 kernel booted with `acpi=force` (not the 6.19 device-tree setup the docs assume). Everything below was measured on one board on 2026-12-16 with TriPi at `ae398ba`. Numbers are medians; run counts are given.

## Summary

| Area | Result |
|---|---|
| TriPi build on aarch64 Debian userland | Builds and runs (CPU and GPU paths) |
| Driver on 7.3.9 and 7.4.0-rc7 | Needs one API rename to compile (see below) |
| Driver probe under ACPI (`CIXH4000`) | Probes, `zhouyi-v3`, 3 cores, `/dev/aipu` appears |
| Driver with the vendor userspace (NPU embeddings) | Same speed as the vendor driver (within 3%) |
| `dmabuf_ct_probe`, test 1 (AIPU buffer into Vulkan) | Passes, bit-exact (`mismatches_raw=0`) |
| `dmabuf_ct_probe`, test 2 (Vulkan export into AIPU) | `vkGetMemoryFdKHR` returns `fd=-1` |
| Live `rmmod` / `insmod` of the module | Kernel oopsed twice (see below) |
| `tripi-cli --npu-cache` on a Qwen3.5-35B-A3B Q4_K_S pack | Pack builds; decode never opens `/dev/aipu`, so it ran on CPU |

## Driver

- **Kernel API rename.** On 7.3.9 and 7.4.0-rc7 the build fails on `zap_vma_ptes`. Using `zap_special_vma_range` in a local copy compiles cleanly. We can send this as a small patch to the driver repo if you want it.
- **ACPI boot.** The module probes the `CIXH4000` device, reports `zhouyi-v3` with 3 cores and uses firmware-managed clocks. With the driver loaded at boot, the vendor userspace ran bge-small and bge-m3 NPU graphs normally.
- **Speed vs the vendor driver**, vendor userspace, 200 timed runs each, same boot conditions, one boot per driver:

  | Model | Vendor driver | zv3 driver |
  |---|---|---|
  | bge-small-zh, seq 256, batch 1 | 14.1 ms | 13.7 ms |
  | bge-m3, seq 128, batch 1 | 131.5 ms | 129.7 ms |
  | bge-m3, seq 128, batch 8 | 86.2 ms/text | 86.7 ms/text |

  This path does not use the zero-copy ioctls, so a tie is expected.
- **Module reload is not reliable here.** Unloading the module and loading the other driver in its place (and back) oopsed the kernel twice with a paging fault on a pointer into freed device-name data. No trace was captured. Loading once at boot worked every time. We would suggest `reload_npu_driver.sh` carry a note for ACPI boots, and we can help narrow the unload path if useful.

## TriPi

- CPU decode, Qwen3.5-35B-A3B Q4_K_S: about 7 tok/s (6.8 to 7.6 across 3 to 6 runs). Prefill about 12 tok/s.
- GPU head (`--gpu-head-frac` 0.25, 0.5, 1.0): no statistically meaningful change over CPU.
- `tripi-pack-npu --mode moe-q4m` on that model: 10.3 GB in 578 s with 8 threads.
- `tripi-cli --npu-cache <pack>` produced the same output as `--no-npu` with identical speed and memory. In `/proc/<pid>/fd` the process never held `/dev/aipu`, with or without `--eager-npu`, `--npu-force`, `TRIPI_NPU_POLL`, `TRIPI_NPU_WAIT_STATUS`, `TRIPI_NPU_BUSY_POLL`, and with the flag set from the QUICKSTART example. A first run without those flags was extremely slow (0.23 tok/s) and we could not reproduce it.

**Likely cause (from reading the source, not yet re-run to confirm):** `want_npu` in `tripi_engine_c.c` calls `tripi_npu_validate_dir()`, which requires `<npu-cache>/tripi_moe.tnpu` (the TNPU0001 graph bundle) next to the `L*_{gate,up,down}.bin` weights. `tripi-pack-npu --mode moe-q4m` only writes the weight files, and `tripi-build-tnpu` only has `dense27b` and `gemma4` modes, so nothing in the repo produces `tripi_moe.tnpu`. When it is missing, `validate_dir` fills `verr` with `bundle not found: ...`, but the engine never prints `verr`, so the NPU is skipped without any message.

**Questions and suggestions:**
1. How is `tripi_moe.tnpu` meant to be produced for the MoE path? The docs say the Python and TinyGrad flow was removed. Is there a builder we can run, or a prebuilt bundle?
2. Print `verr` (or a one-line "NPU disabled: <reason>") when `tripi_npu_validate_dir()` fails. We can send that as a small patch.
3. Add `tripi_moe.tnpu` to the QUICKSTART steps for MoE packs.

## Embedding workloads (proposal)

TriPi has no encoder path, so it cannot serve BERT or XLM-R embedding models such as bge-m3. We can contribute one if you want it: a bidirectional encoder forward pass over the existing GGUF loader and CPU kernels, plus `/v1/embeddings` in `tripi-server`.

For reference, bge-m3 (Q8_0 GGUF) at about 128 tokens per text on the same board:

| Path | Per text |
|---|---|
| llama.cpp CPU, 4 threads | 289 ms |
| llama.cpp CPU, 8 threads | 192 ms (667 tok/s prompt processing) |
| NPU via the vendor runtime, batch 1 | 130 ms |
| NPU via the vendor runtime, batch 8 | 87 ms |

An encoder in TriPi would need to beat roughly 667 tok/s on the CPU to be worth having. Questions: do you want this in-tree, and should it be a new `tripi_embed.c` or part of the existing engine?

## Environment

Kernel `7.4.0-rc7` with the vendor Sky1 patch set, `acpi=force`, Mali kbase GPU driver, 12 CPU cores. TriPi built with headers from `libvulkan-dev`. Screensaver and background jobs were disabled for the timed runs.
