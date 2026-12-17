# Orange Pi 6 Plus (CIX P1 / Sky1) OS, Driver & Hardware Setup Guide

This guide documents **every OS, kernel, driver, permission, governor, IOVA, and safety fix** discovered while building `TriPi` (`v1.2.0`) on the Orange Pi 6 Plus (CIX P1 / CD8180 Sky1 SoC). Following these steps ensures your board reproduces our exact **`811.4 tok/s` (`256t`) / `743.4 tok/s` (`pp512`) Gemma 4 E2B prefill**, **`79-100 tok/s` speculative decode**, **`19.12 MiB` Bounded-KV `32K->1M+` (`452 tok/s` PF / `45.8 tok/s` spec)**, **`28.52 tok/s` continuous-batched Qwen4-35B-A3B (`47.49 s` Weschera two-agent)**, **`Q8_0` 48-layer KV cache (`-46.9%` RAM, `1.30x-1.62x` faster)**, and **27B Dense Three-Phase Hetero + LoopRes 96L + 4-Accel VPU/GPU Vision** safely and reliably.

---

## 1. Hardware & Reference Software Stack

| Component | Tested Reference Configuration |
| :--- | :--- |
| **Board / SoC** | Orange Pi 6 Plus (CIX P1 / CD8180 Sky1), 32-64 GB LPDDR5-6400 |
| **CPU Topology** | 12-core Armv9.2-A (`fp16`, `i8mm`, `dotprod`, `sve2`): `cpu0` (A720 @ 2.6 GHz, NPU IRQ/host), `cpu1` (A520 @ 1.8 GHz, dedicated Vulkan submit+poll helper), `cpu2..4` (3× A520 @ 1.8 GHz), `cpu5..8` (4× A720 @ 2.2–2.3 GHz), `cpu9..11` (3× A720 @ 2.5–2.6 GHz) |
| **NPU** | Arm China Zhouyi V3 / X2 (`14260000.aipu`), 3 cores × 4 TECs = 12 TECs, `1.2 GHz` sysclk, `750 MHz` memclk, `4 MiB` shared GM SRAM (`gm0_size = 4194304`), `arm-smmu-v3` (4× 4 GiB ASID windows) |
| **GPU** | Arm Mali-G720 Immortalis MC10 (`15000000.gpu`), 10 cores @ up to `1000 MHz` |
| **VPU** | Arm Linlon VPU (`/dev/video0` `amvx`), H.264/HEVC → 3-plane `RGBM` DMA-BUF (`0.32 ms` warm frame) |
| **Linux Kernel** | `6.19.0-sky1-latest.r5` DT boot (`acpi=off`) with custom [`visorcraft/sky1-zhouyi-v3-driver`](https://github.com/visorcraft/sky1-zhouyi-v3-driver) `aipu.ko` (`WAIT_STATUS`, `BUSY_POLL`, `MT_NORMAL_NC`, 6.19 DMA-BUF `_unlocked()`) and mainline `panthor` DRM driver |
| **Vulkan / GPU Userspace** | Mesa `26.2.7+` (`panvk` Vulkan 1.3/1.4 compute with `VK_KHR_shader_integer_dot_product` & `VK_EXT_external_memory_dma_buf`) |
| **Compiler** | `gcc` with `-O3 -mcpu=cortex-a720+fp16+i8mm+dotprod` + `glslc` (shaderc) targeting `vulkan1.3` |

> **Note on NPU Firmware:** Unlike Zhouyi V1/V2, the Zhouyi V3/X2 NPU on CIX Sky1 does **not** require an external firmware blob for LLM execution: compiled TEC machine code is dispatched directly via TCB chains through `/dev/aipu`.

### Verifying Your Kernel, NPU, and GPU Stack

```bash
uname -r                                  # Expect 6.19.0-sky1-latest.r5 or newer
ls -la /dev/aipu /dev/dri/renderD128      # Both devices must exist and be accessible
lsmod | grep -E "aipu|panthor"            # Confirm zero-copy aipu + panthor loaded
grep -i aipu /proc/interrupts             # Confirm aipu IRQ line is registered
vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo"
```

Ensure you are running the **zero-copy Sky1 `aipu.ko` driver** (`sky1-zhouyi-v3-driver` supporting `WBUF`/`SLOT` ioctls, 2 MiB SMMU superpages, cached RO weight `mmap`, and 6.19 `dma_buf` `exec_id` ABI). If building from source on mainline `6.19` Device Tree (`acpi=off`), apply our included DT port patch and load safely:

```bash
# Inside your sky1-zhouyi-v3-driver checkout:
git apply /path/to/tripi/driver/sky1-zhouyi-6.19-dt.patch
make -j8
# Safely unload stock armchina_npu and load zero-copy aipu.ko (reversible across reboot):
/path/to/tripi/driver/reload_npu_driver.sh ./aipu.ko
```

---

## 2. CRITICAL Board Safety Rules (Read Before Running Anything!)

Two **hardware/kernel lockup hazards** exist on Sky1 Linux. Follow these rules strictly:

1. **NEVER write to Zhouyi NPU devfreq sysfs** (e.g., `/sys/class/devfreq/*aipu*` or `14260000.aipu/devfreq`):
   - Writing frequency/governor knobs to the NPU devfreq node can trigger an SCMI fault or hang the SoC. Firmware boots the NPU at full speed (`1.2 GHz` sysclk / `750 MHz` memclk) automatically.
2. **NEVER `SIGKILL` (`kill -9`) a process actively using the Mali-G720 GPU (`panvk` / `panthor`)**:
   - Force-killing a process mid-Vulkan submission can wedge the Panthor MCU scheduler until reboot. Always stop inference/server processes gracefully with `SIGINT` (`Ctrl+C`) or `SIGTERM`.

---

## 3. OS-Specific Fixes Required to Match Our Benchmark Numbers

### Fix A: `/dev/cpu_dma_latency` Permissions (Eliminates `+63 µs/job` Wakeup Penalty!)

On stock Armbian/Orange Pi Linux, `/dev/cpu_dma_latency` is `0600 root:root`. Non-root processes fail to hold `0 µs` PM QoS latency, causing `cpu0` and idle A720 workers to drop into `cpu-sleep-1` (`110 µs` wakeup) during `/dev/aipu` `poll()` waits.

- **Without this fix:** `TRIPI_NPU_POLL=1` loses `~63 µs/job` (`~2–3 tok/s`), while busy-spinning burns a full Cortex-A720 issuing `~133,000 QUERY_STATUS ioctls/sec` (`50,870` ioctls per 64t prefill).
- **With this fix + `TRIPI_NPU_POLL=1`:** `QUERY_STATUS` ioctls drop **`1,956×`** (`50,870 → 26`) with **zero latency penalty**!

**Permanent reboot-safe udev rule (recommended):**
```bash
echo 'KERNEL=="cpu_dma_latency", MODE="0666"' | sudo tee /etc/udev/rules.d/99-cpu-dma-latency.rules
sudo udevadm control --reload-rules && sudo udevadm trigger /dev/cpu_dma_latency
ls -l /dev/cpu_dma_latency   # Verify: crw-rw-rw-
```
*(Also toggled automatically by `./scripts/perf_mode.sh on` / `off`.)*

---

### Fix B: `/dev/aipu` and `/dev/dri/renderD128` Non-Root Device Access

```bash
sudo usermod -aG video,render "$USER"
echo 'KERNEL=="aipu", GROUP="render", MODE="0660"' | sudo tee /etc/udev/rules.d/99-zhouyi-aipu.rules
sudo udevadm control --reload-rules && sudo udevadm trigger /dev/aipu
```
Log out and back in for group membership to take effect.

---

### Fix C: CPU Boost (`+33%` Clocks) & Mali-G720 `1000 MHz` Lock (`./scripts/perf_mode.sh`)

Stock Linux boots with `/sys/devices/system/cpu/cpufreq/boost = 0` (capping A720s at `1.6–1.9 GHz` instead of `2.2–2.6 GHz`) and Panthor `simple_ondemand` dropping Mali-G720 to **`72 MHz`** (`14×` downclock!) between short compute bursts.

Before benchmarking or serving:
```bash
./scripts/perf_mode.sh on
```
This safely configures:
- `cpufreq/boost = 1` + `performance` governor on `policy0, policy5, policy7, policy9` (`2.6 / 2.5 / 2.3 / 2.2 GHz` across all 8 A720s).
- Mali-G720 `15000000.gpu/min_freq = 1000000000` (`1.0 GHz` lock).
- `/dev/cpu_dma_latency` mode `0666`.
- **Never** touches Zhouyi NPU devfreq sysfs.

Restore power-saving defaults afterward:
```bash
./scripts/perf_mode.sh off
```

Check active clocks and thermals at any time:
```bash
./scripts/perf_mode.sh status
paste <(cat /sys/class/thermal/thermal_zone*/type) <(cat /sys/class/thermal/thermal_zone*/temp)
```
> **Cooling note:** Ensure active heatsink/fan cooling is installed, because sustained `2.6 GHz` A720 + `1.2 GHz` NPU + `1.0 GHz` Mali-G720 heterogeneous load will thermally throttle without active airflow.

---

### Fix D: Heterogeneous 12-Core Topology & Profitable Cortex-A520 (`cpu1`) Role

- `cpu0` (`2.6 GHz` A720): Host orchestrator + `/dev/aipu` IRQ/submit thread.
- `cpu9,10,11,5,6,7,8` (`7×` A720): Clock-weighted ARMv9.2 `USMMLA` worker pool (`TRIPI_CPUS=9,10,11,5,6,7,8`) with lock-free atomic work-stealing on activation prep (`TRIPI_A520_PREP=1`, default).
- `cpu1` (`1.8 GHz` A520): Dedicated futex-sleeping Vulkan submit + coherent flag-poll helper (`TRIPI_A520_VULKAN=1`, default). Frees fastest A720 Worker 0 (`cpu9`) from 70× PanVK driver submits (`-4.68 ms` on `M=48`, `0.00%` idle CPU).
- `cpu2..4` (`3× 1.8 GHz` A520): Dedicated persistent long-context recall workers (`csrc/tripi_recall.c`, `csrc/tripi_recall_plan.c`) running native **MongrelDB `v0.70.1` C ABI** (`libmongreldb.so` + `libtripi_recall.so`, zero SQLite) with Global Index v8 lazy `SparseIndex`/`FmIndex`, size-tiered wide append-only checkpoints, LZ4 `.sr` checkpoints, and `history_retention_epochs=0` WAL pruning (`_wal/` = `62 B`, zero contention against NPU/GPU/A720 inference). Place `libmongreldb.so` under `vendor/mongreldb/mongreldb-native/lib/` or point `TRIPI_MONGRELDB_LIB` to it.
- **Do NOT add `cpu0` or `cpu1..4` to the symmetric `TRIPI_CPUS` GEMM worker pool**: A520 SIMD pipelines stall the barrier on every GEMM step.

---

### Fix E: Mainline `panthor`/`panvk` vs Proprietary `libmali`

- **Do NOT install proprietary `libmali` OpenCL blobs** if running `TriPi CIX P1 Engine`. Mainline `panthor` + Mesa `26.2.7+` `panvk` gives Vulkan 1.3/1.4 compute (`2,149 GOPS` INT8 `dotPacked4x8EXT`, zero-copy `HOST_COHERENT` @ `46.8 GB/s`, `16.1 µs` submit, verified bi-directional `/dev/aipu ↔ PanVK` `dma-buf`) while coexisting cleanly with mainline `6.19` and `aipu.ko`.
- **Empirical Hardware Crossover (auto-configured by `TriPi CIX P1 Engine`):**
  - `M = 24 / 48` prefill & `M = 12` / chunked `B = 24 / 48` LM head: **3-way NPU + 7× A720 + Mali-G720 (+ A520 submit)** (`756 tok/s` @ 256t, `1,018.6 tok/s` KV48, `242.7 agg tok/s` `B=48`).
  - `M <= 8` decode: **2-way NPU + 7× A720** saturates `99.3%` of the LPDDR5 decode roofline (`47.7 GB/s`), leaving Mali-G720 + `cpu1..4` free for concurrent background workloads (`141.5%` verified dual-tenant SoC utilization).

---

### Fix F: 32K–1M+ Long-Context Bounded-KV (`19.12 MiB` Default), ASID_0 IOVA Fit & `TinyJit` 2× Warmup

1. **Bounded-KV Default (`19.12 MiB` = `W_global=2048, S=64`):** For long-context sessions (`>4K` up to `1,048,576+` tokens) on Gemma 4 E2B, set `TRIPI_GLOBAL_KV_WINDOW=2048` and `TRIPI_GLOBAL_KV_SINKS=64` (caps resident FP16 KV to `6.75 MiB` local SWA + `12.38 MiB` global ring = **`19.12 MiB`** vs `204.75 MiB` @ 32K / `6.15 GiB` @ 1M). Our 11-point isolated gamut sweep ([`bench/bounded_kv_gamut_results.json`](../bench/bounded_kv_gamut_results.json), detailed in [`ARCHITECTURE.md`](ARCHITECTURE.md#47-bounded-kv-design--why-1912-mib-w_global2048-s64-is-the-exact-default)) proved `19.12 MiB` is the exact Pareto knee: dropping below `2048` spikes `ΔPPL` by `13.6×` (`+13.4% → +182.4%`), while going above `2048` rapidly slows NPU verify (`452 → 246 tok/s` PF, `45.8 → 30.1 tok/s` spec at `55.12 MiB` / `W=8192`). Use `TRIPI_GLOBAL_KV_WINDOW=8192` (`55.12 MiB`) only if you specifically want `KL < 0.30` without retrieval.
2. **Unbounded 32K ASID_0 IOVA Budget:** The `armchina` SMMUv3 ASID_0 window is finite. Warming `[1, 4, 8, 12, 48]` (omitting redundant `M=24`) and warming only `M=48` for KV-only graphs frees **`>160 MB` of ASID_0 IOVA** AND cuts server startup by **`-8.2 s`** (`52.8 → 44.6 s`) while letting `q4t-hgsq0` (`1.18 GB`) + full `32,768t` unbounded lossless **FP16 KV** (`204.75 MiB`) fit cleanly.
3. **Optional `--kv-int8` (`TRIPI_KV_INT8=1`):** Cuts unbounded `32K` KV cache from `204.75 MiB` (FP16) / `417 MiB` (FP32) down to **`111 MB`** (`3.76×` compression, `4/4` exact `tok0` parity up to `32,768t`), useful when running larger caches (`RCO-v5`/`Q8_0`) unbounded at very long context. Default lossless FP16 KV stays `12–24%` faster on speed.
4. **`TinyJit` 2× Warmup:** `TinyJit` captures a graph on its **2nd** invocation. `tripi.cli` and `tripi.server` automatically warm KV-only graphs **twice** (`warmup_kv_only_graphs`) so the very first user request has **zero** mid-turn capture spike (`0.350 s` 1st vs `0.346 s` steady).

---

### Fix G: Built-In Zhouyi V3 & C/NEON Runtime Defaults (Automatic)

| Optimization | Env Var (Default) | Measured Impact |
| :--- | :--- | :--- |
| **Custom `aipu.ko` Wait-Status + Busy-Poll** | `TRIPI_NPU_WAIT_STATUS=1`, `TRIPI_NPU_BUSY_POLL=1` | Eliminates `poll()` + `QUERY_STATUS` double-syscall overhead (`811.4` @ `256t`, `742.5` @ `pp512`) |
| **Intermediate TCB IRQ Suppression** | `TRIPI_TCB_INTER_IRQ_MASK=0x11c` | **557× fewer IRQs** (`28,427 → 51` / 64t) |
| **Persistent `/dev/aipu` `fd-poll`** | `TRIPI_NPU_POLL=1` | **1,956× fewer ioctls** (`50,870 → 26`, requires Fix A) |
| **Bounded Global KV (`19.12 MiB` @ 1M+)** | `TRIPI_GLOBAL_KV_WINDOW=2048`, `TRIPI_GLOBAL_KV_SINKS=64` | **`3.37×` 32K prefill (`452.2 tok/s`), `3.42×` spec (`45.78 tok/s`), `321×` smaller KV @ 1M, `7/7` w/ MongrelDB** |
| **KV-Shared Layer Elimination (`L0..13+L14(K)`)** | `TRIPI_KV_ONLY_PREFILL=1`, `TRIPI_KV_STOP_LAST=1` | **`2.8×–3.1×` faster prefill** (`1,018.6 tok/s` KV48, `16/16` exact) |
| **Fast-Hist + Alternating 2-Buffer NPU Attention** | `TRIPI_ATTN_FAST_HIST=1`, `TRIPI_ATTN_ALT_KV=4` | **`+44.8%` `M=8` @ 8K** (`199 → 138 ms`), **`+30.1%` @ 4K**, `+7.4%` prefill |
| **0-Spill Cross-Column `M=8×N=4` USMMLA** | `TRIPI_M48_FUSED8=1`, `TRIPI_M12_FUSED8=1`, `TRIPI_Q4G32_FUSED8=1`, `TRIPI_QBLK_SMALL=32` | `-10.8%` `M=48` CPU comp (`q4t`), `-3.23 ms` `M=48` (`RCO-v5`), `811.4 tok/s` @ 256t |
| **Zero-Buffer FP16-Max + Dynamic Work-Stealing Prep** | `TRIPI_FAST_PREP=1`, `TRIPI_A520_PREP=1` | `-2.1 ms` `M=48` `copy_ms` (`10.2 → 7.97 ms`) |
| **Dedicated Cortex-A520 (`cpu1`) Vulkan Helper** | `TRIPI_A520_VULKAN=1` | `-4.68 ms` `M=48` (`0.00%` idle CPU) |
| **Zero-Copy 64B-Aligned `mmap` Weight Cache** | `TRIPI_PACK_CACHE=1` | Warm CPU/DSpark load `~5 s → 0.40 s` (`tripi_packed/` inside model dir) |

---

## 4. Build Dependencies, Model Packing & Reproduction

```bash
sudo apt update && sudo apt install -y \
  build-essential gcc make pkg-config \
  libvulkan-dev vulkan-tools glslc liburing-dev

cd /path/to/tripi
make clean && make -j8
```

TriPi is 100% Pure-C11 + Vulkan SPIR-V with **zero Python runtime or build dependencies**. All inference (`build/tripi-cli`), OpenAI HTTP/1.1 + SSE serving (`build/tripi-server`), Direct-C `/dev/aipu` Zhouyi V3 NPU replay (`build/libtripi_npu.so`), NVMe `.tstream` repacking (`build/tripi-pack-stream`), Zhouyi V3 `q4m` weight packing (`build/tripi-pack-npu`), testing (`build/tripi-test`), and benchmarking (`build/tripi-bench`) compile natively with `gcc` and `glslc`.

### Reproducing Exact Milestone Numbers

```bash
./scripts/perf_mode.sh on

# 1. Verify zero-copy /dev/aipu <-> PanVK dma-buf interop (expect mismatches_raw=0 & rc=0):
./build/dmabuf_ct_probe

# 2. Run the full Pure-C test suite (JSON, PLD, v4, CRC32C, tokenizer, MongrelDB recall, determinism, HTTP/SSE server, NPU packer):
make test

# 3. Run the Pure-C fleet benchmark suite across all models & accelerators:
./build/tripi-bench --runs 3 --include-streaming -o bench/v1_pure_c_full_scoreboard.json

# 4. Restore power-saving clocks when done:
./scripts/perf_mode.sh off
```

---

## 5. Troubleshooting Quick Reference

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `PermissionError` or slow `fd-poll` (`+63 µs/job`) | `/dev/cpu_dma_latency` is `0600` | Run `./scripts/perf_mode.sh on` or add Fix A udev rule |
| `aipu` IRQs `> 10,000` per 64t prefill | `TRIPI_TCB_INTER_IRQ_MASK` disabled | Keep default `TRIPI_TCB_INTER_IRQ_MASK=0x11c` |
| `ENOMEM` (`alloc_iova failed ASID 0`) at `32K` | Extra `M=24` geometry warmed at `tmax >= 20000` | Warm `[1, 4, 8, 12, 48]` (automatic in `tripi-cli`/`tripi-server`) or add `--kv-int8` |
| Prefill `15–25%` below benchmark | `cpufreq/boost=0`, `schedutil`, or `72 MHz` GPU | Run `./scripts/perf_mode.sh on` and verify thermals |
| `SIGILL` loading `libtripi_cix.so` | Compiled on non-ARMv9.2 host | Compile natively on Orange Pi 6 Plus (`make clean && make -j8`) |
| Board hangs mid-run | Wrote NPU devfreq sysfs or `kill -9` on PanVK | Reboot and strictly follow Section 2 Safety Rules |
