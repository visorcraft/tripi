# TriPi Engine Isolation, Accelerator Ownership & Teardown (`ENGINE_ISOLATION.md`)

This document is the authoritative audit of thread-local (TLS) and process-global state across the TriPi C11 / Vulkan SPIR-V inference engine on CIX P1 (Sky1 / CD8180) systems, together with the device lease, pre-attach validation, teardown, timeout quarantine, and co-residency rules enforced by `csrc/tripi_device_lease.{h,c}`, `csrc/tripi_backend_bind.{h,c}`, and `csrc/tripi_engine_*.c`.

---

## 1. Core Isolation Contracts

1. **Validated CPU Co-Residency:** Multiple independent CPU-only `TriPiEngine` instances (including same-family instances such as two Dense GQA, two MoE, two Qwen4, two gpt-oss, or heterogeneous CPU combinations) may be created, interleaved, reset, and destroyed concurrently across arbitrary threads, including destruction from a third thread while another same-family engine continues executing.
2. **Single Active Accelerated Runtime:** At most **one** active accelerated engine holding any domain in `TRIPI_LEASE_DEV_ACCEL_MASK` (Zhouyi V3 NPU, Mali-G720 GPU LM-head / chain / shared-expert bank / vision / auxiliary compute, or Linlon VPU) is admitted at a time in a process unless independently proven safe. Conflicting mandatory accelerator reservations are rejected **before** touching `/dev/aipu`, Vulkan, VPU, or cache directories.
3. **Explicit Owned Context Operations (No Hidden Read Side Effects):**
   - `tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out)` is strictly read-only and never modifies calling-thread TLS.
   - `tripi_engine_bind_context(const TriPiEngine *eng)` explicitly binds `eng`'s owned v2/CIX contexts on the calling thread through the liveness-checked `TriPiBoundCtx` registry (`csrc/tripi_backend_bind.c`).
   - `tripi_engine_unbind_context(const TriPiEngine *eng)` clears the calling thread's binding **only** if `eng` is currently bound on that thread.
   - `tripi_engine_free_family_slots(TriPiEngine *eng)` explicitly binds `eng` inside a scoped save/restore guard (`tripi_ctx_bind_enter` / `tripi_ctx_bind_leave`), frees MoE/Qwen4 slots for `eng` on **any** thread, and restores the calling thread's prior binding without disturbing any other live engine.
4. **Pre-Attach Resolution & Unreserved CPU-Only Isolation:** All device requirements and incompatible configurations (e.g., Gemma-4 with `npu_policy=OFF`, runtime LoRA on Gemma-4/PixelLM/Nemotron-H, or conflicting/quarantined accelerator requests) are resolved and validated **before** tokenizer initialization, placement lookup, worker-pool acquisition, cache discovery, or backend open. When an engine is unreserved CPU-only (`npu_policy=OFF`, `gpu_head_policy=OFF`, `gpu_shared_policy=OFF`, or opportunistic `AUTO` lease denied), **all** NPU, GPU head/shared, eager/lazy init, cache discovery, runtime autotune probes, VPU, and auxiliary CIX attachment paths are forced `OFF` — suppressing positive `gpu_head_frac` values and environment overrides (`TRIPI_GPU_SHARED`, `TRIPI_PLACEMENT_POLICY`, `TRIPI_PLACEMENT_AUTOTUNE`, `TRIPI_ZAYA_SF`).
5. **Teardown Safety & Permanent Fault Quarantine:**
   - Failed loads unwind completely via `tripi_engine_destroy()` and release any reserved device leases.
   - Engine destruction drains in-flight accelerator jobs (`tripi_dev_lease_wait_idle`), preserves the destroying thread's TLS binding to any other live engine, completes all backend and deferred Vulkan shared-bank teardown, and releases the device lease **only after** teardown finishes.
   - Any accelerator timeout/fault (4.0 s GPU mid-chain `S.gc_faulted`, 5.0 s GPU head `S.gpu_head_faulted`, 5.0 s vision `gpu->faulted`, NPU timeout/quarantine, or teardown drain hang) permanently quarantines the affected domain(s) in `TriPiDeviceLeaseRegistry` and in the owning DSO (`g_cix_fault_mask`, `g_vis_gpu_quarantined`) for the lifetime of the process. Faulted Vulkan devices skip `vkDeviceWaitIdle()` and buffer teardown to avoid hanging or corrupting PanVK.
   - Library code never calls `abort()` or `exit()`.

---

## 2. Complete TLS & Process-Global State Audit Inventory

### 2.1 Process-Wide Device Lease & Backend Binding Services

| File | Symbol | Scope | Synchronization / Ownership | Isolation Status & S2 Rule |
|---|---|---|---|---|
| `csrc/tripi_device_lease.c` | `g_dev_lease_global`, `g_dev_lease_once` | Process-global | `pthread_once` + `reg->mu` + `CLOCK_MONOTONIC` `reg->cv` | Authoritative process-wide accelerator reservation, in-flight job counter, deferred shared-bank teardown coordinator, and irreversible timeout quarantine registry. Supports up to 64 concurrent CPU owners and at most 1 accelerated owner. |
| `csrc/tripi_backend_bind.c` | `g_bind_dl_mu` | Process-global | `pthread_mutex_t` | Serializes `dlopen`/`dlsym`/`dlerror` and automatic DSO fault-bridge wiring across `libtripi_cix.so`, `libtripi_vision.so`, `libtripi_vpu.so`, and `libtripi_recall.so`. |
| `csrc/tripi_backend_bind.c` | `g_ctx_reg_mu`, `g_ctx_next_id`, `g_ctx_live[128]` | Process-global | `pthread_mutex_t` | Live-ID table for tracked `TriPiBoundCtx` instances (`v2_{dense,moe,q4,gptoss}`, `cix_{dflash2,zaya}`). Prevents restoring or dereferencing a context destroyed on another thread (zero UAF). |
| `csrc/tripi_backend_bind.c` | `g_tls_ctx_id[6]`, `g_tls_ctx_raw[6]`, `g_tls_ctx_bind_fn[6]` | `_Thread_local` | Per-thread | Tracks currently bound context IDs and raw bind hooks per `TriPiCtxKind`. Scoped `tripi_ctx_bind_leave` enforces `pthread_equal` thread ownership (`-EPERM` on cross-thread unbind) and scrubs dead raw TLS pointers. |

### 2.2 Unified Engine Core (`csrc/tripi_engine_c.c`, `tripi_engine_load.c`, `tripi_engine_backend.c`)

| File | Symbol | Scope | Synchronization / Ownership | Isolation Status & S2 Rule |
|---|---|---|---|---|
| `csrc/tripi_engine_c.c` | `g_v2_pool_ref_mu`, `g_v2_pool_refs` | Process-global | `pthread_mutex_t` | Refcounts shared `V2Pool` lifetime across live v2 CPU engines (`v2_pool_ref_acquire` / `v2_pool_ref_release`). Lock order: `g_v2_pool_ref_mu -> g_v2_dispatch_mu`. Placement runtime probe skips if `g_v2_pool_refs > 1`. |
| `csrc/tripi_engine_c.c` | `eng->spec_prior_mu` | Per-engine | `pthread_mutex_t` | Protects per-engine adaptive-k `spec_prior`; duplicate init removed in S2. |
| `csrc/tripi_engine_c.c` | `eng->dev_lease`, `eng->reserved_dev_mask`, `eng->unreserved_cpu_only`, `eng->gpu_head_faulted` | Per-engine | Acquired at pre-attach; drained & released at destroy | Enforces pre-attach reservation, CPU-only suppression, and per-engine GPU-head fault quarantine propagation. |
| `csrc/tripi_engine_c.c` | `eng->ctx_v2_{dense,moe,q4,gptoss}`, `eng->ctx_cix_{df,zd}` | Per-engine | Tracked in `g_ctx_live` | Replaces implicit `tripi_engine_info()` TLS bind; `tripi_engine_destroy()` preserves caller thread's binding to other live engines and detaches SoloSpec only if `eng->solospec != NULL`. |
| `csrc/tripi_engine_load.c` | (None at file scope) | Per-engine | Scoped `prev` save/restore | All four v2 loaders (`dense_gqa`, `moe_family`, `qwen4`, `gptoss`) save and restore caller thread's previous v2 context on every return path and gate `tripi_eng_init_gpu_head` on `!unreserved_cpu_only && (reserved_dev_mask & TRIPI_LEASE_DEV_GPU_HEAD)`. |
| `csrc/tripi_engine_backend.c` | (None at file scope) | Per-engine | Checks `reserved_dev_mask` + quarantine | `tripi_eng_init_gpu_shared` binds via `TriPiCixOps` (no ad-hoc `dlsym`), tracks shared-bank ownership in `TriPiDeviceLease`, and scoped-binds v2 context around callback install/clear. Cache discovery & lazy NPU helpers short-circuit on unreserved CPU-only or quarantined NPU. |

### 2.3 CPU Inference Backends (`csrc/tripi_v2.c`, `.inc`, `csrc/tripi_executor.c`)

| File | Symbol | Scope | Synchronization / Ownership | Isolation Status & S2 Rule |
|---|---|---|---|---|
| `csrc/tripi_v2.c` | `P` (`V2Pool`), `g_v2_dispatch_mu`, `g_v2_par_calls` | Process-global | `pthread_mutex_t` + `_Atomic` | Shared CPU thread pool backed by `TriPiExecutor`. Serializes dispatches via `g_v2_dispatch_mu`: captures caller TLS (`v2_tls_capture_to_pool`) before dispatch and restores on workers (`v2_tls_restore_from_pool`). `tripi_v2_shutdown()` clears `P.active_*` pointers. `v2_split_range(tid, nt, ...)` treats `nt` as authoritative and short-circuits `nt <= 1` to `[0, total)`. |
| `csrc/tripi_v2.c` | `g_v2_tls_has_orig_cpus`, `g_v2_tls_orig_cpus`, `v2_in_parallel` | `_Thread_local` | Per-thread | Preserves calling thread's CPU affinity across pool pinning and prevents nested parallel dispatch. |
| `csrc/tripi_v2.c` | `g_default_ABUF`, `g_cur_ABUF` | Default global + `_Thread_local` ptr | Bound per-instance via `ctx->act_buf` | Each `TriPiV2{Dense,Moe,Q4,GptOss}Ctx` embeds its own `act_buf`. `tripi_v2_dense_ctx_destroy()` preserves `prev_abuf` across cross-family teardown. |
| `csrc/tripi_v2.c` | `g_default_dense_ctx`, `g_cur_dense_ctx`; `g_default_moe_ctx`, `g_cur_moe_ctx`; `g_default_moe_mtp`, `g_cur_moe_mtp` | Default global + `_Thread_local` ptr | Per-instance `TriPiV2*Ctx` | Isolated per engine when created via `tripi_v2_*_ctx_create()`. Default globals used only by legacy direct single-instance callers. |
| `csrc/tripi_v2.c` | `g_spec_alloc_fail_countdown` | Process-global | Test fault-injection hook only | Test-only OOM injection counter (`tripi_v2_set_spec_alloc_fail_for_test`, not exported in `libtripi_engine.map`). |
| `csrc/tripi_moe_batch.inc` | `g_default_moe_slots`, `g_cur_moe_slots` | Default global + `_Thread_local` ptr | Per-instance via `ctx->slots_buf` | Isolated per `TriPiV2MoeCtx`. Free via `tripi_engine_free_family_slots(eng)` to guarantee correct context binding from any thread. |
| `csrc/tripi_qwen4.inc` | `g_default_q4_ctx`, `g_cur_q4_ctx`; `g_default_q4_slots`, `g_cur_q4_slots` | Default global + `_Thread_local` ptr | Per-instance via `TriPiV2Q4Ctx` | Isolated per `TriPiV2Q4Ctx`; slots freed safely via `tripi_engine_free_family_slots(eng)`. |
| `csrc/tripi_gptoss.inc` | `g_default_go_ctx`, `g_cur_go_ctx`; `g_default_e3_state`, `g_cur_e3_state` | Default global + `_Thread_local` ptr | Per-instance via `TriPiV2GptOssCtx` | Isolated per `TriPiV2GptOssCtx`. |
| `csrc/tripi_executor.c` | `g_exec_next_id` | Process-global `_Atomic` | Lock-free monotonic ID | Assigns ABA-free unique IDs to every `TriPiExecutor`. |
| `csrc/tripi_executor.c` | `g_exec_tls_aff[8]`, `g_exec_tls_aff_len` | `_Thread_local` | Per-thread keyed by `exec_id` | Independent nested caller-affinity save/restore per executor; `ex->aff_mu` + `pthread_equal` guard fallback restoration on owner thread only. |

### 2.4 Continuous-Batching Scheduler (`csrc/tripi_scheduler.c`)

| File | Symbol | Scope | Synchronization / Ownership | Isolation Status & S2 Rule |
|---|---|---|---|---|
| `csrc/tripi_scheduler.c` | `s->mu`, `kv_cache->mu`, `kv_cache->disk_mu` | Per-scheduler instance | `pthread_mutex_t` | Zero file-scope mutable globals. **Integrator bridge required:** replace implicit `tripi_engine_info(s->eng, &w_info)` bind in `scheduler_main` with `tripi_engine_bind_context(s->eng)`, and replace raw `tripi_v2_{moe,q4}_slot_free_all()` in `tripi_scheduler_destroy` with `tripi_engine_free_family_slots(s->eng)`. |

### 2.5 Mali-G720 Vulkan & Auxiliary CIX Runtime (`csrc/tripi_cix.c`, `tripi_gpu_v4.inc`, `tripi_dflash2.inc`)

| File | Symbol | Scope | Synchronization / Ownership | Isolation Status & S2 Rule |
|---|---|---|---|---|
| `csrc/tripi_cix.c` | `S` (Vulkan device, queues, head/chain buffers, A720/A520 pools) | Process-global singleton | `g_cix_pool_mu` (held across `tripi_head_launch()` -> `tripi_head_wait()`) | **Single accelerated owner only** (enforced by `TriPiDeviceLease`). `S.gc_faulted` (4.0 s mid-chain timeout) and `S.gpu_head_faulted` (5.0 s head timeout) quarantine GPU before buffer reuse. |
| `csrc/tripi_cix.c` | `g_cix_fault_mask`, `g_cix_fault_cb` | Process-global atomic | `__atomic_*` (survives `memset(&S, 0, sizeof(S))`) | **S2 persistent quarantine latch:** survives `tripi_shutdown()`, blocks `init_gpu_head()` / `tripi_gpu_chain_init()` / `tripi_head_launch()`, skips `vkDeviceWaitIdle()` and buffer teardown on wedged GPU, and notifies `TriPiDeviceLease` via `tripi_cix_set_fault_callback`. |
| `csrc/tripi_cix.c` | `g_tls_head_{locked,M,run_cpu,run_gpu,gpu_err}` | `__thread` | Per-thread across launch->wait | Pairs `tripi_head_launch()` and `tripi_head_wait()` on the same thread while holding `g_cix_pool_mu`. |
| `csrc/tripi_cix.c` | `g_vk_shutdown_deferred` | Process-global | Protected by `g_shb_mu` | Defers `tripi_shutdown()` while a shared-expert GPU bank owner is active. |
| `csrc/tripi_gpu_v4.inc` | `G_ATTN`, `G_SH`, `G_SHB`, `G_ANIMA_ATTN`, `g_shb_mu`, `g_shb_next_owner`, `g_vk_shutting_down` | Process-global singletons | `g_shb_mu` (shared-bank lifecycle & atomic `init_owned`/`free_owned`/`begin_shutdown`/`end_shutdown`) | **Single accelerated owner only.** Shares `S.dev` in `libtripi_cix.so`; coordinated with `tripi_dev_lease_shared_bank_*` and `tripi_dev_lease_request_vk_shutdown`. |
| `csrc/tripi_dflash2.inc` | `g_default_DF`, `g_cur_DF`; `g_default_ZD`, `g_cur_ZD` | Default global + `_Thread_local` ptr | Per-instance `tripi_cix_{dflash2,zaya}_ctx_*` | Per-engine auxiliary drafter contexts; tracked by `eng->ctx_cix_df` / `eng->ctx_cix_zd` with save/restore on create & destroy. DFlash2/DSpark run 100% on CPU NEON (zero Vulkan/GPU calls) and attach under the CPU lease without requiring `GPU_AUX`; ZAYA1.5 draft-heads (`TRIPI_ZAYA_SF`) remain gated behind `GPU_AUX` and suppressed on unreserved CPU-only models. |

### 2.6 Direct-C `/dev/aipu` Zhouyi V3 NPU Runtime (`csrc/tripi_npu*.c`, `tripi_gemma4.c`, `tripi_dense27b.c`, `tripi_anima_npu.c`)

| File | Symbol | Scope | Synchronization / Ownership | Isolation Status & S2 Rule |
|---|---|---|---|---|
| `csrc/tripi_npu_core.c` | `aipu->mu` (per-context mutex) | Per-`TriPiNpuCore` instance | `pthread_mutex_t` | Zero file-scope mutable globals in `tripi_npu_core.c`, but `/dev/aipu` hardware queues and CMA/GM memory are board-global. Exclusive NPU ownership enforced pre-attach via `TriPiDeviceLease` (`TRIPI_LEASE_DEV_NPU`). |
| `csrc/tripi_npu.c` | Per-runner `mu` & quarantine flag | Per-`TriPiNpuMoe` instance | `pthread_mutex_t` + `quarantined` flag | Single active NPU owner enforced by `TriPiDeviceLease`. Any `tripi_npu_moe_is_quarantined()`, `submit == -2`, or `wait < 0` propagates permanently to `TRIPI_LEASE_DEV_NPU` quarantine. |
| `csrc/tripi_dense27b.c` | Per-runner `TriPiDense27BRunner` | Per-instance | `tripi_dense27b_is_quarantined()` | Shares `/dev/aipu` single-owner lease; lazy init and quarantine checks gated through `TriPiDeviceLease`. |
| `csrc/tripi_gemma4.c` | Per-runner `TriPiGemma4Runner`; `prof_on` (env cache) | Per-instance (+ static read-once env) | Single active NPU + CIX GPU chain/head | Requires `TRIPI_LEASE_DEV_NPU` (rejected pre-attach if `npu_policy=OFF` or NPU busy/quarantined); uses `libtripi_cix.so` GPU chain/head under the same engine's accelerator lease. |
| `csrc/tripi_anima_npu.c` | Per-runner `mu` | Per-instance | `pthread_mutex_t` | Direct `/dev/aipu` runner for image-gen DiT/VAE; must not co-reside with an active LLM NPU lease. |

### 2.7 NVMe Streaming, Image Generation, Vision & VPU, and Standalone Families

| File | Symbol | Scope | Synchronization / Ownership | Isolation Status & S2 Rule |
|---|---|---|---|---|
| `csrc/tripi_stream.c` | `g_crc32c_tab[256]`, `g_crc32c_ready`; per-store `mu`, `io_mu` | Read-once LUT + per-store | `pthread_mutex_t` | Per-engine `TriPiStreamStore` instances are independent (CPU + NVMe I/O only); note `g_crc32c_tab` is initialized deterministically before use. |
| `csrc/tripi_anima_dit.c` | Per-runner `mu` | Per-instance | `pthread_mutex_t` | Uses optional `libtripi_cix.so` `G_ANIMA_ATTN` GPU singleton and optional NPU; subject to single accelerated runtime rule when GPU/NPU enabled. |
| `csrc/tripi_ideogram4.c` | `g_fp8_e4m3fn_lut[256]`, `g_fp8_lut_once`; per-instance `dispatch_mu`, `mu` | `pthread_once` LUT + per-instance | `pthread_once` + `pthread_mutex_t` | Standalone image-gen diffusion pipeline (own `TriPiExecutor`, no `V2Pool`, no NPU/GPU). |
| `csrc/tripi_vision.c` | `g_vis_gpu_quarantined`, `g_vis_fault_cb` | Process-global `_Atomic` | `memory_order_acquire`/`release` | **S2 persistent vision GPU quarantine:** latched whenever `gpu->faulted = 1` (5.0 s fence/reset/submit failure), skips `vkDeviceWaitIdle()` / buffer free in `vis_gpu_destroy()`, blocks re-attach (`-EIO`), and bridges into `TRIPI_LEASE_DEV_GPU_VISION`. |
| `csrc/tripi_vision.c` | `VPOOL`, `g_vpool_init_mu`, `g_default_vscratch`, `g_vscratch_default_mu`, `g_cur_vscratch` | Process-global pool + `_Thread_local` scratch | `pthread_mutex_t` | `VisGpuCtx` creates its own `VkDevice`; CPU vision pool `VPOOL` is serialized via `TriPiExecutor`. Vision GPU must be serialized with or quarantined independently of `libtripi_cix.so`. |
| `csrc/tripi_mm.c` | Per-pipeline `mu`, `cache_mu`, `qmu` | Per-`TriPiMmPipeline` | `pthread_mutex_t` | Binds `libtripi_vision.so` and `libtripi_vpu.so` via `tripi_backend_bind.c` (automatically installing the vision fault bridge). |
| `csrc/tripi_vpu.c` | Per-decoder `mu` | Per-`TriPiVpuDecoder` | `pthread_mutex_t` | Linlon VPU (`/dev/video*` / V4L2 M2M) hardware decoder; represented by `TRIPI_LEASE_DEV_VPU` in `TriPiDeviceLease`. |
| `csrc/tripi_flung.c` | `g_flung_in_par` (`_Thread_local`); per-instance `mu` | Per-`TriPiFlung` | Own `TriPiExecutor` + `pthread_mutex_t` | CPU-only instances co-reside freely; optional Dense-27B NPU attachment gated by `TriPiDeviceLease` (`TRIPI_LEASE_DEV_NPU`). |
| `csrc/tripi_pixel.c` | `g_utf8_trans[8][257]`, `g_utf8_init`; per-model `mu`, `use_mu` | Read-once LUT + per-instance | `pthread_mutex_t` | Pure CPU SafeTensors backend; always acquires `TRIPI_LEASE_DEV_CPU` and forces `unreserved_cpu_only = true`. |
| `csrc/tripi_nemotron_h.c` | Per-instance `mu` | Per-`TriPiNemotronH` | Own `TriPiExecutor` + `pthread_mutex_t` | CPU-only instances co-reside freely; optional Mali-G720 GPU head gated by `TRIPI_LEASE_DEV_GPU_HEAD`. |

---

## 3. Pre-Attach Policy & Unreserved CPU-Only Enforcement

Before opening any tokenizer, placement table/cache, worker pool, or hardware device, `tripi_engine_create()` executes `eng_resolve_and_acquire_device_lease()`:

1. **Incompatible configurations rejected pre-attach:**
   - `gemma4` with `npu_policy == TRIPI_POLICY_OFF` -> fails immediately (zero cache probes, zero `/dev/aipu` or Vulkan access).
   - Runtime `--lora` on `gemma4`, `pixellm`, or `nemotron_h` -> fails immediately before backend open.
2. **Policy normalization:**
   - `gpu_head_policy == TRIPI_POLICY_OFF` forces `gpu_head_frac = 0.0f` and `w2_gpu_user_explicit = false`, even if the caller passed a positive `gpu_head_frac`.
   - When `npu_policy == OFF && gpu_head_policy == OFF && gpu_shared_policy == OFF`, the engine is classified as **unreserved CPU-only** (`unreserved_cpu_only = true`, `reserved_dev_mask = TRIPI_LEASE_DEV_CPU`).
3. **Unreserved CPU-only suppression list:**
   - `TRIPI_GPU_SHARED=1` -> suppressed.
   - `TRIPI_PLACEMENT_POLICY` / `TRIPI_PLACEMENT_AUTOTUNE=1` -> forced `OFF` (zero cache I/O, zero probes, zero accel hints).
   - `TRIPI_ZAYA_SF=1` auxiliary ZAYA1.5 draft-head attachment -> suppressed. (CPU NEON DFlash2/DSpark `drafter_path` attaches under `TRIPI_LEASE_DEV_CPU` without requiring `TRIPI_LEASE_DEV_GPU_AUX`.)
   - `eager_npu=1`, `npu_cache_dir`, `tripi_eng_discover_*_cache()`, `tripi_eng_try_lazy_*_init()`, `tripi_eng_attach_npu_internal()`, `tripi_eng_init_gpu_head()`, `tripi_eng_init_gpu_shared()` -> all return clean no-op / refusal with zero device or cache probes.
4. **Opportunistic (`AUTO`) downgrade:**
   - If an `AUTO` engine requests an opportunistic accelerator lease while another accelerated engine is active (or while the domain is quarantined), it logs a diagnostic note, acquires a `TRIPI_LEASE_DEV_CPU` lease, and enters full unreserved CPU-only isolation.
   - If an `AUTO` engine acquires an opportunistic accelerator lease before load, finishes loading with zero hardware attached and no lazy NPU pending, it calls `tripi_dev_lease_downgrade_to_cpu()` so the accelerator slot is immediately available for subsequent accelerated engines.

---

## 4. Timeout Quarantine Matrix

| Fault Source | Detection Threshold | Local Fault Latch | Device Lease Domain(s) Quarantined | Teardown Behavior | Recovery / Reacquisition |
|---|---|---|---|---|---|
| Mali-G720 GPU mid-chain (`tripi_cix.c`) | `4.0 s` (`vkGetFenceStatus` / `vkResetFences` / flag spin / submit error) | `S.gc_faulted = 1` + persistent `g_cix_fault_mask` | `GPU_HEAD \| GPU_SHARED \| GPU_CHAIN \| GPU_AUX` | Drains remaining NPU doorbells without scattering/reusing GPU buffers; `tripi_shutdown()` skips `vkDeviceWaitIdle()` and Vulkan buffer/device teardown | Permanently blocked in process; CPU fallback only |
| Mali-G720 GPU LM-head (`tripi_cix.c` / `tripi_engine_c.c`) | `5.0 s` (`vkWaitForFences` / `vkResetFences` / flag spin / submit error / `gid[i] < 0`) | `S.gpu_head_faulted = 1` + `g_cix_fault_mask` + `eng->gpu_head_faulted = true` | `GPU_HEAD` (+ all CIX GPU bits via DSO bridge) | Immediate full-vocab CPU scan (`0..vocab`); quarantine checked before writing `S.b_xq.map`/`S.b_xs.map`; `tripi_shutdown()` skips wedged Vulkan teardown | Permanently blocked in process; CPU head continues safely |
| Vision GPU (`tripi_vision.c`) | `5.0 s` (`vkGetFenceStatus` / `vkResetFences` / record/submit error) | `gpu->faulted = 1` + persistent `g_vis_gpu_quarantined = 1` | `TRIPI_LEASE_DEV_GPU_VISION` | Skips GPU mirroring/submission on all subsequent calls; falls back to full CPU projection; `vis_gpu_destroy()` skips `vkDeviceWaitIdle()` and buffer teardown | Permanently blocked in process (`tripi_vision_gpu_attach_ex` returns `-EIO`) |
| Zhouyi V3 NPU (`tripi_npu*.c`, `tripi_dense27b.c`, `tripi_gemma4.c`) | `10.0 s` default NPU deadline / `submit == -2` / `wait < 0` | `tripi_npu_moe_is_quarantined` / `tripi_dense27b_is_quarantined` | `TRIPI_LEASE_DEV_NPU` | Aborts NPU path immediately without reusing uncertain DMA buffers; propagates quarantine on fault and prior to destroy | Permanently blocked in process; CPU-only engines still admitted |
| Teardown in-flight drain hang (`tripi_device_lease.c`) | `5.0 s` in `tripi_dev_lease_wait_idle()` | `slot->tearing_down = true` | All held `TRIPI_LEASE_DEV_ACCEL_MASK` domains | Auto-quarantines with `TRIPI_DEV_FAULT_TEARDOWN_HANG`; refuses premature lease release while `inflight_jobs > 0` | Permanently blocked in process; never send `SIGKILL` to active PanVK GPU process |

---

## 5. Proven Safe Co-Residency Family Matrix

> [!IMPORTANT]
> Host-native sanitizer runs (`ASan + UBSan + LSan` and `TSan` on x86_64/ARM64) prove CPU isolation, TLS context safety, pre-attach conflict rejection, teardown ordering, deferred shared-bank state transitions, and quarantine blocking. Live Zhouyi V3 NPU + Mali-G720 PanVK hardware teardown/reacquisition remains **PENDING** CIX P1 board execution (see `docs/CI_AND_TESTING.md`).

| Engine A | Engine B | Allowed Co-Residency | Backing Mechanism | Verification Status |
|---|---|---|---|---|
| CPU-only Dense GQA (`llama`, `qwen3`, `qwen2`, `ernie4_5`) | CPU-only Dense GQA (same family) | **Yes (concurrent)** | Independent `TriPiV2DenseCtx` + `TriPiBoundCtx` + `TRIPI_LEASE_DEV_CPU` | Host ASan+UBSan+LSan & TSan **PASS** (`test_multi_instance`) |
| CPU-only MoE (`qwen3moe`, `qwen35moe`, `zaya1`, `qwen35`, etc.) | CPU-only MoE (same family) | **Yes (concurrent)** | Independent `TriPiV2MoeCtx` (own `slots_buf`, `act_buf`, `mtp_buf`) + third-thread destroy & `tripi_engine_free_family_slots` | Host ASan+UBSan+LSan & TSan **PASS** (`test_multi_instance`) |
| CPU-only Qwen4 (`qwen4exp`) | CPU-only Qwen4 / Dense / MoE | **Yes (concurrent)** | Independent `TriPiV2Q4Ctx` + `tripi_engine_free_family_slots` | Host ASan+UBSan+LSan & TSan **PASS** (context/slot isolation verified) |
| CPU-only gpt-oss (`gpt-oss`) | CPU-only gpt-oss / Dense / MoE | **Yes (concurrent)** | Independent `TriPiV2GptOssCtx` + `TriPiBoundCtx` | Host ASan+UBSan+LSan & TSan **PASS** (scoped bind/destroy verified) |
| CPU-only Standalone (`flung` CPU, `pixellm`, `nemotron_h` CPU) | Any CPU-only engine (same or different family) | **Yes (concurrent)** | Per-instance `TriPiExecutor` + `TRIPI_LEASE_DEV_CPU` | Host ASan+UBSan+LSan & TSan **PASS** (`test_wire_models`, `test_multi_instance`) |
| **1 Active Accelerated Engine** (NPU, GPU head, GPU shared, Gemma-4, or FLUNG NPU) | Any number of **unreserved CPU-only engines** | **Yes (concurrent)** | Single `TRIPI_LEASE_DEV_ACCEL_MASK` owner + concurrent `TRIPI_LEASE_DEV_CPU` owners; CPU engines suppress all accel/env/probe paths | Host ASan+UBSan+LSan & TSan **PASS** (`test_multi_instance`); CIX P1 board gate **PENDING** |
| **1 Active Accelerated Engine** | **2nd Mandatory Accelerated Engine** (any NPU / GPU / VPU domain) | **No (rejected pre-attach)** | `TRIPI_DEV_LEASE_ERR_BUSY` before tokenizer/pool/backend/device access | Host ASan+UBSan+LSan & TSan **PASS** (`test_multi_instance`) |
| **1 Active Accelerated Engine** | **2nd Opportunistic (`AUTO`) Engine** | **Yes (degraded to CPU-only)** | Denied `AUTO` lease automatically invokes `eng_force_cpu_only()` before cache/device probes | Host ASan+UBSan+LSan & TSan **PASS** (`test_multi_instance`) |
| **Sequential Accelerated Engines** (Destroy A -> Create B) | Same or different accelerated family | **Yes (sequential, clean teardown only)** | `wait_idle` -> teardown (incl. deferred shared-bank) -> `lease_release` -> clean reacquire; permanently blocked if any domain quarantined | Host ASan+UBSan+LSan & TSan **PASS** (`test_multi_instance`); CIX P1 board gate **PENDING** |
| Image-gen (`anima` NPU/GPU, `ideogram4`) | Active Accelerated LLM | **No for accelerated `anima`; CPU `ideogram4` allowed** | `anima` shares `/dev/aipu` & `G_ANIMA_ATTN` in `libtripi_cix.so`; must serialize with LLM accelerator lease | Architecture audited; CIX P1 board gate **PENDING** |

---

## 6. CIX P1 Board Validation Checklist

Before marking hardware acceleration isolation `MEASURED` on a trusted CIX P1 (Sky1 / CD8180) board:

1. Run `make -j8 WERROR=1`, `make strict-test`, and `make sanitize WERROR=1` (zero skipped/failed).
2. Verify sequential accelerated load -> decode -> clean destroy -> reacquire across Gemma-4 (NPU + GPU chain + GPU head), MoE + GPU shared-expert bank (`TRIPI_GPU_SHARED=1`), and Dense-27B lazy NPU, confirming clean `libtripi_cix.so` deferred Vulkan teardown and zero PanVK hangs.
3. Verify co-resident CPU-only engine continues producing bit-identical greedy tokens while an accelerated engine loads, runs, and tears down on another thread.
4. Never write to `/sys/class/devfreq/*aipu*` and never send `SIGKILL` (`kill -9`) to an active PanVK GPU process.
