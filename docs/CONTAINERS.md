# TriPi ARM64 Container Packaging & Non-SIGKILL Safety Guide (`docs/CONTAINERS.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md) · [Installation & Native Service](INSTALLATION.md) · [CI & Testing](CI_AND_TESTING.md) · [Engine Isolation](ENGINE_ISOLATION.md)

This guide defines the board-agnostic **CIX P1 (Sky1 / CD8180)** ARM64 container image (`packaging/Dockerfile.arm64`), pure-bash PID 1 signal forwarder (`packaging/container-entrypoint.sh`), Compose reference profiles (`packaging/compose.arm64.yml`), safe launch/stop wrapper (`packaging/container-run.sh`), driver compatibility matrix, non-SIGKILL orchestrator verification checklist, and native-vs-container hardware qualification template.

---

## 1. Critical CIX P1 Container Safety Invariants

Operating containers on CIX P1 (Sky1 / CD8180) systems requires strict adherence to hardware safety rules that standard container defaults do **not** enforce automatically:

1. **NEVER force-kill (`SIGKILL`) a PanVK/Panthor Mali-G720 GPU-active container.**
   Sending `SIGKILL` (`kill -9`) to a process with an active Mali-G720 Vulkan/Panthor context can wedge the GPU MCU until a full board reboot. Standard `docker stop`, `podman stop`, and Kubernetes `terminationGracePeriodSeconds` all escalate to `SIGKILL` when their timer expires.
2. **Default to GPU-free mode unless non-SIGKILL teardown is verified.**
   `packaging/Dockerfile.arm64`, `packaging/container-entrypoint.sh`, `packaging/compose.arm64.yml`, and `packaging/container-run.sh` all default to GPU-free CPU-only mode (`TRIPI_CONTAINER_SAFE_STOP_VERIFIED=0`, `TRIPI_GPU=0`, `TRIPI_NPU=0`, `--cpu-only`) whenever forced termination cannot be excluded.
3. **NEVER run `--privileged` or expose writable `/sys`.**
   Writing to Zhouyi V3 NPU devfreq sysfs (`/sys/class/devfreq/*aipu*`) can lock up the SoC. Containers run as non-root user `tripi` with `cap_drop: ALL`, `no-new-privileges: true`, read-only rootfs, and read-only `/sys`. `container-entrypoint.sh` inspects devfreq exposure read-only at startup and fails closed (`exit 78`) if any writable AIPU devfreq node is detected.
4. **Mount weights strictly read-only (`/models:ro`) and isolate writable state (`/var/lib/tripi`).**
   Model checkpoints (`.gguf`, `.safetensors`, `.tnpu`, `.tstream`) live under `/models` mounted `:ro`. Mutable runtime state (checkpoints, recall store, packed NPU cache) lives under `/var/lib/tripi` owned by `tripi:tripi` (`0750`).
5. **Preserve graceful drain timing margin.**
   `TRIPI_SHUTDOWN_GRACE_MS` defaults to `30000` (`30 s`). Container stop grace (`stop_grace_period` / `--stop-timeout`) MUST strictly exceed `TRIPI_SHUTDOWN_GRACE_MS / 1000` (`45 s` in GPU-free mode, `60 s` in accelerated mode).

---

## 2. Multi-Stage ARM64 Image (`packaging/Dockerfile.arm64`)

### 2.1 Architecture

`packaging/Dockerfile.arm64` builds an explicit `linux/arm64` multi-stage image:

- **Stage 1 (`builder`):** Compiles TriPi natively on `aarch64` (`LTO=1`, `WERROR=1`, `make check-version`, ARMv9.2 NEON + FP16 + `glslc` Vulkan 1.3 SPIR-V shaders) and stages the relocatable tree via `make install DESTDIR=/stage PREFIX=/usr/local`. Fails fast if invoked on a non-`aarch64` build environment without ARM64 execution.
- **Stage 2 (`runtime`):** Minimal Debian ARM64 userspace with `liburing2`, `libvulkan1`, `mesa-vulkan-drivers`, `vulkan-tools`, `curl`, the staged TriPi binaries/DSOs/shaders/recipes, non-root `tripi` user (`UID 10001`), read-only `/models` (`0555`), writable `/var/lib/tripi` (`0750`), `STOPSIGNAL SIGTERM`, `/ready` `HEALTHCHECK`, and `ENTRYPOINT ["/usr/local/bin/container-entrypoint.sh"]`.
- **Build-time Vulkan/PanVK audit:** Confirms `libvulkan.so.1` presence, rejects proprietary `libmali` blobs, inventories `/usr/share/vulkan/icd.d/*.json`, checks `mesa-vulkan-drivers` against `MESA_MIN_VERSION` (`26.2.7`), and records exact package metadata in `/usr/local/share/tripi/container-driver-manifest.txt`.

> **Note on x86_64 vs. ARM64:** x86_64 hosts run portable sanitizer/unit tests (`bash tests/host/test_container_unit.sh`) and AArch64 cross-compilation checks only. Unconditional ARMv9.2 NEON and ARM FP16 code paths preclude treating x86_64 as a production build target.

### 2.2 Building on a CIX P1 ARM64 Host

```bash
# Standard ARM64 build (supports GPU-free immediately; logs Mesa version audit):
podman build --platform linux/arm64 \
    -f packaging/Dockerfile.arm64 \
    -t tripi:1.16.1-arm64 \
    .

# Strict CIX P1 accelerated qualification build (enforces Mesa >= 26.2.7 + PanVK ICD):
podman build --platform linux/arm64 \
    --build-arg BASE_IMAGE=<your-arm64-mesa-26.2.7-base> \
    --build-arg MESA_MIN_VERSION=26.2.7 \
    --build-arg MESA_REQUIRE_MIN_VERSION=1 \
    -f packaging/Dockerfile.arm64 \
    -t tripi:1.16.1-arm64-accel \
    .
```

Inspect the recorded build-time driver manifest inside a built image:

```bash
podman run --rm --entrypoint cat tripi:1.16.1-arm64 \
    /usr/local/share/tripi/container-driver-manifest.txt
```

---

## 3. Mesa / PanVK / Vulkan / AIPU Device Mapping & Driver Compatibility Matrix

### 3.1 Host Device Nodes & Permissions

| CIX P1 Complex | Host Device Node(s) | Required In `tripi-gpu-free` | Required In `tripi-accel` | Host Kernel Driver & Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Mali-G720 GPU (Valhall)** | `/dev/dri` (or `/dev/dri/renderD128`) | No | **Yes** | Mainline `panthor` DRM driver (Linux `6.19+` DT, `acpi=off`). Requires host `render` group GID mapped via `--group-add`. |
| **Zhouyi V3 / X2 NPU** | `/dev/aipu` | No | **Yes** | Zero-copy Sky1 `aipu.ko` (`WBUF`/`SLOT`, `WAIT_STATUS`/`BUSY_POLL`, 2 MiB SMMU superpages, 6.19 `dma_buf` `exec_id`). **Single-owner exclusive:** only one container or host process may own `/dev/aipu` at a time. |
| **Zero-Copy DMA-BUF Heap** | `/dev/dma_heap` | No | **Yes** | Bidirectional `/dev/aipu` <-> PanVK zero-copy buffer sharing (`VK_EXT_external_memory_dma_buf`). |
| **Linlon VPU (optional)** | `/dev/video0` | No | Opt-in (`--vpu`) | Hardware video decode only; requires host `video` group GID. |
| **PM QoS Latency Lock (optional)** | `/dev/cpu_dma_latency` | No | Opt-in (`--dma-latency`) | Holds `0 µs` CPU wakeup latency during persistent `/dev/aipu` `poll()` waits (requires host udev rule). |
| **NPU Devfreq Sysfs (FORBIDDEN)** | `/sys/class/devfreq/*aipu*` | **Never writable** | **Never writable** | Mounted read-only inside unprivileged containers; `container-entrypoint.sh` fails closed (`exit 78`) if writable. |

### 3.2 Host <-> Container Userspace / Kernel Compatibility Matrix

| Layer | Minimum Qualified Target | Required Capabilities / Features | Incompatible / Rejected Configurations |
| :--- | :--- | :--- | :--- |
| **Host Kernel** | Linux `6.19+` DT (`acpi=off`) | Mainline `panthor` DRM + zero-copy `aipu.ko` (`dma_buf` `exec_id` ABI) | Stock `armchina_npu` without zero-copy `WBUF`/`SLOT` ioctls; ACPI boot without DT device nodes |
| **Container Vulkan Loader** | `libvulkan1` (Vulkan `1.3+`) | ICD discovery from `/usr/share/vulkan/icd.d/` | Missing `libvulkan.so.1`; conflicting host/container Vulkan loader overrides |
| **Container GPU Userspace** | Mesa `26.2.7+` (`panvk`) | Vulkan 1.3/1.4 compute, `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT`), `VK_EXT_external_memory_dma_buf`, `HOST_COHERENT` | Proprietary `libmali` OpenCL/Vulkan blobs (rejected at image build); Mesa `< 26.2.7` lacking PanVK compute extensions (use `tripi-gpu-free`) |
| **Container SPIR-V Shaders** | Built in-stage via `glslc` targeting `vulkan1.3` | `/usr/local/share/tripi/shaders/valhall_*.spv` | Uncompiled `.comp` sources or mismatched shader/runtime revision |
| **Host Device GIDs** | Matching numeric `render` & `video` GIDs | Resolve on host via `getent group render video` and pass `--render-gid` / `--video-gid` | Relying on container-internal group names when host GIDs differ |

Pre-flight host qualification commands on CIX P1 before launching `tripi-accel`:

```bash
ls -la /dev/dri/renderD128 /dev/aipu /dev/dma_heap
lsmod | grep -E 'aipu|panthor'
getent group render video
vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo|apiVersion'
```

---

## 4. PID 1 Signal Forwarding & Non-SIGKILL Orchestrator Verification Checklist

### 4.1 Pure-Bash PID 1 Signal Forwarding (`packaging/container-entrypoint.sh`)

When a process runs as PID 1 in a Linux PID namespace, the kernel ignores unhandled `SIGTERM`/`SIGINT`. `packaging/container-entrypoint.sh` eliminates external `dumb-init`/`tini` dependencies while guaranteeing CIX P1 teardown safety:

1. Traps `SIGTERM`, `SIGINT`, `SIGHUP`, and `SIGQUIT` before spawning the child.
2. Launches `tripi-server` (or the specified command) as a direct child and records `child_pid`.
3. On signal receipt, forwards the exact signal (`kill -TERM "$child_pid"`) and loops `wait "$child_pid"` across signal interruptions until the child completes its `TRIPI_SHUTDOWN_GRACE_MS` HTTP/SSE/NDJSON drain and accelerator teardown.
4. Propagates the child's exact exit code (`0` on clean `SIGTERM` drain, `2` on invalid config, etc.).
5. **NEVER sends `SIGKILL`.**

### 4.2 Orchestrator Escalation Behavior Matrix

| Orchestrator / Stop Command | Escalates to `SIGKILL` After Timeout? | Allowed Profile on CIX P1 | Safe Stop Configuration |
| :--- | :--- | :--- | :--- |
| **Default Docker (`docker stop`)** | **YES** (after `--time`) | `tripi-gpu-free` ONLY (unless stopped exclusively via `container-run.sh --stop`) | Use `packaging/container-run.sh --stop --engine docker --name <name>` (uses `docker kill --signal=SIGTERM` + bounded poll + `SIGINT`, zero `SIGKILL`) |
| **Default Podman (`podman stop`)** | **YES** (after `--time`) | `tripi-gpu-free` ONLY (unless stopped exclusively via `container-run.sh --stop` or Quadlet `SendSIGKILL=no`) | Use `packaging/container-run.sh --stop --engine podman --name <name>` |
| **Podman Quadlet + `systemd` (`SendSIGKILL=no`)** | **NO** (when configured below) | `tripi-accel` (after checklist passes) or `tripi-gpu-free` | `KillMode=control-group`, `KillSignal=SIGTERM`, `FinalKillSignal=SIGTERM`, `SendSIGKILL=no`, `TimeoutStopSec=60` (mirrors D2 `packaging/tripi-server.service`) |
| **Kubernetes / `containerd` / CRI-O** | **YES** (Kubelet unconditionally sends `SIGKILL` after `terminationGracePeriodSeconds`) | **`tripi-gpu-free` ONLY** | Do **not** mount `/dev/dri` or `/dev/aipu` in Kubelet-managed pods on CIX P1 |

### 4.3 Orchestrator Non-SIGKILL Verification Checklist

Complete **every** step below on a CIX P1 board before setting `TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1` or passing `--accel --confirm-no-sigkill`:

- [ ] **1. Verify PID 1 forwarding & clean idle drain (GPU-free first):**
  Start the container, confirm `GET http://127.0.0.1:8000/ready` returns HTTP `200`, issue your planned stop command, and verify container logs show `[tripi-entrypoint] received SIGTERM; forwarding SIGTERM to child pid=...` and clean exit status `0` within `TRIPI_SHUTDOWN_GRACE_MS`.
- [ ] **2. Verify busy SSE/NDJSON stream drain:**
  Open an active `/v1/chat/completions` (`"stream": true`) request, issue stop while tokens are streaming, confirm new inference requests receive HTTP `503` (`Retry-After: 1`), confirm the active stream completes cleanly, and confirm exit status `0` well inside the `60 s` stop window.
- [ ] **3. Verify controlled hung-process non-SIGKILL behavior (CPU-only test container):**
  Launch a temporary **GPU-free** test container running a child that ignores `SIGTERM` and `SIGINT` (e.g., `trap '' TERM INT; sleep 300`), invoke your orchestrator's stop path, wait past the stop timeout, and confirm:
  1. The orchestrator/wrapper **does NOT send `SIGKILL`** (container process remains alive and reported as hung rather than force-killed).
  2. The orchestrator **does NOT launch a duplicate container** while the prior process remains alive (`restart: "no"` / `KillMode=control-group` + `SendSIGKILL=no`).
  3. Clean up the CPU-only test container manually once verified.
- [ ] **4. Verify read-only weights & devfreq protection:**
  Confirm inside the running container that `/models` is mounted `ro`, `/var/lib/tripi` is writable by `tripi`, `id -u` is non-zero (`10001`), and `/sys` is read-only.
- [ ] **5. Verify single-owner `/dev/aipu` exclusivity:**
  Confirm no native `tripi-server.service` or second container holds `/dev/aipu` simultaneously (`systemctl is-active tripi-server.service` is `inactive`).

> **Mandatory Fallback Rule:** If Step 3 fails (the orchestrator sends `SIGKILL` after timeout), you **MUST** keep that deployment strictly in GPU-free mode (`--gpu-free` / `tripi-gpu-free`, `TRIPI_CONTAINER_SAFE_STOP_VERIFIED=0`).

---

## 5. Quick Launch & Safe Stop Examples

### 5.1 Wrapper Script (`packaging/container-run.sh`)

```bash
# Preview the default safe GPU-free command without executing:
packaging/container-run.sh --dry-run \
    --engine podman \
    --models-dir /srv/tripi/models \
    --state-dir /var/lib/tripi \
    --port 8000

# Launch default safe GPU-free container (works on any orchestrator):
packaging/container-run.sh --detach \
    --engine podman \
    --models-dir /srv/tripi/models \
    --state-dir /var/lib/tripi \
    --model /models/model.gguf \
    --port 8000

# Launch CIX P1 accelerated container ONLY after verifying Section 4.3:
RENDER_GID="$(getent group render | cut -d: -f3)"
VIDEO_GID="$(getent group video  | cut -d: -f3)"
packaging/container-run.sh --detach \
    --accel --confirm-no-sigkill \
    --engine podman \
    --render-gid "${RENDER_GID}" --video-gid "${VIDEO_GID}" \
    --models-dir /srv/tripi/models \
    --state-dir /var/lib/tripi \
    --model /models/model.gguf \
    --port 8000

# Guaranteed zero-SIGKILL graceful stop (SIGTERM -> bounded wait -> SIGINT; never SIGKILL):
packaging/container-run.sh --stop --engine podman --name tripi-server --stop-timeout 60
```

### 5.2 Compose Profiles (`packaging/compose.arm64.yml`)

```bash
# Safe GPU-free profile (loopback 127.0.0.1:8000, /models:ro, zero devices):
TRIPI_MODELS_DIR=/srv/tripi/models TRIPI_STATE_DIR=/var/lib/tripi \
    podman compose -f packaging/compose.arm64.yml --profile gpu-free up -d

# Opt-in accelerated profile (requires verified non-SIGKILL stop handling):
TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 \
TRIPI_MODELS_DIR=/srv/tripi/models TRIPI_STATE_DIR=/var/lib/tripi \
TRIPI_RENDER_GID="$(getent group render | cut -d: -f3)" \
TRIPI_VIDEO_GID="$(getent group video | cut -d: -f3)" \
    podman compose -f packaging/compose.arm64.yml --profile accel up -d
```

---

## 6. Native vs. Container Qualification Comparison Template

Before publishing an ARM64 container image release, execute paired measurements on a trusted **CIX P1 (Sky1 / CD8180)** board comparing the D2 native `.deb` (`tripi-server.service`) installation against both `tripi-gpu-free` and `tripi-accel` using identical model weights, SHA-256 hashes, prompt, seed, context limit, and clocks (`./scripts/perf_mode.sh on`, restoring `./scripts/perf_mode.sh off` on exit).

**Never fabricate hardware cells.** Every board measurement below remains `PENDING` until measured on CIX P1 hardware.

### 6.1 Native vs. Container Comparison Table (`PENDING`)

| Qualification Metric | Native `.deb` (`tripi-server.service`) | Container (`tripi-gpu-free`) | Container (`tripi-accel`) | Delta (`accel` vs. Native) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cold startup to `GET /ready` 200 (ms) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Idle RSS / PSS (MiB) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Loaded-model RSS / PSS (MiB) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Prefill throughput, warm `pp512` (tok/s) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Single-stream decode, `tg128` (tok/s) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Median TTFT (ms) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Idle graceful `SIGTERM` shutdown (ms, exit 0) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Busy SSE/NDJSON `SIGTERM` drain (ms, exit 0) | `PENDING` | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Controlled hung stop (zero `SIGKILL`, no duplicate) | `PENDING` | `PENDING` | `PENDING` | N/A | `PENDING` |
| `/models` `:ro` & `/sys/class/devfreq/*aipu*` RO check | `PENDING` | `PENDING` | `PENDING` | N/A | `PENDING` |

### 6.2 Verification Status Record

| Verification Scope | Command | Status | Notes |
| :--- | :--- | :---: | :--- |
| Portable host validation (`Dockerfile.arm64` lint, live PID 1 `SIGTERM`/`SIGINT` drain & exit-code propagation, GPU-free enforcement, `:ro` & devfreq guards, `container-run.sh --dry-run` & negative gates, `compose.arm64.yml` safety audit) | `bash tests/host/test_container_unit.sh` | `MEASURED` (host) | Runs without root, Docker daemon, or board hardware; zero `/tmp` leaks |
| Live CIX P1 ARM64 image build, Mesa/PanVK ICD & `/dev/aipu` attach, orchestrator non-SIGKILL checklist (Section 4.3), and native-vs-container benchmark comparison (Section 6.1) | `podman build --platform linux/arm64 -f packaging/Dockerfile.arm64 ...` + Sections 4.3 & 6.1 on CIX P1 | **`PENDING`** | Must be executed on trusted CIX P1 (Sky1 / CD8180) hardware and recorded below using the [`docs/CI_AND_TESTING.md`](CI_AND_TESTING.md) status enum |

### 6.3 Hardware Gate Record Template (per `docs/CI_AND_TESTING.md`)

```yaml
container_hardware_gate_record:
  status: PENDING # Allowed values: PENDING | FAILED | MEASURED
  date_utc: "PENDING"
  git_commit: "PENDING"
  git_dirty: false
  version: "1.16.1"
  board_profile: "CIX P1 (Sky1 / CD8180)"
  host_stack:
    kernel: "PENDING"
    aipu_driver: "PENDING"
    panthor_drm: "PENDING"
    container_engine: "PENDING"
    stop_mechanism: "PENDING"
  container_image:
    base_image: "PENDING"
    libvulkan1_version: "PENDING"
    mesa_vulkan_drivers_version: "PENDING"
    panvk_icd: "PENDING"
    image_digest: "PENDING"
  checks:
    arm64_image_build: PENDING
    panvk_vulkaninfo_inside_container: PENDING
    pid1_sigterm_idle_drain: PENDING
    pid1_sigterm_busy_sse_drain: PENDING
    hung_stop_zero_sigkill_verified: PENDING
    models_mount_ro_verified: PENDING
    devfreq_sysfs_ro_verified: PENDING
    native_vs_container_comparison: PENDING
```
