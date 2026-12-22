# TriPi End-to-End Deployment Validation Runbook (`docs/DEPLOYMENT_VALIDATION.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md) · [CI & Testing](CI_AND_TESTING.md) · [Auth & Security](AUTH_AND_SECURITY.md) · [Installation](INSTALLATION.md) · [Containers](CONTAINERS.md) · [Python Binding](PYTHON.md)

This guide documents **Phase 10 D8 — End-to-End Deployment-Level Validation** (`scripts/run_deploy_validation.sh` and `tests/host/test_deploy_validation_unit.sh`) for board-agnostic **CIX P1 (Sky1 / CD8180)** systems.

D8 closes the combined multi-model deployment milestone by validating that catalog parsing (`S3`), lease/eviction management (`S4`), multi-model API routing (`S5`), Ollama residency & admin control (`S6`), strict HTTP/1.1 framing & persistence (`H1`/`H5`), scoped multi-tenant authentication & quotas (`H2`), observability (`H3`), graceful `SIGTERM` drain (`H4`), native `.deb`/`systemd` packaging (`D2`), and optional Python ctypes (`D1`) and ARM64 container (`D3`) deployments operate cleanly together under realistic load, failure, and teardown conditions.

---

## 1. Critical CIX P1 Board Safety & Evidence Rules

Every run of `scripts/run_deploy_validation.sh` strictly enforces the CIX P1 (Sky1 / CD8180) safety invariants from [`AGENTS.md`](../AGENTS.md):

1. **NEVER force-kill (`SIGKILL` / `kill -9`) a potentially GPU-active process.**
   Server teardown strictly follows `SIGTERM` -> bounded `--grace-ms` wait -> `SIGINT` -> bounded second wait. If the server remains alive after both waits, the harness reports the live PID with `[BOARD-UNSAFE]`, marks `safety_invariants.board_unsafe = true`, leaves `safety_invariants.forced_kill_used = false`, exits non-zero, and leaves the hung process untouched for safe operator inspection or reboot.
2. **NEVER write to `/sys/class/devfreq/*aipu*`.**
   The harness never touches NPU devfreq sysfs (`safety_invariants.aipu_devfreq_touched = false`), and packaged/container audits enforce read-only kernel tunables (`ProtectKernelTunables=yes`, read-only `/sys`).
3. **Always restore normal board clocks after live CIX P1 runs.**
   Wrap any live CIX P1 benchmark or deployment validation run using `./scripts/perf_mode.sh on` with an `EXIT` trap invoking `./scripts/perf_mode.sh off`.
4. **Strict secret redaction in manifests and logs.**
   Generated `auth.json` files store **only** high-entropy `key_sha256` digests (never plaintext keys). Before writing `--out-manifest`, the harness recursively scrubs all registered secrets, sensitive CLI flags, and `Bearer` / `x-api-key` headers and runs a mandatory post-serialization byte scan; if any secret survives, manifest emission aborts non-zero.
5. **Never fabricate hardware measurements.**
   Offline `--dry-run` runs and x86_64 loopback mock runs explicitly record `hardware_milestone_status: "PENDING"`. Only an actual ARM64 CIX P1 run against compiled `tripi-server` binaries and real model weights can transition the milestone record below to `MEASURED`.

---

## 2. Harness CLI Reference (`scripts/run_deploy_validation.sh`)

```bash
scripts/run_deploy_validation.sh [options] [-- <extra tripi-server args>]
```

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--dry-run` | off | Validates strict S3 catalog & H2 auth schemas, sanitized command matrix, packaged/D1/D3 dry-run hooks, and secret redaction without launching inference. Marks `hardware_milestone_status: "PENDING"`. |
| `--mode native\|packaged\|container` | `native` | Selects validation profile: `native` (`./build/tripi-server`), `packaged` (`/usr/bin/tripi-server` + `tripi-server.service` safety audit), or `container` (D3 `packaging/container-run.sh` safe-stop & fail-closed checks). |
| `--server-bin <path>` | `./build/tripi-server` (or `/usr/bin/tripi-server` in `packaged`) | Path to `tripi-server` executable. |
| `--models-catalog <path>` | auto-generated | Existing strict S3 multi-model catalog JSON; if omitted, generates an ephemeral 2-CPU-role (+ optional accel pair + `fault-probe`) catalog in a `0700` temp directory. |
| `--auth-config <path>` | auto-generated | Existing strict H2 scoped auth JSON; if omitted, generates an ephemeral 2-tenant (`tenant-alpha`, `tenant-beta`) + `ops-admin` SHA-256 `auth.json` with high-entropy in-memory tokens. |
| `--model-a <path>` | `/models/tripi-cpu-chat-a.gguf` | Primary CPU model (`role: "chat"`, `device_policy: "cpu"`, `preload: true`). |
| `--model-b <path>` | `/models/tripi-cpu-complete-b.gguf` | Secondary independent CPU model (`role: "completion"`, `device_policy: "cpu"`, `preload: false`). |
| `--accel-model <path>` | unset | Optional CIX P1 accelerated candidate (`device_policy: "accel"`, `preload: false`). |
| `--accel-conflict-model <path>` | `--accel-model` | Optional second accelerated model ID (`accel-conflict`) used to verify `503` conflicting accelerator lease refusal. |
| `--python-client [<path>]` | disabled | Enables D1 Python ctypes ABI smoke hook (`bindings/python` or `libtripi_engine.so.1` directory). |
| `--container-script [<path>]` | `packaging/container-run.sh` in `container` mode | Enables D3 container `--dry-run`, `--stop --dry-run`, and fail-closed `--accel` verification hook. |
| `--d3-accel-verified` | off | Also validates D3 `--accel --confirm-no-sigkill --dry-run` launch plan. |
| `--out-manifest <path>` | unset | Writes atomic, strictly redacted JSON deployment manifest recording git commit, binary SHA-256s, config summary, RSS/device release telemetry, and per-step status. |
| `--host <ip>` / `--port <n\|0>` | `127.0.0.1` / `18980` | Loopback bind address and TCP port (`0` picks an ephemeral free loopback port). |
| `--grace-ms <ms>` | `30000` | `--shutdown-grace-ms` passed to `tripi-server` and bounded `SIGTERM` teardown wait. |
| `--model-drain-ms <ms>` | `30000` | `--model-drain-timeout-ms` passed to `tripi-server`. |
| `--keep-alive-ttl-s <sec>` | `2` | Short positive TTL duration used for the Ollama `keep_alive` background expiry check. |

---

## 3. Sequential D8 Validation Stages

| Stage ID | Scope Verified | Key Pass Criteria |
| :--- | :--- | :--- |
| `1_catalog_and_auth` | Strict S3 catalog + H2 scoped `auth.json` | Zero unknown/duplicate/NUL keys, absolute paths, unique IDs/aliases, `resident_bytes > 0`, 64-hex high-entropy `key_sha256` digests only, zero plaintext keys |
| `2_server_startup_and_lifecycle` | Server startup, `/health`, `/ready`, authz | `GET /ready` transitions cleanly to `200`; `GET /health` returns `200`; unauthenticated `/v1/models` & `/v1/admin/drain` return `401`; cross-tenant `X-Tenant-Id` spoof & non-admin drain return `403`; `packaged` mode audits `tripi-server.service` |
| `3_multitenant_api_and_snapshots` | 2-tenant OpenAI & Ollama isolation + snapshots | `GET /v1/models` & `GET /api/ps` report configured vs. loaded models **without forcing lazy load** of `model-b`; OpenAI `/v1/chat/completions`, `/v1/completions`, and Ollama `/api/chat`, `/api/generate` succeed across `tenant-alpha` & `tenant-beta` with zero wrong-context reuse |
| `4_resilience_residency_and_faults` | Saturation, disconnect, `keep_alive`, accel conflict, fault recovery | Burst hits `429`/`503` while `/health` & `/metrics` stay `200`; mid-stream SSE & NDJSON TCP abort releases leases cleanly; non-admin `keep_alive: 0` denied `403`; admin `keep_alive: -1` pins, positive TTL evicts, `keep_alive: 0` unloads with observed RAM/reservation release; conflicting accel candidate returns `503` and releases device reservations to `0`; `fault-probe` returns `500` while healthy models stay operational |
| `5_admin_metrics_and_graceful_sigterm` | Admin ops, concurrent scrapes, live-stream `SIGTERM` | Concurrent `GET /metrics` & `GET /metrics/prometheus` scrapes return zero errors during churn; `POST /v1/admin/drain` returns idempotent `202`, sets `GET /ready` to `503`, and rejects new OpenAI/Ollama admissions with `503`; `POST /v1/admin/resume` restores `200`; `POST /v1/admin/models/{id}/reload` advances `generation`; `SIGTERM` during live SSE + NDJSON streams refuses new admissions and exits `0` within grace with `forced_kill_used: false` |
| `6_d1_python_hook` | Optional D1 Python ctypes client | Verifies `tripi` package import, exact LP64 ABI struct sizes (`64/56/144/88/128` bytes), and DSO ABI negotiation when `libtripi_engine.so.1` is present |
| `7_d3_container_hook` | Optional D3 ARM64 container safety | Verifies `container-run.sh --dry-run --gpu-free` hardening flags, `--stop --dry-run` `SIGTERM -> SIGINT` zero-forced-kill plan, and fail-closed rejection of `--accel` without `--confirm-no-sigkill` |

---

## 4. Portable Host Verification (No Board Hardware Required)

Run the offline dry-run and full host loopback unit suite on x86_64 or ARM64 development hosts:

```bash
# Quick offline dry-run check across native, packaged, and container modes:
bash scripts/run_deploy_validation.sh --dry-run
bash scripts/run_deploy_validation.sh --dry-run --mode packaged
bash scripts/run_deploy_validation.sh --dry-run --mode container \
    --python-client bindings/python \
    --container-script packaging/container-run.sh \
    --accel-model /models/gemma4-accel.gguf \
    --out-manifest /tmp/tripi_d8_dryrun_manifest.json

# Full portable host unit suite (static safety audit, schema/negative gates,
# secret redaction audit, live 127.0.0.1 mock-HTTP E2E, hung-server non-SIGKILL
# check, and zero /tmp or orphan-process leak check):
bash tests/host/test_deploy_validation_unit.sh
```

---

## 5. Live CIX P1 (Sky1 / CD8180) 2-Model + Accelerated Runbook

Execute on a trusted **CIX P1 (Sky1 / CD8180)** board once hardware access is available, with real GGUF/TNPU checkpoints on local storage:

```bash
# 1. Build release binaries (or install the D2 .deb package for --mode packaged):
make -j8 WERROR=1
make wheel   # optional: for D1 Python ctypes hook

# 2. Enable performance mode with guaranteed restoration trap:
trap './scripts/perf_mode.sh off' EXIT
./scripts/perf_mode.sh on

# 3. Run native 2-CPU-model + optional 1-accelerated-candidate validation:
bash scripts/run_deploy_validation.sh \
    --mode native \
    --server-bin ./build/tripi-server \
    --model-a /path/to/cpu-chat-model.gguf \
    --model-b /path/to/cpu-completion-model.gguf \
    --accel-model /path/to/gemma4-e2b-accel.gguf \
    --python-client ./build \
    --container-script packaging/container-run.sh \
    --grace-ms 30000 \
    --model-drain-ms 30000 \
    --keep-alive-ttl-s 5 \
    --out-manifest bench/d8_deploy_validation_native.json

# 4. Run packaged mode against installed /usr/bin/tripi-server + tripi-server.service:
bash scripts/run_deploy_validation.sh \
    --mode packaged \
    --server-bin /usr/bin/tripi-server \
    --model-a /path/to/cpu-chat-model.gguf \
    --model-b /path/to/cpu-completion-model.gguf \
    --accel-model /path/to/gemma4-e2b-accel.gguf \
    --out-manifest bench/d8_deploy_validation_packaged.json

# 5. Verify zero secret leakage and inspect manifest summary:
python3 -m json.tool bench/d8_deploy_validation_native.json | grep -E 'overall_status|hardware_milestone_status|forced_kill_used|board_unsafe|secret_redaction_verified|rss_mib|device_reservations'
```

> **Note for D3 container qualification:** Keep `--gpu-free` unless the non-forced-kill orchestrator checklist in [`docs/CONTAINERS.md`](CONTAINERS.md) Section 4.3 has passed on the target CIX P1 board.

---

## 6. CIX P1 Hardware Milestone Evidence (`MEASURED` Native 2-Model)

Status values follow [`docs/CI_AND_TESTING.md`](CI_AND_TESTING.md): `PENDING` | `FAILED` | `MEASURED`.

### Current Verification Status

| Scope | Command | Status | Notes |
| :--- | :--- | :---: | :--- |
| Portable host validation (`--dry-run` + schema/redaction + live loopback mock-HTTP E2E + hung-server non-forced-kill test) | `bash tests/host/test_deploy_validation_unit.sh` | `MEASURED` (host & ARM64 `11/11`) | Runs on x86_64/ARM64 without external services; zero `/tmp` leaks |
| Live CIX P1 2-CPU-model native deployment validation (`ERNIE-4.5-0.3B-PT-Q8_0` + `LFM3-1.7B-Q4_K_M` + D1 Python & D3 container hooks) | `bash scripts/run_deploy_validation.sh --mode native --grace-ms 5000 --keep-alive-ttl-s 2 ...` on CIX P1 (`0c34462`) | **`MEASURED`** (`7/7` PASS) | `RC=0`, `overall_status=PASS`, `forced_kill_used=false`, `board_unsafe=false`, `perf_mode.sh off` verified |
| Live CIX P1 `--mode packaged` (`.deb` + `tripi-server.service`) & accelerated-lease conflict pair (`Gemma-4` NPU/GPU) | `bash scripts/run_deploy_validation.sh --mode packaged ...` on CIX P1 | **`PENDING`** | Requires installed `.deb` service + NPU/GPU-attached `--accel-model` (see downgrade note below) |

### Live CIX P1 Native 2-CPU-Model Stage Timings (`0c34462`, `MEASURED`)

Executed on a 32 GB CIX P1 (Sky1 / CD8180) board with `./scripts/perf_mode.sh on` (restored `off` via `EXIT/INT/TERM` trap) against live `./build/tripi-server`, `ERNIE-4.5-0.3B-PT-Q8_0` (Model A), `LFM3-1.7B-Q4_K_M` (Model B), D1 Python ctypes hook, and D3 container safety hook (`--grace-ms 5000 --keep-alive-ttl-s 2`):

| Stage ID | Result | Measured Duration |
| :--- | :---: | ---: |
| `1_catalog_and_auth` | `PASS` | `0.7 ms` |
| `2_server_startup_and_lifecycle` | `PASS` | `363.8 ms` |
| `3_multitenant_api_and_snapshots` | `PASS` | `4,597.5 ms` |
| `4_resilience_residency_and_faults` | `PASS` | `6,025.0 ms` |
| `5_admin_metrics_and_graceful_sigterm` | `PASS` | `2,579.6 ms` |
| `6_d1_python_hook` | `PASS` | `82.1 ms` |
| `7_d3_container_hook` | `PASS` | `175.5 ms` |

- **Safety & lifecycle verdict:** `overall_status=PASS`, `hardware_milestone_status=MEASURED`, `forced_kill_used=false`, `board_unsafe=false`, `aipu_devfreq_touched=false`, `perf_mode_restored_off=true`.
- **Honest S2 accelerator-downgrade observation (`--accel-model ERNIE-4.5-0.3B-PT-Q4_K_M`):** An additional live run supplying `--accel-model ERNIE-4.5-0.3B-PT-Q4_K_M` passed `6/7` stages, while Stage 4's accelerator-conflict probe received HTTP `200` instead of `503` because `ERNIE-4.5-0.3B` has no Zhouyi V3 NPU or Mali-G720 GPU-head attachment, so S2 `tripi_dev_lease_downgrade_to_cpu()` legitimately downgraded the lease to CPU-only rather than holding a conflicting accelerator reservation. To exercise Stage 4's `503` accelerator-conflict path, pass an NPU/GPU-attached model (such as a Gemma-4 TNPU bundle) as `--accel-model`.

### Hardware Evidence Record (`0c34462`, Native 2-CPU-Model)

```yaml
d8_deployment_milestone_record:
  status: MEASURED # Allowed values: PENDING | FAILED | MEASURED
  git_commit: "0c34462"
  git_dirty: false
  tripi_version: "1.15.2"
  board_profile: "CIX P1 (Sky1 / CD8180), 32 GB RAM"
  software_stack:
    packaging_mode: "native" # packaged mode remains PENDING
  catalog_models:
    model_a_cpu_chat:
      id: "ERNIE-4.5-0.3B-PT-Q8_0"
    model_b_cpu_completion:
      id: "LFM3-1.7B-Q4_K_M"
    accel_candidate:
      id: "PENDING (NPU/GPU-attached pair; ERNIE-4.5-0.3B-PT-Q4_K_M legitimately CPU-downgraded by S2)"
  stages:
    "1_catalog_and_auth": "PASS (0.7 ms)"
    "2_server_startup_and_lifecycle": "PASS (363.8 ms)"
    "3_multitenant_api_and_snapshots": "PASS (4597.5 ms)"
    "4_resilience_residency_and_faults": "PASS (6025.0 ms)"
    "5_admin_metrics_and_graceful_sigterm": "PASS (2579.6 ms)"
    "6_d1_python_hook": "PASS (82.1 ms)"
    "7_d3_container_hook": "PASS (175.5 ms)"
  safety_invariants:
    forced_kill_used: false
    board_unsafe: false
    aipu_devfreq_touched: false
    secret_redaction_verified: true
    perf_mode_restored_off: true
  notes: "Live CIX P1 native 2-CPU-model + D1/D3 run 7/7 PASS (RC=0, overall_status=PASS). Packaged .deb/systemd run and NPU/GPU-attached accel-conflict run remain PENDING."
```
