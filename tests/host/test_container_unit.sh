#!/usr/bin/env bash
# tests/host/test_container_unit.sh - Portable host validation suite for TriPi D3
# ARM64 container packaging, pure-bash PID 1 signal forwarding, GPU-free safety
# enforcement, read-only weights / devfreq guards, container-run.sh CLI gates,
# compose.arm64.yml invariants, and board-agnostic docs/CONTAINERS.md checks.
#
# Cleans up every temporary artifact under /tmp on exit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_container_unit.XXXXXX)"
trap 'chmod -R u+w "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT

DOCKERFILE="$ROOT/packaging/Dockerfile.arm64"
ENTRYPOINT="$ROOT/packaging/container-entrypoint.sh"
COMPOSE="$ROOT/packaging/compose.arm64.yml"
RUN_WRAPPER="$ROOT/packaging/container-run.sh"
DOC="$ROOT/docs/CONTAINERS.md"

PASS=0
FAIL=0

pass() {
    PASS=$((PASS + 1))
    printf '  [PASS] %s\n' "$1"
}

fail() {
    FAIL=$((FAIL + 1))
    printf '  [FAIL] %s\n' "$1" >&2
}

echo "=== TriPi D3 ARM64 Container Packaging & Non-SIGKILL Safety Unit Suite ==="

# ---------------------------------------------------------------------------
# 1. Dockerfile.arm64, script permissions, bash -n syntax, & board-agnostic hygiene
# ---------------------------------------------------------------------------
echo "== [1/5] Validating packaging/Dockerfile.arm64, script syntax, and CIX P1 safety hygiene"

if [[ -x "$ENTRYPOINT" && -x "$RUN_WRAPPER" && -x "$ROOT/tests/host/test_container_unit.sh" ]]; then
    pass "1a. Executable bits set on container-entrypoint.sh, container-run.sh, and test_container_unit.sh"
else
    fail "1a. Missing executable bit (+x) on one or more D3 shell scripts"
fi

if bash -n "$ENTRYPOINT" \
    && bash -n "$RUN_WRAPPER" \
    && bash -n "$ROOT/tests/host/test_container_unit.sh"; then
    pass "1b. bash -n syntax check passes for all D3 shell scripts"
else
    fail "1b. bash -n syntax check failed"
fi

if python3 - "$DOCKERFILE" "$ENTRYPOINT" "$COMPOSE" "$RUN_WRAPPER" "$DOC" <<'PYEOF'
import os, re, sys

dockerfile, entrypoint, compose, run_wrapper, doc = sys.argv[1:6]
df_raw = open(dockerfile, encoding="utf-8").read()
errors = []

# Ensure `make install` in builder stage carries the same LTO/WERROR/USE_CCACHE/parallel flags
install_match = re.search(r"make\b[^\n;]*?(?:\\\n[^\n;]*?)*\binstall\b", df_raw)
if not install_match:
    errors.append("Dockerfile: missing `make ... install` invocation in builder stage")
else:
    inst_block = install_match.group(0)
    for req_flag in ('-j"$(nproc)"', 'USE_CCACHE=0', 'LTO="${TRIPI_LTO}"', 'WERROR="${TRIPI_WERROR}"'):
        if req_flag not in inst_block:
            errors.append(f"Dockerfile: `make install` missing build flag {req_flag} (prevents stamp mismatch/serial rebuild)")

# Multi-stage linux/arm64 build checks
from_lines = [ln.strip() for ln in df_raw.splitlines() if re.match(r"^FROM\b", ln.strip(), re.I)]
if len(from_lines) < 2:
    errors.append(f"Dockerfile: expected multi-stage build (>=2 FROM), got {len(from_lines)}")
for fl in from_lines:
    if "--platform=linux/arm64" not in fl:
        errors.append(f"Dockerfile: FROM must explicitly target --platform=linux/arm64: {fl}")

if not re.search(r"\bAS\s+builder\b", df_raw) or not re.search(r"\bAS\s+runtime\b", df_raw):
    errors.append("Dockerfile: expected named builder and runtime stages")

# Mesa / PanVK / Vulkan ICD loader & driver version check
for required in ("libvulkan1", "mesa-vulkan-drivers", "/usr/share/vulkan/icd.d", "26.2.7", "panvk"):
    if required.lower() not in df_raw.lower():
        errors.append(f"Dockerfile: missing Mesa/PanVK/Vulkan check token: {required}")

# Read-only /models and writable /var/lib/tripi
if "/models" not in df_raw or "/var/lib/tripi" not in df_raw:
    errors.append("Dockerfile: must configure /models and /var/lib/tripi")

# Non-root USER tripi as final USER directive
user_lines = [ln.strip() for ln in df_raw.splitlines() if re.match(r"^USER\s+", ln.strip())]
if not user_lines:
    errors.append("Dockerfile: missing USER directive")
elif user_lines[-1] not in ("USER tripi", "USER tripi:tripi"):
    errors.append(f"Dockerfile: final USER must be non-root 'tripi' (got '{user_lines[-1]}')")

# STOPSIGNAL SIGTERM
if not re.search(r"^STOPSIGNAL\s+SIGTERM\s*$", df_raw, re.M):
    errors.append("Dockerfile: missing exact 'STOPSIGNAL SIGTERM'")

# HEALTHCHECK against /ready
hc_match = re.search(r"^HEALTHCHECK\b.*(?:\n[ \t]+.*)*", df_raw, re.M)
if not hc_match or "/ready" not in hc_match.group(0):
    errors.append("Dockerfile: missing HEALTHCHECK probing /ready")

# ENTRYPOINT exact form
if not re.search(r'^ENTRYPOINT\s+\["/usr/local/bin/container-entrypoint\.sh"\]\s*$', df_raw, re.M):
    errors.append('Dockerfile: missing ENTRYPOINT ["/usr/local/bin/container-entrypoint.sh"]')

# Static scan across all D3 packaging files: zero forced-kill invocation & zero active devfreq path
for fp in (dockerfile, entrypoint, compose, run_wrapper):
    raw = open(fp, encoding="utf-8").read()
    for idx, ln in enumerate(raw.splitlines(), 1):
        code = ln.split("#", 1)[0]
        if re.search(r"\b(kill\s+-9|kill\s+-KILL|timeout\s+-k)\b", code):
            errors.append(f"{os.path.basename(fp)}:{idx}: forbidden forced-kill escalation in active line")
        if "/sys/class/devfreq" in code:
            errors.append(f"{os.path.basename(fp)}:{idx}: forbidden active /sys/class/devfreq reference")

# Board-agnostic check across all 5 D3 files (no LAN hostnames, SSH hosts, or private IPs)
forbidden_host_patterns = [
    (r"\bssh\s+[a-z0-9._-]+@", "hardcoded SSH user@host"),
    (r"\b192\.168\.[0-9]+\.[0-9]+\b", "private LAN IP"),
    (r"\b[a-z0-9-]+\.local\b", "mDNS .local hostname"),
    (r"(?i)\borange\s*pi\b", "single SBC brand mention"),
    (r"(?i)\borion\s*o6", "single SBC brand mention"),
]
for fp in (dockerfile, entrypoint, compose, run_wrapper, doc):
    raw = open(fp, encoding="utf-8").read()
    for pat, label in forbidden_host_patterns:
        if re.search(pat, raw):
            errors.append(f"{os.path.basename(fp)}: board-agnostic violation ({label})")

if errors:
    for e in errors:
        sys.stderr.write(f"VALIDATION ERROR: {e}\n")
    sys.exit(1)
PYEOF
then
    pass "1c. Dockerfile.arm64 passes multi-stage ARM64, Mesa/PanVK, non-root tripi, STOPSIGNAL SIGTERM, /ready HEALTHCHECK, zero-SIGKILL, and board-agnostic checks"
else
    fail "1c. Dockerfile.arm64 or board-agnostic safety validation failed"
fi

# ---------------------------------------------------------------------------
# 2. Live PID 1 signal forwarding, 200ms drain, exit codes, GPU-free & mount/devfreq guards
# ---------------------------------------------------------------------------
echo "== [2/5] Running live PID 1 signal-forwarding, drain, GPU-free, and mount/devfreq tests"

MOCK_CHILD="$TMP/mock_child.sh"
cat > "$MOCK_CHILD" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
ENV_OUT="$1"
READY_FILE="$2"
LOG_FILE="$3"
DRAIN_SEC="${4:-0.2}"
EXIT_CODE="${5:-0}"
shift 5 || true

{
    printf 'TRIPI_GPU=%s\n' "${TRIPI_GPU-<unset>}"
    printf 'TRIPI_NPU=%s\n' "${TRIPI_NPU-<unset>}"
    printf 'SAFE_STOP=%s\n' "${TRIPI_CONTAINER_SAFE_STOP_VERIFIED-<unset>}"
    printf 'ARGS=%s\n' "$*"
} > "$ENV_OUT"

on_term() {
    printf 'RECEIVED_SIGTERM\n' >> "$LOG_FILE"
    sleep "$DRAIN_SEC"
    printf 'DRAIN_COMPLETE_TERM\n' >> "$LOG_FILE"
    exit "$EXIT_CODE"
}

on_int() {
    printf 'RECEIVED_SIGINT\n' >> "$LOG_FILE"
    sleep "$DRAIN_SEC"
    printf 'DRAIN_COMPLETE_INT\n' >> "$LOG_FILE"
    exit "$EXIT_CODE"
}

trap on_term TERM
trap on_int  INT

printf 'STARTED pid=%s\n' "$$" > "$LOG_FILE"
printf 'READY\n' > "$READY_FILE"

while true; do
    sleep 0.05 &
    wait $! || true
done
EOF
chmod 0755 "$MOCK_CHILD"

# Prepare clean read-only models dir + clean read-only mock sysfs so host environment never interferes
RO_MODELS="$TMP/models_ro"
RW_MODELS="$TMP/models_rw"
STATE_DIR="$TMP/state"
SYSFS_RO="$TMP/sysfs_ro"
SYSFS_RW="$TMP/sysfs_rw"
mkdir -p "$RO_MODELS" "$RW_MODELS" "$STATE_DIR" \
    "$SYSFS_RO/class/devfreq/14260000.aipu" \
    "$SYSFS_RW/class/devfreq/14260000.aipu"
printf 'performance\n' > "$SYSFS_RO/class/devfreq/14260000.aipu/governor"
printf 'performance\n' > "$SYSFS_RW/class/devfreq/14260000.aipu/governor"
chmod 0444 "$SYSFS_RO/class/devfreq/14260000.aipu/governor"
chmod 0555 "$SYSFS_RO/class/devfreq/14260000.aipu" "$SYSFS_RO/class/devfreq" "$RO_MODELS"

# 2a. Default startup (SAFE_STOP unset): overrides TRIPI_GPU=1 TRIPI_NPU=1 -> 0,
#     forwards SIGTERM, waits for 200ms child drain, exits 0 cleanly.
ENV_2A="$TMP/env_2a.txt"
RDY_2A="$TMP/rdy_2a.txt"
LOG_2A="$TMP/log_2a.txt"
EP_ERR_2A="$TMP/ep_2a.err"

TRIPI_MODELS_DIR="$RO_MODELS" \
TRIPI_STATE_DIR="$STATE_DIR" \
TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
TRIPI_GPU=1 \
TRIPI_NPU=1 \
    env -u TRIPI_CONTAINER_SAFE_STOP_VERIFIED \
    "$ENTRYPOINT" "$MOCK_CHILD" "$ENV_2A" "$RDY_2A" "$LOG_2A" "0.2" "0" \
    2>"$EP_ERR_2A" &
EP_PID=$!

for _ in $(seq 1 100); do
    [[ -f "$RDY_2A" ]] && break
    sleep 0.02
done

if [[ ! -f "$RDY_2A" ]]; then
    kill -TERM "$EP_PID" 2>/dev/null || true
    wait "$EP_PID" 2>/dev/null || true
    fail "2a. Mock child failed to reach READY under container-entrypoint.sh"
else
    T_START_MS="$(python3 -c 'import time; print(int(time.monotonic()*1000))')"
    kill -TERM "$EP_PID"
    EP_RC=0
    wait "$EP_PID" || EP_RC=$?
    T_END_MS="$(python3 -c 'import time; print(int(time.monotonic()*1000))')"
    ELAPSED_MS=$((T_END_MS - T_START_MS))

    if [[ "$EP_RC" -eq 0 ]] \
        && [[ "$ELAPSED_MS" -ge 150 ]] \
        && grep -q '^RECEIVED_SIGTERM$' "$LOG_2A" \
        && grep -q '^DRAIN_COMPLETE_TERM$' "$LOG_2A" \
        && grep -q '^TRIPI_GPU=0$' "$ENV_2A" \
        && grep -q '^TRIPI_NPU=0$' "$ENV_2A" \
        && grep -qi 'GPU-free' "$EP_ERR_2A" \
        && grep -qi 'SIGKILL' "$EP_ERR_2A"; then
        pass "2a. Live PID 1 SIGTERM forwarding: 200ms drain completed (${ELAPSED_MS}ms), exit=0, TRIPI_GPU=0 & TRIPI_NPU=0 enforced with CIX P1 diagnostic"
    else
        echo "--- entrypoint stderr ---" >&2
        cat "$EP_ERR_2A" >&2
        echo "--- child env ---" >&2
        cat "$ENV_2A" >&2
        echo "--- child log ---" >&2
        cat "$LOG_2A" >&2
        fail "2a. Live PID 1 SIGTERM drain/GPU-free check failed (rc=${EP_RC} elapsed=${ELAPSED_MS}ms)"
    fi
fi

# 2b. Live SIGINT forwarding & non-zero exit-code propagation (exit 42).
# Use `set -m` around background launch to mirror runc/crun spawning PID 1 with
# SIGINT=SIG_DFL (non-interactive POSIX `&` without `set -m` sets SIGINT=SIG_IGN).
ENV_2B="$TMP/env_2b.txt"
RDY_2B="$TMP/rdy_2b.txt"
LOG_2B="$TMP/log_2b.txt"

set -m
TRIPI_MODELS_DIR="$RO_MODELS" \
TRIPI_STATE_DIR="$STATE_DIR" \
TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
    "$ENTRYPOINT" "$MOCK_CHILD" "$ENV_2B" "$RDY_2B" "$LOG_2B" "0.1" "42" \
    </dev/null 2>"$TMP/ep_2b.err" &
EP_PID=$!
set +m

for _ in $(seq 1 100); do
    [[ -f "$RDY_2B" ]] && break
    sleep 0.02
done
kill -INT "$EP_PID"
EP_RC=0
for _ in $(seq 1 100); do
    kill -0 "$EP_PID" 2>/dev/null || break
    sleep 0.05
done
if kill -0 "$EP_PID" 2>/dev/null; then
    kill -TERM "$EP_PID" 2>/dev/null || true
    wait "$EP_PID" || EP_RC=$?
    fail "2b. Live SIGINT timed out waiting for entrypoint to exit"
else
    wait "$EP_PID" || EP_RC=$?
    if [[ "$EP_RC" -eq 42 ]] \
        && grep -q '^RECEIVED_SIGINT$' "$LOG_2B" \
        && grep -q '^DRAIN_COMPLETE_INT$' "$LOG_2B"; then
        pass "2b. Live SIGINT forwarding + exact child exit-code propagation (exit=42) PASS"
    else
        fail "2b. Live SIGINT / exit-code propagation failed (got rc=${EP_RC})"
    fi
fi

# 2c. TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 allows accelerated env (TRIPI_GPU=1 TRIPI_NPU=1),
#     while explicit --gpu-free STILL overrides back to 0 even when SAFE_STOP_VERIFIED=1!
ENV_2C1="$TMP/env_2c1.txt"
RDY_2C1="$TMP/rdy_2c1.txt"
LOG_2C1="$TMP/log_2c1.txt"
TRIPI_MODELS_DIR="$RO_MODELS" \
TRIPI_STATE_DIR="$STATE_DIR" \
TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 \
TRIPI_GPU=1 \
TRIPI_NPU=1 \
    "$ENTRYPOINT" "$MOCK_CHILD" "$ENV_2C1" "$RDY_2C1" "$LOG_2C1" "0.05" "0" \
    2>"$TMP/ep_2c1.err" &
EP_PID=$!
for _ in $(seq 1 100); do [[ -f "$RDY_2C1" ]] && break; sleep 0.02; done
kill -TERM "$EP_PID"
RC_2C1=0; wait "$EP_PID" || RC_2C1=$?

ENV_2C2="$TMP/env_2c2.txt"
RDY_2C2="$TMP/rdy_2c2.txt"
LOG_2C2="$TMP/log_2c2.txt"
TRIPI_MODELS_DIR="$RO_MODELS" \
TRIPI_STATE_DIR="$STATE_DIR" \
TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 \
TRIPI_GPU=1 \
TRIPI_NPU=1 \
    "$ENTRYPOINT" --gpu-free "$MOCK_CHILD" "$ENV_2C2" "$RDY_2C2" "$LOG_2C2" "0.05" "0" \
    2>"$TMP/ep_2c2.err" &
EP_PID=$!
for _ in $(seq 1 100); do [[ -f "$RDY_2C2" ]] && break; sleep 0.02; done
kill -TERM "$EP_PID"
RC_2C2=0; wait "$EP_PID" || RC_2C2=$?

if [[ "$RC_2C1" -eq 0 && "$RC_2C2" -eq 0 ]] \
    && grep -q '^TRIPI_GPU=1$' "$ENV_2C1" \
    && grep -q '^TRIPI_NPU=1$' "$ENV_2C1" \
    && grep -q '^TRIPI_GPU=0$' "$ENV_2C2" \
    && grep -q '^TRIPI_NPU=0$' "$ENV_2C2"; then
    pass "2c. TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 preserves TRIPI_GPU=1/TRIPI_NPU=1; --gpu-free overrides to 0/0"
else
    fail "2c. SAFE_STOP_VERIFIED / --gpu-free matrix failed (rc1=$RC_2C1 rc2=$RC_2C2)"
fi

# 2d. Read-only weights mount enforcement & devfreq write-exposure refusal
if TRIPI_MODELS_DIR="$RW_MODELS" \
   TRIPI_STATE_DIR="$STATE_DIR" \
   TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
   "$ENTRYPOINT" true >"$TMP/ep_rw_models.out" 2>"$TMP/ep_rw_models.err"; then
    fail "2d1. Writable TRIPI_MODELS_DIR was NOT rejected"
else
    if grep -qi 'WRITABLE' "$TMP/ep_rw_models.err" && grep -q ':ro' "$TMP/ep_rw_models.err"; then
        pass "2d1. Writable model weights directory cleanly rejected (fail-closed :ro guard)"
    else
        fail "2d1. Writable TRIPI_MODELS_DIR failed without expected diagnostic"
    fi
fi

if TRIPI_MODELS_DIR="$RO_MODELS" \
   TRIPI_STATE_DIR="$STATE_DIR" \
   TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RW" \
   "$ENTRYPOINT" true >"$TMP/ep_rw_df.out" 2>"$TMP/ep_rw_df.err"; then
    fail "2d2. Writable AIPU devfreq sysfs exposure was NOT rejected"
else
    if grep -qi 'devfreq' "$TMP/ep_rw_df.err"; then
        pass "2d2. Writable AIPU devfreq sysfs exposure cleanly rejected (fail-closed CIX P1 guard)"
    else
        fail "2d2. Writable devfreq failed without expected diagnostic"
    fi
fi

# 2d3. Mount-table ro detection: even with 0755 permissions, a mount marked `ro` in mounts file passes
RW_MODELS_REAL="$(cd "$RW_MODELS" && pwd -P)"
MOCK_MOUNTS_RO="$TMP/mock_mounts_ro"
printf 'tmpfs %s tmpfs ro,nosuid,nodev,relatime 0 0\n' "$RW_MODELS_REAL" > "$MOCK_MOUNTS_RO"
if TRIPI_MODELS_DIR="$RW_MODELS" \
   TRIPI_STATE_DIR="$STATE_DIR" \
   TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
   TRIPI_CONTAINER_MOUNTS_FILE="$MOCK_MOUNTS_RO" \
   "$ENTRYPOINT" true >"$TMP/ep_ro_mnt.out" 2>"$TMP/ep_ro_mnt.err" \
   && grep -q 'mount=ro' "$TMP/ep_ro_mnt.err"; then
    pass "2d3. Mount-table read-only (:ro) verification passes via mounts inspection"
else
    fail "2d3. Mount-table read-only verification failed"
fi

# 2e. Wrapping tripi-server injects --cpu-only in GPU-free mode, rejects --npu-force in GPU-free,
#     and omits --cpu-only when SAFE_STOP_VERIFIED=1
mkdir -p "$TMP/fakebin"
cat > "$TMP/fakebin/tripi-server" <<'EOF'
#!/usr/bin/env bash
printf 'TRIPI_GPU=%s TRIPI_NPU=%s ARGS=%s\n' "${TRIPI_GPU:-}" "${TRIPI_NPU:-}" "$*"
exit 0
EOF
chmod 0755 "$TMP/fakebin/tripi-server"

OUT_2E1="$(TRIPI_MODELS_DIR="$RO_MODELS" TRIPI_STATE_DIR="$STATE_DIR" TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
    TRIPI_SERVER_BIN="$TMP/fakebin/tripi-server" \
    env -u TRIPI_CONTAINER_SAFE_STOP_VERIFIED \
    "$ENTRYPOINT" --model /models/test.gguf 2>/dev/null)"

OUT_2E2="$(TRIPI_MODELS_DIR="$RO_MODELS" TRIPI_STATE_DIR="$STATE_DIR" TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
    TRIPI_SERVER_BIN="$TMP/fakebin/tripi-server" \
    TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 \
    "$ENTRYPOINT" --model /models/test.gguf 2>/dev/null)"

NPU_FORCE_REJECTED=0
if ! TRIPI_MODELS_DIR="$RO_MODELS" TRIPI_STATE_DIR="$STATE_DIR" TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
    TRIPI_SERVER_BIN="$TMP/fakebin/tripi-server" \
    env -u TRIPI_CONTAINER_SAFE_STOP_VERIFIED \
    "$ENTRYPOINT" --npu-force --model /models/test.gguf >/dev/null 2>&1; then
    NPU_FORCE_REJECTED=1
fi

NPU_FORCE_ENV_REJECTED=0
if ! TRIPI_MODELS_DIR="$RO_MODELS" TRIPI_STATE_DIR="$STATE_DIR" TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
    TRIPI_SERVER_BIN="$TMP/fakebin/tripi-server" \
    TRIPI_EXTRA_ARGS="--npu-force" \
    env -u TRIPI_CONTAINER_SAFE_STOP_VERIFIED \
    "$ENTRYPOINT" --model /models/test.gguf >/dev/null 2>&1; then
    NPU_FORCE_ENV_REJECTED=1
fi

# GPU-free bypass regressions: --vision-gpu-frac 0.5 and --cpu-only --gpu-head-frac 0.5
# MUST be neutralized by trailing --cpu-only --vision-gpu-frac 0 --no-vpu at the end of argv!
OUT_2E_VIS="$(TRIPI_MODELS_DIR="$RO_MODELS" TRIPI_STATE_DIR="$STATE_DIR" TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
    TRIPI_SERVER_BIN="$TMP/fakebin/tripi-server" \
    env -u TRIPI_CONTAINER_SAFE_STOP_VERIFIED \
    "$ENTRYPOINT" --model /models/test.gguf --vision-gpu-frac 0.5 --vpu 2>/dev/null)"

OUT_2E_HEAD="$(TRIPI_MODELS_DIR="$RO_MODELS" TRIPI_STATE_DIR="$STATE_DIR" TRIPI_CONTAINER_SYSFS_ROOT="$SYSFS_RO" \
    TRIPI_SERVER_BIN="$TMP/fakebin/tripi-server" \
    env -u TRIPI_CONTAINER_SAFE_STOP_VERIFIED \
    "$ENTRYPOINT" --model /models/test.gguf --cpu-only --gpu-head-frac 0.5 2>/dev/null)"

if grep -q 'TRIPI_GPU=0 TRIPI_NPU=0' <<< "$OUT_2E1" \
    && grep -q -- '--cpu-only --vision-gpu-frac 0 --no-vpu$' <<< "$OUT_2E1" \
    && grep -q -- '--shutdown-grace-ms 30000' <<< "$OUT_2E1" \
    && grep -q 'TRIPI_GPU=1 TRIPI_NPU=1' <<< "$OUT_2E2" \
    && ! grep -q -- '--cpu-only' <<< "$OUT_2E2" \
    && [[ "$NPU_FORCE_REJECTED" -eq 1 && "$NPU_FORCE_ENV_REJECTED" -eq 1 ]] \
    && grep -q -- '--vision-gpu-frac 0.5 --vpu .*--cpu-only --vision-gpu-frac 0 --no-vpu$' <<< "$OUT_2E_VIS" \
    && grep -q -- '--cpu-only --gpu-head-frac 0.5 .*--cpu-only --vision-gpu-frac 0 --no-vpu$' <<< "$OUT_2E_HEAD"; then
    pass "2e. Wrapping tripi-server rejects --npu-force (CLI & TRIPI_EXTRA_ARGS), neutralizes --vision-gpu-frac/--gpu-head-frac/--vpu bypasses in GPU-free mode, and preserves accelerated CLI when SAFE_STOP_VERIFIED=1"
else
    fail "2e. tripi-server CLI wrapping mismatch: out1=[$OUT_2E1] out2=[$OUT_2E2] vis=[$OUT_2E_VIS] head=[$OUT_2E_HEAD] npu_rej=${NPU_FORCE_REJECTED}/${NPU_FORCE_ENV_REJECTED}"
fi

# ---------------------------------------------------------------------------
# 3. packaging/container-run.sh --dry-run & CLI safety gates
# ---------------------------------------------------------------------------
echo "== [3/5] Validating packaging/container-run.sh --dry-run modes and safety refusals"

# 3a. Default --dry-run (--gpu-free)
DRY_GF_OUT="$TMP/dry_gf.out"
DRY_GF_ERR="$TMP/dry_gf.err"
if "$RUN_WRAPPER" --dry-run \
    --engine podman \
    --models-dir /srv/models \
    --state-dir /var/lib/tripi \
    --port 8080 >"$DRY_GF_OUT" 2>"$DRY_GF_ERR"; then
    if grep -q 'LAUNCH_CMD: podman run ' "$DRY_GF_OUT" \
        && grep -q -- '--platform linux/arm64' "$DRY_GF_OUT" \
        && grep -q -- '--read-only' "$DRY_GF_OUT" \
        && grep -q -- '--cap-drop=ALL' "$DRY_GF_OUT" \
        && grep -q -- '--security-opt=no-new-privileges:true' "$DRY_GF_OUT" \
        && grep -q -- '--stop-signal=SIGTERM' "$DRY_GF_OUT" \
        && grep -q -- '-p 127.0.0.1:8080:8000' "$DRY_GF_OUT" \
        && grep -q -- '-v /srv/models:/models:ro' "$DRY_GF_OUT" \
        && grep -q -- '-v /var/lib/tripi:/var/lib/tripi:rw' "$DRY_GF_OUT" \
        && grep -q -- 'TRIPI_CONTAINER_SAFE_STOP_VERIFIED=0' "$DRY_GF_OUT" \
        && grep -q -- 'TRIPI_GPU=0' "$DRY_GF_OUT" \
        && grep -q -- 'TRIPI_NPU=0' "$DRY_GF_OUT" \
        && grep -q -- '--cpu-only' "$DRY_GF_OUT" \
        && ! grep -qE -- '--device|--privileged' "$DRY_GF_OUT"; then
        pass "3a. container-run.sh --dry-run defaults cleanly to --gpu-free (:ro models, loopback port, zero device grants)"
    else
        cat "$DRY_GF_OUT" >&2
        fail "3a. container-run.sh default --gpu-free dry-run output missing expected flags"
    fi
else
    fail "3a. container-run.sh default --dry-run exited non-zero"
fi

# 3b. Docker engine support in --dry-run (docker stop supports --signal=SIGTERM; podman stop uses --time only)
if "$RUN_WRAPPER" --dry-run --engine docker --gpu-free --port 8001 >"$TMP/dry_docker.out" 2>/dev/null \
    && grep -q 'LAUNCH_CMD: docker run ' "$TMP/dry_docker.out" \
    && grep -q 'STOP_CMD: docker stop --signal=SIGTERM --time=45 tripi-server' "$TMP/dry_docker.out" \
    && grep -q 'STOP_CMD: podman stop --time=45 tripi-server' "$DRY_GF_OUT" \
    && ! grep -q 'podman stop --signal=' "$DRY_GF_OUT"; then
    pass "3b. container-run.sh emits valid engine-specific stop syntax (docker stop --signal=SIGTERM vs podman stop --time)"
else
    fail "3b. container-run.sh engine-specific stop command validation failed"
fi

# 3c. --accel MUST be refused without --confirm-no-sigkill
if "$RUN_WRAPPER" --dry-run --accel --engine podman >"$TMP/neg_accel.out" 2>"$TMP/neg_accel.err"; then
    fail "3c. container-run.sh --accel WITHOUT --confirm-no-sigkill was NOT rejected"
else
    if grep -q -- '--confirm-no-sigkill' "$TMP/neg_accel.err" \
        && grep -q 'SIGKILL' "$TMP/neg_accel.err" \
        && grep -q -- '--gpu-free' "$TMP/neg_accel.err"; then
        pass "3c. container-run.sh --accel cleanly refused without --confirm-no-sigkill"
    else
        cat "$TMP/neg_accel.err" >&2
        fail "3c. container-run.sh --accel refusal missing clear SIGKILL/--confirm-no-sigkill diagnostic"
    fi
fi

# 3d. --accel --confirm-no-sigkill mounts :ro weights + explicit device grants + emits stop cmd & SIGKILL warning
DRY_AC_OUT="$TMP/dry_ac.out"
DRY_AC_ERR="$TMP/dry_ac.err"
if "$RUN_WRAPPER" --dry-run \
    --accel --confirm-no-sigkill \
    --engine podman \
    --models-dir /srv/models \
    --state-dir /var/lib/tripi \
    --port 8000 >"$DRY_AC_OUT" 2>"$DRY_AC_ERR"; then
    if grep -q -- '-v /srv/models:/models:ro' "$DRY_AC_OUT" \
        && grep -q -- '-v /var/lib/tripi:/var/lib/tripi:rw' "$DRY_AC_OUT" \
        && grep -q -- '--device /dev/dri' "$DRY_AC_OUT" \
        && grep -q -- '--device /dev/aipu' "$DRY_AC_OUT" \
        && grep -q -- '--device /dev/dma_heap' "$DRY_AC_OUT" \
        && grep -q -- '--stop-signal=SIGTERM' "$DRY_AC_OUT" \
        && grep -q -- '--stop-timeout=60' "$DRY_AC_OUT" \
        && grep -q -- 'TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1' "$DRY_AC_OUT" \
        && grep -q -- 'STOP_CMD: podman stop --time=60 tripi-server' "$DRY_AC_OUT" \
        && ! grep -q 'podman stop --signal=' "$DRY_AC_OUT" \
        && grep -q -- 'SAFE_STOP_CMD: packaging/container-run.sh --stop --engine podman --name tripi-server --stop-timeout 60' "$DRY_AC_OUT" \
        && grep -q 'SIGKILL' "$DRY_AC_ERR" \
        && grep -q -- '--stop' "$DRY_AC_ERR" \
        && ! grep -q -- '--privileged' "$DRY_AC_OUT"; then
        pass "3d. container-run.sh --accel --confirm-no-sigkill mounts :ro weights + /dev/dri,/dev/aipu,/dev/dma_heap and warns on runtime SIGKILL escalation"
    else
        cat "$DRY_AC_OUT" >&2
        cat "$DRY_AC_ERR" >&2
        fail "3d. container-run.sh --accel --confirm-no-sigkill output missing expected flags or warning"
    fi
else
    fail "3d. container-run.sh --accel --confirm-no-sigkill --dry-run failed"
fi

# 3e. --stop --dry-run generates guaranteed zero-SIGKILL stop plan
if "$RUN_WRAPPER" --stop --dry-run --engine docker --name tripi-test --stop-timeout 60 >"$TMP/dry_stop.out" 2>/dev/null \
    && grep -q 'docker kill --signal=SIGTERM tripi-test' "$TMP/dry_stop.out" \
    && grep -q 'docker kill --signal=SIGINT tripi-test' "$TMP/dry_stop.out" \
    && ! grep -qE 'kill -9|kill -KILL|--signal=SIGKILL|--signal=KILL' "$TMP/dry_stop.out"; then
    pass "3e. container-run.sh --stop --dry-run emits SIGTERM -> SIGINT zero-SIGKILL teardown plan"
else
    fail "3e. container-run.sh --stop --dry-run validation failed"
fi

# 3f. Negative CLI validation (mutually exclusive modes, bad engine, bad port, bad stop-timeout <= grace)
NEG_OK=1
"$RUN_WRAPPER" --dry-run --gpu-free --accel --confirm-no-sigkill >/dev/null 2>&1 && NEG_OK=0
"$RUN_WRAPPER" --dry-run --engine invalid_rt >/dev/null 2>&1 && NEG_OK=0
"$RUN_WRAPPER" --dry-run --port 99999 >/dev/null 2>&1 && NEG_OK=0
"$RUN_WRAPPER" --dry-run --shutdown-grace-ms 30000 --stop-timeout 25 >/dev/null 2>&1 && NEG_OK=0
if [[ "$NEG_OK" -eq 1 ]]; then
    pass "3f. container-run.sh rejects mutually exclusive modes, invalid engine, out-of-range port, and stop-timeout <= shutdown-grace"
else
    fail "3f. container-run.sh failed to reject one or more invalid CLI combinations"
fi

# ---------------------------------------------------------------------------
# 4. packaging/compose.arm64.yml structure & safety invariants
# ---------------------------------------------------------------------------
echo "== [4/5] Validating packaging/compose.arm64.yml structure and safety invariants"

if python3 - "$COMPOSE" <<'PYEOF'
import re, sys

compose_path = sys.argv[1]
raw = open(compose_path, encoding="utf-8").read()
errors = []

try:
    import yaml
    data = yaml.safe_load(raw)
except ImportError:
    data = None

if data is not None:
    if not isinstance(data, dict) or "services" not in data:
        errors.append("compose: missing top-level 'services' mapping")
    else:
        services = data["services"]
        for svc_name in ("tripi-gpu-free", "tripi-accel"):
            if svc_name not in services:
                errors.append(f"compose: missing required service '{svc_name}'")
        if not errors:
            gf = services["tripi-gpu-free"]
            ac = services["tripi-accel"]

            for name, svc in (("tripi-gpu-free", gf), ("tripi-accel", ac)):
                if svc.get("platform") != "linux/arm64":
                    errors.append(f"{name}: platform must be linux/arm64")
                if svc.get("stop_signal") != "SIGTERM":
                    errors.append(f"{name}: stop_signal must be SIGTERM")
                if svc.get("read_only") is not True:
                    errors.append(f"{name}: read_only must be true")
                if svc.get("privileged") is not False:
                    errors.append(f"{name}: privileged must be false")
                if "ALL" not in (svc.get("cap_drop") or []):
                    errors.append(f"{name}: cap_drop must include ALL")
                if "no-new-privileges:true" not in (svc.get("security_opt") or []):
                    errors.append(f"{name}: security_opt must include no-new-privileges:true")
                if not svc.get("mem_limit") or not svc.get("pids_limit"):
                    errors.append(f"{name}: must set mem_limit and pids_limit")
                vols = svc.get("volumes") or []
                if not any(":/models:ro" in str(v) for v in vols):
                    errors.append(f"{name}: must mount /models strictly :ro")
                if not any(":/var/lib/tripi" in str(v) for v in vols):
                    errors.append(f"{name}: must mount writable /var/lib/tripi")
                ports = svc.get("ports") or []
                if not any(str(p).startswith("127.0.0.1:") for p in ports):
                    errors.append(f"{name}: ports must bind loopback 127.0.0.1 by default")
                hc = svc.get("healthcheck") or {}
                if "/ready" not in str(hc.get("test", "")):
                    errors.append(f"{name}: healthcheck must probe /ready")
                gp = str(svc.get("stop_grace_period", ""))
                m = re.match(r"^([0-9]+)s$", gp)
                if not m or int(m.group(1)) <= 30:
                    errors.append(f"{name}: stop_grace_period must be >30s (got '{gp}')")

            # GPU-free specific checks
            if gf.get("devices"):
                errors.append("tripi-gpu-free: must NOT grant hardware devices")
            gf_env = gf.get("environment") or {}
            if str(gf_env.get("TRIPI_GPU")) != "0" or str(gf_env.get("TRIPI_NPU")) != "0":
                errors.append("tripi-gpu-free: must enforce TRIPI_GPU=0 and TRIPI_NPU=0")
            if str(gf_env.get("TRIPI_CONTAINER_SAFE_STOP_VERIFIED")) != "0":
                errors.append("tripi-gpu-free: must set TRIPI_CONTAINER_SAFE_STOP_VERIFIED=0")

            # Accel specific checks
            ac_gp = int(re.match(r"^([0-9]+)s$", str(ac.get("stop_grace_period", "0s"))).group(1))
            if ac_gp < 60:
                errors.append(f"tripi-accel: stop_grace_period must be >=60s (got {ac_gp}s)")
            if str(ac.get("restart")) != "no":
                errors.append(f"tripi-accel: restart must be 'no' to prevent duplicate GPU/NPU owners (got {ac.get('restart')!r})")
            ac_devs = [str(d) for d in (ac.get("devices") or [])]
            for req_dev in ("/dev/dri", "/dev/aipu", "/dev/dma_heap"):
                if not any(d.startswith(req_dev) for d in ac_devs):
                    errors.append(f"tripi-accel: missing required explicit device grant {req_dev}")
            ac_env = ac.get("environment") or {}
            if str(ac_env.get("TRIPI_CONTAINER_SAFE_STOP_VERIFIED", "")).strip() == "1":
                errors.append("tripi-accel: must not hardcode TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 without operator env override")
else:
    # Structural fallback if PyYAML is absent
    for token in ("tripi-gpu-free:", "tripi-accel:", "stop_signal: SIGTERM", "stop_grace_period: 60s",
                  "/dev/dri:/dev/dri", "/dev/aipu:/dev/aipu", "/dev/dma_heap:/dev/dma_heap", ":/models:ro"):
        if token not in raw:
            errors.append(f"compose (fallback): missing {token}")

# Explicit non-SIGKILL escalation warning required in compose file
if "SIGKILL" not in raw or "disable SIGKILL escalation" not in raw:
    errors.append("compose: missing explicit warning that container runtime must disable SIGKILL escalation for GPU-active deployments")

if errors:
    for e in errors:
        sys.stderr.write(f"COMPOSE ERROR: {e}\n")
    sys.exit(1)
PYEOF
then
    pass "4a. packaging/compose.arm64.yml passes YAML schema, profile separation, device grants, :ro weights, limits, and non-SIGKILL safety invariants"
else
    fail "4a. packaging/compose.arm64.yml validation failed"
fi

# ---------------------------------------------------------------------------
# 5. docs/CONTAINERS.md completeness & PENDING hardware qualification gate check
# ---------------------------------------------------------------------------
echo "== [5/5] Validating docs/CONTAINERS.md completeness and PENDING hardware cells"

if [[ -f "$DOC" ]] \
    && grep -q 'Mesa' "$DOC" \
    && grep -q 'PanVK' "$DOC" \
    && grep -q '/dev/dri' "$DOC" \
    && grep -q '/dev/aipu' "$DOC" \
    && grep -q '/dev/dma_heap' "$DOC" \
    && grep -q 'PID 1' "$DOC" \
    && grep -q 'TRIPI_CONTAINER_SAFE_STOP_VERIFIED' "$DOC" \
    && grep -q 'tripi-gpu-free' "$DOC" \
    && grep -q 'tripi-accel' "$DOC" \
    && grep -q 'PENDING' "$DOC" \
    && grep -q 'container_hardware_gate_record:' "$DOC"; then
    pass "5a. docs/CONTAINERS.md covers Mesa/PanVK/AIPU matrix, PID 1 & orchestrator checklist, GPU-free fallback, and PENDING native-vs-container template"
else
    fail "5a. docs/CONTAINERS.md missing required sections or PENDING qualification markers"
fi

echo "=== TriPi D3 Container Unit Suite Summary: $PASS passed, $FAIL failed ==="
exit $([[ "$FAIL" -eq 0 ]] && echo 0 || echo 1)
