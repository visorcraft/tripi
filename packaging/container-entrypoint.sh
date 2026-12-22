#!/usr/bin/env bash
# packaging/container-entrypoint.sh - Pure-bash PID 1 signal forwarder and CIX P1
# (Sky1 / CD8180) board-safety guard for TriPi ARM64 containers.
#
# Responsibilities:
#   1. Act as a lightweight PID 1 init without external dumb-init/tini:
#      forward SIGTERM/SIGINT/SIGHUP/SIGQUIT directly to the child process,
#      wait across interrupted wait calls for full graceful drain, propagate
#      the child's exact exit code, and NEVER escalate to SIGKILL.
#   2. Automatically enforce GPU-free mode (TRIPI_GPU=0 TRIPI_NPU=0, plus
#      --cpu-only --vision-gpu-frac 0 for tripi-server) whenever
#      TRIPI_CONTAINER_SAFE_STOP_VERIFIED != 1 or --gpu-free is passed.
#   3. Validate read-only weights mount (/models or TRIPI_MODELS_DIR), writable
#      least-privileged state directory (/var/lib/tripi or TRIPI_STATE_DIR),
#      and confirm no writable Zhouyi NPU devfreq sysfs nodes are exposed
#      (never touches or writes /sys/class/devfreq/*aipu*).
set -euo pipefail

log_info() {
    printf '[tripi-entrypoint] %s\n' "$*" >&2
}

log_warn() {
    printf '[tripi-entrypoint][WARN] %s\n' "$*" >&2
}

log_err() {
    printf '[tripi-entrypoint][ERROR] %s\n' "$*" >&2
}

usage() {
    cat <<'EOF'
Usage: container-entrypoint.sh [--gpu-free] [--] [command [args...] | tripi-server-args...]

Options:
  --gpu-free   Force GPU-free / NPU-free CPU-only mode (TRIPI_GPU=0 TRIPI_NPU=0)
               even if TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 is set.
  --help       Show this help text and exit 0.

Environment controls:
  TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1
      Explicit operator attestation that the container runtime/orchestrator will
      NOT escalate to SIGKILL against GPU-active CIX P1 PanVK processes. When
      unset or != 1 (default), GPU-free mode is enforced automatically.
  TRIPI_MODELS_DIR=/models
      Model weights directory (validated read-only when present).
  TRIPI_STATE_DIR=/var/lib/tripi
      Writable runtime state directory (validated writable when present).
  TRIPI_HOST / TRIPI_PORT / TRIPI_SHUTDOWN_GRACE_MS
      Default server bind/port/drain settings applied when wrapping tripi-server.
  TRIPI_SERVER_BIN=tripi-server
      Override tripi-server executable path.
EOF
}

FORCE_GPU_FREE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu-free)
            FORCE_GPU_FREE=1
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
done

# ---------------------------------------------------------------------------
# 1. CIX P1 devfreq & privilege safety validation (strictly read-only checks)
# ---------------------------------------------------------------------------
# Note: Never write to Zhouyi NPU devfreq sysfs (/sys/class/devfreq/*aipu*);
# writing NPU devfreq nodes on CIX P1 can hang the SoC. We only inspect
# mount flags and POSIX write permissions so misconfigured privileged containers
# fail closed before starting inference.
SYSFS_ROOT="${TRIPI_CONTAINER_SYSFS_ROOT:-/sys}"
MOUNTS_FILE="${TRIPI_CONTAINER_MOUNTS_FILE:-/proc/self/mounts}"

check_mount_is_ro() {
    local target_dir="$1"
    local mounts_src="$2"
    [[ -r "$mounts_src" ]] || return 1

    local canon="$target_dir"
    if [[ -d "$target_dir" ]]; then
        canon="$(cd "$target_dir" 2>/dev/null && pwd -P || printf '%s' "$target_dir")"
    fi

    local best_mp="" best_opts="" dev mp fstype opts _rest
    while IFS=' ' read -r dev mp fstype opts _rest; do
        [[ -n "$mp" ]] || continue
        if [[ "$canon" == "$mp" || ( "$mp" == "/" ) || "$canon" == "${mp%/}/"* ]]; then
            if [[ ${#mp} -ge ${#best_mp} ]]; then
                best_mp="$mp"
                best_opts="$opts"
            fi
        fi
    done < "$mounts_src"

    [[ -n "$best_mp" ]] || return 1
    case ",${best_opts}," in
        *,ro,*) return 0 ;;
        *)      return 1 ;;
    esac
}

validate_no_devfreq_write_exposure() {
    local devfreq_dir="${SYSFS_ROOT}/class/devfreq"
    if [[ -d "$devfreq_dir" ]]; then
        local entry sub
        shopt -s nullglob
        for entry in "$devfreq_dir"/*aipu* "$devfreq_dir"/*AIPU*; do
            if [[ -w "$entry" ]]; then
                log_err "CIX P1 safety violation: writable NPU devfreq path detected (${entry}); containers must run non-root with read-only sysfs and without --privileged."
                return 1
            fi
            for sub in governor min_freq max_freq polling_interval; do
                if [[ -e "${entry}/${sub}" && -w "${entry}/${sub}" ]]; then
                    log_err "CIX P1 safety violation: writable NPU devfreq knob detected (${entry}/${sub}); refusing startup to prevent SoC lockup."
                    return 1
                fi
            done
        done
        shopt -u nullglob
    fi

    if [[ "$(id -u)" -eq 0 ]]; then
        if ! check_mount_is_ro "$SYSFS_ROOT" "$MOUNTS_FILE"; then
            log_err "CIX P1 safety violation: running as uid 0 with writable sysfs (${SYSFS_ROOT}); run as non-root user 'tripi' without --privileged."
            return 1
        fi
        log_warn "running as uid 0 is discouraged; use least-privileged non-root user 'tripi'."
    fi
    return 0
}

# ---------------------------------------------------------------------------
# 2. Read-only model weights mount & writable state directory validation
# ---------------------------------------------------------------------------
validate_mounts() {
    local models_dir="${TRIPI_MODELS_DIR:-/models}"
    local state_dir="${TRIPI_STATE_DIR:-/var/lib/tripi}"
    local allow_rw_models="${TRIPI_CONTAINER_ALLOW_RW_MODELS:-0}"

    if [[ -d "$models_dir" ]]; then
        if check_mount_is_ro "$models_dir" "$MOUNTS_FILE"; then
            log_info "validated read-only model weights mount: ${models_dir} (mount=ro)"
        elif [[ ! -w "$models_dir" ]]; then
            log_info "validated non-writable model weights directory: ${models_dir}"
        else
            if [[ "$allow_rw_models" == "1" ]]; then
                log_warn "model weights directory ${models_dir} is writable (allowed only via TRIPI_CONTAINER_ALLOW_RW_MODELS=1); mount :ro in production."
            else
                log_err "model weights directory ${models_dir} is WRITABLE; CIX P1 container policy requires mounting weights read-only (:ro)."
                return 1
            fi
        fi
    fi

    if [[ -n "$state_dir" && -d "$state_dir" ]]; then
        if [[ ! -w "$state_dir" ]]; then
            log_err "state directory ${state_dir} is not writable by uid=$(id -u) gid=$(id -g)."
            return 1
        fi
    fi
    return 0
}

if ! validate_no_devfreq_write_exposure; then
    exit 78
fi
if ! validate_mounts; then
    exit 78
fi

# ---------------------------------------------------------------------------
# 3. GPU-free enforcement when non-SIGKILL orchestrator stop is unverified
# ---------------------------------------------------------------------------
SAFE_STOP_VERIFIED="${TRIPI_CONTAINER_SAFE_STOP_VERIFIED:-0}"
GPU_FREE_ACTIVE=0

if [[ "$FORCE_GPU_FREE" -eq 1 ]]; then
    GPU_FREE_ACTIVE=1
    export TRIPI_GPU=0
    export TRIPI_NPU=0
    log_info "GPU-free mode explicitly requested (--gpu-free): enforcing TRIPI_GPU=0 TRIPI_NPU=0 (safe under standard container orchestrators)."
elif [[ "$SAFE_STOP_VERIFIED" != "1" ]]; then
    GPU_FREE_ACTIVE=1
    export TRIPI_GPU=0
    export TRIPI_NPU=0
    log_warn "TRIPI_CONTAINER_SAFE_STOP_VERIFIED!=1 (got '${SAFE_STOP_VERIFIED}'): enforcing GPU-free mode (TRIPI_GPU=0 TRIPI_NPU=0)."
    log_warn "CIX P1 safety: default container runtimes (Docker/Podman/Kubernetes) escalate to SIGKILL after stop grace expires, which can wedge the Mali-G720 PanVK/Panthor MCU until reboot. Verify non-SIGKILL teardown and set TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 before enabling GPU/NPU acceleration."
else
    export TRIPI_GPU="${TRIPI_GPU:-1}"
    export TRIPI_NPU="${TRIPI_NPU:-1}"
    log_info "accelerated CIX P1 mode permitted (TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1, TRIPI_GPU=${TRIPI_GPU}, TRIPI_NPU=${TRIPI_NPU})."
    log_warn "operator contract active: container runtime MUST NOT escalate to SIGKILL against Mali-G720 PanVK GPU contexts; stop timeout MUST strictly exceed TRIPI_SHUTDOWN_GRACE_MS (${TRIPI_SHUTDOWN_GRACE_MS:-30000} ms)."
fi

# ---------------------------------------------------------------------------
# 4. Build final child command line
# ---------------------------------------------------------------------------
SERVER_BIN="${TRIPI_SERVER_BIN:-tripi-server}"
CMD=()

if [[ $# -eq 0 ]]; then
    CMD=("$SERVER_BIN")
elif [[ "$1" == -* ]]; then
    CMD=("$SERVER_BIN" "$@")
else
    CMD=("$@")
fi

# Apply tripi-server defaults and CLI-level GPU-free guards when wrapping tripi-server.
# Append env-supplied args FIRST so safety checks cover the complete argv, then
# unconditionally append GPU-free overrides last so last-flag-wins in tripi-server
# defeats any earlier --gpu-head-frac, --vision-gpu-frac, or --vpu override.
cmd_base="$(basename "${CMD[0]}")"
if [[ "$cmd_base" == "tripi-server" ]]; then
    if [[ -n "${TRIPI_MODEL_ARGS:-}" ]]; then
        # shellcheck disable=SC2206
        extra_model_args=(${TRIPI_MODEL_ARGS})
        CMD+=("${extra_model_args[@]}")
    fi
    if [[ -n "${TRIPI_EXTRA_ARGS:-}" ]]; then
        # shellcheck disable=SC2206
        extra_srv_args=(${TRIPI_EXTRA_ARGS})
        CMD+=("${extra_srv_args[@]}")
    fi

    has_host=0
    has_port=0
    has_grace=0
    for arg in "${CMD[@]:1}"; do
        case "$arg" in
            --host)              has_host=1 ;;
            --port)              has_port=1 ;;
            --shutdown-grace-ms) has_grace=1 ;;
            --npu-force)
                if [[ "$GPU_FREE_ACTIVE" -eq 1 ]]; then
                    log_err "--npu-force cannot be used while GPU-free mode is enforced (set TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1 after verifying non-SIGKILL stop)."
                    exit 2
                fi
                ;;
        esac
    done

    if [[ "$has_host" -eq 0 && -n "${TRIPI_HOST:-}" ]]; then
        CMD+=(--host "${TRIPI_HOST}")
    fi
    if [[ "$has_port" -eq 0 && -n "${TRIPI_PORT:-}" ]]; then
        CMD+=(--port "${TRIPI_PORT}")
    fi
    if [[ "$has_grace" -eq 0 ]]; then
        CMD+=(--shutdown-grace-ms "${TRIPI_SHUTDOWN_GRACE_MS:-30000}")
    fi
    if [[ "$GPU_FREE_ACTIVE" -eq 1 ]]; then
        CMD+=(--cpu-only --vision-gpu-frac 0 --no-vpu)
    fi
fi

# ---------------------------------------------------------------------------
# 5. Pure-bash PID 1 signal forwarding & graceful drain (NEVER SIGKILL)
# ---------------------------------------------------------------------------
child_pid=""
pending_sig=""

forward_signal() {
    local sig="$1"
    pending_sig="$sig"
    if [[ -n "$child_pid" ]] && kill -0 "$child_pid" 2>/dev/null; then
        log_info "received SIG${sig}; forwarding SIG${sig} to child pid=${child_pid} (waiting for graceful drain; no SIGKILL escalation)"
        kill "-${sig}" "$child_pid" 2>/dev/null || true
    fi
}

trap 'forward_signal TERM' TERM
trap 'forward_signal INT'  INT
trap 'forward_signal HUP'  HUP
trap 'forward_signal QUIT' QUIT

log_info "starting pid1-managed child (entrypoint_pid=$$): ${CMD[0]}"

# In non-interactive non-TTY shells (standard containers), POSIX asynchronous `&`
# sets SIGINT/SIGQUIT to SIG_IGN on children unless monitor mode (`set -m`) is
# briefly enabled around the spawn. Enabling `set -m` when stdin is not a TTY
# preserves default SIGINT/SIGQUIT delivery for both C and script children.
if [[ ! -t 0 ]]; then
    set -m
    "${CMD[@]}" &
    child_pid=$!
    set +m
else
    "${CMD[@]}" &
    child_pid=$!
fi

# Deliver any signal that raced with child creation
if [[ -n "$pending_sig" ]] && kill -0 "$child_pid" 2>/dev/null; then
    log_info "delivering pending SIG${pending_sig} to child pid=${child_pid}"
    kill "-${pending_sig}" "$child_pid" 2>/dev/null || true
fi

# Wait loop: bash returns >128 from `wait` whenever a trapped signal interrupts it,
# BEFORE the child finishes draining. Keep waiting until the child actually exits
# and propagate its true exit status. NEVER send SIGKILL.
child_rc=0
while true; do
    if wait "$child_pid"; then
        child_rc=0
        break
    else
        child_rc=$?
        if [[ "$child_rc" -gt 128 ]] && kill -0 "$child_pid" 2>/dev/null; then
            continue
        fi
        break
    fi
done

log_info "child pid=${child_pid} exited cleanly with status=${child_rc}"
exit "$child_rc"
