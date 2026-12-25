#!/usr/bin/env bash
# packaging/container-run.sh - Safe CIX P1 (Sky1 / CD8180) ARM64 container
# launcher and non-SIGKILL stop wrapper for TriPi.
#
# Safety defaults:
#   - Defaults to --gpu-free (CPU-only, TRIPI_GPU=0, TRIPI_NPU=0, zero device
#     mounts) so standard Docker/Podman setups remain safe on CIX P1.
#   - --accel REQUIRES --confirm-no-sigkill, explicitly mounts /models:ro plus
#     /dev/dri, /dev/aipu, /dev/dma_heap, emits the safe SIGTERM stop command,
#     and warns loudly that stock `docker stop` / `podman stop` escalate to
#     SIGKILL after timeout expires.
#   - --stop executes a guaranteed zero-SIGKILL teardown using
#     `<engine> kill --signal=SIGTERM` -> bounded wait -> `SIGINT` -> bounded
#     second wait -> report live container on hang (NEVER sends SIGKILL).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEFAULT_VERSION="1.18.0"
if [[ -f "${ROOT_DIR}/VERSION" ]]; then
    DEFAULT_VERSION="$(tr -d ' \t\r\n' < "${ROOT_DIR}/VERSION")"
fi

MODE="gpu-free"
MODE_EXPLICIT=""
CONFIRM_NO_SIGKILL=0
DRY_RUN=0
ACTION="run"
ENGINE=""
MODELS_DIR="${TRIPI_MODELS_DIR:-/srv/tripi/models}"
STATE_DIR="${TRIPI_STATE_DIR:-/var/lib/tripi}"
MODEL_PATH="${TRIPI_MODEL_PATH:-/models/model.gguf}"
PORT="${TRIPI_PORT:-8000}"
BIND_HOST="127.0.0.1"
IMAGE="${TRIPI_IMAGE:-tripi:${DEFAULT_VERSION}-arm64}"
NAME="${TRIPI_CONTAINER_NAME:-tripi-server}"
MEMORY=""
PIDS_LIMIT="256"
SHUTDOWN_GRACE_MS="${TRIPI_SHUTDOWN_GRACE_MS:-30000}"
STOP_TIMEOUT=""
RENDER_GID="${TRIPI_RENDER_GID:-render}"
VIDEO_GID="${TRIPI_VIDEO_GID:-video}"
ENABLE_VPU=0
ENABLE_DMA_LATENCY=0
DETACH=0
EXTRA_SERVER_ARGS=()

usage() {
    cat <<'EOF'
Usage: packaging/container-run.sh [options] [-- <extra tripi-server args>]

Modes (mutually exclusive):
  --gpu-free                 Safe default: CPU-only, TRIPI_GPU=0 TRIPI_NPU=0,
                             no hardware accelerator device mounts.
  --accel                    CIX P1 accelerated mode (/dev/dri, /dev/aipu,
                             /dev/dma_heap). REQUIRES --confirm-no-sigkill.
  --confirm-no-sigkill       Explicit acknowledgement that the operator/runtime
                             will NOT escalate to SIGKILL on GPU-active stops.
  --stop                     Gracefully stop a running container using SIGTERM
                             then SIGINT with bounded waits (NEVER SIGKILL).

Options:
  --dry-run                  Print resolved launch/stop commands without running.
  --engine docker|podman     Container engine (default: auto-detect podman/docker).
  --models-dir <host-dir>    Host model weights directory (mounted /models:ro).
  --state-dir <host-dir>     Host writable state directory (mounted /var/lib/tripi:rw).
  --model <container-path>   Model path inside container (default: /models/model.gguf).
  --port <1..65535>          Host port mapped to container 8000 (default: 8000).
  --bind <ip>                Host bind address (default: 127.0.0.1 loopback).
  --image <ref>              Container image (default: tripi:<VERSION>-arm64).
  --name <name>              Container name (default: tripi-server).
  --memory <limit>           Memory cap (default: 24g gpu-free, 28g accel).
  --pids-limit <n>           Max container PIDs (default: 256).
  --shutdown-grace-ms <ms>   tripi-server graceful drain ms (default: 30000).
  --stop-timeout <sec>       Stop wait timeout seconds (default: 45 gpu-free, 60 accel;
                             must strictly exceed shutdown-grace-ms / 1000).
  --render-gid <gid|name>    Host render group for --accel (default: render).
  --video-gid <gid|name>     Host video group for --accel (default: video).
  --vpu                      Also grant /dev/video0 (Linlon VPU, --accel only).
  --dma-latency              Also grant /dev/cpu_dma_latency (--accel only).
  -d, --detach               Run container in detached mode.
  -h, --help                 Show this help text and exit 0.
EOF
}

die_usage() {
    printf 'error: %s\n' "$*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --gpu-free)
            if [[ "$MODE_EXPLICIT" == "accel" ]]; then
                die_usage "--gpu-free and --accel are mutually exclusive"
            fi
            MODE="gpu-free"
            MODE_EXPLICIT="gpu-free"
            shift
            ;;
        --accel)
            if [[ "$MODE_EXPLICIT" == "gpu-free" ]]; then
                die_usage "--gpu-free and --accel are mutually exclusive"
            fi
            MODE="accel"
            MODE_EXPLICIT="accel"
            shift
            ;;
        --confirm-no-sigkill)
            CONFIRM_NO_SIGKILL=1
            shift
            ;;
        --stop)
            ACTION="stop"
            shift
            ;;
        --engine)
            [[ $# -ge 2 ]] || die_usage "--engine requires docker or podman"
            ENGINE="$2"
            shift 2
            ;;
        --models-dir)
            [[ $# -ge 2 ]] || die_usage "--models-dir requires a path"
            MODELS_DIR="$2"
            shift 2
            ;;
        --state-dir)
            [[ $# -ge 2 ]] || die_usage "--state-dir requires a path"
            STATE_DIR="$2"
            shift 2
            ;;
        --model)
            [[ $# -ge 2 ]] || die_usage "--model requires a path"
            MODEL_PATH="$2"
            shift 2
            ;;
        --port)
            [[ $# -ge 2 ]] || die_usage "--port requires a port number"
            PORT="$2"
            shift 2
            ;;
        --bind)
            [[ $# -ge 2 ]] || die_usage "--bind requires an IP address"
            BIND_HOST="$2"
            shift 2
            ;;
        --image)
            [[ $# -ge 2 ]] || die_usage "--image requires an image reference"
            IMAGE="$2"
            shift 2
            ;;
        --name)
            [[ $# -ge 2 ]] || die_usage "--name requires a container name"
            NAME="$2"
            shift 2
            ;;
        --memory)
            [[ $# -ge 2 ]] || die_usage "--memory requires a memory limit"
            MEMORY="$2"
            shift 2
            ;;
        --pids-limit)
            [[ $# -ge 2 ]] || die_usage "--pids-limit requires a positive integer"
            PIDS_LIMIT="$2"
            shift 2
            ;;
        --shutdown-grace-ms)
            [[ $# -ge 2 ]] || die_usage "--shutdown-grace-ms requires milliseconds"
            SHUTDOWN_GRACE_MS="$2"
            shift 2
            ;;
        --stop-timeout)
            [[ $# -ge 2 ]] || die_usage "--stop-timeout requires seconds"
            STOP_TIMEOUT="$2"
            shift 2
            ;;
        --render-gid)
            [[ $# -ge 2 ]] || die_usage "--render-gid requires a group"
            RENDER_GID="$2"
            shift 2
            ;;
        --video-gid)
            [[ $# -ge 2 ]] || die_usage "--video-gid requires a group"
            VIDEO_GID="$2"
            shift 2
            ;;
        --vpu)
            ENABLE_VPU=1
            shift
            ;;
        --dma-latency)
            ENABLE_DMA_LATENCY=1
            shift
            ;;
        -d|--detach)
            DETACH=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_SERVER_ARGS=("$@")
            break
            ;;
        *)
            die_usage "unknown option: $1 (pass extra tripi-server flags after --)"
            ;;
    esac
done

# Resolve container engine
if [[ -z "$ENGINE" ]]; then
    if command -v podman >/dev/null 2>&1; then
        ENGINE="podman"
    elif command -v docker >/dev/null 2>&1; then
        ENGINE="docker"
    elif [[ "$DRY_RUN" -eq 1 ]]; then
        ENGINE="podman"
    else
        die_usage "neither podman nor docker found in PATH; specify --engine docker|podman"
    fi
fi

case "$ENGINE" in
    docker|podman) ;;
    *) die_usage "unsupported --engine '${ENGINE}' (expected 'docker' or 'podman')" ;;
esac

# Validate numeric parameters
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [[ "$PORT" -lt 1 || "$PORT" -gt 65535 ]]; then
    die_usage "--port must be an integer in 1..65535 (got '${PORT}')"
fi
if ! [[ "$PIDS_LIMIT" =~ ^[0-9]+$ ]] || [[ "$PIDS_LIMIT" -lt 16 ]]; then
    die_usage "--pids-limit must be an integer >= 16 (got '${PIDS_LIMIT}')"
fi
if ! [[ "$SHUTDOWN_GRACE_MS" =~ ^[0-9]+$ ]]; then
    die_usage "--shutdown-grace-ms must be a non-negative integer (got '${SHUTDOWN_GRACE_MS}')"
fi

if [[ -z "$MEMORY" ]]; then
    MEMORY="$([[ "$MODE" == "accel" ]] && echo "28g" || echo "24g")"
fi
if [[ -z "$STOP_TIMEOUT" ]]; then
    STOP_TIMEOUT="$([[ "$MODE" == "accel" ]] && echo "60" || echo "45")"
fi
if ! [[ "$STOP_TIMEOUT" =~ ^[0-9]+$ ]] || [[ "$STOP_TIMEOUT" -lt 1 ]]; then
    die_usage "--stop-timeout must be a positive integer in seconds (got '${STOP_TIMEOUT}')"
fi

grace_sec=$(( (SHUTDOWN_GRACE_MS + 999) / 1000 ))
if [[ "$STOP_TIMEOUT" -le "$grace_sec" ]]; then
    die_usage "--stop-timeout (${STOP_TIMEOUT}s) must strictly exceed --shutdown-grace-ms (${SHUTDOWN_GRACE_MS}ms = ${grace_sec}s)"
fi

quote_cmd() {
    local out="" arg
    for arg in "$@"; do
        out+="$(printf '%q ' "$arg")"
    done
    printf '%s' "${out% }"
}

# ---------------------------------------------------------------------------
# Action: --stop (Guaranteed non-SIGKILL graceful stop: SIGTERM -> SIGINT)
# ---------------------------------------------------------------------------
if [[ "$ACTION" == "stop" ]]; then
    INT_WAIT_SEC=10
    term_cmd=("$ENGINE" kill --signal=SIGTERM "$NAME")
    int_cmd=("$ENGINE" kill --signal=SIGINT "$NAME")

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '# TriPi non-SIGKILL graceful stop plan (CIX P1 PanVK-safe)\n'
        printf '# Step 1: %s\n' "$(quote_cmd "${term_cmd[@]}")"
        printf '# Step 2: poll `%s inspect -f {{.State.Running}} %q` for up to %ss\n' "$ENGINE" "$NAME" "$STOP_TIMEOUT"
        printf '# Step 3: if still running, send %s and wait %ss\n' "$(quote_cmd "${int_cmd[@]}")" "$INT_WAIT_SEC"
        printf '# Step 4: if still running, report live container and exit non-zero (NEVER escalate to SIGKILL)\n'
        printf '%s\n' "$(quote_cmd "${term_cmd[@]}")"
        exit 0
    fi

    command -v "$ENGINE" >/dev/null 2>&1 || die_usage "${ENGINE} not found in PATH"

    printf '[container-run] sending SIGTERM to container %s via %s (max wait %ss, zero SIGKILL)...\n' \
        "$NAME" "$ENGINE" "$STOP_TIMEOUT" >&2
    "${term_cmd[@]}"

    elapsed=0
    while [[ "$elapsed" -lt "$STOP_TIMEOUT" ]]; do
        running="$("$ENGINE" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)"
        if [[ "$running" != "true" ]]; then
            printf '[container-run] container %s exited gracefully after %ss (SIGTERM).\n' "$NAME" "$elapsed" >&2
            exit 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done

    printf '[container-run][WARN] container %s still running after %ss; sending SIGINT and waiting %ss (NEVER SIGKILL)...\n' \
        "$NAME" "$STOP_TIMEOUT" "$INT_WAIT_SEC" >&2
    "${int_cmd[@]}" || true

    elapsed=0
    while [[ "$elapsed" -lt "$INT_WAIT_SEC" ]]; do
        running="$("$ENGINE" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)"
        if [[ "$running" != "true" ]]; then
            printf '[container-run] container %s exited after SIGINT (%ss).\n' "$NAME" "$elapsed" >&2
            exit 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done

    live_pid="$("$ENGINE" inspect -f '{{.State.Pid}}' "$NAME" 2>/dev/null || echo unknown)"
    printf '[container-run][ERROR][BOARD-UNSAFE] container %s (host_pid=%s) did not exit after SIGTERM (%ss) + SIGINT (%ss).\n' \
        "$NAME" "$live_pid" "$STOP_TIMEOUT" "$INT_WAIT_SEC" >&2
    printf '[container-run][ERROR] Leaving container running without SIGKILL to protect Mali-G720 PanVK/Panthor MCU; inspect manually or reboot board.\n' >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Action: run (default --gpu-free, or opt-in --accel --confirm-no-sigkill)
# ---------------------------------------------------------------------------
if [[ "$MODE" == "accel" && "$CONFIRM_NO_SIGKILL" -ne 1 ]]; then
    cat >&2 <<'EOF'
error: --accel requires --confirm-no-sigkill on CIX P1 (Sky1 / CD8180).

Why:
  Default container runtimes (Docker, Podman, Kubernetes) escalate to forced
  termination (SIGKILL) once stop grace expires. Sending SIGKILL to a PanVK
  Mali-G720 GPU-active container can wedge the GPU MCU until reboot.

Action:
  - For standard orchestrators, omit --accel (or pass --gpu-free) to run in
    validated GPU-free mode (TRIPI_GPU=0 TRIPI_NPU=0).
  - For GPU/NPU-accelerated CIX P1 deployments, verify your stop path disables
    SIGKILL escalation (see docs/CONTAINERS.md) and re-run with:
      --accel --confirm-no-sigkill
EOF
    exit 2
fi

if [[ "$MODE" != "accel" && ( "$ENABLE_VPU" -eq 1 || "$ENABLE_DMA_LATENCY" -eq 1 ) ]]; then
    die_usage "--vpu and --dma-latency require --accel --confirm-no-sigkill"
fi

# Build container engine invocation
RUN_CMD=(
    "$ENGINE" run
    --name "$NAME"
    --platform linux/arm64
    --read-only
    --cap-drop=ALL
    --security-opt=no-new-privileges:true
    --tmpfs /tmp:rw,noexec,nosuid,size=256m
    --stop-signal=SIGTERM
    --stop-timeout="$STOP_TIMEOUT"
    --memory="$MEMORY"
    --pids-limit="$PIDS_LIMIT"
    -p "${BIND_HOST}:${PORT}:8000"
    -v "${MODELS_DIR}:/models:ro"
    -v "${STATE_DIR}:/var/lib/tripi:rw"
    -e "TRIPI_HOST=0.0.0.0"
    -e "TRIPI_PORT=8000"
    -e "TRIPI_SHUTDOWN_GRACE_MS=${SHUTDOWN_GRACE_MS}"
    -e "TRIPI_MODELS_DIR=/models"
    -e "TRIPI_STATE_DIR=/var/lib/tripi"
)

if [[ "$DETACH" -eq 1 ]]; then
    RUN_CMD+=(-d)
else
    RUN_CMD+=(--rm)
fi

CONTAINER_ARGS=()

if [[ "$MODE" == "gpu-free" ]]; then
    RUN_CMD+=(
        -e "TRIPI_CONTAINER_SAFE_STOP_VERIFIED=0"
        -e "TRIPI_GPU=0"
        -e "TRIPI_NPU=0"
    )
    CONTAINER_ARGS=(
        --gpu-free
        tripi-server
        --host 0.0.0.0
        --port 8000
        --shutdown-grace-ms "$SHUTDOWN_GRACE_MS"
        --cpu-only
        --model "$MODEL_PATH"
    )
else
    RUN_CMD+=(
        -e "TRIPI_CONTAINER_SAFE_STOP_VERIFIED=1"
        -e "TRIPI_GPU=1"
        -e "TRIPI_NPU=1"
        --group-add "$RENDER_GID"
        --group-add "$VIDEO_GID"
        --device /dev/dri
        --device /dev/aipu
        --device /dev/dma_heap
    )
    if [[ "$ENABLE_VPU" -eq 1 ]]; then
        RUN_CMD+=(--device /dev/video0)
    fi
    if [[ "$ENABLE_DMA_LATENCY" -eq 1 ]]; then
        RUN_CMD+=(--device /dev/cpu_dma_latency)
    fi
    CONTAINER_ARGS=(
        tripi-server
        --host 0.0.0.0
        --port 8000
        --shutdown-grace-ms "$SHUTDOWN_GRACE_MS"
        --model "$MODEL_PATH"
    )
fi

if [[ ${#EXTRA_SERVER_ARGS[@]} -gt 0 ]]; then
    CONTAINER_ARGS+=("${EXTRA_SERVER_ARGS[@]}")
fi

RUN_CMD+=("$IMAGE" "${CONTAINER_ARGS[@]}")

# Note: `podman stop` uses the container's configured STOPSIGNAL/--stop-signal=SIGTERM
# and only accepts `--time` (it does NOT accept `--signal`); Docker 23+ accepts
# `docker stop --signal=SIGTERM --time=...`. Both still escalate to SIGKILL once
# `--time` expires, so `--stop` (`<engine> kill --signal=SIGTERM` + bounded wait)
# is the guaranteed zero-SIGKILL teardown path.
if [[ "$ENGINE" == "podman" ]]; then
    STOP_CMD_REFERENCE=("$ENGINE" stop --time="$STOP_TIMEOUT" "$NAME")
else
    STOP_CMD_REFERENCE=("$ENGINE" stop --signal=SIGTERM --time="$STOP_TIMEOUT" "$NAME")
fi
SAFE_STOP_WRAPPER_CMD=("packaging/container-run.sh" --stop --engine "$ENGINE" --name "$NAME" --stop-timeout "$STOP_TIMEOUT")

emit_accel_stop_warning() {
    cat >&2 <<EOF
[container-run][WARN] Accelerated CIX P1 mode (--accel --confirm-no-sigkill):
[container-run][WARN]   Generated engine stop command: $(quote_cmd "${STOP_CMD_REFERENCE[@]}")
[container-run][WARN]   CAUTION: '${ENGINE} stop' WILL escalate to forced termination (SIGKILL) if '${NAME}' does not exit within ${STOP_TIMEOUT}s, which can wedge the CIX P1 Mali-G720 PanVK/Panthor MCU!
[container-run][WARN]   For guaranteed zero-SIGKILL teardown, stop this container with:
[container-run][WARN]     $(quote_cmd "${SAFE_STOP_WRAPPER_CMD[@]}")
EOF
}

if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '# Mode: %s | Engine: %s | Weights: %s -> /models:ro | State: %s -> /var/lib/tripi:rw\n' \
        "$MODE" "$ENGINE" "$MODELS_DIR" "$STATE_DIR"
    printf 'LAUNCH_CMD: %s\n' "$(quote_cmd "${RUN_CMD[@]}")"
    printf 'STOP_CMD: %s\n' "$(quote_cmd "${STOP_CMD_REFERENCE[@]}")"
    printf 'SAFE_STOP_CMD: %s\n' "$(quote_cmd "${SAFE_STOP_WRAPPER_CMD[@]}")"
    if [[ "$MODE" == "accel" ]]; then
        emit_accel_stop_warning
    fi
    exit 0
fi

command -v "$ENGINE" >/dev/null 2>&1 || die_usage "${ENGINE} not found in PATH"
[[ -d "$MODELS_DIR" ]] || die_usage "host --models-dir does not exist: ${MODELS_DIR}"
[[ -d "$STATE_DIR" ]]  || die_usage "host --state-dir does not exist: ${STATE_DIR}"

if [[ "$MODE" == "accel" ]]; then
    for dev in /dev/dri /dev/aipu /dev/dma_heap; do
        if [[ ! -e "$dev" ]]; then
            die_usage "required CIX P1 device node missing on host: ${dev}"
        fi
    done
    emit_accel_stop_warning
fi

exec "${RUN_CMD[@]}"
