#!/usr/bin/env bash
# scripts/run_deploy_validation.sh - TriPi Phase 10 D8 End-to-End Deployment Validation Harness
#
# Exercises the full D8 deployment checklist sequentially and reproducibly on
# loopback (127.0.0.1) in native, packaged, or container mode, or validates the
# full configuration/command/redaction matrix offline via --dry-run:
#
#   1. Generates or validates a strict S3 2-model catalog (2 independent CPU roles
#      + optional accelerated candidate + optional conflicting accel candidate +
#      fault-probe entry) and a strict H2 2-tenant + admin scoped auth.json
#      (SHA-256 key digests only; plaintext keys never written to manifests).
#   2. Launches tripi-server cleanly (or validates launch matrix in --dry-run) and
#      verifies /health and /ready lifecycle transitions plus fail-closed auth.
#   3. Exercises OpenAI and Ollama APIs across 2 tenants verifying isolation,
#      zero wrong-context reuse, and /v1/models + /api/ps snapshots without
#      forcing lazy loads.
#   4. Exercises queue/concurrency saturation (429/503), mid-stream client
#      disconnect, Ollama keep_alive positive/zero/pinned TTL policies & actual
#      RAM/device release, conflicting accelerator lease refusal (503), and
#      failed model load + clean recovery.
#   5. Exercises /v1/admin/drain (verifies zero new admissions -> 503),
#      /v1/admin/resume, /v1/admin/models/{id}/reload, concurrent /metrics &
#      /metrics/prometheus scrapes during churn, and graceful SIGTERM shutdown
#      during live SSE + NDJSON streams within grace.
#   6. Optional D1 Python ctypes client smoke and D3 container dry-run/safe-stop
#      verification hooks.
#   7. Emits a reproducible JSON deployment manifest (--out-manifest) with git
#      revision, binary SHA-256 hashes, sanitized command matrix, per-step
#      PASS/FAIL/PENDING/SKIPPED status, RSS/device release readings, and
#      strict post-serialization secret redaction verification.
#
# CIX P1 (Sky1 / CD8180) Board Safety Invariants (AGENTS.md):
#   - NEVER sends SIGKILL (kill -9) to any potentially GPU-active process.
#     Teardown strictly uses SIGTERM -> bounded wait -> SIGINT -> bounded wait;
#     on hang it reports the live PID, marks board_unsafe=true, fails non-zero,
#     and leaves the process running safely.
#   - NEVER writes to /sys/class/devfreq/*aipu*.
#   - NEVER fabricates hardware results (--dry-run records board milestone PENDING).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRY_RUN=0
MODE="native"
SERVER_BIN=""
MODELS_CATALOG=""
AUTH_CONFIG=""
MODEL_A=""
MODEL_B=""
MODEL_A_ID="cpu-chat-a"
MODEL_B_ID="cpu-complete-b"
ACCEL_MODEL=""
ACCEL_CONFLICT_MODEL=""
BROKEN_MODEL="/nonexistent/tripi-d8-invalid-model.gguf"
PYTHON_CLIENT=""
CONTAINER_SCRIPT=""
OUT_MANIFEST=""
HOST="127.0.0.1"
PORT="18980"
GRACE_MS="30000"
MODEL_DRAIN_MS="30000"
KEEP_ALIVE_TTL_S="2"
D3_ACCEL_VERIFIED=0
KEEP_WORKDIR=0
USER_WORKDIR=""
EXTRA_SERVER_ARGS=()

usage() {
    cat <<'EOF'
Usage: scripts/run_deploy_validation.sh [options] [-- <extra tripi-server args>]

Options:
  --dry-run                     Validate schemas, command matrix, D1/D3 dry-run hooks,
                                and secret redaction without launching live inference.
                                Records hardware_milestone_status as PENDING.
  --mode native|packaged|container
                                Deployment mode to validate (default: native).
  --server-bin <path>           Path to tripi-server binary (default: ./build/tripi-server
                                for native, /usr/bin/tripi-server for packaged).
  --models-catalog <path>       Existing S3 catalog JSON (default: generate ephemeral
                                2-model CPU + optional accel + fault-probe catalog).
  --auth-config <path>          Existing H2 scoped auth JSON (default: generate ephemeral
                                2-tenant + admin SHA-256 auth.json; requires matching
                                TRIPI_D8_TENANT_A_KEY / TRIPI_D8_TENANT_B_KEY /
                                TRIPI_D8_ADMIN_KEY env vars for live HTTP calls).
  --model-a <path>              Primary CPU chat model path (Role 1, preloaded).
  --model-b <path>              Secondary CPU completion model path (Role 2, lazy).
  --accel-model <path>          Optional accelerated candidate model path (device_policy=accel).
  --accel-conflict-model <path> Optional second accel model path for 503 lease conflict test
                                (defaults to --accel-model when --accel-model is set).
  --python-client [<path>]      Enable D1 Python ctypes client hook (optional path to
                                bindings/python or libtripi_engine.so.1 dir; default: auto).
  --container-script [<path>]   Enable D3 container wrapper hook (default:
                                packaging/container-run.sh).
  --d3-accel-verified           Also validate D3 --accel --confirm-no-sigkill dry-run plan.
  --out-manifest <path>         Write reproducible redacted JSON deployment manifest.
  --host <ip>                   Loopback host (default: 127.0.0.1).
  --port <n|0>                  Loopback TCP port (default: 18980; 0 picks ephemeral free port).
  --grace-ms <ms>               tripi-server --shutdown-grace-ms (default: 30000).
  --model-drain-ms <ms>         tripi-server --model-drain-timeout-ms (default: 30000).
  --keep-alive-ttl-s <sec>      Short positive Ollama keep_alive TTL for expiry check (default: 2).
  --extra-server-arg <arg>      Append an extra argument to tripi-server (repeatable).
  --workdir <dir>               Use caller-provided directory for ephemeral configs/logs
                                (caller owns cleanup; default: auto mktemp under /tmp).
  --keep-workdir                Preserve ephemeral temp working directory for debugging.
  -h, --help                    Show this help message and exit 0.
EOF
}

die_usage() {
    printf 'error: %s\n' "$*" >&2
    exit 2
}

ORIG_ARGS=("$@")

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --mode)
            [[ $# -ge 2 ]] || die_usage "--mode requires native, packaged, or container"
            MODE="$2"
            shift 2
            ;;
        --server-bin)
            [[ $# -ge 2 ]] || die_usage "--server-bin requires a path"
            SERVER_BIN="$2"
            shift 2
            ;;
        --models-catalog)
            [[ $# -ge 2 ]] || die_usage "--models-catalog requires a path"
            MODELS_CATALOG="$2"
            shift 2
            ;;
        --auth-config)
            [[ $# -ge 2 ]] || die_usage "--auth-config requires a path"
            AUTH_CONFIG="$2"
            shift 2
            ;;
        --model-a)
            [[ $# -ge 2 ]] || die_usage "--model-a requires a path"
            MODEL_A="$2"
            shift 2
            ;;
        --model-b)
            [[ $# -ge 2 ]] || die_usage "--model-b requires a path"
            MODEL_B="$2"
            shift 2
            ;;
        --accel-model)
            [[ $# -ge 2 ]] || die_usage "--accel-model requires a path"
            ACCEL_MODEL="$2"
            shift 2
            ;;
        --accel-conflict-model)
            [[ $# -ge 2 ]] || die_usage "--accel-conflict-model requires a path"
            ACCEL_CONFLICT_MODEL="$2"
            shift 2
            ;;
        --python-client)
            if [[ $# -ge 2 && "$2" != --* ]]; then
                PYTHON_CLIENT="$2"
                shift 2
            else
                PYTHON_CLIENT="auto"
                shift
            fi
            ;;
        --container-script)
            if [[ $# -ge 2 && "$2" != --* ]]; then
                CONTAINER_SCRIPT="$2"
                shift 2
            else
                CONTAINER_SCRIPT="${ROOT_DIR}/packaging/container-run.sh"
                shift
            fi
            ;;
        --d3-accel-verified)
            D3_ACCEL_VERIFIED=1
            shift
            ;;
        --out-manifest)
            [[ $# -ge 2 ]] || die_usage "--out-manifest requires a path"
            OUT_MANIFEST="$2"
            shift 2
            ;;
        --host)
            [[ $# -ge 2 ]] || die_usage "--host requires an address"
            HOST="$2"
            shift 2
            ;;
        --port)
            [[ $# -ge 2 ]] || die_usage "--port requires a port number"
            PORT="$2"
            shift 2
            ;;
        --grace-ms)
            [[ $# -ge 2 ]] || die_usage "--grace-ms requires milliseconds"
            GRACE_MS="$2"
            shift 2
            ;;
        --model-drain-ms)
            [[ $# -ge 2 ]] || die_usage "--model-drain-ms requires milliseconds"
            MODEL_DRAIN_MS="$2"
            shift 2
            ;;
        --keep-alive-ttl-s)
            [[ $# -ge 2 ]] || die_usage "--keep-alive-ttl-s requires seconds"
            KEEP_ALIVE_TTL_S="$2"
            shift 2
            ;;
        --extra-server-arg)
            [[ $# -ge 2 ]] || die_usage "--extra-server-arg requires an argument"
            EXTRA_SERVER_ARGS+=("$2")
            shift 2
            ;;
        --workdir)
            [[ $# -ge 2 ]] || die_usage "--workdir requires a directory path"
            USER_WORKDIR="$2"
            shift 2
            ;;
        --keep-workdir)
            KEEP_WORKDIR=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            while [[ $# -gt 0 ]]; do
                EXTRA_SERVER_ARGS+=("$1")
                shift
            done
            break
            ;;
        *)
            die_usage "unknown option: $1"
            ;;
    esac
done

case "$MODE" in
    native|packaged|container) ;;
    *) die_usage "unsupported --mode '${MODE}' (expected native, packaged, or container)" ;;
esac

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [[ "$PORT" -gt 65535 ]]; then
    die_usage "--port must be an integer in 0..65535 (got '${PORT}')"
fi
if ! [[ "$GRACE_MS" =~ ^[0-9]+$ ]] || [[ "$GRACE_MS" -lt 100 || "$GRACE_MS" -gt 600000 ]]; then
    die_usage "--grace-ms must be an integer in 100..600000 (got '${GRACE_MS}')"
fi
if ! [[ "$MODEL_DRAIN_MS" =~ ^[0-9]+$ ]] || [[ "$MODEL_DRAIN_MS" -lt 100 || "$MODEL_DRAIN_MS" -gt 600000 ]]; then
    die_usage "--model-drain-ms must be an integer in 100..600000 (got '${MODEL_DRAIN_MS}')"
fi
if ! [[ "$KEEP_ALIVE_TTL_S" =~ ^[0-9]+$ ]] || [[ "$KEEP_ALIVE_TTL_S" -lt 1 || "$KEEP_ALIVE_TTL_S" -gt 600 ]]; then
    die_usage "--keep-alive-ttl-s must be an integer in 1..600 (got '${KEEP_ALIVE_TTL_S}')"
fi

if [[ -z "$SERVER_BIN" ]]; then
    if [[ "$MODE" == "packaged" ]]; then
        if [[ -x "/usr/bin/tripi-server" ]]; then
            SERVER_BIN="/usr/bin/tripi-server"
        elif [[ -x "/usr/local/bin/tripi-server" ]]; then
            SERVER_BIN="/usr/local/bin/tripi-server"
        else
            SERVER_BIN="/usr/bin/tripi-server"
        fi
    else
        SERVER_BIN="${ROOT_DIR}/build/tripi-server"
    fi
fi

if [[ -z "$CONTAINER_SCRIPT" && "$MODE" == "container" ]]; then
    CONTAINER_SCRIPT="${ROOT_DIR}/packaging/container-run.sh"
fi

if ! command -v python3 >/dev/null 2>&1; then
    printf 'error: python3 is required to run scripts/run_deploy_validation.sh\n' >&2
    exit 1
fi

if [[ -n "$USER_WORKDIR" ]]; then
    mkdir -p "$USER_WORKDIR"
    WORKDIR="$(cd "$USER_WORKDIR" && pwd)"
    chmod 0700 "$WORKDIR"
    OWNS_WORKDIR=0
else
    WORKDIR="$(mktemp -d /tmp/tripi_deploy_val.XXXXXX)"
    chmod 0700 "$WORKDIR"
    OWNS_WORKDIR=1
fi
cleanup() {
    if [[ "$OWNS_WORKDIR" -eq 1 && "$KEEP_WORKDIR" -eq 0 && -n "${WORKDIR:-}" && -d "${WORKDIR:-}" ]]; then
        chmod -R u+w "$WORKDIR" 2>/dev/null || true
        rm -rf "$WORKDIR"
    fi
}
trap cleanup EXIT

export TRIPI_D8_ROOT_DIR="$ROOT_DIR"
export TRIPI_D8_WORKDIR="$WORKDIR"
export TRIPI_D8_DRY_RUN="$DRY_RUN"
export TRIPI_D8_MODE="$MODE"
export TRIPI_D8_SERVER_BIN="$SERVER_BIN"
export TRIPI_D8_MODELS_CATALOG="$MODELS_CATALOG"
export TRIPI_D8_AUTH_CONFIG="$AUTH_CONFIG"
export TRIPI_D8_MODEL_A="$MODEL_A"
export TRIPI_D8_MODEL_B="$MODEL_B"
export TRIPI_D8_MODEL_A_ID="$MODEL_A_ID"
export TRIPI_D8_MODEL_B_ID="$MODEL_B_ID"
export TRIPI_D8_ACCEL_MODEL="$ACCEL_MODEL"
export TRIPI_D8_ACCEL_CONFLICT_MODEL="$ACCEL_CONFLICT_MODEL"
export TRIPI_D8_BROKEN_MODEL="$BROKEN_MODEL"
export TRIPI_D8_PYTHON_CLIENT="$PYTHON_CLIENT"
export TRIPI_D8_CONTAINER_SCRIPT="$CONTAINER_SCRIPT"
export TRIPI_D8_OUT_MANIFEST="$OUT_MANIFEST"
export TRIPI_D8_HOST="$HOST"
export TRIPI_D8_PORT="$PORT"
export TRIPI_D8_GRACE_MS="$GRACE_MS"
export TRIPI_D8_MODEL_DRAIN_MS="$MODEL_DRAIN_MS"
export TRIPI_D8_KEEP_ALIVE_TTL_S="$KEEP_ALIVE_TTL_S"
export TRIPI_D8_D3_ACCEL_VERIFIED="$D3_ACCEL_VERIFIED"

# Pass extra server args and original CLI args via private NUL-delimited files in WORKDIR
printf '%s\0' "${EXTRA_SERVER_ARGS[@]+"${EXTRA_SERVER_ARGS[@]}"}" > "${WORKDIR}/extra_args.bin"
printf '%s\0' "${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}" > "${WORKDIR}/orig_args.bin"
chmod 0600 "${WORKDIR}/extra_args.bin" "${WORKDIR}/orig_args.bin"

python3 - <<'PYEOF'
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import os
import platform
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# =============================================================================
# Configuration & Constants
# =============================================================================

ROOT_DIR = Path(os.environ["TRIPI_D8_ROOT_DIR"]).resolve()
WORKDIR = Path(os.environ["TRIPI_D8_WORKDIR"]).resolve()
DRY_RUN = os.environ["TRIPI_D8_DRY_RUN"] == "1"
MODE = os.environ["TRIPI_D8_MODE"]
SERVER_BIN = os.environ["TRIPI_D8_SERVER_BIN"]
MODELS_CATALOG_IN = os.environ["TRIPI_D8_MODELS_CATALOG"]
AUTH_CONFIG_IN = os.environ["TRIPI_D8_AUTH_CONFIG"]
MODEL_A_IN = os.environ["TRIPI_D8_MODEL_A"]
MODEL_B_IN = os.environ["TRIPI_D8_MODEL_B"]
MODEL_A_ID = os.environ["TRIPI_D8_MODEL_A_ID"]
MODEL_B_ID = os.environ["TRIPI_D8_MODEL_B_ID"]
ACCEL_MODEL_IN = os.environ["TRIPI_D8_ACCEL_MODEL"]
ACCEL_CONFLICT_IN = os.environ["TRIPI_D8_ACCEL_CONFLICT_MODEL"]
BROKEN_MODEL_PATH = os.environ["TRIPI_D8_BROKEN_MODEL"]
PYTHON_CLIENT_OPT = os.environ["TRIPI_D8_PYTHON_CLIENT"]
CONTAINER_SCRIPT_OPT = os.environ["TRIPI_D8_CONTAINER_SCRIPT"]
OUT_MANIFEST = os.environ["TRIPI_D8_OUT_MANIFEST"]
BIND_HOST = os.environ["TRIPI_D8_HOST"]
REQ_PORT = int(os.environ["TRIPI_D8_PORT"])
GRACE_MS = int(os.environ["TRIPI_D8_GRACE_MS"])
MODEL_DRAIN_MS = int(os.environ["TRIPI_D8_MODEL_DRAIN_MS"])
KEEP_ALIVE_TTL_S = int(os.environ["TRIPI_D8_KEEP_ALIVE_TTL_S"])
D3_ACCEL_VERIFIED = os.environ["TRIPI_D8_D3_ACCEL_VERIFIED"] == "1"


def read_nul_args(path: Path) -> List[str]:
    raw = path.read_bytes()
    if not raw or raw == b"\x00":
        return []
    parts = raw.split(b"\x00")
    if parts and parts[-1] == b"":
        parts = parts[:-1]
    return [p.decode("utf-8", errors="replace") for p in parts]


EXTRA_SERVER_ARGS = read_nul_args(WORKDIR / "extra_args.bin")
ORIG_CLI_ARGS = read_nul_args(WORKDIR / "orig_args.bin")

VALID_ROLES = {
    "chat", "completion", "embed_static", "embed",
    "rerank", "vision", "image", "detect",
}
VALID_DEVICE_POLICIES = {"auto", "cpu", "npu", "gpu", "accel"}
VALID_POLICIES = {"auto", "off", "on"}
VALID_BKV_POLICIES = {"auto", "off", "on", "exact", "bounded"}
VALID_KV_TYPES = {"auto", "f16", "q8_0"}
VALID_SCOPES = {"inference", "metrics", "admin"}
FORBIDDEN_PLAINTEXT_KEYS = {
    "key", "api_key", "secret", "token", "password",
    "bearer", "plaintext_key", "raw_key",
}
ALLOWED_CATALOG_ROOT_KEYS = {"ram_budget_bytes", "models"}
ALLOWED_CATALOG_MODEL_KEYS = {
    "id", "aliases", "model_path", "gguf_path", "drafter_path", "lora_path",
    "stream_path", "checkpoint_dir", "mmproj_path", "tnpu_path",
    "npu_cache_dir", "spv_dir", "role", "template", "resident_bytes",
    "preload", "pinned", "device_policy", "ttl_seconds", "n_threads",
    "tmax", "kv_type", "kv_window", "kv_sinks", "gpu_head_frac",
    "max_batch", "max_queued", "max_queued_per_tenant", "queue_timeout_ms",
    "default_max_tokens", "default_temperature", "default_top_k",
    "default_top_p", "default_repeat_penalty", "npu_policy",
    "gpu_head_policy", "bounded_kv_policy",
}
ALLOWED_AUTH_ROOT_KEYS = {"version", "admin_enabled", "cors", "keys"}
ALLOWED_AUTH_KEY_FIELDS = {
    "key_id", "key_sha256", "tenant_id", "scopes",
    "rpm", "max_concurrent", "tpm",
}
ALLOWED_AUTH_CORS_FIELDS = {
    "allowed_origins", "allowed_methods", "allowed_headers",
    "allow_credentials", "max_age_seconds",
}

SENSITIVE_ENV_RE = re.compile(
    r"(API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|BEARER|CREDENTIAL|AUTH_KEY|PRIVATE_KEY|_KEY$)",
    re.IGNORECASE,
)
SENSITIVE_FLAG_NAMES = {
    "--api-key", "--token", "--secret", "--bearer", "--password",
    "--tenant-a-key", "--tenant-b-key", "--admin-key",
}
SENSITIVE_FLAG_RE = re.compile(
    r"^--[a-z0-9_-]*(?:api-key|secret|token|password|passwd|bearer|auth-key)[a-z0-9_-]*$",
    re.IGNORECASE,
)


def is_sensitive_flag(flag: str) -> bool:
    fl = flag.lower()
    if fl in ("--auth-config", "--keep-alive-ttl-s", "--keep-workdir", "--tls-key"):
        return False
    return fl in SENSITIVE_FLAG_NAMES or bool(SENSITIVE_FLAG_RE.match(fl))

# =============================================================================
# Secret Registry & Airtight Redaction Engine
# =============================================================================

REGISTERED_SECRETS: Set[str] = set()


def register_secret(val: Optional[str]) -> None:
    if val and isinstance(val, str) and len(val.strip()) >= 6:
        REGISTERED_SECRETS.add(val.strip())


def collect_initial_secrets() -> None:
    for k, v in os.environ.items():
        if k.startswith("TRIPI_D8_") and k not in (
            "TRIPI_D8_TENANT_A_KEY",
            "TRIPI_D8_TENANT_B_KEY",
            "TRIPI_D8_ADMIN_KEY",
        ):
            continue
        if SENSITIVE_ENV_RE.search(k):
            register_secret(v)

    for argv in (ORIG_CLI_ARGS, EXTRA_SERVER_ARGS):
        i = 0
        while i < len(argv):
            arg = argv[i]
            if is_sensitive_flag(arg) and i + 1 < len(argv):
                register_secret(argv[i + 1])
                i += 2
                continue
            if "=" in arg:
                flag, val = arg.split("=", 1)
                if is_sensitive_flag(flag):
                    register_secret(val)
            i += 1


def redact_cli_list(args: List[str]) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        if is_sensitive_flag(arg) and i + 1 < len(args):
            register_secret(args[i + 1])
            out.append(arg)
            out.append("[REDACTED]")
            i += 2
            continue
        if "=" in arg:
            flag, val = arg.split("=", 1)
            if is_sensitive_flag(flag):
                register_secret(val)
                out.append(f"{flag}=[REDACTED]")
                i += 1
                continue
        out.append(redact_string(arg))
        i += 1
    return out


BEARER_RE = re.compile(r"(Bearer\s+)([^\s\"',;]+)", re.IGNORECASE)
XAPI_RE = re.compile(r"(x-api-key\s*[:=]\s*)([^\s\"',;]+)", re.IGNORECASE)
TOKEN_PREFIX_RE = re.compile(r"\b(?:tripi_[0-9a-fA-F]{16,}|sk-[A-Za-z0-9_-]{12,})\b")
FLAG_VAL_RE = re.compile(r"(--(?:api-key|token|secret|bearer|password)(?:=|\s+))([^\s\"']+)")


def redact_string(s: str) -> str:
    res = s
    for sec in sorted(REGISTERED_SECRETS, key=len, reverse=True):
        if sec in res:
            res = res.replace(sec, "[REDACTED]")
    res = BEARER_RE.sub(r"\1[REDACTED]", res)
    res = XAPI_RE.sub(r"\1[REDACTED]", res)
    res = TOKEN_PREFIX_RE.sub("[REDACTED]", res)
    res = FLAG_VAL_RE.sub(r"\1[REDACTED]", res)
    return res


def redact_object(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_string(obj)
    if isinstance(obj, list):
        return [redact_object(v) for v in obj]
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_PLAINTEXT_KEYS and isinstance(v, str) and v != "[REDACTED]":
                cleaned[k] = "[REDACTED]"
            else:
                cleaned[k] = redact_object(v)
        return cleaned
    return obj


def verify_no_secret_leaks(serialized_text: str) -> Tuple[bool, List[str]]:
    leaks: List[str] = []
    for sec in sorted(REGISTERED_SECRETS, key=len, reverse=True):
        if sec in serialized_text:
            leaks.append(f"registered_secret(len={len(sec)})")
    for m in BEARER_RE.finditer(serialized_text):
        if m.group(2) != "[REDACTED]":
            leaks.append("unredacted_bearer_token")
    for m in TOKEN_PREFIX_RE.finditer(serialized_text):
        leaks.append("unredacted_prefixed_token")
    return (len(leaks) == 0, leaks)


# =============================================================================
# Strict JSON Loader (Duplicate-Key & Embedded-NUL Aware)
# =============================================================================

def _reject_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if "\x00" in k:
            raise ValueError(f"embedded NUL in JSON key {k!r}")
        if k in out:
            raise ValueError(f"duplicate JSON key '{k}'")
        out[k] = v
    return out


def parse_strict_json_bytes(raw: bytes, max_bytes: int = 1024 * 1024) -> Any:
    if len(raw) > max_bytes:
        raise ValueError(f"JSON size {len(raw)} exceeds limit {max_bytes}")
    if b"\x00" in raw:
        raise ValueError("embedded NUL byte in JSON file")
    text = raw.decode("utf-8")
    obj = json.loads(text, object_pairs_hook=_reject_dup_keys)
    return obj


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Strict S3 Model Catalog & H2 Auth Validators
# =============================================================================

MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]+$")
TENANT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def validate_abs_path(p: Any, field: str) -> None:
    if not isinstance(p, str) or not p or len(p) > 4096:
        raise ValueError(f"{field}: must be non-empty string <= 4096 bytes")
    if "\x00" in p or any(ord(c) < 0x20 or ord(c) == 0x7F for c in p):
        raise ValueError(f"{field}: control/NUL byte forbidden")
    if not p.startswith("/") or p == "/":
        raise ValueError(f"{field}: must be an absolute path (got {p!r})")
    if ".." in p.split("/"):
        raise ValueError(f"{field}: path traversal '..' forbidden")


def validate_model_id(mid: Any, field: str) -> None:
    if not isinstance(mid, str) or not (1 <= len(mid) <= 128):
        raise ValueError(f"{field}: model ID must be 1..128 chars")
    if not MODEL_ID_RE.match(mid) or mid.startswith("/") or mid.endswith("/"):
        raise ValueError(f"{field}: invalid model ID {mid!r}")
    if ".." in mid or "//" in mid or "." in mid.split("/"):
        raise ValueError(f"{field}: illegal traversal/segment in model ID {mid!r}")


def validate_s3_catalog(doc: Any) -> Dict[str, Any]:
    if not isinstance(doc, dict):
        raise ValueError("catalog root must be a JSON object")
    unknown_root = set(doc.keys()) - ALLOWED_CATALOG_ROOT_KEYS
    if unknown_root:
        raise ValueError(f"unknown catalog root keys: {sorted(unknown_root)}")
    if "ram_budget_bytes" not in doc or "models" not in doc:
        raise ValueError("catalog requires 'ram_budget_bytes' and 'models'")
    rb = doc["ram_budget_bytes"]
    if isinstance(rb, bool) or not isinstance(rb, int) or rb <= 0:
        raise ValueError("ram_budget_bytes must be a positive integer")
    models = doc["models"]
    if not isinstance(models, list) or not (1 <= len(models) <= 32):
        raise ValueError("models must be a list of 1..32 model objects")

    seen_idents: Set[str] = set()
    summary_models: List[Dict[str, Any]] = []
    for idx, m in enumerate(models):
        if not isinstance(m, dict):
            raise ValueError(f"models[{idx}]: must be an object")
        unknown_m = set(m.keys()) - ALLOWED_CATALOG_MODEL_KEYS
        if unknown_m:
            raise ValueError(f"models[{idx}]: unknown keys {sorted(unknown_m)}")
        if "id" not in m or "resident_bytes" not in m:
            raise ValueError(f"models[{idx}]: missing required 'id' or 'resident_bytes'")
        validate_model_id(m["id"], f"models[{idx}].id")
        if m["id"] in seen_idents:
            raise ValueError(f"models[{idx}]: duplicate id '{m['id']}'")
        seen_idents.add(m["id"])

        has_mp = "model_path" in m and m["model_path"] is not None
        has_gp = "gguf_path" in m and m["gguf_path"] is not None
        if has_mp == has_gp:
            raise ValueError(f"models[{idx}]: specify exactly one of model_path or gguf_path")
        primary_path = m["model_path"] if has_mp else m["gguf_path"]
        validate_abs_path(primary_path, f"models[{idx}].model_path")

        for opt_p in ("drafter_path", "lora_path", "stream_path", "checkpoint_dir",
                      "mmproj_path", "tnpu_path", "npu_cache_dir", "spv_dir"):
            if opt_p in m and m[opt_p] is not None:
                validate_abs_path(m[opt_p], f"models[{idx}].{opt_p}")

        res_b = m["resident_bytes"]
        if isinstance(res_b, bool) or not isinstance(res_b, int) or res_b <= 0:
            raise ValueError(f"models[{idx}].resident_bytes must be positive integer")

        aliases = m.get("aliases") or []
        if not isinstance(aliases, list) or len(aliases) > 32:
            raise ValueError(f"models[{idx}].aliases must be list <= 32")
        for ai, al in enumerate(aliases):
            validate_model_id(al, f"models[{idx}].aliases[{ai}]")
            if al in seen_idents:
                raise ValueError(f"models[{idx}]: duplicate/colliding alias '{al}'")
            seen_idents.add(al)

        role = m.get("role", "chat")
        if role not in VALID_ROLES:
            raise ValueError(f"models[{idx}]: invalid role '{role}'")
        dpol = m.get("device_policy", "auto")
        if dpol not in VALID_DEVICE_POLICIES:
            raise ValueError(f"models[{idx}]: invalid device_policy '{dpol}'")
        preload = bool(m.get("preload", False))
        ttl = m.get("ttl_seconds", 300)
        if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < -1 or ttl > 315360000:
            raise ValueError(f"models[{idx}]: ttl_seconds out of range")
        pinned = m.get("pinned", ttl == -1)
        if "pinned" in m and "ttl_seconds" in m:
            if pinned and ttl != -1:
                raise ValueError(f"models[{idx}]: contradictory pinned=true with ttl_seconds={ttl}")
            if not pinned and ttl == -1:
                raise ValueError(f"models[{idx}]: contradictory pinned=false with ttl_seconds=-1")
        mq = m.get("max_queued", 64)
        mqt = m.get("max_queued_per_tenant", min(16, mq))
        if not (1 <= mq <= 256) or not (1 <= mqt <= 64) or mqt > mq:
            raise ValueError(f"models[{idx}]: invalid queue bounds max_queued={mq} per_tenant={mqt}")

        summary_models.append({
            "id": m["id"],
            "aliases": list(aliases),
            "role": role,
            "device_policy": dpol,
            "preload": preload,
            "pinned": bool(pinned),
            "ttl_seconds": ttl,
            "resident_bytes": res_b,
            "max_queued": mq,
            "max_queued_per_tenant": mqt,
            "path_exists": os.path.exists(primary_path),
        })

    return {
        "ram_budget_bytes": rb,
        "model_count": len(summary_models),
        "models": summary_models,
    }


def validate_h2_auth_config(doc: Any) -> Dict[str, Any]:
    if not isinstance(doc, dict):
        raise ValueError("auth config root must be a JSON object")
    for k in doc.keys():
        if k.lower() in FORBIDDEN_PLAINTEXT_KEYS:
            raise ValueError(f"forbidden plaintext credential field '{k}' in auth config root")
    unknown_root = set(doc.keys()) - ALLOWED_AUTH_ROOT_KEYS
    if unknown_root:
        raise ValueError(f"unknown auth config root keys: {sorted(unknown_root)}")
    ver = doc.get("version", 1)
    if isinstance(ver, bool) or ver != 1:
        raise ValueError(f"auth config version must be 1 (got {ver!r})")
    if "cors" in doc:
        cors = doc["cors"]
        if not isinstance(cors, dict):
            raise ValueError("auth config cors must be object")
        for ck in cors.keys():
            if ck.lower() in FORBIDDEN_PLAINTEXT_KEYS:
                raise ValueError(f"forbidden plaintext field '{ck}' in cors")
        unk_c = set(cors.keys()) - ALLOWED_AUTH_CORS_FIELDS
        if unk_c:
            raise ValueError(f"unknown cors keys: {sorted(unk_c)}")
    keys = doc.get("keys")
    if not isinstance(keys, list) or not (1 <= len(keys) <= 64):
        raise ValueError("auth config keys must be list of 1..64 entries")

    seen_digests: Set[str] = set()
    seen_key_ids: Set[str] = set()
    tenant_limits: Dict[str, Tuple[int, int, int]] = {}
    tenants_order: List[str] = []

    for idx, entry in enumerate(keys):
        if not isinstance(entry, dict):
            raise ValueError(f"keys[{idx}]: must be object")
        for ek in entry.keys():
            if ek.lower() in FORBIDDEN_PLAINTEXT_KEYS:
                raise ValueError(f"keys[{idx}]: forbidden plaintext credential field '{ek}'")
        unk_e = set(entry.keys()) - ALLOWED_AUTH_KEY_FIELDS
        if unk_e:
            raise ValueError(f"keys[{idx}]: unknown keys {sorted(unk_e)}")
        for req in ("key_sha256", "tenant_id", "scopes", "rpm", "max_concurrent", "tpm"):
            if req not in entry:
                raise ValueError(f"keys[{idx}]: missing required field '{req}'")
        digest = entry["key_sha256"]
        if not isinstance(digest, str) or not SHA256_HEX_RE.match(digest):
            raise ValueError(f"keys[{idx}]: key_sha256 must be 64 hex chars")
        dlow = digest.lower()
        if dlow == EMPTY_SHA256 or len(set(bytes.fromhex(dlow))) < 12:
            raise ValueError(f"keys[{idx}]: low-entropy or empty key_sha256 rejected")
        if dlow in seen_digests:
            raise ValueError(f"keys[{idx}]: duplicate key_sha256")
        seen_digests.add(dlow)

        tid = entry["tenant_id"]
        if not isinstance(tid, str) or not TENANT_ID_RE.match(tid) or ".." in tid:
            raise ValueError(f"keys[{idx}]: invalid tenant_id {tid!r}")
        kid = entry.get("key_id")
        if kid is not None:
            if not isinstance(kid, str) or not TENANT_ID_RE.match(kid) or ".." in kid:
                raise ValueError(f"keys[{idx}]: invalid key_id {kid!r}")
            if kid in seen_key_ids:
                raise ValueError(f"keys[{idx}]: duplicate key_id {kid!r}")
            seen_key_ids.add(kid)

        scopes = entry["scopes"]
        if not isinstance(scopes, list) or not scopes or len(set(scopes)) != len(scopes):
            raise ValueError(f"keys[{idx}]: scopes must be non-empty unique list")
        for sc in scopes:
            if sc not in VALID_SCOPES:
                raise ValueError(f"keys[{idx}]: unknown scope '{sc}'")

        rpm, mc, tpm = entry["rpm"], entry["max_concurrent"], entry["tpm"]
        for name, val, lo, hi in (
            ("rpm", rpm, 1, 1_000_000),
            ("max_concurrent", mc, 1, 4096),
            ("tpm", tpm, 1, 1_000_000_000),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
                raise ValueError(f"keys[{idx}].{name} out of range [{lo}, {hi}]")

        lim = (rpm, mc, tpm)
        if tid in tenant_limits:
            if tenant_limits[tid] != lim:
                raise ValueError(f"keys[{idx}]: inconsistent quota limits for tenant '{tid}'")
        else:
            tenant_limits[tid] = lim
            tenants_order.append(tid)

    return {
        "admin_enabled": bool(doc.get("admin_enabled", False)),
        "key_count": len(keys),
        "tenants": tenants_order,
        "plaintext_keys_present": False,
    }


# =============================================================================
# Helpers: Ephemeral Port, Process RSS, Safe Graceful Teardown (Zero Forced Kill)
# =============================================================================

def pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def read_proc_rss_mib(pid: int) -> Optional[float]:
    try:
        txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for ln in txt.splitlines():
        if ln.startswith("VmRSS:"):
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / 1024.0, 2)
    return None


def safe_stop_server(
    proc: subprocess.Popen,
    term_wait_ms: int,
    int_wait_ms: int = 2000,
    on_after_sigterm: Any = None,
) -> Dict[str, Any]:
    """CIX P1 PanVK-safe teardown: SIGTERM -> bounded wait -> SIGINT -> bounded wait.

    NEVER escalates to forced termination. On hang, reports live PID and marks
    board_unsafe=True while leaving the process running safely.
    """
    t0 = time.monotonic()
    result: Dict[str, Any] = {
        "pid": proc.pid,
        "exited": False,
        "exit_code": None,
        "signal_used": "SIGTERM",
        "shutdown_ms": 0.0,
        "forced_kill_used": False,
        "board_unsafe": False,
    }
    if proc.poll() is not None:
        result["exited"] = True
        result["exit_code"] = proc.returncode
        result["signal_used"] = "ALREADY_EXITED"
        return result

    try:
        proc.send_signal(signal.SIGTERM)
    except ProcessLookupError:
        result["exited"] = True
        result["exit_code"] = proc.poll()
        return result

    if on_after_sigterm is not None:
        try:
            result["post_sigterm_probe"] = on_after_sigterm()
        except Exception as exc:
            result["post_sigterm_probe"] = {"error": f"{type(exc).__name__}: {exc}"}

    deadline = time.monotonic() + (term_wait_ms / 1000.0)
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            result["exited"] = True
            result["exit_code"] = rc
            result["shutdown_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
            return result
        time.sleep(0.025)

    # Bounded escalation to SIGINT ONLY (never forced termination)
    result["signal_used"] = "SIGTERM+SIGINT"
    try:
        proc.send_signal(signal.SIGINT)
    except ProcessLookupError:
        result["exited"] = True
        result["exit_code"] = proc.poll()
        result["shutdown_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
        return result

    deadline2 = time.monotonic() + (int_wait_ms / 1000.0)
    while time.monotonic() < deadline2:
        rc = proc.poll()
        if rc is not None:
            result["exited"] = True
            result["exit_code"] = rc
            result["shutdown_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
            return result
        time.sleep(0.025)

    # Hung after SIGTERM + SIGINT: report PID, mark board_unsafe, DO NOT force-kill.
    result["shutdown_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    result["board_unsafe"] = True
    sys.stderr.write(
        f"[deploy-val][ERROR][BOARD-UNSAFE] server pid={proc.pid} remained alive after "
        f"SIGTERM ({term_wait_ms}ms) + SIGINT ({int_wait_ms}ms); leaving process alive "
        f"without forced termination to protect CIX P1 Mali-G720 GPU MCU.\n"
    )
    return result


# =============================================================================
# Lightweight HTTP/1.1 Helpers (Zero External Dependencies)
# =============================================================================

def http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    headers: Optional[Dict[str, str]] = None,
    body_obj: Any = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], bytes]:
    hdrs = dict(headers or {})
    raw_body: Optional[bytes] = None
    if body_obj is not None:
        raw_body = json.dumps(body_obj).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
        hdrs["Content-Length"] = str(len(raw_body))
    hdrs.setdefault("Connection", "close")

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, data
    finally:
        conn.close()


def auth_headers(token: str, tenant_hdr: Optional[str] = None, use_x_api_key: bool = False) -> Dict[str, str]:
    h: Dict[str, str] = {}
    if use_x_api_key:
        h["X-API-Key"] = token
    else:
        h["Authorization"] = f"Bearer {token}"
    if tenant_hdr is not None:
        h["X-Tenant-Id"] = tenant_hdr
    return h


def open_stream_and_abort(
    host: str,
    port: int,
    path: str,
    headers: Dict[str, str],
    body_obj: Dict[str, Any],
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Open a real HTTP/1.1 streaming request, read status + first chunk, then drop TCP socket."""
    raw_body = json.dumps(body_obj).encode("utf-8")
    req_lines = [
        f"POST {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        f"Content-Length: {len(raw_body)}",
        "Connection: close",
    ]
    for k, v in headers.items():
        req_lines.append(f"{k}: {v}")
    payload = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8") + raw_body

    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(payload)
        buf = b""
        while b"\r\n\r\n" not in buf and len(buf) < 16384:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        parts = status_line.split()
        status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        # Read at least one body chunk before disconnecting mid-stream
        if not rest:
            try:
                rest = sock.recv(256)
            except socket.timeout:
                rest = b""
        return {
            "status_code": status_code,
            "first_chunk_bytes": len(rest),
            "aborted_mid_stream": True,
        }
    finally:
        try:
            sock.close()
        except OSError:
            pass


def run_stream_until_eof(
    host: str,
    port: int,
    path: str,
    headers: Dict[str, str],
    body_obj: Dict[str, Any],
    started_evt: threading.Event,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Open a live SSE/NDJSON stream, signal started_evt after first bytes, and read until EOF."""
    raw_body = json.dumps(body_obj).encode("utf-8")
    hdrs = dict(headers)
    hdrs["Content-Type"] = "application/json"
    hdrs["Content-Length"] = str(len(raw_body))
    hdrs["Connection"] = "close"

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    chunks = 0
    total_bytes = 0
    status = 0
    err = None
    try:
        conn.request("POST", path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        status = resp.status
        while True:
            data = resp.read(256)
            if not data:
                break
            chunks += 1
            total_bytes += len(data)
            if not started_evt.is_set():
                started_evt.set()
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        if not started_evt.is_set():
            started_evt.set()
        conn.close()
    return {
        "status": status,
        "chunks": chunks,
        "total_bytes": total_bytes,
        "error": err,
    }


# =============================================================================
# Packaged Systemd Unit & D1 / D3 Hook Helpers
# =============================================================================

def audit_packaged_service() -> Dict[str, Any]:
    candidates = [
        Path("/usr/lib/systemd/system/tripi-server.service"),
        ROOT_DIR / "packaging" / "tripi-server.service",
    ]
    unit_path = next((p for p in candidates if p.is_file()), None)
    if unit_path is None:
        return {"ok": False, "error": "tripi-server.service not found"}
    txt = unit_path.read_text(encoding="utf-8", errors="replace")
    checks = {
        "kill_signal_sigterm": bool(re.search(r"^KillSignal=SIGTERM\s*$", txt, re.M)),
        "send_forced_kill_no": bool(re.search(r"^SendSIGKILL=no\s*$", txt, re.M)),
        "kill_mode_cgroup": bool(re.search(r"^KillMode=control-group\s*$", txt, re.M)),
        "protect_kernel_tunables": bool(re.search(r"^ProtectKernelTunables=yes\s*$", txt, re.M)),
    }
    m_to = re.search(r"^TimeoutStopSec=(\d+)\s*$", txt, re.M)
    timeout_stop_s = int(m_to.group(1)) if m_to else 0
    grace_s = (GRACE_MS + 999) // 1000
    checks["timeout_exceeds_grace"] = timeout_stop_s > grace_s
    return {
        "ok": all(checks.values()),
        "unit_path": str(unit_path),
        "timeout_stop_sec": timeout_stop_s,
        "checks": checks,
    }


def run_d1_python_hook() -> Dict[str, Any]:
    if not PYTHON_CLIENT_OPT or PYTHON_CLIENT_OPT == "off":
        return {
            "status": "SKIPPED",
            "reason": "--python-client not requested",
        }
    py_root = ROOT_DIR / "bindings" / "python"
    lib_dir_hint: Optional[str] = None
    if PYTHON_CLIENT_OPT != "auto":
        cand = Path(PYTHON_CLIENT_OPT)
        if not cand.is_absolute():
            cand = (ROOT_DIR / cand).resolve()
        if cand.is_dir() and (cand / "tripi" / "__init__.py").is_file():
            py_root = cand
        elif cand.exists():
            lib_dir_hint = str(cand)
        else:
            return {
                "status": "FAIL",
                "error": f"--python-client path does not exist: {PYTHON_CLIENT_OPT}",
            }

    if not (py_root / "tripi" / "__init__.py").is_file():
        return {
            "status": "FAIL",
            "error": f"Python binding package not found under {py_root}",
        }

    # Subprocess import + LP64 struct layout smoke (zero side effects on parent)
    probe_code = """
import ctypes, json, os, sys
from tripi import (
    Engine, GenOptions, GenParams, Policy,
    TRIPI_ENGINE_ABI_V1_0, TRIPI_ENGINE_ABI_V1_1, TRIPI_ENGINE_ABI_V1_2,
    __version__, load_library, TriPiLibraryNotFoundError,
)
from tripi._abi import (
    TriPiAbiEngineConfig, TriPiAbiGenParams, TriPiAbiEngineInfo,
    TriPiAbiGenStats, TriPiAbiGenOptions,
)
info = {
    "package_version": __version__,
    "abi_v1_2": hex(TRIPI_ENGINE_ABI_V1_2),
    "struct_sizes": {
        "TriPiAbiEngineConfig": ctypes.sizeof(TriPiAbiEngineConfig),
        "TriPiAbiGenParams": ctypes.sizeof(TriPiAbiGenParams),
        "TriPiAbiEngineInfo": ctypes.sizeof(TriPiAbiEngineInfo),
        "TriPiAbiGenStats": ctypes.sizeof(TriPiAbiGenStats),
        "TriPiAbiGenOptions": ctypes.sizeof(TriPiAbiGenOptions),
    },
    "dso_loaded": False,
    "dso_abi": None,
}
assert info["struct_sizes"]["TriPiAbiEngineConfig"] == 64
assert info["struct_sizes"]["TriPiAbiGenParams"] == 56
assert info["struct_sizes"]["TriPiAbiEngineInfo"] == 144
assert info["struct_sizes"]["TriPiAbiGenStats"] == 88
assert info["struct_sizes"]["TriPiAbiGenOptions"] == 128

lib_hint = os.environ.get("TRIPI_D8_D1_LIB_HINT") or None
try:
    lib = load_library(lib_dir=lib_hint)
    info["dso_loaded"] = True
    info["dso_abi"] = hex(lib.abi_version)
except TriPiLibraryNotFoundError:
    info["dso_loaded"] = False
print(json.dumps(info))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(py_root) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    if lib_dir_hint:
        env["TRIPI_D8_D1_LIB_HINT"] = lib_dir_hint
    cp = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if cp.returncode != 0:
        return {
            "status": "FAIL",
            "error": (cp.stderr or cp.stdout).strip()[:400],
        }
    parsed = json.loads(cp.stdout.strip())
    return {
        "status": "PASS",
        "python_package_dir": str(py_root),
        "board_dso_parity_status": "MEASURED" if parsed.get("dso_loaded") and not DRY_RUN else "PENDING",
        "probe": parsed,
    }


def run_d3_container_hook() -> Dict[str, Any]:
    if not CONTAINER_SCRIPT_OPT:
        return {
            "status": "SKIPPED",
            "reason": "--container-script not requested and mode != container",
        }
    cscript = Path(CONTAINER_SCRIPT_OPT)
    if not cscript.is_absolute():
        cscript = (ROOT_DIR / cscript).resolve()
    if not cscript.is_file():
        return {
            "status": "FAIL",
            "error": f"container wrapper script not found: {cscript}",
        }

    grace_s = (GRACE_MS + 999) // 1000
    stop_timeout = max(45, grace_s + 15)
    models_dir_arg = str(Path(MODEL_A_IN).parent) if MODEL_A_IN else "/srv/tripi/models"
    state_dir_arg = str(WORKDIR / "d3_state")
    os.makedirs(state_dir_arg, exist_ok=True)

    # 1. Default GPU-free dry-run launch plan
    cmd_launch = [
        "bash", str(cscript), "--dry-run", "--gpu-free",
        "--engine", "podman",
        "--models-dir", models_dir_arg,
        "--state-dir", state_dir_arg,
        "--shutdown-grace-ms", str(GRACE_MS),
        "--stop-timeout", str(stop_timeout),
        "--port", str(REQ_PORT if REQ_PORT > 0 else 8000),
    ]
    cp_launch = subprocess.run(cmd_launch, capture_output=True, text=True, timeout=15)
    if cp_launch.returncode != 0:
        return {
            "status": "FAIL",
            "error": f"container-run.sh --dry-run failed: {(cp_launch.stderr or cp_launch.stdout).strip()[:300]}",
        }
    launch_out = cp_launch.stdout
    launch_checks = {
        "read_only_rootfs": "--read-only" in launch_out,
        "cap_drop_all": "--cap-drop=ALL" in launch_out,
        "no_new_privileges": "no-new-privileges:true" in launch_out,
        "stop_signal_sigterm": "--stop-signal=SIGTERM" in launch_out,
        "models_mount_ro": ":/models:ro" in launch_out,
        "state_mount_rw": ":/var/lib/tripi:rw" in launch_out,
        "gpu_free_default": "TRIPI_GPU=0" in launch_out and "TRIPI_NPU=0" in launch_out,
    }

    # 2. Safe non-forced-kill --stop --dry-run plan
    cmd_stop = [
        "bash", str(cscript), "--stop", "--dry-run",
        "--engine", "podman",
        "--name", "tripi-server",
        "--shutdown-grace-ms", str(GRACE_MS),
        "--stop-timeout", str(stop_timeout),
    ]
    cp_stop = subprocess.run(cmd_stop, capture_output=True, text=True, timeout=15)
    if cp_stop.returncode != 0:
        return {
            "status": "FAIL",
            "error": f"container-run.sh --stop --dry-run failed: {(cp_stop.stderr or cp_stop.stdout).strip()[:300]}",
        }
    stop_out = cp_stop.stdout
    stop_checks = {
        "sends_sigterm": "kill --signal=SIGTERM" in stop_out,
        "falls_back_to_sigint": "kill --signal=SIGINT" in stop_out,
        "no_forced_kill_cmd": ("--signal=KILL" not in stop_out and "-9" not in stop_out),
    }

    # 3. Fail-closed negative check: --accel WITHOUT --confirm-no-sigkill MUST fail
    cmd_neg = [
        "bash", str(cscript), "--dry-run", "--accel",
        "--engine", "podman",
        "--models-dir", models_dir_arg,
        "--state-dir", state_dir_arg,
    ]
    cp_neg = subprocess.run(cmd_neg, capture_output=True, text=True, timeout=15)
    accel_fail_closed = cp_neg.returncode != 0

    accel_plan_ok = True
    accel_launch_line = None
    if D3_ACCEL_VERIFIED:
        cmd_acc = [
            "bash", str(cscript), "--dry-run", "--accel", "--confirm-no-sigkill",
            "--engine", "podman",
            "--models-dir", models_dir_arg,
            "--state-dir", state_dir_arg,
            "--shutdown-grace-ms", str(GRACE_MS),
            "--stop-timeout", str(max(60, grace_s + 15)),
        ]
        cp_acc = subprocess.run(cmd_acc, capture_output=True, text=True, timeout=15)
        accel_plan_ok = (
            cp_acc.returncode == 0
            and "--device /dev/dri" in cp_acc.stdout
            and "--device /dev/aipu" in cp_acc.stdout
            and "SAFE_STOP_CMD:" in cp_acc.stdout
        )
        for ln in cp_acc.stdout.splitlines():
            if ln.startswith("LAUNCH_CMD:"):
                accel_launch_line = ln

    all_ok = (
        all(launch_checks.values())
        and all(stop_checks.values())
        and accel_fail_closed
        and accel_plan_ok
    )
    launch_line = next((ln for ln in launch_out.splitlines() if ln.startswith("LAUNCH_CMD:")), "")
    safe_stop_line = next((ln for ln in launch_out.splitlines() if ln.startswith("SAFE_STOP_CMD:")), "")
    return {
        "status": "PASS" if all_ok else "FAIL",
        "container_script": str(cscript),
        "launch_checks": launch_checks,
        "stop_checks": stop_checks,
        "accel_without_confirm_rejected": accel_fail_closed,
        "accel_verified_plan_checked": D3_ACCEL_VERIFIED,
        "accel_verified_plan_ok": accel_plan_ok,
        "launch_cmd_preview": launch_line,
        "safe_stop_cmd_preview": safe_stop_line,
        "accel_launch_cmd_preview": accel_launch_line,
        "board_container_status": "PENDING",
    }


# =============================================================================
# Main D8 Validation Runner
# =============================================================================

def main() -> int:
    collect_initial_secrets()

    steps: List[Dict[str, Any]] = []
    overall_failed = False
    board_unsafe = False
    forced_kill_used = False

    def record_step(step_id: str, name: str, status: str, t0: float, details: Dict[str, Any]) -> None:
        nonlocal overall_failed
        dur_ms = round((time.monotonic() - t0) * 1000.0, 2)
        steps.append({
            "id": step_id,
            "name": name,
            "status": status,
            "duration_ms": dur_ms,
            "details": details,
        })
        if status == "FAIL":
            overall_failed = True
        sys.stdout.write(f"[{status:7s}] {step_id}: {name} ({dur_ms:.1f} ms)\n")
        sys.stdout.flush()

    telemetry: Dict[str, Any] = {
        "rss_mib_baseline": None,
        "rss_mib_loaded": None,
        "rss_mib_after_evict": None,
        "rss_mib_after_unload": None,
        "ram_reserved_bytes_loaded": None,
        "ram_reserved_bytes_after_evict": None,
        "ram_reserved_bytes_after_unload": None,
        "device_reservations_peak": None,
        "device_reservations_final": None,
        "metrics_scrapes_ok": 0,
        "metrics_scrapes_err": 0,
        "sigterm_shutdown_ms": None,
        "sigterm_exit_code": None,
    }

    # Resolve git & version provenance
    def git_cmd(*args: str) -> str:
        try:
            cp = subprocess.run(
                ["git", "-C", str(ROOT_DIR), *args],
                capture_output=True, text=True, timeout=5,
            )
            return cp.stdout.strip() if cp.returncode == 0 else "unknown"
        except Exception:
            return "unknown"

    git_commit = git_cmd("rev-parse", "HEAD")
    git_short = git_cmd("rev-parse", "--short", "HEAD")
    git_dirty = bool(git_cmd("status", "--porcelain"))
    version_file = ROOT_DIR / "VERSION"
    tripi_version = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else "unknown"

    # -------------------------------------------------------------------------
    # Stage 1: Generate / Validate 2-Model S3 Catalog & 2-Tenant Scoped H2 Auth
    # -------------------------------------------------------------------------
    t1 = time.monotonic()
    catalog_path = WORKDIR / "models_catalog.json"
    auth_path = WORKDIR / "auth.json"
    catalog_source = "explicit" if MODELS_CATALOG_IN else "generated"
    auth_source = "explicit" if AUTH_CONFIG_IN else "generated"

    tenant_a_key = os.environ.get("TRIPI_D8_TENANT_A_KEY", "")
    tenant_b_key = os.environ.get("TRIPI_D8_TENANT_B_KEY", "")
    admin_key = os.environ.get("TRIPI_D8_ADMIN_KEY", "")

    model_a_path = MODEL_A_IN or "/models/tripi-cpu-chat-a.gguf"
    model_b_path = MODEL_B_IN or "/models/tripi-cpu-complete-b.gguf"
    accel_path = ACCEL_MODEL_IN
    accel_conflict_path = ACCEL_CONFLICT_IN or ACCEL_MODEL_IN
    has_accel_pair = bool(accel_path)

    catalog_summary: Dict[str, Any] = {}
    auth_summary: Dict[str, Any] = {}
    catalog_sha256: Optional[str] = None
    auth_sha256: Optional[str] = None
    model_a_id_eff = MODEL_A_ID
    model_b_id_eff = MODEL_B_ID
    accel_id_eff = "accel-candidate" if has_accel_pair else None
    accel_conflict_id_eff = "accel-conflict" if has_accel_pair else None
    fault_model_id_eff = "fault-probe"

    try:
        # Catalog
        if MODELS_CATALOG_IN:
            src_cat = Path(MODELS_CATALOG_IN)
            raw_cat = src_cat.read_bytes()
            cat_doc = parse_strict_json_bytes(raw_cat)
            catalog_summary = validate_s3_catalog(cat_doc)
            catalog_path = src_cat.resolve()
            catalog_sha256 = sha256_bytes(raw_cat)
            mods = catalog_summary["models"]
            if len(mods) >= 1:
                model_a_id_eff = mods[0]["id"]
            if len(mods) >= 2:
                model_b_id_eff = mods[1]["id"]
            accel_mods = [m["id"] for m in mods if m["device_policy"] in ("accel", "npu", "gpu")]
            if len(accel_mods) >= 2:
                has_accel_pair = True
                accel_id_eff, accel_conflict_id_eff = accel_mods[0], accel_mods[1]
            elif len(accel_mods) == 1:
                accel_id_eff = accel_mods[0]
                has_accel_pair = False
            fault_mods = [m["id"] for m in mods if not m["path_exists"]]
            if fault_mods:
                fault_model_id_eff = fault_mods[0]
        else:
            def est_size(p: str, default_b: int) -> int:
                try:
                    st = os.stat(p)
                    return max(st.st_size, 1024 * 1024)
                except OSError:
                    return default_b

            models_list: List[Dict[str, Any]] = [
                {
                    "id": MODEL_A_ID,
                    "aliases": ["chat-a"],
                    "model_path": model_a_path,
                    "role": "chat",
                    "resident_bytes": est_size(model_a_path, 268_435_456),
                    "preload": True,
                    "pinned": False,
                    "device_policy": "cpu",
                    "ttl_seconds": 300,
                    "tmax": 2048,
                    "max_batch": 2,
                    "max_queued": 4,
                    "max_queued_per_tenant": 2,
                    "queue_timeout_ms": 5000,
                    "default_max_tokens": 64,
                    "default_temperature": 0.0,
                },
                {
                    "id": MODEL_B_ID,
                    "aliases": ["complete-b"],
                    "model_path": model_b_path,
                    "role": "completion",
                    "resident_bytes": est_size(model_b_path, 268_435_456),
                    "preload": False,
                    "pinned": False,
                    "device_policy": "cpu",
                    "ttl_seconds": 30,
                    "tmax": 2048,
                    "max_batch": 2,
                    "max_queued": 4,
                    "max_queued_per_tenant": 2,
                    "queue_timeout_ms": 5000,
                    "default_max_tokens": 64,
                    "default_temperature": 0.0,
                },
            ]
            if has_accel_pair:
                models_list.append({
                    "id": "accel-candidate",
                    "model_path": accel_path,
                    "role": "chat",
                    "resident_bytes": est_size(accel_path, 536_870_912),
                    "preload": False,
                    "pinned": False,
                    "device_policy": "accel",
                    "ttl_seconds": 60,
                    "tmax": 2048,
                    "max_batch": 2,
                    "max_queued": 4,
                    "max_queued_per_tenant": 2,
                })
                models_list.append({
                    "id": "accel-conflict",
                    "model_path": accel_conflict_path,
                    "role": "chat",
                    "resident_bytes": est_size(accel_conflict_path, 536_870_912),
                    "preload": False,
                    "pinned": False,
                    "device_policy": "accel",
                    "ttl_seconds": 60,
                    "tmax": 2048,
                    "max_batch": 2,
                    "max_queued": 4,
                    "max_queued_per_tenant": 2,
                })
            models_list.append({
                "id": fault_model_id_eff,
                "model_path": BROKEN_MODEL_PATH,
                "role": "chat",
                "resident_bytes": 67_108_864,
                "preload": False,
                "pinned": False,
                "device_policy": "cpu",
                "ttl_seconds": 30,
                "tmax": 512,
                "max_batch": 1,
                "max_queued": 2,
                "max_queued_per_tenant": 1,
            })

            ram_budget = sum(m["resident_bytes"] for m in models_list) + 536_870_912
            cat_doc = {
                "ram_budget_bytes": ram_budget,
                "models": models_list,
            }
            raw_cat = (json.dumps(cat_doc, indent=2) + "\n").encode("utf-8")
            catalog_summary = validate_s3_catalog(parse_strict_json_bytes(raw_cat))
            catalog_path.write_bytes(raw_cat)
            os.chmod(catalog_path, 0o600)
            catalog_sha256 = sha256_bytes(raw_cat)

        # Auth config
        if AUTH_CONFIG_IN:
            src_auth = Path(AUTH_CONFIG_IN)
            raw_auth = src_auth.read_bytes()
            auth_doc = parse_strict_json_bytes(raw_auth)
            auth_summary = validate_h2_auth_config(auth_doc)
            auth_path = src_auth.resolve()
            auth_sha256 = sha256_bytes(raw_auth)
            register_secret(tenant_a_key)
            register_secret(tenant_b_key)
            register_secret(admin_key)
        else:
            # Generate high-entropy ephemeral keys; store ONLY SHA-256 digests in auth.json
            tenant_a_key = f"tripi_{secrets.token_hex(32)}"
            tenant_b_key = f"tripi_{secrets.token_hex(32)}"
            admin_key = f"tripi_{secrets.token_hex(32)}"
            register_secret(tenant_a_key)
            register_secret(tenant_b_key)
            register_secret(admin_key)

            auth_doc = {
                "version": 1,
                "admin_enabled": True,
                "cors": {
                    "allowed_origins": ["http://127.0.0.1"],
                    "allowed_methods": ["GET", "POST", "DELETE", "HEAD", "OPTIONS"],
                    "allowed_headers": [
                        "Authorization", "Content-Type", "X-API-Key",
                        "X-Tenant-Id", "X-TriPi-Tenant", "X-Request-ID",
                    ],
                    "allow_credentials": False,
                    "max_age_seconds": 600,
                },
                "keys": [
                    {
                        "key_id": "tenant-alpha-primary",
                        "key_sha256": hashlib.sha256(tenant_a_key.encode("utf-8")).hexdigest(),
                        "tenant_id": "tenant-alpha",
                        "scopes": ["inference", "metrics"],
                        "rpm": 300,
                        "max_concurrent": 2,
                        "tpm": 200000,
                    },
                    {
                        "key_id": "tenant-beta-primary",
                        "key_sha256": hashlib.sha256(tenant_b_key.encode("utf-8")).hexdigest(),
                        "tenant_id": "tenant-beta",
                        "scopes": ["inference"],
                        "rpm": 300,
                        "max_concurrent": 2,
                        "tpm": 200000,
                    },
                    {
                        "key_id": "ops-admin-primary",
                        "key_sha256": hashlib.sha256(admin_key.encode("utf-8")).hexdigest(),
                        "tenant_id": "ops-admin",
                        "scopes": ["admin", "metrics", "inference"],
                        "rpm": 300,
                        "max_concurrent": 4,
                        "tpm": 200000,
                    },
                ],
            }
            raw_auth = (json.dumps(auth_doc, indent=2) + "\n").encode("utf-8")
            auth_summary = validate_h2_auth_config(parse_strict_json_bytes(raw_auth))
            auth_path.write_bytes(raw_auth)
            os.chmod(auth_path, 0o600)
            auth_sha256 = sha256_bytes(raw_auth)
            # Double-check plaintext keys NEVER landed in auth.json
            raw_auth_text = raw_auth.decode("utf-8")
            for k_plain in (tenant_a_key, tenant_b_key, admin_key):
                if k_plain in raw_auth_text:
                    raise RuntimeError("internal error: plaintext key leaked into auth.json")

        record_step(
            "1_catalog_and_auth",
            "Validate S3 2-model catalog and H2 2-tenant SHA-256 auth.json",
            "PASS",
            t1,
            {
                "catalog_source": catalog_source,
                "catalog_models": catalog_summary.get("model_count", 0),
                "has_accel_candidate": has_accel_pair,
                "auth_source": auth_source,
                "auth_tenants": auth_summary.get("tenants", []),
                "auth_key_count": auth_summary.get("key_count", 0),
                "auth_plaintext_keys_present": False,
            },
        )
    except Exception as exc:
        record_step(
            "1_catalog_and_auth",
            "Validate S3 2-model catalog and H2 2-tenant SHA-256 auth.json",
            "FAIL",
            t1,
            {"error": str(exc)},
        )

    # Resolve effective port and sanitized server launch command
    eff_port = pick_free_port(BIND_HOST) if (REQ_PORT == 0 and not DRY_RUN) else (REQ_PORT or 18980)
    server_cmd = [
        SERVER_BIN,
        "--models", str(catalog_path),
        "--auth-config", str(auth_path),
        "--enable-admin",
        "--host", BIND_HOST,
        "--port", str(eff_port),
        "--shutdown-grace-ms", str(GRACE_MS),
        "--model-drain-timeout-ms", str(MODEL_DRAIN_MS),
        "--http-keep-alive-ms", "5000",
        *EXTRA_SERVER_ARGS,
    ]

    # Mode-specific packaged systemd audit
    pkg_audit: Optional[Dict[str, Any]] = None
    if MODE == "packaged":
        pkg_audit = audit_packaged_service()

    # -------------------------------------------------------------------------
    # Stages 2-5: Either DRY-RUN plan verification OR Live Loopback Execution
    # -------------------------------------------------------------------------
    if DRY_RUN or overall_failed:
        t2 = time.monotonic()
        st2 = "PENDING"
        d2: Dict[str, Any] = {
            "dry_run": True,
            "mode": MODE,
            "planned_checks": [
                "spawn tripi-server with --models and --auth-config --enable-admin",
                "GET /health (200) and GET /ready STARTING->READY transition (200)",
                "unauthenticated /v1/models and /v1/admin/drain rejected (401)",
                "cross-tenant X-Tenant-Id spoof rejected (403); non-admin /v1/admin/drain rejected (403)",
            ],
        }
        if pkg_audit is not None:
            d2["packaged_systemd_audit"] = pkg_audit
            if not pkg_audit.get("ok"):
                st2 = "FAIL"
        record_step(
            "2_server_startup_and_lifecycle",
            "Server launch, /health + /ready transitions & fail-closed auth",
            st2,
            t2,
            d2,
        )

        record_step(
            "3_multitenant_api_and_snapshots",
            "2-tenant OpenAI + Ollama isolation & non-lazy /v1/models + /api/ps snapshots",
            "PENDING",
            time.monotonic(),
            {
                "dry_run": True,
                "planned_checks": [
                    f"GET /v1/models & GET /api/ps before lazy load ({model_b_id_eff} stays EMPTY)",
                    f"OpenAI /v1/chat/completions ({model_a_id_eff}) across tenant-alpha and tenant-beta with zero context leakage",
                    f"OpenAI /v1/completions ({model_b_id_eff}) lazy load + /api/ps confirmation",
                    f"Ollama /api/chat ({model_a_id_eff}) & /api/generate ({model_b_id_eff}) across both tenants",
                ],
            },
        )

        record_step(
            "4_resilience_residency_and_faults",
            "Queue saturation (429/503), mid-stream disconnect, keep_alive TTL/RAM release, accel 503, fault recovery",
            "PENDING",
            time.monotonic(),
            {
                "dry_run": True,
                "planned_checks": [
                    "concurrent burst -> 429/503 while /health and /metrics stay 200",
                    "mid-stream SSE/NDJSON TCP abort -> lease release & clean follow-up 200",
                    f"Ollama keep_alive pinned (-1), positive TTL ({KEEP_ALIVE_TTL_S}s), and zero (0) unload + RAM/device release",
                    "conflicting accelerator lease refusal (503)" if has_accel_pair else "conflicting accelerator lease (pass --accel-model)",
                    f"failed model load ({fault_model_id_eff} -> 500) + healthy model recovery",
                ],
            },
        )

        record_step(
            "5_admin_metrics_and_graceful_sigterm",
            "Admin drain (503)/resume/reload, concurrent /metrics scrapes & graceful SIGTERM during live streams",
            "PENDING",
            time.monotonic(),
            {
                "dry_run": True,
                "planned_checks": [
                    "concurrent GET /metrics and GET /metrics/prometheus scrapes during churn",
                    "POST /v1/admin/drain (202) -> GET /ready (503) & new inference rejected (503)",
                    "POST /v1/admin/resume (200) -> GET /ready (200) & inference restored",
                    f"POST /v1/admin/models/{model_a_id_eff}/reload (200) -> generation strictly increments",
                    "SIGTERM during live SSE + NDJSON streams -> exit within grace with zero forced kill",
                ],
            },
        )
    else:
        # LIVE LOOPBACK EXECUTION
        server_log = WORKDIR / "tripi_server.log"
        proc: Optional[subprocess.Popen] = None
        scrape_stop = threading.Event()
        scrape_thread: Optional[threading.Thread] = None
        scrape_stats = {"ok": 0, "err": 0, "json_ok": 0, "prom_ok": 0, "last_err": None}

        try:
            # --- Stage 2: Launch & Lifecycle ---
            t2 = time.monotonic()
            if not os.path.isfile(SERVER_BIN) or not os.access(SERVER_BIN, os.X_OK):
                raise RuntimeError(f"server binary not executable: {SERVER_BIN}")
            if not tenant_a_key or not tenant_b_key or not admin_key:
                raise RuntimeError(
                    "live mode with explicit --auth-config requires TRIPI_D8_TENANT_A_KEY, "
                    "TRIPI_D8_TENANT_B_KEY, and TRIPI_D8_ADMIN_KEY environment variables"
                )
            if pkg_audit is not None and not pkg_audit.get("ok"):
                raise RuntimeError(f"packaged systemd unit audit failed: {pkg_audit}")

            log_fh = server_log.open("wb")
            try:
                proc = subprocess.Popen(
                    server_cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
            finally:
                log_fh.close()

            # Wait for /ready == 200 (observing any 503 STARTING transition)
            saw_starting_503 = False
            ready_ok = False
            health_doc: Dict[str, Any] = {}
            ready_doc: Dict[str, Any] = {}
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = server_log.read_text(encoding="utf-8", errors="replace")[-600:]
                    raise RuntimeError(f"server exited early rc={proc.returncode}: {tail}")
                try:
                    st_r, _, body_r = http_request(BIND_HOST, eff_port, "GET", "/ready", timeout=2.0)
                    if st_r == 503:
                        saw_starting_503 = True
                    elif st_r == 200:
                        ready_doc = json.loads(body_r.decode("utf-8"))
                        if ready_doc.get("ready") is True:
                            ready_ok = True
                            break
                except OSError:
                    pass
                time.sleep(0.05)

            if not ready_ok:
                raise RuntimeError("server failed to reach GET /ready == 200 within 20s")

            st_h, _, body_h = http_request(BIND_HOST, eff_port, "GET", "/health")
            if st_h != 200:
                raise RuntimeError(f"GET /health returned {st_h}")
            health_doc = json.loads(body_h.decode("utf-8"))
            if health_doc.get("status") != "ok":
                raise RuntimeError(f"unexpected /health status: {health_doc}")

            telemetry["rss_mib_baseline"] = health_doc.get("rss_mib") or read_proc_rss_mib(proc.pid)

            # Fail-closed auth & anti-spoofing checks
            st_unauth_m, _, _ = http_request(BIND_HOST, eff_port, "GET", "/v1/models")
            st_unauth_a, _, _ = http_request(BIND_HOST, eff_port, "POST", "/v1/admin/drain")
            st_spoof, _, _ = http_request(
                BIND_HOST, eff_port, "GET", "/v1/models",
                headers=auth_headers(tenant_a_key, tenant_hdr="tenant-beta"),
            )
            st_nonadmin, _, _ = http_request(
                BIND_HOST, eff_port, "POST", "/v1/admin/drain",
                headers=auth_headers(tenant_a_key),
            )
            if st_unauth_m != 401 or st_unauth_a != 401:
                raise RuntimeError(f"expected 401 unauth, got models={st_unauth_m} admin={st_unauth_a}")
            if st_spoof != 403:
                raise RuntimeError(f"expected 403 tenant spoof, got {st_spoof}")
            if st_nonadmin != 403:
                raise RuntimeError(f"expected 403 non-admin drain, got {st_nonadmin}")

            record_step(
                "2_server_startup_and_lifecycle",
                "Server launch, /health + /ready transitions & fail-closed auth",
                "PASS",
                t2,
                {
                    "pid": proc.pid,
                    "port": eff_port,
                    "saw_starting_503": saw_starting_503,
                    "ready_state": ready_doc.get("state"),
                    "health_lifecycle_state": health_doc.get("lifecycle_state"),
                    "unauth_models_status": st_unauth_m,
                    "unauth_admin_status": st_unauth_a,
                    "tenant_spoof_status": st_spoof,
                    "nonadmin_drain_status": st_nonadmin,
                    "packaged_systemd_audit": pkg_audit,
                },
            )

            # --- Stage 3: Multi-Tenant OpenAI + Ollama API & Non-Lazy Snapshots ---
            t3 = time.monotonic()
            try:
                # 3a. Snapshot /v1/models, /api/tags, /api/ps BEFORE touching lazy model B
                st_ml, _, b_ml = http_request(
                    BIND_HOST, eff_port, "GET", "/v1/models",
                    headers=auth_headers(tenant_a_key),
                )
                st_ps0, _, b_ps0 = http_request(
                    BIND_HOST, eff_port, "GET", "/api/ps",
                    headers=auth_headers(tenant_a_key),
                )
                st_tg, _, b_tg = http_request(
                    BIND_HOST, eff_port, "GET", "/api/tags",
                    headers=auth_headers(tenant_a_key),
                )
                if st_ml != 200 or st_ps0 != 200 or st_tg != 200:
                    raise RuntimeError(f"snapshot statuses models={st_ml} ps={st_ps0} tags={st_tg}")
                ml_doc = json.loads(b_ml.decode("utf-8"))
                ps0_doc = json.loads(b_ps0.decode("utf-8"))
                ml_by_id = {m["id"]: m for m in ml_doc.get("data", [])}
                ps0_names = {m.get("name") or m.get("model") for m in ps0_doc.get("models", [])}

                if model_a_id_eff not in ml_by_id or model_b_id_eff not in ml_by_id:
                    raise RuntimeError(f"catalog models missing from /v1/models: {sorted(ml_by_id)}")
                if ml_by_id[model_b_id_eff].get("loaded") is True:
                    raise RuntimeError(f"/v1/models unexpectedly forced lazy load of {model_b_id_eff}")
                if model_b_id_eff in ps0_names:
                    raise RuntimeError(f"/api/ps reported unloaded lazy model {model_b_id_eff}")

                # 3b. 2-Tenant OpenAI /v1/chat/completions isolation (unique canary markers)
                alpha_canary = f"ALPHA_ISOLATION_{secrets.token_hex(6)}"
                beta_canary = f"BETA_ISOLATION_{secrets.token_hex(6)}"

                st_ca, _, b_ca = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                    headers=auth_headers(tenant_a_key),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": f"Remember token {alpha_canary} and reply OK."}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "seed": 42,
                    },
                )
                st_cb, _, b_cb = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                    headers=auth_headers(tenant_b_key, use_x_api_key=True),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": f"Remember token {beta_canary} and reply OK."}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "seed": 42,
                    },
                )
                if st_ca != 200 or st_cb != 200:
                    raise RuntimeError(f"OpenAI chat failed alpha={st_ca} beta={st_cb}")
                ca_txt = json.loads(b_ca.decode("utf-8"))["choices"][0]["message"]["content"]
                cb_txt = json.loads(b_cb.decode("utf-8"))["choices"][0]["message"]["content"]
                if alpha_canary in cb_txt or beta_canary in ca_txt:
                    raise RuntimeError("cross-tenant context leakage detected in /v1/chat/completions")

                # 3c. OpenAI /v1/completions on lazy CPU Role 2 (model B)
                st_comp, _, b_comp = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/completions",
                    headers=auth_headers(tenant_b_key),
                    body_obj={
                        "model": model_b_id_eff,
                        "prompt": f"Complete for {beta_canary}: 2+2=",
                        "max_tokens": 12,
                        "temperature": 0.0,
                    },
                )
                if st_comp != 200:
                    raise RuntimeError(f"OpenAI /v1/completions on {model_b_id_eff} failed: {st_comp}")
                comp_txt = json.loads(b_comp.decode("utf-8"))["choices"][0]["text"]
                if alpha_canary in comp_txt:
                    raise RuntimeError("cross-tenant leakage detected in /v1/completions")

                # 3d. Ollama /api/chat (tenant-alpha, model A) & /api/generate (tenant-beta, model B)
                st_oc, _, b_oc = http_request(
                    BIND_HOST, eff_port, "POST", "/api/chat",
                    headers=auth_headers(tenant_a_key),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": f"Ollama ping {alpha_canary}"}],
                        "stream": False,
                    },
                )
                st_og, _, b_og = http_request(
                    BIND_HOST, eff_port, "POST", "/api/generate",
                    headers=auth_headers(tenant_b_key),
                    body_obj={
                        "model": model_b_id_eff,
                        "prompt": f"Ollama gen {beta_canary}",
                        "stream": False,
                    },
                )
                if st_oc != 200 or st_og != 200:
                    raise RuntimeError(f"Ollama API failed chat={st_oc} gen={st_og}")
                oc_doc = json.loads(b_oc.decode("utf-8"))
                og_doc = json.loads(b_og.decode("utf-8"))
                if not oc_doc.get("done") or not og_doc.get("done"):
                    raise RuntimeError("Ollama responses missing done=true")
                if beta_canary in json.dumps(oc_doc) or alpha_canary in json.dumps(og_doc):
                    raise RuntimeError("cross-tenant leakage detected in Ollama endpoints")

                # 3e. Confirm /api/ps now lists BOTH loaded models
                st_ps1, _, b_ps1 = http_request(
                    BIND_HOST, eff_port, "GET", "/api/ps",
                    headers=auth_headers(tenant_a_key),
                )
                ps1_names = {m.get("name") or m.get("model") for m in json.loads(b_ps1.decode("utf-8")).get("models", [])}
                if model_a_id_eff not in ps1_names or model_b_id_eff not in ps1_names:
                    raise RuntimeError(f"expected both models loaded in /api/ps, got {sorted(ps1_names)}")

                _, _, b_h1 = http_request(BIND_HOST, eff_port, "GET", "/health")
                h1 = json.loads(b_h1.decode("utf-8"))
                telemetry["rss_mib_loaded"] = h1.get("rss_mib") or read_proc_rss_mib(proc.pid)
                telemetry["ram_reserved_bytes_loaded"] = h1.get("ram_reserved_bytes")

                record_step(
                    "3_multitenant_api_and_snapshots",
                    "2-tenant OpenAI + Ollama isolation & non-lazy /v1/models + /api/ps snapshots",
                    "PASS",
                    t3,
                    {
                        "lazy_model_unloaded_before_call": True,
                        "ps_before_lazy": sorted(ps0_names),
                        "ps_after_lazy": sorted(ps1_names),
                        "openai_chat_tenants_ok": True,
                        "openai_completions_ok": True,
                        "ollama_chat_and_generate_ok": True,
                        "wrong_context_reuse_detected": False,
                    },
                )
            except Exception as exc:
                record_step(
                    "3_multitenant_api_and_snapshots",
                    "2-tenant OpenAI + Ollama isolation & non-lazy /v1/models + /api/ps snapshots",
                    "FAIL",
                    t3,
                    {"error": str(exc)},
                )

            # --- Stage 4: Saturation, Disconnect, keep_alive TTL/RAM, Accel Conflict, Fault ---
            t4 = time.monotonic()
            try:
                # 4a. Queue / Concurrency saturation (tenant max_concurrent=2 -> burst 6 concurrent slow requests)
                def burst_worker(idx: int) -> int:
                    st, _, _ = http_request(
                        BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                        headers=auth_headers(tenant_a_key),
                        body_obj={
                            "model": model_a_id_eff,
                            "messages": [{"role": "user", "content": f"saturation-burst-{idx}"}],
                            "max_tokens": 32,
                            "temperature": 0.0,
                        },
                        timeout=15.0,
                    )
                    return st

                with concurrent.futures.ThreadPoolExecutor(max_workers=7) as ex:
                    futs = [ex.submit(burst_worker, i) for i in range(6)]
                    time.sleep(0.05)
                    # Control probe must stay 200 during saturation
                    st_sat_health, _, _ = http_request(BIND_HOST, eff_port, "GET", "/health")
                    st_sat_metrics, _, _ = http_request(
                        BIND_HOST, eff_port, "GET", "/metrics",
                        headers=auth_headers(tenant_a_key),
                    )
                    burst_codes = [f.result() for f in futs]

                if not any(c in (429, 503) for c in burst_codes):
                    raise RuntimeError(f"expected >=1 429/503 under burst saturation, got {burst_codes}")
                if st_sat_health != 200 or st_sat_metrics != 200:
                    raise RuntimeError(
                        f"control endpoints degraded during saturation: health={st_sat_health} metrics={st_sat_metrics}"
                    )

                # 4b. Mid-stream client disconnect (SSE + NDJSON) & clean recovery
                disc_sse = open_stream_and_abort(
                    BIND_HOST, eff_port, "/v1/chat/completions",
                    headers=auth_headers(tenant_a_key),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": "stream-disconnect-test"}],
                        "max_tokens": 32,
                        "stream": True,
                    },
                )
                disc_ndjson = open_stream_and_abort(
                    BIND_HOST, eff_port, "/api/generate",
                    headers=auth_headers(tenant_b_key),
                    body_obj={
                        "model": model_b_id_eff,
                        "prompt": "ndjson-disconnect-test",
                        "stream": True,
                    },
                )
                time.sleep(0.15)
                st_post_disc, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                    headers=auth_headers(tenant_a_key),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": "post-disconnect-check"}],
                        "max_tokens": 8,
                    },
                )
                if disc_sse["status_code"] != 200 or disc_ndjson["status_code"] != 200 or st_post_disc != 200:
                    raise RuntimeError(
                        f"disconnect check failed sse={disc_sse} ndjson={disc_ndjson} post={st_post_disc}"
                    )

                # 4c. Ollama keep_alive: non-admin pin/evict denied (403); admin pin (-1), positive TTL, zero (0)
                st_ka_forbid, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/api/generate",
                    headers=auth_headers(tenant_b_key),
                    body_obj={"model": model_b_id_eff, "prompt": "", "keep_alive": 0, "stream": False},
                )
                if st_ka_forbid != 403:
                    raise RuntimeError(f"expected 403 for non-admin keep_alive=0 in scoped mode, got {st_ka_forbid}")

                # Pin (-1) via admin key
                st_ka_pin, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/api/generate",
                    headers=auth_headers(admin_key),
                    body_obj={"model": model_b_id_eff, "prompt": "", "keep_alive": -1, "stream": False},
                )
                if st_ka_pin != 200:
                    raise RuntimeError(f"admin keep_alive=-1 failed: {st_ka_pin}")
                _, _, b_ml_pin = http_request(BIND_HOST, eff_port, "GET", "/v1/models", headers=auth_headers(admin_key))
                m_b_pin = {m["id"]: m for m in json.loads(b_ml_pin.decode("utf-8"))["data"]}[model_b_id_eff]
                if not m_b_pin.get("pinned"):
                    raise RuntimeError(f"expected {model_b_id_eff} pinned=true after keep_alive=-1")

                # Positive TTL expiry
                st_ka_pos, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/api/generate",
                    headers=auth_headers(admin_key),
                    body_obj={
                        "model": model_b_id_eff,
                        "prompt": "",
                        "keep_alive": f"{KEEP_ALIVE_TTL_S}s",
                        "stream": False,
                    },
                )
                if st_ka_pos != 200:
                    raise RuntimeError(f"admin positive keep_alive={KEEP_ALIVE_TTL_S}s failed: {st_ka_pos}")

                evicted_ttl = False
                ttl_deadline = time.monotonic() + KEEP_ALIVE_TTL_S + 4.0
                while time.monotonic() < ttl_deadline:
                    _, _, b_ps_e = http_request(BIND_HOST, eff_port, "GET", "/api/ps", headers=auth_headers(admin_key))
                    ps_e_names = {m.get("name") or m.get("model") for m in json.loads(b_ps_e.decode("utf-8")).get("models", [])}
                    if model_b_id_eff not in ps_e_names:
                        evicted_ttl = True
                        break
                    time.sleep(0.1)
                if not evicted_ttl:
                    raise RuntimeError(f"{model_b_id_eff} did not expire after keep_alive={KEEP_ALIVE_TTL_S}s")

                _, _, b_he = http_request(BIND_HOST, eff_port, "GET", "/health")
                he = json.loads(b_he.decode("utf-8"))
                telemetry["rss_mib_after_evict"] = he.get("rss_mib") or read_proc_rss_mib(proc.pid)
                telemetry["ram_reserved_bytes_after_evict"] = he.get("ram_reserved_bytes")

                # Reload model B then immediate zero unload (keep_alive: 0)
                st_re_b, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/api/generate",
                    headers=auth_headers(tenant_b_key),
                    body_obj={"model": model_b_id_eff, "prompt": "reload-for-zero-unload", "stream": False},
                )
                if st_re_b != 200:
                    raise RuntimeError(f"reload of {model_b_id_eff} before keep_alive=0 failed: {st_re_b}")

                st_ka_zero, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/api/generate",
                    headers=auth_headers(admin_key),
                    body_obj={"model": model_b_id_eff, "prompt": "", "keep_alive": 0, "stream": False},
                )
                if st_ka_zero != 200:
                    raise RuntimeError(f"admin keep_alive=0 failed: {st_ka_zero}")

                unloaded_zero = False
                for _ in range(30):
                    _, _, b_ps_z = http_request(BIND_HOST, eff_port, "GET", "/api/ps", headers=auth_headers(admin_key))
                    ps_z_names = {m.get("name") or m.get("model") for m in json.loads(b_ps_z.decode("utf-8")).get("models", [])}
                    if model_b_id_eff not in ps_z_names:
                        unloaded_zero = True
                        break
                    time.sleep(0.05)
                if not unloaded_zero:
                    raise RuntimeError(f"{model_b_id_eff} remained loaded after keep_alive=0")

                _, _, b_hu = http_request(BIND_HOST, eff_port, "GET", "/health")
                hu = json.loads(b_hu.decode("utf-8"))
                telemetry["rss_mib_after_unload"] = hu.get("rss_mib") or read_proc_rss_mib(proc.pid)
                telemetry["ram_reserved_bytes_after_unload"] = hu.get("ram_reserved_bytes")
                ram_released = (
                    telemetry["ram_reserved_bytes_loaded"] is not None
                    and telemetry["ram_reserved_bytes_after_unload"] is not None
                    and telemetry["ram_reserved_bytes_after_unload"] < telemetry["ram_reserved_bytes_loaded"]
                )

                # 4d. Conflicting accelerator lease refusal (503) + device release
                accel_check: Dict[str, Any]
                if has_accel_pair and accel_id_eff and accel_conflict_id_eff:
                    st_a1, _, _ = http_request(
                        BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                        headers=auth_headers(tenant_a_key),
                        body_obj={
                            "model": accel_id_eff,
                            "messages": [{"role": "user", "content": "acquire accel"}],
                            "max_tokens": 8,
                        },
                    )
                    if st_a1 != 200:
                        raise RuntimeError(f"primary accel model {accel_id_eff} failed: {st_a1}")
                    _, _, b_ha = http_request(BIND_HOST, eff_port, "GET", "/health")
                    ha = json.loads(b_ha.decode("utf-8"))
                    telemetry["device_reservations_peak"] = ha.get("device_reservations")

                    st_a2, _, _ = http_request(
                        BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                        headers=auth_headers(tenant_b_key),
                        body_obj={
                            "model": accel_conflict_id_eff,
                            "messages": [{"role": "user", "content": "conflict accel"}],
                            "max_tokens": 8,
                        },
                    )
                    if st_a2 != 503:
                        raise RuntimeError(f"expected 503 for conflicting accel lease, got {st_a2}")

                    # Unload primary accel model and confirm device_reservations drops to 0
                    st_au, _, _ = http_request(
                        BIND_HOST, eff_port, "POST", f"/v1/admin/models/{accel_id_eff}/unload",
                        headers=auth_headers(admin_key),
                    )
                    if st_au != 200:
                        raise RuntimeError(f"admin unload of {accel_id_eff} failed: {st_au}")
                    _, _, b_ha2 = http_request(BIND_HOST, eff_port, "GET", "/health")
                    ha2 = json.loads(b_ha2.decode("utf-8"))
                    telemetry["device_reservations_final"] = ha2.get("device_reservations")
                    if telemetry["device_reservations_final"] not in (0, None):
                        raise RuntimeError(
                            f"accelerator device reservation leaked after unload: {telemetry['device_reservations_final']}"
                        )
                    accel_check = {
                        "status": "PASS",
                        "primary_accel_status": st_a1,
                        "conflict_refusal_status": st_a2,
                        "unload_status": st_au,
                        "device_reservations_peak": telemetry["device_reservations_peak"],
                        "device_reservations_final": telemetry["device_reservations_final"],
                    }
                else:
                    accel_check = {
                        "status": "SKIPPED_NO_ACCEL_MODEL",
                        "reason": "pass --accel-model to exercise conflicting accelerator 503",
                    }

                # 4e. Failed model load (500) + recovery
                st_fault, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                    headers=auth_headers(tenant_a_key),
                    body_obj={
                        "model": fault_model_id_eff,
                        "messages": [{"role": "user", "content": "trigger load failure"}],
                        "max_tokens": 8,
                    },
                )
                if st_fault != 500:
                    raise RuntimeError(f"expected 500 on broken model {fault_model_id_eff}, got {st_fault}")
                st_rec, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                    headers=auth_headers(tenant_a_key),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": "post-fault-recovery"}],
                        "max_tokens": 8,
                    },
                )
                if st_rec != 200:
                    raise RuntimeError(f"recovery inference on {model_a_id_eff} after fault failed: {st_rec}")

                record_step(
                    "4_resilience_residency_and_faults",
                    "Queue saturation (429/503), mid-stream disconnect, keep_alive TTL/RAM release, accel 503, fault recovery",
                    "PASS",
                    t4,
                    {
                        "saturation_codes": burst_codes,
                        "saturation_control_health": st_sat_health,
                        "saturation_control_metrics": st_sat_metrics,
                        "mid_stream_disconnect_sse": disc_sse,
                        "mid_stream_disconnect_ndjson": disc_ndjson,
                        "post_disconnect_status": st_post_disc,
                        "keep_alive_nonadmin_denied": st_ka_forbid,
                        "keep_alive_pinned_ok": True,
                        "keep_alive_positive_ttl_evicted": evicted_ttl,
                        "keep_alive_zero_unloaded": unloaded_zero,
                        "ram_reservation_released": ram_released,
                        "accel_conflict_check": accel_check,
                        "fault_model_status": st_fault,
                        "post_fault_recovery_status": st_rec,
                    },
                )
            except Exception as exc:
                record_step(
                    "4_resilience_residency_and_faults",
                    "Queue saturation (429/503), mid-stream disconnect, keep_alive TTL/RAM release, accel 503, fault recovery",
                    "FAIL",
                    t4,
                    {"error": str(exc)},
                )

            # --- Stage 5: Admin drain/resume/reload, concurrent /metrics & graceful SIGTERM ---
            t5 = time.monotonic()
            try:
                def metrics_scraper() -> None:
                    while not scrape_stop.is_set():
                        try:
                            s1, _, b1 = http_request(
                                BIND_HOST, eff_port, "GET", "/metrics",
                                headers=auth_headers(admin_key), timeout=3.0,
                            )
                            s2, _, b2 = http_request(
                                BIND_HOST, eff_port, "GET", "/metrics/prometheus",
                                headers=auth_headers(admin_key), timeout=3.0,
                            )
                            if s1 == 200:
                                json.loads(b1.decode("utf-8"))
                                scrape_stats["json_ok"] += 1
                                scrape_stats["ok"] += 1
                            else:
                                scrape_stats["err"] += 1
                                scrape_stats["last_err"] = f"/metrics status={s1}"
                            if s2 == 200 and b"# TYPE " in b2:
                                scrape_stats["prom_ok"] += 1
                                scrape_stats["ok"] += 1
                            else:
                                scrape_stats["err"] += 1
                                scrape_stats["last_err"] = f"/metrics/prometheus status={s2}"
                        except Exception as exc:
                            if not scrape_stop.is_set():
                                scrape_stats["err"] += 1
                                scrape_stats["last_err"] = str(exc)
                        time.sleep(0.03)

                scrape_thread = threading.Thread(target=metrics_scraper, daemon=True)
                scrape_thread.start()

                # 5a. Drain (202 idempotent) -> /ready 503 -> zero new admissions (503)
                st_dr1, _, b_dr1 = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/admin/drain",
                    headers=auth_headers(admin_key),
                )
                st_dr2, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/admin/drain",
                    headers=auth_headers(admin_key),
                )
                st_rdy_dr, hdr_rdy_dr, _ = http_request(BIND_HOST, eff_port, "GET", "/ready")
                st_inf_dr_oai, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                    headers=auth_headers(tenant_a_key),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": "should-reject-during-drain"}],
                        "max_tokens": 8,
                    },
                )
                st_inf_dr_oll, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/api/chat",
                    headers=auth_headers(tenant_b_key),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": "should-reject-during-drain"}],
                        "stream": False,
                    },
                )
                if st_dr1 != 202 or st_dr2 != 202:
                    raise RuntimeError(f"expected idempotent 202 on drain, got {st_dr1}, {st_dr2}")
                if st_rdy_dr != 503:
                    raise RuntimeError(f"expected GET /ready == 503 during drain, got {st_rdy_dr}")
                if st_inf_dr_oai != 503 or st_inf_dr_oll != 503:
                    raise RuntimeError(
                        f"expected 503 rejecting new admissions during drain, got oai={st_inf_dr_oai} oll={st_inf_dr_oll}"
                    )

                # 5b. Resume (200) -> /ready 200 -> inference restored
                st_res, _, b_res = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/admin/resume",
                    headers=auth_headers(admin_key),
                )
                st_rdy_res, _, _ = http_request(BIND_HOST, eff_port, "GET", "/ready")
                if st_res != 200 or st_rdy_res != 200:
                    raise RuntimeError(f"resume failed: resume={st_res} ready={st_rdy_res}")

                # 5c. Model reload -> generation strictly increments
                _, _, b_ml_pre = http_request(BIND_HOST, eff_port, "GET", "/v1/models", headers=auth_headers(admin_key))
                gen_before = {m["id"]: m.get("generation", 0) for m in json.loads(b_ml_pre.decode("utf-8"))["data"]}[model_a_id_eff]

                st_rel, _, b_rel = http_request(
                    BIND_HOST, eff_port, "POST", f"/v1/admin/models/{model_a_id_eff}/reload",
                    headers=auth_headers(admin_key),
                )
                if st_rel != 200:
                    raise RuntimeError(f"admin reload failed: {st_rel} {b_rel.decode('utf-8', errors='replace')}")
                rel_doc = json.loads(b_rel.decode("utf-8"))
                gen_after = int(rel_doc.get("generation", 0))
                if gen_after <= gen_before or rel_doc.get("state") != "READY":
                    raise RuntimeError(f"reload did not advance generation cleanly: before={gen_before} after={rel_doc}")

                st_post_rel, _, _ = http_request(
                    BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                    headers=auth_headers(tenant_a_key),
                    body_obj={
                        "model": model_a_id_eff,
                        "messages": [{"role": "user", "content": "post-reload-check"}],
                        "max_tokens": 8,
                    },
                )
                if st_post_rel != 200:
                    raise RuntimeError(f"inference after reload failed: {st_post_rel}")

                # Stop background metrics scraper right before SIGTERM so shutdown errors aren't counted as churn errors
                time.sleep(0.1)
                scrape_stop.set()
                scrape_thread.join(timeout=3.0)
                telemetry["metrics_scrapes_ok"] = scrape_stats["ok"]
                telemetry["metrics_scrapes_err"] = scrape_stats["err"]
                if scrape_stats["ok"] < 4 or scrape_stats["err"] != 0:
                    raise RuntimeError(f"concurrent metrics scrape failure during churn: {scrape_stats}")

                # 5d. Graceful SIGTERM during live SSE + NDJSON streams (ZERO forced kill!)
                sse_started = threading.Event()
                ndjson_started = threading.Event()
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    fut_sse = ex.submit(
                        run_stream_until_eof,
                        BIND_HOST, eff_port, "/v1/chat/completions",
                        auth_headers(tenant_a_key),
                        {
                            "model": model_a_id_eff,
                            "messages": [{"role": "user", "content": "live-sse-during-sigterm"}],
                            "max_tokens": 32,
                            "stream": True,
                        },
                        sse_started,
                    )
                    fut_ndj = ex.submit(
                        run_stream_until_eof,
                        BIND_HOST, eff_port, "/api/generate",
                        auth_headers(tenant_b_key),
                        {
                            "model": model_a_id_eff,
                            "prompt": "live-ndjson-during-sigterm",
                            "stream": True,
                        },
                        ndjson_started,
                    )
                    sse_started.wait(timeout=5.0)
                    ndjson_started.wait(timeout=5.0)

                    # Send SIGTERM while both live streams are in flight; verify zero new admissions
                    def probe_after_sigterm() -> Dict[str, Any]:
                        time.sleep(0.03)
                        try:
                            st_p, _, _ = http_request(
                                BIND_HOST, eff_port, "POST", "/v1/chat/completions",
                                headers=auth_headers(tenant_a_key),
                                body_obj={
                                    "model": model_a_id_eff,
                                    "messages": [{"role": "user", "content": "post-sigterm-reject"}],
                                    "max_tokens": 4,
                                },
                                timeout=2.0,
                            )
                            return {"admitted": st_p == 200, "http_status": st_p}
                        except OSError as exc:
                            return {"admitted": False, "conn_closed": type(exc).__name__}

                    stop_info = safe_stop_server(
                        proc,
                        term_wait_ms=GRACE_MS + 1500,
                        int_wait_ms=min(GRACE_MS, 1500),
                        on_after_sigterm=probe_after_sigterm,
                    )
                    sse_res = fut_sse.result(timeout=10.0)
                    ndj_res = fut_ndj.result(timeout=10.0)

                telemetry["sigterm_shutdown_ms"] = stop_info["shutdown_ms"]
                telemetry["sigterm_exit_code"] = stop_info["exit_code"]
                forced_kill_used = forced_kill_used or bool(stop_info["forced_kill_used"])
                board_unsafe = board_unsafe or bool(stop_info["board_unsafe"])

                post_probe = stop_info.get("post_sigterm_probe") or {}
                if post_probe.get("admitted") is True:
                    raise RuntimeError(f"server admitted new inference after SIGTERM: {post_probe}")
                if not stop_info["exited"] or stop_info["board_unsafe"]:
                    raise RuntimeError(
                        f"server failed graceful SIGTERM teardown (board_unsafe={stop_info['board_unsafe']} pid={stop_info['pid']})"
                    )
                if stop_info["exit_code"] != 0:
                    raise RuntimeError(f"server exited with non-zero code {stop_info['exit_code']} on SIGTERM")
                if sse_res["status"] != 200 or sse_res["chunks"] < 1:
                    raise RuntimeError(f"live SSE stream did not start cleanly before SIGTERM: {sse_res}")
                if ndj_res["status"] != 200 or ndj_res["chunks"] < 1:
                    raise RuntimeError(f"live NDJSON stream did not start cleanly before SIGTERM: {ndj_res}")

                record_step(
                    "5_admin_metrics_and_graceful_sigterm",
                    "Admin drain (503)/resume/reload, concurrent /metrics scrapes & graceful SIGTERM during live streams",
                    "PASS",
                    t5,
                    {
                        "drain_status": st_dr1,
                        "drain_idempotent_status": st_dr2,
                        "ready_during_drain": st_rdy_dr,
                        "ready_retry_after": hdr_rdy_dr.get("retry-after"),
                        "openai_rejected_during_drain": st_inf_dr_oai,
                        "ollama_rejected_during_drain": st_inf_dr_oll,
                        "resume_status": st_res,
                        "reload_generation_before": gen_before,
                        "reload_generation_after": gen_after,
                        "concurrent_metrics_scrapes_ok": scrape_stats["ok"],
                        "concurrent_metrics_scrapes_err": scrape_stats["err"],
                        "live_sse_chunks": sse_res["chunks"],
                        "live_ndjson_chunks": ndj_res["chunks"],
                        "sigterm_teardown": stop_info,
                    },
                )
            except Exception as exc:
                record_step(
                    "5_admin_metrics_and_graceful_sigterm",
                    "Admin drain (503)/resume/reload, concurrent /metrics scrapes & graceful SIGTERM during live streams",
                    "FAIL",
                    t5,
                    {"error": str(exc)},
                )
        except Exception as exc:
            # Startup failure
            if not any(s["id"] == "2_server_startup_and_lifecycle" for s in steps):
                record_step(
                    "2_server_startup_and_lifecycle",
                    "Server launch, /health + /ready transitions & fail-closed auth",
                    "FAIL",
                    t2,
                    {"error": str(exc)},
                )
        finally:
            scrape_stop.set()
            if scrape_thread is not None and scrape_thread.is_alive():
                scrape_thread.join(timeout=2.0)
            if proc is not None and proc.poll() is None and not board_unsafe:
                cleanup_stop = safe_stop_server(proc, term_wait_ms=min(GRACE_MS, 5000), int_wait_ms=1500)
                board_unsafe = board_unsafe or bool(cleanup_stop["board_unsafe"])
                forced_kill_used = forced_kill_used or bool(cleanup_stop["forced_kill_used"])

    # -------------------------------------------------------------------------
    # Stage 6: Optional D1 Python ctypes client & D3 Container hooks
    # -------------------------------------------------------------------------
    t6a = time.monotonic()
    d1_res = run_d1_python_hook()
    record_step(
        "6_d1_python_hook",
        "Optional D1 Python ctypes ABI binding smoke hook",
        d1_res["status"],
        t6a,
        d1_res,
    )

    t6b = time.monotonic()
    d3_res = run_d3_container_hook()
    record_step(
        "7_d3_container_hook",
        "Optional D3 ARM64 container dry-run & non-forced-kill safe-stop hook",
        d3_res["status"],
        t6b,
        d3_res,
    )

    # -------------------------------------------------------------------------
    # Stage 7: Build Reproducible JSON Manifest & Enforce Secret Redaction
    # -------------------------------------------------------------------------
    server_bin_path = Path(SERVER_BIN)
    cscript_path = Path(CONTAINER_SCRIPT_OPT) if CONTAINER_SCRIPT_OPT else (ROOT_DIR / "packaging" / "container-run.sh")
    if not cscript_path.is_absolute():
        cscript_path = (ROOT_DIR / cscript_path).resolve()
    py_init_path = ROOT_DIR / "bindings" / "python" / "tripi" / "__init__.py"

    overall_status = "FAIL" if overall_failed else ("DRY_RUN_PASS" if DRY_RUN else "PASS")
    if overall_failed:
        hw_status = "FAILED" if not DRY_RUN else "PENDING"
    elif DRY_RUN:
        hw_status = "PENDING"
    else:
        # Only a real ARM64 CIX P1 run against a real compiled binary constitutes MEASURED board evidence
        is_arm64_real = (
            platform.machine().lower() in ("aarch64", "arm64")
            and "mock" not in server_bin_path.name.lower()
            and not server_bin_path.suffix == ".py"
        )
        hw_status = "MEASURED" if is_arm64_real else "PENDING"

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "harness": "tripi-deploy-validation-d8",
        "mode": MODE,
        "dry_run": DRY_RUN,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall_status": overall_status,
        "hardware_milestone_status": hw_status,
        "provenance": {
            "git_commit": git_commit,
            "git_short": git_short,
            "git_dirty": git_dirty,
            "tripi_version": tripi_version,
            "host_arch": platform.machine(),
            "kernel": platform.release(),
            "binary_hashes": {
                "server_bin": {
                    "path": str(server_bin_path),
                    "exists": server_bin_path.is_file(),
                    "sha256": sha256_file(server_bin_path),
                },
                "container_script": {
                    "path": str(cscript_path),
                    "exists": cscript_path.is_file(),
                    "sha256": sha256_file(cscript_path),
                },
                "python_package_init": {
                    "path": str(py_init_path),
                    "exists": py_init_path.is_file(),
                    "sha256": sha256_file(py_init_path),
                },
            },
        },
        "config_summary": {
            "bind_host": BIND_HOST,
            "port": eff_port,
            "grace_ms": GRACE_MS,
            "model_drain_ms": MODEL_DRAIN_MS,
            "keep_alive_ttl_s": KEEP_ALIVE_TTL_S,
            "catalog_source": catalog_source,
            "catalog_sha256": catalog_sha256,
            "catalog_ram_budget_bytes": catalog_summary.get("ram_budget_bytes"),
            "catalog_models": catalog_summary.get("models", []),
            "auth_source": auth_source,
            "auth_sha256": auth_sha256,
            "auth_tenants": auth_summary.get("tenants", []),
            "auth_key_count": auth_summary.get("key_count", 0),
            "auth_plaintext_keys_present": False,
            "command_matrix": {
                "server_launch": redact_cli_list(server_cmd),
                "d1_python_client": PYTHON_CLIENT_OPT or "disabled",
                "d3_container_launch": d3_res.get("launch_cmd_preview"),
                "d3_container_safe_stop": d3_res.get("safe_stop_cmd_preview"),
            },
            "sanitized_cli_args": redact_cli_list(ORIG_CLI_ARGS),
        },
        "safety_invariants": {
            "forced_kill_used": forced_kill_used,
            "board_unsafe": board_unsafe,
            "aipu_devfreq_touched": False,
            "secret_redaction_verified": False,
            "registered_secret_count": len(REGISTERED_SECRETS),
        },
        "telemetry": telemetry,
        "steps": steps,
    }

    # Recursive secret redaction + strict post-serialization verification
    manifest = redact_object(manifest)
    manifest["safety_invariants"]["secret_redaction_verified"] = True
    serialized = json.dumps(manifest, indent=2, sort_keys=False) + "\n"

    clean, leak_reasons = verify_no_secret_leaks(serialized)
    if not clean:
        sys.stderr.write(
            f"[deploy-val][FATAL] secret redaction self-check failed ({leak_reasons}); "
            "refusing to emit manifest.\n"
        )
        return 1

    if OUT_MANIFEST:
        out_p = Path(OUT_MANIFEST)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
        tmp_out.write_text(serialized, encoding="utf-8")
        os.replace(tmp_out, out_p)
        sys.stdout.write(f"[deploy-val] wrote redacted manifest: {out_p}\n")
    elif DRY_RUN:
        sys.stdout.write(serialized)

    sys.stdout.write(
        f"[deploy-val] summary: overall_status={overall_status} "
        f"hardware_milestone_status={hw_status} mode={MODE} "
        f"forced_kill_used={forced_kill_used} board_unsafe={board_unsafe}\n"
    )
    return 0 if not overall_failed else 1


if __name__ == "__main__":
    sys.exit(main())
PYEOF
