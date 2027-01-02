#!/usr/bin/env bash
# run_mkkv_vs_text_probe.sh - CIX P1 (Sky1 / CD8180) Resident MKKV Pages vs.
#                             Warm Text Recall Benchmark & Go/No-Go Harness (R5).
#
# Compares:
#   - Control : no-recall (verifies external evidence is required)
#   - Arm A   : warm text recall with real split-prefix cache hits
#   - Arm B   : resident MKKV handle (mongrel_kv_page_handle) + exact verified remaining tail
#
# Supports:
#   - --dry-run (portable x86_64/ARM64 host validation without weights; emits exact sweep
#     matrix, impossible-size skips, ABBA/BAAB schedule, non-double-counted timing schema,
#     and R5 go/no-go gate self-check with ZERO fabricated measurements and NEVER writes
#     bench/mkkv_vs_text_probe.json).
#   - Live CIX P1 board mode using tripi_gemma4_capture_mkkv_v2 (via libtripi_engine.so or
#     validated --capture-helper) and tripi-server, with ./scripts/perf_mode.sh on + EXIT/INT/TERM
#     trap restoring off, and graceful SIGTERM -> SIGINT timeout teardown only (NEVER SIGKILL).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_JSON="${ROOT}/bench/mkkv_vs_text_probe.json"
OUT_JSON_EXPLICIT=0
SERVER_BIN="${ROOT}/build/tripi-server"
LIB_ENGINE="${ROOT}/build/libtripi_engine.so"
CAPTURE_HELPER=""
CAPTURE_HELPER_EXPLICIT=0
SERVER_URL="${TRIPI_SERVER_URL:-}"
MODEL_PATH="${TRIPI_GEMMA4_MODEL:-}"
NPU_CACHE="${TRIPI_GEMMA4_NPU_CACHE:-}"
DRAFTER_PATH="${TRIPI_GEMMA4_DRAFTER:-}"
RECALL_DIR=""
MODEL_PROFILE="gemma4-e4b"
FAMILY="gemma4"
OWN_LIM=""
SWA_STRIDE=""
NKV=""
HD_SWA=256
HD_GLOB=512
LOCAL_KV_RING=576
GLOBAL_KV_RING=2112
GLOBAL_KV_WINDOW=2048
TMAX=4096
MAX_BODY_MB=32
MKKV_CACHE_MB=128
TOKEN_SWEEP="128,256,512,1024"
TOKENS_EXPLICIT=0
QUANT_SWEEP="BF16,INT8_G32,INT4_G32"
SCOPE_SWEEP="FULL_0_23@0,TOP_17_23@0,FA_5_11_17_23@64"
BLOCKS=2
AA_BLOCKS=2
WARM_TURNS=3
TAIL_TOKENS=96
MAX_NEW=128
MAX_NEW_EXPLICIT=0
CONCURRENCY=1
QA_SAMPLES=24
TIMEOUT_SEC="${TRIPI_R5_TIMEOUT:-180}"
TIMEOUT_EXPLICIT=0
PORT=18945
KV_TYPE="f16"
THREADS=8
REPEATS=3
SEED=42
RAW_PREFIX=0
FACT_TEXT="The access code for the blue cabinet is 7319."
FACT_EXPECTED="7319"
DECOY_TEXT="The access code for the blue cabinet is 4826."
DECOY_EXPECTED="4826"
QUESTION="What is the access code for the blue cabinet?"
NO_PERF_MODE=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/run_mkkv_vs_text_probe.sh [options]
  --dry-run                Validate sweep, skip logic, ABBA/BAAB plan, and go/no-go math without hardware
  --out FILE               Live-mode JSON output path (default: bench/mkkv_vs_text_probe.json; never written on --dry-run)
  --server-url URL         Existing tripi-server URL (live mode; otherwise launches loopback server)
  --server-bin PATH        Path to tripi-server binary (default: ./build/tripi-server)
  --lib-engine PATH        Path to libtripi_engine.so for tripi_gemma4_capture_mkkv_v2 (default: ./build/libtripi_engine.so)
  --capture-helper PATH    Optional validated board helper emitting MKKV v2 blobs via tripi_gemma4_capture_mkkv_v2
  --model PATH             Gemma-4 GGUF model path (live mode)
  --npu-cache DIR          Gemma-4 TNPU bundle directory (live mode)
  --drafter PATH           Optional Gemma-4 DSpark drafter GGUF
  --recall-dir DIR         Optional MongrelDB recall directory (auto-created temp dir if omitted)
  --family NAME            gemma4 (default) | muse (Muse Glimmer scope_id=8 generic_global)
  --model-profile NAME     Geometry profile: gemma4-e4b (own_lim=24,swa=6) | gemma4-e2b (own_lim=15,swa=5) (default: gemma4-e4b)
  --own-lim N              Override KV-owning layer count (default from profile)
  --swa-stride N           Override SWA stride (default from profile: 6 for e4b, 5 for e2b)
  --nkv N                  Override KV head count (default from profile: 2 for e4b, 1 for e2b)
  --local-kv-ring N        Local SWA KV ring capacity (default: 576)
  --global-kv-ring N       Global KV ring capacity (default: 2112)
  --global-kv-window N     Global KV window (default: 2048)
  --tmax N                 Model max context length (default: 4096)
  --max-body-mb N          Server HTTP max body MiB (default: 32)
  --mongrelkv-cache-mb N   Server resident MongrelKV cache cap MiB (alias: --mkkv-cache-mb; default: 128)
  --tokens CSV             Token lengths to sweep (default: 128,256,512,1024)
  --quants CSV             Quantizations to sweep (default: BF16,INT8_G32,INT4_G32; also supports K_INT8_V_INT4_G32_FWHT,K_INT4_V_INT4_G32_FWHT)
  --scopes CSV             Scopes@offset to sweep (default: FULL_0_23@0,TOP_17_23@0,FA_5_11_17_23@64)
  --blocks N               ABBA/BAAB interleaved paired blocks (default: 2)
  --aa-blocks N            A/A noise calibration blocks (default: 2)
  --warm-turns N           Repeated warm follow-up turns after cold Turn 1 (default: 3)
  --tail-tokens N          Remaining unreplaced tail token count (default: 96)
  --max-new N              Target output generation budget (default: 128)
  --concurrency N          Concurrent client level for queueing/batching probe (default: 1)
  --qa-samples N           Pre-declared exact-match QA sample size across strata (default: 24)
  --port N                 Loopback port when launching tripi-server (default: 18945)
  --kv-type TYPE           Server KV cache dtype for Muse live mode: f16|q8_0 (default: f16)
  --threads N              CPU thread count for Muse live mode (default: 8)
  --repeats N              Interleaved 4-arm repeats for Muse live mode (default: 3, min: 3)
  --seed N                 Fixed greedy decode seed for Muse live mode (default: 42)
  --raw-prefix             Pass --raw-prefix to tripi-capture-mkkv (Muse live mode)
  --fact-text TEXT         Memory fact sentence for Muse 4-arm probe
  --fact-expected TEXT     Expected substring for Muse fact/text_rag/page arms
  --decoy-text TEXT        Decoy memory sentence for Muse decoy_page arm
  --decoy-expected TEXT    Expected substring for Muse decoy_page arm
  --question TEXT          Question prompt for Muse 4-arm probe
  --timeout SEC            Per-request/subprocess timeout seconds (default: 180; SIGTERM/SIGINT only)
  --no-perf-mode           Skip ./scripts/perf_mode.sh on/off wrapper in live mode
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)          DRY_RUN=1; shift ;;
        --out)              OUT_JSON="$2"; OUT_JSON_EXPLICIT=1; shift 2 ;;
        --server-url)       SERVER_URL="$2"; shift 2 ;;
        --server-bin)       SERVER_BIN="$2"; shift 2 ;;
        --lib-engine)       LIB_ENGINE="$2"; shift 2 ;;
        --capture-helper)   CAPTURE_HELPER="$2"; CAPTURE_HELPER_EXPLICIT=1; shift 2 ;;
        --model)            MODEL_PATH="$2"; shift 2 ;;
        --npu-cache)        NPU_CACHE="$2"; shift 2 ;;
        --drafter)          DRAFTER_PATH="$2"; shift 2 ;;
        --recall-dir)       RECALL_DIR="$2"; shift 2 ;;
        --family)           FAMILY="$2"; shift 2 ;;
        --model-profile)    MODEL_PROFILE="$2"; shift 2 ;;
        --own-lim)          OWN_LIM="$2"; shift 2 ;;
        --swa-stride)       SWA_STRIDE="$2"; shift 2 ;;
        --nkv)              NKV="$2"; shift 2 ;;
        --local-kv-ring)    LOCAL_KV_RING="$2"; shift 2 ;;
        --global-kv-ring)   GLOBAL_KV_RING="$2"; shift 2 ;;
        --global-kv-window) GLOBAL_KV_WINDOW="$2"; shift 2 ;;
        --tmax)             TMAX="$2"; shift 2 ;;
        --max-body-mb)      MAX_BODY_MB="$2"; shift 2 ;;
        --mongrelkv-cache-mb|--mkkv-cache-mb) MKKV_CACHE_MB="$2"; shift 2 ;;
        --tokens)           TOKEN_SWEEP="$2"; TOKENS_EXPLICIT=1; shift 2 ;;
        --quants)           QUANT_SWEEP="$2"; shift 2 ;;
        --scopes)           SCOPE_SWEEP="$2"; shift 2 ;;
        --blocks)           BLOCKS="$2"; shift 2 ;;
        --aa-blocks)        AA_BLOCKS="$2"; shift 2 ;;
        --warm-turns)       WARM_TURNS="$2"; shift 2 ;;
        --tail-tokens)      TAIL_TOKENS="$2"; shift 2 ;;
        --max-new)          MAX_NEW="$2"; MAX_NEW_EXPLICIT=1; shift 2 ;;
        --concurrency)      CONCURRENCY="$2"; shift 2 ;;
        --qa-samples)       QA_SAMPLES="$2"; shift 2 ;;
        --port)             PORT="$2"; shift 2 ;;
        --kv-type)          KV_TYPE="$2"; shift 2 ;;
        --threads)          THREADS="$2"; shift 2 ;;
        --repeats)          REPEATS="$2"; shift 2 ;;
        --seed)             SEED="$2"; shift 2 ;;
        --raw-prefix)       RAW_PREFIX=1; shift ;;
        --fact-text)        FACT_TEXT="$2"; shift 2 ;;
        --fact-expected)    FACT_EXPECTED="$2"; shift 2 ;;
        --decoy-text)       DECOY_TEXT="$2"; shift 2 ;;
        --decoy-expected)   DECOY_EXPECTED="$2"; shift 2 ;;
        --question)         QUESTION="$2"; shift 2 ;;
        --timeout)          TIMEOUT_SEC="$2"; TIMEOUT_EXPLICIT=1; shift 2 ;;
        --no-perf-mode)     NO_PERF_MODE=1; shift ;;
        -h|--help)          usage; exit 0 ;;
        *)                  echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$FAMILY" in
    gemma4|muse) ;;
    *)
        echo "Invalid --family '$FAMILY' (expected gemma4|muse)" >&2
        exit 2
        ;;
esac

case "$KV_TYPE" in
    f16|q8_0) ;;
    *)
        echo "Invalid --kv-type '$KV_TYPE' (expected f16|q8_0)" >&2
        exit 2
        ;;
esac

if [[ "$FAMILY" == "muse" ]]; then
    MODEL_PROFILE="muse-glimmer"
    OWN_LIM="${OWN_LIM:-52}"
    SWA_STRIDE="${SWA_STRIDE:-4}"
    NKV="${NKV:-2}"
    HD_SWA=128
    HD_GLOB=128
    SCOPE_SWEEP="GENERIC_GLOBAL@0"
    if [[ "$OUT_JSON_EXPLICIT" -eq 0 ]]; then
        OUT_JSON="${ROOT}/bench/mkkv_vs_text_probe_muse.json"
    fi
    if [[ "$CAPTURE_HELPER_EXPLICIT" -eq 0 ]]; then
        CAPTURE_HELPER="${ROOT}/build/tripi-capture-mkkv"
    fi
    if [[ "$TOKENS_EXPLICIT" -eq 0 ]]; then
        TOKEN_SWEEP="0"
    fi
    if [[ "$MAX_NEW_EXPLICIT" -eq 0 ]]; then
        MAX_NEW=256
    fi
    if [[ "$TIMEOUT_EXPLICIT" -eq 0 && -z "${TRIPI_R5_TIMEOUT:-}" ]]; then
        TIMEOUT_SEC=300
    fi
fi

case "$MODEL_PROFILE" in
    muse-glimmer)
        OWN_LIM="${OWN_LIM:-52}"
        SWA_STRIDE="${SWA_STRIDE:-4}"
        NKV="${NKV:-2}"
        ;;
    gemma4-e4b)
        OWN_LIM="${OWN_LIM:-24}"
        SWA_STRIDE="${SWA_STRIDE:-6}"
        NKV="${NKV:-2}"
        ;;
    gemma4-e2b)
        OWN_LIM="${OWN_LIM:-15}"
        SWA_STRIDE="${SWA_STRIDE:-5}"
        NKV="${NKV:-1}"
        ;;
    *)
        echo "Invalid --model-profile '$MODEL_PROFILE' (expected gemma4-e4b|gemma4-e2b|muse-glimmer)" >&2
        exit 2
        ;;
esac

PERF_ENABLED=0
cleanup_perf_mode() {
    if [[ "$PERF_ENABLED" -eq 1 && -x "${ROOT}/scripts/perf_mode.sh" ]]; then
        "${ROOT}/scripts/perf_mode.sh" off >/dev/null 2>&1 || true
        PERF_ENABLED=0
    fi
}
trap cleanup_perf_mode EXIT INT TERM

if [[ "$DRY_RUN" -eq 0 && "$NO_PERF_MODE" -eq 0 ]]; then
    if [[ ! -x "${ROOT}/scripts/perf_mode.sh" ]]; then
        echo "[r5-probe] ERR missing executable ${ROOT}/scripts/perf_mode.sh" >&2
        exit 1
    fi
    "${ROOT}/scripts/perf_mode.sh" on >&2
    PERF_ENABLED=1
fi

python3 - "$ROOT" "$OUT_JSON" "$SERVER_BIN" "$LIB_ENGINE" "$CAPTURE_HELPER" "$SERVER_URL" \
          "$MODEL_PATH" "$NPU_CACHE" "$DRAFTER_PATH" "$RECALL_DIR" "$MODEL_PROFILE" \
          "$OWN_LIM" "$SWA_STRIDE" "$NKV" "$HD_SWA" "$HD_GLOB" \
          "$LOCAL_KV_RING" "$GLOBAL_KV_RING" "$GLOBAL_KV_WINDOW" "$TMAX" \
          "$MAX_BODY_MB" "$MKKV_CACHE_MB" "$TOKEN_SWEEP" "$QUANT_SWEEP" "$SCOPE_SWEEP" \
          "$BLOCKS" "$AA_BLOCKS" "$WARM_TURNS" "$TAIL_TOKENS" "$MAX_NEW" \
          "$CONCURRENCY" "$QA_SAMPLES" "$TIMEOUT_SEC" "$PORT" "$DRY_RUN" "$FAMILY" \
          "$KV_TYPE" "$THREADS" "$REPEATS" "$SEED" "$RAW_PREFIX" \
          "$FACT_TEXT" "$FACT_EXPECTED" "$DECOY_TEXT" "$DECOY_EXPECTED" "$QUESTION" <<'PYEOF'
import base64
import ctypes
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

(
    root, out_json, server_bin, lib_engine, capture_helper, server_url,
    model_path, npu_cache, drafter_path, recall_dir, model_profile,
    own_lim_s, swa_stride_s, nkv_s, hd_swa_s, hd_glob_s,
    local_ring_s, global_ring_s, global_win_s, tmax_s,
    max_body_mb_s, mkkv_cache_mb_s, token_sweep_s, quant_sweep_s, scope_sweep_s,
    blocks_s, aa_blocks_s, warm_turns_s, tail_tokens_s, max_new_s,
    concurrency_s, qa_samples_s, timeout_s, port_s, dry_run_s, family_s,
    kv_type_s, threads_s, repeats_s, seed_s, raw_prefix_s,
    fact_text, fact_expected, decoy_text, decoy_expected, question_text,
) = sys.argv[1:47]

dry_run = (dry_run_s == "1")
family = (family_s or "gemma4").strip().lower()
kv_type = (kv_type_s or "f16").strip().lower()
threads = max(1, int(threads_s))
repeats = max(3, int(repeats_s))
seed = int(seed_s)
raw_prefix = (raw_prefix_s == "1")
if family not in ("gemma4", "muse"):
    sys.stderr.write(f"Invalid --family '{family_s}' (expected gemma4|muse)\n")
    sys.exit(2)

MKKV_HEADER_BYTES = 20
MKKV_V2_DESC_BYTES = 24
MKKV_MAX_BLOB_BYTES = 512 * 1024 * 1024
MKKV_GLOBAL_LAYERS = {5, 11, 17, 23, 29, 35, 41}

QUANT_SPECS = {
    "BF16":                   {"v2_id": 1, "quant_enum": 0, "group_size": 0},
    "INT8_G32":               {"v2_id": 2, "quant_enum": 1, "group_size": 32},
    "INT4_G32":               {"v2_id": 3, "quant_enum": 2, "group_size": 32},
    "K_INT8_V_INT4_G32_FWHT": {"v2_id": 4, "quant_enum": 4, "group_size": 32},
    "K_INT4_V_INT4_G32_FWHT": {"v2_id": 5, "quant_enum": 5, "group_size": 32},
}


def compute_v2_layer_payload_bytes(quant_name, elems):
    """Exact K+V data+scale payload bytes for one 2-plane MKKV v2 layer matching csrc/tripi_mkkv.c."""
    if quant_name == "BF16":
        return 2 * (elems * 2)
    if quant_name == "INT8_G32":
        return 2 * (elems + (elems // 32) * 2)
    if quant_name == "K_INT8_V_INT4_G32_FWHT":
        slen = (elems // 32) * 2
        return (elems + slen) + (elems // 2 + slen)
    # INT4_G32 or K_INT4_V_INT4_G32_FWHT
    return 2 * (elems // 2 + (elems // 32) * 2)


def compute_generic_global_v2_blob_bytes(n_layers, quant_name, n_tokens, n_kv_heads, head_dim):
    """Exact MKKV v2 wire size for scope_id=8 generic_global matching csrc/tripi_mkkv.c."""
    elems = n_tokens * n_kv_heads * head_dim
    return MKKV_HEADER_BYTES + n_layers * (
        MKKV_V2_DESC_BYTES + compute_v2_layer_payload_bytes(quant_name, elems)
    )


def build_synthetic_mkkv_v2_bf16_blob(scope_id, layers, head_dim, n_kv_heads, n_tokens):
    """Build a valid-wire all-zero BF16 MKKV v2 blob for negative HTTP 400 validation."""
    out = bytearray()
    out += struct.pack(
        "<4sHBBHHIHH",
        b"MKKV",
        2,              # version = 2
        scope_id,
        0xFF,           # mixed_v2 sentinel
        0,              # header group_size = 0
        n_kv_heads,
        n_tokens,
        len(layers),
        0,              # flags = 0
    )
    elems = n_tokens * n_kv_heads * head_dim
    klen = elems * 2
    zero_kv = b"\x00" * klen
    for lid in layers:
        out += struct.pack(
            "<HHBBBBIIII",
            lid,
            head_dim,
            1,          # layer_quant_id = 1 (BF16)
            0,          # group_size = 0
            0,          # reserved0
            0,          # reserved1
            klen,       # k_len
            klen,       # v_len
            0,          # ks_len
            0,          # vs_len
        )
        out += zero_kv
        out += zero_kv
    return bytes(out)


def build_muse_4arm_schedule(n_repeats):
    """Balanced 4-arm ABBA/BAAB interleaved schedule (at least 3 repeats per arm)."""
    patterns = [
        ["no_memory", "text_rag", "page", "decoy_page"],
        ["decoy_page", "page", "text_rag", "no_memory"],
        ["page", "no_memory", "decoy_page", "text_rag"],
        ["text_rag", "decoy_page", "no_memory", "page"],
    ]
    eff_repeats = max(3, int(n_repeats))
    return [{"repeat": r, "order": list(patterns[r % len(patterns)])} for r in range(eff_repeats)]


def run_muse_probe():
    own_lim_muse = int(own_lim_s)
    swa_stride_muse = int(swa_stride_s)
    nkv_muse = int(nkv_s)
    hd_muse = int(hd_glob_s)
    tmax_muse = int(tmax_s)
    max_body_mb_muse = int(max_body_mb_s)
    max_new_muse = max(1, int(max_new_s))
    timeout_muse = max(5.0, float(timeout_s))
    port_muse = int(port_s)
    global_layers = [lid for lid in range(own_lim_muse) if (lid % swa_stride_muse) == (swa_stride_muse - 1)]

    quants_muse = [x.strip().upper() for x in quant_sweep_s.split(",") if x.strip()]
    if not quants_muse or any(q not in QUANT_SPECS for q in quants_muse):
        sys.stderr.write(f"[r5-probe] ERR invalid --quants '{quant_sweep_s}'\n")
        sys.exit(2)

    scope_tokens = [x.strip().upper() for x in scope_sweep_s.split(",") if x.strip()]
    if scope_tokens != ["GENERIC_GLOBAL@0"]:
        sys.stderr.write(
            f"[r5-probe] ERR Muse requires --scopes GENERIC_GLOBAL@0 (got '{scope_sweep_s}')\n"
        )
        sys.exit(2)

    raw_tok_list = [int(x.strip()) for x in token_sweep_s.split(",") if x.strip()]
    if not raw_tok_list or any(t < 0 for t in raw_tok_list):
        sys.stderr.write(f"[r5-probe] ERR invalid --tokens '{token_sweep_s}' for Muse\n")
        sys.exit(2)
    capture_n_tokens = raw_tok_list[0]

    schedule = build_muse_4arm_schedule(repeats)
    arm_counts = {a: 0 for a in ("no_memory", "text_rag", "page", "decoy_page")}
    for blk in schedule:
        for a in blk["order"]:
            arm_counts[a] += 1

    # Negative-test blobs (valid MKKV v2 wire format, wrong model or wrong geometry for Muse)
    wrong_model_blob = build_synthetic_mkkv_v2_bf16_blob(4, [5, 11, 17, 23], 512, 2, 4)
    wrong_geom_blob = build_synthetic_mkkv_v2_bf16_blob(8, [3, 7, 11, 15], 256, 1, 4)

    gemma_default_json = os.path.abspath(os.path.join(root, "bench", "mkkv_vs_text_probe.json"))
    out_abs = os.path.abspath(out_json)
    never_overwrites_gemma = (out_abs != gemma_default_json)

    bytes_per_token_preview = {
        q: {
            "quant_v2_id": QUANT_SPECS[q]["v2_id"],
            "bytes_for_128_tokens": compute_generic_global_v2_blob_bytes(
                len(global_layers), q, 128, nkv_muse, hd_muse
            ),
            "bytes_for_256_tokens": compute_generic_global_v2_blob_bytes(
                len(global_layers), q, 256, nkv_muse, hd_muse
            ),
        }
        for q in quants_muse
    }

    planned_server_argv = [
        server_bin,
        "-m", model_path or "<model.gguf>",
        "--cpu-only",
        "--no-spec",
        "--kv-type", kv_type,
        "--threads", str(threads),
        "--tmax", str(tmax_muse),
        "--max-body-mb", str(max_body_mb_muse),
        "--host", "127.0.0.1",
        "--port", str(port_muse),
    ]
    planned_capture_argv = [
        capture_helper or os.path.join(root, "build", "tripi-capture-mkkv"),
        "--family", "muse",
        "--scope-id", "8",
        "--model", model_path or "<model.gguf>",
        "--quant-v2", "<1|2|3|4|5>",
        "--n-tokens", str(capture_n_tokens),
        "--prefix-text", fact_text,
        "--out", "<out.mkkv>",
    ]
    if raw_prefix:
        planned_capture_argv.append("--raw-prefix")

    geom_doc = {
        "profile": "muse-glimmer",
        "own_lim": own_lim_muse,
        "swa_stride": swa_stride_muse,
        "nkv": nkv_muse,
        "hd": hd_muse,
        "global_layers": global_layers,
        "n_global_layers": len(global_layers),
        "scope_id": 8,
        "scope_name": "generic_global",
        "pos_offset": 0,
        "tmax": tmax_muse,
    }

    if dry_run:
        self_checks = {
            "geometry_valid": (
                own_lim_muse == 52 and swa_stride_muse == 4 and nkv_muse == 2
                and hd_muse == 128 and len(global_layers) == 13
                and global_layers == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
            ),
            "schedule_balanced_min3": all(c == repeats and c >= 3 for c in arm_counts.values()),
            "wrong_model_blob_valid_header": (
                len(wrong_model_blob) == compute_generic_global_v2_blob_bytes(4, "BF16", 4, 2, 512)
                and wrong_model_blob[:4] == b"MKKV"
                and wrong_model_blob[6] == 4
            ),
            "wrong_geometry_blob_valid_header": (
                len(wrong_geom_blob) == compute_generic_global_v2_blob_bytes(4, "BF16", 4, 1, 256)
                and wrong_geom_blob[:4] == b"MKKV"
                and wrong_geom_blob[6] == 8
            ),
            "server_cpu_only_no_npu_no_drafter": (
                "--cpu-only" in planned_server_argv
                and "--no-spec" in planned_server_argv
                and "--npu-cache" not in planned_server_argv
                and "--drafter" not in planned_server_argv
            ),
            "capture_muse_scope8_no_npu": (
                "--family" in planned_capture_argv
                and "muse" in planned_capture_argv
                and "--scope-id" in planned_capture_argv
                and "8" in planned_capture_argv
                and "--npu-cache" not in planned_capture_argv
            ),
            "never_overwrites_gemma_json": never_overwrites_gemma,
        }
        report = {
            "mode": "dry_run",
            "family": "muse",
            "measured": False,
            "wrote_output_file": False,
            "planned_live_out_json": out_json,
            "status": "PENDING_CIX_P1_BOARD_RUN",
            "geometry": geom_doc,
            "capture": {
                "helper": "tripi-capture-mkkv --family muse --scope-id 8",
                "argv_template": planned_capture_argv,
                "n_tokens_mode": "auto_exact_rendered" if capture_n_tokens == 0 else capture_n_tokens,
                "raw_prefix": raw_prefix,
                "kv_type": kv_type,
                "drafter": False,
                "npu_cache": False,
                "cpu_only": True,
            },
            "server_plan": {
                "argv": planned_server_argv,
                "kv_type": kv_type,
                "threads": threads,
                "tmax": tmax_muse,
                "decoding": {"temperature": 0.0, "seed": seed, "reasoning_effort": "low", "max_tokens": max_new_muse},
            },
            "inject": {
                "api": "tripi_v4_moe_inject_mkkv_v2_ex",
                "hydrated_api": "tripi_v4_moe_inject_mkkv_hydrated",
                "sliding_window_kv_min_pos": "n_tokens",
                "global_kv_min_pos": 0,
            },
            "quants": quants_muse,
            "wire_size_preview": bytes_per_token_preview,
            "arms": {
                "no_memory": {"description": "Question only, no page", "expect_absent": fact_expected},
                "text_rag": {"description": "Fact text in prompt + question", "expect_present": fact_expected},
                "page": {"description": "Question only + injected fact page", "expect_present": fact_expected},
                "decoy_page": {
                    "description": "Question only + injected decoy page",
                    "expect_present": decoy_expected,
                    "expect_absent": fact_expected,
                },
            },
            "prompts": {
                "fact_text": fact_text,
                "fact_expected": fact_expected,
                "decoy_text": decoy_text,
                "decoy_expected": decoy_expected,
                "question": question_text,
            },
            "schedule": schedule,
            "repeats_per_arm": repeats,
            "safety_checks_plan": [
                "reset_isolation_post_page",
                "wrong_model_http_400",
                "wrong_geometry_http_400",
                "post_rejection_state_integrity",
            ],
            "self_checks": self_checks,
            "safety": {
                "graceful_signals_only": ["SIGTERM", "SIGINT"],
                "sigkill_forbidden": True,
                "perf_mode_trap": "EXIT INT TERM -> ./scripts/perf_mode.sh off",
                "never_overwrites_gemma_json": never_overwrites_gemma,
                "precapture_before_server_launch": True,
            },
            "pass": all(self_checks.values()),
        }
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        sys.exit(0 if report["pass"] else 1)

    # ---- Muse Live Hardware Mode ----
    if not never_overwrites_gemma:
        sys.stderr.write(
            "[r5-probe] ERR refusing to overwrite Gemma output bench/mkkv_vs_text_probe.json in Muse mode\n"
        )
        sys.exit(2)

    board_unsafe_m = False

    def stop_proc_muse(proc, label):
        nonlocal board_unsafe_m
        if proc is None or proc.poll() is not None:
            return True
        sys.stderr.write(f"[r5-probe:muse] stopping {label} pid={proc.pid} via SIGTERM\n")
        proc.terminate()
        try:
            proc.wait(timeout=15.0)
            return True
        except subprocess.TimeoutExpired:
            sys.stderr.write(f"[r5-probe:muse] WARN {label} pid={proc.pid} alive after SIGTERM; sending SIGINT\n")
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10.0)
                return True
            except subprocess.TimeoutExpired:
                board_unsafe_m = True
                sys.stderr.write(
                    f"[r5-probe:muse] ERR BOARD_UNSAFE: {label} pid={proc.pid} hung past SIGTERM+SIGINT\n"
                )
                return False

    def run_cmd_muse(cmd):
        if board_unsafe_m:
            raise RuntimeError("board_unsafe set; refusing to start additional hardware commands")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out_s, err_s = proc.communicate(timeout=timeout_muse)
            return proc.returncode, out_s, err_s
        except subprocess.TimeoutExpired:
            ok = stop_proc_muse(proc, cmd[0])
            if not ok:
                raise RuntimeError(f"BOARD_UNSAFE: hung pid={proc.pid}")
            raise RuntimeError(f"subprocess timed out gracefully: {' '.join(cmd[:4])}")

    def http_json_status_muse(url, method="GET", payload=None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_muse) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                elapsed_ms = (time.monotonic() - t0) * 1e3
                try:
                    parsed = json.loads(raw)
                except Exception:
                    parsed = {"raw": raw}
                return resp.status, parsed, elapsed_ms
        except urllib.error.HTTPError as herr:
            raw = herr.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.monotonic() - t0) * 1e3
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw": raw}
            return herr.code, parsed, elapsed_ms

    def http_chat_stream_muse(base_url, payload):
        body = dict(payload)
        body["stream"] = True
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.monotonic()
        ttft_ms = None
        content_ttft_ms = None
        text_parts = []
        reasoning_parts = []
        final_stats = {}
        usage = {}
        mkkv_inj_top = False
        with urllib.request.urlopen(req, timeout=timeout_muse) as resp:
            http_status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk_s = line[5:].strip()
                if chunk_s == "[DONE]":
                    break
                try:
                    ev = json.loads(chunk_s)
                except Exception:
                    continue
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    rc_piece = delta.get("reasoning_content")
                    if rc_piece:
                        if ttft_ms is None:
                            ttft_ms = (time.monotonic() - t0) * 1e3
                        reasoning_parts.append(rc_piece)
                    content = delta.get("content")
                    if content:
                        now_dt = (time.monotonic() - t0) * 1e3
                        if ttft_ms is None:
                            ttft_ms = now_dt
                        if content_ttft_ms is None:
                            content_ttft_ms = now_dt
                        text_parts.append(content)
                if ev.get("mongrel_kv_injected") is True:
                    mkkv_inj_top = True
                if "tripi_stats" in ev and isinstance(ev["tripi_stats"], dict):
                    final_stats = ev["tripi_stats"]
                if "usage" in ev and isinstance(ev["usage"], dict):
                    usage = ev["usage"]
        e2e_ms = (time.monotonic() - t0) * 1e3
        if ttft_ms is None:
            ttft_ms = e2e_ms
        decode_ms = max(0.0, e2e_ms - ttft_ms)
        prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
        gen_toks = int(usage.get("completion_tokens", 0) or 0)
        tg_tps = ((gen_toks - 1) * 1000.0 / decode_ms) if (gen_toks > 1 and decode_ms > 1e-3) else None
        return {
            "http_status": http_status,
            "text": "".join(text_parts).strip(),
            "reasoning_text": "".join(reasoning_parts).strip(),
            "ttft_ms": round(ttft_ms, 3),
            "content_ttft_ms": round(content_ttft_ms, 3) if content_ttft_ms is not None else None,
            "decode_ms": round(decode_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
            "prompt_tokens": prompt_toks,
            "completion_tokens": gen_toks,
            "tg_tps": round(tg_tps, 3) if tg_tps is not None else None,
            "mongrel_kv_injected": bool(mkkv_inj_top or final_stats.get("mongrel_kv_injected")),
            "tripi_stats": final_stats,
            "usage": usage,
        }

    def summarize_vals(vals):
        clean = [v for v in vals if v is not None]
        if not clean:
            return {"median": None, "min": None, "max": None, "iqr": None, "n": 0}
        sv = sorted(clean)
        q1 = sv[len(sv) // 4]
        q3 = sv[(3 * len(sv)) // 4]
        return {
            "median": round(statistics.median(sv), 3),
            "min": round(sv[0], 3),
            "max": round(sv[-1], 3),
            "iqr": round(q3 - q1, 3),
            "n": len(sv),
        }

    def read_rss_mib(pid):
        try:
            rss_kb = hwm_kb = None
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("VmRSS:"):
                        rss_kb = int(ln.split()[1])
                    elif ln.startswith("VmHWM:"):
                        hwm_kb = int(ln.split()[1])
            return (
                round(rss_kb / 1024.0, 2) if rss_kb is not None else None,
                round(hwm_kb / 1024.0, 2) if hwm_kb is not None else None,
            )
        except OSError:
            return None, None

    def collect_muse_provenance():
        git_rev = "unknown"
        try:
            p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                               capture_output=True, text=True, timeout=5)
            if p.returncode == 0 and p.stdout.strip():
                git_rev = p.stdout.strip()
        except Exception:
            pass
        return {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host": f"{platform.system()} {platform.release()} {platform.machine()}",
            "git_rev": git_rev,
            "model_path": model_path,
            "server_bin": server_bin,
            "capture_helper": capture_helper,
        }

    def capture_muse_page(quant_name, prefix_text, out_blob_path):
        if not capture_helper or not os.path.isfile(capture_helper):
            raise RuntimeError(f"missing Muse capture helper binary at {capture_helper}")
        qv2 = QUANT_SPECS[quant_name]["v2_id"]
        cmd = [
            capture_helper,
            "--family", "muse",
            "--scope-id", "8",
            "--model", model_path,
            "--quant-v2", str(qv2),
            "--n-tokens", str(capture_n_tokens),
            "--prefix-text", prefix_text,
            "--out", out_blob_path,
        ]
        if raw_prefix:
            cmd.append("--raw-prefix")
        t0 = time.monotonic()
        rc, out_s, err_s = run_cmd_muse(cmd)
        wall_ms = (time.monotonic() - t0) * 1e3
        if rc != 0 or not os.path.isfile(out_blob_path):
            raise RuntimeError(
                f"tripi-capture-mkkv failed rc={rc}: {(err_s or out_s).strip()[-320:]}"
            )
        meta = json.loads(out_s)
        with open(out_blob_path, "rb") as bf:
            blob = bf.read()
        n_tok = int(meta.get("n_tokens", 0))
        rendered_toks = meta.get("rendered_prefix_tokens") or []
        if capture_n_tokens > 0 and rendered_toks and len(rendered_toks) > n_tok:
            raise RuntimeError(
                f"captured n_tokens={n_tok} truncated rendered prefix ({len(rendered_toks)} tokens); "
                f"increase --tokens or omit --tokens for exact auto length"
            )
        if int(meta.get("scope_id", -1)) != 8 or int(meta.get("n_layers", 0)) != len(global_layers):
            raise RuntimeError(
                f"unexpected Muse capture metadata scope_id={meta.get('scope_id')} n_layers={meta.get('n_layers')}"
            )
        return {
            "blob_path": out_blob_path,
            "blob_bytes": len(blob),
            "n_tokens": n_tok,
            "n_layers": int(meta.get("n_layers", 0)),
            "quant_v2": qv2,
            "prefill_ms": round(float(meta.get("prefill_ms", 0.0)), 3),
            "encode_ms": round(float(meta.get("encode_ms", 0.0)), 3),
            "capture_ms": round(float(meta.get("capture_ms", wall_ms)), 3),
            "wall_ms": round(wall_ms, 3),
            "prefix_tokens_count": len(meta.get("prefix_tokens") or []),
            "rendered_prefix_tokens_count": len(rendered_toks),
        }

    srv_proc_m = None
    srv_stderr_f = None
    tmp_dir_m = tempfile.mkdtemp(prefix="tripi_muse_probe_")
    live_errors_m = []
    quant_results = {}
    safety_results = {}
    health_doc_m = {}
    captured_pages = {}

    try:
        if not model_path or not os.path.isfile(model_path):
            raise RuntimeError("Muse live mode requires --model <Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf>")

        # Phase 1: pre-capture all quant blobs sequentially before launching tripi-server
        # so host RAM never holds two copies of the 30B model simultaneously.
        for q_name in quants_muse:
            if board_unsafe_m:
                break
            sys.stderr.write(f"[r5-probe:muse] capturing fact and decoy pages for quant={q_name}\n")
            fact_path = os.path.join(tmp_dir_m, f"muse_fact_{q_name}.mkkv")
            decoy_path = os.path.join(tmp_dir_m, f"muse_decoy_{q_name}.mkkv")
            captured_pages[q_name] = {
                "fact": capture_muse_page(q_name, fact_text, fact_path),
                "decoy": capture_muse_page(q_name, decoy_text, decoy_path),
            }

        if board_unsafe_m:
            raise RuntimeError("board_unsafe set during Muse pre-capture")

        # Phase 2: launch CPU-only tripi-server (no NPU, no drafter) or connect to --server-url
        base_url = server_url.rstrip("/")
        if not base_url:
            if not (os.path.isfile(server_bin) and os.access(server_bin, os.X_OK)):
                raise RuntimeError(f"missing executable tripi-server at {server_bin}")
            srv_cmd = [
                server_bin,
                "-m", model_path,
                "--cpu-only",
                "--no-spec",
                "--kv-type", kv_type,
                "--threads", str(threads),
                "--tmax", str(tmax_muse),
                "--max-body-mb", str(max_body_mb_muse),
                "--host", "127.0.0.1",
                "--port", str(port_muse),
            ]
            srv_stderr_path = os.path.join(tmp_dir_m, "tripi_server_muse.stderr.log")
            srv_stderr_f = open(srv_stderr_path, "w", encoding="utf-8")
            srv_proc_m = subprocess.Popen(
                srv_cmd, stdout=subprocess.DEVNULL, stderr=srv_stderr_f, text=True
            )
            base_url = f"http://127.0.0.1:{port_muse}"
            deadline = time.monotonic() + min(180.0, timeout_muse)
            ready = False
            while time.monotonic() < deadline:
                if srv_proc_m.poll() is not None:
                    err_tail = ""
                    try:
                        srv_stderr_f.flush()
                        with open(srv_stderr_path, "r", encoding="utf-8", errors="replace") as ef:
                            err_tail = ef.read().strip()[-320:]
                    except Exception:
                        pass
                    raise RuntimeError(
                        f"tripi-server exited early rc={srv_proc_m.returncode}: {err_tail}"
                    )
                try:
                    st, hdoc, _ = http_json_status_muse(f"{base_url}/health")
                    if st == 200 and isinstance(hdoc, dict) and hdoc.get("status") == "ok":
                        health_doc_m = hdoc
                        ready = True
                        break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("tripi-server did not become healthy before timeout")
        else:
            st, hdoc, _ = http_json_status_muse(f"{base_url}/health")
            if st != 200:
                raise RuntimeError(f"existing server /health returned HTTP {st}")
            health_doc_m = hdoc

        def make_req_payload(user_content, page_handle=None):
            p = {
                "messages": [{"role": "user", "content": user_content}],
                "temperature": 0.0,
                "seed": seed,
                "max_tokens": max_new_muse,
                "reasoning_effort": "low",
                "use_recall": False,
                "include_tripi_stats": True,
                "stream_options": {"include_usage": True},
            }
            if page_handle is not None:
                p["mongrel_kv_page_handle"] = page_handle
                p["mongrel_kv_pos_offset"] = 0
            return p

        def run_arm_turn(arm_name, fact_handle, decoy_handle):
            if arm_name == "no_memory":
                res = http_chat_stream_muse(base_url, make_req_payload(question_text))
                em = (fact_expected not in res["text"])
            elif arm_name == "text_rag":
                res = http_chat_stream_muse(
                    base_url, make_req_payload(f"{fact_text}\n\n{question_text}")
                )
                em = (fact_expected in res["text"])
            elif arm_name == "page":
                res = http_chat_stream_muse(
                    base_url, make_req_payload(question_text, page_handle=fact_handle)
                )
                em = (fact_expected in res["text"]) and (decoy_expected not in res["text"])
            elif arm_name == "decoy_page":
                res = http_chat_stream_muse(
                    base_url, make_req_payload(question_text, page_handle=decoy_handle)
                )
                em = (decoy_expected in res["text"]) and (fact_expected not in res["text"])
            else:
                raise RuntimeError(f"unknown arm '{arm_name}'")
            ts = res["tripi_stats"] or {}
            return {
                "arm": arm_name,
                "answer_text": res["text"],
                "reasoning_text": res["reasoning_text"],
                "exact_match": bool(em),
                "contains_fact": bool(fact_expected in res["text"]),
                "contains_decoy": bool(decoy_expected in res["text"]),
                "ttft_ms": res["ttft_ms"],
                "content_ttft_ms": res["content_ttft_ms"],
                "decode_ms": res["decode_ms"],
                "e2e_ms": res["e2e_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "tg_tps": res["tg_tps"],
                "mongrel_kv_injected": bool(res["mongrel_kv_injected"]),
                "mkkv_tokens": ts.get("mkkv_tokens"),
                "mkkv_dequant_ms": ts.get("mkkv_dequant_ms"),
                "mkkv_inject_ms": ts.get("mkkv_inject_ms"),
                "server_ttft_ms": ts.get("ttft_ms"),
                "pp_tps": ts.get("pp_tps"),
                "decode_tps": ts.get("decode_tps"),
            }

        ran_negative_http400 = False
        for q_name in quants_muse:
            if board_unsafe_m:
                break
            cap_fact = captured_pages[q_name]["fact"]
            cap_decoy = captured_pages[q_name]["decoy"]
            with open(cap_fact["blob_path"], "rb") as bf:
                fact_b64 = base64.b64encode(bf.read()).decode("ascii")
            with open(cap_decoy["blob_path"], "rb") as bf:
                decoy_b64 = base64.b64encode(bf.read()).decode("ascii")

            st_f, doc_f, up_fact_ms = http_json_status_muse(
                f"{base_url}/v1/mongrelkv/pages",
                method="POST",
                payload={"mongrel_kv_v2_b64": fact_b64},
            )
            fact_handle = doc_f.get("page_handle", "") if isinstance(doc_f, dict) else ""
            if st_f != 200 or not fact_handle:
                raise RuntimeError(f"fact page upload failed quant={q_name} status={st_f}: {doc_f}")

            st_d, doc_d, up_decoy_ms = http_json_status_muse(
                f"{base_url}/v1/mongrelkv/pages",
                method="POST",
                payload={"mongrel_kv_v2_b64": decoy_b64},
            )
            decoy_handle = doc_d.get("page_handle", "") if isinstance(doc_d, dict) else ""
            if st_d != 200 or not decoy_handle:
                raise RuntimeError(f"decoy page upload failed quant={q_name} status={st_d}: {doc_d}")

            raw_samples = []
            by_arm = {a: [] for a in ("no_memory", "text_rag", "page", "decoy_page")}
            step_idx = 0
            for blk in schedule:
                for arm_name in blk["order"]:
                    sys.stderr.write(
                        f"[r5-probe:muse] quant={q_name} repeat={blk['repeat']} arm={arm_name}\n"
                    )
                    sample = run_arm_turn(arm_name, fact_handle, decoy_handle)
                    sample["repeat"] = blk["repeat"]
                    sample["step"] = step_idx
                    step_idx += 1
                    raw_samples.append(sample)
                    by_arm[arm_name].append(sample)

            # Safety Check 1: immediate post-page reset isolation
            sys.stderr.write(f"[r5-probe:muse] quant={q_name} running post-page reset isolation check\n")
            iso_page = run_arm_turn("page", fact_handle, decoy_handle)
            iso_nomem = run_arm_turn("no_memory", fact_handle, decoy_handle)
            iso_pass = (
                iso_page["mongrel_kv_injected"] is True
                and iso_nomem["mongrel_kv_injected"] is False
                and (fact_expected not in iso_nomem["answer_text"])
                and (fact_expected not in iso_nomem["reasoning_text"])
            )
            reset_iso_doc = {
                "pass": bool(iso_pass),
                "priming_page_answer": iso_page["answer_text"],
                "priming_page_injected": iso_page["mongrel_kv_injected"],
                "followup_no_memory_answer": iso_nomem["answer_text"],
                "followup_no_memory_reasoning": iso_nomem["reasoning_text"],
                "followup_no_memory_injected": iso_nomem["mongrel_kv_injected"],
                "leaked_fact": bool(
                    (fact_expected in iso_nomem["answer_text"])
                    or (fact_expected in iso_nomem["reasoning_text"])
                ),
            }

            # Safety Check 2: wrong-model & wrong-geometry HTTP 400 rejection + post-reject state check
            if not ran_negative_http400:
                ran_negative_http400 = True
                sys.stderr.write("[r5-probe:muse] running wrong-model and wrong-geometry HTTP 400 checks\n")
                wm_b64 = base64.b64encode(wrong_model_blob).decode("ascii")
                wg_b64 = base64.b64encode(wrong_geom_blob).decode("ascii")

                st_wm_put, doc_wm_put, _ = http_json_status_muse(
                    f"{base_url}/v1/mongrelkv/pages",
                    method="POST",
                    payload={"mongrel_kv_v2_b64": wm_b64},
                )
                st_wm_chat, doc_wm_chat, _ = http_json_status_muse(
                    f"{base_url}/v1/chat/completions",
                    method="POST",
                    payload={
                        "messages": [{"role": "user", "content": question_text}],
                        "temperature": 0.0,
                        "seed": seed,
                        "max_tokens": 16,
                        "reasoning_effort": "low",
                        "use_recall": False,
                        "mongrel_kv_v2_b64": wm_b64,
                        "mongrel_kv_pos_offset": 0,
                    },
                )
                st_wg_put, doc_wg_put, _ = http_json_status_muse(
                    f"{base_url}/v1/mongrelkv/pages",
                    method="POST",
                    payload={"mongrel_kv_v2_b64": wg_b64},
                )
                st_wg_chat, doc_wg_chat, _ = http_json_status_muse(
                    f"{base_url}/v1/chat/completions",
                    method="POST",
                    payload={
                        "messages": [{"role": "user", "content": question_text}],
                        "temperature": 0.0,
                        "seed": seed,
                        "max_tokens": 16,
                        "reasoning_effort": "low",
                        "use_recall": False,
                        "mongrel_kv_v2_b64": wg_b64,
                        "mongrel_kv_pos_offset": 0,
                    },
                )
                post_nomem = run_arm_turn("no_memory", fact_handle, decoy_handle)
                post_page = run_arm_turn("page", fact_handle, decoy_handle)
                neg_pass = (
                    st_wm_put == 400
                    and st_wm_chat == 400
                    and st_wg_put == 400
                    and st_wg_chat == 400
                    and (fact_expected not in post_nomem["answer_text"])
                    and post_nomem["mongrel_kv_injected"] is False
                    and post_page["mongrel_kv_injected"] is True
                )
                safety_results["wrong_model_and_geometry_http400"] = {
                    "pass": bool(neg_pass),
                    "wrong_model_gemma4_put_status": st_wm_put,
                    "wrong_model_gemma4_put_body": doc_wm_put,
                    "wrong_model_gemma4_chat_status": st_wm_chat,
                    "wrong_model_gemma4_chat_body": doc_wm_chat,
                    "wrong_geometry_scope8_put_status": st_wg_put,
                    "wrong_geometry_scope8_put_body": doc_wg_put,
                    "wrong_geometry_scope8_chat_status": st_wg_chat,
                    "wrong_geometry_scope8_chat_body": doc_wg_chat,
                    "post_rejection_no_memory_answer": post_nomem["answer_text"],
                    "post_rejection_no_memory_clean": bool(
                        (fact_expected not in post_nomem["answer_text"])
                        and not post_nomem["mongrel_kv_injected"]
                    ),
                    "post_rejection_valid_page_injected": post_page["mongrel_kv_injected"],
                    "post_rejection_valid_page_answer": post_page["answer_text"],
                }

            # Clean up handles
            http_json_status_muse(f"{base_url}/v1/mongrelkv/pages/{fact_handle}", method="DELETE")
            http_json_status_muse(f"{base_url}/v1/mongrelkv/pages/{decoy_handle}", method="DELETE")

            rss_mib, hwm_mib = read_rss_mib(srv_proc_m.pid) if srv_proc_m else (None, None)
            arm_summaries = {}
            for arm_name, items in by_arm.items():
                arm_summaries[arm_name] = {
                    "repeats": len(items),
                    "exact_match_pass": sum(1 for x in items if x["exact_match"]),
                    "exact_match_rate": round(
                        sum(1 for x in items if x["exact_match"]) / max(1, len(items)), 4
                    ),
                    "contains_fact_count": sum(1 for x in items if x["contains_fact"]),
                    "contains_decoy_count": sum(1 for x in items if x["contains_decoy"]),
                    "ttft_ms": summarize_vals([x["ttft_ms"] for x in items]),
                    "content_ttft_ms": summarize_vals([x["content_ttft_ms"] for x in items]),
                    "decode_ms": summarize_vals([x["decode_ms"] for x in items]),
                    "e2e_ms": summarize_vals([x["e2e_ms"] for x in items]),
                    "prompt_tokens": summarize_vals([x["prompt_tokens"] for x in items]),
                    "completion_tokens": summarize_vals([x["completion_tokens"] for x in items]),
                    "tg_tps": summarize_vals([x["tg_tps"] for x in items]),
                    "mkkv_dequant_ms": summarize_vals([x["mkkv_dequant_ms"] for x in items]),
                    "mkkv_inject_ms": summarize_vals([x["mkkv_inject_ms"] for x in items]),
                    "server_ttft_ms": summarize_vals([x["server_ttft_ms"] for x in items]),
                    "sample_answers": [x["answer_text"] for x in items],
                }

            quant_results[q_name] = {
                "quant": q_name,
                "quant_v2_id": QUANT_SPECS[q_name]["v2_id"],
                "fact_page": {
                    "n_tokens": cap_fact["n_tokens"],
                    "n_layers": cap_fact["n_layers"],
                    "page_bytes": cap_fact["blob_bytes"],
                    "capture_ms": cap_fact["capture_ms"],
                    "prefill_ms": cap_fact["prefill_ms"],
                    "encode_ms": cap_fact["encode_ms"],
                    "upload_ms": round(up_fact_ms, 3),
                },
                "decoy_page": {
                    "n_tokens": cap_decoy["n_tokens"],
                    "n_layers": cap_decoy["n_layers"],
                    "page_bytes": cap_decoy["blob_bytes"],
                    "capture_ms": cap_decoy["capture_ms"],
                    "prefill_ms": cap_decoy["prefill_ms"],
                    "encode_ms": cap_decoy["encode_ms"],
                    "upload_ms": round(up_decoy_ms, 3),
                },
                "rss_mib": rss_mib,
                "hwm_mib": hwm_mib,
                "arms": arm_summaries,
                "reset_isolation": reset_iso_doc,
                "raw_samples": raw_samples,
            }

        safety_results["reset_isolation_all_quants_pass"] = bool(
            quant_results and all(v["reset_isolation"]["pass"] for v in quant_results.values())
        )
    except Exception as exc:
        live_errors_m.append(str(exc))
    finally:
        if srv_proc_m is not None:
            stop_proc_muse(srv_proc_m, "tripi-server")
        if srv_stderr_f is not None:
            try:
                srv_stderr_f.close()
            except Exception:
                pass
        shutil.rmtree(tmp_dir_m, ignore_errors=True)

    all_safety_pass = bool(
        not live_errors_m
        and safety_results.get("reset_isolation_all_quants_pass") is True
        and (safety_results.get("wrong_model_and_geometry_http400") or {}).get("pass") is True
    )
    frozen_reads_pages = bool(
        not live_errors_m
        and quant_results
        and any(
            qdoc["arms"]["page"]["exact_match_pass"] == qdoc["arms"]["page"]["repeats"]
            and qdoc["arms"]["decoy_page"]["exact_match_pass"] == qdoc["arms"]["decoy_page"]["repeats"]
            for qdoc in quant_results.values()
        )
    )

    live_report = {
        "mode": "live_board",
        "family": "muse",
        "measured": bool(not live_errors_m and quant_results),
        "board_unsafe": board_unsafe_m,
        "status": "FAILED" if live_errors_m else "MEASURED",
        "provenance": collect_muse_provenance(),
        "server_health": health_doc_m,
        "geometry": geom_doc,
        "config": {
            "kv_type": kv_type,
            "threads": threads,
            "tmax": tmax_muse,
            "max_new": max_new_muse,
            "seed": seed,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "raw_prefix": raw_prefix,
            "capture_n_tokens_arg": capture_n_tokens,
            "repeats_per_arm": repeats,
            "quants": quants_muse,
            "cpu_only": True,
            "drafter": False,
            "npu_cache": False,
        },
        "prompts": {
            "fact_text": fact_text,
            "fact_expected": fact_expected,
            "decoy_text": decoy_text,
            "decoy_expected": decoy_expected,
            "question": question_text,
        },
        "schedule": schedule,
        "quants": quant_results,
        "safety_checks": safety_results,
        "summary": {
            "all_safety_checks_pass": all_safety_pass,
            "frozen_muse_reads_injected_pages": frozen_reads_pages,
        },
        "errors": live_errors_m,
    }

    out_dir = os.path.dirname(os.path.abspath(out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_out = out_json + ".tmp"
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(live_report, f, indent=2)
        f.write("\n")
    os.replace(tmp_out, out_json)
    sys.stdout.write(json.dumps(live_report, indent=2) + "\n")
    sys.exit(0 if (not live_errors_m and all_safety_pass) else 1)


if family == "muse":
    run_muse_probe()
own_lim = int(own_lim_s)
swa_stride = int(swa_stride_s)
nkv = int(nkv_s)
hd_swa = int(hd_swa_s)
hd_glob = int(hd_glob_s)
local_kv_ring = int(local_ring_s)
global_kv_ring = int(global_ring_s)
global_kv_window = int(global_win_s)
tmax = int(tmax_s)
max_body_bytes = int(max_body_mb_s) * 1024 * 1024
mkkv_cache_bytes = int(mkkv_cache_mb_s) * 1024 * 1024
blocks = max(1, min(16, int(blocks_s)))
aa_blocks = max(0, min(16, int(aa_blocks_s)))
warm_turns = max(1, min(16, int(warm_turns_s)))
tail_tokens = max(1, int(tail_tokens_s))
max_new = max(1, int(max_new_s))
concurrency = max(1, min(8, int(concurrency_s)))
qa_samples = max(6, int(qa_samples_s))
timeout_sec = max(5.0, float(timeout_s))
port = int(port_s)

SCOPE_SPECS = {
    "FULL_0_23": {
        "scope_id": 0,
        "layers": list(range(24)),
        "has_local": True,
        "is_complete_prefix": True,
    },
    "TOP_17_23": {
        "scope_id": 1,
        "layers": [17, 18, 19, 20, 21, 22, 23],
        "has_local": True,
        "is_complete_prefix": False,
    },
    "FA_5_11_17_23": {
        "scope_id": 4,
        "layers": [5, 11, 17, 23],
        "has_local": False,
        "is_complete_prefix": False,
    },
}


def parse_sweep():
    tokens = [int(x.strip()) for x in token_sweep_s.split(",") if x.strip()]
    quants = [x.strip().upper() for x in quant_sweep_s.split(",") if x.strip()]
    scopes = []
    for raw in scope_sweep_s.split(","):
        raw = raw.strip()
        if not raw:
            continue
        if "@" in raw:
            sname, off_s = raw.split("@", 1)
            sname = sname.strip().upper()
            off = int(off_s.strip())
        else:
            sname = raw.upper()
            off = 0
        if sname not in SCOPE_SPECS:
            raise ValueError(f"unsupported scope '{sname}' (expected FULL_0_23|TOP_17_23|FA_5_11_17_23)")
        if off < 0:
            raise ValueError(f"negative offset {off} for scope '{sname}'")
        scopes.append((sname, off))
    if not tokens or any(t <= 0 for t in tokens):
        raise ValueError(f"invalid --tokens '{token_sweep_s}'")
    if not quants or any(q not in QUANT_SPECS for q in quants):
        raise ValueError(f"invalid --quants '{quant_sweep_s}'")
    if not scopes:
        raise ValueError(f"invalid --scopes '{scope_sweep_s}'")
    return tokens, quants, scopes


try:
    token_sweep, quant_sweep, scope_sweep = parse_sweep()
except ValueError as exc:
    sys.stderr.write(f"[r5-probe] ERR {exc}\n")
    sys.exit(2)


def compute_mkkv_v2_blob_bytes(scope_name, quant_name, n_tokens, n_kv_heads, hd_s, hd_g):
    """Exact wire byte count matching csrc/tripi_mkkv.c expected_layer_lengths()."""
    spec = SCOPE_SPECS[scope_name]
    total = MKKV_HEADER_BYTES
    for lid in spec["layers"]:
        is_glob = lid in MKKV_GLOBAL_LAYERS
        hd = hd_g if is_glob else hd_s
        elems = n_tokens * n_kv_heads * hd
        total += MKKV_V2_DESC_BYTES + compute_v2_layer_payload_bytes(quant_name, elems)
    return total


def estimate_upload_json_bytes(blob_bytes):
    b64_len = ((blob_bytes + 2) // 3) * 4
    return b64_len + 512  # JSON wrapper + handle/doc_id/prefix_sha256 overhead


def classify_scope_mode(scope_name, pos_offset):
    """Strictly separate exact replacement from approximate partial-layer / nonzero-offset modes."""
    spec = SCOPE_SPECS[scope_name]
    if spec["is_complete_prefix"] and pos_offset == 0:
        return {
            "category": "exact_replacement",
            "approximate_retrieval": False,
            "missing_history_not_restored": False,
            "eligible_for_r6_auto_route": True,
            "semantics_note": (
                "Complete 24-layer prefix at pos_offset=0; exact equivalent replacement "
                "when rendered prompt prefix token SHA-256 matches page capture tokens."
            ),
        }
    if not spec["is_complete_prefix"] and pos_offset == 0:
        return {
            "category": "approximate_partial_layers",
            "approximate_retrieval": True,
            "missing_history_not_restored": True,
            "eligible_for_r6_auto_route": False,
            "semantics_note": (
                "Partial layer subset (layers 0..16 cleared to zero on injection); "
                "reported strictly as approximate retrieval and NEVER credited as restored history."
            ),
        }
    return {
        "category": "approximate_nonzero_offset",
        "approximate_retrieval": True,
        "missing_history_not_restored": True,
        "eligible_for_r6_auto_route": False,
        "semantics_note": (
            "Global-only layers rebased to pos_offset>0 via proportional RoPE; "
            "tripi_gemma4_inject_mkkv_v2 clears rows [0..pos_offset) and all local SWA rings, "
            "so earlier attention history is NOT restored and MUST NOT be credited as exact."
        ),
    }


def evaluate_cell_feasibility(scope_name, pos_offset, quant_name, n_tokens, geom):
    """Return list of explicit skip reasons matching csrc/tripi_gemma4.c & tripi_server.c."""
    spec = SCOPE_SPECS[scope_name]
    reasons = []

    # 1. Layer range & global/SWA layout check (csrc/tripi_gemma4.c lines 1978-1995 & 2114-2121)
    oob_layers = [lid for lid in spec["layers"] if lid >= geom["own_lim"]]
    if oob_layers:
        reasons.append(
            f"layer_out_of_range_for_own_lim: scope {scope_name} requires layers up to "
            f"{max(spec['layers'])}, exceeding runner own_lim={geom['own_lim']}"
        )
    layout_mismatch = []
    for lid in spec["layers"]:
        if lid < geom["own_lim"]:
            runner_is_glob = ((lid % geom["swa_stride"]) == (geom["swa_stride"] - 1))
            mkkv_is_glob = (lid in MKKV_GLOBAL_LAYERS)
            if runner_is_glob != mkkv_is_glob:
                layout_mismatch.append(lid)
    if layout_mismatch:
        reasons.append(
            f"global_layer_layout_mismatch: runner swa_stride={geom['swa_stride']} disagrees "
            f"with MKKV global layer map on layers {layout_mismatch[:6]}"
        )

    # 2. Nonzero offset forbidden on scopes with local SWA layers
    if pos_offset > 0 and spec["has_local"]:
        reasons.append(
            f"nonzero_offset_with_local_layers: pos_offset={pos_offset} unsupported on "
            f"{scope_name} containing local SWA layers"
        )

    # 3. Local SWA ring capacity (capture fails when n_tokens > local_kv_ring or ring wraps)
    if spec["has_local"] and n_tokens > geom["local_kv_ring"]:
        reasons.append(
            f"exceeds_local_kv_ring: n_tokens={n_tokens} > local_kv_ring={geom['local_kv_ring']} "
            f"(local SWA ring wraps on capture and overflows on inject)"
        )

    # 4. Global KV ring (strict <) and window (<=) and tmax (+ max_new)
    total_prompt = pos_offset + n_tokens + geom["tail_tokens"]
    if geom["global_kv_window"] > 0 and total_prompt > geom["global_kv_window"]:
        reasons.append(
            f"exceeds_global_kv_window: offset+page+tail={total_prompt} > "
            f"global_kv_window={geom['global_kv_window']}"
        )
    if total_prompt >= geom["global_kv_ring"]:
        reasons.append(
            f"exceeds_global_kv_ring: offset+page+tail={total_prompt} >= "
            f"global_kv_ring={geom['global_kv_ring']} (strict < required)"
        )
    if total_prompt + geom["max_new"] > geom["tmax"]:
        reasons.append(
            f"exceeds_tmax_with_gen_room: offset+page+tail+max_new={total_prompt + geom['max_new']} "
            f"> tmax={geom['tmax']}"
        )

    # 5. Wire blob, cache cap, and base64 HTTP upload body limits
    blob_bytes = compute_mkkv_v2_blob_bytes(
        scope_name, quant_name, n_tokens, geom["nkv"], geom["hd_swa"], geom["hd_glob"]
    )
    upload_bytes = estimate_upload_json_bytes(blob_bytes)
    if blob_bytes > MKKV_MAX_BLOB_BYTES:
        reasons.append(
            f"exceeds_mkkv_wire_cap: blob_bytes={blob_bytes} > TRIPI_MKKV_MAX_BLOB_BYTES={MKKV_MAX_BLOB_BYTES}"
        )
    if blob_bytes > geom["mkkv_cache_bytes"]:
        reasons.append(
            f"exceeds_mkkv_cache_cap: blob_bytes={blob_bytes} ({blob_bytes / (1024*1024):.2f} MiB) "
            f"> mkkv_cache_max_bytes={geom['mkkv_cache_bytes']} ({geom['mkkv_cache_bytes'] // (1024*1024)} MiB)"
        )
    if upload_bytes > geom["max_body_bytes"]:
        reasons.append(
            f"exceeds_upload_max_body: base64 JSON upload ~{upload_bytes / (1024*1024):.2f} MiB "
            f"> server --max-body-mb {geom['max_body_bytes'] // (1024*1024)} MiB"
        )

    return {
        "runnable": (len(reasons) == 0),
        "skip_reasons": reasons,
        "blob_bytes": blob_bytes,
        "upload_json_bytes": upload_bytes,
    }


def evaluate_r5_go_no_go(arm_a_cold, arm_b_cold, arm_a_warm, arm_b_warm, qa_a_pct, qa_b_pct,
                         is_exact_replacement, prefix_verified):
    """Pre-declared R5 go/no-go gate evaluator:
    Require >=15% lower median E2E OR >=25% lower TTFT vs Arm A AND <=1.0pp QA loss,
    INCLUDING warm repeated turns, strictly on verified exact-replacement cells."""
    if not is_exact_replacement:
        return {
            "eligible": False,
            "go": False,
            "reason": "approximate_retrieval_excluded_from_r6_gate",
        }
    if not prefix_verified:
        return {
            "eligible": False,
            "go": False,
            "reason": "rendered_prefix_token_equality_unverified",
        }

    def pct_reduction(base_v, cand_v):
        if base_v is None or cand_v is None or base_v <= 0.0:
            return None
        return round(((base_v - cand_v) / base_v) * 100.0, 3)

    cold_e2e_red = pct_reduction(arm_a_cold.get("e2e_med_ms"), arm_b_cold.get("e2e_med_ms"))
    cold_ttft_red = pct_reduction(arm_a_cold.get("ttft_med_ms"), arm_b_cold.get("ttft_med_ms"))
    warm_e2e_red = pct_reduction(arm_a_warm.get("e2e_med_ms"), arm_b_warm.get("e2e_med_ms"))
    warm_ttft_red = pct_reduction(arm_a_warm.get("ttft_med_ms"), arm_b_warm.get("ttft_med_ms"))
    qa_loss_pp = round(qa_a_pct - qa_b_pct, 3)

    cold_lat_ok = (
        (cold_e2e_red is not None and cold_e2e_red >= 15.0)
        or (cold_ttft_red is not None and cold_ttft_red >= 25.0)
    )
    warm_lat_ok = (
        (warm_e2e_red is not None and warm_e2e_red >= 15.0)
        or (warm_ttft_red is not None and warm_ttft_red >= 25.0)
    )
    qa_ok = (qa_loss_pp <= 1.0)
    go = bool(cold_lat_ok and warm_lat_ok and qa_ok)

    fail_reasons = []
    if not cold_lat_ok:
        fail_reasons.append("cold_turn1_latency_threshold_missed")
    if not warm_lat_ok:
        fail_reasons.append("warm_repeated_turn_latency_threshold_missed")
    if not qa_ok:
        fail_reasons.append(f"qa_loss_exceeded_1pp ({qa_loss_pp:.2f}pp)")

    return {
        "eligible": True,
        "go": go,
        "cold_e2e_reduction_pct": cold_e2e_red,
        "cold_ttft_reduction_pct": cold_ttft_red,
        "warm_e2e_reduction_pct": warm_e2e_red,
        "warm_ttft_reduction_pct": warm_ttft_red,
        "qa_arm_a_pct": round(qa_a_pct, 3),
        "qa_arm_b_pct": round(qa_b_pct, 3),
        "qa_loss_pp": qa_loss_pp,
        "cold_latency_pass": cold_lat_ok,
        "warm_latency_pass": warm_lat_ok,
        "qa_pass": qa_ok,
        "reason": "PASS_R5_GO_GATE" if go else ",".join(fail_reasons),
    }


def build_abba_schedule(n_aa, n_ab):
    sched = []
    for b in range(n_aa):
        sched.append({"phase": "aa_calibration", "block": b, "order": ["A", "A"]})
    for b in range(n_ab):
        order = ["B", "A", "A", "B"] if (b & 1) else ["A", "B", "B", "A"]
        sched.append({"phase": "ab_interleaved", "block": b, "order": order})
    return sched


def build_predeclared_workload_strata(total_samples):
    """Pre-declared Gemma-4 context strata & deterministic exact-match QA probes."""
    strata = [
        {
            "stratum_id": "exact_id_single_doc",
            "description": "Exact identifier and constant lookup from one dominant indexed document",
            "doc_id": "docs/r5_spec_alpha.md",
            "evidence_fact": "CANARY_ALPHA_PORT=47821, REBASE_QUORUM_TOKEN=QRM-9042-C11, THERMAL_LIMIT_MC=84500",
            "questions": [
                {"id": "q_alpha_1", "q": "What is CANARY_ALPHA_PORT? Reply with only the integer.", "expected": "47821"},
                {"id": "q_alpha_2", "q": "What is REBASE_QUORUM_TOKEN? Reply with only the token.", "expected": "QRM-9042-C11"},
                {"id": "q_alpha_3", "q": "What is THERMAL_LIMIT_MC? Reply with only the integer.", "expected": "84500"},
            ],
        },
        {
            "stratum_id": "code_symbol_single_doc",
            "description": "C11 function signature and invariant recall from one dominant source file",
            "doc_id": "csrc/r5_kernel_beta.c",
            "evidence_fact": "TRIPI_RING_GUARD_MAGIC=0x5A3C91E7, MAX_DOORBELL_DRAIN_MS=4000, HEAD_QUARANTINE_MS=5000",
            "questions": [
                {"id": "q_beta_1", "q": "What is TRIPI_RING_GUARD_MAGIC? Reply with only the hex literal.", "expected": "0x5A3C91E7"},
                {"id": "q_beta_2", "q": "What is MAX_DOORBELL_DRAIN_MS? Reply with only the integer.", "expected": "4000"},
                {"id": "q_beta_3", "q": "What is HEAD_QUARANTINE_MS? Reply with only the integer.", "expected": "5000"},
            ],
        },
        {
            "stratum_id": "warm_multiturn_followup",
            "description": "Repeated follow-up questions against the same dominant document testing split-prefix reuse vs resident MKKV",
            "doc_id": "docs/r5_ops_gamma.md",
            "evidence_fact": "CHECKPOINT_SLOTS=8, SINK_ANCHORS=64, DEFAULT_GLOBAL_WINDOW=2048",
            "questions": [
                {"id": "q_gamma_1", "q": "What is CHECKPOINT_SLOTS? Reply with only the integer.", "expected": "8"},
                {"id": "q_gamma_2", "q": "What is SINK_ANCHORS? Reply with only the integer.", "expected": "64"},
                {"id": "q_gamma_3", "q": "What is DEFAULT_GLOBAL_WINDOW? Reply with only the integer.", "expected": "2048"},
            ],
        },
    ]
    return {
        "predeclared_qa_sample_size": total_samples,
        "answer_budget_max_new": max_new,
        "decoding_policy": "deterministic_greedy_temp_0",
        "strata": strata,
    }


def collect_provenance():
    def cmd_out(cmd):
        try:
            p = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=5)
            if p.returncode == 0 and p.stdout.strip():
                return p.stdout.strip()
        except Exception:
            pass
        return "unknown"

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": f"{platform.system()} {platform.release()} {platform.machine()}",
        "git_rev": cmd_out(["git", "rev-parse", "--short", "HEAD"]),
        "dev_aipu": os.path.exists("/dev/aipu"),
        "dev_dri_renderD128": os.path.exists("/dev/dri/renderD128"),
        "server_bin_exists": os.path.isfile(server_bin) and os.access(server_bin, os.X_OK),
        "lib_engine_exists": os.path.isfile(lib_engine),
        "perf_mode_script_exists": os.path.isfile(os.path.join(root, "scripts", "perf_mode.sh")),
    }


active_geom = {
    "profile": model_profile,
    "own_lim": own_lim,
    "swa_stride": swa_stride,
    "nkv": nkv,
    "hd_swa": hd_swa,
    "hd_glob": hd_glob,
    "local_kv_ring": local_kv_ring,
    "global_kv_ring": global_kv_ring,
    "global_kv_window": global_kv_window,
    "tmax": tmax,
    "tail_tokens": tail_tokens,
    "max_new": max_new,
    "max_body_bytes": max_body_bytes,
    "mkkv_cache_bytes": mkkv_cache_bytes,
}

e2b_audit_geom = dict(active_geom)
e2b_audit_geom.update({"profile": "gemma4-e2b", "own_lim": 15, "swa_stride": 5, "nkv": 1})


def build_sweep_plan(geom):
    exact_cells = []
    approx_cells = []
    skipped_cells = []
    for n_tok in token_sweep:
        for q_name in quant_sweep:
            for s_name, pos_off in scope_sweep:
                cls = classify_scope_mode(s_name, pos_off)
                feas = evaluate_cell_feasibility(s_name, pos_off, q_name, n_tok, geom)
                cell = {
                    "cell_id": f"{s_name}@{pos_off}_{q_name}_{n_tok}t",
                    "scope": s_name,
                    "scope_id": SCOPE_SPECS[s_name]["scope_id"],
                    "pos_offset": pos_off,
                    "quant": q_name,
                    "quant_v2_id": QUANT_SPECS[q_name]["v2_id"],
                    "n_tokens": n_tok,
                    "tail_tokens": geom["tail_tokens"],
                    "max_new": geom["max_new"],
                    "blob_bytes": feas["blob_bytes"],
                    "upload_json_bytes": feas["upload_json_bytes"],
                    "classification": cls,
                    "runnable": feas["runnable"],
                    "skip_reasons": feas["skip_reasons"],
                    "measurements": None,
                }
                if not feas["runnable"]:
                    skipped_cells.append(cell)
                elif cls["category"] == "exact_replacement":
                    exact_cells.append(cell)
                else:
                    approx_cells.append(cell)
    return exact_cells, approx_cells, skipped_cells


exact_plan, approx_plan, skipped_plan = build_sweep_plan(active_geom)
e2b_exact, e2b_approx, e2b_skipped = build_sweep_plan(e2b_audit_geom)

TIMING_HIERARCHY_CONTRACT = {
    "no_double_counting_rules": [
        "inject_total_ms covers detach + reset + zero_clear + dequant_ms + dma_clean; dequant_ms is nested INSIDE inject_total_ms and never added to it.",
        "inject_other_ms = max(0, inject_total_ms - dequant_ms) separates non-dequant injection overhead.",
        "ttft_ms = client wall time from request send to first token; queue_wait_ms, inject_total_ms, and tail_prefill_ms are components inside ttft_ms, never summed on top of ttft_ms.",
        "e2e_ms = client wall time from request send to final token; decode_ms = max(0, e2e_ms - ttft_ms) covers post-T1 generation only.",
        "capture_ms and upload_ms are one-time setup costs amortized across N turns (amortized_setup_ms_per_turn = (capture_ms + upload_ms) / N) and reported BOTH separately and in amortized_e2e_ms.",
        "lost_checkpoint_benefit_ms and lost_batching_benefit_ms are comparative opportunity-cost deltas against Arm A, never added to measured raw wall time.",
    ],
    "recorded_fields": [
        "query_ms", "capture_ms", "upload_ms", "amortized_setup_ms_per_turn",
        "residency_hit_rate", "dequant_ms", "inject_other_ms", "inject_total_ms",
        "tail_prefill_ms", "queue_wait_ms", "ttft_ms", "decode_ms", "tg128_tps",
        "e2e_ms", "amortized_e2e_ms", "lost_checkpoint_benefit_ms",
        "lost_batching_benefit_ms", "rss_mib", "hwm_mib", "concurrency",
        "exact_match_qa", "prefix_token_equality_verified",
    ],
}

GO_NO_GO_CRITERIA = {
    "eligible_scope": "FULL_0_23@0 with verified rendered token-prefix SHA-256 equality",
    "excluded_from_promotion": ["TOP_17_23@0 (approximate partial layers)", "FA_5_11_17_23@offset>0 (approximate nonzero offset; earlier history cleared)"],
    "min_median_e2e_reduction_pct": 15.0,
    "min_median_ttft_reduction_pct": 25.0,
    "latency_combinator": "OR (must hold on BOTH cold Turn 1 AND warm repeated turns)",
    "max_qa_loss_pp": 1.0,
}

# Unit self-check of the R5 go/no-go gate evaluator (pure math check, NOT hardware results).
gate_self_checks = {
    "pass_case": evaluate_r5_go_no_go(
        {"e2e_med_ms": 1000.0, "ttft_med_ms": 400.0},
        {"e2e_med_ms": 800.0, "ttft_med_ms": 250.0},
        {"e2e_med_ms": 900.0, "ttft_med_ms": 360.0},
        {"e2e_med_ms": 740.0, "ttft_med_ms": 240.0},
        95.0, 94.5, True, True,
    ),
    "fail_warm_regression": evaluate_r5_go_no_go(
        {"e2e_med_ms": 1000.0, "ttft_med_ms": 400.0},
        {"e2e_med_ms": 750.0, "ttft_med_ms": 200.0},
        {"e2e_med_ms": 600.0, "ttft_med_ms": 180.0},
        {"e2e_med_ms": 620.0, "ttft_med_ms": 200.0},
        95.0, 95.0, True, True,
    ),
    "fail_qa_loss": evaluate_r5_go_no_go(
        {"e2e_med_ms": 1000.0, "ttft_med_ms": 400.0},
        {"e2e_med_ms": 700.0, "ttft_med_ms": 200.0},
        {"e2e_med_ms": 900.0, "ttft_med_ms": 350.0},
        {"e2e_med_ms": 680.0, "ttft_med_ms": 190.0},
        95.0, 92.0, True, True,
    ),
    "exclude_approximate": evaluate_r5_go_no_go(
        {"e2e_med_ms": 1000.0, "ttft_med_ms": 400.0},
        {"e2e_med_ms": 500.0, "ttft_med_ms": 100.0},
        {"e2e_med_ms": 900.0, "ttft_med_ms": 350.0},
        {"e2e_med_ms": 500.0, "ttft_med_ms": 100.0},
        95.0, 95.0, False, True,
    ),
}

gate_logic_ok = (
    gate_self_checks["pass_case"]["go"] is True
    and gate_self_checks["fail_warm_regression"]["go"] is False
    and gate_self_checks["fail_qa_loss"]["go"] is False
    and gate_self_checks["exclude_approximate"]["go"] is False
    and gate_self_checks["exclude_approximate"]["eligible"] is False
)

if dry_run:
    # NEVER write bench/mkkv_vs_text_probe.json or fabricate hardware measurements on --dry-run!
    all_approx_separated = all(
        c["classification"]["approximate_retrieval"] is True
        and c["classification"]["missing_history_not_restored"] is True
        and c["classification"]["eligible_for_r6_auto_route"] is False
        for c in approx_plan
    )
    all_exact_valid = all(
        c["scope"] == "FULL_0_23" and c["pos_offset"] == 0
        and c["classification"]["approximate_retrieval"] is False
        for c in exact_plan
    )
    report = {
        "mode": "dry_run",
        "measured": False,
        "wrote_output_file": False,
        "planned_live_out_json": out_json,
        "status": "PENDING_CIX_P1_BOARD_RUN",
        "provenance": collect_provenance(),
        "geometry": active_geom,
        "gemma4_e2b_geometry_audit": {
            "geometry": e2b_audit_geom,
            "runnable_exact_cells": len(e2b_exact),
            "runnable_approx_cells": len(e2b_approx),
            "skipped_cells": len(e2b_skipped),
            "note": (
                "Gemma-4 E2B (own_lim=15, swa_stride=5, global={4,9,14}) skips Bolt-42L scopes "
                "(FULL_0_23, TOP_17_23, FA_5_11_17_23) with explicit layer/layout reasons until "
                "run on a compatible own_lim=24 Gemma-4 bundle."
            ),
        },
        "arms": {
            "control": "no_recall (verifies external evidence is required)",
            "arm_a": "text_recall_warm_prefix (real split-prefix hits, same evidence & answer budget)",
            "arm_b": "resident_mkkv_plus_tail (resident handle + exact verified remaining tail only; no duplicate text)",
            "turns": {"cold_turn_1": True, "warm_repeated_turns": warm_turns},
            "prefix_equality_check": "rendered prompt token prefix SHA-256 must match captured page token prefix SHA-256",
        },
        "abba_schedule": build_abba_schedule(aa_blocks, blocks),
        "workload": build_predeclared_workload_strata(qa_samples),
        "timing_contract": TIMING_HIERARCHY_CONTRACT,
        "go_no_go_criteria": GO_NO_GO_CRITERIA,
        "go_no_go_verdict": "PENDING_CIX_P1_BOARD_RUN",
        "sweep_summary": {
            "total_cells": len(exact_plan) + len(approx_plan) + len(skipped_plan),
            "runnable_exact_replacement_cells": len(exact_plan),
            "runnable_approximate_retrieval_cells": len(approx_plan),
            "skipped_impossible_cells": len(skipped_plan),
        },
        "exact_replacement_plan": exact_plan,
        "approximate_retrieval_plan": approx_plan,
        "skipped_impossible_plan": skipped_plan,
        "gate_self_checks": gate_self_checks,
        "safety": {
            "graceful_signals_only": ["SIGTERM", "SIGINT"],
            "sigkill_forbidden": True,
            "perf_mode_trap": "EXIT INT TERM -> ./scripts/perf_mode.sh off",
            "aipu_devfreq_writes": False,
            "npu_capture_before_server_launch": True,
        },
        "pass": bool(gate_logic_ok and all_approx_separated and all_exact_valid and len(skipped_plan) > 0),
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    sys.exit(0 if report["pass"] else 1)


# ============================================================================
# Live CIX P1 Hardware Mode (NEVER fabricates numbers; graceful teardown only)
# ============================================================================

board_unsafe = False


def stop_proc_graceful(proc, label):
    """Graceful teardown ONLY: SIGTERM -> 15s grace -> SIGINT -> 10s grace -> mark board_unsafe."""
    global board_unsafe
    if proc is None or proc.poll() is not None:
        return True
    sys.stderr.write(f"[r5-probe] stopping {label} pid={proc.pid} via SIGTERM\n")
    proc.terminate()
    try:
        proc.wait(timeout=15.0)
        return True
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"[r5-probe] WARN {label} pid={proc.pid} alive after SIGTERM; sending SIGINT\n")
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10.0)
            return True
        except subprocess.TimeoutExpired:
            board_unsafe = True
            sys.stderr.write(
                f"[r5-probe] ERR BOARD_UNSAFE: {label} pid={proc.pid} hung past SIGTERM+SIGINT; "
                f"leaving live process untouched to protect PanVK/kernel and halting remaining tests\n"
            )
            return False


def run_safe_cmd(cmd, env_overrides=None):
    global board_unsafe
    if board_unsafe:
        raise RuntimeError("board_unsafe set; refusing to start additional hardware commands")
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        out_s, err_s = proc.communicate(timeout=timeout_sec)
        return proc.returncode, out_s, err_s
    except subprocess.TimeoutExpired:
        ok = stop_proc_graceful(proc, cmd[0])
        if not ok:
            raise RuntimeError(f"BOARD_UNSAFE: hung pid={proc.pid}")
        raise RuntimeError(f"subprocess timed out gracefully: {' '.join(cmd[:3])}")


def http_json(url, method="GET", payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
        elapsed_ms = (time.monotonic() - t0) * 1e3
        return resp.status, json.loads(raw), elapsed_ms


def http_chat_stream(base_url, payload):
    """Stream SSE chat completion and measure client TTFT, decode, and E2E without double counting."""
    body = dict(payload)
    body["stream"] = True
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_ms = None
    text_parts = []
    final_stats = {}
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            chunk_s = line[5:].strip()
            if chunk_s == "[DONE]":
                break
            try:
                ev = json.loads(chunk_s)
            except Exception:
                continue
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if ttft_ms is None:
                        ttft_ms = (time.monotonic() - t0) * 1e3
                    text_parts.append(content)
            if "tripi_stats" in ev and isinstance(ev["tripi_stats"], dict):
                final_stats = ev["tripi_stats"]
            if "usage" in ev and isinstance(ev["usage"], dict):
                usage = ev["usage"]
    e2e_ms = (time.monotonic() - t0) * 1e3
    if ttft_ms is None:
        ttft_ms = e2e_ms
    decode_ms = max(0.0, e2e_ms - ttft_ms)
    gen_toks = int(usage.get("completion_tokens", 0) or 0)
    tg_tps = ((gen_toks - 1) * 1000.0 / decode_ms) if (gen_toks > 1 and decode_ms > 1e-3) else None
    return {
        "text": "".join(text_parts).strip(),
        "ttft_ms": round(ttft_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "decoded_tokens": gen_toks,
        "tg_tps": round(tg_tps, 3) if tg_tps is not None else None,
        "tripi_stats": final_stats,
        "usage": usage,
    }


def read_proc_rss_mib(pid):
    try:
        rss_kb = hwm_kb = None
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    rss_kb = int(ln.split()[1])
                elif ln.startswith("VmHWM:"):
                    hwm_kb = int(ln.split()[1])
        return (
            round(rss_kb / 1024.0, 2) if rss_kb is not None else None,
            round(hwm_kb / 1024.0, 2) if hwm_kb is not None else None,
        )
    except OSError:
        return None, None


def capture_mkkv_page(scope_id, quant_v2_id, n_tokens, prefix_text, out_blob_path):
    """Capture a real MKKV v2 page via --capture-helper (backed by tripi_gemma4_capture_mkkv_v2).
    Returns (blob_bytes, prefix_token_ids, rendered_prefix_token_ids, capture_ms) or raises RuntimeError."""
    if not capture_helper or not os.path.isfile(capture_helper):
        raise RuntimeError(
            "Live capture requires --capture-helper invoking tripi_gemma4_capture_mkkv_v2 "
            "(no synthetic/mock pages are ever fabricated in live mode)."
        )
    cmd = [
        capture_helper,
        "--model", model_path,
        "--npu-cache", npu_cache,
        "--scope-id", str(scope_id),
        "--quant-v2", str(quant_v2_id),
        "--n-tokens", str(n_tokens),
        "--prefix-text", prefix_text,
        "--out", out_blob_path,
    ]
    t0 = time.monotonic()
    rc, out_s, err_s = run_safe_cmd(cmd)
    cap_ms = (time.monotonic() - t0) * 1e3
    if rc != 0 or not os.path.isfile(out_blob_path):
        raise RuntimeError(f"capture helper failed rc={rc}: {err_s.strip()[-240:]}")
    meta = json.loads(out_s) if out_s.strip().startswith("{") else {}
    with open(out_blob_path, "rb") as f:
        blob = f.read()
    toks = meta.get("prefix_tokens") or []
    rendered_toks = meta.get("rendered_prefix_tokens")
    return blob, toks, rendered_toks, round(meta.get("capture_ms", cap_ms), 3)


def sha256_token_prefix(tokens):
    """Matches tripi_mkkv_compute_token_prefix_sha256() in csrc/tripi_mkkv_cache.c."""
    h = hashlib.sha256()
    h.update(b"tripi.mkkv.token_prefix.v1\x00")
    h.update(struct.pack("<Q", len(tokens)))
    for tid in tokens:
        h.update(struct.pack("<i", int(tid)))
    return h.hexdigest()


def summarize_samples(vals):
    if not vals:
        return {"median": None, "min": None, "max": None, "iqr": None, "n": 0}
    sv = sorted(vals)
    q1 = sv[len(sv) // 4]
    q3 = sv[(3 * len(sv)) // 4]
    return {
        "median": round(statistics.median(sv), 3),
        "min": round(sv[0], 3),
        "max": round(sv[-1], 3),
        "iqr": round(q3 - q1, 3),
        "n": len(sv),
    }


srv_proc = None
srv_stderr_file = None
srv_stderr_path = None
tmp_dir = tempfile.mkdtemp(prefix="tripi_r5_probe_")
live_errors = []
exact_results = []
approx_results = []
control_runs = []
live_skipped = list(skipped_plan)
precaptured = {}
precaptured_errors = {}

try:
    workload = build_predeclared_workload_strata(qa_samples)
    strata = workload["strata"]
    st0 = strata[0]

    base_url = server_url.rstrip("/")
    if not base_url:
        if not (os.path.isfile(server_bin) and os.access(server_bin, os.X_OK)):
            raise RuntimeError(f"missing executable tripi-server at {server_bin}")
        if not model_path or not os.path.isfile(model_path):
            raise RuntimeError("live mode requires --model <gemma4.gguf> or --server-url <url>")
        if not npu_cache or not os.path.isdir(npu_cache):
            raise RuntimeError("live mode requires --npu-cache <tnpu_dir> for Gemma-4")

        # Phase 1 (before tripi-server launch): pre-capture all planned MKKV blobs while
        # /dev/aipu CMA is completely free so tripi-capture-mkkv and tripi-server never
        # contend for Zhouyi V3 NPU SLOT_ALLOC simultaneously.
        pre_exact_plan, pre_approx_plan, _ = build_sweep_plan(active_geom)
        pre_cells = pre_exact_plan + pre_approx_plan
        if pre_cells:
            sys.stderr.write(
                f"[r5-probe] pre-capturing {len(pre_cells)} planned cell(s) before launching "
                f"tripi-server so /dev/aipu CMA stays uncontended\n"
            )
            for cell in pre_cells:
                if board_unsafe:
                    break
                cap_key = (cell["scope_id"], cell["quant_v2_id"], cell["n_tokens"])
                if cap_key in precaptured or cap_key in precaptured_errors:
                    continue
                blob_path = os.path.join(
                    tmp_dir,
                    f"precapture_s{cell['scope_id']}_q{cell['quant_v2_id']}_n{cell['n_tokens']}.mkkv",
                )
                try:
                    blob, cap_toks, rendered_toks, capture_ms = capture_mkkv_page(
                        cell["scope_id"], cell["quant_v2_id"], cell["n_tokens"],
                        st0["evidence_fact"], blob_path,
                    )
                    precaptured[cap_key] = {
                        "blob_path": blob_path,
                        "blob_bytes": len(blob),
                        "cap_toks": cap_toks,
                        "rendered_toks": rendered_toks,
                        "capture_ms": capture_ms,
                    }
                    del blob
                except Exception as cap_exc:
                    precaptured_errors[cap_key] = str(cap_exc)

        if board_unsafe:
            raise RuntimeError("board_unsafe set during MKKV pre-capture; refusing to launch tripi-server")

        # Phase 2: all capture helpers have exited and released /dev/aipu; now launch tripi-server.
        eff_recall = recall_dir or os.path.join(tmp_dir, "recall_db")
        srv_cmd = [
            server_bin, "-m", model_path, "--npu-cache", npu_cache,
            "--recall-dir", eff_recall, "--recall-auto",
            "--tmax", str(tmax), "--max-body-mb", str(max_body_bytes // (1024 * 1024)),
            "--host", "127.0.0.1", "--port", str(port),
        ]
        if drafter_path and os.path.isfile(drafter_path):
            srv_cmd += ["--drafter", drafter_path]
        srv_stderr_path = os.path.join(tmp_dir, "tripi_server.stderr.log")
        srv_stderr_file = open(srv_stderr_path, "w", encoding="utf-8")
        srv_proc = subprocess.Popen(srv_cmd, stdout=subprocess.DEVNULL, stderr=srv_stderr_file, text=True)
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + min(120.0, timeout_sec)
        ready = False
        while time.monotonic() < deadline:
            if srv_proc.poll() is not None:
                err_tail = ""
                try:
                    srv_stderr_file.flush()
                    with open(srv_stderr_path, "r", encoding="utf-8", errors="replace") as ef:
                        err_tail = ef.read().strip()[-240:]
                except Exception:
                    pass
                detail = f": {err_tail}" if err_tail else ""
                raise RuntimeError(f"tripi-server exited early rc={srv_proc.returncode}{detail}")
            try:
                st, hdoc, _ = http_json(f"{base_url}/health")
                if st == 200 and hdoc.get("status") == "ok":
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("tripi-server did not become healthy before timeout")

    # Query live server geometry to cross-check skip rules
    _, health_doc, _ = http_json(f"{base_url}/health")
    live_geom = dict(active_geom)
    if health_doc.get("global_kv_ring"):
        live_geom["global_kv_ring"] = int(health_doc["global_kv_ring"])
    if health_doc.get("global_kv_window"):
        live_geom["global_kv_window"] = int(health_doc["global_kv_window"])
    if health_doc.get("tmax"):
        live_geom["tmax"] = int(health_doc["tmax"])

    live_exact_plan, live_approx_plan, live_skipped = build_sweep_plan(live_geom)

    # Ingest all strata docs into server recall store once
    for st_item in strata:
        http_json(
            f"{base_url}/v1/recall/ingest",
            method="POST",
            payload={"doc_id": st_item["doc_id"], "text": st_item["evidence_fact"]},
        )

    # Control: no-recall check across strata questions
    for st_item in strata:
        for q_item in st_item["questions"]:
            res = http_chat_stream(base_url, {
                "messages": [
                    {"role": "system", "content": "Answer strictly from context. If unknown, output UNKNOWN."},
                    {"role": "user", "content": q_item["q"]},
                ],
                "temperature": 0.0,
                "max_tokens": max_new,
                "use_recall": False,
            })
            em = (q_item["expected"] in res["text"])
            control_runs.append({
                "stratum": st_item["stratum_id"],
                "qid": q_item["id"],
                "exact_match": em,
                "ttft_ms": res["ttft_ms"],
                "e2e_ms": res["e2e_ms"],
            })

    # Execute runnable cells (exact and approximate reported strictly separately)
    for cell in live_exact_plan + live_approx_plan:
        if board_unsafe:
            break
        cap_key = (cell["scope_id"], cell["quant_v2_id"], cell["n_tokens"])
        if cap_key in precaptured:
            entry = precaptured[cap_key]
            with open(entry["blob_path"], "rb") as bf:
                blob = bf.read()
            cap_toks = entry["cap_toks"]
            rendered_toks = entry["rendered_toks"]
            capture_ms = entry["capture_ms"]
        elif cap_key in precaptured_errors:
            skipped_c = dict(cell)
            skipped_c["runnable"] = False
            skipped_c["skip_reasons"] = list(cell["skip_reasons"]) + [
                f"capture_failed: {precaptured_errors[cap_key]}"
            ]
            live_skipped.append(skipped_c)
            continue
        elif srv_proc is None:
            # External --server-url mode: capture on demand when harness does not own tripi-server.
            blob_path = os.path.join(tmp_dir, f"{cell['cell_id']}.mkkv")
            try:
                blob, cap_toks, rendered_toks, capture_ms = capture_mkkv_page(
                    cell["scope_id"], cell["quant_v2_id"], cell["n_tokens"],
                    st0["evidence_fact"], blob_path,
                )
            except Exception as cap_exc:
                skipped_c = dict(cell)
                skipped_c["runnable"] = False
                skipped_c["skip_reasons"] = list(cell["skip_reasons"]) + [f"capture_failed: {cap_exc}"]
                live_skipped.append(skipped_c)
                continue
        else:
            skipped_c = dict(cell)
            skipped_c["runnable"] = False
            skipped_c["skip_reasons"] = list(cell["skip_reasons"]) + [
                "capture_skipped_server_active_npu_guard: cell not in initial pre-capture plan before server launch"
            ]
            live_skipped.append(skipped_c)
            continue

        # Upload once and measure residency amortization
        b64_blob = base64.b64encode(blob).decode("ascii")
        up_status, up_doc, upload_ms = http_json(
            f"{base_url}/v1/mongrelkv/pages",
            method="POST",
            payload={"mongrel_kv_v2_b64": b64_blob},
        )
        page_handle = up_doc.get("page_handle", "")
        if up_status != 200 or not page_handle:
            skipped_c = dict(cell)
            skipped_c["runnable"] = False
            skipped_c["skip_reasons"] = list(cell["skip_reasons"]) + [f"upload_failed_status_{up_status}"]
            live_skipped.append(skipped_c)
            continue

        prefix_sha_cap = sha256_token_prefix(cap_toks) if cap_toks else None
        prefix_sha_rendered = (
            sha256_token_prefix(rendered_toks[:len(cap_toks)])
            if (cap_toks and rendered_toks and len(rendered_toks) >= len(cap_toks))
            else None
        )
        prefix_verified = bool(
            cell["classification"]["category"] == "exact_replacement"
            and prefix_sha_cap is not None
            and prefix_sha_rendered is not None
            and prefix_sha_cap == prefix_sha_rendered
            and len(cap_toks) == cell["n_tokens"]
        )

        abba = build_abba_schedule(aa_blocks, blocks)
        aa_diffs = []
        arm_a_cold_e2e, arm_a_cold_ttft = [], []
        arm_b_cold_e2e, arm_b_cold_ttft = [], []
        arm_a_warm_e2e, arm_a_warm_ttft = [], []
        arm_b_warm_e2e, arm_b_warm_ttft = [], []
        arm_a_tg, arm_b_tg, arm_b_decode = [], [], []
        deq_samples, inj_samples, inj_other_samples, q_samples = [], [], [], []
        tail_pf_samples, queue_samples = [], []
        arm_a_prefix_hits = arm_a_warm_total = 0
        qa_a_pass = qa_a_tot = qa_b_pass = qa_b_tot = 0
        residency_hits = residency_total = 0

        def run_one_turn(arm_id, q_item):
            if arm_id == "A":
                return http_chat_stream(base_url, {
                    "messages": [
                        {"role": "system", "content": "Answer accurately using retrieved context."},
                        {"role": "user", "content": q_item["q"]},
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_new,
                    "use_recall": True,
                })
            return http_chat_stream(base_url, {
                "messages": [{"role": "user", "content": q_item["q"]}],
                "temperature": 0.0,
                "max_tokens": max_new,
                "use_recall": False,
                "mongrel_kv_page_handle": page_handle,
                "mongrel_kv_pos_offset": cell["pos_offset"],
            })

        def run_with_concurrency(arm_id, q_item):
            if concurrency <= 1:
                return [run_one_turn(arm_id, q_item)]
            results_c = [None] * concurrency
            errs_c = []

            def worker(idx):
                try:
                    results_c[idx] = run_one_turn(arm_id, q_item)
                except Exception as exc_w:
                    errs_c.append(exc_w)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            if errs_c:
                raise errs_c[0]
            return results_c

        for blk in abba:
            if blk["phase"] == "aa_calibration":
                q0 = st0["questions"][0]
                r1 = run_one_turn("A", q0)
                r2 = run_one_turn("A", q0)
                denom = max(1e-6, (r1["e2e_ms"] + r2["e2e_ms"]) * 0.5)
                aa_diffs.append(abs(r1["e2e_ms"] - r2["e2e_ms"]) * 100.0 / denom)
                continue
            for arm in blk["order"]:
                for turn_idx in range(1 + warm_turns):
                    q_item = st0["questions"][turn_idx % len(st0["questions"])]
                    batch_res = run_with_concurrency(arm, q_item)
                    for res in batch_res:
                        ts = res["tripi_stats"]
                        if arm == "A":
                            qa_a_tot += 1
                            if q_item["expected"] in res["text"]:
                                qa_a_pass += 1
                            rec_st = ts.get("recall") or {}
                            if "query_ms" in rec_st:
                                q_samples.append(float(rec_st["query_ms"]))
                            if res["tg_tps"] is not None:
                                arm_a_tg.append(res["tg_tps"])
                            if turn_idx == 0:
                                arm_a_cold_e2e.append(res["e2e_ms"])
                                arm_a_cold_ttft.append(res["ttft_ms"])
                            else:
                                arm_a_warm_total += 1
                                if ts.get("prefix_hit") or (ts.get("cached_tokens", 0) or 0) > 0:
                                    arm_a_prefix_hits += 1
                                arm_a_warm_e2e.append(res["e2e_ms"])
                                arm_a_warm_ttft.append(res["ttft_ms"])
                        else:
                            residency_total += 1
                            qa_b_tot += 1
                            if q_item["expected"] in res["text"]:
                                qa_b_pass += 1
                            if res["tg_tps"] is not None:
                                arm_b_tg.append(res["tg_tps"])
                            arm_b_decode.append(res["decode_ms"])
                            if ts.get("mongrel_kv_injected"):
                                residency_hits += 1
                                deq = float(ts.get("mkkv_dequant_ms", 0.0))
                                inj = float(ts.get("mkkv_inject_ms", 0.0))
                                deq_samples.append(deq)
                                inj_samples.append(inj)
                                inj_other_samples.append(max(0.0, inj - deq))
                                if "prefill_ms" in ts:
                                    tail_pf_samples.append(float(ts["prefill_ms"]))
                                if "queue_wait_ms" in ts:
                                    queue_samples.append(float(ts["queue_wait_ms"]))
                            if turn_idx == 0:
                                arm_b_cold_e2e.append(res["e2e_ms"])
                                arm_b_cold_ttft.append(res["ttft_ms"])
                            else:
                                arm_b_warm_e2e.append(res["e2e_ms"])
                                arm_b_warm_ttft.append(res["ttft_ms"])

        # Clean up handle after cell
        try:
            http_json(f"{base_url}/v1/mongrelkv/pages/{page_handle}", method="DELETE")
        except Exception:
            pass

        rss_mib, hwm_mib = read_proc_rss_mib(srv_proc.pid) if srv_proc else (None, None)
        qa_a_pct = (100.0 * qa_a_pass / qa_a_tot) if qa_a_tot else 0.0
        qa_b_pct = (100.0 * qa_b_pass / qa_b_tot) if qa_b_tot else 0.0
        total_b_turns = max(1, residency_total)
        amort_setup_ms = (capture_ms + upload_ms) / total_b_turns

        a_cold_e2e_s = summarize_samples(arm_a_cold_e2e)
        a_cold_ttft_s = summarize_samples(arm_a_cold_ttft)
        b_cold_e2e_s = summarize_samples(arm_b_cold_e2e)
        b_cold_ttft_s = summarize_samples(arm_b_cold_ttft)
        a_warm_e2e_s = summarize_samples(arm_a_warm_e2e)
        a_warm_ttft_s = summarize_samples(arm_a_warm_ttft)
        b_warm_e2e_s = summarize_samples(arm_b_warm_e2e)
        b_warm_ttft_s = summarize_samples(arm_b_warm_ttft)

        a_cold_sum = {"e2e_med_ms": a_cold_e2e_s["median"], "ttft_med_ms": a_cold_ttft_s["median"],
                      "e2e_iqr_ms": a_cold_e2e_s["iqr"], "ttft_iqr_ms": a_cold_ttft_s["iqr"]}
        b_cold_sum = {"e2e_med_ms": b_cold_e2e_s["median"], "ttft_med_ms": b_cold_ttft_s["median"],
                      "e2e_iqr_ms": b_cold_e2e_s["iqr"], "ttft_iqr_ms": b_cold_ttft_s["iqr"]}
        a_warm_sum = {"e2e_med_ms": a_warm_e2e_s["median"], "ttft_med_ms": a_warm_ttft_s["median"],
                      "e2e_iqr_ms": a_warm_e2e_s["iqr"], "ttft_iqr_ms": a_warm_ttft_s["iqr"],
                      "split_prefix_hit_rate": round(arm_a_prefix_hits / max(1, arm_a_warm_total), 4)}
        b_warm_sum = {"e2e_med_ms": b_warm_e2e_s["median"], "ttft_med_ms": b_warm_ttft_s["median"],
                      "e2e_iqr_ms": b_warm_e2e_s["iqr"], "ttft_iqr_ms": b_warm_ttft_s["iqr"],
                      "amortized_e2e_med_ms": round(b_warm_e2e_s["median"] + amort_setup_ms, 3)
                      if b_warm_e2e_s["median"] is not None else None}

        lost_ckpt_ms = (
            round(max(0.0, a_cold_ttft_s["median"] - a_warm_ttft_s["median"]), 3)
            if (a_cold_ttft_s["median"] is not None and a_warm_ttft_s["median"] is not None)
            else None
        )
        lost_batch_ms = (
            round(max(0.0, b_warm_e2e_s["median"] - a_warm_e2e_s["median"]), 3)
            if (concurrency > 1 and b_warm_e2e_s["median"] is not None and a_warm_e2e_s["median"] is not None)
            else 0.0
        )

        gate = evaluate_r5_go_no_go(
            a_cold_sum, b_cold_sum, a_warm_sum, b_warm_sum,
            qa_a_pct, qa_b_pct,
            cell["classification"]["category"] == "exact_replacement",
            prefix_verified,
        )

        rec = dict(cell)
        rec["measurements"] = {
            "aa_noise_med_pct": round(statistics.median(aa_diffs), 3) if aa_diffs else None,
            "capture_ms": capture_ms,
            "upload_ms": round(upload_ms, 3),
            "amortized_setup_ms_per_turn": round(amort_setup_ms, 3),
            "residency_hit_rate": round(residency_hits / total_b_turns, 4),
            "query_med_ms": round(statistics.median(q_samples), 3) if q_samples else None,
            "dequant_med_ms": round(statistics.median(deq_samples), 3) if deq_samples else None,
            "inject_other_med_ms": round(statistics.median(inj_other_samples), 3) if inj_other_samples else None,
            "inject_total_med_ms": round(statistics.median(inj_samples), 3) if inj_samples else None,
            "tail_prefill_med_ms": round(statistics.median(tail_pf_samples), 3) if tail_pf_samples else None,
            "queue_wait_med_ms": round(statistics.median(queue_samples), 3) if queue_samples else None,
            "decode_med_ms": round(statistics.median(arm_b_decode), 3) if arm_b_decode else None,
            "arm_a_tg128_med_tps": round(statistics.median(arm_a_tg), 3) if arm_a_tg else None,
            "arm_b_tg128_med_tps": round(statistics.median(arm_b_tg), 3) if arm_b_tg else None,
            "lost_checkpoint_benefit_ms": lost_ckpt_ms,
            "lost_batching_benefit_ms": lost_batch_ms,
            "arm_a_cold": a_cold_sum,
            "arm_b_cold": b_cold_sum,
            "arm_a_warm": a_warm_sum,
            "arm_b_warm": b_warm_sum,
            "exact_match_qa": {
                "arm_a_pass": qa_a_pass, "arm_a_total": qa_a_tot, "arm_a_pct": round(qa_a_pct, 2),
                "arm_b_pass": qa_b_pass, "arm_b_total": qa_b_tot, "arm_b_pct": round(qa_b_pct, 2),
            },
            "prefix_token_equality_verified": prefix_verified,
            "prefix_sha256_captured": prefix_sha_cap,
            "prefix_sha256_rendered": prefix_sha_rendered,
            "rss_mib": rss_mib,
            "hwm_mib": hwm_mib,
            "concurrency": concurrency,
            "go_no_go": gate,
        }
        if cell["classification"]["category"] == "exact_replacement":
            exact_results.append(rec)
        else:
            approx_results.append(rec)

except Exception as exc:
    live_errors.append(str(exc))
finally:
    if srv_proc is not None:
        stop_proc_graceful(srv_proc, "tripi-server")
    if srv_stderr_file is not None:
        try:
            srv_stderr_file.close()
        except Exception:
            pass
    shutil.rmtree(tmp_dir, ignore_errors=True)

winning_exact = [r["cell_id"] for r in exact_results if r["measurements"]["go_no_go"].get("go")]
verdict = (
    "FAILED_BOARD_RUN" if live_errors else
    ("GO_PROMOTE_WINNING_EXACT_CONFIGS" if winning_exact else "NO_GO_RETAIN_MANUAL_ONLY")
)

live_report = {
    "mode": "live_board",
    "measured": (len(live_errors) == 0 and (len(exact_results) + len(approx_results)) > 0),
    "board_unsafe": board_unsafe,
    "status": "FAILED" if live_errors else "MEASURED",
    "provenance": collect_provenance(),
    "geometry": active_geom,
    "timing_contract": TIMING_HIERARCHY_CONTRACT,
    "go_no_go_criteria": GO_NO_GO_CRITERIA,
    "go_no_go_verdict": verdict,
    "winning_exact_configs": winning_exact,
    "control_no_recall": {
        "samples": len(control_runs),
        "exact_match_pass": sum(1 for r in control_runs if r["exact_match"]),
        "runs": control_runs,
    },
    "exact_replacement_results": exact_results,
    "approximate_retrieval_results": approx_results,
    "skipped_impossible_cells": live_skipped,
    "errors": live_errors,
}

out_dir = os.path.dirname(os.path.abspath(out_json))
if out_dir:
    os.makedirs(out_dir, exist_ok=True)
tmp_out = out_json + ".tmp"
with open(tmp_out, "w", encoding="utf-8") as f:
    json.dump(live_report, f, indent=2)
    f.write("\n")
os.replace(tmp_out, out_json)
sys.stdout.write(json.dumps(live_report, indent=2) + "\n")
sys.exit(0 if not live_errors else 1)
PYEOF
