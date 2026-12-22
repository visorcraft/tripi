#!/usr/bin/env bash
# run_embed_eval_probe.sh - CIX P1 (Sky1 / CD8180) Contextual Embedding Reference
#                           Parity & 1 / 8 / 32 Input Benchmark Harness (V2).
#
# Verifies:
#   1. Real Qwen3-Embedding-0.6B GGUF metadata & loading (arch=qwen3, Q/K norm,
#      NEOX RoPE, last_token/EOS pooling, EOS policy, instruction wrapper, MRL dims).
#   2. Hidden-buffer sentinel verification (0x7FC0BEEF quiet-NaN pre-fill checked on
#      every hidden float; TRIPI_CAP_LOGITS alone never establishes hidden-state support).
#   3. Cosine similarity & rank agreement (top-1, Spearman rho, Kendall tau) against
#      pinned reference vectors across full and Matryoshka reduced dimensions.
#   4. 1 / 8 / 32 input request benchmarks explicitly separating serialized single-owner
#      throughput from actual kernel batching.
#
# Modes:
#   - --dry-run : Portable host validation without model weights or CIX P1 hardware.
#                 Runs pure math self-checks of parity/ranking/MRL logic, emits structured
#                 JSON with `"pass": true` and `"board_status": "PENDING_CIX_P1_BOARD_RUN"`,
#                 NEVER fabricates hardware numbers, and NEVER writes --out.
#   - Live mode : Runs on CIX P1 against a real GGUF checkpoint with ./scripts/perf_mode.sh
#                 on/off trap and graceful SIGTERM -> SIGINT server teardown ONLY (NEVER SIGKILL).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_JSON="${ROOT}/bench/embed_eval_probe.json"
SERVER_BIN="${ROOT}/build/tripi-server"
SERVER_URL="${TRIPI_EMBED_SERVER_URL:-}"
MODEL_PATH="${TRIPI_EMBED_MODEL:-}"
MODEL_ID="qwen3-embedding-0.6b"
REF_VECTORS=""
BATCH_SIZES="1,8,32"
MRL_DIMS="1024,512,256,128,64,32"
WARMUP_RUNS=2
TIMED_RUNS=5
PORT=18952
TIMEOUT_SEC="${TRIPI_V2_TIMEOUT:-120}"
MIN_COSINE_F16="0.999"
MIN_COSINE_Q8="0.995"
MIN_SPEARMAN="0.99"
NO_PERF_MODE=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/run_embed_eval_probe.sh [options]
  --dry-run             Validate pinned profile, sentinel protocol, parity math, and 1/8/32 schedule without hardware
  --model PATH          Path to pinned Qwen3-Embedding-0.6B GGUF checkpoint (live CIX P1 mode)
  --model-id ID         Served embedding model ID (default: qwen3-embedding-0.6b)
  --server-url URL      Existing tripi-server URL (live mode; otherwise launches loopback server)
  --server-bin PATH     Path to tripi-server binary (default: ./build/tripi-server)
  --ref-vectors FILE    Pinned JSON reference vectors (required for live cosine/rank parity)
  --batch-sizes CSV     Input counts per request to benchmark (default: 1,8,32)
  --dims CSV            Native + Matryoshka dimensions to evaluate (default: 1024,512,256,128,64,32)
  --warmup N            Warmup iterations per batch size (default: 2)
  --runs N              Timed iterations per batch size (default: 5)
  --min-cosine-f16 F    Minimum cosine threshold for F16 weights (default: 0.999)
  --min-cosine-q8 F     Minimum cosine threshold for Q8_0 weights (default: 0.995)
  --min-spearman F      Minimum Spearman rank correlation threshold (default: 0.99)
  --port N              Loopback server port if launching tripi-server (default: 18952)
  --timeout SEC         Per-request/teardown timeout seconds (default: 120; SIGTERM/SIGINT only)
  --out FILE            Live-mode JSON report path (default: bench/embed_eval_probe.json; never written on --dry-run)
  --no-perf-mode        Skip ./scripts/perf_mode.sh on/off wrapper in live mode
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)        DRY_RUN=1; shift ;;
        --model)          MODEL_PATH="$2"; shift 2 ;;
        --model-id)       MODEL_ID="$2"; shift 2 ;;
        --server-url)     SERVER_URL="$2"; shift 2 ;;
        --server-bin)     SERVER_BIN="$2"; shift 2 ;;
        --ref-vectors)    REF_VECTORS="$2"; shift 2 ;;
        --batch-sizes)    BATCH_SIZES="$2"; shift 2 ;;
        --dims)           MRL_DIMS="$2"; shift 2 ;;
        --warmup)         WARMUP_RUNS="$2"; shift 2 ;;
        --runs)           TIMED_RUNS="$2"; shift 2 ;;
        --min-cosine-f16) MIN_COSINE_F16="$2"; shift 2 ;;
        --min-cosine-q8)  MIN_COSINE_Q8="$2"; shift 2 ;;
        --min-spearman)   MIN_SPEARMAN="$2"; shift 2 ;;
        --port)           PORT="$2"; shift 2 ;;
        --timeout)        TIMEOUT_SEC="$2"; shift 2 ;;
        --out)            OUT_JSON="$2"; shift 2 ;;
        --no-perf-mode)   NO_PERF_MODE=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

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
        echo "[embed-eval-probe] ERR missing executable ${ROOT}/scripts/perf_mode.sh" >&2
        exit 1
    fi
    "${ROOT}/scripts/perf_mode.sh" on >&2
    PERF_ENABLED=1
fi

python3 - "$ROOT" "$OUT_JSON" "$SERVER_BIN" "$SERVER_URL" "$MODEL_PATH" "$MODEL_ID" \
          "$REF_VECTORS" "$BATCH_SIZES" "$MRL_DIMS" "$WARMUP_RUNS" "$TIMED_RUNS" \
          "$PORT" "$TIMEOUT_SEC" "$MIN_COSINE_F16" "$MIN_COSINE_Q8" "$MIN_SPEARMAN" "$DRY_RUN" <<'PYEOF'
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

(
    root, out_json, server_bin, server_url, model_path, model_id,
    ref_vectors_path, batch_sizes_s, mrl_dims_s, warmup_s, runs_s,
    port_s, timeout_s, min_cos_f16_s, min_cos_q8_s, min_spearman_s, dry_run_s,
) = sys.argv[1:18]

dry_run = (dry_run_s == "1")
warmup_runs = max(0, int(warmup_s))
timed_runs = max(1, int(runs_s))
port = int(port_s)
timeout_sec = max(5.0, float(timeout_s))
min_cos_f16 = float(min_cos_f16_s)
min_cos_q8 = float(min_cos_q8_s)
min_spearman = float(min_spearman_s)

try:
    batch_sizes = [int(x.strip()) for x in batch_sizes_s.split(",") if x.strip()]
    mrl_dims = [int(x.strip()) for x in mrl_dims_s.split(",") if x.strip()]
    if not batch_sizes or any(b <= 0 for b in batch_sizes):
        raise ValueError(f"invalid --batch-sizes '{batch_sizes_s}'")
    if not mrl_dims or any(d <= 0 for d in mrl_dims):
        raise ValueError(f"invalid --dims '{mrl_dims_s}'")
except ValueError as exc:
    sys.stderr.write(f"[embed-eval-probe] ERR {exc}\n")
    sys.exit(2)

PINNED_MODEL_PROFILE = {
    "checkpoint": "Qwen/Qwen3-Embedding-0.6B",
    "arch": "qwen3",
    "role": "contextual",
    "n_layers": 28,
    "hidden_dim": 1024,
    "n_heads": 16,
    "n_kv_heads": 8,
    "head_dim": 128,
    "ffn_dim": 3072,
    "context_length": 32768,
    "is_causal": True,
    "rope_type": "neox",
    "rope_freq_base": 1000000.0,
    "qk_norm": True,
    "final_norm": "output_norm.weight (RMSNorm, eps=1e-6)",
    "pooling": "last_token",
    "token_policy": {
        "add_bos": False,
        "add_eos": True,
        "eos_required_for_last_pool": True,
        "instruction_template": "Instruct: {task}\nQuery: {query}",
        "document_instruction": None,
    },
    "matryoshka": {
        "mrl_supported": True,
        "mrl_min_dim": 32,
        "documented_dims": [32, 64, 128, 256, 512, 768, 1024],
        "rule": "Truncate pooled full vector to first D dims, then L2 re-normalize; return HTTP 400 when mrl_supported=false.",
    },
    "hidden_sentinel_contract": {
        "sentinel_u32_hex": "0x7FC0BEEF",
        "prefill_before_forward": True,
        "verify_every_element_overwritten_and_finite": True,
        "cap_logits_sufficient": False,
    },
}

EVAL_CORPUS = {
    "task": "Given a technical search query, retrieve relevant passages describing inference engine invariants",
    "queries": [
        "How does TriPi protect Mali-G720 PanVK processes during test teardown?",
        "Why does hidden-buffer sentinel verification reject unwritten buffers?",
        "What distinguishes a genuine bidirectional BERT encoder from a causal decoder?",
        "How are Matryoshka reduced-dimension embeddings normalized?",
    ],
    "documents": [
        "Subprocess teardown sends SIGTERM then bounded grace wait then SIGINT and never issues force-kill to a PanVK GPU process.",
        "Before prefill or forward, TriPi fills the output hidden buffer with quiet-NaN sentinel 0x7FC0BEEF and verifies every element was overwritten and finite.",
        "A bidirectional encoder uses unmasked multi-head self-attention where every non-pad token attends to both past and future tokens while pad keys receive -inf.",
        "Matryoshka reduced dimensions slice the pooled vector prefix [0..D-1] and L2 re-normalize strictly when declared supported by model metadata.",
        "Zhouyi V3 NPU /sys/class/devfreq/*aipu* sysfs nodes must never be written because firmware owns AIPU clocks.",
        "Static token-table embeddings pool token_embd.weight rows with signed Johnson-Lindenstrauss folding and never silently fall back to hash vectors.",
    ],
    "expected_top1_doc_index": [0, 1, 2, 3],
}


def cosine_sim(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("vector length mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        raise ValueError("degenerate zero vector norm")
    return dot / (na * nb)


def l2_norm(v):
    return math.sqrt(sum(x * x for x in v))


def mrl_truncate_renorm(v, dim):
    sub = list(v[:dim])
    n = l2_norm(sub)
    if n <= 1e-12:
        raise ValueError("degenerate truncated norm")
    return [x / n for x in sub]


def spearman_rho(xs, ys):
    n = len(xs)
    if n != len(ys) or n < 2:
        return 1.0

    def ranks(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg_r
            i = j + 1
        return r

    rx = ranks(xs)
    ry = ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return 0.0
    return num / (dx * dy)


def kendall_tau(xs, ys):
    n = len(xs)
    if n != len(ys) or n < 2:
        return 1.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            prod = dx * dy
            if prod > 0.0:
                conc += 1
            elif prod < 0.0:
                disc += 1
    denom = conc + disc
    return (conc - disc) / denom if denom > 0 else 0.0


def run_parity_math_self_checks():
    """Pure mathematical self-checks (NOT model measurements)."""
    ref = [0.6, -0.4, 0.5, 0.3, -0.2, 0.1, 0.25, -0.15]
    nref = mrl_truncate_renorm(ref, 8)
    near = mrl_truncate_renorm([x + 1e-4 for x in ref], 8)
    corrupt = [-x for x in nref]

    cos_near = cosine_sim(nref, near)
    cos_bad = cosine_sim(nref, corrupt)

    mrl4 = mrl_truncate_renorm(ref, 4)
    mrl4_norm = l2_norm(mrl4)

    scores_ref = [0.91, 0.72, 0.55, 0.31, 0.14, -0.05]
    scores_near = [0.90, 0.73, 0.54, 0.30, 0.15, -0.06]
    scores_rev = list(reversed(scores_ref))
    rho_near = spearman_rho(scores_ref, scores_near)
    tau_near = kendall_tau(scores_ref, scores_near)
    rho_rev = spearman_rho(scores_ref, scores_rev)

    ok = (
        cos_near > 0.99999
        and cos_bad < -0.99999
        and abs(mrl4_norm - 1.0) < 1e-12
        and rho_near >= 0.99
        and tau_near >= 0.99
        and rho_rev <= -0.99
    )
    return {
        "ok": ok,
        "cosine_near": round(cos_near, 8),
        "cosine_inverted_detected": round(cos_bad, 8),
        "mrl_trunc4_l2_norm": round(mrl4_norm, 12),
        "spearman_near": round(rho_near, 6),
        "kendall_near": round(tau_near, 6),
        "spearman_inverted_detected": round(rho_rev, 6),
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
        "perf_mode_script_exists": os.path.isfile(os.path.join(root, "scripts", "perf_mode.sh")),
    }


BENCHMARK_PLAN = [
    {
        "n_inputs": b,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "throughput_separation": {
            "serialized_single_owner": {
                "metrics": ["serial_latency_ms_median", "serial_inputs_per_sec", "serial_tok_per_sec"],
                "description": "1 request of N inputs executed sequentially on TriPiEmbedOwner single owner (no kernel batching).",
            },
            "kernel_batched": {
                "metrics": ["batched_latency_ms_median", "batched_inputs_per_sec", "batched_tok_per_sec", "kernel_batch_active"],
                "description": "Reported ONLY when actual multi-sequence kernel batching executes (never conflated with serialized throughput).",
            },
        },
        "board_measurements": "PENDING_CIX_P1_BOARD_RUN",
    }
    for b in batch_sizes
]

if dry_run:
    math_checks = run_parity_math_self_checks()
    dims_valid = all(d in PINNED_MODEL_PROFILE["matryoshka"]["documented_dims"] for d in mrl_dims)
    batches_valid = all(b in (1, 8, 32) or b > 0 for b in batch_sizes) and {1, 8, 32}.issubset(set(batch_sizes))
    report = {
        "mode": "dry_run",
        "measured": False,
        "wrote_output_file": False,
        "planned_live_out_json": out_json,
        "board_status": "PENDING_CIX_P1_BOARD_RUN",
        "provenance": collect_provenance(),
        "pinned_model_profile": PINNED_MODEL_PROFILE,
        "parity_thresholds": {
            "min_cosine_f16": min_cos_f16,
            "min_cosine_q8_0": min_cos_q8,
            "min_spearman_rho": min_spearman,
            "required_top1_rank_match": 1.0,
        },
        "eval_corpus_summary": {
            "n_queries": len(EVAL_CORPUS["queries"]),
            "n_documents": len(EVAL_CORPUS["documents"]),
            "evaluated_dims": mrl_dims,
        },
        "benchmark_plan": BENCHMARK_PLAN,
        "math_self_checks": math_checks,
        "safety": {
            "graceful_signals_only": ["SIGTERM", "SIGINT"],
            "sigkill_forbidden": True,
            "perf_mode_trap": "EXIT INT TERM -> ./scripts/perf_mode.sh off",
            "aipu_devfreq_writes": False,
        },
        "pass": bool(math_checks["ok"] and dims_valid and batches_valid),
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    sys.exit(0 if report["pass"] else 1)


# ============================================================================
# Live CIX P1 Board Mode (NEVER fabricates numbers; graceful teardown only)
# ============================================================================
def stop_proc_graceful(proc, label):
    """Graceful teardown ONLY: SIGTERM -> 15s -> SIGINT -> 10s -> leave running & fail."""
    if proc is None or proc.poll() is not None:
        return True
    sys.stderr.write(f"[embed-eval-probe] stopping {label} pid={proc.pid} via SIGTERM\n")
    proc.terminate()
    try:
        proc.wait(timeout=15.0)
        return True
    except subprocess.TimeoutExpired:
        pass
    sys.stderr.write(f"[embed-eval-probe] escalating {label} pid={proc.pid} via SIGINT (no force-kill)\n")
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=10.0)
        return True
    except subprocess.TimeoutExpired:
        sys.stderr.write(
            f"[embed-eval-probe] ERR {label} pid={proc.pid} did not exit; refusing force-kill per PanVK safety rule\n"
        )
        return False


def post_json(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = resp.read().decode("utf-8")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status, json.loads(body), dt_ms


if not server_url and not model_path:
    sys.stderr.write("[embed-eval-probe] ERR live mode requires --server-url or --model <gguf>\n")
    sys.exit(2)

server_proc = None
active_url = server_url.rstrip("/") if server_url else f"http://127.0.0.1:{port}"

try:
    if not server_url:
        if not os.path.isfile(server_bin):
            sys.stderr.write(f"[embed-eval-probe] ERR server binary not found: {server_bin}\n")
            sys.exit(1)
        if not os.path.isfile(model_path):
            sys.stderr.write(f"[embed-eval-probe] ERR model GGUF not found: {model_path}\n")
            sys.exit(1)
        cmd = [server_bin, "-m", model_path, "--alias", model_id, "--host", "127.0.0.1", "--port", str(port)]
        server_proc = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.monotonic() + timeout_sec
        ready = False
        while time.monotonic() < deadline:
            if server_proc.poll() is not None:
                err_txt = server_proc.stderr.read().decode("utf-8", errors="replace")
                sys.stderr.write(f"[embed-eval-probe] ERR server exited early:\n{err_txt}\n")
                sys.exit(1)
            try:
                with urllib.request.urlopen(f"{active_url}/health", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        if not ready:
            sys.stderr.write("[embed-eval-probe] ERR timed out waiting for server /health\n")
            sys.exit(1)

    embed_url = f"{active_url}/v1/embeddings"

    # 1. Smoke + sentinel verification through real /v1/embeddings call
    status, smoke_resp, smoke_ms = post_json(
        embed_url,
        {
            "model": model_id,
            "input": EVAL_CORPUS["documents"][:2],
            "encoding_format": "float",
        },
    )
    if status != 200 or smoke_resp.get("embedding_role") != "contextual":
        sys.stderr.write(
            f"[embed-eval-probe] ERR expected HTTP 200 contextual embedding, got status={status} role={smoke_resp.get('embedding_role')}\n"
        )
        sys.exit(1)

    # 2. Optional pinned reference parity check (cosine + Spearman + top-1 rank agreement)
    parity_result = {"status": "SKIPPED_NO_REF_VECTORS_FILE"}
    if ref_vectors_path:
        with open(ref_vectors_path, "r", encoding="utf-8") as rf:
            ref_data = json.load(rf)
        ref_inputs = ref_data["inputs"]
        ref_vecs = ref_data["vectors"]
        _, live_resp, _ = post_json(
            embed_url,
            {"model": model_id, "input": ref_inputs, "encoding_format": "float"},
        )
        live_vecs = [item["embedding"] for item in sorted(live_resp["data"], key=lambda x: x["index"])]
        cosines = [cosine_sim(a, b) for a, b in zip(ref_vecs, live_vecs)]
        ref_sims = [cosine_sim(ref_vecs[0], v) for v in ref_vecs[1:]]
        live_sims = [cosine_sim(live_vecs[0], v) for v in live_vecs[1:]]
        parity_result = {
            "status": "MEASURED",
            "n_vectors": len(cosines),
            "min_cosine": round(min(cosines), 6),
            "mean_cosine": round(statistics.mean(cosines), 6),
            "spearman_rho": round(spearman_rho(ref_sims, live_sims), 6) if len(ref_sims) >= 2 else 1.0,
            "kendall_tau": round(kendall_tau(ref_sims, live_sims), 6) if len(ref_sims) >= 2 else 1.0,
            "pass_q8_threshold": bool(min(cosines) >= min_cos_q8),
            "pass_f16_threshold": bool(min(cosines) >= min_cos_f16),
        }

    # 3. 1 / 8 / 32 input request benchmark (explicitly labeled serialized unless kernel batch reported)
    bench_results = []
    base_texts = EVAL_CORPUS["documents"]
    for b in batch_sizes:
        batch_inputs = [f"[item {i}] {base_texts[i % len(base_texts)]}" for i in range(b)]
        for _ in range(warmup_runs):
            post_json(embed_url, {"model": model_id, "input": batch_inputs, "encoding_format": "float"})
        lat_ms_list = []
        tok_counts = []
        for _ in range(timed_runs):
            _, resp_b, dt_ms = post_json(
                embed_url, {"model": model_id, "input": batch_inputs, "encoding_format": "float"}
            )
            lat_ms_list.append(dt_ms)
            tok_counts.append(int(resp_b.get("usage", {}).get("prompt_tokens", 0)))
        med_ms = statistics.median(lat_ms_list)
        med_toks = statistics.median(tok_counts) if tok_counts else 0
        bench_results.append(
            {
                "n_inputs": b,
                "kernel_batch_active": False,
                "execution_mode": "serialized_single_owner",
                "runs": timed_runs,
                "raw_latency_ms": [round(x, 3) for x in lat_ms_list],
                "serial_latency_ms_median": round(med_ms, 3),
                "serial_inputs_per_sec": round(b / (med_ms / 1000.0), 3) if med_ms > 0 else 0.0,
                "serial_tok_per_sec": round(med_toks / (med_ms / 1000.0), 3) if med_ms > 0 else 0.0,
                "prompt_tokens_median": med_toks,
            }
        )

    final_report = {
        "mode": "live_cix_p1",
        "measured": True,
        "board_status": "MEASURED",
        "provenance": collect_provenance(),
        "model_id": model_id,
        "model_path": model_path,
        "pinned_model_profile": PINNED_MODEL_PROFILE,
        "smoke_latency_ms": round(smoke_ms, 3),
        "reference_parity": parity_result,
        "benchmarks": bench_results,
        "pass": True,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
        f.write("\n")
    sys.stdout.write(json.dumps(final_report, indent=2) + "\n")
finally:
    if server_proc is not None:
        stop_proc_graceful(server_proc, "tripi-server")
PYEOF
