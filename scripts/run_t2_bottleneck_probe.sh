#!/usr/bin/env bash
# run_t2_bottleneck_probe.sh - CIX P1 (Sky1 / CD8180) Paired ABBA/BAAB Single-Stream
#                              Bottleneck Profiling & Tuning Harness (T2).
#
# Profiles three matched single-stream (B=1) model classes across plain and best
# verified speculative paths:
#   1. Dense model        (default: smolswarm-9b-cpu-plain / smolswarm-9b-cpu-spec)
#   2. Resident MoE model (default: qwen4-35b-rco-cpu-plain / qwen4-35b-rco-cpu-spec)
#   3. Accelerated model  (default: gemma4-fast-accel-plain / gemma4-fast-accel-spec)
#
# Computes:
#   - Phase costs in ms per prompt token and ms per committed output token
#   - Memory-bandwidth traffic in bytes per committed token & effective LPDDR5 GB/s
#   - Placement idle-wait attribution (NPU exposed wait share & device imbalance)
#   - Prior failed-experiment audit (from bench/iterations.jsonl) before proposing trials
#
# Supports:
#   - --dry-run (portable x86_64/ARM64 validation; zero fabricated hardware numbers;
#     never writes bench/t2_bottleneck_probe.json)
#   - Live CIX P1 board mode with ./scripts/perf_mode.sh on + strict EXIT/INT/TERM
#     trap restoring ./scripts/perf_mode.sh off, zero AIPU devfreq writes, and graceful
#     SIGTERM -> SIGINT timeout teardown only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_JSON="${ROOT}/bench/t2_bottleneck_probe.json"
BENCH_BIN="${ROOT}/build/tripi-bench"
DENSE_PLAIN="smolswarm-9b-cpu-plain"
DENSE_SPEC="smolswarm-9b-cpu-spec"
MOE_PLAIN="qwen4-35b-rco-cpu-plain"
MOE_SPEC="qwen4-35b-rco-cpu-spec"
ACCEL_PLAIN="gemma4-fast-accel-plain"
ACCEL_SPEC="gemma4-fast-accel-spec"
PROMPT_LEN=512
MAX_TOKENS=128
BLOCKS=2
AA_BLOCKS=3
RUNS=3
SUITE="all"
ENV_A=""
ENV_B=""
TIMEOUT_SEC="${TRIPI_T2_TIMEOUT:-600}"
LPDDR5_CEIL_GBPS="${TRIPI_T2_BW_CEIL_GBPS:-76.0}"
NO_PERF_MODE=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/run_t2_bottleneck_probe.sh [options]
  --dry-run                Validate schedule, attribution math, and prior-failure checks without hardware
  --out FILE               Live-mode JSON output path (default: bench/t2_bottleneck_probe.json)
  --bench-bin PATH         Path to tripi-bench binary (default: ./build/tripi-bench)
  --dense-plain ID         Dense B=1 plain target (default: smolswarm-9b-cpu-plain)
  --dense-spec ID          Dense B=1 spec target  (default: smolswarm-9b-cpu-spec)
  --moe-plain ID           Resident MoE plain target (default: qwen4-35b-rco-cpu-plain)
  --moe-spec ID            Resident MoE spec target  (default: qwen4-35b-rco-cpu-spec)
  --accel-plain ID         Accelerated plain target (default: gemma4-fast-accel-plain)
  --accel-spec ID          Accelerated spec target  (default: gemma4-fast-accel-spec)
  --prompt-len N           Fixed uncached prompt tokens (default: 512)
  --max-tokens N           Fixed output token cap (default: 128)
  --blocks N               ABBA/BAAB interleaved paired blocks (default: 2)
  --aa-blocks N            A/A noise calibration blocks (default: 3)
  --runs N                 Warm runs per child invocation (default: 3)
  --suite NAME             Subset: all | dense | moe | accel (default: all)
  --env-a KV_CSV           Control environment overrides for paired ABBA Arm A
  --env-b KV_CSV           Candidate environment overrides for paired ABBA Arm B
  --bw-ceil-gbps VAL       Practical LPDDR5 streaming ceiling in GB/s (default: 76.0)
  --timeout SEC            Per-subprocess timeout seconds (default: 600, SIGTERM/SIGINT only)
  --no-perf-mode           Skip ./scripts/perf_mode.sh on/off wrapper in live mode
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)      DRY_RUN=1; shift ;;
        --out)          OUT_JSON="$2"; shift 2 ;;
        --bench-bin)    BENCH_BIN="$2"; shift 2 ;;
        --dense-plain)  DENSE_PLAIN="$2"; shift 2 ;;
        --dense-spec)   DENSE_SPEC="$2"; shift 2 ;;
        --moe-plain)    MOE_PLAIN="$2"; shift 2 ;;
        --moe-spec)     MOE_SPEC="$2"; shift 2 ;;
        --accel-plain)  ACCEL_PLAIN="$2"; shift 2 ;;
        --accel-spec)   ACCEL_SPEC="$2"; shift 2 ;;
        --prompt-len)   PROMPT_LEN="$2"; shift 2 ;;
        --max-tokens)   MAX_TOKENS="$2"; shift 2 ;;
        --blocks)       BLOCKS="$2"; shift 2 ;;
        --aa-blocks)    AA_BLOCKS="$2"; shift 2 ;;
        --runs)         RUNS="$2"; shift 2 ;;
        --suite)        SUITE="$2"; shift 2 ;;
        --env-a)        ENV_A="$2"; shift 2 ;;
        --env-b)        ENV_B="$2"; shift 2 ;;
        --bw-ceil-gbps) LPDDR5_CEIL_GBPS="$2"; shift 2 ;;
        --timeout)      TIMEOUT_SEC="$2"; shift 2 ;;
        --no-perf-mode) NO_PERF_MODE=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$SUITE" in
    all|dense|moe|accel) ;;
    *) echo "Invalid --suite '$SUITE' (expected all|dense|moe|accel)" >&2; exit 2 ;;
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
        echo "[t2-probe] ERR missing executable ${ROOT}/scripts/perf_mode.sh" >&2
        exit 1
    fi
    "${ROOT}/scripts/perf_mode.sh" on >&2
    PERF_ENABLED=1
fi

python3 - "$ROOT" "$OUT_JSON" "$BENCH_BIN" \
          "$DENSE_PLAIN" "$DENSE_SPEC" "$MOE_PLAIN" "$MOE_SPEC" "$ACCEL_PLAIN" "$ACCEL_SPEC" \
          "$PROMPT_LEN" "$MAX_TOKENS" "$BLOCKS" "$AA_BLOCKS" "$RUNS" \
          "$SUITE" "$ENV_A" "$ENV_B" "$LPDDR5_CEIL_GBPS" "$TIMEOUT_SEC" "$DRY_RUN" <<'PYEOF'
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import time

if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

(
    root, out_json, bench_bin,
    dense_plain, dense_spec, moe_plain, moe_spec, accel_plain, accel_spec,
    prompt_len_s, max_tokens_s, blocks_s, aa_blocks_s, runs_s,
    suite, env_a, env_b, bw_ceil_s, timeout_s, dry_run_s,
) = sys.argv[1:21]

dry_run = (dry_run_s == "1")
prompt_len = int(prompt_len_s)
max_tokens = int(max_tokens_s)
blocks = max(1, min(16, int(blocks_s)))
aa_blocks = max(0, min(16, int(aa_blocks_s)))
runs = max(1, min(16, int(runs_s)))
bw_ceil_gbps = float(bw_ceil_s)
timeout_sec = max(5.0, float(timeout_s))

if prompt_len <= 0 or max_tokens <= 0 or bw_ceil_gbps <= 0.0:
    sys.stderr.write("[t2-probe] ERR prompt_len, max_tokens, and bw_ceil_gbps must be positive\n")
    sys.exit(2)

# Audited earlier failed experiments from bench/iterations.jsonl (check before repeating).
PRIOR_FAILED_EXPERIMENTS = [
    {
        "iter": 6,
        "experiment": "Add 4x Cortex-A520 (11-thread pool) to decode GEMM",
        "observed_result": "Verify regressed -36% (80.3 -> 131.3 ms) from A520 straggling + L3/DRAM contention",
        "prerequisite_to_retry": "Only revisit with dynamic work-stealing and isolated cache lines for memory-light compute",
    },
    {
        "iter": 18,
        "experiment": "Move Gemma-4 FP16-KV attention from Zhouyi V3 NPU to 7x Cortex-A720 NEON",
        "observed_result": "CPU compute alone 9.62 ms + ~3.5 ms sync (~13.1 ms) lost to NPU FMAE/FMAO (9.99-10.51 ms)",
        "prerequisite_to_retry": "Only revisit when KV context exceeds NPU LSRAM tiling efficiency or NPU is otherwise saturated",
    },
    {
        "iter": 19,
        "experiment": "GeGLU down_proj 64-elem block magnitude sparsity (thresh=0.15)",
        "observed_result": "Only 2.3% blocks skipped; branch overhead regressed verify +0.6..3.1 ms and diverged outputs",
        "prerequisite_to_retry": "Requires activation-trained structured sparsity (>40% zero blocks) rather than post-hoc PTQ thresholding",
    },
    {
        "iter": 28,
        "experiment": "4-bit Q4_g64 MTP drafter head (256-dim 262K vocab)",
        "observed_result": "Draft dropped 9.2 -> 5.2 ms, but -18..21% acceptance reduced net committed tok/s",
        "prerequisite_to_retry": "Requires QAT or higher-precision top-vocabulary hot rows to protect draft acceptance",
    },
    {
        "iter": 34,
        "experiment": "Shift Gemma-4 q4t down_proj NPU split from 12 -> 24 waves",
        "observed_result": "Added +6.66 ms NPU wait for K=12288 2nd wave vs -2.64 ms CPU savings (net +4 ms loss)",
        "prerequisite_to_retry": "Requires a fused 1-wave NPU down_proj kernel or smaller K geometry",
    },
    {
        "iter": 48,
        "experiment": "PTQ 2.125 bpw ternary on bottom-5 Gemma-4 gu layers",
        "observed_result": "NPU kernel fast, but KL 0.151 -> 0.233 cut prose acceptance (43.77 -> 36.01 tok/s)",
        "prerequisite_to_retry": "Requires calibrated QAT/V6 ternary weights passing declared KL/Top-1 quality gate",
    },
    {
        "iter": 50,
        "experiment": "Dual even/odd int32 accumulators in Q4_g128 NEON kernel",
        "observed_result": "Increased NEON register spills (24 -> 32), regressing M=4 (0.491 -> 0.656 ms) and M=8",
        "prerequisite_to_retry": "Already superseded by single-nibble sb=0..3 kernel (iter 51); do not reintroduce extra live accs",
    },
]


def build_abba_schedule(n_aa, n_ab):
    sched = []
    for b in range(n_aa):
        sched.append({"phase": "aa_calibration", "block": b, "order": ["A", "A"]})
    for b in range(n_ab):
        order = ["B", "A", "A", "B"] if (b & 1) else ["A", "B", "B", "A"]
        sched.append({"phase": "ab_interleaved", "block": b, "order": order})
    return sched


def compute_bottleneck_attribution(doc, bw_ceiling_gbps):
    """Derive phase ms/tok, bytes/committed-token, effective LPDDR5 BW, and idle-wait share
    strictly from real measured tripi-bench fields (never fabricating missing values)."""
    prompt_toks = max(1, int(doc.get("prompt_tokens") or prompt_len))
    tg_toks = max(1, int(doc.get("tg_tokens") or max_tokens))
    n_runs = max(1, int(doc.get("runs") or runs))
    ttft_ms = float(doc.get("ttft_med_ms") or 0.0)
    pp_tps = float(doc.get("pp_med_tps") or 0.0)
    tg_tps = float(doc.get("tg_med_tps") or 0.0)

    prefill_ms_per_tok = (1000.0 / pp_tps) if pp_tps > 0.0 else ((ttft_ms / prompt_toks) if ttft_ms > 0.0 else None)
    decode_ms_per_tok = (1000.0 / tg_tps) if tg_tps > 0.0 else None

    est_mb_per_tok = doc.get("est_mb_per_tok")
    if est_mb_per_tok is None:
        est_mb_per_tok = doc.get("logical_mb_per_tok")
    bytes_per_committed_tok = (float(est_mb_per_tok) * 1048576.0) if est_mb_per_tok is not None else None
    eff_bw_gbps = ((float(est_mb_per_tok) * tg_tps) / 1024.0) if (est_mb_per_tok is not None and tg_tps > 0.0) else None
    bw_util_pct = ((eff_bw_gbps / bw_ceiling_gbps) * 100.0) if (eff_bw_gbps is not None and bw_ceiling_gbps > 0.0) else None

    npu_wait_ms_total = float(doc.get("npu_exposed_wait_ms") or 0.0)
    npu_exec_ms_total = float(doc.get("npu_exec_ms") or 0.0)
    total_committed_est = float(n_runs * tg_toks)
    npu_wait_ms_per_tok = (npu_wait_ms_total / total_committed_est) if (doc.get("has_npu") and total_committed_est > 0.0) else 0.0
    npu_wait_share_pct = (
        (npu_wait_ms_per_tok / decode_ms_per_tok) * 100.0
        if (decode_ms_per_tok and decode_ms_per_tok > 0.0 and npu_wait_ms_per_tok > 0.0)
        else 0.0
    )

    # Optional phase breakdown if exported by tripi-bench
    pstats = doc.get("phase_stats") if isinstance(doc.get("phase_stats"), dict) else {}
    phase_costs = {
        "prefill_ms_per_prompt_tok": round(prefill_ms_per_tok, 4) if prefill_ms_per_tok is not None else None,
        "decode_ms_per_committed_tok": round(decode_ms_per_tok, 4) if decode_ms_per_tok is not None else None,
        "draft_ms_per_tok": pstats.get("draft_ms_per_tok"),
        "verify_ms_per_tok": pstats.get("verify_ms_per_tok"),
        "rollback_ms_per_tok": pstats.get("rollback_ms_per_tok"),
        "exposed_io_ms_per_tok": pstats.get("exposed_io_ms_per_tok"),
        "npu_exposed_wait_ms_per_tok": round(npu_wait_ms_per_tok, 4),
    }

    # Rank observed decode-phase costs descending
    ranked = sorted(
        [(k, float(v)) for k, v in phase_costs.items() if v is not None and k != "prefill_ms_per_prompt_tok"],
        key=lambda kv: kv[1],
        reverse=True,
    )

    # Classify primary single-stream bottleneck per T2 decision table
    if npu_wait_share_pct >= 15.0:
        primary = "device_placement_idle_wait"
        next_trial = (
            "Extend tripi_placement probes for the affected phase/geometry; "
            "rebalance one NPU/CPU/GPU split or overlap boundary while preserving quarantine."
        )
    elif bw_util_pct is not None and bw_util_pct >= 70.0:
        primary = "memory_bandwidth_saturated"
        next_trial = (
            "Decode saturates LPDDR5 bandwidth; trial a compatible lower-traffic weight layout "
            "or calibrated V6 conversion path with quality parity and conversion cost included."
        )
    else:
        primary = "cpu_unpack_matmul_or_copy"
        next_trial = (
            "Fuse one hot dequantization, packing, or reduction step into its existing ARM NEON "
            "kernel and verify lower cycles/bytes with exact numerical parity."
        )

    return {
        "target_id": doc.get("id", ""),
        "prompt_tokens": prompt_toks,
        "tg_tokens": tg_toks,
        "pp_med_tps": round(pp_tps, 3),
        "ttft_med_ms": round(ttft_ms, 3),
        "tg_med_tps": round(tg_tps, 3),
        "tau_med": doc.get("tau_med"),
        "itl_p50_ms": doc.get("itl_p50_ms"),
        "itl_p95_ms": doc.get("itl_p95_ms"),
        "phase_costs_ms": phase_costs,
        "ranked_decode_costs": [{"phase": k, "ms_per_tok": round(v, 4)} for k, v in ranked],
        "memory_bandwidth": {
            "est_mb_per_committed_tok": round(float(est_mb_per_tok), 3) if est_mb_per_tok is not None else None,
            "bytes_per_committed_tok": int(round(bytes_per_committed_tok)) if bytes_per_committed_tok is not None else None,
            "effective_bw_gbps": round(eff_bw_gbps, 3) if eff_bw_gbps is not None else None,
            "lpddr5_ceiling_gbps": bw_ceiling_gbps,
            "bw_utilization_pct": round(bw_util_pct, 2) if bw_util_pct is not None else None,
        },
        "placement_attribution": {
            "has_npu": bool(doc.get("has_npu", False)),
            "has_gpu_head": bool(doc.get("has_gpu_head", False)),
            "npu_jobs": int(doc.get("npu_jobs") or 0),
            "npu_fallbacks": int(doc.get("npu_fallbacks") or 0),
            "npu_exec_ms_total": round(npu_exec_ms_total, 3),
            "npu_exposed_wait_ms_total": round(npu_wait_ms_total, 3),
            "npu_exposed_wait_share_pct": round(npu_wait_share_pct, 2),
            "gpu_head_dispatches": int(doc.get("gpu_head_dispatches") or 0),
        },
        "bottleneck_class": primary,
        "recommended_first_trial": next_trial,
    }


def self_check_attribution_math():
    """Unit-check bottleneck classification formulas in dry-run (not a hardware measurement)."""
    bw_doc = {
        "id": "selfcheck_bw", "prompt_tokens": 512, "tg_tokens": 128, "runs": 2,
        "pp_med_tps": 20.0, "ttft_med_ms": 25600.0, "tg_med_tps": 10.0,
        "est_mb_per_tok": 6400.0, "has_npu": False, "npu_exposed_wait_ms": 0.0,
    }
    wait_doc = {
        "id": "selfcheck_wait", "prompt_tokens": 512, "tg_tokens": 128, "runs": 2,
        "pp_med_tps": 80.0, "ttft_med_ms": 6400.0, "tg_med_tps": 10.0,
        "est_mb_per_tok": 1500.0, "has_npu": True, "npu_exposed_wait_ms": 6400.0,
    }
    cpu_doc = {
        "id": "selfcheck_cpu", "prompt_tokens": 512, "tg_tokens": 128, "runs": 2,
        "pp_med_tps": 120.0, "ttft_med_ms": 4266.0, "tg_med_tps": 25.0,
        "est_mb_per_tok": 1000.0, "has_npu": False, "npu_exposed_wait_ms": 0.0,
    }
    r_bw = compute_bottleneck_attribution(bw_doc, bw_ceil_gbps)
    r_wt = compute_bottleneck_attribution(wait_doc, bw_ceil_gbps)
    r_cp = compute_bottleneck_attribution(cpu_doc, bw_ceil_gbps)
    ok = (
        r_bw["bottleneck_class"] == "memory_bandwidth_saturated"
        and r_wt["bottleneck_class"] == "device_placement_idle_wait"
        and r_cp["bottleneck_class"] == "cpu_unpack_matmul_or_copy"
        and r_bw["memory_bandwidth"]["bytes_per_committed_tok"] == 6400 * 1048576
        and abs(r_wt["placement_attribution"]["npu_exposed_wait_share_pct"] - 25.0) < 0.05
    )
    return ok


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
        "bench_bin": bench_bin,
        "bench_bin_exists": os.path.isfile(bench_bin) and os.access(bench_bin, os.X_OK),
        "perf_mode_script_exists": os.path.isfile(os.path.join(root, "scripts", "perf_mode.sh")),
    }


ALL_CLASSES = [
    {"class": "dense", "plain_target": dense_plain, "spec_target": dense_spec},
    {"class": "resident_moe", "plain_target": moe_plain, "spec_target": moe_spec},
    {"class": "accelerated", "plain_target": accel_plain, "spec_target": accel_spec},
]
SUITE_FILTER = {"all": {"dense", "resident_moe", "accelerated"}, "dense": {"dense"}, "moe": {"resident_moe"}, "accel": {"accelerated"}}
active_classes = [c for c in ALL_CLASSES if c["class"] in SUITE_FILTER[suite]]
abba_schedule = build_abba_schedule(aa_blocks, blocks)

plan = []
for cls in active_classes:
    plain_cmd = [
        bench_bin, "--child", cls["plain_target"],
        "--prompt-len", str(prompt_len), "--max-tokens", str(max_tokens), "--runs", str(runs),
    ]
    spec_cmd = [
        bench_bin, "--child", cls["spec_target"],
        "--prompt-len", str(prompt_len), "--max-tokens", str(max_tokens), "--runs", str(runs),
    ]
    paired_cmd = [
        bench_bin, "--paired-ab", f"{cls['plain_target']},{cls['spec_target']}",
        "--prompt-len", str(prompt_len), "--max-tokens", str(max_tokens),
        "--blocks", str(blocks), "--aa-blocks", str(aa_blocks), "--runs", str(runs),
    ]
    if env_a:
        paired_cmd += ["--env-a", env_a]
    if env_b:
        paired_cmd += ["--env-b", env_b]
    plan.append({
        "model_class": cls["class"],
        "batch_size": 1,
        "plain_target": cls["plain_target"],
        "spec_target": cls["spec_target"],
        "plain_cmd": plain_cmd,
        "spec_cmd": spec_cmd,
        "paired_ab_cmd": paired_cmd,
        "abba_schedule": abba_schedule,
        "measurements": None,
    })

if dry_run:
    math_ok = self_check_attribution_math()
    report = {
        "mode": "dry_run",
        "measured": False,
        "status": "PENDING_BOARD_RUN",
        "provenance": collect_provenance(),
        "config": {
            "suite": suite,
            "batch_size": 1,
            "prompt_len": prompt_len,
            "max_tokens": max_tokens,
            "blocks": blocks,
            "aa_blocks": aa_blocks,
            "runs": runs,
            "env_a": env_a,
            "env_b": env_b,
            "lpddr5_ceiling_gbps": bw_ceil_gbps,
            "timeout_sec": timeout_sec,
            "safety": {
                "perf_mode_trap": "EXIT INT TERM -> ./scripts/perf_mode.sh off",
                "aipu_devfreq_writes": False,
                "graceful_signals_only": ["SIGTERM", "SIGINT"],
                "force_kill": False,
            },
        },
        "prior_failed_experiments": PRIOR_FAILED_EXPERIMENTS,
        "plan": plan,
        "self_check_attribution_math": math_ok,
        "pass": bool(math_ok and len(plan) > 0),
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    sys.exit(0 if report["pass"] else 1)


# ============================================================================
# Live CIX P1 Hardware Mode (never fabricates metrics; graceful teardown only)
# ============================================================================

if not (os.path.isfile(bench_bin) and os.access(bench_bin, os.X_OK)):
    sys.stderr.write(f"[t2-probe] ERR missing executable tripi-bench at {bench_bin} (build on CIX P1 board first)\n")
    sys.exit(1)

board_unsafe = False


def parse_env_csv(spec):
    out = {}
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def run_safe_cmd(cmd, env_overrides=None):
    """Run subprocess with bounded SIGTERM -> SIGINT teardown; never uses forced kill."""
    global board_unsafe
    if board_unsafe:
        raise RuntimeError("board_unsafe set after hung process; halting remaining hardware probes")
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        out_s, err_s = proc.communicate(timeout=timeout_sec)
        return proc.returncode, out_s, err_s
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"[t2-probe] WARN timeout ({timeout_sec:.1f}s) pid={proc.pid}; sending SIGTERM\n")
        proc.terminate()
        try:
            proc.communicate(timeout=15.0)
            raise RuntimeError(f"subprocess timed out and exited after SIGTERM (pid={proc.pid})")
        except subprocess.TimeoutExpired:
            sys.stderr.write(f"[t2-probe] WARN pid={proc.pid} alive after SIGTERM; sending SIGINT\n")
            proc.send_signal(signal.SIGINT)
            try:
                proc.communicate(timeout=10.0)
                raise RuntimeError(f"subprocess timed out and exited after SIGINT (pid={proc.pid})")
            except subprocess.TimeoutExpired:
                board_unsafe = True
                raise RuntimeError(
                    f"BOARD_UNSAFE: subprocess pid={proc.pid} hung past SIGTERM+SIGINT grace; "
                    f"leaving live process untouched to protect PanVK/kernel and halting remaining probes"
                )


def run_child_json(cmd, env_map=None):
    rc, out_s, err_s = run_safe_cmd(cmd, env_overrides=env_map)
    if rc != 0:
        raise RuntimeError(f"command failed rc={rc}: {' '.join(cmd[:4])}: {err_s.strip()[-240:]}")
    return json.loads(out_s)


env_a_map = parse_env_csv(env_a)
env_b_map = parse_env_csv(env_b)
results = []
errors = []

try:
    for item in plan:
        if board_unsafe:
            break
        aa_diffs = []
        plain_runs = []
        spec_runs = []

        # Execute explicit ABBA/BAAB interleaved schedule for single-stream plain vs spec
        for blk in item["abba_schedule"]:
            if blk["phase"] == "aa_calibration":
                d1 = run_child_json(item["plain_cmd"], env_map=env_a_map)
                d2 = run_child_json(item["plain_cmd"], env_map=env_a_map)
                t1 = float(d1.get("tg_med_tps") or 0.0)
                t2 = float(d2.get("tg_med_tps") or 0.0)
                if t1 > 0.0 and t2 > 0.0:
                    aa_diffs.append(abs(t1 - t2) * 100.0 / (0.5 * (t1 + t2)))
                continue
            for arm in blk["order"]:
                if arm == "A":
                    plain_runs.append(run_child_json(item["plain_cmd"], env_map=env_a_map))
                else:
                    spec_runs.append(run_child_json(item["spec_cmd"], env_map=env_b_map))

        # Pick median-representative run per arm for attribution without fabricating numbers
        plain_sorted = sorted(plain_runs, key=lambda d: float(d.get("tg_med_tps") or 0.0))
        spec_sorted = sorted(spec_runs, key=lambda d: float(d.get("tg_med_tps") or 0.0))
        plain_med = plain_sorted[len(plain_sorted) // 2]
        spec_med = spec_sorted[len(spec_sorted) // 2]

        plain_attr = compute_bottleneck_attribution(plain_med, bw_ceil_gbps)
        spec_attr = compute_bottleneck_attribution(spec_med, bw_ceil_gbps)

        p_tg = plain_attr["tg_med_tps"]
        s_tg = spec_attr["tg_med_tps"]
        speedup = round(s_tg / p_tg, 4) if (p_tg > 0.0 and s_tg > 0.0) else None
        p_bw = plain_attr["memory_bandwidth"]["bytes_per_committed_tok"]
        s_bw = spec_attr["memory_bandwidth"]["bytes_per_committed_tok"]
        bw_ratio = round(s_bw / p_bw, 4) if (p_bw and s_bw) else None

        rec = dict(item)
        rec["measurements"] = {
            "aa_noise_med_pct": round(statistics.median(aa_diffs), 3) if aa_diffs else None,
            "plain_b1": plain_attr,
            "spec_b1": spec_attr,
            "spec_vs_plain_decode_speedup": speedup,
            "spec_vs_plain_bytes_per_tok_ratio": bw_ratio,
        }
        results.append(rec)
except Exception as exc:
    errors.append(str(exc))

live_report = {
    "mode": "live_board",
    "measured": (len(errors) == 0 and len(results) > 0),
    "board_unsafe": board_unsafe,
    "status": "FAILED" if errors else "MEASURED",
    "provenance": collect_provenance(),
    "config": {
        "suite": suite,
        "batch_size": 1,
        "prompt_len": prompt_len,
        "max_tokens": max_tokens,
        "blocks": blocks,
        "aa_blocks": aa_blocks,
        "runs": runs,
        "lpddr5_ceiling_gbps": bw_ceil_gbps,
    },
    "prior_failed_experiments": PRIOR_FAILED_EXPERIMENTS,
    "results": results,
    "errors": errors,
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
sys.exit(0 if not errors else 1)
PYEOF
