#!/usr/bin/env bash
# run_gemma4_spec_prefill_probe.sh - CIX P1 (Sky1 / CD8180) Gemma-4 E2B Speculative Prefill
#                                    Benchmark & Ablation Harness (T1).
#
# Supports:
#   - --dry-run (portable x86_64 / ARM64 host validation; emits planned schedule + exact
#     tail-aux clamping & historical break-even checks with ZERO fabricated measurements).
#   - Live CIX P1 board mode using tripi-bench A4 controls (--prompt-len, --max-tokens,
#     ABBA/BAAB --paired-ab) and tripi-cli controls (resident-disabled drafter, warm/cold
#     prefixes, and early-stop workloads across code/prose/math/tools).
#
# Board safety invariants:
#   - Automatically invokes ./scripts/perf_mode.sh on in live mode with an EXIT/INT/TERM
#     trap restoring ./scripts/perf_mode.sh off (bypassed in --dry-run or --no-perf-mode).
#   - Never writes to NPU AIPU devfreq sysfs.
#   - Graceful timeout teardown only: SIGTERM -> bounded grace -> SIGINT -> bounded grace ->
#     record live PID, mark board_unsafe, and stop remaining hardware tests leaving any
#     potentially PanVK-active process running.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_JSON="${ROOT}/bench/gemma4_spec_prefill_probe.json"
BENCH_BIN="${ROOT}/build/tripi-bench"
CLI_BIN="${ROOT}/build/tripi-cli"
MODELS_DIR="${TRIPI_MODELS_DIR:-}"
TIER="fast"
BLOCKS=2
AA_BLOCKS=3
RUNS=3
PROMPT_LENS="128,512,2048"
OUTPUT_CAPS="8,16,32,40,64,128,256"
TAIL_AUX_SWEEP="32,64,128,256,0"
POLICY="auto"
PRIMING_MODE="eager"
SUITE="all"
TIMEOUT_SEC="${TRIPI_T1_TIMEOUT:-600}"
NO_PERF_MODE=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/run_gemma4_spec_prefill_probe.sh [options]
  --dry-run                Validate environment, clamping, break-even math, and schedule without running hardware
  --out FILE               Output JSON report path (default: bench/gemma4_spec_prefill_probe.json)
  --bench-bin PATH         Path to tripi-bench binary (default: ./build/tripi-bench)
  --cli-bin PATH           Path to tripi-cli binary (default: ./build/tripi-cli)
  --models-dir DIR         Model directory root (default: $TRIPI_MODELS_DIR)
  --tier NAME              Gemma-4 E2B tier: fast | balanced | lossless (default: fast)
  --blocks N               ABBA/BAAB paired blocks (default: 2)
  --aa-blocks N            A/A noise calibration blocks (default: 3)
  --runs N                 Warm runs per target slot (default: 3)
  --prompt-lens CSV        Prompt lengths to sweep (default: 128,512,2048)
  --output-caps CSV        Output token caps to sweep (default: 8,16,32,40,64,128,256)
  --tail-aux-sweep CSV     TRIPI_G4_TAIL_AUX sweep (default: 32,64,128,256,0; 0=full prompt where legal)
  --policy MODE            TRIPI_SPEC_PREFILL_POLICY candidate: off | auto | adaptive (default: auto)
  --priming-mode MODE      TRIPI_SPEC_PRIMING_MODE candidate: eager | reduced_tail | deferred_after_t1 (default: eager)
  --suite NAME             Subset: all | controls | tail_aux | matrix | workloads (default: all)
  --timeout SEC            Per-subprocess timeout in seconds (default: 600, SIGTERM/SIGINT only)
  --no-perf-mode           Skip ./scripts/perf_mode.sh on/off wrapper in live mode
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)        DRY_RUN=1; shift ;;
        --out)            OUT_JSON="$2"; shift 2 ;;
        --bench-bin)      BENCH_BIN="$2"; shift 2 ;;
        --cli-bin)        CLI_BIN="$2"; shift 2 ;;
        --models-dir)     MODELS_DIR="$2"; shift 2 ;;
        --tier)           TIER="$2"; shift 2 ;;
        --blocks)         BLOCKS="$2"; shift 2 ;;
        --aa-blocks)      AA_BLOCKS="$2"; shift 2 ;;
        --runs)           RUNS="$2"; shift 2 ;;
        --prompt-lens)    PROMPT_LENS="$2"; shift 2 ;;
        --output-caps)    OUTPUT_CAPS="$2"; shift 2 ;;
        --tail-aux-sweep) TAIL_AUX_SWEEP="$2"; shift 2 ;;
        --policy)         POLICY="$2"; shift 2 ;;
        --priming-mode)   PRIMING_MODE="$2"; shift 2 ;;
        --suite)          SUITE="$2"; shift 2 ;;
        --timeout)        TIMEOUT_SEC="$2"; shift 2 ;;
        --no-perf-mode)   NO_PERF_MODE=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$TIER" in
    fast|balanced|lossless) ;;
    *) echo "Invalid --tier '$TIER' (expected fast|balanced|lossless)" >&2; exit 2 ;;
esac

case "$POLICY" in
    off|auto|adaptive) ;;
    *) echo "Invalid --policy '$POLICY' (expected off|auto|adaptive)" >&2; exit 2 ;;
esac

case "$PRIMING_MODE" in
    eager|reduced_tail|deferred_after_t1) ;;
    *) echo "Invalid --priming-mode '$PRIMING_MODE' (expected eager|reduced_tail|deferred_after_t1)" >&2; exit 2 ;;
esac

case "$SUITE" in
    all|controls|tail_aux|matrix|workloads) ;;
    *) echo "Invalid --suite '$SUITE' (expected all|controls|tail_aux|matrix|workloads)" >&2; exit 2 ;;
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
        echo "[t1-probe] ERR missing executable ${ROOT}/scripts/perf_mode.sh" >&2
        exit 1
    fi
    "${ROOT}/scripts/perf_mode.sh" on >&2
    PERF_ENABLED=1
fi

python3 - "$ROOT" "$OUT_JSON" "$BENCH_BIN" "$CLI_BIN" "$MODELS_DIR" "$TIER" \
          "$BLOCKS" "$AA_BLOCKS" "$RUNS" "$PROMPT_LENS" "$OUTPUT_CAPS" \
          "$TAIL_AUX_SWEEP" "$POLICY" "$PRIMING_MODE" "$SUITE" "$TIMEOUT_SEC" "$DRY_RUN" <<'PYEOF'
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import time

if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

(
    root, out_json, bench_bin, cli_bin, models_dir, tier,
    blocks_s, aa_blocks_s, runs_s, prompt_lens_s, output_caps_s,
    tail_aux_s, policy_mode, priming_mode, suite, timeout_s, dry_run_s,
) = sys.argv[1:18]

dry_run = (dry_run_s == "1")
blocks = max(1, min(16, int(blocks_s)))
aa_blocks = max(0, min(16, int(aa_blocks_s)))
runs = max(1, min(16, int(runs_s)))
timeout_sec = max(5.0, float(timeout_s))


def parse_int_csv(spec, allow_zero=False):
    vals = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v < 0 or (not allow_zero and v == 0):
            raise ValueError(f"invalid integer {v} in '{spec}'")
        vals.append(v)
    if not vals:
        raise ValueError(f"empty integer list: '{spec}'")
    return vals


try:
    prompt_lens = parse_int_csv(prompt_lens_s, allow_zero=False)
    output_caps = parse_int_csv(output_caps_s, allow_zero=False)
    tail_aux_sweep = parse_int_csv(tail_aux_s, allow_zero=True)
except ValueError as exc:
    sys.stderr.write(f"[t1-probe] ERR {exc}\n")
    sys.exit(2)

TIER_MAP = {
    "fast": {
        "plain_target": "gemma4-fast-accel-plain",
        "spec_target": "gemma4-fast-accel-spec",
        "npu_cache_rel": "gemma4-e2b-npu-q4t-hgsq0",
    },
    "balanced": {
        "plain_target": "gemma4-balanced-accel-plain",
        "spec_target": "gemma4-balanced-accel-spec",
        "npu_cache_rel": "gemma4-e2b-npu-rco-v5",
    },
    "lossless": {
        "plain_target": "gemma4-lossless-accel-plain",
        "spec_target": "gemma4-lossless-accel-spec",
        "npu_cache_rel": "gemma4-e2b-npu",
    },
}

tcfg = TIER_MAP[tier]
plain_target = tcfg["plain_target"]
spec_target = tcfg["spec_target"]
model_rel = "gemma-4/gemma-4-E2B-it-Q8_0.gguf"
drafter_rel = "gemma-4/gemma-4-E2B-it-dspark-Q8_0.gguf"
drafter_tmax_default = 4096

# Historical two-run median reference from bench/scoreboard.json (NOT a current board run).
HISTORICAL_REF_512 = {
    "note": "Historical two-run medians from bench/scoreboard.json; must be reproduced on current build",
    "prompt_tokens": 512,
    "plain_pp_tps": 656.45,
    "plain_ttft_ms": 779.96,
    "plain_decode_tps": 27.52,
    "spec_pp_tps": 406.97,
    "spec_ttft_ms": 1259.41,
    "spec_decode_tps": 42.47,
}


def compute_breakeven(ttft_plain_ms, ttft_spec_ms, decode_plain_tps, decode_spec_tps):
    overhead_ms = ttft_spec_ms - ttft_plain_ms
    if decode_plain_tps <= 0.0 or decode_spec_tps <= 0.0:
        return {
            "overhead_ms": round(overhead_ms, 3),
            "savings_ms_per_tok": 0.0,
            "additional_decode_steps": None,
            "breakeven_tokens_exact": None,
            "breakeven_tokens_ceil": None,
            "amortizable": False,
        }
    plain_ms_tok = 1000.0 / decode_plain_tps
    spec_ms_tok = 1000.0 / decode_spec_tps
    savings = plain_ms_tok - spec_ms_tok
    if savings <= 1e-9:
        return {
            "overhead_ms": round(overhead_ms, 3),
            "savings_ms_per_tok": round(savings, 6),
            "additional_decode_steps": None,
            "breakeven_tokens_exact": None,
            "breakeven_tokens_ceil": None,
            "amortizable": False,
        }
    if overhead_ms <= 0.0:
        return {
            "overhead_ms": round(overhead_ms, 3),
            "savings_ms_per_tok": round(savings, 6),
            "additional_decode_steps": 1.0,
            "breakeven_tokens_exact": 2.0,
            "breakeven_tokens_ceil": 2,
            "amortizable": True,
        }
    add_steps = overhead_ms / savings
    exact = 1.0 + add_steps
    return {
        "overhead_ms": round(overhead_ms, 3),
        "savings_ms_per_tok": round(savings, 6),
        "additional_decode_steps": round(add_steps, 4),
        "breakeven_tokens_exact": round(exact, 4),
        "breakeven_tokens_ceil": int(math.ceil(exact)),
        "amortizable": True,
    }


def plan_tail_aux(uncached_prompt_tokens, requested_tail_aux, drafter_tmax=4096, max_new=128):
    """Exact mirror of tripi_spec_prefill_plan_tail_aux() preserving 0 == full prompt where legal."""
    dr_tmax = drafter_tmax if drafter_tmax > 4096 else 4096
    req_tail = max(0, int(requested_tail_aux))
    eff_tail = req_tail
    dr_cap_t = (dr_tmax - max_new - 32) if (dr_tmax > 64 and max_new < dr_tmax - 32) else 32
    if dr_cap_t < 32:
        dr_cap_t = 32
    clamped = False
    if eff_tail > 0 and uncached_prompt_tokens > eff_tail:
        if eff_tail > dr_cap_t:
            eff_tail = dr_cap_t
            clamped = True
    elif dr_tmax <= 64 or max_new > dr_tmax - 32 or uncached_prompt_tokens > dr_tmax - max_new - 32:
        eff_tail = min(256, max(32, dr_cap_t))
        clamped = (eff_tail < uncached_prompt_tokens)
    else:
        eff_tail = 0
    actual_rows = eff_tail if (eff_tail > 0 and uncached_prompt_tokens > eff_tail) else uncached_prompt_tokens
    return {
        "uncached_prompt_tokens": uncached_prompt_tokens,
        "requested_tail_aux": req_tail,
        "requested_semantics": "full_prompt_where_legal" if req_tail == 0 else f"tail_{req_tail}",
        "effective_tail_aux": eff_tail,
        "actual_clamped_aux_rows": actual_rows,
        "kv_only_prefix_rows": uncached_prompt_tokens - actual_rows,
        "full_depth_rows": actual_rows,
        "clamped_by_capacity": clamped,
    }


def build_workloads():
    shared_sys = (
        "You are a precise engineering assistant running on CIX P1. "
        "Follow exact output length constraints and stop immediately when finished."
    )
    return [
        {
            "id": "code_short_early_stop",
            "domain": "code",
            "prefix_mode": "cold",
            "expected_length_class": "short_early_stop",
            "max_tokens": 128,
            "system": shared_sys,
            "prompt": "Write a 3-line C11 inline function clamp_i32(int32_t x, int32_t lo, int32_t hi) and stop.",
        },
        {
            "id": "code_long_warm_prefix",
            "domain": "code",
            "prefix_mode": "warm",
            "expected_length_class": "long",
            "max_tokens": 256,
            "system": shared_sys,
            "prompt": "Implement a complete C11 ring buffer with push, pop, peek, and wrap-around tests with comments.",
        },
        {
            "id": "prose_short_early_stop",
            "domain": "prose",
            "prefix_mode": "cold",
            "expected_length_class": "short_early_stop",
            "max_tokens": 128,
            "system": shared_sys,
            "prompt": "In one sentence of at most 15 words, define speculative decoding.",
        },
        {
            "id": "prose_long_warm_prefix",
            "domain": "prose",
            "prefix_mode": "warm",
            "expected_length_class": "long",
            "max_tokens": 256,
            "system": shared_sys,
            "prompt": "Explain bounded KV caches, sliding-window attention, and RoPE rebasing in four detailed paragraphs.",
        },
        {
            "id": "math_short_early_stop",
            "domain": "math",
            "prefix_mode": "cold",
            "expected_length_class": "short_early_stop",
            "max_tokens": 128,
            "system": shared_sys,
            "prompt": "Compute 479.45 / (1000/27.52 - 1000/42.47) + 1 rounded up. Output only the integer.",
        },
        {
            "id": "math_long_warm_prefix",
            "domain": "math",
            "prefix_mode": "warm",
            "expected_length_class": "long",
            "max_tokens": 256,
            "system": shared_sys,
            "prompt": "Derive the closed-form break-even token threshold for speculative prefill with prefix caching step by step.",
        },
        {
            "id": "tools_short_early_stop",
            "domain": "tools",
            "prefix_mode": "cold",
            "expected_length_class": "short_early_stop",
            "max_tokens": 64,
            "system": shared_sys,
            "prompt": "Emit a single compact JSON tool call {\"name\":\"get_temp\",\"arguments\":{\"sensor\":\"soc\"}} and stop.",
        },
        {
            "id": "tools_warm_prefix_followup",
            "domain": "tools",
            "prefix_mode": "warm",
            "expected_length_class": "medium",
            "max_tokens": 128,
            "system": shared_sys,
            "prompt": "Emit two JSON tool calls: first read cpu0 frequency, then read gpu frequency, and summarize the schema.",
        },
    ]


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
        "cli_bin": cli_bin,
        "cli_bin_exists": os.path.isfile(cli_bin) and os.access(cli_bin, os.X_OK),
        "perf_mode_script_exists": os.path.isfile(os.path.join(root, "scripts", "perf_mode.sh")),
    }


def build_abba_schedule(n_aa, n_ab):
    sched = []
    for b in range(n_aa):
        sched.append({"phase": "aa_calibration", "block": b, "order": ["A", "A"]})
    for b in range(n_ab):
        order = ["B", "A", "A", "B"] if (b & 1) else ["A", "B", "B", "A"]
        sched.append({"phase": "ab_interleaved", "block": b, "order": order})
    return sched


hist_be = compute_breakeven(
    HISTORICAL_REF_512["plain_ttft_ms"],
    HISTORICAL_REF_512["spec_ttft_ms"],
    HISTORICAL_REF_512["plain_decode_tps"],
    HISTORICAL_REF_512["spec_decode_tps"],
)

# Plan all 4 experiment suites deterministically.
controls_plan = [
    {
        "arm": "plain_no_drafter",
        "description": "Plain Gemma-4 target with no drafter loaded",
        "driver": "tripi-bench",
        "cmd": [bench_bin, "--child", plain_target, "--prompt-len", "512", "--max-tokens", "128", "--runs", str(runs)],
        "env": {"TRIPI_SPEC_PREFILL_POLICY": "off"},
    },
    {
        "arm": "plain_resident_disabled",
        "description": "Same DSpark drafter loaded resident in RAM but disabled for the request (--no-spec)",
        "driver": "tripi-cli",
        "cmd": [
            cli_bin,
            "-m", os.path.join(models_dir or "<MODELS_DIR>", model_rel),
            "--npu-cache", os.path.join(models_dir or "<MODELS_DIR>", tcfg["npu_cache_rel"]),
            "--drafter", os.path.join(models_dir or "<MODELS_DIR>", drafter_rel),
            "--no-spec", "--threads", "7", "--tmax", "4096", "-n", "128",
        ],
        "env": {"TRIPI_SPEC_PREFILL_POLICY": "off"},
    },
    {
        "arm": "enabled_dspark",
        "description": "Enabled DSpark speculative prefill + decode (baseline TRIPI_G4_TAIL_AUX=128)",
        "driver": "tripi-bench",
        "cmd": [bench_bin, "--child", spec_target, "--prompt-len", "512", "--max-tokens", "128", "--runs", str(runs)],
        "env": {"TRIPI_SPEC_PREFILL_POLICY": "off", "TRIPI_G4_TAIL_AUX": "128"},
    },
    {
        "arm": "paired_ab_plain_vs_spec",
        "description": "Interleaved ABBA/BAAB paired comparison of plain_no_drafter vs enabled_dspark",
        "driver": "tripi-bench-paired-ab",
        "cmd": [
            bench_bin, "--paired-ab", f"{plain_target},{spec_target}",
            "--prompt-len", "512", "--max-tokens", "128",
            "--blocks", str(blocks), "--aa-blocks", str(aa_blocks), "--runs", str(runs),
            "--env-a", "TRIPI_SPEC_PREFILL_POLICY=off",
            "--env-b", f"TRIPI_SPEC_PREFILL_POLICY={policy_mode},TRIPI_SPEC_PRIMING_MODE={priming_mode}",
        ],
        "abba_schedule": build_abba_schedule(aa_blocks, blocks),
    },
]

tail_aux_plan = []
for p_len in prompt_lens:
    for ta in tail_aux_sweep:
        clamping = plan_tail_aux(p_len, ta, drafter_tmax=drafter_tmax_default, max_new=128)
        tail_aux_plan.append({
            "prompt_len": p_len,
            "max_tokens": 128,
            "tail_aux": ta,
            "clamping": clamping,
            "paired_vs_default_128_cmd": [
                bench_bin, "--paired-ab", spec_target,
                "--prompt-len", str(p_len), "--max-tokens", "128",
                "--blocks", str(blocks), "--aa-blocks", str(aa_blocks), "--runs", str(runs),
                "--env-a", "TRIPI_G4_TAIL_AUX=128,TRIPI_SPEC_PREFILL_POLICY=off",
                "--env-b", f"TRIPI_G4_TAIL_AUX={ta},TRIPI_SPEC_PREFILL_POLICY=off",
            ],
            "metrics": None,
        })

matrix_plan = []
for p_len in prompt_lens:
    for cap in output_caps:
        clamping = plan_tail_aux(p_len, 128, drafter_tmax=drafter_tmax_default, max_new=cap)
        matrix_plan.append({
            "prompt_len": p_len,
            "max_tokens": cap,
            "tail_aux_default_clamping": clamping,
            "plain_cmd": [bench_bin, "--child", plain_target, "--prompt-len", str(p_len), "--max-tokens", str(cap), "--runs", str(runs)],
            "spec_cmd": [bench_bin, "--child", spec_target, "--prompt-len", str(p_len), "--max-tokens", str(cap), "--runs", str(runs)],
            "policy_env": {
                "TRIPI_SPEC_PREFILL_POLICY": policy_mode,
                "TRIPI_SPEC_PRIMING_MODE": priming_mode,
            },
            "metrics": None,
        })

workloads_plan = build_workloads()

promotion_gate = {
    "targets": {
        "combined_fast_pp512_min_tps": 500.0,
        "combined_fast_pp512_stretch_tps": 600.0,
        "combined_fast_tg128_min_tps": 40.0,
        "deterministic_token_parity": True,
        "require_clean_rollback": True,
        "zero_disabled_overhead": True,
        "require_t2_minus_t1_and_total_time_check": True,
        "default_policy_unchanged_pending_evidence": "TRIPI_SPEC_PREFILL_POLICY=off",
    },
    "status": "PENDING_BOARD_RUN",
}

if dry_run:
    report = {
        "mode": "dry_run",
        "measured": False,
        "tier": tier,
        "suite": suite,
        "provenance": collect_provenance(),
        "config": {
            "plain_target": plain_target,
            "spec_target": spec_target,
            "blocks": blocks,
            "aa_blocks": aa_blocks,
            "runs": runs,
            "prompt_lens": prompt_lens,
            "output_caps": output_caps,
            "tail_aux_sweep": tail_aux_sweep,
            "policy": policy_mode,
            "priming_mode": priming_mode,
            "timeout_sec": timeout_sec,
            "safety": {
                "graceful_signals_only": ["SIGTERM", "SIGINT"],
                "perf_mode_trap": "EXIT INT TERM -> ./scripts/perf_mode.sh off",
                "aipu_devfreq_writes": False,
            },
        },
        "breakeven_reference": {
            "historical": HISTORICAL_REF_512,
            "computed": hist_be,
        },
        "controls": controls_plan,
        "tail_aux_sweep": tail_aux_plan,
        "matrix": matrix_plan,
        "workloads": workloads_plan,
        "promotion_gate": promotion_gate,
        "pass": (hist_be["breakeven_tokens_ceil"] == 39),
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    sys.exit(0 if report["pass"] else 1)


# ============================================================================
# Live CIX P1 Hardware Mode (never fabricates metrics; graceful teardown only)
# ============================================================================

if not (os.path.isfile(bench_bin) and os.access(bench_bin, os.X_OK)):
    sys.stderr.write(f"[t1-probe] ERR missing executable tripi-bench at {bench_bin} (build on CIX P1 board first)\n")
    sys.exit(1)

board_unsafe = False


def run_safe_cmd(cmd, env_overrides=None):
    """Run subprocess with bounded SIGTERM -> SIGINT teardown; never uses forced kill."""
    global board_unsafe
    if board_unsafe:
        raise RuntimeError("board_unsafe set after previous hung GPU/NPU process; refusing to launch more tests")
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        out_s, err_s = proc.communicate(timeout=timeout_sec)
        return proc.returncode, out_s, err_s
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"[t1-probe] WARN timeout ({timeout_sec:.1f}s) on pid={proc.pid}; sending SIGTERM\n")
        proc.terminate()
        try:
            proc.communicate(timeout=15.0)
            raise RuntimeError(f"subprocess timed out and exited after SIGTERM (pid={proc.pid})")
        except subprocess.TimeoutExpired:
            sys.stderr.write(f"[t1-probe] WARN pid={proc.pid} still alive after SIGTERM grace; sending SIGINT\n")
            proc.send_signal(signal.SIGINT)
            try:
                proc.communicate(timeout=10.0)
                raise RuntimeError(f"subprocess timed out and exited after SIGINT (pid={proc.pid})")
            except subprocess.TimeoutExpired:
                board_unsafe = True
                raise RuntimeError(
                    f"BOARD_UNSAFE: subprocess pid={proc.pid} hung past SIGTERM+SIGINT grace; "
                    f"leaving live process untouched to protect PanVK/kernel and halting remaining tests"
                )


def run_bench_child(target_id, prompt_len, max_tokens, env_overrides=None):
    cmd = [
        bench_bin, "--child", target_id,
        "--prompt-len", str(prompt_len),
        "--max-tokens", str(max_tokens),
        "--runs", str(runs),
    ]
    rc, out_s, err_s = run_safe_cmd(cmd, env_overrides=env_overrides)
    if rc != 0:
        raise RuntimeError(f"tripi-bench --child {target_id} failed rc={rc}: {err_s.strip()[-240:]}")
    doc = json.loads(out_s)
    ec = doc.get("effective_controls") or {}
    decoded = ec.get("realized_output_med")
    if decoded is None:
        decoded = doc.get("tg_tokens", max_tokens)
    ttft_ms = float(doc.get("ttft_med_ms", 0.0))
    dec_tps = float(doc.get("tg_med_tps", 0.0))
    pp_tps = float(doc.get("pp_med_tps", 0.0))
    # Approximate total completion time from measured TTFT + post-T1 decode rate when wall total isn't separate.
    total_ms = ttft_ms + (((float(decoded) - 1.0) * 1000.0 / dec_tps) if (decoded and float(decoded) > 1.0 and dec_tps > 0.0) else 0.0)
    # T2-T1 gap is reported directly if exported by the binary, otherwise itl_p50_ms is kept distinct (never fabricated).
    t2_t1_ms = doc.get("t2_minus_t1_ms", None)
    eff_prompt = ec.get("effective_prompt_len", doc.get("prompt_tokens", prompt_len))
    return {
        "target": target_id,
        "logical_prompt_tokens": int(eff_prompt),
        "cached_prefix_tokens": 0,
        "actual_uncached_prompt_tokens": int(eff_prompt),
        "requested_output_cap": max_tokens,
        "decoded_tokens_med": float(decoded),
        "decoded_tokens_min": ec.get("realized_output_min"),
        "decoded_tokens_max": ec.get("realized_output_max"),
        "early_stop_runs": ec.get("early_stop_runs", 0),
        "ttft_ms": round(ttft_ms, 3),
        "t2_minus_t1_ms": round(float(t2_t1_ms), 3) if t2_t1_ms is not None else None,
        "itl_p50_ms": doc.get("itl_p50_ms"),
        "itl_p95_ms": doc.get("itl_p95_ms"),
        "total_time_ms": round(total_ms, 3),
        "pp_tps": round(pp_tps, 3),
        "decode_tps": round(dec_tps, 3),
        "tau": doc.get("tau_med"),
        "rss_mib": doc.get("rss_mib"),
        "hwm_mib": doc.get("hwm_mib"),
        "prompt_hash": doc.get("prompt_hash", ""),
        "raw": doc,
    }


def run_paired_ab(target_spec, prompt_len, max_tokens, env_a, env_b):
    cmd = [
        bench_bin, "--paired-ab", target_spec,
        "--prompt-len", str(prompt_len),
        "--max-tokens", str(max_tokens),
        "--blocks", str(blocks),
        "--aa-blocks", str(aa_blocks),
        "--runs", str(runs),
        "--env-a", env_a,
        "--env-b", env_b,
    ]
    rc, out_s, err_s = run_safe_cmd(cmd)
    if rc != 0:
        raise RuntimeError(f"tripi-bench --paired-ab {target_spec} failed rc={rc}: {err_s.strip()[-240:]}")
    return {"stdout": out_s.strip(), "stderr": err_s.strip()}


def parse_cli_metrics(stderr_text):
    """Extract real timings emitted by tripi-cli stats line without fabricating missing fields."""
    out = {"ttft_ms": None, "t2_minus_t1_ms": None, "total_time_ms": None, "decoded_tokens": None}
    m_ttft = re.search(r"ttft[=:]\s*([0-9.]+)\s*ms", stderr_text, re.I)
    if m_ttft:
        out["ttft_ms"] = float(m_ttft.group(1))
    m_t2 = re.search(r"t2_minus_t1[=:]\s*([0-9.]+)\s*ms", stderr_text, re.I)
    if m_t2:
        out["t2_minus_t1_ms"] = float(m_t2.group(1))
    m_gen = re.search(r"(\d+)\s+tok(?:ens)?\s+in\s+([0-9.]+)\s*s", stderr_text, re.I)
    if m_gen:
        out["decoded_tokens"] = int(m_gen.group(1))
        out["total_time_ms"] = round(float(m_gen.group(2)) * 1000.0, 3)
    return out


live_controls = {}
live_tail_aux = []
live_matrix = []
live_workloads = []
errors = []

try:
    if suite in ("all", "controls"):
        plain_512 = run_bench_child(plain_target, 512, 128, {"TRIPI_SPEC_PREFILL_POLICY": "off"})
        spec_512 = run_bench_child(spec_target, 512, 128, {"TRIPI_SPEC_PREFILL_POLICY": "off", "TRIPI_G4_TAIL_AUX": "128"})
        be_512 = compute_breakeven(
            plain_512["ttft_ms"], spec_512["ttft_ms"],
            plain_512["decode_tps"], spec_512["decode_tps"],
        )
        paired_512 = run_paired_ab(
            f"{plain_target},{spec_target}", 512, 128,
            "TRIPI_SPEC_PREFILL_POLICY=off",
            f"TRIPI_SPEC_PREFILL_POLICY={policy_mode},TRIPI_SPEC_PRIMING_MODE={priming_mode}",
        )
        resident_disabled = {"status": "skipped_missing_cli_or_models_dir"}
        if models_dir and os.path.isfile(cli_bin) and os.access(cli_bin, os.X_OK):
            m_path = os.path.join(models_dir, model_rel)
            n_path = os.path.join(models_dir, tcfg["npu_cache_rel"])
            d_path = os.path.join(models_dir, drafter_rel)
            if os.path.isfile(m_path) and os.path.isdir(n_path) and os.path.isfile(d_path):
                cli_cmd = [
                    cli_bin, "-m", m_path, "--npu-cache", n_path, "--drafter", d_path,
                    "--no-spec", "--threads", "7", "--tmax", "4096",
                    "-p", "Explain bounded KV caches in detail.", "-n", "128",
                ]
                rc_c, out_c, err_c = run_safe_cmd(cli_cmd, {"TRIPI_SPEC_PREFILL_POLICY": "off"})
                resident_disabled = {
                    "status": "measured" if rc_c == 0 else f"failed_rc_{rc_c}",
                    "metrics": parse_cli_metrics(err_c),
                }
        live_controls = {
            "plain_no_drafter": plain_512,
            "plain_resident_disabled": resident_disabled,
            "enabled_dspark": spec_512,
            "breakeven_512": be_512,
            "paired_ab_plain_vs_policy": paired_512,
        }

    if suite in ("all", "tail_aux"):
        for item in tail_aux_plan:
            res = run_bench_child(
                spec_target, item["prompt_len"], item["max_tokens"],
                {"TRIPI_G4_TAIL_AUX": str(item["tail_aux"]), "TRIPI_SPEC_PREFILL_POLICY": "off"},
            )
            entry = dict(item)
            entry["metrics"] = res
            live_tail_aux.append(entry)

    if suite in ("all", "matrix"):
        for cell in matrix_plan:
            p_res = run_bench_child(plain_target, cell["prompt_len"], cell["max_tokens"], {"TRIPI_SPEC_PREFILL_POLICY": "off"})
            s_res = run_bench_child(spec_target, cell["prompt_len"], cell["max_tokens"], {"TRIPI_SPEC_PREFILL_POLICY": "off"})
            be = compute_breakeven(
                p_res["ttft_ms"], s_res["ttft_ms"],
                p_res["decode_tps"], s_res["decode_tps"],
            )
            winner = "plain" if p_res["total_time_ms"] <= s_res["total_time_ms"] else "spec"
            entry = dict(cell)
            entry["metrics"] = {
                "plain": p_res,
                "spec": s_res,
                "breakeven": be,
                "total_time_winner": winner,
                "spec_beats_plain_ms": round(p_res["total_time_ms"] - s_res["total_time_ms"], 3),
            }
            live_matrix.append(entry)

    if suite in ("all", "workloads"):
        # Capture tripi-bench --geomean across prose/code/math plus CLI early-stop/tools/warm-prefix prompts
        gm_plain = run_safe_cmd([bench_bin, "--child", plain_target, "--geomean", "--runs", str(runs)])
        gm_spec = run_safe_cmd([bench_bin, "--child", spec_target, "--geomean", "--runs", str(runs)])
        cli_runs = []
        if models_dir and os.path.isfile(cli_bin) and os.access(cli_bin, os.X_OK):
            m_path = os.path.join(models_dir, model_rel)
            n_path = os.path.join(models_dir, tcfg["npu_cache_rel"])
            d_path = os.path.join(models_dir, drafter_rel)
            if os.path.isfile(m_path) and os.path.isdir(n_path) and os.path.isfile(d_path):
                for wl in workloads_plan:
                    full_prompt = f"{wl['system']}\n\n{wl['prompt']}"
                    base_args = [
                        cli_bin, "-m", m_path, "--npu-cache", n_path,
                        "--threads", "7", "--tmax", "4096",
                        "-p", full_prompt, "-n", str(wl["max_tokens"]),
                    ]
                    rc_p, _, err_p = run_safe_cmd(base_args, {"TRIPI_SPEC_PREFILL_POLICY": "off"})
                    rc_s, _, err_s = run_safe_cmd(
                        base_args + ["--drafter", d_path],
                        {"TRIPI_SPEC_PREFILL_POLICY": policy_mode, "TRIPI_SPEC_PRIMING_MODE": priming_mode},
                    )
                    cli_runs.append({
                        "id": wl["id"],
                        "domain": wl["domain"],
                        "prefix_mode": wl["prefix_mode"],
                        "max_tokens": wl["max_tokens"],
                        "plain_rc": rc_p,
                        "plain_metrics": parse_cli_metrics(err_p) if rc_p == 0 else None,
                        "spec_rc": rc_s,
                        "spec_metrics": parse_cli_metrics(err_s) if rc_s == 0 else None,
                    })
        live_workloads.append({
            "geomean_plain": json.loads(gm_plain[1]) if gm_plain[0] == 0 else {"error_rc": gm_plain[0]},
            "geomean_spec": json.loads(gm_spec[1]) if gm_spec[0] == 0 else {"error_rc": gm_spec[0]},
            "cli_workloads": cli_runs,
            "planned_prompts": workloads_plan,
        })
except Exception as exc:
    errors.append(str(exc))

# Evaluate promotion gate strictly from measured numbers (never fabricated).
gate_eval = dict(promotion_gate)
if errors:
    gate_eval["status"] = "FAILED_BOARD_RUN"
elif live_controls and "enabled_dspark" in live_controls:
    ed = live_controls["enabled_dspark"]
    pp_ok = ed["pp_tps"] >= 500.0
    pp_stretch = ed["pp_tps"] >= 600.0
    tg_ok = ed["decode_tps"] >= 40.0
    gate_eval["measured_pp512_tps"] = ed["pp_tps"]
    gate_eval["measured_tg128_tps"] = ed["decode_tps"]
    gate_eval["meets_500_pp_and_40_tg"] = bool(pp_ok and tg_ok)
    gate_eval["meets_600_stretch"] = bool(pp_stretch and tg_ok)
    gate_eval["status"] = "MEASURED"

report = {
    "mode": "live",
    "measured": len(errors) == 0,
    "board_unsafe": board_unsafe,
    "tier": tier,
    "suite": suite,
    "provenance": collect_provenance(),
    "breakeven_reference": {
        "historical": HISTORICAL_REF_512,
        "computed": hist_be,
    },
    "controls": live_controls,
    "tail_aux_sweep": live_tail_aux,
    "matrix": live_matrix,
    "workloads": live_workloads,
    "promotion_gate": gate_eval,
    "errors": errors,
}

out_dir = os.path.dirname(os.path.abspath(out_json))
if out_dir:
    os.makedirs(out_dir, exist_ok=True)
text = json.dumps(report, indent=2) + "\n"
with open(out_json, "w", encoding="utf-8") as f:
    f.write(text)
sys.stdout.write(text)
sys.exit(0 if not errors else 1)
PYEOF
