#!/usr/bin/env bash
# run_rev_ab_compare.sh - Interleaved ABBA/BAAB comparison of two independently built
#                         TriPi revisions with isolated private DSOs and SPIR-V shaders.
#
# Use `tripi-bench --paired-ab` when comparing two environments of ONE binary.
# Use this script when comparing two DIFFERENT revisions / build directories so each
# subprocess executes with its own matching tripi-bench, libtripi_*.so*, and *.spv shaders.
#
# Board safety: never sends SIGKILL (SIGTERM only on timeout) and never touches AIPU devfreq.
set -euo pipefail

BUILD_A=""
BUILD_B=""
TARGET_A=""
TARGET_B=""
ENV_A=""
ENV_B=""
BLOCKS=2
AA_BLOCKS=3
RUNS=3
PROMPT_LEN=""
MAX_TOKENS=""
SAMPLED=0
TEMP=""
TOP_K=""
TOP_P=""
REPEAT_PENALTY=""
SEED=""
GEOMEAN=0
TIMEOUT_SEC="${TRIPI_AB_TIMEOUT:-600}"
OUT_JSON=""
DRY_RUN=0
ALLOW_MOCK=0

usage() {
    cat <<'EOF'
Usage: scripts/run_rev_ab_compare.sh --build-a DIR --build-b DIR --target ID [options]
  --build-a DIR        Build directory for revision A (tripi-bench + libtripi_*.so* + *.spv)
  --build-b DIR        Build directory for revision B (tripi-bench + libtripi_*.so* + *.spv)
  --target ID          Target ID to run on both revisions (or A,B comma-separated)
  --target-a ID        Explicit target ID for revision A
  --target-b ID        Explicit target ID for revision B
  --env-a K=V,...      Comma-separated environment overrides for revision A
  --env-b K=V,...      Comma-separated environment overrides for revision B
  --blocks N           ABBA/BAAB blocks (default: 2 -> 4 paired comparisons)
  --aa-blocks N        A/A noise calibration blocks on revision A (default: 3)
  --runs N             Warm runs per slot (default: 3)
  --prompt-len N       Matched prompt length in tokens (--prompt-len passed to tripi-bench)
  --max-tokens N       Matched decode output cap (--max-tokens passed to tripi-bench)
  --output-cap N       Alias for --max-tokens
  --sampled            Enable benchmark-only sampled mode on both revisions
  --temp F             Sampling temperature (forwarded to tripi-bench)
  --top-k N            Sampling top-k (forwarded to tripi-bench)
  --top-p F            Sampling top-p (forwarded to tripi-bench)
  --repeat-penalty F   Repetition penalty (forwarded to tripi-bench)
  --seed U64           PRNG seed (forwarded to tripi-bench)
  --geomean            Pass --geomean to tripi-bench
  --timeout SEC        Per-slot subprocess timeout in seconds (default: 600, SIGTERM only)
  --out FILE           Write JSON report to FILE (also emitted to stdout)
  --dry-run            Validate build directories, DSOs, and ABBA/BAAB schedule without running
  --allow-mock         Allow build dirs without libtripi_*.so*/.spv (for host self-tests only)
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-a)        BUILD_A="$2"; shift 2 ;;
        --build-b)        BUILD_B="$2"; shift 2 ;;
        --target)         TARGET_A="$2"; shift 2 ;;
        --target-a)       TARGET_A="$2"; shift 2 ;;
        --target-b)       TARGET_B="$2"; shift 2 ;;
        --env-a)          ENV_A="$2"; shift 2 ;;
        --env-b)          ENV_B="$2"; shift 2 ;;
        --blocks)         BLOCKS="$2"; shift 2 ;;
        --aa-blocks)      AA_BLOCKS="$2"; shift 2 ;;
        --runs)           RUNS="$2"; shift 2 ;;
        --prompt-len|--prompt-tokens) PROMPT_LEN="$2"; shift 2 ;;
        --max-tokens|--output-cap)    MAX_TOKENS="$2"; shift 2 ;;
        --sampled)        SAMPLED=1; shift ;;
        --temp)           TEMP="$2"; shift 2 ;;
        --top-k)          TOP_K="$2"; shift 2 ;;
        --top-p)          TOP_P="$2"; shift 2 ;;
        --repeat-penalty) REPEAT_PENALTY="$2"; shift 2 ;;
        --seed)           SEED="$2"; shift 2 ;;
        --geomean)        GEOMEAN=1; shift ;;
        --timeout)        TIMEOUT_SEC="$2"; shift 2 ;;
        --out)            OUT_JSON="$2"; shift 2 ;;
        --dry-run)        DRY_RUN=1; shift ;;
        --allow-mock)     ALLOW_MOCK=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

python3 - "$BUILD_A" "$BUILD_B" "$TARGET_A" "$TARGET_B" "$ENV_A" "$ENV_B" \
          "$BLOCKS" "$AA_BLOCKS" "$RUNS" "$PROMPT_LEN" "$MAX_TOKENS" \
          "$SAMPLED" "$TEMP" "$TOP_K" "$TOP_P" "$REPEAT_PENALTY" "$SEED" \
          "$GEOMEAN" "$TIMEOUT_SEC" "$OUT_JSON" "$DRY_RUN" "$ALLOW_MOCK" <<'PYEOF'
import glob
import hashlib
import json
import math
import os
import subprocess
import sys

(
    build_a, build_b, target_a, target_b, env_a_s, env_b_s,
    blocks_s, aa_blocks_s, runs_s, prompt_len_s, max_tokens_s,
    sampled_s, temp_s, top_k_s, top_p_s, rp_s, seed_s,
    geomean_s, timeout_s, out_json, dry_run_s, allow_mock_s
) = sys.argv[1:23]

dry_run = (dry_run_s == "1")
allow_mock = (allow_mock_s == "1")
sampled = (sampled_s == "1")
geomean = (geomean_s == "1")
blocks = max(1, min(16, int(blocks_s)))
aa_blocks = max(0, min(16, int(aa_blocks_s)))
runs = max(1, int(runs_s))
timeout_sec = max(1.0, float(timeout_s))

if "," in target_a and not target_b:
    target_a, target_b = target_a.split(",", 1)
if not target_b:
    target_b = target_a

if not build_a or not build_b or not target_a:
    sys.stderr.write("ERROR: --build-a, --build-b, and --target are required\n")
    sys.exit(2)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_env_spec(spec):
    out = {}
    if not spec:
        return out
    if spec.endswith(","):
        raise ValueError(f"invalid trailing comma in env spec: {spec!r}")
    for item in spec.split(","):
        if "=" not in item:
            raise ValueError(f"invalid env item {item!r} (expected K=V)")
        k, v = item.split("=", 1)
        if not k:
            raise ValueError(f"empty key in env spec: {spec!r}")
        out[k] = v
    return out


def inspect_build_dir(bdir, label):
    abs_dir = os.path.abspath(bdir)
    bench_bin = os.path.join(abs_dir, "tripi-bench")
    if not os.path.isfile(bench_bin) or not os.access(bench_bin, os.X_OK):
        raise RuntimeError(f"build-{label}: missing executable tripi-bench in {abs_dir}")

    dsos = sorted(glob.glob(os.path.join(abs_dir, "libtripi_*.so*")))
    spvs = sorted(glob.glob(os.path.join(abs_dir, "*.spv")))
    if not allow_mock:
        req = ["libtripi_engine.so", "libtripi_runtime_int.so", "libtripi_v4.so", "libtripi_npu.so"]
        missing = [r for r in req if not os.path.exists(os.path.join(abs_dir, r))]
        if missing:
            raise RuntimeError(
                f"build-{label}: missing required private DSOs in {abs_dir}: {missing} "
                f"(pass --allow-mock only for host self-tests)"
            )

    dso_hashes = {}
    for p in dsos:
        if os.path.isfile(p) and not os.path.islink(p):
            dso_hashes[os.path.basename(p)] = sha256_file(p)
    spv_hashes = {}
    for p in spvs:
        if os.path.isfile(p):
            spv_hashes[os.path.basename(p)] = sha256_file(p)

    return {
        "dir": abs_dir,
        "bench_bin": bench_bin,
        "bench_sha256": sha256_file(bench_bin),
        "dso_count": len(dso_hashes),
        "dso_sha256": dso_hashes,
        "spv_count": len(spv_hashes),
        "spv_sha256": spv_hashes,
    }


def build_child_args(bench_bin, target_id):
    cmd = [bench_bin, "--child", target_id, "--runs", str(runs)]
    if prompt_len_s:
        cmd.extend(["--prompt-len", prompt_len_s])
    if max_tokens_s:
        cmd.extend(["--max-tokens", max_tokens_s])
    if sampled:
        cmd.append("--sampled")
    if temp_s:
        cmd.extend(["--temp", temp_s])
    if top_k_s:
        cmd.extend(["--top-k", top_k_s])
    if top_p_s:
        cmd.extend(["--top-p", top_p_s])
    if rp_s:
        cmd.extend(["--repeat-penalty", rp_s])
    if seed_s:
        cmd.extend(["--seed", seed_s])
    if geomean:
        cmd.append("--geomean")
    return cmd


def run_slot(rev_meta, target_id, env_overrides):
    cmd = build_child_args(rev_meta["bench_bin"], target_id)
    env = os.environ.copy()
    # Strictly isolate private DSOs and SPIR-V shaders to this revision's build directory.
    env["LD_LIBRARY_PATH"] = rev_meta["dir"]
    env["TRIPI_SPV_DIR"] = rev_meta["dir"]
    env.update(env_overrides)

    # Graceful SIGTERM only on timeout (never SIGKILL against potentially PanVK-active processes).
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        out_s, err_s = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        raise RuntimeError(f"slot timed out after {timeout_sec:.1f}s (sent SIGTERM; pid={proc.pid})")
    if proc.returncode != 0:
        raise RuntimeError(f"tripi-bench failed rc={proc.returncode}: {(err_s or '').strip()[-240:]}")
    try:
        doc = json.loads(out_s)
    except Exception as exc:
        raise RuntimeError(f"failed to parse tripi-bench JSON output: {exc}")
    return doc


def student_t95(df):
    tbl = [
        0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ]
    if df <= 0:
        return 12.706
    if df <= 30:
        return tbl[df]
    return 1.960


def median_vals(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if (n & 1) else 0.5 * (s[n // 2 - 1] + s[n // 2])


def summarize_paired_pct(diffs):
    n = len(diffs)
    if n == 0:
        return {"mean_pct": 0.0, "med_pct": 0.0, "sd_pct": 0.0, "ci95_lo_pct": 0.0, "ci95_hi_pct": 0.0}
    mean_v = sum(diffs) / float(n)
    med_v = median_vals(diffs)
    if n > 1:
        sd_v = math.sqrt(sum((d - mean_v) ** 2 for d in diffs) / float(n - 1))
    else:
        sd_v = 0.0
    se_v = sd_v / math.sqrt(float(n))
    half = student_t95(n - 1) * se_v
    return {
        "mean_pct": round(mean_v, 3),
        "med_pct": round(med_v, 3),
        "sd_pct": round(sd_v, 3),
        "ci95_lo_pct": round(mean_v - half, 3),
        "ci95_hi_pct": round(mean_v + half, 3),
    }


def extract_controls(doc):
    es = doc.get("effective_sampling") or {}
    ec = doc.get("effective_controls") or {}
    return {
        "prompt_hash": doc.get("prompt_hash", ""),
        "prompt_tokens": doc.get("prompt_tokens"),
        "sampling_mode": es.get("mode", "greedy"),
        "seed": es.get("seed", 42),
        "output_cap": ec.get("effective_output_cap", doc.get("tg_tokens")),
        "realized_output_med": ec.get("realized_output_med"),
        "early_stop_runs": ec.get("early_stop_runs"),
    }


try:
    env_a = parse_env_spec(env_a_s)
    env_b = parse_env_spec(env_b_s)
    meta_a = inspect_build_dir(build_a, "a")
    meta_b = inspect_build_dir(build_b, "b")
except Exception as exc:
    sys.stderr.write(f"[rev-ab] ERR {exc}\n")
    sys.exit(2)

schedule = []
for b in range(aa_blocks):
    schedule.append({"phase": "aa_calibration", "block": b, "order": ["A", "A"]})
for b in range(blocks):
    order = ["B", "A", "A", "B"] if (b & 1) else ["A", "B", "B", "A"]
    schedule.append({"phase": "ab_interleaved", "block": b, "order": order})

if dry_run:
    plan = {
        "mode": "rev_ab_compare_dry_run",
        "design": "ABBA_BAAB",
        "revision_a": meta_a,
        "revision_b": meta_b,
        "target_a": target_a,
        "target_b": target_b,
        "env_a": env_a,
        "env_b": env_b,
        "runs_per_slot": runs,
        "aa_blocks": aa_blocks,
        "ab_blocks": blocks,
        "ab_pairs": blocks * 2,
        "controls": {
            "prompt_len": int(prompt_len_s) if prompt_len_s else None,
            "max_tokens": int(max_tokens_s) if max_tokens_s else None,
            "sampled": sampled,
            "temp": float(temp_s) if temp_s else None,
            "seed": int(seed_s) if seed_s else None,
        },
        "schedule": schedule,
        "pass": True,
    }
    text = json.dumps(plan, indent=2) + "\n"
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            f.write(text)
    sys.stdout.write(text)
    sys.exit(0)

raw_samples = []
aa_diffs_tg = []
ref_ctrl = None
prompt_hash_match = True
controls_match = True

def check_controls(ctrl):
    global ref_ctrl, prompt_hash_match, controls_match
    if not ctrl["prompt_hash"]:
        prompt_hash_match = False
    if ref_ctrl is None:
        ref_ctrl = ctrl
        return
    if ctrl["prompt_hash"] != ref_ctrl["prompt_hash"]:
        prompt_hash_match = False
    for key in ("prompt_tokens", "sampling_mode", "seed", "output_cap"):
        if ctrl.get(key) != ref_ctrl.get(key):
            controls_match = False

try:
    for b in range(aa_blocks):
        d0 = run_slot(meta_a, target_a, env_a)
        d1 = run_slot(meta_a, target_a, env_a)
        c0, c1 = extract_controls(d0), extract_controls(d1)
        check_controls(c0)
        check_controls(c1)
        raw_samples.append({"phase": "aa", "block": b, "slot": 0, "rev": "A", "tg_med_tps": d0.get("tg_med_tps"), "pp_med_tps": d0.get("pp_med_tps"), "ttft_med_ms": d0.get("ttft_med_ms"), "controls": c0})
        raw_samples.append({"phase": "aa", "block": b, "slot": 1, "rev": "A", "tg_med_tps": d1.get("tg_med_tps"), "pp_med_tps": d1.get("pp_med_tps"), "ttft_med_ms": d1.get("ttft_med_ms"), "controls": c1})
        tg0 = float(d0.get("tg_med_tps", 0.0))
        tg1 = float(d1.get("tg_med_tps", 0.0))
        if tg0 <= 0.0 or tg1 <= 0.0:
            raise RuntimeError(f"invalid tg_med_tps in A/A block {b}: {tg0}, {tg1}")
        aa_diffs_tg.append((tg1 - tg0) / tg0 * 100.0)

    aa_mean = sum(aa_diffs_tg) / float(len(aa_diffs_tg)) if aa_diffs_tg else 0.0
    aa_abs_mean = sum(abs(x) for x in aa_diffs_tg) / float(len(aa_diffs_tg)) if aa_diffs_tg else 0.0
    if len(aa_diffs_tg) > 1:
        aa_sd = math.sqrt(sum((x - aa_mean) ** 2 for x in aa_diffs_tg) / float(len(aa_diffs_tg) - 1))
    elif len(aa_diffs_tg) == 1:
        aa_sd = abs(aa_diffs_tg[0])
    else:
        aa_sd = 0.0
    noise_thresh_pct = max(1.5, 2.0 * aa_sd)

    ab_diffs_tg = []
    ab_diffs_pp = []
    ab_diffs_ttft = []
    a_tgs, b_tgs, a_pps, b_pps, a_ttfts, b_ttfts = [], [], [], [], [], []

    for b in range(blocks):
        is_b = [1, 0, 0, 1] if (b & 1) else [0, 1, 1, 0]
        slots = []
        for s_idx in range(4):
            rev = "B" if is_b[s_idx] else "A"
            meta = meta_b if is_b[s_idx] else meta_a
            tid = target_b if is_b[s_idx] else target_a
            env_ov = env_b if is_b[s_idx] else env_a
            doc = run_slot(meta, tid, env_ov)
            ctrl = extract_controls(doc)
            check_controls(ctrl)
            slots.append(doc)
            raw_samples.append({
                "phase": "ab", "block": b, "slot": s_idx, "rev": rev,
                "tg_med_tps": doc.get("tg_med_tps"),
                "pp_med_tps": doc.get("pp_med_tps"),
                "ttft_med_ms": doc.get("ttft_med_ms"),
                "controls": ctrl,
            })

        pa = [1, 2] if (b & 1) else [0, 3]
        pb = [0, 3] if (b & 1) else [1, 2]
        for p_idx in range(2):
            da = slots[pa[p_idx]]
            db = slots[pb[p_idx]]
            tga, tgb = float(da.get("tg_med_tps", 0.0)), float(db.get("tg_med_tps", 0.0))
            ppa, ppb = float(da.get("pp_med_tps", 0.0)), float(db.get("pp_med_tps", 0.0))
            tta, ttb = float(da.get("ttft_med_ms", 0.0)), float(db.get("ttft_med_ms", 0.0))
            if tga <= 0.0 or tgb <= 0.0:
                raise RuntimeError(f"invalid tg_med_tps in A/B block {b}: {tga}, {tgb}")
            a_tgs.append(tga); b_tgs.append(tgb)
            a_pps.append(ppa); b_pps.append(ppb)
            a_ttfts.append(tta); b_ttfts.append(ttb)
            ab_diffs_tg.append((tgb - tga) / tga * 100.0)
            if ppa > 0.0:
                ab_diffs_pp.append((ppb - ppa) / ppa * 100.0)
            if tta > 0.0:
                ab_diffs_ttft.append((ttb - tta) / tta * 100.0)
except Exception as exc:
    sys.stderr.write(f"[rev-ab] ERR {exc}\n")
    sys.exit(1)

tg_stat = summarize_paired_pct(ab_diffs_tg)
pp_stat = summarize_paired_pct(ab_diffs_pp)
ttft_stat = summarize_paired_pct(ab_diffs_ttft)

verdict = "inconclusive"
if not prompt_hash_match:
    verdict = "invalid_prompt_mismatch"
elif not controls_match:
    verdict = "invalid_control_mismatch"
elif tg_stat["mean_pct"] > noise_thresh_pct and tg_stat["ci95_lo_pct"] > 0.0:
    verdict = "keep"
elif tg_stat["mean_pct"] < -noise_thresh_pct and tg_stat["ci95_hi_pct"] < 0.0:
    verdict = "revert"

report = {
    "mode": "rev_ab_compare",
    "design": "ABBA_BAAB",
    "revision_a": meta_a,
    "revision_b": meta_b,
    "target_a": target_a,
    "target_b": target_b,
    "env_a": env_a,
    "env_b": env_b,
    "runs_per_slot": runs,
    "aa_pairs": len(aa_diffs_tg),
    "ab_pairs": len(ab_diffs_tg),
    "prompt_hash": ref_ctrl["prompt_hash"] if ref_ctrl else "",
    "prompt_hash_match": prompt_hash_match,
    "controls_match": controls_match,
    "verified_controls": ref_ctrl,
    "aa_abs_mean_pct": round(aa_abs_mean, 3),
    "aa_sd_pct": round(aa_sd, 3),
    "noise_threshold_pct": round(noise_thresh_pct, 3),
    "mean_a_tg_tps": round(sum(a_tgs) / len(a_tgs), 3),
    "mean_b_tg_tps": round(sum(b_tgs) / len(b_tgs), 3),
    "mean_a_pp_tps": round(sum(a_pps) / len(a_pps), 3),
    "mean_b_pp_tps": round(sum(b_pps) / len(b_pps), 3),
    "mean_a_ttft_ms": round(sum(a_ttfts) / len(a_ttfts), 3),
    "mean_b_ttft_ms": round(sum(b_ttfts) / len(b_ttfts), 3),
    "tg_delta": tg_stat,
    "pp_delta": pp_stat,
    "ttft_delta": ttft_stat,
    "paired_diffs_tg_pct": [round(x, 3) for x in ab_diffs_tg],
    "verdict": verdict,
    "raw_samples": raw_samples,
}

text = json.dumps(report, indent=2) + "\n"
if out_json:
    with open(out_json, "w", encoding="utf-8") as f:
        f.write(text)
sys.stdout.write(text)
sys.exit(0 if (prompt_hash_match and controls_match) else 1)
PYEOF
