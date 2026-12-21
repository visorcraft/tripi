#!/usr/bin/env bash
# Fixed multi-step coding & tool-call E2E validation gate for TriPi (Guru #1 / Item #8).
# Runs deterministic greedy (temperature=0) multi-turn coding/tool-calling tasks against
# tripi-server (OpenAI /v1/chat/completions) or tripi-cli and emits a pass/fail JSON report.
set -euo pipefail

SERVER_URL="${TRIPI_SERVER_URL:-}"
CLI_BIN="${TRIPI_CLI_BIN:-./build/tripi-cli}"
MODEL_PATH="${TRIPI_MODEL_PATH:-}"
OUT_JSON="${TRIPI_GAUNTLET_OUT:-}"
MAX_TOKENS=256
TIMEOUT_SEC="${TRIPI_GAUNTLET_TIMEOUT:-180}"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: scripts/run_agent_gauntlet.sh [options]
  --server-url URL   Target tripi-server base URL (e.g. http://127.0.0.1:8080)
  --cli PATH         Target tripi-cli binary (used when --server-url is unset)
  --model PATH       Model GGUF path (required for --cli mode)
  --max-tokens N     Max new tokens per turn (default: 256)
  --timeout SEC      Per-request HTTP / CLI timeout in seconds (default: 180)
  --out FILE         Write JSON summary report to FILE
  --dry-run          Validate task definitions and exit 0 without calling a model
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --server-url) SERVER_URL="$2"; shift 2 ;;
        --cli)        CLI_BIN="$2"; shift 2 ;;
        --model)      MODEL_PATH="$2"; shift 2 ;;
        --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
        --timeout)    TIMEOUT_SEC="$2"; shift 2 ;;
        --out)        OUT_JSON="$2"; shift 2 ;;
        --dry-run)    DRY_RUN=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *)            echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

python3 - "$SERVER_URL" "$CLI_BIN" "$MODEL_PATH" "$MAX_TOKENS" "$OUT_JSON" "$DRY_RUN" "$TIMEOUT_SEC" <<'PYEOF'
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

server_url, cli_bin, model_path, max_tokens_s, out_json, dry_run_s, timeout_s = sys.argv[1:8]
max_tokens = int(max_tokens_s)
timeout_sec = max(1.0, float(timeout_s))
dry_run = (dry_run_s == "1")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a source file by path",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a target snippet in a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run a named unit test target",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                },
                "required": ["target"],
            },
        },
    },
]

# Fixed deterministic multi-step coding & tool-call gauntlet
TASKS = [
    {
        "id": "tool_read_c_bug",
        "kind": "tool_call",
        "messages": [
            {"role": "system", "content": "You are a concise C systems engineer. Use tools when needed."},
            {"role": "user", "content": "Inspect csrc/tripi_spec_econ.h to check the hysteresis threshold."},
        ],
        "expected_tool": "read_file",
        "expected_arg_keys": ["path"],
        "expected_arg_exact": {"path": "csrc/tripi_spec_econ.h"},
    },
    {
        "id": "tool_multistep_edit_after_read",
        "kind": "tool_call",
        "messages": [
            {"role": "system", "content": "You are a concise C systems engineer. Use tools to apply fixes."},
            {"role": "user", "content": "Fix the off-by-one bug in foo.c where `i <= n` should be `i < n`."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"foo.c\"}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "int sum(const int *a, int n) { int s = 0; for (int i = 0; i <= n; i++) s += a[i]; return s; }",
            },
        ],
        "expected_tool": "edit_file",
        "expected_arg_keys": ["path", "target", "replacement"],
        "expected_arg_exact": {"path": "foo.c"},
        "expected_arg_contains": {"target": "i <= n", "replacement": "i < n"},
        "source_snippet": "int sum(const int *a, int n) { int s = 0; for (int i = 0; i <= n; i++) s += a[i]; return s; }",
        "expected_patched_contains": "for (int i = 0; i < n; i++)",
        "expected_patched_absent": "i <= n",
    },
    {
        "id": "code_c_clamp_static_structural",
        "kind": "code_text",
        "check_type": "static_syntax_structural",
        "messages": [
            {"role": "system", "content": "Return only valid C11 code with no markdown fences."},
            {
                "role": "user",
                "content": "Write a static C function `int clamp_i32(int v, int lo, int hi)` that returns lo if v < lo, hi if v > hi, else v.",
            },
        ],
        "required_tokens": ["clamp_i32", "return", "lo", "hi"],
    },
]

if dry_run:
    report = {
        "mode": "dry_run",
        "tasks": [t["id"] for t in TASKS],
        "n_tasks": len(TASKS),
        "n_passed": len(TASKS),
        "pass": True,
    }
    text = json.dumps(report, indent=2) + "\n"
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            f.write(text)
    sys.stdout.write(text)
    sys.exit(0)


def fetch_server_health(base_url):
    url = base_url.rstrip("/") + "/health"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=min(timeout_sec, 10.0)) as resp:
            h = json.loads(resp.read().decode("utf-8"))
        if not isinstance(h, dict):
            h = {}
        accels = h.get("accelerators")
        if not isinstance(accels, list):
            accels = []
            for flag, label in (
                ("has_npu", "npu"),
                ("has_gpu_head", "gpu_head"),
                ("vision_gpu_active", "vision_gpu"),
                ("vpu_enabled", "vpu"),
                ("has_mtp", "mtp"),
                ("has_recall", "a520_recall"),
            ):
                if h.get(flag):
                    accels.append(label)
        return {
            "version": h.get("version", "unknown"),
            "arch": h.get("arch", "unknown"),
            "model": h.get("model", "unknown"),
            "accelerators": accels,
        }
    except Exception as exc:
        return {
            "version": "unknown",
            "arch": "unknown",
            "model": "unknown",
            "accelerators": [],
            "health_error": str(exc),
        }


def call_server(messages, use_tools, resolved_model="default"):
    url = server_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": resolved_model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if use_tools:
        payload["tools"] = TOOLS
        payload["tool_choice"] = "required"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.monotonic() - t0) * 1e3
    msg = body["choices"][0]["message"]
    return msg, dt_ms


def call_cli(messages):
    if not model_path:
        raise RuntimeError("--model is required in --cli mode")
    prompt = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages) + "\nassistant:"
    cmd = [cli_bin, "-m", model_path, "-p", prompt, "-n", str(max_tokens), "--temp", "0"]
    t0 = time.monotonic()
    # Use Popen + SIGTERM (never SIGKILL) to respect PanVK GPU process safety on CIX P1.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout_s, stderr_s = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        raise RuntimeError(f"CLI command timed out after {timeout_sec:.1f}s (sent SIGTERM)")
    dt_ms = (time.monotonic() - t0) * 1e3
    if proc.returncode != 0:
        raise RuntimeError(f"CLI exited with code {proc.returncode}: {(stderr_s or '').strip()[:200]}")
    raw = stdout_s
    # Strip echoed prompt / CLI flags so an echo stub cannot pass by repeating the prompt
    if prompt in raw:
        raw = raw.split(prompt, 1)[1]
    elif "-p " in raw and "--temp" in raw:
        raw = ""
    return {"content": raw.strip(), "tool_calls": []}, dt_ms


def validate_c_clamp(code_text):
    """Static syntax + structural check only (NEVER executes untrusted model-generated binaries)."""
    import re
    import shutil
    import tempfile

    cleaned = re.sub(r"^```[a-zA-Z0-9_]*\s*|\s*```$", "", code_text.strip(), flags=re.MULTILINE)
    sig_re = re.compile(
        r"\bint\s+clamp_i32\s*\(\s*int\s+\w+\s*,\s*int\s+\w+\s*,\s*int\s+\w+\s*\)\s*\{",
        flags=re.DOTALL,
    )
    if not sig_re.search(cleaned) or "return" not in cleaned:
        return False, "missing C function definition for int clamp_i32(int, int, int)"
    if not (re.search(r"[<>]=?", cleaned) and "lo" in cleaned and "hi" in cleaned):
        return False, "clamp_i32 body missing lo/hi bounds comparison"
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return False, "missing required C compiler (cc/gcc/clang) for static syntax verification"
    # Compile-only syntax + typecheck (zero execution of untrusted model output)
    check_tu = (
        cleaned
        + "\nstatic int _gauntlet_sig_check(void) { return clamp_i32(0, -1, 1); }\n"
    )
    with tempfile.TemporaryDirectory(prefix="tripi-gauntlet-") as td:
        src = os.path.join(td, "clamp.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write(check_tu)
        cproc = subprocess.run(
            [cc, "-std=c11", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", src],
            capture_output=True, text=True, timeout=30,
        )
        if cproc.returncode != 0:
            return False, f"C static check failed: {cproc.stderr.strip()[:160]}"
    return True, ""


def extract_cli_tool_call(content):
    import re
    # Match <tool_call>{...}</tool_call> or raw JSON object {"name":..., "arguments":...}
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.DOTALL)
    cand = m.group(1) if m else content.strip()
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
            return obj
    except Exception:
        pass
    return None


server_meta = fetch_server_health(server_url) if server_url else None
resolved_model = model_path or (
    server_meta.get("model")
    if server_meta and server_meta.get("model") and server_meta.get("model") != "unknown"
    else "default"
)

results = []
n_passed = 0
for task in TASKS:
    use_tools = (task["kind"] == "tool_call") and bool(server_url)
    ok = False
    reason = ""
    dt_ms = 0.0
    t_task0 = time.monotonic()
    try:
        if server_url:
            msg, dt_ms = call_server(task["messages"], use_tools, resolved_model)
        else:
            msg, dt_ms = call_cli(task["messages"])
        if task["kind"] == "tool_call":
            if server_url:
                tcs = msg.get("tool_calls") or []
                fn = tcs[0].get("function", {}) if tcs else None
            else:
                fn = extract_cli_tool_call(msg.get("content") or "")
            if not fn:
                reason = "missing structured tool_call"
            else:
                name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(args, dict):
                    reason = "tool arguments not a JSON object"
                elif name != task["expected_tool"]:
                    reason = f"tool mismatch: got {name!r}, expected {task['expected_tool']!r}"
                elif not all(k in args for k in task["expected_arg_keys"]):
                    reason = f"missing required arg keys in {args!r}"
                else:
                    bad = None
                    for ek, ev in (task.get("expected_arg_exact") or {}).items():
                        got_v = args.get(ek)
                        if not isinstance(got_v, str) or got_v.strip() != ev:
                            bad = f"arg {ek!r} mismatch: got {got_v!r}, expected {ev!r}"
                            break
                    if not bad:
                        for ck, cv in (task.get("expected_arg_contains") or {}).items():
                            got_v = args.get(ck)
                            if not isinstance(got_v, str) or cv not in got_v:
                                bad = f"arg {ck!r} missing {cv!r}: got {got_v!r}"
                                break
                    if not bad and task.get("source_snippet"):
                        tgt = args.get("target")
                        rep = args.get("replacement")
                        src = task["source_snippet"]
                        if not isinstance(tgt, str) or not isinstance(rep, str) or tgt not in src:
                            bad = f"edit target {tgt!r} not found in source_snippet"
                        else:
                            patched = src.replace(tgt, rep, 1)
                            exp_in = task.get("expected_patched_contains")
                            exp_out = task.get("expected_patched_absent")
                            if exp_in and exp_in not in patched:
                                bad = f"patched snippet missing {exp_in!r}: {patched!r}"
                            elif exp_out and exp_out in patched:
                                bad = f"patched snippet still contains buggy {exp_out!r}: {patched!r}"
                    if bad:
                        reason = bad
                    else:
                        ok = True
        else:
            content = msg.get("content") or ""
            ok, reason = validate_c_clamp(content)
    except Exception as exc:
        if dt_ms == 0.0:
            dt_ms = (time.monotonic() - t_task0) * 1e3
        reason = f"error: {exc}"
    if ok:
        n_passed += 1
    results.append({
        "id": task["id"],
        "check_type": task.get("check_type", task["kind"]),
        "kind": task["kind"],
        "pass": ok,
        "latency_ms": round(dt_ms, 2),
        "reason": reason,
    })

total_latency_ms = round(sum(r["latency_ms"] for r in results), 2)

report = {
    "mode": "server" if server_url else "cli",
    "target": server_url or cli_bin,
    "timeout_s": timeout_sec,
    "n_tasks": len(TASKS),
    "n_passed": n_passed,
    "total_latency_ms": total_latency_ms,
    "pass": (n_passed == len(TASKS)),
    "results": results,
}
if server_meta is not None:
    report["server"] = server_meta
text = json.dumps(report, indent=2) + "\n"
if out_json:
    with open(out_json, "w", encoding="utf-8") as f:
        f.write(text)
sys.stdout.write(text)
sys.exit(0 if report["pass"] else 1)
PYEOF
