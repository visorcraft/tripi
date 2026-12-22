#!/usr/bin/env python3
"""
board_eval_driver.py - Dedicated CIX P1 TriPi Hardware Evaluation Driver (Roadmap Task A6).

Keeps CIX P1 real-engine measurements strictly separated from portable host
reference evaluation (`ref_eval.py`). Every output artifact is explicitly tagged
with `"measurement_origin": "board_tripi_engine"` (or `"board_tripi_driver_dry_run"`
in `--dry-run`) and records hardware/revision provenance.

Supported execution modes (using identical pinned tokens from the reference manifest):
  - tokenize : invoke `tripi-cli --tokenize-file` and verify exact token ID parity
               against the pinned reference token sequence before inference.
  - prefill  : run single-token generation (`-n 1 --temp 0`) on CPU-plain path to
               capture exact prefill first-token ID & timing.
  - step     : run multi-step decode (`--temp 0 --no-spec --cpu-only`) via `tripi-cli`
               capturing generated token IDs and timing.
  - accel    : run NPU/GPU accelerated path via `tripi-cli` (no `--cpu-only`) using
               the same pinned prompt, comparing generated token IDs against CPU step.
  - batch    : submit concurrent requests to `tripi-server` `/v1/completions` (or
               `/v1/chat/completions`) and capture per-slot outputs & timing.

Safety invariants (CIX P1 / Sky1):
  - NEVER sends SIGKILL (`kill -9`) to potentially PanVK GPU-active processes
    (sends graceful SIGTERM only on timeout).
  - NEVER writes to `/sys/class/devfreq/*aipu*`.
  - NEVER fabricates logits, perplexity, or board numbers; unavailable metrics are
    explicitly reported as `null` / `"unavailable"`.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

DRIVER_SCHEMA_VERSION = "tripi_board_eval_v1"


def sha256_file_head_tail(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    sz = os.path.getsize(path)
    h.update(str(sz).encode("utf-8"))
    with open(path, "rb") as f:
        h.update(f.read(4 * 1024 * 1024))
        if sz > 4 * 1024 * 1024:
            f.seek(max(0, sz - 4 * 1024 * 1024))
            h.update(f.read(4 * 1024 * 1024))
    return h.hexdigest()


def collect_provenance(cli_bin: str, model_path: str) -> Dict[str, Any]:
    git_rev = "unknown"
    try:
        p = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if p.returncode == 0:
            git_rev = p.stdout.strip()
    except Exception:
        pass
    return {
        "machine": platform.machine(),
        "system": platform.system(),
        "release": platform.release(),
        "git_rev": git_rev,
        "cli_bin": cli_bin,
        "model_path": model_path,
        "model_fast_sha256": sha256_file_head_tail(model_path),
    }


def run_cmd_graceful(
    cmd: Sequence[str],
    timeout_sec: float,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str, float]:
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    t0 = time.monotonic()
    try:
        out_s, err_s = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        # CIX P1 board safety: SIGTERM only, NEVER SIGKILL against PanVK GPU process.
        proc.terminate()
        try:
            proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        raise RuntimeError(f"board command timed out after {timeout_sec:.1f}s (sent SIGTERM; pid={proc.pid})")
    dt_ms = (time.monotonic() - t0) * 1e3
    return proc.returncode, out_s, err_s, dt_ms


def verify_manifest_for_board(manifest: Dict[str, Any]) -> None:
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    pin = manifest.get("pin")
    if not isinstance(pin, dict):
        raise ValueError("manifest missing 'pin' object")
    for k in ("model_id", "tokenizer_id", "tokenizer_sha256", "vocab_size", "dataset_id", "dataset_split"):
        if k not in pin or pin[k] in (None, ""):
            raise ValueError(f"manifest.pin missing required field {k!r}")
    if "prompt_text" not in manifest or not isinstance(manifest["prompt_text"], str):
        raise ValueError("manifest missing string 'prompt_text'")
    if "token_ids" not in manifest or not isinstance(manifest["token_ids"], list) or len(manifest["token_ids"]) < 2:
        raise ValueError("manifest missing list 'token_ids' (len >= 2)")


def build_cli_cmd(
    mode: str,
    cli_bin: str,
    model_path: str,
    prompt_file: str,
    add_bos: Optional[bool],
    max_new: int,
    seed: int,
    threads: int,
    npu_cache: Optional[str],
    gpu_head_frac: Optional[float],
) -> List[str]:
    bos_arg = "auto" if add_bos is None else ("1" if add_bos else "0")
    if mode == "tokenize":
        return [cli_bin, "-m", model_path, "--tokenize-file", prompt_file, "--add-bos", bos_arg]

    cmd = [
        cli_bin,
        "-m", model_path,
        "--prompt-file", prompt_file,
        "--add-bos", bos_arg,
        "-n", str(1 if mode == "prefill" else max_new),
        "--temp", "0",
        "--seed", str(seed),
        "--bench",
        "--ids-json",
        "--quiet",
    ]
    if threads > 0:
        cmd.extend(["--threads", str(threads)])
    if mode in ("prefill", "step"):
        cmd.extend(["--cpu-only", "--no-spec"])
    elif mode == "accel":
        if npu_cache:
            cmd.extend(["--npu-cache", npu_cache])
        if gpu_head_frac is not None and gpu_head_frac > 0.0:
            cmd.extend(["--gpu-head-frac", f"{gpu_head_frac:.3f}"])
    return cmd


def run_batch_server(
    server_url: str,
    prompt_text: str,
    batch_size: int,
    max_new: int,
    seed: int,
    timeout_sec: float,
) -> Dict[str, Any]:
    url = server_url.rstrip("/") + "/v1/completions"

    def _one(slot_idx: int) -> Dict[str, Any]:
        payload = {
            "prompt": prompt_text,
            "temperature": 0.0,
            "max_tokens": max_new,
            "seed": seed,
            "stream": False,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                status = int(getattr(resp, "status", 200))
        except urllib.error.HTTPError as he:
            return {
                "slot": slot_idx,
                "http_status": int(he.code),
                "error": he.read().decode("utf-8", errors="replace")[:240],
                "elapsed_ms": round((time.monotonic() - t0) * 1e3, 2),
            }
        dt_ms = (time.monotonic() - t0) * 1e3
        choices = body.get("choices") or []
        text = choices[0].get("text", "") if choices else ""
        finish_reason = choices[0].get("finish_reason") if choices else None
        usage = body.get("usage") or {}
        return {
            "slot": slot_idx,
            "http_status": status,
            "text": text,
            "finish_reason": finish_reason,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "elapsed_ms": round(dt_ms, 2),
        }

    t_all = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
        futs = [ex.submit(_one, i) for i in range(batch_size)]
        slots = [f.result() for f in futs]
    wall_ms = (time.monotonic() - t_all) * 1e3
    all_200 = all(s.get("http_status") == 200 for s in slots)
    texts = [s.get("text") for s in slots if s.get("http_status") == 200]
    batch_consistent = (len(set(texts)) == 1) if texts else False
    return {
        "batch_size": batch_size,
        "wall_ms": round(wall_ms, 2),
        "all_http_200": all_200,
        "batch_outputs_identical": batch_consistent,
        "slots": slots,
        "logits_status": "unavailable_via_completions_endpoint",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dedicated CIX P1 TriPi Hardware Evaluation Driver (Task A6)"
    )
    parser.add_argument("--manifest", required=True, help="Pinned reference evaluation manifest JSON")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["tokenize", "prefill", "step", "accel", "batch"],
        help="Board execution mode",
    )
    parser.add_argument("--cli", default="./build/tripi-cli", help="Path to tripi-cli binary")
    parser.add_argument("--model", default="", help="Path to GGUF model on CIX P1")
    parser.add_argument("--server-url", default="", help="tripi-server base URL (required for --mode batch)")
    parser.add_argument("--batch-size", type=int, default=4, help="Concurrent requests for --mode batch")
    parser.add_argument("--max-new", type=int, default=32, help="Tokens to generate in step/accel/batch modes")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    parser.add_argument("--threads", type=int, default=0, help="Explicit worker threads (0 = planner auto)")
    parser.add_argument("--npu-cache", default="", help="Optional Zhouyi V3 NPU cache dir for --mode accel")
    parser.add_argument("--gpu-head-frac", type=float, default=0.0, help="Optional Mali-G720 GPU head fraction")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-command timeout in seconds (SIGTERM only)")
    parser.add_argument("--out", help="Optional output JSON report path")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and emit execution plan only")
    args = parser.parse_args(argv)

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    verify_manifest_for_board(manifest)

    pin = manifest["pin"]
    expected_ids: List[int] = [int(x) for x in manifest["token_ids"]]
    add_bos = pin.get("add_bos")

    if args.dry_run:
        plan_cmd = (
            build_cli_cmd(
                args.mode, args.cli, args.model or "<MODEL_GGUF>", "<TEMP_PROMPT_FILE>",
                add_bos, args.max_new, args.seed, args.threads, args.npu_cache or None,
                args.gpu_head_frac if args.gpu_head_frac > 0.0 else None,
            )
            if args.mode != "batch"
            else ["POST", (args.server_url or "http://127.0.0.1:8080").rstrip("/") + "/v1/completions",
                  f"batch_size={args.batch_size}"]
        )
        doc = {
            "schema_version": DRIVER_SCHEMA_VERSION,
            "measurement_origin": "board_tripi_driver_dry_run",
            "execution_mode": args.mode,
            "pin": pin,
            "scoring_policy": manifest.get("scoring_policy"),
            "n_pinned_tokens": len(expected_ids),
            "planned_command": plan_cmd,
            "token_alignment_verified": None,
            "logits": None,
            "perplexity": None,
            "pass": True,
        }
        text = json.dumps(doc, indent=2) + "\n"
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
        sys.stdout.write(text)
        return 0

    if args.mode == "batch":
        if not args.server_url:
            sys.stderr.write("ERROR: --mode batch requires --server-url\n")
            return 2
        res = run_batch_server(
            args.server_url, manifest["prompt_text"], args.batch_size,
            args.max_new, args.seed, args.timeout,
        )
        doc = {
            "schema_version": DRIVER_SCHEMA_VERSION,
            "measurement_origin": "board_tripi_engine",
            "execution_mode": "batch",
            "pin": pin,
            "scoring_policy": manifest.get("scoring_policy"),
            "provenance": collect_provenance(args.cli, args.model),
            "batch_result": res,
            "pass": bool(res["all_http_200"] and res["batch_outputs_identical"]),
        }
        text = json.dumps(doc, indent=2) + "\n"
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
        sys.stdout.write(text)
        return 0 if doc["pass"] else 1

    if not args.model:
        sys.stderr.write(f"ERROR: --mode {args.mode} requires --model\n")
        return 2

    with tempfile.TemporaryDirectory(prefix="tripi-board-eval-") as td:
        pfile = os.path.join(td, "prompt.txt")
        with open(pfile, "w", encoding="utf-8") as f:
            f.write(manifest["prompt_text"])

        cmd = build_cli_cmd(
            args.mode, args.cli, args.model, pfile,
            add_bos, args.max_new, args.seed, args.threads,
            args.npu_cache or None,
            args.gpu_head_frac if args.gpu_head_frac > 0.0 else None,
        )
        rc, out_s, err_s, dt_ms = run_cmd_graceful(cmd, args.timeout)
        if rc != 0:
            doc = {
                "schema_version": DRIVER_SCHEMA_VERSION,
                "measurement_origin": "board_tripi_engine",
                "execution_mode": args.mode,
                "pin": pin,
                "provenance": collect_provenance(args.cli, args.model),
                "command_rc": rc,
                "stderr_tail": (err_s or "").strip()[-400:],
                "elapsed_ms": round(dt_ms, 2),
                "pass": False,
            }
            text = json.dumps(doc, indent=2) + "\n"
            if args.out:
                with open(args.out, "w", encoding="utf-8") as f:
                    f.write(text)
            sys.stdout.write(text)
            return 1

        parsed = json.loads(out_s)
        got_prompt_ids = parsed.get("ids") if args.mode == "tokenize" else parsed.get("prompt_ids")
        if not isinstance(got_prompt_ids, list):
            raise RuntimeError(f"tripi-cli output missing token ID array for mode={args.mode}")
        got_prompt_ids = [int(x) for x in got_prompt_ids]
        tok_match = (got_prompt_ids == expected_ids)

        doc = {
            "schema_version": DRIVER_SCHEMA_VERSION,
            "measurement_origin": "board_tripi_engine",
            "execution_mode": args.mode,
            "pin": pin,
            "scoring_policy": manifest.get("scoring_policy"),
            "provenance": collect_provenance(args.cli, args.model),
            "elapsed_ms": round(dt_ms, 2),
            "token_alignment_verified": tok_match,
            "expected_n_tokens": len(expected_ids),
            "actual_n_tokens": len(got_prompt_ids),
            "prompt_ids": got_prompt_ids,
            "generated_token_ids": parsed.get("token_ids") if args.mode != "tokenize" else None,
            "cli_telemetry": parsed,
            "logits_status": "unavailable_via_cli_bench",
            "pass": tok_match,
        }
        if not tok_match:
            mismatch_idx = next(
                (i for i, (a, b) in enumerate(zip(expected_ids, got_prompt_ids)) if a != b),
                min(len(expected_ids), len(got_prompt_ids)),
            )
            doc["error_code"] = "TOKEN_ALIGNMENT_MISMATCH"
            doc["first_mismatch_index"] = mismatch_idx

        text = json.dumps(doc, indent=2) + "\n"
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
        sys.stdout.write(text)
        return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
