#!/usr/bin/env bash
# Host unit test for scripts/run_agent_gauntlet.sh using a local ephemeral Python mock server.
# Verifies: (a) --dry-run, (b) all-pass server run + /health metadata, (c) wrong-tool failure,
# and (d) invalid C syntax failure. Zero external network calls; runs in <3s.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GAUNTLET="${ROOT}/scripts/run_agent_gauntlet.sh"

python3 - "$GAUNTLET" <<'PYEOF'
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading

gauntlet = sys.argv[1]


class MockHandler(http.server.BaseHTTPRequestHandler):
    mode = "all_pass"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {
                "status": "ok",
                "engine": "tripi-pure-c",
                "version": "1.11.0-mock",
                "model": "mock-qwen3.5-35b",
                "arch": "qwen3moe",
                "has_npu": True,
                "has_gpu_head": True,
                "has_mtp": False,
                "has_recall": True,
            })
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n).decode("utf-8"))

        if self.path == "/v1/recall/query":
            q = str(req.get("query", ""))
            if "cmp_span_rank" in q:
                span = {
                    "doc_id": "csrc/tripi_recall_plan.c",
                    "src_line_start": 956,
                    "src_line_end": 966,
                    "idf_score": 4.2,
                    "best_rank": 0,
                    "hit_count": 2,
                    "text": "cmp_span_rank sorts stitched spans by best_rank ASC, idf_score DESC, hit_count DESC.",
                }
            elif "tripi_utf8_snap_boundary" in q:
                span = {
                    "doc_id": "csrc/tripi_recall_plan.c",
                    "src_line_start": 195,
                    "src_line_end": 202,
                    "idf_score": 3.8,
                    "best_rank": 0,
                    "hit_count": 1,
                    "text": "size_t tripi_utf8_snap_boundary(const char *s, size_t byte_len, size_t byte_off)",
                }
            else:
                span = {
                    "doc_id": "csrc/tripi_recall_plan.c",
                    "src_line_start": 1170,
                    "src_line_end": 1200,
                    "idf_score": 4.0,
                    "best_rank": 0,
                    "hit_count": 1,
                    "text": "tripi_recall_compute_budget computes ctx_lim from effective_context_window and reserves gen_headroom.",
                }
            self._send_json(200, {
                "query_ms": 0.4,
                "count": 1,
                "hits": [{"chunk_id": 1, "doc_id": span["doc_id"], "text": span["text"]}],
                "spans": [span],
            })
            return

        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        msgs = req.get("messages", [])
        user_text = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user")

        if req.get("use_recall"):
            if self.mode == "recall_tight_400" and "tripi_recall_budget_probe" in user_text:
                self._send_json(400, {"error": "prompt empty or exceeds model max context length"})
                return
            if "tripi_recall_stitch_and_distill" in user_text:
                ans = "It re-sorts stitched spans by best_rank ASC, idf_score DESC, hit_count DESC."
            elif "UTF-8 codepoint boundary" in user_text:
                ans = "The helper is tripi_utf8_snap_boundary."
            else:
                ans = "tripi_recall_compute_budget reserves clamped gen_headroom against effective_context_window."
            self._send_json(200, {
                "id": "chatcmpl-recall-mock",
                "object": "chat.completion",
                "usage": {"prompt_tokens": 220, "completion_tokens": 18, "total_tokens": 238},
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}],
            })
            return

        if "tripi_spec_econ.h" in user_text:
            if self.mode == "wrong_tool":
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_wrong",
                        "type": "function",
                        "function": {
                            "name": "run_tests",
                            "arguments": json.dumps({"target": "spec_econ"}),
                        },
                    }],
                }
            else:
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_read",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "csrc/tripi_spec_econ.h"}),
                        },
                    }],
                }
        elif "foo.c" in user_text:
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_edit",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": json.dumps({
                            "path": "foo.c",
                            "target": "i <= n",
                            "replacement": "i < n",
                        }),
                    },
                }],
            }
        else:
            if self.mode == "bad_c_syntax":
                code = (
                    "static int clamp_i32(int v, int lo, int hi) {\n"
                    "    if (v < lo) return lo\n"
                    "    if (v > hi) return hi;\n"
                    "    return v;\n"
                    "}\n"
                )
            else:
                code = (
                    "static int clamp_i32(int v, int lo, int hi) {\n"
                    "    if (v < lo) return lo;\n"
                    "    if (v > hi) return hi;\n"
                    "    return v;\n"
                    "}\n"
                )
            msg = {"role": "assistant", "content": code}

        self._send_json(200, {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        })


def run_gauntlet(*extra_args):
    return subprocess.run(
        ["bash", gauntlet, *extra_args],
        capture_output=True,
        text=True,
        timeout=15,
    )


# (a) --dry-run compatibility check
p_dry = run_gauntlet("--dry-run")
assert p_dry.returncode == 0, f"dry-run failed: rc={p_dry.returncode} stderr={p_dry.stderr}"
dry_doc = json.loads(p_dry.stdout)
assert dry_doc["mode"] == "dry_run", dry_doc
assert isinstance(dry_doc["tasks"], list) and len(dry_doc["tasks"]) == dry_doc["n_tasks"]
assert dry_doc["n_passed"] == dry_doc["n_tasks"]
assert dry_doc["pass"] is True

# Start local mock server on ephemeral port 127.0.0.1:0
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
port = server.server_address[1]
base_url = f"http://127.0.0.1:{port}"
t = threading.Thread(target=server.serve_forever, daemon=True)
t.start()

try:
    with tempfile.TemporaryDirectory(prefix="tripi-gauntlet-unit-") as td:
        # (b) All-pass server run with /health metadata + total_latency_ms
        MockHandler.mode = "all_pass"
        out_pass = os.path.join(td, "pass.json")
        p_ok = run_gauntlet("--server-url", base_url, "--timeout", "10", "--out", out_pass)
        assert p_ok.returncode == 0, f"all-pass failed: rc={p_ok.returncode}\nstdout={p_ok.stdout}\nstderr={p_ok.stderr}"
        doc_ok = json.loads(p_ok.stdout)
        assert doc_ok["mode"] == "server", doc_ok
        assert doc_ok["pass"] is True, doc_ok
        assert doc_ok["n_passed"] == doc_ok["n_tasks"], doc_ok
        assert isinstance(doc_ok["total_latency_ms"], (int, float)) and doc_ok["total_latency_ms"] >= 0.0
        srv = doc_ok.get("server") or {}
        assert srv.get("version") == "1.11.0-mock", srv
        assert srv.get("arch") == "qwen3moe", srv
        assert srv.get("model") == "mock-qwen3.5-35b", srv
        assert set(srv.get("accelerators", [])) == {"npu", "gpu_head", "a520_recall"}, srv
        with open(out_pass, "r", encoding="utf-8") as f:
            assert json.load(f) == doc_ok

        # (c) Wrong-tool server response fails with clear reason
        MockHandler.mode = "wrong_tool"
        p_wt = run_gauntlet("--server-url", base_url, "--timeout", "10")
        assert p_wt.returncode != 0, f"wrong_tool unexpectedly passed: {p_wt.stdout}"
        doc_wt = json.loads(p_wt.stdout)
        assert doc_wt["pass"] is False, doc_wt
        r0 = next(r for r in doc_wt["results"] if r["id"] == "tool_read_c_bug")
        assert r0["pass"] is False, r0
        assert "tool mismatch" in r0["reason"], r0

        # (d) Invalid C syntax fails static compile check
        MockHandler.mode = "bad_c_syntax"
        p_bc = run_gauntlet("--server-url", base_url, "--timeout", "10")
        assert p_bc.returncode != 0, f"bad_c_syntax unexpectedly passed: {p_bc.stdout}"
        doc_bc = json.loads(p_bc.stdout)
        assert doc_bc["pass"] is False, doc_bc
        rc = next(r for r in doc_bc["results"] if r["id"] == "code_c_clamp_static_structural")
        assert rc["pass"] is False, rc
        assert "C static check failed" in rc["reason"], rc

        # (e) --recall-eval --dry-run
        p_rdry = run_gauntlet("--recall-eval", "--dry-run")
        assert p_rdry.returncode == 0, f"recall-eval dry-run failed: rc={p_rdry.returncode} stderr={p_rdry.stderr}"
        doc_rdry = json.loads(p_rdry.stdout)
        assert doc_rdry["mode"] == "recall_eval_dry_run", doc_rdry
        assert doc_rdry["recall_eval"] is True and doc_rdry["pass"] is True, doc_rdry
        assert doc_rdry["n_tasks"] >= 3 and doc_rdry["n_passed"] == doc_rdry["n_tasks"], doc_rdry

        # (f) --recall-eval --server-url all-pass
        MockHandler.mode = "all_pass"
        p_rok = run_gauntlet("--recall-eval", "--server-url", base_url, "--timeout", "10")
        assert p_rok.returncode == 0, f"recall-eval server failed: rc={p_rok.returncode}\nstdout={p_rok.stdout}\nstderr={p_rok.stderr}"
        doc_rok = json.loads(p_rok.stdout)
        assert doc_rok["mode"] == "recall_eval_server", doc_rok
        assert doc_rok["pass"] is True, doc_rok
        assert doc_rok["metrics"]["recall_at_k"] == 1.0, doc_rok
        assert doc_rok["metrics"]["span_coverage"] == 1.0, doc_rok
        assert doc_rok["metrics"]["http_200_rate"] == 1.0, doc_rok
        assert doc_rok["metrics"]["task_pass_rate"] == 1.0, doc_rok

        # (g) --recall-eval catches HTTP 400 on tight-context budget
        MockHandler.mode = "recall_tight_400"
        p_r400 = run_gauntlet("--recall-eval", "--server-url", base_url, "--timeout", "10")
        assert p_r400.returncode != 0, f"recall_tight_400 unexpectedly passed: {p_r400.stdout}"
        doc_r400 = json.loads(p_r400.stdout)
        assert doc_r400["pass"] is False, doc_r400
        assert doc_r400["metrics"]["http_200_rate"] < 1.0, doc_r400
finally:
    server.shutdown()
    server.server_close()

print("PASS: test_gauntlet_unit (dry_run, all_pass+health, wrong_tool, bad_c_syntax, recall_eval)")
PYEOF
