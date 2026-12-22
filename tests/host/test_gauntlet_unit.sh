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
                "recall_auto": True,
                "recall_min_score": 2.5,
                "effective_context_window": 4096,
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
            elif "tripi_utf8_snap_boundary" in q or "utf8" in q.lower():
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
        last_user = ""
        for m in msgs:
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))

        # Handle R0 matrix requests (identified by conversation_id starting with "r0-")
        conv_id = str(req.get("conversation_id", ""))
        if conv_id.startswith("r0-"):
            is_warm = (len(msgs) > 2)
            base_pt = 90 if is_warm else 60
            cached_toks = 48 if is_warm else 0
            use_rec_val = req.get("use_recall")
            recall_active = (use_rec_val is True) or (use_rec_val is None)
            injected_extra = 45 if recall_active else 0
            pt = base_pt + injected_extra

            if "binary search" in last_user and "O(log n)" in last_user:
                ans = "Binary search halves the remaining search space each step."
            elif "auxiliary space complexity" in last_user:
                ans = "O(1) constant auxiliary space."
            elif "alpha, beta, gamma" in last_user:
                ans = "ALPHA, BETA, GAMMA"
            elif "reverse the order" in last_user:
                ans = "GAMMA, BETA, ALPHA"
            elif "TRIPI_LOCAL_MAGIC_CONST" in last_user:
                ans = "0x5A3C"
            elif "calc_ring_stride" in last_user:
                ans = "64"
            elif "sizeof(uint32_t)" in last_user:
                ans = "4 bytes."
            elif "header defines uint32_t" in last_user:
                ans = "<stdint.h>"
            elif "tripi_recall_stitch_and_distill" in last_user:
                ans = "best_rank ASC, idf_score DESC, hit_count DESC" if recall_active else "unknown without source"
            elif "cmp_span_rank" in last_user:
                ans = "idf_score breaks ties." if recall_active else "unknown"
            elif "UTF-8 codepoint boundary" in last_user or "cutting a multibyte UTF-8" in last_user:
                ans = "tripi_utf8_snap_boundary" if recall_active else "unknown"
            elif "return type does tripi_utf8_snap_boundary" in last_user:
                ans = "size_t" if recall_active else "unknown"
            elif "tripi_recall_compute_budget" in last_user or "overflowing the active model window" in last_user:
                ans = "tripi_recall_compute_budget reserves gen_headroom against effective_context_window." if recall_active else "unknown"
            elif "bounds ctx_lim" in last_user:
                ans = "effective_context_window" if recall_active else "unknown"
            else:
                ans = "ok"

            usage_obj = {
                "prompt_tokens": pt,
                "completion_tokens": 8,
                "total_tokens": pt + 8,
                "prompt_tokens_details": {"cached_tokens": cached_toks},
            }
            tstats_obj = {
                "pp_tps": 500.0,
                "decode_tps": 40.0,
                "ttft_ms": 12.5 if not is_warm else 4.2,
                "toks_per_pass": 1.0,
                "prefix_hit": is_warm,
            }
            if recall_active:
                tstats_obj["recall"] = {
                    "injected": True,
                    "top_score": 4.1,
                    "query_ms": 0.65,
                    "sources": ["csrc/tripi_recall_plan.c"],
                }

            if req.get("stream"):
                chunks = [
                    {"id": "chatcmpl-r0", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
                    {"id": "chatcmpl-r0", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": ans}, "finish_reason": None}]},
                    {"id": "chatcmpl-r0", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": None, "tripi_stats": tstats_obj},
                    {"id": "chatcmpl-r0", "object": "chat.completion.chunk", "choices": [], "usage": usage_obj},
                ]
                raw = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                raw_b = raw.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw_b)))
                self.end_headers()
                self.wfile.write(raw_b)
                return

            self._send_json(200, {
                "id": "chatcmpl-r0-sync",
                "object": "chat.completion",
                "usage": usage_obj,
                "tripi_stats": tstats_obj,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}],
            })
            return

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

        # (h) --recall-eval-matrix --dry-run (validates 5 query classes, 3 preserved tasks, null unmeasured metrics)
        dry_jsonl = os.path.join(td, "matrix_dry.jsonl")
        p_mdry = run_gauntlet("--recall-eval-matrix", "--dry-run", "--out-jsonl", dry_jsonl)
        assert p_mdry.returncode == 0, f"matrix dry-run failed: rc={p_mdry.returncode} stderr={p_mdry.stderr}"
        doc_mdry = json.loads(p_mdry.stdout)
        assert doc_mdry["mode"] == "recall_eval_matrix_dry_run" and doc_mdry["pass"] is True, doc_mdry
        assert len(doc_mdry["query_classes"]) == 5, doc_mdry
        assert len(doc_mdry["preserved_existing_tasks"]) == 3, doc_mdry
        assert doc_mdry["modes"] == ["disabled", "auto", "explicit"], doc_mdry
        assert doc_mdry["n_turns_planned"] == doc_mdry["n_tasks"] * 2 * 3, doc_mdry
        with open(dry_jsonl, "r", encoding="utf-8") as jf:
            dry_lines = [json.loads(line) for line in jf if line.strip()]
        assert len(dry_lines) == doc_mdry["n_turns_planned"]
        # Verify dry-run NEVER fabricates scores or timings
        for rec in dry_lines:
            assert rec["task_success"] is None
            assert rec["query_ms"] is None and rec["client_ttft_ms"] is None and rec["completion_ms"] is None
            assert rec["injected_tokens"] is None and rec["cached_prefix"] is None and rec["uncached_prompt_len"] is None

        # (i) --recall-eval-matrix live SSE run against mock server + JSONL verification
        MockHandler.mode = "all_pass"
        live_jsonl = os.path.join(td, "matrix_live.jsonl")
        live_json = os.path.join(td, "matrix_live.json")
        p_mlive = run_gauntlet("--recall-eval-matrix", "--server-url", base_url, "--timeout", "10",
                               "--out", live_json, "--out-jsonl", live_jsonl)
        assert p_mlive.returncode == 0, f"matrix live failed: rc={p_mlive.returncode}\nstdout={p_mlive.stdout}\nstderr={p_mlive.stderr}"
        doc_mlive = json.loads(p_mlive.stdout)
        assert doc_mlive["mode"] == "recall_eval_matrix_server" and doc_mlive["pass"] is True
        assert doc_mlive["all_http_200"] is True
        with open(live_jsonl, "r", encoding="utf-8") as jf:
            live_lines = [json.loads(line) for line in jf if line.strip()]
        assert len(live_lines) == doc_mlive["n_records"] and len(live_lines) == doc_mlive["n_tasks"] * 2 * 3
        # Verify cold vs warm cached_prefix & uncached_prompt_len, exact injected_tokens delta, SSE TTFT
        for rec in live_lines:
            assert rec["http_status"] == 200
            assert isinstance(rec["client_ttft_ms"], (int, float)) and rec["client_ttft_ms"] >= 0.0
            assert isinstance(rec["completion_ms"], (int, float)) and rec["completion_ms"] >= rec["client_ttft_ms"]
            assert rec["timing_availability"]["client_ttft_ms"] == "measured_sse"
            if rec["turn_kind"] == "cold":
                assert rec["cached_prefix"] == 0 and rec["prefix_hit"] is False
            else:
                assert rec["cached_prefix"] == 48 and rec["prefix_hit"] is True
            assert rec["uncached_prompt_len"] == rec["prompt_tokens"] - rec["cached_prefix"]
            if rec["mode"] == "disabled":
                assert rec["injected_tokens"] == 0
                assert rec["query_ms"] is None
            else:
                assert rec["injected_tokens"] == 45 and rec["injected_tokens_source"] == "delta_vs_disabled"
                assert isinstance(rec["query_ms"], (int, float)) and rec["query_ms"] > 0.0
        # Disabled fails external-evidence positives while auto/explicit pass them
        assert doc_mlive["summary_by_mode"]["disabled"]["positive_task_success_rate"] == 0.0
        assert doc_mlive["summary_by_mode"]["auto"]["positive_task_success_rate"] == 1.0
        assert doc_mlive["summary_by_mode"]["explicit"]["positive_task_success_rate"] == 1.0
        assert doc_mlive["summary_by_mode"]["explicit"]["mean_positive_retrieval_coverage"] == 1.0

        # (j) --recall-eval-matrix --no-stream explicitly marks client_ttft_ms as null/unavailable
        p_mns = run_gauntlet("--recall-eval-matrix", "--server-url", base_url, "--timeout", "10",
                             "--modes", "disabled,explicit", "--no-stream")
        assert p_mns.returncode == 0, f"matrix no-stream failed: {p_mns.stderr}"
        doc_mns = json.loads(p_mns.stdout)
        assert doc_mns["streaming_enabled"] is False
        for rec in doc_mns["records"]:
            assert rec["client_ttft_ms"] is None
            assert rec["timing_availability"]["client_ttft_ms"] == "unavailable_non_streaming"
            assert isinstance(rec["completion_ms"], (int, float))
finally:
    server.shutdown()
    server.server_close()

print("PASS: test_gauntlet_unit (dry_run, all_pass+health, wrong_tool, bad_c_syntax, recall_eval, recall_eval_matrix)")
PYEOF
