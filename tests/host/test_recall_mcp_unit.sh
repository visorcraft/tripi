#!/bin/bash
# Host-native unit test for scripts/tripi_recall_mcp.py over stdio JSON-RPC pipes
# against a local stdlib HTTP mock server (zero external dependencies).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)

python3 - "$REPO/scripts/tripi_recall_mcp.py" << 'PY'
import http.server
import json
import subprocess
import sys
import threading

mcp_script = sys.argv[1]
received = []

class MockTriPiHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        auth = self.headers.get("Authorization", "")
        received.append((self.path, auth, body))

        if self.path == "/v1/recall/query":
            if body.get("query") == "__FAIL_503__":
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":"recall disabled"}')
                return
            resp = {"query_ms": 1.2, "count": 1, "hits": [{"doc_id": "csrc/tripi_recall_plan.c", "src_line_start": 10, "src_line_end": 20, "text": "ok"}]}
        elif self.path == "/v1/recall/ingest":
            resp = {"status": "ok", "chunks_ingested": 2, "total_chunks": 10, "ingest_ms": 0.5}
        elif self.path == "/v1/recall/compress":
            resp = {"archive_id": "arc_1_deadbeef", "tool_name": body.get("tool_name", "tool"), "was_compressed": True, "compressed_text": "summary"}
        elif self.path == "/v1/recall/range":
            resp = {"archive_id": body.get("archive_id"), "start_line": 1, "end_line": 5, "text": "L1..L5"}
        elif self.path == "/v1/recall/reindex":
            resp = {"status": "ok", "files_scanned": 5, "files_indexed": 1, "files_unchanged": 4, "files_deleted": 0}
        else:
            self.send_response(404)
            self.end_headers()
            return

        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockTriPiHandler)
port = srv.server_address[1]
th = threading.Thread(target=srv.serve_forever, daemon=True)
th.start()

try:
    proc = subprocess.Popen(
        [sys.executable, mcp_script, "--url", f"http://127.0.0.1:{port}", "--api-key", "secret123"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "tripi_utf8_snap_boundary", "top_k": 4}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "recall_ingest", "arguments": {"doc_id": "notes.md", "text": "hello world"}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "recall_compress", "arguments": {"tool_name": "make", "text": "ERROR: fail"}}},
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "recall_read_range", "arguments": {"archive_id": "arc_1_deadbeef", "start_line": 1, "end_line": 5}}},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": "csrc", "prune": True}}},
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "__FAIL_503__"}}},
        {"jsonrpc": "2.0", "id": 10, "method": "unknown/method"},
    ]
    inp = "\n".join(json.dumps(r) for r in reqs) + "\n"
    out, err = proc.communicate(inp, timeout=15)
    assert proc.returncode == 0, f"mcp exited {proc.returncode}, stderr={err}"
    assert err == "", f"unexpected stderr: {err}"

    lines = [json.loads(l) for l in out.strip().splitlines() if l.strip()]
    assert len(lines) == 10, f"expected 10 responses (1 notification skipped), got {len(lines)}"

    by_id = {m["id"]: m for m in lines}
    assert by_id[1]["result"]["serverInfo"]["name"] == "tripi-recall"
    assert by_id[2]["result"] == {}
    tool_names = [t["name"] for t in by_id[3]["result"]["tools"]]
    assert tool_names == ["recall_search", "recall_ingest", "recall_compress", "recall_read_range", "recall_reindex"], tool_names

    for rid in (4, 5, 6, 7, 8):
        assert by_id[rid]["result"]["isError"] is False, f"id={rid} failed: {by_id[rid]}"
    assert by_id[9]["result"]["isError"] is True, "expected isError=True on HTTP 503"
    assert by_id[10]["error"]["code"] == -32601, f"expected -32601, got {by_id[10]}"

    # Verify Bearer auth header forwarded on every call
    assert len(received) == 6
    for path, auth, _ in received:
        assert auth == "Bearer secret123", f"missing Bearer auth on {path}: {auth}"

    print("PASS: test_recall_mcp_unit (initialize, ping, tools/list, 5 tools + 503 error + -32601 + Bearer auth)")
finally:
    srv.shutdown()
PY
