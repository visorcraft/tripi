#!/bin/bash
# Host-native unit test for scripts/tripi_recall_mcp.py over stdio JSON-RPC pipes
# against a local stdlib HTTP mock server (zero external dependencies).
# Covers legacy repo fixtures AND R2 explicit tenant/conversation scope isolation.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)

python3 - "$REPO/scripts/tripi_recall_mcp.py" << 'PY'
import hashlib
import http.server
import json
import subprocess
import sys
import threading

mcp_script = sys.argv[1]
received = []

ACME_CONV42_SKEY = hashlib.sha256(b"tripi:recall:v1:conv\x00acme\x00conv-42").hexdigest()[:32]
OTHER_SKEY = hashlib.sha256(b"tripi:recall:v1:conv\x00other_tenant\x00conv-99").hexdigest()[:32]

class MockTriPiHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        hdrs = {
            "Authorization": self.headers.get("Authorization", ""),
            "X-TriPi-Tenant": self.headers.get("X-TriPi-Tenant", ""),
            "X-TriPi-Scope-Mode": self.headers.get("X-TriPi-Scope-Mode", ""),
            "X-TriPi-Conversation-ID": self.headers.get("X-TriPi-Conversation-ID", ""),
        }
        received.append((self.path, hdrs, body))

        if self.path == "/v1/recall/query":
            if body.get("query") == "__FAIL_503__":
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":"recall disabled"}')
                return
            if body.get("query") == "__MIXED_LEAK_TEST__":
                resp = {
                    "query_ms": 1.1,
                    "count": 9,
                    "hits": [
                        {"doc_id": "csrc/tripi_recall_plan.c", "src_line_start": 10, "src_line_end": 20, "text": "repo_ok", "is_private": False},
                        {"doc_id": "csrc/unmarked.c", "src_line_start": 1, "src_line_end": 2, "text": "unmarked_repo_ok"},
                        {"doc_id": "ep::forged_leak", "src_line_start": 1, "src_line_end": 2, "text": "ep_leak", "is_private": True},
                        {"doc_id": f"ep::{ACME_CONV42_SKEY[:16]}::turn_1", "src_line_start": 1, "src_line_end": 3, "text": "own_ep_ok", "is_private": True, "scope_key": ACME_CONV42_SKEY},
                        {"doc_id": "notes.md", "scope_key": OTHER_SKEY, "text": "cross_skey_only_leak"},
                        {"doc_id": "notes.md", "scope_key": OTHER_SKEY, "is_private": True, "text": "cross_skey_priv_leak"},
                        {"doc_id": "notes.md", "scope_key": ACME_CONV42_SKEY, "is_private": True, "text": "acme_skey_ok"},
                        {"doc_id": "notes.md", "tenant_id": "acme", "conv_id": "conv-42", "text": "acme_conv42_ok", "is_private": True},
                        {"doc_id": "notes.md", "tenant_id": "other_tenant", "conv_id": "conv-99", "text": "other_leak", "is_private": True},
                    ],
                }
            elif isinstance(body.get("scope"), dict) and body["scope"].get("mode") == "conversation":
                resp = {
                    "query_ms": 1.2,
                    "count": 1,
                    "hits": [
                        {
                            "doc_id": "private_note.md",
                            "src_line_start": 1,
                            "src_line_end": 5,
                            "text": "scoped_ok",
                            "is_private": True,
                            "scope_key": ACME_CONV42_SKEY,
                        }
                    ],
                }
            else:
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

def run_mcp(extra_args, reqs):
    proc = subprocess.Popen(
        [sys.executable, mcp_script, "--url", f"http://127.0.0.1:{port}"] + extra_args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    inp = "\n".join(json.dumps(r) for r in reqs) + "\n"
    out, err = proc.communicate(inp, timeout=15)
    return proc.returncode, out, err

try:
    # ------------------------------------------------------------------
    # Part 1: Legacy repo fixtures + ep:: / scope escalation rejection
    # ------------------------------------------------------------------
    received.clear()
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
        # R2 rejections in repo mode (must fail locally with ZERO HTTP requests!):
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "recall_ingest", "arguments": {"doc_id": "ep::forged", "text": "bad"}}},
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "recall_ingest", "arguments": {"doc_id": "sub/EP::forged", "text": "bad"}}},
        {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "recall_compress", "arguments": {"tool_name": "ep::tool", "text": "bad"}}},
        {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": "../escape"}}},
        {"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "q", "tenant_id": "acme"}}},
        {"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "q", "db_dir": "/tmp/evil"}}},
        # S1 absolute path rejections in repo mode (must fail locally with ZERO HTTP requests!):
        {"jsonrpc": "2.0", "id": 18, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": "/etc"}}},
        {"jsonrpc": "2.0", "id": 19, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": "/etc/passwd"}}},
        {"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": "//etc"}}},
        {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": "\\etc"}}},
        {"jsonrpc": "2.0", "id": 22, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": "C:\\Windows"}}},
        {"jsonrpc": "2.0", "id": 23, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": " /etc/shadow"}}},
        # Defense-in-depth response filtering in repo mode:
        {"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "__MIXED_LEAK_TEST__"}}},
    ]
    rc, out, err = run_mcp(["--api-key", "secret123"], reqs)
    assert rc == 0, f"mcp exited {rc}, stderr={err}"
    assert err == "", f"unexpected stderr: {err}"

    lines = [json.loads(l) for l in out.strip().splitlines() if l.strip()]
    assert len(lines) == 23, f"expected 23 responses (1 notification skipped), got {len(lines)}"
    by_id = {m["id"]: m for m in lines}

    assert by_id[1]["result"]["serverInfo"]["name"] == "tripi-recall"
    assert by_id[2]["result"] == {}
    tool_names = [t["name"] for t in by_id[3]["result"]["tools"]]
    assert tool_names == ["recall_search", "recall_ingest", "recall_compress", "recall_read_range", "recall_reindex"], tool_names

    for rid in (4, 5, 6, 7, 8):
        assert by_id[rid]["result"]["isError"] is False, f"id={rid} failed: {by_id[rid]}"
    assert by_id[9]["result"]["isError"] is True, "expected isError=True on HTTP 503"
    assert by_id[10]["error"]["code"] == -32601, f"expected -32601, got {by_id[10]}"
    for rid in (11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23):
        assert by_id[rid]["result"]["isError"] is True, f"R2/S1 repo guard id={rid} must reject: {by_id[rid]}"

    # Defense-in-depth filtered response in repo mode keeps ONLY repo hits (drops scope_key-only, private, ep::)
    mix_body = json.loads(by_id[17]["result"]["content"][0]["text"])
    repo_texts = [h["text"] for h in mix_body["hits"]]
    assert mix_body["count"] == 2 and repo_texts == ["repo_ok", "unmarked_repo_ok"], mix_body

    # Exactly 7 HTTP calls (ids 4..9 + 17; rejected ids 11..16 and 18..23 sent ZERO HTTP calls)
    assert len(received) == 7, f"expected 7 HTTP calls, got {len(received)}"
    for path, hdrs, _ in received:
        assert hdrs["Authorization"] == "Bearer secret123", f"missing Bearer auth on {path}: {hdrs}"

    # ------------------------------------------------------------------
    # Part 2: Scoped startup validation (fail-closed without auth / bad IDs)
    # ------------------------------------------------------------------
    rc_noauth, _, err_noauth = run_mcp(["--scope-mode", "tenant", "--tenant-id", "acme"], [])
    assert rc_noauth == 2 and "requires --api-key" in err_noauth, (rc_noauth, err_noauth)

    rc_badt, _, err_badt = run_mcp(["--scope-mode", "tenant", "--tenant-id", "../evil", "--api-key", "k"], [])
    assert rc_badt == 2, (rc_badt, err_badt)

    rc_noconv, _, err_noconv = run_mcp(["--scope-mode", "conversation", "--tenant-id", "acme", "--api-key", "k"], [])
    assert rc_noconv == 2, (rc_noconv, err_noconv)

    # ------------------------------------------------------------------
    # Part 3: Scoped conversation mode isolation & spoofing rejection
    # ------------------------------------------------------------------
    received.clear()
    scoped_reqs = [
        {"jsonrpc": "2.0", "id": 101, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "my_symbol"}}},
        {"jsonrpc": "2.0", "id": 102, "method": "tools/call", "params": {"name": "recall_ingest", "arguments": {"doc_id": "private_note.md", "text": "secret"}}},
        {"jsonrpc": "2.0", "id": 103, "method": "tools/call", "params": {"name": "recall_compress", "arguments": {"tool_name": "pytest", "text": "ERROR: x"}}},
        {"jsonrpc": "2.0", "id": 104, "method": "tools/call", "params": {"name": "recall_read_range", "arguments": {"archive_id": "arc_1_deadbeef"}}},
        # Spoofing / forbidden attempts (must fail locally with ZERO HTTP requests!):
        {"jsonrpc": "2.0", "id": 105, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "q", "tenant_id": "other_tenant"}}},
        {"jsonrpc": "2.0", "id": 106, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "q", "conv_id": "conv-99"}}},
        {"jsonrpc": "2.0", "id": 107, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "q", "scope": {"tenant_id": "evil"}}}},
        {"jsonrpc": "2.0", "id": 108, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "q", "allow_repo": True}}},
        {"jsonrpc": "2.0", "id": 109, "method": "tools/call", "params": {"name": "recall_ingest", "arguments": {"doc_id": "ep::spoof", "text": "x"}}},
        {"jsonrpc": "2.0", "id": 110, "method": "tools/call", "params": {"name": "recall_reindex", "arguments": {"path": "/etc"}}},
        {"jsonrpc": "2.0", "id": 111, "method": "tools/call", "params": {"name": "recall_read_range", "arguments": {"archive_id": "../etc/passwd"}}},
        {"jsonrpc": "2.0", "id": 113, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "q", "scope_key": OTHER_SKEY}}},
        # Defense-in-depth response filter in conversation mode keeps ONLY acme/conv-42 & own ep::<skey[:16]>::*
        {"jsonrpc": "2.0", "id": 112, "method": "tools/call", "params": {"name": "recall_search", "arguments": {"query": "__MIXED_LEAK_TEST__"}}},
    ]
    rc_sc, out_sc, err_sc = run_mcp(
        ["--api-key", "tok-acme", "--scope-mode", "conversation", "--tenant-id", "acme", "--conv-id", "conv-42"],
        scoped_reqs,
    )
    assert rc_sc == 0 and err_sc == "", (rc_sc, err_sc)
    sc_by_id = {m["id"]: m for m in (json.loads(l) for l in out_sc.strip().splitlines() if l.strip())}

    for rid in (101, 102, 103, 104, 112):
        assert sc_by_id[rid]["result"]["isError"] is False, f"scoped ok id={rid} failed: {sc_by_id[rid]}"
    for rid in (105, 106, 107, 108, 109, 110, 111, 113):
        assert sc_by_id[rid]["result"]["isError"] is True, f"scoped spoof id={rid} must reject: {sc_by_id[rid]}"

    # Normal scoped search retains its matching scoped hit
    sc_norm = json.loads(sc_by_id[101]["result"]["content"][0]["text"])
    assert sc_norm["count"] == 1 and sc_norm["hits"][0]["text"] == "scoped_ok", sc_norm

    # Defense-in-depth in conversation mode drops repo/unmarked, forged ep::, cross-scope scope_key, and other tenant;
    # retains own ep::<scope_key[:16]>::turn_1, matching scope_key, and matching tenant/conv hits.
    sc_mix = json.loads(sc_by_id[112]["result"]["content"][0]["text"])
    texts = [h["text"] for h in sc_mix["hits"]]
    assert texts == ["own_ep_ok", "acme_skey_ok", "acme_conv42_ok"] and sc_mix["count"] == 3, sc_mix

    # Verify ONLY the 5 authorized calls reached HTTP and every call carried server-bound scope headers & payload
    assert len(received) == 5, f"expected 5 HTTP calls in scoped mode, got {len(received)}"
    for path, hdrs, body in received:
        assert hdrs["Authorization"] == "Bearer tok-acme"
        assert hdrs["X-TriPi-Tenant"] == "acme"
        assert hdrs["X-TriPi-Scope-Mode"] == "conversation"
        assert hdrs["X-TriPi-Conversation-ID"] == "conv-42"
        assert body.get("scope") == {
            "mode": "conversation",
            "tenant_id": "acme",
            "conv_id": "conv-42",
            "allow_repo": False,
        }, body

    print("PASS: test_recall_mcp_unit (legacy fixtures + R2 repo/tenant/conversation scope isolation & anti-spoofing)")
finally:
    srv.shutdown()
PY
