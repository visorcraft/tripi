#!/usr/bin/env python3
"""
tripi_recall_mcp.py - Zero-dependency Python 3 stdlib MCP (Model Context Protocol)
stdio server exposing TriPi's Cortex-A520 MongrelDB v0.70.4 Recall & ToolOutputArchive
endpoints to coding agents (Claude Code, Cline, Codex, OpenCode, Mindfall, etc.).

Tools exposed:
  - recall_search     -> POST /v1/recall/query
  - recall_ingest     -> POST /v1/recall/ingest
  - recall_compress   -> POST /v1/recall/compress
  - recall_read_range -> POST /v1/recall/range
  - recall_reindex    -> POST /v1/recall/reindex

Usage:
  python3 scripts/tripi_recall_mcp.py --url http://127.0.0.1:8000
  TRIPI_URL=http://127.0.0.1:8000 python3 scripts/tripi_recall_mcp.py
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

SERVER_NAME = "tripi-recall"
SERVER_VERSION = "1.12.2"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "recall_search",
        "description": (
            "Search TriPi's Cortex-A520 MongrelDB recall index using hybrid Sparse BM25, "
            "FM-index exact substring, and HNSW vector retrieval with multi-signal re-ranking "
            "and coordinate stitching. Returns ranked files, line ranges, and distilled snippets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (code symbols, filenames, or natural language)."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 32, "default": 4, "description": "Number of top hits to retrieve."},
                "distill": {"type": "boolean", "default": True, "description": "Stitch adjacent hits and distill lines via corpus-IDF."},
                "max_chars": {"type": "integer", "minimum": 128, "maximum": 32768, "default": 4096, "description": "Character budget for distilled spans."},
                "allow_fm": {"type": "boolean", "default": True, "description": "Allow FM-index exact substring matching alongside Sparse/HNSW."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "recall_ingest",
        "description": "Ingest a document or note into TriPi's MongrelDB recall store (and prime L2 Repo-PLD).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Logical document identifier or relative file path."},
                "text": {"type": "string", "description": "UTF-8 document content to chunk and index."},
                "chunk_chars": {"type": "integer", "minimum": 128, "maximum": 16384, "default": 1200},
                "overlap_chars": {"type": "integer", "minimum": 0, "maximum": 4096, "default": 200},
            },
            "required": ["doc_id", "text"],
        },
    },
    {
        "name": "recall_compress",
        "description": (
            "Compress verbose tool/build/test output into a salient summary while archiving the "
            "full raw output under an archive_id (recoverable line-by-line via recall_read_range)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool_name": {"type": "string", "description": "Name of the tool that produced the output (e.g. 'make', 'pytest')."},
                "text": {"type": "string", "description": "Raw verbose tool output text."},
                "query": {"type": "string", "default": "", "description": "Optional query terms to prioritize in salient line retention."},
                "ingest": {"type": "boolean", "default": True, "description": "Also ingest into the MongrelDB recall store."},
            },
            "required": ["tool_name", "text"],
        },
    },
    {
        "name": "recall_read_range",
        "description": "Recover an exact 1-based inclusive line range from an archived tool output by archive_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "archive_id": {"type": "string", "description": "Archive handle returned by recall_compress."},
                "start_line": {"type": "integer", "minimum": 1, "default": 1, "description": "1-based inclusive start line."},
                "end_line": {"type": "integer", "minimum": 0, "default": 0, "description": "1-based inclusive end line (0 = end of output)."},
            },
            "required": ["archive_id"],
        },
    },
    {
        "name": "recall_reindex",
        "description": (
            "Incrementally re-index the server's configured --index-dir (or an explicit path), "
            "skipping unchanged files and tombstoning modified/deleted files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "", "description": "Optional directory or file path (defaults to server --index-dir)."},
                "prune": {"type": "boolean", "default": True, "description": "Tombstone deleted files no longer present in the directory."},
                "overwrite": {"type": "boolean", "default": False, "description": "Force re-indexing all files even if unchanged."},
            },
        },
    },
]


def http_post_json(
    base_url: str,
    endpoint: str,
    payload: Dict[str, Any],
    api_key: Optional[str],
    timeout_s: float,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + endpoint
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return {"ok": True, "status": int(getattr(resp, "status", 200)), "body": json.loads(raw)}
    except urllib.error.HTTPError as he:
        err_raw = he.read().decode("utf-8", errors="replace")
        return {"ok": False, "status": int(he.code), "error": err_raw[:1024]}
    except Exception as exc:
        return {"ok": False, "status": 0, "error": str(exc)}


def dispatch_tool(
    name: str,
    args: Dict[str, Any],
    base_url: str,
    api_key: Optional[str],
    timeout_s: float,
) -> Dict[str, Any]:
    if not isinstance(args, dict):
        args = {}

    if name == "recall_search":
        q = str(args.get("query", "")).strip()
        if not q:
            return {"isError": True, "content": [{"type": "text", "text": "missing required parameter 'query'"}]}
        payload = {
            "query": q,
            "top_k": int(args.get("top_k", 4)),
            "distill": bool(args.get("distill", True)),
            "max_chars": int(args.get("max_chars", 4096)),
            "allow_fm": bool(args.get("allow_fm", True)),
        }
        res = http_post_json(base_url, "/v1/recall/query", payload, api_key, timeout_s)
    elif name == "recall_ingest":
        doc_id = str(args.get("doc_id", "")).strip()
        text = str(args.get("text", ""))
        if not doc_id or not text:
            return {"isError": True, "content": [{"type": "text", "text": "missing required parameters 'doc_id' and 'text'"}]}
        payload = {
            "doc_id": doc_id,
            "text": text,
            "chunk_chars": int(args.get("chunk_chars", 1200)),
            "overlap_chars": int(args.get("overlap_chars", 200)),
        }
        res = http_post_json(base_url, "/v1/recall/ingest", payload, api_key, timeout_s)
    elif name == "recall_compress":
        tool_name = str(args.get("tool_name", "")).strip() or "tool"
        text = str(args.get("text", ""))
        if not text:
            return {"isError": True, "content": [{"type": "text", "text": "missing required parameter 'text'"}]}
        payload = {
            "tool_name": tool_name,
            "text": text,
            "ingest": bool(args.get("ingest", True)),
        }
        if args.get("query"):
            payload["query"] = str(args["query"])
        res = http_post_json(base_url, "/v1/recall/compress", payload, api_key, timeout_s)
    elif name == "recall_read_range":
        arc_id = str(args.get("archive_id", "")).strip()
        if not arc_id:
            return {"isError": True, "content": [{"type": "text", "text": "missing required parameter 'archive_id'"}]}
        payload = {
            "archive_id": arc_id,
            "start_line": int(args.get("start_line", 1)),
            "end_line": int(args.get("end_line", 0)),
        }
        res = http_post_json(base_url, "/v1/recall/range", payload, api_key, timeout_s)
    elif name == "recall_reindex":
        payload = {
            "prune": bool(args.get("prune", True)),
            "overwrite": bool(args.get("overwrite", False)),
        }
        if args.get("path"):
            payload["path"] = str(args["path"])
        res = http_post_json(base_url, "/v1/recall/reindex", payload, api_key, timeout_s)
    else:
        return {"isError": True, "content": [{"type": "text", "text": f"unknown tool: {name}"}]}

    if not res.get("ok"):
        msg = f"tripi-server request failed (HTTP {res.get('status', 0)}): {res.get('error', 'unknown error')}"
        return {"isError": True, "content": [{"type": "text", "text": msg}]}
    return {
        "isError": False,
        "content": [{"type": "text", "text": json.dumps(res["body"], indent=2)}],
    }


def write_rpc(msg: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def handle_message(
    msg: Dict[str, Any],
    base_url: str,
    api_key: Optional[str],
    timeout_s: float,
) -> None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications (no id) require no response.
    if req_id is None:
        return

    if method == "initialize":
        client_ver = params.get("protocolVersion") if isinstance(params, dict) else None
        proto = str(client_ver) if isinstance(client_ver, str) and client_ver else DEFAULT_PROTOCOL_VERSION
        write_rpc({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        })
    elif method == "ping":
        write_rpc({"jsonrpc": "2.0", "id": req_id, "result": {}})
    elif method == "tools/list":
        write_rpc({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        tname = params.get("name", "") if isinstance(params, dict) else ""
        targs = params.get("arguments", {}) if isinstance(params, dict) else {}
        result = dispatch_tool(str(tname), targs, base_url, api_key, timeout_s)
        write_rpc({"jsonrpc": "2.0", "id": req_id, "result": result})
    else:
        write_rpc({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        })


def main() -> int:
    ap = argparse.ArgumentParser(description="TriPi Recall MCP stdio server")
    ap.add_argument("--url", default=os.environ.get("TRIPI_URL", "http://127.0.0.1:8000"),
                    help="Base URL of tripi-server (default: $TRIPI_URL or http://127.0.0.1:8000)")
    ap.add_argument("--api-key", default=os.environ.get("TRIPI_API_KEY", ""),
                    help="Optional Bearer API key (default: $TRIPI_API_KEY)")
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("TRIPI_TIMEOUT", "60")),
                    help="HTTP request timeout in seconds (default: 60)")
    ns = ap.parse_args()

    api_key = ns.api_key.strip() or None
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            write_rpc({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            })
            continue
        if not isinstance(msg, dict):
            write_rpc({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            })
            continue
        handle_message(msg, ns.url, api_key, ns.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
