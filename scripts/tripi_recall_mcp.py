#!/usr/bin/env python3
"""
tripi_recall_mcp.py - Zero-dependency Python 3 stdlib MCP (Model Context Protocol)
stdio server exposing TriPi's Cortex-A520 MongrelDB v0.70.4 Recall & ToolOutputArchive
endpoints to coding agents (Claude Code, Cline, Codex, OpenCode, Mindfall, etc.).

Supports explicit server-bound scope isolation (R2):
  - repo mode (default): trusted repository recall only, strictly rejects forged ep::
    and private scope escalation.
  - tenant / conversation mode: requires --api-key, binds all HTTP requests to the
    configured tenant_id (and conv_id), rejects cross-tenant / cross-conversation
    scope spoofing, rejects client-chosen filesystem paths and recall_reindex, and
    strips unauthorized response entries as defense-in-depth.

Tools exposed:
  - recall_search     -> POST /v1/recall/query
  - recall_ingest     -> POST /v1/recall/ingest
  - recall_compress   -> POST /v1/recall/compress
  - recall_read_range -> POST /v1/recall/range
  - recall_reindex    -> POST /v1/recall/reindex

Usage:
  python3 scripts/tripi_recall_mcp.py --url http://127.0.0.1:8000
  TRIPI_URL=http://127.0.0.1:8000 python3 scripts/tripi_recall_mcp.py
  python3 scripts/tripi_recall_mcp.py --url http://127.0.0.1:8000 --api-key $KEY \
      --scope-mode conversation --tenant-id acme --conv-id conv-42
"""

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

SERVER_NAME = "tripi-recall"
SERVER_VERSION = "1.20.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
_CONV_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,126}$")
_ARCHIVE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_FORBIDDEN_PATH_KEYS = frozenset({"db_dir", "store_path", "recall_db", "scope_dir"})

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
        "description": "Ingest a document or note into TriPi's MongrelDB recall store (and prime L2 Repo-PLD for non-private repo scope).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Logical document identifier or relative file path (must not use reserved ep:: prefix)."},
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
            "Incrementally re-index the server's configured --index-dir (or an explicit path) in repo mode, "
            "skipping unchanged files and tombstoning modified/deleted files. Disabled in private scoped modes."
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


def is_valid_tenant_id(val: str) -> bool:
    return bool(val and ".." not in val and _TENANT_RE.match(val))


def is_valid_conv_id(val: str) -> bool:
    return bool(val and ".." not in val and _CONV_RE.match(val))


def has_reserved_ep_prefix(value: str) -> bool:
    """Mirror tripi_recall_doc_id_has_reserved_ep() in csrc/tripi_recall_plan.c."""
    if not value:
        return False
    s = value
    while s:
        if s[0].isspace() or s[0] in ("/", "\\"):
            s = s[1:]
        elif s.startswith("./") or s.startswith(".\\"):
            s = s[2:]
        else:
            break
    low = s.lower()
    if low.startswith("ep::") or low.startswith("tool:ep::"):
        return True
    vlow = value.lower()
    if "::ep::" in vlow:
        return True
    for part in re.split(r"[/\\]", value):
        if part.lstrip().lower().startswith("ep::"):
            return True
    return False


def has_path_traversal(path: str) -> bool:
    if "\x00" in path:
        return True
    stripped = path.lstrip()
    if (
        os.path.isabs(path)
        or os.path.isabs(stripped)
        or path.startswith(("/", "\\"))
        or stripped.startswith(("/", "\\"))
        or bool(_WIN_DRIVE_RE.match(stripped))
    ):
        return True
    for part in re.split(r"[/\\]", path):
        if part == "..":
            return True
    return False


@dataclass(frozen=True)
class ScopeBinding:
    mode: str = "repo"  # "repo" | "tenant" | "conversation"
    tenant_id: str = ""
    conv_id: str = ""
    allow_repo: bool = True

    @property
    def is_private(self) -> bool:
        return self.mode in ("tenant", "conversation")

    @property
    def scope_key(self) -> str:
        """Mirror tripi_recall_scope_derive_key() in csrc/tripi_recall_plan.c."""
        if self.mode == "tenant":
            canon = b"tripi:recall:v1:tenant\x00" + self.tenant_id.encode("utf-8")
            return hashlib.sha256(canon).hexdigest()[:32]
        if self.mode == "conversation":
            canon = (
                b"tripi:recall:v1:conv\x00"
                + self.tenant_id.encode("utf-8")
                + b"\x00"
                + self.conv_id.encode("utf-8")
            )
            return hashlib.sha256(canon).hexdigest()[:32]
        return ""

    def to_payload_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "tenant_id": self.tenant_id,
            "conv_id": self.conv_id,
            "allow_repo": self.allow_repo,
        }

    def extra_headers(self) -> Dict[str, str]:
        if not self.is_private:
            return {}
        hdrs = {
            "X-TriPi-Tenant": self.tenant_id,
            "X-TriPi-Scope-Mode": self.mode,
        }
        if self.mode == "conversation":
            hdrs["X-TriPi-Conversation-ID"] = self.conv_id
        return hdrs


def resolve_scope_binding(
    mode_arg: str,
    tenant_id: str,
    conv_id: str,
    allow_repo_opt: Optional[bool],
    api_key: Optional[str],
) -> ScopeBinding:
    tenant_id = tenant_id.strip()
    conv_id = conv_id.strip()
    mode = mode_arg.strip().lower()
    if not mode:
        if conv_id:
            mode = "conversation"
        elif tenant_id:
            mode = "tenant"
        else:
            mode = "repo"

    if mode not in ("repo", "tenant", "conversation"):
        raise ValueError(f"invalid --scope-mode '{mode}' (expected repo, tenant, or conversation)")

    if mode == "repo":
        if tenant_id or conv_id:
            raise ValueError("repo mode forbids --tenant-id and --conv-id")
        allow_repo = True if allow_repo_opt is None else bool(allow_repo_opt)
        return ScopeBinding(mode="repo", tenant_id="", conv_id="", allow_repo=allow_repo)

    # Private scoped modes MUST carry an authenticated credential so untrusted
    # callers cannot attach directly to scoped private stores.
    if not api_key:
        raise ValueError(f"scope mode '{mode}' requires --api-key (or $TRIPI_API_KEY)")

    if not is_valid_tenant_id(tenant_id):
        raise ValueError(f"invalid or missing --tenant-id for scope mode '{mode}'")
    if has_reserved_ep_prefix(tenant_id):
        raise ValueError("--tenant-id cannot use reserved ep:: prefix")

    if mode == "tenant":
        if conv_id:
            raise ValueError("tenant scope mode forbids --conv-id (use --scope-mode conversation)")
    else:
        if not is_valid_conv_id(conv_id):
            raise ValueError("invalid or missing --conv-id for conversation scope mode")
        if has_reserved_ep_prefix(conv_id):
            raise ValueError("--conv-id cannot use reserved ep:: prefix")

    allow_repo = False if allow_repo_opt is None else bool(allow_repo_opt)
    return ScopeBinding(mode=mode, tenant_id=tenant_id, conv_id=conv_id, allow_repo=allow_repo)


def validate_tool_scope_args(args: Dict[str, Any], scope: ScopeBinding) -> Optional[str]:
    """Reject any attempt by tool arguments to spoof tenant/conv/mode or inject store paths."""
    for bad_key in _FORBIDDEN_PATH_KEYS:
        if bad_key in args and args[bad_key] not in (None, ""):
            return f"forbidden storage path override parameter '{bad_key}'"

    # Check both top-level aliases and nested 'scope' object
    sources: List[Dict[str, Any]] = [args]
    nested_scope = args.get("scope")
    if nested_scope is not None:
        if not isinstance(nested_scope, dict):
            return "invalid 'scope' parameter (must be object)"
        sources.append(nested_scope)

    for src in sources:
        for tkey in ("tenant_id", "tenant"):
            if tkey in src and src[tkey] is not None:
                req_t = str(src[tkey]).strip()
                if not scope.is_private:
                    if req_t:
                        return "scope spoofing rejected: cannot select private tenant_id in repo mode"
                else:
                    if req_t != scope.tenant_id:
                        return "scope spoofing rejected: tenant_id mismatch"

        for ckey in ("conv_id", "conversation_id"):
            if ckey in src and src[ckey] is not None:
                req_c = str(src[ckey]).strip()
                if scope.mode != "conversation":
                    if req_c:
                        return f"scope spoofing rejected: conv_id not permitted in {scope.mode} mode"
                else:
                    if req_c != scope.conv_id:
                        return "scope spoofing rejected: conv_id mismatch"

        for mkey in ("scope_mode", "mode"):
            if mkey in src and src[mkey] is not None:
                req_m = str(src[mkey]).strip().lower()
                if req_m and req_m != scope.mode:
                    return f"scope spoofing rejected: mode '{req_m}' != bound '{scope.mode}'"

        if "scope_key" in src and src["scope_key"] is not None:
            req_sk = str(src["scope_key"]).strip().lower()
            if not scope.is_private:
                if req_sk:
                    return "scope spoofing rejected: cannot select private scope_key in repo mode"
            elif req_sk and req_sk != scope.scope_key:
                return "scope spoofing rejected: scope_key mismatch"

        if "allow_repo" in src and src["allow_repo"] is not None:
            req_ar = bool(src["allow_repo"])
            if req_ar and not scope.allow_repo:
                return "scope spoofing rejected: cannot escalate allow_repo=true"

    return None


def is_allowed_episodic_doc_id(doc_id: str, scope: ScopeBinding) -> bool:
    """Allow only server-derived episodic doc_ids bound to this exact private scope."""
    if not scope.is_private or not scope.scope_key:
        return False
    prefix = f"ep::{scope.scope_key[:16]}::"
    if not doc_id.startswith(prefix):
        return False
    rest = doc_id[len(prefix):]
    return bool(rest) and not has_reserved_ep_prefix(rest) and not has_path_traversal(rest)


def filter_search_response_by_scope(body: Any, scope: ScopeBinding) -> Any:
    """Defense-in-depth filter ensuring unauthorized private/ep::/cross-scope hits are never surfaced."""
    if not isinstance(body, dict):
        return body

    def hit_allowed(item: Any) -> bool:
        if not isinstance(item, dict):
            return True
        doc_id = str(item.get("doc_id", "") or "")
        has_is_priv = "is_private" in item and item["is_private"] is not None
        is_priv = bool(item.get("is_private", False))
        item_skey = str(item.get("scope_key", "") or "").strip().lower()
        item_tenant = str(item.get("tenant_id", "") or "").strip()
        item_conv = str(item.get("conv_id", "") or "").strip()

        if not scope.is_private:
            if is_priv or item_skey or item_tenant or item_conv or has_reserved_ep_prefix(doc_id):
                return False
            return True

        # Private (tenant / conversation) mode: reject cross-scope metadata and forged ep:: doc_ids
        if item_skey and item_skey != scope.scope_key:
            return False
        if item_tenant and item_tenant != scope.tenant_id:
            return False
        if scope.mode == "conversation":
            if item_conv and item_conv != scope.conv_id:
                return False
        elif item_conv:
            return False

        if has_reserved_ep_prefix(doc_id) and not is_allowed_episodic_doc_id(doc_id, scope):
            return False

        if not scope.allow_repo:
            if has_is_priv and not is_priv:
                return False
            has_matching_scope = (
                bool(scope.scope_key and item_skey == scope.scope_key)
                or (
                    item_tenant == scope.tenant_id
                    and (scope.mode != "conversation" or item_conv == scope.conv_id)
                )
            )
            if not (is_priv or has_matching_scope):
                return False

        return True

    filtered = dict(body)
    for key in ("hits", "spans"):
        if isinstance(filtered.get(key), list):
            kept = [h for h in filtered[key] if hit_allowed(h)]
            filtered[key] = kept
            if key == "hits" and "count" in filtered:
                filtered["count"] = len(kept)
    return filtered


def http_post_json(
    base_url: str,
    endpoint: str,
    payload: Dict[str, Any],
    api_key: Optional[str],
    timeout_s: float,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + endpoint
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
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
    scope: Optional[ScopeBinding] = None,
) -> Dict[str, Any]:
    if not isinstance(args, dict):
        args = {}
    eff_scope = scope or ScopeBinding()

    scope_err = validate_tool_scope_args(args, eff_scope)
    if scope_err:
        return {"isError": True, "content": [{"type": "text", "text": scope_err}]}

    extra_hdrs = eff_scope.extra_headers()

    if name == "recall_search":
        q = str(args.get("query", "")).strip()
        if not q:
            return {"isError": True, "content": [{"type": "text", "text": "missing required parameter 'query'"}]}
        payload: Dict[str, Any] = {
            "query": q,
            "top_k": int(args.get("top_k", 4)),
            "distill": bool(args.get("distill", True)),
            "max_chars": int(args.get("max_chars", 4096)),
            "allow_fm": bool(args.get("allow_fm", True)),
        }
        if eff_scope.is_private:
            payload["scope"] = eff_scope.to_payload_dict()
        res = http_post_json(base_url, "/v1/recall/query", payload, api_key, timeout_s, extra_hdrs)
        if res.get("ok"):
            res["body"] = filter_search_response_by_scope(res["body"], eff_scope)
    elif name == "recall_ingest":
        doc_id = str(args.get("doc_id", "")).strip()
        text = str(args.get("text", ""))
        if not doc_id or not text:
            return {"isError": True, "content": [{"type": "text", "text": "missing required parameters 'doc_id' and 'text'"}]}
        if has_reserved_ep_prefix(doc_id):
            return {"isError": True, "content": [{"type": "text", "text": "forged reserved 'ep::' doc_id prefix rejected"}]}
        payload = {
            "doc_id": doc_id,
            "text": text,
            "chunk_chars": int(args.get("chunk_chars", 1200)),
            "overlap_chars": int(args.get("overlap_chars", 200)),
        }
        if eff_scope.is_private:
            payload["scope"] = eff_scope.to_payload_dict()
        res = http_post_json(base_url, "/v1/recall/ingest", payload, api_key, timeout_s, extra_hdrs)
    elif name == "recall_compress":
        tool_name = str(args.get("tool_name", "")).strip() or "tool"
        text = str(args.get("text", ""))
        if not text:
            return {"isError": True, "content": [{"type": "text", "text": "missing required parameter 'text'"}]}
        if has_reserved_ep_prefix(tool_name):
            return {"isError": True, "content": [{"type": "text", "text": "forged reserved 'ep::' tool_name rejected"}]}
        payload = {
            "tool_name": tool_name,
            "text": text,
            "ingest": bool(args.get("ingest", True)),
        }
        if args.get("query"):
            payload["query"] = str(args["query"])
        if eff_scope.is_private:
            payload["scope"] = eff_scope.to_payload_dict()
        res = http_post_json(base_url, "/v1/recall/compress", payload, api_key, timeout_s, extra_hdrs)
    elif name == "recall_read_range":
        arc_id = str(args.get("archive_id", "")).strip()
        if not arc_id:
            return {"isError": True, "content": [{"type": "text", "text": "missing required parameter 'archive_id'"}]}
        if has_reserved_ep_prefix(arc_id) or not _ARCHIVE_ID_RE.match(arc_id) or ".." in arc_id:
            return {"isError": True, "content": [{"type": "text", "text": "invalid or forbidden 'archive_id'"}]}
        payload = {
            "archive_id": arc_id,
            "start_line": int(args.get("start_line", 1)),
            "end_line": int(args.get("end_line", 0)),
        }
        if eff_scope.is_private:
            payload["scope"] = eff_scope.to_payload_dict()
        res = http_post_json(base_url, "/v1/recall/range", payload, api_key, timeout_s, extra_hdrs)
    elif name == "recall_reindex":
        if eff_scope.is_private:
            return {
                "isError": True,
                "content": [{
                    "type": "text",
                    "text": "recall_reindex is disabled in private scoped mode (client-chosen filesystem paths are forbidden)",
                }],
            }
        payload = {
            "prune": bool(args.get("prune", True)),
            "overwrite": bool(args.get("overwrite", False)),
        }
        if args.get("path"):
            p = str(args["path"])
            if has_reserved_ep_prefix(p) or has_path_traversal(p):
                return {"isError": True, "content": [{"type": "text", "text": "invalid or forbidden reindex 'path'"}]}
            payload["path"] = p
        res = http_post_json(base_url, "/v1/recall/reindex", payload, api_key, timeout_s, extra_hdrs)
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
    scope: Optional[ScopeBinding] = None,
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
        result = dispatch_tool(str(tname), targs, base_url, api_key, timeout_s, scope)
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
                    help="Optional Bearer API key (required in tenant/conversation scope modes)")
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("TRIPI_TIMEOUT", "60")),
                    help="HTTP request timeout in seconds (default: 60)")
    ap.add_argument("--scope-mode", default=os.environ.get("TRIPI_RECALL_SCOPE_MODE", ""),
                    help="Scope isolation mode: repo, tenant, or conversation (default: repo)")
    ap.add_argument("--tenant-id", default=os.environ.get("TRIPI_TENANT_ID", ""),
                    help="Server-bound tenant ID for tenant/conversation scope modes")
    ap.add_argument("--conv-id", default=os.environ.get("TRIPI_CONV_ID", ""),
                    help="Server-bound conversation ID for conversation scope mode")
    allow_grp = ap.add_mutually_exclusive_group()
    allow_grp.add_argument("--allow-repo", dest="allow_repo", action="store_true", default=None,
                           help="Allow merging trusted repo hits alongside private scope hits")
    allow_grp.add_argument("--no-allow-repo", dest="allow_repo", action="store_false",
                           help="Disable trusted repo hits in scoped mode")
    ns = ap.parse_args()

    api_key = ns.api_key.strip() or None
    allow_repo_opt = ns.allow_repo
    if allow_repo_opt is None and "TRIPI_RECALL_ALLOW_REPO" in os.environ:
        env_ar = os.environ["TRIPI_RECALL_ALLOW_REPO"].strip().lower()
        allow_repo_opt = env_ar in ("1", "true", "yes", "on")

    try:
        scope = resolve_scope_binding(ns.scope_mode, ns.tenant_id, ns.conv_id, allow_repo_opt, api_key)
    except ValueError as exc:
        sys.stderr.write(f"tripi_recall_mcp: {exc}\n")
        return 2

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
        handle_message(msg, ns.url, api_key, ns.timeout, scope)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
