#!/usr/bin/env python3
"""
tools/grpc_gateway/gateway.py - Optional zero-core-dependency gRPC gateway adapter
                                for TriPi (Wave 6 Task H6).

Bridges versioned tripi.inference.v1.TriPiInferenceService RPCs
(Generate, GenerateStream, Embed, Health, Ready) to tripi-server HTTP/1.1
endpoints over plaintext HTTP or HTTPS without adding any mandatory gRPC or
OpenSSL dependency to the core C11 TriPi engine.

Key guarantees:
  - Auth header propagation (Authorization / x-api-key, x-tenant-id, x-request-id)
    with strict CRLF injection & conflicting-credential rejection.
  - Monotonic gRPC deadline parsing (grpc-timeout H/M/S/m/u/n) and forwarding
    into socket timeouts + tripi_queue_timeout_ms, yielding DEADLINE_EXCEEDED (4).
  - Immediate client cancellation propagation: closes the upstream HTTP socket
    so tripi-server cancels the active inference slot cleanly -> CANCELLED (1).
  - Bounded in-flight backpressure (--max-inflight -> RESOURCE_EXHAUSTED (8))
    and canonical HTTP-to-gRPC status code translation.
  - Native gRPC length-prefixed frame codec (1-byte compression flag + 4-byte
    big-endian length) for interoperability testing alongside JSON/HTTP bridge.
  - Built-in --dry-run config validation and --self-test loopback test suite
    using Python stdlib only.
"""

from __future__ import annotations

import argparse
import http.client
import http.server
import json
import os
import re
import socket
import ssl
import struct
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


SERVICE_FULL_NAME = "tripi.inference.v1.TriPiInferenceService"
PROTO_FILENAME = "tripi_inference.proto"

# Canonical gRPC status codes (https://grpc.io/docs/guides/status-codes/)
GRPC_OK = 0
GRPC_CANCELLED = 1
GRPC_UNKNOWN = 2
GRPC_INVALID_ARGUMENT = 3
GRPC_DEADLINE_EXCEEDED = 4
GRPC_NOT_FOUND = 5
GRPC_PERMISSION_DENIED = 7
GRPC_RESOURCE_EXHAUSTED = 8
GRPC_ABORTED = 10
GRPC_UNIMPLEMENTED = 12
GRPC_INTERNAL = 13
GRPC_UNAVAILABLE = 14
GRPC_UNAUTHENTICATED = 16

GRPC_STATUS_NAMES: Dict[int, str] = {
    GRPC_OK: "OK",
    GRPC_CANCELLED: "CANCELLED",
    GRPC_UNKNOWN: "UNKNOWN",
    GRPC_INVALID_ARGUMENT: "INVALID_ARGUMENT",
    GRPC_DEADLINE_EXCEEDED: "DEADLINE_EXCEEDED",
    GRPC_NOT_FOUND: "NOT_FOUND",
    GRPC_PERMISSION_DENIED: "PERMISSION_DENIED",
    GRPC_RESOURCE_EXHAUSTED: "RESOURCE_EXHAUSTED",
    GRPC_ABORTED: "ABORTED",
    GRPC_UNIMPLEMENTED: "UNIMPLEMENTED",
    GRPC_INTERNAL: "INTERNAL",
    GRPC_UNAVAILABLE: "UNAVAILABLE",
    GRPC_UNAUTHENTICATED: "UNAUTHENTICATED",
}

REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
GRPC_TIMEOUT_RE = re.compile(r"^([0-9]{1,8})([HMSmun])$")

MAX_GRPC_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB bounded frame cap


class GatewayError(Exception):
    """Typed gRPC error carrying canonical status code, message, and optional retry_after."""

    def __init__(self, code: int, message: str, retry_after_s: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after_s = retry_after_s

    @property
    def code_name(self) -> str:
        return GRPC_STATUS_NAMES.get(self.code, "UNKNOWN")


def http_status_to_grpc(status: int) -> int:
    mapping = {
        200: GRPC_OK,
        201: GRPC_OK,
        204: GRPC_OK,
        400: GRPC_INVALID_ARGUMENT,
        401: GRPC_UNAUTHENTICATED,
        403: GRPC_PERMISSION_DENIED,
        404: GRPC_NOT_FOUND,
        408: GRPC_DEADLINE_EXCEEDED,
        409: GRPC_ABORTED,
        413: GRPC_INVALID_ARGUMENT,
        429: GRPC_RESOURCE_EXHAUSTED,
        500: GRPC_INTERNAL,
        501: GRPC_UNIMPLEMENTED,
        503: GRPC_UNAVAILABLE,
        504: GRPC_DEADLINE_EXCEEDED,
    }
    if status in mapping:
        return mapping[status]
    if 400 <= status < 500:
        return GRPC_INVALID_ARGUMENT
    if 500 <= status < 600:
        return GRPC_INTERNAL
    return GRPC_UNKNOWN


def parse_retry_after(val: Optional[str]) -> int:
    """Safely parse Retry-After header; returns 0 for HTTP-date or non-integer values."""
    if not val:
        return 0
    try:
        return max(0, int(val.strip()))
    except ValueError:
        return 0


def sse_error_to_grpc(ev: Any) -> GatewayError:
    """Map a post-header SSE error event payload to a canonical GatewayError."""
    err_obj = ev.get("error") if isinstance(ev, dict) else None
    err_type = ""
    err_code = ""
    err_msg = ""
    if isinstance(err_obj, dict):
        err_type = str(err_obj.get("type") or "").lower()
        err_code = str(err_obj.get("code") or "").lower()
        err_msg = str(err_obj.get("message") or "")
    elif isinstance(err_obj, str):
        err_msg = err_obj
    if not err_msg:
        err_msg = str(ev.get("message") if isinstance(ev, dict) else "") or "upstream stream error"

    tag = f"{err_type} {err_code}".strip()
    if any(k in tag for k in ("timeout", "deadline")):
        code = GRPC_DEADLINE_EXCEEDED
    elif any(k in tag for k in ("cancel", "disconnect")):
        code = GRPC_CANCELLED
    elif any(k in tag for k in ("rate_limit", "quota", "resource_exhausted")):
        code = GRPC_RESOURCE_EXHAUSTED
    elif any(k in tag for k in ("invalid", "bad_request")):
        code = GRPC_INVALID_ARGUMENT
    elif any(k in tag for k in ("unauth", "authentication")):
        code = GRPC_UNAUTHENTICATED
    elif any(k in tag for k in ("permission", "forbidden")):
        code = GRPC_PERMISSION_DENIED
    elif any(k in tag for k in ("unavailable", "overloaded", "draining")):
        code = GRPC_UNAVAILABLE
    else:
        code = GRPC_INTERNAL
    return GatewayError(code, err_msg)


def parse_grpc_timeout(spec: Optional[str]) -> Optional[float]:
    """Parse RFC/gRPC grpc-timeout header into seconds (float). Returns None if unset."""
    if spec is None or spec == "":
        return None
    m = GRPC_TIMEOUT_RE.match(spec.strip())
    if not m:
        raise GatewayError(GRPC_INVALID_ARGUMENT, f"invalid grpc-timeout value: {spec!r}")
    val = int(m.group(1))
    unit = m.group(2)
    scale = {
        "H": 3600.0,
        "M": 60.0,
        "S": 1.0,
        "m": 1e-3,
        "u": 1e-6,
        "n": 1e-9,
    }[unit]
    return val * scale


def sanitize_header_value(name: str, val: str, max_len: int = 512) -> str:
    if "\r" in val or "\n" in val or "\x00" in val:
        raise GatewayError(GRPC_INVALID_ARGUMENT, f"invalid control characters in metadata '{name}'")
    v = val.strip()
    if len(v) > max_len:
        raise GatewayError(GRPC_INVALID_ARGUMENT, f"metadata '{name}' exceeds maximum length")
    return v


def extract_upstream_headers(metadata: Dict[str, str],
                             body_request_id: str = "") -> Dict[str, str]:
    """Validate and forward auth, tenant, and correlation metadata safely."""
    norm: Dict[str, str] = {}
    for k, v in metadata.items():
        if v is None:
            continue
        lk = k.lower().strip()
        sv = sanitize_header_value(lk, str(v))
        if lk in norm and norm[lk] != sv:
            raise GatewayError(GRPC_INVALID_ARGUMENT, f"conflicting duplicate metadata '{lk}'")
        norm[lk] = sv

    out: Dict[str, str] = {}
    auth = norm.get("authorization", "")
    api_key = norm.get("x-api-key", "")
    if auth and api_key:
        bearer_tok = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if bearer_tok != api_key:
            raise GatewayError(
                GRPC_UNAUTHENTICATED,
                "conflicting authorization and x-api-key credentials",
            )
    if auth:
        out["Authorization"] = auth
    if api_key:
        out["X-API-Key"] = api_key

    tenant = norm.get("x-tenant-id", "")
    if tenant:
        out["X-Tenant-Id"] = tenant

    req_id = norm.get("x-request-id", "") or body_request_id
    if req_id:
        req_id = sanitize_header_value("x-request-id", req_id, max_len=64)
        if not REQ_ID_RE.match(req_id):
            raise GatewayError(GRPC_INVALID_ARGUMENT, "invalid x-request-id format")
        out["X-Request-ID"] = req_id

    return out


def encode_grpc_frame(payload: bytes, compressed: bool = False) -> bytes:
    """Encode one gRPC Length-Prefixed-Message frame (1-byte flag + 4-byte BE len)."""
    if len(payload) > MAX_GRPC_FRAME_BYTES:
        raise GatewayError(GRPC_INVALID_ARGUMENT, "gRPC frame exceeds maximum size")
    return struct.pack(">BI", 1 if compressed else 0, len(payload)) + payload


def decode_grpc_frame(data: bytes) -> Tuple[bool, bytes, int]:
    """Decode one gRPC Length-Prefixed-Message frame. Returns (compressed, payload, consumed)."""
    if len(data) < 5:
        raise GatewayError(GRPC_INVALID_ARGUMENT, "truncated gRPC frame header")
    flag, length = struct.unpack(">BI", data[:5])
    if flag not in (0, 1):
        raise GatewayError(GRPC_INVALID_ARGUMENT, f"invalid gRPC compression flag {flag}")
    if length > MAX_GRPC_FRAME_BYTES:
        raise GatewayError(GRPC_INVALID_ARGUMENT, "gRPC frame length exceeds limit")
    if len(data) < 5 + length:
        raise GatewayError(GRPC_INVALID_ARGUMENT, "truncated gRPC frame payload")
    return (flag == 1), data[5 : 5 + length], 5 + length


@dataclass
class GatewayConfig:
    upstream_url: str = "http://127.0.0.1:8080"
    listen_host: str = "127.0.0.1"
    listen_port: int = 50051
    max_inflight: int = 64
    default_timeout_s: float = 30.0
    ca_file: Optional[str] = None
    insecure_skip_verify: bool = False

    def validate(self) -> Tuple[str, str, int]:
        parsed = urllib.parse.urlparse(self.upstream_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"upstream URL scheme must be http or https, got {parsed.scheme!r}")
        if not parsed.hostname:
            raise ValueError("upstream URL missing hostname")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if self.max_inflight < 1 or self.max_inflight > 4096:
            raise ValueError("max_inflight must be in [1, 4096]")
        if self.default_timeout_s <= 0.0 or self.default_timeout_s > 600.0:
            raise ValueError("default_timeout_s must be in (0, 600]")
        if self.ca_file and not os.path.isfile(self.ca_file):
            raise ValueError(f"CA bundle file does not exist: {self.ca_file}")
        return parsed.scheme, parsed.hostname, port


class TriPiGrpcGateway:
    """Thread-safe gRPC -> TriPi HTTP/1.1 bridge with deadlines, cancellation, and backpressure."""

    def __init__(self, cfg: GatewayConfig) -> None:
        self.cfg = cfg
        self.scheme, self.host, self.port = cfg.validate()
        self._sem = threading.BoundedSemaphore(cfg.max_inflight)
        self._ssl_ctx: Optional[ssl.SSLContext] = None
        if self.scheme == "https":
            ctx = ssl.create_default_context(cafile=cfg.ca_file)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            if cfg.insecure_skip_verify:
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            self._ssl_ctx = ctx

    def _open_conn(self, timeout_s: float) -> http.client.HTTPConnection:
        if timeout_s <= 0.0:
            raise GatewayError(GRPC_DEADLINE_EXCEEDED, "deadline exceeded before backend connect")
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=timeout_s, context=self._ssl_ctx
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout_s)

    def _effective_deadline(self, metadata: Dict[str, str],
                            timeout_override_s: Optional[float] = None) -> float:
        meta_timeout = None
        for k, v in metadata.items():
            if k.lower() == "grpc-timeout":
                meta_timeout = parse_grpc_timeout(v)
                break
        eff = self.cfg.default_timeout_s
        if meta_timeout is not None:
            eff = min(eff, meta_timeout)
        if timeout_override_s is not None:
            eff = min(eff, timeout_override_s)
        return time.monotonic() + eff

    def _acquire_slot(self, is_probe: bool) -> bool:
        if is_probe:
            return False
        if not self._sem.acquire(blocking=False):
            raise GatewayError(
                GRPC_RESOURCE_EXHAUSTED,
                f"gateway max_inflight ({self.cfg.max_inflight}) saturated",
                retry_after_s=1,
            )
        return True

    def _request_json(
        self,
        method: str,
        path: str,
        body_obj: Optional[Dict[str, Any]],
        metadata: Dict[str, str],
        cancel_event: Optional[threading.Event] = None,
        is_probe: bool = False,
        timeout_override_s: Optional[float] = None,
    ) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
        if cancel_event and cancel_event.is_set():
            raise GatewayError(GRPC_CANCELLED, "RPC cancelled before dispatch")

        req_id_hint = ""
        if body_obj and isinstance(body_obj.get("request_id"), str):
            req_id_hint = body_obj["request_id"]
        headers = extract_upstream_headers(metadata, body_request_id=req_id_hint)
        headers["Connection"] = "close"

        deadline = self._effective_deadline(metadata, timeout_override_s=timeout_override_s)
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise GatewayError(GRPC_DEADLINE_EXCEEDED, "deadline exceeded prior to dispatch")

        payload_bytes: Optional[bytes] = None
        if body_obj is not None:
            # Propagate remaining deadline into tripi_queue_timeout_ms if not tighter.
            if "tripi_queue_timeout_ms" in body_obj:
                qms = int(body_obj["tripi_queue_timeout_ms"])
                body_obj["tripi_queue_timeout_ms"] = min(qms, max(1, int(rem * 1000.0)))
            payload_bytes = json.dumps(body_obj, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload_bytes))

        acquired = self._acquire_slot(is_probe)
        conn: Optional[http.client.HTTPConnection] = None
        watcher_stop = threading.Event()

        def _cancel_watcher() -> None:
            while not watcher_stop.wait(0.01):
                if cancel_event and cancel_event.is_set():
                    c = conn
                    if c is not None and c.sock is not None:
                        try:
                            c.sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        try:
                            c.close()
                        except OSError:
                            pass
                    return

        watcher: Optional[threading.Thread] = None
        try:
            conn = self._open_conn(rem)
            if cancel_event is not None:
                watcher = threading.Thread(target=_cancel_watcher, daemon=True)
                watcher.start()
            conn.request(method, path, body=payload_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            status = resp.status
        except (socket.timeout, TimeoutError) as exc:
            if cancel_event and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "RPC cancelled by client") from exc
            raise GatewayError(GRPC_DEADLINE_EXCEEDED, "upstream request timed out") from exc
        except OSError as exc:
            if cancel_event and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "RPC cancelled by client") from exc
            raise GatewayError(GRPC_UNAVAILABLE, f"upstream transport error: {exc}") from exc
        finally:
            watcher_stop.set()
            if watcher is not None:
                watcher.join(timeout=0.5)
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            if acquired:
                self._sem.release()

        if cancel_event and cancel_event.is_set():
            raise GatewayError(GRPC_CANCELLED, "RPC cancelled by client")

        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            parsed = {"raw": raw.decode("utf-8", errors="replace")}

        if status != 200:
            retry_s = parse_retry_after(resp_hdrs.get("retry-after"))
            err_msg = ""
            if isinstance(parsed, dict):
                if isinstance(parsed.get("error"), dict):
                    err_msg = str(parsed["error"].get("message", ""))
                elif isinstance(parsed.get("error"), str):
                    err_msg = parsed["error"]
            if not err_msg:
                err_msg = f"upstream returned HTTP {status}"
            raise GatewayError(http_status_to_grpc(status), err_msg, retry_after_s=retry_s)

        return status, resp_hdrs, parsed if isinstance(parsed, dict) else {}

    def health(self, metadata: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        _, _, data = self._request_json("GET", "/health", None, metadata or {}, is_probe=True)
        return {
            "status": str(data.get("status", "ok")),
            "version": str(data.get("version", "")),
            "state": str(data.get("state", "READY")),
        }

    def ready(self, metadata: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        _, _, data = self._request_json("GET", "/ready", None, metadata or {}, is_probe=True)
        return {
            "ready": bool(data.get("ready", True)),
            "state": str(data.get("state", "READY")),
            "loaded_models": int(data.get("loaded_models", 0)),
            "configured_models": int(data.get("configured_models", 0)),
            "detail": str(data.get("detail", "")),
        }

    def _build_chat_payload(self, req: Dict[str, Any], stream: bool) -> Dict[str, Any]:
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            raise GatewayError(GRPC_INVALID_ARGUMENT, "GenerateRequest.messages must be non-empty")
        payload: Dict[str, Any] = {
            "messages": messages,
            "stream": stream,
        }
        if req.get("model"):
            payload["model"] = req["model"]
        sampling = req.get("sampling") or {}
        for key in (
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "stop",
        ):
            if key in sampling and sampling[key] is not None:
                payload[key] = sampling[key]
        if sampling.get("has_seed"):
            payload["seed"] = int(sampling.get("seed", 0))
        sched = req.get("scheduling") or {}
        if sched.get("priority"):
            payload["tripi_priority"] = sched["priority"]
        if sched.get("queue_timeout_ms"):
            payload["tripi_queue_timeout_ms"] = int(sched["queue_timeout_ms"])
        if sched.get("conversation_id"):
            payload["conversation_id"] = sched["conversation_id"]
        if req.get("request_id"):
            payload["request_id"] = req["request_id"]
        return payload

    def generate(
        self,
        req: Dict[str, Any],
        metadata: Optional[Dict[str, str]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        payload = self._build_chat_payload(req, stream=False)
        _, hdrs, data = self._request_json(
            "POST",
            "/v1/chat/completions",
            payload,
            metadata or {},
            cancel_event=cancel_event,
        )
        choices = data.get("choices") or [{}]
        c0 = choices[0] if choices else {}
        msg = c0.get("message") or {}
        return {
            "id": str(data.get("id", "")),
            "model": str(data.get("model", "")),
            "request_id": hdrs.get("x-request-id", req.get("request_id", "")),
            "content": str(msg.get("content", "") or ""),
            "reasoning_content": str(msg.get("reasoning_content", "") or ""),
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": str(c0.get("finish_reason", "") or ""),
            "usage": data.get("usage") or {},
        }

    def generate_stream(
        self,
        req: Dict[str, Any],
        metadata: Optional[Dict[str, str]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Dict[str, Any]]:
        meta = metadata or {}
        if cancel_event and cancel_event.is_set():
            raise GatewayError(GRPC_CANCELLED, "stream cancelled before start")

        payload = self._build_chat_payload(req, stream=True)
        headers = extract_upstream_headers(meta, body_request_id=str(req.get("request_id", "")))
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "text/event-stream"
        headers["Connection"] = "close"

        deadline = self._effective_deadline(meta)
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise GatewayError(GRPC_DEADLINE_EXCEEDED, "deadline exceeded prior to stream start")
        if "tripi_queue_timeout_ms" in payload:
            payload["tripi_queue_timeout_ms"] = min(
                int(payload["tripi_queue_timeout_ms"]), max(1, int(rem * 1000.0))
            )
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Length"] = str(len(body_bytes))

        acquired = self._acquire_slot(is_probe=False)
        conn: Optional[http.client.HTTPConnection] = None
        watcher_stop = threading.Event()

        def _cancel_watcher() -> None:
            while not watcher_stop.wait(0.01):
                if cancel_event and cancel_event.is_set():
                    c = conn
                    if c is not None and c.sock is not None:
                        try:
                            c.sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        try:
                            c.close()
                        except OSError:
                            pass
                    return

        watcher: Optional[threading.Thread] = None
        try:
            conn = self._open_conn(rem)
            if cancel_event is not None:
                watcher = threading.Thread(target=_cancel_watcher, daemon=True)
                watcher.start()
            conn.request("POST", "/v1/chat/completions", body=body_bytes, headers=headers)
            resp = conn.getresponse()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            if resp.status != 200:
                raw = resp.read()
                retry_s = parse_retry_after(resp_hdrs.get("retry-after"))
                raise GatewayError(
                    http_status_to_grpc(resp.status),
                    raw.decode("utf-8", errors="replace") or f"HTTP {resp.status}",
                    retry_after_s=retry_s,
                )

            req_id = resp_hdrs.get("x-request-id", req.get("request_id", ""))
            seq = 0
            current_event = ""
            while True:
                if cancel_event and cancel_event.is_set():
                    raise GatewayError(GRPC_CANCELLED, "stream cancelled by client")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise GatewayError(GRPC_DEADLINE_EXCEEDED, "stream deadline exceeded")
                if conn.sock is not None:
                    conn.sock.settimeout(rem)
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    current_event = ""
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip().lower()
                    continue
                if not line.startswith("data:"):
                    continue
                data_part = line[5:].strip()
                if data_part == "[DONE]":
                    yield {
                        "id": "",
                        "model": req.get("model", ""),
                        "request_id": req_id,
                        "sequence": seq,
                        "delta_content": "",
                        "delta_reasoning": "",
                        "delta_tool_calls": [],
                        "finish_reason": "stop",
                        "usage": {},
                        "is_final": True,
                    }
                    break
                try:
                    ev = json.loads(data_part)
                except ValueError as exc:
                    raise GatewayError(GRPC_INTERNAL, f"malformed SSE JSON frame: {exc}") from exc
                if current_event == "error" or (isinstance(ev, dict) and "error" in ev):
                    raise sse_error_to_grpc(ev)
                choices = ev.get("choices") or [{}]
                c0 = choices[0] if choices else {}
                delta = c0.get("delta") or {}
                fin = str(c0.get("finish_reason") or "")
                yield {
                    "id": str(ev.get("id", "")),
                    "model": str(ev.get("model", "")),
                    "request_id": req_id,
                    "sequence": seq,
                    "delta_content": str(delta.get("content") or ""),
                    "delta_reasoning": str(delta.get("reasoning_content") or ""),
                    "delta_tool_calls": delta.get("tool_calls") or [],
                    "finish_reason": fin,
                    "usage": ev.get("usage") or {},
                    "is_final": False,
                }
                seq += 1
        except GatewayError:
            raise
        except (socket.timeout, TimeoutError) as exc:
            if cancel_event and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "stream cancelled by client") from exc
            raise GatewayError(GRPC_DEADLINE_EXCEEDED, "stream deadline exceeded") from exc
        except OSError as exc:
            if cancel_event and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "stream cancelled by client") from exc
            raise GatewayError(GRPC_UNAVAILABLE, f"upstream stream broken: {exc}") from exc
        finally:
            watcher_stop.set()
            if watcher is not None:
                watcher.join(timeout=0.5)
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            if acquired:
                self._sem.release()

    def embed(
        self,
        req: Dict[str, Any],
        metadata: Optional[Dict[str, str]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        inputs = req.get("inputs")
        if not isinstance(inputs, list) or not inputs:
            raise GatewayError(GRPC_INVALID_ARGUMENT, "EmbedRequest.inputs must be non-empty")
        payload: Dict[str, Any] = {
            "input": inputs,
            "encoding_format": req.get("encoding_format") or "float",
        }
        if req.get("model"):
            payload["model"] = req["model"]
        if req.get("dimensions"):
            payload["dimensions"] = int(req["dimensions"])
        if req.get("request_id"):
            payload["request_id"] = req["request_id"]

        _, hdrs, data = self._request_json(
            "POST",
            "/v1/embeddings",
            payload,
            metadata or {},
            cancel_event=cancel_event,
        )
        vectors = []
        for item in data.get("data") or []:
            emb = item.get("embedding")
            if isinstance(emb, str):
                vectors.append({"index": int(item.get("index", 0)), "base64_values": emb})
            else:
                vectors.append({"index": int(item.get("index", 0)), "values": emb or []})
        return {
            "model": str(data.get("model", "")),
            "role": str(data.get("role", "static")),
            "request_id": hdrs.get("x-request-id", req.get("request_id", "")),
            "data": vectors,
            "usage": data.get("usage") or {},
        }


def make_bridge_http_handler(gw: TriPiGrpcGateway):
    """Create a stdlib HTTP/1.1 gRPC-JSON bridge handler for --serve mode."""

    class BridgeHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_grpc_json(
            self,
            http_code: int,
            grpc_code: int,
            body_obj: Dict[str, Any],
            retry_after_s: int = 0,
            grpc_msg: str = "",
        ) -> None:
            raw = json.dumps(body_obj, separators=(",", ":")).encode("utf-8")
            self.send_response(http_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("grpc-status", str(grpc_code))
            if grpc_msg:
                self.send_header("grpc-message", urllib.parse.quote(grpc_msg))
            if retry_after_s > 0:
                self.send_header("Retry-After", str(retry_after_s))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            prefix = f"/{SERVICE_FULL_NAME}/"
            if not self.path.startswith(prefix):
                self._send_grpc_json(
                    404, GRPC_UNIMPLEMENTED, {"error": "unknown service/method"}, grpc_msg="unknown"
                )
                return
            method_name = self.path[len(prefix) :]
            raw_cl = self.headers.get("Content-Length", "0")
            try:
                clen = int((raw_cl or "0").strip())
            except ValueError:
                self._send_grpc_json(
                    400,
                    GRPC_INVALID_ARGUMENT,
                    {"error": "invalid Content-Length header"},
                    grpc_msg="invalid Content-Length",
                )
                return
            if clen < 0 or clen > MAX_GRPC_FRAME_BYTES:
                self._send_grpc_json(
                    400 if clen < 0 else 413,
                    GRPC_INVALID_ARGUMENT,
                    {"error": "invalid or oversized Content-Length"},
                )
                return
            raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                req_obj = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                self._send_grpc_json(400, GRPC_INVALID_ARGUMENT, {"error": "invalid JSON payload"})
                return

            meta = {k.lower(): v for k, v in self.headers.items()}
            try:
                if method_name == "Health":
                    self._send_grpc_json(200, GRPC_OK, gw.health(meta))
                elif method_name == "Ready":
                    self._send_grpc_json(200, GRPC_OK, gw.ready(meta))
                elif method_name == "Generate":
                    self._send_grpc_json(200, GRPC_OK, gw.generate(req_obj, meta))
                elif method_name == "Embed":
                    self._send_grpc_json(200, GRPC_OK, gw.embed(req_obj, meta))
                elif method_name == "GenerateStream":
                    chunks = list(gw.generate_stream(req_obj, meta))
                    self._send_grpc_json(200, GRPC_OK, {"chunks": chunks})
                else:
                    self._send_grpc_json(404, GRPC_UNIMPLEMENTED, {"error": "unknown RPC"})
            except GatewayError as ge:
                http_code = 200 if ge.code == GRPC_OK else 502
                if ge.code == GRPC_INVALID_ARGUMENT:
                    http_code = 400
                elif ge.code == GRPC_UNAUTHENTICATED:
                    http_code = 401
                elif ge.code == GRPC_PERMISSION_DENIED:
                    http_code = 403
                elif ge.code == GRPC_DEADLINE_EXCEEDED:
                    http_code = 504
                elif ge.code == GRPC_RESOURCE_EXHAUSTED:
                    http_code = 429
                elif ge.code == GRPC_UNAVAILABLE:
                    http_code = 503
                self._send_grpc_json(
                    http_code,
                    ge.code,
                    {"grpc_status": ge.code_name, "error": ge.message},
                    retry_after_s=ge.retry_after_s,
                    grpc_msg=ge.message,
                )

    return BridgeHandler


def run_self_test() -> int:
    """Comprehensive stdlib-only loopback self-test verifying all H6 gateway invariants."""
    proto_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), PROTO_FILENAME)
    assert os.path.isfile(proto_path), f"missing schema file: {proto_path}"
    with open(proto_path, "r", encoding="utf-8") as pf:
        proto_text = pf.read()
    for rpc in ("Generate(", "GenerateStream(", "Embed(", "Health(", "Ready("):
        assert rpc in proto_text, f"missing RPC {rpc} in {PROTO_FILENAME}"

    # 1. gRPC frame codec round-trip & malformed rejection
    frame = encode_grpc_frame(b'{"hello":"tripi"}', compressed=False)
    comp, dec, cons = decode_grpc_frame(frame)
    assert not comp and dec == b'{"hello":"tripi"}' and cons == len(frame)
    for bad in (b"\x00\x00", b"\x02\x00\x00\x00\x01a", b"\x00\x00\x00\x00\x05abc"):
        try:
            decode_grpc_frame(bad)
            raise AssertionError("malformed frame unexpectedly decoded")
        except GatewayError as ge:
            assert ge.code == GRPC_INVALID_ARGUMENT

    # 2. Deadline parser & header sanitization
    assert abs((parse_grpc_timeout("500m") or 0.0) - 0.5) < 1e-6
    assert abs((parse_grpc_timeout("2S") or 0.0) - 2.0) < 1e-6
    assert abs((parse_grpc_timeout("1500u") or 0.0) - 0.0015) < 1e-9
    try:
        parse_grpc_timeout("invalid")
        raise AssertionError("bad grpc-timeout accepted")
    except GatewayError as ge:
        assert ge.code == GRPC_INVALID_ARGUMENT

    try:
        extract_upstream_headers({"authorization": "Bearer good\r\nX-Evil: 1"})
        raise AssertionError("CRLF header injection accepted")
    except GatewayError as ge:
        assert ge.code == GRPC_INVALID_ARGUMENT

    try:
        extract_upstream_headers({"authorization": "Bearer tokA", "x-api-key": "tokB"})
        raise AssertionError("conflicting credentials accepted")
    except GatewayError as ge:
        assert ge.code == GRPC_UNAUTHENTICATED

    # 3. Spin up an in-process mock tripi-server HTTP/1.1 loopback backend
    state = {
        "ready": True,
        "last_headers": {},
        "last_body": {},
        "stream_cancelled_observed": threading.Event(),
        "inflight_gate": threading.Event(),
        "inflight_entered": threading.Event(),
    }

    class MockTriPiHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any], extra: Optional[Dict[str, str]] = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            req_id = self.headers.get("X-Request-ID")
            if req_id:
                self.send_header("X-Request-ID", req_id)
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "version": "1.15.2", "state": "READY"})
            elif self.path == "/ready":
                if state["ready"]:
                    self._send_json(
                        200,
                        {"ready": True, "state": "READY", "loaded_models": 1, "configured_models": 1},
                    )
                else:
                    self._send_json(
                        503,
                        {"error": "server draining"},
                        extra={"Retry-After": "1"},
                    )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen else {}
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            state["last_headers"] = hdrs
            state["last_body"] = body

            auth = hdrs.get("authorization", "")
            if auth == "Bearer forbidden":
                self._send_json(403, {"error": {"message": "scope denied"}})
                return
            if auth != "Bearer test-secret":
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return

            if self.path == "/v1/embeddings":
                self._send_json(
                    200,
                    {
                        "model": body.get("model", "static-embed"),
                        "role": "static",
                        "data": [{"index": 0, "embedding": [0.6, 0.8]}],
                        "usage": {"prompt_tokens": 4, "total_tokens": 4},
                    },
                )
                return

            if self.path == "/v1/chat/completions":
                prompt = str((body.get("messages") or [{}])[0].get("content", ""))
                if prompt == "HTTP_DATE_RETRY_AFTER":
                    self._send_json(
                        429,
                        {"error": {"message": "rate limited"}},
                        extra={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},
                    )
                    return
                if prompt == "SLOW_TIMEOUT":
                    time.sleep(0.35)
                    try:
                        self._send_json(200, {"id": "late", "choices": []})
                    except OSError:
                        pass
                    return
                if prompt == "HOLD_INFLIGHT":
                    state["inflight_entered"].set()
                    state["inflight_gate"].wait(timeout=2.0)
                    self._send_json(
                        200,
                        {
                            "id": "held-1",
                            "model": "qwen",
                            "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
                        },
                    )
                    return
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    req_id = self.headers.get("X-Request-ID")
                    if req_id:
                        self.send_header("X-Request-ID", req_id)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if prompt == "SSE_TIMEOUT_ERR":
                        self.wfile.write(
                            b'event: error\ndata: {"error":{"type":"timeout_error","code":"queue_timeout","message":"queued deadline expired"}}\n\n'
                        )
                        self.wfile.flush()
                        return
                    if prompt == "SSE_SERVER_ERR":
                        self.wfile.write(
                            b'event: error\ndata: {"error":{"type":"server_error","message":"backend fault"}}\n\n'
                        )
                        self.wfile.flush()
                        return
                    chunks = ["Hel", "lo ", "TriPi"]
                    if prompt == "CANCEL_STREAM":
                        chunks = ["part1", "WAIT_CANCEL", "never"]
                    for ch in chunks:
                        if ch == "WAIT_CANCEL":
                            for _ in range(40):
                                time.sleep(0.02)
                                try:
                                    self.wfile.write(b": keepalive\n\n")
                                    self.wfile.flush()
                                except OSError:
                                    state["stream_cancelled_observed"].set()
                                    return
                            return
                        ev = {
                            "id": "cmpl-s1",
                            "model": body.get("model", "qwen"),
                            "choices": [{"delta": {"content": ch}, "finish_reason": None}],
                        }
                        try:
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except OSError:
                            state["stream_cancelled_observed"].set()
                            return
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                    return

                self._send_json(
                    200,
                    {
                        "id": "cmpl-1",
                        "model": body.get("model", "qwen"),
                        "choices": [
                            {"message": {"content": f"echo:{prompt}"}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                    },
                )
                return

            self._send_json(404, {"error": "unknown route"})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockTriPiHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()

    try:
        gw = TriPiGrpcGateway(
            GatewayConfig(
                upstream_url=f"http://127.0.0.1:{port}",
                max_inflight=1,
                default_timeout_s=5.0,
            )
        )

        # 3a. Health & Ready (200 and 503 draining)
        h = gw.health()
        assert h["status"] == "ok" and h["state"] == "READY"
        r = gw.ready()
        assert r["ready"] is True and r["loaded_models"] == 1
        state["ready"] = False
        try:
            gw.ready()
            raise AssertionError("expected UNAVAILABLE when draining")
        except GatewayError as ge:
            assert ge.code == GRPC_UNAVAILABLE and ge.retry_after_s == 1
        state["ready"] = True

        # 3b. Auth propagation + 401/403 mapping
        try:
            gw.generate({"messages": [{"role": "user", "content": "hi"}]}, metadata={})
            raise AssertionError("expected UNAUTHENTICATED")
        except GatewayError as ge:
            assert ge.code == GRPC_UNAUTHENTICATED

        try:
            gw.generate(
                {"messages": [{"role": "user", "content": "hi"}]},
                metadata={"authorization": "Bearer forbidden"},
            )
            raise AssertionError("expected PERMISSION_DENIED")
        except GatewayError as ge:
            assert ge.code == GRPC_PERMISSION_DENIED

        auth_meta = {
            "authorization": "Bearer test-secret",
            "x-tenant-id": "tenant-alpha",
            "x-request-id": "req-grpc-001",
            "grpc-timeout": "2S",
        }
        gen = gw.generate(
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "ping"}],
                "scheduling": {"priority": "interactive", "queue_timeout_ms": 99999},
            },
            metadata=auth_meta,
        )
        assert gen["content"] == "echo:ping"
        assert gen["request_id"] == "req-grpc-001"
        assert state["last_headers"].get("x-tenant-id") == "tenant-alpha"
        assert state["last_body"].get("tripi_queue_timeout_ms", 99999) <= 2000

        # 3c. Streaming SSE -> gRPC stream chunks
        chunks = list(
            gw.generate_stream(
                {"model": "qwen4", "messages": [{"role": "user", "content": "stream"}]},
                metadata=auth_meta,
            )
        )
        joined = "".join(c["delta_content"] for c in chunks)
        assert joined == "Hello TriPi" and chunks[-1]["is_final"] is True

        # 3d. Embeddings
        emb = gw.embed({"model": "static-embed", "inputs": ["hello"]}, metadata=auth_meta)
        assert emb["role"] == "static" and emb["data"][0]["values"] == [0.6, 0.8]

        # 3e. Deadline forwarding -> DEADLINE_EXCEEDED
        try:
            gw.generate(
                {"messages": [{"role": "user", "content": "SLOW_TIMEOUT"}]},
                metadata={"authorization": "Bearer test-secret", "grpc-timeout": "80m"},
            )
            raise AssertionError("expected DEADLINE_EXCEEDED")
        except GatewayError as ge:
            assert ge.code == GRPC_DEADLINE_EXCEEDED

        # 3f. Client cancellation aborts upstream SSE cleanly
        cancel_ev = threading.Event()
        got_chunks: List[str] = []
        cancelled_code = GRPC_OK
        try:
            for ch in gw.generate_stream(
                {"messages": [{"role": "user", "content": "CANCEL_STREAM"}]},
                metadata=auth_meta,
                cancel_event=cancel_ev,
            ):
                got_chunks.append(ch["delta_content"])
                cancel_ev.set()
        except GatewayError as ge:
            cancelled_code = ge.code
        assert got_chunks == ["part1"]
        assert cancelled_code == GRPC_CANCELLED
        assert state["stream_cancelled_observed"].wait(timeout=1.0), "backend did not observe cancel"

        # 3g. Backpressure (max_inflight=1 -> RESOURCE_EXHAUSTED on second concurrent call)
        holder_res: Dict[str, Any] = {}

        def _hold() -> None:
            holder_res["resp"] = gw.generate(
                {"messages": [{"role": "user", "content": "HOLD_INFLIGHT"}]},
                metadata=auth_meta,
            )

        ht = threading.Thread(target=_hold)
        ht.start()
        assert state["inflight_entered"].wait(timeout=1.0)
        try:
            gw.generate(
                {"messages": [{"role": "user", "content": "overflow"}]},
                metadata=auth_meta,
            )
            raise AssertionError("expected RESOURCE_EXHAUSTED under max_inflight=1")
        except GatewayError as ge:
            assert ge.code == GRPC_RESOURCE_EXHAUSTED and ge.retry_after_s == 1
        # Probes MUST bypass inference backpressure!
        assert gw.health()["status"] == "ok"
        state["inflight_gate"].set()
        ht.join(timeout=2.0)
        assert holder_res["resp"]["content"] == "done"

        # 3h. Post-header SSE error events (timeout_error -> DEADLINE_EXCEEDED, server_error -> INTERNAL)
        try:
            list(
                gw.generate_stream(
                    {"messages": [{"role": "user", "content": "SSE_TIMEOUT_ERR"}]},
                    metadata=auth_meta,
                )
            )
            raise AssertionError("expected DEADLINE_EXCEEDED on SSE timeout_error")
        except GatewayError as ge:
            assert ge.code == GRPC_DEADLINE_EXCEEDED

        try:
            list(
                gw.generate_stream(
                    {"messages": [{"role": "user", "content": "SSE_SERVER_ERR"}]},
                    metadata=auth_meta,
                )
            )
            raise AssertionError("expected INTERNAL on SSE server_error")
        except GatewayError as ge:
            assert ge.code == GRPC_INTERNAL

        # 3i. Non-integer HTTP-date Retry-After on both unary & streaming 429
        try:
            gw.generate(
                {"messages": [{"role": "user", "content": "HTTP_DATE_RETRY_AFTER"}]},
                metadata=auth_meta,
            )
            raise AssertionError("expected RESOURCE_EXHAUSTED on HTTP-date Retry-After")
        except GatewayError as ge:
            assert ge.code == GRPC_RESOURCE_EXHAUSTED and ge.retry_after_s == 0

        try:
            list(
                gw.generate_stream(
                    {"messages": [{"role": "user", "content": "HTTP_DATE_RETRY_AFTER"}]},
                    metadata=auth_meta,
                )
            )
            raise AssertionError("expected RESOURCE_EXHAUSTED on streaming HTTP-date Retry-After")
        except GatewayError as ge:
            assert ge.code == GRPC_RESOURCE_EXHAUSTED and ge.retry_after_s == 0

        # 3j. BridgeHandler malformed Content-Length -> HTTP 400 + INVALID_ARGUMENT (no ValueError crash)
        bsrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_bridge_http_handler(gw))
        bport = bsrv.server_address[1]
        bt = threading.Thread(target=bsrv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        bt.start()
        try:
            with socket.create_connection(("127.0.0.1", bport), timeout=2.0) as bs:
                bs.sendall(
                    f"POST /{SERVICE_FULL_NAME}/Health HTTP/1.1\r\n"
                    f"Host: 127.0.0.1\r\n"
                    f"Content-Length: notanumber\r\n"
                    f"Connection: close\r\n\r\n".encode("ascii")
                )
                raw_resp = b""
                while True:
                    chunk = bs.recv(4096)
                    if not chunk:
                        break
                    raw_resp += chunk
            assert b"HTTP/1.1 400 " in raw_resp, f"unexpected bridge response: {raw_resp!r}"
            assert b"grpc-status: 3\r\n" in raw_resp.lower()
        finally:
            bsrv.shutdown()
            bsrv.server_close()

        print("grpc_gateway --self-test: ALL PASS (schema, codec, auth, stream, sse-errors, embed, deadline, cancel, backpressure, retry-after, bridge)")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="TriPi optional gRPC gateway adapter (H6)")
    ap.add_argument("--upstream", default="http://127.0.0.1:8080", help="Upstream tripi-server URL")
    ap.add_argument("--listen-host", default="127.0.0.1", help="Gateway listen address")
    ap.add_argument("--listen-port", type=int, default=50051, help="Gateway listen port")
    ap.add_argument("--max-inflight", type=int, default=64, help="Max concurrent inference RPCs")
    ap.add_argument("--default-timeout-s", type=float, default=30.0, help="Default RPC timeout (s)")
    ap.add_argument("--ca-file", default=None, help="CA bundle for HTTPS upstream verification")
    ap.add_argument("--dry-run", action="store_true", help="Validate config/schema and exit")
    ap.add_argument("--self-test", action="store_true", help="Run loopback self-test suite and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    cfg = GatewayConfig(
        upstream_url=args.upstream,
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        max_inflight=args.max_inflight,
        default_timeout_s=args.default_timeout_s,
        ca_file=args.ca_file,
    )
    scheme, host, port = cfg.validate()
    proto_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), PROTO_FILENAME)
    if not os.path.isfile(proto_path):
        print(f"error: schema missing at {proto_path}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "service": SERVICE_FULL_NAME,
                    "schema": proto_path,
                    "upstream": f"{scheme}://{host}:{port}",
                    "listen": f"{cfg.listen_host}:{cfg.listen_port}",
                    "max_inflight": cfg.max_inflight,
                    "default_timeout_s": cfg.default_timeout_s,
                },
                indent=2,
            )
        )
        return 0

    gw = TriPiGrpcGateway(cfg)
    handler = make_bridge_http_handler(gw)
    srv = http.server.ThreadingHTTPServer((cfg.listen_host, cfg.listen_port), handler)
    print(
        f"tripi grpc_gateway listening on {cfg.listen_host}:{cfg.listen_port} -> {cfg.upstream_url}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
