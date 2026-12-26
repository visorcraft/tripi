#!/usr/bin/env python3
"""
tools/grpc_gateway/gateway.py - Real Python grpcio HTTP/2 + Protobuf gateway
                                adapter for TriPi (Phase 5A / Wave 6 H6).

Bridges versioned tripi.inference.v1.TriPiInferenceService RPCs
(Generate, GenerateStream, Embed, Health, Ready) to tripi-server HTTP/1.1
endpoints over plaintext HTTP or HTTPS without adding any mandatory gRPC or
OpenSSL dependency to the core C11 TriPi engine.

Key guarantees:
  - Real grpc.server(ThreadPoolExecutor) HTTP/2 + Protobuf transport implementing
    TriPiInferenceServiceServicer with optional TLS and mTLS server credentials.
  - True token-by-token server streaming (GenerateStream) yielding live chunks
    directly from upstream SSE, wiring context.add_callback client cancellation
    and grpc-timeout deadlines immediately to upstream HTTP socket close.
  - Auth header propagation (Authorization / x-api-key, x-tenant-id, x-request-id)
    with strict CRLF injection, duplicate, and conflicting-credential rejection.
  - Monotonic gRPC deadline parsing (grpc-timeout H/M/S/m/u/n and gRPC context
    time_remaining()) forwarded into socket timeouts + tripi_queue_timeout_ms,
    yielding DEADLINE_EXCEEDED (4).
  - Bounded in-flight backpressure (--max-inflight -> RESOURCE_EXHAUSTED (8) +
    retry-after trailing metadata), while Health/Ready probes bypass saturation.
  - Built-in --check-proto-sync CI verifier, --dry-run config validation, and
    backwards-compatible --self-test (works on stdlib-only host python3 and
    automatically exercises real grpc.insecure_channel when grpcio is installed).
"""

from __future__ import annotations

import argparse
from concurrent import futures
import hmac
import http.client
import http.server
import json
import os
import re
import signal
import socket
import ssl
import struct
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

# Ensure generated sibling stubs (tripi_inference_pb2*.py) resolve cleanly regardless
# of whether gateway.py is executed directly or imported as a module.
_GATEWAY_DIR = os.path.dirname(os.path.abspath(__file__))
if _GATEWAY_DIR not in sys.path:
    sys.path.insert(0, _GATEWAY_DIR)

try:
    import grpc  # type: ignore[import-not-found]
    import tripi_inference_pb2 as _pb2  # type: ignore[import-not-found]
    import tripi_inference_pb2_grpc as _pb2_grpc  # type: ignore[import-not-found]
    GRPC_AVAILABLE = True
    _GRPC_IMPORT_ERROR: Optional[str] = None
except Exception as _exc:  # pragma: no cover - stdlib-only host fallback
    grpc = None  # type: ignore[assignment]
    _pb2 = None  # type: ignore[assignment]
    _pb2_grpc = None  # type: ignore[assignment]
    GRPC_AVAILABLE = False
    _GRPC_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"


SERVICE_FULL_NAME = "tripi.inference.v1.TriPiInferenceService"
PROTO_FILENAME = "tripi_inference.proto"
PB2_FILENAME = "tripi_inference_pb2.py"
PB2_GRPC_FILENAME = "tripi_inference_pb2_grpc.py"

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
DEFAULT_MAX_SSE_LINE_BYTES = 1024 * 1024  # 1 MiB bounded SSE line cap
DEFAULT_CLIENT_READ_TIMEOUT_S = 30.0

MetadataInput = Union[Dict[str, str], Sequence[Tuple[str, Any]]]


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


def grpc_code_to_status(code: int) -> Any:
    """Map integer canonical gRPC code to grpc.StatusCode."""
    if not GRPC_AVAILABLE:
        return code
    mapping = {
        GRPC_OK: grpc.StatusCode.OK,
        GRPC_CANCELLED: grpc.StatusCode.CANCELLED,
        GRPC_UNKNOWN: grpc.StatusCode.UNKNOWN,
        GRPC_INVALID_ARGUMENT: grpc.StatusCode.INVALID_ARGUMENT,
        GRPC_DEADLINE_EXCEEDED: grpc.StatusCode.DEADLINE_EXCEEDED,
        GRPC_NOT_FOUND: grpc.StatusCode.NOT_FOUND,
        GRPC_PERMISSION_DENIED: grpc.StatusCode.PERMISSION_DENIED,
        GRPC_RESOURCE_EXHAUSTED: grpc.StatusCode.RESOURCE_EXHAUSTED,
        GRPC_ABORTED: grpc.StatusCode.ABORTED,
        GRPC_UNIMPLEMENTED: grpc.StatusCode.UNIMPLEMENTED,
        GRPC_INTERNAL: grpc.StatusCode.INTERNAL,
        GRPC_UNAVAILABLE: grpc.StatusCode.UNAVAILABLE,
        GRPC_UNAUTHENTICATED: grpc.StatusCode.UNAUTHENTICATED,
    }
    return mapping.get(code, grpc.StatusCode.UNKNOWN)


class RpcCancelToken:
    """
    Thread-safe cancellation token compatible with threading.Event (is_set/set)
    that ALSO immediately shuts down an attached upstream HTTPConnection socket
    when cancelled (zero polling delay when wired to grpc.ServicerContext.add_callback).
    """

    def __init__(self) -> None:
        self._ev = threading.Event()
        self._lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        self._sock: Optional[socket.socket] = None

    def is_set(self) -> bool:
        return self._ev.is_set()

    def set(self) -> None:
        self.cancel()

    def attach(
        self,
        conn: Optional[http.client.HTTPConnection],
        sock: Optional[socket.socket] = None,
    ) -> None:
        eff_sock = (
            sock
            if sock is not None
            else (getattr(conn, "sock", None) if conn is not None else None)
        )
        should_abort = False
        with self._lock:
            self._conn = conn
            self._sock = eff_sock
            should_abort = self._ev.is_set() and (conn is not None or eff_sock is not None)
        if should_abort:
            self._abort_conn(conn, eff_sock)

    def cancel(self) -> None:
        self._ev.set()
        with self._lock:
            conn = self._conn
            sock = self._sock
        if conn is not None or sock is not None:
            self._abort_conn(conn, sock)

    @staticmethod
    def _abort_conn(
        conn: Optional[http.client.HTTPConnection],
        sock: Optional[socket.socket] = None,
    ) -> None:
        conn_sock = getattr(conn, "sock", None) if conn is not None else None
        socks: List[socket.socket] = []
        if sock is not None:
            socks.append(sock)
        if conn_sock is not None and conn_sock is not sock:
            socks.append(conn_sock)
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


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


def _iter_metadata_pairs(metadata: Optional[MetadataInput]) -> Iterable[Tuple[str, Any]]:
    if metadata is None:
        return ()
    if isinstance(metadata, dict):
        return metadata.items()
    return metadata


def extract_upstream_headers(
    metadata: Optional[MetadataInput],
    body_request_id: str = "",
) -> Dict[str, str]:
    """Validate and forward auth, tenant, and correlation metadata safely."""
    norm: Dict[str, str] = {}
    for k, v in _iter_metadata_pairs(metadata):
        if v is None:
            continue
        lk = str(k).lower().strip()
        if lk.endswith("-bin"):
            continue
        if isinstance(v, bytes):
            try:
                v_str = v.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise GatewayError(
                    GRPC_INVALID_ARGUMENT, f"non-UTF8 metadata value for '{lk}'"
                ) from exc
        else:
            v_str = str(v)
        sv = sanitize_header_value(lk, v_str)
        if lk in norm and norm[lk] != sv:
            raise GatewayError(GRPC_INVALID_ARGUMENT, f"conflicting duplicate metadata '{lk}'")
        norm[lk] = sv

    out: Dict[str, str] = {}
    auth = norm.get("authorization", "")
    api_key = norm.get("x-api-key", "")
    if auth and api_key:
        bearer_tok = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not bearer_tok or not hmac.compare_digest(
            bearer_tok.encode("utf-8"), api_key.encode("utf-8")
        ):
            raise GatewayError(
                GRPC_UNAUTHENTICATED,
                "conflicting authorization and x-api-key credentials",
            )
        # Canonicalize matching dual credentials to a SINGLE upstream header
        # because tripi-server's strict HTTP parser rejects requests carrying both.
        out["Authorization"] = f"Bearer {bearer_tok}"
    elif auth:
        out["Authorization"] = auth
    elif api_key:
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
    max_workers: int = 32
    default_timeout_s: float = 30.0
    ca_file: Optional[str] = None
    insecure_skip_verify: bool = False
    server_cert_file: Optional[str] = None
    server_key_file: Optional[str] = None
    client_ca_file: Optional[str] = None
    require_client_cert: bool = False
    max_message_bytes: int = MAX_GRPC_FRAME_BYTES
    max_upstream_response_bytes: int = MAX_GRPC_FRAME_BYTES
    max_sse_line_bytes: int = DEFAULT_MAX_SSE_LINE_BYTES
    client_read_timeout_s: float = DEFAULT_CLIENT_READ_TIMEOUT_S

    @property
    def tls_enabled(self) -> bool:
        return bool(self.server_cert_file or self.server_key_file)

    def validate(self) -> Tuple[str, str, int]:
        parsed = urllib.parse.urlparse(self.upstream_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"upstream URL scheme must be http or https, got {parsed.scheme!r}")
        if not parsed.hostname:
            raise ValueError("upstream URL missing hostname")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if self.max_inflight < 1 or self.max_inflight > 4096:
            raise ValueError("max_inflight must be in [1, 4096]")
        if self.max_workers < 1 or self.max_workers > 512:
            raise ValueError("max_workers must be in [1, 512]")
        if self.default_timeout_s <= 0.0 or self.default_timeout_s > 600.0:
            raise ValueError("default_timeout_s must be in (0, 600]")
        if self.client_read_timeout_s <= 0.0 or self.client_read_timeout_s > 600.0:
            raise ValueError("client_read_timeout_s must be in (0, 600]")
        if self.max_upstream_response_bytes < 256 or self.max_upstream_response_bytes > 64 * 1024 * 1024:
            raise ValueError("max_upstream_response_bytes must be in [256, 67108864]")
        if self.max_sse_line_bytes < 128 or self.max_sse_line_bytes > MAX_GRPC_FRAME_BYTES:
            raise ValueError("max_sse_line_bytes must be in [128, MAX_GRPC_FRAME_BYTES]")
        if self.ca_file and not os.path.isfile(self.ca_file):
            raise ValueError(f"CA bundle file does not exist: {self.ca_file}")
        if bool(self.server_cert_file) != bool(self.server_key_file):
            raise ValueError("both --server-cert and --server-key must be specified together")
        if self.server_cert_file and not os.path.isfile(self.server_cert_file):
            raise ValueError(f"server cert file does not exist: {self.server_cert_file}")
        if self.server_key_file and not os.path.isfile(self.server_key_file):
            raise ValueError(f"server key file does not exist: {self.server_key_file}")
        if self.client_ca_file and not os.path.isfile(self.client_ca_file):
            raise ValueError(f"client CA file does not exist: {self.client_ca_file}")
        if self.require_client_cert and not (self.tls_enabled and self.client_ca_file):
            raise ValueError("--require-client-cert requires --server-cert, --server-key, and --client-ca")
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

    def _effective_deadline(
        self,
        metadata: Optional[MetadataInput],
        timeout_override_s: Optional[float] = None,
    ) -> float:
        meta_timeout = None
        for k, v in _iter_metadata_pairs(metadata):
            if str(k).lower().strip() == "grpc-timeout" and v is not None:
                meta_timeout = parse_grpc_timeout(
                    v.decode("utf-8") if isinstance(v, bytes) else str(v)
                )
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
        metadata: Optional[MetadataInput],
        cancel_event: Optional[Union[threading.Event, RpcCancelToken]] = None,
        is_probe: bool = False,
        timeout_override_s: Optional[float] = None,
    ) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
        if cancel_event is not None and cancel_event.is_set():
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
        sock: Optional[socket.socket] = None
        resp: Optional[http.client.HTTPResponse] = None
        watcher_stop = threading.Event()
        use_token = isinstance(cancel_event, RpcCancelToken)

        def _cancel_watcher() -> None:
            while not watcher_stop.wait(0.005):
                if cancel_event is not None and cancel_event.is_set():
                    RpcCancelToken._abort_conn(conn, sock)
                    return

        watcher: Optional[threading.Thread] = None
        try:
            conn = self._open_conn(rem)
            if use_token:
                cancel_event.attach(conn)  # type: ignore[union-attr]
            elif cancel_event is not None:
                watcher = threading.Thread(target=_cancel_watcher, daemon=True)
                watcher.start()
            conn.connect()
            sock = conn.sock
            if use_token:
                cancel_event.attach(conn, sock)  # type: ignore[union-attr]
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "RPC cancelled by client")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise GatewayError(GRPC_DEADLINE_EXCEEDED, "upstream request timed out")
            if sock is not None:
                sock.settimeout(rem)
            conn.request(method, path, body=payload_bytes, headers=headers)
            if conn.sock is not None and conn.sock is not sock:
                sock = conn.sock
                if use_token:
                    cancel_event.attach(conn, sock)  # type: ignore[union-attr]
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise GatewayError(GRPC_DEADLINE_EXCEEDED, "upstream request timed out")
            if sock is not None:
                sock.settimeout(rem)
            resp = conn.getresponse()
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise GatewayError(GRPC_DEADLINE_EXCEEDED, "upstream request timed out")
            if sock is not None:
                sock.settimeout(rem)
            max_resp = self.cfg.max_upstream_response_bytes
            raw = resp.read(max_resp + 1)
            if len(raw) > max_resp:
                raise GatewayError(
                    GRPC_RESOURCE_EXHAUSTED,
                    f"upstream response exceeds maximum size ({max_resp} bytes)",
                )
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            status = resp.status
        except GatewayError:
            raise
        except (socket.timeout, TimeoutError) as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "RPC cancelled by client") from exc
            raise GatewayError(GRPC_DEADLINE_EXCEEDED, "upstream request timed out") from exc
        except OSError as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "RPC cancelled by client") from exc
            raise GatewayError(GRPC_UNAVAILABLE, f"upstream transport error: {exc}") from exc
        except http.client.HTTPException as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "RPC cancelled by client") from exc
            raise GatewayError(GRPC_UNAVAILABLE, f"upstream HTTP error: {exc}") from exc
        finally:
            watcher_stop.set()
            if watcher is not None:
                watcher.join(timeout=0.5)
            if use_token:
                cancel_event.attach(None, None)  # type: ignore[union-attr]
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            if acquired:
                self._sem.release()

        if cancel_event is not None and cancel_event.is_set():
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

    def health(
        self,
        metadata: Optional[MetadataInput] = None,
        cancel_event: Optional[Union[threading.Event, RpcCancelToken]] = None,
        timeout_override_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        _, _, data = self._request_json(
            "GET",
            "/health",
            None,
            metadata or {},
            cancel_event=cancel_event,
            is_probe=True,
            timeout_override_s=timeout_override_s,
        )
        return {
            "status": str(data.get("status", "ok")),
            "version": str(data.get("version", "")),
            "state": str(data.get("state", "READY")),
        }

    def ready(
        self,
        metadata: Optional[MetadataInput] = None,
        cancel_event: Optional[Union[threading.Event, RpcCancelToken]] = None,
        timeout_override_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        _, _, data = self._request_json(
            "GET",
            "/ready",
            None,
            metadata or {},
            cancel_event=cancel_event,
            is_probe=True,
            timeout_override_s=timeout_override_s,
        )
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
        metadata: Optional[MetadataInput] = None,
        cancel_event: Optional[Union[threading.Event, RpcCancelToken]] = None,
        timeout_override_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        payload = self._build_chat_payload(req, stream=False)
        _, hdrs, data = self._request_json(
            "POST",
            "/v1/chat/completions",
            payload,
            metadata or {},
            cancel_event=cancel_event,
            timeout_override_s=timeout_override_s,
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
        metadata: Optional[MetadataInput] = None,
        cancel_event: Optional[Union[threading.Event, RpcCancelToken]] = None,
        timeout_override_s: Optional[float] = None,
    ) -> Iterator[Dict[str, Any]]:
        meta = metadata if metadata is not None else {}
        if cancel_event is not None and cancel_event.is_set():
            raise GatewayError(GRPC_CANCELLED, "stream cancelled before start")

        payload = self._build_chat_payload(req, stream=True)
        headers = extract_upstream_headers(meta, body_request_id=str(req.get("request_id", "")))
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "text/event-stream"
        headers["Connection"] = "close"

        deadline = self._effective_deadline(meta, timeout_override_s=timeout_override_s)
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
        sock: Optional[socket.socket] = None
        resp: Optional[http.client.HTTPResponse] = None
        watcher_stop = threading.Event()
        use_token = isinstance(cancel_event, RpcCancelToken)

        def _cancel_watcher() -> None:
            while not watcher_stop.wait(0.005):
                if cancel_event is not None and cancel_event.is_set():
                    RpcCancelToken._abort_conn(conn, sock)
                    return

        watcher: Optional[threading.Thread] = None
        try:
            conn = self._open_conn(rem)
            if use_token:
                cancel_event.attach(conn)  # type: ignore[union-attr]
            elif cancel_event is not None:
                watcher = threading.Thread(target=_cancel_watcher, daemon=True)
                watcher.start()
            conn.connect()
            sock = conn.sock
            if use_token:
                cancel_event.attach(conn, sock)  # type: ignore[union-attr]
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "stream cancelled by client")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise GatewayError(GRPC_DEADLINE_EXCEEDED, "stream deadline exceeded")
            if sock is not None:
                sock.settimeout(rem)
            conn.request("POST", "/v1/chat/completions", body=body_bytes, headers=headers)
            if conn.sock is not None and conn.sock is not sock:
                sock = conn.sock
                if use_token:
                    cancel_event.attach(conn, sock)  # type: ignore[union-attr]
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise GatewayError(GRPC_DEADLINE_EXCEEDED, "stream deadline exceeded")
            if sock is not None:
                sock.settimeout(rem)
            resp = conn.getresponse()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            if resp.status != 200:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise GatewayError(GRPC_DEADLINE_EXCEEDED, "stream deadline exceeded")
                if sock is not None:
                    sock.settimeout(rem)
                max_resp = self.cfg.max_upstream_response_bytes
                raw = resp.read(max_resp + 1)
                if len(raw) > max_resp:
                    raise GatewayError(
                        GRPC_RESOURCE_EXHAUSTED,
                        f"upstream error response exceeds maximum size ({max_resp} bytes)",
                    )
                retry_s = parse_retry_after(resp_hdrs.get("retry-after"))
                err_msg = ""
                try:
                    ep = json.loads(raw.decode("utf-8")) if raw else {}
                    if isinstance(ep, dict):
                        if isinstance(ep.get("error"), dict):
                            err_msg = str(ep["error"].get("message", ""))
                        elif isinstance(ep.get("error"), str):
                            err_msg = ep["error"]
                except Exception:
                    err_msg = ""
                if not err_msg:
                    err_msg = raw.decode("utf-8", errors="replace") or f"HTTP {resp.status}"
                raise GatewayError(
                    http_status_to_grpc(resp.status),
                    err_msg,
                    retry_after_s=retry_s,
                )

            req_id = resp_hdrs.get("x-request-id", req.get("request_id", ""))
            seq = 0
            current_event = ""
            last_finish_reason = ""
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise GatewayError(GRPC_CANCELLED, "stream cancelled by client")
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise GatewayError(GRPC_DEADLINE_EXCEEDED, "stream deadline exceeded")
                if sock is not None:
                    sock.settimeout(rem)
                max_line = self.cfg.max_sse_line_bytes
                raw_line = resp.readline(max_line + 1)
                if cancel_event is not None and cancel_event.is_set():
                    raise GatewayError(GRPC_CANCELLED, "stream cancelled by client")
                if len(raw_line) > max_line:
                    raise GatewayError(
                        GRPC_RESOURCE_EXHAUSTED,
                        f"upstream SSE line exceeds maximum size ({max_line} bytes)",
                    )
                if not raw_line:
                    if time.monotonic() >= deadline:
                        raise GatewayError(GRPC_DEADLINE_EXCEEDED, "stream deadline exceeded")
                    raise GatewayError(
                        GRPC_UNAVAILABLE,
                        "upstream SSE stream ended before [DONE]",
                    )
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
                        "finish_reason": last_finish_reason or "stop",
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
                if fin:
                    last_finish_reason = fin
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
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "stream cancelled by client") from exc
            raise GatewayError(GRPC_DEADLINE_EXCEEDED, "stream deadline exceeded") from exc
        except (OSError, http.client.HTTPException) as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise GatewayError(GRPC_CANCELLED, "stream cancelled by client") from exc
            raise GatewayError(GRPC_UNAVAILABLE, f"upstream stream broken: {exc}") from exc
        finally:
            watcher_stop.set()
            if watcher is not None:
                watcher.join(timeout=0.5)
            if use_token:
                cancel_event.attach(None, None)  # type: ignore[union-attr]
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            if acquired:
                self._sem.release()

    def embed(
        self,
        req: Dict[str, Any],
        metadata: Optional[MetadataInput] = None,
        cancel_event: Optional[Union[threading.Event, RpcCancelToken]] = None,
        timeout_override_s: Optional[float] = None,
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
            timeout_override_s=timeout_override_s,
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


# ============================================================================
# Real grpcio HTTP/2 + Protobuf Servicer & Server Factory
# ============================================================================

def _dict_to_pb_usage(usage: Optional[Dict[str, Any]]) -> Any:
    if not usage:
        return None
    cached = usage.get("cached_prompt_tokens")
    if cached is None and isinstance(usage.get("prompt_tokens_details"), dict):
        cached = usage["prompt_tokens_details"].get("cached_tokens", 0)
    return _pb2.UsageStats(
        prompt_tokens=max(0, int(usage.get("prompt_tokens") or 0)),
        completion_tokens=max(0, int(usage.get("completion_tokens") or 0)),
        total_tokens=max(0, int(usage.get("total_tokens") or 0)),
        cached_prompt_tokens=max(0, int(cached or 0)),
    )


def _dict_to_pb_tool_calls(tool_calls: Optional[Sequence[Dict[str, Any]]]) -> List[Any]:
    out: List[Any] = []
    for tc in tool_calls or ():
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(tc.get("name") or fn.get("name") or "")
        args = tc.get("arguments_json")
        if args is None:
            args = fn.get("arguments", "")
        if not isinstance(args, str):
            args = json.dumps(args, separators=(",", ":"))
        out.append(
            _pb2.ToolCall(
                id=str(tc.get("id") or ""),
                name=name,
                arguments_json=args,
            )
        )
    return out


def _pb_generate_req_to_dict(request: Any) -> Dict[str, Any]:
    msgs: List[Dict[str, Any]] = []
    for m in request.messages:
        entry: Dict[str, Any] = {"role": m.role, "content": m.content}
        if m.name:
            entry["name"] = m.name
        if m.tool_call_id:
            entry["tool_call_id"] = m.tool_call_id
        msgs.append(entry)

    out: Dict[str, Any] = {"messages": msgs}
    if request.model:
        out["model"] = request.model
    if request.request_id:
        out["request_id"] = request.request_id

    if request.HasField("sampling"):
        s = request.sampling
        samp: Dict[str, Any] = {}
        if s.max_tokens > 0:
            samp["max_tokens"] = int(s.max_tokens)
        if s.HasField("temperature"):
            samp["temperature"] = float(s.temperature)
        if s.HasField("top_p"):
            samp["top_p"] = float(s.top_p)
        if s.top_k > 0:
            samp["top_k"] = int(s.top_k)
        if s.HasField("min_p"):
            samp["min_p"] = float(s.min_p)
        if s.HasField("presence_penalty"):
            samp["presence_penalty"] = float(s.presence_penalty)
        if s.HasField("frequency_penalty"):
            samp["frequency_penalty"] = float(s.frequency_penalty)
        if s.has_seed:
            samp["has_seed"] = True
            samp["seed"] = int(s.seed)
        if len(s.stop) > 0:
            samp["stop"] = list(s.stop)
        if samp:
            out["sampling"] = samp

    if request.HasField("scheduling"):
        sc = request.scheduling
        sched: Dict[str, Any] = {}
        if sc.priority:
            sched["priority"] = sc.priority
        if sc.queue_timeout_ms > 0:
            sched["queue_timeout_ms"] = int(sc.queue_timeout_ms)
        if sc.conversation_id:
            sched["conversation_id"] = sc.conversation_id
        if sched:
            out["scheduling"] = sched

    return out


if GRPC_AVAILABLE:
    class TriPiInferenceServiceServicer(_pb2_grpc.TriPiInferenceServiceServicer):
        """Real grpcio HTTP/2 + Protobuf servicer backed by TriPiGrpcGateway."""

        def __init__(self, gw: TriPiGrpcGateway) -> None:
            self.gw = gw

        def _extract_call_controls(
            self, context: Any
        ) -> Tuple[List[Tuple[str, Any]], RpcCancelToken, Optional[float]]:
            raw_meta = list(context.invocation_metadata() or ())
            token = RpcCancelToken()
            if not context.is_active():
                token.cancel()
            context.add_callback(token.cancel)

            rem = context.time_remaining()
            timeout_override: Optional[float] = None
            if rem is not None:
                try:
                    rem_f = float(rem)
                except (TypeError, ValueError):
                    rem_f = self.gw.cfg.default_timeout_s
                if rem_f <= 0.0:
                    context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "RPC deadline exceeded")
                # Cap only when client specified a finite deadline tighter than huge sentinel.
                if rem_f < 1e7:
                    timeout_override = rem_f
            return raw_meta, token, timeout_override

        def _abort_gateway_error(self, context: Any, ge: GatewayError) -> None:
            if ge.retry_after_s > 0:
                context.set_trailing_metadata((("retry-after", str(ge.retry_after_s)),))
            context.abort(grpc_code_to_status(ge.code), ge.message)

        def Health(self, request: Any, context: Any) -> Any:
            meta, token, timeout_s = self._extract_call_controls(context)
            try:
                res = self.gw.health(metadata=meta, cancel_event=token, timeout_override_s=timeout_s)
            except GatewayError as ge:
                self._abort_gateway_error(context, ge)
                raise  # unreachable: context.abort raises grpc.RpcError
            return _pb2.HealthResponse(
                status=res["status"],
                version=res["version"],
                state=res["state"],
            )

        def Ready(self, request: Any, context: Any) -> Any:
            meta, token, timeout_s = self._extract_call_controls(context)
            try:
                res = self.gw.ready(metadata=meta, cancel_event=token, timeout_override_s=timeout_s)
            except GatewayError as ge:
                self._abort_gateway_error(context, ge)
                raise
            return _pb2.ReadyResponse(
                ready=res["ready"],
                state=res["state"],
                loaded_models=max(0, int(res["loaded_models"])),
                configured_models=max(0, int(res["configured_models"])),
                detail=res["detail"],
            )

        def Generate(self, request: Any, context: Any) -> Any:
            meta, token, timeout_s = self._extract_call_controls(context)
            req_dict = _pb_generate_req_to_dict(request)
            try:
                res = self.gw.generate(
                    req_dict, metadata=meta, cancel_event=token, timeout_override_s=timeout_s
                )
            except GatewayError as ge:
                self._abort_gateway_error(context, ge)
                raise
            if res.get("request_id"):
                context.send_initial_metadata((("x-request-id", res["request_id"]),))
            kwargs: Dict[str, Any] = {
                "id": res["id"],
                "model": res["model"],
                "request_id": res["request_id"],
                "content": res["content"],
                "reasoning_content": res["reasoning_content"],
                "tool_calls": _dict_to_pb_tool_calls(res.get("tool_calls")),
                "finish_reason": res["finish_reason"],
            }
            usage_pb = _dict_to_pb_usage(res.get("usage"))
            if usage_pb is not None:
                kwargs["usage"] = usage_pb
            return _pb2.GenerateResponse(**kwargs)

        def GenerateStream(self, request: Any, context: Any) -> Iterator[Any]:
            meta, token, timeout_s = self._extract_call_controls(context)
            req_dict = _pb_generate_req_to_dict(request)
            sent_initial_meta = False
            try:
                for ch in self.gw.generate_stream(
                    req_dict, metadata=meta, cancel_event=token, timeout_override_s=timeout_s
                ):
                    if not context.is_active():
                        token.cancel()
                        return
                    if not sent_initial_meta and ch.get("request_id"):
                        context.send_initial_metadata((("x-request-id", ch["request_id"]),))
                        sent_initial_meta = True
                    kwargs: Dict[str, Any] = {
                        "id": ch["id"],
                        "model": ch["model"],
                        "request_id": ch["request_id"],
                        "sequence": max(0, int(ch["sequence"])),
                        "delta_content": ch["delta_content"],
                        "delta_reasoning": ch["delta_reasoning"],
                        "delta_tool_calls": _dict_to_pb_tool_calls(ch.get("delta_tool_calls")),
                        "finish_reason": ch["finish_reason"],
                        "is_final": bool(ch["is_final"]),
                    }
                    usage_pb = _dict_to_pb_usage(ch.get("usage"))
                    if usage_pb is not None:
                        kwargs["usage"] = usage_pb
                    yield _pb2.GenerateStreamChunk(**kwargs)
            except GatewayError as ge:
                if not context.is_active() and ge.code == GRPC_CANCELLED:
                    return
                self._abort_gateway_error(context, ge)

        def Embed(self, request: Any, context: Any) -> Any:
            meta, token, timeout_s = self._extract_call_controls(context)
            req_dict: Dict[str, Any] = {
                "model": request.model,
                "inputs": list(request.inputs),
                "encoding_format": request.encoding_format or "float",
                "dimensions": int(request.dimensions),
                "request_id": request.request_id,
            }
            try:
                res = self.gw.embed(
                    req_dict, metadata=meta, cancel_event=token, timeout_override_s=timeout_s
                )
            except GatewayError as ge:
                self._abort_gateway_error(context, ge)
                raise
            if res.get("request_id"):
                context.send_initial_metadata((("x-request-id", res["request_id"]),))
            vecs = []
            for item in res.get("data") or ():
                if "base64_values" in item:
                    vecs.append(
                        _pb2.EmbeddingVector(
                            index=max(0, int(item.get("index", 0))),
                            base64_values=str(item["base64_values"]),
                        )
                    )
                else:
                    vecs.append(
                        _pb2.EmbeddingVector(
                            index=max(0, int(item.get("index", 0))),
                            values=[float(x) for x in (item.get("values") or ())],
                        )
                    )
            kwargs: Dict[str, Any] = {
                "model": res["model"],
                "role": res["role"],
                "request_id": res["request_id"],
                "data": vecs,
            }
            usage_pb = _dict_to_pb_usage(res.get("usage"))
            if usage_pb is not None:
                kwargs["usage"] = usage_pb
            return _pb2.EmbedResponse(**kwargs)


def create_grpc_server(gw: TriPiGrpcGateway) -> Tuple[Any, int]:
    """
    Create and bind a real grpc.server(ThreadPoolExecutor) for TriPiInferenceService.
    Supports plaintext insecure ports as well as TLS and mTLS server credentials.
    Returns (server, bound_port).
    """
    if not GRPC_AVAILABLE:
        raise RuntimeError(
            "grpcio / generated protobuf stubs unavailable "
            f"({_GRPC_IMPORT_ERROR}); install via tools/grpc_gateway/pyproject.toml"
        )
    cfg = gw.cfg
    options = [
        ("grpc.max_send_message_length", cfg.max_message_bytes),
        ("grpc.max_receive_message_length", cfg.max_message_bytes),
        ("grpc.so_reuseport", 0),
    ]
    pool = futures.ThreadPoolExecutor(
        max_workers=cfg.max_workers, thread_name_prefix="tripi-grpc"
    )
    server = grpc.server(pool, options=options)
    _pb2_grpc.add_TriPiInferenceServiceServicer_to_server(
        TriPiInferenceServiceServicer(gw), server
    )

    bind_host = cfg.listen_host
    if ":" in bind_host and not bind_host.startswith("["):
        bind_host = f"[{bind_host}]"
    bind_addr = f"{bind_host}:{cfg.listen_port}"

    if cfg.tls_enabled:
        assert cfg.server_cert_file and cfg.server_key_file
        with open(cfg.server_cert_file, "rb") as cf:
            cert_bytes = cf.read()
        with open(cfg.server_key_file, "rb") as kf:
            key_bytes = kf.read()
        ca_bytes: Optional[bytes] = None
        if cfg.client_ca_file:
            with open(cfg.client_ca_file, "rb") as af:
                ca_bytes = af.read()
        creds = grpc.ssl_server_credentials(
            [(key_bytes, cert_bytes)],
            root_certificates=ca_bytes,
            require_client_auth=cfg.require_client_cert,
        )
        bound_port = server.add_secure_port(bind_addr, creds)
    else:
        bound_port = server.add_insecure_port(bind_addr)

    if bound_port <= 0:
        raise RuntimeError(f"failed to bind gRPC server on {bind_addr}")
    return server, bound_port


# ============================================================================
# Protobuf Stub Sync Verification (--check-proto-sync)
# ============================================================================

def _normalize_generated_stub(text: str) -> str:
    """
    Strip purely version-stamp comment/guard lines so minor grpcio-tools/protobuf
    version bumps do not cause false positives while ANY schema, descriptor,
    message, field, or RPC drift is strictly caught.
    """
    out: List[str] = []
    in_validate_call = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# Protobuf Python Version:"):
            continue
        if s.startswith("GRPC_GENERATED_VERSION ="):
            out.append("GRPC_GENERATED_VERSION = <normalized>")
            continue
        if "_runtime_version.ValidateProtobufRuntimeVersion(" in s:
            in_validate_call = True
            out.append("_runtime_version.ValidateProtobufRuntimeVersion(<normalized>)")
            if ")" in s.split("(", 1)[1]:
                in_validate_call = False
            continue
        if in_validate_call:
            if ")" in s:
                in_validate_call = False
            continue
        out.append(line)
    return "\n".join(out)


def check_proto_sync(gateway_dir: Optional[str] = None) -> int:
    """
    Re-generate tripi_inference_pb2.py and tripi_inference_pb2_grpc.py into a
    temporary directory using grpc_tools.protoc and verify they match the
    committed stubs in tools/grpc_gateway/.
    """
    gdir = gateway_dir or _GATEWAY_DIR
    proto_path = os.path.join(gdir, PROTO_FILENAME)
    pb2_path = os.path.join(gdir, PB2_FILENAME)
    grpc_path = os.path.join(gdir, PB2_GRPC_FILENAME)

    for path in (proto_path, pb2_path, grpc_path):
        if not os.path.isfile(path):
            print(f"error: missing required file: {path}", file=sys.stderr)
            return 1

    try:
        from grpc_tools import protoc  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"error: grpcio-tools is required for --check-proto-sync ({exc}). "
            "Install via tools/grpc_gateway/pyproject.toml.",
            file=sys.stderr,
        )
        return 2

    with tempfile.TemporaryDirectory(prefix="tripi_proto_sync_") as tmpdir:
        rc = protoc.main(
            [
                "grpc_tools.protoc",
                f"-I{gdir}",
                f"--python_out={tmpdir}",
                f"--grpc_python_out={tmpdir}",
                proto_path,
            ]
        )
        if rc != 0:
            print(f"error: grpc_tools.protoc exited with code {rc}", file=sys.stderr)
            return 1

        exact_all = True
        for fname in (PB2_FILENAME, PB2_GRPC_FILENAME):
            committed_path = os.path.join(gdir, fname)
            fresh_path = os.path.join(tmpdir, fname)
            with open(committed_path, "r", encoding="utf-8") as f1:
                committed_txt = f1.read()
            with open(fresh_path, "r", encoding="utf-8") as f2:
                fresh_txt = f2.read()
            if committed_txt == fresh_txt:
                continue
            exact_all = False
            if _normalize_generated_stub(committed_txt) != _normalize_generated_stub(fresh_txt):
                print(
                    f"error: {fname} is out of sync with {PROTO_FILENAME}! "
                    "Regenerate with grpc_tools.protoc.",
                    file=sys.stderr,
                )
                return 1

    mode = "exact" if exact_all else "normalized-descriptor"
    print(f"grpc_gateway --check-proto-sync: PASS ({mode} match with {PROTO_FILENAME})")
    return 0


# ============================================================================
# Optional Legacy HTTP/1.1 JSON Bridge Handler (Backwards-Compat / Self-Test)
# ============================================================================

def make_bridge_http_handler(gw: TriPiGrpcGateway):
    """Create a stdlib HTTP/1.1 gRPC-JSON bridge handler (opt-in --http-bridge / self-test)."""

    class BridgeHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            try:
                self.request.settimeout(gw.cfg.client_read_timeout_s)
            except OSError:
                pass
            super().setup()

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
            try:
                raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
            except (socket.timeout, TimeoutError):
                self._send_grpc_json(
                    408,
                    GRPC_DEADLINE_EXCEEDED,
                    {"error": "client request body read timed out"},
                    grpc_msg="client read timeout",
                )
                return
            if clen > 0 and len(raw_body) != clen:
                self._send_grpc_json(
                    400,
                    GRPC_INVALID_ARGUMENT,
                    {"error": "truncated request body"},
                    grpc_msg="truncated request body",
                )
                return
            try:
                req_obj = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                self._send_grpc_json(400, GRPC_INVALID_ARGUMENT, {"error": "invalid JSON payload"})
                return

            meta = list(self.headers.items())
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
    """Loopback self-test verifying gateway invariants (runs on stdlib-only and with grpcio)."""
    proto_path = os.path.join(_GATEWAY_DIR, PROTO_FILENAME)
    assert os.path.isfile(proto_path), f"missing schema file: {proto_path}"
    for stub in (PB2_FILENAME, PB2_GRPC_FILENAME):
        assert os.path.isfile(os.path.join(_GATEWAY_DIR, stub)), f"missing generated stub: {stub}"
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

    # Matching dual credentials MUST canonicalize to a single Authorization header
    dual_hdrs = extract_upstream_headers({"authorization": "Bearer tokSame", "x-api-key": "tokSame"})
    assert dual_hdrs.get("Authorization") == "Bearer tokSame"
    assert "X-API-Key" not in dual_hdrs

    try:
        extract_upstream_headers([("x-tenant-id", "t1"), ("x-tenant-id", "t2")])
        raise AssertionError("conflicting duplicate metadata accepted")
    except GatewayError as ge:
        assert ge.code == GRPC_INVALID_ARGUMENT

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
                listen_host="127.0.0.1",
                listen_port=0,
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
        cancel_ev = RpcCancelToken()
        got_chunks: List[str] = []
        cancelled_code = GRPC_OK
        try:
            for ch in gw.generate_stream(
                {"messages": [{"role": "user", "content": "CANCEL_STREAM"}]},
                metadata=auth_meta,
                cancel_event=cancel_ev,
            ):
                got_chunks.append(ch["delta_content"])
                cancel_ev.cancel()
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

        # 3h. Post-header SSE error events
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

        # 3j. Optional real grpcio HTTP/2 loopback smoke check when grpcio is installed
        grpc_mode = "stdlib-only"
        if GRPC_AVAILABLE:
            g_server, g_port = create_grpc_server(gw)
            g_server.start()
            try:
                with grpc.insecure_channel(f"127.0.0.1:{g_port}") as ch:
                    stub = _pb2_grpc.TriPiInferenceServiceStub(ch)
                    hr = stub.Health(_pb2.HealthRequest(), timeout=3.0)
                    assert hr.status == "ok" and hr.state == "READY"
                    gr = stub.Generate(
                        _pb2.GenerateRequest(
                            model="qwen4",
                            messages=[_pb2.ChatMessage(role="user", content="http2-ping")],
                        ),
                        metadata=(
                            ("authorization", "Bearer test-secret"),
                            ("x-request-id", "req-h2-self"),
                        ),
                        timeout=3.0,
                    )
                    assert gr.content == "echo:http2-ping" and gr.request_id == "req-h2-self"
                    s_chunks = list(
                        stub.GenerateStream(
                            _pb2.GenerateRequest(
                                model="qwen4",
                                messages=[_pb2.ChatMessage(role="user", content="h2-stream")],
                            ),
                            metadata=(("authorization", "Bearer test-secret"),),
                            timeout=3.0,
                        )
                    )
                    assert "".join(c.delta_content for c in s_chunks) == "Hello TriPi"
                    assert s_chunks[-1].is_final is True
                grpc_mode = f"grpcio-{grpc.__version__}"
            finally:
                g_server.stop(grace=1.0).wait()

        # 3k. BridgeHandler malformed Content-Length -> HTTP 400 + INVALID_ARGUMENT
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

        print(
            f"grpc_gateway --self-test: ALL PASS "
            f"(mode={grpc_mode}, schema, codec, auth, stream, sse-errors, embed, deadline, cancel, backpressure, retry-after, bridge)"
        )
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="TriPi Python grpcio HTTP/2 + Protobuf gateway adapter (Phase 5A / H6)"
    )
    ap.add_argument("--upstream", default="http://127.0.0.1:8080", help="Upstream tripi-server URL")
    ap.add_argument("--listen-host", default="127.0.0.1", help="Gateway listen address")
    ap.add_argument("--listen-port", type=int, default=50051, help="Gateway listen port")
    ap.add_argument("--max-inflight", type=int, default=64, help="Max concurrent inference RPCs")
    ap.add_argument("--max-workers", type=int, default=32, help="gRPC ThreadPoolExecutor worker count")
    ap.add_argument("--default-timeout-s", type=float, default=30.0, help="Default RPC timeout (s)")
    ap.add_argument("--ca-file", default=None, help="CA bundle for HTTPS upstream verification")
    ap.add_argument("--insecure-skip-verify", action="store_true", help="Skip HTTPS upstream cert verification")
    ap.add_argument("--server-cert", default=None, help="PEM certificate for gRPC TLS/mTLS listener")
    ap.add_argument("--server-key", default=None, help="PEM private key for gRPC TLS/mTLS listener")
    ap.add_argument("--client-ca", default=None, help="PEM client CA bundle for gRPC mTLS")
    ap.add_argument("--require-client-cert", action="store_true", help="Require verified client cert (mTLS)")
    ap.add_argument("--http-bridge", action="store_true", help="Serve legacy HTTP/1.1 JSON bridge instead of HTTP/2 gRPC")
    ap.add_argument("--check-proto-sync", action="store_true", help="Verify generated pb2 stubs match tripi_inference.proto")
    ap.add_argument("--dry-run", action="store_true", help="Validate config/schema and exit")
    ap.add_argument("--self-test", action="store_true", help="Run loopback self-test suite and exit")
    args = ap.parse_args(argv)

    if args.check_proto_sync:
        return check_proto_sync()

    if args.self_test:
        return run_self_test()

    cfg = GatewayConfig(
        upstream_url=args.upstream,
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        max_inflight=args.max_inflight,
        max_workers=args.max_workers,
        default_timeout_s=args.default_timeout_s,
        ca_file=args.ca_file,
        insecure_skip_verify=args.insecure_skip_verify,
        server_cert_file=args.server_cert,
        server_key_file=args.server_key,
        client_ca_file=args.client_ca,
        require_client_cert=args.require_client_cert,
    )
    scheme, host, port = cfg.validate()
    proto_path = os.path.join(_GATEWAY_DIR, PROTO_FILENAME)
    if not os.path.isfile(proto_path):
        print(f"error: schema missing at {proto_path}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "transport": "http-bridge" if args.http_bridge else "grpc-http2",
                    "grpcio_available": GRPC_AVAILABLE,
                    "service": SERVICE_FULL_NAME,
                    "schema": proto_path,
                    "upstream": f"{scheme}://{host}:{port}",
                    "listen": f"{cfg.listen_host}:{cfg.listen_port}",
                    "tls": cfg.tls_enabled,
                    "mtls": cfg.require_client_cert,
                    "max_inflight": cfg.max_inflight,
                    "max_workers": cfg.max_workers,
                    "default_timeout_s": cfg.default_timeout_s,
                },
                indent=2,
            )
        )
        return 0

    gw = TriPiGrpcGateway(cfg)

    if args.http_bridge:
        handler = make_bridge_http_handler(gw)
        srv = http.server.ThreadingHTTPServer((cfg.listen_host, cfg.listen_port), handler)
        print(
            f"tripi grpc_gateway (http-bridge) listening on {cfg.listen_host}:{cfg.listen_port} -> {cfg.upstream_url}",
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

    if not GRPC_AVAILABLE:
        print(
            f"error: real HTTP/2 gRPC server requires grpcio + protobuf ({_GRPC_IMPORT_ERROR}).\n"
            "Install prebuilt wheels via tools/grpc_gateway/pyproject.toml:\n"
            "  uv venv --python 3.12 /tmp/tripi_grpc_venv && "
            "uv pip install --python /tmp/tripi_grpc_venv/bin/python --only-binary=:all: ./tools/grpc_gateway",
            file=sys.stderr,
        )
        return 2

    g_server, bound_port = create_grpc_server(gw)
    stop_event = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    g_server.start()
    proto_label = "gRPC/HTTP2+mTLS" if cfg.require_client_cert else ("gRPC/HTTP2+TLS" if cfg.tls_enabled else "gRPC/HTTP2")
    print(
        f"tripi grpc_gateway ({proto_label}) listening on {cfg.listen_host}:{bound_port} -> {cfg.upstream_url}",
        flush=True,
    )
    try:
        while not stop_event.wait(0.2):
            pass
    finally:
        g_server.stop(grace=5.0).wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
