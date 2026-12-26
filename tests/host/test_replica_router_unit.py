#!/usr/bin/env python3
"""
tests/host/test_replica_router_unit.py - End-to-end loopback unit & integration
tests for tools/replica_router/router.py (Phase 10 X5).

Spins up real local loopback mock HTTP/SSE replica servers and the multi-board
replica router on ephemeral ports and verifies:
  1. Constant-time auth enforcement, credential forwarding & redacted logs.
  2. Model-aware + prefix-locality consistent-hashing routing & 404 handling.
  3. Pre-first-byte healthy failover, /health+/ready probing, exponential
     backoff, circuit breaker open, and recovery.
  4. STRICTLY ZERO retry once the first response byte has been emitted.
  5. Per-replica concurrency cap backpressure (503 + Retry-After) & clean lease release.
  6. Immediate client-disconnect cancellation propagation (both pre-first-byte
     and mid-stream SSE).
  7. --probe-economics CLI mode (text & JSON) and clean SIGTERM subprocess
     shutdown with zero orphan processes.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import http.server
import json
import logging
import os
import select
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTER_DIR = REPO_ROOT / "tools" / "replica_router"
ROUTER_SCRIPT = ROUTER_DIR / "router.py"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROUTER_DIR))

import router as rr  # noqa: E402


class ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: List[str] = []
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        with self._lock:
            self.records.append(msg)

    def all_text(self) -> str:
        with self._lock:
            return "\n".join(self.records)


class MockReplicaControl:
    """Thread-safe behavior knobs and observation counters for a loopback mock replica."""

    def __init__(self, replica_id: str) -> None:
        self.replica_id = replica_id
        self.lock = threading.Lock()
        self.health_code: int = 200
        self.ready_code: int = 200
        self.drop_before_headers: bool = False
        self.return_status: int = 200
        self.drop_after_first_sse_chunk: bool = False
        self.drop_after_partial_cl_sse: bool = False
        self.block_gate: Optional[threading.Event] = None
        self.entered_gate_events: List[threading.Event] = []
        self.slow_prefill_cancel_mode: bool = False
        self.slow_prefill_started: threading.Event = threading.Event()
        self.slow_prefill_cancelled: threading.Event = threading.Event()
        self.stream_cancel_mode: bool = False
        self.stream_cancelled: threading.Event = threading.Event()

        self.request_count: int = 0
        self.last_headers: Dict[str, str] = {}
        self.last_raw_headers: List[Tuple[str, str]] = []
        self.last_body: bytes = b""

        # Phase 5B (X5): Live checkpoint export/import simulation controls
        self.ckpt_secret: bytes = b""
        self.ckpt_export_status: int = 200
        self.ckpt_import_status: int = 200
        self.ckpt_corrupt_export_payload: bool = False
        self.ckpt_bad_export_generation: Any = None
        self.ckpt_import_override_handle: str = ""
        self.ckpt_state_format: str = "v4_snapshot"
        self.ckpt_payload_bytes: bytes = b"TV4S" + b"\x01\x00\x00\x00" + (b"\xAB" * 512)
        self.ckpt_export_gen: int = 0
        self.ckpt_export_count: int = 0
        self.ckpt_import_count: int = 0
        self.ckpt_last_export_headers: Dict[str, str] = {}
        self.ckpt_last_export_req: Dict[str, Any] = {}
        self.ckpt_last_import_headers: Dict[str, str] = {}
        self.ckpt_last_imported_payload: bytes = b""
        self.ckpt_last_imported_manifest: Dict[str, Any] = {}
        self.ckpt_last_imported_handle: str = ""

    def reset_modes(self) -> None:
        with self.lock:
            self.health_code = 200
            self.ready_code = 200
            self.drop_before_headers = False
            self.return_status = 200
            self.drop_after_first_sse_chunk = False
            self.drop_after_partial_cl_sse = False
            self.block_gate = None
            self.entered_gate_events = []
            self.slow_prefill_cancel_mode = False
            self.slow_prefill_started.clear()
            self.slow_prefill_cancelled.clear()
            self.stream_cancel_mode = False
            self.stream_cancelled.clear()

    def reset_counts(self) -> None:
        with self.lock:
            self.request_count = 0
            self.last_headers = {}
            self.last_raw_headers = []
            self.last_body = b""


class MockReplicaServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False

    def __init__(self, ctrl: MockReplicaControl) -> None:
        self.ctrl = ctrl
        super().__init__(("127.0.0.1", 0), MockReplicaHandler)
        self._thread = threading.Thread(
            target=self.serve_forever,
            kwargs={"poll_interval": 0.05},
            name=f"mock-{ctrl.replica_id}",
            daemon=True,
        )

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        self._thread.join(timeout=3.0)


class MockReplicaHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _handle(self) -> None:
        srv: MockReplicaServer = self.server  # type: ignore[assignment]
        ctrl = srv.ctrl

        if self.path == "/health":
            with ctrl.lock:
                code = ctrl.health_code
            body = json.dumps({"status": "ok" if code == 200 else "unhealthy"}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return

        if self.path == "/ready":
            with ctrl.lock:
                code = ctrl.ready_code
            body = json.dumps({"status": "ready" if code == 200 else "draining"}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return

        cl = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(cl) if cl > 0 else b""

        # Phase 5B (X5): Internal cross-replica checkpoint export/import endpoints
        if self.path == rr.CKPT_EXPORT_PATH:
            self._handle_ckpt_export(ctrl, body)
            return
        if self.path == rr.CKPT_IMPORT_PATH:
            self._handle_ckpt_import(ctrl, body)
            return

        with ctrl.lock:
            ctrl.request_count += 1
            ctrl.last_headers = {k.lower(): v for k, v in self.headers.items()}
            ctrl.last_raw_headers = list(self.headers.items())
            ctrl.last_body = body
            drop_before = ctrl.drop_before_headers
            ret_status = ctrl.return_status
            drop_mid = ctrl.drop_after_first_sse_chunk
            drop_cl_sse = ctrl.drop_after_partial_cl_sse
            gate = ctrl.block_gate
            entered_list = list(ctrl.entered_gate_events)
            slow_cancel = ctrl.slow_prefill_cancel_mode
            stream_cancel = ctrl.stream_cancel_mode

        if drop_before:
            # Close TCP socket abruptly BEFORE sending any HTTP response bytes
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return

        if slow_cancel:
            ctrl.slow_prefill_started.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    rlist, _, xlist = select.select([self.connection], [], [self.connection], 0.05)
                    if rlist or xlist:
                        peek = self.connection.recv(1, socket.MSG_PEEK)
                        if peek == b"":
                            ctrl.slow_prefill_cancelled.set()
                            self.close_connection = True
                            return
                except OSError:
                    ctrl.slow_prefill_cancelled.set()
                    self.close_connection = True
                    return
            # Timed out waiting for cancel
            resp_body = json.dumps({"replica": ctrl.replica_id, "cancelled": False}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(resp_body)
            self.close_connection = True
            return

        if drop_mid:
            # Emit 200 OK + chunked SSE header + first chunk, then abruptly drop!
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            chunk1 = b'data: {"choices":[{"delta":{"content":"first-chunk"}}]}\n\n'
            self.wfile.write(f"{len(chunk1):x}\r\n".encode("ascii") + chunk1 + b"\r\n")
            self.wfile.flush()
            time.sleep(0.03)
            # Abrupt drop WITHOUT sending terminating 0\r\n\r\n chunk!
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return

        if drop_cl_sse:
            # Emit 200 OK + SSE with Content-Length: 200, send only partial bytes, then drop!
            partial = b'data: {"token":"cl-sse-partial"}\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", "200")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(partial)
            self.wfile.flush()
            time.sleep(0.02)
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return

        if stream_cancel:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for idx in range(100):
                    chunk = f'data: {{"seq":{idx}}}\n\n'.encode("ascii")
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.04)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                ctrl.stream_cancelled.set()
            self.close_connection = True
            return

        if gate is not None:
            for ev in entered_list:
                ev.set()
            gate.wait(timeout=5.0)

        resp_obj = {
            "replica": ctrl.replica_id,
            "path": self.path,
            "req_id": self.headers.get("X-Request-ID", ""),
            "tenant": self.headers.get("X-Tenant-ID", ""),
            "saw_auth": bool(self.headers.get("Authorization") or self.headers.get("X-API-Key")),
            "auth_header": self.headers.get("Authorization", ""),
            "api_key_header": self.headers.get("X-API-Key", ""),
        }
        resp_body = json.dumps(resp_obj).encode("utf-8")
        self.send_response(ret_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp_body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(resp_body)
        self.wfile.flush()
        self.close_connection = True

    def _handle_ckpt_export(self, ctrl: MockReplicaControl, body: bytes) -> None:
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        req_obj = json.loads(body.decode("utf-8")) if body else {}
        with ctrl.lock:
            ctrl.ckpt_export_count += 1
            ctrl.ckpt_last_export_headers = hdrs
            ctrl.ckpt_last_export_req = req_obj
            secret = ctrl.ckpt_secret
            status = ctrl.ckpt_export_status
            corrupt = ctrl.ckpt_corrupt_export_payload
            bad_gen = ctrl.ckpt_bad_export_generation
            sfmt = ctrl.ckpt_state_format
            payload = ctrl.ckpt_payload_bytes
            ctrl.ckpt_export_gen += 1
            gen = ctrl.ckpt_export_gen

        if secret:
            exp_hmac = rr.sign_ckpt_export_request(
                secret,
                str(req_obj.get("requester_peer_id", "")),
                str(req_obj.get("model", "")),
                str(req_obj.get("tenant_id", "")),
                str(req_obj.get("prefix_digest", "")),
                str(req_obj.get("handle", "")),
                int(req_obj.get("timestamp_ms", 0)),
            )
            presented_body = str(req_obj.get("request_hmac", ""))
            presented_hdr = hdrs.get("x-tripi-ckpt-hmac", "")
            if not (hmac.compare_digest(presented_body, exp_hmac) and hmac.compare_digest(presented_hdr, exp_hmac)):
                err_b = json.dumps({"error": {"message": "export HMAC mismatch"}}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_b)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_b)
                self.close_connection = True
                return

        if status != 200:
            err_b = json.dumps({"error": {"message": f"simulated export {status}"}}).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_b)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(err_b)
            self.close_connection = True
            return

        payload_sha = hashlib.sha256(payload).hexdigest()
        send_payload = (payload[:-1] + bytes([payload[-1] ^ 0xFF])) if corrupt else payload
        manifest_hmac = hmac.new(
            secret or b"default-test-secret-0123456789ab",
            f"TCXT0001|{ctrl.replica_id}|{sfmt}|{gen}|{payload_sha}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        req_handle = str(req_obj.get("handle") or "")
        req_page_id = int(req_obj.get("page_id") or 42)
        manifest: Dict[str, Any] = {
            "magic": "TCXT0001",
            "format_version": 1,
            "flags": 0,
            "state_format": sfmt,
            "state_complete": True,
            "payload_sha256": payload_sha,
            "tenant_id": str(req_obj.get("tenant_id", "")),
            "source_peer_id": ctrl.replica_id,
            "created_unix_ms": int(time.time() * 1000),
            "generation": bad_gen if bad_gen is not None else gen,
            "page_id": req_page_id,
            "hmac_sha256": manifest_hmac,
        }
        if req_handle:
            manifest["handle"] = req_handle
        want_bin = req_obj.get("encoding") == "binary"
        if want_bin:
            mbytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
            out_raw = b"TCXT0001" + struct.pack("<IQ", len(mbytes), len(send_payload)) + mbytes + send_payload
            ctype = "application/octet-stream"
        else:
            out_obj: Dict[str, Any] = {
                "manifest": manifest,
                "payload_b64": base64.b64encode(send_payload).decode("ascii"),
                "payload_bytes": len(send_payload),
                "state_format": sfmt,
            }
            if req_handle:
                out_obj["handle"] = req_handle
            out_raw = json.dumps(out_obj, separators=(",", ":")).encode("utf-8")
            ctype = "application/json"

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(out_raw)))
        self.send_header("X-TriPi-Ckpt-Magic", "TCXT0001")
        self.send_header("X-TriPi-Ckpt-Format", sfmt)
        self.send_header("X-TriPi-Ckpt-HMAC", manifest_hmac)
        self.send_header("X-TriPi-Ckpt-Generation", str(gen))
        if req_handle:
            self.send_header("X-TriPi-Ckpt-Handle", req_handle)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(out_raw)
        self.wfile.flush()
        self.close_connection = True

    def _handle_ckpt_import(self, ctrl: MockReplicaControl, body: bytes) -> None:
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        with ctrl.lock:
            ctrl.ckpt_import_count += 1
            ctrl.ckpt_last_import_headers = hdrs
            secret = ctrl.ckpt_secret
            status = ctrl.ckpt_import_status

        if status != 200:
            err_b = json.dumps({"error": {"message": f"simulated import {status}"}}).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_b)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(err_b)
            self.close_connection = True
            return

        if len(body) >= 20 and body[:8] == b"TCXT0001":
            mlen, plen = struct.unpack("<IQ", body[8:20])
            manifest = json.loads(body[20 : 20 + mlen].decode("utf-8"))
            payload = body[20 + mlen : 20 + mlen + plen]
        else:
            obj = json.loads(body.decode("utf-8"))
            manifest = obj["manifest"]
            payload = base64.b64decode(obj["payload_b64"].encode("ascii"), validate=True)

        if secret:
            exp_hdr_hmac = rr.sign_ckpt_transfer_header_hmac(
                secret,
                hdrs.get("x-tripi-ckpt-source-peer", ""),
                ctrl.replica_id,
                str(manifest.get("hmac_sha256", "")),
                str(manifest.get("payload_sha256", "")),
                int(hdrs.get("x-tripi-ckpt-timestamp", "0")),
            )
            if not hmac.compare_digest(hdrs.get("x-tripi-ckpt-transfer-hmac", ""), exp_hdr_hmac):
                err_b = json.dumps({"error": {"message": "import transfer HMAC mismatch"}}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_b)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_b)
                self.close_connection = True
                return

        with ctrl.lock:
            ctrl.ckpt_last_imported_manifest = manifest
            ctrl.ckpt_last_imported_payload = payload
            override_h = ctrl.ckpt_import_override_handle
        eff_h = override_h or str(manifest.get("handle") or "") or hdrs.get("x-tripi-ckpt-handle", "") or f"auto_{hashlib.sha256(payload).hexdigest()[:24]}"
        with ctrl.lock:
            ctrl.ckpt_last_imported_handle = eff_h

        resp_b = json.dumps({
            "status": "imported",
            "state_format": manifest.get("state_format", ""),
            "generation": manifest.get("generation", 0),
            "payload_bytes": len(payload),
            "page_handle": eff_h,
            "handle": eff_h,
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp_b)))
        self.send_header("X-TriPi-Ckpt-Status", "imported")
        self.send_header("X-TriPi-Ckpt-Handle", eff_h)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(resp_b)
        self.wfile.flush()
        self.close_connection = True

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()


class RouterHarness:
    """Starts 2 mock loopback replicas + an in-process ReplicaRouterServer on ephemeral ports."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_inflight: int = 4,
        probe_interval_s: float = 0.15,
        circuit_failure_threshold: int = 2,
        circuit_open_s: float = 0.4,
        max_retries: int = 2,
        models_1: Optional[Set[str]] = None,
        models_2: Optional[Set[str]] = None,
        enable_ckpt_transfer: bool = False,
        ckpt_peer_secret: Optional[str] = None,
        ckpt_encoding: str = "json",
    ) -> None:
        self.ctrl1 = MockReplicaControl("replica-1")
        self.ctrl2 = MockReplicaControl("replica-2")
        if ckpt_peer_secret:
            self.ctrl1.ckpt_secret = ckpt_peer_secret.encode("utf-8")
            self.ctrl2.ckpt_secret = ckpt_peer_secret.encode("utf-8")
        self.rep1 = MockReplicaServer(self.ctrl1)
        self.rep2 = MockReplicaServer(self.ctrl2)

        self.log_handler = ListLogHandler()
        self.logger = logging.getLogger(f"tripi.test.router.{id(self)}")
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False
        self.logger.addHandler(self.log_handler)

        hashes = [rr.sha256_hex(api_key.encode("utf-8"))] if api_key else []
        self.cfg = rr.RouterConfig(
            host="127.0.0.1",
            port=0,
            replicas=[
                rr.ReplicaConfig(
                    replica_id="replica-1",
                    url=self.rep1.url,
                    models=models_1 if models_1 is not None else {"model-shared", "model-a"},
                    max_inflight=max_inflight,
                    weight=64,
                ),
                rr.ReplicaConfig(
                    replica_id="replica-2",
                    url=self.rep2.url,
                    models=models_2 if models_2 is not None else {"model-shared", "model-b"},
                    max_inflight=max_inflight,
                    weight=64,
                ),
            ],
            allowed_key_hashes=hashes,
            probe_interval_s=probe_interval_s,
            probe_timeout_s=0.5,
            max_backoff_s=1.0,
            circuit_failure_threshold=circuit_failure_threshold,
            circuit_open_s=circuit_open_s,
            max_retries=max_retries,
            connect_timeout_s=1.0,
            request_timeout_s=5.0,
            initial_probe=True,
            enable_ckpt_transfer=enable_ckpt_transfer,
            ckpt_peer_secret=ckpt_peer_secret,
            ckpt_encoding=ckpt_encoding,
        )
        self.pool = rr.ReplicaPool(self.cfg, self.logger)
        self.router_srv = rr.ReplicaRouterServer(("127.0.0.1", 0), self.cfg, self.pool, self.logger)
        self._router_thread = threading.Thread(
            target=self.router_srv.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="test-router-srv",
            daemon=True,
        )

    @property
    def host(self) -> str:
        return str(self.router_srv.server_address[0])

    @property
    def port(self) -> int:
        return int(self.router_srv.server_address[1])

    def start(self) -> None:
        self.rep1.start()
        self.rep2.start()
        self.pool.start_prober()
        self._router_thread.start()

    def stop(self) -> None:
        self.pool.stop_prober()
        self.router_srv.shutdown()
        self.router_srv.server_close()
        self._router_thread.join(timeout=3.0)
        self.rep1.stop()
        self.rep2.stop()

    def request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 5.0,
    ) -> Tuple[int, Dict[str, str], Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            req_headers = dict(headers or {})
            body: Optional[bytes] = None
            if payload is not None:
                body = json.dumps(payload).encode("utf-8")
                req_headers.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=body, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else None
            except Exception:
                parsed = raw.decode("utf-8", errors="replace")
            return resp.status, resp_hdrs, parsed
        finally:
            conn.close()


def find_prefix_targeting_replica(
    h: RouterHarness,
    target_replica: str,
    model: str = "model-shared",
    auth_headers: Optional[Dict[str, str]] = None,
) -> str:
    """Find a deterministic X-TriPi-Prefix-Digest whose primary consistent-hash target is target_replica."""
    for i in range(200):
        pfx = f"pfx-probe-{i}"
        hdrs = dict(auth_headers or {})
        hdrs["X-TriPi-Prefix-Digest"] = pfx
        hdrs["X-Tenant-ID"] = "tenant-probe"
        st, rh, _ = h.request_json(
            "POST",
            "/v1/chat/completions",
            payload={"model": model, "messages": [{"role": "user", "content": "hi"}]},
            headers=hdrs,
        )
        if st == 200 and rh.get("x-tripi-replica-id") == target_replica:
            return pfx
    raise AssertionError(f"could not find prefix targeting {target_replica}")


class TestReplicaRouter(unittest.TestCase):
    def test_1_auth_enforcement_forwarding_and_redacted_logs(self) -> None:
        secret = "tripi-super-secret-token-x5-9999"
        h = RouterHarness(api_key=secret)
        h.start()
        try:
            # Public health/ready require no auth
            st, _, body = h.request_json("GET", "/health")
            self.assertEqual(st, 200)
            self.assertEqual(body["status"], "ok")
            st, _, body = h.request_json("GET", "/ready")
            self.assertEqual(st, 200)
            self.assertEqual(body["ready_replicas"], 2)

            # Missing auth -> 401
            st, rh, _ = h.request_json(
                "POST", "/v1/chat/completions", payload={"model": "model-a"}
            )
            self.assertEqual(st, 401)
            self.assertIn("bearer", rh.get("www-authenticate", "").lower())

            # Wrong auth -> 401
            st, _, _ = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-a"},
                headers={"Authorization": "Bearer wrong-secret-value"},
            )
            self.assertEqual(st, 401)

            # Conflicting Authorization + X-API-Key -> 400
            st, _, body = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-a"},
                headers={"Authorization": f"Bearer {secret}", "X-API-Key": "other-key"},
            )
            self.assertEqual(st, 400)
            self.assertEqual(body["error"]["code"], "conflicting_credentials")

            # Valid Bearer token -> 200 and forwarded to replica-1
            st, rh, body = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-a", "messages": [{"role": "user", "content": "ping"}]},
                headers={"Authorization": f"Bearer {secret}", "X-Tenant-ID": "tenant-auth"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(rh["x-tripi-replica-id"], "replica-1")
            self.assertEqual(body["auth_header"], f"Bearer {secret}")

            # Valid X-API-Key -> 200 and forwarded
            st, _, body = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-b", "messages": [{"role": "user", "content": "ping"}]},
                headers={"X-API-Key": secret},
            )
            self.assertEqual(st, 200)
            self.assertEqual(body["api_key_header"], secret)

            # Router status endpoint requires auth and leaks zero raw secrets
            st, _, status_body = h.request_json(
                "GET", "/router/status", headers={"Authorization": f"Bearer {secret}"}
            )
            self.assertEqual(st, 200)
            self.assertNotIn(secret, json.dumps(status_body))

            # Router logs must NEVER contain raw secret and MUST contain [REDACTED]
            logs = h.log_handler.all_text()
            self.assertNotIn(secret, logs)
            self.assertNotIn("wrong-secret-value", logs)
            self.assertIn("[REDACTED]", logs)
        finally:
            h.stop()

    def test_2_model_aware_and_prefix_locality_routing(self) -> None:
        h = RouterHarness()
        h.start()
        try:
            # Model-specific routing
            for _ in range(5):
                st, rh, _ = h.request_json(
                    "POST", "/v1/chat/completions", payload={"model": "model-a"}
                )
                self.assertEqual(st, 200)
                self.assertEqual(rh["x-tripi-replica-id"], "replica-1")

                st, rh, _ = h.request_json(
                    "POST", "/v1/chat/completions", payload={"model": "model-b"}
                )
                self.assertEqual(st, 200)
                self.assertEqual(rh["x-tripi-replica-id"], "replica-2")

            # Unknown model -> 404
            st, _, body = h.request_json(
                "POST", "/v1/chat/completions", payload={"model": "nonexistent-model"}
            )
            self.assertEqual(st, 404)
            self.assertEqual(body["error"]["code"], "model_not_found")

            # Prefix locality stickiness across multi-turn follow-up prompts
            targets: List[str] = []
            for turn in range(10):
                st, rh, _ = h.request_json(
                    "POST",
                    "/v1/chat/completions",
                    payload={
                        "model": "model-shared",
                        "messages": [
                            {"role": "system", "content": "You are TriPi CIX P1 assistant."},
                            {"role": "user", "content": "Inspect csrc/tripi_ckpt_transfer.c"},
                            {"role": "assistant", "content": "Checked."},
                            {"role": "user", "content": f"Follow-up turn #{turn}"},
                        ],
                    },
                    headers={"X-Tenant-ID": "tenant-sticky"},
                )
                self.assertEqual(st, 200)
                targets.append(rh["x-tripi-replica-id"])
            self.assertEqual(len(set(targets)), 1, f"expected sticky routing, got {targets}")

            # Diverse prefixes distribute across both replicas
            seen: Set[str] = set()
            for i in range(30):
                st, rh, _ = h.request_json(
                    "POST",
                    "/v1/chat/completions",
                    payload={"model": "model-shared"},
                    headers={"X-Tenant-ID": f"tenant-{i}", "X-TriPi-Prefix-Digest": f"doc-{i}"},
                )
                self.assertEqual(st, 200)
                seen.add(rh["x-tripi-replica-id"])
            self.assertEqual(seen, {"replica-1", "replica-2"})
        finally:
            h.stop()

    def test_3_failover_before_first_byte_and_probe_circuit_recovery(self) -> None:
        h = RouterHarness(probe_interval_s=0.1, circuit_failure_threshold=2, circuit_open_s=0.35)
        h.start()
        try:
            pfx_r1 = find_prefix_targeting_replica(h, "replica-1")
            h.ctrl1.reset_counts()
            h.ctrl2.reset_counts()

            # Replica 1 drops TCP connection BEFORE sending any bytes -> transparent failover to replica-2
            with h.ctrl1.lock:
                h.ctrl1.drop_before_headers = True
            st, rh, body = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-shared", "messages": [{"role": "user", "content": "hi"}]},
                headers={"X-Tenant-ID": "tenant-probe", "X-TriPi-Prefix-Digest": pfx_r1},
            )
            self.assertEqual(st, 200)
            self.assertEqual(rh["x-tripi-replica-id"], "replica-2")
            self.assertEqual(body["replica"], "replica-2")
            self.assertGreaterEqual(h.pool.pre_byte_retries, 1)

            # Now simulate /ready -> 503 draining on replica-1 and verify prober backoff + circuit breaker
            with h.ctrl1.lock:
                h.ctrl1.drop_before_headers = False
                h.ctrl1.ready_code = 503

            # Wait for background prober to observe /ready=503 and escalate exponential backoff
            deadline = time.monotonic() + 2.5
            rep1_status: Dict[str, Any] = {}
            while time.monotonic() < deadline:
                snap = h.pool.snapshot_status()
                rep1_status = next(r for r in snap["replicas"] if r["replica_id"] == "replica-1")
                if (
                    not rep1_status["ready"]
                    and rep1_status["last_ready_status"] == 503
                    and rep1_status["circuit_state"] == "OPEN"
                    and rep1_status["consecutive_failures"] >= 2
                ):
                    break
                time.sleep(0.05)
            self.assertFalse(rep1_status["ready"])
            self.assertEqual(rep1_status["last_ready_status"], 503)
            self.assertEqual(rep1_status["circuit_state"], "OPEN")
            self.assertGreater(rep1_status["backoff_s"], 0.1)

            # Subsequent request routes directly to replica-2 without touching replica-1
            h.ctrl1.reset_counts()
            st, rh, _ = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-shared"},
                headers={"X-Tenant-ID": "tenant-probe", "X-TriPi-Prefix-Digest": pfx_r1},
            )
            self.assertEqual(st, 200)
            self.assertEqual(rh["x-tripi-replica-id"], "replica-2")
            self.assertEqual(h.ctrl1.request_count, 0)

            # Recover replica-1 /ready -> 200 and confirm prober closes circuit breaker
            with h.ctrl1.lock:
                h.ctrl1.ready_code = 200
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                snap = h.pool.snapshot_status()
                rep1_status = next(r for r in snap["replicas"] if r["replica_id"] == "replica-1")
                if rep1_status["healthy"] and rep1_status["ready"] and rep1_status["circuit_state"] == "CLOSED":
                    break
                time.sleep(0.05)
            self.assertTrue(rep1_status["healthy"])
            self.assertTrue(rep1_status["ready"])
            self.assertEqual(rep1_status["circuit_state"], "CLOSED")
        finally:
            h.stop()

    def test_4_no_retry_after_first_byte_emitted(self) -> None:
        h = RouterHarness()
        h.start()
        try:
            pfx_r1 = find_prefix_targeting_replica(h, "replica-1")
            h.ctrl1.reset_counts()
            h.ctrl2.reset_counts()
            retries_before = h.pool.pre_byte_retries

            # Replica 1 emits HTTP 200 + first SSE chunk, then drops socket mid-stream
            with h.ctrl1.lock:
                h.ctrl1.drop_after_first_sse_chunk = True

            conn = http.client.HTTPConnection(h.host, h.port, timeout=5.0)
            received_chunks = bytearray()
            truncated = False
            try:
                body = json.dumps({"model": "model-shared", "stream": True}).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=body,
                    headers={
                        "Content-Type": "application/json",
                        "X-Tenant-ID": "tenant-probe",
                        "X-TriPi-Prefix-Digest": pfx_r1,
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-TriPi-Replica-ID"), "replica-1")
                try:
                    while True:
                        chunk = resp.read1(1024)
                        if not chunk:
                            break
                        received_chunks.extend(chunk)
                except (http.client.IncompleteRead, OSError) as exc:
                    truncated = True
                    if isinstance(exc, http.client.IncompleteRead) and exc.partial:
                        received_chunks.extend(exc.partial)
            finally:
                conn.close()

            self.assertIn(b"first-chunk", bytes(received_chunks))
            self.assertTrue(truncated, "expected mid-stream truncation without fake 0-chunk EOF")

            # CRITICAL: strictly ZERO retry to replica-2 after first byte emitted!
            self.assertEqual(h.ctrl1.request_count, 1)
            self.assertEqual(h.ctrl2.request_count, 0)
            self.assertEqual(h.pool.pre_byte_retries, retries_before)
            self.assertGreaterEqual(h.pool.mid_stream_aborts, 1)
        finally:
            h.stop()

    def test_5_concurrency_cap_backpressure_503(self) -> None:
        h = RouterHarness(max_inflight=1)
        h.start()
        try:
            gate = threading.Event()
            ev1 = threading.Event()
            ev2 = threading.Event()
            with h.ctrl1.lock:
                h.ctrl1.block_gate = gate
                h.ctrl1.entered_gate_events = [ev1]
            with h.ctrl2.lock:
                h.ctrl2.block_gate = gate
                h.ctrl2.entered_gate_events = [ev2]

            results: List[Tuple[int, str]] = []
            res_lock = threading.Lock()

            def send_blocked(model: str) -> None:
                st, rh, _ = h.request_json("POST", "/v1/chat/completions", payload={"model": model})
                with res_lock:
                    results.append((st, rh.get("x-tripi-replica-id", "")))

            t1 = threading.Thread(target=send_blocked, args=("model-a",))
            t2 = threading.Thread(target=send_blocked, args=("model-b",))
            t1.start()
            t2.start()

            self.assertTrue(ev1.wait(timeout=3.0), "replica-1 did not receive in-flight request")
            self.assertTrue(ev2.wait(timeout=3.0), "replica-2 did not receive in-flight request")

            # Both replicas are at max_inflight=1 -> 3rd request MUST get 503 backpressure!
            st3, rh3, body3 = h.request_json(
                "POST", "/v1/chat/completions", payload={"model": "model-shared"}
            )
            self.assertEqual(st3, 503)
            self.assertEqual(rh3.get("retry-after"), "1")
            self.assertIn("capacity", body3["error"]["message"].lower())
            self.assertGreaterEqual(h.pool.capacity_rejects, 1)

            # Release both blocked requests and verify clean lease release
            gate.set()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            self.assertEqual(len(results), 2)
            self.assertTrue(all(st == 200 for st, _ in results))

            with h.ctrl1.lock:
                h.ctrl1.block_gate = None
            with h.ctrl2.lock:
                h.ctrl2.block_gate = None

            # Verify inflight leases returned to 0 and 4th request succeeds
            snap = h.pool.snapshot_status()
            for rep in snap["replicas"]:
                self.assertEqual(rep["inflight"], 0)
            st4, _, _ = h.request_json("POST", "/v1/chat/completions", payload={"model": "model-shared"})
            self.assertEqual(st4, 200)
        finally:
            h.stop()

    def test_6_client_disconnect_cancellation_propagation(self) -> None:
        h = RouterHarness()
        h.start()
        try:
            # Case A: Client disconnects BEFORE first byte during slow prefill
            with h.ctrl1.lock:
                h.ctrl1.slow_prefill_cancel_mode = True
                h.ctrl1.slow_prefill_started.clear()
                h.ctrl1.slow_prefill_cancelled.clear()

            sock = socket.create_connection((h.host, h.port), timeout=3.0)
            body = json.dumps({"model": "model-a", "messages": [{"role": "user", "content": "slow"}]}).encode()
            req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                + body
            )
            sock.sendall(req)
            self.assertTrue(h.ctrl1.slow_prefill_started.wait(timeout=3.0))
            # Client abruptly disconnects!
            sock.close()

            self.assertTrue(
                h.ctrl1.slow_prefill_cancelled.wait(timeout=2.5),
                "upstream replica did not observe pre-first-byte client cancellation promptly",
            )

            # Case B: Client disconnects MID-STREAM after receiving first SSE chunk
            h.ctrl1.reset_modes()
            with h.ctrl1.lock:
                h.ctrl1.stream_cancel_mode = True
                h.ctrl1.stream_cancelled.clear()

            conn = http.client.HTTPConnection(h.host, h.port, timeout=3.0)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"model": "model-a", "stream": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            first = resp.read1(512)
            self.assertIn(b"seq", first)
            # Client disconnects mid-stream (close BOTH resp and conn to release TCP socket)!
            resp.close()
            conn.close()

            self.assertTrue(
                h.ctrl1.stream_cancelled.wait(timeout=2.5),
                "upstream replica did not observe mid-stream SSE client disconnect promptly",
            )

            # Wait briefly for router handler finally block to release inflight
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                snap = h.pool.snapshot_status()
                if all(r["inflight"] == 0 for r in snap["replicas"]):
                    break
                time.sleep(0.05)
            snap = h.pool.snapshot_status()
            for r in snap["replicas"]:
                self.assertEqual(r["inflight"], 0)
            self.assertGreaterEqual(snap["client_disconnects"], 2)
        finally:
            h.stop()

    def test_7_probe_economics_cli_and_subprocess_sigterm_clean_exit(self) -> None:
        # 1. --probe-economics text mode
        proc_txt = subprocess.run(
            [sys.executable, str(ROUTER_SCRIPT), "--probe-economics"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
        self.assertIn("1 Gbps Ethernet", proc_txt.stdout)
        self.assertIn("2.5 Gbps Ethernet", proc_txt.stdout)
        self.assertIn("10 Gbps Ethernet", proc_txt.stdout)
        self.assertIn("PENDING", proc_txt.stdout)

        # 2. --probe-economics --json mode
        proc_js = subprocess.run(
            [sys.executable, str(ROUTER_SCRIPT), "--probe-economics", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc_js.returncode, 0, proc_js.stderr)
        report = json.loads(proc_js.stdout)
        self.assertEqual(report["measurement_type"], "analytical_model_only")
        self.assertEqual(report["multi_board_hardware_gate"], "PENDING")
        self.assertEqual(report["link_speeds_gbps"], [1.0, 2.5, 10.0])

        decisions_seen: Set[str] = set()
        for curve in report["curves"]:
            for link in curve["links"]:
                for pt in link["points"]:
                    decisions_seen.add(pt["decision"])
        self.assertIn("TRANSFER", decisions_seen)
        self.assertIn("RECOMPUTE_LOCAL", decisions_seen)
        self.assertIn("INDEPENDENT_REPLICA", decisions_seen)

        # 3. Live OS subprocess spawn of router.py + clean SIGTERM teardown (zero orphans)
        ctrl1 = MockReplicaControl("sub-r1")
        ctrl2 = MockReplicaControl("sub-r2")
        rep1 = MockReplicaServer(ctrl1)
        rep2 = MockReplicaServer(ctrl2)
        rep1.start()
        rep2.start()

        # Reserve a free ephemeral port cleanly
        tmp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tmp_sock.bind(("127.0.0.1", 0))
        router_port = tmp_sock.getsockname()[1]
        tmp_sock.close()

        proc: Optional[subprocess.Popen[str]] = None
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(ROUTER_SCRIPT),
                    "--host", "127.0.0.1",
                    "--port", str(router_port),
                    "--replica", f"id=sub-r1,url={rep1.url},models=m1,max_inflight=2",
                    "--replica", f"id=sub-r2,url={rep2.url},models=m2,max_inflight=2",
                    "--api-key", "subproc-key-12345",
                    "--probe-interval", "0.2",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            # Poll /ready until router subprocess is listening
            ready = False
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    c = http.client.HTTPConnection("127.0.0.1", router_port, timeout=0.5)
                    c.request("GET", "/ready")
                    r = c.getresponse()
                    _ = r.read()
                    c.close()
                    if r.status == 200:
                        ready = True
                        break
                except OSError:
                    time.sleep(0.05)
            self.assertTrue(ready, "router.py subprocess did not become ready")

            # Route an authenticated request through the real subprocess
            c = http.client.HTTPConnection("127.0.0.1", router_port, timeout=2.0)
            c.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"model": "m1"}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer subproc-key-12345",
                },
            )
            r = c.getresponse()
            body = json.loads(r.read().decode("utf-8"))
            c.close()
            self.assertEqual(r.status, 200)
            self.assertEqual(body["replica"], "sub-r1")

            # Clean SIGTERM shutdown (never SIGKILL)
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=5.0)
            self.assertEqual(rc, 0)
            stderr_out = proc.stderr.read() if proc.stderr else ""
            self.assertNotIn("subproc-key-12345", stderr_out)
        finally:
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.send_signal(signal.SIGINT)
                    proc.wait(timeout=3.0)
            if proc is not None:
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
            rep1.stop()
            rep2.stop()

    def test_8_header_canonicalization_and_http11_framing(self) -> None:
        h = RouterHarness()
        h.start()
        try:
            def raw_exchange(raw_req: bytes) -> bytes:
                s = socket.create_connection((h.host, h.port), timeout=3.0)
                try:
                    s.sendall(raw_req)
                    chunks: List[bytes] = []
                    while True:
                        d = s.recv(4096)
                        if not d:
                            break
                        chunks.append(d)
                    return b"".join(chunks)
                finally:
                    s.close()

            # 1. Lowercase x-tenant-id / x-request-id must forward as SINGLE canonical headers
            h.ctrl1.reset_counts()
            body_bytes = json.dumps({"model": "model-a"}).encode("utf-8")
            raw_ok = raw_exchange(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"x-tenant-id: tenant-lower\r\n"
                b"x-request-id: req-lower-123\r\n"
                + f"Content-Length: {len(body_bytes)}\r\n\r\n".encode("ascii")
                + body_bytes
            )
            self.assertTrue(raw_ok.startswith(b"HTTP/1.1 200 "))
            with h.ctrl1.lock:
                raw_hdrs = list(h.ctrl1.last_raw_headers)
            tenant_hdrs = [(k, v) for k, v in raw_hdrs if k.lower() == "x-tenant-id"]
            reqid_hdrs = [(k, v) for k, v in raw_hdrs if k.lower() == "x-request-id"]
            self.assertEqual(tenant_hdrs, [("X-Tenant-ID", "tenant-lower")])
            self.assertEqual(reqid_hdrs, [("X-Request-ID", "req-lower-123")])

            # 2. Mixed-case X-Tenant-Id (as sent by real tripi-server clients) -> single canonical header
            raw_mixed = raw_exchange(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"X-Tenant-Id: tenant-mixed\r\n"
                + f"Content-Length: {len(body_bytes)}\r\n\r\n".encode("ascii")
                + body_bytes
            )
            self.assertTrue(raw_mixed.startswith(b"HTTP/1.1 200 "))
            with h.ctrl1.lock:
                raw_hdrs = list(h.ctrl1.last_raw_headers)
            self.assertEqual([(k, v) for k, v in raw_hdrs if k.lower() == "x-tenant-id"], [("X-Tenant-ID", "tenant-mixed")])

            # 3. Duplicate X-Tenant-ID (different case) -> 400 duplicate_tenant
            raw_dup_t = raw_exchange(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"X-Tenant-ID: t1\r\n"
                b"x-tenant-id: t2\r\n"
                b"Content-Length: 2\r\n\r\n{}"
            )
            self.assertTrue(raw_dup_t.startswith(b"HTTP/1.1 400 "))
            self.assertIn(b"duplicate_tenant", raw_dup_t)

            # 4. Invalid lowercase x-tenant-id -> 400 invalid_tenant (cannot bypass SAFE_ID_RE)
            raw_bad_t = raw_exchange(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"x-tenant-id: bad tenant!!\r\n"
                b"Content-Length: 2\r\n\r\n{}"
            )
            self.assertTrue(raw_bad_t.startswith(b"HTTP/1.1 400 "))
            self.assertIn(b"invalid_tenant", raw_bad_t)

            # 5. Duplicate Content-Length -> 400 duplicate_content_length
            raw_dup_cl = raw_exchange(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 2\r\n"
                b"Content-Length: 2\r\n\r\n{}"
            )
            self.assertTrue(raw_dup_cl.startswith(b"HTTP/1.1 400 "))
            self.assertIn(b"duplicate_content_length", raw_dup_cl)

            # 6. Unsupported Transfer-Encoding: gzip -> 501
            raw_te_gzip = raw_exchange(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Transfer-Encoding: gzip\r\n\r\n"
            )
            self.assertTrue(raw_te_gzip.startswith(b"HTTP/1.1 501 "))
            self.assertIn(b"unsupported_transfer_encoding", raw_te_gzip)

            # 7. Non-final chunked Transfer-Encoding: chunked, gzip -> 400
            raw_te_bad = raw_exchange(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked, gzip\r\n\r\n"
            )
            self.assertTrue(raw_te_bad.startswith(b"HTTP/1.1 400 "))
            self.assertIn(b"invalid_transfer_encoding", raw_te_bad)

            # 8. HEAD /health and HEAD /ready MUST return Content-Length with ZERO body bytes (RFC 9110 §9.3.2)
            for endpoint in (b"/health", b"/ready"):
                raw_head = raw_exchange(
                    b"HEAD " + endpoint + b" HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n\r\n"
                )
                self.assertTrue(raw_head.startswith(b"HTTP/1.1 200 "), raw_head)
                hdr_part, sep, body_part = raw_head.partition(b"\r\n\r\n")
                self.assertEqual(sep, b"\r\n\r\n")
                self.assertIn(b"Content-Length:", hdr_part)
                self.assertEqual(body_part, b"", f"HEAD {endpoint!r} emitted unexpected body: {body_part!r}")
        finally:
            h.stop()

    def test_9_sse_content_length_truncation_and_header_flush_disconnect(self) -> None:
        h = RouterHarness()
        h.start()
        try:
            # Part A: SSE response carrying Content-Length that drops prematurely must NOT emit 0\r\n\r\n
            pfx_r1 = find_prefix_targeting_replica(h, "replica-1")
            h.ctrl1.reset_counts()
            h.ctrl2.reset_counts()
            aborts_before = h.pool.mid_stream_aborts
            retries_before = h.pool.pre_byte_retries

            with h.ctrl1.lock:
                h.ctrl1.drop_after_partial_cl_sse = True

            conn = http.client.HTTPConnection(h.host, h.port, timeout=5.0)
            received = bytearray()
            truncated = False
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({"model": "model-shared", "stream": True}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Tenant-ID": "tenant-probe",
                        "X-TriPi-Prefix-Digest": pfx_r1,
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-TriPi-Replica-ID"), "replica-1")
                try:
                    while True:
                        chunk = resp.read1(1024)
                        if not chunk:
                            break
                        received.extend(chunk)
                except (http.client.IncompleteRead, OSError) as exc:
                    truncated = True
                    if isinstance(exc, http.client.IncompleteRead) and exc.partial:
                        received.extend(exc.partial)
                resp.close()
            finally:
                conn.close()

            self.assertIn(b"cl-sse-partial", bytes(received))
            self.assertTrue(truncated, "SSE with Content-Length truncation must NOT send 0\\r\\n\\r\\n clean EOF")
            self.assertEqual(h.ctrl1.request_count, 1)
            self.assertEqual(h.ctrl2.request_count, 0)
            self.assertEqual(h.pool.pre_byte_retries, retries_before)
            self.assertGreater(h.pool.mid_stream_aborts, aborts_before)

            # Part B: Client disconnect DURING response header flush must NOT fault replica-1 or retry replica-2
            h.ctrl1.reset_modes()
            h.ctrl1.reset_counts()
            h.ctrl2.reset_counts()
            retries_before = h.pool.pre_byte_retries
            disconnects_before = h.pool.client_disconnects

            # Start a dedicated router server with a handler whose wfile.flush() simulates
            # an immediate client BrokenPipeError during header flush (before watcher's 25 ms poll).
            class HeaderDisconnectHandler(rr.ReplicaRouterHandler):
                def _handle_all(self) -> None:
                    orig_flush = self.wfile.flush

                    def failing_flush() -> None:
                        raise BrokenPipeError("simulated client disconnect during header flush")

                    self.wfile.flush = failing_flush  # type: ignore[method-assign]
                    try:
                        super()._handle_all()
                    finally:
                        self.wfile.flush = orig_flush  # type: ignore[method-assign]

            class HeaderDisconnectServer(rr.ReplicaRouterServer):
                def __init__(self) -> None:
                    self.router_cfg = h.cfg
                    self.replica_pool = h.pool
                    self.logger = h.logger
                    http.server.HTTPServer.__init__(self, ("127.0.0.1", 0), HeaderDisconnectHandler)

            hd_srv = HeaderDisconnectServer()
            hd_thread = threading.Thread(
                target=hd_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
            )
            hd_thread.start()
            try:
                hd_host, hd_port = hd_srv.server_address[:2]
                s = socket.create_connection((hd_host, hd_port), timeout=3.0)
                body_b = json.dumps({"model": "model-shared"}).encode("utf-8")
                s.sendall(
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    b"X-Tenant-ID: tenant-probe\r\n"
                    + f"X-TriPi-Prefix-Digest: {pfx_r1}\r\n".encode("ascii")
                    + f"Content-Length: {len(body_b)}\r\n\r\n".encode("ascii")
                    + body_b
                )
                # Read until router closes connection cleanly
                while s.recv(4096):
                    pass
                s.close()

                # Wait briefly for finally block to release inflight
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    snap = h.pool.snapshot_status()
                    if all(r["inflight"] == 0 for r in snap["replicas"]):
                        break
                    time.sleep(0.02)

                snap = h.pool.snapshot_status()
                rep1 = next(r for r in snap["replicas"] if r["replica_id"] == "replica-1")
                self.assertTrue(rep1["healthy"])
                self.assertTrue(rep1["ready"])
                self.assertEqual(rep1["circuit_state"], "CLOSED")
                self.assertEqual(rep1["consecutive_failures"], 0)
                self.assertEqual(rep1["inflight"], 0)
                self.assertEqual(h.ctrl1.request_count, 1)
                self.assertEqual(h.ctrl2.request_count, 0, "must NOT retry replica-2 after header write")
                self.assertEqual(h.pool.pre_byte_retries, retries_before)
                self.assertGreater(h.pool.client_disconnects, disconnects_before)
            finally:
                hd_srv.shutdown()
                hd_srv.server_close()
                hd_thread.join(timeout=3.0)
        finally:
            h.stop()

    def test_10_live_cross_replica_ckpt_migration_json_and_binary(self) -> None:
        peer_secret = "x5-live-ckpt-peer-secret-key-9876543210"
        api_key = "x5-client-bearer-token-abcdef"

        for encoding, sfmt, payload in (
            ("json", "v4_snapshot", b"TV4S" + b"\x01\x00\x00\x00" + b"\x5A" * 640),
            ("binary", "hybrid_mhsp_v1", b"MHSP" + b"\x01\x00\x00\x00" + b"\xA5" * 768),
        ):
            h = RouterHarness(
                api_key=api_key,
                max_inflight=1,
                enable_ckpt_transfer=True,
                ckpt_peer_secret=peer_secret,
                ckpt_encoding=encoding,
            )
            h.ctrl1.ckpt_state_format = sfmt
            h.ctrl1.ckpt_payload_bytes = payload
            h.start()
            try:
                auth_h = {"Authorization": f"Bearer {api_key}"}
                pfx_r1 = find_prefix_targeting_replica(h, "replica-1", auth_headers=auth_h)

                # Turn 1: warm long prefix (2048 tokens) on replica-1
                st1, rh1, _ = h.request_json(
                    "POST",
                    "/v1/chat/completions",
                    payload={"model": "model-shared", "messages": [{"role": "user", "content": "long-doc"}]},
                    headers={
                        **auth_h,
                        "X-Tenant-ID": "tenant-probe",
                        "X-TriPi-Prefix-Digest": pfx_r1,
                        "X-TriPi-Prefix-Tokens": "2048",
                    },
                )
                self.assertEqual(st1, 200)
                self.assertEqual(rh1["x-tripi-replica-id"], "replica-1")
                self.assertEqual(h.ctrl1.ckpt_export_count, 0)
                self.assertEqual(h.ctrl2.ckpt_import_count, 0)

                # Saturate replica-1 (max_inflight=1) so Turn 2 spills to replica-2!
                gate = threading.Event()
                entered = threading.Event()
                with h.ctrl1.lock:
                    h.ctrl1.block_gate = gate
                    h.ctrl1.entered_gate_events = [entered]

                blocker_rc: List[int] = []

                def _hold_r1() -> None:
                    s, _, _ = h.request_json(
                        "POST", "/v1/chat/completions", payload={"model": "model-a"}, headers=auth_h
                    )
                    blocker_rc.append(s)

                bt = threading.Thread(target=_hold_r1)
                bt.start()
                self.assertTrue(entered.wait(timeout=3.0), "blocker did not enter replica-1")

                try:
                    # Turn 2: spills to replica-2 -> eval_economics() == TRANSFER ->
                    # live HTTP POST /export on replica-1 -> POST /import on replica-2 with HMAC!
                    st2, rh2, _ = h.request_json(
                        "POST",
                        "/v1/chat/completions",
                        payload={"model": "model-shared", "messages": [{"role": "user", "content": "follow-up"}]},
                        headers={
                            **auth_h,
                            "X-Tenant-ID": "tenant-probe",
                            "X-TriPi-Prefix-Digest": pfx_r1,
                            "X-TriPi-Prefix-Tokens": "2048",
                        },
                    )
                    self.assertEqual(st2, 200)
                    self.assertEqual(rh2["x-tripi-replica-id"], "replica-2")
                    self.assertIn("transferred;src=replica-1;dst=replica-2", rh2.get("x-tripi-ckpt-migration", ""))
                    self.assertIn(f"fmt={sfmt}", rh2.get("x-tripi-ckpt-migration", ""))

                    # Verify live export + import occurred with verified HMAC & exact payload bytes
                    self.assertEqual(h.ctrl1.ckpt_export_count, 1)
                    self.assertEqual(h.ctrl2.ckpt_import_count, 1)
                    self.assertEqual(h.ctrl2.ckpt_last_imported_payload, payload)
                    self.assertEqual(h.ctrl2.ckpt_last_imported_manifest["state_format"], sfmt)
                    self.assertIn("x-tripi-ckpt-hmac", h.ctrl1.ckpt_last_export_headers)
                    self.assertIn("x-tripi-ckpt-hmac", h.ctrl2.ckpt_last_import_headers)
                    self.assertIn("x-tripi-ckpt-transfer-hmac", h.ctrl2.ckpt_last_import_headers)
                    self.assertEqual(h.ctrl2.last_headers.get("x-tripi-ckpt-migrated"), "1")
                finally:
                    gate.set()
                    bt.join(timeout=3.0)
                    with h.ctrl1.lock:
                        h.ctrl1.block_gate = None
                self.assertEqual(blocker_rc, [200])

                # Check /router/status metrics & zero secret leaks!
                st_s, _, status_body = h.request_json("GET", "/router/status", headers=auth_h)
                self.assertEqual(st_s, 200)
                self.assertTrue(status_body["ckpt_transfer_enabled"])
                self.assertEqual(status_body["ckpt_transfers_attempted"], 1)
                self.assertEqual(status_body["ckpt_transfers_succeeded"], 1)
                self.assertEqual(status_body["ckpt_transfers_failed"], 0)
                self.assertEqual(status_body["ckpt_transfer_bytes"], len(payload))
                self.assertNotIn(peer_secret, json.dumps(status_body))
                self.assertNotIn(peer_secret, h.log_handler.all_text())
            finally:
                h.stop()

    def test_11_ckpt_migration_economics_skip_and_fallback_resilience(self) -> None:
        peer_secret = "x5-fallback-peer-secret-0123456789abcdef"
        h = RouterHarness(
            max_inflight=1,
            enable_ckpt_transfer=True,
            ckpt_peer_secret=peer_secret,
        )
        # At 200 tok/s prefill & 280 MB/s link (15.9ms fixed rtt+serdes):
        #   N=1    -> recompute 5.0 ms < transfer 16.1 ms  -> RECOMPUTE_LOCAL
        #   N=2048 -> recompute 10240 ms >> transfer 398 ms -> TRANSFER
        h.cfg.ckpt_target_prefill_tps = 200.0
        h.start()
        try:
            # 11a. Short prefix below break-even (prefix_tokens=1 -> RECOMPUTE_LOCAL) ->
            # ZERO export/import HTTP calls made!
            pfx_short = "pfx-short-cold"
            st_skip, rh_skip, _ = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-b"},
                headers={
                    "X-Tenant-ID": "tenant-probe",
                    "X-TriPi-Prefix-Digest": pfx_short,
                    "X-TriPi-Prefix-Tokens": "1",
                    "X-TriPi-Ckpt-Source-Replica": "replica-1",
                },
            )
            self.assertEqual(st_skip, 200)
            self.assertEqual(rh_skip["x-tripi-replica-id"], "replica-2")
            self.assertIn("skipped;decision=RECOMPUTE_LOCAL", rh_skip.get("x-tripi-ckpt-migration", ""))
            self.assertEqual(h.ctrl1.ckpt_export_count, 0)
            self.assertEqual(h.ctrl2.ckpt_import_count, 0)
            self.assertEqual(h.pool.ckpt_transfers_skipped_economics, 1)

            # 11b. Source export returns 404 -> transparent fallback to local recompute (200 OK)
            with h.ctrl1.lock:
                h.ctrl1.ckpt_export_status = 404
            st_fb1, rh_fb1, _ = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-b"},
                headers={
                    "X-Tenant-ID": "tenant-probe",
                    "X-TriPi-Prefix-Digest": pfx_short + "-fb1",
                    "X-TriPi-Prefix-Tokens": "2048",
                    "X-TriPi-Ckpt-Source-Replica": "replica-1",
                },
            )
            self.assertEqual(st_fb1, 200)
            self.assertIn("fallback-recompute;reason=export_http_404", rh_fb1.get("x-tripi-ckpt-migration", ""))
            self.assertEqual(h.ctrl2.ckpt_import_count, 0)

            # 11c. Source returns tampered payload digest -> rejected BEFORE touching destination!
            with h.ctrl1.lock:
                h.ctrl1.ckpt_export_status = 200
                h.ctrl1.ckpt_corrupt_export_payload = True
            st_fb2, rh_fb2, _ = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-b"},
                headers={
                    "X-Tenant-ID": "tenant-probe",
                    "X-TriPi-Prefix-Digest": pfx_short + "-fb2",
                    "X-TriPi-Prefix-Tokens": "2048",
                    "X-TriPi-Ckpt-Source-Replica": "replica-1",
                },
            )
            self.assertEqual(st_fb2, 200)
            self.assertIn("fallback-recompute;reason=export_invalid_payload", rh_fb2.get("x-tripi-ckpt-migration", ""))
            self.assertEqual(h.ctrl2.ckpt_import_count, 0)

            # 11d. Destination import rejects with 409 Conflict -> fallback still returns 200 OK!
            with h.ctrl1.lock:
                h.ctrl1.ckpt_corrupt_export_payload = False
            with h.ctrl2.lock:
                h.ctrl2.ckpt_import_status = 409
            st_fb3, rh_fb3, _ = h.request_json(
                "POST",
                "/v1/chat/completions",
                payload={"model": "model-b"},
                headers={
                    "X-Tenant-ID": "tenant-probe",
                    "X-TriPi-Prefix-Digest": pfx_short + "-fb3",
                    "X-TriPi-Prefix-Tokens": "2048",
                    "X-TriPi-Ckpt-Source-Replica": "replica-1",
                },
            )
            self.assertEqual(st_fb3, 200)
            self.assertIn("fallback-recompute;reason=import_http_409", rh_fb3.get("x-tripi-ckpt-migration", ""))
            self.assertEqual(h.pool.ckpt_transfers_failed, 3)

            # 11e. Weak secret (<16 bytes) with enable_ckpt_transfer=True fails closed!
            with self.assertRaises(ValueError):
                rr.RouterConfig(enable_ckpt_transfer=True, ckpt_peer_secret="too-short")
            self.assertNotIn(peer_secret, h.log_handler.all_text())
        finally:
            h.stop()

    def test_12_ckpt_inflight_no_leak_custom_handle_and_derived_page_id(self) -> None:
        """Regression tests for S4-F4, S4-F5, and S4-F6."""
        peer_secret = "x5-f456-peer-secret-0123456789abcdef"

        # S4-F6: Deterministic per-checkpoint page_id distinctness
        pid_a = rr.derive_ckpt_page_id("tenant-1", handle="handle_a")
        pid_b = rr.derive_ckpt_page_id("tenant-1", handle="handle_b")
        pid_t2 = rr.derive_ckpt_page_id("tenant-2", handle="handle_a")
        pid_p1 = rr.derive_ckpt_page_id("tenant-1", prefix_digest="pfx-1")
        pid_p2 = rr.derive_ckpt_page_id("tenant-1", prefix_digest="pfx-2")
        self.assertGreater(pid_a, 0)
        self.assertEqual(pid_a, rr.derive_ckpt_page_id("tenant-1", handle="handle_a"))
        self.assertNotEqual(pid_a, pid_b)
        self.assertNotEqual(pid_a, pid_t2)
        self.assertNotEqual(pid_p1, pid_p2)

        for encoding in ("json", "binary"):
            h = RouterHarness(
                max_inflight=1,
                enable_ckpt_transfer=True,
                ckpt_peer_secret=peer_secret,
                ckpt_encoding=encoding,
            )
            h.cfg.ckpt_target_prefill_tps = 200.0
            h.start()
            try:
                # S4-F4a: Malformed generation in export manifest -> caught inside
                # _parse_and_validate_export() as fallback_recompute, NEVER leaks inflight!
                for bad_gen in ("not-an-int", 0, True):
                    with h.ctrl1.lock:
                        h.ctrl1.ckpt_bad_export_generation = bad_gen
                    st_bg, rh_bg, _ = h.request_json(
                        "POST",
                        "/v1/chat/completions",
                        payload={"model": "model-b"},
                        headers={
                            "X-Tenant-ID": "tenant-f4",
                            "X-TriPi-Prefix-Digest": f"pfx-badgen-{encoding}-{bad_gen}",
                            "X-TriPi-Prefix-Tokens": "2048",
                            "X-TriPi-Ckpt-Source-Replica": "replica-1",
                        },
                    )
                    self.assertEqual(st_bg, 200)
                    self.assertIn(
                        "fallback-recompute;reason=export_invalid_payload",
                        rh_bg.get("x-tripi-ckpt-migration", ""),
                    )
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        snap = h.pool.snapshot_status()
                        if all(r["inflight"] == 0 for r in snap["replicas"]):
                            break
                        time.sleep(0.01)
                    snap = h.pool.snapshot_status()
                    for rep in snap["replicas"]:
                        self.assertEqual(rep["inflight"], 0)

                with h.ctrl1.lock:
                    h.ctrl1.ckpt_bad_export_generation = None

                # S4-F4b: Unexpected exception inside migrate_checkpoint() MUST release inflight!
                orig_mig = h.router_srv.ckpt_migrator.migrate_checkpoint

                def _boom(*_a: Any, **_kw: Any) -> Any:
                    raise RuntimeError("injected migration crash")

                h.router_srv.ckpt_migrator.migrate_checkpoint = _boom  # type: ignore[method-assign]
                try:
                    try:
                        h.request_json(
                            "POST",
                            "/v1/chat/completions",
                            payload={"model": "model-b"},
                            headers={
                                "X-Tenant-ID": "tenant-f4",
                                "X-TriPi-Prefix-Digest": f"pfx-boom-{encoding}",
                                "X-TriPi-Prefix-Tokens": "2048",
                                "X-TriPi-Ckpt-Source-Replica": "replica-1",
                            },
                        )
                    except Exception:
                        pass
                finally:
                    h.router_srv.ckpt_migrator.migrate_checkpoint = orig_mig  # type: ignore[method-assign]

                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    snap = h.pool.snapshot_status()
                    if all(r["inflight"] == 0 for r in snap["replicas"]):
                        break
                    time.sleep(0.02)
                snap = h.pool.snapshot_status()
                for rep in snap["replicas"]:
                    self.assertEqual(rep["inflight"], 0, "S4-F4: replica inflight leaked on exception!")

                # Follow-up request to replica-2 (max_inflight=1) MUST succeed immediately!
                st_ok, _, _ = h.request_json("POST", "/v1/chat/completions", payload={"model": "model-b"})
                self.assertEqual(st_ok, 200)

                # S4-F5a: Custom X-TriPi-Ckpt-Handle preserved across BOTH JSON and binary
                # export/import, plus deterministic page_id sent in export request!
                custom_h = f"custom_ckpt_handle_{encoding}_01"
                st_h, rh_h, _ = h.request_json(
                    "POST",
                    "/v1/chat/completions",
                    payload={"model": "model-b"},
                    headers={
                        "X-Tenant-ID": "tenant-f5",
                        "X-TriPi-Prefix-Digest": f"pfx-handle-{encoding}",
                        "X-TriPi-Prefix-Tokens": "2048",
                        "X-TriPi-Ckpt-Source-Replica": "replica-1",
                        "X-TriPi-Ckpt-Handle": custom_h,
                    },
                )
                self.assertEqual(st_h, 200)
                self.assertEqual(rh_h.get("x-tripi-ckpt-handle"), custom_h)
                self.assertEqual(h.ctrl1.ckpt_last_export_req.get("handle"), custom_h)
                self.assertEqual(
                    h.ctrl1.ckpt_last_export_req.get("page_id"),
                    rr.derive_ckpt_page_id("tenant-f5", handle=custom_h, prefix_digest=f"pfx-handle-{encoding}"),
                )
                self.assertEqual(h.ctrl2.ckpt_last_imported_manifest.get("handle"), custom_h)
                self.assertEqual(h.ctrl2.ckpt_last_imported_handle, custom_h)
                self.assertEqual(h.ctrl2.last_headers.get("x-tripi-ckpt-handle"), custom_h)

                # S4-F5b: Effective handle returned by destination import receipt is recorded in router!
                with h.ctrl2.lock:
                    h.ctrl2.ckpt_import_override_handle = f"dest_eff_handle_{encoding}"
                st_eff, rh_eff, _ = h.request_json(
                    "POST",
                    "/v1/chat/completions",
                    payload={"model": "model-b"},
                    headers={
                        "X-Tenant-ID": "tenant-f5",
                        "X-TriPi-Prefix-Digest": f"pfx-eff-{encoding}",
                        "X-TriPi-Prefix-Tokens": "2048",
                        "X-TriPi-Ckpt-Source-Replica": "replica-1",
                    },
                )
                self.assertEqual(st_eff, 200)
                self.assertEqual(rh_eff.get("x-tripi-ckpt-handle"), f"dest_eff_handle_{encoding}")
                self.assertEqual(h.ctrl2.last_headers.get("x-tripi-ckpt-handle"), f"dest_eff_handle_{encoding}")
                warm = h.pool.lookup_warm_source("model-b", "tenant-f5", f"pfx-eff-{encoding}", "replica-1")
                self.assertIsNotNone(warm)
                assert warm is not None
                self.assertEqual(warm[3], f"dest_eff_handle_{encoding}")

                # S4-F5c: Invalid X-TriPi-Ckpt-Handle header rejected with 400
                st_bad, _, _ = h.request_json(
                    "POST",
                    "/v1/chat/completions",
                    payload={"model": "model-b"},
                    headers={"X-TriPi-Ckpt-Handle": "../evil"},
                )
                self.assertEqual(st_bad, 400)
            finally:
                h.stop()


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestReplicaRouter)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
