#!/usr/bin/env python3
"""
tests/host/test_grpc_gateway_e2e.py - Real grpcio HTTP/2 + Protobuf E2E test
suite for tools/grpc_gateway/gateway.py (Phase 5A).

Exercises real grpc.insecure_channel AND grpc.secure_channel (TLS & mTLS)
against a live loopback HTTP/1.1 + SSE mock tripi-server, proving:
  1. --check-proto-sync matches committed pb2/pb2_grpc stubs cleanly.
  2. Unary RPCs: Health, Ready (200 + 503 UNAVAILABLE with retry-after metadata),
     Generate (with sampling/scheduling/tool_calls/usage/x-request-id echo), Embed.
  3. True token-by-token server streaming (GenerateStream): verifies delta chunks
     arrive LIVE before the upstream finishes emitting subsequent tokens!
  4. Mid-stream client abort (stream.cancel()) immediately closes the upstream
     HTTP/SSE socket so the upstream observes disconnect promptly.
  5. Deadline expiry (grpc timeout) -> DEADLINE_EXCEEDED on both unary and stream.
  6. Auth & metadata enforcement: missing auth -> UNAUTHENTICATED, forbidden ->
     PERMISSION_DENIED, conflicting authorization + x-api-key -> UNAUTHENTICATED,
     CRLF injection & duplicate metadata -> INVALID_ARGUMENT, backpressure ->
     RESOURCE_EXHAUSTED + retry-after trailing metadata (with Health exempt).
  7. Real TLS (grpc.secure_channel) & mTLS (client cert verification) using
     ephemeral openssl certificates in a temporary directory.
"""

from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
GATEWAY_DIR = REPO_ROOT / "tools" / "grpc_gateway"
sys.dont_write_bytecode = True
sys.path.insert(0, str(GATEWAY_DIR))

import grpc  # type: ignore[import-not-found]  # noqa: E402
import tripi_inference_pb2 as pb2  # noqa: E402
import tripi_inference_pb2_grpc as pb2_grpc  # noqa: E402
import gateway as gw_mod  # noqa: E402


class MockUpstreamState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ready: bool = True
        self.last_headers: Dict[str, str] = {}
        self.last_body: Dict[str, Any] = {}
        # Live streaming synchronization: proves chunk 1 reaches gRPC client BEFORE chunk 2 is sent
        self.allow_second_chunk = threading.Event()
        self.stream_cancel_observed = threading.Event()
        self.stream_first_sent = threading.Event()
        self.inflight_entered = threading.Event()
        self.inflight_release = threading.Event()

    def reset_events(self) -> None:
        self.allow_second_chunk.clear()
        self.stream_cancel_observed.clear()
        self.stream_first_sent.clear()
        self.inflight_entered.clear()
        self.inflight_release.clear()


def make_upstream_handler(st: MockUpstreamState):
    class UpstreamHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(
            self, code: int, obj: Dict[str, Any], extra: Optional[Dict[str, str]] = None
        ) -> None:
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
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "version": "1.16.0", "state": "READY"})
            elif self.path == "/ready":
                if st.ready:
                    self._send_json(
                        200,
                        {
                            "ready": True,
                            "state": "READY",
                            "loaded_models": 2,
                            "configured_models": 2,
                            "detail": "all models loaded",
                        },
                    )
                else:
                    self._send_json(
                        503,
                        {"error": {"message": "server draining"}},
                        extra={"Retry-After": "3"},
                    )
            else:
                self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            body = json.loads(raw.decode("utf-8")) if raw else {}
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            with st.lock:
                st.last_headers = hdrs
                st.last_body = body

            auth = hdrs.get("authorization", "")
            api_key = hdrs.get("x-api-key", "")
            if auth and api_key:
                # Mirror tripi-server's strict HTTP parser rejecting dual auth headers!
                self._send_json(
                    400,
                    {"error": {"message": "conflicting or dual Authorization and X-API-Key headers"}},
                )
                return
            if auth == "Bearer forbidden-token" or api_key == "forbidden-token":
                self._send_json(403, {"error": {"message": "insufficient scope"}})
                return
            if auth != "Bearer valid-secret" and api_key != "valid-secret":
                self._send_json(401, {"error": {"message": "invalid credentials"}})
                return

            if self.path == "/v1/embeddings":
                inputs = body.get("input") or []
                enc = body.get("encoding_format", "float")
                data = []
                for idx, _txt in enumerate(inputs):
                    if enc == "base64":
                        data.append({"index": idx, "embedding": "AACAPwAAAEA="})
                    else:
                        data.append({"index": idx, "embedding": [0.25 * (idx + 1), 0.75]})
                self._send_json(
                    200,
                    {
                        "model": body.get("model", "bge-small"),
                        "role": "contextual",
                        "data": data,
                        "usage": {"prompt_tokens": len(inputs) * 3, "total_tokens": len(inputs) * 3},
                    },
                )
                return

            if self.path == "/v1/chat/completions":
                prompt = str((body.get("messages") or [{}])[0].get("content", ""))
                if prompt == "OVERSIZED_UNARY":
                    self._send_json(
                        200,
                        {
                            "id": "cmpl-big",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"message": {"content": "X" * 8192}, "finish_reason": "stop"}],
                        },
                    )
                    return

                if prompt == "OVERSIZED_STREAM_ERR":
                    self._send_json(
                        500,
                        {"error": {"message": "E" * 8192}},
                    )
                    return

                if prompt == "UNARY_SLOW":
                    time.sleep(0.6)
                    try:
                        self._send_json(200, {"id": "late", "choices": []})
                    except OSError:
                        pass
                    return

                if prompt == "UNARY_SLOW_BODY":
                    # Send HTTP 200 headers immediately with Connection: close, then stall body!
                    body_raw = json.dumps({
                        "id": "cmpl-slow-body",
                        "model": body.get("model", "qwen4"),
                        "choices": [{"message": {"content": "late-body"}, "finish_reason": "stop"}],
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body_raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.flush()
                    time.sleep(1.5)
                    try:
                        self.wfile.write(body_raw)
                        self.wfile.flush()
                    except OSError:
                        st.stream_cancel_observed.set()
                    return

                if prompt == "HOLD_INFLIGHT":
                    st.inflight_entered.set()
                    st.inflight_release.wait(timeout=3.0)
                    self._send_json(
                        200,
                        {
                            "id": "cmpl-held",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"message": {"content": "released"}, "finish_reason": "stop"}],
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

                    if prompt == "OVERSIZED_SSE_LINE":
                        big_ev = {
                            "id": "cmpl-big-sse",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"delta": {"content": "Y" * 4096}, "finish_reason": None}],
                        }
                        try:
                            self.wfile.write(f"data: {json.dumps(big_ev)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except OSError:
                            pass
                        return

                    if prompt == "LIVE_STREAM_GATED":
                        ev1 = {
                            "id": "cmpl-live",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"delta": {"content": "tok1-", "reasoning_content": "think1"}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        st.stream_first_sent.set()
                        # Wait until gRPC client has ACTUALLY received tok1- before sending tok2!
                        if not st.allow_second_chunk.wait(timeout=3.0):
                            return
                        ev2 = {
                            "id": "cmpl-live",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"delta": {"content": "tok2"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8},
                        }
                        self.wfile.write(f"data: {json.dumps(ev2)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return

                    if prompt == "CANCEL_MID_STREAM":
                        ev1 = {
                            "id": "cmpl-cancel",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"delta": {"content": "chunk-before-cancel"}, "finish_reason": None}],
                        }
                        try:
                            self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            st.stream_first_sent.set()
                            for i in range(150):
                                time.sleep(0.02)
                                self.wfile.write(f": keepalive-{i}\n\n".encode("utf-8"))
                                self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            st.stream_cancel_observed.set()
                        return

                    if prompt == "STREAM_DEADLINE_SLOW":
                        try:
                            ev1 = {
                                "id": "cmpl-slow",
                                "model": body.get("model", "qwen4"),
                                "choices": [{"delta": {"content": "first"}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            for _ in range(60):
                                time.sleep(0.02)
                                self.wfile.write(b": wait\n\n")
                                self.wfile.flush()
                        except OSError:
                            st.stream_cancel_observed.set()
                        return

                    if prompt == "SILENT_BLOCK_STREAM":
                        # Emit one chunk then silently stall (no writes!) so only socket shutdown/timeout wakes reader.
                        ev1 = {
                            "id": "cmpl-silent",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"delta": {"content": "silent-first"}, "finish_reason": None}],
                        }
                        try:
                            self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            st.stream_first_sent.set()
                            # Poll socket EOF without writing anything
                            import select as _sel
                            deadline = time.monotonic() + 3.0
                            while time.monotonic() < deadline:
                                rlist, _, xlist = _sel.select([self.connection], [], [self.connection], 0.02)
                                if rlist or xlist:
                                    data = self.connection.recv(1)
                                    if data == b"":
                                        st.stream_cancel_observed.set()
                                        return
                        except OSError:
                            st.stream_cancel_observed.set()
                        return

                    if prompt == "TRUNCATED_SSE_NO_DONE":
                        ev1 = {
                            "id": "cmpl-trunc",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"delta": {"content": "partial"}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        # Close cleanly WITHOUT data: [DONE]
                        return

                    if prompt == "TRUNCATED_SSE_EMPTY":
                        # Close immediately with 0 body bytes and NO [DONE]
                        return

                    if prompt in ("FINISH_LENGTH", "FINISH_TOOL_CALLS"):
                        reason = "length" if prompt == "FINISH_LENGTH" else "tool_calls"
                        ev1 = {
                            "id": "cmpl-fin",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"delta": {"content": "hi"}, "finish_reason": None}],
                        }
                        ev2 = {
                            "id": "cmpl-fin",
                            "model": body.get("model", "qwen4"),
                            "choices": [{"delta": {"content": "!"}, "finish_reason": reason}],
                        }
                        # Trailing usage-only chunk with empty choices must NOT clobber finish_reason
                        ev3 = {
                            "id": "cmpl-fin",
                            "model": body.get("model", "qwen4"),
                            "choices": [],
                            "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                        }
                        for ev in (ev1, ev2, ev3):
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return

                self._send_json(
                    200,
                    {
                        "id": "cmpl-u1",
                        "model": body.get("model", "qwen4"),
                        "choices": [
                            {
                                "message": {
                                    "content": f"reply:{prompt}",
                                    "reasoning_content": "chain-of-thought",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_temp",
                                                "arguments": '{"board":"cix-p1"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 11,
                            "completion_tokens": 7,
                            "total_tokens": 18,
                            "prompt_tokens_details": {"cached_tokens": 4},
                        },
                    },
                )
                return

            self._send_json(404, {"error": {"message": "unknown path"}})

    return UpstreamHandler


class GrpcGatewayHarness:
    def __init__(
        self,
        max_inflight: int = 8,
        default_timeout_s: float = 5.0,
        server_cert_file: Optional[str] = None,
        server_key_file: Optional[str] = None,
        client_ca_file: Optional[str] = None,
        require_client_cert: bool = False,
        max_upstream_response_bytes: int = gw_mod.MAX_GRPC_FRAME_BYTES,
        max_sse_line_bytes: int = gw_mod.DEFAULT_MAX_SSE_LINE_BYTES,
        client_read_timeout_s: float = gw_mod.DEFAULT_CLIENT_READ_TIMEOUT_S,
    ) -> None:
        self.state = MockUpstreamState()
        self.upstream_srv = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), make_upstream_handler(self.state)
        )
        self.upstream_port = self.upstream_srv.server_address[1]
        self._upstream_thread = threading.Thread(
            target=self.upstream_srv.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self.cfg = gw_mod.GatewayConfig(
            upstream_url=f"http://127.0.0.1:{self.upstream_port}",
            listen_host="127.0.0.1",
            listen_port=0,
            max_inflight=max_inflight,
            max_workers=16,
            default_timeout_s=default_timeout_s,
            server_cert_file=server_cert_file,
            server_key_file=server_key_file,
            client_ca_file=client_ca_file,
            require_client_cert=require_client_cert,
            max_upstream_response_bytes=max_upstream_response_bytes,
            max_sse_line_bytes=max_sse_line_bytes,
            client_read_timeout_s=client_read_timeout_s,
        )
        self.gw = gw_mod.TriPiGrpcGateway(self.cfg)
        self.grpc_server, self.grpc_port = gw_mod.create_grpc_server(self.gw)

    def start(self) -> None:
        self._upstream_thread.start()
        self.grpc_server.start()

    def stop(self) -> None:
        self.grpc_server.stop(grace=1.0).wait()
        self.upstream_srv.shutdown()
        self.upstream_srv.server_close()
        self._upstream_thread.join(timeout=2.0)

    @property
    def target(self) -> str:
        return f"127.0.0.1:{self.grpc_port}"


class TestGrpcGatewayE2E(unittest.TestCase):
    def test_1_proto_sync_check(self) -> None:
        self.assertEqual(gw_mod.check_proto_sync(str(GATEWAY_DIR)), 0)
        # Negative check: modifying .proto in a temp copy MUST fail --check-proto-sync!
        with tempfile.TemporaryDirectory(prefix="tripi_proto_drift_") as tmp:
            for fname in (gw_mod.PROTO_FILENAME, gw_mod.PB2_FILENAME, gw_mod.PB2_GRPC_FILENAME):
                shutil.copy2(GATEWAY_DIR / fname, os.path.join(tmp, fname))
            with open(os.path.join(tmp, gw_mod.PROTO_FILENAME), "a", encoding="utf-8") as pf:
                pf.write("\nmessage DriftCheckExtra { string note = 1; }\n")
            self.assertNotEqual(gw_mod.check_proto_sync(tmp), 0)

    def test_2_unary_rpcs_metadata_and_ready_backpressure(self) -> None:
        h = GrpcGatewayHarness()
        h.start()
        try:
            with grpc.insecure_channel(h.target) as ch:
                stub = pb2_grpc.TriPiInferenceServiceStub(ch)

                # Health
                hresp = stub.Health(pb2.HealthRequest(), timeout=3.0)
                self.assertEqual(hresp.status, "ok")
                self.assertEqual(hresp.version, "1.16.0")
                self.assertEqual(hresp.state, "READY")

                # Ready (200)
                rresp = stub.Ready(pb2.ReadyRequest(), timeout=3.0)
                self.assertTrue(rresp.ready)
                self.assertEqual(rresp.loaded_models, 2)
                self.assertEqual(rresp.configured_models, 2)

                # Ready (503 draining -> UNAVAILABLE + retry-after trailing metadata)
                h.state.ready = False
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.Ready(pb2.ReadyRequest(), timeout=3.0)
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.UNAVAILABLE)
                trail = dict(ctx.exception.trailing_metadata() or ())
                self.assertEqual(trail.get("retry-after"), "3")
                h.state.ready = True

                # Unary Generate with full SamplingOptions, SchedulingOptions, metadata echo
                req = pb2.GenerateRequest(
                    model="qwen4-27b",
                    messages=[
                        pb2.ChatMessage(role="system", content="Be concise."),
                        pb2.ChatMessage(role="user", content="hello-http2"),
                    ],
                    sampling=pb2.SamplingOptions(
                        max_tokens=128,
                        temperature=0.7,
                        top_p=0.9,
                        top_k=40,
                        seed=42,
                        has_seed=True,
                        stop=["<|end|>"],
                    ),
                    scheduling=pb2.SchedulingOptions(
                        priority="interactive",
                        queue_timeout_ms=90000,
                        conversation_id="conv-5a",
                    ),
                )
                resp, call = stub.Generate.with_call(
                    req,
                    metadata=(
                        ("authorization", "Bearer valid-secret"),
                        ("x-tenant-id", "tenant-grpc-5a"),
                        ("x-request-id", "req-unary-99"),
                    ),
                    timeout=2.5,
                )
                self.assertEqual(resp.id, "cmpl-u1")
                self.assertEqual(resp.model, "qwen4-27b")
                self.assertEqual(resp.request_id, "req-unary-99")
                self.assertEqual(resp.content, "reply:Be concise.")
                self.assertEqual(resp.reasoning_content, "chain-of-thought")
                self.assertEqual(resp.finish_reason, "tool_calls")
                self.assertEqual(len(resp.tool_calls), 1)
                self.assertEqual(resp.tool_calls[0].id, "call_1")
                self.assertEqual(resp.tool_calls[0].name, "get_temp")
                self.assertEqual(resp.tool_calls[0].arguments_json, '{"board":"cix-p1"}')
                self.assertEqual(resp.usage.prompt_tokens, 11)
                self.assertEqual(resp.usage.completion_tokens, 7)
                self.assertEqual(resp.usage.total_tokens, 18)
                self.assertEqual(resp.usage.cached_prompt_tokens, 4)

                init_meta = dict(call.initial_metadata() or ())
                self.assertEqual(init_meta.get("x-request-id"), "req-unary-99")

                with h.state.lock:
                    self.assertEqual(h.state.last_headers.get("x-tenant-id"), "tenant-grpc-5a")
                    # gRPC wire timeout quantization may round up slightly (~10ms)
                    qms = h.state.last_body.get("tripi_queue_timeout_ms", 99999)
                    self.assertGreater(qms, 0)
                    self.assertLessEqual(qms, 2600)
                    self.assertEqual(h.state.last_body.get("seed"), 42)
                    self.assertEqual(h.state.last_body.get("conversation_id"), "conv-5a")

                # Embed (float + base64)
                eresp = stub.Embed(
                    pb2.EmbedRequest(
                        model="bge-small",
                        inputs=["alpha", "beta"],
                        encoding_format="float",
                        dimensions=2,
                        request_id="req-emb-1",
                    ),
                    metadata=(("x-api-key", "valid-secret"),),
                    timeout=3.0,
                )
                self.assertEqual(eresp.role, "contextual")
                self.assertEqual(eresp.request_id, "req-emb-1")
                self.assertEqual(len(eresp.data), 2)
                self.assertAlmostEqual(eresp.data[0].values[0], 0.25, places=5)
                self.assertAlmostEqual(eresp.data[1].values[0], 0.50, places=5)

                eb64 = stub.Embed(
                    pb2.EmbedRequest(
                        model="bge-small",
                        inputs=["alpha"],
                        encoding_format="base64",
                    ),
                    metadata=(("x-api-key", "valid-secret"),),
                    timeout=3.0,
                )
                self.assertEqual(eb64.data[0].base64_values, "AACAPwAAAEA=")
        finally:
            h.stop()

    def test_3_live_token_by_token_streaming_and_midstream_cancel(self) -> None:
        h = GrpcGatewayHarness()
        h.start()
        try:
            with grpc.insecure_channel(h.target) as ch:
                stub = pb2_grpc.TriPiInferenceServiceStub(ch)

                # 3a. Prove TRUE live streaming: chunk 1 MUST arrive before chunk 2 is unlocked!
                h.state.reset_events()
                stream = stub.GenerateStream(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="LIVE_STREAM_GATED")],
                    ),
                    metadata=(
                        ("authorization", "Bearer valid-secret"),
                        ("x-request-id", "req-stream-live"),
                    ),
                    timeout=4.0,
                )
                first = next(stream)
                self.assertEqual(first.delta_content, "tok1-")
                self.assertEqual(first.delta_reasoning, "think1")
                self.assertEqual(first.sequence, 0)
                self.assertFalse(first.is_final)
                self.assertEqual(first.request_id, "req-stream-live")

                # Only NOW unlock upstream chunk 2 — impossible if gateway buffered stream!
                h.state.allow_second_chunk.set()
                rest = list(stream)
                self.assertEqual(len(rest), 2)
                self.assertEqual(rest[0].delta_content, "tok2")
                self.assertEqual(rest[0].usage.total_tokens, 8)
                self.assertTrue(rest[1].is_final)
                self.assertEqual(rest[1].finish_reason, "stop")

                # 3b. Prove mid-stream client abort immediately closes upstream SSE socket!
                h.state.reset_events()
                cancel_stream = stub.GenerateStream(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="CANCEL_MID_STREAM")],
                    ),
                    metadata=(("authorization", "Bearer valid-secret"),),
                    timeout=5.0,
                )
                c0 = next(cancel_stream)
                self.assertEqual(c0.delta_content, "chunk-before-cancel")
                t0 = time.monotonic()
                cancel_stream.cancel()
                observed = h.state.stream_cancel_observed.wait(timeout=1.5)
                cancel_ms = (time.monotonic() - t0) * 1000.0
                self.assertTrue(
                    observed,
                    "upstream HTTP/SSE handler did not observe socket close after gRPC stream.cancel()",
                )
                self.assertLess(cancel_ms, 1000.0)
        finally:
            h.stop()

    def test_4_deadlines_auth_errors_and_backpressure(self) -> None:
        h = GrpcGatewayHarness(max_inflight=1)
        h.start()
        try:
            with grpc.insecure_channel(h.target) as ch:
                stub = pb2_grpc.TriPiInferenceServiceStub(ch)

                # 4a. Missing auth -> UNAUTHENTICATED
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.Generate(
                        pb2.GenerateRequest(
                            messages=[pb2.ChatMessage(role="user", content="no-auth")]
                        ),
                        timeout=3.0,
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.UNAUTHENTICATED)

                # 4b. Forbidden auth -> PERMISSION_DENIED
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.Generate(
                        pb2.GenerateRequest(
                            messages=[pb2.ChatMessage(role="user", content="forbid")]
                        ),
                        metadata=(("authorization", "Bearer forbidden-token"),),
                        timeout=3.0,
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.PERMISSION_DENIED)

                # 4c. Conflicting authorization + x-api-key -> UNAUTHENTICATED
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.Generate(
                        pb2.GenerateRequest(
                            messages=[pb2.ChatMessage(role="user", content="conflict")]
                        ),
                        metadata=(
                            ("authorization", "Bearer valid-secret"),
                            ("x-api-key", "other-secret"),
                        ),
                        timeout=3.0,
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.UNAUTHENTICATED)

                # 4d. Conflicting duplicate x-tenant-id -> INVALID_ARGUMENT
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.Generate(
                        pb2.GenerateRequest(
                            messages=[pb2.ChatMessage(role="user", content="dup")]
                        ),
                        metadata=(
                            ("authorization", "Bearer valid-secret"),
                            ("x-tenant-id", "t1"),
                            ("x-tenant-id", "t2"),
                        ),
                        timeout=3.0,
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

                # 4e. Unary deadline expiry -> DEADLINE_EXCEEDED
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.Generate(
                        pb2.GenerateRequest(
                            messages=[pb2.ChatMessage(role="user", content="UNARY_SLOW")]
                        ),
                        metadata=(("authorization", "Bearer valid-secret"),),
                        timeout=0.12,
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)

                # 4f. Streaming deadline expiry -> DEADLINE_EXCEEDED + upstream closed
                h.state.reset_events()
                s_slow = stub.GenerateStream(
                    pb2.GenerateRequest(
                        messages=[pb2.ChatMessage(role="user", content="STREAM_DEADLINE_SLOW")]
                    ),
                    metadata=(("authorization", "Bearer valid-secret"),),
                    timeout=0.18,
                )
                first_chunk = next(s_slow)
                self.assertEqual(first_chunk.delta_content, "first")
                with self.assertRaises(grpc.RpcError) as ctx:
                    list(s_slow)
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
                self.assertTrue(h.state.stream_cancel_observed.wait(timeout=1.5))

                # 4g. Backpressure (max_inflight=1 -> RESOURCE_EXHAUSTED + retry-after; Health exempt)
                h.state.reset_events()
                held_result: Dict[str, Any] = {}

                def _hold_call() -> None:
                    held_result["resp"] = stub.Generate(
                        pb2.GenerateRequest(
                            messages=[pb2.ChatMessage(role="user", content="HOLD_INFLIGHT")]
                        ),
                        metadata=(("authorization", "Bearer valid-secret"),),
                        timeout=4.0,
                    )

                ht = threading.Thread(target=_hold_call)
                ht.start()
                self.assertTrue(h.state.inflight_entered.wait(timeout=2.0))
                try:
                    with self.assertRaises(grpc.RpcError) as ctx:
                        stub.Generate(
                            pb2.GenerateRequest(
                                messages=[pb2.ChatMessage(role="user", content="overflow")]
                            ),
                            metadata=(("authorization", "Bearer valid-secret"),),
                            timeout=2.0,
                        )
                    self.assertEqual(ctx.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)
                    trail = dict(ctx.exception.trailing_metadata() or ())
                    self.assertEqual(trail.get("retry-after"), "1")
                    # Health probe MUST bypass max_inflight saturation!
                    self.assertEqual(stub.Health(pb2.HealthRequest(), timeout=2.0).status, "ok")
                finally:
                    h.state.inflight_release.set()
                    ht.join(timeout=3.0)
                self.assertEqual(held_result["resp"].content, "released")
        finally:
            h.stop()

    def test_5_tls_and_mtls_secure_channel(self) -> None:
        if not shutil.which("openssl"):
            self.skipTest("openssl CLI unavailable")

        with tempfile.TemporaryDirectory(prefix="tripi_grpc_tls_") as tmp:
            ca_key = os.path.join(tmp, "ca.key")
            ca_crt = os.path.join(tmp, "ca.crt")
            srv_key = os.path.join(tmp, "srv.key")
            srv_csr = os.path.join(tmp, "srv.csr")
            srv_crt = os.path.join(tmp, "srv.crt")
            srv_ext = os.path.join(tmp, "srv.ext")
            cli_key = os.path.join(tmp, "cli.key")
            cli_csr = os.path.join(tmp, "cli.csr")
            cli_crt = os.path.join(tmp, "cli.crt")

            with open(srv_ext, "w", encoding="utf-8") as ef:
                ef.write("subjectAltName=DNS:localhost,IP:127.0.0.1\n")

            def _run(cmd: List[str]) -> None:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            _run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                  "-keyout", ca_key, "-out", ca_crt, "-days", "2", "-subj", "/CN=TriPiTestCA"])
            _run(["openssl", "req", "-newkey", "rsa:2048", "-nodes",
                  "-keyout", srv_key, "-out", srv_csr, "-subj", "/CN=localhost"])
            _run(["openssl", "x509", "-req", "-in", srv_csr, "-CA", ca_crt, "-CAkey", ca_key,
                  "-CAcreateserial", "-out", srv_crt, "-days", "2", "-extfile", srv_ext])
            _run(["openssl", "req", "-newkey", "rsa:2048", "-nodes",
                  "-keyout", cli_key, "-out", cli_csr, "-subj", "/CN=tripi-client"])
            _run(["openssl", "x509", "-req", "-in", cli_csr, "-CA", ca_crt, "-CAkey", ca_key,
                  "-CAcreateserial", "-out", cli_crt, "-days", "2"])

            with open(ca_crt, "rb") as f:
                ca_bytes = f.read()
            with open(cli_key, "rb") as f:
                cli_key_bytes = f.read()
            with open(cli_crt, "rb") as f:
                cli_crt_bytes = f.read()

            # 5a. Server TLS (one-way TLS without client cert requirement)
            h_tls = GrpcGatewayHarness(
                server_cert_file=srv_crt,
                server_key_file=srv_key,
            )
            h_tls.start()
            try:
                tls_creds = grpc.ssl_channel_credentials(root_certificates=ca_bytes)
                with grpc.secure_channel(h_tls.target, tls_creds) as ch_tls:
                    stub_tls = pb2_grpc.TriPiInferenceServiceStub(ch_tls)
                    self.assertEqual(stub_tls.Health(pb2.HealthRequest(), timeout=3.0).status, "ok")
            finally:
                h_tls.stop()

            # 5b. Server TLS + mTLS (require_client_cert=True)
            h = GrpcGatewayHarness(
                server_cert_file=srv_crt,
                server_key_file=srv_key,
                client_ca_file=ca_crt,
                require_client_cert=True,
            )
            h.start()
            try:
                # Valid mTLS client succeeds
                mtls_creds = grpc.ssl_channel_credentials(
                    root_certificates=ca_bytes,
                    private_key=cli_key_bytes,
                    certificate_chain=cli_crt_bytes,
                )
                with grpc.secure_channel(h.target, mtls_creds) as ch:
                    stub = pb2_grpc.TriPiInferenceServiceStub(ch)
                    hr = stub.Health(pb2.HealthRequest(), timeout=3.0)
                    self.assertEqual(hr.status, "ok")
                    gr = stub.Generate(
                        pb2.GenerateRequest(
                            model="qwen4",
                            messages=[pb2.ChatMessage(role="user", content="mtls-ok")],
                        ),
                        metadata=(("authorization", "Bearer valid-secret"),),
                        timeout=3.0,
                    )
                    self.assertEqual(gr.content, "reply:mtls-ok")

                # Client without client certificate MUST fail mTLS handshake!
                tls_only_creds = grpc.ssl_channel_credentials(root_certificates=ca_bytes)
                with grpc.secure_channel(h.target, tls_only_creds) as ch_bad:
                    stub_bad = pb2_grpc.TriPiInferenceServiceStub(ch_bad)
                    with self.assertRaises(grpc.RpcError) as ctx:
                        stub_bad.Health(pb2.HealthRequest(), timeout=2.0)
                    self.assertIn(
                        ctx.exception.code(),
                        (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED),
                    )
            finally:
                h.stop()

    def test_6_silent_cancel_deadline_truncated_sse_and_finish_reason(self) -> None:
        """Regression tests for S4-F1, S4-F2, and S4-F3."""
        h = GrpcGatewayHarness(default_timeout_s=5.0)
        h.start()
        try:
            with grpc.insecure_channel(h.target) as ch:
                stub = pb2_grpc.TriPiInferenceServiceStub(ch)
                auth_meta = (("authorization", "Bearer valid-secret"),)

                # S4-F1a: Silent-blocking upstream SSE with Connection: close -> cancel() aborts immediately!
                h.state.reset_events()
                s_cancel = stub.GenerateStream(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="SILENT_BLOCK_STREAM")],
                    ),
                    metadata=auth_meta,
                    timeout=5.0,
                )
                self.assertEqual(next(s_cancel).delta_content, "silent-first")
                t0 = time.monotonic()
                s_cancel.cancel()
                observed = h.state.stream_cancel_observed.wait(timeout=1.0)
                cancel_ms = (time.monotonic() - t0) * 1000.0
                self.assertTrue(observed, "S4-F1: captured sock must abort silent-blocking SSE on cancel")
                self.assertLess(cancel_ms, 800.0)

                # S4-F1b: Silent-blocking upstream SSE with tight deadline -> DEADLINE_EXCEEDED promptly!
                h.state.reset_events()
                t0 = time.monotonic()
                s_dl = stub.GenerateStream(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="SILENT_BLOCK_STREAM")],
                    ),
                    metadata=auth_meta,
                    timeout=0.18,
                )
                self.assertEqual(next(s_dl).delta_content, "silent-first")
                with self.assertRaises(grpc.RpcError) as ctx:
                    list(s_dl)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
                self.assertLess(elapsed_ms, 1000.0)
                self.assertTrue(h.state.stream_cancel_observed.wait(timeout=1.0))

                # S4-F1c: Unary slow body AFTER HTTP 200 headers (Connection: close) respects deadline!
                h.state.reset_events()
                t0 = time.monotonic()
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.Generate(
                        pb2.GenerateRequest(
                            model="qwen4",
                            messages=[pb2.ChatMessage(role="user", content="UNARY_SLOW_BODY")],
                        ),
                        metadata=auth_meta,
                        timeout=0.18,
                    )
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
                self.assertLess(elapsed_ms, 1000.0)

                # S4-F2a: Truncated SSE stream (EOF before [DONE]) -> UNAVAILABLE (not OK!)
                s_trunc = stub.GenerateStream(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="TRUNCATED_SSE_NO_DONE")],
                    ),
                    metadata=auth_meta,
                    timeout=3.0,
                )
                self.assertEqual(next(s_trunc).delta_content, "partial")
                with self.assertRaises(grpc.RpcError) as ctx:
                    list(s_trunc)
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.UNAVAILABLE)

                # S4-F2b: Empty SSE stream (0 bytes, no [DONE]) -> UNAVAILABLE
                s_empty = stub.GenerateStream(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="TRUNCATED_SSE_EMPTY")],
                    ),
                    metadata=auth_meta,
                    timeout=3.0,
                )
                with self.assertRaises(grpc.RpcError) as ctx:
                    list(s_empty)
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.UNAVAILABLE)

                # S4-F3: Final [DONE] frame preserves upstream finish_reason ("length" & "tool_calls")
                for prompt_tag, expected_reason in (
                    ("FINISH_LENGTH", "length"),
                    ("FINISH_TOOL_CALLS", "tool_calls"),
                ):
                    chunks = list(
                        stub.GenerateStream(
                            pb2.GenerateRequest(
                                model="qwen4",
                                messages=[pb2.ChatMessage(role="user", content=prompt_tag)],
                            ),
                            metadata=auth_meta,
                            timeout=3.0,
                        )
                    )
                    self.assertTrue(chunks[-1].is_final)
                    self.assertEqual(chunks[-1].finish_reason, expected_reason)
        finally:
            h.stop()

    def test_7_greedy_temp_dual_auth_bounded_reads_and_bridge_timeout(self) -> None:
        """S9 regression tests: greedy temperature=0.0, dual auth canonicalization, bounded reads, bridge timeout."""
        import socket as _sock

        h = GrpcGatewayHarness(
            default_timeout_s=5.0,
            max_upstream_response_bytes=2048,
            max_sse_line_bytes=512,
            client_read_timeout_s=0.25,
        )
        h.start()
        try:
            with grpc.insecure_channel(h.target) as ch:
                stub = pb2_grpc.TriPiInferenceServiceStub(ch)
                auth_meta = (("authorization", "Bearer valid-secret"),)

                # 7a. Explicit greedy temperature=0.0 IS forwarded upstream as 0.0!
                resp_greedy = stub.Generate(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="greedy-zero")],
                        sampling=pb2.SamplingOptions(
                            max_tokens=32,
                            temperature=0.0,
                            min_p=0.0,
                            presence_penalty=0.0,
                            frequency_penalty=0.0,
                        ),
                    ),
                    metadata=auth_meta,
                    timeout=3.0,
                )
                self.assertEqual(resp_greedy.content, "reply:greedy-zero")
                with h.state.lock:
                    self.assertIn("temperature", h.state.last_body)
                    self.assertEqual(h.state.last_body["temperature"], 0.0)
                    self.assertIn("min_p", h.state.last_body)
                    self.assertEqual(h.state.last_body["min_p"], 0.0)
                    self.assertIn("presence_penalty", h.state.last_body)
                    self.assertEqual(h.state.last_body["presence_penalty"], 0.0)
                    self.assertIn("frequency_penalty", h.state.last_body)
                    self.assertEqual(h.state.last_body["frequency_penalty"], 0.0)

                # 7b. Omitted temperature (with sampling present OR absent) is NOT sent upstream!
                stub.Generate(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="omit-temp-1")],
                        sampling=pb2.SamplingOptions(max_tokens=32),
                    ),
                    metadata=auth_meta,
                    timeout=3.0,
                )
                with h.state.lock:
                    self.assertNotIn("temperature", h.state.last_body)
                    self.assertNotIn("min_p", h.state.last_body)
                    self.assertNotIn("presence_penalty", h.state.last_body)
                    self.assertNotIn("frequency_penalty", h.state.last_body)

                stub.Generate(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="omit-temp-2")],
                    ),
                    metadata=auth_meta,
                    timeout=3.0,
                )
                with h.state.lock:
                    self.assertNotIn("temperature", h.state.last_body)

                # 7c. Matching dual Authorization + X-API-Key canonicalizes to SINGLE Authorization header!
                resp_dual = stub.Generate(
                    pb2.GenerateRequest(
                        model="qwen4",
                        messages=[pb2.ChatMessage(role="user", content="dual-match")],
                    ),
                    metadata=(
                        ("authorization", "Bearer valid-secret"),
                        ("x-api-key", "valid-secret"),
                    ),
                    timeout=3.0,
                )
                self.assertEqual(resp_dual.content, "reply:dual-match")
                with h.state.lock:
                    self.assertEqual(h.state.last_headers.get("authorization"), "Bearer valid-secret")
                    self.assertNotIn("x-api-key", h.state.last_headers)

                # 7d. Conflicting or non-Bearer dual credentials rejected with UNAUTHENTICATED!
                for bad_meta in (
                    (("authorization", "Bearer valid-secret"), ("x-api-key", "mismatch-secret")),
                    (("authorization", "Basic valid-secret"), ("x-api-key", "valid-secret")),
                ):
                    with self.assertRaises(grpc.RpcError) as ctx:
                        stub.Generate(
                            pb2.GenerateRequest(
                                model="qwen4",
                                messages=[pb2.ChatMessage(role="user", content="dual-bad")],
                            ),
                            metadata=bad_meta,
                            timeout=3.0,
                        )
                    self.assertEqual(ctx.exception.code(), grpc.StatusCode.UNAUTHENTICATED)

                # 7e. Oversized unary response rejected cleanly with RESOURCE_EXHAUSTED!
                with self.assertRaises(grpc.RpcError) as ctx:
                    stub.Generate(
                        pb2.GenerateRequest(
                            model="qwen4",
                            messages=[pb2.ChatMessage(role="user", content="OVERSIZED_UNARY")],
                        ),
                        metadata=auth_meta,
                        timeout=3.0,
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)

                # 7f. Oversized streaming error response rejected cleanly with RESOURCE_EXHAUSTED!
                with self.assertRaises(grpc.RpcError) as ctx:
                    list(
                        stub.GenerateStream(
                            pb2.GenerateRequest(
                                model="qwen4",
                                messages=[pb2.ChatMessage(role="user", content="OVERSIZED_STREAM_ERR")],
                            ),
                            metadata=auth_meta,
                            timeout=3.0,
                        )
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)

                # 7g. Oversized SSE line rejected cleanly with RESOURCE_EXHAUSTED!
                with self.assertRaises(grpc.RpcError) as ctx:
                    list(
                        stub.GenerateStream(
                            pb2.GenerateRequest(
                                model="qwen4",
                                messages=[pb2.ChatMessage(role="user", content="OVERSIZED_SSE_LINE")],
                            ),
                            metadata=auth_meta,
                            timeout=3.0,
                        )
                    )
                self.assertEqual(ctx.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)

            # 7h. BridgeHandler JSON greedy temperature=0.0 + client socket read timeout!
            bsrv = http.server.ThreadingHTTPServer(
                ("127.0.0.1", 0), gw_mod.make_bridge_http_handler(h.gw)
            )
            bport = bsrv.server_address[1]
            bt = threading.Thread(
                target=bsrv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
            )
            bt.start()
            try:
                # Bridge greedy temperature=0.0 vs omitted
                import http.client as _hc
                for payload, expect_temp in (
                    (
                        {
                            "model": "qwen4",
                            "messages": [{"role": "user", "content": "bridge-zero"}],
                            "sampling": {"temperature": 0.0},
                        },
                        0.0,
                    ),
                    (
                        {
                            "model": "qwen4",
                            "messages": [{"role": "user", "content": "bridge-omit"}],
                            "sampling": {"max_tokens": 16},
                        },
                        None,
                    ),
                ):
                    bc = _hc.HTTPConnection("127.0.0.1", bport, timeout=3.0)
                    try:
                        bc.request(
                            "POST",
                            f"/{gw_mod.SERVICE_FULL_NAME}/Generate",
                            body=json.dumps(payload).encode("utf-8"),
                            headers={
                                "Content-Type": "application/json",
                                "Authorization": "Bearer valid-secret",
                                "X-API-Key": "valid-secret",
                            },
                        )
                        br = bc.getresponse()
                        _ = br.read()
                        self.assertEqual(br.status, 200)
                        with h.state.lock:
                            if expect_temp is None:
                                self.assertNotIn("temperature", h.state.last_body)
                            else:
                                self.assertEqual(h.state.last_body.get("temperature"), expect_temp)
                            self.assertNotIn("x-api-key", h.state.last_headers)
                    finally:
                        bc.close()

                # Slowloris partial header times out promptly on BridgeHandler!
                t0 = time.monotonic()
                with _sock.create_connection(("127.0.0.1", bport), timeout=2.0) as bs:
                    bs.sendall(f"POST /{gw_mod.SERVICE_FULL_NAME}/Health HTTP/1.1\r\nHost: 127.0.0.1\r\n".encode("ascii"))
                    bs.settimeout(2.0)
                    _ = bs.recv(4096)
                elapsed_hdr = time.monotonic() - t0
                self.assertLess(elapsed_hdr, 1.5, "BridgeHandler did not time out slowloris headers")

                # Slow partial body times out promptly with HTTP 408 + DEADLINE_EXCEEDED!
                t0 = time.monotonic()
                with _sock.create_connection(("127.0.0.1", bport), timeout=2.0) as bs:
                    bs.sendall(
                        f"POST /{gw_mod.SERVICE_FULL_NAME}/Generate HTTP/1.1\r\n"
                        f"Host: 127.0.0.1\r\n"
                        f"Content-Length: 500\r\n"
                        f"Connection: close\r\n\r\n"
                        f"{{\"model\":\"q".encode("ascii")
                    )
                    bs.settimeout(2.0)
                    raw_to = b""
                    while True:
                        chunk = bs.recv(4096)
                        if not chunk:
                            break
                        raw_to += chunk
                elapsed_body = time.monotonic() - t0
                self.assertLess(elapsed_body, 1.5, "BridgeHandler did not time out slow body")
                self.assertIn(b"HTTP/1.1 408 ", raw_to, f"unexpected timeout response: {raw_to!r}")
                self.assertIn(b"grpc-status: 4\r\n", raw_to.lower())
            finally:
                bsrv.shutdown()
                bsrv.server_close()
                bt.join(timeout=2.0)
        finally:
            h.stop()


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGrpcGatewayE2E)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
