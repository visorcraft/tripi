#!/usr/bin/env python3
"""
tools/replica_router/router.py - Zero-dependency Python 3 multi-board
authenticated model-aware HTTP/SSE replica router & transfer-economics probe
for TriPi (Phase 10 X5).

Key guarantees:
  - Zero external dependencies (Python 3 stdlib only).
  - Periodic /health + /ready probing with exponential backoff and circuit
    breaking for unhealthy, draining (503), or lost CIX P1 replicas.
  - Model-aware + prefix-locality consistent-hashing routing (mapping
    (model, tenant, prefix_digest) deterministically to warm replicas while
    enforcing per-replica max_inflight admission caps -> 503 backpressure).
  - Bounded pre-first-byte retries ONLY: once the first HTTP response byte has
    been emitted to the client, strictly ZERO retries occur (preventing
    duplicate tokens or duplicate side effects).
  - Immediate client-disconnect cancellation propagation: monitors the client
    socket and aborts/closes the downstream replica socket immediately on peer
    close so the replica cancels active prefill/decode promptly.
  - Constant-time SHA-256 authentication validation & credential forwarding with
    strict CRLF/conflict rejection and redacted logging (never logs raw tokens).
  - Built-in --probe-economics CLI mode printing analytical transfer-vs-recompute,
    disaggregation, and pipeline crossover curves for 1 Gbps, 2.5 Gbps, and
    10 Gbps Ethernet without fabricating live multi-board hardware measurements.
"""

from __future__ import annotations

import argparse
import base64
import bisect
import hashlib
import hmac
import http.client
import http.server
import json
import logging
import math
import os
import re
import select
import signal
import socket
import socketserver
import ssl
import struct
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


ROUTER_VERSION = "1.0.0"

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,63}$")
CKPT_HANDLE_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

SENSITIVE_HEADER_NAMES: Set[str] = {
    "authorization",
    "x-api-key",
    "x-goog-api-key",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-tripi-peer-secret",
    "x-tripi-ckpt-secret",
}

HOP_BY_HOP_HEADERS: Set[str] = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}

DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_MAX_CKPT_BODY_BYTES = 64 * 1024 * 1024 + 1024 * 1024  # 65 MiB (64 MiB framed envelope + headroom)
DEFAULT_MAX_CONCURRENT_CONNECTIONS = 256
DEFAULT_CLIENT_READ_TIMEOUT_S = 30.0
DEFAULT_MAX_CHUNK_TRAILER_LINES = 32
DEFAULT_MAX_CHUNK_TRAILER_BYTES = 16 * 1024  # 16 KiB
DEFAULT_TRANSFER_MARGIN = 0.15

# Untrusted client headers that MUST NEVER steer internal checkpoint migration
# or pass through to upstream replicas as router-asserted control metadata.
STRIPPED_CLIENT_CONTROL_HEADERS: Set[str] = {
    "x-tripi-ckpt-source-replica",
    "x-tripi-prefix-tokens",
    "x-tripi-ckpt-migrated",
    "x-tripi-ckpt-source-peer",
    "x-tripi-ckpt-format",
    "x-tripi-ckpt-hmac",
    "x-tripi-ckpt-transfer-hmac",
    "x-tripi-ckpt-peer",
    "x-tripi-ckpt-timestamp",
    "x-tripi-ckpt-magic",
    "x-tripi-ckpt-generation",
}


# ============================================================================
# Redaction & Authentication Helpers
# ============================================================================

def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def redact_token_fingerprint(token: str) -> str:
    """Return a non-reversible short SHA-256 fingerprint safe for logs/locality."""
    return "sha256:" + sha256_hex(token.encode("utf-8", errors="surrogatepass"))[:12]


def redact_headers(headers: Iterable[Tuple[str, str]]) -> Dict[str, str]:
    """Return a copy of HTTP headers with all secret/credential values redacted."""
    out: Dict[str, str] = {}
    for k, v in headers:
        lk = k.lower()
        if lk in SENSITIVE_HEADER_NAMES:
            out[k] = "[REDACTED]"
        else:
            out[k] = v
    return out


def has_crlf_or_nul(s: str) -> bool:
    return ("\r" in s) or ("\n" in s) or ("\x00" in s)


class CredentialError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def extract_client_credentials(headers: http.client.HTTPMessage) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract canonical client credential token from Authorization / X-API-Key / x-goog-api-key.

    Returns (token, scheme_header_used) or (None, None) when no auth headers exist.
    Raises CredentialError(400) on malformed, duplicate, or conflicting credentials.
    """
    auth_vals = headers.get_all("Authorization") or []
    key_vals = headers.get_all("X-API-Key") or []
    goog_vals = headers.get_all("x-goog-api-key") or []

    if len(auth_vals) > 1:
        raise CredentialError(400, "duplicate_authorization", "duplicate Authorization header")
    if len(key_vals) > 1:
        raise CredentialError(400, "duplicate_api_key", "duplicate X-API-Key header")
    if len(goog_vals) > 1:
        raise CredentialError(400, "duplicate_goog_api_key", "duplicate x-goog-api-key header")

    auth_token: Optional[str] = None
    if auth_vals:
        raw = auth_vals[0]
        if has_crlf_or_nul(raw):
            raise CredentialError(400, "invalid_header", "forbidden control character in Authorization")
        parts = raw.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise CredentialError(400, "malformed_authorization", "Authorization must be 'Bearer <token>'")
        auth_token = parts[1].strip()
        if any(c.isspace() for c in auth_token) or len(auth_token) > 255:
            raise CredentialError(400, "malformed_authorization", "invalid Bearer token format")

    key_token: Optional[str] = None
    if key_vals:
        raw = key_vals[0]
        if has_crlf_or_nul(raw):
            raise CredentialError(400, "invalid_header", "forbidden control character in X-API-Key")
        key_token = raw.strip()
        if not key_token or any(c.isspace() for c in key_token) or len(key_token) > 255:
            raise CredentialError(400, "malformed_api_key", "invalid X-API-Key format")

    goog_token: Optional[str] = None
    if goog_vals:
        raw = goog_vals[0]
        if has_crlf_or_nul(raw):
            raise CredentialError(400, "invalid_header", "forbidden control character in x-goog-api-key")
        goog_token = raw.strip()
        if not goog_token or any(c.isspace() for c in goog_token) or len(goog_token) > 255:
            raise CredentialError(400, "malformed_goog_api_key", "invalid x-goog-api-key format")

    present: List[Tuple[str, str]] = []
    if auth_token is not None:
        present.append(("authorization", auth_token))
    if key_token is not None:
        present.append(("x-api-key", key_token))
    if goog_token is not None:
        present.append(("x-goog-api-key", goog_token))

    if not present:
        return None, None
    canon_src, canon_tok = present[0]
    for _src, tok in present[1:]:
        if not hmac.compare_digest(canon_tok.encode("utf-8"), tok.encode("utf-8")):
            raise CredentialError(
                400,
                "conflicting_credentials",
                "Authorization, X-API-Key, and x-goog-api-key headers carry different credentials",
            )
    return canon_tok, canon_src


def verify_token_constant_time(token: Optional[str], allowed_sha256_hex: Sequence[str]) -> bool:
    """Verify token against all allowed SHA-256 hex digests without short-circuiting."""
    if not allowed_sha256_hex:
        return True
    if not token:
        return False
    presented = sha256_hex(token.encode("utf-8")).encode("ascii")
    matched = False
    for expected in allowed_sha256_hex:
        # Always iterate over every configured key slot (no early return)
        if hmac.compare_digest(presented, expected.encode("ascii")):
            matched = True
    return matched


def resolve_verified_ckpt_tenant(
    token: Optional[str],
    key_hash_to_tenant: Dict[str, str],
) -> Optional[str]:
    """
    Derive verified tenant identity exclusively from the router's own
    credential-hash -> tenant map using constant-time digest comparisons.
    NEVER trusts client-supplied X-Tenant-ID. Returns None (fail closed)
    when unauthenticated or unmapped.
    """
    if not token or not key_hash_to_tenant:
        return None
    presented = sha256_hex(token.encode("utf-8")).encode("ascii")
    matched_tenant: Optional[str] = None
    for expected_hash, tenant_id in key_hash_to_tenant.items():
        if hmac.compare_digest(presented, expected_hash.lower().encode("ascii")):
            matched_tenant = tenant_id
    return matched_tenant


# ============================================================================
# Transfer-vs-Recompute & Disaggregation Economics Calculator
# ============================================================================

@dataclass(frozen=True)
class EconomicsInput:
    prefix_tokens: int
    link_bandwidth_mbps: float
    rtt_handshake_ms: float
    serdes_ms: float
    target_prefill_tps: float
    kv_bytes: int = 0
    bytes_per_token: float = 0.0
    fixed_state_bytes: int = 0
    local_prefill_overhead_ms: float = 0.0
    transfer_win_margin: float = DEFAULT_TRANSFER_MARGIN
    state_complete: bool = True
    kv_layout_compatible: bool = True
    replica_has_warm_prefix: bool = False


@dataclass(frozen=True)
class EconomicsResult:
    decision: str  # "TRANSFER" | "RECOMPUTE_LOCAL" | "INDEPENDENT_REPLICA"
    prefer_independent_replicas: bool
    can_break_even: bool
    can_break_even_with_margin: bool
    effective_total_bytes: int
    effective_bytes_per_token: float
    wire_transfer_ms: float
    total_transfer_ms: float
    local_recompute_ms: float
    time_saved_ms: float
    transfer_speedup_ratio: float
    breakeven_prefix_tokens: float
    margin_breakeven_tokens: float
    reason: str


def evaluate_transfer_economics(inp: EconomicsInput) -> EconomicsResult:
    """
    Analytical transfer-vs-recompute calculator matching
    tripi_ckpt_transfer_eval_economics() in csrc/tripi_ckpt_transfer.c.
    """
    if inp.prefix_tokens <= 0:
        raise ValueError("prefix_tokens must be > 0")
    if not math.isfinite(inp.link_bandwidth_mbps) or inp.link_bandwidth_mbps <= 0.0:
        raise ValueError("link_bandwidth_mbps must be finite and > 0")
    if not math.isfinite(inp.target_prefill_tps) or inp.target_prefill_tps <= 0.0:
        raise ValueError("target_prefill_tps must be finite and > 0")
    if inp.rtt_handshake_ms < 0.0 or inp.serdes_ms < 0.0 or inp.local_prefill_overhead_ms < 0.0:
        raise ValueError("latencies must be >= 0")
    margin = inp.transfer_win_margin if inp.transfer_win_margin > 0.0 else DEFAULT_TRANSFER_MARGIN
    if not (0.0 <= margin < 0.95):
        raise ValueError("transfer_win_margin must be in [0, 0.95)")

    if inp.kv_bytes > 0:
        total_bytes = int(inp.kv_bytes)
        if inp.bytes_per_token > 0.0:
            bpt = float(inp.bytes_per_token)
        else:
            var_bytes = max(0, total_bytes - inp.fixed_state_bytes) if total_bytes > inp.fixed_state_bytes else total_bytes
            bpt = var_bytes / float(inp.prefix_tokens)
    elif inp.bytes_per_token > 0.0:
        bpt = float(inp.bytes_per_token)
        total_bytes = int(round(bpt * inp.prefix_tokens + inp.fixed_state_bytes))
    else:
        raise ValueError("either kv_bytes or bytes_per_token must be > 0")

    bytes_per_ms = inp.link_bandwidth_mbps * 1000.0  # MB/s (10^6 B/s) -> B/ms
    wire_ms = total_bytes / bytes_per_ms
    fixed_wire_ms = inp.fixed_state_bytes / bytes_per_ms
    total_xfer_ms = inp.rtt_handshake_ms + inp.serdes_ms + wire_ms
    recompute_ms = inp.local_prefill_overhead_ms + (1000.0 * inp.prefix_tokens) / inp.target_prefill_tps

    c_recomp = 1000.0 / inp.target_prefill_tps
    c_xfer = bpt / bytes_per_ms
    fixed_xfer_ms = inp.rtt_handshake_ms + inp.serdes_ms + fixed_wire_ms

    if c_recomp > c_xfer:
        can_be = True
        num = fixed_xfer_ms - inp.local_prefill_overhead_ms
        be_tok = (num / (c_recomp - c_xfer)) if num > 0.0 else 0.0
    else:
        can_be = False
        be_tok = 0.0

    eff_recomp_m = (1.0 - margin) * c_recomp
    if eff_recomp_m > c_xfer:
        can_be_m = True
        num_m = fixed_xfer_ms - (1.0 - margin) * inp.local_prefill_overhead_ms
        be_tok_m = (num_m / (eff_recomp_m - c_xfer)) if num_m > 0.0 else 0.0
    else:
        can_be_m = False
        be_tok_m = 0.0

    if inp.replica_has_warm_prefix:
        decision = "INDEPENDENT_REPLICA"
        reason = "warm_replica_locality"
    elif not inp.state_complete:
        decision = "RECOMPUTE_LOCAL"
        reason = "incomplete_state_transfer_disabled"
    elif not inp.kv_layout_compatible:
        decision = "RECOMPUTE_LOCAL"
        reason = "kv_layout_incompatible"
    elif not can_be or not can_be_m:
        decision = "INDEPENDENT_REPLICA"
        reason = "link_slower_than_prefill_use_independent_replicas"
    elif total_xfer_ms <= recompute_ms * (1.0 - margin):
        decision = "TRANSFER"
        reason = "transfer_wins_above_breakeven"
    else:
        decision = "RECOMPUTE_LOCAL"
        reason = "below_breakeven_recompute_local"

    return EconomicsResult(
        decision=decision,
        prefer_independent_replicas=(decision != "TRANSFER"),
        can_break_even=can_be,
        can_break_even_with_margin=can_be_m,
        effective_total_bytes=total_bytes,
        effective_bytes_per_token=bpt,
        wire_transfer_ms=wire_ms,
        total_transfer_ms=total_xfer_ms,
        local_recompute_ms=recompute_ms,
        time_saved_ms=recompute_ms - total_xfer_ms,
        transfer_speedup_ratio=(recompute_ms / total_xfer_ms) if total_xfer_ms > 0.0 else 0.0,
        breakeven_prefix_tokens=be_tok,
        margin_breakeven_tokens=be_tok_m,
        reason=reason,
    )


# Documented single-board CIX P1 reference profiles from bench/scoreboard.json.
# Used strictly as analytical inputs; multi-board execution status remains PENDING.
DOCUMENTED_CIX_P1_PROFILES: List[Dict[str, Any]] = [
    {
        "profile_id": "gemma4-fast-accel-plain",
        "source": "bench/scoreboard.json (single-board CIX P1 baseline)",
        "kv_codec": "f16",
        "bytes_per_token": 10035.0,  # ~19.12 MiB @ tmax=2048
        "fixed_state_bytes": 0,
        "prefill_tps": 656.45,
        "decode_tps": 27.52,
        "fixed_graph_note": "TNPU fixed KV ring locks cross-board layout; prefer independent replicas.",
        "state_complete": True,
        "kv_layout_compatible": False,  # Static compiled TNPU ring
    },
    {
        "profile_id": "qwen3-30b-a3b-cpu-plain",
        "source": "bench/scoreboard.json (single-board CIX P1 baseline)",
        "kv_codec": "q8_0",
        "bytes_per_token": 52224.0,  # 51.0 KiB/tok (102.0 MiB @ tmax=2048)
        "fixed_state_bytes": 0,
        "prefill_tps": 71.78,
        "decode_tps": 17.45,
        "fixed_graph_note": "Dynamic CPU Q8_0 KV; transferable when state_complete=true.",
        "state_complete": True,
        "kv_layout_compatible": True,
    },
    {
        "profile_id": "smolswarm-9b-accel-plain",
        "source": "bench/scoreboard.json (single-board CIX P1 baseline)",
        "kv_codec": "q8_0",
        "bytes_per_token": 17408.0,  # 17.0 KiB/tok (34.0 MiB @ tmax=2048)
        "fixed_state_bytes": 2 * 1024 * 1024,  # GDN recurrent state snapshot estimate
        "prefill_tps": 45.97,
        "decode_tps": 8.89,
        "fixed_graph_note": "Hybrid GDN+Attn: requires complete recurrent state snapshot.",
        "state_complete": True,
        "kv_layout_compatible": True,
    },
    {
        "profile_id": "qwen3.8-27b-accel-plain",
        "source": "bench/scoreboard.json (single-board CIX P1 baseline)",
        "kv_codec": "f16",
        "bytes_per_token": 65536.0,  # 64.0 KiB/tok (128.0 MiB @ tmax=2048)
        "fixed_state_bytes": 4 * 1024 * 1024,  # GDN recurrent state snapshot estimate
        "prefill_tps": 17.14,
        "decode_tps": 2.52,
        "fixed_graph_note": "Slow prefill + large KV: checkpoint transfer wins strongly at long contexts.",
        "state_complete": True,
        "kv_layout_compatible": True,
    },
    {
        "profile_id": "supermuse-glimmer-1.5-accel-plain",
        "source": "bench/scoreboard.json (single-board CIX P1 baseline)",
        "kv_codec": "q8_0",
        "bytes_per_token": 28288.0,  # ~27.625 KiB/tok (55.25 MiB @ tmax=2048)
        "fixed_state_bytes": 0,
        "prefill_tps": 14.20,
        "decode_tps": 2.38,
        "fixed_graph_note": "Dynamic Q8_0 KV; checkpoint transfer wins at medium/long cold prefixes.",
        "state_complete": True,
        "kv_layout_compatible": True,
    },
    {
        "profile_id": "high-prefill-f16-stress",
        "source": "analytical stress boundary (dense F16 KV @ 600 tok/s)",
        "kv_codec": "f16",
        "bytes_per_token": 262144.0,  # 256 KiB/tok dense F16 KV
        "fixed_state_bytes": 0,
        "prefill_tps": 600.0,
        "decode_tps": 30.0,
        "fixed_graph_note": "Demonstrates 1 Gbps asymptotic loss -> INDEPENDENT_REPLICA.",
        "state_complete": True,
        "kv_layout_compatible": True,
    },
]

CIX_P1_LINK_PROFILES: List[Dict[str, Any]] = [
    {"label": "1 Gbps Ethernet", "line_gbps": 1.0, "effective_mbps": 112.0, "rtt_handshake_ms": 1.2, "serdes_ms": 18.0},
    {"label": "2.5 Gbps Ethernet", "line_gbps": 2.5, "effective_mbps": 280.0, "rtt_handshake_ms": 0.9, "serdes_ms": 15.0},
    {"label": "10 Gbps Ethernet", "line_gbps": 10.0, "effective_mbps": 1125.0, "rtt_handshake_ms": 0.5, "serdes_ms": 12.0},
]


def build_economics_probe_report(
    prefix_lengths: Sequence[int] = (512, 2048, 8192, 32768),
    margin: float = DEFAULT_TRANSFER_MARGIN,
) -> Dict[str, Any]:
    """
    Generate analytical transfer-vs-recompute, prefill/decode disaggregation,
    and pipeline-partitioning crossover curves for 1/2.5/10 Gbps Ethernet.
    """
    curves: List[Dict[str, Any]] = []
    for prof in DOCUMENTED_CIX_P1_PROFILES:
        link_rows: List[Dict[str, Any]] = []
        for link in CIX_P1_LINK_PROFILES:
            points: List[Dict[str, Any]] = []
            sample_be = 0.0
            sample_be_m = 0.0
            can_be = False
            can_be_m = False
            for n_tok in prefix_lengths:
                res = evaluate_transfer_economics(
                    EconomicsInput(
                        prefix_tokens=n_tok,
                        bytes_per_token=prof["bytes_per_token"],
                        fixed_state_bytes=prof["fixed_state_bytes"],
                        link_bandwidth_mbps=link["effective_mbps"],
                        rtt_handshake_ms=link["rtt_handshake_ms"],
                        serdes_ms=link["serdes_ms"],
                        target_prefill_tps=prof["prefill_tps"],
                        transfer_win_margin=margin,
                        state_complete=prof["state_complete"],
                        kv_layout_compatible=prof["kv_layout_compatible"],
                        replica_has_warm_prefix=False,
                    )
                )
                sample_be = res.breakeven_prefix_tokens
                sample_be_m = res.margin_breakeven_tokens
                can_be = res.can_break_even
                can_be_m = res.can_break_even_with_margin
                # Disaggregation penalty: mandatory KV transfer stall on EVERY request
                # expressed as equivalent decode tokens lost at single-stream decode_tps.
                decode_tps = float(prof["decode_tps"])
                disagg_stall_ms = res.total_transfer_ms
                disagg_equiv_decode_toks = (disagg_stall_ms / 1000.0) * decode_tps
                # Disaggregation becomes attractive only when transfer stall is <= 20%
                # of prefill time AND link can beat local prefill AND layout is transferable.
                disagg_viable = (
                    prof["state_complete"]
                    and prof["kv_layout_compatible"]
                    and res.can_break_even_with_margin
                    and (disagg_stall_ms <= 0.25 * res.local_recompute_ms)
                )
                points.append({
                    "prefix_tokens": n_tok,
                    "kv_mib": round(res.effective_total_bytes / (1024.0 * 1024.0), 2),
                    "wire_ms": round(res.wire_transfer_ms, 2),
                    "transfer_ms": round(res.total_transfer_ms, 2),
                    "recompute_ms": round(res.local_recompute_ms, 2),
                    "speedup_ratio": round(res.transfer_speedup_ratio, 2),
                    "decision": res.decision,
                    "reason": res.reason,
                    "disagg_stall_ms": round(disagg_stall_ms, 2),
                    "disagg_equiv_decode_tokens": round(disagg_equiv_decode_toks, 1),
                    "disagg_viable_under_high_concurrency": disagg_viable,
                })

            # 2-stage pipeline partitioning analytical hop penalty per token:
            # 2 inter-board boundary hops (fwd stage0->1, stage1->0 logits/token) per decode step
            # assuming 4096-dim BF16 hidden vector (8 KiB) + RTT per hop.
            pipe_2stage_hop_ms = 2.0 * (link["rtt_handshake_ms"] + (8192.0 / (link["effective_mbps"] * 1000.0)))
            base_itl_ms = 1000.0 / float(prof["decode_tps"])
            pipe_overhead_pct = (pipe_2stage_hop_ms / base_itl_ms) * 100.0

            link_rows.append({
                "link": link["label"],
                "line_gbps": link["line_gbps"],
                "effective_mbps": link["effective_mbps"],
                "rtt_handshake_ms": link["rtt_handshake_ms"],
                "serdes_ms": link["serdes_ms"],
                "can_break_even": can_be,
                "can_break_even_with_margin": can_be_m,
                "breakeven_prefix_tokens": round(sample_be, 1),
                "margin_breakeven_tokens": round(sample_be_m, 1),
                "pipeline_2stage_hop_ms_per_tok": round(pipe_2stage_hop_ms, 3),
                "pipeline_2stage_b1_overhead_pct": round(pipe_overhead_pct, 2),
                "points": points,
            })

        curves.append({
            "profile_id": prof["profile_id"],
            "source": prof["source"],
            "kv_codec": prof["kv_codec"],
            "bytes_per_token": prof["bytes_per_token"],
            "fixed_state_bytes": prof["fixed_state_bytes"],
            "prefill_tps": prof["prefill_tps"],
            "decode_tps": prof["decode_tps"],
            "kv_layout_compatible": prof["kv_layout_compatible"],
            "fixed_graph_note": prof["fixed_graph_note"],
            "links": link_rows,
        })

    return {
        "schema": "tripi.x5.economics_probe.v1",
        "measurement_type": "analytical_model_only",
        "multi_board_hardware_gate": "PENDING",
        "disclaimer": (
            "Analytical crossover curves parameterized by documented single-board "
            "CIX P1 baselines in bench/scoreboard.json. Zero live multi-board "
            "hardware measurements are fabricated."
        ),
        "transfer_win_margin": margin,
        "link_speeds_gbps": [1.0, 2.5, 10.0],
        "curves": curves,
    }


def format_economics_report_text(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("=== TriPi X5 Multi-Board Transfer, Disaggregation & Pipeline Economics Probe ===")
    lines.append(f"Measurement Type         : {report['measurement_type']}")
    lines.append(f"Multi-Board Hardware Gate: {report['multi_board_hardware_gate']}")
    lines.append(f"Transfer Win Margin      : {report['transfer_win_margin'] * 100.0:.0f}%")
    lines.append(f"Note: {report['disclaimer']}")
    lines.append("")

    for curve in report["curves"]:
        lines.append(
            f"Model Profile: {curve['profile_id']} "
            f"(pp={curve['prefill_tps']:.2f} tok/s, tg={curve['decode_tps']:.2f} tok/s, "
            f"kv={curve['bytes_per_token'] / 1024.0:.1f} KiB/tok {curve['kv_codec']}, "
            f"fixed={curve['fixed_state_bytes'] / (1024.0 * 1024.0):.1f} MiB)"
        )
        lines.append(f"  Note: {curve['fixed_graph_note']}")
        lines.append(
            f"  {'Link':<18} {'BreakEven(tok)':>14} {'N=512':>19} {'N=2048':>19} "
            f"{'N=8192':>19} {'Disagg@2K':>12} {'Pipe2H/tok':>11}"
        )
        for lr in curve["links"]:
            if not curve["kv_layout_compatible"]:
                be_str = "DISABLED"
            elif lr["can_break_even_with_margin"]:
                be_val = max(1, int(math.ceil(lr["margin_breakeven_tokens"])))
                be_str = f"{be_val}"
            else:
                be_str = "NEVER"
            by_n = {p["prefix_tokens"]: p for p in lr["points"]}

            def fmt_pt(n: int) -> str:
                p = by_n.get(n)
                if not p:
                    return "-"
                tag = {"TRANSFER": "XFER", "RECOMPUTE_LOCAL": "RECOMP", "INDEPENDENT_REPLICA": "REPLICA"}[p["decision"]]
                return f"{tag}({p['transfer_ms']:.0f}/{p['recompute_ms']:.0f}ms)"

            p2k = by_n.get(2048)
            disagg_str = (
                f"{'OK' if p2k['disagg_viable_under_high_concurrency'] else 'NO'}({p2k['disagg_stall_ms']:.0f}ms)"
                if p2k
                else "-"
            )
            lines.append(
                f"  {lr['link']:<18} {be_str:>14} {fmt_pt(512):>19} {fmt_pt(2048):>19} "
                f"{fmt_pt(8192):>19} {disagg_str:>12} {lr['pipeline_2stage_hop_ms_per_tok']:>8.2f}ms"
            )
        lines.append("")
    lines.append("Policy summary: prefer INDEPENDENT_REPLICA whenever transfer loses, prefix is warm, or state is incomplete/fixed-graph.")
    return "\n".join(lines)


# ============================================================================
# Replica Pool, Consistent Hashing, Health Prober & Circuit Breaker
# ============================================================================

@dataclass
class ReplicaConfig:
    replica_id: str
    url: str
    models: Set[str] = field(default_factory=set)  # Empty = serves any model
    max_inflight: int = 4
    weight: int = 100

    def __post_init__(self) -> None:
        if not SAFE_ID_RE.match(self.replica_id):
            raise ValueError(f"invalid replica_id: {self.replica_id!r}")
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid replica url: {self.url!r}")
        if self.max_inflight <= 0:
            raise ValueError("max_inflight must be > 0")
        if self.weight <= 0:
            raise ValueError("weight must be > 0")

    @property
    def scheme(self) -> str:
        return urllib.parse.urlparse(self.url).scheme

    @property
    def host(self) -> str:
        return urllib.parse.urlparse(self.url).hostname or "127.0.0.1"

    @property
    def port(self) -> int:
        parsed = urllib.parse.urlparse(self.url)
        if parsed.port is not None:
            return parsed.port
        return 443 if parsed.scheme == "https" else 80

    @property
    def base_path(self) -> str:
        return urllib.parse.urlparse(self.url).path.rstrip("/")


@dataclass
class ReplicaState:
    config: ReplicaConfig
    healthy: bool = True
    ready: bool = True
    circuit_state: str = "CLOSED"  # CLOSED | OPEN | HALF_OPEN
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    backoff_s: float = 1.0
    next_probe_mono: float = 0.0
    circuit_open_until_mono: float = 0.0
    inflight: int = 0
    total_requests: int = 0
    total_errors: int = 0
    total_503_capped: int = 0
    last_health_status: int = 0
    last_ready_status: int = 0
    last_error: str = ""

    def serves_model(self, model: Optional[str]) -> bool:
        if not model or not self.config.models:
            return True
        return model in self.config.models

    def is_routable(self) -> bool:
        return self.healthy and self.ready and self.circuit_state != "OPEN"


class ConsistentHashRing:
    """Immutable deterministic SHA-256 consistent-hash ring with virtual nodes."""

    def __init__(self, replicas: Sequence[ReplicaState]) -> None:
        ring: List[Tuple[int, str]] = []
        by_id: Dict[str, ReplicaState] = {}
        for r in replicas:
            vnodes = max(1, min(r.config.weight, 256))
            rid = r.config.replica_id
            by_id[rid] = r
            for i in range(vnodes):
                h = hashlib.sha256(f"{rid}#vn{i}".encode("utf-8")).digest()
                ring.append((int.from_bytes(h[:8], "big"), rid))
        ring.sort(key=lambda item: (item[0], item[1]))
        self._keys: Tuple[int, ...] = tuple(k for k, _ in ring)
        self._ids: Tuple[str, ...] = tuple(rid for _, rid in ring)
        self._n_replicas: int = len(by_id)
        self._by_id: Dict[str, ReplicaState] = by_id

    def rank_ids(self, routing_key: str) -> List[str]:
        """Return replica IDs in deterministic consistent-hash order (lock-free)."""
        if not self._keys:
            return []
        digest = hashlib.sha256(routing_key.encode("utf-8")).digest()
        pos = int.from_bytes(digest[:8], "big")
        idx = bisect.bisect_left(self._keys, pos)
        seen: Set[str] = set()
        ordered: List[str] = []
        n = len(self._keys)
        target = self._n_replicas
        for off in range(n):
            rid = self._ids[(idx + off) % n]
            if rid not in seen:
                seen.add(rid)
                ordered.append(rid)
                if len(ordered) == target:
                    break
        return ordered

    def rank(self, routing_key: str) -> List[ReplicaState]:
        return [self._by_id[rid] for rid in self.rank_ids(routing_key)]


@dataclass
class RouterConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    replicas: List[ReplicaConfig] = field(default_factory=list)
    allowed_key_hashes: List[str] = field(default_factory=list)
    key_hash_to_tenant: Dict[str, str] = field(default_factory=dict)
    upstream_api_key: Optional[str] = None
    probe_interval_s: float = 2.0
    probe_timeout_s: float = 1.0
    max_backoff_s: float = 30.0
    circuit_failure_threshold: int = 2
    circuit_open_s: float = 5.0
    max_retries: int = 2
    connect_timeout_s: float = 2.0
    request_timeout_s: float = 60.0
    client_read_timeout_s: float = DEFAULT_CLIENT_READ_TIMEOUT_S
    max_concurrent_connections: int = DEFAULT_MAX_CONCURRENT_CONNECTIONS
    max_chunk_trailer_lines: int = DEFAULT_MAX_CHUNK_TRAILER_LINES
    max_chunk_trailer_bytes: int = DEFAULT_MAX_CHUNK_TRAILER_BYTES
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    max_ckpt_body_bytes: int = DEFAULT_MAX_CKPT_BODY_BYTES
    initial_probe: bool = True
    # Phase 5B (X5): Opt-in live cross-replica HTTP checkpoint migration
    enable_ckpt_transfer: bool = False
    ckpt_peer_secret: Optional[str] = None
    ckpt_peer_id: str = "tripi-router"
    ckpt_link_bandwidth_mbps: float = 280.0
    ckpt_rtt_handshake_ms: float = 0.9
    ckpt_serdes_ms: float = 15.0
    ckpt_target_prefill_tps: float = 45.97
    ckpt_bytes_per_token: float = 52224.0
    ckpt_fixed_state_bytes: int = 0
    ckpt_transfer_win_margin: float = DEFAULT_TRANSFER_MARGIN
    ckpt_transfer_timeout_s: float = 10.0
    ckpt_encoding: str = "json"  # "json" | "binary"
    ckpt_state_complete: bool = True
    ckpt_kv_layout_compatible: bool = True

    def __post_init__(self) -> None:
        if self.max_concurrent_connections < 1:
            raise ValueError("max_concurrent_connections must be >= 1")
        if not math.isfinite(self.client_read_timeout_s) or self.client_read_timeout_s <= 0.0:
            raise ValueError("client_read_timeout_s must be finite and > 0")
        if self.max_chunk_trailer_lines < 0:
            raise ValueError("max_chunk_trailer_lines must be >= 0")
        if self.max_chunk_trailer_bytes < 0:
            raise ValueError("max_chunk_trailer_bytes must be >= 0")
        if self.max_body_bytes < 1024:
            raise ValueError("max_body_bytes must be >= 1024")
        if self.max_ckpt_body_bytes < 1024:
            raise ValueError("max_ckpt_body_bytes must be >= 1024")
        norm_map: Dict[str, str] = {}
        for khash, tid in self.key_hash_to_tenant.items():
            kh = str(khash).strip().lower()
            tv = str(tid).strip()
            if not HEX64_RE.match(kh):
                raise ValueError(f"invalid SHA-256 key hash in key_hash_to_tenant: {khash!r}")
            if not SAFE_ID_RE.match(tv):
                raise ValueError(f"invalid tenant_id in key_hash_to_tenant: {tid!r}")
            norm_map[kh] = tv
        self.key_hash_to_tenant = norm_map
        if self.ckpt_encoding not in ("json", "binary"):
            raise ValueError(f"ckpt_encoding must be 'json' or 'binary', got {self.ckpt_encoding!r}")
        if self.enable_ckpt_transfer:
            if not self.ckpt_peer_secret or len(self.ckpt_peer_secret.encode("utf-8")) < 16:
                raise ValueError("enable_ckpt_transfer requires ckpt_peer_secret >= 16 bytes")
            if not SAFE_ID_RE.match(self.ckpt_peer_id):
                raise ValueError(f"invalid ckpt_peer_id: {self.ckpt_peer_id!r}")
            if self.ckpt_transfer_timeout_s <= 0.0:
                raise ValueError("ckpt_transfer_timeout_s must be > 0")


# ============================================================================
# Live Cross-Replica Checkpoint Transfer (Phase 5B / X5)
# ============================================================================

CKPT_EXPORT_PATH = "/v1/internal/checkpoints/export"
CKPT_IMPORT_PATH = "/v1/internal/checkpoints/import"
CKPT_MAGIC = b"TCXT0001"


def sign_ckpt_export_request(
    peer_secret: bytes,
    requester_peer_id: str,
    model: str,
    tenant_id: str,
    prefix_digest: str,
    handle: str,
    timestamp_ms: int,
) -> str:
    """
    Compute canonical HMAC-SHA256 matching tripi_ckpt_transfer_sign_export_req()
    in csrc/tripi_ckpt_transfer.c bit-for-bit.
    """
    msg = (
        f"tripi.ckpt.export_req.v1|{requester_peer_id}|{model}|"
        f"{tenant_id}|{prefix_digest}|{handle}|{timestamp_ms}"
    ).encode("utf-8")
    return hmac.new(peer_secret, msg, hashlib.sha256).hexdigest()


def sign_ckpt_transfer_header_hmac(
    peer_secret: bytes,
    source_peer_id: str,
    dest_peer_id: str,
    manifest_hmac: str,
    payload_sha256: str,
    timestamp_ms: int,
) -> str:
    """Compute canonical router->destination transfer HMAC header tag."""
    msg = (
        f"tripi.ckpt.xfer_hdr.v1|{source_peer_id}|{dest_peer_id}|"
        f"{manifest_hmac}|{payload_sha256}|{timestamp_ms}"
    ).encode("utf-8")
    return hmac.new(peer_secret, msg, hashlib.sha256).hexdigest()


def derive_ckpt_page_id(tenant_id: str, handle: str = "", prefix_digest: str = "") -> int:
    """
    Derive deterministic per-checkpoint page_id matching
    tripi_ckpt_transfer_derive_page_id() in csrc/tripi_ckpt_transfer.c bit-for-bit.
    """
    h = hashlib.sha256()
    h.update(b"tripi.ckpt.page_id.v1\x00")
    tid_b = (tenant_id or "default").encode("utf-8")[:64]
    h.update(struct.pack("<I", len(tid_b)) + tid_b)
    if handle:
        kb = handle.encode("utf-8")[:65]
        h.update(b"h" + struct.pack("<I", len(kb)) + kb)
    elif prefix_digest:
        kb = prefix_digest.encode("utf-8")[:129]
        h.update(b"p" + struct.pack("<I", len(kb)) + kb)
    else:
        h.update(b"d" + struct.pack("<I", 0))
    val = struct.unpack("<Q", h.digest()[:8])[0] & 0x001FFFFFFFFFFFFF
    return val if val != 0 else 1


@dataclass
class CheckpointMigrationOutcome:
    status: str  # "transferred" | "skipped_economics" | "fallback_recompute" | "not_needed"
    source_replica_id: str = ""
    dest_replica_id: str = ""
    state_format: str = ""
    payload_bytes: int = 0
    generation: int = 0
    elapsed_ms: float = 0.0
    decision: str = ""
    reason: str = ""
    effective_handle: str = ""


class CheckpointOversizeError(Exception):
    """Raised when a checkpoint export/import HTTP response exceeds max_ckpt_body_bytes."""


class CheckpointMigrator:
    """
    Executes live cross-replica HTTP checkpoint migration:
      1. Evaluates evaluate_transfer_economics() for the candidate prefix.
      2. If decision == "TRANSFER":
         a) POST /v1/internal/checkpoints/export on source_replica (with HMAC headers + body HMAC)
         b) Verifies TCXT0001 manifest + payload SHA-256 integrity
         c) POST /v1/internal/checkpoints/import on dest_replica (with HMAC headers + payload)
      3. On any export/import/validation/timeout error, fails safe to fallback_recompute
         so the user's inference request completes transparently on dest_replica.
    """

    def __init__(self, cfg: RouterConfig, logger: logging.Logger) -> None:
        self._cfg = cfg
        self._log = logger
        self._secret_bytes: bytes = (
            cfg.ckpt_peer_secret.encode("utf-8") if cfg.ckpt_peer_secret else b""
        )

    def _profile_for_model(self, model: Optional[str]) -> Tuple[float, int, float, bool, bool]:
        bpt = self._cfg.ckpt_bytes_per_token
        fixed_bytes = self._cfg.ckpt_fixed_state_bytes
        prefill_tps = self._cfg.ckpt_target_prefill_tps
        state_complete = self._cfg.ckpt_state_complete
        kv_compat = self._cfg.ckpt_kv_layout_compatible
        if model:
            for prof in DOCUMENTED_CIX_P1_PROFILES:
                if prof["profile_id"] == model:
                    return (
                        float(prof["bytes_per_token"]),
                        int(prof["fixed_state_bytes"]),
                        float(prof["prefill_tps"]),
                        bool(prof["state_complete"]),
                        bool(prof["kv_layout_compatible"]),
                    )
        return bpt, fixed_bytes, prefill_tps, state_complete, kv_compat

    def evaluate_for_request(
        self,
        model: Optional[str],
        prefix_tokens: int,
        kv_bytes: int = 0,
        replica_has_warm_prefix: bool = False,
    ) -> EconomicsResult:
        bpt, fixed_bytes, prefill_tps, state_complete, kv_compat = self._profile_for_model(model)
        return evaluate_transfer_economics(
            EconomicsInput(
                prefix_tokens=max(1, int(prefix_tokens)),
                kv_bytes=max(0, int(kv_bytes)),
                bytes_per_token=bpt,
                fixed_state_bytes=fixed_bytes,
                link_bandwidth_mbps=self._cfg.ckpt_link_bandwidth_mbps,
                rtt_handshake_ms=self._cfg.ckpt_rtt_handshake_ms,
                serdes_ms=self._cfg.ckpt_serdes_ms,
                target_prefill_tps=prefill_tps,
                transfer_win_margin=self._cfg.ckpt_transfer_win_margin,
                state_complete=state_complete,
                kv_layout_compatible=kv_compat,
                replica_has_warm_prefix=replica_has_warm_prefix,
            )
        )

    def _http_post_raw(
        self,
        replica: ReplicaConfig,
        path: str,
        body: bytes,
        headers: Dict[str, str],
    ) -> Tuple[int, Dict[str, str], bytes]:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            timeout_s = self._cfg.ckpt_transfer_timeout_s
            if replica.scheme == "https":
                conn = http.client.HTTPSConnection(replica.host, replica.port, timeout=timeout_s)
            else:
                conn = http.client.HTTPConnection(replica.host, replica.port, timeout=timeout_s)
            full_path = replica.base_path + path
            req_hdrs = dict(headers)
            req_hdrs["Content-Length"] = str(len(body))
            req_hdrs["Connection"] = "close"
            conn.request("POST", full_path, body=body, headers=req_hdrs)
            resp = conn.getresponse()
            cap = self._cfg.max_ckpt_body_bytes
            raw = resp.read(cap + 1)
            if len(raw) > cap:
                raise CheckpointOversizeError(
                    f"checkpoint HTTP response exceeds max_ckpt_body_bytes ({cap})"
                )
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_hdrs, raw
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    @staticmethod
    def _parse_and_validate_export(
        raw_body: bytes,
    ) -> Tuple[Dict[str, Any], bytes, bool]:
        """
        Validate exported TCXT0001 response (either JSON envelope or binary frame).
        Returns (manifest_dict, raw_payload_bytes, is_binary_frame).
        """
        env_handle = ""
        if len(raw_body) >= 20 and raw_body[:8] == CKPT_MAGIC:
            mlen = struct.unpack("<I", raw_body[8:12])[0]
            plen = struct.unpack("<Q", raw_body[12:20])[0]
            if mlen == 0 or plen == 0 or 20 + mlen + plen != len(raw_body):
                raise ValueError("malformed binary TCXT0001 frame lengths")
            manifest = json.loads(raw_body[20 : 20 + mlen].decode("utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("binary export manifest must be a JSON object")
            payload = raw_body[20 + mlen :]
            is_bin = True
        else:
            obj = json.loads(raw_body.decode("utf-8"))
            if not isinstance(obj, dict) or not isinstance(obj.get("manifest"), dict):
                raise ValueError("export JSON missing manifest object")
            manifest = obj["manifest"]
            b64 = obj.get("payload_b64")
            if not isinstance(b64, str) or not b64:
                raise ValueError("export JSON missing payload_b64")
            payload = base64.b64decode(b64.encode("ascii"), validate=True)
            raw_eh = obj.get("handle")
            if raw_eh is not None:
                if not isinstance(raw_eh, str) or (raw_eh != "" and not CKPT_HANDLE_RE.match(raw_eh)):
                    raise ValueError("invalid handle in export JSON envelope")
                env_handle = raw_eh
            is_bin = False

        if manifest.get("magic") != "TCXT0001" or manifest.get("format_version") != 1:
            raise ValueError("unsupported checkpoint manifest magic/version")
        if manifest.get("state_complete") is not True:
            raise ValueError("exported checkpoint state_complete is not true")
        exp_sha = str(manifest.get("payload_sha256") or "")
        if not HEX64_RE.match(exp_sha):
            raise ValueError("malformed manifest payload_sha256")
        if not hmac.compare_digest(sha256_hex(payload), exp_sha):
            raise ValueError("exported payload SHA-256 mismatch")
        if not HEX64_RE.match(str(manifest.get("hmac_sha256") or "")):
            raise ValueError("missing or malformed manifest hmac_sha256")
        raw_gen = manifest.get("generation")
        if isinstance(raw_gen, bool) or not isinstance(raw_gen, int) or raw_gen < 1:
            raise ValueError("missing or invalid manifest generation")
        raw_mh = manifest.get("handle")
        if raw_mh is not None:
            if not isinstance(raw_mh, str) or (raw_mh != "" and not CKPT_HANDLE_RE.match(raw_mh)):
                raise ValueError("invalid handle in checkpoint manifest")
            if env_handle and raw_mh and env_handle != raw_mh:
                raise ValueError("export envelope handle conflicts with manifest handle")
        return manifest, payload, is_bin

    def migrate_checkpoint(
        self,
        source: ReplicaConfig,
        dest: ReplicaConfig,
        model: Optional[str],
        tenant: str,
        prefix_digest: str,
        prefix_tokens: int,
        req_id: str,
        auth_headers: Optional[Dict[str, str]] = None,
        kv_bytes: int = 0,
        handle: str = "",
    ) -> CheckpointMigrationOutcome:
        if not self._cfg.enable_ckpt_transfer or not self._secret_bytes:
            return CheckpointMigrationOutcome(status="not_needed", reason="disabled")
        if source.replica_id == dest.replica_id:
            return CheckpointMigrationOutcome(status="not_needed", reason="same_replica")

        econ = self.evaluate_for_request(
            model=model,
            prefix_tokens=prefix_tokens,
            kv_bytes=kv_bytes,
            replica_has_warm_prefix=False,
        )
        if econ.decision != "TRANSFER":
            return CheckpointMigrationOutcome(
                status="skipped_economics",
                source_replica_id=source.replica_id,
                dest_replica_id=dest.replica_id,
                decision=econ.decision,
                reason=econ.reason,
            )

        t0 = time.monotonic()
        ts_ms = int(time.time() * 1000)
        model_s = model or ""
        export_hmac = sign_ckpt_export_request(
            self._secret_bytes,
            self._cfg.ckpt_peer_id,
            model_s,
            tenant,
            prefix_digest,
            handle,
            ts_ms,
        )
        export_req_obj: Dict[str, Any] = {
            "model": model_s,
            "tenant_id": tenant,
            "prefix_digest": prefix_digest,
            "page_id": derive_ckpt_page_id(tenant, handle, prefix_digest),
            "requester_peer_id": self._cfg.ckpt_peer_id,
            "encoding": self._cfg.ckpt_encoding,
            "timestamp_ms": ts_ms,
            "request_hmac": export_hmac,
        }
        if handle:
            export_req_obj["handle"] = handle
        export_req_bytes = json.dumps(export_req_obj, separators=(",", ":")).encode("utf-8")

        base_hdrs: Dict[str, str] = {
            "X-Request-ID": req_id,
            "X-Tenant-ID": tenant,
            "X-TriPi-Ckpt-Peer": self._cfg.ckpt_peer_id,
            "X-TriPi-Ckpt-Timestamp": str(ts_ms),
        }
        if auth_headers:
            for k, v in auth_headers.items():
                if k.lower() in ("authorization", "x-api-key"):
                    base_hdrs[k] = v

        export_hdrs = dict(base_hdrs)
        export_hdrs["Content-Type"] = "application/json"
        export_hdrs["X-TriPi-Ckpt-HMAC"] = export_hmac

        # Step 1: POST /v1/internal/checkpoints/export on source replica
        try:
            exp_status, exp_rh, exp_raw = self._http_post_raw(
                source, CKPT_EXPORT_PATH, export_req_bytes, export_hdrs
            )
        except CheckpointOversizeError:
            elapsed = (time.monotonic() - t0) * 1000.0
            self._log.warning(
                "req_id=%s ckpt_migration=fallback stage=export src=%s dst=%s err=oversized_response",
                req_id, source.replica_id, dest.replica_id,
            )
            return CheckpointMigrationOutcome(
                status="fallback_recompute",
                source_replica_id=source.replica_id,
                dest_replica_id=dest.replica_id,
                elapsed_ms=elapsed,
                decision=econ.decision,
                reason="export_oversized_response",
            )
        except Exception as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            self._log.warning(
                "req_id=%s ckpt_migration=fallback stage=export src=%s dst=%s err=%s",
                req_id, source.replica_id, dest.replica_id, type(exc).__name__,
            )
            return CheckpointMigrationOutcome(
                status="fallback_recompute",
                source_replica_id=source.replica_id,
                dest_replica_id=dest.replica_id,
                elapsed_ms=elapsed,
                decision=econ.decision,
                reason=f"export_transport_{type(exc).__name__}",
            )

        if exp_status != 200:
            elapsed = (time.monotonic() - t0) * 1000.0
            self._log.warning(
                "req_id=%s ckpt_migration=fallback stage=export src=%s dst=%s http_status=%d",
                req_id, source.replica_id, dest.replica_id, exp_status,
            )
            return CheckpointMigrationOutcome(
                status="fallback_recompute",
                source_replica_id=source.replica_id,
                dest_replica_id=dest.replica_id,
                elapsed_ms=elapsed,
                decision=econ.decision,
                reason=f"export_http_{exp_status}",
            )

        # Step 2: Validate TCXT0001 manifest + payload digest before touching destination
        try:
            manifest, payload_bytes, is_bin = self._parse_and_validate_export(exp_raw)
        except Exception as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            self._log.warning(
                "req_id=%s ckpt_migration=fallback stage=validate src=%s dst=%s err=%s",
                req_id, source.replica_id, dest.replica_id, str(exc)[:120],
            )
            return CheckpointMigrationOutcome(
                status="fallback_recompute",
                source_replica_id=source.replica_id,
                dest_replica_id=dest.replica_id,
                elapsed_ms=elapsed,
                decision=econ.decision,
                reason="export_invalid_payload",
            )

        state_fmt = str(manifest.get("state_format") or "raw_kv_v1")
        generation = int(manifest["generation"])
        manifest_hmac = str(manifest["hmac_sha256"])
        payload_sha = str(manifest["payload_sha256"])
        exp_handle = str(manifest.get("handle") or "").strip()
        if not exp_handle:
            hdr_h = (exp_rh.get("x-tripi-ckpt-handle") or "").strip()
            if hdr_h and CKPT_HANDLE_RE.match(hdr_h):
                exp_handle = hdr_h
        if not exp_handle and handle and CKPT_HANDLE_RE.match(handle):
            exp_handle = handle
        xfer_hdr_hmac = sign_ckpt_transfer_header_hmac(
            self._secret_bytes,
            source.replica_id,
            dest.replica_id,
            manifest_hmac,
            payload_sha,
            ts_ms,
        )

        # Step 3: POST /v1/internal/checkpoints/import on destination replica
        import_hdrs = dict(base_hdrs)
        import_hdrs["Content-Type"] = "application/octet-stream" if is_bin else "application/json"
        import_hdrs["X-TriPi-Ckpt-Magic"] = "TCXT0001"
        import_hdrs["X-TriPi-Ckpt-Source-Peer"] = source.replica_id
        import_hdrs["X-TriPi-Ckpt-Format"] = state_fmt
        import_hdrs["X-TriPi-Ckpt-Generation"] = str(generation)
        import_hdrs["X-TriPi-Ckpt-HMAC"] = manifest_hmac
        import_hdrs["X-TriPi-Ckpt-Transfer-HMAC"] = xfer_hdr_hmac
        if exp_handle:
            import_hdrs["X-TriPi-Ckpt-Handle"] = exp_handle

        try:
            imp_status, imp_rh, imp_raw = self._http_post_raw(
                dest, CKPT_IMPORT_PATH, exp_raw, import_hdrs
            )
        except CheckpointOversizeError:
            elapsed = (time.monotonic() - t0) * 1000.0
            self._log.warning(
                "req_id=%s ckpt_migration=fallback stage=import src=%s dst=%s err=oversized_response",
                req_id, source.replica_id, dest.replica_id,
            )
            return CheckpointMigrationOutcome(
                status="fallback_recompute",
                source_replica_id=source.replica_id,
                dest_replica_id=dest.replica_id,
                state_format=state_fmt,
                payload_bytes=len(payload_bytes),
                generation=generation,
                elapsed_ms=elapsed,
                decision=econ.decision,
                reason="import_oversized_response",
            )
        except Exception as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            self._log.warning(
                "req_id=%s ckpt_migration=fallback stage=import src=%s dst=%s err=%s",
                req_id, source.replica_id, dest.replica_id, type(exc).__name__,
            )
            return CheckpointMigrationOutcome(
                status="fallback_recompute",
                source_replica_id=source.replica_id,
                dest_replica_id=dest.replica_id,
                state_format=state_fmt,
                payload_bytes=len(payload_bytes),
                generation=generation,
                elapsed_ms=elapsed,
                decision=econ.decision,
                reason=f"import_transport_{type(exc).__name__}",
            )

        elapsed = (time.monotonic() - t0) * 1000.0
        if imp_status != 200:
            self._log.warning(
                "req_id=%s ckpt_migration=fallback stage=import src=%s dst=%s http_status=%d",
                req_id, source.replica_id, dest.replica_id, imp_status,
            )
            return CheckpointMigrationOutcome(
                status="fallback_recompute",
                source_replica_id=source.replica_id,
                dest_replica_id=dest.replica_id,
                state_format=state_fmt,
                payload_bytes=len(payload_bytes),
                generation=generation,
                elapsed_ms=elapsed,
                decision=econ.decision,
                reason=f"import_http_{imp_status}",
            )

        effective_handle = ""
        if imp_raw:
            try:
                imp_obj = json.loads(imp_raw.decode("utf-8"))
                if isinstance(imp_obj, dict):
                    raw_h = imp_obj.get("page_handle") or imp_obj.get("handle") or ""
                    if isinstance(raw_h, str):
                        cand_h = raw_h.strip()
                        if cand_h and CKPT_HANDLE_RE.match(cand_h):
                            effective_handle = cand_h
            except Exception:
                pass
        if not effective_handle:
            imp_hdr_h = (imp_rh.get("x-tripi-ckpt-handle") or "").strip()
            if imp_hdr_h and CKPT_HANDLE_RE.match(imp_hdr_h):
                effective_handle = imp_hdr_h
        if not effective_handle:
            effective_handle = exp_handle

        self._log.info(
            "req_id=%s ckpt_migration=transferred src=%s dst=%s fmt=%s gen=%d bytes=%d handle=%s elapsed_ms=%.2f",
            req_id,
            source.replica_id,
            dest.replica_id,
            state_fmt,
            generation,
            len(payload_bytes),
            effective_handle or "-",
            elapsed,
        )
        return CheckpointMigrationOutcome(
            status="transferred",
            source_replica_id=source.replica_id,
            dest_replica_id=dest.replica_id,
            state_format=state_fmt,
            payload_bytes=len(payload_bytes),
            generation=generation,
            elapsed_ms=elapsed,
            decision=econ.decision,
            reason=econ.reason,
            effective_handle=effective_handle,
        )


class ReplicaPool:
    """Thread-safe replica registry, health/readiness prober, circuit breaker & admission guard."""

    def __init__(self, cfg: RouterConfig, logger: logging.Logger) -> None:
        self._cfg = cfg
        self._log = logger
        self._lock = threading.Lock()
        self._replicas: Dict[str, ReplicaState] = {}
        self._order: List[str] = []
        now = time.monotonic()
        for rc in cfg.replicas:
            if rc.replica_id in self._replicas:
                raise ValueError(f"duplicate replica_id: {rc.replica_id!r}")
            st = ReplicaState(
                config=rc,
                healthy=True,
                ready=True,
                backoff_s=cfg.probe_interval_s,
                next_probe_mono=now,
            )
            self._replicas[rc.replica_id] = st
            self._order.append(rc.replica_id)

        # Precompute immutable weighted consistent-hash ring OUTSIDE self._lock
        self._ring: ConsistentHashRing = ConsistentHashRing(
            [self._replicas[rid] for rid in self._order]
        )

        self._stop_event = threading.Event()
        self._probe_thread: Optional[threading.Thread] = None

        # Global router metrics
        self.pre_byte_retries: int = 0
        self.mid_stream_aborts: int = 0
        self.client_disconnects: int = 0
        self.auth_rejects: int = 0
        self.capacity_rejects: int = 0
        self.connection_rejects: int = 0

        # Phase 5B (X5): Warm prefix locality map & live checkpoint migration metrics
        self._warm_prefixes: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._warm_max_entries: int = 4096
        self.ckpt_transfers_attempted: int = 0
        self.ckpt_transfers_succeeded: int = 0
        self.ckpt_transfers_failed: int = 0
        self.ckpt_transfers_skipped_economics: int = 0
        self.ckpt_transfer_bytes: int = 0
        self.ckpt_transfer_total_ms: float = 0.0

    def start_prober(self) -> None:
        if self._cfg.initial_probe:
            self.probe_all_once()
        if self._probe_thread is not None:
            return
        self._stop_event.clear()
        self._probe_thread = threading.Thread(
            target=self._probe_loop,
            name="tripi-replica-prober",
            daemon=True,
        )
        self._probe_thread.start()

    def stop_prober(self) -> None:
        self._stop_event.set()
        t = self._probe_thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        self._probe_thread = None

    def _probe_http_endpoint(self, rc: ReplicaConfig, path: str) -> Tuple[int, str]:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            if rc.scheme == "https":
                conn = http.client.HTTPSConnection(
                    rc.host, rc.port, timeout=self._cfg.probe_timeout_s
                )
            else:
                conn = http.client.HTTPConnection(
                    rc.host, rc.port, timeout=self._cfg.probe_timeout_s
                )
            full_path = rc.base_path + path
            conn.request("GET", full_path, headers={"User-Agent": f"tripi-router/{ROUTER_VERSION}"})
            resp = conn.getresponse()
            _ = resp.read(4096)
            return resp.status, ""
        except Exception as exc:
            return 0, f"{type(exc).__name__}: {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def probe_replica(self, replica_id: str) -> bool:
        with self._lock:
            st = self._replicas.get(replica_id)
            if st is None:
                return False
            rc = st.config

        h_code, h_err = self._probe_http_endpoint(rc, "/health")
        r_code, r_err = (0, h_err)
        if h_code == 200:
            r_code, r_err = self._probe_http_endpoint(rc, "/ready")

        ok = (h_code == 200 and r_code == 200)
        now = time.monotonic()

        with self._lock:
            st = self._replicas[replica_id]
            st.last_health_status = h_code
            st.last_ready_status = r_code
            if ok:
                prev_state = st.circuit_state
                was_down = not (st.healthy and st.ready)
                st.healthy = True
                st.ready = True
                st.circuit_state = "CLOSED"
                st.consecutive_failures = 0
                st.consecutive_successes += 1
                st.backoff_s = self._cfg.probe_interval_s
                st.next_probe_mono = now + self._cfg.probe_interval_s
                st.circuit_open_until_mono = 0.0
                st.last_error = ""
                if was_down or prev_state != "CLOSED":
                    self._log.info("replica=%s recovered health=200 ready=200 circuit=CLOSED", replica_id)
            else:
                err_msg = r_err or h_err or f"health={h_code} ready={r_code}"
                self._apply_failure_locked(st, now, err_msg, immediate_open=False)
        return ok

    def _apply_failure_locked(
        self,
        st: ReplicaState,
        now: float,
        err_msg: str,
        immediate_open: bool,
    ) -> None:
        st.healthy = False
        st.ready = False
        st.consecutive_failures += 1
        st.consecutive_successes = 0
        st.total_errors += 1
        st.last_error = err_msg[:200]

        exp_shift = min(st.consecutive_failures - 1, 8)
        st.backoff_s = min(self._cfg.max_backoff_s, self._cfg.probe_interval_s * (2 ** exp_shift))
        st.next_probe_mono = now + st.backoff_s

        if immediate_open or st.consecutive_failures >= self._cfg.circuit_failure_threshold or st.circuit_state == "HALF_OPEN":
            st.circuit_state = "OPEN"
            open_shift = max(0, min(st.consecutive_failures - self._cfg.circuit_failure_threshold, 6))
            open_dur = min(self._cfg.max_backoff_s, self._cfg.circuit_open_s * (2 ** open_shift))
            st.circuit_open_until_mono = now + open_dur

        self._log.warning(
            "replica=%s unhealthy circuit=%s failures=%d backoff_s=%.2f err=%s",
            st.config.replica_id,
            st.circuit_state,
            st.consecutive_failures,
            st.backoff_s,
            st.last_error,
        )

    def probe_all_once(self) -> None:
        for rid in list(self._order):
            self.probe_replica(rid)

    def _probe_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.monotonic()
            due: List[str] = []
            next_wake = now + max(0.05, self._cfg.probe_interval_s)
            with self._lock:
                for rid in self._order:
                    st = self._replicas[rid]
                    if st.circuit_state == "OPEN" and now >= st.circuit_open_until_mono:
                        st.circuit_state = "HALF_OPEN"
                        due.append(rid)
                    elif now >= st.next_probe_mono:
                        due.append(rid)
                    else:
                        next_wake = min(next_wake, st.next_probe_mono)
            for rid in due:
                if self._stop_event.is_set():
                    break
                self.probe_replica(rid)
            wait_s = max(0.02, min(0.5, next_wake - time.monotonic()))
            self._stop_event.wait(timeout=wait_s)

    def record_request_failure(self, replica_id: str, err_msg: str, immediate_open: bool = True) -> None:
        now = time.monotonic()
        with self._lock:
            st = self._replicas.get(replica_id)
            if st is not None:
                self._apply_failure_locked(st, now, err_msg, immediate_open=immediate_open)

    def record_request_success(self, replica_id: str) -> None:
        with self._lock:
            st = self._replicas.get(replica_id)
            if st is not None and st.circuit_state == "HALF_OPEN":
                st.healthy = True
                st.ready = True
                st.circuit_state = "CLOSED"
                st.consecutive_failures = 0
                st.backoff_s = self._cfg.probe_interval_s

    def rebuild_ring(self) -> None:
        """Rebuild immutable consistent-hash ring snapshot OUTSIDE self._lock."""
        with self._lock:
            reps_snapshot = [self._replicas[rid] for rid in self._order]
        new_ring = ConsistentHashRing(reps_snapshot)
        with self._lock:
            self._ring = new_ring

    def select_and_acquire(
        self,
        model: Optional[str],
        tenant: str,
        prefix_digest: str,
        excluded_ids: Set[str],
    ) -> Tuple[Optional[ReplicaConfig], int, str]:
        """
        Atomically pick the highest-ranked healthy model-matching replica under its
        max_inflight cap and reserve one in-flight slot.
        Consistent-hash ranking runs lock-free against the precomputed ring snapshot.
        """
        ring = self._ring
        routing_key = f"{model or '*'}|{tenant}|{prefix_digest}"
        ranked_ids = ring.rank_ids(routing_key)

        now = time.monotonic()
        with self._lock:
            model_reps = [
                self._replicas[rid]
                for rid in self._order
                if self._replicas[rid].serves_model(model)
            ]
            if model and not model_reps:
                return None, 404, f"model '{model}' is not served by any configured replica"

            allowed_ids: Set[str] = {
                r.config.replica_id
                for r in model_reps
                if r.config.replica_id not in excluded_ids and r.is_routable()
            }
            if not allowed_ids:
                # Check if any OPEN replica's cooldown has elapsed for a single HALF_OPEN canary
                for r in model_reps:
                    if (
                        r.config.replica_id not in excluded_ids
                        and r.circuit_state == "OPEN"
                        and now >= r.circuit_open_until_mono
                        and r.inflight == 0
                    ):
                        r.circuit_state = "HALF_OPEN"
                        allowed_ids.add(r.config.replica_id)
                        break

            if not allowed_ids:
                return None, 503, "no healthy ready replica available"

            ranked = [self._replicas[rid] for rid in ranked_ids if rid in allowed_ids]
            if len(ranked) < len(allowed_ids):
                seen = {r.config.replica_id for r in ranked}
                for rid in self._order:
                    if rid in allowed_ids and rid not in seen:
                        ranked.append(self._replicas[rid])

            for r in ranked:
                if r.inflight < r.config.max_inflight:
                    r.inflight += 1
                    r.total_requests += 1
                    return r.config, 200, ""

            for r in ranked:
                r.total_503_capped += 1
            self.capacity_rejects += 1
            return None, 503, "all healthy replicas are at max_inflight concurrency capacity"

    def inc_pre_byte_retries(self) -> None:
        with self._lock:
            self.pre_byte_retries += 1

    def inc_mid_stream_aborts(self) -> None:
        with self._lock:
            self.mid_stream_aborts += 1

    def inc_client_disconnects(self) -> None:
        with self._lock:
            self.client_disconnects += 1

    def inc_auth_rejects(self) -> None:
        with self._lock:
            self.auth_rejects += 1

    def inc_connection_rejects(self) -> None:
        with self._lock:
            self.connection_rejects += 1

    def record_warm_prefix(
        self,
        model: Optional[str],
        tenant: str,
        prefix_digest: str,
        replica_id: str,
        prefix_tokens: int = 0,
        kv_bytes: int = 0,
        handle: str = "",
    ) -> None:
        key = (model or "*", tenant, prefix_digest)
        with self._lock:
            rec = self._warm_prefixes.get(key)
            if rec is None:
                if len(self._warm_prefixes) >= self._warm_max_entries:
                    # Evict oldest inserted entry
                    oldest_key = next(iter(self._warm_prefixes))
                    del self._warm_prefixes[oldest_key]
                rec = {
                    "replicas": set(),
                    "prefix_tokens": max(0, int(prefix_tokens)),
                    "kv_bytes": max(0, int(kv_bytes)),
                    "handle": handle,
                    "handles": {},
                }
                self._warm_prefixes[key] = rec
            rec["replicas"].add(replica_id)
            if prefix_tokens > 0:
                rec["prefix_tokens"] = int(prefix_tokens)
            if kv_bytes > 0:
                rec["kv_bytes"] = int(kv_bytes)
            if handle:
                rec["handle"] = handle
                rec["handles"][replica_id] = handle

    def lookup_warm_source(
        self,
        model: Optional[str],
        tenant: str,
        prefix_digest: str,
        dest_replica_id: str,
    ) -> Optional[Tuple[ReplicaConfig, int, int, str]]:
        """
        If `dest_replica_id` does not yet hold the prefix warm, return a healthy
        source replica from the router's OWN warm-prefix affinity table that DOES
        hold it warm, along with (prefix_tokens, kv_bytes, handle).
        NEVER accepts client-supplied source replica overrides.
        """
        key = (model or "*", tenant, prefix_digest)
        with self._lock:
            rec = self._warm_prefixes.get(key)
            if rec is None:
                return None
            if dest_replica_id in rec["replicas"]:
                return None
            for rid in rec["replicas"]:
                if rid == dest_replica_id:
                    continue
                st = self._replicas.get(rid)
                if st is not None and st.healthy and st.circuit_state != "OPEN":
                    src_h = str(rec["handles"].get(rid) or rec["handle"] or "")
                    return (
                        st.config,
                        int(rec["prefix_tokens"]),
                        int(rec["kv_bytes"]),
                        src_h,
                    )
            return None

    def record_ckpt_migration(self, outcome: CheckpointMigrationOutcome) -> None:
        with self._lock:
            if outcome.status == "transferred":
                self.ckpt_transfers_attempted += 1
                self.ckpt_transfers_succeeded += 1
                self.ckpt_transfer_bytes += outcome.payload_bytes
                self.ckpt_transfer_total_ms += outcome.elapsed_ms
            elif outcome.status == "fallback_recompute":
                self.ckpt_transfers_attempted += 1
                self.ckpt_transfers_failed += 1
                self.ckpt_transfer_total_ms += outcome.elapsed_ms
            elif outcome.status == "skipped_economics":
                self.ckpt_transfers_skipped_economics += 1

    def release(self, replica_id: str) -> None:
        with self._lock:
            st = self._replicas.get(replica_id)
            if st is not None and st.inflight > 0:
                st.inflight -= 1

    def has_ready_replica(self) -> bool:
        with self._lock:
            return any(r.is_routable() for r in self._replicas.values())

    def snapshot_status(self) -> Dict[str, Any]:
        with self._lock:
            reps = []
            for rid in self._order:
                r = self._replicas[rid]
                reps.append({
                    "replica_id": r.config.replica_id,
                    "url": r.config.url,
                    "models": sorted(r.config.models),
                    "healthy": r.healthy,
                    "ready": r.ready,
                    "circuit_state": r.circuit_state,
                    "consecutive_failures": r.consecutive_failures,
                    "backoff_s": round(r.backoff_s, 3),
                    "inflight": r.inflight,
                    "max_inflight": r.config.max_inflight,
                    "total_requests": r.total_requests,
                    "total_errors": r.total_errors,
                    "total_503_capped": r.total_503_capped,
                    "last_health_status": r.last_health_status,
                    "last_ready_status": r.last_ready_status,
                    "last_error": r.last_error,
                })
            return {
                "service": "tripi-replica-router",
                "version": ROUTER_VERSION,
                "auth_enabled": bool(self._cfg.allowed_key_hashes),
                "ready_replicas": sum(1 for r in reps if r["healthy"] and r["ready"] and r["circuit_state"] != "OPEN"),
                "total_replicas": len(reps),
                "pre_byte_retries": self.pre_byte_retries,
                "mid_stream_aborts": self.mid_stream_aborts,
                "client_disconnects": self.client_disconnects,
                "auth_rejects": self.auth_rejects,
                "capacity_rejects": self.capacity_rejects,
                "connection_rejects": self.connection_rejects,
                "ckpt_transfer_enabled": self._cfg.enable_ckpt_transfer,
                "ckpt_transfers_attempted": self.ckpt_transfers_attempted,
                "ckpt_transfers_succeeded": self.ckpt_transfers_succeeded,
                "ckpt_transfers_failed": self.ckpt_transfers_failed,
                "ckpt_transfers_skipped_economics": self.ckpt_transfers_skipped_economics,
                "ckpt_transfer_bytes": self.ckpt_transfer_bytes,
                "ckpt_transfer_total_ms": round(self.ckpt_transfer_total_ms, 2),
                "replicas": reps,
            }


# ============================================================================
# Routing Context Extraction (Model + Tenant + Prefix Locality)
# ============================================================================

def extract_routing_context(
    path: str,
    headers: http.client.HTTPMessage,
    body_bytes: bytes,
    auth_token: Optional[str],
    verified_tenant: Optional[str] = None,
) -> Tuple[Optional[str], str, str]:
    """
    Extract (model, tenant, prefix_digest) for model-aware consistent-hash locality.
    Never exposes raw auth tokens; derives redacted SHA-256 fingerprint for tenant fallback.
    When `verified_tenant` is provided from the router's credential map, it strictly
    overrides any client-supplied X-Tenant-ID header.
    """
    parsed_url = urllib.parse.urlsplit(path)
    query = urllib.parse.parse_qs(parsed_url.query)

    body_json: Optional[Dict[str, Any]] = None
    if body_bytes:
        stripped = body_bytes.lstrip()
        if stripped.startswith(b"{"):
            try:
                val = json.loads(body_bytes.decode("utf-8"))
                if isinstance(val, dict):
                    body_json = val
            except Exception:
                body_json = None

    # 1. Model selection
    model: Optional[str] = None
    if body_json and isinstance(body_json.get("model"), str) and body_json["model"].strip():
        model = body_json["model"].strip()
    elif headers.get("X-TriPi-Model"):
        model = headers.get("X-TriPi-Model", "").strip() or None
    elif "model" in query and query["model"]:
        model = query["model"][0].strip() or None

    # 2. Tenant scope (verified credential tenant > validated header > redacted token fingerprint)
    if verified_tenant is not None:
        tenant = verified_tenant
    else:
        raw_tenant = (headers.get("X-Tenant-ID") or headers.get("X-TriPi-Tenant") or "").strip()
        if raw_tenant and SAFE_ID_RE.match(raw_tenant):
            tenant = raw_tenant
        elif auth_token:
            tenant = redact_token_fingerprint(auth_token)
        else:
            tenant = "default"

    # 3. Prefix locality digest (explicit header or deterministic stable prefix hash)
    explicit_prefix = (headers.get("X-TriPi-Prefix-Digest") or "").strip()
    if explicit_prefix and len(explicit_prefix) <= 128 and not has_crlf_or_nul(explicit_prefix):
        prefix_digest = explicit_prefix
    elif body_json is not None:
        prefix_parts: List[str] = []
        if isinstance(body_json.get("system"), str):
            prefix_parts.append("sys:" + body_json["system"][:2048])
        msgs = body_json.get("messages")
        if isinstance(msgs, list) and msgs:
            # Stable conversation prefix: system messages + opening non-system message
            user_seen = False
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", ""))
                content = m.get("content", "")
                if isinstance(content, list):
                    content = json.dumps(content, sort_keys=True, separators=(",", ":"))
                elif not isinstance(content, str):
                    content = str(content)
                if role == "system":
                    prefix_parts.append("sys:" + content[:2048])
                elif not user_seen:
                    prefix_parts.append(f"{role}:" + content[:2048])
                    user_seen = True
                    break
        elif isinstance(body_json.get("prompt"), str):
            prefix_parts.append("prompt:" + body_json["prompt"][:2048])
        elif isinstance(body_json.get("input"), str):
            prefix_parts.append("input:" + body_json["input"][:2048])
        elif isinstance(body_json.get("input"), list) and body_json["input"]:
            prefix_parts.append("input0:" + str(body_json["input"][0])[:2048])

        if prefix_parts:
            prefix_digest = sha256_hex("\x1f".join(prefix_parts).encode("utf-8"))[:32]
        else:
            prefix_digest = sha256_hex(parsed_url.path.encode("utf-8"))[:32]
    else:
        prefix_digest = sha256_hex(parsed_url.path.encode("utf-8"))[:32]

    return model, tenant, prefix_digest


def estimate_prefix_tokens(
    body_bytes: bytes,
    warm_tokens: int = 0,
) -> int:
    """
    Estimate prefix token count strictly from the parsed request body or the
    router's own warm-prefix tracker. NEVER trusts client-supplied headers
    such as X-TriPi-Prefix-Tokens.
    """
    if body_bytes:
        try:
            obj = json.loads(body_bytes.decode("utf-8"))
            if isinstance(obj, dict):
                chars = 0
                if isinstance(obj.get("system"), str):
                    chars += len(obj["system"])
                msgs = obj.get("messages")
                if isinstance(msgs, list):
                    for m in msgs:
                        if isinstance(m, dict):
                            c = m.get("content", "")
                            chars += len(c) if isinstance(c, str) else len(json.dumps(c))
                elif isinstance(obj.get("prompt"), str):
                    chars += len(obj["prompt"])
                elif isinstance(obj.get("input"), str):
                    chars += len(obj["input"])
                elif isinstance(obj.get("input"), list):
                    for item in obj["input"]:
                        chars += len(item) if isinstance(item, str) else len(json.dumps(item))
                if chars > 0:
                    return max(1, chars // 4)
        except Exception:
            pass
    if warm_tokens > 0:
        return warm_tokens
    return 0


# ============================================================================
# Client Disconnect Cancellation Monitor
# ============================================================================

class ClientDisconnectWatcher:
    """
    Watches the client TCP socket with select + MSG_PEEK and invokes abort_fn()
    immediately if the client closes or resets the connection (even during slow
    prefill before first byte or between SSE chunks).
    """

    def __init__(self, client_sock: socket.socket) -> None:
        self._client_sock = client_sock
        self._lock = threading.Lock()
        self._upstream_conn: Optional[http.client.HTTPConnection] = None
        self._upstream_sock: Optional[socket.socket] = None
        self._stop = threading.Event()
        self.disconnected = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="tripi-client-cancel-watch",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def attach_upstream(
        self,
        conn: Optional[http.client.HTTPConnection],
        raw_sock: Optional[socket.socket] = None,
    ) -> None:
        should_abort = False
        with self._lock:
            self._upstream_conn = conn
            self._upstream_sock = raw_sock if raw_sock is not None else (
                getattr(conn, "sock", None) if conn is not None else None
            )
            should_abort = self.disconnected.is_set() and (
                conn is not None or self._upstream_sock is not None
            )
        if should_abort:
            self.abort_upstream()

    def abort_upstream(self) -> None:
        with self._lock:
            conn = self._upstream_conn
            sock = self._upstream_sock
            self._upstream_conn = None
            self._upstream_sock = None
        if sock is None and conn is not None:
            sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rlist, _, xlist = select.select([self._client_sock], [], [self._client_sock], 0.025)
            except (OSError, ValueError):
                self.disconnected.set()
                self.abort_upstream()
                return
            if self._stop.is_set():
                return
            if rlist or xlist:
                try:
                    peek = self._client_sock.recv(1, socket.MSG_PEEK)
                    if peek == b"":
                        self.disconnected.set()
                        self.abort_upstream()
                        return
                    # Unread pipelined bytes present; wait briefly before re-checking
                    self._stop.wait(0.05)
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError:
                    self.disconnected.set()
                    self.abort_upstream()
                    return

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


# ============================================================================
# HTTP/1.1 + SSE Proxy Server
# ============================================================================

class ReplicaRouterServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False

    def __init__(
        self,
        server_address: Tuple[str, int],
        cfg: RouterConfig,
        pool: ReplicaPool,
        logger: logging.Logger,
    ) -> None:
        self.router_cfg = cfg
        self.replica_pool = pool
        self.logger = logger
        self.ckpt_migrator = CheckpointMigrator(cfg, logger)
        self._conn_sem = threading.BoundedSemaphore(cfg.max_concurrent_connections)
        self._conn_lock = threading.Lock()
        self._active_connections = 0
        super().__init__(server_address, ReplicaRouterHandler)

    @property
    def active_connections(self) -> int:
        lock = getattr(self, "_conn_lock", None)
        if lock is None:
            return 0
        with lock:
            return int(getattr(self, "_active_connections", 0))

    def _try_acquire_connection_slot(self) -> bool:
        sem = getattr(self, "_conn_sem", None)
        if sem is None:
            return True
        lock = getattr(self, "_conn_lock", None)
        if lock is None:
            return bool(sem.acquire(blocking=False))
        with lock:
            if not sem.acquire(blocking=False):
                return False
            self._active_connections = int(getattr(self, "_active_connections", 0)) + 1
            return True

    def _release_connection_slot(self) -> None:
        sem = getattr(self, "_conn_sem", None)
        if sem is None:
            return
        lock = getattr(self, "_conn_lock", None)
        if lock is None:
            sem.release()
            return
        with lock:
            sem.release()
            self._active_connections = max(0, int(getattr(self, "_active_connections", 0)) - 1)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._try_acquire_connection_slot():
            self.replica_pool.inc_connection_rejects()
            try:
                request.settimeout(1.0)
                body = (
                    b'{"error":{"type":"server_overloaded","code":"too_many_connections",'
                    b'"message":"router concurrent connection limit exceeded"}}'
                )
                resp = (
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Retry-After: 1\r\n"
                    b"Connection: close\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                    + body
                )
                request.sendall(resp)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._release_connection_slot()
            self.shutdown_request(request)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._release_connection_slot()


class ReplicaRouterHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        srv = getattr(self, "server", None)
        cfg = getattr(srv, "router_cfg", None)
        timeout_s = cfg.client_read_timeout_s if cfg is not None else DEFAULT_CLIENT_READ_TIMEOUT_S
        try:
            self.request.settimeout(timeout_s)
        except OSError:
            pass
        super().setup()

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress default stderr logging; use structured redacted logger instead.
        pass

    def _get_request_id(self) -> str:
        req_id = (self.headers.get("X-Request-ID") or "").strip()
        if req_id and SAFE_REQ_ID_RE.match(req_id):
            return req_id
        raw = f"{time.monotonic_ns()}:{threading.get_ident()}:{id(self)}".encode("utf-8")
        return "rt-" + sha256_hex(raw)[:16]

    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        req_id: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-ID", req_id)
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        self.wfile.flush()
        self.close_connection = True

    def _send_error_json(
        self,
        status: int,
        err_type: str,
        code: str,
        message: str,
        req_id: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self._send_json(
            status,
            {"error": {"type": err_type, "code": code, "message": message}},
            req_id=req_id,
            extra_headers=extra_headers,
        )

    def _read_request_body(
        self,
        max_bytes: int,
        max_trailer_lines: int = DEFAULT_MAX_CHUNK_TRAILER_LINES,
        max_trailer_bytes: int = DEFAULT_MAX_CHUNK_TRAILER_BYTES,
    ) -> Tuple[Optional[bytes], Optional[Tuple[int, str, str]]]:
        te_vals = self.headers.get_all("Transfer-Encoding") or []
        cl_vals = self.headers.get_all("Content-Length") or []
        if len(cl_vals) > 1:
            return None, (400, "duplicate_content_length", "duplicate Content-Length header")
        if te_vals and cl_vals:
            return None, (400, "ambiguous_framing", "ambiguous Transfer-Encoding with Content-Length")
        try:
            if te_vals:
                codings: List[str] = []
                for raw_te in te_vals:
                    if has_crlf_or_nul(raw_te):
                        return None, (400, "invalid_transfer_encoding", "forbidden control char in Transfer-Encoding")
                    for part in raw_te.split(","):
                        tok = part.strip().lower()
                        if not tok:
                            return None, (400, "invalid_transfer_encoding", "empty Transfer-Encoding coding")
                        codings.append(tok)
                if not codings:
                    return None, (400, "invalid_transfer_encoding", "empty Transfer-Encoding header")
                if codings != ["chunked"]:
                    if codings.count("chunked") > 1 or ("chunked" in codings and codings[-1] != "chunked"):
                        return None, (
                            400,
                            "invalid_transfer_encoding",
                            f"invalid Transfer-Encoding sequence: {', '.join(codings)}",
                        )
                    return None, (
                        501,
                        "unsupported_transfer_encoding",
                        f"unsupported Transfer-Encoding: {', '.join(codings)}",
                    )
                chunks: List[bytes] = []
                total = 0
                while True:
                    line = self.rfile.readline(65536)
                    if not line or not line.endswith(b"\n"):
                        return None, (400, "invalid_request", "truncated chunked request body")
                    size_str = line.split(b";", 1)[0].strip()
                    if not size_str or not re.fullmatch(rb"[0-9A-Fa-f]{1,16}", size_str):
                        return None, (400, "invalid_request", "malformed chunk size")
                    chunk_sz = int(size_str, 16)
                    if chunk_sz == 0:
                        # Consume bounded trailing CRLF / trailer headers until blank line
                        trailer_lines = 0
                        trailer_bytes = 0
                        while True:
                            remaining = max(0, max_trailer_bytes - trailer_bytes)
                            read_cap = min(65536, remaining + 3)
                            trailer = self.rfile.readline(read_cap)
                            if not trailer:
                                return None, (400, "invalid_request", "truncated chunked trailer section")
                            if not trailer.endswith(b"\n"):
                                return None, (431, "trailer_too_large", "chunked trailer exceeds size limit")
                            if trailer in (b"\r\n", b"\n"):
                                break
                            trailer_lines += 1
                            trailer_bytes += len(trailer)
                            if trailer_lines > max_trailer_lines:
                                return None, (
                                    431,
                                    "too_many_trailers",
                                    f"chunked trailers exceed {max_trailer_lines} lines",
                                )
                            if trailer_bytes > max_trailer_bytes:
                                return None, (
                                    431,
                                    "trailer_too_large",
                                    f"chunked trailers exceed {max_trailer_bytes} bytes",
                                )
                        break
                    total += chunk_sz
                    if total > max_bytes:
                        return None, (413, "payload_too_large", f"request body exceeds {max_bytes} bytes")
                    data = self.rfile.read(chunk_sz)
                    if len(data) != chunk_sz:
                        return None, (400, "invalid_request", "truncated chunk data")
                    crlf = self.rfile.read(2)
                    if crlf != b"\r\n":
                        return None, (400, "invalid_request", "missing CRLF after chunk")
                    chunks.append(data)
                return b"".join(chunks), None
            if cl_vals:
                cl_str = cl_vals[0].strip()
                if has_crlf_or_nul(cl_vals[0]) or not re.fullmatch(r"[0-9]{1,20}", cl_str):
                    return None, (400, "invalid_content_length", "invalid Content-Length header")
                cl = int(cl_str)
                if cl > max_bytes:
                    return None, (413, "payload_too_large", f"request body exceeds {max_bytes} bytes")
                if cl == 0:
                    return b"", None
                body = self.rfile.read(cl)
                if len(body) != cl:
                    return None, (400, "invalid_request", "truncated request body")
                return body, None
            return b"", None
        except (socket.timeout, TimeoutError):
            return None, (408, "request_timeout", "client request body read timed out")

    def _handle_all(self) -> None:
        srv: ReplicaRouterServer = self.server  # type: ignore[assignment]
        cfg = srv.router_cfg
        pool = srv.replica_pool
        req_id = self._get_request_id()
        parsed_url = urllib.parse.urlsplit(self.path)
        clean_path = parsed_url.path

        # 1. Public router health / readiness endpoints
        if self.command in ("GET", "HEAD") and clean_path == "/health":
            self._send_json(200, {"status": "ok", "service": "tripi-replica-router"}, req_id)
            return
        if self.command in ("GET", "HEAD") and clean_path == "/ready":
            ready = pool.has_ready_replica()
            snap = pool.snapshot_status()
            self._send_json(
                200 if ready else 503,
                {
                    "status": "ready" if ready else "not_ready",
                    "ready_replicas": snap["ready_replicas"],
                    "total_replicas": snap["total_replicas"],
                },
                req_id,
                extra_headers=None if ready else {"Retry-After": "1"},
            )
            return

        # 2. Authenticate BEFORE reading expensive request bodies
        try:
            token, cred_src = extract_client_credentials(self.headers)
        except CredentialError as exc:
            pool.inc_auth_rejects()
            srv.logger.warning(
                "req_id=%s path=%s auth_error=%s status=%d",
                req_id, clean_path, exc.code, exc.status,
            )
            self._send_error_json(exc.status, "invalid_request_error", exc.code, exc.message, req_id)
            return

        if cfg.allowed_key_hashes:
            if not verify_token_constant_time(token, cfg.allowed_key_hashes):
                pool.inc_auth_rejects()
                srv.logger.warning(
                    "req_id=%s path=%s auth_denied=true token_present=%s",
                    req_id, clean_path, bool(token),
                )
                self._send_error_json(
                    401,
                    "authentication_error",
                    "unauthorized",
                    "invalid or missing authentication credentials",
                    req_id,
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
                return

        # 3. Authenticated router status endpoint (secrets strictly redacted)
        if self.command in ("GET", "HEAD") and clean_path == "/router/status":
            self._send_json(200, pool.snapshot_status(), req_id)
            return

        # 3a. Derive verified tenant identity strictly from router's own credential->tenant map
        verified_ckpt_tenant = resolve_verified_ckpt_tenant(token, cfg.key_hash_to_tenant)

        # 3b. Validate X-Tenant-ID, X-TriPi-Tenant, and X-Request-ID strictly (case-insensitive via get_all)
        tenant_vals = self.headers.get_all("X-Tenant-ID") or []
        tripi_tenant_vals = self.headers.get_all("X-TriPi-Tenant") or []
        if len(tenant_vals) > 1:
            self._send_error_json(
                400, "invalid_request_error", "duplicate_tenant", "duplicate X-Tenant-ID header", req_id
            )
            return
        if len(tripi_tenant_vals) > 1:
            self._send_error_json(
                400, "invalid_request_error", "duplicate_tenant", "duplicate X-TriPi-Tenant header", req_id
            )
            return
        tv: Optional[str] = None
        if len(tenant_vals) == 1:
            raw_tv = tenant_vals[0]
            cand_tv = raw_tv.strip()
            if has_crlf_or_nul(raw_tv) or not cand_tv or not SAFE_ID_RE.match(cand_tv):
                self._send_error_json(
                    400, "invalid_request_error", "invalid_tenant", "invalid X-Tenant-ID header", req_id
                )
                return
            tv = cand_tv
        ttv: Optional[str] = None
        if len(tripi_tenant_vals) == 1:
            raw_ttv = tripi_tenant_vals[0]
            cand_ttv = raw_ttv.strip()
            if has_crlf_or_nul(raw_ttv) or not cand_ttv or not SAFE_ID_RE.match(cand_ttv):
                self._send_error_json(
                    400, "invalid_request_error", "invalid_tenant", "invalid X-TriPi-Tenant header", req_id
                )
                return
            ttv = cand_ttv
        if tv is not None and ttv is not None and tv != ttv:
            self._send_error_json(
                400,
                "invalid_request_error",
                "conflicting_tenant",
                "conflicting X-Tenant-ID and X-TriPi-Tenant headers",
                req_id,
            )
            return
        client_tenant = tv if tv is not None else ttv
        if client_tenant is not None and verified_ckpt_tenant is not None and client_tenant != verified_ckpt_tenant:
            pool.inc_auth_rejects()
            self._send_error_json(
                403,
                "permission_error",
                "tenant_mismatch",
                "tenant header does not match authenticated credential tenant",
                req_id,
            )
            return

        req_id_vals = self.headers.get_all("X-Request-ID") or []
        if len(req_id_vals) > 1:
            self._send_error_json(
                400, "invalid_request_error", "duplicate_request_id", "duplicate X-Request-ID header", req_id
            )
            return
        if len(req_id_vals) == 1 and has_crlf_or_nul(req_id_vals[0]):
            self._send_error_json(
                400, "invalid_request_error", "invalid_header", "forbidden control char in X-Request-ID", req_id
            )
            return

        # 3c. Validate X-TriPi-Ckpt-Handle strictly BEFORE reading body or starting watcher
        handle_vals = self.headers.get_all("X-TriPi-Ckpt-Handle") or []
        if len(handle_vals) > 1:
            self._send_error_json(
                400, "invalid_request_error", "duplicate_handle", "duplicate X-TriPi-Ckpt-Handle header", req_id
            )
            return
        explicit_ckpt_handle = ""
        if len(handle_vals) == 1:
            raw_hv = handle_vals[0]
            hv = raw_hv.strip()
            if has_crlf_or_nul(raw_hv) or (hv and not CKPT_HANDLE_RE.match(hv)):
                self._send_error_json(
                    400, "invalid_request_error", "invalid_handle", "invalid X-TriPi-Ckpt-Handle header", req_id
                )
                return
            explicit_ckpt_handle = hv

        # 4. Read request body cleanly before starting disconnect watcher
        body, body_err = self._read_request_body(
            cfg.max_body_bytes,
            max_trailer_lines=cfg.max_chunk_trailer_lines,
            max_trailer_bytes=cfg.max_chunk_trailer_bytes,
        )
        if body_err is not None:
            st_code, err_code, err_msg = body_err
            self._send_error_json(st_code, "invalid_request_error", err_code, err_msg, req_id)
            return
        assert body is not None

        # 5. Extract model + tenant + prefix-locality routing context
        model, tenant, prefix_digest = extract_routing_context(
            self.path, self.headers, body, token, verified_tenant=verified_ckpt_tenant
        )

        # Build sanitized forwarded headers (no hop-by-hop, no CRLF injection,
        # strip untrusted client migration-control headers, canonicalize router-managed headers)
        fwd_headers: Dict[str, str] = {}
        for k, v in self.headers.items():
            lk = k.lower()
            if lk in HOP_BY_HOP_HEADERS:
                continue
            if has_crlf_or_nul(k) or has_crlf_or_nul(v):
                self._send_error_json(
                    400, "invalid_request_error", "invalid_header", "forbidden control char in header", req_id
                )
                return
            if (
                lk in (
                    "authorization",
                    "x-api-key",
                    "x-goog-api-key",
                    "x-request-id",
                    "x-tenant-id",
                    "x-tripi-tenant",
                    "x-tripi-ckpt-handle",
                )
                or lk in STRIPPED_CLIENT_CONTROL_HEADERS
            ):
                continue
            fwd_headers[k] = v

        # Credential forwarding policy
        if cfg.upstream_api_key:
            fwd_headers["Authorization"] = f"Bearer {cfg.upstream_api_key}"
        elif token is not None:
            if cred_src == "x-api-key":
                fwd_headers["X-API-Key"] = token
            elif cred_src == "x-goog-api-key":
                fwd_headers["x-goog-api-key"] = token
            else:
                fwd_headers["Authorization"] = f"Bearer {token}"

        fwd_headers["X-Request-ID"] = req_id
        fwd_headers["X-Tenant-ID"] = tenant
        if explicit_ckpt_handle:
            fwd_headers["X-TriPi-Ckpt-Handle"] = explicit_ckpt_handle
        if body:
            fwd_headers["Content-Length"] = str(len(body))
        fwd_headers["Connection"] = "close"

        # Log safely with ALL secrets redacted
        srv.logger.info(
            "req_id=%s method=%s path=%s model=%s tenant=%s prefix=%s headers=%s",
            req_id,
            self.command,
            clean_path,
            model or "-",
            tenant,
            prefix_digest[:12],
            json.dumps(redact_headers(fwd_headers.items()), separators=(",", ":")),
        )

        # 6. Proxy with bounded pre-first-byte retries & live client-disconnect cancellation.
        # Compute body token estimate and start watcher strictly INSIDE try..finally AFTER all validations.
        first_byte_sent = False
        excluded: Set[str] = set()
        max_attempts = 1 + max(0, cfg.max_retries)
        last_err_status = 503
        last_err_msg = "no healthy ready replica available"
        req_est_tokens = estimate_prefix_tokens(body)
        ckpt_outcome: Optional[CheckpointMigrationOutcome] = None
        watcher = ClientDisconnectWatcher(self.connection)

        try:
            watcher.start()
            for attempt in range(max_attempts):
                if watcher.disconnected.is_set():
                    pool.inc_client_disconnects()
                    self.close_connection = True
                    return

                replica, sel_status, sel_err = pool.select_and_acquire(
                    model, tenant, prefix_digest, excluded
                )
                if replica is None:
                    last_err_status = sel_status
                    last_err_msg = sel_err
                    break

                conn: Optional[http.client.HTTPConnection] = None
                resp: Optional[http.client.HTTPResponse] = None
                try:
                    # Phase 5B (X5): Live cross-replica checkpoint migration before forwarding.
                    # STRICT ZERO-TRUST: requires router-verified credential->tenant identity,
                    # router-owned warm-prefix affinity table, and router-computed prefix tokens.
                    req_fwd_headers = dict(fwd_headers)
                    if (
                        cfg.enable_ckpt_transfer
                        and verified_ckpt_tenant is not None
                        and self.command == "POST"
                        and not clean_path.startswith("/v1/internal/checkpoints/")
                    ):
                        warm_info = pool.lookup_warm_source(
                            model,
                            verified_ckpt_tenant,
                            prefix_digest,
                            replica.replica_id,
                        )
                        if warm_info is not None:
                            src_rep, warm_toks, warm_kv_bytes, warm_handle = warm_info
                            eff_tokens = warm_toks if warm_toks > 0 else req_est_tokens
                            if eff_tokens > 0:
                                ckpt_outcome = srv.ckpt_migrator.migrate_checkpoint(
                                    source=src_rep,
                                    dest=replica,
                                    model=model,
                                    tenant=verified_ckpt_tenant,
                                    prefix_digest=prefix_digest,
                                    prefix_tokens=eff_tokens,
                                    req_id=req_id,
                                    auth_headers=fwd_headers,
                                    kv_bytes=warm_kv_bytes,
                                    handle=explicit_ckpt_handle or warm_handle,
                                )
                                pool.record_ckpt_migration(ckpt_outcome)
                                if ckpt_outcome.status == "transferred":
                                    eff_handle = (
                                        ckpt_outcome.effective_handle
                                        or explicit_ckpt_handle
                                        or warm_handle
                                    )
                                    pool.record_warm_prefix(
                                        model,
                                        verified_ckpt_tenant,
                                        prefix_digest,
                                        replica.replica_id,
                                        prefix_tokens=eff_tokens,
                                        kv_bytes=ckpt_outcome.payload_bytes,
                                        handle=eff_handle,
                                    )
                                    req_fwd_headers["X-TriPi-Ckpt-Migrated"] = "1"
                                    req_fwd_headers["X-TriPi-Ckpt-Source-Peer"] = src_rep.replica_id
                                    req_fwd_headers["X-TriPi-Ckpt-Format"] = ckpt_outcome.state_format
                                    if eff_handle:
                                        req_fwd_headers["X-TriPi-Ckpt-Handle"] = eff_handle

                    try:
                        if replica.scheme == "https":
                            conn = http.client.HTTPSConnection(
                                replica.host, replica.port, timeout=cfg.connect_timeout_s
                            )
                        else:
                            conn = http.client.HTTPConnection(
                                replica.host, replica.port, timeout=cfg.connect_timeout_s
                            )
                        conn.connect()
                        upstream_sock = conn.sock
                        watcher.attach_upstream(conn, upstream_sock)
                        if upstream_sock is not None:
                            upstream_sock.settimeout(cfg.request_timeout_s)

                        target_path = replica.base_path + self.path
                        conn.putrequest(self.command, target_path, skip_accept_encoding=True)
                        for hk, hv in req_fwd_headers.items():
                            conn.putheader(hk, hv)
                        conn.endheaders(message_body=body if body else None)

                        resp = conn.getresponse()

                        if watcher.disconnected.is_set():
                            pool.inc_client_disconnects()
                            self.close_connection = True
                            return

                        # Bounded retry ONLY BEFORE first response byte is emitted!
                        if (
                            resp.status in (502, 503, 504)
                            and not first_byte_sent
                            and (attempt + 1) < max_attempts
                        ):
                            try:
                                _ = resp.read(1024)
                            except Exception:
                                pass
                            pool.record_request_failure(
                                replica.replica_id, f"upstream HTTP {resp.status}", immediate_open=False
                            )
                            pool.inc_pre_byte_retries()
                            excluded.add(replica.replica_id)
                            last_err_status = resp.status
                            last_err_msg = f"upstream replica {replica.replica_id} returned {resp.status}"
                            continue

                        pool.record_request_success(replica.replica_id)
                        if (
                            cfg.enable_ckpt_transfer
                            and verified_ckpt_tenant is not None
                            and resp.status == 200
                            and self.command == "POST"
                            and not clean_path.startswith("/v1/internal/checkpoints/")
                        ):
                            warm_h = (
                                ckpt_outcome.effective_handle
                                if (ckpt_outcome is not None and ckpt_outcome.status == "transferred")
                                else ""
                            ) or explicit_ckpt_handle
                            pool.record_warm_prefix(
                                model,
                                verified_ckpt_tenant,
                                prefix_digest,
                                replica.replica_id,
                                prefix_tokens=req_est_tokens,
                                handle=warm_h,
                            )

                        # Prepare response headers; mark first_byte_sent BEFORE touching client socket!
                        upstream_cl_hdr = resp.getheader("Content-Length")
                        upstream_te_hdr = (resp.getheader("Transfer-Encoding") or "").lower()
                        upstream_ct_hdr = (resp.getheader("Content-Type") or "").lower()
                        is_sse = "text/event-stream" in upstream_ct_hdr
                        use_chunked_out = (
                            is_sse
                            or ("chunked" in upstream_te_hdr)
                            or (upstream_cl_hdr is None and self.command != "HEAD" and resp.status not in (204, 304))
                        )
                        # Always parse expected_cl whenever Content-Length is present (and not chunked)
                        # so SSE responses carrying Content-Length still enforce exact byte truncation detection!
                        expected_cl: Optional[int] = None
                        if upstream_cl_hdr is not None and "chunked" not in upstream_te_hdr:
                            cl_s = upstream_cl_hdr.strip()
                            if re.fullmatch(r"[0-9]{1,20}", cl_s):
                                expected_cl = int(cl_s)
                            else:
                                expected_cl = None
                                use_chunked_out = True

                        # CRITICAL INVARIANT: Mark first_byte_sent BEFORE writing response headers to client.
                        # Any client write failure during header flush must abort upstream without retrying
                        # or tripping the healthy replica's circuit breaker.
                        first_byte_sent = True
                        self.close_connection = True
                        try:
                            self.send_response(resp.status, resp.reason)
                            for rk, rv in resp.getheaders():
                                lrk = rk.lower()
                                if lrk in HOP_BY_HOP_HEADERS:
                                    continue
                                if lrk in ("x-request-id", "x-tripi-replica-id"):
                                    continue
                                self.send_header(rk, rv)
                            self.send_header("X-Request-ID", req_id)
                            self.send_header("X-TriPi-Replica-ID", replica.replica_id)
                            if ckpt_outcome is not None and ckpt_outcome.status != "not_needed":
                                if ckpt_outcome.status == "transferred":
                                    mig_hdr = (
                                        f"transferred;src={ckpt_outcome.source_replica_id};"
                                        f"dst={ckpt_outcome.dest_replica_id};"
                                        f"fmt={ckpt_outcome.state_format};"
                                        f"bytes={ckpt_outcome.payload_bytes}"
                                    )
                                    if ckpt_outcome.effective_handle:
                                        self.send_header("X-TriPi-Ckpt-Handle", ckpt_outcome.effective_handle)
                                elif ckpt_outcome.status == "skipped_economics":
                                    mig_hdr = (
                                        f"skipped;decision={ckpt_outcome.decision};"
                                        f"reason={ckpt_outcome.reason}"
                                    )
                                else:
                                    mig_hdr = f"fallback-recompute;reason={ckpt_outcome.reason}"
                                self.send_header("X-TriPi-Ckpt-Migration", mig_hdr)
                            if use_chunked_out:
                                self.send_header("Transfer-Encoding", "chunked")
                            elif expected_cl is not None:
                                self.send_header("Content-Length", str(expected_cl))
                            self.send_header("Connection", "close")
                            self.end_headers()
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            watcher.disconnected.set()
                            watcher.abort_upstream()
                            pool.inc_client_disconnects()
                            return

                        if self.command == "HEAD" or resp.status in (204, 304):
                            return

                        # Stream body chunks directly to client without buffering entire SSE stream.
                        total_forwarded = 0
                        aborted = False
                        while True:
                            if watcher.disconnected.is_set():
                                pool.inc_client_disconnects()
                                aborted = True
                                break
                            try:
                                chunk = resp.read1(4096)
                            except (http.client.IncompleteRead, OSError, http.client.HTTPException) as exc:
                                # Upstream failed mid-stream AFTER first byte: strictly ZERO retries!
                                if watcher.disconnected.is_set():
                                    pool.inc_client_disconnects()
                                else:
                                    pool.inc_mid_stream_aborts()
                                    srv.logger.warning(
                                        "req_id=%s replica=%s mid_stream_abort=true err=%s",
                                        req_id, replica.replica_id, type(exc).__name__,
                                    )
                                aborted = True
                                break
                            if not chunk:
                                if expected_cl is not None and total_forwarded < expected_cl:
                                    pool.inc_mid_stream_aborts()
                                    srv.logger.warning(
                                        "req_id=%s replica=%s mid_stream_short_read=%d/%d",
                                        req_id, replica.replica_id, total_forwarded, expected_cl,
                                    )
                                    aborted = True
                                break
                            total_forwarded += len(chunk)
                            try:
                                if use_chunked_out:
                                    frame = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                                    self.wfile.write(frame)
                                else:
                                    self.wfile.write(chunk)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                watcher.disconnected.set()
                                watcher.abort_upstream()
                                pool.inc_client_disconnects()
                                aborted = True
                                break

                        if use_chunked_out and not aborted:
                            try:
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                            except OSError:
                                pass
                        return

                    except (ConnectionError, TimeoutError, OSError, http.client.HTTPException) as exc:
                        if watcher.disconnected.is_set():
                            pool.inc_client_disconnects()
                            self.close_connection = True
                            return
                        if first_byte_sent:
                            # Strictly zero retries after first response byte emitted!
                            pool.inc_mid_stream_aborts()
                            self.close_connection = True
                            return
                        pool.record_request_failure(
                            replica.replica_id, f"{type(exc).__name__}: {exc}", immediate_open=True
                        )
                        excluded.add(replica.replica_id)
                        last_err_status = 503
                        last_err_msg = f"upstream replica {replica.replica_id} failed before first byte"
                        if (attempt + 1) < max_attempts:
                            pool.inc_pre_byte_retries()
                            continue
                        break
                finally:
                    watcher.attach_upstream(None, None)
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
                    pool.release(replica.replica_id)

            # All attempts exhausted before first byte emitted
            if not first_byte_sent and not watcher.disconnected.is_set():
                extra = {"Retry-After": "1"} if last_err_status == 503 else None
                err_type = "not_found_error" if last_err_status == 404 else "server_overloaded"
                err_code = "model_not_found" if last_err_status == 404 else "replica_unavailable"
                self._send_error_json(
                    last_err_status, err_type, err_code, last_err_msg, req_id, extra_headers=extra
                )
        finally:
            watcher.stop()

    def do_GET(self) -> None:
        self._handle_all()

    def do_POST(self) -> None:
        self._handle_all()

    def do_PUT(self) -> None:
        self._handle_all()

    def do_DELETE(self) -> None:
        self._handle_all()

    def do_HEAD(self) -> None:
        self._handle_all()


# ============================================================================
# CLI & Config Parsing (explicit CLI > config file > TRIPI_ROUTER_* env > default)
# ============================================================================

def parse_replica_spec(spec: str) -> ReplicaConfig:
    """
    Parse --replica spec:
      id=board1,url=http://127.0.0.1:8081,models=smolswarm-9b;gemma4,max_inflight=4,weight=100
    """
    kv: Dict[str, str] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"malformed replica field (expected key=val): {part!r}")
        k, v = part.split("=", 1)
        kv[k.strip()] = v.strip()

    if "id" not in kv or "url" not in kv:
        raise ValueError(f"replica spec requires 'id' and 'url': {spec!r}")
    models: Set[str] = set()
    if kv.get("models"):
        models = {m.strip() for m in kv["models"].split(";") if m.strip()}
    max_inflight = int(kv.get("max_inflight", "4"))
    weight = int(kv.get("weight", "100"))
    return ReplicaConfig(
        replica_id=kv["id"],
        url=kv["url"],
        models=models,
        max_inflight=max_inflight,
        weight=weight,
    )


def load_router_config(args: argparse.Namespace) -> RouterConfig:
    file_cfg: Dict[str, Any] = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            raise ValueError("config JSON root must be an object")
        allowed_keys = {
            "host", "port", "replicas", "api_keys_sha256", "key_hash_to_tenant", "upstream_api_key",
            "probe_interval_s", "probe_timeout_s", "max_backoff_s",
            "circuit_failure_threshold", "circuit_open_s", "max_retries",
            "connect_timeout_s", "request_timeout_s", "client_read_timeout_s",
            "max_concurrent_connections", "max_chunk_trailer_lines", "max_chunk_trailer_bytes",
            "max_body_bytes", "max_ckpt_body_bytes",
            "enable_ckpt_transfer", "ckpt_peer_secret", "ckpt_peer_id",
            "ckpt_link_bandwidth_mbps", "ckpt_rtt_handshake_ms", "ckpt_serdes_ms",
            "ckpt_target_prefill_tps", "ckpt_bytes_per_token", "ckpt_fixed_state_bytes",
            "ckpt_transfer_win_margin", "ckpt_transfer_timeout_s", "ckpt_encoding",
        }
        unknown = set(raw.keys()) - allowed_keys
        if unknown:
            raise ValueError(f"unknown keys in router config: {sorted(unknown)}")
        file_cfg = raw

    def pick(cli_val: Any, cfg_key: str, env_key: str, default: Any, cast: Callable[[Any], Any]) -> Any:
        if cli_val is not None:
            return cast(cli_val)
        if cfg_key in file_cfg:
            return cast(file_cfg[cfg_key])
        env_v = os.environ.get(env_key)
        if env_v is not None and env_v != "":
            return cast(env_v)
        return default

    replicas: List[ReplicaConfig] = []
    if args.replica:
        for spec in args.replica:
            replicas.append(parse_replica_spec(spec))
    elif "replicas" in file_cfg:
        if not isinstance(file_cfg["replicas"], list):
            raise ValueError("config 'replicas' must be a list")
        for item in file_cfg["replicas"]:
            replicas.append(
                ReplicaConfig(
                    replica_id=str(item["id"]),
                    url=str(item["url"]),
                    models=set(item.get("models") or []),
                    max_inflight=int(item.get("max_inflight", 4)),
                    weight=int(item.get("weight", 100)),
                )
            )
    if not replicas:
        raise ValueError("at least one --replica or config 'replicas' entry is required")

    key_hashes: List[str] = []
    if args.api_key:
        key_hashes.append(sha256_hex(args.api_key.encode("utf-8")))
    elif args.api_keys_sha256:
        for h in args.api_keys_sha256.split(","):
            h = h.strip().lower()
            if not HEX64_RE.match(h):
                raise ValueError(f"invalid SHA-256 hex digest in --api-keys-sha256: {h!r}")
            key_hashes.append(h)
    elif "api_keys_sha256" in file_cfg:
        for h in file_cfg["api_keys_sha256"]:
            hs = str(h).strip().lower()
            if not HEX64_RE.match(hs):
                raise ValueError(f"invalid SHA-256 hex digest in config: {hs!r}")
            key_hashes.append(hs)
    elif os.environ.get("TRIPI_ROUTER_API_KEY"):
        key_hashes.append(sha256_hex(os.environ["TRIPI_ROUTER_API_KEY"].encode("utf-8")))

    key_hash_to_tenant: Dict[str, str] = {}
    if "key_hash_to_tenant" in file_cfg:
        raw_map = file_cfg["key_hash_to_tenant"]
        if not isinstance(raw_map, dict):
            raise ValueError("config 'key_hash_to_tenant' must be a JSON object")
        for kh, tv in raw_map.items():
            khs = str(kh).strip().lower()
            tvs = str(tv).strip()
            if not HEX64_RE.match(khs):
                raise ValueError(f"invalid SHA-256 hex digest in key_hash_to_tenant: {kh!r}")
            if not SAFE_ID_RE.match(tvs):
                raise ValueError(f"invalid tenant_id in key_hash_to_tenant: {tv!r}")
            key_hash_to_tenant[khs] = tvs
    for spec in getattr(args, "tenant_key", None) or []:
        if "=" not in spec:
            raise ValueError("--tenant-key must have format tenant_id=secret")
        tvs, sec = spec.split("=", 1)
        tvs = tvs.strip()
        if not SAFE_ID_RE.match(tvs) or not sec:
            raise ValueError("invalid --tenant-key tenant_id or empty secret")
        khs = sha256_hex(sec.encode("utf-8"))
        key_hash_to_tenant[khs] = tvs
    for spec in getattr(args, "tenant_key_sha256", None) or []:
        if "=" not in spec:
            raise ValueError("--tenant-key-sha256 must have format tenant_id=sha256_hex")
        tvs, khs = spec.split("=", 1)
        tvs = tvs.strip()
        khs = khs.strip().lower()
        if not SAFE_ID_RE.match(tvs) or not HEX64_RE.match(khs):
            raise ValueError("invalid --tenant-key-sha256 entry")
        key_hash_to_tenant[khs] = tvs
    for khs in key_hash_to_tenant:
        if khs not in key_hashes:
            key_hashes.append(khs)

    upstream_key = pick(args.upstream_api_key, "upstream_api_key", "TRIPI_ROUTER_UPSTREAM_API_KEY", None, str)

    def _to_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("1", "true", "yes", "on")

    cli_enable_ckpt = True if getattr(args, "enable_ckpt_transfer", False) else None

    return RouterConfig(
        host=pick(args.host, "host", "TRIPI_ROUTER_HOST", "127.0.0.1", str),
        port=pick(args.port, "port", "TRIPI_ROUTER_PORT", 8080, int),
        replicas=replicas,
        allowed_key_hashes=key_hashes,
        key_hash_to_tenant=key_hash_to_tenant,
        upstream_api_key=upstream_key,
        probe_interval_s=pick(args.probe_interval, "probe_interval_s", "TRIPI_ROUTER_PROBE_INTERVAL", 2.0, float),
        probe_timeout_s=pick(args.probe_timeout, "probe_timeout_s", "TRIPI_ROUTER_PROBE_TIMEOUT", 1.0, float),
        max_backoff_s=pick(args.max_backoff, "max_backoff_s", "TRIPI_ROUTER_MAX_BACKOFF", 30.0, float),
        circuit_failure_threshold=pick(args.circuit_failures, "circuit_failure_threshold", "TRIPI_ROUTER_CIRCUIT_FAILURES", 2, int),
        circuit_open_s=pick(args.circuit_open, "circuit_open_s", "TRIPI_ROUTER_CIRCUIT_OPEN", 5.0, float),
        max_retries=pick(args.max_retries, "max_retries", "TRIPI_ROUTER_MAX_RETRIES", 2, int),
        connect_timeout_s=pick(args.connect_timeout, "connect_timeout_s", "TRIPI_ROUTER_CONNECT_TIMEOUT", 2.0, float),
        request_timeout_s=pick(args.request_timeout, "request_timeout_s", "TRIPI_ROUTER_REQUEST_TIMEOUT", 60.0, float),
        client_read_timeout_s=pick(getattr(args, "client_read_timeout", None), "client_read_timeout_s", "TRIPI_ROUTER_CLIENT_READ_TIMEOUT", DEFAULT_CLIENT_READ_TIMEOUT_S, float),
        max_concurrent_connections=pick(getattr(args, "max_connections", None), "max_concurrent_connections", "TRIPI_ROUTER_MAX_CONNECTIONS", DEFAULT_MAX_CONCURRENT_CONNECTIONS, int),
        max_chunk_trailer_lines=pick(getattr(args, "max_chunk_trailer_lines", None), "max_chunk_trailer_lines", "TRIPI_ROUTER_MAX_CHUNK_TRAILER_LINES", DEFAULT_MAX_CHUNK_TRAILER_LINES, int),
        max_chunk_trailer_bytes=pick(getattr(args, "max_chunk_trailer_bytes", None), "max_chunk_trailer_bytes", "TRIPI_ROUTER_MAX_CHUNK_TRAILER_BYTES", DEFAULT_MAX_CHUNK_TRAILER_BYTES, int),
        max_body_bytes=pick(args.max_body_bytes, "max_body_bytes", "TRIPI_ROUTER_MAX_BODY_BYTES", DEFAULT_MAX_BODY_BYTES, int),
        max_ckpt_body_bytes=pick(getattr(args, "max_ckpt_body_bytes", None), "max_ckpt_body_bytes", "TRIPI_ROUTER_MAX_CKPT_BODY_BYTES", DEFAULT_MAX_CKPT_BODY_BYTES, int),
        enable_ckpt_transfer=pick(cli_enable_ckpt, "enable_ckpt_transfer", "TRIPI_ROUTER_ENABLE_CKPT_TRANSFER", False, _to_bool),
        ckpt_peer_secret=pick(getattr(args, "ckpt_peer_secret", None), "ckpt_peer_secret", "TRIPI_ROUTER_CKPT_PEER_SECRET", None, str),
        ckpt_peer_id=pick(getattr(args, "ckpt_peer_id", None), "ckpt_peer_id", "TRIPI_ROUTER_CKPT_PEER_ID", "tripi-router", str),
        ckpt_link_bandwidth_mbps=pick(getattr(args, "ckpt_link_bandwidth_mbps", None), "ckpt_link_bandwidth_mbps", "TRIPI_ROUTER_CKPT_LINK_MBPS", 280.0, float),
        ckpt_rtt_handshake_ms=pick(getattr(args, "ckpt_rtt_handshake_ms", None), "ckpt_rtt_handshake_ms", "TRIPI_ROUTER_CKPT_RTT_MS", 0.9, float),
        ckpt_serdes_ms=pick(getattr(args, "ckpt_serdes_ms", None), "ckpt_serdes_ms", "TRIPI_ROUTER_CKPT_SERDES_MS", 15.0, float),
        ckpt_target_prefill_tps=pick(getattr(args, "ckpt_target_prefill_tps", None), "ckpt_target_prefill_tps", "TRIPI_ROUTER_CKPT_PREFILL_TPS", 45.97, float),
        ckpt_bytes_per_token=pick(getattr(args, "ckpt_bytes_per_token", None), "ckpt_bytes_per_token", "TRIPI_ROUTER_CKPT_BYTES_PER_TOK", 52224.0, float),
        ckpt_fixed_state_bytes=pick(getattr(args, "ckpt_fixed_state_bytes", None), "ckpt_fixed_state_bytes", "TRIPI_ROUTER_CKPT_FIXED_BYTES", 0, int),
        ckpt_transfer_win_margin=pick(getattr(args, "ckpt_transfer_margin", None), "ckpt_transfer_win_margin", "TRIPI_ROUTER_CKPT_MARGIN", DEFAULT_TRANSFER_MARGIN, float),
        ckpt_transfer_timeout_s=pick(getattr(args, "ckpt_transfer_timeout", None), "ckpt_transfer_timeout_s", "TRIPI_ROUTER_CKPT_TIMEOUT_S", 10.0, float),
        ckpt_encoding=pick(getattr(args, "ckpt_encoding", None), "ckpt_encoding", "TRIPI_ROUTER_CKPT_ENCODING", "json", str),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="TriPi X5 multi-board authenticated model-aware HTTP/SSE replica router"
    )
    p.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=None, help="Bind port (default: 8080)")
    p.add_argument("--config", default=None, help="Strict JSON router configuration file")
    p.add_argument(
        "--replica",
        action="append",
        default=[],
        help="Repeatable replica spec: id=b1,url=http://127.0.0.1:8081,models=m1;m2,max_inflight=4,weight=100",
    )
    p.add_argument("--api-key", default=None, help="Client bearer/API key (hashed to SHA-256 in memory)")
    p.add_argument("--api-keys-sha256", default=None, help="Comma-separated 64-hex SHA-256 client key digests")
    p.add_argument("--tenant-key", action="append", default=[], help="Repeatable verified tenant key mapping: tenant_id=secret")
    p.add_argument("--tenant-key-sha256", action="append", default=[], help="Repeatable verified tenant hash mapping: tenant_id=sha256_hex")
    p.add_argument("--upstream-api-key", default=None, help="Optional credential override for upstream replicas")
    p.add_argument("--probe-interval", type=float, default=None, help="Health/ready probe interval seconds")
    p.add_argument("--probe-timeout", type=float, default=None, help="Health/ready probe timeout seconds")
    p.add_argument("--max-backoff", type=float, default=None, help="Max exponential backoff seconds")
    p.add_argument("--circuit-failures", type=int, default=None, help="Consecutive failures to open circuit")
    p.add_argument("--circuit-open", type=float, default=None, help="Base circuit-breaker open duration seconds")
    p.add_argument("--max-retries", type=int, default=None, help="Max pre-first-byte retries across replicas")
    p.add_argument("--connect-timeout", type=float, default=None, help="Upstream connect timeout seconds")
    p.add_argument("--request-timeout", type=float, default=None, help="Upstream response timeout seconds")
    p.add_argument("--client-read-timeout", type=float, default=None, help="Client socket read timeout seconds")
    p.add_argument("--max-connections", type=int, default=None, help="Max concurrent client connections")
    p.add_argument("--max-chunk-trailer-lines", type=int, default=None, help="Max chunked transfer trailer lines")
    p.add_argument("--max-chunk-trailer-bytes", type=int, default=None, help="Max cumulative chunked trailer bytes")
    p.add_argument("--max-body-bytes", type=int, default=None, help="Max request body bytes")
    p.add_argument("--max-ckpt-body-bytes", type=int, default=None, help="Max checkpoint transfer HTTP body bytes")
    p.add_argument(
        "--enable-ckpt-transfer",
        action="store_true",
        help="Opt-in live cross-replica HTTP checkpoint migration when eval_economics() == TRANSFER",
    )
    p.add_argument("--ckpt-peer-secret", default=None, help="Shared >=16B HMAC secret for checkpoint transfer")
    p.add_argument("--ckpt-peer-id", default=None, help="Router peer ID for checkpoint export/import auth")
    p.add_argument("--ckpt-link-bandwidth-mbps", type=float, default=None, help="Effective inter-replica link MB/s")
    p.add_argument("--ckpt-rtt-handshake-ms", type=float, default=None, help="Inter-replica RTT+handshake ms")
    p.add_argument("--ckpt-serdes-ms", type=float, default=None, help="Checkpoint serdes overhead ms")
    p.add_argument("--ckpt-target-prefill-tps", type=float, default=None, help="Destination prefill tok/s")
    p.add_argument("--ckpt-bytes-per-token", type=float, default=None, help="Marginal KV bytes/token")
    p.add_argument("--ckpt-fixed-state-bytes", type=int, default=None, help="Fixed recurrent state bytes")
    p.add_argument("--ckpt-transfer-margin", type=float, default=None, help="Required speedup margin [0, 0.95)")
    p.add_argument("--ckpt-transfer-timeout", type=float, default=None, help="Checkpoint HTTP transfer timeout (s)")
    p.add_argument("--ckpt-encoding", choices=["json", "binary"], default=None, help="Checkpoint wire framing")
    p.add_argument(
        "--probe-economics",
        action="store_true",
        help="Print analytical transfer-vs-recompute & disaggregation curves for 1/2.5/10 Gbps Ethernet and exit",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON output for --probe-economics")
    p.add_argument("--margin", type=float, default=DEFAULT_TRANSFER_MARGIN, help="Transfer win margin for --probe-economics")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.probe_economics:
        report = build_economics_probe_report(margin=args.margin)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_economics_report_text(report))
        return 0

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s [tripi-router] %(message)s",
    )
    logger = logging.getLogger("tripi.replica_router")

    try:
        cfg = load_router_config(args)
    except Exception as exc:
        logger.error("configuration error: %s", exc)
        return 2

    pool = ReplicaPool(cfg, logger)
    srv = ReplicaRouterServer((cfg.host, cfg.port), cfg, pool, logger)
    pool.start_prober()

    shutdown_once = threading.Event()

    def handle_signal(signum: int, _frame: Any) -> None:
        if not shutdown_once.is_set():
            shutdown_once.set()
            logger.info("received signal %d; shutting down cleanly", signum)
            threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    actual_host, actual_port = srv.server_address[:2]
    logger.info(
        "listening on %s:%d replicas=%d auth=%s",
        actual_host,
        actual_port,
        len(cfg.replicas),
        "enabled" if cfg.allowed_key_hashes else "disabled",
    )
    try:
        srv.serve_forever(poll_interval=0.2)
    finally:
        pool.stop_prober()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
