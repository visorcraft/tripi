# Multi-Board Distributed Serving & Checkpoint Transfer (Phase 10 X5)

This guide specifies TriPi's multi-board serving architecture for CIX P1 (Sky1 / CD8180) deployments:

1. **Authenticated model-aware HTTP/SSE replica routing** (`tools/replica_router/router.py`) establishing the zero-transfer independent-replica baseline.
2. **Versioned cross-board checkpoint transfer manifests (`TCXT0001`)** (`csrc/tripi_ckpt_transfer.{h,c}`) with constant-time HMAC-SHA256 peer authentication, strict identity & layout validation, and fail-closed rejection of incomplete state or live device pointers.
3. **Transfer-vs-recompute, disaggregation, and pipeline crossover economics** (`tripi_ckpt_transfer_eval_economics()` and `router.py --probe-economics`) defining when each multi-board strategy earns its overhead and when independent replicas remain preferable.

> **Board-Agnostic Scope & Evidence Status:** All portable C11 sanitizer/TSan suites, AArch64 Cortex-A720 cross-checks, and loopback router tests run without hardware access. Live multi-board CIX P1 hardware measurements remain **`PENDING`** (see Section 5); analytical crossover curves use documented single-board CIX P1 prefill/decode rates from [`bench/scoreboard.json`](../bench/scoreboard.json) and never fabricate live multi-board results.

---

## 1. Architecture Overview

Scaling TriPi across multiple CIX P1 boards progresses through three strictly ordered stages:

| Stage | Strategy | Shared Runtime State | Default Policy |
|---|---|---|---|
| **Stage 1 (Baseline)** | **Independent Replicas + Model-Aware Locality Router** | None (each board owns local RAM, KV cache, NPU/GPU/VPU, and disk prefix index) | **Default** whenever transfer loses, prefix is warm, or state is incomplete/fixed-graph |
| **Stage 2 (Opt-In)** | **Authorized Prefix Checkpoint Transfer (`TCXT0001`)** | Verified host-serialized KV + complete recurrent/aux bytes over authenticated peer link | Opt-in only when `state_complete=true`, KV layout matches, and transfer beats local recompute with margin |
| **Stage 3 (Experimental)** | **Prefill/Decode Disaggregation & Pipeline Partitioning** | Cross-board KV handoff (disaggregation) or inter-stage activation hops (pipeline) | Separate opt-in experiments gated by measured transfer economics and concurrency/memory bounds |

---

## 2. Multi-Board Authenticated Model-Aware Replica Router (`tools/replica_router/router.py`)

`tools/replica_router/router.py` is a zero-dependency Python 3 (stdlib-only) HTTP/1.1 + SSE proxy designed to sit in front of two or more `tripi-server` instances running on separate processes or CIX P1 boards.

### 2.1 Core Guarantees

- **Health & Readiness Probing (`/health` + `/ready`) with Exponential Backoff & Circuit Breaker:**
  - Periodically probes each replica's `GET /health` and `GET /ready`. A replica is routable only when both return `200 OK` (respecting `tripi-server`'s H4 lifecycle where `/ready` returns `503` during `STARTING`, `DRAINING`, or `STOPPING`).
  - Failed probes and pre-emission transport errors increase the probe backoff exponentially (`probe_interval_s * 2^(failures - 1)`, capped at `max_backoff_s`) and trip the replica's circuit breaker to `OPEN` once `circuit_failure_threshold` is reached.
  - Once the circuit cooldown elapses, the replica transitions through `HALF_OPEN` and returns to `CLOSED` only after healthy `/health` + `/ready` probes succeed.
- **Model-Aware + Prefix-Locality Consistent Hashing:**
  - Extracts `model` (JSON body `"model"`, `X-TriPi-Model`, or query parameter), `tenant` (`X-Tenant-ID` or redacted SHA-256 fingerprint of the authenticated token), and `prefix_digest` (`X-TriPi-Prefix-Digest` or deterministic SHA-256 over the stable system prompt + opening turn).
  - Filters replicas serving `model` (returning `404` when no configured replica serves that model) and ranks healthy candidates on a deterministic SHA-256 consistent-hash ring keyed by `(model, tenant, prefix_digest)` so multi-turn follow-ups stick to the warm replica holding their KV prefix.
- **Per-Replica Concurrency Caps & Admission Backpressure:**
  - Each replica enforces an atomic `max_inflight` cap. If the primary replica is saturated, admission spills to the next healthy replica on the consistent-hash ring; if all healthy model-matching replicas are full, the router immediately returns `503 Service Unavailable` with `Retry-After: 1` without unbounded queueing.
- **Bounded Pre-First-Byte Retries ONLY (Zero Post-First-Byte Retries):**
  - If a replica fails before the first HTTP response byte is emitted to the client (connection refused, socket drop before headers, or retryable `502`/`503`/`504`), the router marks the failure and retries up to `--max-retries` times against alternate healthy replicas.
  - Once the first response byte (status/headers/SSE chunk) has been written to the client (`first_byte_sent = True`), **strictly zero retries ever occur**. Mid-stream upstream failures terminate the client stream without sending a synthetic `0\r\n\r\n` terminator so clients observe truncation rather than duplicate tokens or silent corruption.
- **Immediate Client-Disconnect Cancellation Propagation:**
  - A per-request `ClientDisconnectWatcher` monitors the client TCP socket with `select()` + `MSG_PEEK` throughout both prefill wait (before first byte) and SSE chunk streaming. On client disconnect, the router immediately shuts down and closes the raw upstream TCP socket so the downstream `tripi-server` cancels its active inference slot promptly and releases its `inflight` lease.
- **Authentication & Redacted Logging:**
  - Validates `Authorization: Bearer <token>` and `X-API-Key: <token>` before reading request bodies, rejecting conflicting/duplicate credentials (`400`) and invalid/missing credentials (`401` + `WWW-Authenticate: Bearer`) using constant-time SHA-256 digest matching (`hmac.compare_digest` across all configured keys).
  - Forwards credentials cleanly to replicas (or applies `--upstream-api-key` override) while strictly redacting `Authorization`, `X-API-Key`, cookies, and peer secrets (`[REDACTED]`) in every log line and in `/router/status`.

### 2.2 Configuration Precedence & Quickstart

Precedence follows TriPi's standard order (highest to lowest):

1. Explicit CLI flags (`--host`, `--port`, `--replica`, `--api-key`, `--api-keys-sha256`, `--max-retries`, etc.)
2. Strict JSON configuration file (`--config <path>`; unknown keys rejected fail-closed)
3. Environment variables (`TRIPI_ROUTER_HOST`, `TRIPI_ROUTER_PORT`, `TRIPI_ROUTER_API_KEY`, `TRIPI_ROUTER_UPSTREAM_API_KEY`, `TRIPI_ROUTER_PROBE_INTERVAL`, `TRIPI_ROUTER_MAX_RETRIES`, etc.)
4. Built-in safe defaults (`127.0.0.1:8080`, `max_retries=2`, `probe_interval=2.0s`, `max_body_bytes=16 MiB`)

```bash
# Example: 2 independent CIX P1 boards behind authenticated locality routing
python3 tools/replica_router/router.py \
  --host 127.0.0.1 --port 8080 \
  --api-keys-sha256 "$(printf '%s' "$CLIENT_KEY" | sha256sum | awk '{print $1}')" \
  --replica id=board-a,url=http://192.0.2.11:8080,models=smolswarm-9b;qwen3-30b-a3b,max_inflight=4 \
  --replica id=board-b,url=http://192.0.2.12:8080,models=smolswarm-9b;qwen3-30b-a3b,max_inflight=4 \
  --probe-interval 2.0 --circuit-failures 2 --max-retries 2

# Analytical transfer-vs-recompute & disaggregation crossover probe (offline)
python3 tools/replica_router/router.py --probe-economics
python3 tools/replica_router/router.py --probe-economics --json
```

---

## 3. Versioned Checkpoint Transfer Manifest (`TCXT0001`, `csrc/tripi_ckpt_transfer.{h,c}`)

`csrc/tripi_ckpt_transfer.{h,c}` defines the versioned cross-board transfer manifest (`TCXT0001`, `format_version = 1`) composing cleanly atop `csrc/tripi_kv_profile.h`, `csrc/tripi_hash.h`, and `csrc/tripi_json.h`.

### 3.1 Bound Manifest Fields

Every `TCXT0001` manifest binds all compatibility, isolation, completeness, and freshness invariants:

| Category | Fields | Validation Rule |
|---|---|---|
| **Version & Flags** | `magic` (`"TCXT0001"`), `format_version` (`1`), `flags`, `state_complete` | Reject wrong magic/version, unknown flag bits, `state_complete == false`, and any forbidden device-pointer flag |
| **Model & Adapters** | `model_sha256`, `tokenizer_sha256`, `adapter_sha256` | Exact 64-hex SHA-256 match (adapters hashed over ordered `(adapter_sha256, scale)` pairs) |
| **KV Layout Identity** | `kv_layout` (`TriPiKvProfileIdentity` / `TriPiKvCheckpointHeader`) | Validated via `tripi_kv_profile_ckpt_compatible()` covering codec, `tmax`, `swa_window`, `sink_tokens`, `recent_bf16_cap`, layer/head geometry, fixed-graph flags, and canonical `layout_digest` |
| **Token Prefix** | `n_tokens`, `prefix_tokens_sha256` | Exact token count (`0 < n_tokens <= tmax`, `n_tokens == kv_layout.saved_tokens`) and SHA-256 over canonical LE `int32_t` prefix tokens |
| **State Completeness** | `aux_state_sha256`, `recurrent_state_sha256`, `kv_payload_bytes`, `aux_state_bytes`, `recurrent_state_bytes`, `payload_sha256` | Full host-serialized payload length + SHA-256 verified; destination models with `recurrent_state_bytes > 0` fail closed if recurrent state is absent or mismatched |
| **Isolation & Freshness** | `tenant_id`, `source_peer_id`, `created_unix_ms`, `generation`, `page_id` | Constant-time tenant match, optional peer allowlist, monotonic `generation >= min_generation`, bounded TTL/clock skew, plus thread-safe `TriPiCkptGenerationGuard` replay rejection |
| **Peer Authentication** | `hmac_sha256` | RFC 2104 HMAC-SHA256 over canonical transcript of all header fields + `payload_sha256` using shared peer secret (`>= 16` bytes), verified in constant time (`tripi_ckpt_ct_eq`); key buffers scrubbed before return |

### 3.2 Fail-Closed Prohibitions & Typed Error Codes

- **Zero Live Device Pointer Migration:** `TRIPI_CKPT_FLAG_LIVE_DEVICE_PTR`, `TRIPI_CKPT_FLAG_LIVE_VULKAN_HANDLE`, `TRIPI_CKPT_FLAG_LIVE_AIPU_HANDLE`, and `TRIPI_CKPT_FLAG_LIVE_VPU_HANDLE` (as well as forbidden JSON keys such as `"live_device_ptr"`, `"vulkan_handle"`, `"aipu_handle"`, `"vpu_handle"`) are unconditionally rejected on sign, JSON serialize, JSON parse, and verify with `TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN`. Only host-serialized tensor bytes may cross boards.
- **Zero Partial/Incomplete State Transfer:** `state_complete == false` or missing recurrent/auxiliary state for a hybrid model returns `TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE`, forcing local recompute on the destination board.
- **Strict JSON Wire Parsing:** `tripi_ckpt_transfer_from_json()` uses `TRIPI_JSON_PARSE_STRICT` (rejecting duplicate keys, embedded NULs, invalid UTF-8, non-exact numbers, trailing bytes, and any unknown schema keys).
- **Transport Security:** Manifest HMAC-SHA256 authenticates integrity and peer origin, and must be paired with encrypted peer transport (mutual TLS or WireGuard/VPN between CIX P1 boards) so tenant KV activations remain confidential in transit.

| Error Code | Trigger |
|---|---|
| `TRIPI_CKPT_XFER_ERR_MAGIC_OR_VERSION` | Wrong magic (`!= "TCXT0001"`) or unsupported `format_version` |
| `TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN` | Live device/GPU/Vulkan/AIPU/VPU pointer flag or JSON field present |
| `TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE` | `state_complete == false` or missing required recurrent/aux state |
| `TRIPI_CKPT_XFER_ERR_AUTH_FAILED` | Tampered header field, wrong shared secret, or forged HMAC tag |
| `TRIPI_CKPT_XFER_ERR_PAYLOAD_HASH_MISMATCH` | Payload byte length or SHA-256 differs from signed manifest |
| `TRIPI_CKPT_XFER_ERR_MODEL_MISMATCH` | `model_sha256` differs from destination board model |
| `TRIPI_CKPT_XFER_ERR_TOKENIZER_MISMATCH` | `tokenizer_sha256` differs from destination tokenizer |
| `TRIPI_CKPT_XFER_ERR_ADAPTER_MISMATCH` | Active LoRA adapter composition/order/scales differ |
| `TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH` | Codec, `tmax`, window, sink, fixed-graph, or geometry mismatch |
| `TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH` | Prefix token count or exact token SHA-256 mismatch |
| `TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH` | Auxiliary or recurrent state hash mismatch |
| `TRIPI_CKPT_XFER_ERR_TENANT_MISMATCH` | Cross-tenant transfer attempt rejected |
| `TRIPI_CKPT_XFER_ERR_STALE_GENERATION` | Stale/replayed generation, expired TTL, or excessive clock skew |
| `TRIPI_CKPT_XFER_ERR_PEER_UNTRUSTED` | `source_peer_id` does not match expected peer |

---

## 4. Transfer-vs-Recompute, Disaggregation & Pipeline Crossover Rules

Both `tripi_ckpt_transfer_eval_economics()` (`csrc/tripi_ckpt_transfer.c`) and `router.py --probe-economics` evaluate identical closed-form latency equations:

- **Wire time:** `T_wire_ms = total_bytes / (link_bandwidth_mbps * 1000.0)` (`link_bandwidth_mbps` in MB/s = $10^6$ B/s)
- **Total transfer time:** `T_transfer_ms = rtt_handshake_ms + serdes_ms + T_wire_ms`
- **Local recompute time:** `T_recompute_ms = local_prefill_overhead_ms + (1000.0 * prefix_tokens) / target_prefill_tps`
- **Per-token marginal costs:** `c_recomp = 1000.0 / target_prefill_tps` ms/tok vs. `c_xfer = bytes_per_token / (link_bandwidth_mbps * 1000.0)` ms/tok
- **Margin-adjusted break-even prefix length** (with default `margin = 0.15`, requiring transfer to be at least 15% faster than local recompute):
  - If `(1 - margin) * c_recomp <= c_xfer`: transfer **never** breaks even asymptotically -> **`INDEPENDENT_REPLICA`**.
  - Otherwise: `N_breakeven = (rtt_handshake_ms + serdes_ms + fixed_state_wire_ms - (1 - margin) * local_prefill_overhead_ms) / ((1 - margin) * c_recomp - c_xfer)`.

### 4.1 Decision Policy (Prefer Independent Replicas Whenever Transfer Loses)

1. **`INDEPENDENT_REPLICA`:** Selected whenever (a) an independent replica already holds the warm prefix via locality routing, OR (b) link bandwidth per token cannot outpace local prefill with margin (`!can_break_even_with_margin`).
2. **`RECOMPUTE_LOCAL`:** Selected whenever (a) `state_complete == false`, (b) `kv_layout_compatible == false` (for example, static fixed-graph `.tnpu` KV rings), OR (c) the link can break even at long contexts but the current request's `prefix_tokens` lies below the margin-adjusted break-even threshold.
3. **`TRANSFER`:** Selected only when `state_complete == true`, `kv_layout_compatible == true`, no warm replica holds the prefix, and `T_transfer_ms <= (1 - margin) * T_recompute_ms`.

### 4.2 Analytical Crossover Reference Across CIX P1 Link Speeds

Generated directly by `python3 tools/replica_router/router.py --probe-economics` using documented single-board CIX P1 prefill/decode rates from `bench/scoreboard.json` (`1 Gbps` ~ `112 MB/s`, `2.5 Gbps` ~ `280 MB/s`, `10 Gbps` ~ `1,125 MB/s` effective TCP payload; **analytical only — multi-board hardware gate is `PENDING`**):

| Model Profile (Single-Board Baseline) | KV Size / Layout | `1 Gbps` (`112 MB/s`) @ `N=2048` | `2.5 Gbps` (`280 MB/s`) @ `N=2048` | `10 Gbps` (`1,125 MB/s`) @ `N=2048` | Guidance |
|---|---|---|---|---|---|
| `gemma4-fast-accel-plain` (`656.5 pp`, `27.5 tg`) | `9.8 KiB/tok` F16 (`.tnpu` fixed ring) | `RECOMPUTE_LOCAL` (transfer disabled) | `RECOMPUTE_LOCAL` (transfer disabled) | `RECOMPUTE_LOCAL` (transfer disabled) | Fixed-graph `.tnpu` ring locks cross-board transfer; scale with **independent replicas**. |
| `qwen3-30b-a3b-cpu-plain` (`71.8 pp`, `17.5 tg`) | `51.0 KiB/tok` Q8_0 (dynamic) | `TRANSFER` (`974` vs `28,532 ms`) | `TRANSFER` (`398` vs `28,532 ms`) | `TRANSFER` (`108` vs `28,532 ms`) | Cold multi-kilotoken prefix transfer wins strongly; warm prefixes still prefer locality routing. |
| `smolswarm-9b-accel-plain` (`46.0 pp`, `8.9 tg`) | `17.0 KiB/tok` Q8_0 + `2 MiB` GDN | `TRANSFER` (`356` vs `44,551 ms`) | `TRANSFER` (`151` vs `44,551 ms`) | `TRANSFER` (`46` vs `44,551 ms`) | Requires complete GDN recurrent state snapshot (`state_complete=true`); disabled if GDN state is omitted. |
| `qwen3.8-27b-accel-plain` (`17.1 pp`, `2.5 tg`) | `64.0 KiB/tok` F16 + `4 MiB` GDN | `TRANSFER` (`1,255` vs `119,487 ms`) | `TRANSFER` (`510` vs `119,487 ms`) | `TRANSFER` (`136` vs `119,487 ms`) | Slow prefill makes authorized cold-prefix transfer highly advantageous on `>= 1 Gbps`. |
| `high-prefill-f16-stress` (`600.0 pp`, `30.0 tg`) | `256.0 KiB/tok` F16 (dense) | `INDEPENDENT_REPLICA` (`4,813` vs `3,413 ms`, break-even `NEVER`) | `TRANSFER` (`1,933` vs `3,413 ms`, break-even `33 tok`) | `TRANSFER` (`490` vs `3,413 ms`, break-even `11 tok`) | On `1 Gbps`, dense F16 KV transfer loses at every prefix length -> **independent replicas**. |

### 4.3 Disaggregation & Pipeline Partitioning Guardrails

- **Prefill/Decode Disaggregation:** Every request pays a mandatory KV transfer stall (`T_transfer_ms`) between prefill and decode boards (e.g., `~974 ms` on `1 Gbps` vs `~108 ms` on `10 Gbps` for `N=2048` Qwen3-30B-A3B). Disaggregation is therefore **off by default** and only becomes useful at high request concurrency where long prefills cause unacceptable inter-token latency (ITL) spikes on co-located decode streams AND the inter-board link is `>= 2.5–10 Gbps` with complete transferable KV/recurrent state.
- **Pipeline Partitioning:** Splitting layers across `P` boards introduces `2 * (P - 1)` network activation hops per decode token (`~2.55 ms/tok` at `1 Gbps`, `~1.01 ms/tok` at `10 Gbps` for `P = 2`) plus `B = 1` pipeline bubbles leaving `(P - 1)/P` of boards idle during single-stream decode. Keep pipeline partitioning **disabled** for any model that fits in single-board 32 GB RAM; evaluate it only when a model exceeds single-board memory (as an alternative to NVMe streaming) or when sustained batch concurrency `>= 2 * P` fills pipeline stages.

---

## 5. Verification & Multi-Board CIX P1 Hardware Gate

### 5.1 Portable Host Verification (Run Locally / CI)

```bash
# 1. C++17 header compatibility
g++ -std=c++17 -Wall -Wextra -Werror -Icsrc -x c++ -fsyntax-only csrc/tripi_ckpt_transfer.h

# 2. Checkpoint transfer manifest & economics unit suite (ASan + UBSan + LSan)
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
    tests/host/test_distributed_unit.c csrc/tripi_ckpt_transfer.c \
    csrc/tripi_kv_profile.c csrc/tripi_hash.c csrc/tripi_json.c \
    -pthread -lm -o /tmp/test_distributed_unit_asan && \
    ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
    UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
    /tmp/test_distributed_unit_asan && rm -f /tmp/test_distributed_unit_asan

# 3. Checkpoint transfer manifest & generation guard concurrency suite (TSan)
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
    tests/host/test_distributed_unit.c csrc/tripi_ckpt_transfer.c \
    csrc/tripi_kv_profile.c csrc/tripi_hash.c csrc/tripi_json.c \
    -pthread -lm -o /tmp/test_distributed_unit_tsan && \
    TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
    /tmp/test_distributed_unit_tsan && rm -f /tmp/test_distributed_unit_tsan

# 4. Loopback multi-replica HTTP/SSE router integration suite
python3 tests/host/test_replica_router_unit.py

# 5. AArch64 Cortex-A720 cross-compilation check
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc \
    -c csrc/tripi_ckpt_transfer.c -o /tmp/chk_tripi_ckpt_transfer_$$.o && \
    rm -f /tmp/chk_tripi_ckpt_transfer_$$.o
```

### 5.2 Multi-Board CIX P1 Hardware Gate Record

```yaml
# Execute on two trusted CIX P1 (Sky1 / CD8180) boards over measured Ethernet
# (1 Gbps / 2.5 Gbps / 10 Gbps) with ./scripts/perf_mode.sh on (and exit trap
# restoring ./scripts/perf_mode.sh off). Never use SIGKILL on GPU-active servers.
hardware_gate_record:
  feature: "Phase 10 X5 - Multi-board replica routing & checkpoint transfer manifest"
  status: PENDING # Allowed values: PENDING | FAILED | MEASURED
  commit_sha: TBD
  boards:
    count: 2
    soc: "CIX P1 (Sky1 / CD8180)"
    interconnect: "TBD (1 Gbps / 2.5 Gbps / 10 Gbps Ethernet)"
  scenarios:
    independent_replicas_baseline: PENDING
    lost_worker_pre_byte_failover: PENDING
    mid_stream_no_duplicate_retry: PENDING
    incompatible_model_and_stale_page_rejection: PENDING
    live_transfer_vs_recompute_crossover: PENDING
    disaggregation_and_pipeline_probes: PENDING
```
