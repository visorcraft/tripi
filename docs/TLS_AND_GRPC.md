# Native TLS & Optional gRPC Transport Extension (`H6`)

TriPi supports external TLS termination behind a reverse proxy by default, plus an optional runtime-loaded native TLS module (`csrc/tripi_tls.{h,c}`) and an optional zero-core-dependency gRPC gateway (`tools/grpc_gateway/`) for CIX P1 (Sky1 / CD8180) and Linux serving deployments.

Neither native TLS nor gRPC adds a mandatory compile-time or runtime dependency to `libtripi_engine`, `tripi-cli`, or plaintext `tripi-server`.

---

## 1. External Termination vs Optional Native TLS

| Deployment Mode | When to Use | Core Binary Dependencies |
|---|---|---|
| **External termination** (default) | Recommended behind nginx, Caddy, HAProxy, Envoy, or a local loopback mesh on CIX P1. Keeps HTTP/1.1 plaintext on `127.0.0.1` and offloads ACME, HTTP/2/HTTP/3 edge termination, and WAF policy. | None (`libssl` is never loaded). |
| **Optional native TLS** (`tripi_tls`) | Direct LAN/appliance deployments without a reverse proxy, or mTLS between authenticated CIX P1 peers (e.g. X5 checkpoint transfer / remote admin). | Zero compile-time headers/links. Loads platform `libssl` + `libcrypto` dynamically via `dlopen`/`dlsym` **only** when TLS is explicitly configured. |

### Runtime Library Resolution
When TLS is configured, `tripi_tls` resolves a version-matched pair using `RTLD_NOW | RTLD_LOCAL` (never mixing major ABI versions across `libssl` and `libcrypto`):
1. `libssl.so.3` + `libcrypto.so.3` (OpenSSL 3.x — standard on Debian/Ubuntu ARM64 CIX P1 images)
2. `libssl.so.4` + `libcrypto.so.4` (OpenSSL 4.x)
3. `libssl.so.1.1` + `libcrypto.so.1.1` (legacy LTS systems)

When TLS is **not** configured, `dlopen` is never invoked and plaintext startup succeeds even on minimal systems with no OpenSSL installed.

---

## 2. Configuration, Precedence & Fail-Closed Startup Rules

Configuration follows the authoritative TriPi precedence rule:
`explicit CLI/API > config file > TRIPI_TLS_* env > disabled default`.

| Option | Env Variable | Default | Rules |
|---|---|---|---|
| `--tls-cert <path>` | `TRIPI_TLS_CERT` | unset (TLS off) | PEM certificate or full chain; must be a readable non-empty regular file. |
| `--tls-key <path>` | `TRIPI_TLS_KEY` | unset (TLS off) | PEM private key matching `--tls-cert`. |
| `--tls-ca <path>` | `TRIPI_TLS_CA` | unset | Optional PEM CA bundle (required when mTLS client cert verification is enabled). |
| `--tls-min-version <ver>` | `TRIPI_TLS_MIN_VERSION` | `1.2` | Accepts `1.2` (`TLS1.2`/`TLSv1.2`) or `1.3` (`TLS1.3`/`TLSv1.3`). TLS 1.0, TLS 1.1, and SSLv3 are rejected unconditionally. |
| `--tls-handshake-timeout-ms <ms>` | `TRIPI_TLS_HANDSHAKE_TIMEOUT_MS` | `5000` | Bounded integer in `[100, 60000]`. |

### Fail-Closed Startup Guarantees
When any TLS option is explicitly set, `tripi_tls_ctx_create()` **fails startup closed** (never downgrading silently to plaintext) on:
- Partial credentials (`--tls-cert` without `--tls-key`, `--tls-key` without `--tls-cert`, or `require_client_cert` without `--tls-ca`).
- Unavailable `libssl`/`libcrypto` or missing required symbols (`TRIPI_TLS_ERR_NO_LIBRARY`).
- Missing, empty, unreadable, non-regular, or corrupt PEM certificate, private key, or CA bundle.
- Certificate/private-key mismatch (`SSL_CTX_check_private_key() != 1` -> `TRIPI_TLS_ERR_KEY_MISMATCH`).
- Expired leaf certificate (`notAfter <= now` -> `TRIPI_TLS_ERR_CERT_EXPIRED`) or not-yet-valid leaf certificate (`notBefore > now` -> `TRIPI_TLS_ERR_CERT_NOT_YET_VALID`).
- Unsupported protocol floors below TLS 1.2.

Every TLS context disables TLS compression (`SSL_OP_NO_COMPRESSION`), disables TLS 1.0/1.1, enforces `SSL_CTRL_SET_MIN_PROTO_VERSION >= TLS 1.2`, enables `SSL_MODE_ENABLE_PARTIAL_WRITE | SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER | SSL_MODE_AUTO_RETRY`, and negotiates ALPN `http/1.1`.

---

## 3. Unified Transport Ops & Bounded Handshakes

`TriPiTransportOps` (`csrc/tripi_tls.h`) provides a single read/write/poll/shutdown/destroy interface for both plaintext sockets (`tripi_transport_init_plain`) and TLS connections (`tripi_transport_init_tls`) across HTTP, SSE, and NDJSON paths:

- **Bounded handshake deadlines:** `tripi_tls_accept()` drives non-blocking `SSL_accept()` with a monotonic `CLOCK_MONOTONIC` deadline (`--tls-handshake-timeout-ms`) and honors `shutdown_flag` / `stop_efd` wakeups so stalled clients cannot tie up listener workers.
- **`SSL_pending()`-aware polling:** `tripi_transport_poll()` checks `SSL_pending(ssl) > 0` before calling `poll(2)` on `POLLIN`, ensuring decrypted bytes already buffered in OpenSSL record layers are never stranded waiting on the underlying socket.
- **Partial write & backpressure propagation:** `tripi_transport_write_all()` handles `SSL_ERROR_WANT_READ` / `SSL_ERROR_WANT_WRITE` / `EAGAIN` under a single monotonic write deadline and reports `TRIPI_TP_IO_TIMEOUT`, `TRIPI_TP_IO_SHUTDOWN`, `TRIPI_TP_IO_EOF`, or `TRIPI_TP_IO_ERROR`.

---

## 4. Live Certificate Rotation & Graceful Drain

`tripi_tls_ctx_reload(ctx, new_cfg_or_NULL, err_buf, err_cap)` rotates certificates without interrupting active streams:

1. **Out-of-lock build & validation:** The candidate `TriPiTlsBundle` (wrapping the new `SSL_CTX`, generation counter, subject DN, SHA-256 fingerprint, and atomic `refcount`) is loaded and fully validated (cert/key match, expiry, CA, protocol floor) completely **outside** `ctx->mu`.
2. **Failure preservation:** If validation fails for any reason (missing file, corrupt PEM, mismatched key, expired cert), the candidate is discarded, `reloads_failed` increments, and the existing live `ctx->current` bundle continues serving uninterrupted.
3. **Atomic swap with ref-counted old context:** On success, `ctx->current` swaps atomically under `ctx->mu` and drops the context's reference on the previous bundle. Active HTTP/SSE/NDJSON streams retain their own `TriPiTlsBundle` reference and finish cleanly on the old `SSL_CTX`; the old `SSL_CTX` is freed automatically when its last stream closes. New connections immediately observe the rotated certificate.
4. **Clean teardown:** `tripi_tls_ctx_begin_shutdown()` rejects new accepts and reloads; `tripi_tls_ctx_wait_drain()` waits on a `CLOCK_MONOTONIC` condition variable until `active_conns == 0` or the grace timeout elapses; `tripi_tls_ctx_destroy()` releases the context safely without use-after-free or leaks.

---

## 5. Optional gRPC Gateway Extension

The optional gRPC extension lives under `tools/grpc_gateway/`:

- **`tools/grpc_gateway/tripi_inference.proto`**: Versioned `tripi.inference.v1.TriPiInferenceService` defining `Generate`, `GenerateStream`, `Embed`, `Health`, and `Ready`.
- **`tools/grpc_gateway/gateway.py`**: Zero-core-dependency Python 3 adapter bridging gRPC/HTTP requests to `tripi-server` HTTP/1.1 (`/v1/chat/completions`, `/v1/embeddings`, `/health`, `/ready`).

### Operational Guarantees
- **Auth & correlation propagation:** Validates and forwards `Authorization`, `X-API-Key` (rejecting conflicting credentials and CRLF header injection), `X-Tenant-Id`, and bounded `X-Request-ID`.
- **Deadline forwarding:** Parses gRPC `grpc-timeout` (`H`/`M`/`S`/`m`/`u`/`n`) into a remaining monotonic budget, applies socket deadlines, clamps `tripi_queue_timeout_ms`, and maps expiration to `DEADLINE_EXCEEDED` (4).
- **Cancellation:** Closes the upstream HTTP connection immediately on client abort so `tripi-server` cancels the active scheduler slot, returning `CANCELLED` (1).
- **Backpressure & status mapping:** Enforces `--max-inflight` with `RESOURCE_EXHAUSTED` (8) + `Retry-After: 1` while keeping `Health` and `Ready` probes exempt from inference saturation. Maps HTTP `400/401/403/404/408/429/500/503` to canonical gRPC status codes.

### Local Verification Commands
```bash
python3 tools/grpc_gateway/gateway.py --dry-run
python3 tools/grpc_gateway/gateway.py --self-test
```

---

## 6. CIX P1 Interoperability & Overhead Benchmark Plan

> **Hardware Status: `PENDING`** — Host verification (ASan+UBSan+LSan, TSan, loopback TLS 1.2/1.3, rotation, handshake timeout, and gRPC gateway `--self-test`) passes on x86_64. Real CIX P1 (Sky1 / CD8180) serving overhead numbers have **not** been measured yet and must be collected on a trusted board using `./scripts/perf_mode.sh on` (with an `EXIT INT TERM` trap restoring `./scripts/perf_mode.sh off`).

| Measurement | Control | Candidate | Metrics to Record | CIX P1 Status |
|---|---|---|---|---|
| **Plaintext vs Native TLS (TLS 1.3 / 1.2)** | `tripi-server` HTTP/1.1 loopback plaintext | `tripi-server` with `--tls-cert`/`--tls-key` (`libssl.so.3`) | Handshake p50/p95 ms, TTFT delta ms, SSE token-chunk CPU %, RSS delta MiB | `PENDING` |
| **Native TLS vs External Reverse Proxy** | `tripi-server` behind nginx/Caddy loopback termination | `tripi-server` native `tripi_tls` | End-to-end p50/p95 latency, aggregate tok/s at 8 concurrent streams, total process RSS | `PENDING` |
| **Direct HTTP/1.1 vs gRPC Gateway** | Direct authenticated `/v1/chat/completions` & `/v1/embeddings` | `tools/grpc_gateway/gateway.py` -> `tripi-server` | Per-RPC serialization overhead ms, streaming first-chunk delta ms, cancellation latency ms | `PENDING` |
| **Live Certificate Rotation Under Load** | 8 active SSE streams during `tripi_tls_ctx_reload` | Same workload with 100 new TLS accepts post-reload | Zero dropped active streams, 100% new connections observing gen+1 cert, zero RSS growth | `PENDING` |
| **Interoperability Matrix** | `curl --http1.1`, OpenAI Python SDK, Ollama CLI, `openssl s_client -alpn http/1.1` | Native TLS + gRPC gateway clients | Protocol negotiation (`TLSv1.3`/`TLSv1.2`, ALPN `http/1.1`), error status parity | `PENDING` |
