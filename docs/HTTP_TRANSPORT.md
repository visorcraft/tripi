# TriPi HTTP/1.0 & HTTP/1.1 Transport Guide

TriPi serves OpenAI-compatible (`/v1/*`) and Ollama-compatible (`/api/*`) APIs through its pure-C HTTP/1.0 & HTTP/1.1 transport in `csrc/tripi_server_http.{h,c}` (coordinated with `csrc/tripi_server_lifecycle.{h,c}`).

The transport separates pure incremental byte-stream parsing (`TriPiHttpParser`, zero socket I/O) from connection state (`TriPiHttpConn`) and thread-safe connection-pool idle eviction (`TriPiHttpConnPool`).

---

## 1. Incremental Chunked Request Body Decoding (`Transfer-Encoding: chunked`)

TriPi decodes `Transfer-Encoding: chunked` request bodies incrementally across arbitrary socket read splits (down to 1-byte reads) per RFC 9112 §6.1, §6.3, and §7.1.

### Transfer-Encoding Validation Rules

| Condition | HTTP Status | Parser Error | Connection Disposition |
|---|---:|---|---|
| `Transfer-Encoding: chunked` (HTTP/1.1, no `Content-Length`) | Accepted | `TRIPI_HTTP_ERR_NONE` | Parsed incrementally in Phase 3 |
| `Transfer-Encoding` combined with `Content-Length` (either order) | `400` | `TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING` | Closed immediately |
| `Transfer-Encoding` on an `HTTP/1.0` request | `400` | `TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING` | Closed immediately |
| Duplicate `chunked` coding (single or multiple `Transfer-Encoding` headers) | `400` | `TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING` | Closed immediately |
| Invalid order (`chunked` not final, e.g. `chunked, gzip`) | `400` | `TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING` | Closed immediately |
| Parameters attached to `chunked` (e.g. `chunked;q=1`) or empty list items | `400` | `TRIPI_HTTP_ERR_AMBIGUOUS_FRAMING` | Closed immediately |
| Unknown/unsupported coding (e.g. `gzip`, `deflate`, `br`, `gzip, chunked`) | `501` | `TRIPI_HTTP_ERR_UNSUPPORTED_TE` | Closed immediately |

### Chunk Framing, Extensions, Size Bounds, and Trailers

- **Bounded hex chunk sizes:** `1..16` hex digits (`TRIPI_HTTP_MAX_CHUNK_HEX_DIGITS`), strictly overflow-checked against `UINT64_MAX`, `INT64_MAX`, and `SIZE_MAX - 1`. Leading/trailing bare whitespace, sign prefixes, `0x` prefixes, or overflow fail closed with `400 Bad Request` (`TRIPI_HTTP_ERR_INVALID_CHUNK`).
- **Chunk extensions:** Optional `;name` / `;name=token` / `;name="quoted-string"` syntax is strictly validated per RFC 9112 §7.1.1 inside a `4096`-byte chunk-line ceiling (`TRIPI_HTTP_MAX_CHUNK_LINE_BYTES`). Malformed extensions or unterminated quoted strings fail with `400`.
- **Strict CRLF delimiters:** Every chunk-size line, chunk-data block, and trailer line must be terminated by exact `\r\n` (bare `\r`, bare `\n`, extra trailing octets, or embedded `NUL` in framing fail with `400`). Binary data (including `NUL`, `\r`, `\n`) inside `chunk-data` is preserved verbatim.
- **Cumulative body ceiling:** Every chunk header is checked against `max_body_bytes` (default `32 MiB`, configurable via `--max-body-mb <1..4096>`) **before** growing the decoded body buffer. Exceeding the cumulative ceiling returns `413 Payload Too Large` immediately, frees any partial buffer, and closes the connection.
- **Bounded trailer section:** Limited to `16 KiB` (`TRIPI_HTTP_MAX_TRAILER_BYTES`) and `32` fields (`TRIPI_HTTP_MAX_TRAILERS`). Overflow returns `431 Request Header Fields Too Large`.
- **Forbidden security and framing trailers (strict `400`):** Trailers can **never** alter credentials, tenant identity, host, request ID, or framing. The following trailer field names (case-insensitive) are unconditionally rejected with `400 Bad Request` (`TRIPI_HTTP_ERR_FORBIDDEN_TRAILER`):
  - `Authorization`, `X-API-Key`, `Host`, `Content-Length`, `Transfer-Encoding`, `X-TriPi-Tenant`, `X-Tenant-Id`, `Connection`, `Keep-Alive`, `Trailer`, `TE`, `Expect`, `Upgrade`, `Proxy-Authenticate`, `Proxy-Authorization`, `WWW-Authenticate`, `X-Request-ID`, `Content-Type`, `Content-Encoding`, `Content-Range`, `Range`, `Origin`, `Access-Control-Request-Method`, `Access-Control-Request-Headers`.
  - Benign trailers (e.g. `X-Checksum`, `Digest`, `Server-Timing`) are syntax-checked, counted in `req.trailer_count`, and ignored without mutating request headers or security context.

---

## 2. `Expect: 100-continue` Gating

TriPi emits `HTTP/1.1 100 Continue\r\n\r\n` **only** when all of the following conditions hold:

1. The request is `HTTP/1.1` (never emitted for `HTTP/1.0`).
2. The request carries `Expect: 100-continue` (any unsupported `Expect` value returns `417 Expectation Failed`).
3. The request actually has a body (`Content-Length > 0` or `Transfer-Encoding: chunked`) and the client has not already delivered the body bytes (never emitted for bodyless requests such as `GET` or `Content-Length: 0`).
4. **All pre-body checks have already succeeded:** route matching (`404`/`405`), pre-body authentication and authorization (`401`/`403`), tenant quota preflight (`429`), lifecycle/admission gating (`503`), and header/body size ceiling checks (`413`).

Interim `100` status is tracked separately (`conn->last_interim_status`) from `conn->final_status` and never flips `conn->headers_sent`.

---

## 3. Opt-In Persistent HTTP/1.1 Connections (`Keep-Alive`)

Persistent connection reuse is **opt-in and disabled by default** (`keep_alive_ms = 0`, emitting `Connection: close`) so legacy EOF-delimited clients remain 100% compatible without changes.

### Configuration & CLI Options

Configuration lives in `TriPiHttpServerConfig` (`tripi_http_server_config_default` / `tripi_http_router_set_server_config` / `tripi_http_conn_set_server_config`):

| CLI Flag | Config Field | Default | Valid Range | Notes |
|---|---|---:|---|---|
| `--http-keep-alive-ms <ms>` | `keep_alive_ms` | `0` (OFF) | `0..300000` | `0` closes after every request (`Connection: close`). `> 0` sets idle timeout between reused requests and emits `Keep-Alive: timeout=<s>, max=<rem>`. |
| `--http-max-requests <n>` | `max_requests_per_conn` | `1000` | `1..100000` | Hard cap on requests served on one socket; the N-th response emits `Connection: close`. |
| *(internal / pool config)* | `max_conns` | `256` | `1..512` | Connection table cap (`TRIPI_HTTP_MAX_POOL_CONNS`). |
| *(internal / pool config)* | `keep_alive_high_water` | `192` | `< max_conns` | Always clamped strictly below `max_conns`. At or above this mark, reuse is disabled (`Connection: close`) and idle eviction runs. |

Strict base-10 validators `tripi_http_parse_keep_alive_ms()` and `tripi_http_parse_max_requests()` reject empty strings, whitespace, negative numbers, non-digits, and out-of-range values.

### Mandatory Reuse Invariants

A socket is reused for another request (`conn->keep_alive_next == true`, `Connection: keep-alive`) **only if all five invariants hold**:

1. **Complete request body consumption:** `conn->body_complete == true` (zero unread fixed-length or chunked body bytes left on the wire). Any pre-body rejection (`401`/`403`/`404`/`405`/`413`/`417`/`429`/`503`) on a request with a body forces `Connection: close`.
2. **Self-delimited non-streaming response:** `conn->response_self_delimited == true` (`Content-Length` or `204 No Content`) and `!conn->stream_mode`. Streaming SSE (`text/event-stream`) and NDJSON (`application/x-ndjson`) responses via `tripi_http_conn_begin_stream()` always emit `Connection: close` and close immediately on completion.
3. **Request budget remaining:** `requests_handled + 1 < max_requests_per_conn`.
4. **Healthy server capacity & lifecycle state:** Not shutting down, not draining (`is_draining_cb`, `idle_stop_efd`, `stop_efd`), not evicted, and `active_conns < keep_alive_high_water`.
5. **Zero protocol, send, or auth errors:** No `write_error`, no auth/authz denial (`401`/`403`), and no client/framing error status (`400`, `408`, `413`, `414`, `417`, `431`, `501`, `505`).

Protocol & `Connection` token precedence follows RFC 9112 §9.3:
- `Connection: close` always closes (and wins if both `close` and `keep-alive` tokens appear).
- `HTTP/1.1` persists by default when opt-in is enabled unless `Connection: close` is sent.
- `HTTP/1.0` closes by default and persists only when `Connection: keep-alive` is explicitly sent.

### Per-Request State Reset & Buffered Pipelining

Between every pair of requests on the same socket, `tripi_http_conn_dispatch_one()` executes cleanup hooks in LIFO order (exactly once), clears `conn->principal_ctx = NULL`, wipes credential buffers (`auth`, `api_key_hdr`) via volatile zeroing, frees and zeroes `conn->req` (headers, host, tenant, `X-Request-ID`, flags, body), and resets `headers_sent`, `stream_mode`, `write_error`, `authenticated`, `auth_failed`, `body_complete`, `response_self_delimited`, `final_status`, and `last_interim_status`.

Unread bytes already received in `conn->rx_buf` (pipelined requests) are always fed to `TriPiHttpParser` **before** blocking on `poll()`.

### Thread-Safe Idle Eviction Under Capacity Pressure

`TriPiHttpConnPool` tracks active/idle sockets with monotonic generation IDs (`TriPiHttpPoolHandle { slot, conn_id }`) under one mutex (`pool->mu`):

- `tripi_http_conn_evict_idle(pool, max_evict)` wakes and evicts up to `max_evict` oldest idle connections (prioritizing idle keep-alive sockets in LRU order; `max_evict == 0` auto-evicts enough idle sockets to drop strictly below `keep_alive_high_water`).
- `tripi_http_conn_evict_one(pool, handle, expected_fd)` performs explicit `(slot, conn_id, fd)` ownership verification and skips active or stale handles safely.
- **FD-reuse race immunity:** Eviction calls `shutdown(fd, SHUT_RDWR)` **only while holding `pool->mu`**, and the connection worker clears slot ownership and calls `close(fd)` via `tripi_http_conn_pool_close_and_unregister()` **under the same `pool->mu`**. An evicted socket wakes from `poll()` immediately with `TRIPI_HTTP_CLOSE_EVICTED`, and `shutdown()` can never target a recycled OS file descriptor.

---

## 4. Client Read-Until-EOF Audit (`scripts/`, `tests/`, `csrc/`)

Before ever considering changing `--http-keep-alive-ms` from default-off (`0`) to default-on, all internal clients were audited for how they delimit HTTP responses:

| File / Component | Client Mechanism | Sends `Connection: close`? | Reads by `Content-Length` or EOF? | Keep-Alive Ready? |
|---|---|---:|---|---|
| `scripts/run_agent_gauntlet.sh` | Python `urllib.request.urlopen` | Yes (`urllib` default) | `Content-Length` / `http.client` | Yes |
| `scripts/tripi_recall_mcp.py` | Python `urllib.request.urlopen` | Yes (`urllib` default) | `Content-Length` / `http.client` | Yes |
| `scripts/eval/board_eval_driver.py` | Python `urllib.request.urlopen` | Yes (`urllib` default) | `Content-Length` / `http.client` | Yes |
| `csrc/tripi_metrics.c` (OTLP exporter) | Raw POSIX socket (`HTTP/1.1`) | Yes (explicit header) | Reads response / closes | Yes |
| `tests/test_anima_serve.c` | Raw POSIX socket (`HTTP/1.1`) | Yes (explicit header) | Reads until EOF (safe with `Connection: close`) | Yes |
| `tests/host/test_server_lifecycle_unit.c` | Raw POSIX TCP (`read_one_resp`) | Explicit per test | Parses `Content-Length` (tests keep-alive reuse) | Yes |
| `tests/host/test_http_framing_unit.c` | `read_one_framed_resp` (H5) + `read_all_resp` (H1 single-dispatch) | Explicit per test | `Content-Length` for H5; single-dispatch EOF for H1 | Yes |
| `tests/test_serving.c` (`http_exchange`) | Raw POSIX TCP (`HTTP/1.1`) | **No** | **Reads until EOF (`recv() == 0`)** | **Needs `Connection: close` or `Content-Length` parsing before default-on** |
| `tests/host/test_api_transcript_goldens.c` | Raw socketpair (`tripi_http_dispatch_fd`) | **No** | **Reads until EOF** (safe today because `dispatch_fd` runs 1 request) | **Needs `Connection: close` or `Content-Length` if switched to `serve`** |
| `tests/host/test_auth_unit.c` (`send_and_dispatch`) | Raw socketpair (`tripi_http_dispatch_fd`) | **No** | **Reads until EOF** (safe with single-dispatch) | **Needs `Connection: close` or `Content-Length` if switched to `serve`** |
| `tests/host/test_ollama.c` | Raw socketpair (`tripi_http_dispatch_fd`) | **No** | **Reads until EOF** (safe with single-dispatch) | **Needs `Connection: close` or `Content-Length` if switched to `serve`** |
| `tests/host/test_wire_models.c` | Raw socketpair (`tripi_http_dispatch_fd`) | **No** | **Reads until EOF** (safe with single-dispatch) | **Needs `Connection: close` or `Content-Length` if switched to `serve`** |

**Conclusion:** Keeping `--http-keep-alive-ms 0` as the default preserves 100% compatibility with `tests/test_serving.c` and all single-dispatch test helpers. Any future proposal to enable keep-alive by default must first update `tests/test_serving.c`'s `http_exchange()` to parse `Content-Length` (or send `Connection: close`) and run paired latency/shutdown benchmarks on CIX P1 hardware.

---

## 5. Safety Rules for Future Chunked-Response Streaming Reuse

Currently, SSE (`text/event-stream`) and NDJSON (`application/x-ndjson`) responses **never** reuse connections: `tripi_http_conn_begin_stream()` always emits `Connection: close` and sets `conn->stream_mode = true`.

Reusing persistent connections after streaming responses may only be trialed in a future change once **all** of the following prerequisites are satisfied:

1. **Universal chunked response framing:** Every streaming writer (OpenAI SSE pump in `tripi_server_lifecycle.c`, Ollama NDJSON pump in `tripi_ollama.c`, and any future protocol adapter) must emit `Transfer-Encoding: chunked` on HTTP/1.1 responses and wrap every emitted frame in valid `<hex-len>\r\n<payload>\r\n` chunks.
2. **Guaranteed terminal chunk:** A connection may only remain reusable if the writer emits the exact terminating `0\r\n\r\n` zero-length chunk and flushes it cleanly with zero write errors.
3. **Fail-closed on cancellation, timeout, or mid-stream error:** Any stream cancellation, backpressure stall, write timeout, client disconnect, or inference error after headers commit must omit reuse and close the socket immediately (an unframed or truncated chunk stream must never leave partial bytes before a next request).
4. **HTTP/1.0 exclusion:** HTTP/1.0 streaming responses must never use `Transfer-Encoding: chunked` and must always close on EOF.
5. **Client audit:** All SSE/NDJSON test harnesses and benchmark scripts must implement RFC 9112 chunked response decoding rather than reading raw stream bytes until EOF.
