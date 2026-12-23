# TriPi Observability Guide (Metrics, Timing & Opt-In OTLP Tracing)

TriPi provides server-side operational observability through `csrc/tripi_metrics.{h,c}` without expanding the public `libtripi_engine` shared-library ABI (`csrc/exports/libtripi_engine.map`).

---

## Endpoints & Access Policy

| Endpoint | Format | Content-Type | Access Policy |
|---|---|---|---|
| `GET /metrics` | Legacy-compatible JSON + additive H3/S5 fields | `application/json` | `TRIPI_HTTP_ROUTE_METRICS` (same policy as existing `/metrics`; enforces `metrics` scope when H2 scoped auth is enabled) |
| `GET /metrics/prometheus` | Prometheus Text Exposition Format 0.0.4 | `text/plain; version=0.0.4; charset=utf-8` | `TRIPI_HTTP_ROUTE_METRICS` (identical policy to `/metrics`) |

Both renderers operate on an immutable `TriPiMetricsSnapshot` copied once under a single mutex (`tripi_metrics_snapshot()`), and execute **completely outside all locks**. Both `tripi_metrics_format_prometheus()` and `tripi_metrics_format_json()` follow exact `snprintf` required-byte-length semantics: if the caller's buffer is too small, they NUL-terminate safely and return the exact full required byte length (`>= cap`) so the server can allocate the exact size and re-render without silent truncation.

---

## Single-Observation Request Lifecycle (`TriPiMetricsGuard`)

Every incoming HTTP request is wrapped in a single `TriPiMetricsGuard` instance across its entire lifecycle, regardless of protocol adapter (OpenAI `/v1/*`, Ollama `/api/*`, Anthropic `/v1/messages`, Gemini `/v1beta/models/*`, or admin/system routes):

1. **Ingress (`tripi_metrics_guard_begin`)**: normalizes the route template, increments `tripi_http_requests_in_flight`, captures the `CLOCK_MONOTONIC` start timestamp, and optionally initializes a sampled OTLP trace span context.
2. **Adapter refinement (`tripi_metrics_guard_set_adapter`, `tripi_metrics_guard_set_model`)**: allows protocol adapters sharing common execution paths to attach the resolved API adapter and model ID to the existing guard without creating a duplicate observation.
3. **Inference completion (`tripi_metrics_guard_on_infer_complete`)**: protected by an exactly-once `infer_observed` guard. Records inference outcome, tokens, inference duration, and speculation counts at most once.
4. **Transport completion (`tripi_metrics_guard_finish` / `tripi_metrics_guard_cleanup_cb`)**: protected by an exactly-once `http_observed` guard. Decrements `tripi_http_requests_in_flight`, records HTTP status/transport outcome and wire duration, and non-blockingly enqueues the redacted OTLP span if tracing is enabled and sampled. Binding `tripi_metrics_guard_cleanup_cb` as a `TriPiHttpConn` cleanup hook ensures every request is observed exactly once even on early parse failure, disconnect, timeout, or cancellation.

### Transport Completion vs. Inference Outcome

HTTP transport completion and inference execution outcome are intentionally recorded in **separate metric families**:

- **HTTP transport outcome** (`tripi_http_requests_total{route,api,status,transport_outcome}`):
  - `ok` (2xx/3xx written cleanly), `client_error` (4xx written cleanly), `server_error` (5xx written cleanly), `client_disconnect` (peer closed mid-stream/response), `timeout` (idle/header/body/write deadline), `write_error` (I/O error or header truncation), `protocol_error` (framing/syntax violation).
- **Inference outcome** (`tripi_inference_completions_total{model,api,outcome}`):
  - `ok` (EOS or stop sequence), `length` (hit `max_tokens`), `cancelled` (client disconnect or explicit cancel), `timeout` (queue or generation deadline), `rejected` (admission/queue/quota/drain refusal before execution), `error` (engine/scheduler/OOM failure).

Example: if an Ollama `/api/chat` stream finishes generating cleanly (`outcome="ok"`) and the client closes the socket before reading the final bytes (`transport_outcome="client_disconnect"`), both facts are preserved accurately without conflating engine health with client network drops. Requests rejected before inference (e.g., HTTP `400` malformed JSON or `401` unauthorized) increment only `tripi_http_requests_total` and emit zero inference completions.

---

## Monotonic Timing Definitions & Histograms

All latency observations are derived exclusively from raw `CLOCK_MONOTONIC` deltas (`(t_end_ns - t_start_ns) / 1e9`). Per-request summary percentiles are **never** aggregated into histograms; every raw request, token, or chunk observation is recorded directly into its cumulative histogram.

### Inference Timing vs. Wire Timing

| Metric | Definition | What It Isolates |
|---|---|---|
| `tripi_inference_queue_wait_seconds` | `t_admit - t_enqueue` | Scheduler queue contention before slot admission |
| `tripi_inference_prefill_duration_seconds` | `t_first_token - t_prefill_start` | Pure prompt prefill + first-token sampling latency |
| `tripi_inference_ttft_seconds` | `t_first_token - t_enqueue` | Server-side inference TTFT (queue + prefill to first committed token) |
| `tripi_wire_ttft_seconds` | `t_first_wire_chunk - t_http_start` | End-to-end wire TTFT (headers + body + preparation + queue + prefill + first SSE/NDJSON flush) |
| `tripi_inference_duration_seconds` | `t_infer_complete - t_admit` | Pure engine execution time inside an active slot |
| `tripi_http_request_duration_seconds` | `t_http_complete - t_http_start` | Full HTTP wire lifetime including framing, queuing, and slow-reader drain |

### True Inter-Token Latency (ITL) vs. Wire Chunk Interval

| Metric | Definition | Notes |
|---|---|---|
| `tripi_inference_itl_seconds` | Time between consecutive **committed inference tokens** (`t_commit[i] - t_commit[i-1]`) | For speculative or batched verify passes committing `k > 1` tokens together in `dt`, records `k` observations of `dt / k` so `_sum == t_last - t_first` and `_count == committed_tokens - 1` (tokens 2..k of an initial burst commit record `0.0`). |
| `tripi_wire_chunk_interval_seconds` | Time between consecutive **HTTP SSE/NDJSON wire flushes** (`t_chunk[j] - t_chunk[j-1]`) | Reflects chunk coalescing, UTF-8 buffering, and TCP backpressure independently of token generation cadence. |

### Histogram Bucket Layouts

- **Standard latency buckets** (`13` finite bounds + `+Inf`, base unit `_seconds`):
  `0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, +Inf`
- **Finer ITL & wire chunk buckets** (`12` finite bounds + `+Inf`, base unit `_seconds`):
  `0.002, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, +Inf`

All histogram inputs enforce strict finite non-negative validation: `NaN`, `+Inf`, `-Inf`, negative values, and backwards timestamps are rejected without mutating buckets or `_sum`, and increment `tripi_metrics_invalid_observations_total`.

---

## Prometheus Metric Reference

All counters use the `_total` suffix and all measurements use base SI units (`_seconds`, `_bytes`).

### Build & Process

| Metric | Type | Labels | Description |
|---|---|---|---|
| `tripi_build_info` | gauge | `version`, optional `revision` | Always `1`. `revision` is emitted **only** when explicitly supplied in `TriPiMetricsConfig.build_revision` (never hardcoded or fabricated). |
| `tripi_process_uptime_seconds` | gauge | — | Monotonic server uptime in seconds. |
| `tripi_model_load_duration_seconds` | gauge | — | Last measured model load duration in seconds. |
| `tripi_process_resident_memory_bytes` | gauge | — | Process RSS in bytes. |
| `tripi_process_resident_memory_high_water_bytes` | gauge | — | Process VmHWM in bytes. |

### HTTP Transport & Inference

| Metric | Type | Labels | Description |
|---|---|---|---|
| `tripi_http_requests_total` | counter | `route`, `api`, `status`, `transport_outcome` | HTTP requests observed once per request. |
| `tripi_http_requests_in_flight` | gauge | — | Active HTTP requests currently being handled. |
| `tripi_inference_completions_total` | counter | `model`, `api`, `outcome` | Completed inference runs by bounded model slot and outcome. |
| `tripi_inference_tokens_total` | counter | `model`, `type` | Tokens by `type` in `{prompt, generated, cached, uncached_prompt}`. |
| `tripi_http_request_duration_seconds` | histogram | `le` | End-to-end HTTP wire request duration (std buckets). |
| `tripi_inference_duration_seconds` | histogram | `le` | Pure inference execution duration (std buckets). |
| `tripi_inference_queue_wait_seconds` | histogram | `le` | Scheduler queue wait duration (std buckets). |
| `tripi_inference_prefill_duration_seconds` | histogram | `le` | Prefill duration to first token (std buckets). |
| `tripi_inference_ttft_seconds` | histogram | `le` | Inference TTFT from enqueue (std buckets). |
| `tripi_wire_ttft_seconds` | histogram | `le` | Wire TTFT from HTTP ingress (std buckets). |
| `tripi_inference_itl_seconds` | histogram | `le` | True committed inter-token latency (ITL buckets). |
| `tripi_wire_chunk_interval_seconds` | histogram | `le` | Wire SSE/NDJSON chunk flush interval (ITL buckets). |

### Speculation, Queue, KV, Prefix, Disk & Recall

| Metric | Type | Labels | Description |
|---|---|---|---|
| `tripi_speculation_tokens_total` | counter | `type` | `{drafted, accepted, committed}` tokens. |
| `tripi_speculation_passes_total` | counter | — | Total draft/verify passes. |
| `tripi_speculation_bypass_total` | counter | `reason` | `{disabled, ineligible, policy, capability, gate, other}`. |
| `tripi_speculation_skipped_steps_total` | counter | — | Steps skipped by runtime economics gate. |
| `tripi_speculation_reprobes_total` | counter | — | Runtime economics gate reprobes. |
| `tripi_speculation_off_events_total` | counter | — | Gate disable transitions. |
| `tripi_speculation_draft_k` | gauge | — | Current active draft length `k`. |
| `tripi_speculation_gate_ratio` | gauge | — | Latest economics gate speed ratio. |
| `tripi_queue_depth` / `tripi_queue_capacity` | gauge | — | Current queued requests and configured capacity. |
| `tripi_active_requests` / `tripi_batch_cap_effective` | gauge | — | Active inference slots and effective batch cap. |
| `tripi_batch_steps_total` / `tripi_batch_tokens_total` | counter | — | Multi-request batched steps and tokens. |
| `tripi_queue_rejections_total` | counter | `reason` | `{full, tenant_limit, draining, shutdown, oom, other}`. |
| `tripi_queue_timeouts_total` | counter | — | Queued requests expired before admission. |
| `tripi_stream_stalls_total` / `tripi_stream_cancels_total` | counter | — | Stream backpressure pauses and stall cancellations. |
| `tripi_kv_cache_used_bytes` / `tripi_kv_cache_capacity_bytes` | gauge | — | KV cache bytes used and configured capacity. |
| `tripi_prefix_cache_events_total` | counter | `result` | `{hit, miss, save, eviction, evict_blocked}`. |
| `tripi_prefix_token_cache_events_total` | counter | `result` | `{hit, miss}`. |
| `tripi_prefix_cache_entries` / `tripi_prefix_cache_pinned_entries` | gauge | — | Resident and pinned split-prefix entries. |
| `tripi_disk_checkpoint_events_total` | counter | `result` | `{hit, miss, save, reject}`. |
| `tripi_disk_checkpoint_last_bytes` | gauge | — | Most recent disk checkpoint size in bytes. |
| `tripi_recall_events_total` | counter | `type` | `{ingest, query, hit, miss, compress, auto_inject, skipped}`. |
| `tripi_recall_injected_tokens_total` | counter | — | Total prompt tokens injected by recall. |
| `tripi_recall_chunks` | gauge | — | Current indexed chunk count in recall store. |
| `tripi_recall_query_duration_seconds` | histogram | `le` | Recall query latency (std buckets). |

### Extensible S5 Model-Slot & Lifecycle Metrics

Bounded to at most `32` named catalog model slots plus `_other`:

| Metric | Type | Labels | Description |
|---|---|---|---|
| `tripi_model_slot_state` | gauge | `model` | Slot state (`0=empty`, `1=loading`, `2=ready`, `3=draining`, `4=reloading`, `5=faulted`). |
| `tripi_model_slot_generation` | gauge | `model` | Current load generation counter. |
| `tripi_model_slot_loads_total` | counter | `model` | Total runtime load completions. |
| `tripi_model_slot_evictions_total` | counter | `model` | Total idle/TTL evictions. |
| `tripi_model_slot_faults_total` | counter | `model` | Total fault transitions. |
| `tripi_model_slot_active_leases` | gauge | `model` | Current active generation-checked leases. |
| `tripi_model_slot_ram_reserved_bytes` | gauge | `model` | Admission RAM reservation in bytes. |
| `tripi_model_slot_ram_actual_bytes` | gauge | `model` | Observed actual RAM usage in bytes. |
| `tripi_model_slot_kv_bytes` | gauge | `model` | Per-slot KV cache allocation in bytes. |
| `tripi_model_slot_queue_depth` / `tripi_model_slot_queue_capacity` | gauge | `model` | Per-model queue depth and capacity. |
| `tripi_model_slot_queue_rejections_total` / `tripi_model_slot_queue_timeouts_total` | counter | `model` | Per-model queue rejections and timeouts. |
| `tripi_server_ram_budget_bytes` / `tripi_server_ram_reserved_bytes` | gauge | — | Server-wide shared RAM budget and current reservation. |
| `tripi_server_lifecycle_state` | gauge | — | Server state (`0=starting`, `1=ready`, `2=draining`, `3=stopping`). |
| `tripi_server_shutdown_drain_duration_seconds` | gauge | — | Measured shutdown drain duration in seconds. |

### Cardinality Hygiene & OpenTelemetry Self-Health

| Metric | Type | Labels | Description |
|---|---|---|---|
| `tripi_metrics_cardinality_overflow_total` | counter | `dimension` | Observations collapsed into overflow (`route`, `model`, `http_series`, `infer_series`). |
| `tripi_metrics_invalid_observations_total` | counter | — | Rejected non-finite (`NaN`/`Inf`) or negative observations. |
| `tripi_otel_spans_enqueued_total` | counter | — | Spans accepted into the OTLP ring queue. |
| `tripi_otel_spans_exported_total` | counter | — | Spans accepted (`2xx`) by the OTLP collector. |
| `tripi_otel_spans_dropped_total` | counter | — | Spans dropped due to queue backpressure, export error, or shutdown. |
| `tripi_otel_export_errors_total` | counter | — | OTLP HTTP transport or non-2xx collector errors. |
| `tripi_otel_queue_depth` / `tripi_otel_queue_capacity` | gauge | — | Pending spans and bounded ring capacity. |

---

## Cardinality Bounds & Label Hygiene

Prometheus time-series growth is strictly bounded regardless of traffic or catalog churn:

- **Routes (`<= 33` labels)**: `tripi_metrics_normalize_route()` strips query strings (`?...`) and fragments (`#...`), collapses parameterized paths (`/v1/models/{id}`, `/v1/mongrelkv/pages/{id}`, `/v1/admin/models/{id}/unload`, `/v1/admin/models/{id}/reload`, `/v1beta/models/{id}`, `/v1/files/{id}`, `/v1/batches/{id}`, `/api/blobs/{digest}`), and maps all unknown/unmatched URLs to `_other`. The runtime route table holds at most `32` named templates plus `_other`.
- **Models (`<= 33` labels)**: The runtime model table holds at most `32` named catalog model IDs (`TRIPI_METRICS_MAX_MODEL_SLOTS = 32`, matching `TRIPI_CATALOG_MAX_MODELS`) plus `_other`. Catalog reloads or churn beyond 32 distinct IDs fold cleanly into `_other` and increment `tripi_metrics_cardinality_overflow_total{dimension="model"}` without breaking counter monotonicity.
- **Series tables**: `http_series` and `infer_series` are hard-capped at `512` distinct label tuples each, with overflow folded safely without duplicate samples.
- **Forbidden Prometheus labels**: Raw URLs, query parameters, tenant IDs, dynamic request IDs, prompts, and credentials are **never** emitted as Prometheus labels. Request IDs belong exclusively in structured logs and opt-in sampled traces.
- **Prometheus escaping**: Every emitted label value passes through `tripi_metrics_escape_prom_label()`, escaping `\` -> `\\`, `"` -> `\"`, `\n` -> `\n` and replacing remaining ASCII control bytes with `_`.

---

## Legacy JSON `/metrics` Compatibility

`tripi_metrics_format_json()` preserves every existing field emitted by `GET /metrics` (`engine`, `uptime_s`, `load_ms`, `requests_total`, `requests_ok`, `requests_err`, `prompt_tokens_total`, `generated_tokens_total`, `avg_pp_tps`, `avg_decode_tps`, batch/scheduler stats, `prefix_*`, `disk_ckpt_*`, `sse_pauses`, `sse_cancels`, `recall_*`, `kv_mib`, `rss_mib`, `hwm_mib`, `adaptive_b_*`, `spec_*`, and `resolved_config`, with `requests_ok`/`requests_err` preserving legacy inference-request semantics) and adds additive H3 fields (`http_requests_ok`, `http_requests_err`, `cached_tokens_total`, `disk_ckpt_misses`, `queue_rejections_total`, `queue_timeouts_total`, `recall_hits`, `recall_injected_tokens_total`, `spec_drafted`, `spec_accepted`, `spec_bypass`, `http_requests_in_flight`, `otel_spans_*`, `otel_export_errors`, and optional `build_revision` only when explicitly supplied).

---

## Opt-In OpenTelemetry / OTLP JSON HTTP Trace Export

Distributed tracing is **disabled by default** (`TriPiOtelConfig.enabled = false`), allocating zero ring memory, zero background threads, and zero sockets when off.

### Configuration & Precedence

When wired into the server CLI/config, OTel controls follow TriPi's standard precedence (`explicit CLI/API > config file > TRIPI_OTEL_* env > default OFF`):

| Setting | Default | Bounds | Purpose |
|---|---|---|---|
| `enabled` | `false` | boolean | Opt-in toggle for OTLP/HTTP JSON trace export. |
| `endpoint` | `NULL` | `http://host[:port][/path]` | Local or collector OTLP HTTP/1.1 trace endpoint (e.g., `http://127.0.0.1:4318/v1/traces`). Rejects non-HTTP schemes, invalid ports, and CRLF injection. |
| `sample_rate` | `1.0` (when enabled) | `[0.0, 1.0]` | Deterministic trace-ID sampling rate. |
| `queue_capacity` | `256` | `[1, 4096]` | Fixed circular ring buffer capacity (spans). |
| `batch_size` | `16` | `[1, 64]` | Maximum spans per OTLP HTTP POST batch. |
| `flush_interval_ms` | `500` | `[10, 30000]` | Maximum coalescing delay before flushing a partial batch. |
| `connect_timeout_ms` / `write_timeout_ms` / `read_timeout_ms` | `500` | `[10, 10000]` | Per-phase non-blocking socket deadlines. |
| `shutdown_drain_ms` | `1000` | `[10, 10000]` | Maximum graceful drain budget during server shutdown. |
| `auth_header` | `NULL` | single header line (no CR/LF) | Optional `Authorization` header sent to collector; never logged or written into span attributes. |

### Isolation & Backpressure Guarantees

- **Non-blocking enqueue**: `tripi_otel_exporter_enqueue()` never performs network I/O and never waits for the background worker. When the ring buffer is full or shutting down, it returns `-1` immediately and increments `tripi_otel_spans_dropped_total`.
- **Stalled collector protection**: The dedicated background worker performs all socket operations using non-blocking sockets polled alongside a shutdown `eventfd` (`stop_efd`) with strict connect, write, and read deadlines and `MSG_NOSIGNAL`. A completely unresponsive collector cannot block inference, HTTP response completion, Prometheus scrapes, or graceful shutdown.
- **Clean drain/shutdown**: On `tripi_otel_exporter_destroy()`, the exporter drains pending spans up to `shutdown_drain_ms` against healthy collectors, then triggers `stop_efd` to interrupt any stalled socket `poll()`, drops remaining spans cleanly into `tripi_otel_spans_dropped_total`, and joins the worker thread.

### Privacy & Redaction

Before any span enters the ring buffer (and again during OTLP JSON serialization), `tripi_otel_redact_attr()` and `tripi_otel_redact_text()` enforce strict redaction:

- Any string attribute whose key matches sensitive patterns (`prompt`, `messages`, `completion`, `content`, `payload`, `request_body`, `response_body`, `user_input`, `authorization`, `api_key`, `apikey`, `x-api-key`, `secret`, `password`, `passwd`, `credential`, `cookie`, `private_key`, `bearer`, `*_token`) is replaced with `"[REDACTED]"`.
- Free-form text attributes (such as error summaries or diagnostic notes) automatically scrub `Bearer <token>`, `Basic <token>`, `sk-...`/`pk-...` key prefixes, and `key=value` / `key: value` secret pairs to `"[REDACTED]"`.
- Route attributes are always normalized templates (`tripi_metrics_normalize_route()`), never raw URLs with query strings.

---

## Verification

Run the dedicated host sanitizer and ThreadSanitizer suite:

```bash
make test-metrics-unit
```

`tests/host/test_metrics_unit.c` executes under both **ASan+UBSan+LSan** and **TSan** (`-Wall -Wextra -Werror`) and verifies:
- Strict Prometheus 0.0.4 exposition parsing (including negative parser self-tests),
- Fixed-snapshot golden output, optional `build_revision` omission/escaping, deterministic ordering, and exact `snprintf` overflow sizing,
- Standard (`0.005..60s`) and ITL (`0.002..5s`) bucket boundaries plus `NaN`/`Inf`/negative rejection,
- Single-observation guard across OpenAI, Ollama, Anthropic, and Gemini adapters with transport vs. inference and ITL vs. chunk separation,
- Bounded `<= 33` series cardinality across 250+ churning catalog models and 100+ raw/secret URLs,
- S5 model-slot lifecycle gauges and full legacy JSON `/metrics` schema compatibility,
- Multi-threaded writer + concurrent scrape TSan stress (with and without OTLP tracing attached),
- Opt-in OTLP exporter tests comparing tracing OFF vs. ON against both a live loopback mock collector (validating OTLP JSON schema and zero prompt/secret leaks) and a deliberately stalled loopback socket (verifying zero request blocking, ring backpressure, `tripi_otel_spans_dropped_total`, and `stop_efd`-bounded shutdown).
