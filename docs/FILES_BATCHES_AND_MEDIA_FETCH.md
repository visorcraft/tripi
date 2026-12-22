# Authenticated Artifacts, `/v1/files`, `/v1/batches`, and Guarded Remote Media Fetch

This guide documents TriPi's Phase 10 server-side artifact storage and batch orchestration module (**D4**, `csrc/tripi_artifacts.{h,c}`) and optional guarded remote media fetch service (**D6**, `csrc/tripi_media_fetch.{h,c}`) for CIX P1 (Sky1 / CD8180) deployments.

Both modules are server-only pure-C11 libraries with C++17-compatible headers, zero `abort()`/`exit()` calls, and zero public engine ABI (`libtripi_engine.map`) changes.

---

## 1. Authenticated Private Artifact Store (`/v1/files`) — D4

`TriPiArtifactStore` composes directly atop the H7 streaming authenticated upload sink (`csrc/tripi_upload.{h,c}`), scoped principal authentication (`csrc/tripi_auth.h`), strict JSON validation (`csrc/tripi_strict_cfg.h`), and SHA-256 hashing (`csrc/tripi_hash.h`).

### Storage & Isolation Invariants

- **Strict separation from model blobs:** `artifact_dir` is dedicated exclusively to private tenant artifacts (`uploads/`, `data/`, `meta/`, `batches/`). If `model_blobs_dir` is supplied, `tripi_artifact_store_open()` fails closed if the directories are identical or nested. The internal H7 `TriPiUploadStore` disables `MODEL_BLOB` mutations (`admin_enabled = false`) and zeroes its `MODEL_BLOB` quota.
- **Cryptographically random opaque IDs:** Every stored object receives a 128-bit random identifier (`file-<32hex>`, `img-<32hex>`, or `batch-<32hex>` via `getrandom()` / `/dev/urandom`). Client filenames are strictly validated via `tripi_upload_validate_filename()` and persisted as metadata only — **never** interpolated into filesystem paths.
- **Per-tenant ownership & privacy:** Every read, list, download, delete, and batch operation resolves the authoritative `tenant_id` from `TriPiAuthPrincipal`. Cross-tenant requests are denied with `403 Forbidden` (`TRIPI_ART_ERR_FORBIDDEN`) or optionally concealed as `404 Not Found` (`cross_tenant_returns_404 = true`). Listings return only the caller's own tenant objects.
- **Streaming H7 uploads:** Both fixed `Content-Length` and RFC 9112 `Transfer-Encoding: chunked` uploads stream through H7's bounded 64 KiB write buffer, running SHA-256 verification, monotonic upload deadline, free-disk-space floor, and `O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC` temp files.

### Purpose & MIME Allowlist

Active or script-capable content types (`text/html`, `image/svg+xml`, `application/javascript`, executables) are unconditionally rejected pre-flight with `415 Unsupported Media Type` (`TRIPI_ART_ERR_UNSUPPORTED_MEDIA`).

| Purpose | Allowed Content-Types |
|---|---|
| `batch`, `batch_output`, `batch_error` | `application/jsonl`, `application/x-ndjson`, `application/json`, `text/plain` |
| `user_data` | `application/json`, `application/jsonl`, `application/x-ndjson`, `text/plain`, `text/markdown`, `text/csv`, `application/pdf`, `image/png`, `image/jpeg`, `image/webp` |
| `vision`, `image_generation`, `image_preview` | `image/png`, `image/jpeg`, `image/webp` |

### Monotonic Expiry TTL with Ref-Counted Active-Download Pinning

- Each artifact carries a monotonic expiry deadline (`expires_mono`) alongside its persisted Unix timestamp (`expires_at`).
- `tripi_artifact_open_download()` atomically increments `active_readers` before opening the backing file (`O_RDONLY | O_NOFOLLOW | O_CLOEXEC`).
- If an artifact expires (or is deleted) while one or more downloads are in flight:
  1. The entry is immediately marked expired/deleted so all **new** lookups, listings, and downloads fail (`410 Gone` / `404 Not Found`).
  2. The backing `.bin` and `.json` files are **never unlinked or overwritten** while `active_readers > 0` or `active_batch_pins > 0`.
  3. In-flight readers finish streaming to EOF with full running SHA-256 verification (`TRIPI_ART_ERR_CORRUPT` on tampering).
  4. On final `tripi_artifact_reader_close()` (when both pin counts reach zero), the data file, metadata file, and tenant byte quota are reclaimed immediately.

### Atomic Persistence & Crash Recovery

- Metadata (`meta/<id>.json`) is written via sibling temp file, checked write loop, `fsync(fd)`, atomic `rename()`, and `fsync(meta_dir)`.
- On restart, `tripi_artifact_store_open()` sweeps orphaned H7 `.part` files, `.tmp-*` staging files, and unreferenced data `.bin` files; skips and quarantines corrupt or SHA-256-mismatched artifacts (`verify_sha256_on_open = true`); purges already-expired artifacts; and reconstructs exact per-tenant and global byte quotas before admitting new uploads.

### Image Delivery (`response_format: "url"`) & Progressive Previews

- Existing `response_format: "b64_json"` remains the unmodified default (`tripi_artifact_parse_image_response_format()`).
- Opting into `response_format: "url"` publishes generated PNG/JPEG/WebP bytes via `tripi_artifact_publish_image()` as a short-lived, tenant-owned `img-<hex>` artifact (default TTL `3600 s`) and emits an opaque authenticated download URL (`/v1/files/img-<hex>/content`).
- Opt-in progressive previews (`TriPiImagePreviewHook`, disabled by default with `enabled = false`) publish intermediate denoising frames on `preview_interval_steps` as short-lived `img-<hex>` artifacts (default TTL `300 s`), optionally superseding prior previews safely while respecting active reader pins, and invoke an SSE event callback with `{ artifact_id, download_url, step, total_steps, progress, expires_at }`.

---

## 2. Durable Model-Bound Batch Manager (`/v1/batches`) — D4

`TriPiArtifactStore` manages durable `/v1/batches` jobs (create, retrieve, list, cancel, claim/complete/step) with strict isolation, deterministic ordering, and zero retained runtime pointers.

### Key Safety & Correctness Guarantees

1. **Strict JSONL Input Validation:** Before creating a batch, the tenant-owned `purpose="batch"` input file is parsed line-by-line via `tripi_strict_cfg_parse()`:
   - Rejects empty files, blank interior lines, duplicate keys, embedded NULs, invalid UTF-8, unknown top-level keys, and lines exceeding `max_jsonl_line_bytes` (default `256 KiB`) or `max_batch_items` (default `10000`).
   - Enforces non-empty, printable-ASCII `custom_id` (`1..128` bytes) with **strict uniqueness** across all lines in the batch.
   - Enforces `method == "POST"`, `url` matching an allowlisted endpoint (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`), and `body.model` (when present) matching the batch's bound `model_id`.
2. **Exact Model & Weights Binding:** Every batch binds to immutable `(tenant_id, model_id, model_generation, weights_digest)`. Before claiming or executing any item, the active runtime binding is verified in constant time; any mismatch in `model_id`, `model_generation`, or `weights_digest` immediately refuses execution (`TRIPI_ART_ERR_MODEL_MISMATCH`, HTTP `409`), transitions the batch to `failed` (`failure_code = "model_binding_mismatch"`), and never silently runs against replacement weights.
3. **Per-Tenant Idempotency (`idempotency_key`):** Repeating a create request with the same `(tenant_id, idempotency_key)` and matching request fingerprint returns the existing `batch-<hex>` (`out_idempotent_replay = true`), including across restarts. Reusing an `idempotency_key` with different input/endpoint/model parameters fails with `409 Conflict`.
4. **Low-Priority S1 Admission with Zero Dangling Pointers:** `tripi_batch_claim_next_ticket()` emits a strictly value-only `TriPiBatchExecTicket` carrying `sched_priority = TRIPI_SCHED_PRIO_BATCH` (`-1`, matching `TRIPI_PRIO_BATCH` in `csrc/tripi_scheduler.h`), opaque IDs, `TriPiBatchModelBinding`, and an owned deep-copied `body_json`. Background batch state **never** stores `TriPiEngine *`, `TriPiScheduler *`, `TriPiSchedReq *`, or `TriPiHttpConn *` pointers.
5. **Bounded Retries & Crash-Recoverable Progress Journal:** Every item settlement or retryable failure appends a SHA-256-checksummed JSONL record to `batches/<batch_id>.journal` with `fsync()`. On restart, valid records restore item progress so completed items are never re-executed, any torn/truncated final journal line from a mid-write crash is cleanly trimmed (`ftruncate` + `fsync`), in-progress items reset to pending, and interrupted `cancelling` batches finalize cleanly to `cancelled`.
6. **Deterministic Output & Error Ordering:** Regardless of retry counts or parallel worker completion order, finalization emits `output_file_id` (`purpose="batch_output"`) and `error_file_id` (`purpose="batch_error"`) strictly in ascending input line / `custom_id` order.
7. **Cancellation & Input Pinning:** While a batch is non-terminal, `input_file_id` is pinned (`active_batch_pins > 0`) so it cannot be deleted (`409 Conflict`) or unlinked by TTL expiry mid-run. `tripi_batch_cancel()` skips remaining pending items, writes any already-completed outputs, transitions to `cancelled`, and releases the input pin.

---

## 3. Guarded Remote Media Fetch Service — D6

`TriPiMediaFetcher` (`csrc/tripi_media_fetch.{h,c}`) provides an optional server-side remote image fetch guard.

### Default-OFF & Offline Guarantees

- **Strictly OFF by default:** `tripi_media_fetch_config_default()` initializes `enabled = false`, `allow_insecure_http_for_test = false`, and `allow_network_local_paths = false`.
- **`csrc/tripi_mm.c` stays 100% offline by default:** Multimodal encoders never perform outbound network I/O; callers that explicitly opt into `TriPiMediaFetcher` pass only validated raw image bytes and verified MIME metadata into existing offline decoders.
- **Separate allowlist & credential isolation:** Origin allowlists (`allowed_origins[]`) are strictly independent from model hub downloads and reject bare wildcards (`*`, `*.*`, `*.com`). Outbound requests never inherit client `Authorization`, `X-API-Key`, `Cookie`, `Proxy-Authorization`, `X-Tenant-Id`, or `X-TriPi-Tenant` headers on initial hops or redirects, and URLs containing `user:pass@` userinfo are rejected unconditionally.

### Configuration & Environment Controls

Precedence follows `explicit API/CLI config > config file > TRIPI_MEDIA_FETCH_* env > library default (OFF)`:

| Environment Variable | Config Field | Default | Hard Ceiling / Notes |
|---|---|---|---|
| `TRIPI_MEDIA_FETCH_ENABLED` | `enabled` | `0` (`false`) | Must be explicitly enabled alongside non-empty `allowed_origins` |
| `TRIPI_MEDIA_FETCH_TIMEOUT_MS` | `timeout_ms` | `10000` | Cumulative across all hops, DNS, connect, TLS & body (`<= 60000`) |
| `TRIPI_MEDIA_FETCH_MAX_BYTES` | `max_bytes` | `16777216` (16 MiB) | Enforced on declared `Content-Length` and streamed body (`<= 32 MiB`) |
| `TRIPI_MEDIA_FETCH_MAX_PIXELS` | `max_pixels` | `16777216` (16 MP) | Checked on headers BEFORE full decode (`<= 64 MP`) |
| `TRIPI_MEDIA_FETCH_MAX_REDIRECTS` | `max_redirects` | `5` | Per-hop re-validation on every 301/302/303/307/308 (`<= 10`) |
| `TRIPI_MEDIA_FETCH_ALLOW_LOCAL_PATHS` | `allow_network_local_paths` | `0` (`false`) | Requires explicit `allowed_local_roots[]` when enabled |
| `TRIPI_MEDIA_FETCH_CA_BUNDLE` | `ca_bundle_path` | unset | PEM CA bundle for verified TLS connections |

### Per-Hop SSRF & Egress Validation

On the initial URL **and every redirect hop** (`301`, `302`, `303`, `307`, `308`):

1. **Scheme & Port:** Requires `https://` and an allowlisted port (default `443` only). `http://` is rejected unless `allow_insecure_http_for_test = true`.
2. **Hostname & Non-Canonical Numeric Guard:** Rejects `localhost`, `*.localhost`, `*.local`, `*.localdomain`, `*.internal`, `*.arpa`, `metadata.google.internal`, `instance-data`, IPv6 zone IDs (`%`), and obfuscated IPv4 aliases (`2130706433`, `0x7f000001`, `0177.0.0.1`, `127.1`).
3. **Origin Allowlist:** Exact origin/host or concrete subdomain wildcard (`*.cdn.example.com`) must match on every hop.
4. **DNS Resolution & Public-IP Gate:** Every returned IPv4/IPv6 record is validated by `tripi_media_fetch_ip_is_public()`; if **any** record is non-public (including dual-A rebinding responses), the hop fails closed with `TRIPI_MFETCH_ERR_SSRF_BLOCKED`. The transport connects directly to the pinned validated IP (preventing DNS rebinding) and requires verified TLS ops for `https://` (never downgrading to plaintext).

| Blocked Family | Blocked Ranges |
|---|---|
| IPv4 | `0.0.0.0/8` (unspecified), `10.0.0.0/8` (RFC 1918), `100.64.0.0/10` (CGNAT), `127.0.0.0/8` (loopback), `169.254.0.0/16` (link-local & cloud metadata `169.254.169.254`), `172.16.0.0/12` (RFC 1918), `192.0.0.0/24`, `192.0.2.0/24`, `192.88.99.0/24`, `192.168.0.0/16` (RFC 1918), `198.18.0.0/15`, `198.51.100.0/24`, `203.0.113.0/24`, `224.0.0.0/4` (multicast), `240.0.0.0/4` (reserved/broadcast) |
| IPv6 | `::/128`, `::1/128`, `::/96` (IPv4-compatible), `::ffff:0:0/96` (IPv4-mapped non-public e.g. `::ffff:127.0.0.1`, `::ffff:169.254.169.254`), `::ffff:0:0:0/96` (IPv4-translated), `64:ff9b::/32` (NAT64), `100::/64`, `fc00::/7` (ULA), `fe80::/10` (link-local), `fec0::/10`, `ff00::/8` (multicast), `2001:db8::/32`, `2001::/32` (Teredo), `2001:2::/48`, `2001:10::/28`, `2001:20::/28`, `2002::/16` (6to4), and all ranges outside Global Unicast `2000::/3` |

### Local-Path Guard for Network Clients

`tripi_media_fetch_guard_local_path()` separates local CLI callers (`TRIPI_MEDIA_CLIENT_LOCAL_CLI`) from remote HTTP clients (`TRIPI_MEDIA_CLIENT_NETWORK_HTTP`). Network HTTP clients are denied `file://` URIs and filesystem paths (`TRIPI_MFETCH_ERR_LOCAL_PATH_DENIED`) unless `allow_network_local_paths = true` **and** `realpath()` resolves strictly inside an explicitly configured `allowed_local_roots[]` boundary.

### Decompression-Bomb, Magic-Byte & Cancellation Controls

- `tripi_media_fetch_inspect_image()` parses binary image headers **before full decode** — PNG `IHDR`, JPEG `SOF*`, WebP `VP8 `/`VP8L`/`VP8X` (and optional GIF/BMP) — rejecting unknown/active formats, `Content-Type` spoofing or mismatch, dimensions above `max_dimension` (default `16384`), and `width * height > max_pixels` (default `16 MP`) with `TRIPI_MFETCH_ERR_PIXEL_LIMIT`.
- Cross-thread cancellation uses lock-free atomic loads/stores via `TriPiMediaCancelToken` (`tripi_media_cancel_signal()`), checked before DNS, before every hop, and on every streamed body chunk.

---

## 4. Rollback & Verification

- **Rollback / disable:** Leave `TriPiMediaFetchConfig.enabled = false` (default) to keep all multimodal input strictly offline (`data:` URIs / local CLI paths). Leave `response_format` unset or `"b64_json"` and `TriPiImagePreviewHook.enabled = false` to preserve legacy image responses unchanged.
- **Host Sanitizer Verification (ASan+UBSan+LSan & TSan):**
  ```bash
  gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
    tests/host/test_artifacts_fetch_unit.c csrc/tripi_artifacts.c \
    csrc/tripi_media_fetch.c csrc/tripi_upload.c csrc/tripi_auth.c \
    csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c \
    -lm -pthread -o /tmp/tripi_test_art_fetch_asan && \
    ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
    UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
    /tmp/tripi_test_art_fetch_asan && rm -f /tmp/tripi_test_art_fetch_asan

  gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
    tests/host/test_artifacts_fetch_unit.c csrc/tripi_artifacts.c \
    csrc/tripi_media_fetch.c csrc/tripi_upload.c csrc/tripi_auth.c \
    csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c \
    -lm -pthread -o /tmp/tripi_test_art_fetch_tsan && \
    TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_art_fetch_tsan && \
    rm -f /tmp/tripi_test_art_fetch_tsan
  ```
- **ARM64 Cross-Compile Verification:**
  ```bash
  zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc \
    -c csrc/tripi_artifacts.c -o /tmp/chk_art_arm64.o && \
  zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc \
    -c csrc/tripi_media_fetch.c -o /tmp/chk_mf_arm64.o && \
  rm -f /tmp/chk_art_arm64.o /tmp/chk_mf_arm64.o
  ```
