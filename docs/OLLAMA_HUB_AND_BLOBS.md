# TriPi Ollama Model Blobs, Manifests & Remote Model Hubs (`docs/OLLAMA_HUB_AND_BLOBS.md`)

[TriPi Documentation](../README.md) · [Docs Index](README.md) · [Ollama API](OLLAMA_API.md) · [Auth & Security](AUTH_AND_SECURITY.md) · [LoRA Serving](LORA_SERVING.md)

This guide specifies TriPi's admin-only content-addressed Ollama blob store, atomic manifest and reference-counted garbage collector, local model management API, and opt-in authenticated remote model hub client (`csrc/tripi_ollama_hub.{h,c}`, task **S8**) on **CIX P1 (Sky1 / CD8180)** and portable host targets.

---

## 1. Architecture & Storage Layout

`TriPiOllamaHub` layers content-addressed model blob management, atomic manifest persistence, versioned `TriPiModelCatalog` integration, S7 LoRA adapter gating, and optional remote registry transfers directly on top of TriPi's existing primitives:

- **H7 Streaming Upload Sink (`csrc/tripi_upload.{h,c}`):** Streams multi-GB model blobs with `O(1)` bounded memory (fixed 64 KiB write buffer per active session), pre-flight authorization, declared-size and disk-quota reservation, running SHA-256 verification, and unconditional cleanup on error, timeout, or disconnect.
- **S3/S4 Model Manager (`csrc/tripi_model_manager.{h,c}`):** Protects live runtime leases against concurrent deletion or overwrite (`HTTP 409 Conflict`) and supports versioned `TriPiModelCatalog` updates with complete atomic rollback on failure.
- **S7 LoRA Registry (`csrc/tripi_lora_registry.{h,c}`):** Gates adapter-bearing manifests strictly on S7 capability and target family eligibility.
- **H2 Auth (`csrc/tripi_auth.{h,c}`) & A5 Strict Config (`csrc/tripi_strict_cfg.{h,c}`):** Enforces explicit admin-only authorization and fail-closed JSON validation (rejecting duplicate keys, unknown keys, embedded NULs, invalid UTF-8, and trailing garbage).

### On-Disk Directory Structure (`<store_dir>`)

All directories are created with mode `0700` and symlinks are refused (`lstat` + `O_NOFOLLOW`):

```text
<store_dir>/
  blobs/
    sha256-<64-lowercase-hex>   # Committed immutable content-addressed blobs (mode 0600)
    blob_index.json             # Atomically persisted supplementary blob metadata
    .tmp/                       # H7 active upload staging (.part files, swept on restart)
    sha256/                     # H7 transient publish staging (swept on restart)
  manifests/
    m-<sha256(canonical_name)>.json   # Committed model manifests (atomic temp+fsync+rename)
  hub_resume/
    pull-<hex>.part             # Resumable remote pull staging (when remote hub enabled)
    pull-<hex>.meta             # Resumable transfer offset & digest metadata
```

Client filenames are **never** interpolated into filesystem paths. Every blob path is derived exclusively from a validated lowercase 64-hex SHA-256 digest (`sha256-<hex>`), and every manifest filename is derived from the SHA-256 of the canonical model name.

---

## 2. Authorization & Security Matrix

Every S8 route (`/api/blobs/*`, `/api/create`, `/api/copy`, `/api/delete`, `/api/pull`, `/api/push`) is classified as `TRIPI_AUTH_ROUTE_ADMIN` by H2 (`csrc/tripi_auth.c`) and re-verified in defense-in-depth inside `csrc/tripi_ollama_hub.c`:

| Caller / Deployment State | HTTP Status | Outcome |
| :--- | :---: | :--- |
| Unauthenticated / missing or invalid credential | `401` | Rejected before reading payload or probing disk |
| Scoped key without `admin` scope (e.g. `inference` / `metrics`) | `403` | Rejected (`explicit admin scope required`) |
| Legacy `--api-key` credential | `403` | Rejected — legacy keys **never** elevate to model mutation |
| `TRIPI_AUTH_MODE_NONE` or `admin_enabled == false` | `503` | Administration disabled by configuration |
| Scoped key with explicit `admin` scope and `admin_enabled == true` | `200` / `201` | Permitted (subject to route-specific guards below) |
| `/api/pull` or `/api/push` with `remote.enabled == false` (default) | `503` | Remote hub access disabled by default (fail-closed) |
| `/api/push` without `allow_push`, allowed tenant, or publish policy approval | `403` | Explicit publishing permission required |

---

## 3. Local Endpoints & Operations

### `HEAD /api/blobs/{digest}` and `POST /api/blobs/{digest}`

- **Strict digest grammar:** `{digest}` must match exact `sha256:<64-lowercase-hex>` (71 bytes). Uppercase hex, missing `sha256:` prefix, path traversal (`..`, `/`, `\`, `%2f`), query strings, and client filenames are rejected with `400 Bad Request`.
- **`HEAD /api/blobs/{digest}`:** Returns `200 OK` with `Docker-Content-Digest` and `X-TriPi-Blob-Size` headers if the committed blob exists on disk, or `404 Not Found` otherwise.
- **`POST /api/blobs/{digest}`:** Streams the payload through H7 `TriPiUploadSession` (`TRIPI_UPLOAD_NS_MODEL_BLOB`) with `O(1)` 64 KiB memory, enforcing `blob_max_bytes` (`413`), `blob_quota_bytes` / free-space floor (`507`), monotonic deadline (`408`), exact declared length (`400`), and constant-time SHA-256 match (`400`).
- **Atomic publication:** Temp files are `fsync()`ed and atomically moved into `<store_dir>/blobs/sha256-<hex>` followed by a parent directory `fsync()`. Partial, cancelled, or mismatched uploads are unconditionally unlinked so no incomplete blob ever becomes visible. Re-uploading an already committed digest verifies the stream and deduplicates without replacing live inodes.

### `POST /api/create`

Accepts structured JSON (`model`/`name`, `from`, `files`, `adapters`, `template`, `system`, `license`, `parameters`, `role`, `device_policy`, `resident_bytes`, `ttl_seconds`) and/or a bounded `modelfile` string (max 128 KiB, 512 lines, strict UTF-8, no NULs):

- **Content-addressed references only:** `from` / `FROM` must reference either a strict `sha256:<64-lowercase-hex>` blob already present in the blob store or an existing committed local model manifest. Arbitrary host filesystem paths (e.g. `FROM /etc/passwd`, `FROM ../weights.gguf`) are rejected (`400`).
- **S7 adapter manifest gating:** Any manifest specifying `adapters` (JSON object/array or Modelfile `ADAPTER`) is **rejected (`400`) unless `enable_adapter_manifests == true` and a live `TriPiLoraRegistry` is attached**. When enabled, TriPi enforces `tripi_lora_check_family_support()` (rejecting Gemma-4, PixelLM, Nemotron-H, and dense-27B NPU targets), validates adapter IDs, scales, non-empty blob size, and SHA-256 digests, and registers entries into `TriPiLoraRegistry`.
- **Versioned catalog update & atomic rollback:** Persists the manifest atomically (`temp + fsync + rename`), increments refcounts on unique referenced blobs, builds a validated `TriPiModelCatalog`, and invokes `catalog_ops.apply_catalog(next_version, &catalog)`. If catalog application fails, all state—on-disk manifest, in-memory manifest table, blob refcounts, S7 adapter registrations, and `catalog_version`—is rolled back atomically without unlinking pre-existing blobs.

### `POST /api/copy`

- Accepts `{"source": "<name>", "destination": "<name>"}` (distinct canonical names).
- Atomically clones the source manifest under the destination name and increments shared blob reference counts **without duplicating multi-GB blob weights on disk**.
- Applies a versioned catalog update with the same atomic rollback guarantee as `/api/create`.

### `DELETE /api/delete`

- Accepts `{"model": "<name>"}` (or legacy `"name"`).
- **Live-lease protection:** Before modifying manifests or unlinking blobs, checks `TriPiModelManager` snapshots (for both canonical `name:latest` and bare `name`) and optional `catalog_ops.check_leased()`. If any active lease exists (`active_leases > 0`) or the model is `LOADING`, `DRAINING`, or `RELOADING`, deletion is refused with **`409 Conflict`**. Idle `READY` entries are safely unloaded prior to blob reclamation.
- **Reference-counted blob GC:** After catalog update and manifest removal succeed, decrements refcounts on each unique blob referenced by the deleted manifest:
  - Blobs with `refcount > 0` (shared by another model or alias) are **preserved** untouched.
  - Blobs whose `refcount` reaches `0` are unlinked from `<store_dir>/blobs/sha256-<hex>` and removed from H7 quota accounting.

---

## 4. Crash-Safe Restart Recovery

On startup (`tripi_ollama_hub_create`) or explicit `tripi_ollama_hub_recover()`:

1. Sweeps orphan staging files from `blobs/.tmp/*` (via `tripi_upload_sweep_orphans`), `blobs/sha256/*`, `blobs/.tmp-*`, `manifests/.tmp-*`, and orphan `hub_resume/*.part` files lacking valid metadata.
2. Scans `<store_dir>/blobs/sha256-<64-lowercase-hex>` regular non-symlink files as the authoritative committed blob set and resets all blob `refcount` values to `0`.
3. Parses every committed manifest under `<store_dir>/manifests/m-*.json` using `tripi_strict_cfg`, skipping any corrupt or dangling manifest safely, and **rebuilds all blob reference counts strictly from valid committed manifests**.
4. Atomically rewrites `blobs/blob_index.json` with the rebuilt authoritative refcounts.

---

## 5. Optional Authenticated Remote Model Hub (`/api/pull` & `/api/push`)

Remote hub access is **strictly OFF by default** (`remote.enabled = false` -> `503 Service Unavailable`). When an operator explicitly enables it via `TriPiHubRemoteConfig`, TriPi enforces fail-closed transport and integrity controls:

1. **Trusted host allowlist:** `allowed_hosts` must be non-empty; requests to any host/port not explicitly listed fail closed with `403 Forbidden`.
2. **Verified HTTPS & SSRF blocking:** Enforces `https://` and `verify_tls = true`. Rejects `http://`, `file://`, userinfo (`user@host`), control characters, `localhost` / `*.local` / `*.internal`, loopback/private/link-local/CGNAT/multicast/reserved IPv4 & IPv6 literals (including `169.254.169.254`, `[::1]`, `[::ffff:127.0.0.1]`, hex/octal/integer obfuscated IPs), and private resolved peer IPs.
3. **Pinned revision/digest requirement:** `require_pinned_digest` defaults to `true`. Floating unpinned tags without a strict `sha256:<64-lowercase-hex>` manifest digest (`@sha256:...` or explicit `digest`/`revision`) are rejected (`400`). Both the fetched manifest bytes and every referenced layer blob are SHA-256 verified in constant time before publication.
4. **Bounded redirects & credential stripping:** Redirects are capped at `max_redirects` (default `5`, hard cap `10`). Every `301/302/303/307/308` hop re-runs full scheme + allowlist + SSRF validation, resets streaming sinks to discard redirect response bodies, and **strips `auth_bearer`** on any cross-origin redirect to prevent token leakage to CDNs or storage buckets.
5. **Resumable staging via H7:** Interrupted `/api/pull` transfers persist offset metadata under `hub_resume/` without publishing incomplete blobs. Subsequent retries send `Range: bytes=<offset>-`, accept `206 Partial Content`, and stream the completed file end-to-end through H7 `TriPiUploadSession` so the full `[0..N)` byte stream passes SHA-256 verification before atomic publish.
6. **Explicit `/api/push` publishing controls:** Requires `remote.enabled == true`, `remote.allow_push == true`, explicit `admin` scope, optional `push_allowed_tenants` and `push_allowed_hosts` allowlists, and optional `publish_authorize_fn()` policy approval. Existing remote blobs (`HEAD` -> `200`) are skipped cleanly while missing blobs stream in `O(1)` 64 KiB chunks.
7. **Injectable transport (`TriPiHubTransportOps`):** Separates policy, redirect validation, resume state, and SHA-256 verification from socket/TLS I/O so all hub workflows are deterministically verified offline under sanitizers.

### Protocol Scope & Registry Interoperability

TriPi's remote hub client speaks **TriPi's own strict manifest and direct-PUT blob protocol** rather than the full multi-step OCI Distribution Spec:

- **Manifest media type & schema:** Pulls and pushes strict TriPi JSON manifests (`Content-Type: application/vnd.tripi.ollama.manifest.v1+json` at `/v2/<repo>/manifests/<digest>`, validated by `tripi_ollama_hub_parse_manifest_json()`) rather than OCI Image Manifest (`application/vnd.oci.image.manifest.v1+json`) or Docker v2 schema 2 manifests.
- **Direct blob `PUT` vs. OCI upload sessions:** `/api/push` checks existence with `HEAD /v2/<repo>/blobs/<digest>` and uploads missing blobs via direct single-request `PUT /v2/<repo>/blobs/<digest>` (`application/octet-stream`), rather than the multi-step OCI chunked upload session flow (`POST /v2/<repo>/blobs/uploads/` -> `PATCH` -> final `PUT ?digest=...`). This works cleanly with TriPi-compatible hubs/mirrors; standard Docker/OCI registries that mandate multi-step upload sessions or OCI manifest schemas are out of scope.

---

## 6. Verification Commands

Run the standalone host sanitizer suites (ASan + UBSan + LSan and TSan), fuzz corpus replay, and AArch64 cross-compile check:

```bash
# 1. Host unit & integration suite (ASan + UBSan + LSan)
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
  tests/host/test_ollama_hub_unit.c csrc/tripi_ollama_hub.c csrc/tripi_upload.c \
  csrc/tripi_model_manager.c csrc/tripi_lora_registry.c csrc/tripi_req_opts.c \
  csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_server_http.c \
  csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c \
  -lm -pthread -o /tmp/tripi_test_ollama_hub_asan && \
  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
  /tmp/tripi_test_ollama_hub_asan && rm -f /tmp/tripi_test_ollama_hub_asan

# 2. Host concurrency suite (TSan)
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
  tests/host/test_ollama_hub_unit.c csrc/tripi_ollama_hub.c csrc/tripi_upload.c \
  csrc/tripi_model_manager.c csrc/tripi_lora_registry.c csrc/tripi_req_opts.c \
  csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_server_http.c \
  csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c \
  -lm -pthread -o /tmp/tripi_test_ollama_hub_tsan && \
  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_ollama_hub_tsan && \
  rm -f /tmp/tripi_test_ollama_hub_tsan

# 3. Manifest & Modelfile fuzz corpus replay + deterministic mutation smoke (ASan + UBSan + LSan)
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
  tests/fuzz/fuzz_replay_main.c tests/fuzz/fuzz_manifest.c \
  csrc/tripi_ollama_hub.c csrc/tripi_upload.c csrc/tripi_model_manager.c \
  csrc/tripi_lora_registry.c csrc/tripi_req_opts.c csrc/tripi_auth.c \
  csrc/tripi_strict_cfg.c csrc/tripi_server_http.c csrc/tripi_json.c \
  csrc/tripi_hash.c csrc/tripi_tools.c \
  -lm -pthread -o /tmp/tripi_fuzz_manifest_replay && \
  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
  /tmp/tripi_fuzz_manifest_replay tests/fuzz/corpus/manifest && \
  rm -f /tmp/tripi_fuzz_manifest_replay

# 4. AArch64 (CIX P1 Cortex-A720) cross-compile check
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
  -Wall -Wextra -Werror -Wno-unused-function -I csrc \
  -c csrc/tripi_ollama_hub.c -o /tmp/chk_ollama_hub.o && rm -f /tmp/chk_ollama_hub.o
```
