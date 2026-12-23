# TriPi Authentication, Scoped Authorization, CORS & Shared Tenant Quotas

This guide documents **TriPi's** server-side authentication, scope enforcement, CORS preflight policy, shared per-tenant quota accounting, and scoped-mode recall isolation implemented in `csrc/tripi_auth.{h,c}` (Roadmap task **H2**).

`tripi_auth` is strictly server-side (linked into `tripi-server` only; it does not export symbols in `csrc/exports/libtripi_engine.map`) and integrates directly with H1's pre-body authorization hook (`TriPiHttpAuthzFn` in `csrc/tripi_server_http.h`) so unauthorized, spoofed, or forbidden requests are rejected **before** allocating or reading HTTP request bodies.

---

## 1. Authentication Modes & Configuration Precedence

TriPi supports three authentication modes:

| Mode | Configuration | Intended Deployment |
|---|---|---|
| **No-Auth Legacy** (`TRIPI_AUTH_MODE_NONE`) | Neither `--auth-config` nor `--api-key` | Trusted local loopback single-user deployments |
| **Single-Key Legacy** (`TRIPI_AUTH_MODE_LEGACY_KEY`) | `--api-key <secret>` | Single trusted client sharing one static secret |
| **Scoped Multi-Tenant** (`TRIPI_AUTH_MODE_SCOPED`) | `--auth-config <path>` | Multi-key, multi-tenant, role-scoped serving with quotas & explicit admin control |

### Mutual Exclusion & Precedence

Configuration follows TriPi's authoritative precedence order:

```
Explicit CLI (--auth-config / --api-key) > Environment (TRIPI_AUTH_CONFIG / TRIPI_AUTH_API_KEY) > Default (no-auth)
```

- `--auth-config` and `--api-key` are **mutually exclusive**. Supplying both fails startup immediately with an explicit diagnostic.
- Likewise, setting both `TRIPI_AUTH_CONFIG` and `TRIPI_AUTH_API_KEY` without an overriding CLI flag fails startup.
- In legacy `--api-key` mode, the raw secret is hashed with SHA-256 at initialization and is never retained in plaintext inside `TriPiAuth`.

---

## 2. Strict `--auth-config` JSON Schema

Configuration files are parsed through TriPi's A5 fail-closed reader (`csrc/tripi_strict_cfg.{h,c}`):

- Regular files only, bounded to **1 MiB** (`TRIPI_AUTH_MAX_CONFIG_BYTES`).
- Zero trailing non-whitespace bytes, zero embedded NULs (`\0` or `\u0000`), valid UTF-8, and zero duplicate keys at any object level.
- Zero unknown keys at any object level.
- Exact unsigned 64-bit integer parsing for numeric bounds (no floats, leading zeros, negative values, scientific notation, or overflow).
- **Plaintext credential fields are strictly forbidden.** Presence of `key`, `api_key`, `secret`, `token`, `password`, `bearer`, `plaintext_key`, or `raw_key` anywhere in the root object, `cors`, or `keys[]` fails load with an explicit plaintext-rejection diagnostic.

### Example Configuration

```json
{
  "version": 1,
  "admin_enabled": false,
  "cors": {
    "allowed_origins": ["https://app.example.com"],
    "allowed_methods": ["GET", "POST", "DELETE", "HEAD", "OPTIONS"],
    "allowed_headers": [
      "Authorization",
      "Content-Type",
      "X-API-Key",
      "X-Tenant-Id",
      "X-TriPi-Tenant",
      "X-Request-ID"
    ],
    "allow_credentials": false,
    "max_age_seconds": 600
  },
  "keys": [
    {
      "key_id": "acme-primary",
      "key_sha256": "<64-hex-sha256-digest>",
      "tenant_id": "acme",
      "scopes": ["inference"],
      "rpm": 120,
      "max_concurrent": 4,
      "tpm": 200000
    },
    {
      "key_id": "acme-secondary",
      "key_sha256": "<64-hex-sha256-digest>",
      "tenant_id": "acme",
      "scopes": ["inference", "metrics"],
      "rpm": 120,
      "max_concurrent": 4,
      "tpm": 200000
    },
    {
      "key_id": "ops-admin",
      "key_sha256": "<64-hex-sha256-digest>",
      "tenant_id": "ops",
      "scopes": ["admin", "metrics"],
      "rpm": 60,
      "max_concurrent": 2,
      "tpm": 50000
    }
  ]
}
```

### Generating High-Entropy Keys & Digests

Generate at least 256 bits of cryptographic entropy per key and store **only** its SHA-256 hex digest in `--auth-config`:

```bash
RAW_KEY="tripi_$(openssl rand -hex 32)"
KEY_SHA256="$(printf '%s' "$RAW_KEY" | sha256sum | awk '{print $1}')"
echo "Give client: $RAW_KEY"
echo "Put in auth-config key_sha256: $KEY_SHA256"
```

### Field Validation Rules

| Field | Required | Constraints |
|---|---|---|
| `version` | No (default `1`) | Exact integer `1` |
| `admin_enabled` | No (default `false`) | Boolean; must be explicitly `true` to enable `/v1/admin/*` and model mutation |
| `cors` | No | Strict CORS policy object (see Section 5) |
| `keys` | Yes | Array of `1..64` key entries (`TRIPI_AUTH_MAX_KEYS = 64`) |
| `keys[].key_sha256` | Yes | Exact 64 hex chars (`[0-9a-fA-F]`), globally unique (case-normalized to 32 bytes), rejects degenerate/low-entropy placeholders (`< 12` distinct bytes) and `SHA-256("")` |
| `keys[].tenant_id` | Yes | `1..63` chars matching `[A-Za-z0-9][A-Za-z0-9._-]{0,62}`, forbidding `..` |
| `keys[].key_id` | No | Optional log label (`1..63` chars, same safe identifier grammar, globally unique); defaults to non-secret double-hash fingerprint `fp:<16hex>` |
| `keys[].scopes` | Yes | Non-empty array of unique named scopes from `["inference", "metrics", "admin"]` |
| `keys[].rpm` | Yes | Exact positive integer in `[1, 1000000]` (requests per minute) |
| `keys[].max_concurrent` | Yes | Exact positive integer in `[1, 4096]` (concurrent in-flight inference requests) |
| `keys[].tpm` | Yes | Exact positive integer in `[1, 1000000000]` (token budget per minute) |

### Per-Tenant Limit Consistency

Multiple keys may share the same `tenant_id` (for key rotation or separate inference vs. metrics credentials). All keys belonging to the same `tenant_id` **must** declare identical `(rpm, max_concurrent, tpm)` values; any mismatch fails configuration load immediately.

---

## 3. Credential Headers, Constant-Time Matching & Redaction

### Supported Credential Headers

Clients may authenticate using either canonical header:

- `Authorization: Bearer <token>` (exact `"Bearer "` scheme + single ASCII space)
- `x-api-key: <token>` (case-insensitive header name)

Both normalize to the exact same token SHA-256 digest and principal identity. The parser strictly rejects:

- Empty headers or empty Bearer tokens (`Authorization: Bearer `)
- Non-canonical schemes (`Basic ...`, lowercase `bearer ...`) or embedded whitespace / control characters / NULs
- Oversized tokens exceeding `255` bytes (`TRIPI_AUTH_TOKEN_MAX_LEN`)
- Duplicate `Authorization` headers or duplicate `x-api-key` headers (even with identical values) -> `400 Bad Request`
- Conflicting credentials (both `Authorization` and `x-api-key` present with different tokens, compared in constant time) -> `400 Bad Request`

### Constant-Time Matching & Zero Secret Leakage

- On every scoped-mode request, `tripi_auth` hashes the presented token with SHA-256 and scans **all 64 fixed key slots** (`0..63`) using volatile byte reads and branchless bitwise masking — **never** breaking early on a match so valid key slot position and count are not leaked via timing.
- Legacy `--api-key` matching also compares 32-byte SHA-256 digests in constant time (eliminating length timing side channels).
- Temporary raw token buffers are zeroed via volatile writes (`auth_secure_zero`) before returning.
- `TriPiAuthPrincipal` contains **zero** raw credential bytes and exposes only safe metadata (`tenant_id`, `key_id`, double-hashed `fingerprint`, `scopes`). Raw credentials are never forwarded to schedulers, engines, caches, or logs. Use `tripi_auth_redact_credential()` (`[REDACTED]`) and `tripi_auth_principal_log_id()` for diagnostics.

---

## 4. Access Policy Matrix (`401` / `403` / `503`)

Route classification runs before body allocation or reading, and blocks path-traversal bypasses (e.g. `/v1/admin/../health` never matches public `/health`).

| Route Class | Examples | No-Auth Mode | Legacy `--api-key` | Scoped `--auth-config` |
|---|---|---|---|---|
| **Public** | `GET`/`HEAD` `/health`, `/ready`; valid `OPTIONS` preflight | Allow (`200`/`204`) | Allow (`200`/`204`) | Allow (`200`/`204`) |
| **Inference** | `/v1/chat/completions`, `/v1/completions`, `/v1/models*`, `/v1/mongrelkv/pages*`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`, unknown routes | Allow | `401` if invalid; Allow if valid | `401` if missing/invalid; `403` without `inference` scope; Allow with `inference` |
| **Metrics** | `/metrics`, `/metrics/prometheus` | Allow | `401` if invalid; Allow if valid | `401` if missing/invalid; `403` without `metrics` scope; Allow with `metrics` |
| **Admin & Model Mutation** | `/v1/admin/*`, `/api/create`, `/api/copy`, `/api/delete`, `/api/pull`, `/api/push`, `/api/blobs/*` | **`503`** (disabled) | `401` if invalid; **`403`** if valid (**no implicit elevation!**) | `401` if missing/invalid; **`403`** without `admin` scope; **`503`** if `admin_enabled=false`; Allow only if `admin` scope + `admin_enabled=true` |
| **Shared Recall & Tool Archives** | `/v1/recall/{ingest,query,compress,range,reindex}` (incl. MCP) | Allow | `401` if invalid; Allow if valid | `401` if missing/invalid; **`403`** until R2 tenant isolation lands |

Key security guarantees:
- **No implicit elevation:** A legacy `--api-key` can **never** authorize `/v1/admin/*` or model mutation (`tripi_auth_can_mutate_model()` returns `false` and admin routes return `403`).
- **No unprivileged admin probing:** In scoped mode with `admin_enabled: false`, callers lacking `admin` scope receive `403`; only an authenticated `admin`-scoped caller receives `503 Service Unavailable`.

---

## 5. Narrowly Validated CORS Preflight (`OPTIONS`)

- **Scoped mode default (fail-closed):** When `cors` or `cors.allowed_origins` is omitted/empty, cross-origin `OPTIONS` preflights are denied with `403`.
- **Legacy modes default:** Preserves existing wildcard (`*`) compatibility unless overridden via `tripi_auth_set_cors()`.
- **Validation rules:**
  - `OPTIONS` with `Content-Length > 0` -> `400 Bad Request`.
  - Malformed `Origin`, missing `Access-Control-Request-Method` (in strict non-wildcard mode), or malformed `Access-Control-Request-Headers` (empty items, trailing commas, non-tchar bytes) -> `400 Bad Request`.
  - Origin not in `allowed_origins` -> `403 Forbidden`.
  - Method not in `allowed_methods` -> `405 Method Not Allowed`.
  - Any requested header not in `allowed_headers` (case-insensitive) -> `403 Forbidden`.
  - Config validation rejects `allow_credentials: true` combined with wildcard `"*"`, mixing `"*"` with explicit origins, origins with paths/queries, and forbidden methods (`TRACE`, `CONNECT`).
  - Allowed explicit origins emit `Access-Control-Allow-Origin: <origin>` plus `Vary: Origin`.

---

## 6. Tenant Resolution & Anti-Spoofing

- **Scoped mode (`--auth-config`):**
  - Principal resolution occurs **before** applying defaults, selecting adapters, or accessing MKKV/prefix/conversation stores.
  - Both `X-Tenant-Id` and `X-TriPi-Tenant` headers (and JSON body `tenant_id`) are validated against `principal.tenant_id`.
  - Any mismatching header or body tenant ID is rejected with **`403 Forbidden`** (headers are rejected pre-body in H1's authz hook).
  - Malformed, empty, NUL-containing, truncated, oversized (`> 63` bytes), or conflicting (`X-Tenant-Id` vs `X-TriPi-Tenant`) tenant fields are rejected with **`400 Bad Request`**.
  - When omitted or matching, the effective tenant is always the authenticated key's configured `tenant_id`.
- **Legacy modes (`--api-key` or no-auth):**
  - Preserves exact existing `tripi_server.c` tenant namespace derivation (`auth_<16hex>` / `auth_<16hex>_<16hex>` / `<raw_tenant>` / `default`) and `63`-byte / NUL checks.
  - An arbitrary `X-Tenant-Id`, `X-TriPi-Tenant`, or JSON `tenant_id` (e.g. `"admin"`) can **never** authorize admin routes, model mutation, or private scoped features.

---

## 7. Shared Per-Tenant Quotas & Owned Leases

In scoped mode, all API keys sharing a `tenant_id` share **one** thread-safe `AuthTenantBucket` guarded by a per-tenant `pthread_mutex_t` on a monotonic 60-second window (`CLOCK_MONOTONIC`):

1. **Atomic Acquire (`tripi_auth_quota_acquire` / `tripi_auth_quota_acquire_for_route`):**
   - Atomically verifies:
     1. `in_flight < max_concurrent` (returns `429` + `Retry-After: 1` on saturation)
     2. `requests_in_window < rpm` (returns `429` + `Retry-After: <remaining_window_seconds>` on saturation)
     3. `tokens_in_window + reserved_tokens <= tpm` (overflow-safe bounded reservation; returns `429` + `Retry-After: <remaining_window_seconds>` on saturation)
   - Only commits `(in_flight++, requests_in_window++, tokens_in_window += reserved_tokens)` when **all three** checks pass.
   - Control, liveness (`/health`), readiness (`/ready`), metrics (`/metrics*`), and admin (`/v1/admin/*`) operations bypass inference quota saturation via `tripi_auth_route_requires_quota()` / `tripi_auth_quota_acquire_for_route()` so operators can inspect and drain a saturated server.
2. **Once-Only Token Reconciliation (`tripi_auth_quota_reconcile`):**
   - Adjusts the reserved token budget to actual `prompt_tokens + generated_tokens` **exactly once** (subsequent calls return `TRIPI_AUTH_LEASE_ERR_ALREADY_RECONCILED`).
   - Cleanly refunds unused tokens on partial generation, early EOS, client disconnect, or pre-generation errors.
   - Handles 60-second window rollover safely: if the window rolled over mid-request, old-window reservations are never subtracted from the new window (preventing underflow or phantom credits), while any unreserved overrun is charged.
3. **Exact-Once Release (`tripi_auth_quota_release`):**
   - `TriPiAuthQuotaLease` uses atomic state transitions (`__atomic_compare_exchange_n`) enforcing:
     - **Zero release before acquire:** Releasing a zero-initialized or failed-acquire lease returns `TRIPI_AUTH_LEASE_ERR_NOT_ACQUIRED` without touching `in_flight`.
     - **Exact-once release:** Even under concurrent release calls from multiple threads or explicit release + H1 cleanup hook execution, `in_flight` is decremented **exactly once** and subsequent calls return `TRIPI_AUTH_LEASE_ERR_ALREADY_RELEASED`.
   - For H1 cleanup registration (`tripi_http_conn_add_cleanup`), use `tripi_auth_quota_lease_cleanup_free_cb` for a heap-allocated `TriPiAuthQuotaLease *` (or `tripi_auth_quota_lease_cleanup_cb` for a long-lived request context struct) because H1 invokes cleanup hooks after the route handler returns.

---

## 8. Scoped-Mode Recall & Tool-Archive Isolation (Until R2)

TriPi's tenant-scoped MKKV page cache (`/v1/mongrelkv/pages*`), prefix cache keys, and conversation boundaries remain enforced in scoped mode. However, the shared MongrelDB recall store and `ToolOutputArchive` lack multi-tenant isolation until Roadmap task **R2** lands.

Accordingly, in `--auth-config` scoped mode:

- `tripi_auth_recall_allowed()` returns `false` with HTTP status `403`.
- All direct recall/tool-archive endpoints (`/v1/recall/ingest`, `/v1/recall/query`, `/v1/recall/compress`, `/v1/recall/range`, `/v1/recall/reindex`) — which also back the stdio MCP server (`scripts/tripi_recall_mcp.py`) — are denied with **`403 Forbidden`** at pre-body authorization.
- `tripi_auth_check_recall_request()` suppresses automatic recall injection in both OpenAI (`/v1/chat/completions`) and Ollama (`/api/chat`) handlers and rejects explicit recall requests (`use_recall: true`) with **`403 Forbidden`**.
- `tripi_auth_validate_startup_recall_config()` checks startup flags when `--auth-config` is active:
  - With `strict_reject = true`, `--recall-auto` fails startup with a clear diagnostic.
  - With `strict_reject = false`, `--recall-auto` is explicitly disabled (`effective_recall_auto = false`) with a clear warning diagnostic.

Legacy no-auth and single-key modes retain existing recall and MCP behavior unchanged.

---

## 9. Verification

Run the host sanitizer, TSan, fuzz replay, and AArch64 cross-compile checks:

```bash
# ASan + UBSan + LSan and TSan unit + H1 socketpair integration suite
make test-auth-unit

# Deterministic parser/header fuzz corpus replay (ASan + UBSan + LSan)
FUZZ_TARGETS=auth bash tests/fuzz/run_fuzz_corpus.sh

# Short libFuzzer / mutation smoke
FUZZ_TARGETS=auth bash tests/fuzz/run_fuzz_smoke.sh

# AArch64 (CIX P1 / Cortex-A720) cross-compile check
zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
    -Wall -Wextra -Werror -Wno-unused-function -I csrc \
    -c csrc/tripi_auth.c -o /tmp/chk_tripi_auth.o && rm -f /tmp/chk_tripi_auth.o
```
