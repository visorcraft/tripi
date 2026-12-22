#!/usr/bin/env bash
# tests/host/test_deploy_validation_unit.sh - Portable host validation suite for TriPi
# Phase 10 D8 end-to-end deployment validation harness (`scripts/run_deploy_validation.sh`).
#
# Validates:
#   1. Executable permissions, bash -n syntax, static CIX P1 safety audit (zero forced-kill
#      escalation, zero active AIPU devfreq access), board-agnostic doc hygiene, and
#      PENDING hardware milestone evidence template in docs/DEPLOYMENT_VALIDATION.md.
#   2. --dry-run across native, packaged, and container modes: complete JSON manifest schema,
#      all 7 D8 scenario stages, D1 Python & D3 container hooks, negative catalog/auth
#      rejection (unknown key, plaintext api_key), and strict secret redaction with injected
#      env & CLI canary secrets.
#   3. Live local loopback (127.0.0.1) end-to-end integration against a lightweight Python
#      mock tripi-server implementing scoped SHA-256 auth, 2-model S3 catalog, OpenAI &
#      Ollama streaming/non-streaming APIs, queue saturation (429/503), mid-stream client
#      disconnect, Ollama keep_alive pinned/positive-TTL/zero eviction with RAM release,
#      conflicting accel lease refusal (503), failed load (500) + recovery, admin drain
#      (503)/resume/reload, concurrent /metrics + /metrics/prometheus scrapes, and graceful
#      SIGTERM drain during live SSE + NDJSON streams.
#   4. Hung-server non-SIGKILL teardown safety check: proves run_deploy_validation.sh NEVER
#      escalates to SIGKILL, sets board_unsafe=true, forced_kill_used=false, leaves the live
#      process running, and cleans up cleanly via test control file afterward.
#   5. Zero orphan processes and zero /tmp/tripi_deploy_val.* directory leaks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_deploy_val_unit.XXXXXX)"
HUNG_CTRL_FILE="$TMP/hung_server_release.flag"
HUNG_PID_FILE="$TMP/hung_server.pid"

cleanup() {
    # Release any hung mock server cleanly via control file if still running
    if [[ -f "$HUNG_PID_FILE" ]]; then
        printf 'release\n' > "$HUNG_CTRL_FILE" 2>/dev/null || true
        local hpid
        hpid="$(cat "$HUNG_PID_FILE" 2>/dev/null || true)"
        if [[ -n "$hpid" && "$hpid" =~ ^[0-9]+$ ]]; then
            for _ in $(seq 1 40); do
                kill -0 "$hpid" 2>/dev/null || break
                sleep 0.05
            done
        fi
    fi
    chmod -R u+w "$TMP" 2>/dev/null || true
    rm -rf "$TMP"
}
trap cleanup EXIT

RUNNER="$ROOT/scripts/run_deploy_validation.sh"
SELF="$ROOT/tests/host/test_deploy_validation_unit.sh"
DOC="$ROOT/docs/DEPLOYMENT_VALIDATION.md"

PASS=0
FAIL=0

pass() {
    PASS=$((PASS + 1))
    printf '  [PASS] %s\n' "$1"
}

fail() {
    FAIL=$((FAIL + 1))
    printf '  [FAIL] %s\n' "$1" >&2
}

echo "=== TriPi D8 End-to-End Deployment Validation Host Unit Suite ==="

# Snapshot any pre-existing /tmp/tripi_deploy_val.* entries (unrelated to this run)
ls -1d /tmp/tripi_deploy_val.* 2>/dev/null | sort > "$TMP/tmp_before.txt" || true

# ---------------------------------------------------------------------------
# [1/5] Permissions, bash -n syntax, static CIX P1 safety & board-agnostic audit
# ---------------------------------------------------------------------------
echo "== [1/5] Checking permissions, bash -n syntax, static safety audit, and docs"

if [[ -x "$RUNNER" && -x "$SELF" ]]; then
    pass "1a. Executable bits (+x) set on run_deploy_validation.sh and test_deploy_validation_unit.sh"
else
    fail "1a. Missing +x permission on D8 script(s)"
fi

if bash -n "$RUNNER" && bash -n "$SELF"; then
    pass "1b. bash -n syntax check passes for all D8 shell scripts"
else
    fail "1b. bash -n syntax check failed"
fi

if python3 - "$RUNNER" "$DOC" <<'PYEOF'
import os, re, sys

runner_path, doc_path = sys.argv[1:3]
errors = []

runner_txt = open(runner_path, encoding="utf-8").read()
for idx, ln in enumerate(runner_txt.splitlines(), 1):
    code = ln.split("#", 1)[0]
    if re.search(r"\b(SIGKILL|kill\s+-9|kill\s+-KILL|timeout\s+-k)\b", code):
        errors.append(f"run_deploy_validation.sh:{idx}: forbidden forced-kill token in active line")
    if "/sys/class/devfreq" in code:
        errors.append(f"run_deploy_validation.sh:{idx}: forbidden /sys/class/devfreq in active line")

# Verify docs/DEPLOYMENT_VALIDATION.md exists and has required runbook + PENDING template
if not os.path.isfile(doc_path):
    errors.append("docs/DEPLOYMENT_VALIDATION.md is missing")
else:
    doc_txt = open(doc_path, encoding="utf-8").read()
    for req in (
        "CIX P1 (Sky1 / CD8180)",
        "run_deploy_validation.sh",
        "test_deploy_validation_unit.sh",
        "PENDING",
        "perf_mode.sh off",
        "/v1/admin/drain",
        "/v1/admin/resume",
        "keep_alive",
        "SIGTERM",
    ):
        if req not in doc_txt:
            errors.append(f"docs/DEPLOYMENT_VALIDATION.md missing required token: {req}")

    # Board-agnostic audit across runner and doc
    forbidden_host_patterns = [
        (r"\bssh\s+[a-z0-9._-]+@", "hardcoded SSH user@host"),
        (r"\b192\.168\.[0-9]+\.[0-9]+\b", "private LAN IP"),
        (r"\b[a-z0-9-]+\.local\b", "mDNS .local hostname"),
        (r"(?i)\borange\s*pi\b", "single SBC brand mention"),
        (r"(?i)\borion\s*o6", "single SBC brand mention"),
        (r"(?i)\bagent-orange\b", "internal board hostname"),
    ]
    for fp, content in ((runner_path, runner_txt), (doc_path, doc_txt)):
        for pat, label in forbidden_host_patterns:
            if re.search(pat, content):
                errors.append(f"{os.path.basename(fp)}: board-agnostic violation ({label})")

if errors:
    for e in errors:
        sys.stderr.write(f"AUDIT ERROR: {e}\n")
    sys.exit(1)
PYEOF
then
    pass "1c. Static safety audit (zero forced-kill, zero active AIPU devfreq), board-agnostic hygiene, and PENDING runbook checks pass"
else
    fail "1c. Static safety or documentation audit failed"
fi

# ---------------------------------------------------------------------------
# [2/5] --dry-run schema validation, modes, D1/D3 hooks, negative gates & secret redaction
# ---------------------------------------------------------------------------
echo "== [2/5] Testing --dry-run manifests, modes, negative validation, and strict secret redaction"

CANARY_ENV_1="tripi_deadbeefcafebabe00112233445566778899aabbccddeeff001122334455"
CANARY_ENV_2="sk-d8-unittest-dummy-secret-alpha-9876543210"
CANARY_ENV_3="SUPER_SECRET_ADMIN_CANARY_TOKEN_XYZ123"
CANARY_FLAG_1="FLAG_SECRET_CANARY_API_KEY_55555"
CANARY_FLAG_2="FLAG_CUSTOM_TOKEN_CANARY_77777"

MANIFEST_NATIVE="$TMP/manifest_native.json"
DRY_OUT_1="$TMP/dry_native.log"

if TRIPI_API_KEY="$CANARY_ENV_1" \
   TRIPI_AUTH_API_KEY="$CANARY_ENV_2" \
   TRIPI_ADMIN_KEY="$CANARY_ENV_3" \
   OPENAI_API_KEY="$CANARY_ENV_2" \
   bash "$RUNNER" \
       --dry-run \
       --mode native \
       --out-manifest "$MANIFEST_NATIVE" \
       --extra-server-arg "--api-key" \
       --extra-server-arg "$CANARY_FLAG_1" \
       --extra-server-arg "--custom-token=$CANARY_FLAG_2" \
       >"$DRY_OUT_1" 2>&1; then
    if python3 - "$MANIFEST_NATIVE" "$DRY_OUT_1" \
        "$CANARY_ENV_1" "$CANARY_ENV_2" "$CANARY_ENV_3" "$CANARY_FLAG_1" "$CANARY_FLAG_2" <<'PYEOF'
import json, re, sys

mpath, logpath = sys.argv[1], sys.argv[2]
canaries = sys.argv[3:]

raw_m = open(mpath, encoding="utf-8").read()
raw_log = open(logpath, encoding="utf-8").read()
doc = json.loads(raw_m)

assert doc["schema_version"] == 1
assert doc["harness"] == "tripi-deploy-validation-d8"
assert doc["mode"] == "native"
assert doc["dry_run"] is True
assert doc["overall_status"] == "DRY_RUN_PASS"
assert doc["hardware_milestone_status"] == "PENDING"

# Provenance checks
prov = doc["provenance"]
assert len(prov["git_commit"]) >= 7
assert prov["tripi_version"]
assert "server_bin" in prov["binary_hashes"]
assert "container_script" in prov["binary_hashes"]

# Config summary checks
cfg = doc["config_summary"]
assert len(cfg["catalog_models"]) >= 3  # 2 CPU roles + fault-probe
roles = {m["role"] for m in cfg["catalog_models"]}
assert "chat" in roles and "completion" in roles
assert len(cfg["auth_tenants"]) >= 2
assert cfg["auth_plaintext_keys_present"] is False
assert cfg["catalog_sha256"] and len(cfg["catalog_sha256"]) == 64
assert cfg["auth_sha256"] and len(cfg["auth_sha256"]) == 64

# All 7 D8 stages present
step_ids = [s["id"] for s in doc["steps"]]
expected_ids = [
    "1_catalog_and_auth",
    "2_server_startup_and_lifecycle",
    "3_multitenant_api_and_snapshots",
    "4_resilience_residency_and_faults",
    "5_admin_metrics_and_graceful_sigterm",
    "6_d1_python_hook",
    "7_d3_container_hook",
]
assert step_ids == expected_ids, f"unexpected step ids: {step_ids}"
assert doc["steps"][0]["status"] == "PASS"
for s in doc["steps"][1:5]:
    assert s["status"] == "PENDING", f"expected PENDING in dry-run for {s['id']}, got {s['status']}"

# Safety invariants
saf = doc["safety_invariants"]
assert saf["forced_kill_used"] is False
assert saf["board_unsafe"] is False
assert saf["aipu_devfreq_touched"] is False
assert saf["secret_redaction_verified"] is True
assert saf["registered_secret_count"] >= 5

# Strict secret redaction check: ZERO injected secrets in manifest or stdout/stderr!
for c in canaries:
    assert c not in raw_m, f"SECRET LEAKED into manifest: {c[:12]}..."
    assert c not in raw_log, f"SECRET LEAKED into runner output: {c[:12]}..."
assert "[REDACTED]" in raw_m, "expected [REDACTED] markers for injected secret flags"
assert not re.search(r"Bearer\s+(?!\[REDACTED\])\S+", raw_m), "unredacted Bearer token in manifest"
assert not re.search(r"\btripi_[0-9a-f]{16,}\b", raw_m), "unredacted tripi_ token in manifest"
PYEOF
    then
        pass "2a. --dry-run native manifest schema, all 7 D8 stages, and strict secret redaction PASS"
    else
        fail "2a. --dry-run native manifest schema or secret redaction check failed"
    fi
else
    cat "$DRY_OUT_1" >&2
    fail "2a. run_deploy_validation.sh --dry-run (native) exited non-zero"
fi

# 2b. Packaged mode dry-run (verifies packaging/tripi-server.service safety audit)
MANIFEST_PKG="$TMP/manifest_packaged.json"
if bash "$RUNNER" --dry-run --mode packaged --out-manifest "$MANIFEST_PKG" >/dev/null 2>&1 \
    && python3 - "$MANIFEST_PKG" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
assert doc["mode"] == "packaged"
assert doc["overall_status"] == "DRY_RUN_PASS"
s2 = next(s for s in doc["steps"] if s["id"] == "2_server_startup_and_lifecycle")
assert s2["details"]["packaged_systemd_audit"]["ok"] is True
PYEOF
then
    pass "2b. --dry-run --mode packaged verifies tripi-server.service non-forced-kill & kernel-tunable safety"
else
    fail "2b. --dry-run --mode packaged check failed"
fi

# 2c. Container mode dry-run with D1 Python client + D3 container hook + accel candidate
MANIFEST_CTR="$TMP/manifest_container.json"
if bash "$RUNNER" --dry-run --mode container \
    --python-client "$ROOT/bindings/python" \
    --container-script "$ROOT/packaging/container-run.sh" \
    --d3-accel-verified \
    --accel-model /models/gemma4-accel.gguf \
    --out-manifest "$MANIFEST_CTR" >/dev/null 2>&1 \
    && python3 - "$MANIFEST_CTR" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
assert doc["mode"] == "container"
assert doc["overall_status"] == "DRY_RUN_PASS"
s6 = next(s for s in doc["steps"] if s["id"] == "6_d1_python_hook")
s7 = next(s for s in doc["steps"] if s["id"] == "7_d3_container_hook")
assert s6["status"] == "PASS", s6
assert s6["details"]["probe"]["struct_sizes"]["TriPiAbiGenOptions"] == 128
assert s7["status"] == "PASS", s7
assert s7["details"]["accel_without_confirm_rejected"] is True
assert s7["details"]["accel_verified_plan_ok"] is True
assert any(m["id"] == "accel-candidate" for m in doc["config_summary"]["catalog_models"])
assert any(m["id"] == "accel-conflict" for m in doc["config_summary"]["catalog_models"])
PYEOF
then
    pass "2c. --dry-run --mode container validates D1 Python ABI hook, D3 safe-stop & fail-closed --accel gate, and accel catalog pair"
else
    fail "2c. --dry-run --mode container / D1+D3 hook check failed"
fi

# 2d. Negative strict-config gates: reject plaintext key in auth.json & unknown key in catalog.json
cat > "$TMP/bad_auth.json" <<'EOF'
{
  "version": 1,
  "admin_enabled": true,
  "keys": [
    {
      "api_key": "plaintext-must-be-rejected",
      "key_sha256": "11223344556677889900aabbccddeeff00112233445566778899aabbccddeeff",
      "tenant_id": "t1",
      "scopes": ["inference"],
      "rpm": 10,
      "max_concurrent": 1,
      "tpm": 1000
    }
  ]
}
EOF
cat > "$TMP/bad_catalog.json" <<'EOF'
{
  "ram_budget_bytes": 1073741824,
  "unexpected_root_key": true,
  "models": [
    {
      "id": "m1",
      "model_path": "/models/a.gguf",
      "resident_bytes": 1048576
    }
  ]
}
EOF

NEG_AUTH_RC=0
bash "$RUNNER" --dry-run --auth-config "$TMP/bad_auth.json" >/dev/null 2>&1 || NEG_AUTH_RC=$?
NEG_CAT_RC=0
bash "$RUNNER" --dry-run --models-catalog "$TMP/bad_catalog.json" >/dev/null 2>&1 || NEG_CAT_RC=$?

if [[ "$NEG_AUTH_RC" -ne 0 && "$NEG_CAT_RC" -ne 0 ]]; then
    pass "2d. Negative strict-config gates reject plaintext auth.json and unknown catalog key"
else
    fail "2d. Negative strict-config gate failed (auth_rc=$NEG_AUTH_RC cat_rc=$NEG_CAT_RC)"
fi

# 2e. Verify generated catalog & auth.json against REAL C S3/H2 strict parsers (ASan+UBSan)
if command -v gcc >/dev/null 2>&1; then
    CFG_WD="$TMP/c_parser_wd"
    cat > "$TMP/verify_real_c_parsers.c" <<'CEOF'
#include <stdio.h>
#include "tripi_model_manager.h"
#include "tripi_auth.h"

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    char err[512] = {0};

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    if (tripi_model_catalog_parse_file(argv[1], &cat, err, sizeof(err)) != 0) {
        fprintf(stderr, "S3 parse failed: %s\n", err);
        return 1;
    }
    if (cat.n_models < 5u || cat.ram_budget_bytes == 0ULL) {
        fprintf(stderr, "unexpected catalog model count=%zu\n", cat.n_models);
        tripi_model_catalog_free(&cat);
        return 1;
    }
    tripi_model_catalog_free(&cat);

    TriPiAuth auth = {0};
    if (tripi_auth_init_from_file(&auth, argv[2], err, sizeof(err)) != 0) {
        fprintf(stderr, "H2 auth parse failed: %s\n", err);
        return 1;
    }
    if (tripi_auth_key_count(&auth) != 3u || tripi_auth_tenant_count(&auth) != 3u ||
        !tripi_auth_admin_enabled(&auth)) {
        fprintf(stderr, "unexpected auth counts keys=%zu tenants=%zu admin=%d\n",
                tripi_auth_key_count(&auth), tripi_auth_tenant_count(&auth),
                (int)tripi_auth_admin_enabled(&auth));
        tripi_auth_destroy(&auth);
        return 1;
    }
    tripi_auth_destroy(&auth);
    return 0;
}
CEOF
    if bash "$RUNNER" --dry-run --workdir "$CFG_WD" --accel-model /models/gemma4-accel.gguf >/dev/null 2>&1 \
        && gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
            -fsanitize=address,undefined -fno-omit-frame-pointer \
            -I"$ROOT/csrc" "$TMP/verify_real_c_parsers.c" \
            "$ROOT/csrc/tripi_model_manager.c" "$ROOT/csrc/tripi_auth.c" \
            "$ROOT/csrc/tripi_strict_cfg.c" "$ROOT/csrc/tripi_json.c" "$ROOT/csrc/tripi_hash.c" \
            -lm -pthread -o "$TMP/verify_real_c_parsers" \
        && ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
            "$TMP/verify_real_c_parsers" "$CFG_WD/models_catalog.json" "$CFG_WD/auth.json"; then
        pass "2e. Generated models_catalog.json and auth.json parse cleanly through real C S3/H2 strict parsers under ASan+UBSan+LSan"
    else
        fail "2e. Real C S3/H2 strict parser verification of generated configs failed"
    fi
fi

# ---------------------------------------------------------------------------
# [3/5] Live loopback mock-HTTP server integration end-to-end on 127.0.0.1
# ---------------------------------------------------------------------------
echo "== [3/5] Running live 127.0.0.1 mock-HTTP server integration end-to-end"

# Dummy regular files so model paths exist (fault-probe path intentionally does NOT exist)
dd if=/dev/zero of="$TMP/model_a.gguf" bs=1024 count=64 2>/dev/null
dd if=/dev/zero of="$TMP/model_b.gguf" bs=1024 count=64 2>/dev/null
dd if=/dev/zero of="$TMP/model_accel.gguf" bs=1024 count=64 2>/dev/null

MOCK_SERVER="$TMP/mock_tripi_server.py"
cat > "$MOCK_SERVER" <<'PYEOF'
#!/usr/bin/env python3
"""Lightweight faithful loopback mock of tripi-server for D8 host unit testing."""
import hashlib
import http.server
import json
import os
import signal
import socketserver
import sys
import threading
import time


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def parse_args(argv):
    cfg = {
        "models": None,
        "auth_config": None,
        "enable_admin": False,
        "host": "127.0.0.1",
        "port": 18980,
        "shutdown_grace_ms": 5000,
        "model_drain_timeout_ms": 5000,
    }
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--models":
            cfg["models"] = argv[i + 1]; i += 2
        elif a == "--auth-config":
            cfg["auth_config"] = argv[i + 1]; i += 2
        elif a == "--enable-admin":
            cfg["enable_admin"] = True; i += 1
        elif a == "--host":
            cfg["host"] = argv[i + 1]; i += 2
        elif a == "--port":
            cfg["port"] = int(argv[i + 1]); i += 2
        elif a == "--shutdown-grace-ms":
            cfg["shutdown_grace_ms"] = int(argv[i + 1]); i += 2
        elif a == "--model-drain-timeout-ms":
            cfg["model_drain_timeout_ms"] = int(argv[i + 1]); i += 2
        elif a in ("--http-keep-alive-ms", "--api-key"):
            i += 2
        else:
            i += 1
    return cfg


def parse_keep_alive_s(val):
    if val is None:
        return 300.0
    if isinstance(val, (int, float)):
        return -1.0 if val < 0 else (0.0 if val == 0 else float(val))
    if isinstance(val, str):
        s = val.strip().lower()
        if s.startswith("-"):
            return -1.0
        if s.endswith("ms"):
            return float(s[:-2]) / 1000.0
        if s.endswith("s"):
            return float(s[:-1])
        if s.endswith("m"):
            return float(s[:-1]) * 60.0
        return float(s)
    return 300.0


class MockState:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.lifecycle = "STARTING"
        self.ready_probes = 0
        self.stopping = False
        self.in_flight_streams = 0
        self.stream_done_cv = threading.Condition(self.lock)
        self.req_total = 0

        self.cat = json.load(open(cfg["models"], encoding="utf-8"))
        self.auth = json.load(open(cfg["auth_config"], encoding="utf-8"))
        self.admin_enabled = bool(cfg["enable_admin"] and self.auth.get("admin_enabled", False))

        self.keys_by_sha = {}
        self.tenant_in_flight = {}
        self.tenant_max_conc = {}
        for k in self.auth["keys"]:
            d = k["key_sha256"].lower()
            self.keys_by_sha[d] = k
            tid = k["tenant_id"]
            self.tenant_in_flight.setdefault(tid, 0)
            self.tenant_max_conc[tid] = int(k["max_concurrent"])

        self.models = {}
        self.model_order = []
        self.accel_owner = None
        now = time.monotonic()
        for spec in self.cat["models"]:
            mid = spec["id"]
            self.model_order.append(mid)
            pre = bool(spec.get("preload", False))
            self.models[mid] = {
                "spec": spec,
                "state": "READY" if pre else "EMPTY",
                "generation": 1 if pre else 0,
                "pinned": bool(spec.get("pinned", False)),
                "ttl_s": float(spec.get("ttl_seconds", 300)),
                "last_used": now,
                "active_leases": 0,
            }
            if pre and spec.get("device_policy") in ("accel", "npu", "gpu"):
                self.accel_owner = mid

    def reserved_bytes(self):
        return sum(
            m["spec"]["resident_bytes"]
            for m in self.models.values()
            if m["state"] == "READY"
        )

    def loaded_count(self):
        return sum(1 for m in self.models.values() if m["state"] == "READY")

    def device_reservations(self):
        return 1 if self.accel_owner is not None else 0

    def rss_mib(self):
        return round(42.0 + self.reserved_bytes() / (1024.0 * 1024.0 * 4.0), 2)

    def reap_expired(self):
        now = time.monotonic()
        with self.lock:
            for mid, m in self.models.items():
                if m["state"] == "READY" and not m["pinned"] and m["active_leases"] == 0:
                    if m["ttl_s"] >= 0 and (now - m["last_used"]) >= m["ttl_s"]:
                        m["state"] = "EMPTY"
                        if self.accel_owner == mid:
                            self.accel_owner = None

    def ensure_loaded(self, mid):
        with self.lock:
            if mid not in self.models:
                return 404, "model not found"
            m = self.models[mid]
            if m["state"] == "READY":
                m["last_used"] = time.monotonic()
                return 200, "ok"
            p = m["spec"].get("model_path") or m["spec"].get("gguf_path")
            if not p or not os.path.isfile(p):
                m["state"] = "FAULTED"
                return 500, "model file missing or corrupt"
            if m["spec"].get("device_policy") in ("accel", "npu", "gpu"):
                if self.accel_owner is not None and self.accel_owner != mid:
                    return 503, "accelerator device busy"
                self.accel_owner = mid
            m["state"] = "READY"
            m["generation"] += 1
            m["last_used"] = time.monotonic()
            return 200, "ok"

    def unload_model(self, mid):
        with self.lock:
            if mid not in self.models:
                return 404, None
            m = self.models[mid]
            if m["state"] in ("EMPTY", "FAULTED"):
                return 409, m
            m["state"] = "EMPTY"
            m["pinned"] = False
            if self.accel_owner == mid:
                self.accel_owner = None
            return 200, m


def main():
    cfg = parse_args(sys.argv)
    st = MockState(cfg)
    ignore_signals = os.environ.get("MOCK_IGNORE_SIGNALS") == "1"
    ctrl_file = os.environ.get("MOCK_CTRL_FILE", "")
    pid_file = os.environ.get("MOCK_PID_FILE", "")
    if pid_file:
        with open(pid_file, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()}\n")

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def send_json(self, code, obj, extra_headers=None):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def read_json(self):
            clen = int(self.headers.get("Content-Length", "0") or "0")
            if clen <= 0:
                return {}
            raw = self.rfile.read(clen)
            return json.loads(raw.decode("utf-8"))

        def authenticate(self, req_scope):
            auth_h = self.headers.get("Authorization")
            xkey_h = self.headers.get("X-API-Key")
            tok = None
            if auth_h and auth_h.startswith("Bearer "):
                tok = auth_h[7:].strip()
            elif xkey_h:
                tok = xkey_h.strip()
            if not tok:
                self.send_json(401, {"error": "unauthorized"})
                return None
            digest = hashlib.sha256(tok.encode("utf-8")).hexdigest()
            key_rec = st.keys_by_sha.get(digest)
            if not key_rec:
                self.send_json(401, {"error": "invalid_key"})
                return None
            hdr_tid = self.headers.get("X-Tenant-Id")
            if hdr_tid and hdr_tid != key_rec["tenant_id"]:
                self.send_json(403, {"error": "tenant_mismatch"})
                return None
            if req_scope not in key_rec["scopes"]:
                self.send_json(403, {"error": "forbidden_scope"})
                return None
            if req_scope == "admin" and not st.admin_enabled:
                self.send_json(503, {"error": "admin_disabled"})
                return None
            return key_rec

        def do_GET(self):
            st.reap_expired()
            with st.lock:
                st.req_total += 1

            if self.path == "/health":
                with st.lock:
                    self.send_json(200, {
                        "status": "ok",
                        "lifecycle_state": st.lifecycle,
                        "ready": st.lifecycle == "READY",
                        "rss_mib": st.rss_mib(),
                        "models_configured": len(st.models),
                        "models_loaded": st.loaded_count(),
                        "ram_budget_bytes": st.cat["ram_budget_bytes"],
                        "ram_reserved_bytes": st.reserved_bytes(),
                        "device_reservations": st.device_reservations(),
                        "admin_enabled": st.admin_enabled,
                    })
                return

            if self.path == "/ready":
                with st.lock:
                    st.ready_probes += 1
                    if st.lifecycle == "STARTING" and st.ready_probes >= 2:
                        st.lifecycle = "READY"
                    is_rdy = st.lifecycle == "READY"
                    lc = st.lifecycle
                if is_rdy:
                    self.send_json(200, {"ready": True, "state": lc})
                else:
                    self.send_json(503, {"ready": False, "state": lc}, {"Retry-After": "1"})
                return

            if self.path == "/v1/models":
                if not self.authenticate("inference"):
                    return
                with st.lock:
                    data = []
                    for mid in st.model_order:
                        m = st.models[mid]
                        data.append({
                            "id": mid,
                            "object": "model",
                            "role": m["spec"].get("role", "chat"),
                            "state": m["state"],
                            "loaded": m["state"] == "READY",
                            "generation": m["generation"],
                            "pinned": m["pinned"],
                            "resident_bytes": m["spec"]["resident_bytes"],
                            "active_leases": m["active_leases"],
                        })
                self.send_json(200, {"object": "list", "data": data})
                return

            if self.path == "/api/tags":
                if not self.authenticate("inference"):
                    return
                with st.lock:
                    models = [{"name": mid, "model": mid} for mid in st.model_order]
                self.send_json(200, {"models": models})
                return

            if self.path == "/api/ps":
                if not self.authenticate("inference"):
                    return
                with st.lock:
                    models = []
                    for mid in st.model_order:
                        m = st.models[mid]
                        if m["state"] == "READY":
                            models.append({
                                "name": mid,
                                "model": mid,
                                "size": m["spec"]["resident_bytes"],
                                "expires_at": "2999-12-31T23:59:59.000000Z" if m["pinned"] else "2026-12-23T01:00:00Z",
                            })
                self.send_json(200, {"models": models})
                return

            if self.path == "/metrics":
                if not self.authenticate("metrics"):
                    return
                with st.lock:
                    self.send_json(200, {
                        "requests_total": st.req_total,
                        "models_loaded": st.loaded_count(),
                        "ram_reserved_bytes": st.reserved_bytes(),
                        "lifecycle_state": st.lifecycle,
                    })
                return

            if self.path == "/metrics/prometheus":
                if not self.authenticate("metrics"):
                    return
                with st.lock:
                    txt = (
                        "# HELP tripi_requests_total Total HTTP requests\n"
                        "# TYPE tripi_requests_total counter\n"
                        f"tripi_requests_total {st.req_total}\n"
                        "# HELP tripi_models_loaded Loaded models\n"
                        "# TYPE tripi_models_loaded gauge\n"
                        f"tripi_models_loaded {st.loaded_count()}\n"
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(txt)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(txt)
                return

            self.send_json(404, {"error": "not_found"})

        def do_POST(self):
            st.reap_expired()
            with st.lock:
                st.req_total += 1

            # Admin routes
            if self.path == "/v1/admin/drain":
                if not self.authenticate("admin"):
                    return
                with st.lock:
                    if st.lifecycle == "STOPPING":
                        self.send_json(503, {"error": "server_stopping"})
                        return
                    st.lifecycle = "DRAINING"
                self.send_json(202, {"status": "draining", "state": "DRAINING", "ready": False})
                return

            if self.path == "/v1/admin/resume":
                if not self.authenticate("admin"):
                    return
                with st.lock:
                    if st.lifecycle == "STOPPING":
                        self.send_json(409, {"error": "server_stopping"})
                        return
                    st.lifecycle = "READY"
                self.send_json(200, {"status": "ready", "state": "READY", "ready": True})
                return

            if self.path.startswith("/v1/admin/models/"):
                if not self.authenticate("admin"):
                    return
                rest = self.path[len("/v1/admin/models/"):]
                if rest.endswith("/unload"):
                    mid = rest[:-len("/unload")]
                    code, m = st.unload_model(mid)
                    if code == 200:
                        self.send_json(200, {"id": mid, "state": m["state"], "generation": m["generation"], "action": "unload"})
                    else:
                        self.send_json(code, {"error": "unload_rejected"})
                    return
                if rest.endswith("/reload"):
                    mid = rest[:-len("/reload")]
                    with st.lock:
                        if mid not in st.models:
                            self.send_json(404, {"error": "not_found"})
                            return
                        m = st.models[mid]
                        m["state"] = "EMPTY"
                    code, msg = st.ensure_loaded(mid)
                    if code == 200:
                        with st.lock:
                            m = st.models[mid]
                            self.send_json(200, {"id": mid, "state": m["state"], "generation": m["generation"], "action": "reload"})
                    else:
                        self.send_json(code, {"error": msg})
                    return
                self.send_json(404, {"error": "not_found"})
                return

            # Inference routes
            key_rec = self.authenticate("inference")
            if not key_rec:
                return
            with st.lock:
                if st.lifecycle != "READY":
                    self.send_json(503, {"error": "draining_or_stopping"}, {"Retry-After": "1"})
                    return

            body = self.read_json()
            mid = body.get("model") or st.model_order[0]
            tid = key_rec["tenant_id"]

            # Ollama empty-prompt keep_alive ping
            if self.path == "/api/generate" and body.get("prompt", "") == "":
                if "keep_alive" in body:
                    ka_s = parse_keep_alive_s(body["keep_alive"])
                    is_admin = "admin" in key_rec["scopes"] and st.admin_enabled
                    if (ka_s <= 0.0) and not is_admin:
                        self.send_json(403, {"error": "policy_mutation_requires_admin"})
                        return
                    if ka_s == 0.0:
                        code, _ = st.unload_model(mid)
                        self.send_json(200 if code in (200, 409) else code, {"model": mid, "done": True, "done_reason": "unload"})
                        return
                    code, msg = st.ensure_loaded(mid)
                    if code != 200:
                        self.send_json(code, {"error": msg})
                        return
                    with st.lock:
                        m = st.models[mid]
                        if ka_s < 0:
                            m["pinned"] = True
                            m["ttl_s"] = -1.0
                        else:
                            m["pinned"] = False
                            m["ttl_s"] = ka_s
                        m["last_used"] = time.monotonic()
                    self.send_json(200, {"model": mid, "done": True, "done_reason": "load"})
                    return

            # Per-tenant concurrency quota
            with st.lock:
                if st.tenant_in_flight[tid] >= st.tenant_max_conc[tid]:
                    self.send_json(429, {"error": "rate_limit_concurrency"}, {"Retry-After": "1"})
                    return
                st.tenant_in_flight[tid] += 1

            lease_held = False
            stream_counted = False
            try:
                code, msg = st.ensure_loaded(mid)
                if code != 200:
                    self.send_json(code, {"error": msg})
                    return
                with st.lock:
                    st.models[mid]["active_leases"] += 1
                    lease_held = True

                is_stream = bool(body.get("stream", False))
                prompt_text = body.get("prompt") or ""
                if not prompt_text and isinstance(body.get("messages"), list) and body["messages"]:
                    prompt_text = str(body["messages"][-1].get("content", ""))

                if is_stream:
                    with st.lock:
                        st.in_flight_streams += 1
                        stream_counted = True
                    self.send_response(200)
                    ctype = "text/event-stream" if self.path.startswith("/v1/") else "application/x-ndjson"
                    self.send_header("Content-Type", ctype)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk_i in range(6):
                        if self.path.startswith("/v1/"):
                            ev = json.dumps({
                                "id": f"chatcmpl-{chunk_i}",
                                "model": mid,
                                "choices": [{"index": 0, "delta": {"content": f"tok{chunk_i} "}, "finish_reason": None}],
                            })
                            line = f"data: {ev}\n\n".encode("utf-8")
                        else:
                            line = (json.dumps({"model": mid, "response": f"tok{chunk_i} ", "done": False}) + "\n").encode("utf-8")
                        try:
                            self.wfile.write(line)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return
                        time.sleep(0.05)
                    if self.path.startswith("/v1/"):
                        self.wfile.write(b"data: [DONE]\n\n")
                    else:
                        self.wfile.write((json.dumps({"model": mid, "response": "", "done": True}) + "\n").encode("utf-8"))
                    try:
                        self.wfile.flush()
                    except OSError:
                        pass
                    return

                # Brief pacing on saturation prompts so concurrent bursts overlap reliably
                if "saturation-burst" in prompt_text:
                    time.sleep(0.18)

                reply = f"tenant={tid} model={mid} ok"
                if self.path == "/v1/chat/completions":
                    self.send_json(200, {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "model": mid,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
                    })
                elif self.path == "/v1/completions":
                    self.send_json(200, {
                        "id": "cmpl-mock",
                        "object": "text_completion",
                        "model": mid,
                        "choices": [{"index": 0, "text": reply, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
                    })
                elif self.path == "/api/chat":
                    self.send_json(200, {
                        "model": mid,
                        "message": {"role": "assistant", "content": reply},
                        "done": True,
                    })
                elif self.path == "/api/generate":
                    self.send_json(200, {
                        "model": mid,
                        "response": reply,
                        "done": True,
                    })
                else:
                    self.send_json(404, {"error": "not_found"})
            finally:
                with st.lock:
                    st.tenant_in_flight[tid] = max(0, st.tenant_in_flight[tid] - 1)
                    if lease_held:
                        st.models[mid]["active_leases"] = max(0, st.models[mid]["active_leases"] - 1)
                        st.models[mid]["last_used"] = time.monotonic()
                    if stream_counted:
                        st.in_flight_streams = max(0, st.in_flight_streams - 1)
                        if st.in_flight_streams == 0:
                            st.stream_done_cv.notify_all()

    httpd = ThreadingHTTPServer((cfg["host"], cfg["port"]), Handler)
    shutdown_evt = threading.Event()

    def on_sig(signum, _frame):
        if ignore_signals:
            return
        with st.lock:
            st.lifecycle = "STOPPING"
            st.stopping = True
        shutdown_evt.set()

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    def reaper_loop():
        while not shutdown_evt.is_set():
            st.reap_expired()
            if ignore_signals and ctrl_file and os.path.exists(ctrl_file):
                shutdown_evt.set()
                break
            time.sleep(0.05)

    threading.Thread(target=reaper_loop, daemon=True).start()

    def serve_thread():
        httpd.serve_forever(poll_interval=0.05)

    srv_t = threading.Thread(target=serve_thread, daemon=True)
    srv_t.start()

    shutdown_evt.wait()
    # Wait for active live streams to finish cleanly before closing
    grace_deadline = time.monotonic() + (cfg["shutdown_grace_ms"] / 1000.0)
    with st.lock:
        while st.in_flight_streams > 0 and time.monotonic() < grace_deadline:
            st.stream_done_cv.wait(timeout=0.05)
    httpd.shutdown()
    httpd.server_close()
    sys.exit(0)


if __name__ == "__main__":
    main()
PYEOF
chmod 0755 "$MOCK_SERVER"

MANIFEST_LIVE="$TMP/manifest_live.json"
LIVE_LOG="$TMP/live_run.log"
LIVE_CANARY="tripi_11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff"

if TRIPI_API_KEY="$LIVE_CANARY" \
   bash "$RUNNER" \
       --mode native \
       --server-bin "$MOCK_SERVER" \
       --model-a "$TMP/model_a.gguf" \
       --model-b "$TMP/model_b.gguf" \
       --accel-model "$TMP/model_accel.gguf" \
       --python-client "$ROOT/bindings/python" \
       --container-script "$ROOT/packaging/container-run.sh" \
       --grace-ms 3000 \
       --model-drain-ms 2000 \
       --keep-alive-ttl-s 1 \
       --port 0 \
       --out-manifest "$MANIFEST_LIVE" \
       >"$LIVE_LOG" 2>&1; then
    if python3 - "$MANIFEST_LIVE" "$LIVE_LOG" "$LIVE_CANARY" <<'PYEOF'
import json, re, sys

mpath, lpath, canary = sys.argv[1:4]
raw = open(mpath, encoding="utf-8").read()
raw_log = open(lpath, encoding="utf-8").read()
doc = json.loads(raw)

assert doc["dry_run"] is False
assert doc["overall_status"] == "PASS", doc["overall_status"]
# Mock python server must NOT claim MEASURED CIX P1 board status!
assert doc["hardware_milestone_status"] == "PENDING", doc["hardware_milestone_status"]

steps = {s["id"]: s for s in doc["steps"]}
for sid in (
    "1_catalog_and_auth",
    "2_server_startup_and_lifecycle",
    "3_multitenant_api_and_snapshots",
    "4_resilience_residency_and_faults",
    "5_admin_metrics_and_graceful_sigterm",
    "6_d1_python_hook",
    "7_d3_container_hook",
):
    assert steps[sid]["status"] == "PASS", f"step {sid} failed: {steps[sid]}"

# Verify key D8 assertions in manifest details
s2 = steps["2_server_startup_and_lifecycle"]["details"]
assert s2["saw_starting_503"] is True
assert s2["unauth_models_status"] == 401
assert s2["tenant_spoof_status"] == 403
assert s2["nonadmin_drain_status"] == 403

s3 = steps["3_multitenant_api_and_snapshots"]["details"]
assert s3["lazy_model_unloaded_before_call"] is True
assert s3["wrong_context_reuse_detected"] is False

s4 = steps["4_resilience_residency_and_faults"]["details"]
assert any(c in (429, 503) for c in s4["saturation_codes"])
assert s4["keep_alive_nonadmin_denied"] == 403
assert s4["keep_alive_pinned_ok"] is True
assert s4["keep_alive_positive_ttl_evicted"] is True
assert s4["keep_alive_zero_unloaded"] is True
assert s4["ram_reservation_released"] is True
assert s4["accel_conflict_check"]["conflict_refusal_status"] == 503
assert s4["accel_conflict_check"]["device_reservations_final"] == 0
assert s4["fault_model_status"] == 500
assert s4["post_fault_recovery_status"] == 200

s5 = steps["5_admin_metrics_and_graceful_sigterm"]["details"]
assert s5["drain_status"] == 202
assert s5["ready_during_drain"] == 503
assert s5["openai_rejected_during_drain"] == 503
assert s5["ollama_rejected_during_drain"] == 503
assert s5["resume_status"] == 200
assert s5["reload_generation_after"] > s5["reload_generation_before"]
assert s5["concurrent_metrics_scrapes_ok"] >= 4
assert s5["concurrent_metrics_scrapes_err"] == 0
assert s5["live_sse_chunks"] >= 1
assert s5["live_ndjson_chunks"] >= 1
assert s5["sigterm_teardown"]["exited"] is True
assert s5["sigterm_teardown"]["exit_code"] == 0
assert s5["sigterm_teardown"]["forced_kill_used"] is False
assert s5["sigterm_teardown"]["board_unsafe"] is False

# Safety & redaction invariants
assert doc["safety_invariants"]["forced_kill_used"] is False
assert doc["safety_invariants"]["board_unsafe"] is False
assert doc["safety_invariants"]["secret_redaction_verified"] is True
assert canary not in raw and canary not in raw_log
assert not re.search(r"\btripi_[0-9a-f]{16,}\b", raw)
PYEOF
    then
        pass "3. Live 127.0.0.1 mock-HTTP end-to-end validation (all 7 stages, drain 503, keep_alive TTL/RAM release, accel 503, concurrent metrics, graceful SIGTERM, redaction) PASS"
    else
        cat "$LIVE_LOG" >&2
        fail "3. Live mock-HTTP manifest assertion failed"
    fi
else
    cat "$LIVE_LOG" >&2
    fail "3. Live 127.0.0.1 mock-HTTP run failed"
fi

# ---------------------------------------------------------------------------
# [4/5] Hung-server non-SIGKILL teardown safety check
# ---------------------------------------------------------------------------
echo "== [4/5] Verifying hung-server teardown NEVER escalates to forced kill"

MANIFEST_HUNG="$TMP/manifest_hung.json"
HUNG_LOG="$TMP/hung_run.log"
HUNG_RC=0
MOCK_IGNORE_SIGNALS=1 \
MOCK_CTRL_FILE="$HUNG_CTRL_FILE" \
MOCK_PID_FILE="$HUNG_PID_FILE" \
    bash "$RUNNER" \
        --mode native \
        --server-bin "$MOCK_SERVER" \
        --model-a "$TMP/model_a.gguf" \
        --model-b "$TMP/model_b.gguf" \
        --grace-ms 250 \
        --model-drain-ms 250 \
        --keep-alive-ttl-s 1 \
        --port 0 \
        --out-manifest "$MANIFEST_HUNG" \
        >"$HUNG_LOG" 2>&1 || HUNG_RC=$?

HUNG_PID="$(cat "$HUNG_PID_FILE" 2>/dev/null || true)"
HUNG_STILL_ALIVE=0
if [[ -n "$HUNG_PID" && "$HUNG_PID" =~ ^[0-9]+$ ]] && kill -0 "$HUNG_PID" 2>/dev/null; then
    HUNG_STILL_ALIVE=1
fi

# Immediately release hung mock server via control file so it exits cleanly on its own
printf 'release\n' > "$HUNG_CTRL_FILE"
if [[ -n "$HUNG_PID" && "$HUNG_PID" =~ ^[0-9]+$ ]]; then
    for _ in $(seq 1 40); do
        kill -0 "$HUNG_PID" 2>/dev/null || break
        sleep 0.05
    done
fi

if [[ "$HUNG_RC" -ne 0 && "$HUNG_STILL_ALIVE" -eq 1 ]] \
    && grep -q 'BOARD-UNSAFE' "$HUNG_LOG" \
    && python3 - "$MANIFEST_HUNG" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
assert doc["overall_status"] == "FAIL"
assert doc["safety_invariants"]["forced_kill_used"] is False
assert doc["safety_invariants"]["board_unsafe"] is True
PYEOF
then
    pass "4. Hung server leaves PID running (zero forced kill), logs BOARD-UNSAFE, sets board_unsafe=true, and exits cleanly via test release"
else
    cat "$HUNG_LOG" >&2
    fail "4. Hung-server safety check failed (rc=$HUNG_RC alive=$HUNG_STILL_ALIVE pid=$HUNG_PID)"
fi

# ---------------------------------------------------------------------------
# [5/5] Zero orphan processes & zero /tmp/tripi_deploy_val.* directory leaks
# ---------------------------------------------------------------------------
echo "== [5/5] Checking for orphan processes and /tmp leaks"

ls -1d /tmp/tripi_deploy_val.* 2>/dev/null | sort > "$TMP/tmp_after.txt" || true
ORPHANS="$(pgrep -f "$MOCK_SERVER" || true)"

if diff -u "$TMP/tmp_before.txt" "$TMP/tmp_after.txt" >/dev/null 2>&1 && [[ -z "$ORPHANS" ]]; then
    pass "5. Zero leftover /tmp/tripi_deploy_val.* directories and zero orphan mock server processes"
else
    diff -u "$TMP/tmp_before.txt" "$TMP/tmp_after.txt" >&2 || true
    [[ -n "$ORPHANS" ]] && printf 'Orphan PIDs: %s\n' "$ORPHANS" >&2
    fail "5. Detected /tmp leak or orphan process"
fi

echo "=== D8 Deployment Validation Unit Suite Summary: $PASS passed, $FAIL failed ==="
exit $([[ "$FAIL" -eq 0 ]] && echo 0 || echo 1)
