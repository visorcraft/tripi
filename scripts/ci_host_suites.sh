#!/usr/bin/env bash
# scripts/ci_host_suites.sh - Authoritative portable host verification manifest for TriPi.
#
# Executes and reports separately every entry from the AGENTS.md host verification manifest:
#   - 86 Make host sanitizer/TSan/script/fuzz-corpus/packaging targets (authoritative list in MAKE_MANIFEST below)
#   -  3 Section 9 model programs from tests/host/run_section9_models.sh (individually)
#   -  1 standalone decode-acceleration ASan+UBSan+LSan build (test_decode_accel_unit)
#   - 10 script dry runs (agent gauntlet, recall-eval, recall-eval-matrix, PanVK Split-K probe,
#     Gemma-4 spec prefill probe, MKKV vs text probe, embed eval probe, D8 deploy validation,
#     T2 bottleneck probe, X5 replica router economics)
#
# Also records host/toolchain/device provenance, verifies VERSION sync and explicit export map
# hygiene across ALL csrc/exports/*.map files, audits TRIPI_MODELS_DIR=/nonexistent locality
# (anima_dit_unit only across Makefile + mk/*.mk), and inventories live tripi-test registrations
# from csrc/tripi_test.c without fabricating board results.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAKEFILE_PATH="${ROOT}/Makefile"
SECTION9_SCRIPT="${ROOT}/tests/host/run_section9_models.sh"
EXPORTS_DIR="${ROOT}/csrc/exports"
EXPORT_MAP=""
JSON_OUT=""
FILTER=""
JOBS="${TRIPI_CI_JOBS:-}"
CHECK_MANIFEST_ONLY=0
CHECK_EXPORTS_ONLY=0
REQUIRE_URING=0
CC_BIN="${CC:-gcc}"

usage() {
    cat <<'EOF'
Usage: scripts/ci_host_suites.sh [options]
  --json FILE             Write machine-readable JSON report to FILE
  --filter SUBSTR         Run only manifest entries whose ID contains SUBSTR (must match >= 1)
  --jobs N, -j N          Run up to N manifest entries in parallel (default: TRIPI_CI_JOBS or min(4, nproc); 1 = serial)
  --check-manifest-only   Validate manifest, Makefile (+ mk/*.mk) sync, all export maps, and inventory only
  --check-exports [PATH]  Validate export map contract (all csrc/exports/*.map by default, or single map/dir PATH)
  --exports-dir DIR       Override csrc/exports directory (for export-gate testing)
  --makefile PATH         Override Makefile path (for manifest/gate testing; resolves include mk/*.mk relative to it)
  --section9-script PATH  Override run_section9_models.sh path (for manifest/gate testing)
  --export-map PATH       Override single export map path (for export-gate testing)
  --require-uring         Treat missing <liburing.h> skip in test-stream-policy-unit as failure
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --json)                JSON_OUT="$2"; shift 2 ;;
        --filter)              FILTER="$2"; shift 2 ;;
        --jobs|-j)             JOBS="$2"; shift 2 ;;
        --jobs=*)              JOBS="${1#--jobs=}"; shift ;;
        --check-manifest-only) CHECK_MANIFEST_ONLY=1; shift ;;
        --check-exports)
            CHECK_EXPORTS_ONLY=1
            if [[ $# -ge 2 && "${2}" != -* ]]; then
                if [[ -d "${2}" ]]; then
                    EXPORTS_DIR="$2"
                    EXPORT_MAP=""
                else
                    EXPORT_MAP="$2"
                fi
                shift 2
            else
                shift
            fi
            ;;
        --exports-dir)         EXPORTS_DIR="$2"; shift 2 ;;
        --makefile)            MAKEFILE_PATH="$2"; shift 2 ;;
        --section9-script)     SECTION9_SCRIPT="$2"; shift 2 ;;
        --export-map)          EXPORT_MAP="$2"; shift 2 ;;
        --require-uring)       REQUIRE_URING=1; shift ;;
        -h|--help)             usage; exit 0 ;;
        *)                     echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

export ROOT MAKEFILE_PATH SECTION9_SCRIPT EXPORTS_DIR EXPORT_MAP JSON_OUT FILTER JOBS
export CHECK_MANIFEST_ONLY CHECK_EXPORTS_ONLY REQUIRE_URING CC_BIN

python3 - <<'PYEOF'
import concurrent.futures
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.environ["ROOT"]
MAKEFILE_PATH = os.environ["MAKEFILE_PATH"]
SECTION9_SCRIPT = os.environ["SECTION9_SCRIPT"]
EXPORTS_DIR = os.environ["EXPORTS_DIR"]
EXPORT_MAP = os.environ["EXPORT_MAP"]
JSON_OUT = os.environ["JSON_OUT"]
FILTER = os.environ["FILTER"]
JOBS_RAW = os.environ.get("JOBS", "").strip()
if JOBS_RAW:
    try:
        JOBS = int(JOBS_RAW)
    except ValueError:
        sys.stderr.write(f"error: invalid --jobs / TRIPI_CI_JOBS value: {JOBS_RAW!r} (expected positive integer)\n")
        sys.exit(2)
    if JOBS < 1:
        sys.stderr.write(f"error: --jobs / TRIPI_CI_JOBS must be >= 1 (got {JOBS})\n")
        sys.exit(2)
else:
    JOBS = min(4, os.cpu_count() or 1)
CHECK_MANIFEST_ONLY = os.environ["CHECK_MANIFEST_ONLY"] == "1"
CHECK_EXPORTS_ONLY = os.environ["CHECK_EXPORTS_ONLY"] == "1"
REQUIRE_URING = os.environ["REQUIRE_URING"] == "1"
CC_BIN = os.environ["CC_BIN"]

# Meta/self-test targets in Makefile / mk/host_tests.mk intentionally outside MAKE_MANIFEST
META_TEST_TARGETS = {"test-ci-gates"}

# Authoritative Make targets from AGENTS.md with documented sanitizer coverage.
MAKE_MANIFEST = [
    ("test-cascade-hybrid-unit",        "ASan+UBSan+LSan"),
    ("test-qwen4-hybrid-unit",          "ASan+UBSan+LSan"),
    ("test-hybridstate-route-unit",     "ASan+UBSan+LSan, TSan"),
    ("test-cascade-server-renderer",    "ASan+UBSan+LSan"),
    ("test-r8-unit",                   "ASan+UBSan+LSan, TSan"),
    ("test-wire-models",               "ASan+UBSan+LSan"),
    ("test-stream-policy-unit",        "ASan+UBSan+LSan, TSan (+liburing if header present)"),
    ("test-spec-econ-unit",            "ASan+UBSan+LSan"),
    ("test-placement-unit",            "ASan+UBSan+LSan"),
    ("test-ollama-unit",               "ASan+UBSan+LSan, TSan"),
    ("test-registry-unit",             "ASan+UBSan+LSan, TSan"),
    ("test-abi-smoke",                 "release, ASan+UBSan+LSan"),
    ("test-abi-compat",                "ASan+UBSan+LSan"),
    ("test-multi-instance",            "ASan+UBSan+LSan, TSan"),
    ("test-npu-core-unit",             "ASan+UBSan+LSan, TSan"),
    ("test-tnpu-small-m",              "ASan+UBSan+LSan"),
    ("test-sched-unit",                "ASan+UBSan+LSan (40-seed), TSan"),
    ("test-spec-moe-mask-unit",        "ASan+UBSan+LSan"),
    ("test-kv-hadamard-unit",          "ASan+UBSan+LSan"),
    ("test-kv-compact-unit",           "ASan+UBSan+LSan"),
    ("test-recall-pack-unit",          "ASan+UBSan+LSan"),
    ("test-moe-prune-unit",            "ASan+UBSan+LSan"),
    ("test-gauntlet-unit",             "none (shell/python3)"),
    ("test-recall-mcp-unit",           "none (shell/python3)"),
    ("test-lfm3-vl-unit",              "ASan+UBSan+LSan"),
    ("test-minicpmv47-unit",           "ASan+UBSan+LSan"),
    ("test-mkkv-unit",                 "ASan+UBSan+LSan, TSan"),
    ("test-sampler-golden",            "ASan+UBSan+LSan"),
    ("test-api-transcript-goldens",    "ASan+UBSan+LSan"),
    ("test-eval-harness-unit",         "none (shell/python3)"),
    ("test-fuzz-corpus",               "ASan+UBSan+LSan (12 parser corpora)"),
    ("test-strict-cfg-unit",           "ASan+UBSan+LSan"),
    ("test-safetensors-portable-unit", "ASan+UBSan+LSan"),
    ("test-req-opts-unit",             "ASan+UBSan+LSan, TSan"),
    ("test-http-framing-unit",         "ASan+UBSan+LSan, TSan"),
    ("test-python-abi-unit",           "C layout probe (host+AArch64), wheel + ctypes"),
    ("test-model-catalog-unit",        "ASan+UBSan+LSan"),
    ("test-hf-quantize-unit",          "ASan+UBSan+LSan"),
    ("test-prompt-unit",               "ASan+UBSan+LSan, TSan"),
    ("test-auth-unit",                 "ASan+UBSan+LSan, TSan"),
    ("test-metrics-unit",              "ASan+UBSan+LSan, TSan"),
    ("test-server-lifecycle-unit",     "ASan+UBSan+LSan, TSan"),
    ("test-head-select-unit",          "ASan+UBSan+LSan, TSan"),
    ("test-model-leases-unit",         "ASan+UBSan+LSan, TSan"),
    ("test-spec-prefill-unit",         "ASan+UBSan+LSan"),
    ("test-recall-arbiter-unit",       "ASan+UBSan+LSan, TSan"),
    ("test-sampler-controls-unit",     "ASan+UBSan+LSan"),
    ("test-sched-fairness-unit",       "ASan+UBSan+LSan, TSan"),
    ("test-embed-static-unit",         "ASan+UBSan+LSan, TSan"),
    ("test-recall-isolation-unit",     "ASan+UBSan+LSan, TSan"),
    ("test-prefix-index-unit",         "ASan+UBSan+LSan, TSan, multi-process fork()"),
    ("test-packaging-unit",            "pkg-config + CMake dual-prefix, .deb/.tar.gz, systemd safety"),
    ("test-server-models-unit",        "ASan+UBSan+LSan, TSan"),
    ("test-grammar-unit",              "ASan+UBSan+LSan, TSan"),
    ("test-sampler-ext-unit",          "ASan+UBSan+LSan"),
    ("test-episodic-archive-unit",     "ASan+UBSan+LSan, TSan"),
    ("test-mkkv-route-unit",           "ASan+UBSan+LSan, TSan"),
    ("test-jinja-unit",                "ASan+UBSan+LSan"),
    ("test-server-admin-unit",         "ASan+UBSan+LSan, TSan"),
    ("test-gen-compat-unit",           "ASan+UBSan+LSan, TSan"),
    ("test-upload-unit",               "ASan+UBSan+LSan, TSan"),
    ("test-tls-unit",                  "ASan+UBSan+LSan, TSan (+gRPC gateway self-test)"),
    ("test-responses-unit",            "ASan+UBSan+LSan, TSan"),
    ("test-anthropic-gemini-unit",     "ASan+UBSan+LSan, TSan"),
    ("test-fim-ctx-unit",              "ASan+UBSan+LSan, TSan"),
    ("test-lora-registry-unit",        "ASan+UBSan+LSan, TSan"),
    ("test-embed-contextual-unit",     "ASan+UBSan+LSan, TSan"),
    ("test-bert-encoder-unit",         "ASan+UBSan+LSan, TSan"),
    ("test-container-unit",            "none (shell/container packaging)"),
    ("test-kv-batch-unit",             "ASan+UBSan+LSan, TSan"),
    ("test-ollama-hub-unit",           "ASan+UBSan+LSan, TSan"),
    ("test-kv-page-unit",              "ASan+UBSan+LSan, TSan"),
    ("test-rerank-migrate-unit",       "ASan+UBSan+LSan, TSan"),
    ("test-artifacts-fetch-unit",      "ASan+UBSan+LSan, TSan"),
    ("test-fanout-unit",               "ASan+UBSan+LSan, TSan"),
    ("test-image-edits-unit",          "ASan+UBSan+LSan, TSan"),
    ("test-pdf-webui-unit",            "ASan+UBSan+LSan, TSan"),
    ("test-deploy-validation-unit",    "bash + C S3/H2 ASan+UBSan+LSan + loopback E2E"),
    ("test-perf-spec-train-unit",      "ASan+UBSan+LSan, TSan"),
    ("test-distributed-unit",          "ASan+UBSan+LSan, TSan, Python3"),
    ("test-audio-video-unit",          "ASan+UBSan+LSan, TSan"),
    ("test-whisper-kokoro-unit",       "ASan+UBSan+LSan, TSan"),
    ("test-wan21-unit",                "ASan+UBSan+LSan, TSan"),
    ("test-v4-families-unit",          "ASan+UBSan+LSan, TSan (19 portable v4 TUs, 13 suites)"),
    ("test-server-e2e-unit",           "ASan+UBSan+LSan, TSan (83 real TUs, loopback HTTP+TLS+P5)"),
    ("test-mm-mhsp-v3-unit",           "ASan+UBSan+LSan, TSan (MHSP v3 multimodal persistence, Arms A/B/C/D, renew)"),
]

# Authoritative 3 Section 9 model programs from tests/host/run_section9_models.sh (reported separately)
SECTION9_MANIFEST = [
    (
        "section9:test_bonsai2_vision",
        "ASan+UBSan+LSan",
        [
            "tests/host/test_bonsai2_vision.c",
            "csrc/tripi_mm.c",
            "csrc/tripi_backend_bind.c",
            "csrc/tripi_gguf.c",
            "csrc/tripi_json.c",
            "csrc/tripi_tokenizer.c",
            "csrc/tripi_png.c",
            "csrc/tripi_hash.c",
        ],
        ["-lm", "-ldl", "-lpthread"],
    ),
    (
        "section9:test_nemotron_cascade3",
        "ASan+UBSan+LSan",
        [
            "tests/host/test_nemotron_cascade3.c",
            "csrc/tripi_nemotron_h.c",
            "csrc/tripi_executor.c",
            "csrc/tripi_gguf.c",
            "csrc/tripi_hash.c",
        ],
        ["-lm", "-lpthread"],
    ),
    (
        "section9:test_ideogram4",
        "ASan+UBSan+LSan",
        [
            "tests/host/test_ideogram4.c",
            "csrc/tripi_ideogram4.c",
            "csrc/tripi_executor.c",
            "csrc/tripi_png.c",
            "csrc/tripi_json.c",
        ],
        ["-lm", "-lpthread"],
    ),
]

STANDALONE_MANIFEST = [
    (
        "standalone:test_decode_accel_unit",
        "ASan+UBSan+LSan",
        ["tests/host/test_decode_accel_unit.c", "csrc/tripi_sampler.c"],
        ["-lm"],
    ),
]

DRY_RUN_MANIFEST = [
    ("dry-run:agent-gauntlet",                    "none (dry-run)", ["bash", "scripts/run_agent_gauntlet.sh", "--dry-run"]),
    ("dry-run:agent-gauntlet-recall-eval",        "none (dry-run)", ["bash", "scripts/run_agent_gauntlet.sh", "--recall-eval", "--dry-run"]),
    ("dry-run:agent-gauntlet-recall-eval-matrix", "none (dry-run)", ["bash", "scripts/run_agent_gauntlet.sh", "--recall-eval-matrix", "--dry-run"]),
    ("dry-run:panvk-splitk-probe",                "none (dry-run)", ["bash", "scripts/run_panvk_splitk_probe.sh", "--dry-run"]),
    ("dry-run:gemma4-spec-prefill-probe",         "none (dry-run)", ["bash", "scripts/run_gemma4_spec_prefill_probe.sh", "--dry-run"]),
    ("dry-run:mkkv-vs-text-probe",                "none (dry-run)", ["bash", "scripts/run_mkkv_vs_text_probe.sh", "--dry-run"]),
    ("dry-run:embed-eval-probe",                  "none (dry-run)", ["bash", "scripts/run_embed_eval_probe.sh", "--dry-run"]),
    ("dry-run:deploy-validation",                 "none (dry-run)", ["bash", "scripts/run_deploy_validation.sh", "--dry-run"]),
    ("dry-run:t2-bottleneck-probe",               "none (dry-run)", ["bash", "scripts/run_t2_bottleneck_probe.sh", "--dry-run"]),
    ("dry-run:replica-router-economics",          "none (dry-run)", ["python3", "tools/replica_router/router.py", "--probe-economics", "--json"]),
]


def cmd_out(cmd, cwd=ROOT):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10)
        if p.returncode == 0:
            return p.stdout.strip()
    except Exception:
        pass
    return "unavailable"


def load_makefile_tree(makefile_path):
    """Load Makefile plus any included static mk/*.mk files relative to makefile_path's directory."""
    visited = set()
    chunks = []
    loaded = []

    def _load(path):
        ap = os.path.abspath(path)
        if ap in visited:
            return
        visited.add(ap)
        with open(ap, "r", encoding="utf-8") as f:
            txt = f.read()
        loaded.append(ap)
        chunks.append(txt)
        base_dir = os.path.dirname(ap)
        for m in re.finditer(r"^\s*-?include\s+(.+)$", txt, re.M):
            rhs = m.group(1).split("#", 1)[0].strip()
            if "$(" in rhs or "${" in rhs:
                continue
            for tok in rhs.split():
                inc_p = tok if os.path.isabs(tok) else os.path.join(base_dir, tok)
                if os.path.isfile(inc_p):
                    _load(inc_p)

    _load(makefile_path)
    return "\n".join(chunks), loaded


def check_public_headers_for_test_hooks(makefile_text=None):
    errors = []
    hdrs = ["csrc/tripi_engine_abi.h", "csrc/tripi_v4.h", "csrc/tripi_v4_families.h"]
    if makefile_text:
        joined = re.sub(r"\\\n[ \t]*", " ", makefile_text)
        m_pub = re.search(r"^PUB_HDRS\s*:=\s*(.*)$", joined, re.M)
        if m_pub:
            for tok in m_pub.group(1).split():
                if tok.endswith(".h") and tok not in hdrs:
                    hdrs.append(tok)
    for rel in hdrs:
        hp = os.path.join(ROOT, rel)
        if os.path.isfile(hp):
            with open(hp, "r", encoding="utf-8") as hf:
                if "for_test" in hf.read():
                    errors.append(f"{rel}: forbidden 'for_test' symbol in public header")
    return errors


PUBLIC_ENGINE_ABI_EXPORTS = {
    # TRIPI_ENGINE_1.0 (17)
    "tripi_engine_abi_version",
    "tripi_engine_check_abi",
    "tripi_engine_version_string",
    "tripi_abi_config_default",
    "tripi_abi_gen_params_default",
    "tripi_abi_engine_create",
    "tripi_abi_engine_destroy",
    "tripi_abi_engine_reset",
    "tripi_abi_engine_last_error",
    "tripi_abi_engine_info",
    "tripi_abi_engine_resolved_config_json",
    "tripi_abi_registry_count",
    "tripi_abi_registry_name",
    "tripi_abi_engine_prefill",
    "tripi_abi_engine_step",
    "tripi_abi_engine_generate_ids",
    "tripi_abi_free",
    # TRIPI_ENGINE_1.1 (4)
    "tripi_abi_config_default_sized",
    "tripi_abi_gen_params_default_sized",
    "tripi_abi_gen_options_default_sized",
    "tripi_abi_engine_generate_ids_ex",
    # TRIPI_ENGINE_1.2 (4)
    "tripi_abi_engine_vocab_size",
    "tripi_abi_engine_encode",
    "tripi_abi_engine_decode",
    "tripi_abi_engine_decode_piece",
}


def check_single_export_map(map_path, strict_no_wildcards=None):
    errors = []
    if not os.path.isfile(map_path):
        return [f"export map not found: {map_path}"]
    with open(map_path, "r", encoding="utf-8") as f:
        raw = f.read()
    # Strip C comments cleanly
    stripped = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
    if stripped.count("{") == 0 or stripped.count("{") != stripped.count("}"):
        errors.append(f"{map_path}: unbalanced or missing braces in linker version script")

    base = os.path.basename(map_path)
    is_engine_map = (base == "libtripi_engine.map" or "TRIPI_ENGINE_" in stripped)
    is_runtime_int_map = (base == "libtripi_runtime_int.map" or "TRIPI_RUNTIME_INT_" in stripped)
    is_v4_map = (base == "libtripi_v4.map" or "TRIPI_V4_" in stripped)
    if strict_no_wildcards is None:
        strict_no_wildcards = is_engine_map or is_runtime_int_map or is_v4_map

    # Reject empty version nodes (e.g. an empty TRIPI_ENGINE_1.3 { } TRIPI_ENGINE_1.2;)
    for m_node in re.finditer(r"([A-Za-z0-9_.-]+)?\s*\{([^}]*)\}", stripped, flags=re.S):
        node_name = (m_node.group(1) or "<anonymous>").strip()
        node_body = m_node.group(2)
        if not re.search(r"\bglobal\s*:", node_body):
            errors.append(f"{map_path}: version node '{node_name}' has no 'global:' section")

    glob_matches = list(re.finditer(r"\bglobal\s*:(.*?)(?:\blocal\s*:|\})", stripped, flags=re.S))
    all_exported_syms = []
    if not glob_matches:
        errors.append(f"{map_path}: missing 'global:' section")
    else:
        total_syms = 0
        for m_glob in glob_matches:
            glob_body = m_glob.group(1)
            if strict_no_wildcards and ("*" in glob_body or "?" in glob_body):
                errors.append(f"{map_path}: wildcard forbidden in global: section of {base}")
            syms = [s.strip() for s in re.findall(r"([A-Za-z0-9_*?]+)\s*;", glob_body)]
            if not syms:
                errors.append(f"{map_path}: empty 'global:' section in version node")
            total_syms += len(syms)
            all_exported_syms.extend(syms)
            for sym in syms:
                if not strict_no_wildcards and ("*" in sym or "?" in sym):
                    # Non-engine maps may use prefixed TriPi namespace wildcards (e.g. tripi_npu_*),
                    # never bare catch-all '*' / '?' or unprefixed wildcards.
                    if sym in ("*", "?") or not sym.startswith("tripi_"):
                        errors.append(f"{map_path}: unsafe unprefixed wildcard in global: section: {sym}")
                if "for_test" in sym:
                    errors.append(f"{map_path}: forbidden test hook exported: {sym}")
                if sym.startswith("tripi_eng_"):
                    errors.append(f"{map_path}: forbidden internal symbol exported: {sym}")
                if sym.startswith("tripi_server_") or sym.startswith("tripi_sched_"):
                    errors.append(f"{map_path}: forbidden server/scheduler internal exported: {sym}")
        if total_syms == 0:
            errors.append(f"{map_path}: empty 'global:' section")

    if is_engine_map:
        got_set = set(all_exported_syms)
        leaked_internal = sorted(got_set - PUBLIC_ENGINE_ABI_EXPORTS)
        missing_public = sorted(PUBLIC_ENGINE_ABI_EXPORTS - got_set)
        if leaked_internal:
            errors.append(
                f"{map_path}: non-public/internal symbol(s) leaked into libtripi_engine.map "
                f"(must export strictly the 25 tripi_engine_abi.h symbols): {leaked_internal}"
            )
        if missing_public:
            errors.append(
                f"{map_path}: missing public ABI symbol(s) in libtripi_engine.map: {missing_public}"
            )
        if len(all_exported_syms) != len(got_set):
            errors.append(f"{map_path}: duplicate symbol entries in libtripi_engine.map")

    m_loc = re.search(r"\blocal\s*:\s*\*\s*;", stripped)
    if not m_loc:
        errors.append(f"{map_path}: missing explicit 'local: *;' default hiding rule")
    return errors


def check_all_export_maps(exports_dir, makefile_text=None):
    errors = []
    if not os.path.isdir(exports_dir):
        return [f"exports directory not found: {exports_dir}"], []

    disk_maps = sorted(
        os.path.join(exports_dir, name)
        for name in os.listdir(exports_dir)
        if name.endswith(".map")
    )
    if not disk_maps:
        return [f"no *.map files found in {exports_dir}"], []

    # Verify every library in Makefile LIB_NAMES has a matching map file
    if makefile_text:
        joined = re.sub(r"\\\n[ \t]*", " ", makefile_text)
        m_libs = re.search(r"^LIB_NAMES\s*:=\s*(.*)$", joined, re.M)
        if m_libs:
            expected_names = [tok.strip() for tok in m_libs.group(1).split() if tok.strip()]
            disk_basenames = {os.path.basename(p) for p in disk_maps}
            for lib in expected_names:
                exp_map = f"libtripi_{lib}.map"
                if exp_map not in disk_basenames:
                    errors.append(f"{exports_dir}: missing export map {exp_map} required by Makefile LIB_NAMES")

    for mp in disk_maps:
        errors.extend(check_single_export_map(mp))

    errors.extend(check_public_headers_for_test_hooks(makefile_text))
    return errors, disk_maps


if CHECK_EXPORTS_ONLY:
    mk_txt_for_exp = None
    if os.path.isfile(MAKEFILE_PATH):
        mk_txt_for_exp, _ = load_makefile_tree(MAKEFILE_PATH)
    if EXPORT_MAP:
        errs = check_single_export_map(EXPORT_MAP)
        errs.extend(check_public_headers_for_test_hooks(mk_txt_for_exp))
        if errs:
            for e in errs:
                sys.stderr.write(f"[FAIL] export-check: {e}\n")
            sys.exit(1)
        print(f"[PASS] export-check: {EXPORT_MAP} satisfies export contract, hides local symbols, and leaks no test/internal hooks")
        sys.exit(0)
    else:
        errs, checked_maps = check_all_export_maps(EXPORTS_DIR, mk_txt_for_exp)
        if errs:
            for e in errs:
                sys.stderr.write(f"[FAIL] export-check: {e}\n")
            sys.exit(1)
        names = ", ".join(os.path.basename(p) for p in checked_maps)
        print(f"[PASS] export-check: all {len(checked_maps)}/{len(checked_maps)} export maps in {EXPORTS_DIR} ({names}) hide local symbols and leak no test/internal hooks")
        sys.exit(0)


def check_version_sync():
    vfile_path = os.path.join(ROOT, "VERSION")
    vhdr_path = os.path.join(ROOT, "csrc", "tripi_version.h")
    with open(vfile_path, "r", encoding="utf-8") as f:
        vfile = f.read().strip()
    with open(vhdr_path, "r", encoding="utf-8") as f:
        hdr = f.read()
    m_str = re.search(r'^#define\s+TRIPI_VERSION\s+"([^"]+)"', hdr, re.M)
    m_maj = re.search(r"^#define\s+TRIPI_VERSION_MAJOR\s+([0-9]+)", hdr, re.M)
    m_min = re.search(r"^#define\s+TRIPI_VERSION_MINOR\s+([0-9]+)", hdr, re.M)
    m_pat = re.search(r"^#define\s+TRIPI_VERSION_PATCH\s+([0-9]+)", hdr, re.M)
    vhdr = m_str.group(1) if m_str else ""
    vnum = f"{m_maj.group(1)}.{m_min.group(1)}.{m_pat.group(1)}" if (m_maj and m_min and m_pat) else ""
    vcore = re.split(r"[-+]", vfile, maxsplit=1)[0] if vfile else ""
    semver_ok = bool(re.match(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$", vfile))
    ok = semver_ok and (vfile == vhdr) and (vcore == vnum)
    return {"ok": ok, "version_file": vfile, "header_str": vhdr, "header_num": vnum}


def audit_tripi_test_inventory(makefile_text):
    test_c = os.path.join(ROOT, "csrc", "tripi_test.c")
    with open(test_c, "r", encoding="utf-8") as f:
        src = f.read()
    m = re.search(r"TestCase\s+suite\[\]\s*=\s*\{(.*?)\};", src, re.S)
    entries = re.findall(r'\{\s*"([^"]+)"\s*,\s*([a-zA-Z0-9_]+)\s*\}', m.group(1)) if m else []

    # Load test function bodies from tests/*.c
    fn_bodies = {}
    tests_dir = os.path.join(ROOT, "tests")
    for fn_name in sorted(os.listdir(tests_dir)):
        if not fn_name.endswith(".c"):
            continue
        p = os.path.join(tests_dir, fn_name)
        with open(p, "r", encoding="utf-8") as f:
            txt = f.read()
        starts = [(mm.start(), mm.group(1)) for mm in re.finditer(r"(?m)^int\s+(test_[a-zA-Z0-9_]+)\s*\(\s*void\s*\)\s*\{", txt)]
        for i, (pos, sym) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else len(txt)
            fn_bodies[sym] = (f"tests/{fn_name}", txt[pos:end])

    model_dep = []
    hw_or_optlib = []
    synthetic_unit = []
    for case_name, fn_sym in entries:
        src_file, body = fn_bodies.get(fn_sym, ("unknown", ""))
        uses_models = ("resolve_models_root" in body) or ("TRIPI_MODELS_DIR" in body)
        uses_hw = any(tok in body for tok in ("/dev/aipu", "/dev/video", "libtripi_cix", "libtripi_vision", "libmongreldb"))
        can_skip = "g_skip++" in body
        rec = {"name": case_name, "fn": fn_sym, "file": src_file, "can_skip": can_skip, "uses_hw": uses_hw}
        if uses_models:
            model_dep.append(rec)
        elif uses_hw or can_skip:
            hw_or_optlib.append(rec)
        else:
            synthetic_unit.append(rec)

    san_filters = re.findall(r"tripi-test-san\s+--filter\s+([a-zA-Z0-9_]+)", makefile_text)
    nonexistent_lines = [
        ln.strip() for ln in makefile_text.splitlines()
        if "TRIPI_MODELS_DIR=/nonexistent" in ln
    ]
    nonexistent_local_ok = (
        len(nonexistent_lines) == 1
        and "--filter anima_dit_unit" in nonexistent_lines[0]
        and not nonexistent_lines[0].startswith("export")
    )
    return {
        "registered_total": len(entries),
        "model_dependent_count": len(model_dep),
        "model_dependent_cases": [r["name"] for r in model_dep],
        "hw_or_optlib_count": len(hw_or_optlib),
        "hw_or_optlib_cases": [r["name"] for r in hw_or_optlib],
        "synthetic_unit_count": len(synthetic_unit),
        "makefile_sanitize_filters": len(san_filters),
        "anima_nonexistent_local_only": nonexistent_local_ok,
        "board_execution_status": "NOT_RUN_ON_HOST",
    }


def check_manifest_integrity(makefile_text):
    errors = []
    mk_targets = set(re.findall(r"^(test-[a-zA-Z0-9_-]+)\s*:", makefile_text, re.M))
    manifest_targets = {t for t, _ in MAKE_MANIFEST}

    missing_in_mk = sorted(manifest_targets - mk_targets)
    unlisted_in_manifest = sorted((mk_targets - META_TEST_TARGETS) - manifest_targets)
    if missing_in_mk:
        errors.append(f"manifest Make target(s) missing from {MAKEFILE_PATH} (and included mk/*.mk): {missing_in_mk}")
    if unlisted_in_manifest:
        errors.append(f"Makefile/mk test-* target(s) missing from ci_host_suites.sh manifest: {unlisted_in_manifest}")

    # Check Section 9 script matches the 3 separately reported programs
    if not os.path.isfile(SECTION9_SCRIPT):
        errors.append(f"Section 9 script missing: {SECTION9_SCRIPT}")
    else:
        with open(SECTION9_SCRIPT, "r", encoding="utf-8") as f:
            s9_txt = f.read()
        s9_progs = sorted(set(re.findall(r"tests/host/(test_[a-zA-Z0-9_]+)\.c", s9_txt)))
        expected_s9 = sorted(name.split(":", 1)[1] for name, _, _, _ in SECTION9_MANIFEST)
        if s9_progs != expected_s9:
            errors.append(f"Section 9 program mismatch: script has {s9_progs}, manifest expects {expected_s9}")

    # Check all standalone/section9/dry-run source files exist
    for name, _, srcs, _ in SECTION9_MANIFEST + STANDALONE_MANIFEST:
        for s in srcs:
            if not os.path.isfile(os.path.join(ROOT, s)):
                errors.append(f"{name}: missing source file {s}")
    for name, _, cmd in DRY_RUN_MANIFEST:
        script_path = os.path.join(ROOT, cmd[1])
        if not os.path.isfile(script_path):
            errors.append(f"{name}: missing script {cmd[1]}")

    # Export map audit (single map if --export-map was explicitly overridden, else all maps in EXPORTS_DIR)
    if EXPORT_MAP:
        errors.extend(check_single_export_map(EXPORT_MAP))
        errors.extend(check_public_headers_for_test_hooks(makefile_text))
        n_maps = 1
    else:
        exp_errs, checked_maps = check_all_export_maps(EXPORTS_DIR, makefile_text)
        errors.extend(exp_errs)
        n_maps = len(checked_maps)
    return errors, n_maps


def collect_provenance(makefile_text, loaded_makefiles):
    git_head = cmd_out(["git", "rev-parse", "HEAD"])
    git_short = cmd_out(["git", "rev-parse", "--short", "HEAD"])
    git_branch = cmd_out(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    dirty_p = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    git_dirty = bool(dirty_p.stdout.strip()) if dirty_p.returncode == 0 else None

    m_lto = re.search(r"^LTO\s*\?=\s*(\S+)", makefile_text, re.M)
    m_werr = re.search(r"^WERROR\s*\?=\s*(\S+)", makefile_text, re.M)
    has_uring_hdr = os.path.isfile("/usr/include/liburing.h")
    has_vk_hdr = os.path.isfile("/usr/include/vulkan/vulkan.h")
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "worktree": ROOT,
        "makefiles_loaded": [os.path.relpath(p, ROOT) if p.startswith(ROOT) else p for p in loaded_makefiles],
        "git_head": git_head,
        "git_short": git_short,
        "git_branch": git_branch,
        "git_dirty": git_dirty,
        "host_os": f"{platform.system()} {platform.release()} {platform.machine()}",
        "cpus": os.cpu_count(),
        "jobs": JOBS,
        "cc": cmd_out([CC_BIN, "--version"]).splitlines()[0] if shutil.which(CC_BIN) else f"missing:{CC_BIN}",
        "clang": cmd_out(["clang", "--version"]).splitlines()[0] if shutil.which("clang") else "unavailable",
        "zig": cmd_out(["zig", "version"]) if shutil.which("zig") else "unavailable",
        "glslc": cmd_out(["glslc", "--version"]).splitlines()[0] if shutil.which("glslc") else "unavailable",
        "glslangValidator": cmd_out(["glslangValidator", "--version"]).splitlines()[0] if shutil.which("glslangValidator") else "unavailable",
        "python3": platform.python_version(),
        "devices": {
            "dev_aipu": os.path.exists("/dev/aipu"),
            "dev_dri_renderD128": os.path.exists("/dev/dri/renderD128"),
            "dev_video0": os.path.exists("/dev/video0"),
            "liburing_header": has_uring_hdr,
            "vulkan_header": has_vk_hdr,
            "mongreldb_lib": os.path.isfile(os.path.join(ROOT, "vendor/mongreldb/libmongreldb.so"))
                             or bool(os.environ.get("TRIPI_MONGRELDB_LIB") and os.path.isfile(os.environ["TRIPI_MONGRELDB_LIB"])),
        },
        "defaults": {
            "makefile_LTO": m_lto.group(1) if m_lto else "unknown",
            "makefile_WERROR": m_werr.group(1) if m_werr else "unknown",
            "env_TRIPI_MODELS_DIR": os.environ.get("TRIPI_MODELS_DIR", "<unset>"),
        },
    }


def detect_skips(entry_id, output, has_uring_hdr):
    unexpected = []
    expected = []
    skip_patterns = [
        re.compile(r"\[SKIP\]"),
        re.compile(r"\bSKIPPED\b"),
        re.compile(r"\bsweep skipped\b", re.I),
        re.compile(r"\bSkipping\b"),
        re.compile(r"\b[1-9][0-9]*\s+test\(s\)\s+skipped\b", re.I),
        re.compile(r"\bskipped:\s*[1-9][0-9]*\b", re.I),
    ]
    for line in output.splitlines():
        if entry_id == "test-stream-policy-unit" and "Skipping liburing host variant" in line:
            if has_uring_hdr or REQUIRE_URING:
                unexpected.append(line.strip())
            else:
                expected.append("liburing_header_unavailable")
            continue
        if entry_id == "dry-run:deploy-validation" and (
            "[SKIPPED] 6_d1_python_hook:" in line
            or "[SKIPPED] 7_d3_container_hook:" in line
            or '"status": "SKIPPED"' in line
        ):
            if "optional_hooks_not_requested" not in expected:
                expected.append("optional_hooks_not_requested")
            continue
        for pat in skip_patterns:
            if pat.search(line):
                unexpected.append(line.strip())
                break
    return unexpected, expected


makefile_text, loaded_makefiles = load_makefile_tree(MAKEFILE_PATH)

prov = collect_provenance(makefile_text, loaded_makefiles)
ver = check_version_sync()
inv = audit_tripi_test_inventory(makefile_text)
manifest_errors, audited_maps_count = check_manifest_integrity(makefile_text)

print("=== TriPi Portable Host Verification Manifest ===")
print(f"Revision : {prov['git_short']} ({prov['git_head']}) branch={prov['git_branch']} dirty={prov['git_dirty']}")
print(f"Worktree : {prov['worktree']} (makefiles: {', '.join(prov['makefiles_loaded'])})")
print(f"Version  : VERSION={ver['version_file']} header={ver['header_str']} ({'OK' if ver['ok'] else 'MISMATCH'})")
print(f"Host     : {prov['host_os']} ({prov['cpus']} CPUs, jobs={JOBS})")
print(f"Toolchain: CC={prov['cc']} | zig={prov['zig']} | glslc={prov['glslc']} | glslangValidator={prov['glslangValidator']} | python3={prov['python3']}")
print(
    f"Devices  : /dev/aipu={prov['devices']['dev_aipu']} renderD128={prov['devices']['dev_dri_renderD128']} "
    f"/dev/video0={prov['devices']['dev_video0']} liburing.h={prov['devices']['liburing_header']} "
    f"vulkan.h={prov['devices']['vulkan_header']}"
)
print(
    f"Defaults : LTO={prov['defaults']['makefile_LTO']} WERROR={prov['defaults']['makefile_WERROR']} "
    f"TRIPI_MODELS_DIR={prov['defaults']['env_TRIPI_MODELS_DIR']}"
)
print(
    f"Board Inv: csrc/tripi_test.c live registrations={inv['registered_total']} "
    f"(model-dependent={inv['model_dependent_count']}, hw/opt-lib={inv['hw_or_optlib_count']}, "
    f"synthetic-unit={inv['synthetic_unit_count']}); Makefile sanitize filters={inv['makefile_sanitize_filters']}; "
    f"TRIPI_MODELS_DIR=/nonexistent local to anima_dit_unit={'OK' if inv['anima_nonexistent_local_only'] else 'VIOLATION'}"
)
print("NOTE     : Live tripi-test registrations are inventory only and do NOT establish passing CIX P1 board results.")

if not ver["ok"]:
    manifest_errors.append(f"VERSION mismatch: file={ver['version_file']} hdr={ver['header_str']} num={ver['header_num']}")
if not inv["anima_nonexistent_local_only"]:
    manifest_errors.append("TRIPI_MODELS_DIR=/nonexistent is not scoped strictly to anima_dit_unit in Makefile/mk/*.mk")
if os.environ.get("TRIPI_MODELS_DIR") == "/nonexistent":
    manifest_errors.append("TRIPI_MODELS_DIR=/nonexistent must NOT be set globally for host suites")

if manifest_errors:
    print("\n=== Manifest / Hygiene Gate FAILED ===")
    for e in manifest_errors:
        print(f"  [FAIL] {e}", file=sys.stderr)
    sys.exit(1)

total_manifest = len(MAKE_MANIFEST) + len(SECTION9_MANIFEST) + len(STANDALONE_MANIFEST) + len(DRY_RUN_MANIFEST)
print(
    f"Manifest : OK ({len(MAKE_MANIFEST)} Make targets + {len(SECTION9_MANIFEST)} Section-9 programs + "
    f"{len(STANDALONE_MANIFEST)} standalone + {len(DRY_RUN_MANIFEST)} dry runs = {total_manifest} entries; "
    f"{audited_maps_count} export map(s) clean)"
)

if CHECK_MANIFEST_ONLY:
    sys.exit(0)

# Build flat runnable schedule of every manifest entry
entries = []
for target, san in MAKE_MANIFEST:
    entries.append({"group": "make", "id": target, "sanitizer": san, "kind": "make", "target": target})
for name, san, srcs, libs in SECTION9_MANIFEST:
    entries.append({"group": "section9", "id": name, "sanitizer": san, "kind": "c_build", "std": "c11", "opt": "-O2", "srcs": srcs, "libs": libs})
for name, san, srcs, libs in STANDALONE_MANIFEST:
    entries.append({"group": "standalone", "id": name, "sanitizer": san, "kind": "c_build", "std": "gnu11", "opt": "-O1", "extra": ["-g", "-Wno-unused-parameter", "-fno-omit-frame-pointer"], "srcs": srcs, "libs": libs})
for name, san, cmd in DRY_RUN_MANIFEST:
    entries.append({"group": "dry_run", "id": name, "sanitizer": san, "kind": "dry_run", "cmd": cmd})

if FILTER:
    entries = [e for e in entries if FILTER in e["id"]]
    if not entries:
        print(f"error: --filter '{FILTER}' matched 0 host manifest entries", file=sys.stderr)
        sys.exit(1)

has_uring_hdr = prov["devices"]["liburing_header"]
results = []
n_pass = 0
n_fail = 0
n_unexp_skip = 0

# Long-running targets dispatched first under parallel execution so they never
# create an idle tail at the end while stdout and JSON remain 100% deterministic
# in strict manifest order (1..len(entries)).
HEAVY_FIRST = {
    "test-server-e2e-unit",
    "test-abi-smoke",
    "test-v4-families-unit",
    "test-sched-unit",
    "test-deploy-validation-unit",
    "test-packaging-unit",
    "test-python-abi-unit",
    "test-multi-instance",
    "test-fuzz-corpus",
}
# test-deploy-validation-unit snapshots /tmp/tripi_deploy_val.* before/after its run,
# which dry-run:deploy-validation (scripts/run_deploy_validation.sh) also creates.
# Serialize only those two entries against each other when running concurrently.
DEPLOY_VAL_LOCK_IDS = {"test-deploy-validation-unit", "dry-run:deploy-validation"}
deploy_val_lock = threading.Lock()

tmpdir = tempfile.mkdtemp(prefix="tripi_ci_host_")
wall_t0 = time.monotonic()
try:
    base_env = os.environ.copy()
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"
    base_env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
    base_env.setdefault("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
    base_env.setdefault("TSAN_OPTIONS", "halt_on_error=1")

    def run_single_entry(idx, entry):
        eid = entry["id"]
        safe_id = re.sub(r"[^A-Za-z0-9_]", "_", eid)
        entry_tmp = os.path.join(tmpdir, f"e{idx:03d}_{safe_id}")
        os.makedirs(entry_tmp, exist_ok=True)
        entry_env = dict(base_env)
        entry_env["TMPDIR"] = entry_tmp

        def _execute():
            t0 = time.monotonic()
            rc = 0
            out = ""
            err_note = ""

            if entry["kind"] == "make":
                cmd = ["make", "--no-print-directory", "-C", ROOT, "-f", MAKEFILE_PATH, f"CC={CC_BIN}", entry["target"]]
                p = subprocess.run(cmd, cwd=ROOT, env=entry_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                rc = p.returncode
                out = p.stdout
            elif entry["kind"] == "c_build":
                bin_path = os.path.join(entry_tmp, safe_id)
                c_cmd = [
                    CC_BIN,
                    f"-std={entry['std']}",
                    entry["opt"],
                    "-Wall", "-Wextra", "-Werror",
                    "-fsanitize=address,undefined",
                    *entry.get("extra", []),
                    f"-I{os.path.join(ROOT, 'csrc')}",
                    *[os.path.join(ROOT, s) for s in entry["srcs"]],
                    *entry["libs"],
                    "-o", bin_path,
                ]
                pc = subprocess.run(c_cmd, cwd=ROOT, env=entry_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                out = pc.stdout
                if pc.returncode != 0:
                    rc = pc.returncode
                    err_note = "compile failed"
                else:
                    pr = subprocess.run([bin_path], cwd=ROOT, env=entry_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    rc = pr.returncode
                    out += pr.stdout
            elif entry["kind"] == "dry_run":
                p = subprocess.run(entry["cmd"], cwd=ROOT, env=entry_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                rc = p.returncode
                out = p.stdout
                if rc == 0:
                    try:
                        if eid == "dry-run:deploy-validation":
                            j_start = out.find("\n{")
                            j_end = out.rfind("\n}")
                            if j_start < 0 or j_end <= j_start:
                                raise ValueError("missing JSON manifest block")
                            parsed = json.loads(out[j_start + 1 : j_end + 2])
                            safety = parsed.get("safety_invariants") or {}
                            if (
                                parsed.get("overall_status") != "DRY_RUN_PASS"
                                or parsed.get("dry_run") is not True
                                or safety.get("forced_kill_used") is not False
                                or safety.get("board_unsafe") is not False
                                or safety.get("aipu_devfreq_touched") is not False
                                or safety.get("secret_redaction_verified") is not True
                            ):
                                rc = 1
                                err_note = "deploy-validation dry-run manifest contract failed"
                        elif eid == "dry-run:replica-router-economics":
                            parsed = json.loads(out)
                            if (
                                parsed.get("schema") != "tripi.x5.economics_probe.v1"
                                or not isinstance(parsed.get("curves"), list)
                                or len(parsed["curves"]) == 0
                            ):
                                rc = 1
                                err_note = "replica-router economics probe JSON contract failed"
                        else:
                            parsed = json.loads(out)
                            if parsed.get("pass") is not True:
                                rc = 1
                                err_note = "dry-run JSON pass != true"
                    except Exception as ex:
                        rc = 1
                        err_note = f"invalid dry-run JSON: {ex}"

            dt = round(time.monotonic() - t0, 2)
            return rc, out, err_note, dt

        if eid in DEPLOY_VAL_LOCK_IDS:
            with deploy_val_lock:
                rc, out, err_note, dt = _execute()
        else:
            rc, out, err_note, dt = _execute()

        shutil.rmtree(entry_tmp, ignore_errors=True)
        unexp_skips, exp_skips = detect_skips(eid, out, has_uring_hdr)

        if rc != 0:
            status = "FAIL"
        elif unexp_skips:
            status = "FAIL_SKIP"
        else:
            status = "PASS"

        rec = {
            "index": idx,
            "group": entry["group"],
            "id": eid,
            "sanitizer": entry["sanitizer"],
            "status": status,
            "exit_code": rc,
            "duration_s": dt,
            "unexpected_skips": unexp_skips,
            "expected_notes": exp_skips,
            "error_note": err_note,
        }

        note_s = ""
        if exp_skips:
            note_s = f" (note: {','.join(exp_skips)})"
        if unexp_skips:
            note_s = f" (UNEXPECTED SKIP: {unexp_skips[0]})"
        elif err_note:
            note_s = f" ({err_note})"
        return idx, rec, out, note_s

    def emit_entry(idx, rec, out, note_s):
        global n_pass, n_fail, n_unexp_skip
        if rec["status"] == "PASS":
            n_pass += 1
        else:
            n_fail += 1
            if rec["status"] == "FAIL_SKIP":
                n_unexp_skip += len(rec["unexpected_skips"])
        results.append(rec)
        print(
            f"  [{rec['status']:9s}] {idx:2d}/{len(entries):2d} {rec['id']:36s} | "
            f"{rec['sanitizer']:48s} | {rec['duration_s']:6.2f}s{note_s}",
            flush=True,
        )
        if rec["status"] != "PASS":
            tail = "\n".join(out.splitlines()[-30:])
            print(f"--- output tail for {rec['id']} ---\n{tail}\n--- end {rec['id']} ---", file=sys.stderr, flush=True)

    effective_jobs = min(JOBS, len(entries)) if entries else 1
    print(f"\nRunning {len(entries)} host manifest entries (jobs={effective_jobs})...")
    if effective_jobs <= 1:
        for idx, entry in enumerate(entries, 1):
            emit_entry(*run_single_entry(idx, entry))
    else:
        indexed = list(enumerate(entries, 1))
        # Submit heaviest poles first (up to effective_jobs - 1 if possible so index 1..k start
        # streaming immediately alongside the long-running e2e/smoke targets).
        heavy = [(i, e) for i, e in indexed if e["id"] in HEAVY_FIRST]
        normal = [(i, e) for i, e in indexed if e["id"] not in HEAVY_FIRST]
        submit_order = heavy[:1] + normal[: max(1, effective_jobs - 1)] + heavy[1:] + normal[max(1, effective_jobs - 1) :]

        completed = {}
        next_emit = 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=effective_jobs) as pool:
            futs = [pool.submit(run_single_entry, idx, entry) for idx, entry in submit_order]
            for fut in concurrent.futures.as_completed(futs):
                idx, rec, out, note_s = fut.result()
                completed[idx] = (rec, out, note_s)
                while next_emit in completed:
                    c_rec, c_out, c_note = completed.pop(next_emit)
                    emit_entry(next_emit, c_rec, c_out, c_note)
                    next_emit += 1
finally:
    shutil.rmtree(tmpdir, ignore_errors=True)
wall_dt = round(time.monotonic() - wall_t0, 2)

by_group = {}
for r in results:
    g = r["group"]
    by_group.setdefault(g, {"total": 0, "pass": 0, "fail": 0})
    by_group[g]["total"] += 1
    if r["status"] == "PASS":
        by_group[g]["pass"] += 1
    else:
        by_group[g]["fail"] += 1

print("\n=== Host Manifest Summary ===")
for g in ("make", "section9", "standalone", "dry_run"):
    if g in by_group:
        st = by_group[g]
        print(f"  {g:12s}: {st['pass']}/{st['total']} passed, {st['fail']} failed")
print(f"  TOTAL       : {n_pass}/{len(results)} passed, {n_fail} failed, {n_unexp_skip} unexpected skips (wall={wall_dt:.2f}s, jobs={effective_jobs})")
print(f"  BOARD GATE  : PENDING (live csrc/tripi_test.c has {inv['registered_total']} registered cases; run make strict-test on CIX P1)")

report = {
    "provenance": prov,
    "version_sync": ver,
    "board_inventory": inv,
    "summary": {
        "total": len(results),
        "passed": n_pass,
        "failed": n_fail,
        "unexpected_skips": n_unexp_skip,
        "wall_duration_s": wall_dt,
        "jobs": effective_jobs,
        "by_group": by_group,
    },
    "entries": results,
}
if JSON_OUT:
    out_dir = os.path.dirname(os.path.abspath(JSON_OUT))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(JSON_OUT, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)
        jf.write("\n")

sys.exit(0 if n_fail == 0 else 1)
PYEOF
