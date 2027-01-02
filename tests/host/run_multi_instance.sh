#!/usr/bin/env bash
# Host-native ASan+UBSan(+LSan) and TSan runner for tests/host/test_multi_instance.c (R1 + R4b + S2).
#
# Links ALL 21 non-colliding real portable host TUs directly alongside test_multi_instance.c
# and provides explicit, header-checked, strictly typed host-unavailable shims (returning
# typed error/status codes — ZERO abort() stubs, ZERO untyped auto-stubs) for ARM64-NEON-only
# kernels and mock-companion backend entry points.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_mi_unit.XXXXXX)"
trap 'wait 2>/dev/null || true; rm -rf "$TMP"' EXIT

CC="${CC:-gcc}"
JOBS="$(nproc 2>/dev/null || echo 4)"

SRCS=(
    "$ROOT/csrc/tripi_config.c"
    "$ROOT/csrc/tripi_registry.c"
    "$ROOT/csrc/tripi_device_lease.c"
    "$ROOT/csrc/tripi_backend_bind.c"
    "$ROOT/csrc/tripi_engine_c.c"
    "$ROOT/csrc/tripi_engine_backend.c"
    "$ROOT/csrc/tripi_dense27b.c"
    "$ROOT/csrc/tripi_gguf.c"
    "$ROOT/csrc/tripi_hash.c"
    "$ROOT/csrc/tripi_json.c"
    "$ROOT/csrc/tripi_tokenizer.c"
    "$ROOT/csrc/tripi_pld.c"
    "$ROOT/csrc/tripi_planner.c"
    "$ROOT/csrc/tripi_placement.c"
    "$ROOT/csrc/tripi_executor.c"
    "$ROOT/csrc/tripi_stream.c"
    "$ROOT/csrc/tripi_stream_policy.c"
    "$ROOT/csrc/tripi_nemotron_h.c"
    "$ROOT/csrc/tripi_flung.c"
    "$ROOT/csrc/tripi_hybrid_cache.c"
    "$ROOT/csrc/tripi_qwen4_mhsp.c"
    "$ROOT/csrc/tripi_kv_hadamard.c"
    "$ROOT/tests/host/test_multi_instance.c"
)

# Generate explicit, header-checked typed host-unavailable shims (compiled with -Wall -Wextra -Werror
# against real TriPi headers) for the ARM64-only tripi_v4 kernels and mock-companion backend helpers
# not already defined by SRCS or test_multi_instance.c's instrumented mocks. ZERO abort() calls!
python3 - "$ROOT" "$TMP/host_mi_typed_shims.c" <<'PYEOF'
import os, re, subprocess, sys, tempfile

root, out_c = sys.argv[1], sys.argv[2]
cc = os.environ.get("CC", "gcc")

headers = [
    "tripi_v4.h",
    "tripi_v4_families.h",
    "tripi_npu.h",
    "tripi_dense27b.h",
    "tripi_gemma4.h",
    "tripi_pixel.h",
    "tripi_lora.h",
    "tripi_drafter.h",
    "tripi_pack_cache.h",
    "tripi_engine_priv.h",
]

# Find exact set of symbols already defined by test_multi_instance.c (instrumented mocks)
# plus the 21 portable TUs so we emit typed shims ONLY for genuinely absent symbols.
mi_srcs = [
    "csrc/tripi_config.c", "csrc/tripi_registry.c", "csrc/tripi_device_lease.c",
    "csrc/tripi_backend_bind.c", "csrc/tripi_engine_c.c", "csrc/tripi_engine_backend.c",
    "csrc/tripi_dense27b.c",
    "csrc/tripi_gguf.c", "csrc/tripi_hash.c", "csrc/tripi_json.c",
    "csrc/tripi_tokenizer.c", "csrc/tripi_pld.c", "csrc/tripi_planner.c",
    "csrc/tripi_placement.c", "csrc/tripi_executor.c",
    "csrc/tripi_stream.c", "csrc/tripi_stream_policy.c",
    "csrc/tripi_nemotron_h.c", "csrc/tripi_flung.c",
    "csrc/tripi_hybrid_cache.c", "csrc/tripi_qwen4_mhsp.c", "csrc/tripi_kv_hadamard.c",
    "tests/host/test_multi_instance.c",
]

defs = set()
undefs = set()
with tempfile.TemporaryDirectory() as td:
    for s in mi_srcs:
        o = os.path.join(td, os.path.basename(s) + ".o")
        subprocess.run([cc, "-std=gnu11", "-O1", f"-I{root}/csrc", "-c", os.path.join(root, s), "-o", o], check=True)
        pd = subprocess.run(["nm", "--defined-only", "-g", o], capture_output=True, text=True, check=True)
        defs |= {l.split()[2] for l in pd.stdout.splitlines() if len(l.split()) == 3 and l.split()[1] in ("T", "D", "R", "B")}
        pu = subprocess.run(["nm", "-u", o], capture_output=True, text=True, check=True)
        undefs |= {l.split()[-1] for l in pu.stdout.splitlines() if len(l.split()) >= 2 and l.split()[-2] == "U" and l.split()[-1].startswith("tripi_")}

need = sorted(undefs - defs)

# Parse exact prototypes from authoritative headers
protos = {}
for h in headers:
    txt = open(os.path.join(root, "csrc", h), "r", encoding="utf-8").read()
    txt = re.sub(r"//.*", "", txt)
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"#ifdef\s+__cplusplus\b.*?#endif", "", txt, flags=re.S)
    txt = re.sub(r"(?m)^\s*#[^\n]*", "", txt)
    while True:
        nxt = re.sub(r"\{[^{}]*\}", ";", txt)
        if nxt == txt:
            break
        txt = nxt
    for m in re.finditer(
        r"(?m)^\s*((?:const\s+)?(?:unsigned\s+)?(?:struct\s+)?[A-Za-z_][A-Za-z0-9_*\s]*?\b(tripi_[A-Za-z0-9_]+)\s*\(([^;{}]*)\))\s*;",
        txt,
    ):
        proto = " ".join(m.group(1).split())
        name = m.group(2)
        params = m.group(3).strip()
        if "static inline" in proto or "typedef" in proto or proto.startswith("return ") or name in protos:
            continue
        protos[name] = (proto, params)

missing_protos = [s for s in need if s not in protos]
if missing_protos:
    sys.stderr.write(f"error: missing header prototype(s) for typed host shims: {missing_protos}\n")
    sys.exit(1)

lines = [
    "/* Explicit header-checked typed host-unavailable shims for test_multi_instance.",
    " * Compiled with -Wall -Wextra -Werror against real TriPi headers; ZERO abort() calls. */",
    "#include <stdbool.h>",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <string.h>",
]
for h in headers:
    lines.append(f'#include "{h}"')
lines.append("")

for name in need:
    proto, params = protos[name]
    if name == "tripi_v4_abi_version":
        lines.append(f"{proto} {{ return TRIPI_V4_ABI_VERSION; }}")
        continue
    ret = proto[: proto.index(name)].strip()
    if params == "void" or params == "":
        unused = ""
    else:
        pnames = []
        for p in params.split(","):
            p = p.strip()
            if not p or p == "...":
                continue
            pm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?$", p)
            if pm:
                pnames.append(f"(void){pm.group(1)};")
        unused = " ".join(pnames)

    if ret == "void":
        body = unused
    elif "*" in ret:
        body = f"{unused} return NULL;"
    elif ret == "bool":
        body = f"{unused} return false;"
    elif ret in ("double", "float"):
        body = f"{unused} return 0.0;"
    elif ret in ("uint64_t", "uint32_t", "size_t"):
        body = f"{unused} return 0;"
    else:
        body = f"{unused} return -1;"
    lines.append(f"{proto} {{ {body} }}")

with open(out_c, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
PYEOF

run_pass() {
    local label="$1"; shift
    local obj_dir="$TMP/obj_${label}"
    local bin="$TMP/test_multi_instance_${label}"
    mkdir -p "$obj_dir"
    echo "== [$label] compiling 22 real portable TUs + typed host shims & running test_multi_instance"

    local all_srcs=("${SRCS[@]}" "$TMP/host_mi_typed_shims.c")
    local active=0
    local pids=()
    local objs=()
    for s in "${all_srcs[@]}"; do
        local b
        b="$(basename "$s" .c)"
        local o="$obj_dir/${b}.o"
        objs+=("$o")
        "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter "$@" \
            -fno-omit-frame-pointer -I"$ROOT/csrc" -c "$s" -o "$o" &
        pids+=($!)
        active=$((active + 1))
        if [[ "$active" -ge "$JOBS" ]]; then
            wait "${pids[0]}"
            pids=("${pids[@]:1}")
            active=$((active - 1))
        fi
    done
    local p
    for p in "${pids[@]}"; do
        wait "$p"
    done

    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter "$@" \
        -fno-omit-frame-pointer "${objs[@]}" -ldl -lm -pthread -o "$bin"
    "$bin"
}

ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    run_pass asan -fsanitize=address,undefined

TSAN_OPTIONS=halt_on_error=1 \
    run_pass tsan -fsanitize=thread

echo "test_multi_instance: ALL PASS"
