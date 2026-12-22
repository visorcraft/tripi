#!/usr/bin/env bash
# scripts/ci_crosscheck.sh - AArch64 (Cortex-A720) cross-compilation gate via `zig cc`.
#
# Derives all C translation units directly from Makefile (CLI, server, scheduler, V2/V4,
# engine, tools, benchmarks, and tripi-test modules), builds the transitive .inc dependency
# map, compiles every unit with unique object outputs under /tmp, supplies arch-independent
# target headers when present, compiles SPIR-V shaders when glslc is present, and explicitly
# enumerates any unavailable platform-only checks that require native ARM64 / CIX P1 coverage.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAKEFILE_PATH="${ROOT}/Makefile"
WERROR="${WERROR:-0}"
REQUIRE_VULKAN="${TRIPI_CROSS_REQUIRE_VULKAN:-0}"
REQUIRE_URING="${TRIPI_CROSS_REQUIRE_URING:-0}"
INCLUDE_DIR="${TRIPI_CROSS_INCLUDE_DIR:-}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
ONLY_FILE=""
JSON_OUT=""
CHANGED_FILES=()

usage() {
    cat <<'EOF'
Usage: scripts/ci_crosscheck.sh [options]
  --makefile PATH        Override Makefile path (default: ./Makefile)
  --werror               Add -Werror to cross-compile invocations (or set WERROR=1)
  --require-vulkan       Fail if <vulkan/vulkan.h> is unavailable
  --require-uring        Fail if <liburing.h> is unavailable
  --include-dir DIR      Optional directory containing target-compatible vulkan/ or liburing headers
  --only-file FILE.c     Cross-compile only a single C file (e.g. for negative diagnostic tests)
  --changed FILE         Add a changed file (.c/.inc/.h); expands .inc changes to parent TUs (repeatable)
  --jobs N               Parallel compilation jobs (default: nproc, max 8)
  --json FILE            Write machine-readable JSON report to FILE
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --makefile)       MAKEFILE_PATH="$2"; shift 2 ;;
        --werror)         WERROR=1; shift ;;
        --require-vulkan) REQUIRE_VULKAN=1; shift ;;
        --require-uring)  REQUIRE_URING=1; shift ;;
        --include-dir)    INCLUDE_DIR="$2"; shift 2 ;;
        --only-file)      ONLY_FILE="$2"; shift 2 ;;
        --changed)        CHANGED_FILES+=("$2"); shift 2 ;;
        --jobs)           JOBS="$2"; shift 2 ;;
        --json)           JSON_OUT="$2"; shift 2 ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if ! command -v zig >/dev/null 2>&1; then
    echo "error: zig compiler not found in PATH (required for aarch64-linux-gnu cross-check)" >&2
    exit 1
fi

CHANGED_CSV=""
if [[ ${#CHANGED_FILES[@]} -gt 0 ]]; then
    CHANGED_CSV="$(IFS=,; echo "${CHANGED_FILES[*]}")"
fi

export ROOT MAKEFILE_PATH WERROR REQUIRE_VULKAN REQUIRE_URING INCLUDE_DIR JOBS ONLY_FILE JSON_OUT CHANGED_CSV

python3 - <<'PYEOF'
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.environ["ROOT"]
MAKEFILE_PATH = os.environ["MAKEFILE_PATH"]
WERROR = os.environ["WERROR"] == "1"
REQUIRE_VULKAN = os.environ["REQUIRE_VULKAN"] == "1"
REQUIRE_URING = os.environ["REQUIRE_URING"] == "1"
INCLUDE_DIR = os.environ["INCLUDE_DIR"]
JOBS = max(1, min(8, int(os.environ.get("JOBS", "4"))))
ONLY_FILE = os.environ["ONLY_FILE"]
JSON_OUT = os.environ["JSON_OUT"]
CHANGED_FILES = [p for p in os.environ.get("CHANGED_CSV", "").split(",") if p]

BASE_ZIG_CMD = [
    "zig", "cc",
    "-target", "aarch64-linux-gnu",
    "-mcpu=cortex_a720",
    "-std=gnu11",
    "-O2",
    "-Wall", "-Wextra", "-Wno-unused-function",
    "-I", os.path.join(ROOT, "csrc"),
]
if WERROR:
    BASE_ZIG_CMD.append("-Werror")


def parse_makefile_tus(makefile_path):
    with open(makefile_path, "r", encoding="utf-8") as f:
        mk = f.read()
    # Join line continuations
    mk_joined = re.sub(r"\\\n[ \t]*", " ", mk)

    tus = set()
    # 1. Explicit csrc/*.c and tests/*.c tokens in Makefile variables/rules
    for tok in re.findall(r"\b((?:csrc|tests)/[A-Za-z0-9_.-]+\.c)\b", mk_joined):
        if os.path.isfile(os.path.join(ROOT, tok)):
            tus.add(tok)

    # 2. Object targets $(OBJ)/foo.o, $(OBJ_PIC)/foo.o, $(OBJ_ENG)/foo.o, $(TEST_OBJ)/foo.o
    for var, stem in re.findall(r"\$\((OBJ|OBJ_PIC|OBJ_ENG|SAN_OBJ|SAN_PIC|SAN_ENG|TEST_OBJ|SAN_TEST_OBJ)\)/([A-Za-z0-9_.-]+)\.o\b", mk_joined):
        subdir = "tests" if "TEST_OBJ" in var else "csrc"
        rel = f"{subdir}/{stem}.c"
        if os.path.isfile(os.path.join(ROOT, rel)):
            tus.add(rel)

    # Detect which TUs are compiled under OBJ_PIC (uses -DTRIPI_QUANT_USE_COMMON)
    pic_tus = set()
    m_v2 = re.search(r"^V2_SRCS\s*:=\s*(.*)$", mk_joined, re.M)
    m_v4 = re.search(r"^V4_SRCS\s*:=\s*(.*)$", mk_joined, re.M)
    for m in (m_v2, m_v4):
        if m:
            for tok in m.group(1).split():
                if tok.endswith(".c"):
                    pic_tus.add(tok)
    for stem in re.findall(r"\$\(OBJ_PIC\)/([A-Za-z0-9_.-]+)\.o\b", mk_joined):
        rel = f"csrc/{stem}.c"
        if os.path.isfile(os.path.join(ROOT, rel)):
            pic_tus.add(rel)

    return sorted(tus), pic_tus


def build_include_graph(tus):
    """Map every local included file (.inc/.c/.h) -> set of parent Makefile C TUs."""
    inc_to_tus = {}
    tu_includes = {}
    csrc_dir = os.path.join(ROOT, "csrc")

    def scan_file(rel_path, visited):
        if rel_path in visited:
            return set()
        visited.add(rel_path)
        abs_p = os.path.join(ROOT, rel_path)
        if not os.path.isfile(abs_p):
            return set()
        found = set()
        with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        for inc in re.findall(r'^\s*#\s*include\s+"([^"]+)"', txt, re.M):
            candidates = [
                os.path.normpath(os.path.join(os.path.dirname(rel_path), inc)),
                os.path.normpath(os.path.join("csrc", inc)),
            ]
            for cand in candidates:
                if os.path.isfile(os.path.join(ROOT, cand)):
                    found.add(cand)
                    found.update(scan_file(cand, visited))
                    break
        return found

    for tu in tus:
        incs = scan_file(tu, set())
        tu_includes[tu] = incs
        for inc in incs:
            inc_to_tus.setdefault(inc, set()).add(tu)

    # Check all csrc/*.inc and csrc/*.c on disk for coverage
    disk_incs = sorted(f"csrc/{n}" for n in os.listdir(csrc_dir) if n.endswith(".inc"))
    uncovered_incs = [p for p in disk_incs if p not in inc_to_tus]
    disk_cs = sorted(f"csrc/{n}" for n in os.listdir(csrc_dir) if n.endswith(".c"))
    orphan_cs = [p for p in disk_cs if (p not in tus) and (p not in inc_to_tus)]
    return inc_to_tus, tu_includes, disk_incs, uncovered_incs, orphan_cs


def stage_target_headers(stage_dir):
    """Stage only arch-independent target headers (vulkan, liburing) cleanly."""
    search_roots = []
    if INCLUDE_DIR:
        search_roots.append(INCLUDE_DIR)
    search_roots.append("/usr/include")

    has_vulkan = False
    vk_src = None
    for r in search_roots:
        vk_h = os.path.join(r, "vulkan", "vulkan.h")
        if os.path.isfile(vk_h):
            os.symlink(os.path.join(r, "vulkan"), os.path.join(stage_dir, "vulkan"))
            if os.path.isdir(os.path.join(r, "vk_video")):
                os.symlink(os.path.join(r, "vk_video"), os.path.join(stage_dir, "vk_video"))
            has_vulkan = True
            vk_src = r
            break

    has_uring = False
    uring_src = None
    for r in search_roots:
        ur_h = os.path.join(r, "liburing.h")
        ur_d = os.path.join(r, "liburing")
        if os.path.isfile(ur_h) and os.path.isdir(ur_d):
            os.symlink(ur_h, os.path.join(stage_dir, "liburing.h"))
            os.symlink(ur_d, os.path.join(stage_dir, "liburing"))
            has_uring = True
            uring_src = r
            break

    return has_vulkan, vk_src, has_uring, uring_src


def file_requires_vulkan_unguarded(rel_path, tu_includes):
    """Return True if TU or its headers unconditionally #include <vulkan/vulkan.h>."""
    paths = [rel_path] + sorted(tu_includes.get(rel_path, ()))
    for p in paths:
        if p == "csrc/tripi_vk_common.c":
            continue  # guarded with __has_include(<vulkan/vulkan.h>)
        abs_p = os.path.join(ROOT, p)
        if not os.path.isfile(abs_p):
            continue
        with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        if "#include <vulkan/vulkan.h>" in txt:
            return True
    return False


zig_ver = subprocess.run(["zig", "version"], capture_output=True, text=True).stdout.strip()
pid = os.getpid()
tmpdir = tempfile.mkdtemp(prefix=f"tripi_crosscheck_{pid}_")
stage_inc = os.path.join(tmpdir, "sysinc")
os.makedirs(stage_inc, exist_ok=True)
obj_dir = os.path.join(tmpdir, "obj")
os.makedirs(obj_dir, exist_ok=True)

try:
    has_vulkan, vk_src, has_uring, uring_src = stage_target_headers(stage_inc)

    if ONLY_FILE:
        src_path = ONLY_FILE if os.path.isabs(ONLY_FILE) else os.path.join(ROOT, ONLY_FILE)
        if not os.path.isfile(src_path):
            print(f"error: --only-file not found: {src_path}", file=sys.stderr)
            sys.exit(1)
        out_o = os.path.join(obj_dir, f"chk_{pid}_only.o")
        cmd = list(BASE_ZIG_CMD)
        if src_path.startswith(os.path.join(ROOT, "tests")):
            cmd += ["-I", os.path.join(ROOT, "tests")]
        if has_vulkan or has_uring:
            cmd += ["-isystem", stage_inc]
        cmd += ["-c", src_path, "-o", out_o]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if p.stderr:
            sys.stderr.write(p.stderr)
        if p.returncode != 0:
            print(f"[FAIL] aarch64 cross-check failed for {ONLY_FILE}", file=sys.stderr)
            sys.exit(p.returncode)
        print(f"[PASS] aarch64 cross-check OK for {ONLY_FILE} (zig {zig_ver})")
        sys.exit(0)

    tus, pic_tus = parse_makefile_tus(MAKEFILE_PATH)
    inc_to_tus, tu_includes, disk_incs, uncovered_incs, orphan_cs = build_include_graph(tus)

    if REQUIRE_VULKAN and not has_vulkan:
        print("error: --require-vulkan set but <vulkan/vulkan.h> not found (install libvulkan-dev or pass --include-dir)", file=sys.stderr)
        sys.exit(1)
    if REQUIRE_URING and not has_uring:
        print("error: --require-uring set but <liburing.h> not found (install liburing-dev or pass --include-dir)", file=sys.stderr)
        sys.exit(1)

    selected_tus = tus
    if CHANGED_FILES:
        affected = set()
        for cf in CHANGED_FILES:
            norm = os.path.normpath(cf)
            if norm in tus:
                affected.add(norm)
            if norm in inc_to_tus:
                affected.update(inc_to_tus[norm])
        selected_tus = sorted(affected)

    print("=== TriPi AArch64 (Cortex-A720) Cross-Compilation Gate ===")
    print(f"Compiler : zig cc {zig_ver} (-target aarch64-linux-gnu -mcpu=cortex_a720, WERROR={int(WERROR)})")
    print(f"Makefile : {MAKEFILE_PATH} -> {len(tus)} derived C translation units ({len(disk_incs)} .inc files mapped)")
    print(f"Headers  : vulkan.h={'staged:' + vk_src if has_vulkan else 'unavailable'} | liburing.h={'staged:' + uring_src if has_uring else 'unavailable'}")
    if CHANGED_FILES:
        print(f"Changed  : {CHANGED_FILES} -> {len(selected_tus)} affected TUs")

    # Build compilation job list with unique output object paths
    jobs = []
    unavailable = []
    idx_counter = 0

    for tu in selected_tus:
        needs_vk = file_requires_vulkan_unguarded(tu, tu_includes)
        if needs_vk and not has_vulkan:
            unavailable.append({
                "check": tu,
                "reason": "<vulkan/vulkan.h> header unavailable on cross-compile host",
                "required_coverage": "install libvulkan-dev (or pass --include-dir) and run native ARM64/CIX P1 build",
            })
            continue

        idx_counter += 1
        safe = re.sub(r"[^A-Za-z0-9_]", "_", tu)
        out_o = os.path.join(obj_dir, f"chk_{pid}_{idx_counter:03d}_{safe}.o")
        extra_flags = []
        if tu.startswith("tests/"):
            extra_flags += ["-I", os.path.join(ROOT, "tests")]
        if tu in pic_tus:
            extra_flags += ["-fPIC", "-DTRIPI_QUANT_USE_COMMON"]
        if tu == "csrc/tripi_vk_common.c":
            if has_vulkan:
                extra_flags += ["-isystem", stage_inc, "-DTRIPI_HAS_VULKAN"]
            else:
                unavailable.append({
                    "check": "csrc/tripi_vk_common.c (-DTRIPI_HAS_VULKAN)",
                    "reason": "<vulkan/vulkan.h> unavailable (portable stub branch compiled only)",
                    "required_coverage": "libvulkan-dev cross-check + native ARM64/CIX P1 Mali PanVK build",
                })
        elif needs_vk and has_vulkan:
            extra_flags += ["-isystem", stage_inc]

        jobs.append((tu, extra_flags, out_o))

        # Also compile csrc/tripi_stream.c with -DTRIPI_HAS_LIBURING when liburing headers exist
        if tu == "csrc/tripi_stream.c":
            if has_uring:
                idx_counter += 1
                out_u = os.path.join(obj_dir, f"chk_{pid}_{idx_counter:03d}_tripi_stream_uring.o")
                jobs.append((f"{tu} [-DTRIPI_HAS_LIBURING]", ["-fPIC", "-isystem", stage_inc, "-DTRIPI_HAS_LIBURING"], out_u, tu))
            else:
                unavailable.append({
                    "check": "csrc/tripi_stream.c (-DTRIPI_HAS_LIBURING)",
                    "reason": "<liburing.h> header unavailable on cross-compile host",
                    "required_coverage": "install liburing-dev and verify native ARM64 io_uring NVMe streaming",
                })

    def run_job(job):
        if len(job) == 4:
            label, extra_flags, out_o, src_rel = job
        else:
            label, extra_flags, out_o = job
            src_rel = label
        cmd = list(BASE_ZIG_CMD) + extra_flags + ["-c", os.path.join(ROOT, src_rel), "-o", out_o]
        t0 = time.monotonic()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        dt = round(time.monotonic() - t0, 2)
        return {
            "label": label,
            "src": src_rel,
            "rc": p.returncode,
            "stderr": p.stderr.strip(),
            "duration_s": dt,
        }

    t_all = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=JOBS) as ex:
        results = list(ex.map(run_job, jobs))
    dt_all = round(time.monotonic() - t_all, 2)

    passed = [r for r in results if r["rc"] == 0]
    failed = [r for r in results if r["rc"] != 0]
    warned = [r for r in passed if r["stderr"]]

    # SPIR-V shader check when glslc is present
    shader_dir = os.path.join(ROOT, "shaders")
    shaders = sorted(f"shaders/{n}" for n in os.listdir(shader_dir) if n.endswith(".comp")) if os.path.isdir(shader_dir) else []
    shader_ok = 0
    shader_failed = []
    if shutil.which("glslc"):
        spv_dir = os.path.join(tmpdir, "spv")
        os.makedirs(spv_dir, exist_ok=True)
        for sh in shaders:
            spv_out = os.path.join(spv_dir, os.path.basename(sh)[:-5] + ".spv")
            ps = subprocess.run(
                ["glslc", "-fshader-stage=compute", "--target-env=vulkan1.3", os.path.join(ROOT, sh), "-o", spv_out],
                capture_output=True, text=True,
            )
            if ps.returncode == 0:
                shader_ok += 1
            else:
                shader_failed.append({"shader": sh, "stderr": ps.stderr.strip()})
    else:
        unavailable.append({
            "check": f"shaders/*.comp ({len(shaders)} Valhall SPIR-V compute shaders)",
            "reason": "glslc not installed on cross-compile host",
            "required_coverage": "install glslc / shaderc or verify native ARM64 CIX P1 shader compilation",
        })

    # Always enumerate native ARM64 / CIX P1 platform-only checks that cross-compilation cannot cover
    platform_only_native = [
        "Native ARM64 GCC link + LTO=1/PGO build (make -j8 WERROR=1)",
        "Native ARM64 execution of make strict-test (all live csrc/tripi_test.c registrations, 0 skipped, 0 failed)",
        "Native ARM64 execution of make sanitize (all 55 board ASan+UBSan filtered cases)",
        "Zhouyi V3 NPU /dev/aipu ioctl replay & TNPU0001-TNPU0005 bundles",
        "Mali-G720 PanVK Vulkan compute/vision execution & 4s/5s quarantine fault paths",
        "Linlon VPU /dev/video0 DMA-BUF hardware video decode",
        "Cortex-A520 MongrelDB v0.70.4 (libmongreldb.so) native ARM64 recall runtime",
        "Paired CIX P1 hardware benchmarks (tripi-bench --paired-ab with perf_mode.sh on/off)",
    ]

    print(f"\nCompiled : {len(passed)}/{len(results)} C translation units OK ({len(warned)} with non-fatal warnings, {len(failed)} failed) in {dt_all:.2f}s")
    if shaders and shutil.which("glslc"):
        print(f"Shaders  : {shader_ok}/{len(shaders)} Valhall SPIR-V shaders compiled via glslc ({len(shader_failed)} failed)")
    print(f".inc Map : {len(disk_incs) - len(uncovered_incs)}/{len(disk_incs)} csrc/*.inc files covered by Makefile TUs")
    for inc in disk_incs:
        parents = sorted(inc_to_tus.get(inc, ()))
        print(f"  .inc {inc:28s} -> {', '.join(parents) if parents else 'UNCOVERED'}")

    if uncovered_incs:
        print(f"\n[FAIL] Uncovered .inc file(s) not included by any Makefile C TU: {uncovered_incs}", file=sys.stderr)
    if orphan_cs:
        print(f"\n[WARN] Standalone csrc/*.c not referenced in Makefile or #included: {orphan_cs}")

    if warned:
        print(f"\nWarnings ({len(warned)} TUs):")
        for r in warned:
            lines = r["stderr"].splitlines()
            wline = next((ln for ln in lines if "warning:" in ln), lines[0])
            print(f"  [WARN] {r['label']}: {wline}")

    if failed:
        print(f"\nFailures ({len(failed)} TUs):", file=sys.stderr)
        for r in failed:
            print(f"  [FAIL] {r['label']}:\n{r['stderr']}\n", file=sys.stderr)

    if shader_failed:
        print(f"\nShader Failures ({len(shader_failed)}):", file=sys.stderr)
        for s in shader_failed:
            print(f"  [FAIL] {s['shader']}: {s['stderr']}", file=sys.stderr)

    print("\n=== Unavailable Platform-Only Checks (Require Native ARM64 / CIX P1 Coverage) ===")
    if unavailable:
        for item in unavailable:
            print(f"  [UNAVAILABLE] {item['check']}: {item['reason']} -> {item['required_coverage']}")
    else:
        print("  (All cross-compilable Vulkan/liburing/SPIR-V checks were available and executed on this host.)")
    for item in platform_only_native:
        print(f"  [NATIVE-ONLY] {item}")

    report = {
        "zig_version": zig_ver,
        "werror": WERROR,
        "makefile": MAKEFILE_PATH,
        "derived_tus_total": len(tus),
        "compiled_ok": len(passed),
        "compiled_warned": len(warned),
        "compiled_failed": len(failed),
        "shaders_ok": shader_ok,
        "shaders_total": len(shaders),
        "shaders_failed": len(shader_failed),
        "inc_files": {inc: sorted(inc_to_tus.get(inc, ())) for inc in disk_incs},
        "uncovered_incs": uncovered_incs,
        "orphan_cs": orphan_cs,
        "unavailable_checks": unavailable,
        "native_only_checks": platform_only_native,
        "failures": failed,
    }
    if JSON_OUT:
        out_dir = os.path.dirname(os.path.abspath(JSON_OUT))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(JSON_OUT, "w", encoding="utf-8") as jf:
            json.dump(report, jf, indent=2)
            jf.write("\n")

    if failed or shader_failed or uncovered_incs:
        sys.exit(1)
    sys.exit(0)
finally:
    shutil.rmtree(tmpdir, ignore_errors=True)
PYEOF
