#!/usr/bin/env bash
# scripts/ci_crosscheck.sh - AArch64 (Cortex-A720) cross-compilation, cross-link,
# SPIR-V shader, and production reachability gate via `zig cc`.
#
# Derives all C translation units, DSOs, and binaries directly from Makefile (+ included
# mk/*.mk files), builds the transitive .inc dependency map, compiles every unit with unique
# object outputs under a temporary directory, compiles all shaders/*.comp via glslc or
# glslangValidator (-V --target-env vulkan1.3), optionally cross-links AArch64 DSOs and
# binaries with export-script & intra-TriPi symbol validation (--cross-link), and optionally
# verifies production .o reachability from main() and kCanonicalRoutes[] route parity
# (--check-reachability).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAKEFILE_PATH="${ROOT}/Makefile"
WERROR="${WERROR:-0}"
REQUIRE_VULKAN="${TRIPI_CROSS_REQUIRE_VULKAN:-0}"
REQUIRE_URING="${TRIPI_CROSS_REQUIRE_URING:-0}"
REQUIRE_SHADERS="${TRIPI_CROSS_REQUIRE_SHADERS:-0}"
SHADER_COMPILER="${TRIPI_CROSS_SHADER_COMPILER:-auto}"
SHADERS_DIR="${ROOT}/shaders"
CROSS_LINK="${TRIPI_CROSS_LINK:-0}"
CHECK_REACHABILITY="${TRIPI_CROSS_CHECK_REACHABILITY:-0}"
REACHABILITY_ALLOWLIST="${ROOT}/scripts/ci_reachability_allowlist.json"
METRICS_FILE="${ROOT}/csrc/tripi_metrics.c"
SHADERS_ONLY=0
CROSS_LINK_ONLY=0
REACHABILITY_ONLY=0
REUSE_OBJ_DIR=""
INCLUDE_DIR="${TRIPI_CROSS_INCLUDE_DIR:-}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
ONLY_FILE=""
JSON_OUT=""
CHANGED_FILES=()

usage() {
    cat <<'EOF'
Usage: scripts/ci_crosscheck.sh [options]
  --makefile PATH               Override Makefile path (default: ./Makefile; resolves include mk/*.mk relative to it)
  --werror                      Add -Werror to cross-compile invocations (or set WERROR=1)
  --require-vulkan              Fail if <vulkan/vulkan.h> is unavailable
  --require-uring               Fail if <liburing.h> is unavailable
  --require-shaders             Fail if neither glslc nor glslangValidator is available, or if any shader fails
  --shader-compiler MODE        Shader compiler preference: auto (default), glslc, or glslangValidator
  --shaders-dir DIR             Override shaders/*.comp directory (for negative self-tests)
  --cross-link                  Cross-link AArch64 DSOs & binaries, auditing version scripts & intra-TriPi symbols
  --check-reachability          Verify every .o in tripi-server/cli/bench/index is reachable from main() and
                                kCanonicalRoutes[] matches active registered routes (against allowlist)
  --reachability-allowlist FILE Override reachability allowlist JSON (default: scripts/ci_reachability_allowlist.json)
  --metrics-file FILE           Override csrc/tripi_metrics.c path (for negative self-tests)
  --shaders-only                Run only SPIR-V shader compilation check
  --cross-link-only             Run only AArch64 cross-link check (compiles required DSO/binary objects)
  --reachability-only           Run only reachability & route parity check (compiles audited binary objects)
  --reuse-obj-dir DIR           Optional object cache dir to reuse compiled .o files across repeated self-tests
  --include-dir DIR             Optional directory containing target-compatible vulkan/ or liburing headers
  --only-file FILE.c            Cross-compile only a single C file (e.g. for negative diagnostic tests)
  --changed FILE                Add a changed file (.c/.inc/.h); expands .inc changes to parent TUs (repeatable)
  --jobs N                      Parallel compilation jobs (default: nproc, max 8)
  --json FILE                   Write machine-readable JSON report to FILE
  -h, --help                    Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --makefile)               MAKEFILE_PATH="$2"; shift 2 ;;
        --werror)                 WERROR=1; shift ;;
        --require-vulkan)         REQUIRE_VULKAN=1; shift ;;
        --require-uring)          REQUIRE_URING=1; shift ;;
        --require-shaders)        REQUIRE_SHADERS=1; shift ;;
        --shader-compiler)        SHADER_COMPILER="$2"; shift 2 ;;
        --shaders-dir)            SHADERS_DIR="$2"; shift 2 ;;
        --cross-link)             CROSS_LINK=1; shift ;;
        --check-reachability)     CHECK_REACHABILITY=1; shift ;;
        --reachability-allowlist) REACHABILITY_ALLOWLIST="$2"; shift 2 ;;
        --metrics-file)           METRICS_FILE="$2"; shift 2 ;;
        --shaders-only)           SHADERS_ONLY=1; shift ;;
        --cross-link-only)        CROSS_LINK_ONLY=1; CROSS_LINK=1; shift ;;
        --reachability-only)      REACHABILITY_ONLY=1; CHECK_REACHABILITY=1; shift ;;
        --reuse-obj-dir)          REUSE_OBJ_DIR="$2"; shift 2 ;;
        --include-dir)            INCLUDE_DIR="$2"; shift 2 ;;
        --only-file)              ONLY_FILE="$2"; shift 2 ;;
        --changed)                CHANGED_FILES+=("$2"); shift 2 ;;
        --jobs)                   JOBS="$2"; shift 2 ;;
        --json)                   JSON_OUT="$2"; shift 2 ;;
        -h|--help)                usage; exit 0 ;;
        *)                        echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ "$SHADERS_ONLY" -eq 0 ]]; then
    if ! command -v zig >/dev/null 2>&1; then
        echo "error: zig compiler not found in PATH (required for aarch64-linux-gnu cross-check)" >&2
        exit 1
    fi
fi

CHANGED_CSV=""
if [[ ${#CHANGED_FILES[@]} -gt 0 ]]; then
    CHANGED_CSV="$(IFS=,; echo "${CHANGED_FILES[*]}")"
fi

export ROOT MAKEFILE_PATH WERROR REQUIRE_VULKAN REQUIRE_URING REQUIRE_SHADERS
export SHADER_COMPILER SHADERS_DIR CROSS_LINK CHECK_REACHABILITY
export REACHABILITY_ALLOWLIST METRICS_FILE SHADERS_ONLY CROSS_LINK_ONLY REACHABILITY_ONLY
export REUSE_OBJ_DIR INCLUDE_DIR JOBS ONLY_FILE JSON_OUT CHANGED_CSV

python3 - <<'PYEOF'
import concurrent.futures
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.environ["ROOT"]
MAKEFILE_PATH = os.environ["MAKEFILE_PATH"]
WERROR = os.environ["WERROR"] == "1"
REQUIRE_VULKAN = os.environ["REQUIRE_VULKAN"] == "1"
REQUIRE_URING = os.environ["REQUIRE_URING"] == "1"
REQUIRE_SHADERS = os.environ["REQUIRE_SHADERS"] == "1"
SHADER_COMPILER = os.environ["SHADER_COMPILER"]
SHADERS_DIR = os.environ["SHADERS_DIR"]
CROSS_LINK = os.environ["CROSS_LINK"] == "1"
CHECK_REACHABILITY = os.environ["CHECK_REACHABILITY"] == "1"
REACHABILITY_ALLOWLIST = os.environ["REACHABILITY_ALLOWLIST"]
METRICS_FILE = os.environ["METRICS_FILE"]
SHADERS_ONLY = os.environ["SHADERS_ONLY"] == "1"
CROSS_LINK_ONLY = os.environ["CROSS_LINK_ONLY"] == "1"
REACHABILITY_ONLY = os.environ["REACHABILITY_ONLY"] == "1"
REUSE_OBJ_DIR = os.environ["REUSE_OBJ_DIR"]
INCLUDE_DIR = os.environ["INCLUDE_DIR"]
JOBS = max(1, min(8, int(os.environ.get("JOBS", "4"))))
ONLY_FILE = os.environ["ONLY_FILE"]
JSON_OUT = os.environ["JSON_OUT"]
CHANGED_FILES = [p for p in os.environ.get("CHANGED_CSV", "").split(",") if p]

TARGET_TRIPLE = "aarch64-linux-gnu.2.35"

BASE_ZIG_CMD = [
    "zig", "cc",
    "-target", TARGET_TRIPLE,
    "-mcpu=cortex_a720",
    "-std=gnu11",
    "-O2",
    "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-unused-parameter",
    "-I", os.path.join(ROOT, "csrc"),
]
if WERROR:
    BASE_ZIG_CMD.append("-Werror")

AUDITED_REACHABILITY_BINS = ("tripi-server", "tripi-cli", "tripi-bench", "tripi-index")
VALID_ALLOWLIST_PHASES = {"P4", "P5"}
SPIRV_MAGIC_LE = b"\x03\x02\x23\x07"


# ---------------------------------------------------------------------------
# SPIR-V Shader Compilation (glslc with glslangValidator -V --target-env vulkan1.3 fallback)
# ---------------------------------------------------------------------------
def resolve_shader_compiler(mode):
    if mode not in ("auto", "glslc", "glslangValidator"):
        return None, None, f"unsupported --shader-compiler '{mode}' (expected auto, glslc, or glslangValidator)"
    if mode == "glslc":
        p = shutil.which("glslc")
        return ("glslc", p, None) if p else (None, None, "glslc not found in PATH")
    if mode == "glslangValidator":
        p = shutil.which("glslangValidator")
        return ("glslangValidator", p, None) if p else (None, None, "glslangValidator not found in PATH")
    p = shutil.which("glslc")
    if p:
        return "glslc", p, None
    p = shutil.which("glslangValidator")
    if p:
        return "glslangValidator", p, None
    return None, None, "neither glslc nor glslangValidator found in PATH"


def run_shader_gate(shaders_dir, tmpdir, mode, require_shaders):
    if not os.path.isdir(shaders_dir):
        if require_shaders:
            return {
                "compiler": None,
                "total": 0,
                "ok": 0,
                "failed": [{"shader": shaders_dir, "stderr": f"shaders directory not found: {shaders_dir}"}],
                "unavailable": None,
            }
        return {"compiler": None, "total": 0, "ok": 0, "failed": [], "unavailable": None}

    shaders = sorted(
        os.path.join(shaders_dir, n)
        for n in os.listdir(shaders_dir)
        if n.endswith(".comp")
    )
    if not shaders:
        if require_shaders:
            return {
                "compiler": None,
                "total": 0,
                "ok": 0,
                "failed": [{"shader": shaders_dir, "stderr": f"no *.comp shaders found in {shaders_dir}"}],
                "unavailable": None,
            }
        return {"compiler": None, "total": 0, "ok": 0, "failed": [], "unavailable": None}

    cname, cpath, cerr = resolve_shader_compiler(mode)
    if not cname:
        if require_shaders:
            return {
                "compiler": None,
                "total": len(shaders),
                "ok": 0,
                "failed": [{
                    "shader": f"{shaders_dir}/*.comp ({len(shaders)} shaders)",
                    "stderr": f"--require-shaders set but {cerr} (install shaderc/glslc or glslang-tools/glslangValidator)",
                }],
                "unavailable": None,
            }
        return {
            "compiler": None,
            "total": len(shaders),
            "ok": 0,
            "failed": [],
            "unavailable": {
                "check": f"shaders/*.comp ({len(shaders)} Valhall SPIR-V compute shaders)",
                "reason": cerr,
                "required_coverage": "install glslc or glslangValidator (glslang-tools) and run with --require-shaders",
            },
        }

    spv_dir = os.path.join(tmpdir, "spv")
    os.makedirs(spv_dir, exist_ok=True)

    def compile_one_shader(sh_path):
        rel = os.path.relpath(sh_path, ROOT) if sh_path.startswith(ROOT) else sh_path
        spv_out = os.path.join(spv_dir, os.path.basename(sh_path)[:-5] + ".spv")
        if cname == "glslc":
            cmd = [cpath, "-fshader-stage=compute", "--target-env=vulkan1.3", sh_path, "-o", spv_out]
        else:
            cmd = [cpath, "-V", "--target-env", "vulkan1.3", sh_path, "-o", spv_out]
        ps = subprocess.run(cmd, capture_output=True, text=True)
        if ps.returncode != 0:
            msg = (ps.stderr or ps.stdout or f"exit {ps.returncode}").strip()
            return (rel, False, msg)
        if not os.path.isfile(spv_out) or os.path.getsize(spv_out) < 20:
            return (rel, False, f"{cname} produced missing or empty SPIR-V output")
        with open(spv_out, "rb") as sf:
            magic = sf.read(4)
        if magic != SPIRV_MAGIC_LE:
            return (rel, False, f"invalid SPIR-V magic header: {magic.hex()}")
        return (rel, True, "")

    with concurrent.futures.ThreadPoolExecutor(max_workers=JOBS) as ex:
        sres = list(ex.map(compile_one_shader, shaders))

    ok_cnt = sum(1 for _, ok, _ in sres if ok)
    sfail = [{"shader": rel, "stderr": err} for rel, ok, err in sres if not ok]
    return {
        "compiler": cname,
        "total": len(shaders),
        "ok": ok_cnt,
        "failed": sfail,
        "unavailable": None,
    }


# ---------------------------------------------------------------------------
# Makefile (+ mk/*.mk) Parsing & Variable Expansion
# ---------------------------------------------------------------------------
def load_makefile_tree(makefile_path):
    """Load Makefile plus static include/-include .mk files relative to makefile_path's dir."""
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


def split_make_args(arg_str):
    """Split top-level comma-separated Make function arguments respecting nested $(...)."""
    parts = []
    cur = []
    depth = 0
    i = 0
    while i < len(arg_str):
        ch = arg_str[i]
        if ch == "$" and i + 1 < len(arg_str) and arg_str[i + 1] == "(":
            depth += 1
            cur.append("$(")
            i += 2
            continue
        if ch == ")" and depth > 0:
            depth -= 1
            cur.append(")")
            i += 1
            continue
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return parts


def find_matching_paren(s, open_idx):
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def eval_make_expr(expr, vars_map, root_dir, depth=0):
    if depth > 12 or "$(" not in expr:
        return expr
    out = []
    i = 0
    n = len(expr)
    while i < n:
        if expr[i] == "$" and i + 1 < n and expr[i + 1] == "(":
            end = find_matching_paren(expr, i + 1)
            if end < 0:
                out.append(expr[i:])
                break
            inner = expr[i + 2 : end]
            # Handle built-in Make functions used in TriPi Makefiles
            if inner.startswith("wildcard "):
                pat = eval_make_expr(inner[9:].strip(), vars_map, root_dir, depth + 1)
                matches = []
                for p in pat.split():
                    gp = p if os.path.isabs(p) else os.path.join(root_dir, p)
                    found = sorted(glob.glob(gp))
                    for fp in found:
                        matches.append(os.path.relpath(fp, root_dir) if not os.path.isabs(p) else fp)
                out.append(" ".join(matches))
            elif inner.startswith("if "):
                args = split_make_args(inner[3:])
                cond = eval_make_expr(args[0], vars_map, root_dir, depth + 1).strip() if args else ""
                if cond:
                    val = eval_make_expr(args[1], vars_map, root_dir, depth + 1) if len(args) > 1 else ""
                else:
                    val = eval_make_expr(args[2], vars_map, root_dir, depth + 1) if len(args) > 2 else ""
                out.append(val)
            elif inner.startswith("filter-out "):
                args = split_make_args(inner[11:])
                if len(args) == 2:
                    pats = eval_make_expr(args[0], vars_map, root_dir, depth + 1).split()
                    text = eval_make_expr(args[1], vars_map, root_dir, depth + 1).split()

                    def _mk_pat_match(tok, pat):
                        if "%" in pat:
                            pre, suf = pat.split("%", 1)
                            return tok.startswith(pre) and tok.endswith(suf) and len(tok) >= len(pre) + len(suf)
                        return tok == pat

                    out.append(" ".join(t for t in text if not any(_mk_pat_match(t, p) for p in pats)))
                else:
                    out.append("")
            elif inner.startswith("filter "):
                args = split_make_args(inner[7:])
                if len(args) == 2:
                    pats = eval_make_expr(args[0], vars_map, root_dir, depth + 1).split()
                    text = eval_make_expr(args[1], vars_map, root_dir, depth + 1).split()

                    def _mk_pat_match(tok, pat):
                        if "%" in pat:
                            pre, suf = pat.split("%", 1)
                            return tok.startswith(pre) and tok.endswith(suf) and len(tok) >= len(pre) + len(suf)
                        return tok == pat

                    out.append(" ".join(t for t in text if any(_mk_pat_match(t, p) for p in pats)))
                else:
                    out.append("")
            elif inner.startswith("patsubst "):
                args = split_make_args(inner[9:])
                if len(args) == 3:
                    pat = eval_make_expr(args[0], vars_map, root_dir, depth + 1).strip()
                    repl = eval_make_expr(args[1], vars_map, root_dir, depth + 1).strip()
                    text = eval_make_expr(args[2], vars_map, root_dir, depth + 1)
                    if "%" in pat:
                        p_pre, p_suf = pat.split("%", 1)
                        r_pre, r_suf = repl.split("%", 1) if "%" in repl else (repl, "")
                        res_toks = []
                        for tok in text.split():
                            if tok.startswith(p_pre) and tok.endswith(p_suf) and len(tok) >= len(p_pre) + len(p_suf):
                                mid = tok[len(p_pre) : len(tok) - len(p_suf) if p_suf else len(tok)]
                                res_toks.append(r_pre + mid + r_suf)
                            else:
                                res_toks.append(tok)
                        out.append(" ".join(res_toks))
                    else:
                        out.append(text)
                else:
                    out.append("")
            elif inner.startswith("call "):
                # Expand $(call LINK_SHLIB,flags,map,objs,libs) into args text so recipe flags are visible
                args = split_make_args(inner[5:])
                expanded_args = [eval_make_expr(a, vars_map, root_dir, depth + 1) for a in args]
                out.append(" ".join(expanded_args))
            elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", inner):
                if inner in vars_map:
                    out.append(eval_make_expr(vars_map[inner], vars_map, root_dir, depth + 1))
                else:
                    out.append("")
            else:
                out.append(f"$({inner})")
            i = end + 1
            continue
        out.append(expr[i])
        i += 1
    return "".join(out)


def parse_makefile_model(makefile_path, has_uring):
    raw, loaded_files = load_makefile_tree(makefile_path)
    mk_joined = re.sub(r"\\\n[ \t]*", " ", raw)

    # First pass: collect simple variable assignments (non-recipe lines)
    vars_map = {
        "BUILD": "build",
        "BUILD_SAN": "build-san",
        "OBJ": "build/obj",
        "OBJ_PIC": "build/obj_pic",
        "OBJ_ENG": "build/obj_eng",
        "TEST_OBJ": "build/obj_tests",
        "SAN_OBJ": "build-san/obj",
        "SAN_PIC": "build-san/obj_pic",
        "SAN_ENG": "build-san/obj_eng",
        "SAN_TEST_OBJ": "build-san/obj_tests",
        "SOVERSION": "1",
        "URING_LDFLAGS": "-luring" if has_uring else "",
        "LDFLAGS": "-lvulkan -ldl -lm -pthread",
    }

    skip_override = {"BUILD", "BUILD_SAN", "OBJ", "OBJ_PIC", "OBJ_ENG", "TEST_OBJ",
                     "SAN_OBJ", "SAN_PIC", "SAN_ENG", "SAN_TEST_OBJ", "URING_LDFLAGS", "LDFLAGS"}
    for ln in mk_joined.splitlines():
        if not ln or ln.startswith("\t") or ln.lstrip().startswith("#"):
            continue
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(:=|\?=|\+=|=)\s*(.*)$", ln)
        if not m:
            continue
        k, op, v = m.group(1), m.group(2), m.group(3).strip()
        if k in skip_override:
            continue
        if op == "+=" and k in vars_map:
            vars_map[k] = (vars_map[k] + " " + v).strip()
        elif op == "?=" and k in vars_map:
            continue
        else:
            vars_map[k] = v

    # Second pass: parse rules (target -> (prereqs_expanded, recipe_expanded))
    rules = {}
    explicit_obj_sources = {}
    lines = mk_joined.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln or ln.startswith("\t") or ln.lstrip().startswith("#"):
            i += 1
            continue
        if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(:=|\?=|\+=|=)", ln):
            i += 1
            continue
        if ":" in ln and not ln.lstrip().startswith(("ifeq", "ifneq", "ifdef", "ifndef", "else", "endif", "define", "endef", "include", "-include")):
            lhs, rhs = ln.split(":", 1)
            recipe = []
            j = i + 1
            while j < len(lines) and (lines[j].startswith("\t") or not lines[j].strip()):
                if lines[j].startswith("\t"):
                    recipe.append(lines[j][1:])
                j += 1
            lhs_exp = eval_make_expr(lhs.strip(), vars_map, ROOT)
            rhs_no_order = rhs.split("|", 1)[0]
            rhs_exp = eval_make_expr(rhs_no_order.strip(), vars_map, ROOT)
            rec_exp = "\n".join(eval_make_expr(r, vars_map, ROOT) for r in recipe)
            for tgt in lhs_exp.split():
                if "%" in tgt:
                    continue
                rules[tgt] = (rhs_exp.split(), rec_exp)
                # Track explicit object->source mappings (e.g., synthetic negative tests)
                if tgt.endswith(".o"):
                    for tok in rhs_exp.split():
                        if tok.endswith(".c"):
                            explicit_obj_sources[tgt] = tok
                            break
            i = j
            continue
        i += 1

    # Derive C translation units
    tus = set()
    # 1. Explicit csrc/*.c and tests/*.c tokens in Makefile/mk
    for tok in re.findall(r"\b((?:csrc|tests)/[A-Za-z0-9_.-]+\.c)\b", mk_joined):
        if os.path.isfile(os.path.join(ROOT, tok)):
            tus.add(tok)
    # 2. Expanded object prerequisites across rules + raw $(OBJ*)/stem.o references
    for var, stem in re.findall(r"\$\((OBJ|OBJ_PIC|OBJ_ENG|SAN_OBJ|SAN_PIC|SAN_ENG|TEST_OBJ|SAN_TEST_OBJ)\)/([A-Za-z0-9_.-]+)\.o\b", mk_joined):
        subdir = "tests" if "TEST_OBJ" in var else "csrc"
        rel = f"{subdir}/{stem}.c"
        if os.path.isfile(os.path.join(ROOT, rel)):
            tus.add(rel)
    for tgt, (prereqs, _) in rules.items():
        for tok in prereqs:
            m_o = re.match(r"^build/(obj|obj_pic|obj_eng|obj_tests)/([A-Za-z0-9_.-]+)\.o$", tok)
            if m_o:
                subdir = "tests" if m_o.group(1) == "obj_tests" else "csrc"
                rel = f"{subdir}/{m_o.group(2)}.c"
                if os.path.isfile(os.path.join(ROOT, rel)):
                    tus.add(rel)

    # Detect OBJ_PIC TUs (compiled with -fPIC -fvisibility=hidden -DTRIPI_QUANT_USE_COMMON)
    pic_tus = set()
    for vname in ("V2_SRCS", "V4_SRCS"):
        if vname in vars_map:
            for tok in eval_make_expr(vars_map[vname], vars_map, ROOT).split():
                if tok.endswith(".c") and os.path.isfile(os.path.join(ROOT, tok)):
                    pic_tus.add(tok)
    for stem in re.findall(r"\$\(OBJ_PIC\)/([A-Za-z0-9_.-]+)\.o\b", mk_joined):
        rel = f"csrc/{stem}.c"
        if os.path.isfile(os.path.join(ROOT, rel)):
            pic_tus.add(rel)

    # Detect OBJ_ENG TUs (compiled with -fPIC, default visibility)
    eng_tus = set()
    for vname in ("PUREC_SRCS", "RUNTIME_INT_SRCS"):
        if vname in vars_map:
            for tok in eval_make_expr(vars_map[vname], vars_map, ROOT).split():
                if tok.endswith(".c") and os.path.isfile(os.path.join(ROOT, tok)):
                    eng_tus.add(tok)

    def parse_obj_ref(tok):
        m = re.match(r"^build/(obj|obj_pic|obj_eng|obj_tests)/([A-Za-z0-9_.-]+)\.o$", tok)
        if not m:
            return None
        vdir, stem = m.group(1), m.group(2)
        if tok in explicit_obj_sources:
            src = explicit_obj_sources[tok]
        else:
            subdir = "tests" if vdir == "obj_tests" else "csrc"
            src = f"{subdir}/{stem}.c"
        variant = {"obj": "obj", "obj_pic": "pic", "obj_eng": "eng", "obj_tests": "test_obj"}[vdir]
        return (variant, stem, src)

    # Extract DSO link targets
    dsos = {}
    for tgt, (prereqs, rec) in rules.items():
        m_so = re.match(r"^build/libtripi_([A-Za-z0-9_]+)\.so\.([0-9]+)$", tgt)
        if not m_so:
            continue
        name, sover = m_so.group(1), m_so.group(2)
        objs = []
        vscript = None
        for tok in prereqs:
            oref = parse_obj_ref(tok)
            if oref:
                objs.append(oref)
            elif tok.endswith(".map"):
                vscript = tok
        if not vscript:
            m_vs = re.search(r"--version-script=(\S+)", rec)
            if m_vs:
                vscript = m_vs.group(1)
        dso_deps = []
        for dep in re.findall(r"-ltripi_([A-Za-z0-9_]+)\b", rec):
            if dep not in dso_deps:
                dso_deps.append(dep)
        if not dso_deps:
            for tok in prereqs:
                md = re.match(r"^build/libtripi_([A-Za-z0-9_]+)\.so$", tok)
                if md and md.group(1) not in dso_deps:
                    dso_deps.append(md.group(1))
        ext_libs = []
        for lib in ("-lvulkan", "-luring", "-ldl", "-lm", "-pthread"):
            if re.search(rf"(?:^|\s){re.escape(lib)}(?:$|\s|,)", rec):
                ext_libs.append(lib)
        dsos[name] = {
            "name": name,
            "soname": f"libtripi_{name}.so.{sover}",
            "objs": objs,
            "version_script": vscript,
            "dso_deps": dso_deps,
            "ext_libs": ext_libs,
        }

    # Extract binary targets
    bins = {}
    for tgt, (prereqs, rec) in rules.items():
        m_bin = re.match(r"^build/([A-Za-z0-9_.-]+)$", tgt)
        if not m_bin:
            continue
        bname = m_bin.group(1)
        if bname.endswith(".spv") or ".so" in bname:
            continue
        objs = []
        for tok in prereqs:
            oref = parse_obj_ref(tok)
            if oref:
                objs.append(oref)
        if not objs:
            continue
        dso_deps = []
        for dep in re.findall(r"-ltripi_([A-Za-z0-9_]+)\b", rec):
            if dep not in dso_deps:
                dso_deps.append(dep)
        ext_libs = []
        for lib in ("-lvulkan", "-luring", "-ldl", "-lm", "-pthread"):
            if re.search(rf"(?:^|\s){re.escape(lib)}(?:$|\s|,)", rec):
                ext_libs.append(lib)
        bins[bname] = {
            "name": bname,
            "objs": objs,
            "dso_deps": dso_deps,
            "ext_libs": ext_libs,
        }

    return {
        "loaded_files": loaded_files,
        "tus": sorted(tus),
        "pic_tus": pic_tus,
        "eng_tus": eng_tus,
        "dsos": dsos,
        "bins": bins,
    }


def build_include_graph(tus):
    """Map every local included file (.inc/.c/.h) -> set of parent Makefile C TUs."""
    inc_to_tus = {}
    tu_includes = {}
    csrc_dir = os.path.join(ROOT, "csrc")

    def scan_file(rel_path, visited):
        if rel_path in visited:
            return set()
        visited.add(rel_path)
        abs_p = rel_path if os.path.isabs(rel_path) else os.path.join(ROOT, rel_path)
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
        abs_p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.isfile(abs_p):
            continue
        with open(abs_p, "r", encoding="utf-8", errors="replace") as f:
            txt = f.read()
        if "#include <vulkan/vulkan.h>" in txt:
            return True
    return False


# ---------------------------------------------------------------------------
# ELF64 Symbol Reader (readelf with pure-Python ELF64 symtab fallback)
# ---------------------------------------------------------------------------
def _read_elf64_syms_python(path, dynamic=False):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"not little-endian ELF64: {path}")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
    sections = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = struct.unpack_from("<IIQQQQIIQQ", data, off)
        sections.append((sh_type, sh_offset, sh_size, sh_link, sh_entsize))
    want_type = 11 if dynamic else 2  # SHT_DYNSYM=11, SHT_SYMTAB=2
    defs = set()
    undefs = set()
    for sh_type, sh_offset, sh_size, sh_link, sh_entsize in sections:
        if sh_type != want_type or sh_entsize < 24:
            continue
        _, str_off, str_size, _, _ = sections[sh_link]
        strtab = data[str_off : str_off + str_size]
        count = sh_size // sh_entsize
        for k in range(count):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", data, sh_offset + k * sh_entsize)
            end = strtab.find(b"\x00", st_name)
            sym = strtab[st_name:end].decode("utf-8", errors="replace") if end > st_name else ""
            if not sym:
                continue
            bind = st_info >> 4
            if st_shndx == 0:  # SHN_UNDEF
                undefs.add(sym)
            elif st_shndx == 0xFFF1:  # SHN_ABS (ELF version-node pseudo-symbols)
                continue
            elif bind in (1, 2):  # STB_GLOBAL=1, STB_WEAK=2
                defs.add(sym)
    return defs, undefs


def read_elf_syms(path, dynamic=False):
    readelf_bin = shutil.which("readelf") or shutil.which("llvm-readelf")
    if not readelf_bin:
        return _read_elf64_syms_python(path, dynamic=dynamic)
    args = [readelf_bin, "--dyn-syms", "-W", path] if dynamic else [readelf_bin, "-sW", path]
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode != 0:
        return _read_elf64_syms_python(path, dynamic=dynamic)
    defs = set()
    undefs = set()
    for ln in p.stdout.splitlines():
        parts = ln.split()
        if len(parts) < 8 or not parts[0].endswith(":"):
            continue
        bind = parts[4]
        ndx = parts[6]
        sym = parts[7].split("@")[0]
        if not sym:
            continue
        if ndx == "UND":
            undefs.add(sym)
        elif ndx == "ABS":
            continue
        elif bind in ("GLOBAL", "WEAK"):
            defs.add(sym)
    return defs, undefs


# ---------------------------------------------------------------------------
# AArch64 Cross-Link Gate (--cross-link)
# ---------------------------------------------------------------------------
def build_external_stub_so(tmpdir, libname, soname, syms):
    cfile = os.path.join(tmpdir, f"stub_{libname}.c")
    sofile = os.path.join(tmpdir, f"lib{libname}.so")
    with open(cfile, "w", encoding="utf-8") as f:
        for s in sorted(syms):
            f.write(f"void {s}(void) {{}}\n")
        if not syms:
            f.write("void _tripi_stub_dummy(void) {}\n")
    cmd = [
        "zig", "cc", "-target", TARGET_TRIPLE, "-shared",
        f"-Wl,-soname,{soname}", cfile, "-o", sofile,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"failed to build stub {soname}: {p.stderr.strip()}")
    return sofile


def topo_sort_dsos(dsos):
    ordered = []
    visited = set()

    def visit(name):
        if name in visited or name not in dsos:
            return
        visited.add(name)
        for dep in dsos[name]["dso_deps"]:
            visit(dep)
        ordered.append(name)

    for name in sorted(dsos.keys()):
        visit(name)
    return ordered


def run_cross_link_gate(model, obj_paths, has_vulkan, has_uring, tmpdir):
    lib_dir = os.path.join(tmpdir, "xlink_lib")
    stub_dir = os.path.join(tmpdir, "xlink_stubs")
    bin_dir = os.path.join(tmpdir, "xlink_bin")
    for d in (lib_dir, stub_dir, bin_dir):
        os.makedirs(d, exist_ok=True)

    dsos = model["dsos"]
    bins = model["bins"]
    dso_order = topo_sort_dsos(dsos)

    dso_ok = []
    dso_skipped = []
    dso_failed = []
    dso_exports = {}
    bin_ok = []
    bin_skipped = []
    bin_failed = []

    def resolve_obj_for_link(variant, stem, src_rel, use_uring_pic=False):
        if variant == "pic" and use_uring_pic and src_rel == "csrc/tripi_stream.c" and ("pic_uring", src_rel) in obj_paths:
            return obj_paths[("pic_uring", src_rel)]
        if (variant, src_rel) in obj_paths:
            return obj_paths[(variant, src_rel)]
        # Reuse -fPIC default-visibility eng objects for obj links when available
        if variant == "obj" and ("eng", src_rel) in obj_paths:
            return obj_paths[("eng", src_rel)]
        return None

    # Pre-scan needed Vulkan and liburing symbols for external stubs ONLY
    vk_stub_syms = set()
    ur_stub_syms = set()
    for name in dso_order:
        spec = dsos[name]
        needs_vk = "-lvulkan" in spec["ext_libs"]
        needs_ur = "-luring" in spec["ext_libs"] and has_uring
        if needs_vk and not has_vulkan:
            continue
        for variant, stem, src_rel in spec["objs"]:
            op = resolve_obj_for_link(variant, stem, src_rel, use_uring_pic=needs_ur)
            if not op or not os.path.isfile(op):
                continue
            _, undefs = read_elf_syms(op, dynamic=False)
            if needs_vk:
                vk_stub_syms.update(s for s in undefs if re.match(r"^vk[A-Z][A-Za-z0-9_]*$", s))
            if needs_ur:
                ur_stub_syms.update(s for s in undefs if re.match(r"^(__)?io_uring_[A-Za-z0-9_]*$", s))

    for bname, spec in sorted(bins.items()):
        if "-lvulkan" in spec["ext_libs"] and has_vulkan:
            for variant, stem, src_rel in spec["objs"]:
                op = resolve_obj_for_link(variant, stem, src_rel)
                if op and os.path.isfile(op):
                    _, undefs = read_elf_syms(op, dynamic=False)
                    vk_stub_syms.update(s for s in undefs if re.match(r"^vk[A-Z][A-Za-z0-9_]*$", s))

    if has_vulkan and vk_stub_syms:
        build_external_stub_so(stub_dir, "vulkan", "libvulkan.so.1", vk_stub_syms)
    if has_uring and ur_stub_syms:
        build_external_stub_so(stub_dir, "uring", "liburing.so.2", ur_stub_syms)

    # Link every DSO in dependency order with -Wl,--no-undefined and --version-script
    linked_dsos = set()
    for name in dso_order:
        spec = dsos[name]
        needs_vk = "-lvulkan" in spec["ext_libs"]
        needs_ur = "-luring" in spec["ext_libs"] and has_uring
        if needs_vk and not has_vulkan:
            dso_skipped.append(spec["soname"])
            continue

        missing_objs = []
        objs = []
        for variant, stem, src_rel in spec["objs"]:
            op = resolve_obj_for_link(variant, stem, src_rel, use_uring_pic=needs_ur)
            if not op or not os.path.isfile(op):
                missing_objs.append(f"{variant}:{src_rel}")
            else:
                objs.append(op)
        if missing_objs:
            dso_failed.append({"target": spec["soname"], "stderr": f"missing compiled objects: {missing_objs}"})
            continue

        missing_deps = [d for d in spec["dso_deps"] if d not in linked_dsos]
        if missing_deps:
            dso_failed.append({"target": spec["soname"], "stderr": f"dependency DSO(s) failed to link: {missing_deps}"})
            continue

        vscript = spec["version_script"]
        if not vscript:
            dso_failed.append({"target": spec["soname"], "stderr": "missing --version-script export map"})
            continue
        vscript_abs = vscript if os.path.isabs(vscript) else os.path.join(ROOT, vscript)
        if not os.path.isfile(vscript_abs):
            dso_failed.append({"target": spec["soname"], "stderr": f"export map not found: {vscript_abs}"})
            continue

        so_ver = os.path.join(lib_dir, spec["soname"])
        so_lnk = os.path.join(lib_dir, f"libtripi_{name}.so")
        cmd = [
            "zig", "cc", "-target", TARGET_TRIPLE, "-shared",
            f"-Wl,-soname,{spec['soname']}",
            f"-Wl,--version-script={vscript_abs}",
            "-Wl,--no-undefined",
        ] + objs + [f"-L{lib_dir}", f"-L{stub_dir}", "-Wl,-rpath,$ORIGIN"]
        for dep in spec["dso_deps"]:
            cmd.append(f"-ltripi_{dep}")
        for lib in spec["ext_libs"]:
            if lib == "-luring" and not has_uring:
                continue
            cmd.append(lib)
        cmd += ["-o", so_ver]

        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            dso_failed.append({"target": spec["soname"], "stderr": (p.stderr or p.stdout).strip()})
            continue

        # Audit actual dynamic symbol table of the linked DSO
        defs, _ = read_elf_syms(so_ver, dynamic=True)
        public_defs = sorted(s for s in defs if not s.startswith("_"))
        audit_errs = []
        if not public_defs:
            audit_errs.append("DSO exports 0 public dynamic symbols (check visibility/version-script)")
        # Legacy libtripi_v2.so (scheduled for removal in Phase 3D) retains one internal test hook
        # used by tests/test_npu.c via tripi_v2_test_hooks.h; ban all other *_for_test exports.
        legacy_v2_test_hooks = {"tripi_v2_moe_set_spec_alloc_fail_for_test"}
        for sym in public_defs:
            if "for_test" in sym and not (name == "v2" and sym in legacy_v2_test_hooks):
                audit_errs.append(f"forbidden test hook exported in DSO: {sym}")
            if sym.startswith("tripi_eng_") or sym.startswith("tripi_server_") or sym.startswith("tripi_sched_"):
                audit_errs.append(f"forbidden internal symbol exported in DSO: {sym}")
        if name == "engine":
            expected_engine_abi_syms = {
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
                "tripi_abi_config_default_sized",
                "tripi_abi_gen_params_default_sized",
                "tripi_abi_gen_options_default_sized",
                "tripi_abi_engine_generate_ids_ex",
                "tripi_abi_engine_vocab_size",
                "tripi_abi_engine_encode",
                "tripi_abi_engine_decode",
                "tripi_abi_engine_decode_piece",
            }
            got_pub = set(public_defs)
            missing_pub = sorted(expected_engine_abi_syms - got_pub)
            extra_pub = sorted(got_pub - expected_engine_abi_syms)
            if missing_pub:
                audit_errs.append(f"required public ABI symbol(s) missing from libtripi_engine: {missing_pub}")
            if extra_pub:
                audit_errs.append(
                    f"non-public symbol(s) leaked into libtripi_engine (expected strictly 25 public ABI symbols): {extra_pub}"
                )

        if audit_errs:
            dso_failed.append({"target": spec["soname"], "stderr": "; ".join(audit_errs)})
            continue

        if os.path.lexists(so_lnk):
            os.unlink(so_lnk)
        os.symlink(os.path.basename(so_ver), so_lnk)
        linked_dsos.add(name)
        dso_ok.append(spec["soname"])
        dso_exports[spec["soname"]] = len(public_defs)

    # Link binaries against the freshly cross-linked DSOs
    for bname, spec in sorted(bins.items()):
        needs_vk = "-lvulkan" in spec["ext_libs"]
        if needs_vk and not has_vulkan:
            bin_skipped.append(bname)
            continue
        if any(d not in linked_dsos for d in spec["dso_deps"]):
            missing_d = [d for d in spec["dso_deps"] if d not in linked_dsos]
            if any(f"libtripi_{d}.so" in s for d in missing_d for s in dso_skipped):
                bin_skipped.append(bname)
            else:
                bin_failed.append({"target": bname, "stderr": f"required DSO(s) unavailable: {missing_d}"})
            continue

        missing_objs = []
        objs = []
        for variant, stem, src_rel in spec["objs"]:
            op = resolve_obj_for_link(variant, stem, src_rel)
            if not op or not os.path.isfile(op):
                missing_objs.append(f"{variant}:{src_rel}")
            else:
                objs.append(op)
        if missing_objs:
            bin_failed.append({"target": bname, "stderr": f"missing compiled objects: {missing_objs}"})
            continue

        out_bin = os.path.join(bin_dir, bname)
        cmd = [
            "zig", "cc", "-target", TARGET_TRIPLE,
        ] + objs + [f"-L{lib_dir}", f"-L{stub_dir}", "-Wl,-rpath,$ORIGIN"]
        for dep in spec["dso_deps"]:
            cmd.append(f"-ltripi_{dep}")
        for lib in spec["ext_libs"]:
            if lib == "-luring" and not has_uring:
                continue
            cmd.append(lib)
        cmd += ["-o", out_bin]

        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            bin_failed.append({"target": bname, "stderr": (p.stderr or p.stdout).strip()})
        else:
            bin_ok.append(bname)

    return {
        "dsos_ok": dso_ok,
        "dsos_skipped": dso_skipped,
        "dsos_failed": dso_failed,
        "dso_exports": dso_exports,
        "bins_ok": bin_ok,
        "bins_skipped": bin_skipped,
        "bins_failed": bin_failed,
        "vk_stub_symbols": len(vk_stub_syms),
        "uring_stub_symbols": len(ur_stub_syms),
    }


# ---------------------------------------------------------------------------
# Reachability & kCanonicalRoutes[] Parity Gate (--check-reachability)
# ---------------------------------------------------------------------------
def strip_c_comments(txt):
    txt = re.sub(r"/\*.*?\*/", " ", txt, flags=re.S)
    txt = re.sub(r"//.*", " ", txt)
    return txt


def load_reachability_allowlist(path):
    if not os.path.isfile(path):
        return None, [f"reachability allowlist not found: {path}"]
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as ex:
        return None, [f"invalid reachability allowlist JSON ({path}): {ex}"]

    errs = []
    if data.get("schema") != "tripi.ci.reachability_allowlist.v1":
        errs.append(f"{path}: unexpected schema '{data.get('schema')}' (expected tripi.ci.reachability_allowlist.v1)")

    stranded_map = {}
    raw_stranded = data.get("stranded_objects")
    if not isinstance(raw_stranded, dict):
        errs.append(f"{path}: 'stranded_objects' must be an object mapping binary -> list")
    else:
        for bname, items in raw_stranded.items():
            if not isinstance(items, list):
                errs.append(f"{path}: stranded_objects[{bname}] must be a list")
                continue
            stranded_map[bname] = {}
            for item in items:
                if not isinstance(item, dict):
                    errs.append(f"{path}: stranded_objects[{bname}] entry must be an object")
                    continue
                obj = item.get("object", "")
                phase = item.get("phase", "")
                reason = item.get("reason", "")
                if not obj or not isinstance(obj, str):
                    errs.append(f"{path}: stranded_objects[{bname}] entry missing 'object'")
                if phase not in VALID_ALLOWLIST_PHASES:
                    errs.append(f"{path}: stranded_objects[{bname}][{obj}] has invalid phase '{phase}' (must be P4 or P5)")
                if not reason or not isinstance(reason, str):
                    errs.append(f"{path}: stranded_objects[{bname}][{obj}] missing non-empty 'reason'")
                stranded_map[bname][obj] = {"phase": phase, "reason": reason}

    phantom_map = {}
    raw_routes = data.get("phantom_routes")
    if not isinstance(raw_routes, list):
        errs.append(f"{path}: 'phantom_routes' must be a list")
    else:
        for item in raw_routes:
            if not isinstance(item, dict):
                errs.append(f"{path}: phantom_routes entry must be an object")
                continue
            rt = item.get("route", "")
            phase = item.get("phase", "")
            reason = item.get("reason", "")
            if not isinstance(rt, str) or not rt.startswith("/"):
                errs.append(f"{path}: phantom_routes entry has invalid route '{rt}'")
            if phase not in VALID_ALLOWLIST_PHASES:
                errs.append(f"{path}: phantom_routes[{rt}] has invalid phase '{phase}' (must be P4 or P5)")
            if not reason or not isinstance(reason, str):
                errs.append(f"{path}: phantom_routes[{rt}] missing non-empty 'reason'")
            phantom_map[rt] = {"phase": phase, "reason": reason}

    return {"stranded_objects": stranded_map, "phantom_routes": phantom_map}, errs


def run_reachability_gate(model, obj_paths, tu_includes, allowlist_path, metrics_file):
    allowlist, errs = load_reachability_allowlist(allowlist_path)
    if errs:
        return {"ok": False, "failures": errs, "binaries": {}, "routes": {}, "stale_allowlist": {}}

    failures = []
    bin_reports = {}
    stale_objects = {}
    reachable_server_srcs = []

    for bname in AUDITED_REACHABILITY_BINS:
        if bname not in model["bins"]:
            failures.append(f"reachability: required binary '{bname}' not found in {MAKEFILE_PATH}")
            continue
        spec = model["bins"][bname]
        stems = []
        stem_to_src = {}
        sym_map = {}
        missing = []
        for variant, stem, src_rel in spec["objs"]:
            op = obj_paths.get((variant, src_rel))
            if not op and variant == "obj":
                op = obj_paths.get(("eng", src_rel))
            if not op or not os.path.isfile(op):
                missing.append(f"{variant}:{src_rel}")
                continue
            stems.append(stem)
            stem_to_src[stem] = src_rel
            sym_map[stem] = read_elf_syms(op, dynamic=False)

        if missing:
            failures.append(f"reachability: {bname} missing compiled object(s): {missing}")
            continue

        entries = [s for s in stems if "main" in sym_map[s][0]]
        if not entries:
            failures.append(f"reachability: {bname} has no linked object defining main()")
            continue

        reachable = set(entries)
        changed = True
        while changed:
            changed = False
            needed = set()
            for r in reachable:
                needed.update(sym_map[r][1])
            for s in stems:
                if s not in reachable and (sym_map[s][0] & needed):
                    reachable.add(s)
                    changed = True

        unreachable = [s for s in stems if s not in reachable]
        allowed_for_bin = allowlist["stranded_objects"].get(bname, {})

        unallowlisted = [s for s in unreachable if s not in allowed_for_bin]
        allowlisted_hit = [
            {"object": s, "phase": allowed_for_bin[s]["phase"], "reason": allowed_for_bin[s]["reason"]}
            for s in unreachable if s in allowed_for_bin
        ]
        stale = [s for s in sorted(allowed_for_bin.keys()) if s not in unreachable]
        if stale:
            stale_objects[bname] = stale

        for dead in unallowlisted:
            failures.append(
                f"reachability: {bname} links dead object '{dead}.o' ({stem_to_src.get(dead, '')}) "
                f"not reachable from main() and not in {os.path.basename(allowlist_path)}"
            )

        if bname == "tripi-server":
            reachable_server_srcs = [stem_to_src[s] for s in stems if s in reachable]

        bin_reports[bname] = {
            "entries": entries,
            "total_objs": len(stems),
            "reachable_objs": len(reachable),
            "unreachable_allowlisted": allowlisted_hit,
            "unreachable_unallowlisted": unallowlisted,
        }

    # Route parity: kCanonicalRoutes[] in metrics_file vs routes registered in reachable tripi-server TUs
    route_report = {}
    stale_routes = []
    if not os.path.isfile(metrics_file):
        failures.append(f"reachability: metrics file not found: {metrics_file}")
    else:
        with open(metrics_file, "r", encoding="utf-8") as mf:
            mtxt = strip_c_comments(mf.read())
        m_arr = re.search(r"kCanonicalRoutes\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;", mtxt, re.S)
        if not m_arr:
            failures.append(f"reachability: could not parse kCanonicalRoutes[] in {metrics_file}")
        else:
            canonical_routes = re.findall(r'"([^"]+)"', m_arr.group(1))
            if not canonical_routes:
                failures.append(f"reachability: kCanonicalRoutes[] is empty in {metrics_file}")

            # Scan every reachable tripi-server TU (+ its locally included .c/.inc files) for router registrations
            scan_files = set()
            for src in reachable_server_srcs:
                scan_files.add(src)
                for inc in tu_includes.get(src, ()):
                    if inc.endswith((".c", ".inc")):
                        scan_files.add(inc)

            active_exact = set()
            active_prefix = set()
            for rel in sorted(scan_files):
                abs_p = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
                if not os.path.isfile(abs_p):
                    continue
                with open(abs_p, "r", encoding="utf-8", errors="replace") as sf:
                    stxt = strip_c_comments(sf.read())
                for path_lit, is_pfx in re.findall(
                    r'tripi_http_router_add\w*\s*\([^;]*?,\s*"[A-Z]+"\s*,\s*"([^"]+)"\s*,\s*(true|false)',
                    stxt,
                    flags=re.S,
                ):
                    if is_pfx == "true":
                        active_prefix.add(path_lit)
                    else:
                        active_exact.add(path_lit)

            allowed_routes = allowlist["phantom_routes"]
            phantom_unallowlisted = []
            phantom_allowlisted = []
            matched_routes = []
            for r in canonical_routes:
                is_reg = (r in active_exact) or any(r.startswith(pfx) for pfx in active_prefix)
                if is_reg:
                    matched_routes.append(r)
                elif r in allowed_routes:
                    phantom_allowlisted.append({
                        "route": r,
                        "phase": allowed_routes[r]["phase"],
                        "reason": allowed_routes[r]["reason"],
                    })
                else:
                    phantom_unallowlisted.append(r)
                    failures.append(
                        f"reachability: phantom canonical route '{r}' in {os.path.basename(metrics_file)} "
                        f"is not registered in any reachable tripi-server TU and not in {os.path.basename(allowlist_path)}"
                    )

            unreg_set = {x["route"] for x in phantom_allowlisted} | set(phantom_unallowlisted)
            stale_routes = [rt for rt in sorted(allowed_routes.keys()) if rt not in unreg_set]

            route_report = {
                "canonical_total": len(canonical_routes),
                "registered_active": len(matched_routes),
                "scanned_server_tus": sorted(scan_files),
                "phantom_allowlisted": phantom_allowlisted,
                "phantom_unallowlisted": phantom_unallowlisted,
            }

    return {
        "ok": len(failures) == 0,
        "failures": failures,
        "binaries": bin_reports,
        "routes": route_report,
        "stale_allowlist": {
            "stranded_objects": stale_objects,
            "phantom_routes": stale_routes,
        },
    }


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
pid = os.getpid()
tmpdir = tempfile.mkdtemp(prefix=f"tripi_crosscheck_{pid}_")
stage_inc = os.path.join(tmpdir, "sysinc")
os.makedirs(stage_inc, exist_ok=True)
obj_dir = os.path.abspath(REUSE_OBJ_DIR) if REUSE_OBJ_DIR else os.path.join(tmpdir, "obj")
os.makedirs(obj_dir, exist_ok=True)

try:
    # Fast path: --shaders-only
    if SHADERS_ONLY:
        sg = run_shader_gate(SHADERS_DIR, tmpdir, SHADER_COMPILER, REQUIRE_SHADERS)
        if sg["compiler"]:
            print(f"Shaders  : {sg['ok']}/{sg['total']} Valhall SPIR-V shaders compiled via {sg['compiler']} ({len(sg['failed'])} failed)")
        for s in sg["failed"]:
            print(f"  [FAIL] {s['shader']}: {s['stderr']}", file=sys.stderr)
        if sg["unavailable"]:
            u = sg["unavailable"]
            print(f"  [UNAVAILABLE] {u['check']}: {u['reason']} -> {u['required_coverage']}")
        if JSON_OUT:
            out_dir = os.path.dirname(os.path.abspath(JSON_OUT))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(JSON_OUT, "w", encoding="utf-8") as jf:
                json.dump({"shaders": sg}, jf, indent=2)
                jf.write("\n")
        sys.exit(1 if sg["failed"] else 0)

    zig_ver = subprocess.run(["zig", "version"], capture_output=True, text=True).stdout.strip()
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

    if REQUIRE_VULKAN and not has_vulkan:
        print("error: --require-vulkan set but <vulkan/vulkan.h> not found (install libvulkan-dev or pass --include-dir)", file=sys.stderr)
        sys.exit(1)
    if REQUIRE_URING and not has_uring:
        print("error: --require-uring set but <liburing.h> not found (install liburing-dev or pass --include-dir)", file=sys.stderr)
        sys.exit(1)

    model = parse_makefile_model(MAKEFILE_PATH, has_uring)
    tus = model["tus"]
    pic_tus = model["pic_tus"]
    eng_tus = model["eng_tus"]
    inc_to_tus, tu_includes, disk_incs, uncovered_incs, orphan_cs = build_include_graph(tus)

    # Determine which compilation jobs are needed
    jobs = []
    seen_job_keys = set()
    obj_paths = {}
    unavailable = []
    idx_counter = 0

    def enqueue_compile(variant, src_rel, label_override=None):
        global idx_counter
        key = (variant, src_rel)
        if key in seen_job_keys:
            return
        seen_job_keys.add(key)

        needs_vk = file_requires_vulkan_unguarded(src_rel, tu_includes)
        if needs_vk and not has_vulkan:
            if not (CROSS_LINK_ONLY or REACHABILITY_ONLY):
                unavailable.append({
                    "check": src_rel,
                    "reason": "<vulkan/vulkan.h> header unavailable on cross-compile host",
                    "required_coverage": "install libvulkan-dev (or pass --include-dir) and run native ARM64/CIX P1 build",
                })
            return

        safe = re.sub(r"[^A-Za-z0-9_]", "_", f"{variant}_{src_rel}")
        if REUSE_OBJ_DIR:
            out_o = os.path.join(obj_dir, f"cache_{safe}.o")
            obj_paths[key] = out_o
            if os.path.isfile(out_o):
                return
        else:
            idx_counter += 1
            out_o = os.path.join(obj_dir, f"chk_{pid}_{idx_counter:03d}_{safe}.o")
            obj_paths[key] = out_o

        extra_flags = []
        if variant == "test_obj" or src_rel.startswith("tests/"):
            extra_flags += ["-I", os.path.join(ROOT, "tests")]
        if variant == "pic":
            extra_flags += ["-fPIC", "-fvisibility=hidden", "-DTRIPI_QUANT_USE_COMMON"]
        elif variant == "pic_uring":
            extra_flags += ["-fPIC", "-fvisibility=hidden", "-DTRIPI_QUANT_USE_COMMON", "-isystem", stage_inc, "-DTRIPI_HAS_LIBURING"]
        elif variant == "eng":
            extra_flags += ["-fPIC"]

        if src_rel == "csrc/tripi_vk_common.c":
            if has_vulkan:
                extra_flags += ["-isystem", stage_inc, "-DTRIPI_HAS_VULKAN"]
            elif not (CROSS_LINK_ONLY or REACHABILITY_ONLY):
                unavailable.append({
                    "check": "csrc/tripi_vk_common.c (-DTRIPI_HAS_VULKAN)",
                    "reason": "<vulkan/vulkan.h> unavailable (portable stub branch compiled only)",
                    "required_coverage": "libvulkan-dev cross-check + native ARM64/CIX P1 Mali PanVK build",
                })
        elif needs_vk and has_vulkan:
            extra_flags += ["-isystem", stage_inc]

        label = label_override or src_rel
        jobs.append((label, extra_flags, out_o, src_rel))

    if REACHABILITY_ONLY:
        for bname in AUDITED_REACHABILITY_BINS:
            if bname in model["bins"]:
                for variant, stem, src_rel in model["bins"][bname]["objs"]:
                    enqueue_compile(variant, src_rel)
    elif CROSS_LINK_ONLY:
        for dname, spec in model["dsos"].items():
            needs_ur = "-luring" in spec["ext_libs"] and has_uring
            for variant, stem, src_rel in spec["objs"]:
                if variant == "pic" and needs_ur and src_rel == "csrc/tripi_stream.c":
                    enqueue_compile("pic_uring", src_rel, f"{src_rel} [-DTRIPI_HAS_LIBURING]")
                else:
                    enqueue_compile(variant, src_rel)
        for bname, spec in model["bins"].items():
            for variant, stem, src_rel in spec["objs"]:
                if variant == "obj" and ("eng", src_rel) in seen_job_keys:
                    continue
                enqueue_compile(variant, src_rel)
    else:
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

        for tu in selected_tus:
            if tu in pic_tus:
                enqueue_compile("pic", tu)
            elif tu in eng_tus:
                enqueue_compile("eng", tu)
            elif tu.startswith("tests/"):
                enqueue_compile("test_obj", tu)
            else:
                enqueue_compile("obj", tu)

            if tu == "csrc/tripi_stream.c":
                if has_uring:
                    enqueue_compile("pic_uring", tu, f"{tu} [-DTRIPI_HAS_LIBURING]")
                else:
                    unavailable.append({
                        "check": "csrc/tripi_stream.c (-DTRIPI_HAS_LIBURING)",
                        "reason": "<liburing.h> header unavailable on cross-compile host",
                        "required_coverage": "install liburing-dev and verify native ARM64 io_uring NVMe streaming",
                    })

        # Ensure any secondary variants needed by --cross-link or --check-reachability are compiled
        if CROSS_LINK:
            for dname, spec in model["dsos"].items():
                needs_ur = "-luring" in spec["ext_libs"] and has_uring
                for variant, stem, src_rel in spec["objs"]:
                    if variant == "pic" and needs_ur and src_rel == "csrc/tripi_stream.c":
                        enqueue_compile("pic_uring", src_rel, f"{src_rel} [-DTRIPI_HAS_LIBURING]")
                    else:
                        enqueue_compile(variant, src_rel, f"{src_rel} [{variant}]")
            for bname, spec in model["bins"].items():
                for variant, stem, src_rel in spec["objs"]:
                    if variant == "obj" and ("eng", src_rel) in seen_job_keys:
                        continue
                    enqueue_compile(variant, src_rel, f"{src_rel} [{variant}]")
        if CHECK_REACHABILITY:
            for bname in AUDITED_REACHABILITY_BINS:
                if bname in model["bins"]:
                    for variant, stem, src_rel in model["bins"][bname]["objs"]:
                        if variant == "obj" and ("eng", src_rel) in seen_job_keys:
                            continue
                        enqueue_compile(variant, src_rel, f"{src_rel} [{variant}]")

    print("=== TriPi AArch64 (Cortex-A720) Cross-Compilation Gate ===")
    print(f"Compiler : zig cc {zig_ver} (-target {TARGET_TRIPLE} -mcpu=cortex_a720, WERROR={int(WERROR)})")
    mk_list = ", ".join(os.path.relpath(p, ROOT) if p.startswith(ROOT) else p for p in model["loaded_files"])
    print(f"Makefile : {mk_list} -> {len(tus)} derived C translation units ({len(disk_incs)} .inc files mapped)")
    print(f"Headers  : vulkan.h={'staged:' + vk_src if has_vulkan else 'unavailable'} | liburing.h={'staged:' + uring_src if has_uring else 'unavailable'}")
    if CHANGED_FILES:
        print(f"Changed  : {CHANGED_FILES} -> {len(selected_tus)} affected TUs")

    def run_job(job):
        label, extra_flags, out_o, src_rel = job
        src_abs = src_rel if os.path.isabs(src_rel) else os.path.join(ROOT, src_rel)
        cmd = list(BASE_ZIG_CMD) + extra_flags + ["-c", src_abs, "-o", out_o]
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

    # SPIR-V shader check (skipped only in *-only sub-modes unless --require-shaders was passed)
    shader_gate = None
    if not (CROSS_LINK_ONLY or REACHABILITY_ONLY) or REQUIRE_SHADERS:
        shader_gate = run_shader_gate(SHADERS_DIR, tmpdir, SHADER_COMPILER, REQUIRE_SHADERS)
        if shader_gate["unavailable"]:
            unavailable.append(shader_gate["unavailable"])

    # AArch64 Cross-Link Gate (--cross-link)
    cross_link_res = None
    cross_link_failures = []
    if CROSS_LINK:
        if failed:
            cross_link_failures.append({"target": "cross-link", "stderr": "skipped due to object compilation failures"})
        else:
            cross_link_res = run_cross_link_gate(model, obj_paths, has_vulkan, has_uring, tmpdir)
            cross_link_failures = cross_link_res["dsos_failed"] + cross_link_res["bins_failed"]
            for s in cross_link_res["dsos_skipped"]:
                unavailable.append({
                    "check": f"cross-link {s}",
                    "reason": "<vulkan/vulkan.h> unavailable on cross-compile host",
                    "required_coverage": "install libvulkan-dev (or pass --include-dir) and run --require-vulkan --cross-link",
                })

    # Production Reachability & Route Parity Gate (--check-reachability)
    reach_res = None
    reach_failures = []
    if CHECK_REACHABILITY:
        if failed:
            reach_failures.append("reachability: skipped due to object compilation failures")
        else:
            reach_res = run_reachability_gate(model, obj_paths, tu_includes, REACHABILITY_ALLOWLIST, METRICS_FILE)
            reach_failures = reach_res["failures"]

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
    if shader_gate and shader_gate["compiler"]:
        print(f"Shaders  : {shader_gate['ok']}/{shader_gate['total']} Valhall SPIR-V shaders compiled via {shader_gate['compiler']} ({len(shader_gate['failed'])} failed)")

    if cross_link_res is not None:
        print(
            f"CrossLink: {len(cross_link_res['dsos_ok'])}/{len(model['dsos'])} AArch64 DSOs OK "
            f"(skipped={len(cross_link_res['dsos_skipped'])}, failed={len(cross_link_res['dsos_failed'])}) | "
            f"{len(cross_link_res['bins_ok'])}/{len(model['bins'])} binaries OK "
            f"(skipped={len(cross_link_res['bins_skipped'])}, failed={len(cross_link_res['bins_failed'])})"
        )
        for soname, nexp in sorted(cross_link_res["dso_exports"].items()):
            print(f"  DSO  {soname:24s} -> {nexp} exported public dynamic symbols")

    if reach_res is not None:
        print(f"Reachable: {'PASS' if reach_res['ok'] else 'FAIL'} (allowlist: {os.path.relpath(REACHABILITY_ALLOWLIST, ROOT) if REACHABILITY_ALLOWLIST.startswith(ROOT) else REACHABILITY_ALLOWLIST})")
        for bname, brep in reach_res["binaries"].items():
            print(
                f"  BIN  {bname:16s} -> {brep['reachable_objs']}/{brep['total_objs']} .o reachable from main() "
                f"(allowlisted={len(brep['unreachable_allowlisted'])}, unallowlisted={len(brep['unreachable_unallowlisted'])})"
            )
        rrep = reach_res.get("routes") or {}
        if rrep:
            print(
                f"  RTE  kCanonicalRoutes -> {rrep['registered_active']}/{rrep['canonical_total']} active registered "
                f"(allowlisted phantom={len(rrep['phantom_allowlisted'])}, unallowlisted={len(rrep['phantom_unallowlisted'])})"
            )
        stale_o = reach_res.get("stale_allowlist", {}).get("stranded_objects", {})
        stale_r = reach_res.get("stale_allowlist", {}).get("phantom_routes", [])
        if stale_o or stale_r:
            print(f"  [INFO] Stale allowlist entries ready to burn down: objects={stale_o} routes={stale_r}")

    check_incs = not (CROSS_LINK_ONLY or REACHABILITY_ONLY)
    if check_incs:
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

    shader_failed = shader_gate["failed"] if shader_gate else []
    if shader_failed:
        print(f"\nShader Failures ({len(shader_failed)}):", file=sys.stderr)
        for s in shader_failed:
            print(f"  [FAIL] {s['shader']}: {s['stderr']}", file=sys.stderr)

    if cross_link_failures:
        print(f"\nCross-Link Failures ({len(cross_link_failures)}):", file=sys.stderr)
        for cf in cross_link_failures:
            print(f"  [FAIL] {cf['target']}:\n{cf['stderr']}\n", file=sys.stderr)

    if reach_failures:
        print(f"\nReachability Failures ({len(reach_failures)}):", file=sys.stderr)
        for rf in reach_failures:
            print(f"  [FAIL] {rf}", file=sys.stderr)

    if not (CROSS_LINK_ONLY or REACHABILITY_ONLY):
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
        "makefiles_loaded": model["loaded_files"],
        "derived_tus_total": len(tus),
        "compiled_ok": len(passed),
        "compiled_warned": len(warned),
        "compiled_failed": len(failed),
        "shaders_compiler": shader_gate["compiler"] if shader_gate else None,
        "shaders_ok": shader_gate["ok"] if shader_gate else 0,
        "shaders_total": shader_gate["total"] if shader_gate else 0,
        "shaders_failed": len(shader_failed),
        "cross_link": cross_link_res,
        "reachability": reach_res,
        "inc_files": {inc: sorted(inc_to_tus.get(inc, ())) for inc in disk_incs},
        "uncovered_incs": uncovered_incs if check_incs else [],
        "orphan_cs": orphan_cs if check_incs else [],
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

    if failed or shader_failed or (check_incs and uncovered_incs) or cross_link_failures or reach_failures:
        sys.exit(1)
    sys.exit(0)
finally:
    shutil.rmtree(tmpdir, ignore_errors=True)
PYEOF
