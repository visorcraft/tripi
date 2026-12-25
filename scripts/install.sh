#!/usr/bin/env bash
# TriPi CIX P1 Engine - Idempotent Native Build & Hardware Preflight Script
#
# Builds all native C shared libraries, SPIR-V compute shaders, and binaries:
#   - build/libtripi_v4.so     (ARMv9.2 v4 universal engine runtime + Dense/MoE/ShortConv/GDN/Qwen4/gpt-oss/MLA)
#   - build/libtripi_runtime_int.so (Internal pure-C11 runtime shared by engine and TriPi tools)
#   - build/libtripi_engine.so (Public 25-symbol narrow C11 ABI)
#   - build/libtripi_npu.so    (Direct-C /dev/aipu Zhouyi V3 NPU .tnpu replay runtime)
#   - build/libtripi_cix.so    (ARMv9.2 + Mali-G720 PanVK Vulkan compute runtime)
#   - build/libtripi_recall.so (Cortex-A520 MongrelDB v0.70.4 C ABI recall fast path)
#   - build/libtripi_vision.so (ARMv9.2 + Mali-G720 GPU multi-arch ViT encoder)
#   - build/libtripi_vpu.so    (Linlon VPU /dev/video0 amvx V4L2 M2M DMA-BUF decoder)
#   - build/tripi-cli          (Standalone inference & inspection CLI)
#   - build/tripi-server       (Standalone OpenAI HTTP/1.1 + SSE + Image + Recall server)
#   - build/tripi-index        (Offline Cortex-A520 MongrelDB repository indexer)
#   - build/tripi-pack-stream  (Offline GGUF -> .tstream NVMe expert repacker)
#   - build/tripi-pack-npu     (Offline MoE / Dense / Gemma 4 / FLUNG / Anima NPU weight packer)
#   - build/tripi-build-tnpu   (Offline Zhouyi V3 .tnpu binary replay graph compiler)
#   - build/tripi-bench        (Fleet benchmark runner)
#   - build/tripi-test         (End-to-end test suite)
#
# Usage:
#   ./scripts/install.sh                # Build all native libraries, shaders & binaries + run make test
#   ./scripts/install.sh --check-only   # Inspect hardware, devices & toolchain without building
#   ./scripts/install.sh --skip-test    # Build without running make test
#   ./scripts/install.sh --clean        # Clean build/ before rebuilding
#   ./scripts/install.sh -j 8           # Parallel compile jobs (default: nproc)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CC="${CC:-gcc}"
GLSLC="${GLSLC:-glslc}"
JOBS="$(nproc 2>/dev/null || echo 4)"
CHECK_ONLY=0
SKIP_TEST=0
STRICT_TEST=0
CLEAN_BUILD=0

usage() {
    cat <<'EOF'
Usage: ./scripts/install.sh [OPTIONS]

Options:
  --check-only   Verify toolchain, CIX P1 devices, and existing artifacts without building
  --skip-test    Skip running `make test` after building
  --strict-test  Run `make strict-test` (fails if any model/hardware test is skipped)
  --clean        Run `make clean` before building
  -j, --jobs N   Number of parallel build jobs (default: nproc)
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --check-only)  CHECK_ONLY=1; shift ;;
        --skip-test)   SKIP_TEST=1; shift ;;
        --strict-test) STRICT_TEST=1; shift ;;
        --clean)       CLEAN_BUILD=1; shift ;;
        -j|--jobs)    JOBS="$2"; shift 2 ;;
        -h|--help)    usage; exit 0 ;;
        *)            echo "[err] Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

log_info() { printf '[info] %s\n' "$*"; }
log_ok()   { printf '[ok]   %s\n' "$*"; }
log_warn() { printf '[warn] %s\n' "$*"; }
log_err()  { printf '[err]  %s\n' "$*" >&2; }

ARCH="$(uname -m)"
log_info "Host: $(uname -s) ${ARCH} ($(nproc 2>/dev/null || echo '?') CPUs)"

CHECK_FAIL=0
if command -v "$CC" >/dev/null 2>&1; then
    log_ok "C compiler: $($CC --version | head -n 1)"
else
    log_err "C compiler not found: $CC"
    CHECK_FAIL=1
fi

if command -v "$GLSLC" >/dev/null 2>&1; then
    log_ok "SPIR-V compiler: $($GLSLC --version | head -n 1)"
else
    log_err "glslc not found (Vulkan SPIR-V shaders require shaderc/glslc)"
    CHECK_FAIL=1
fi

if [[ -f /usr/include/liburing.h ]]; then
    log_ok "liburing headers detected (io_uring + O_DIRECT NVMe streaming enabled)"
else
    log_warn "liburing headers not found (falling back to pread + O_DIRECT)"
fi

[[ -e /dev/aipu ]]   && log_ok "Zhouyi V3 NPU device present: /dev/aipu"   || log_warn "/dev/aipu not present"
[[ -e /dev/dri/renderD128 ]] && log_ok "Mali-G720 DRM render node present" || log_warn "/dev/dri/renderD128 not present"
[[ -e /dev/video0 ]] && log_ok "Linlon VPU device present: /dev/video0"    || log_warn "/dev/video0 not present"

if [[ -f "${REPO_ROOT}/vendor/mongreldb/libmongreldb.so" || -f "${TRIPI_MONGRELDB_LIB:-}" ]]; then
    log_ok "MongrelDB C ABI library detected (Cortex-A520 recall ready)"
else
    log_warn "libmongreldb.so not found (set TRIPI_MONGRELDB_LIB or place in vendor/mongreldb/)"
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    exit "$CHECK_FAIL"
fi

if [[ "$CHECK_FAIL" -ne 0 ]]; then
    log_err "Missing required build dependencies (gcc and/or glslc)"
    exit 1
fi

cd "$REPO_ROOT"
if [[ "$CLEAN_BUILD" -eq 1 ]]; then
    log_info "Cleaning build/ ..."
    make clean
fi

log_info "Building TriPi engine with make -j${JOBS} CC=${CC} GLSLC=${GLSLC} ..."
make -j"${JOBS}" CC="$CC" GLSLC="$GLSLC" all
log_ok "Build complete:"
ls -lh build/tripi-* build/libtripi_*.so

if [[ "$SKIP_TEST" -eq 0 ]]; then
    if [[ "$STRICT_TEST" -eq 1 ]]; then
        log_info "Running strict board test suite (make strict-test) ..."
        make CC="$CC" GLSLC="$GLSLC" strict-test
    else
        log_info "Running test suite (make test; use --strict-test on a provisioned board to fail on skips) ..."
        make CC="$CC" GLSLC="$GLSLC" test
    fi
fi
