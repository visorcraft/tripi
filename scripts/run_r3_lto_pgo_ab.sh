#!/usr/bin/env bash
# run_r3_lto_pgo_ab.sh - R3 measured LTO / PGO board build, profile collection,
#                        and A/B comparison harness for CIX P1.
#
# Usage:
#   MODEL_SINGLE=/path/to/qwen35.gguf \
#   MODEL_BATCH=/path/to/qwen3.8-27b.gguf \
#   MODEL_STREAM=/path/to/gpt-oss-120b.gguf \
#   STREAM_BIN=/path/to/gpt-oss-120b.tstream \
#   ./scripts/run_r3_lto_pgo_ab.sh [--out-dir /tmp/r3-ab] [--skip-pgo]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="/tmp/tripi-r3-ab"
SKIP_PGO=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --skip-pgo) SKIP_PGO=1; shift ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$OUT_DIR"
PGO_DIR="${OUT_DIR}/pgo-data"
JOBS="${JOBS:-$(nproc)}"

record_artifacts() {
    local tag="$1"
    local dir="${OUT_DIR}/${tag}"
    mkdir -p "$dir"
    size "${ROOT}"/build/libtripi_v4.so.1 "${ROOT}"/build/libtripi_runtime_int.so.1 \
         "${ROOT}"/build/libtripi_engine.so.1 \
         "${ROOT}"/build/tripi-cli "${ROOT}"/build/tripi-server "${ROOT}"/build/tripi-bench \
         > "${dir}/size.txt" 2>&1 || true
    if command -v objdump >/dev/null 2>&1; then
        objdump -d --disassemble=tripi_v4_moe_step "${ROOT}/build/libtripi_v4.so.1" \
            > "${dir}/disasm_moe_step.s" 2>/dev/null || true
    fi
}

run_workload_suite() {
    local tag="$1"
    local dir="${OUT_DIR}/${tag}"
    mkdir -p "$dir"
    local cli="${ROOT}/build/tripi-cli"

    # 1. Single-stream greedy parity + throughput
    if [[ -n "${MODEL_SINGLE:-}" && -f "${MODEL_SINGLE}" ]]; then
        "$cli" -m "$MODEL_SINGLE" --threads 8 --tmax 2048 --seed 42 --temp 0 \
            -p "Write a concise proof that there are infinitely many primes." -n 64 \
            > "${dir}/single_greedy.txt" 2> "${dir}/single_greedy.err"
        # 2. Seeded stochastic parity + throughput
        "$cli" -m "$MODEL_SINGLE" --threads 8 --tmax 2048 --seed 12345 --temp 0.7 --top-p 0.9 \
            -p "Explain how an L2 cache interacts with LPDDR5 memory bandwidth." -n 64 \
            > "${dir}/single_sampled.txt" 2> "${dir}/single_sampled.err"
    fi

    # 3. Batched workload via tripi-bench (if batch target configured)
    if [[ -n "${BENCH_TARGET:-}" ]]; then
        "${ROOT}/build/tripi-bench" --target "$BENCH_TARGET" --runs 3 \
            > "${dir}/bench.json" 2> "${dir}/bench.err" || true
    fi

    # 4. NVMe streaming workload
    if [[ -n "${MODEL_STREAM:-}" && -f "${MODEL_STREAM}" && -n "${STREAM_BIN:-}" && -f "${STREAM_BIN}" ]]; then
        "$cli" -m "$MODEL_STREAM" --stream "$STREAM_BIN" --threads 8 --tmax 2048 --seed 42 --temp 0 \
            -p "Summarize the key differences between TCP and QUIC." -n 32 \
            > "${dir}/stream_greedy.txt" 2> "${dir}/stream_greedy.err"
    fi
}

build_variant() {
    local tag="$1"
    shift
    echo "=== Building variant: ${tag} ($*) ==="
    local t0 t1
    t0=$(date +%s)
    make -C "$ROOT" clean >/dev/null
    make -C "$ROOT" -j"$JOBS" "$@" build/libtripi_v4.so build/libtripi_runtime_int.so build/libtripi_engine.so build/tripi-cli build/tripi-server build/tripi-bench
    t1=$(date +%s)
    mkdir -p "${OUT_DIR}/${tag}"
    echo "build_sec=$((t1 - t0))" > "${OUT_DIR}/${tag}/build_time.txt"
    record_artifacts "$tag"
}

# 1. Baseline (non-LTO, non-PGO)
build_variant "baseline" LTO=0 PGO=
run_workload_suite "baseline"

# 2. LTO-only
build_variant "lto" LTO=1 PGO=
run_workload_suite "lto"

# 3. PGO (+ LTO)
if [[ "$SKIP_PGO" -eq 0 ]]; then
    rm -rf "$PGO_DIR" && mkdir -p "$PGO_DIR"
    build_variant "pgo-gen" LTO=1 PGO=gen PGO_DIR="$PGO_DIR"
    run_workload_suite "pgo-gen"
    build_variant "pgo-use" LTO=1 PGO=use PGO_DIR="$PGO_DIR"
    run_workload_suite "pgo-use"
fi

# 4. Exact greedy & seeded-stochastic parity checks vs baseline
echo "=== Parity checks vs baseline ==="
for variant in lto pgo-use; do
    [[ -d "${OUT_DIR}/${variant}" ]] || continue
    for f in single_greedy.txt single_sampled.txt stream_greedy.txt; do
        if [[ -f "${OUT_DIR}/baseline/${f}" && -f "${OUT_DIR}/${variant}/${f}" ]]; then
            if diff -q "${OUT_DIR}/baseline/${f}" "${OUT_DIR}/${variant}/${f}" >/dev/null; then
                echo "  [PARITY OK] ${variant}/${f}"
            else
                echo "  [PARITY DIFF] ${variant}/${f} differs from baseline!" >&2
                exit 1
            fi
        fi
    done
done

echo "R3 A/B artifacts written to ${OUT_DIR}"
