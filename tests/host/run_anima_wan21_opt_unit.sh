#!/usr/bin/env bash
# Deterministic kernel parity & concurrency verification harness for
# Anima-Gem-2.9B and Wan 2.1 1.3B Tier 1/2/3 optimizations.
#
# Runs all 5 engine parts under:
#   1. Host x86_64 ASan + UBSan + LSan
#   2. Host x86_64 TSan
#   3. AArch64 Cortex-A720 (BFMMLA + I8MM + NEON) via zig cc + qemu-aarch64 (when available)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_anima_wan21_opt.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

CC="${CC:-gcc}"
SRC="$ROOT/tests/host/test_anima_wan21_opt_unit.c"
COMMON_CFLAGS="-std=gnu11 -O2 -Wall -Wextra -Werror -I$ROOT/csrc"

run_part_host() {
    local mode="$1"
    local san_flags="$2"
    local part="$3"
    shift 3
    local bin="$TMP/${mode}_${part}"
    echo "== [$mode] $part"
    $CC $COMMON_CFLAGS $san_flags -D"$part" "$SRC" "$@" -o "$bin" -lpthread -lm -ldl
    "$bin"
}

run_part_aarch64_qemu() {
    local part="$1"
    shift 1
    local bin="$TMP/a64_${part}"
    echo "== [aarch64-cortex-a720-qemu] $part"
    zig cc -target aarch64-linux-musl -mcpu=cortex_a720 -static $COMMON_CFLAGS \
        -D"$part" "$SRC" "$@" -o "$bin" -lpthread -lm
    qemu-aarch64 "$bin"
}

for mode in asan tsan; do
    if [ "$mode" = "asan" ]; then
        SAN="-fsanitize=address,undefined -fno-omit-frame-pointer"
    else
        SAN="-fsanitize=thread -fno-omit-frame-pointer"
    fi
    run_part_host "$mode" "$SAN" TEST_PART_ANIMA_DIT \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c" "$ROOT/csrc/tripi_json.c" \
        "$ROOT/csrc/tripi_anima_text.c" "$ROOT/csrc/tripi_anima_vae.c"
    run_part_host "$mode" "$SAN" TEST_PART_ANIMA_TEXT \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c" "$ROOT/csrc/tripi_json.c"
    run_part_host "$mode" "$SAN" TEST_PART_ANIMA_VAE \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c"
    run_part_host "$mode" "$SAN" TEST_PART_WAN21 \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c" \
        "$ROOT/csrc/tripi_json.c" "$ROOT/csrc/tripi_video_gen.c" \
        "$ROOT/csrc/tripi_hash.c" "$ROOT/csrc/tripi_png.c"
    run_part_host "$mode" "$SAN" TEST_PART_WAN21_VAE \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c" \
        "$ROOT/csrc/tripi_json.c" "$ROOT/csrc/tripi_video_gen.c" \
        "$ROOT/csrc/tripi_hash.c"
    run_part_host "$mode" "$SAN" TEST_PART_ANIMA_NPU \
        "$ROOT/csrc/tripi_npu_core.c" "$ROOT/csrc/tripi_hash.c"
done

if command -v zig >/dev/null 2>&1 && command -v qemu-aarch64 >/dev/null 2>&1; then
    run_part_aarch64_qemu TEST_PART_ANIMA_DIT \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c" "$ROOT/csrc/tripi_json.c" \
        "$ROOT/csrc/tripi_anima_text.c" "$ROOT/csrc/tripi_anima_vae.c"
    run_part_aarch64_qemu TEST_PART_ANIMA_TEXT \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c" "$ROOT/csrc/tripi_json.c"
    run_part_aarch64_qemu TEST_PART_ANIMA_VAE \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c"
    run_part_aarch64_qemu TEST_PART_WAN21 \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c" \
        "$ROOT/csrc/tripi_json.c" "$ROOT/csrc/tripi_video_gen.c" \
        "$ROOT/csrc/tripi_hash.c" "$ROOT/csrc/tripi_png.c"
    run_part_aarch64_qemu TEST_PART_WAN21_VAE \
        "$ROOT/csrc/tripi_executor.c" "$ROOT/csrc/tripi_safetensors.c" \
        "$ROOT/csrc/tripi_json.c" "$ROOT/csrc/tripi_video_gen.c" \
        "$ROOT/csrc/tripi_hash.c"
    cat > "$TMP/npu_core_musl_wrap.c" <<'EOF'
#define _GNU_SOURCE
#include <unistd.h>
#define posix_close tripi_npu_posix_close_compat
#include "tripi_npu_core.c"
EOF
    run_part_aarch64_qemu TEST_PART_ANIMA_NPU \
        "$TMP/npu_core_musl_wrap.c" "$ROOT/csrc/tripi_hash.c"
else
    echo "NOTE: zig or qemu-aarch64 not found; skipped AArch64 Cortex-A720 QEMU parity pass"
fi

echo "PASS: all Anima & Wan21 optimization parity suites passed!"
