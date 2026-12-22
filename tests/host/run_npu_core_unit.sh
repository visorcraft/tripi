#!/bin/bash
# Host-native unit test for csrc/tripi_npu_core.c (R5 unified NPU core + W3b DAG pipelining).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CC=${CC:-gcc}
COMMON="-std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer"

W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-npu-core-unit.XXXXXX")
trap 'rm -rf "$W"' EXIT

SRCS=(
  "$REPO/csrc/tripi_npu_core.c"
  "$REPO/csrc/tripi_hash.c"
  "$HERE/test_npu_core.c"
)

echo "== $CC $COMMON -fsanitize=address,undefined (NPU core + W3b DAG host unit tests)"
$CC $COMMON -fsanitize=address,undefined -I"$REPO/csrc" "${SRCS[@]}" -pthread -lm -o "$W/test_npu_core_asan"
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" "$W/test_npu_core_asan"

echo "== $CC $COMMON -fsanitize=thread (NPU core + W3b DAG TSan check)"
$CC $COMMON -fsanitize=thread -I"$REPO/csrc" "${SRCS[@]}" -pthread -lm -o "$W/test_npu_core_tsan"
TSAN_OPTIONS="halt_on_error=1" "$W/test_npu_core_tsan"
echo "npu_core_unit_test: ALL PASS (ASan+UBSan+LSan and TSan)"
