#!/bin/bash
# Host-native unit test runner for R8 Shared Runtime Services (executor, arenas, Vulkan common).
# Runs under GCC/Clang -Wall -Wextra -Werror with ASan+UBSan+LSan AND ThreadSanitizer.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CC=${CC:-gcc}
COMMON="-std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer -I$REPO/csrc"
SRCS="$REPO/tests/host/test_r8_runtime.c $REPO/csrc/tripi_executor.c $REPO/csrc/tripi_arena.c $REPO/csrc/tripi_vk_common.c"

W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-r8-unit.XXXXXX")
trap 'rm -rf "$W"' EXIT

VK_LIBS=""
if printf '#include <vulkan/vulkan.h>\nint main(void){return 0;}\n' | $CC -x c - -lvulkan -o /dev/null 2>/dev/null; then
    VK_LIBS="-lvulkan"
fi

echo "== Building R8 runtime unit test (ASan + UBSan + LSan)"
$CC $COMMON -fsanitize=address,undefined $SRCS -pthread -lm $VK_LIBS -o "$W/r8_asan"
echo "== Running r8_asan"
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" "$W/r8_asan"

echo "== Building R8 runtime unit test (ThreadSanitizer)"
$CC $COMMON -fsanitize=thread $SRCS -pthread -lm $VK_LIBS -o "$W/r8_tsan"
echo "== Running r8_tsan"
TSAN_OPTIONS="halt_on_error=1" "$W/r8_tsan"
echo "r8_runtime_unit: ALL PASS (ASan+UBSan+LSan & TSan clean)"
