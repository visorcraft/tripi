#!/bin/bash
# Host-native unit test for W10 (csrc/tripi_stream_policy.c + csrc/tripi_stream.c).
# Runs under ASan + UBSan + LSan AND TSan with -Wall -Wextra -Werror,
# and also compiles/runs with -DTRIPI_HAS_LIBURING -luring when <liburing.h> is available.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CC=${CC:-gcc}
COMMON="-std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer"

W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-stream-policy-unit.XXXXXX")
trap 'rm -rf "$W"' EXIT

SRCS=(
    "$REPO/tests/host/test_stream_policy_unit.c"
    "$REPO/csrc/tripi_stream_policy.c"
    "$REPO/csrc/tripi_stream.c"
)

run_suite() {
    local tag="$1"
    local extra_cflags="$2"
    local extra_libs="$3"

    echo "== Building stream policy host unit test (${tag}, ASan + UBSan + LSan)"
    $CC $COMMON -fsanitize=address,undefined $extra_cflags \
        -I"$REPO/csrc" "${SRCS[@]}" \
        -pthread -lm $extra_libs -o "$W/stream_policy_${tag}_asan"

    echo "== Running stream_policy_${tag}_asan"
    ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
    UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
        "$W/stream_policy_${tag}_asan"

    echo "== Building stream policy host unit test (${tag}, TSan)"
    $CC $COMMON -fsanitize=thread $extra_cflags \
        -I"$REPO/csrc" "${SRCS[@]}" \
        -pthread -lm $extra_libs -o "$W/stream_policy_${tag}_tsan"

    echo "== Running stream_policy_${tag}_tsan"
    TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
        "$W/stream_policy_${tag}_tsan"
}

run_suite "pread" "" ""

if printf '#include <liburing.h>\nint main(void){return 0;}\n' | \
   $CC -x c - -luring -o "$W/chk_uring" >/dev/null 2>&1; then
    run_suite "liburing" "-DTRIPI_HAS_LIBURING" "-luring"
else
    echo "== Skipping liburing host variant (<liburing.h> / -luring unavailable)"
fi
