#!/bin/bash
# Host-native unit test for W10 (csrc/tripi_stream_policy.c + csrc/tripi_stream.c).
# Runs under ASan + UBSan + LSan with -Wall -Wextra -Werror.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CC=${CC:-gcc}
COMMON="-std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer"

W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-stream-policy-unit.XXXXXX")
trap 'rm -rf "$W"' EXIT

echo "== Building stream policy host unit test (ASan + UBSan + LSan)"
$CC $COMMON -fsanitize=address,undefined \
    -I"$REPO/csrc" \
    "$REPO/tests/host/test_stream_policy_unit.c" \
    "$REPO/csrc/tripi_stream_policy.c" \
    "$REPO/csrc/tripi_stream.c" \
    -pthread -lm -o "$W/stream_policy_asan"

echo "== Running stream_policy_asan"
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
    "$W/stream_policy_asan"
