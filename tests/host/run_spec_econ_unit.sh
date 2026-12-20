#!/bin/bash
# Host-native unit test for speculative committed-token economics (csrc/tripi_spec_econ.h).
# Runs under ASan + UBSan + LSan with -Wall -Wextra -Werror.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CC=${CC:-gcc}
COMMON="-std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer"

W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-spec-econ-unit.XXXXXX")
trap 'rm -rf "$W"' EXIT

echo "== Building spec_econ host unit test (ASan + UBSan + LSan)"
$CC $COMMON -fsanitize=address,undefined -DTRIPI_SPEC_ECON_STANDALONE \
    -I"$REPO/csrc" -I"$REPO/tests" \
    "$REPO/tests/test_spec_econ.c" \
    -lm -o "$W/spec_econ_asan"

echo "== Running spec_econ_asan"
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
    "$W/spec_econ_asan"
