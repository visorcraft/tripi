#!/bin/bash
# Host-native unit & socketpair integration test for csrc/tripi_server_http.c
# and csrc/tripi_ollama.c under ASan + UBSan + LSan.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CC=${CC:-gcc}
COMMON="-std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer"

W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-ollama-unit.XXXXXX")
trap 'rm -rf "$W"' EXIT

SRCS=(
  "$REPO/csrc/tripi_json.c"
  "$REPO/csrc/tripi_tools.c"
  "$REPO/csrc/tripi_server_http.c"
  "$REPO/csrc/tripi_ollama.c"
  "$HERE/test_ollama.c"
)

echo "== $CC $COMMON -fsanitize=address,undefined (Ollama + HTTP transport host unit tests)"
$CC $COMMON -fsanitize=address,undefined -I"$REPO/csrc" "${SRCS[@]}" -pthread -lm -o "$W/test_ollama_asan"
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" "$W/test_ollama_asan"

echo "== $CC $COMMON -fsanitize=thread (Ollama + HTTP transport TSan check)"
$CC $COMMON -fsanitize=thread -I"$REPO/csrc" "${SRCS[@]}" -pthread -lm -o "$W/test_ollama_tsan"
TSAN_OPTIONS="halt_on_error=1" "$W/test_ollama_tsan"
echo "ollama_unit_test: ALL PASS (ASan+UBSan+LSan and TSan)"
