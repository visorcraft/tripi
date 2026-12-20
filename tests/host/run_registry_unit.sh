#!/usr/bin/env bash
# Host-native ASan+UBSan(+LSan) and TSan runner for tests/test_registry.c (R7).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_reg_unit.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

CC="${CC:-gcc}"
SRCS=(
    "$ROOT/csrc/tripi_config.c"
    "$ROOT/csrc/tripi_registry.c"
    "$ROOT/csrc/tripi_engine_c.c"
    "$ROOT/tests/test_registry.c"
)

# Generate aborting stubs for non-synthetic backend symbols referenced by tripi_engine_c.c
probe_objs=()
for s in "${SRCS[@]}"; do
    b="$(basename "$s" .c)"
    "$CC" -std=gnu11 -O1 -I"$ROOT/csrc" -DTRIPI_TEST_REGISTRY_STANDALONE -c "$s" -o "$TMP/${b}.probe.o"
    probe_objs+=("$TMP/${b}.probe.o")
done

comm -23 \
    <(nm -u "${probe_objs[@]}" | awk '/ U /{print $2}' | grep '^tripi_' | sort -u) \
    <(nm -g --defined-only "${probe_objs[@]}" | awk 'NF==3 && $2 ~ /^[TDRB]$/{print $3}' | sort -u) \
    > "$TMP/undef.txt"

{
    echo '#include <stdlib.h>'
    while IFS= read -r sym; do
        [ -z "$sym" ] && continue
        echo "void ${sym}(void) { abort(); }"
    done < "$TMP/undef.txt"
} > "$TMP/stubs.c"

run_pass() {
    local label="$1"; shift
    local bin="$TMP/test_registry_${label}"
    echo "== [$label] compiling & running test_registry_conformance"
    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter "$@" \
        -fno-omit-frame-pointer -I"$ROOT/csrc" -DTRIPI_TEST_REGISTRY_STANDALONE \
        "${SRCS[@]}" "$TMP/stubs.c" -lm -pthread -o "$bin"
    "$bin"
}

ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    run_pass asan -fsanitize=address,undefined

TSAN_OPTIONS=halt_on_error=1 \
    run_pass tsan -fsanitize=thread

echo "test_registry_unit: ALL PASS"
