#!/usr/bin/env bash
# Host-native R4a public libtripi_engine ABI, SONAME, $ORIGIN RPATH, install/uninstall,
# and external C client smoke test (normal + ASan/UBSan).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_abi_smoke.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

CC="${CC:-gcc}"
SOVERSION=1
MAP="$ROOT/csrc/exports/libtripi_engine.map"

# 1. Static contract checks: no wildcards in global:, no *_for_test in public headers/map
echo "== Checking export map and public headers for wildcards and test hooks"
if awk '/global:/,/local:/' "$MAP" | sed 's|/\*[^*]*\*/||g' | grep -q '\*'; then
    echo "FAIL: wildcard found in global section of $MAP" >&2
    exit 1
fi
if grep -q 'for_test' "$MAP" "$ROOT/csrc/tripi_engine_abi.h" "$ROOT/csrc/tripi_v2.h"; then
    echo "FAIL: test hook leaked into public ABI contract" >&2
    exit 1
fi

# 2. Build host-native libtripi_engine.so.1 with the exact production version script & RPATH
ENGINE_SRCS=(
    "$ROOT/csrc/tripi_config.c"
    "$ROOT/csrc/tripi_registry.c"
    "$ROOT/csrc/tripi_engine_c.c"
    "$ROOT/csrc/tripi_engine_abi.c"
)

build_and_test() {
    local label="$1"; shift
    local extra_flags=("$@")
    local work="$TMP/$label"
    local stage="$work/stage"
    mkdir -p "$work/obj" "$stage/usr/local/bin" "$stage/usr/local/lib" "$stage/usr/local/include/tripi"

    local objs=()
    for s in "${ENGINE_SRCS[@]}"; do
        local b="$(basename "$s" .c)"
        "$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter \
            "${extra_flags[@]}" -I"$ROOT/csrc" -c "$s" -o "$work/obj/${b}.o"
        objs+=("$work/obj/${b}.o")
    done

    # Stub only the backend/GGUF symbols not compiled into this host-native slice
    comm -23 \
        <(nm -u "${objs[@]}" | awk '/ U /{print $2}' | grep '^tripi_' | sort -u) \
        <(nm -g --defined-only "${objs[@]}" | awk 'NF==3 && $2 ~ /^[TDRB]$/{print $3}' | sort -u) \
        > "$work/undef.txt"
    {
        echo '#include <stdint.h>'
        echo 'int tripi_v2_check_abi(uint32_t *g, uint32_t *e) { if (g) *g = 0; if (e) *e = 0; return 0; }'
        echo 'void *tripi_gguf_open(const char *p) { (void)p; return (void *)0; }'
        while IFS= read -r sym; do
            [ -z "$sym" ] && continue
            [ "$sym" = "tripi_v2_check_abi" ] && continue
            [ "$sym" = "tripi_gguf_open" ] && continue
            echo "int ${sym}(void) { return -1; }"
        done < "$work/undef.txt"
    } > "$work/stubs.c"
    "$CC" -std=gnu11 -O1 -g -fPIC "${extra_flags[@]}" -c "$work/stubs.c" -o "$work/obj/stubs.o"
    objs+=("$work/obj/stubs.o")

    # Link libtripi_engine.so.1 with version script, SONAME, and $ORIGIN RPATH
    "$CC" -std=gnu11 -O1 -g "${extra_flags[@]}" -shared \
        -Wl,-soname,"libtripi_engine.so.${SOVERSION}" \
        -Wl,--version-script="$MAP" \
        -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' \
        "${objs[@]}" -ldl -lm -pthread \
        -o "$work/libtripi_engine.so.${SOVERSION}"
    ln -sf "libtripi_engine.so.${SOVERSION}" "$work/libtripi_engine.so"

    # Verify ELF SONAME, RPATH/RUNPATH, and dynamic symbol hygiene
    readelf -d "$work/libtripi_engine.so.${SOVERSION}" | grep -q "SONAME.*\[libtripi_engine.so.${SOVERSION}\]"
    readelf -d "$work/libtripi_engine.so.${SOVERSION}" | grep -q '\$ORIGIN:\$ORIGIN/../lib'
    if nm -D --defined-only "$work/libtripi_engine.so.${SOVERSION}" | grep -qE 'for_test|tripi_eng_'; then
        echo "FAIL ($label): internal or test-hook symbol leaked in libtripi_engine.so" >&2
        exit 1
    fi

    # Stage installed headers + library (exact Makefile install layout)
    install -m 0755 "$work/libtripi_engine.so.${SOVERSION}" "$stage/usr/local/lib/"
    ln -sf "libtripi_engine.so.${SOVERSION}" "$stage/usr/local/lib/libtripi_engine.so"
    install -m 0644 "$ROOT/csrc/tripi_version.h" "$ROOT/csrc/tripi_engine_abi.h" \
        "$stage/usr/local/include/tripi/"

    # Compile external C client strictly against installed headers ONLY (no -Icsrc!)
    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror "${extra_flags[@]}" \
        -I"$stage/usr/local/include/tripi" \
        "$ROOT/tests/test_abi_client.c" \
        -L"$stage/usr/local/lib" -Wl,-rpath,'$ORIGIN/../lib' -ltripi_engine \
        -o "$stage/usr/local/bin/test_abi_client"

    # Run from /tmp with LD_LIBRARY_PATH unset to prove $ORIGIN/../lib RPATH works
    echo "== [$label] running external C client smoke test from /tmp (LD_LIBRARY_PATH unset)"
    (cd /tmp && env -u LD_LIBRARY_PATH ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "$stage/usr/local/bin/test_abi_client")

    # Verify Makefile uninstall removes installed libtripi_engine + headers cleanly
    make -C "$ROOT" uninstall DESTDIR="$stage" PREFIX=/usr/local >/dev/null
    if [ -e "$stage/usr/local/lib/libtripi_engine.so" ] || \
       [ -e "$stage/usr/local/lib/libtripi_engine.so.${SOVERSION}" ] || \
       [ -e "$stage/usr/local/include/tripi/tripi_engine_abi.h" ]; then
        echo "FAIL ($label): make uninstall left libtripi_engine artifacts behind" >&2
        exit 1
    fi
}

build_and_test release
build_and_test asan -fsanitize=address,undefined -fno-omit-frame-pointer

echo "test_abi_smoke: ALL PASS"
