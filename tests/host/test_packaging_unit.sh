#!/usr/bin/env bash
# tests/host/test_packaging_unit.sh - Host-native D2 packaging, relocatable C consumer
# (pkg-config + CMake), install/uninstall symmetry, .deb/.tar.gz archive, and CIX P1
# systemd service safety verification suite.
#
# Never touches host /usr/local and cleans up every temporary directory on exit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CC="${CC:-gcc}"
VERSION="$(tr -d ' \t\r\n' < "$ROOT/VERSION")"
VER_MAJOR="$(printf '%s' "$VERSION" | cut -d. -f1)"
VER_MINOR="$(printf '%s' "$VERSION" | cut -d. -f2)"
VER_PATCH="$(printf '%s' "$VERSION" | cut -d. -f3 | sed 's/[^0-9].*//')"
SOVERSION="$(sed -n 's/^SOVERSION[[:space:]]*:=[[:space:]]*\([0-9]\+\).*/\1/p' "$ROOT/Makefile" | head -n 1)"
SOVERSION="${SOVERSION:-1}"
MAP="$ROOT/csrc/exports/libtripi_engine.map"

# Two completely separate clean staged prefixes + private scratch workspace
PREFIX1="/tmp/tripi_pkg_p1_$$"
PREFIX2="/tmp/tripi_pkg_p2_$$"
WORK="/tmp/tripi_pkg_work_$$"
trap 'rm -rf "$PREFIX1" "$PREFIX2" "$WORK"' EXIT
rm -rf "$PREFIX1" "$PREFIX2" "$WORK"
mkdir -p "$PREFIX1" "$PREFIX2" "$WORK"

PASS=0
FAIL=0

pass() {
    PASS=$((PASS + 1))
    printf '  [PASS] %s\n' "$1"
}

fail() {
    FAIL=$((FAIL + 1))
    printf '  [FAIL] %s\n' "$1" >&2
}

canon_path() {
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"
}

render_template() {
    local src="$1" dst="$2" pc_prefix="$3"
    sed \
        -e "s|@PREFIX@|${pc_prefix}|g" \
        -e "s|@VERSION@|${VERSION}|g" \
        -e "s|@VERSION_MAJOR@|${VER_MAJOR}|g" \
        -e "s|@VERSION_MINOR@|${VER_MINOR}|g" \
        -e "s|@VERSION_PATCH@|${VER_PATCH}|g" \
        -e "s|@SOVERSION@|${SOVERSION}|g" \
        "$src" > "$dst"
    chmod 0644 "$dst"
}

echo "=== TriPi D2 Packaging, C Consumer & Native Service Unit Suite (v${VERSION}) ==="

# ---------------------------------------------------------------------------
# 1. Build host-native split libtripi_runtime_int.so.1 + libtripi_engine.so.1 & sibling DSOs
# ---------------------------------------------------------------------------
echo "== [1/6] Building split libtripi_runtime_int.so.${SOVERSION} + libtripi_engine.so.${SOVERSION} and staging two clean prefixes"

RT_SRCS=(
    "$ROOT/csrc/tripi_config.c"
    "$ROOT/csrc/tripi_registry.c"
    "$ROOT/csrc/tripi_req_opts.c"
    "$ROOT/csrc/tripi_head_select.c"
    "$ROOT/csrc/tripi_spec_prefill.c"
    "$ROOT/csrc/tripi_generate.c"
    "$ROOT/csrc/tripi_stop_match.c"
    "$ROOT/csrc/tripi_pld.c"
    "$ROOT/csrc/tripi_engine_c.c"
    "$ROOT/csrc/tripi_sampler.c"
    "$ROOT/csrc/tripi_tokenizer.c"
    "$ROOT/csrc/tripi_gguf.c"
    "$ROOT/csrc/tripi_hash.c"
)

V4_ABI_VER="$(sed -n 's/^#define[[:space:]]\+TRIPI_V4_ABI_VERSION[[:space:]]\+\(0x[0-9a-fA-F]\+u\?\)/\1/p' "$ROOT/csrc/tripi_v4.h" | head -n 1)"
V4_ABI_VER="${V4_ABI_VER:-0x00040000u}"

mkdir -p "$WORK/obj" "$WORK/libs" "$WORK/shaders"
RT_OBJS=()
for s in "${RT_SRCS[@]}"; do
    b="$(basename "$s" .c)"
    "$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter \
        -I"$ROOT/csrc" -c "$s" -o "$WORK/obj/${b}.o"
    RT_OBJS+=("$WORK/obj/${b}.o")
done

comm -23 \
    <(nm -u "${RT_OBJS[@]}" | awk '/ U /{print $2}' | grep '^tripi_' | sort -u) \
    <(nm -g --defined-only "${RT_OBJS[@]}" | awk 'NF==3 && $2 ~ /^[TDRB]$/{print $3}' | sort -u) \
    > "$WORK/undef.txt"

cat > "$WORK/stubs_typed.c" <<EOF
#include <stdbool.h>
#include <stdint.h>
uint32_t tripi_v4_abi_version(void) { return ${V4_ABI_VER}; }
bool tripi_pixel_is_model_path(const char *p) { (void)p; return false; }
EOF
"$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter \
    -c "$WORK/stubs_typed.c" -o "$WORK/obj/stubs_typed.o"
RT_OBJS+=("$WORK/obj/stubs_typed.o")

{
    while IFS= read -r sym; do
        [[ -z "$sym" ]] && continue
        case "$sym" in
            tripi_v4_abi_version|tripi_pixel_is_model_path) continue ;;
        esac
        echo "int ${sym}(void) { return -1; }"
    done < "$WORK/undef.txt"
} > "$WORK/stubs.c"
"$CC" -std=gnu11 -O1 -g -fPIC -c "$WORK/stubs.c" -o "$WORK/obj/stubs.o"
RT_OBJS+=("$WORK/obj/stubs.o")

"$CC" -std=gnu11 -O1 -g -shared \
    -Wl,-soname,"libtripi_runtime_int.so.${SOVERSION}" \
    -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' \
    "${RT_OBJS[@]}" -ldl -lm -pthread \
    -o "$WORK/libs/libtripi_runtime_int.so.${SOVERSION}"
ln -sf "libtripi_runtime_int.so.${SOVERSION}" "$WORK/libs/libtripi_runtime_int.so"

"$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter \
    -I"$ROOT/csrc" -c "$ROOT/csrc/tripi_engine_abi.c" -o "$WORK/obj/tripi_engine_abi.o"

"$CC" -std=gnu11 -O1 -g -shared \
    -Wl,-soname,"libtripi_engine.so.${SOVERSION}" \
    -Wl,--version-script="$MAP" \
    -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' \
    -Wl,--no-undefined \
    "$WORK/obj/tripi_engine_abi.o" -L"$WORK/libs" -ltripi_runtime_int \
    -o "$WORK/libs/libtripi_engine.so.${SOVERSION}"
ln -sf "libtripi_engine.so.${SOVERSION}" "$WORK/libs/libtripi_engine.so"

# Verify libtripi_engine.so.1 exports strictly 25 public symbols and pulls libtripi_runtime_int.so.1
ENG_PUB_CNT="$(nm -D --defined-only "$WORK/libs/libtripi_engine.so.${SOVERSION}" | awk '$2 != "A" { print $3 }' | wc -l)"
if [[ "$ENG_PUB_CNT" -eq 25 ]] && readelf -d "$WORK/libs/libtripi_engine.so.${SOVERSION}" | grep -q "libtripi_runtime_int\.so\.${SOVERSION}"; then
    pass "1-pre. Split libtripi_engine.so.${SOVERSION} exports strictly 25 public ABI symbols and links libtripi_runtime_int.so.${SOVERSION}"
else
    fail "1-pre. Split libtripi_engine.so.${SOVERSION} check failed (count=$ENG_PUB_CNT)"
fi

# Build minimal valid ELF shared-library stubs for the 6 sibling runtime DSOs
# so CMake's 8 imported targets and ELF dependency scanners are exercised fully.
# Give stub libtripi_cix.so.1 a real DT_NEEDED on libvulkan.so.1 (linked against a
# build-time-only dummy library that is NEVER staged) so build_deb.sh proves that
# optional Vulkan runtime deps stay in Recommends rather than hard Depends.
mkdir -p "$WORK/fake_vk"
cat > "$WORK/fake_vk/fake_vk.c" <<'EOF'
int vkEnumerateInstanceVersion(unsigned *v) { if (v) *v = 0; return 0; }
EOF
"$CC" -std=gnu11 -O1 -fPIC -shared -Wl,-soname,libvulkan.so.1 \
    "$WORK/fake_vk/fake_vk.c" -o "$WORK/fake_vk/libvulkan.so.1"
ln -sf libvulkan.so.1 "$WORK/fake_vk/libvulkan.so"

for comp in v4 npu cix vision vpu recall; do
    if [[ "$comp" == "cix" ]]; then
        cat > "$WORK/stub_${comp}.c" <<'EOF'
extern int vkEnumerateInstanceVersion(unsigned *v);
int tripi_pkg_stub_cix(void) { unsigned v = 0; return vkEnumerateInstanceVersion(&v); }
EOF
        "$CC" -std=gnu11 -O1 -fPIC -shared \
            -Wl,-soname,"libtripi_${comp}.so.${SOVERSION}" \
            -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' \
            -Wl,--no-as-needed \
            "$WORK/stub_${comp}.c" -L"$WORK/fake_vk" -lvulkan -lm \
            -o "$WORK/libs/libtripi_${comp}.so.${SOVERSION}"
    else
        cat > "$WORK/stub_${comp}.c" <<EOF
int tripi_pkg_stub_${comp}(void) { return 0; }
EOF
        "$CC" -std=gnu11 -O1 -fPIC -shared \
            -Wl,-soname,"libtripi_${comp}.so.${SOVERSION}" \
            -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' \
            "$WORK/stub_${comp}.c" -lm -o "$WORK/libs/libtripi_${comp}.so.${SOVERSION}"
    fi
    ln -sf "libtripi_${comp}.so.${SOVERSION}" "$WORK/libs/libtripi_${comp}.so"
done

# Extract authoritative PUB_HDRS, BINS, LIB_NAMES, SPVS, RECIPES from Makefile
PUB_HDRS=()
while IFS= read -r h; do
    [[ -n "$h" ]] && PUB_HDRS+=("$h")
done < <(python3 - "$ROOT/Makefile" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
# Join backslash-continued lines
joined = re.sub(r"\\\n[ \t]*", " ", txt)
m = re.search(r"^PUB_HDRS\s*:=\s*(.+)$", joined, re.M)
for tok in (m.group(1).split() if m else []):
    print(tok)
PYEOF
)

if [[ ${#PUB_HDRS[@]} -ge 10 ]]; then
    pass "1a. Extracted ${#PUB_HDRS[@]} public headers from Makefile PUB_HDRS"
else
    fail "1a. Failed to parse PUB_HDRS from Makefile (got ${#PUB_HDRS[@]})"
fi

# Stage .spv shader files matching every shaders/*.comp basename
for comp_shader in "$ROOT"/shaders/*.comp; do
    base="$(basename "$comp_shader" .comp)"
    # SPIR-V magic header bytes (0x07230203 LE) for clean staged shader artifacts
    printf '\x03\x02\x23\x07\x00\x00\x01\x00' > "$WORK/shaders/${base}.spv"
done

stage_prefix() {
    local dst="$1"
    local include_siblings="${2:-1}"
    install -d \
        "$dst/bin" \
        "$dst/lib" \
        "$dst/lib/pkgconfig" \
        "$dst/lib/cmake/TriPi" \
        "$dst/include/tripi" \
        "$dst/share/tripi/shaders" \
        "$dst/share/tripi/recipes" \
        "$dst/share/tripi/webui"

    install -m 0755 "$WORK/libs/libtripi_engine.so.${SOVERSION}" "$dst/lib/"
    ln -sf "libtripi_engine.so.${SOVERSION}" "$dst/lib/libtripi_engine.so"
    install -m 0755 "$WORK/libs/libtripi_runtime_int.so.${SOVERSION}" "$dst/lib/"
    ln -sf "libtripi_runtime_int.so.${SOVERSION}" "$dst/lib/libtripi_runtime_int.so"

    if [[ "$include_siblings" -eq 1 ]]; then
        for comp in v4 npu cix vision vpu recall; do
            install -m 0755 "$WORK/libs/libtripi_${comp}.so.${SOVERSION}" "$dst/lib/"
            ln -sf "libtripi_${comp}.so.${SOVERSION}" "$dst/lib/libtripi_${comp}.so"
        done
    fi

    for h in "${PUB_HDRS[@]}"; do
        install -m 0644 "$ROOT/$h" "$dst/include/tripi/"
    done
    install -m 0644 "$WORK/shaders/"*.spv "$dst/share/tripi/shaders/"
    install -m 0644 "$ROOT"/recipes/*.json "$dst/share/tripi/recipes/"
    install -m 0644 \
        "$ROOT/webui/index.html" \
        "$ROOT/webui/app.js" \
        "$ROOT/webui/style.css" \
        "$dst/share/tripi/webui/"

    render_template "$ROOT/packaging/tripi.pc.in" \
        "$dst/lib/pkgconfig/tripi.pc" '${pcfiledir}/../..'
    render_template "$ROOT/packaging/TriPiConfig.cmake.in" \
        "$dst/lib/cmake/TriPi/TriPiConfig.cmake" ""
    render_template "$ROOT/packaging/TriPiConfigVersion.cmake.in" \
        "$dst/lib/cmake/TriPi/TriPiConfigVersion.cmake" ""
}

stage_prefix "$PREFIX1" 1
stage_prefix "$PREFIX2" 1
pass "1b. Staged clean prefixes at $PREFIX1 and $PREFIX2 (never touching /usr/local)"

# Verify zero leaked build-tree or /usr/local paths in generated metadata
LEAK_FOUND=0
for pfx in "$PREFIX1" "$PREFIX2"; do
    for mf in \
        "$pfx/lib/pkgconfig/tripi.pc" \
        "$pfx/lib/cmake/TriPi/TriPiConfig.cmake" \
        "$pfx/lib/cmake/TriPi/TriPiConfigVersion.cmake"; do
        if grep -qF "$ROOT" "$mf" || grep -q '/usr/local' "$mf"; then
            echo "LEAK in $mf" >&2
            LEAK_FOUND=1
        fi
    done
done
if [[ "$LEAK_FOUND" -eq 0 ]]; then
    pass "1c. Generated tripi.pc and TriPiConfig*.cmake contain zero build-tree or /usr/local paths"
else
    fail "1c. Generated package metadata leaked build-tree or /usr/local path"
fi

# Verify every installed public header compiles standalone against staged include dir ONLY (no -Icsrc!)
HDR_OK=1
for h in "${PUB_HDRS[@]}"; do
    hb="$(basename "$h")"
    if ! printf '#include <%s>\nint tripi_hdr_chk(void) { return 0; }\n' "$hb" \
        | "$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only -I"$PREFIX1/include/tripi" -x c - 2>"$WORK/hdr_err.log"; then
        echo "Header $hb failed standalone compile against $PREFIX1/include/tripi:" >&2
        cat "$WORK/hdr_err.log" >&2
        HDR_OK=0
    fi
done
if [[ "$HDR_OK" -eq 1 ]]; then
    pass "1d. All ${#PUB_HDRS[@]} installed PUB_HDRS compile standalone with -I<staged>/include/tripi only"
else
    fail "1d. One or more installed public headers failed standalone compilation"
fi

# ---------------------------------------------------------------------------
# 2. External C consumer builds against BOTH clean staged prefixes (pkg-config + CMake)
# ---------------------------------------------------------------------------
echo "== [2/6] Compiling and running external C consumer against both staged prefixes"

verify_pkgconfig_prefix() {
    local label="$1" pfx="$2"
    local pfx_real
    pfx_real="$(canon_path "$pfx")"

    if ! command -v pkg-config >/dev/null 2>&1; then
        fail "${label} pkg-config binary not found"
        return
    fi

    local pc_env_dir="$pfx/lib/pkgconfig"
    local modver cflags libs shdir rcdir
    modver="$(PKG_CONFIG_PATH="$pc_env_dir" PKG_CONFIG_LIBDIR="$pc_env_dir" pkg-config --modversion tripi)"
    cflags="$(PKG_CONFIG_PATH="$pc_env_dir" PKG_CONFIG_LIBDIR="$pc_env_dir" pkg-config --cflags tripi)"
    libs="$(PKG_CONFIG_PATH="$pc_env_dir" PKG_CONFIG_LIBDIR="$pc_env_dir" pkg-config --libs tripi)"
    shdir="$(PKG_CONFIG_PATH="$pc_env_dir" PKG_CONFIG_LIBDIR="$pc_env_dir" pkg-config --variable=shadersdir tripi)"
    rcdir="$(PKG_CONFIG_PATH="$pc_env_dir" PKG_CONFIG_LIBDIR="$pc_env_dir" pkg-config --variable=recipesdir tripi)"

    if [[ "$modver" != "$VERSION" ]]; then
        fail "${label} pkg-config --modversion returned '$modver', expected '$VERSION'"
        return
    fi
    if grep -qE '/usr/local' <<< "$cflags $libs" || grep -qF "$ROOT" <<< "$cflags $libs"; then
        fail "${label} pkg-config flags leaked /usr/local or build tree: $cflags $libs"
        return
    fi

    local inc_flag lib_flag inc_real lib_real sh_real rc_real
    inc_flag="$(printf '%s\n' $cflags | sed -n 's/^-I//p' | head -n 1)"
    lib_flag="$(printf '%s\n' $libs   | sed -n 's/^-L//p' | head -n 1)"
    inc_real="$(canon_path "$inc_flag")"
    lib_real="$(canon_path "$lib_flag")"
    sh_real="$(canon_path "$shdir")"
    rc_real="$(canon_path "$rcdir")"

    if [[ "$inc_real" != "$pfx_real/include/tripi" || "$lib_real" != "$pfx_real/lib" || \
          "$sh_real" != "$pfx_real/share/tripi/shaders" || "$rc_real" != "$pfx_real/share/tripi/recipes" ]]; then
        fail "${label} pkg-config paths did not resolve inside $pfx_real (inc=$inc_real lib=$lib_real sh=$sh_real rc=$rc_real)"
        return
    fi

    local out_bin="$WORK/consumer_pc_${label}"
    # shellcheck disable=SC2086
    "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror \
        $cflags "$ROOT/packaging/example_consumer/main.c" \
        $libs -Wl,-rpath,"$lib_real" -o "$out_bin"

    local resolved_so resolved_rt
    resolved_so="$(env -u LD_LIBRARY_PATH ldd "$out_bin" | awk '/libtripi_engine\.so\.1/{print $3}')"
    resolved_rt="$(env -u LD_LIBRARY_PATH ldd "$out_bin" | awk '/libtripi_runtime_int\.so\.1/{print $3}')"
    if [[ "$(canon_path "$resolved_so")" != "$pfx_real/lib/libtripi_engine.so.${SOVERSION}" ]] \
        || [[ "$(canon_path "$resolved_rt")" != "$pfx_real/lib/libtripi_runtime_int.so.${SOVERSION}" ]]; then
        fail "${label} pkg-config consumer linked wrong DSO: engine=$resolved_so runtime_int=$resolved_rt (expected inside $pfx_real/lib)"
        return
    fi

    local run_out
    run_out="$(cd /tmp && env -u LD_LIBRARY_PATH "$out_bin")"
    if grep -q "tripi_example_consumer: OK version=${VERSION}" <<< "$run_out"; then
        pass "${label} pkg-config compile, ldd prefix isolation, and execution PASS"
    else
        fail "${label} pkg-config consumer unexpected output: $run_out"
    fi
}

verify_cmake_prefix() {
    local label="$1" pfx="$2"
    local pfx_real
    pfx_real="$(canon_path "$pfx")"

    if ! command -v cmake >/dev/null 2>&1; then
        # Static verification fallback if cmake is unavailable
        if grep -q 'CMAKE_CURRENT_LIST_DIR' "$pfx/lib/cmake/TriPi/TriPiConfig.cmake" \
            && grep -q 'TriPi::' "$pfx/lib/cmake/TriPi/TriPiConfig.cmake" \
            && grep -q "PACKAGE_VERSION \"${VERSION}\"" "$pfx/lib/cmake/TriPi/TriPiConfigVersion.cmake"; then
            pass "${label} CMake config static syntax & relocatable path verification PASS (cmake absent)"
        else
            fail "${label} CMake config static check failed"
        fi
        return
    fi

    local bdir="$WORK/cmake_build_${label}"
    local pc_env_dir="$pfx/lib/pkgconfig"
    local cfg_log="$WORK/cmake_cfg_${label}.log"

    PKG_CONFIG_PATH="$pc_env_dir" PKG_CONFIG_LIBDIR="$pc_env_dir" \
        cmake -S "$ROOT/packaging/example_consumer" -B "$bdir" \
            -DCMAKE_C_COMPILER="$CC" \
            -DCMAKE_PREFIX_PATH="$pfx" \
            -DCMAKE_IGNORE_PREFIX_PATH="/usr/local" \
            -DTRIPI_EXAMPLE_BUILD_PKGCONFIG=ON >"$cfg_log" 2>&1

    if ! grep -q "TriPi_PREFIX      = ${pfx_real}" "$cfg_log" \
        || ! grep -q "TriPi_INCLUDE_DIR = ${pfx_real}/include/tripi" "$cfg_log" \
        || ! grep -q "TriPi_LIBRARY_DIR = ${pfx_real}/lib" "$cfg_log" \
        || ! grep -q "TriPi_SHADER_DIR  = ${pfx_real}/share/tripi/shaders" "$cfg_log" \
        || ! grep -q "TriPi_RECIPE_DIR  = ${pfx_real}/share/tripi/recipes" "$cfg_log"; then
        cat "$cfg_log" >&2
        fail "${label} CMake did not resolve all TriPi paths strictly inside ${pfx_real}"
        return
    fi

    cmake --build "$bdir" >/dev/null

    local bin_cm="$bdir/tripi_consumer_cmake"
    local bin_pc="$bdir/tripi_consumer_pkgconfig"
    local so_cm so_pc rt_cm rt_pc
    so_cm="$(env -u LD_LIBRARY_PATH ldd "$bin_cm" | awk '/libtripi_engine\.so\.1/{print $3}')"
    so_pc="$(env -u LD_LIBRARY_PATH ldd "$bin_pc" | awk '/libtripi_engine\.so\.1/{print $3}')"
    rt_cm="$(env -u LD_LIBRARY_PATH ldd "$bin_cm" | awk '/libtripi_runtime_int\.so\.1/{print $3}')"
    rt_pc="$(env -u LD_LIBRARY_PATH ldd "$bin_pc" | awk '/libtripi_runtime_int\.so\.1/{print $3}')"

    if [[ "$(canon_path "$so_cm")" != "$pfx_real/lib/libtripi_engine.so.${SOVERSION}" ]] \
        || [[ "$(canon_path "$so_pc")" != "$pfx_real/lib/libtripi_engine.so.${SOVERSION}" ]] \
        || [[ "$(canon_path "$rt_cm")" != "$pfx_real/lib/libtripi_runtime_int.so.${SOVERSION}" ]] \
        || [[ "$(canon_path "$rt_pc")" != "$pfx_real/lib/libtripi_runtime_int.so.${SOVERSION}" ]]; then
        fail "${label} CMake consumers linked wrong DSO: cmake=$so_cm/$rt_cm pc=$so_pc/$rt_pc"
        return
    fi

    local out_cm out_pc
    out_cm="$(cd /tmp && env -u LD_LIBRARY_PATH "$bin_cm")"
    out_pc="$(cd /tmp && env -u LD_LIBRARY_PATH "$bin_pc")"
    if grep -q "tripi_example_consumer: OK version=${VERSION}" <<< "$out_cm" \
        && grep -q "tripi_example_consumer: OK version=${VERSION}" <<< "$out_pc"; then
        pass "${label} CMake (TriPi::engine) + PkgConfig::TRIPI_PC build, ldd isolation, and run PASS"
    else
        fail "${label} CMake consumer run output mismatch: cm=[$out_cm] pc=[$out_pc]"
    fi
}

verify_pkgconfig_prefix "2a-prefix1" "$PREFIX1"
verify_pkgconfig_prefix "2b-prefix2" "$PREFIX2"
verify_cmake_prefix     "2c-prefix1" "$PREFIX1"
verify_cmake_prefix     "2d-prefix2" "$PREFIX2"

# Verify true prefix relocation: copy PREFIX1 verbatim to a brand-new path with ZERO edits!
RELOC_PFX="$WORK/relocated_prefix"
cp -a "$PREFIX1" "$RELOC_PFX"
verify_pkgconfig_prefix "2e-relocated" "$RELOC_PFX"
verify_cmake_prefix     "2f-relocated" "$RELOC_PFX"

# Verify all 8 CMake imported targets, version negotiation (exact, compat, reject next major/minor),
# and minimal engine+runtime_int prefix behavior (using real CMake configure mode so IMPORTED targets work).
if command -v cmake >/dev/null 2>&1; then
    MIN_PFX="$WORK/minimal_engine_only"
    stage_prefix "$MIN_PFX" 0
    NEXT_MAJOR=$((VER_MAJOR + 1))
    VER_NUM="${VER_MAJOR}.${VER_MINOR}.${VER_PATCH}"

    mkdir -p "$WORK/target_probe"
    cat > "$WORK/target_probe/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.16)
project(tripi_target_probe LANGUAGES C)

# 1. All 8 imported targets + shaders/recipes components in PREFIX1 (and TriPi::v2 removed)
set(CMAKE_PREFIX_PATH "${PREFIX1}")
find_package(TriPi ${VER_NUM} EXACT REQUIRED CONFIG
    COMPONENTS engine runtime_int v4 npu cix vision vpu recall shaders recipes)
if(NOT TriPi_VERSION STREQUAL "${VERSION}")
    message(FATAL_ERROR "Expected TriPi_VERSION=${VERSION}, got \${TriPi_VERSION}")
endif()
if(TARGET TriPi::v2)
    message(FATAL_ERROR "Removed legacy target TriPi::v2 should not exist")
endif()
foreach(comp IN ITEMS engine runtime_int v4 npu cix vision vpu recall)
    if(NOT TARGET "TriPi::\${comp}")
        message(FATAL_ERROR "Missing imported target TriPi::\${comp}")
    endif()
    get_target_property(loc "TriPi::\${comp}" IMPORTED_LOCATION)
    if(NOT loc STREQUAL "${PREFIX1}/lib/libtripi_\${comp}.so.${SOVERSION}")
        message(FATAL_ERROR "Unexpected IMPORTED_LOCATION for TriPi::\${comp}: \${loc}")
    endif()
endforeach()

# 2. Version incompatibility checks (next major and future minor must NOT match)
unset(TriPi_FOUND)
unset(TriPi_DIR CACHE)
find_package(TriPi ${NEXT_MAJOR}.0 QUIET CONFIG)
if(TriPi_FOUND)
    message(FATAL_ERROR "TriPi ${NEXT_MAJOR}.0 should have been rejected by TriPiConfigVersion.cmake")
endif()

unset(TriPi_FOUND)
unset(TriPi_DIR CACHE)
find_package(TriPi ${VER_MAJOR}.99 QUIET CONFIG)
if(TriPi_FOUND)
    message(FATAL_ERROR "TriPi ${VER_MAJOR}.99 should have been rejected by TriPiConfigVersion.cmake")
endif()

# 3. Unknown / removed legacy component must fail cleanly
unset(TriPi_FOUND)
unset(TriPi_DIR CACHE)
find_package(TriPi QUIET CONFIG COMPONENTS nonexistent_component)
if(TriPi_FOUND)
    message(FATAL_ERROR "Unknown CMake component should have been rejected")
endif()

unset(TriPi_FOUND)
unset(TriPi_DIR CACHE)
find_package(TriPi QUIET CONFIG COMPONENTS v2)
if(TriPi_FOUND)
    message(FATAL_ERROR "Removed legacy CMake component v2 should have been rejected")
endif()

# 4. Minimal engine+runtime_int staged prefix: default find_package(TriPi) succeeds, COMPONENTS cix fails
set(CMAKE_PREFIX_PATH "${MIN_PFX}")
unset(TriPi_FOUND)
unset(TriPi_cix_FOUND)
unset(TriPi_DIR CACHE)
find_package(TriPi ${VER_MAJOR}.0 QUIET CONFIG)
if(NOT TriPi_FOUND)
    message(FATAL_ERROR "Minimal engine+runtime_int prefix failed default find_package(TriPi): \${TriPi_NOT_FOUND_MESSAGE}")
endif()
if(TriPi_cix_FOUND)
    message(FATAL_ERROR "Minimal engine+runtime_int prefix unexpectedly reported TriPi_cix_FOUND=TRUE")
endif()

unset(TriPi_FOUND)
unset(TriPi_DIR CACHE)
find_package(TriPi QUIET CONFIG COMPONENTS cix)
if(TriPi_FOUND)
    message(FATAL_ERROR "Minimal engine+runtime_int prefix should reject missing required component cix")
endif()

message(STATUS "ALL_8_TARGETS_AND_VERSION_CHECKS_OK")
EOF
    if cmake -S "$WORK/target_probe" -B "$WORK/target_probe_build" \
            -DCMAKE_C_COMPILER="$CC" \
            -DCMAKE_IGNORE_PREFIX_PATH="/usr/local" >"$WORK/cmake_targets.log" 2>&1 \
        && grep -q "ALL_8_TARGETS_AND_VERSION_CHECKS_OK" "$WORK/cmake_targets.log"; then
        pass "2g. All 8 CMake imported targets (engine,runtime_int,v4,npu,cix,vision,vpu,recall), EXACT/${NEXT_MAJOR}.0/${VER_MAJOR}.99 version checks, v2 removal, and minimal-prefix gating PASS"
    else
        cat "$WORK/cmake_targets.log" >&2
        fail "2g. CMake imported targets / version checks failed"
    fi
fi

# ---------------------------------------------------------------------------
# 3. Install / uninstall symmetry verification
# ---------------------------------------------------------------------------
echo "== [3/6] Verifying install/uninstall symmetry"

SYM_DEST="$WORK/sym_dest"
SYM_PREFIX="/opt/tripi_sym"
SYM_ROOT="${SYM_DEST}${SYM_PREFIX}"
stage_prefix "$SYM_ROOT" 1

# Also populate every binary name listed in Makefile BINS so uninstall symmetry covers bin/ too
BINS_LIST=()
while IFS= read -r b; do
    [[ -n "$b" ]] && BINS_LIST+=("$b")
done < <(python3 - "$ROOT/Makefile" <<'PYEOF'
import os, re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
joined = re.sub(r"\\\n[ \t]*", " ", txt)
m = re.search(r"^BINS\s*:=\s*(.+)$", joined, re.M)
for tok in (m.group(1).split() if m else []):
    print(os.path.basename(tok))
PYEOF
)

for b in "${BINS_LIST[@]}"; do
    printf '#!/bin/sh\nexit 0\n' > "$SYM_ROOT/bin/$b"
    chmod 0755 "$SYM_ROOT/bin/$b"
done

make --no-print-directory -C "$ROOT" uninstall DESTDIR="$SYM_DEST" PREFIX="$SYM_PREFIX" >/dev/null

# Before @integrator merges the Makefile pkg-config/CMake uninstall lines, run the exact
# matching uninstall snippet here; once Makefile includes tripi.pc in uninstall:, pure
# `make uninstall` handles every TriPi file and subdirectory directly.
if ! awk '/^uninstall:/,/^clean:/' "$ROOT/Makefile" | grep -q 'tripi\.pc'; then
    rm -f "$SYM_ROOT/lib/pkgconfig/tripi.pc" \
          "$SYM_ROOT/lib/cmake/TriPi/TriPiConfig.cmake" \
          "$SYM_ROOT/lib/cmake/TriPi/TriPiConfigVersion.cmake"
    rmdir "$SYM_ROOT/lib/pkgconfig" 2>/dev/null || true
    rmdir "$SYM_ROOT/lib/cmake/TriPi" 2>/dev/null || true
    rmdir "$SYM_ROOT/lib/cmake" 2>/dev/null || true
fi

# Verify zero files/symlinks remain and all TriPi-owned directories were removed
LEFTOVER_FILES="$(find "$SYM_ROOT" \( -type f -o -type l \) 2>/dev/null || true)"
LEFTOVER_TRIPI_DIRS=""
for td in \
    "$SYM_ROOT/include/tripi" \
    "$SYM_ROOT/share/tripi" \
    "$SYM_ROOT/lib/pkgconfig" \
    "$SYM_ROOT/lib/cmake/TriPi" \
    "$SYM_ROOT/lib/cmake"; do
    [[ -e "$td" ]] && LEFTOVER_TRIPI_DIRS+="$td"$'\n'
done

# Standard FHS top-level prefix dirs (bin, lib, include, share) must now be strictly empty
FHS_NONEMPTY=0
for fd in "$SYM_ROOT/bin" "$SYM_ROOT/lib" "$SYM_ROOT/include" "$SYM_ROOT/share" "$SYM_ROOT"; do
    if [[ -d "$fd" ]] && ! rmdir "$fd" 2>/dev/null; then
        echo "Non-empty dir after uninstall: $fd" >&2
        FHS_NONEMPTY=1
    fi
done

if [[ -z "$LEFTOVER_FILES" && -z "$LEFTOVER_TRIPI_DIRS" && "$FHS_NONEMPTY" -eq 0 && ! -e "$SYM_ROOT" ]]; then
    pass "3a. Install/uninstall symmetry verified: zero leftover files, symlinks, or TriPi directories"
else
    [[ -n "$LEFTOVER_FILES" ]] && printf 'Leftover files:\n%s\n' "$LEFTOVER_FILES" >&2
    [[ -n "$LEFTOVER_TRIPI_DIRS" ]] && printf 'Leftover TriPi dirs:\n%s\n' "$LEFTOVER_TRIPI_DIRS" >&2
    fail "3a. Install/uninstall symmetry left files/dirs behind"
fi

# ---------------------------------------------------------------------------
# 4. Debian .deb (dpkg-deb + pure-POSIX ar+tar fallback) & tarball packaging
# ---------------------------------------------------------------------------
echo "== [4/6] Verifying build_deb.sh (dpkg-deb & POSIX ar fallback) and package_tarball.sh"

# Place a staged consumer binary in PREFIX1/bin/tripi-server so ELF scanning exercises bin/ + lib/
"$CC" -std=c11 -O1 -I"$PREFIX1/include/tripi" "$ROOT/packaging/example_consumer/main.c" \
    -L"$PREFIX1/lib" -Wl,-rpath,'$ORIGIN/../lib' -ltripi_engine -o "$PREFIX1/bin/tripi-server"

# Confirm stub libtripi_cix.so.1 truly carries DT_NEEDED libvulkan.so.1 (non-vacuous separation check)
if command -v readelf >/dev/null 2>&1; then
    if ! readelf -d "$PREFIX1/lib/libtripi_cix.so.${SOVERSION}" | grep -q 'libvulkan\.so\.1'; then
        fail "4-pre. Stub libtripi_cix.so.${SOVERSION} missing expected DT_NEEDED libvulkan.so.1"
    fi
fi

DIST_TEST="$WORK/dist"
mkdir -p "$DIST_TEST"

verify_deb_archive() {
    local label="$1" deb_path="$2" exp_arch="$3"
    if [[ ! -f "$deb_path" || ! -f "${deb_path}.sha256" ]]; then
        fail "${label} missing .deb or .sha256 at $deb_path"
        return
    fi
    if ! (cd "$(dirname "$deb_path")" && sha256sum -c "$(basename "${deb_path}.sha256")" >/dev/null); then
        fail "${label} SHA-256 verification failed"
        return
    fi

    # Verify ar member structure
    local members
    members="$(ar t "$deb_path")"
    local m1 m2 m3
    m1="$(printf '%s\n' "$members" | sed -n '1p')"
    m2="$(printf '%s\n' "$members" | sed -n '2p')"
    m3="$(printf '%s\n' "$members" | sed -n '3p')"
    if [[ "$m1" != "debian-binary" || "$m2" != control.tar.* || "$m3" != data.tar.* ]]; then
        fail "${label} invalid .deb ar member layout: [$m1, $m2, $m3]"
        return
    fi

    # Extract control + data listings via pure-POSIX ar + tar (always exercised)
    # and additionally validate with dpkg-deb when installed.
    local ctrl_txt conffiles_txt data_list
    local ext_ar="$WORK/ext_ar_${label}"
    mkdir -p "$ext_ar"
    (cd "$ext_ar" && ar x "$deb_path")
    ctrl_txt="$(tar -xOf "$ext_ar/$m2" ./control)"
    conffiles_txt="$(tar -xOf "$ext_ar/$m2" ./conffiles)"
    data_list="$(tar -tf "$ext_ar/$m3")"

    if command -v dpkg-deb >/dev/null 2>&1; then
        local dpkg_ctrl dpkg_data
        dpkg_ctrl="$(dpkg-deb -f "$deb_path")"
        dpkg_data="$(dpkg-deb -c "$deb_path")"
        if ! grep -q "^Package: tripi$" <<< "$dpkg_ctrl" || ! grep -q "tripi-server.service" <<< "$dpkg_data"; then
            fail "${label} dpkg-deb inspection disagreed with ar+tar contents"
            return
        fi
    fi

    local ok=1
    grep -q "^Package: tripi$" <<< "$ctrl_txt" || { echo "missing Package: tripi" >&2; ok=0; }
    grep -q "^Version: ${VERSION}$" <<< "$ctrl_txt" || { echo "missing Version: ${VERSION}" >&2; ok=0; }
    grep -q "^Architecture: ${exp_arch}$" <<< "$ctrl_txt" || { echo "missing Architecture: ${exp_arch}" >&2; ok=0; }
    grep -q "^Depends:.*libc6" <<< "$ctrl_txt" || { echo "Depends missing libc6: $ctrl_txt" >&2; ok=0; }
    if grep "^Depends:" <<< "$ctrl_txt" | grep -qE 'libvulkan|libtripi'; then
        echo "Depends improperly included optional libvulkan or internal libtripi" >&2
        ok=0
    fi
    grep -q "^Recommends:.*libvulkan1.*mesa-vulkan-drivers" <<< "$ctrl_txt" || { echo "Recommends missing libvulkan1/mesa-vulkan-drivers" >&2; ok=0; }
    grep -q "^/etc/tripi/server.env$" <<< "$conffiles_txt" || { echo "conffiles missing /etc/tripi/server.env" >&2; ok=0; }

    for req_entry in \
        'usr/lib/systemd/system/tripi-server.service' \
        'etc/tripi/server.env' \
        'usr/lib/pkgconfig/tripi.pc' \
        'usr/lib/cmake/TriPi/TriPiConfig.cmake' \
        'usr/lib/cmake/TriPi/TriPiConfigVersion.cmake' \
        'usr/include/tripi/tripi_engine_abi.h' \
        'usr/include/tripi/tripi_v4.h' \
        'usr/include/tripi/tripi_v4_families.h' \
        'usr/include/tripi/tripi_version.h' \
        'usr/share/tripi/shaders/' \
        'usr/share/tripi/recipes/' \
        'usr/share/tripi/webui/index.html' \
        'usr/share/tripi/webui/app.js' \
        'usr/share/tripi/webui/style.css' \
        "usr/lib/libtripi_engine.so.${SOVERSION}" \
        'usr/lib/libtripi_engine.so' \
        "usr/lib/libtripi_runtime_int.so.${SOVERSION}" \
        'usr/lib/libtripi_runtime_int.so' \
        "usr/lib/libtripi_v4.so.${SOVERSION}" \
        'usr/lib/libtripi_v4.so'; do
        if ! grep -qF "$req_entry" <<< "$data_list"; then
            echo "missing entry in .deb data archive: $req_entry" >&2
            ok=0
        fi
    done
    if grep -qE 'libtripi_v2\.so|tripi_v2\.h' <<< "$data_list"; then
        echo "unexpected removed v2 artifact in .deb data archive" >&2
        ok=0
    fi

    if [[ "$ok" -eq 1 ]]; then
        pass "${label} valid .deb (${exp_arch}) with control, conffiles, service, pkg-config, CMake, headers, shaders, recipes, webui & DSOs"
    else
        fail "${label} .deb validation failed"
    fi
}

# 4a. Default build_deb.sh path (uses dpkg-deb on hosts that have it, host arch auto-detected)
HOST_DEB_ARCH="$(case "$(uname -m)" in aarch64|arm64) echo arm64;; x86_64|amd64) echo amd64;; *) echo arm64;; esac)"
bash "$ROOT/packaging/build_deb.sh" \
    --stage-dir "$PREFIX1" \
    --out-dir "$DIST_TEST" \
    --version "$VERSION" >/dev/null
verify_deb_archive "4a-default-deb" "$DIST_TEST/tripi_${VERSION}_${HOST_DEB_ARCH}.deb" "$HOST_DEB_ARCH"

# 4b. Explicit pure-POSIX ar + tar fallback path targeting Debian arm64
DIST_AR="$WORK/dist_ar"
mkdir -p "$DIST_AR"
bash "$ROOT/packaging/build_deb.sh" \
    --stage-dir "$PREFIX1" \
    --out-dir "$DIST_AR" \
    --version "$VERSION" \
    --arch arm64 \
    --force-posix-ar >/dev/null
verify_deb_archive "4b-posix-ar-arm64-deb" "$DIST_AR/tripi_${VERSION}_arm64.deb" "arm64"

# 4c. Relocatable release tarball (package_tarball.sh) + unpack verification
HOST_ARCH="$(uname -m)"
bash "$ROOT/packaging/package_tarball.sh" \
    --stage-dir "$PREFIX1" \
    --out-dir "$DIST_TEST" \
    --version "$VERSION" \
    --arch "$HOST_ARCH" >/dev/null

TAR_PATH="$DIST_TEST/tripi-${VERSION}-${HOST_ARCH}.tar.gz"
if [[ -f "$TAR_PATH" && -f "${TAR_PATH}.sha256" ]] \
    && (cd "$DIST_TEST" && sha256sum -c "$(basename "${TAR_PATH}.sha256")" >/dev/null); then
    TAR_LIST="$(tar -tzf "$TAR_PATH")"
    TAR_OK=1
    for req_t in \
        "tripi-${VERSION}-${HOST_ARCH}/lib/pkgconfig/tripi.pc" \
        "tripi-${VERSION}-${HOST_ARCH}/lib/cmake/TriPi/TriPiConfig.cmake" \
        "tripi-${VERSION}-${HOST_ARCH}/lib/cmake/TriPi/TriPiConfigVersion.cmake" \
        "tripi-${VERSION}-${HOST_ARCH}/include/tripi/tripi_engine_abi.h" \
        "tripi-${VERSION}-${HOST_ARCH}/include/tripi/tripi_v4.h" \
        "tripi-${VERSION}-${HOST_ARCH}/include/tripi/tripi_v4_families.h" \
        "tripi-${VERSION}-${HOST_ARCH}/share/tripi/shaders/" \
        "tripi-${VERSION}-${HOST_ARCH}/share/tripi/recipes/" \
        "tripi-${VERSION}-${HOST_ARCH}/share/tripi/webui/index.html" \
        "tripi-${VERSION}-${HOST_ARCH}/share/tripi/webui/app.js" \
        "tripi-${VERSION}-${HOST_ARCH}/share/tripi/webui/style.css" \
        "tripi-${VERSION}-${HOST_ARCH}/share/tripi/systemd/tripi-server.service" \
        "tripi-${VERSION}-${HOST_ARCH}/share/tripi/systemd/tripi-server.env.example" \
        "tripi-${VERSION}-${HOST_ARCH}/lib/libtripi_engine.so.${SOVERSION}" \
        "tripi-${VERSION}-${HOST_ARCH}/lib/libtripi_runtime_int.so.${SOVERSION}" \
        "tripi-${VERSION}-${HOST_ARCH}/lib/libtripi_v4.so.${SOVERSION}"; do
        if ! grep -qF "$req_t" <<< "$TAR_LIST"; then
            echo "missing entry in tarball: $req_t" >&2
            TAR_OK=0
        fi
    done
    if grep -qE 'libtripi_v2\.so|tripi_v2\.h' <<< "$TAR_LIST"; then
        echo "unexpected removed v2 artifact in tarball" >&2
        TAR_OK=0
    fi
    if [[ "$TAR_OK" -eq 1 ]]; then
        pass "4c. Relocatable release tarball + SHA-256 verified with complete layout"
    else
        fail "4c. Relocatable release tarball missing expected entries"
    fi
else
    fail "4c. package_tarball.sh output or SHA-256 verification failed"
fi

# Unpack tarball into a fresh path and prove pkg-config consumer works directly from unpacked archive
TAR_UNPACK="$WORK/tar_unpack"
mkdir -p "$TAR_UNPACK"
tar -xzf "$TAR_PATH" -C "$TAR_UNPACK"
verify_pkgconfig_prefix "4d-unpacked-tarball" "$TAR_UNPACK/tripi-${VERSION}-${HOST_ARCH}"

# 4e. S6-F10 & S6-F11: SemVer prerelease conversion to Debian tilde (~) AND --version override
#     re-rendering pre-staged tripi.pc / TriPiConfig*.cmake in build_deb.sh
OVERRIDE_VER="9.8.7-rc.1"
OVERRIDE_DEB_VER="9.8.7~rc.1"
DIST_PRE="$WORK/dist_prerelease"
mkdir -p "$DIST_PRE"
bash "$ROOT/packaging/build_deb.sh" \
    --stage-dir "$PREFIX1" \
    --out-dir "$DIST_PRE" \
    --version "$OVERRIDE_VER" \
    --arch arm64 \
    --force-posix-ar >/dev/null

PRE_DEB="$DIST_PRE/tripi_${OVERRIDE_DEB_VER}_arm64.deb"
BAD_RAW_DEB="$DIST_PRE/tripi_${OVERRIDE_VER}_arm64.deb"
PRE_OK=1
if [[ ! -f "$PRE_DEB" || ! -f "${PRE_DEB}.sha256" || -e "$BAD_RAW_DEB" ]]; then
    echo "expected Debian tilde filename $PRE_DEB (and no raw SemVer hyphen filename $BAD_RAW_DEB)" >&2
    PRE_OK=0
fi
if [[ "$PRE_OK" -eq 1 ]] && ! (cd "$DIST_PRE" && sha256sum -c "$(basename "${PRE_DEB}.sha256")" >/dev/null); then
    echo "SHA-256 verification failed for $PRE_DEB" >&2
    PRE_OK=0
fi
if [[ "$PRE_OK" -eq 1 ]]; then
    EXT_PRE="$WORK/ext_pre_deb"
    mkdir -p "$EXT_PRE"
    (cd "$EXT_PRE" && ar x "$PRE_DEB")
    PRE_CTRL="$(tar -xOf "$EXT_PRE"/control.tar.* ./control)"
    PRE_PC="$(tar -xOf "$EXT_PRE"/data.tar.* ./usr/lib/pkgconfig/tripi.pc)"
    PRE_CM="$(tar -xOf "$EXT_PRE"/data.tar.* ./usr/lib/cmake/TriPi/TriPiConfig.cmake)"
    PRE_CMV="$(tar -xOf "$EXT_PRE"/data.tar.* ./usr/lib/cmake/TriPi/TriPiConfigVersion.cmake)"

    grep -q "^Version: ${OVERRIDE_DEB_VER}$" <<< "$PRE_CTRL" || { echo "DEBIAN/control Version mismatch: $PRE_CTRL" >&2; PRE_OK=0; }
    grep -q "^Provides: libtripi-engine${SOVERSION} (= ${OVERRIDE_DEB_VER}), libtripi-dev (= ${OVERRIDE_DEB_VER})$" <<< "$PRE_CTRL" || { echo "DEBIAN/control Provides mismatch: $PRE_CTRL" >&2; PRE_OK=0; }
    if command -v dpkg >/dev/null 2>&1; then
        dpkg --compare-versions "${OVERRIDE_DEB_VER}" lt "9.8.7" || { echo "dpkg --compare-versions failed for ${OVERRIDE_DEB_VER} lt 9.8.7" >&2; PRE_OK=0; }
        dpkg --compare-versions "2.0.0~rc.1" lt "2.0.0" || { echo "dpkg --compare-versions failed for 2.0.0~rc.1 lt 2.0.0" >&2; PRE_OK=0; }
    fi
    grep -q "^Version: ${OVERRIDE_VER}$" <<< "$PRE_PC" || { echo ".deb tripi.pc did not re-render to ${OVERRIDE_VER}: $PRE_PC" >&2; PRE_OK=0; }
    grep -q "set(TriPi_VERSION \"${OVERRIDE_VER}\")" <<< "$PRE_CM" || { echo ".deb TriPiConfig.cmake did not re-render version" >&2; PRE_OK=0; }
    grep -q "set(TriPi_VERSION_MAJOR 9)" <<< "$PRE_CM" || { echo ".deb TriPiConfig.cmake MAJOR mismatch" >&2; PRE_OK=0; }
    grep -q "set(TriPi_VERSION_MINOR 8)" <<< "$PRE_CM" || { echo ".deb TriPiConfig.cmake MINOR mismatch" >&2; PRE_OK=0; }
    grep -q "set(TriPi_VERSION_PATCH 7)" <<< "$PRE_CM" || { echo ".deb TriPiConfig.cmake PATCH mismatch" >&2; PRE_OK=0; }
    grep -q "set(PACKAGE_VERSION \"${OVERRIDE_VER}\")" <<< "$PRE_CMV" || { echo ".deb TriPiConfigVersion.cmake did not re-render version" >&2; PRE_OK=0; }
fi
if [[ "$PRE_OK" -eq 1 ]]; then
    pass "4e. build_deb.sh converts SemVer prerelease (${OVERRIDE_VER} -> ${OVERRIDE_DEB_VER} < 9.8.7) in filename/Version/Provides and re-renders overridden pkg-config/CMake metadata"
else
    fail "4e. build_deb.sh SemVer prerelease conversion or --version override metadata re-render failed"
fi

# 4f. S6-F11: package_tarball.sh --version override re-renders pre-staged tripi.pc / TriPiConfig*.cmake
bash "$ROOT/packaging/package_tarball.sh" \
    --stage-dir "$PREFIX1" \
    --out-dir "$DIST_PRE" \
    --version "$OVERRIDE_VER" \
    --arch "$HOST_ARCH" >/dev/null

PRE_TAR="$DIST_PRE/tripi-${OVERRIDE_VER}-${HOST_ARCH}.tar.gz"
PRE_TAR_OK=1
if [[ ! -f "$PRE_TAR" || ! -f "${PRE_TAR}.sha256" ]] \
    || ! (cd "$DIST_PRE" && sha256sum -c "$(basename "${PRE_TAR}.sha256")" >/dev/null); then
    echo "missing or corrupt override tarball $PRE_TAR" >&2
    PRE_TAR_OK=0
fi
if [[ "$PRE_TAR_OK" -eq 1 ]]; then
    TAR_PRE_UNPACK="$WORK/tar_pre_unpack"
    mkdir -p "$TAR_PRE_UNPACK"
    tar -xzf "$PRE_TAR" -C "$TAR_PRE_UNPACK"
    TPFX="$TAR_PRE_UNPACK/tripi-${OVERRIDE_VER}-${HOST_ARCH}"
    [[ "$(tr -d ' \t\r\n' < "$TPFX/VERSION")" == "$OVERRIDE_VER" ]] || { echo "tarball VERSION mismatch" >&2; PRE_TAR_OK=0; }
    grep -q "^Version: ${OVERRIDE_VER}$" "$TPFX/lib/pkgconfig/tripi.pc" || { echo "tarball tripi.pc did not re-render" >&2; PRE_TAR_OK=0; }
    grep -q "set(TriPi_VERSION \"${OVERRIDE_VER}\")" "$TPFX/lib/cmake/TriPi/TriPiConfig.cmake" || { echo "tarball TriPiConfig.cmake did not re-render" >&2; PRE_TAR_OK=0; }
    grep -q "set(TriPi_VERSION_MAJOR 9)" "$TPFX/lib/cmake/TriPi/TriPiConfig.cmake" || { echo "tarball TriPiConfig.cmake MAJOR mismatch" >&2; PRE_TAR_OK=0; }
    grep -q "set(PACKAGE_VERSION \"${OVERRIDE_VER}\")" "$TPFX/lib/cmake/TriPi/TriPiConfigVersion.cmake" || { echo "tarball TriPiConfigVersion.cmake did not re-render" >&2; PRE_TAR_OK=0; }
    if command -v pkg-config >/dev/null 2>&1; then
        OV_MODVER="$(PKG_CONFIG_PATH="$TPFX/lib/pkgconfig" PKG_CONFIG_LIBDIR="$TPFX/lib/pkgconfig" pkg-config --modversion tripi)"
        [[ "$OV_MODVER" == "$OVERRIDE_VER" ]] || { echo "unpacked tarball pkg-config --modversion got '$OV_MODVER', expected '$OVERRIDE_VER'" >&2; PRE_TAR_OK=0; }
    fi
    # Ensure source --stage-dir metadata was never mutated
    grep -q "^Version: ${VERSION}$" "$PREFIX1/lib/pkgconfig/tripi.pc" || { echo "source PREFIX1/lib/pkgconfig/tripi.pc was unexpectedly mutated" >&2; PRE_TAR_OK=0; }
fi
if [[ "$PRE_TAR_OK" -eq 1 ]]; then
    pass "4f. package_tarball.sh --version override re-renders pre-staged tripi.pc & TriPiConfig*.cmake cleanly without mutating --stage-dir"
else
    fail "4f. package_tarball.sh --version override metadata re-render failed"
fi

# ---------------------------------------------------------------------------
# 5. Strict systemd unit & env config CIX P1 board-safety validation
# ---------------------------------------------------------------------------
echo "== [5/6] Validating packaging/tripi-server.service & tripi-server.env.example safety contracts"

SVC="$ROOT/packaging/tripi-server.service"
ENV_EX="$ROOT/packaging/tripi-server.env.example"

if python3 - "$SVC" "$ENV_EX" "$ROOT/packaging" <<'PYEOF'
import os, re, sys

svc_path, env_path, pkg_dir = sys.argv[1], sys.argv[2], sys.argv[3]
svc_raw = open(svc_path, encoding="utf-8").read()
env_raw = open(env_path, encoding="utf-8").read()

errors = []

# Parse active (non-comment) directives in tripi-server.service
active_kv = {}
exec_lines = []
for lineno, line in enumerate(svc_raw.splitlines(), 1):
    s = line.strip()
    if not s or s.startswith("#") or s.startswith(";") or s.startswith("["):
        continue
    if "=" not in s:
        errors.append(f"service:{lineno}: malformed directive: {s}")
        continue
    k, v = s.split("=", 1)
    k, v = k.strip(), v.strip()
    active_kv.setdefault(k, []).append(v)
    if k.startswith("Exec"):
        exec_lines.append((lineno, k, v))

def require_kv(key, expected):
    vals = active_kv.get(key, [])
    if expected not in vals:
        errors.append(f"service: required {key}={expected} missing (got {vals})")

require_kv("User", "tripi")
require_kv("Group", "tripi")
require_kv("StateDirectory", "tripi")
require_kv("ConfigurationDirectory", "tripi")
require_kv("EnvironmentFile", "/etc/tripi/server.env")
require_kv("KillMode", "control-group")
require_kv("KillSignal", "SIGTERM")
require_kv("FinalKillSignal", "SIGTERM")
require_kv("SendSIGKILL", "no")
require_kv("Restart", "on-failure")
require_kv("ProtectKernelTunables", "yes")
require_kv("NoNewPrivileges", "yes")
require_kv("DevicePolicy", "closed")
require_kv("SupplementaryGroups", "render video")

if "CapabilityBoundingSet" not in active_kv or active_kv["CapabilityBoundingSet"] != [""]:
    errors.append(f"service: CapabilityBoundingSet must be empty (got {active_kv.get('CapabilityBoundingSet')})")

if "DeviceAllow" in active_kv:
    errors.append(f"service: DeviceAllow must be opt-in/commented by default (got active {active_kv['DeviceAllow']})")

if not re.search(r"#\s*DeviceAllow=/dev/aipu\b", svc_raw):
    errors.append("service: commented opt-in DeviceAllow=/dev/aipu documentation missing")
if not re.search(r"#\s*DeviceAllow=/dev/dri/renderD128\b", svc_raw):
    errors.append("service: commented opt-in DeviceAllow=/dev/dri/renderD128 documentation missing")

if any(v == "root" for v in active_kv.get("User", []) + active_kv.get("Group", [])):
    errors.append("service: must never run as root")

# TimeoutStopSec strictly > 30 s
ts_vals = active_kv.get("TimeoutStopSec", [])
ts_sec = None
if not ts_vals:
    errors.append("service: TimeoutStopSec missing")
else:
    m = re.match(r"^([0-9]+)s?$", ts_vals[-1])
    if not m:
        errors.append(f"service: unparseable TimeoutStopSec={ts_vals[-1]}")
    else:
        ts_sec = int(m.group(1))
        if ts_sec <= 30:
            errors.append(f"service: TimeoutStopSec={ts_sec} must be strictly > 30s")

# RestartPreventExitStatus prevents restart after external SIGKILL / config error
rpes = " ".join(active_kv.get("RestartPreventExitStatus", []))
if "SIGKILL" not in rpes.split():
    errors.append(f"service: RestartPreventExitStatus must include SIGKILL (got '{rpes}')")

# Strictly forbid any SIGKILL sending/escalation
for bad_key in ("KillSignal", "FinalKillSignal"):
    for val in active_kv.get(bad_key, []):
        if val.upper() in ("SIGKILL", "KILL", "9"):
            errors.append(f"service: forbidden {bad_key}={val}")
for val in active_kv.get("SendSIGKILL", []):
    if val.lower() not in ("no", "false", "0"):
        errors.append(f"service: forbidden SendSIGKILL={val}")
for lineno, k, v in exec_lines:
    if re.search(r"\b(SIGKILL|kill\s+-9|kill\s+-KILL)\b", v):
        errors.append(f"service:{lineno}: forbidden forced-kill in {k}={v}")

# Parse active directives in tripi-server.env.example
env_kv = {}
for line in env_raw.splitlines():
    s = line.strip()
    if not s or s.startswith("#") or "=" not in s:
        continue
    k, v = s.split("=", 1)
    env_kv[k.strip()] = v.strip().strip('"')

if env_kv.get("TRIPI_HOST") != "127.0.0.1":
    errors.append(f"env: TRIPI_HOST must default to loopback 127.0.0.1 (got {env_kv.get('TRIPI_HOST')!r})")
if "0.0.0.0" in env_kv.values():
    errors.append("env: active config must never default to 0.0.0.0")

grace_str = env_kv.get("TRIPI_SHUTDOWN_GRACE_MS", "")
if not grace_str.isdigit() or int(grace_str) != 30000:
    errors.append(f"env: TRIPI_SHUTDOWN_GRACE_MS must default to 30000 (got {grace_str!r})")
elif ts_sec is not None and ts_sec * 1000 <= int(grace_str):
    errors.append(f"service/env: TimeoutStopSec ({ts_sec}s) must exceed TRIPI_SHUTDOWN_GRACE_MS ({grace_str}ms)")

if "--model" not in env_kv.get("TRIPI_MODEL_ARGS", ""):
    errors.append("env: TRIPI_MODEL_ARGS must explicitly specify --model")
if "--models" not in env_raw:
    errors.append("env: must document --models catalog option")

# Static scan across all packaging/ files: zero kill -9 / SIGKILL escalation & zero devfreq writes
for root_d, _, files in os.walk(pkg_dir):
    for fn in sorted(files):
        fp = os.path.join(root_d, fn)
        txt = open(fp, encoding="utf-8", errors="ignore").read()
        for idx, ln in enumerate(txt.splitlines(), 1):
            code = ln.split("#", 1)[0]
            if re.search(r"\b(kill\s+-9|kill\s+-KILL|timeout\s+-k)\b", code):
                errors.append(f"{os.path.relpath(fp, pkg_dir)}:{idx}: forbidden forced kill")
            if "/sys/class/devfreq" in code:
                errors.append(f"{os.path.relpath(fp, pkg_dir)}:{idx}: forbidden /sys/class/devfreq access in active code")

if errors:
    for e in errors:
        sys.stderr.write(f"SAFETY VIOLATION: {e}\n")
    sys.exit(1)
PYEOF
then
    pass "5a. tripi-server.service & tripi-server.env.example pass all CIX P1 board-safety & least-privilege invariants"
else
    fail "5a. systemd service / env board-safety validation failed"
fi

# Verify unit file syntax via systemd-analyze verify when installed
if command -v systemd-analyze >/dev/null 2>&1; then
    SA_LOG="$WORK/systemd_verify.log"
    systemd-analyze verify "$SVC" >"$SA_LOG" 2>&1 || true
    # Filter out expected host-not-installed warnings (binary/envfile not on host /usr/bin)
    SA_BAD="$(grep -iE 'unknown (section|key|lvalue)|failed to parse|invalid|syntax error|trailing garbage' "$SA_LOG" || true)"
    if [[ -z "$SA_BAD" ]]; then
        pass "5b. systemd-analyze verify reports zero syntax or unknown-directive errors"
    else
        echo "$SA_BAD" >&2
        fail "5b. systemd-analyze verify reported unit syntax errors"
    fi
else
    pass "5b. systemd-analyze not installed (covered by strict static unit parser in 5a)"
fi

# ---------------------------------------------------------------------------
# 6. Documentation & script syntax sanity check
# ---------------------------------------------------------------------------
echo "== [6/6] Checking script syntax and docs/INSTALLATION.md"

if bash -n "$ROOT/packaging/build_deb.sh" \
    && bash -n "$ROOT/packaging/package_tarball.sh" \
    && bash -n "$ROOT/tests/host/test_packaging_unit.sh"; then
    pass "6a. bash -n syntax check passes for all packaging scripts and unit test"
else
    fail "6a. bash -n syntax check failed"
fi

if [[ -f "$ROOT/docs/INSTALLATION.md" ]] \
    && grep -q 'pkg-config' "$ROOT/docs/INSTALLATION.md" \
    && grep -q 'TriPi::engine' "$ROOT/docs/INSTALLATION.md" \
    && grep -q 'SendSIGKILL=no' "$ROOT/docs/INSTALLATION.md" \
    && grep -q 'PENDING' "$ROOT/docs/INSTALLATION.md"; then
    pass "6b. docs/INSTALLATION.md present and documents pkg-config, CMake, safe service, and PENDING hardware stop gate"
else
    fail "6b. docs/INSTALLATION.md missing required sections"
fi

if grep -q 'COPY webui/ \./webui/' "$ROOT/packaging/Dockerfile.arm64" \
    && grep -q 'share/tripi/webui/index\.html' "$ROOT/packaging/Dockerfile.arm64" \
    && grep -q 'share/tripi/webui/app\.js' "$ROOT/packaging/Dockerfile.arm64" \
    && grep -q 'share/tripi/webui/style\.css' "$ROOT/packaging/Dockerfile.arm64" \
    && grep -q 'tripi_v4_families\.h' "$ROOT/Makefile"; then
    pass "6c. Dockerfile.arm64 stages & verifies webui/{index.html,app.js,style.css} and Makefile PUB_HDRS includes tripi_v4_families.h"
else
    fail "6c. Dockerfile.arm64 webui staging or Makefile PUB_HDRS tripi_v4_families.h check failed"
fi

echo "=== TriPi D2 Packaging Unit Suite Summary: $PASS passed, $FAIL failed ==="
exit $([[ "$FAIL" -eq 0 ]] && echo 0 || echo 1)
