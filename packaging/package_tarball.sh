#!/usr/bin/env bash
# packaging/package_tarball.sh - Build a clean relocatable release tarball for TriPi.
#
# Output:
#   <out-dir>/tripi-<VERSION>-<arch>.tar.gz
#   <out-dir>/tripi-<VERSION>-<arch>.tar.gz.sha256
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION_FILE="$ROOT/VERSION"
VERSION="${VERSION:-$(tr -d ' \t\r\n' < "$VERSION_FILE")}"
SOVERSION="${SOVERSION:-$(sed -n 's/^SOVERSION[[:space:]]*:=[[:space:]]*\([0-9]\+\).*/\1/p' "$ROOT/Makefile" | head -n 1)}"
SOVERSION="${SOVERSION:-1}"

PKG_ARCH="${PKG_ARCH:-$(uname -m)}"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
STAGE_DIR="${STAGE_DIR:-}"
PREFIX="${PREFIX:-/usr/local}"

usage() {
    cat <<'EOF'
Usage: packaging/package_tarball.sh [options]
  --version VER     Override release version (default: VERSION file)
  --arch ARCH       Target architecture label (default: uname -m, e.g. aarch64)
  --stage-dir DIR   Use pre-staged prefix or DESTDIR tree instead of running `make install`
  --prefix PREFIX   Sub-prefix inside --stage-dir when staging a DESTDIR tree (default: /usr/local)
  --out-dir DIR     Output directory for tarball and .sha256 (default: dist/)
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)   VERSION="$2"; shift 2 ;;
        --arch)      PKG_ARCH="$2"; shift 2 ;;
        --stage-dir) STAGE_DIR="$2"; shift 2 ;;
        --prefix)    PREFIX="$2"; shift 2 ;;
        --out-dir)   OUT_DIR="$2"; shift 2 ;;
        -h|--help)   usage; exit 0 ;;
        *)           echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

PREFIX="${PREFIX%/}"
[[ -z "$PREFIX" ]] && PREFIX="/usr/local"

if [[ ! "$VERSION" =~ ^[0-9]+(\.[0-9]+)*([-+.~A-Za-z0-9]+)?$ ]]; then
    echo "error: invalid release version string: '$VERSION'" >&2
    exit 1
fi

VER_MAJOR="$(printf '%s' "$VERSION" | cut -d. -f1)"
VER_MINOR="$(printf '%s' "$VERSION" | cut -d. -f2)"
VER_PATCH="$(printf '%s' "$VERSION" | cut -d. -f3 | sed 's/[^0-9].*//')"
VER_MINOR="${VER_MINOR:-0}"
VER_PATCH="${VER_PATCH:-0}"

WORK="$(mktemp -d /tmp/tripi_tarball_build.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

TOP_NAME="tripi-${VERSION}-${PKG_ARCH}"
STAGE_TOP="$WORK/$TOP_NAME"
mkdir -p "$STAGE_TOP"

if [[ -n "$STAGE_DIR" ]]; then
    if [[ ! -d "$STAGE_DIR" ]]; then
        echo "error: --stage-dir does not exist: $STAGE_DIR" >&2
        exit 1
    fi
    if [[ -d "$STAGE_DIR/lib" || -d "$STAGE_DIR/include" ]]; then
        cp -a "$STAGE_DIR/." "$STAGE_TOP/"
    elif [[ -d "$STAGE_DIR${PREFIX}/lib" || -d "$STAGE_DIR${PREFIX}/include" ]]; then
        cp -a "$STAGE_DIR${PREFIX}/." "$STAGE_TOP/"
    else
        echo "error: --stage-dir '$STAGE_DIR' does not contain 'lib' or '${PREFIX}/lib'" >&2
        exit 1
    fi
else
    MAKE_DEST="$WORK/make_dest"
    mkdir -p "$MAKE_DEST"
    make -C "$ROOT" install DESTDIR="$MAKE_DEST" PREFIX="$PREFIX"
    cp -a "$MAKE_DEST${PREFIX}/." "$STAGE_TOP/"
fi

# Verify public ABI DSO and its mandatory sibling internal runtime DSO are staged together
if [[ -f "$STAGE_TOP/lib/libtripi_engine.so.${SOVERSION}" ]] \
    && [[ ! -f "$STAGE_TOP/lib/libtripi_runtime_int.so.${SOVERSION}" ]]; then
    echo "error: staged tree contains libtripi_engine.so.${SOVERSION} without required sibling libtripi_runtime_int.so.${SOVERSION}" >&2
    exit 1
fi

# Ensure relocatable pkg-config and CMake metadata are installed cleanly
install -d "$STAGE_TOP/lib/pkgconfig" "$STAGE_TOP/lib/cmake/TriPi"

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

PC_FILE="$STAGE_TOP/lib/pkgconfig/tripi.pc"
PC_VER="$(sed -n 's/^Version:[[:space:]]*//p' "$PC_FILE" 2>/dev/null | head -n 1 || true)"
if [[ ! -f "$PC_FILE" || "$PC_VER" != "$VERSION" ]]; then
    render_template "$ROOT/packaging/tripi.pc.in" \
        "$PC_FILE" '${pcfiledir}/../..'
fi

CMAKE_CFG_FILE="$STAGE_TOP/lib/cmake/TriPi/TriPiConfig.cmake"
CMAKE_CFG_VER="$(sed -n 's/^set(TriPi_VERSION[[:space:]]*"\([^"]*\)").*/\1/p' "$CMAKE_CFG_FILE" 2>/dev/null | head -n 1 || true)"
if [[ ! -f "$CMAKE_CFG_FILE" || "$CMAKE_CFG_VER" != "$VERSION" ]]; then
    render_template "$ROOT/packaging/TriPiConfig.cmake.in" \
        "$CMAKE_CFG_FILE" ""
fi

CMAKE_VER_FILE="$STAGE_TOP/lib/cmake/TriPi/TriPiConfigVersion.cmake"
CMAKE_VER_VAL="$(sed -n 's/^set(PACKAGE_VERSION[[:space:]]*"\([^"]*\)").*/\1/p' "$CMAKE_VER_FILE" 2>/dev/null | head -n 1 || true)"
if [[ ! -f "$CMAKE_VER_FILE" || "$CMAKE_VER_VAL" != "$VERSION" ]]; then
    render_template "$ROOT/packaging/TriPiConfigVersion.cmake.in" \
        "$CMAKE_VER_FILE" ""
fi

# Bundle static Web UI assets, systemd unit templates, example consumer, docs, and release metadata
install -d "$STAGE_TOP/share/tripi/webui" "$STAGE_TOP/share/tripi/systemd" "$STAGE_TOP/share/doc/tripi"
install -m 0644 \
    "$ROOT/webui/index.html" \
    "$ROOT/webui/app.js" \
    "$ROOT/webui/style.css" \
    "$STAGE_TOP/share/tripi/webui/"
install -m 0644 "$ROOT/packaging/tripi-server.service" \
    "$STAGE_TOP/share/tripi/systemd/tripi-server.service"
install -m 0644 "$ROOT/packaging/tripi-server.env.example" \
    "$STAGE_TOP/share/tripi/systemd/tripi-server.env.example"
if [[ -f "$ROOT/docs/INSTALLATION.md" ]]; then
    install -m 0644 "$ROOT/docs/INSTALLATION.md" "$STAGE_TOP/share/doc/tripi/INSTALLATION.md"
fi
if [[ -f "$ROOT/LICENSE" ]]; then
    install -m 0644 "$ROOT/LICENSE" "$STAGE_TOP/LICENSE"
fi
printf '%s\n' "$VERSION" > "$STAGE_TOP/VERSION"

# Verify zero build-tree or /usr/local paths leaked into relocatable consumer metadata
for meta in \
    "$STAGE_TOP/lib/pkgconfig/tripi.pc" \
    "$STAGE_TOP/lib/cmake/TriPi/TriPiConfig.cmake" \
    "$STAGE_TOP/lib/cmake/TriPi/TriPiConfigVersion.cmake"; do
    if grep -qF "$ROOT" "$meta" || grep -q '/usr/local' "$meta"; then
        echo "error: non-relocatable path leaked into $meta" >&2
        exit 1
    fi
done

mkdir -p "$OUT_DIR"
OUT_TAR="$OUT_DIR/${TOP_NAME}.tar.gz"
rm -f "$OUT_TAR" "${OUT_TAR}.sha256"

TAR_FLAGS=()
if tar --version 2>/dev/null | grep -qi 'GNU tar'; then
    TAR_FLAGS=(--owner=0 --group=0 --numeric-owner --sort=name)
fi

tar "${TAR_FLAGS[@]}" -C "$WORK" -czf "$OUT_TAR" "$TOP_NAME"

if command -v sha256sum >/dev/null 2>&1; then
    (
        cd "$OUT_DIR"
        sha256sum "$(basename "$OUT_TAR")" > "$(basename "$OUT_TAR").sha256"
    )
elif command -v shasum >/dev/null 2>&1; then
    (
        cd "$OUT_DIR"
        shasum -a 256 "$(basename "$OUT_TAR")" > "$(basename "$OUT_TAR").sha256"
    )
fi

echo "package_tarball: OK out=$OUT_TAR sha256=${OUT_TAR}.sha256"
