#!/usr/bin/env bash
# packaging/build_deb.sh - Build a clean Debian (.deb) package for TriPi.
#
# Uses DESTDIR staging, VERSION, derived ELF runtime dependencies (dpkg-shlibdeps
# with a portable readelf -d fallback), separated optional runtime-loaded device
# libraries (libvulkan1, mesa-vulkan-drivers in Recommends), tripi-server.service,
# /etc/tripi/server.env conffile, pkg-config, and CMake config-package metadata.
#
# Assembles the .deb with dpkg-deb when available, or a pure-POSIX ar + tar
# fallback so packaging works cleanly even on minimal distros.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION_FILE="$ROOT/VERSION"
VERSION="${VERSION:-$(tr -d ' \t\r\n' < "$VERSION_FILE")}"
SOVERSION="${SOVERSION:-$(sed -n 's/^SOVERSION[[:space:]]*:=[[:space:]]*\([0-9]\+\).*/\1/p' "$ROOT/Makefile" | head -n 1)}"
SOVERSION="${SOVERSION:-1}"

PREFIX="${PREFIX:-/usr}"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
STAGE_DIR="${STAGE_DIR:-}"
DEB_ARCH="${DEB_ARCH:-}"
MAINTAINER="${MAINTAINER:-TriPi Maintainers <maintainers@tripi.local>}"
FORCE_POSIX_AR=0

usage() {
    cat <<'EOF'
Usage: packaging/build_deb.sh [options]
  --version VER       Override package version (default: VERSION file)
  --arch ARCH         Debian architecture (e.g. arm64, amd64; default: auto from staged ELF or host)
  --prefix PREFIX     Install prefix inside package (default: /usr)
  --stage-dir DIR     Use pre-staged DESTDIR or prefix tree instead of running `make install`
  --out-dir DIR       Output directory for .deb and .sha256 (default: dist/)
  --maintainer STR    Debian Maintainer header value
  --force-posix-ar    Force pure-POSIX ar + tar .deb assembly even when dpkg-deb is installed
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)        VERSION="$2"; shift 2 ;;
        --arch)           DEB_ARCH="$2"; shift 2 ;;
        --prefix)         PREFIX="$2"; shift 2 ;;
        --stage-dir)      STAGE_DIR="$2"; shift 2 ;;
        --out-dir)        OUT_DIR="$2"; shift 2 ;;
        --maintainer)     MAINTAINER="$2"; shift 2 ;;
        --force-posix-ar) FORCE_POSIX_AR=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# Normalize prefix (strip trailing slash unless root)
PREFIX="${PREFIX%/}"
[[ -z "$PREFIX" ]] && PREFIX="/usr"

if [[ ! "$VERSION" =~ ^[0-9]+(\.[0-9]+)*([-+.~A-Za-z0-9]+)?$ ]]; then
    echo "error: invalid Debian version string: '$VERSION'" >&2
    exit 1
fi

# Convert SemVer prerelease (-<prerelease>) to Debian tilde (~<prerelease>) so
# prereleases sort strictly lower than the final release (e.g. 2.0.0~rc.1 < 2.0.0).
# Keep VERSION for upstream pkg-config/CMake metadata and use DEB_VERSION for
# Debian control fields (Version:, Provides:), shlibs.local, and .deb filename.
semver_to_deb_version() {
    local v="$1"
    if [[ "$v" == *"~"* ]]; then
        printf '%s' "$v"
        return
    fi
    if [[ "$v" =~ ^([0-9]+(\.[0-9]+)*)-([0-9A-Za-z.-]+)(\+[0-9A-Za-z.-]+)?$ ]]; then
        local core="${BASH_REMATCH[1]}"
        local pre="${BASH_REMATCH[3]}"
        local meta="${BASH_REMATCH[4]}"
        pre="${pre//-/.}"
        meta="${meta//-/.}"
        printf '%s~%s%s' "$core" "$pre" "$meta"
    else
        printf '%s' "$v"
    fi
}

DEB_VERSION="$(semver_to_deb_version "$VERSION")"

VER_MAJOR="$(printf '%s' "$VERSION" | cut -d. -f1)"
VER_MINOR="$(printf '%s' "$VERSION" | cut -d. -f2)"
VER_PATCH="$(printf '%s' "$VERSION" | cut -d. -f3 | sed 's/[^0-9].*//')"
VER_MINOR="${VER_MINOR:-0}"
VER_PATCH="${VER_PATCH:-0}"

WORK="$(mktemp -d /tmp/tripi_deb_build.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

PKGROOT="$WORK/pkgroot"
mkdir -p "$PKGROOT"

# 1. Populate staging tree via pre-staged directory or `make install DESTDIR=...`
if [[ -n "$STAGE_DIR" ]]; then
    if [[ ! -d "$STAGE_DIR" ]]; then
        echo "error: --stage-dir does not exist: $STAGE_DIR" >&2
        exit 1
    fi
    if [[ -d "$STAGE_DIR${PREFIX}/lib" || -d "$STAGE_DIR${PREFIX}/include" ]]; then
        cp -a "$STAGE_DIR/." "$PKGROOT/"
    elif [[ -d "$STAGE_DIR/lib" || -d "$STAGE_DIR/include" ]]; then
        mkdir -p "$PKGROOT${PREFIX}"
        cp -a "$STAGE_DIR/." "$PKGROOT${PREFIX}/"
    else
        echo "error: --stage-dir '$STAGE_DIR' does not contain '${PREFIX}/lib' or 'lib'" >&2
        exit 1
    fi
else
    make -C "$ROOT" install DESTDIR="$PKGROOT" PREFIX="$PREFIX"
fi

# Verify public ABI DSO and its mandatory sibling internal runtime DSO are staged together
if [[ -f "$PKGROOT${PREFIX}/lib/libtripi_engine.so.${SOVERSION}" ]] \
    && [[ ! -f "$PKGROOT${PREFIX}/lib/libtripi_runtime_int.so.${SOVERSION}" ]]; then
    echo "error: staged tree contains libtripi_engine.so.${SOVERSION} without required sibling libtripi_runtime_int.so.${SOVERSION}" >&2
    exit 1
fi

# 2. Ensure relocatable pkg-config and CMake package files are present in staged tree
install -d "$PKGROOT${PREFIX}/lib/pkgconfig" "$PKGROOT${PREFIX}/lib/cmake/TriPi"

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

PC_FILE="$PKGROOT${PREFIX}/lib/pkgconfig/tripi.pc"
PC_VER="$(sed -n 's/^Version:[[:space:]]*//p' "$PC_FILE" 2>/dev/null | head -n 1 || true)"
if [[ ! -f "$PC_FILE" || "$PC_VER" != "$VERSION" ]]; then
    render_template "$ROOT/packaging/tripi.pc.in" \
        "$PC_FILE" '${pcfiledir}/../..'
fi

CMAKE_CFG_FILE="$PKGROOT${PREFIX}/lib/cmake/TriPi/TriPiConfig.cmake"
CMAKE_CFG_VER="$(sed -n 's/^set(TriPi_VERSION[[:space:]]*"\([^"]*\)").*/\1/p' "$CMAKE_CFG_FILE" 2>/dev/null | head -n 1 || true)"
if [[ ! -f "$CMAKE_CFG_FILE" || "$CMAKE_CFG_VER" != "$VERSION" ]]; then
    render_template "$ROOT/packaging/TriPiConfig.cmake.in" \
        "$CMAKE_CFG_FILE" ""
fi

CMAKE_VER_FILE="$PKGROOT${PREFIX}/lib/cmake/TriPi/TriPiConfigVersion.cmake"
CMAKE_VER_VAL="$(sed -n 's/^set(PACKAGE_VERSION[[:space:]]*"\([^"]*\)").*/\1/p' "$CMAKE_VER_FILE" 2>/dev/null | head -n 1 || true)"
if [[ ! -f "$CMAKE_VER_FILE" || "$CMAKE_VER_VAL" != "$VERSION" ]]; then
    render_template "$ROOT/packaging/TriPiConfigVersion.cmake.in" \
        "$CMAKE_VER_FILE" ""
fi

# Guard against accidental build-tree or /usr/local path leakage inside package metadata
for meta in \
    "$PKGROOT${PREFIX}/lib/pkgconfig/tripi.pc" \
    "$PKGROOT${PREFIX}/lib/cmake/TriPi/TriPiConfig.cmake" \
    "$PKGROOT${PREFIX}/lib/cmake/TriPi/TriPiConfigVersion.cmake"; do
    if grep -qF "$ROOT" "$meta" || grep -q '/usr/local' "$meta"; then
        echo "error: non-relocatable path leaked into $meta" >&2
        exit 1
    fi
done

# 3. Install static Web UI assets, systemd unit, /etc/tripi/server.env conffile, and docs
install -d "$PKGROOT${PREFIX}/share/tripi/webui" "$PKGROOT/usr/lib/systemd/system" "$PKGROOT/etc/tripi" "$PKGROOT/usr/share/doc/tripi"
install -m 0644 \
    "$ROOT/webui/index.html" \
    "$ROOT/webui/app.js" \
    "$ROOT/webui/style.css" \
    "$PKGROOT${PREFIX}/share/tripi/webui/"
sed "s|ExecStart=/usr/bin/tripi-server|ExecStart=${PREFIX}/bin/tripi-server|" \
    "$ROOT/packaging/tripi-server.service" \
    > "$PKGROOT/usr/lib/systemd/system/tripi-server.service"
chmod 0644 "$PKGROOT/usr/lib/systemd/system/tripi-server.service"
install -m 0644 "$ROOT/packaging/tripi-server.env.example" \
    "$PKGROOT/etc/tripi/server.env"
if [[ -f "$ROOT/docs/INSTALLATION.md" ]]; then
    install -m 0644 "$ROOT/docs/INSTALLATION.md" "$PKGROOT/usr/share/doc/tripi/INSTALLATION.md"
fi
if [[ -f "$ROOT/LICENSE" ]]; then
    install -m 0644 "$ROOT/LICENSE" "$PKGROOT/usr/share/doc/tripi/copyright"
fi

# 4. Collect staged ELF binaries/DSOs and detect target Debian architecture if unspecified
ELF_FILES=()
while IFS= read -r -d '' f; do
    if [[ -f "$f" && ! -L "$f" ]]; then
        magic="$(LC_ALL=C head -c 4 "$f" 2>/dev/null | od -An -tx1 | tr -d ' \n' || true)"
        if [[ "$magic" == "7f454c46" ]]; then
            ELF_FILES+=("$f")
        fi
    fi
done < <(find "$PKGROOT" -type f -print0 | LC_ALL=C sort -z)

if [[ -z "$DEB_ARCH" ]]; then
    if [[ ${#ELF_FILES[@]} -gt 0 ]] && command -v readelf >/dev/null 2>&1; then
        elf_mach="$(readelf -h "${ELF_FILES[0]}" 2>/dev/null | awk -F: '/Machine:/{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2; exit}')"
        case "$elf_mach" in
            *AArch64*)       DEB_ARCH="arm64" ;;
            *X86-64*|*x86-64*) DEB_ARCH="amd64" ;;
            *RISC-V*)        DEB_ARCH="riscv64" ;;
        esac
    fi
fi
if [[ -z "$DEB_ARCH" ]]; then
    case "$(uname -m)" in
        aarch64|arm64) DEB_ARCH="arm64" ;;
        x86_64|amd64)  DEB_ARCH="amd64" ;;
        *)             DEB_ARCH="arm64" ;;
    esac
fi

# 5. Derive runtime dependencies from staged ELFs (dpkg-shlibdeps -> readelf -d fallback)
#    Optional runtime-loaded device libraries (libvulkan1, Mesa/PanVK, AIPU driver)
#    are declared separately in Recommends/Suggests so CPU-only installs stay clean.
DERIVED_DEPENDS=""
DEPS_METHOD="none"

derive_deps_via_readelf() {
    local needed_raw=""
    local f
    for f in "${ELF_FILES[@]}"; do
        needed_raw+="$(readelf -d "$f" 2>/dev/null | sed -n 's/.*(NEEDED).*Shared library: \[\([^]]*\)\].*/\1/p')"$'\n'
    done

    local pkgs=()
    local soname
    while IFS= read -r soname; do
        [[ -z "$soname" ]] && continue
        case "$soname" in
            libtripi_*.so*|ld-linux*.so*|linux-vdso*.so*)
                continue ;;
            libc.so.6|libm.so.6|libdl.so.2|libpthread.so.0|librt.so.1|libresolv.so.2)
                pkgs+=("libc6") ;;
            libgcc_s.so.1)
                pkgs+=("libgcc-s1") ;;
            libstdc++.so.6)
                pkgs+=("libstdc++6") ;;
            liburing.so.2)
                pkgs+=("liburing2") ;;
            libvulkan.so.1)
                # Optional GPU/vision runtime library -> declared in Recommends, not hard Depends
                continue ;;
            libasan.so.*|libubsan.so.*|libtsan.so.*)
                continue ;;
            lib*.so.*)
                local base sov
                base="${soname%%.so.*}"
                sov="${soname#*.so.}"
                sov="${sov%%.*}"
                base="$(printf '%s' "$base" | tr '_' '-')"
                pkgs+=("${base}${sov}")
                ;;
        esac
    done <<< "$needed_raw"

    if [[ ${#pkgs[@]} -gt 0 ]]; then
        printf '%s\n' "${pkgs[@]}" | LC_ALL=C sort -u | paste -sd ',' - | sed 's/,/, /g'
    fi
}

try_dpkg_shlibdeps() {
    command -v dpkg-shlibdeps >/dev/null 2>&1 || return 1
    command -v dpkg >/dev/null 2>&1 || return 1
    [[ ${#ELF_FILES[@]} -gt 0 ]] || return 1
    [[ -s /var/lib/dpkg/status ]] || return 1
    grep -q '^Package: libc6$' /var/lib/dpkg/status 2>/dev/null || return 1

    local host_deb_arch
    host_deb_arch="$(dpkg --print-architecture 2>/dev/null || true)"
    [[ "$host_deb_arch" == "$DEB_ARCH" ]] || return 1

    local shlib_work="$WORK/shlibdeps"
    mkdir -p "$shlib_work/debian"
    cat > "$shlib_work/debian/control" <<EOF
Source: tripi
Maintainer: ${MAINTAINER}

Package: tripi
Architecture: ${DEB_ARCH}
Description: TriPi runtime
EOF
    # Register self-provided libtripi_* SONAMEs so dpkg-shlibdeps never fails on internal libs
    : > "$shlib_work/debian/shlibs.local"
    local libf libbase libname
    for libf in "$PKGROOT${PREFIX}/lib"/libtripi_*.so."$SOVERSION"; do
        [[ -e "$libf" ]] || continue
        libbase="$(basename "$libf")"
        libname="${libbase%.so."$SOVERSION"}"
        printf '%s %s tripi (= %s)\n' "$libname" "$SOVERSION" "$DEB_VERSION" >> "$shlib_work/debian/shlibs.local"
    done

    (
        cd "$shlib_work"
        dpkg-shlibdeps --ignore-missing-info -l"$PKGROOT${PREFIX}/lib" \
            -O"$shlib_work/debian/substvars" "${ELF_FILES[@]}" >/dev/null 2>&1
    ) || return 1

    local raw_deps
    raw_deps="$(sed -n 's/^shlibs:Depends=//p' "$shlib_work/debian/substvars" | head -n 1)"
    [[ -n "$raw_deps" ]] || return 1

    # Filter out self-dependency (tripi) and optional device runtime (libvulkan1 -> Recommends)
    local filtered=()
    local item trimmed
    IFS=',' read -r -a _dep_items <<< "$raw_deps"
    for item in "${_dep_items[@]}"; do
        trimmed="$(printf '%s' "$item" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
        [[ -z "$trimmed" ]] && continue
        case "$trimmed" in
            tripi|tripi\ *|libvulkan1|libvulkan1\ *) continue ;;
        esac
        filtered+=("$trimmed")
    done

    if [[ ${#filtered[@]} -gt 0 ]]; then
        local out=""
        for item in "${filtered[@]}"; do
            if [[ -n "$out" ]]; then
                out+=", ${item}"
            else
                out="${item}"
            fi
        done
        printf '%s' "$out"
        return 0
    fi
    return 1
}

if [[ ${#ELF_FILES[@]} -gt 0 ]]; then
    if DERIVED_DEPENDS="$(try_dpkg_shlibdeps)"; then
        DEPS_METHOD="dpkg-shlibdeps"
    elif command -v readelf >/dev/null 2>&1; then
        DERIVED_DEPENDS="$(derive_deps_via_readelf)"
        DEPS_METHOD="readelf-fallback"
    fi
fi
[[ -z "$DERIVED_DEPENDS" ]] && DERIVED_DEPENDS="libc6"

# 6. Write DEBIAN control metadata and lifecycle maintainer scripts
mkdir -p "$PKGROOT/DEBIAN"

INSTALLED_KIB="$(du -sk "$PKGROOT" | awk '{print $1}')"

cat > "$PKGROOT/DEBIAN/control" <<EOF
Package: tripi
Version: ${DEB_VERSION}
Section: devel
Priority: optional
Architecture: ${DEB_ARCH}
Maintainer: ${MAINTAINER}
Installed-Size: ${INSTALLED_KIB}
Depends: ${DERIVED_DEPENDS}
Recommends: libvulkan1, mesa-vulkan-drivers
Suggests: vulkan-tools
Provides: libtripi-engine${SOVERSION} (= ${DEB_VERSION}), libtripi-dev (= ${DEB_VERSION})
Homepage: https://github.com/visorcraft/tripi
Description: TriPi C11 and Vulkan SPIR-V heterogeneous inference engine
 TriPi is a C11 and Vulkan SPIR-V 5-complex inference engine for CIX P1
 (Sky1 / CD8180) systems (Cortex-A720/A520, Zhouyi V3 NPU, Mali-G720 GPU,
 and Linlon VPU).
 .
 Installs TriPi binaries, versioned shared libraries (libtripi_engine.so.${SOVERSION},
 libtripi_runtime_int.so.${SOVERSION}, and sibling runtime libraries), public C11 headers,
 SPIR-V shaders, quantization recipes, static Web UI assets, relocatable pkg-config and
 CMake package files, and a least-privileged systemd service (tripi-server.service) with
 SendSIGKILL=no.
 .
 Optional hardware acceleration uses the CIX Sky1 Zhouyi V3 NPU kernel driver
 (/dev/aipu), Mali-G720 PanVK Vulkan driver (libvulkan1 + mesa-vulkan-drivers),
 and Linlon VPU (/dev/video0) with explicit opt-in systemd DeviceAllow= grants.
EOF

cat > "$PKGROOT/DEBIAN/conffiles" <<'EOF'
/etc/tripi/server.env
EOF

cat > "$PKGROOT/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "configure" ]; then
    if ! getent group tripi >/dev/null 2>&1; then
        groupadd --system tripi 2>/dev/null || true
    fi
    if ! getent passwd tripi >/dev/null 2>&1; then
        nologin_bin="/usr/sbin/nologin"
        [ -x "$nologin_bin" ] || nologin_bin="/sbin/nologin"
        [ -x "$nologin_bin" ] || nologin_bin="/bin/false"
        useradd --system --gid tripi --home-dir /var/lib/tripi \
            --no-create-home --shell "$nologin_bin" tripi 2>/dev/null || true
    fi
    if [ ! -d /var/lib/tripi ]; then
        mkdir -p /var/lib/tripi
        chown tripi:tripi /var/lib/tripi 2>/dev/null || true
        chmod 0750 /var/lib/tripi 2>/dev/null || true
    fi
    if command -v ldconfig >/dev/null 2>&1; then
        ldconfig || true
    fi
    if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
        systemctl daemon-reload >/dev/null 2>&1 || true
    fi
fi
exit 0
EOF

cat > "$PKGROOT/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "upgrade" ]; then
    if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
        # Graceful stop only: tripi-server.service sets KillSignal=SIGTERM,
        # SendSIGKILL=no, and TimeoutStopSec=45 to protect active CIX P1 GPUs.
        if systemctl is-active --quiet tripi-server.service 2>/dev/null; then
            systemctl stop tripi-server.service || true
        fi
    fi
fi
exit 0
EOF

cat > "$PKGROOT/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e

if command -v ldconfig >/dev/null 2>&1; then
    ldconfig || true
fi
if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
    systemctl daemon-reload >/dev/null 2>&1 || true
fi
exit 0
EOF

chmod 0755 "$PKGROOT/DEBIAN/postinst" "$PKGROOT/DEBIAN/prerm" "$PKGROOT/DEBIAN/postrm"

if command -v md5sum >/dev/null 2>&1; then
    (
        cd "$PKGROOT"
        find . -type f ! -path './DEBIAN/*' ! -path './etc/*' -print0 \
            | LC_ALL=C sort -z \
            | xargs -0 -r md5sum \
            | sed 's| \./| |' > "$PKGROOT/DEBIAN/md5sums"
    )
fi

# 7. Assemble .deb using dpkg-deb OR pure-POSIX ar + tar fallback
mkdir -p "$OUT_DIR"
OUT_DEB="$OUT_DIR/tripi_${DEB_VERSION}_${DEB_ARCH}.deb"
rm -f "$OUT_DEB" "${OUT_DEB}.sha256"

BUILD_METHOD=""
if [[ "$FORCE_POSIX_AR" -eq 0 ]] && command -v dpkg-deb >/dev/null 2>&1; then
    if dpkg-deb --help 2>&1 | grep -q -- '--root-owner-group'; then
        dpkg-deb --root-owner-group --build "$PKGROOT" "$OUT_DEB" >/dev/null
    else
        dpkg-deb --build "$PKGROOT" "$OUT_DEB" >/dev/null
    fi
    BUILD_METHOD="dpkg-deb"
else
    AR_WORK="$WORK/ar_deb"
    mkdir -p "$AR_WORK"
    printf '2.0\n' > "$AR_WORK/debian-binary"

    TAR_OWN_FLAGS=()
    if tar --version 2>/dev/null | grep -qi 'GNU tar'; then
        TAR_OWN_FLAGS=(--owner=0 --group=0 --numeric-owner --sort=name)
    fi

    (
        cd "$PKGROOT/DEBIAN"
        tar "${TAR_OWN_FLAGS[@]}" -czf "$AR_WORK/control.tar.gz" .
    )
    (
        cd "$PKGROOT"
        tar "${TAR_OWN_FLAGS[@]}" --exclude='./DEBIAN' -czf "$AR_WORK/data.tar.gz" .
    )
    (
        cd "$AR_WORK"
        ar rc "$OUT_DEB" debian-binary control.tar.gz data.tar.gz
    )
    BUILD_METHOD="posix-ar-tar"
fi

if command -v sha256sum >/dev/null 2>&1; then
    (
        cd "$OUT_DIR"
        sha256sum "$(basename "$OUT_DEB")" > "$(basename "$OUT_DEB").sha256"
    )
fi

echo "build_deb: OK out=$OUT_DEB arch=$DEB_ARCH method=$BUILD_METHOD deps_method=$DEPS_METHOD depends=[$DERIVED_DEPENDS]"
