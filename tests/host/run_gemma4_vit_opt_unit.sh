#!/usr/bin/env bash
set -euo pipefail

REQUIRE_ARM64="${TRIPI_REQUIRE_ARM64:-0}"
for arg in "$@"; do
    case "$arg" in
        --require-arm64) REQUIRE_ARM64=1 ;;
    esac
done

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

TMPBIN="$(mktemp -d /tmp/tripi_g4_vit_opt_XXXXXX)"
trap 'rm -rf "$TMPBIN"' EXIT

G4_SRCS=(
    tests/host/test_gemma4_vit_opt_unit.c
    csrc/tripi_gemma4.c
    csrc/tripi_g4_kernels.c
    csrc/tripi_executor.c
    csrc/tripi_gguf.c
    csrc/tripi_json.c
    csrc/tripi_mkkv.c
    csrc/tripi_spec_prefill.c
    csrc/tripi_hash.c
)

echo "=== [1/3] Gemma-4 Opt Unit & Parity Suite (ASan + UBSan + LSan) ==="
gcc -O2 -g -std=gnu11 -Wall -Wextra -Werror -DTRIPI_G4_UNIT_TEST \
    -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer \
    -Icsrc "${G4_SRCS[@]}" -lm -lpthread -ldl \
    -o "$TMPBIN/test_g4_asan"
UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" timeout 120 "$TMPBIN/test_g4_asan"

echo "=== [2/3] Gemma-4 Opt Unit & Parity Suite (TSan) ==="
gcc -O2 -g -std=gnu11 -Wall -Wextra -Werror -DTRIPI_G4_UNIT_TEST \
    -fsanitize=thread -fno-omit-frame-pointer \
    -Icsrc "${G4_SRCS[@]}" -lm -lpthread -ldl \
    -o "$TMPBIN/test_g4_tsan"
timeout 120 "$TMPBIN/test_g4_tsan"

echo "=== [3/3] Gemma4V ViT Real AArch64 NEON+BFMMLA Parity Suite (zig cc + qemu-aarch64) ==="
VK_INC=""
if [ -f /usr/include/vulkan/vulkan.h ]; then
    VK_INC="/usr/include"
elif [ -n "${TRIPI_VULKAN_INCLUDE_DIR:-}" ] && [ -f "${TRIPI_VULKAN_INCLUDE_DIR}/vulkan/vulkan.h" ]; then
    VK_INC="${TRIPI_VULKAN_INCLUDE_DIR}"
else
    for cand in "$HOME"/.local/share/flatpak/runtime/org.freedesktop.Sdk/*/*/active/files/include \
                "$HOME"/.local/share/flatpak/runtime/org.freedesktop.Sdk/*/*/*/files/include; do
        if [ -f "$cand/vulkan/vulkan.h" ]; then
            VK_INC="$cand"
            break
        fi
    done
fi

if [ -n "$VK_INC" ] && command -v zig >/dev/null 2>&1 && command -v qemu-aarch64 >/dev/null 2>&1; then
    echo "  Using staged Vulkan headers from: $VK_INC"
    mkdir -p "$TMPBIN/vk_inc"
    ln -s "$VK_INC/vulkan" "$TMPBIN/vk_inc/vulkan"
    [ -d "$VK_INC/vk_video" ] && ln -s "$VK_INC/vk_video" "$TMPBIN/vk_inc/vk_video"
    zig cc -target aarch64-linux-musl -mcpu=cortex_a720 \
        -O2 -g -UNDEBUG -std=gnu11 -Wall -Wextra -Werror \
        -Icsrc -c csrc/tripi_vk_common.c -o "$TMPBIN/tripi_vk_common.o"
    zig cc -target aarch64-linux-musl -mcpu=cortex_a720 -static \
        -O2 -g -UNDEBUG -std=gnu11 -Wall -Wextra -Werror \
        -Icsrc -I"$TMPBIN/vk_inc" \
        tests/host/test_vision_arm64_parity.c \
        csrc/tripi_vision.c \
        csrc/tripi_executor.c \
        "$TMPBIN/tripi_vk_common.o" \
        -lm -lpthread \
        -o "$TMPBIN/test_vis_arm64"
    timeout 60 qemu-aarch64 -cpu max "$TMPBIN/test_vis_arm64"
elif [ "$REQUIRE_ARM64" = "1" ]; then
    echo "  FAIL: AArch64 ViT parity required (--require-arm64) but missing vulkan.h, zig, or qemu-aarch64"
    exit 1
else
    echo "  SKIP: optional AArch64 ViT parity (missing vulkan.h, zig, or qemu-aarch64; pass --require-arm64 to fail)"
fi

echo "=== ALL GEMMA-4 & GEMMA4V OPT SUITES PASSED ==="
