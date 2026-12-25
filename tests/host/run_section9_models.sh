#!/usr/bin/env bash
# run_section9_models.sh - Host unit tests for Section 9 models under ASan+UBSan
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CC="${CC:-cc}"
CFLAGS="-std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -I${ROOT}/csrc"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

echo "== [1/3] Bonsai 2 (2B/4B/9B) Vision =="
$CC $CFLAGS \
    "${ROOT}/tests/host/test_bonsai2_vision.c" \
    "${ROOT}/csrc/tripi_mm.c" \
    "${ROOT}/csrc/tripi_backend_bind.c" \
    "${ROOT}/csrc/tripi_gguf.c" \
    "${ROOT}/csrc/tripi_json.c" \
    "${ROOT}/csrc/tripi_tokenizer.c" \
    "${ROOT}/csrc/tripi_png.c" \
    "${ROOT}/csrc/tripi_hash.c" \
    -lm -ldl -lpthread -o "${TMPDIR}/test_bonsai2_vision"
"${TMPDIR}/test_bonsai2_vision"

echo "== [2/3] Nemotron-Labs-Cascade-3-30B-A3B (nemotron_h_moe) =="
$CC $CFLAGS \
    "${ROOT}/tests/host/test_nemotron_cascade3.c" \
    "${ROOT}/csrc/tripi_nemotron_h.c" \
    "${ROOT}/csrc/tripi_executor.c" \
    "${ROOT}/csrc/tripi_gguf.c" \
    "${ROOT}/csrc/tripi_hash.c" \
    -lm -lpthread -o "${TMPDIR}/test_nemotron_cascade3"
"${TMPDIR}/test_nemotron_cascade3"

echo "== [3/3] Ideogram 4 Single-Stream DiT + FLUX.2 VAE =="
$CC $CFLAGS \
    "${ROOT}/tests/host/test_ideogram4.c" \
    "${ROOT}/csrc/tripi_ideogram4.c" \
    "${ROOT}/csrc/tripi_executor.c" \
    "${ROOT}/csrc/tripi_png.c" \
    "${ROOT}/csrc/tripi_json.c" \
    -lm -lpthread -o "${TMPDIR}/test_ideogram4"
"${TMPDIR}/test_ideogram4"

echo "ALL SECTION 9 MODEL HOST TESTS PASSED"
