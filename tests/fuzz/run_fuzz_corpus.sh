#!/usr/bin/env bash
# Deterministic portable ASan+UBSan+LSan corpus replay for TriPi parser fuzz targets (A5+A7).
# Requires no sockets, hardware accelerators, or model downloads.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
FUZZ_DIR="$ROOT/tests/fuzz"
CC="${CC:-gcc}"
TARGETS="${FUZZ_TARGETS:-json mkkv gguf safetensors http catalog auth grammar jinja upload manifest pdf}"

TMP="$(mktemp -d /tmp/tripi_fuzz_corpus.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

COMMON_CFLAGS=(
    -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter
    -fno-omit-frame-pointer -fsanitize=address,undefined
    "-I$ROOT/csrc"
)

export ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:allocator_may_return_null=1:max_allocation_size_mb=64"
export UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1"

build_target() {
    local tgt="$1"
    local out="$2"
    case "$tgt" in
        json)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_json.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                -lm -o "$out"
            ;;
        mkkv)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_mkkv.c" \
                "$ROOT/csrc/tripi_mkkv.c" \
                -lm -o "$out"
            ;;
        gguf)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_gguf.c" \
                "$ROOT/csrc/tripi_gguf.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -o "$out"
            ;;
        safetensors)
            "$CC" "${COMMON_CFLAGS[@]}" -DTRIPI_DETECT_STANDALONE \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_safetensors.c" \
                "$ROOT/csrc/tripi_safetensors.c" \
                "$ROOT/csrc/tripi_lora.c" \
                "$ROOT/csrc/tripi_detect.c" \
                "$ROOT/csrc/tripi_gguf.c" \
                "$ROOT/csrc/tripi_hash.c" \
                "$ROOT/csrc/tripi_json.c" \
                -lm -pthread -o "$out"
            ;;
        http)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_http.c" \
                "$ROOT/csrc/tripi_server_http.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_tools.c" \
                -lm -pthread -o "$out"
            ;;
        catalog)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_catalog.c" \
                "$ROOT/csrc/tripi_model_manager.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                "$ROOT/csrc/tripi_json.c" \
                -lm -pthread -o "$out"
            ;;
        auth)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_auth.c" \
                "$ROOT/csrc/tripi_auth.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -pthread -o "$out"
            ;;
        grammar)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_grammar.c" \
                "$ROOT/csrc/tripi_grammar.c" \
                "$ROOT/csrc/tripi_json.c" \
                -lm -o "$out"
            ;;
        jinja)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_jinja.c" \
                "$ROOT/csrc/tripi_jinja.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -o "$out"
            ;;
        upload)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_upload.c" \
                "$ROOT/csrc/tripi_upload.c" \
                "$ROOT/csrc/tripi_auth.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -pthread -o "$out"
            ;;
        manifest)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_manifest.c" \
                "$ROOT/csrc/tripi_ollama_hub.c" \
                "$ROOT/csrc/tripi_upload.c" \
                "$ROOT/csrc/tripi_model_manager.c" \
                "$ROOT/csrc/tripi_lora_registry.c" \
                "$ROOT/csrc/tripi_req_opts.c" \
                "$ROOT/csrc/tripi_auth.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                "$ROOT/csrc/tripi_server_http.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_hash.c" \
                "$ROOT/csrc/tripi_tools.c" \
                -lm -pthread -o "$out"
            ;;
        pdf)
            "$CC" "${COMMON_CFLAGS[@]}" \
                "$FUZZ_DIR/fuzz_replay_main.c" \
                "$FUZZ_DIR/fuzz_pdf.c" \
                "$ROOT/csrc/tripi_pdf.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -o "$out"
            ;;
        *)
            echo "error: unknown fuzz target '$tgt'" >&2
            exit 2
            ;;
    esac
}

echo "== [fuzz-corpus] CC=$CC targets=($TARGETS)"
for tgt in $TARGETS; do
    corpus="$FUZZ_DIR/corpus/$tgt"
    if [ ! -d "$corpus" ]; then
        echo "FAIL: missing corpus directory $corpus" >&2
        exit 1
    fi
    bin="$TMP/fuzz_${tgt}_replay"
    build_target "$tgt" "$bin"
    (
        ulimit -t 60 2>/dev/null || true
        "$bin" "$corpus"
    )
done

echo "run_fuzz_corpus: ALL PASS (ASan+UBSan+LSan)"
