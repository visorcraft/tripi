#!/usr/bin/env bash
# Time-bounded libFuzzer smoke run (if clang+libFuzzer available) or deterministic
# ASan+UBSan+LSan mutation fallback for TriPi parser fuzz targets (A5+A7).
#
# Optional modes:
#   --build-only <dir>   Build fuzz binaries into <dir> without running smoke loops (for `make fuzz`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
FUZZ_DIR="$ROOT/tests/fuzz"
TARGETS="${FUZZ_TARGETS:-json mkkv gguf safetensors http catalog auth grammar jinja upload manifest pdf}"
FUZZ_SECONDS="${FUZZ_SECONDS:-3}"
FUZZ_MUTATE_ITERS="${FUZZ_MUTATE_ITERS:-500}"
BUILD_ONLY_DIR=""

if [ "${1:-}" = "--build-only" ]; then
    BUILD_ONLY_DIR="${2:-$ROOT/build/fuzz}"
    mkdir -p "$BUILD_ONLY_DIR"
fi

TMP="$(mktemp -d /tmp/tripi_fuzz_smoke.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

OUT_DIR="${BUILD_ONLY_DIR:-$TMP/bin}"
mkdir -p "$OUT_DIR"

HAS_LIBFUZZER=0
FUZZ_CC="${FUZZ_CC:-clang}"
if command -v "$FUZZ_CC" >/dev/null 2>&1; then
    if printf 'int LLVMFuzzerTestOneInput(const unsigned char *d, unsigned long s){(void)d;(void)s;return 0;}\n' \
        | "$FUZZ_CC" -x c - -fsanitize=fuzzer,address,undefined -o "$TMP/lf_probe" >/dev/null 2>&1; then
        HAS_LIBFUZZER=1
    fi
fi

export ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:allocator_may_return_null=1:max_allocation_size_mb=64"
export UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1"

build_target() {
    local tgt="$1"
    local out="$2"
    local cc_bin="$3"
    local san_flag="$4"
    local extra_src=()
    if [ "$HAS_LIBFUZZER" -eq 0 ]; then
        extra_src=("$FUZZ_DIR/fuzz_replay_main.c")
    fi

    local cflags=(
        -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter
        -fno-omit-frame-pointer "$san_flag"
        "-I$ROOT/csrc"
    )

    case "$tgt" in
        json)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_json.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                -lm -o "$out"
            ;;
        mkkv)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_mkkv.c" \
                "$ROOT/csrc/tripi_mkkv.c" \
                -lm -o "$out"
            ;;
        gguf)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_gguf.c" \
                "$ROOT/csrc/tripi_gguf.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -o "$out"
            ;;
        safetensors)
            "$cc_bin" "${cflags[@]}" -DTRIPI_DETECT_STANDALONE "${extra_src[@]}" \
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
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_http.c" \
                "$ROOT/csrc/tripi_server_http.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_tools.c" \
                -lm -pthread -o "$out"
            ;;
        catalog)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_catalog.c" \
                "$ROOT/csrc/tripi_model_manager.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                "$ROOT/csrc/tripi_json.c" \
                -lm -pthread -o "$out"
            ;;
        auth)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_auth.c" \
                "$ROOT/csrc/tripi_auth.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -pthread -o "$out"
            ;;
        grammar)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_grammar.c" \
                "$ROOT/csrc/tripi_grammar.c" \
                "$ROOT/csrc/tripi_json.c" \
                -lm -o "$out"
            ;;
        jinja)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_jinja.c" \
                "$ROOT/csrc/tripi_jinja.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -o "$out"
            ;;
        upload)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
                "$FUZZ_DIR/fuzz_upload.c" \
                "$ROOT/csrc/tripi_upload.c" \
                "$ROOT/csrc/tripi_auth.c" \
                "$ROOT/csrc/tripi_strict_cfg.c" \
                "$ROOT/csrc/tripi_json.c" \
                "$ROOT/csrc/tripi_hash.c" \
                -lm -pthread -o "$out"
            ;;
        manifest)
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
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
            "$cc_bin" "${cflags[@]}" "${extra_src[@]}" \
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

if [ "$HAS_LIBFUZZER" -eq 1 ]; then
    CC_USE="$FUZZ_CC"
    SAN_USE="-fsanitize=fuzzer,address,undefined"
    MODE="libFuzzer ($CC_USE, ${FUZZ_SECONDS}s/target)"
else
    CC_USE="${CC:-gcc}"
    SAN_USE="-fsanitize=address,undefined"
    MODE="deterministic-mutation ($CC_USE, ${FUZZ_MUTATE_ITERS} iters/target)"
fi

echo "== [fuzz-smoke] mode=$MODE targets=($TARGETS)"
for tgt in $TARGETS; do
    bin="$OUT_DIR/fuzz_${tgt}"
    build_target "$tgt" "$bin" "$CC_USE" "$SAN_USE"
    if [ -n "$BUILD_ONLY_DIR" ]; then
        echo "  built $bin"
        continue
    fi
    corpus="$FUZZ_DIR/corpus/$tgt"
    if [ "$HAS_LIBFUZZER" -eq 1 ]; then
        work_corpus="$TMP/corpus_${tgt}"
        mkdir -p "$work_corpus"
        cp -a "$corpus"/. "$work_corpus"/
        echo "== [libFuzzer] fuzz_${tgt} (${FUZZ_SECONDS}s)"
        (
            ulimit -t 60 2>/dev/null || true
            "$bin" "$work_corpus" \
                -max_total_time="$FUZZ_SECONDS" \
                -rss_limit_mb=1024 \
                -max_len=65536 \
                -artifact_prefix="$TMP/crash_${tgt}_" \
                -print_final_stats=1 \
                >/dev/null 2>"$TMP/lf_${tgt}.log" || {
                    cat "$TMP/lf_${tgt}.log" >&2
                    exit 1
                }
        )
        grep -E 'stat::number_of_executed_units|stat::peak_rss_mb|Done ' "$TMP/lf_${tgt}.log" | tail -n 5 || true
    else
        (
            ulimit -t 60 2>/dev/null || true
            "$bin" --mutate "$FUZZ_MUTATE_ITERS" 4242 "$corpus"
        )
    fi
done

if [ -n "$BUILD_ONLY_DIR" ]; then
    echo "fuzz build: ALL BUILT in $BUILD_ONLY_DIR ($MODE)"
else
    echo "run_fuzz_smoke: ALL PASS ($MODE)"
fi
