#!/usr/bin/env bash
# Host-native ASan+UBSan+LSan end-to-end integration test for Cascade-3 (nemotron_h_moe)
# and Ideogram 4 (TriPiIdeogram4) wiring.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_wire_models_run.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

CC="${CC:-gcc}"
SRCS=(
    "$ROOT/csrc/tripi_config.c"
    "$ROOT/csrc/tripi_req_opts.c"
    "$ROOT/csrc/tripi_head_select.c"
    "$ROOT/csrc/tripi_spec_prefill.c"
    "$ROOT/csrc/tripi_registry.c"
    "$ROOT/csrc/tripi_gguf.c"
    "$ROOT/csrc/tripi_hash.c"
    "$ROOT/csrc/tripi_json.c"
    "$ROOT/csrc/tripi_tokenizer.c"
    "$ROOT/csrc/tripi_stop_match.c"
    "$ROOT/csrc/tripi_sampler.c"
    "$ROOT/csrc/tripi_pld.c"
    "$ROOT/csrc/tripi_tools.c"
    "$ROOT/csrc/tripi_planner.c"
    "$ROOT/csrc/tripi_placement.c"
    "$ROOT/csrc/tripi_png.c"
    "$ROOT/csrc/tripi_executor.c"
    "$ROOT/csrc/tripi_nemotron_h.c"
    "$ROOT/csrc/tripi_ideogram4.c"
    "$ROOT/csrc/tripi_server_http.c"
    "$ROOT/csrc/tripi_ollama.c"
    "$ROOT/csrc/tripi_generate.c"
    "$ROOT/csrc/tripi_engine_c.c"
    "$ROOT/tests/host/test_wire_models.c"
)

probe_objs=()
for s in "${SRCS[@]}"; do
    b="$(basename "$s" .c)"
    "$CC" -std=gnu11 -O1 -I"$ROOT/csrc" -c "$s" -o "$TMP/${b}.probe.o"
    probe_objs+=("$TMP/${b}.probe.o")
done

comm -23 \
    <(nm -u "${probe_objs[@]}" | awk '/ U /{print $2}' | grep '^tripi_' | sort -u) \
    <(nm -g --defined-only "${probe_objs[@]}" | awk 'NF==3 && $2 ~ /^[TDRB]$/{print $3}' | sort -u) \
    > "$TMP/undef.txt"

{
    echo '#include <stdbool.h>'
    echo '#include <stdint.h>'
    echo '#include <stdio.h>'
    echo '#include <stdlib.h>'
    echo 'uint32_t tripi_v4_abi_version(void) { return 0x00040000u; }'
    echo 'void tripi_runtime_config_default(void *c) { (void)c; }'
    echo 'int  tripi_runtime_create(const void *c, void **o) { (void)c; if (o) *o = (void *)(uintptr_t)1u; return 0; }'
    echo 'void tripi_runtime_destroy(void *r) { (void)r; }'
    echo 'void tripi_runtime_restore_caller_affinity(void *r) { (void)r; }'
    echo 'bool tripi_pixel_is_model_path(const char *p) { (void)p; return false; }'
    echo 'bool tripi_eng_arch_supports_tnpu_moe(const char *a) { (void)a; return false; }'
    echo 'bool tripi_eng_gguf_has_loopres_tensors(const void *g) { (void)g; return false; }'
    echo 'bool tripi_eng_gpu_head_wants_q4(const void *t, bool h) { (void)t; (void)h; return false; }'
    echo 'bool tripi_eng_discover_dense27b_cache(const void *e, char out[1024]) { (void)e; if (out) out[0] = 0; return false; }'
    echo 'void tripi_eng_free_gpu_shared(void *e) { (void)e; }'
    echo 'void tripi_solospec_detach(void) {}'
    echo 'void tripi_solospec_close(void *p) { (void)p; }'
    echo 'void tripi_drafter_close(void *p) { (void)p; }'
    echo 'void tripi_zaya_heads_close(void *p) { (void)p; }'
    echo 'void tripi_lora_close(void *p) { (void)p; }'
    echo 'void tripi_pack_cache_close(void *p) { (void)p; }'
    while IFS= read -r sym; do
        [ -z "$sym" ] && continue
        case "$sym" in
            tripi_v4_abi_version|tripi_runtime_config_default|tripi_runtime_create|\
            tripi_runtime_destroy|tripi_runtime_restore_caller_affinity|tripi_pixel_is_model_path|\
            tripi_eng_arch_supports_tnpu_moe|tripi_eng_gguf_has_loopres_tensors|tripi_eng_gpu_head_wants_q4|\
            tripi_eng_discover_dense27b_cache|tripi_eng_free_gpu_shared|\
            tripi_solospec_detach|tripi_solospec_close|tripi_drafter_close|\
            tripi_zaya_heads_close|tripi_lora_close|tripi_pack_cache_close)
                continue ;;
        esac
        echo "void ${sym}(void) { fprintf(stderr, \"UNSTUBBED: ${sym}\\n\"); abort(); }"
    done < "$TMP/undef.txt"
} > "$TMP/stubs.c"

echo "== [asan+ubsan+lsan] compiling & running test_wire_models"
"$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
    -fno-omit-frame-pointer -fsanitize=address,undefined \
    -I"$ROOT/csrc" "${SRCS[@]}" "$TMP/stubs.c" -ldl -lm -pthread \
    -o "$TMP/test_wire_models_asan"

ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "$TMP/test_wire_models_asan"

echo "test_wire_models: ALL PASS (ASan+UBSan+LSan)"
