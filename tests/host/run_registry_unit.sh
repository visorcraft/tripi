#!/usr/bin/env bash
# Host-native ASan+UBSan(+LSan) and TSan runner for tests/test_registry.c (R7)
# and tests/host/test_registry_strict_unit.c (Phase 4 E1).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_reg_unit.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

CC="${CC:-gcc}"

# ---------------------------------------------------------------------------
# Suite 1: tests/test_registry.c (registry conformance, W6a, synthetic ops)
# ---------------------------------------------------------------------------
SRCS=(
    "$ROOT/csrc/tripi_config.c"
    "$ROOT/csrc/tripi_registry.c"
    "$ROOT/csrc/tripi_engine_c.c"
    "$ROOT/tests/test_registry.c"
)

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

# ---------------------------------------------------------------------------
# Suite 2: tests/host/test_registry_strict_unit.c (E1 strict arch & layout)
# ---------------------------------------------------------------------------
STRICT_SRCS=(
    "$ROOT/csrc/tripi_config.c"
    "$ROOT/csrc/tripi_registry.c"
    "$ROOT/csrc/tripi_gguf.c"
    "$ROOT/csrc/tripi_hash.c"
    "$ROOT/csrc/tripi_json.c"
    "$ROOT/csrc/tripi_tokenizer.c"
    "$ROOT/csrc/tripi_pld.c"
    "$ROOT/csrc/tripi_planner.c"
    "$ROOT/csrc/tripi_placement.c"
    "$ROOT/csrc/tripi_engine_c.c"
    "$ROOT/tests/host/test_registry_strict_unit.c"
)

strict_probe_objs=()
for s in "${STRICT_SRCS[@]}"; do
    b="$(basename "$s" .c)"
    "$CC" -std=gnu11 -O1 -I"$ROOT/csrc" -c "$s" -o "$TMP/strict_${b}.probe.o"
    strict_probe_objs+=("$TMP/strict_${b}.probe.o")
done

comm -23 \
    <(nm -u "${strict_probe_objs[@]}" | awk '/ U /{print $2}' | grep '^tripi_' | sort -u) \
    <(nm -g --defined-only "${strict_probe_objs[@]}" | awk 'NF==3 && $2 ~ /^[TDRB]$/{print $3}' | sort -u) \
    > "$TMP/strict_undef.txt"

{
    cat <<'EOF'
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int g_stub_v2_pool_calls      = 0;
int g_stub_dense_load_calls   = 0;
int g_stub_moe_load_calls     = 0;
int g_stub_qwen4_load_calls   = 0;
int g_stub_gptoss_load_calls  = 0;
int g_stub_gemma4_open_calls  = 0;
int g_stub_flung_open_calls   = 0;
int g_stub_device_probe_calls = 0;

uint32_t tripi_v4_abi_version(void) { return 0x00040000u; }
void tripi_runtime_config_default(void *cfg) { (void)cfg; }
int  tripi_runtime_create(const void *cfg, void **out) {
    (void)cfg;
    g_stub_v2_pool_calls++;
    if (out) *out = (void *)(uintptr_t)0x1u;
    return 0;
}
void tripi_runtime_destroy(void *rt) { (void)rt; }
int  tripi_runtime_set_active_threads(void *rt, int n) { (void)rt; return n; }
void tripi_runtime_restore_caller_affinity(void *rt) { (void)rt; }
bool tripi_pixel_is_model_path(const char *p) { (void)p; return false; }
int  tripi_eng_load_dense_gqa(void *e) { (void)e; g_stub_dense_load_calls++; return -1; }
int  tripi_eng_load_moe_family(void *e) { (void)e; g_stub_moe_load_calls++; return -1; }
int  tripi_eng_load_qwen4(void *e) { (void)e; g_stub_qwen4_load_calls++; return -1; }
int  tripi_eng_load_gptoss(void *e) { (void)e; g_stub_gptoss_load_calls++; return -1; }
void *tripi_gemma4_open(const char *d, void *g, const char *s, bool a, char *e, size_t c) {
    (void)d; (void)g; (void)s; (void)a; (void)e; (void)c;
    g_stub_gemma4_open_calls++;
    return NULL;
}
void *tripi_flung_open_gguf(void *g, const void *cfg, char *e, size_t c) {
    (void)g; (void)cfg; (void)e; (void)c;
    g_stub_flung_open_calls++;
    return NULL;
}
bool tripi_eng_discover_gemma4_cache(const void *e, char out[1024]) {
    (void)e; if (out) out[0] = 0; g_stub_device_probe_calls++; return false;
}
bool tripi_eng_discover_dense27b_cache(const void *e, char out[1024]) {
    (void)e; if (out) out[0] = 0; g_stub_device_probe_calls++; return false;
}
int  tripi_eng_init_gpu_head(void *e, const void *t, float f) {
    (void)e; (void)t; (void)f; g_stub_device_probe_calls++; return -1;
}
bool tripi_eng_gpu_head_wants_q4(const void *t, bool h) { (void)t; (void)h; return false; }
bool tripi_eng_arch_supports_tnpu_moe(const char *a) { (void)a; return false; }
void tripi_eng_free_gpu_shared(void *e) { (void)e; }
void tripi_solospec_detach(void) {}
void tripi_solospec_close(void *p) { (void)p; }
void tripi_drafter_close(void *p) { (void)p; }
void tripi_zaya_heads_close(void *p) { (void)p; }
void tripi_lora_close(void *p) { (void)p; }
void tripi_pack_cache_close(void *p) { (void)p; }
EOF
    while IFS= read -r sym; do
        [ -z "$sym" ] && continue
        case "$sym" in
            tripi_v4_abi_version|tripi_runtime_config_default|tripi_runtime_create|\
            tripi_runtime_destroy|tripi_runtime_set_active_threads|\
            tripi_runtime_restore_caller_affinity|tripi_pixel_is_model_path|\
            tripi_eng_load_dense_gqa|tripi_eng_load_moe_family|\
            tripi_eng_load_qwen4|tripi_eng_load_gptoss|\
            tripi_gemma4_open|tripi_flung_open_gguf|\
            tripi_eng_discover_gemma4_cache|tripi_eng_discover_dense27b_cache|\
            tripi_eng_init_gpu_head|tripi_eng_gpu_head_wants_q4|\
            tripi_eng_arch_supports_tnpu_moe|tripi_eng_free_gpu_shared|\
            tripi_solospec_detach|tripi_solospec_close|tripi_drafter_close|\
            tripi_zaya_heads_close|tripi_lora_close|tripi_pack_cache_close)
                continue ;;
        esac
        echo "void ${sym}(void) { fprintf(stderr, \"UNSTUBBED: ${sym}\\n\"); abort(); }"
    done < "$TMP/strict_undef.txt"
} > "$TMP/strict_stubs.c"

run_strict_pass() {
    local label="$1"; shift
    local bin="$TMP/test_registry_strict_${label}"
    echo "== [$label] compiling & running test_registry_strict_unit"
    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter "$@" \
        -fno-omit-frame-pointer -I"$ROOT/csrc" \
        "${STRICT_SRCS[@]}" "$TMP/strict_stubs.c" -ldl -lm -pthread -o "$bin"
    "$bin"
}

ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    run_strict_pass asan -fsanitize=address,undefined

TSAN_OPTIONS=halt_on_error=1 \
    run_strict_pass tsan -fsanitize=thread

echo "test_registry_unit: ALL PASS"
