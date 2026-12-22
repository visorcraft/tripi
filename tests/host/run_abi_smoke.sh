#!/usr/bin/env bash
# Host-native R4a / A3 public libtripi_engine ABI, SONAME, symbol versioning,
# partial-linkage environment, preserved v1.0 legacy binary compatibility,
# $ORIGIN RPATH, install/uninstall, and external C client smoke test (release + ASan/UBSan).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_abi_smoke.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

CC="${CC:-gcc}"
SOVERSION=1
MAP="$ROOT/csrc/exports/libtripi_engine.map"

# 1. Static contract checks: no wildcards in any global: block, local: * present,
#    no *_for_test or tripi_eng_* leaked into public headers/map, v1.1 symbols listed.
echo "== Checking export map and public headers for wildcards, version nodes, and test hooks"
if awk '
    /global:/ { in_global = 1; next }
    /local:/  { in_global = 0; next }
    /\}[[:space:]]*[^;]*;/ { in_global = 0; next }
    in_global { print }
' "$MAP" | sed 's|/\*[^*]*\*/||g' | grep -q '\*'; then
    echo "FAIL: wildcard found in global section of $MAP" >&2
    exit 1
fi
if ! awk '/local:/,/};/' "$MAP" | grep -q '\*;'; then
    echo "FAIL: local: *; hiding rule missing from $MAP" >&2
    exit 1
fi
if grep -qE 'for_test|tripi_eng_' "$MAP" "$ROOT/csrc/tripi_engine_abi.h"; then
    echo "FAIL: internal or test hook leaked into public ABI map/header" >&2
    exit 1
fi
if grep -q 'for_test' "$ROOT/csrc/tripi_v2.h"; then
    echo "FAIL: test hook leaked into tripi_v2.h" >&2
    exit 1
fi
for sym in tripi_abi_config_default_sized tripi_abi_gen_params_default_sized \
           tripi_abi_gen_options_default_sized tripi_abi_engine_generate_ids_ex \
           tripi_abi_engine_vocab_size tripi_abi_engine_encode \
           tripi_abi_engine_decode tripi_abi_engine_decode_piece; do
    if ! grep -q "${sym};" "$MAP"; then
        echo "FAIL: v1.1/v1.2 ABI symbol ${sym} missing from $MAP" >&2
        exit 1
    fi
done

# 2. Partial-linkage host-native libtripi_engine.so.1 sources (includes real GGUF + tokenizer)
ENGINE_SRCS=(
    "$ROOT/csrc/tripi_config.c"
    "$ROOT/csrc/tripi_registry.c"
    "$ROOT/csrc/tripi_req_opts.c"
    "$ROOT/csrc/tripi_head_select.c"
    "$ROOT/csrc/tripi_spec_prefill.c"
    "$ROOT/csrc/tripi_engine_c.c"
    "$ROOT/csrc/tripi_engine_abi.c"
    "$ROOT/csrc/tripi_sampler.c"
    "$ROOT/csrc/tripi_tokenizer.c"
    "$ROOT/csrc/tripi_gguf.c"
    "$ROOT/csrc/tripi_hash.c"
)

# Extract TRIPI_V2_ABI_VERSION dynamically so partial-linkage stub matches tripi_v2.h
V2_ABI_VER="$(sed -n 's/^#define[[:space:]]\+TRIPI_V2_ABI_VERSION[[:space:]]\+\(0x[0-9a-fA-F]\+u\?\)/\1/p' "$ROOT/csrc/tripi_v2.h" | head -n 1)"
V2_ABI_VER="${V2_ABI_VER:-0x00040000u}"

build_and_test() {
    local label="$1"; shift
    local extra_flags=("$@")
    local work="$TMP/$label"
    local stage="$work/stage"
    mkdir -p "$work/obj" "$work/v10" "$stage/usr/local/bin" "$stage/usr/local/lib" "$stage/usr/local/include/tripi"

    local objs=()
    for s in "${ENGINE_SRCS[@]}"; do
        local b="$(basename "$s" .c)"
        "$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter \
            "${extra_flags[@]}" -I"$ROOT/csrc" -c "$s" -o "$work/obj/${b}.o"
        objs+=("$work/obj/${b}.o")
    done

    # Stub only the backend/GGUF symbols not compiled into this partial-linkage host slice
    comm -23 \
        <(nm -u "${objs[@]}" | awk '/ U /{print $2}' | grep '^tripi_' | sort -u) \
        <(nm -g --defined-only "${objs[@]}" | awk 'NF==3 && $2 ~ /^[TDRB]$/{print $3}' | sort -u) \
        > "$work/undef.txt"
    # Typed partial-linkage overrides (compiled with real headers)
    cat > "$work/stubs_typed.c" <<EOF
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "tripi_engine_c.h"
#include "tripi_req_opts.h"

uint32_t tripi_v2_abi_version(void) { return ${V2_ABI_VER}; }
bool tripi_pixel_is_model_path(const char *p) { (void)p; return false; }

/* Partial-linkage synthetic-compatible generate_ids driven via engine prefill/step ops */
int tripi_engine_generate_ids(TriPiEngine *eng,
                              const int32_t *prompt_ids, int n_prompt,
                              const TriPiGenParams *params,
                              TriPiTokenCallback cb, void *cb_user,
                              int32_t **out_ids_opt, int *out_n_ids_opt,
                              TriPiGenStats *out_stats) {
    if (!eng || !prompt_ids || n_prompt <= 0) return -1;
    int max_new = (params && params->max_new > 0) ? params->max_new : 4;
    if (max_new > 16) max_new = 16;
    int32_t tok = -1;
    if (tripi_engine_prefill_ex(eng, prompt_ids, n_prompt, 0, true, NULL, &tok) != 0 || tok < 0) {
        return -1;
    }
    int32_t *ids = (int32_t *)malloc((size_t)max_new * sizeof(int32_t));
    if (!ids) return -1;
    int emitted = 0;
    for (int i = 0; i < max_new; i++) {
        ids[emitted++] = tok;
        if (cb && cb(tok, "x", 1u, cb_user) != 0) break;
        if (i + 1 < max_new) {
            int32_t nt = -1;
            if (tripi_engine_step_ex(eng, tok, n_prompt + i, NULL, &nt) != 0 || nt < 0) {
                free(ids);
                return -1;
            }
            tok = nt;
        }
    }
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->prompt_tokens    = n_prompt;
        out_stats->generated_tokens = emitted;
        out_stats->prefill_s        = 0.005;
        out_stats->decode_s         = 0.010;
        out_stats->pp_tps           = (double)n_prompt / 0.005;
        out_stats->decode_tps       = (double)emitted / 0.010;
        out_stats->ttft_ms          = 5.0;
        memcpy(out_stats->finish_reason, "length", 7u);
    }
    if (out_ids_opt) {
        *out_ids_opt = ids;
        if (out_n_ids_opt) *out_n_ids_opt = emitted;
    } else {
        if (out_n_ids_opt) *out_n_ids_opt = emitted;
        free(ids);
    }
    return 0;
}

int tripi_engine_generate_ids_opts(TriPiEngine *eng,
                                   const int32_t *prompt_ids, int n_prompt,
                                   const TriPiGenParams *params,
                                   const TriPiReqOptions *opts,
                                   TriPiTokenCallback cb, void *cb_user,
                                   int32_t **out_ids_opt, int *out_n_ids_opt,
                                   TriPiGenStats *out_stats) {
    (void)opts;
    return tripi_engine_generate_ids(eng, prompt_ids, n_prompt, params,
                                     cb, cb_user,
                                     out_ids_opt, out_n_ids_opt, out_stats);
}
EOF
    "$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter \
        -I"$ROOT/csrc" "${extra_flags[@]}" -c "$work/stubs_typed.c" -o "$work/obj/stubs_typed.o"
    objs+=("$work/obj/stubs_typed.o")

    {
        while IFS= read -r sym; do
            [ -z "$sym" ] && continue
            case "$sym" in
                tripi_v2_abi_version|tripi_pixel_is_model_path|tripi_engine_generate_ids|tripi_engine_generate_ids_opts)
                    continue ;;
            esac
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

    # Verify ELF SONAME, RPATH/RUNPATH, symbol version nodes, and dynamic symbol hygiene
    local dyn_out ver_out nm_out
    dyn_out="$(readelf -d "$work/libtripi_engine.so.${SOVERSION}")"
    ver_out="$(readelf -V "$work/libtripi_engine.so.${SOVERSION}")"
    nm_out="$(nm -D --defined-only "$work/libtripi_engine.so.${SOVERSION}")"
    grep -q "SONAME.*\[libtripi_engine.so.${SOVERSION}\]" <<< "$dyn_out"
    grep -q '\$ORIGIN:\$ORIGIN/../lib' <<< "$dyn_out"
    grep -q 'TRIPI_ENGINE_1\.0' <<< "$ver_out"
    grep -q 'TRIPI_ENGINE_1\.1' <<< "$ver_out"
    grep -q 'TRIPI_ENGINE_1\.2' <<< "$ver_out"
    if grep -qE 'for_test|tripi_eng_' <<< "$nm_out"; then
        echo "FAIL ($label): internal or test-hook symbol leaked in libtripi_engine.so" >&2
        exit 1
    fi
    for sym in tripi_engine_abi_version tripi_engine_check_abi \
               tripi_abi_config_default_sized tripi_abi_gen_params_default_sized \
               tripi_abi_gen_options_default_sized tripi_abi_engine_generate_ids_ex \
               tripi_abi_engine_vocab_size tripi_abi_engine_encode \
               tripi_abi_engine_decode tripi_abi_engine_decode_piece; do
        if ! grep -q " ${sym}@" <<< "$nm_out"; then
            echo "FAIL ($label): expected dynamic symbol ${sym} missing from libtripi_engine.so" >&2
            exit 1
        fi
    done

    # Stage installed headers + library (exact Makefile install layout)
    install -m 0755 "$work/libtripi_engine.so.${SOVERSION}" "$stage/usr/local/lib/"
    ln -sf "libtripi_engine.so.${SOVERSION}" "$stage/usr/local/lib/libtripi_engine.so"
    install -m 0644 "$ROOT/csrc/tripi_version.h" "$ROOT/csrc/tripi_engine_abi.h" \
        "$stage/usr/local/include/tripi/"

    # 3. Compile external v1.2 C client strictly against installed headers ONLY (no -Icsrc!)
    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror "${extra_flags[@]}" \
        -I"$stage/usr/local/include/tripi" \
        "$ROOT/tests/test_abi_client.c" \
        -L"$stage/usr/local/lib" -Wl,-rpath,'$ORIGIN/../lib' -ltripi_engine \
        -o "$stage/usr/local/bin/test_abi_client"

    # Run from /tmp with LD_LIBRARY_PATH unset to prove $ORIGIN/../lib RPATH works
    echo "== [$label] running external v1.2 C client smoke test from /tmp (LD_LIBRARY_PATH unset)"
    (cd /tmp && env -u LD_LIBRARY_PATH ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "$stage/usr/local/bin/test_abi_client")

    # 4. Preserved v1.0 legacy binary compat test:
    #    Build a pure v1.0-symbol-versioned stub DSO, compile & link a frozen v1.0 client
    #    binary strictly against tests/host/abi_v1_0_snapshot.h (NO v1.1 headers or symbols),
    #    then run that UNMODIFIED binary against the NEW v1.1 staged libtripi_engine.so.1!
    cat > "$work/v10/v10.map" <<'EOF'
TRIPI_ENGINE_1.0 {
    global:
        tripi_engine_abi_version;
        tripi_engine_check_abi;
        tripi_engine_version_string;
        tripi_abi_config_default;
        tripi_abi_gen_params_default;
        tripi_abi_engine_create;
        tripi_abi_engine_destroy;
        tripi_abi_engine_reset;
        tripi_abi_engine_last_error;
        tripi_abi_engine_info;
        tripi_abi_engine_resolved_config_json;
        tripi_abi_registry_count;
        tripi_abi_registry_name;
        tripi_abi_engine_prefill;
        tripi_abi_engine_step;
        tripi_abi_engine_generate_ids;
        tripi_abi_free;
    local:
        *;
};
EOF
    cat > "$work/v10/v10_stub.c" <<'EOF'
#define TRIPI_ABI_V1_0_STANDALONE_CLIENT
#include "abi_v1_0_snapshot.h"
uint32_t tripi_engine_abi_version(void) { return TRIPI_ENGINE_ABI_VERSION; }
int tripi_engine_check_abi(uint32_t e, uint32_t *a) { (void)e; if (a) *a = TRIPI_ENGINE_ABI_VERSION; return 0; }
const char *tripi_engine_version_string(void) { return "1.15.2"; }
void tripi_abi_config_default(TriPiAbiEngineConfig *c) { (void)c; }
void tripi_abi_gen_params_default(TriPiAbiGenParams *p) { (void)p; }
TriPiEngine *tripi_abi_engine_create(const TriPiAbiEngineConfig *c) { (void)c; return NULL; }
void tripi_abi_engine_destroy(TriPiEngine *e) { (void)e; }
void tripi_abi_engine_reset(TriPiEngine *e) { (void)e; }
int tripi_abi_engine_last_error(const TriPiEngine *e) { (void)e; return -1; }
int tripi_abi_engine_info(const TriPiEngine *e, TriPiAbiEngineInfo *o) { (void)e; (void)o; return -1; }
size_t tripi_abi_engine_resolved_config_json(const TriPiEngine *e, char *b, size_t c) { (void)e; (void)b; (void)c; return 0; }
size_t tripi_abi_registry_count(void) { return 0; }
const char *tripi_abi_registry_name(size_t i) { (void)i; return NULL; }
int tripi_abi_engine_prefill(TriPiEngine *e, const int32_t *ids, int n, int pos0, bool dh, float *oh, int32_t *ot) {
    (void)e; (void)ids; (void)n; (void)pos0; (void)dh; (void)oh; (void)ot; return -1;
}
int tripi_abi_engine_step(TriPiEngine *e, int32_t t, int p, float *oh, int32_t *ot) {
    (void)e; (void)t; (void)p; (void)oh; (void)ot; return -1;
}
int tripi_abi_engine_generate_ids(TriPiEngine *e, const int32_t *ids, int n, const TriPiAbiGenParams *p,
                                  TriPiAbiTokenCallback cb, void *u, int32_t **oi, int *on, TriPiAbiGenStats *st) {
    (void)e; (void)ids; (void)n; (void)p; (void)cb; (void)u; (void)oi; (void)on; (void)st; return -1;
}
void tripi_abi_free(void *p) { (void)p; }
EOF
    "$CC" -std=gnu11 -O1 -g -fPIC "${extra_flags[@]}" -shared \
        -I"$ROOT/tests/host" \
        -Wl,-soname,"libtripi_engine.so.${SOVERSION}" \
        -Wl,--version-script="$work/v10/v10.map" \
        "$work/v10/v10_stub.c" -o "$work/v10/libtripi_engine.so.${SOVERSION}"
    ln -sf "libtripi_engine.so.${SOVERSION}" "$work/v10/libtripi_engine.so"

    cat > "$work/v10/legacy_v10_client.c" <<'EOF'
#define TRIPI_ABI_V1_0_STANDALONE_CLIENT
#include "abi_v1_0_snapshot.h"

#include <stdio.h>
#include <string.h>

#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "v1.0 legacy FAIL: %s\n", m); return 1; } } while (0)

int main(void) {
    /* Compiled against frozen v1.0 header (TRIPI_ENGINE_ABI_VERSION == 0x00010000),
     * running unmodified against the new v1.3 libtripi_engine.so.1! */
    CHECK(TRIPI_ENGINE_ABI_VERSION == 0x00010000u, "compiled as v1.0 client");
    uint32_t actual = 0;
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION, &actual) == 0, "v1.0 client accepted by v1.3 DSO");
    CHECK(actual == 0x00010003u && tripi_engine_abi_version() == 0x00010003u, "runtime DSO is v1.3");

    struct { uint8_t pre[16]; TriPiAbiEngineConfig cfg; uint8_t post[16]; } gc;
    memset(&gc, 0xA5, sizeof(gc));
    tripi_abi_config_default(&gc.cfg);
    CHECK(gc.cfg.struct_size == 64u && gc.cfg.tmax == 4096, "v1.0 config_default");
    for (int i = 0; i < 16; i++) CHECK(gc.pre[i] == 0xA5 && gc.post[i] == 0xA5, "v1.0 config guards");

    /* Poison last 4 tail bytes [52..55] of LP64 56-byte TriPiAbiGenParams */
    struct { uint8_t pre[16]; TriPiAbiGenParams gp; uint8_t post[16]; } gg;
    memset(&gg, 0xA5, sizeof(gg));
    tripi_abi_gen_params_default(&gg.gp);
    CHECK(gg.gp.struct_size == 56u && gg.gp.max_new == 128, "v1.0 gen_params_default");
    for (int i = 0; i < 16; i++) CHECK(gg.pre[i] == 0xA5 && gg.post[i] == 0xA5, "v1.0 gp guards");
    memset(((uint8_t *)&gg.gp) + 52, 0xEE, 4);

    gc.cfg.gguf_path = "/nonexistent/legacy_v10.gguf";
    CHECK(tripi_abi_engine_create(&gc.cfg) == NULL, "v1.0 missing gguf rejected cleanly");
    CHECK(tripi_abi_registry_count() >= 7 && tripi_abi_registry_name(0) != NULL, "v1.0 registry");

    char jbuf[64];
    CHECK(tripi_abi_engine_resolved_config_json(NULL, jbuf, sizeof(jbuf)) == 2 &&
          strcmp(jbuf, "{}") == 0, "v1.0 config json");

    const int32_t p[2] = { 1, 2 };
    CHECK(tripi_abi_engine_generate_ids(NULL, p, 2, &gg.gp, NULL, NULL, NULL, NULL, NULL) != 0,
          "v1.0 null engine generate_ids rejected");
    CHECK(tripi_abi_engine_last_error(NULL) == -1, "v1.0 last_error");
    tripi_abi_engine_reset(NULL);
    tripi_abi_engine_destroy(NULL);
    tripi_abi_free(NULL);

    printf("legacy_v10_client: PASS (compiled=0x%08x runtime=0x%08x)\n",
           TRIPI_ENGINE_ABI_VERSION, actual);
    return 0;
}
EOF
    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror "${extra_flags[@]}" \
        -I"$ROOT/tests/host" \
        "$work/v10/legacy_v10_client.c" \
        -L"$work/v10" -Wl,-rpath,'$ORIGIN/../lib' -ltripi_engine \
        -o "$stage/usr/local/bin/test_abi_v1_0_legacy"

    # Verify the legacy binary binds ONLY to TRIPI_ENGINE_1.0 (never TRIPI_ENGINE_1.1/1.2/1.3)
    local leg_ver_out
    leg_ver_out="$(readelf -V "$stage/usr/local/bin/test_abi_v1_0_legacy")"
    grep -q 'TRIPI_ENGINE_1\.0' <<< "$leg_ver_out"
    if grep -qE 'TRIPI_ENGINE_1\.(1|2|3)' <<< "$leg_ver_out"; then
        echo "FAIL ($label): v1.0 legacy binary unexpectedly depends on TRIPI_ENGINE_1.1/1.2/1.3" >&2
        exit 1
    fi

    echo "== [$label] running unmodified v1.0 legacy binary against NEW v1.3 libtripi_engine.so.1"
    (cd /tmp && env -u LD_LIBRARY_PATH ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "$stage/usr/local/bin/test_abi_v1_0_legacy")

    # 5. Partial-linkage DSO end-to-end check against REAL tripi_engine_c.c + tripi_engine_abi.c:
    #    exercises real tripi_engine_config_default, tripi_gen_params_default,
    #    tripi_canonicalize_sampler, tripi_engine_create_synthetic, tripi_abi_engine_info,
    #    tripi_abi_engine_generate_ids, and tripi_abi_engine_generate_ids_ex through the DSO.
    cat > "$work/dso_partial_link_test.c" <<'EOF'
#include "tripi_engine_abi.h"
#include "tripi_engine_c.h"
#include "tripi_registry.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "DSO partial-link FAIL: %s\n", m); return 1; } } while (0)

typedef struct { int32_t state; int resets; } SynCtx;
static void syn_reset(void *c) { SynCtx *s = (SynCtx *)c; s->state = 7; s->resets++; }
static bool syn_match_bpe(const TriPiArchProbe *p) {
    return p && p->arch && strcmp(p->arch, "abi_smoke_bpe") == 0;
}
static int syn_load_ok(struct TriPiEngine *eng) { (void)eng; return 0; }
static int syn_prefill(void *c, const int32_t *ids, const float *em, int n, int pos0,
                       bool dh, float *oh, int32_t *ot) {
    (void)em; (void)oh;
    SynCtx *s = (SynCtx *)c;
    s->state = 7 + pos0;
    for (int i = 0; i < n; i++) s->state = (s->state * 5 + ids[i]) % 64;
    if (ot) *ot = dh ? s->state : -1;
    return TRIPI_OPS_OK;
}
static int syn_step(void *c, int32_t tok, int pos, float *oh, int32_t *ot) {
    (void)oh;
    SynCtx *s = (SynCtx *)c;
    s->state = (s->state * 3 + tok + pos + 1) % 64;
    if (ot) *ot = s->state;
    return TRIPI_OPS_OK;
}
static const TriPiArchDescriptor g_syn_desc = {
    .name = "abi-smoke-syn", .family = TRIPI_FAMILY_DENSE,
    .caps = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_SYNTHETIC,
    .supported_kv_mask = TRIPI_KV_FMT_F16, .default_kv_type = 0,
    .max_batch = 1, .max_slots = 1,
    .ops = { .reset = syn_reset, .prefill = syn_prefill, .step = syn_step },
};

int main(void) {
    /* Real tripi_engine_c.c old initializers + guard bytes */
    struct { uint8_t pre[16]; TriPiEngineConfig c; uint8_t post[16]; } gc;
    memset(&gc, 0xA5, sizeof(gc));
    tripi_engine_config_default(&gc.c);
    for (int i = 0; i < 16; i++) CHECK(gc.pre[i] == 0xA5 && gc.post[i] == 0xA5, "real engine_config_default guards");

    struct { uint8_t pre[16]; TriPiGenParams p; uint8_t post[16]; } gp;
    memset(&gp, 0xA5, sizeof(gp));
    tripi_gen_params_default(&gp.p);
    for (int i = 0; i < 16; i++) CHECK(gp.pre[i] == 0xA5 && gp.post[i] == 0xA5, "real gen_params_default guards");

    struct { uint8_t pre[16]; TriPiCanonSampler cs; uint8_t post[16]; } gcs;
    memset(&gcs, 0xA5, sizeof(gcs));
    tripi_canonicalize_sampler(&gp.p, 64, &gcs.cs);
    for (int i = 0; i < 16; i++) CHECK(gcs.pre[i] == 0xA5 && gcs.post[i] == 0xA5, "real canonicalize_sampler guards");

    /* Real DSO synthetic engine through narrow ABI info/generate_ids/generate_ids_ex */
    SynCtx ctx = { .state = 7, .resets = 0 };
    TriPiEngineInfo einfo;
    memset(&einfo, 0, sizeof(einfo));
    einfo.family = TRIPI_FAMILY_DENSE;
    snprintf(einfo.arch, sizeof(einfo.arch), "abi-smoke-syn");
    einfo.H = 8; einfo.vocab = 64; einfo.tmax = 128;
    TriPiEngine *eng = tripi_engine_create_synthetic(&g_syn_desc, &ctx, &einfo, NULL);
    CHECK(eng != NULL, "synthetic engine create");

    TriPiAbiEngineInfo ainfo;
    memset(&ainfo, 0, sizeof(ainfo));
    ainfo.struct_size = (uint32_t)sizeof(ainfo);
    CHECK(tripi_abi_engine_info(eng, &ainfo) == 0 && ainfo.vocab == 64 &&
          strcmp(ainfo.arch, "abi-smoke-syn") == 0, "DSO abi_engine_info");

    TriPiAbiGenParams agp;
    CHECK(tripi_abi_gen_params_default_sized(&agp, sizeof(agp)) == 0, "DSO sized gp");
    agp.max_new = 5;
    memset(((uint8_t *)&agp) + 52, 0xDD, 4); /* poison LP64 tail padding */

    const int32_t prompt[3] = { 3, 5, 11 };
    int32_t *ids0 = NULL, *ids1 = NULL, *ids2 = NULL;
    int n0 = 0, n1 = 0, n2 = 0;
    TriPiAbiGenStats st0, st1, st2;
    memset(&st0, 0, sizeof(st0)); st0.struct_size = (uint32_t)sizeof(st0);
    memset(&st1, 0, sizeof(st1)); st1.struct_size = (uint32_t)sizeof(st1);
    memset(&st2, 0, sizeof(st2)); st2.struct_size = (uint32_t)sizeof(st2);

    CHECK(tripi_abi_engine_generate_ids(eng, prompt, 3, &agp, NULL, NULL, &ids0, &n0, &st0) == 0,
          "DSO generate_ids");
    tripi_abi_engine_reset(eng);

    uint8_t *hdr16 = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
    CHECK(hdr16 != NULL, "malloc hdr16");
    CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)hdr16, 16u) == 0, "DSO hdr16 opts");
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, (const TriPiAbiGenOptions *)hdr16,
                                           NULL, NULL, &ids1, &n1, &st1) == 0,
          "DSO generate_ids_ex 16B header");
    free(hdr16);
    tripi_abi_engine_reset(eng);

    uint8_t *opts64_heap = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE);
    CHECK(opts64_heap != NULL, "malloc opts64_heap");
    CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)opts64_heap,
                                              TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE) == 0, "DSO opts64");
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, (const TriPiAbiGenOptions *)opts64_heap,
                                           NULL, NULL, &ids2, &n2, &st2) == 0,
          "DSO generate_ids_ex 64B");
    free(opts64_heap);
    tripi_abi_engine_reset(eng);

    TriPiAbiGenOptions opts128;
    CHECK(tripi_abi_gen_options_default_sized(&opts128, sizeof(opts128)) == 0, "DSO opts128");
    opts128.min_p = 0.05f;
    opts128.typical_p = 0.9f;
    opts128.presence_penalty = 0.2f;
    opts128.frequency_penalty = 0.1f;
    opts128.penalty_window = 16;
    TriPiAbiLogitBias dso_bias[1] = { { 10, 1.5f } };
    opts128.n_logit_biases = 1u;
    opts128.logit_biases = dso_bias;
    int32_t *ids3 = NULL;
    int n3 = 0;
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, &opts128,
                                           NULL, NULL, &ids3, &n3, NULL) == 0,
          "DSO generate_ids_ex 128B v1.3");
    CHECK(n0 == 5 && n1 == 5 && n2 == 5 && n3 == 5 &&
          memcmp(ids0, ids1, 5 * sizeof(int32_t)) == 0 &&
          memcmp(ids0, ids2, 5 * sizeof(int32_t)) == 0 &&
          memcmp(ids0, ids3, 5 * sizeof(int32_t)) == 0 &&
          st0.generated_tokens == 5 && st2.generated_tokens == 5,
          "DSO generate_ids / generate_ids_ex parity");
    tripi_abi_free(ids3);

    /* Unknown flags and invalid v1.3 bias rejected through real DSO */
    opts128.flags = 1ULL << 4;
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, &opts128,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "DSO unknown flags rejected");
    opts128.flags = 0ULL;
    TriPiAbiLogitBias oob_bias[1] = { { 64, 1.0f } }; /* synth vocab == 64 */
    opts128.logit_biases = oob_bias;
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, &opts128,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "DSO OOB logit_bias rejected");

    /* Synthetic engine has no tokenizer: vocab_size falls back to info.vocab, tok ops return NO_TOKENIZER */
    CHECK(tripi_abi_engine_vocab_size(eng) == 64, "synthetic vocab_size fallback");
    {
        int32_t tn = 0;
        size_t tl = 0u;
        int32_t tid0 = 0;
        CHECK(tripi_abi_engine_encode(eng, "hi", 2u, false, false, NULL, 0, &tn) ==
              TRIPI_ABI_ERR_NO_TOKENIZER, "synthetic encode NO_TOKENIZER");
        CHECK(tripi_abi_engine_decode(eng, &tid0, 1, true, NULL, 0u, &tl) ==
              TRIPI_ABI_ERR_NO_TOKENIZER, "synthetic decode NO_TOKENIZER");
        CHECK(tripi_abi_engine_decode_piece(eng, 0, NULL, 0u, &tl) ==
              TRIPI_ABI_ERR_NO_TOKENIZER, "synthetic decode_piece NO_TOKENIZER");
    }

    tripi_abi_free(ids0);
    tripi_abi_free(ids1);
    tripi_abi_free(ids2);
    tripi_abi_engine_destroy(eng);

    /* Real GGUF-backed BPE tokenizer through tripi_abi_engine_create + real tripi_tokenizer.c! */
    {
        /* Write minimal GGUF v3 file with real GPT-2 BPE vocab (256 byte tokens + BOS + specials + words + split emoji) */
        const char *gpath = getenv("TRIPI_SMOKE_GGUF");
        CHECK(gpath != NULL && gpath[0] != '\0', "TRIPI_SMOKE_GGUF path set");

        TriPiArchDescriptor bpe_desc;
        memset(&bpe_desc, 0, sizeof(bpe_desc));
        bpe_desc.name = "abi-smoke-bpe";
        bpe_desc.family = TRIPI_FAMILY_DENSE;
        bpe_desc.caps = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_SYNTHETIC;
        bpe_desc.supported_kv_mask = TRIPI_KV_FMT_F16;
        bpe_desc.default_kv_type = 0;
        bpe_desc.max_batch = 1;
        bpe_desc.max_slots = 1;
        bpe_desc.match = syn_match_bpe;
        bpe_desc.load = syn_load_ok;
        bpe_desc.ops.reset = syn_reset;
        bpe_desc.ops.prefill = syn_prefill;
        bpe_desc.ops.step = syn_step;
        CHECK(tripi_registry_register(&bpe_desc) == 0, "register abi-smoke-bpe descriptor");

        TriPiAbiEngineConfig bcfg;
        CHECK(tripi_abi_config_default_sized(&bcfg, sizeof(bcfg)) == 0, "bpe cfg default");
        bcfg.gguf_path = gpath;
        bcfg.tmax = 128;
        TriPiEngine *beng = tripi_abi_engine_create(&bcfg);
        CHECK(beng != NULL, "create real-tokenizer GGUF engine through DSO");
        CHECK(tripi_abi_engine_vocab_size(beng) == 264, "real GGUF BPE vocab_size == 264");

        const char *prompt_txt = "<|im_start|>hi \xF0\x9F\x98\x80<|im_end|>";
        int32_t req_n = 0;
        CHECK(tripi_abi_engine_encode(beng, prompt_txt, strlen(prompt_txt), true, true,
                                      NULL, 0, &req_n) == TRIPI_ABI_OK && req_n >= 5,
              "real GGUF encode capacity query");
        int32_t enc_ids[64];
        int32_t got_n = 0;
        CHECK(tripi_abi_engine_encode(beng, prompt_txt, strlen(prompt_txt), true, true,
                                      enc_ids, req_n - 1, &got_n) == TRIPI_ABI_ERR_BUFFER_TOO_SMALL &&
              got_n == req_n, "real GGUF encode truncation error");
        CHECK(tripi_abi_engine_encode(beng, prompt_txt, strlen(prompt_txt), true, true,
                                      enc_ids, 64, &got_n) == TRIPI_ABI_OK && got_n == req_n,
              "real GGUF encode exact");
        CHECK(enc_ids[0] == 256, "real GGUF encode add_bos=true prepends BOS=256");
        CHECK(enc_ids[1] == 257, "real GGUF encode parse_special=true recognizes <|im_start|>");
        CHECK(enc_ids[got_n - 1] == 258, "real GGUF encode parse_special=true recognizes <|im_end|>");

        /* parse_special=false must NOT emit special token IDs 257/258 */
        int32_t nosp_ids[64];
        int32_t nosp_n = 0;
        CHECK(tripi_abi_engine_encode(beng, prompt_txt, strlen(prompt_txt), false, false,
                                      nosp_ids, 64, &nosp_n) == TRIPI_ABI_OK && nosp_n > got_n,
              "real GGUF parse_special=false");
        for (int32_t i = 0; i < nosp_n; i++) {
            CHECK(nosp_ids[i] != 257 && nosp_ids[i] != 258, "parse_special=false avoids special IDs");
        }

        /* Decode round-trip with skip_special=true -> "hi 😀" */
        char dec_buf[128];
        size_t dec_len = 0u;
        CHECK(tripi_abi_engine_decode(beng, enc_ids, got_n, true, NULL, 0u, &dec_len) ==
              TRIPI_ABI_OK && dec_len == 7u, "real GGUF decode skip_special=true len == 7");
        CHECK(tripi_abi_engine_decode(beng, enc_ids, got_n, true, dec_buf, 6u, &dec_len) ==
              TRIPI_ABI_ERR_BUFFER_TOO_SMALL && dec_len == 7u, "real GGUF decode truncation error");
        CHECK(tripi_abi_engine_decode(beng, enc_ids, got_n, true, dec_buf, sizeof(dec_buf), &dec_len) ==
              TRIPI_ABI_OK && dec_len == 7u && dec_buf[7] == '\0' &&
              strcmp(dec_buf, "hi \xF0\x9F\x98\x80") == 0, "real GGUF decode round-trip");

        /* Partial UTF-8 via decode_piece on raw BPE byte tokens F0, 9F, 98, 80 */
        const int32_t emoji_ids[4] = { 0xF0, 0x9F, 0x98, 0x80 };
        char ebytes[4];
        for (int k = 0; k < 4; k++) {
            size_t pl = 0u;
            CHECK(tripi_abi_engine_decode_piece(beng, emoji_ids[k], &ebytes[k], 1u, &pl) ==
                  TRIPI_ABI_OK && pl == 1u, "real GGUF decode_piece partial UTF-8 byte");
        }
        CHECK(memcmp(ebytes, "\xF0\x9F\x98\x80", 4u) == 0, "real GGUF decode_piece assembled emoji");

        /* Truncated partial UTF-8 in decode() -> U+FFFD replacement */
        const int32_t trunc_utf8[2] = { 0xF0, 0x9F };
        CHECK(tripi_abi_engine_decode(beng, trunc_utf8, 2, true, dec_buf, sizeof(dec_buf), &dec_len) ==
              TRIPI_ABI_OK && dec_len == 3u && memcmp(dec_buf, "\xEF\xBF\xBD", 3u) == 0,
              "real GGUF decode partial UTF-8 -> U+FFFD");

        /* Invalid token ID rejection */
        const int32_t inv_id = 264;
        CHECK(tripi_abi_engine_decode(beng, &inv_id, 1, true, dec_buf, sizeof(dec_buf), &dec_len) ==
              TRIPI_ABI_ERR_INVALID_TOKEN_ID, "real GGUF decode invalid ID rejected");
        CHECK(tripi_abi_engine_decode_piece(beng, -1, dec_buf, sizeof(dec_buf), &dec_len) ==
              TRIPI_ABI_ERR_INVALID_TOKEN_ID, "real GGUF decode_piece invalid ID rejected");

        tripi_abi_engine_destroy(beng);
        tripi_registry_unregister("abi-smoke-bpe");
    }

    printf("dso_partial_link_test: PASS (resets=%d)\n", ctx.resets);
    return 0;
}
EOF
    # Generate minimal valid GGUF v3 fixture with real GPT-2 BPE tokenizer for partial-link DSO test
    python3 - "$work/smoke_bpe.gguf" <<'PYEOF'
import struct, sys

def b2u_table():
    direct = set(range(ord("!"), ord("~") + 1)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    nxt = 256
    out = []
    for b in range(256):
        cp = b if b in direct else nxt
        if b not in direct:
            nxt += 1
        out.append(chr(cp).encode("utf-8"))
    return out

b2u = b2u_table()
tokens = list(b2u) + [
    b"<s>",
    b"<|im_start|>",
    b"<|im_end|>",
    b"hi",
    b"\xc4\xa0world",
    b2u[0xF0] + b2u[0x9F],
    b2u[0x98] + b2u[0x80],
    b"",
]
# token_type: 1=normal, 3=control (BOS/specials)
ttypes = [1] * 256 + [3, 3, 3, 1, 1, 1, 1, 1]

def w_str(s: bytes) -> bytes:
    return struct.pack("<Q", len(s)) + s

def kv_str(k: str, v: bytes) -> bytes:
    return w_str(k.encode()) + struct.pack("<I", 8) + w_str(v)

def kv_u32(k: str, v: int) -> bytes:
    return w_str(k.encode()) + struct.pack("<II", 4, v)

def kv_str_arr(k: str, arr) -> bytes:
    return w_str(k.encode()) + struct.pack("<IIQ", 9, 8, len(arr)) + b"".join(w_str(x) for x in arr)

def kv_i32_arr(k: str, arr) -> bytes:
    return w_str(k.encode()) + struct.pack("<IIQ", 9, 5, len(arr)) + struct.pack(f"<{len(arr)}i", *arr)

kvs = [
    kv_str("general.architecture", b"abi_smoke_bpe"),
    kv_str("tokenizer.ggml.model", b"gpt2"),
    kv_u32("tokenizer.ggml.bos_token_id", 256),
    kv_u32("tokenizer.ggml.eos_token_id", 258),
    kv_str_arr("tokenizer.ggml.tokens", tokens),
    kv_i32_arr("tokenizer.ggml.token_type", ttypes),
]
data = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)
with open(sys.argv[1], "wb") as f:
    f.write(data)
PYEOF
    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror "${extra_flags[@]}" \
        -I"$ROOT/csrc" \
        "$work/dso_partial_link_test.c" \
        -L"$stage/usr/local/lib" -Wl,-rpath,'$ORIGIN/../lib' -ltripi_engine \
        -o "$stage/usr/local/bin/test_dso_partial_link"

    echo "== [$label] running partial-linkage DSO real-engine compatibility test from /tmp"
    (cd /tmp && env -u LD_LIBRARY_PATH TRIPI_SMOKE_GGUF="$work/smoke_bpe.gguf" \
        ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "$stage/usr/local/bin/test_dso_partial_link")

    # 6. Verify Makefile uninstall removes installed libtripi_engine + headers cleanly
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
