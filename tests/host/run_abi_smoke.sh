#!/usr/bin/env bash
# Host-native Phase 3A-4 public/internal DSO split ABI smoke harness:
#   - Compiles REAL libtripi_npu.so.1 (3 real TUs)
#   - Compiles host libtripi_v4.so.1 (portable V4 TUs + explicit header-checked typed
#     ARM64-NEON host-unavailable shims returning typed error codes — ZERO abort() stubs)
#   - Compiles REAL libtripi_runtime_int.so.1 (ALL 41 portable RUNTIME_INT_SRCS + explicit
#     typed ARM64-NEON host-unavailable shims for tripi_anima_dit.c — ZERO abort() stubs)
#   - Compiles REAL libtripi_engine.so.1 (strictly csrc/tripi_engine_abi.c linked against
#     -ltripi_runtime_int with $ORIGIN:$ORIGIN/../lib RPATH and -Wl,--no-undefined)
#   - Verifies libtripi_engine.so.1 exports STRICTLY the 25 public symbols
#   - Verifies external C client (tests/test_abi_client.c) links strictly against -ltripi_engine
#     and resolves libtripi_runtime_int.so.1 via $ORIGIN RPATH with LD_LIBRARY_PATH unset
#   - Verifies preserved unmodified v1.0 legacy binary compat against v1.3 split DSOs
#   - Exercises REAL tripi_generate.c + REAL tripi_sampler.c + REAL tripi_tokenizer.c +
#     REAL tripi_gguf.c across ABI v1.0, v1.1, v1.2, and v1.3 (min_p, typical_p,
#     presence/frequency penalty, logit_biases, logprobs + top_logprobs + logprob_cb)
#   - Runs BOTH release and ASan+UBSan+LSan passes and verifies make uninstall symmetry.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d /tmp/tripi_abi_smoke.XXXXXX)"
trap 'wait 2>/dev/null || true; rm -rf "$TMP"' EXIT

CC="${CC:-gcc}"
SOVERSION=1
ENG_MAP="$ROOT/csrc/exports/libtripi_engine.map"
RT_MAP="$ROOT/csrc/exports/libtripi_runtime_int.map"
V4_MAP="$ROOT/csrc/exports/libtripi_v4.map"
NPU_MAP="$ROOT/csrc/exports/libtripi_npu.map"
JOBS="$(nproc 2>/dev/null || echo 4)"

# 1. Static export-map & public header contract verification (all 8 maps + strict engine/runtime_int/v4 checks)
echo "== Checking all 8 export maps and public headers"
bash "$ROOT/scripts/ci_host_suites.sh" --check-exports
if grep -qE 'for_test|tripi_eng_' "$ENG_MAP" "$RT_MAP" "$V4_MAP" "$ROOT/csrc/tripi_engine_abi.h"; then
    echo "FAIL: internal or test hook leaked into ABI/runtime_int/v4 map or header" >&2
    exit 1
fi
if grep -q 'for_test' "$ROOT/csrc/tripi_v4.h" "$ROOT/csrc/tripi_v4_families.h"; then
    echo "FAIL: test hook leaked into tripi_v4.h or tripi_v4_families.h" >&2
    exit 1
fi
if grep -qE '^[[:space:]]*TRIPI_ENGINE_1\.3[[:space:]]*\{' "$ENG_MAP"; then
    echo "FAIL: empty TRIPI_ENGINE_1.3 version node must not be emitted in $ENG_MAP" >&2
    exit 1
fi

# 2. Generate explicit, header-checked typed host-unavailable shims for strictly ARM64-NEON-only
#    kernels (tripi_v4 family shims and tripi_anima_dit.c). ZERO abort() calls; every prototype is checked
#    against real headers with -Wall -Wextra -Werror.
cat > "$TMP/host_anima_dit_arm64_shims.c" <<'EOF'
#include "tripi_anima.h"
#include "tripi_anima_dit.h"

#include <stdio.h>
#include <string.h>

static void set_host_unavail(char *err, size_t cap) {
    if (err && cap > 0u) {
        snprintf(err, cap, "ARM64 NEON Anima DiT kernel unavailable on x86_64 host");
    }
}

TriPiAnimaDit *tripi_anima_dit_open(const char *model_path, int quant_mode,
                                    const char *npu_cache_dir, const char *spv_dir,
                                    char *err_buf, size_t err_cap) {
    (void)model_path; (void)quant_mode; (void)npu_cache_dir; (void)spv_dir;
    set_host_unavail(err_buf, err_cap);
    return NULL;
}
void tripi_anima_dit_close(TriPiAnimaDit *dit) { (void)dit; }
int tripi_anima_dit_set_gpu_attn(TriPiAnimaDit *dit, int enable) {
    (void)dit; (void)enable;
    return -1;
}
int tripi_anima_dit_forward(TriPiAnimaDit *dit, const float *latent_in, int batch_size,
                            int lat_h, int lat_w, float sigma, const float *ctx_embeds,
                            int ctx_len, float *vel_out) {
    (void)dit; (void)latent_in; (void)batch_size; (void)lat_h; (void)lat_w;
    (void)sigma; (void)ctx_embeds; (void)ctx_len; (void)vel_out;
    return -1;
}
int tripi_anima_dit_denoise_ex(TriPiAnimaDit *dit, const TriPiAnimaDitParams *params,
                               const float *cond_embeds, const float *uncond_embeds,
                               int ctx_len, float *latents_io, TriPiAnimaDitStats *stats_out) {
    (void)dit; (void)params; (void)cond_embeds; (void)uncond_embeds;
    (void)ctx_len; (void)latents_io;
    if (stats_out) memset(stats_out, 0, sizeof(*stats_out));
    return -1;
}
void tripi_anima_flow_sigmas(int steps, float shift, float *sigmas_out) {
    (void)shift;
    if (sigmas_out && steps >= 0) memset(sigmas_out, 0, (size_t)(steps + 1) * sizeof(float));
}
void tripi_anima_randn(uint64_t seed, float *out, size_t n) {
    (void)seed;
    if (out && n > 0u) memset(out, 0, n * sizeof(float));
}
void tripi_anima_cosmos_rope(int t_p, int h_p, int w_p, float *cos_out, float *sin_out) {
    (void)t_p; (void)h_p; (void)w_p; (void)cos_out; (void)sin_out;
}
uint64_t tripi_anima_dit_weight_bytes(const TriPiAnimaDit *dit) {
    (void)dit;
    return 0u;
}
TriPiAnimaDit *tripi_anima_dit_load(const char *model_dir, const TriPiAnimaGenConfig *cfg,
                                    char *err, size_t err_cap) {
    (void)model_dir; (void)cfg;
    set_host_unavail(err, err_cap);
    return NULL;
}
void tripi_anima_dit_free(TriPiAnimaDit *dit) { (void)dit; }
int tripi_anima_dit_denoise(TriPiAnimaDit *dit, const float *cond_512x1024,
                            const float *uncond_512x1024, const TriPiAnimaGenConfig *cfg,
                            float *out_latents_16xHxW, TriPiAnimaStats *stats,
                            char *err, size_t err_cap) {
    (void)dit; (void)cond_512x1024; (void)uncond_512x1024; (void)cfg;
    (void)out_latents_16xHxW;
    if (stats) memset(stats, 0, sizeof(*stats));
    set_host_unavail(err, err_cap);
    return -1;
}
int tripi_anima_generate(const char *model_dir, const TriPiAnimaGenConfig *cfg,
                         uint8_t **out_rgb_u8, int *out_w, int *out_h,
                         TriPiAnimaStats *stats, char *err, size_t err_cap) {
    (void)model_dir; (void)cfg;
    if (out_rgb_u8) *out_rgb_u8 = NULL;
    if (out_w) *out_w = 0;
    if (out_h) *out_h = 0;
    if (stats) memset(stats, 0, sizeof(*stats));
    set_host_unavail(err, err_cap);
    return -1;
}
int tripi_anima_generate_png(const char *model_dir, const TriPiAnimaGenConfig *cfg,
                             uint8_t **out_png, size_t *out_png_len,
                             TriPiAnimaStats *stats, char *err, size_t err_cap) {
    (void)model_dir; (void)cfg;
    if (out_png) *out_png = NULL;
    if (out_png_len) *out_png_len = 0u;
    if (stats) memset(stats, 0, sizeof(*stats));
    set_host_unavail(err, err_cap);
    return -1;
}
EOF

# Generate strictly typed, header-checked host-unavailable shims directly from tripi_v4_families.h + tripi_v4.h
python3 - "$ROOT/csrc/tripi_v4.h" "$ROOT/csrc/tripi_v4_families.h" "$TMP/host_v4_shims.c" <<'PYEOF'
import re, sys

hdr_v4, hdr_fam, out_c = sys.argv[1], sys.argv[2], sys.argv[3]

lines = [
    '#include "tripi_v4.h"',
    '#include "tripi_v4_families.h"',
    '#include <stdbool.h>',
    '#include <stddef.h>',
    '#include <stdint.h>',
    '',
    '/* Explicit typed host-unavailable shims for non-compiled libtripi_v4 family kernels.',
    ' * Compiled with -Wall -Wextra -Werror against tripi_v4*.h; ZERO abort() calls. */',
    '',
]

seen = {"tripi_v4_abi_version"}
for hdr_path in (hdr_fam,):
    txt = open(hdr_path, "r", encoding="utf-8").read()
    txt = re.sub(r"//.*", "", txt)
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"#ifdef\s+__cplusplus\b.*?#endif", "", txt, flags=re.S)
    txt = re.sub(r"(?m)^\s*#[^\n]*", "", txt)
    while True:
        nxt = re.sub(r"\{[^{}]*\}", ";", txt)
        if nxt == txt:
            break
        txt = nxt
    for m in re.finditer(
        r"(?m)^\s*((?:const\s+)?(?:unsigned\s+)?(?:struct\s+)?[A-Za-z_][A-Za-z0-9_*\s]*?\b(tripi_v4_[A-Za-z0-9_]+)\s*\(([^;{}]*)\))\s*;",
        txt,
    ):
        proto = " ".join(m.group(1).split())
        name = m.group(2)
        params = m.group(3).strip()
        if "static inline" in proto or "typedef" in proto or proto.startswith("return ") or name in seen:
            continue
        seen.add(name)

        ret = proto[: proto.index(name)].strip()
        if params == "void" or params == "":
            unused = ""
        else:
            pnames = []
            for p in params.split(","):
                p = p.strip()
                if not p or p == "...":
                    continue
                pm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?$", p)
                if pm:
                    pnames.append(f"(void){pm.group(1)};")
            unused = " ".join(pnames)

        if ret == "void":
            body = f"{unused}"
        elif "*" in ret:
            body = f"{unused} return NULL;"
        elif ret == "bool":
            body = f"{unused} return false;"
        elif ret in ("double", "float"):
            body = f"{unused} return 0.0;"
        elif ret in ("uint64_t", "uint32_t", "size_t"):
            body = f"{unused} return 0;"
        else:
            body = f"{unused} return -1;"
        lines.append(f"{proto} {{ {body} }}")

with open(out_c, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
PYEOF

# Derive ALL 41 portable RUNTIME_INT_SRCS directly from Makefile (all PUREC_SRCS minus
# tripi_engine_abi.c and ARM64-only tripi_anima_dit.c, plus tripi_executor.c)
PORTABLE_RT_SRCS=()
while IFS= read -r s; do
    [[ -n "$s" ]] && PORTABLE_RT_SRCS+=("$ROOT/$s")
done < <(python3 - "$ROOT/Makefile" <<'PYEOF'
import re, sys
mk = re.sub(r"\\\n[ \t]*", " ", open(sys.argv[1], encoding="utf-8").read())
purec = re.search(r"^PUREC_SRCS\s*:=\s*(.+)$", mk, re.M).group(1).split()
for s in purec:
    if s not in ("csrc/tripi_engine_abi.c", "csrc/tripi_anima_dit.c"):
        print(s)
print("csrc/tripi_executor.c")
PYEOF
)

NPU_SRCS=(
    "$ROOT/csrc/tripi_npu.c"
    "$ROOT/csrc/tripi_npu_core.c"
    "$ROOT/csrc/tripi_hash.c"
)

V4_PORTABLE_SRCS=(
    "$ROOT/csrc/tripi_runtime.c"
    "$ROOT/csrc/tripi_arena.c"
    "$ROOT/csrc/tripi_stream.c"
    "$ROOT/csrc/tripi_stream_policy.c"
    "$ROOT/csrc/tripi_kv_hadamard.c"
    "$ROOT/csrc/tripi_qwen4_mhsp.c"
    "$ROOT/csrc/tripi_hybrid_cache.c"
    "$ROOT/csrc/tripi_kv_page.c"
    "$ROOT/csrc/tripi_executor.c"
    "$ROOT/csrc/tripi_hash.c"
    "$TMP/host_v4_shims.c"
)

compile_parallel() {
    local obj_dir="$1"; shift
    local flags_str="$1"; shift
    mkdir -p "$obj_dir"
    local active=0
    local pids=()
    for s in "$@"; do
        local b
        b="$(basename "$s" .c)"
        # shellcheck disable=SC2086
        "$CC" $flags_str -I"$ROOT/csrc" -c "$s" -o "$obj_dir/${b}.o" &
        pids+=($!)
        active=$((active + 1))
        if [[ "$active" -ge "$JOBS" ]]; then
            wait "${pids[0]}"
            pids=("${pids[@]:1}")
            active=$((active - 1))
        fi
    done
    local p
    for p in "${pids[@]}"; do
        wait "$p"
    done
}

build_and_test() {
    local label="$1"; shift
    local extra_flags=("$@")
    local extra_str="${extra_flags[*]:-}"
    local work="$TMP/$label"
    local stage="$work/stage"
    mkdir -p "$work/obj_npu" "$work/obj_v4" "$work/obj_rt" "$work/obj_eng" "$work/v10" \
             "$stage/usr/local/bin" "$stage/usr/local/lib" "$stage/usr/local/include/tripi"

    echo "== [$label] building REAL 4-DSO host stack (npu + v4 + 41-TU runtime_int + 25-sym engine)"

    # 2a. REAL libtripi_npu.so.1
    compile_parallel "$work/obj_npu" \
        "-std=gnu11 -O1 -g -fPIC -fvisibility=hidden -Wall -Wextra -Werror -Wno-unused-parameter ${extra_str}" \
        "${NPU_SRCS[@]}"
    "$CC" -std=gnu11 -O1 -g "${extra_flags[@]}" -shared \
        -Wl,-soname,"libtripi_npu.so.${SOVERSION}" \
        -Wl,--version-script="$NPU_MAP" \
        -Wl,--no-undefined \
        "$work/obj_npu/"*.o -lm -pthread \
        -o "$work/libtripi_npu.so.${SOVERSION}"
    ln -sf "libtripi_npu.so.${SOVERSION}" "$work/libtripi_npu.so"

    # 2b. Host libtripi_v4.so.1 (portable V4 runtime/support TUs + header-checked typed family shims)
    compile_parallel "$work/obj_v4" \
        "-std=gnu11 -O1 -g -fPIC -fvisibility=hidden -Wall -Wextra -Werror -Wno-unused-parameter ${extra_str}" \
        "${V4_PORTABLE_SRCS[@]}"
    "$CC" -std=gnu11 -O1 -g "${extra_flags[@]}" -shared \
        -Wl,-soname,"libtripi_v4.so.${SOVERSION}" \
        -Wl,--version-script="$V4_MAP" \
        -Wl,--no-undefined \
        "$work/obj_v4/"*.o -lm -pthread \
        -o "$work/libtripi_v4.so.${SOVERSION}"
    ln -sf "libtripi_v4.so.${SOVERSION}" "$work/libtripi_v4.so"

    # 2c. REAL libtripi_runtime_int.so.1 (ALL 41 portable RUNTIME_INT_SRCS + typed anima_dit shims)
    # Note: non-ARM64 fallback branches in a few model kernels (e.g. tripi_pixel_q8.inc) have
    # unused-variable/function warnings on x86_64; keep strict -Werror on shims, ABI DSO & clients.
    compile_parallel "$work/obj_rt" \
        "-std=gnu11 -O1 -g -fPIC -Wall -Wextra -Wno-unused-parameter -Wno-unused-variable -Wno-unused-function ${extra_str}" \
        "${PORTABLE_RT_SRCS[@]}"
    "$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter \
        "${extra_flags[@]}" -I"$ROOT/csrc" -c "$TMP/host_anima_dit_arm64_shims.c" \
        -o "$work/obj_rt/host_anima_dit_arm64_shims.o"
    "$CC" -std=gnu11 -O1 -g "${extra_flags[@]}" -shared \
        -Wl,-soname,"libtripi_runtime_int.so.${SOVERSION}" \
        -Wl,--version-script="$RT_MAP" \
        -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' \
        -Wl,--no-undefined \
        "$work/obj_rt/"*.o -L"$work" -ltripi_v4 -ltripi_npu -ldl -lm -pthread \
        -o "$work/libtripi_runtime_int.so.${SOVERSION}"
    ln -sf "libtripi_runtime_int.so.${SOVERSION}" "$work/libtripi_runtime_int.so"

    # 2d. REAL libtripi_engine.so.1 (strictly tripi_engine_abi.c -> -ltripi_runtime_int)
    "$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter \
        "${extra_flags[@]}" -I"$ROOT/csrc" -c "$ROOT/csrc/tripi_engine_abi.c" \
        -o "$work/obj_eng/tripi_engine_abi.o"
    "$CC" -std=gnu11 -O1 -g "${extra_flags[@]}" -shared \
        -Wl,-soname,"libtripi_engine.so.${SOVERSION}" \
        -Wl,--version-script="$ENG_MAP" \
        -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' \
        -Wl,--no-undefined \
        "$work/obj_eng/tripi_engine_abi.o" -L"$work" -ltripi_runtime_int \
        -o "$work/libtripi_engine.so.${SOVERSION}"
    ln -sf "libtripi_engine.so.${SOVERSION}" "$work/libtripi_engine.so"

    # Verify ELF SONAME, DT_NEEDED, RPATH/RUNPATH, symbol version nodes, and exact 25-symbol public ABI
    local dyn_out ver_out nm_out pub_cnt rt_dyn rt_ver rt_nm
    dyn_out="$(readelf -d "$work/libtripi_engine.so.${SOVERSION}")"
    ver_out="$(readelf -V "$work/libtripi_engine.so.${SOVERSION}")"
    nm_out="$(nm -D --defined-only "$work/libtripi_engine.so.${SOVERSION}")"
    pub_cnt="$(awk '$2 != "A" { print $3 }' <<< "$nm_out" | wc -l)"
    grep -q "SONAME.*\[libtripi_engine.so.${SOVERSION}\]" <<< "$dyn_out"
    grep -q "NEEDED.*\[libtripi_runtime_int.so.${SOVERSION}\]" <<< "$dyn_out"
    grep -q '\$ORIGIN:\$ORIGIN/../lib' <<< "$dyn_out"
    grep -q 'TRIPI_ENGINE_1\.0' <<< "$ver_out"
    grep -q 'TRIPI_ENGINE_1\.1' <<< "$ver_out"
    grep -q 'TRIPI_ENGINE_1\.2' <<< "$ver_out"
    if grep -q 'TRIPI_ENGINE_1\.3' <<< "$ver_out"; then
        echo "FAIL ($label): unexpected empty TRIPI_ENGINE_1.3 version node in libtripi_engine.so" >&2
        exit 1
    fi
    if [[ "$pub_cnt" -ne 25 ]]; then
        echo "FAIL ($label): libtripi_engine.so.${SOVERSION} exported $pub_cnt symbols (expected strictly 25)" >&2
        echo "$nm_out" >&2
        exit 1
    fi
    if grep -qE 'for_test|tripi_eng_|tripi_config_|tripi_gguf_' <<< "$nm_out"; then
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

    rt_dyn="$(readelf -d "$work/libtripi_runtime_int.so.${SOVERSION}")"
    rt_ver="$(readelf -V "$work/libtripi_runtime_int.so.${SOVERSION}")"
    rt_nm="$(nm -D --defined-only "$work/libtripi_runtime_int.so.${SOVERSION}")"
    grep -q "SONAME.*\[libtripi_runtime_int.so.${SOVERSION}\]" <<< "$rt_dyn"
    grep -q '\$ORIGIN:\$ORIGIN/../lib' <<< "$rt_dyn"
    grep -q 'TRIPI_RUNTIME_INT_1\.0' <<< "$rt_ver"
    if grep -qE 'for_test|tripi_eng_' <<< "$rt_nm"; then
        echo "FAIL ($label): forbidden symbol leaked into libtripi_runtime_int.so" >&2
        exit 1
    fi

    local v4_ver
    v4_ver="$(readelf -V "$work/libtripi_v4.so.${SOVERSION}")"
    grep -q 'TRIPI_V4_2\.0' <<< "$v4_ver"

    # Stage installed headers + all 4 DSOs (exact Makefile install layout)
    for libname in npu v4 runtime_int engine; do
        install -m 0755 "$work/libtripi_${libname}.so.${SOVERSION}" "$stage/usr/local/lib/"
        ln -sf "libtripi_${libname}.so.${SOVERSION}" "$stage/usr/local/lib/libtripi_${libname}.so"
    done
    install -m 0644 "$ROOT/csrc/tripi_version.h" "$ROOT/csrc/tripi_engine_abi.h" \
        "$stage/usr/local/include/tripi/"

    # 3. Compile external v1.3 C client strictly against installed headers & strictly -ltripi_engine ONLY
    "$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror "${extra_flags[@]}" \
        -I"$stage/usr/local/include/tripi" \
        "$ROOT/tests/test_abi_client.c" \
        -L"$stage/usr/local/lib" -Wl,-rpath,'$ORIGIN/../lib' -ltripi_engine \
        -o "$stage/usr/local/bin/test_abi_client"

    # Prove ldd resolves libtripi_engine.so.1 AND transitive libtripi_runtime_int/v4/npu via $ORIGIN
    local ldd_out
    ldd_out="$(cd /tmp && env -u LD_LIBRARY_PATH ldd "$stage/usr/local/bin/test_abi_client")"
    for libname in engine runtime_int v4 npu; do
        local resolved expected
        resolved="$(awk -v lib="libtripi_${libname}.so.${SOVERSION}" '$1 == lib && $2 == "=>" { print $3 }' <<< "$ldd_out")"
        expected="$(readlink -f "$stage/usr/local/lib/libtripi_${libname}.so.${SOVERSION}")"
        if [[ -z "$resolved" ]] || [[ "$(readlink -f "$resolved")" != "$expected" ]]; then
            echo "FAIL ($label): ldd did not resolve libtripi_${libname}.so.${SOVERSION} to $expected (got '${resolved}')" >&2
            echo "$ldd_out" >&2
            exit 1
        fi
    done

    echo "== [$label] running external v1.3 C client (linked strictly to -ltripi_engine) from /tmp"
    (cd /tmp && env -u LD_LIBRARY_PATH ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "$stage/usr/local/bin/test_abi_client")

    # 4. Preserved v1.0 legacy binary compat test:
    #    Compile & link a frozen v1.0 client binary strictly against abi_v1_0_snapshot.h
    #    and a v1.0-only stub DSO, then execute that UNMODIFIED binary against the NEW
    #    v1.3 split libtripi_engine.so.1 + libtripi_runtime_int.so.1!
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
    CHECK(TRIPI_ENGINE_ABI_VERSION == 0x00010000u, "compiled as v1.0 client");
    uint32_t actual = 0;
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION, &actual) == 0, "v1.0 client accepted by v1.3 DSO");
    CHECK(actual == 0x00010003u && tripi_engine_abi_version() == 0x00010003u, "runtime DSO is v1.3");

    struct { uint8_t pre[16]; TriPiAbiEngineConfig cfg; uint8_t post[16]; } gc;
    memset(&gc, 0xA5, sizeof(gc));
    tripi_abi_config_default(&gc.cfg);
    CHECK(gc.cfg.struct_size == 64u && gc.cfg.tmax == 4096, "v1.0 config_default");
    for (int i = 0; i < 16; i++) CHECK(gc.pre[i] == 0xA5 && gc.post[i] == 0xA5, "v1.0 config guards");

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

    local leg_ver_out
    leg_ver_out="$(readelf -V "$stage/usr/local/bin/test_abi_v1_0_legacy")"
    grep -q 'TRIPI_ENGINE_1\.0' <<< "$leg_ver_out"
    if grep -qE 'TRIPI_ENGINE_1\.(1|2|3)' <<< "$leg_ver_out"; then
        echo "FAIL ($label): v1.0 legacy binary unexpectedly depends on TRIPI_ENGINE_1.1/1.2/1.3" >&2
        exit 1
    fi

    echo "== [$label] running unmodified v1.0 legacy binary against NEW v1.3 split DSOs"
    (cd /tmp && env -u LD_LIBRARY_PATH ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "$stage/usr/local/bin/test_abi_v1_0_legacy")

    # 5. Real-engine E2E check through REAL libtripi_engine.so.1 -> REAL libtripi_runtime_int.so.1
    #    (REAL tripi_generate.c + REAL tripi_sampler.c + REAL tripi_tokenizer.c + REAL tripi_gguf.c)
    cat > "$work/dso_real_engine_test.c" <<'EOF'
#include "tripi_engine_abi.h"
#include "tripi_engine_c.h"
#include "tripi_registry.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "DSO real-engine FAIL (%s:%d): %s\n", __FILE__, __LINE__, m); return 1; } } while (0)

typedef struct {
    int32_t state;
    int     resets;
} SynCtx;

static void syn_reset(void *c) {
    SynCtx *s = (SynCtx *)c;
    s->state = 7;
    s->resets++;
}

static bool syn_match_bpe(const TriPiArchProbe *p) {
    return p && p->arch && strcmp(p->arch, "abi_smoke_bpe") == 0;
}

static int syn_load_ok(struct TriPiEngine *eng) { (void)eng; return 0; }

static int syn_prefill(void *c, const int32_t *ids, const float *em, int n, int pos0,
                       bool dh, float *oh, int32_t *ot) {
    (void)em;
    SynCtx *s = (SynCtx *)c;
    s->state = 7 + pos0;
    for (int i = 0; i < n; i++) s->state = (s->state * 5 + ids[i]) % 64;
    if (oh) {
        for (int j = 0; j < 8; j++) oh[j] = (float)((s->state + j) % 64);
    }
    if (ot) *ot = dh ? s->state : -1;
    return TRIPI_OPS_OK;
}

static int syn_step(void *c, int32_t tok, int pos, float *oh, int32_t *ot) {
    SynCtx *s = (SynCtx *)c;
    s->state = (s->state * 3 + tok + pos + 1) % 64;
    if (oh) {
        for (int j = 0; j < 8; j++) oh[j] = (float)((s->state + j) % 64);
    }
    if (ot) *ot = s->state;
    return TRIPI_OPS_OK;
}

static int syn_body_step(void *c, int32_t tok, int pos, float *oh) {
    return syn_step(c, tok, pos, oh, NULL);
}

static int syn_logits(void *c, const float *h, float *out_logits) {
    SynCtx *s = (SynCtx *)c;
    int32_t target = h ? (((int32_t)h[0]) & 63) : (s->state & 63);
    for (int v = 0; v < 64; v++) {
        int d = (v - target + 64) % 64;
        out_logits[v] = (d == 0) ? 4.0f : (3.0f - 0.05f * (float)d);
    }
    return TRIPI_OPS_OK;
}

static const TriPiArchDescriptor g_syn_desc = {
    .name = "abi-smoke-syn", .family = TRIPI_FAMILY_DENSE,
    .caps = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_LOGITS | TRIPI_CAP_SYNTHETIC,
    .supported_kv_mask = TRIPI_KV_FMT_F16, .default_kv_type = 0,
    .max_batch = 1, .max_slots = 1,
    .ops = {
        .reset = syn_reset, .prefill = syn_prefill, .step = syn_step,
        .body_step = syn_body_step, .logits = syn_logits
    },
};

typedef struct {
    int     count;
    int     cancel_after;
    int32_t tokens[16];
    float   logprobs[16];
    float   draw_probs[16];
    int32_t alt_counts[16];
    bool    sorted_ok;
} LpRecord;

static int smoke_lp_cb(const TriPiAbiTokenLogprob *entry, void *user) {
    LpRecord *rec = (LpRecord *)user;
    if (!rec || !entry) return 1;
    if (entry->struct_size != (uint32_t)sizeof(TriPiAbiTokenLogprob) || entry->reserved != 0u) {
        rec->sorted_ok = false;
        return 1;
    }
    if (rec->count < 16) {
        rec->tokens[rec->count]     = entry->token_id;
        rec->logprobs[rec->count]   = entry->logprob;
        rec->draw_probs[rec->count] = entry->draw_prob;
        rec->alt_counts[rec->count] = entry->n_top_alternatives;
    }
    for (int32_t i = 1; i < entry->n_top_alternatives; i++) {
        if (entry->top_alternatives[i].logprob > entry->top_alternatives[i - 1].logprob + 1e-6f) {
            rec->sorted_ok = false;
        }
    }
    rec->count++;
    if (rec->cancel_after > 0 && rec->count >= rec->cancel_after) return 1;
    return 0;
}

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

    /* Real DSO synthetic engine exercising REAL tripi_generate.c + REAL tripi_sampler.c */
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
    agp.max_new     = 5;
    agp.temperature = 0.0f;
    memset(((uint8_t *)&agp) + 52, 0xDD, 4); /* poison LP64 tail padding */

    const int32_t prompt[3] = { 3, 5, 11 };
    int32_t *ids0 = NULL, *ids1 = NULL, *ids2 = NULL;
    int n0 = 0, n1 = 0, n2 = 0;
    TriPiAbiGenStats st0, st1, st2;
    memset(&st0, 0, sizeof(st0)); st0.struct_size = (uint32_t)sizeof(st0);
    memset(&st1, 0, sizeof(st1)); st1.struct_size = (uint32_t)sizeof(st1);
    memset(&st2, 0, sizeof(st2)); st2.struct_size = (uint32_t)sizeof(st2);

    /* v1.0 generate_ids */
    CHECK(tripi_abi_engine_generate_ids(eng, prompt, 3, &agp, NULL, NULL, &ids0, &n0, &st0) == 0,
          "DSO generate_ids");
    tripi_abi_engine_reset(eng);

    /* v1.1 16-byte header-only options */
    uint8_t *hdr16 = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE);
    CHECK(hdr16 != NULL, "malloc hdr16");
    CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)hdr16, 16u) == 0, "DSO hdr16 opts");
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, (const TriPiAbiGenOptions *)hdr16,
                                           NULL, NULL, &ids1, &n1, &st1) == 0,
          "DSO generate_ids_ex 16B header");
    free(hdr16);
    tripi_abi_engine_reset(eng);

    /* v1.1/v1.2 64-byte options */
    uint8_t *opts64_heap = (uint8_t *)malloc(TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE);
    CHECK(opts64_heap != NULL, "malloc opts64_heap");
    CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)opts64_heap,
                                              TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE) == 0, "DSO opts64");
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, (const TriPiAbiGenOptions *)opts64_heap,
                                           NULL, NULL, &ids2, &n2, &st2) == 0,
          "DSO generate_ids_ex 64B");
    free(opts64_heap);
    CHECK(n0 == 5 && n1 == 5 && n2 == 5 &&
          memcmp(ids0, ids1, 5 * sizeof(int32_t)) == 0 &&
          memcmp(ids0, ids2, 5 * sizeof(int32_t)) == 0 &&
          st0.generated_tokens == 5 && st2.generated_tokens == 5,
          "DSO v1.0 / v1.1 / v1.2 generate_ids parity");

    /* v1.3 128-byte options: strong logit_bias + sampler controls + REAL logprob_cb via tripi_generate.c! */
    tripi_abi_engine_reset(eng);
    LpRecord lprec;
    memset(&lprec, 0, sizeof(lprec));
    lprec.sorted_ok = true;
    TriPiAbiGenOptions opts128;
    CHECK(tripi_abi_gen_options_default_sized(&opts128, sizeof(opts128)) == 0, "DSO opts128");
    opts128.min_p             = 0.05f;
    opts128.typical_p         = 0.95f;
    opts128.presence_penalty  = 0.2f;
    opts128.frequency_penalty = 0.1f;
    opts128.penalty_window    = 16;
    TriPiAbiLogitBias dso_bias[1] = { { 17, 50.0f } };
    opts128.n_logit_biases    = 1u;
    opts128.logit_biases      = dso_bias;
    opts128.logprobs          = 1u;
    opts128.top_logprobs      = 3;
    opts128.logprob_cb        = smoke_lp_cb;
    opts128.logprob_user      = &lprec;

    int32_t *ids3 = NULL;
    int n3 = 0;
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, &opts128,
                                           NULL, NULL, &ids3, &n3, NULL) == 0,
          "DSO generate_ids_ex 128B v1.3");
    CHECK(n3 == 5 && ids3[0] == 17, "REAL tripi_sampler.c honored v1.3 logit_bias on token 17");
    CHECK(lprec.count == 5 && lprec.sorted_ok, "REAL tripi_generate.c fired 5 sorted v1.3 logprob events");
    for (int i = 0; i < 5; i++) {
        CHECK(lprec.tokens[i] == ids3[i], "logprob event token matches generated id");
        CHECK(lprec.logprobs[i] <= 0.0f && isfinite(lprec.logprobs[i]), "logprob finite <= 0");
        CHECK(lprec.draw_probs[i] > 0.0f && lprec.draw_probs[i] <= 1.0001f, "draw_prob in (0, 1]");
        CHECK(lprec.alt_counts[i] == 3, "top_logprobs == 3 delivered");
    }
    tripi_abi_free(ids3);

    /* v1.3 logprob callback cancellation after 2 tokens */
    tripi_abi_engine_reset(eng);
    memset(&lprec, 0, sizeof(lprec));
    lprec.sorted_ok    = true;
    lprec.cancel_after = 2;
    int32_t *ids_c = NULL;
    int nc = 0;
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, &opts128,
                                           NULL, NULL, &ids_c, &nc, NULL) == 0,
          "DSO v1.3 logprob_cb cancel");
    CHECK(lprec.count == 2 && nc == 2, "DSO v1.3 logprob_cb cancelled after 2 tokens");
    tripi_abi_free(ids_c);

    /* Unknown flags, OOB logit_bias, and v1.2 abi_version with 128B struct rejected cleanly */
    opts128.logprob_cb = NULL;
    opts128.logprobs = 0u;
    opts128.top_logprobs = 0;
    opts128.flags = 1ULL << 4;
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, &opts128,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "DSO unknown flags rejected");
    opts128.flags = 0ULL;
    TriPiAbiLogitBias oob_bias[1] = { { 64, 1.0f } };
    opts128.logit_biases = oob_bias;
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, &opts128,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "DSO OOB logit_bias rejected");
    opts128.n_logit_biases = 0u;
    opts128.logit_biases = NULL;
    opts128.abi_version = TRIPI_ENGINE_ABI_V1_2;
    CHECK(tripi_abi_engine_generate_ids_ex(eng, prompt, 3, &agp, &opts128,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "DSO 128B struct with v1.2 abi_version rejected");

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

    /* Real GGUF-backed BPE tokenizer through tripi_abi_engine_create + real tripi_tokenizer.c */
    {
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

        int32_t nosp_ids[64];
        int32_t nosp_n = 0;
        CHECK(tripi_abi_engine_encode(beng, prompt_txt, strlen(prompt_txt), false, false,
                                      nosp_ids, 64, &nosp_n) == TRIPI_ABI_OK && nosp_n > got_n,
              "real GGUF parse_special=false");
        for (int32_t i = 0; i < nosp_n; i++) {
            CHECK(nosp_ids[i] != 257 && nosp_ids[i] != 258, "parse_special=false avoids special IDs");
        }

        char dec_buf[128];
        size_t dec_len = 0u;
        CHECK(tripi_abi_engine_decode(beng, enc_ids, got_n, true, NULL, 0u, &dec_len) ==
              TRIPI_ABI_OK && dec_len == 7u, "real GGUF decode skip_special=true len == 7");
        CHECK(tripi_abi_engine_decode(beng, enc_ids, got_n, true, dec_buf, 6u, &dec_len) ==
              TRIPI_ABI_ERR_BUFFER_TOO_SMALL && dec_len == 7u, "real GGUF decode truncation error");
        CHECK(tripi_abi_engine_decode(beng, enc_ids, got_n, true, dec_buf, sizeof(dec_buf), &dec_len) ==
              TRIPI_ABI_OK && dec_len == 7u && dec_buf[7] == '\0' &&
              strcmp(dec_buf, "hi \xF0\x9F\x98\x80") == 0, "real GGUF decode round-trip");

        const int32_t emoji_ids[4] = { 0xF0, 0x9F, 0x98, 0x80 };
        char ebytes[4];
        for (int k = 0; k < 4; k++) {
            size_t pl = 0u;
            CHECK(tripi_abi_engine_decode_piece(beng, emoji_ids[k], &ebytes[k], 1u, &pl) ==
                  TRIPI_ABI_OK && pl == 1u, "real GGUF decode_piece partial UTF-8 byte");
        }
        CHECK(memcmp(ebytes, "\xF0\x9F\x98\x80", 4u) == 0, "real GGUF decode_piece assembled emoji");

        const int32_t trunc_utf8[2] = { 0xF0, 0x9F };
        CHECK(tripi_abi_engine_decode(beng, trunc_utf8, 2, true, dec_buf, sizeof(dec_buf), &dec_len) ==
              TRIPI_ABI_OK && dec_len == 3u && memcmp(dec_buf, "\xEF\xBF\xBD", 3u) == 0,
              "real GGUF decode partial UTF-8 -> U+FFFD");

        const int32_t inv_id = 264;
        CHECK(tripi_abi_engine_decode(beng, &inv_id, 1, true, dec_buf, sizeof(dec_buf), &dec_len) ==
              TRIPI_ABI_ERR_INVALID_TOKEN_ID, "real GGUF decode invalid ID rejected");
        CHECK(tripi_abi_engine_decode_piece(beng, -1, dec_buf, sizeof(dec_buf), &dec_len) ==
              TRIPI_ABI_ERR_INVALID_TOKEN_ID, "real GGUF decode_piece invalid ID rejected");

        tripi_abi_engine_destroy(beng);
        tripi_registry_unregister("abi-smoke-bpe");
    }

    printf("dso_real_engine_test: PASS (resets=%d)\n", ctx.resets);
    return 0;
}
EOF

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
        "$work/dso_real_engine_test.c" \
        -L"$stage/usr/local/lib" -Wl,-rpath,'$ORIGIN/../lib' -ltripi_engine -ltripi_runtime_int -lm \
        -o "$stage/usr/local/bin/test_dso_real_engine"

    echo "== [$label] running REAL 4-DSO engine ABI v1.0-v1.3 compatibility test from /tmp"
    (cd /tmp && env -u LD_LIBRARY_PATH TRIPI_SMOKE_GGUF="$work/smoke_bpe.gguf" \
        ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
        "$stage/usr/local/bin/test_dso_real_engine")

    # 6. Verify Makefile uninstall removes BOTH libtripi_engine and libtripi_runtime_int + headers cleanly
    make -C "$ROOT" uninstall DESTDIR="$stage" PREFIX=/usr/local >/dev/null
    for leftover in \
        "$stage/usr/local/lib/libtripi_engine.so" \
        "$stage/usr/local/lib/libtripi_engine.so.${SOVERSION}" \
        "$stage/usr/local/lib/libtripi_runtime_int.so" \
        "$stage/usr/local/lib/libtripi_runtime_int.so.${SOVERSION}" \
        "$stage/usr/local/include/tripi/tripi_engine_abi.h"; do
        if [ -e "$leftover" ] || [ -L "$leftover" ]; then
            echo "FAIL ($label): make uninstall left artifact behind: $leftover" >&2
            exit 1
        fi
    done
}

build_and_test release
build_and_test asan -fsanitize=address,undefined -fno-omit-frame-pointer

echo "test_abi_smoke: ALL PASS"
