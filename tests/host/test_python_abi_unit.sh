#!/usr/bin/env bash
# Host-native D1 Python ctypes ABI & wheel conformance suite.
#
# Verifies:
#   1. C-vs-Python struct sizeof, alignment, and EVERY field offset/size against
#      live host C compiler probe AND AArch64 (Cortex-A720) LP64 cross-compile assertions.
#   2. Zero-dependency wheel build (bindings/python/build_wheel.py) + PEP 427
#      RECORD SHA-256 verification + outside-source-tree installation in /tmp.
#   3. Full conformance suite (bindings/python/tests/test_tripi_ctypes.py) imported
#      strictly from the installed /tmp wheel against:
#        - Real ABI v1.2 DSO (compiled from real tripi_engine_abi.c + tripi_tokenizer.c +
#          tripi_gguf.c + tripi_config.c + libtripi_engine.map + atomic concurrency & leak guard)
#        - Pure ABI v1.0-only DSO (graceful degradation + TriPiAbiError on v1.1/v1.2)
#        - Major-mismatch v2.0 DSO and corrupt/missing DSOs
#        - Package-relative lib/ DSO discovery
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CC="${CC:-gcc}"
PYTHON="${PYTHON:-python3}"
TMP="$(mktemp -d /tmp/tripi_python_abi_unit.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

echo "== [1/6] C struct layout probe (host x86_64/native) & AArch64 LP64 cross-check"
cat > "$TMP/layout_probe.c" <<'EOF'
#include "tripi_engine_abi.h"

#include <stddef.h>
#include <stdio.h>

/* Verify frozen LP64 AArch64 & x86_64 invariants at compile time as well. */
#if defined(__LP64__)
_Static_assert(sizeof(TriPiAbiEngineConfig) == 64u && _Alignof(TriPiAbiEngineConfig) == 8u, "cfg");
_Static_assert(sizeof(TriPiAbiGenParams) == 56u && _Alignof(TriPiAbiGenParams) == 8u, "gp");
_Static_assert(offsetof(TriPiAbiGenParams, n_stop_strings) == 48u, "gp tail pad [52..55]");
_Static_assert(sizeof(TriPiAbiEngineInfo) == 144u && _Alignof(TriPiAbiEngineInfo) == 8u, "info");
_Static_assert(sizeof(TriPiAbiGenStats) == 88u && _Alignof(TriPiAbiGenStats) == 8u, "stats");
_Static_assert(sizeof(TriPiAbiLogitBias) == 8u && _Alignof(TriPiAbiLogitBias) == 4u, "bias");
_Static_assert(sizeof(TriPiAbiLogprobAlt) == 24u && _Alignof(TriPiAbiLogprobAlt) == 8u, "lp_alt");
_Static_assert(sizeof(TriPiAbiTokenLogprob) == 48u && _Alignof(TriPiAbiTokenLogprob) == 8u, "lp_tok");
_Static_assert(sizeof(TriPiAbiGenOptions) == 128u && _Alignof(TriPiAbiGenOptions) == 8u, "opts");
#endif

#define PF(T, f, comma) \
    printf("      \"%s\": [%zu, %zu]%s\n", #f, offsetof(T, f), sizeof(((T *)0)->f), (comma))

int main(void) {
    printf("{\n");

    printf("  \"TriPiAbiEngineConfig\": {\n    \"size\": %zu, \"align\": %zu, \"fields\": {\n",
           sizeof(TriPiAbiEngineConfig), _Alignof(TriPiAbiEngineConfig));
    PF(TriPiAbiEngineConfig, struct_size, ",");
    PF(TriPiAbiEngineConfig, gguf_path, ",");
    PF(TriPiAbiEngineConfig, npu_cache_dir, ",");
    PF(TriPiAbiEngineConfig, spv_dir, ",");
    PF(TriPiAbiEngineConfig, n_threads, ",");
    PF(TriPiAbiEngineConfig, tmax, ",");
    PF(TriPiAbiEngineConfig, kv_type, ",");
    PF(TriPiAbiEngineConfig, kv_window, ",");
    PF(TriPiAbiEngineConfig, kv_sinks, ",");
    PF(TriPiAbiEngineConfig, gpu_head_frac, ",");
    PF(TriPiAbiEngineConfig, npu_policy, ",");
    PF(TriPiAbiEngineConfig, gpu_head_policy, ",");
    PF(TriPiAbiEngineConfig, bounded_kv_policy, ",");
    PF(TriPiAbiEngineConfig, log_plan, "");
    printf("    }\n  },\n");

    printf("  \"TriPiAbiGenParams\": {\n    \"size\": %zu, \"align\": %zu, \"fields\": {\n",
           sizeof(TriPiAbiGenParams), _Alignof(TriPiAbiGenParams));
    PF(TriPiAbiGenParams, struct_size, ",");
    PF(TriPiAbiGenParams, max_new, ",");
    PF(TriPiAbiGenParams, temperature, ",");
    PF(TriPiAbiGenParams, top_k, ",");
    PF(TriPiAbiGenParams, top_p, ",");
    PF(TriPiAbiGenParams, repeat_penalty, ",");
    PF(TriPiAbiGenParams, seed, ",");
    PF(TriPiAbiGenParams, mtp_policy, ",");
    PF(TriPiAbiGenParams, pld_policy, ",");
    PF(TriPiAbiGenParams, eagle3_policy, ",");
    PF(TriPiAbiGenParams, drafter_policy, ",");
    PF(TriPiAbiGenParams, stop_strings, ",");
    PF(TriPiAbiGenParams, n_stop_strings, "");
    printf("    }\n  },\n");

    printf("  \"TriPiAbiEngineInfo\": {\n    \"size\": %zu, \"align\": %zu, \"fields\": {\n",
           sizeof(TriPiAbiEngineInfo), _Alignof(TriPiAbiEngineInfo));
    PF(TriPiAbiEngineInfo, struct_size, ",");
    PF(TriPiAbiEngineInfo, family, ",");
    PF(TriPiAbiEngineInfo, arch, ",");
    PF(TriPiAbiEngineInfo, nl, ",");
    PF(TriPiAbiEngineInfo, H, ",");
    PF(TriPiAbiEngineInfo, NH, ",");
    PF(TriPiAbiEngineInfo, NKV, ",");
    PF(TriPiAbiEngineInfo, HD, ",");
    PF(TriPiAbiEngineInfo, NE, ",");
    PF(TriPiAbiEngineInfo, TOPK, ",");
    PF(TriPiAbiEngineInfo, FF, ",");
    PF(TriPiAbiEngineInfo, vocab, ",");
    PF(TriPiAbiEngineInfo, tmax, ",");
    PF(TriPiAbiEngineInfo, kv_type, ",");
    PF(TriPiAbiEngineInfo, kv_bytes, ",");
    PF(TriPiAbiEngineInfo, has_npu, ",");
    PF(TriPiAbiEngineInfo, has_gpu_head, ",");
    PF(TriPiAbiEngineInfo, has_mtp, ",");
    PF(TriPiAbiEngineInfo, can_batch, ",");
    PF(TriPiAbiEngineInfo, load_s, "");
    printf("    }\n  },\n");

    printf("  \"TriPiAbiGenStats\": {\n    \"size\": %zu, \"align\": %zu, \"fields\": {\n",
           sizeof(TriPiAbiGenStats), _Alignof(TriPiAbiGenStats));
    PF(TriPiAbiGenStats, struct_size, ",");
    PF(TriPiAbiGenStats, prompt_tokens, ",");
    PF(TriPiAbiGenStats, generated_tokens, ",");
    PF(TriPiAbiGenStats, prefill_s, ",");
    PF(TriPiAbiGenStats, decode_s, ",");
    PF(TriPiAbiGenStats, pp_tps, ",");
    PF(TriPiAbiGenStats, decode_tps, ",");
    PF(TriPiAbiGenStats, ttft_ms, ",");
    PF(TriPiAbiGenStats, finish_reason, "");
    printf("    }\n  },\n");

    printf("  \"TriPiAbiLogitBias\": {\n    \"size\": %zu, \"align\": %zu, \"fields\": {\n",
           sizeof(TriPiAbiLogitBias), _Alignof(TriPiAbiLogitBias));
    PF(TriPiAbiLogitBias, token_id, ",");
    PF(TriPiAbiLogitBias, bias, "");
    printf("    }\n  },\n");

    printf("  \"TriPiAbiLogprobAlt\": {\n    \"size\": %zu, \"align\": %zu, \"fields\": {\n",
           sizeof(TriPiAbiLogprobAlt), _Alignof(TriPiAbiLogprobAlt));
    PF(TriPiAbiLogprobAlt, token_id, ",");
    PF(TriPiAbiLogprobAlt, logprob, ",");
    PF(TriPiAbiLogprobAlt, utf8_bytes, ",");
    PF(TriPiAbiLogprobAlt, utf8_len, "");
    printf("    }\n  },\n");

    printf("  \"TriPiAbiTokenLogprob\": {\n    \"size\": %zu, \"align\": %zu, \"fields\": {\n",
           sizeof(TriPiAbiTokenLogprob), _Alignof(TriPiAbiTokenLogprob));
    PF(TriPiAbiTokenLogprob, struct_size, ",");
    PF(TriPiAbiTokenLogprob, token_id, ",");
    PF(TriPiAbiTokenLogprob, utf8_bytes, ",");
    PF(TriPiAbiTokenLogprob, utf8_len, ",");
    PF(TriPiAbiTokenLogprob, logprob, ",");
    PF(TriPiAbiTokenLogprob, draw_prob, ",");
    PF(TriPiAbiTokenLogprob, top_alternatives, ",");
    PF(TriPiAbiTokenLogprob, n_top_alternatives, ",");
    PF(TriPiAbiTokenLogprob, reserved, "");
    printf("    }\n  },\n");

    printf("  \"TriPiAbiGenOptions\": {\n    \"size\": %zu, \"align\": %zu, \"fields\": {\n",
           sizeof(TriPiAbiGenOptions), _Alignof(TriPiAbiGenOptions));
    PF(TriPiAbiGenOptions, struct_size, ",");
    PF(TriPiAbiGenOptions, abi_version, ",");
    PF(TriPiAbiGenOptions, flags, ",");
    PF(TriPiAbiGenOptions, reserved, ",");
    PF(TriPiAbiGenOptions, min_p, ",");
    PF(TriPiAbiGenOptions, typical_p, ",");
    PF(TriPiAbiGenOptions, presence_penalty, ",");
    PF(TriPiAbiGenOptions, frequency_penalty, ",");
    PF(TriPiAbiGenOptions, penalty_window, ",");
    PF(TriPiAbiGenOptions, top_logprobs, ",");
    PF(TriPiAbiGenOptions, logprobs, ",");
    PF(TriPiAbiGenOptions, n_logit_biases, ",");
    PF(TriPiAbiGenOptions, logit_biases, ",");
    PF(TriPiAbiGenOptions, logprob_cb, ",");
    PF(TriPiAbiGenOptions, logprob_user, ",");
    PF(TriPiAbiGenOptions, reserved_v1_3, "");
    printf("    }\n  }\n");

    printf("}\n");
    return 0;
}
EOF

"$CC" -std=gnu11 -O1 -g -Wall -Wextra -Werror -I"$ROOT/csrc" \
    "$TMP/layout_probe.c" -o "$TMP/layout_probe"
"$TMP/layout_probe" > "$TMP/layout_probe.json"

if command -v zig >/dev/null 2>&1; then
    zig cc -target aarch64-linux-gnu -mcpu=cortex_a720 -std=gnu11 -O2 \
        -Wall -Wextra -Werror -I"$ROOT/csrc" -c "$TMP/layout_probe.c" \
        -o "$TMP/layout_probe_aarch64.o"
    echo "  AArch64 LP64 _Static_assert layout cross-check: PASS"
fi

echo "== [2/6] Building pure-Python wheel & verifying PEP 427 RECORD integrity"
WHL_PATH="$("$PYTHON" "$ROOT/bindings/python/build_wheel.py" --out-dir "$TMP/dist")"
test -f "$WHL_PATH"

"$PYTHON" - "$WHL_PATH" "$ROOT/VERSION" "$TMP/site-packages" <<'PYEOF'
import base64
import hashlib
import os
import sys
import zipfile
from pathlib import Path

whl_path = Path(sys.argv[1])
repo_ver = Path(sys.argv[2]).read_text(encoding="utf-8").strip()
import re as _re
_tag_map = {"alpha": "a", "a": "a", "beta": "b", "b": "b", "rc": "rc"}
_m = _re.match(r"^([0-9]+(?:\.[0-9]+)*)-(alpha|a|beta|b|rc)\.?([0-9]+)$", repo_ver)
pep440_ver = f"{_m.group(1)}{_tag_map[_m.group(2)]}{_m.group(3)}" if _m else repo_ver
site_dir = Path(sys.argv[3])
site_dir.mkdir(parents=True, exist_ok=True)

assert whl_path.name == f"tripi-{pep440_ver}-py3-none-any.whl", f"unexpected wheel name: {whl_path.name}"

with zipfile.ZipFile(whl_path, "r") as zf:
    names = set(zf.namelist())
    dist_info = f"tripi-{pep440_ver}.dist-info"
    for req in (
        "tripi/__init__.py",
        "tripi/_abi.py",
        "tripi/_library.py",
        "tripi/engine.py",
        f"{dist_info}/METADATA",
        f"{dist_info}/WHEEL",
        f"{dist_info}/RECORD",
    ):
        assert req in names, f"missing {req} from wheel"

    # Verify RECORD sha256 digests and sizes match every archive member
    rec_text = zf.read(f"{dist_info}/RECORD").decode("utf-8")
    recorded = {}
    for line in rec_text.splitlines():
        arc, digest, size = line.split(",")
        recorded[arc] = (digest, size)
    assert set(recorded.keys()) == names, "RECORD does not match archive members"
    for arc, (digest, size) in recorded.items():
        if arc == f"{dist_info}/RECORD":
            assert digest == "" and size == ""
            continue
        raw = zf.read(arc)
        exp_b64 = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        assert digest == f"sha256={exp_b64}", f"digest mismatch for {arc}"
        assert int(size) == len(raw), f"size mismatch for {arc}"

    # Unpack wheel cleanly outside source tree (zero third-party pip requirement)
    zf.extractall(site_dir)

print(f"  Verified & unpacked wheel {whl_path.name} -> {site_dir}")
PYEOF

echo "== [3/6] Compiling ABI v1.3 (split 2-DSO), v1.2-only, v1.0-only, v2.0, and corrupt DSO fixtures in /tmp"
mkdir -p "$TMP/lib_v12" "$TMP/lib_v12_only" "$TMP/lib_v10" "$TMP/lib_v20" "$TMP/lib_corrupt" "$TMP/lib_missing"

# Generate tiny real GGUF v3 BPE tokenizer fixture for v1.2 DSO
"$PYTHON" - "$TMP/test_bpe.gguf" <<'PYEOF'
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
    kv_str("general.architecture", b"py_abi_bpe"),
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

# 3a. Real ABI v1.2 DSO (real tripi_engine_abi.c + tripi_config.c + tripi_tokenizer.c + tripi_gguf.c + map)
cat > "$TMP/v12_harness.c" <<'EOF'
#define _POSIX_C_SOURCE 200809L
#include "tripi_engine_c.h"
#include "tripi_config.h"
#include "tripi_gguf.h"
#include "tripi_registry.h"
#include "tripi_tokenizer.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct TriPiEngine {
    TriPiEngineConfig   cfg;
    TriPiEngineInfo     info;
    TriPiResolvedConfig resolved;
    TriPiGguf          *gguf;
    TriPiTokenizer     *tok;
    int                 last_error;
    atomic_int          in_flight;
    atomic_int          race_detected;
};

static const TriPiArchDescriptor g_descs[3] = {
    { .name = "dense",    .family = TRIPI_FAMILY_DENSE },
    { .name = "moe",      .family = TRIPI_FAMILY_MOE   },
    { .name = "qwen4exp", .family = TRIPI_FAMILY_QWEN4 },
};

static void tiny_sleep_us(long us) {
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = us * 1000L;
    nanosleep(&ts, NULL);
}

static int enter_guard(TriPiEngine *eng) {
    int prev = atomic_fetch_add_explicit(&eng->in_flight, 1, memory_order_acq_rel);
    if (prev != 0) {
        atomic_store_explicit(&eng->race_detected, 1, memory_order_release);
        eng->last_error = -6;
        return -1;
    }
    return 0;
}

static void leave_guard(TriPiEngine *eng) {
    atomic_fetch_sub_explicit(&eng->in_flight, 1, memory_order_acq_rel);
}

size_t tripi_registry_count(void) { return sizeof(g_descs) / sizeof(g_descs[0]); }
const TriPiArchDescriptor *tripi_registry_get(size_t i) {
    return (i < tripi_registry_count()) ? &g_descs[i] : NULL;
}

void tripi_engine_config_default(TriPiEngineConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->tmax = 4096;
    cfg->kv_type = -1;
    cfg->npu_policy = TRIPI_POLICY_AUTO;
    cfg->gpu_head_policy = TRIPI_POLICY_OFF;
    cfg->bounded_kv_policy = TRIPI_POLICY_OFF;
    cfg->lora_scale = 1.0f;
}

void tripi_gen_params_default(TriPiGenParams *p) {
    memset(p, 0, sizeof(*p));
    p->max_new = 128;
    p->temperature = 0.0f;
    p->top_k = 40;
    p->top_p = 0.95f;
    p->repeat_penalty = 1.0f;
    p->seed = 42ULL;
}

TriPiEngine *tripi_engine_create(const TriPiEngineConfig *cfg) {
    if (!cfg || !cfg->gguf_path || !cfg->gguf_path[0]) return NULL;
    TriPiGguf *g = tripi_gguf_open(cfg->gguf_path);
    if (!g) return NULL;
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    if (!tok) {
        tripi_gguf_close(g);
        return NULL;
    }
    TriPiEngine *eng = (TriPiEngine *)calloc(1, sizeof(TriPiEngine));
    if (!eng) {
        tripi_tok_free(tok);
        tripi_gguf_close(g);
        return NULL;
    }
    eng->cfg = *cfg;
    eng->gguf = g;
    eng->tok = tok;
    atomic_init(&eng->in_flight, 0);
    atomic_init(&eng->race_detected, 0);

    eng->info.family = TRIPI_FAMILY_DENSE;
    snprintf(eng->info.arch, sizeof(eng->info.arch), "py-abi-v12-bpe");
    eng->info.nl = 4;
    eng->info.H = 16;
    eng->info.NH = 4;
    eng->info.NKV = 2;
    eng->info.HD = 4;
    eng->info.FF = 32;
    eng->info.vocab = tripi_tok_vocab_size(tok);
    eng->info.tmax = (cfg->tmax > 0) ? cfg->tmax : 4096;
    eng->info.kv_type = (cfg->kv_type >= 0) ? cfg->kv_type : 0;
    eng->info.kv_bytes = 65536ULL;
    eng->info.can_batch = true;
    eng->info.load_s = 0.01;

    TriPiConfigModelInput minp = {
        .n_threads = cfg->n_threads,
        .tmax = eng->info.tmax,
        .kv_type = eng->info.kv_type,
        .kv_window = cfg->kv_window,
        .kv_sinks = cfg->kv_sinks,
        .gpu_head_frac = cfg->gpu_head_frac,
        .spv_dir = cfg->spv_dir,
    };
    tripi_config_resolve_all(NULL, &minp, 0, NULL, &eng->resolved);
    return eng;
}

void tripi_engine_destroy(TriPiEngine *eng) {
    if (!eng) return;
    tripi_tok_free(eng->tok);
    tripi_gguf_close(eng->gguf);
    free(eng);
}

void tripi_engine_reset(TriPiEngine *eng) {
    if (!eng) return;
    if (enter_guard(eng) != 0) { leave_guard(eng); return; }
    eng->last_error = atomic_load_explicit(&eng->race_detected, memory_order_acquire) ? -6 : 0;
    leave_guard(eng);
}

int tripi_engine_last_error(const TriPiEngine *eng) {
    if (!eng) return -1;
    if (atomic_load_explicit(&eng->race_detected, memory_order_acquire)) return -6;
    return eng->last_error;
}

void tripi_engine_info(const TriPiEngine *eng, TriPiEngineInfo *out) {
    if (!eng || !out) return;
    *out = eng->info;
}

const TriPiResolvedConfig *tripi_engine_resolved_config(const TriPiEngine *eng) {
    return (eng && eng->resolved.initialized) ? &eng->resolved : NULL;
}

const TriPiTokenizer *tripi_engine_tokenizer(const TriPiEngine *eng) {
    return eng ? eng->tok : NULL;
}

int tripi_engine_prefill_ex(TriPiEngine *eng, const int32_t *ids, int n, int pos0,
                            bool do_head, float *out_h, int32_t *out_tok) {
    if (!eng || !ids || n <= 0 || pos0 < 0) return -1;
    if (enter_guard(eng) != 0) { leave_guard(eng); return -6; }
    tiny_sleep_us(200);
    int32_t acc = pos0;
    for (int i = 0; i < n; i++) acc = (acc * 7 + ids[i] + 5) % eng->info.vocab;
    if (acc < 0) acc += eng->info.vocab;
    if (out_h) {
        for (int j = 0; j < eng->info.H; j++) out_h[j] = (float)(acc + j);
    }
    if (out_tok) *out_tok = do_head ? acc : -1;
    leave_guard(eng);
    return 0;
}

int tripi_engine_step_ex(TriPiEngine *eng, int32_t tok, int pos,
                         float *out_h, int32_t *out_tok) {
    if (!eng || pos < 0) return -1;
    if (enter_guard(eng) != 0) { leave_guard(eng); return -6; }
    tiny_sleep_us(200);
    int32_t nt = (tok * 3 + pos + 11) % eng->info.vocab;
    if (nt < 0) nt += eng->info.vocab;
    if (out_h) {
        for (int j = 0; j < eng->info.H; j++) out_h[j] = (float)(nt + j);
    }
    if (out_tok) *out_tok = nt;
    leave_guard(eng);
    return 0;
}

int tripi_engine_generate_ids(TriPiEngine *eng,
                              const int32_t *prompt_ids, int n_prompt,
                              const TriPiGenParams *params,
                              TriPiTokenCallback cb, void *cb_user,
                              int32_t **out_ids_opt, int *out_n_ids_opt,
                              TriPiGenStats *out_stats) {
    if (!eng || !prompt_ids || n_prompt <= 0) return -1;
    if (enter_guard(eng) != 0) { leave_guard(eng); return -6; }
    tiny_sleep_us(300);

    TriPiGenParams gp;
    if (params) gp = *params;
    else tripi_gen_params_default(&gp);

    int max_new = (gp.max_new > 0) ? gp.max_new : 4;
    if (max_new > 32) max_new = 32;

    bool has_stop_at_2 = false;
    if (gp.stop_strings && gp.n_stop_strings > 0) {
        for (int i = 0; i < gp.n_stop_strings; i++) {
            if (gp.stop_strings[i] && strcmp(gp.stop_strings[i], "STOP_AT_2") == 0) {
                has_stop_at_2 = true;
            }
        }
    }

    int32_t *ids = (int32_t *)malloc((size_t)max_new * sizeof(int32_t));
    if (!ids) { leave_guard(eng); return -1; }

    int32_t state = (int32_t)(gp.seed & 0xFFu);
    for (int i = 0; i < n_prompt; i++) state = (state * 5 + prompt_ids[i]) % eng->info.vocab;

    int emitted = 0;
    const char *reason = "length";
    for (int i = 0; i < max_new; i++) {
        state = (state * 13 + i + 7) % eng->info.vocab;
        ids[emitted++] = state;
        if (cb) {
            const char *p_ptr = NULL;
            size_t p_len = 0u;
            char fallback[16];
            if (i == 0) {
                p_ptr = "a\0b";
                p_len = 3u;
            } else if (i == 1) {
                p_ptr = "\xF0\x9F";
                p_len = 2u;
            } else if (i == 2) {
                p_ptr = "\x98\x80";
                p_len = 2u;
            } else {
                int fl = snprintf(fallback, sizeof(fallback), "tok%d", (int)state);
                p_ptr = fallback;
                p_len = (size_t)fl;
            }
            if (cb(state, p_ptr, p_len, cb_user) != 0) {
                reason = "cancelled";
                break;
            }
        }
        if (has_stop_at_2 && emitted == 2) {
            reason = "stop";
            break;
        }
    }

    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->prompt_tokens = n_prompt;
        out_stats->generated_tokens = emitted;
        out_stats->prefill_s = 0.005;
        out_stats->decode_s = 0.010;
        out_stats->pp_tps = (double)n_prompt / 0.005;
        out_stats->decode_tps = (double)emitted / 0.010;
        out_stats->ttft_ms = 5.0;
        snprintf(out_stats->finish_reason, sizeof(out_stats->finish_reason), "%s", reason);
    }

    if (out_ids_opt) {
        *out_ids_opt = ids;
        if (out_n_ids_opt) *out_n_ids_opt = emitted;
    } else {
        if (out_n_ids_opt) *out_n_ids_opt = emitted;
        free(ids);
    }
    leave_guard(eng);
    return 0;
}

#include "tripi_req_opts.h"
#include "tripi_engine_abi.h"

int tripi_engine_generate_ids_opts(TriPiEngine *eng,
                                   const int32_t *prompt_ids, int n_prompt,
                                   const TriPiGenParams *params,
                                   const TriPiReqOptions *opts,
                                   TriPiTokenCallback cb, void *cb_user,
                                   int32_t **out_ids_opt, int *out_n_ids_opt,
                                   TriPiGenStats *out_stats) {
    if (!eng || !prompt_ids || n_prompt <= 0) return -1;
    if (!opts || (!tripi_req_opts_has_sampling_extensions(opts) && !opts->logprobs && !opts->logprob_sink)) {
        return tripi_engine_generate_ids(eng, prompt_ids, n_prompt, params,
                                         cb, cb_user,
                                         out_ids_opt, out_n_ids_opt, out_stats);
    }
    if (enter_guard(eng) != 0) { leave_guard(eng); return -6; }
    tiny_sleep_us(200);

    TriPiGenParams gp;
    if (params) gp = *params;
    else tripi_gen_params_default(&gp);

    int vocab = eng->info.vocab;
    if (tripi_req_opts_validate(opts, vocab, NULL, 0) != 0) {
        leave_guard(eng);
        return -1;
    }

    int max_new = (gp.max_new > 0) ? gp.max_new : 4;
    if (max_new > 32) max_new = 32;

    int32_t *ids = (int32_t *)malloc((size_t)max_new * sizeof(int32_t));
    float *logits = (float *)malloc((size_t)vocab * sizeof(float));
    int32_t *hist = (int32_t *)malloc((size_t)(n_prompt + max_new) * sizeof(int32_t));
    if (!ids || !logits || !hist) {
        free(ids); free(logits); free(hist);
        leave_guard(eng);
        return -1;
    }
    memcpy(hist, prompt_ids, (size_t)n_prompt * sizeof(int32_t));
    int n_hist = n_prompt;

    uint64_t rng = gp.seed ? gp.seed : 42ULL;
    int emitted = 0;
    const char *reason = "length";
    for (int i = 0; i < max_new; i++) {
        for (int v = 0; v < vocab; v++) {
            int d = ((v * 17 + i * 31 + n_prompt * 7) % 100);
            logits[v] = -4.0f + 0.05f * (float)d;
        }
        TriPiSampleResult sr;
        memset(&sr, 0, sizeof(sr));
        if (tripi_engine_sample_ex(logits, vocab, &gp, opts, &rng, hist, n_hist, NULL, NULL, &sr) != 0) {
            free(ids); free(logits); free(hist);
            leave_guard(eng);
            return -1;
        }
        int32_t tok = sr.token_id;
        ids[emitted++] = tok;
        hist[n_hist++] = tok;

        char pbuf[64];
        size_t plen = 0u;
        if (tripi_abi_engine_decode_piece(eng, tok, pbuf, sizeof(pbuf), &plen) != TRIPI_ABI_OK) {
            plen = (size_t)snprintf(pbuf, sizeof(pbuf), "t%d", (int)tok);
        }

        if (opts->logprobs && opts->logprob_sink && sr.has_logprobs) {
            TriPiLogprobAltInfo alts[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS];
            char alt_bufs[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS][64];
            int32_t n_alt = sr.n_top_logprobs;
            if (n_alt > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) n_alt = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
            for (int32_t a = 0; a < n_alt; a++) {
                size_t alen = 0u;
                if (tripi_abi_engine_decode_piece(eng, sr.top_logprobs[a].token_id,
                                                  alt_bufs[a], sizeof(alt_bufs[a]), &alen) != TRIPI_ABI_OK) {
                    alen = (size_t)snprintf(alt_bufs[a], sizeof(alt_bufs[a]), "a%d", (int)sr.top_logprobs[a].token_id);
                }
                alts[a].token_id   = sr.top_logprobs[a].token_id;
                alts[a].utf8_bytes = alt_bufs[a];
                alts[a].utf8_len   = alen;
                alts[a].logprob    = sr.top_logprobs[a].logprob;
            }
            TriPiTokenLogprob ev;
            memset(&ev, 0, sizeof(ev));
            ev.token_id           = tok;
            ev.utf8_bytes         = pbuf;
            ev.utf8_len           = plen;
            ev.logprob            = sr.logprob;
            ev.draw_prob          = sr.draw_prob;
            ev.top_alternatives   = (n_alt > 0) ? alts : NULL;
            ev.n_top_alternatives = n_alt;
            if (opts->logprob_sink(&ev, opts->logprob_sink_user) != 0) {
                reason = "cancelled";
                break;
            }
        }
        if (cb && cb(tok, pbuf, plen, cb_user) != 0) {
            reason = "cancelled";
            break;
        }
    }
    free(logits);
    free(hist);

    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->prompt_tokens    = n_prompt;
        out_stats->generated_tokens = emitted;
        out_stats->prefill_s        = 0.005;
        out_stats->decode_s         = 0.010;
        out_stats->pp_tps           = (double)n_prompt / 0.005;
        out_stats->decode_tps       = (double)emitted / 0.010;
        out_stats->ttft_ms          = 5.0;
        snprintf(out_stats->finish_reason, sizeof(out_stats->finish_reason), "%s", reason);
    }
    if (out_ids_opt) {
        *out_ids_opt = ids;
        if (out_n_ids_opt) *out_n_ids_opt = emitted;
    } else {
        if (out_n_ids_opt) *out_n_ids_opt = emitted;
        free(ids);
    }
    leave_guard(eng);
    return 0;
}
EOF

# Build split 2-DSO stack: libtripi_runtime_int.so.1 + libtripi_engine.so.1 ($ORIGIN RPATH, strictly 25 public syms)
"$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter -I"$ROOT/csrc" \
    -shared -Wl,-soname,libtripi_runtime_int.so.1 -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' \
    "$ROOT/csrc/tripi_req_opts.c" \
    "$ROOT/csrc/tripi_config.c" \
    "$ROOT/csrc/tripi_sampler.c" \
    "$ROOT/csrc/tripi_tokenizer.c" \
    "$ROOT/csrc/tripi_gguf.c" \
    "$ROOT/csrc/tripi_hash.c" \
    "$TMP/v12_harness.c" \
    -lm -pthread -o "$TMP/lib_v12/libtripi_runtime_int.so.1"
ln -sf libtripi_runtime_int.so.1 "$TMP/lib_v12/libtripi_runtime_int.so"

"$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -Wno-unused-parameter -I"$ROOT/csrc" \
    -shared -Wl,-soname,libtripi_engine.so.1 -Wl,--version-script="$ROOT/csrc/exports/libtripi_engine.map" \
    -Wl,-rpath,'$ORIGIN:$ORIGIN/../lib' -Wl,--no-undefined \
    "$ROOT/csrc/tripi_engine_abi.c" \
    -L"$TMP/lib_v12" -ltripi_runtime_int \
    -o "$TMP/lib_v12/libtripi_engine.so.1"
ln -sf libtripi_engine.so.1 "$TMP/lib_v12/libtripi_engine.so"

# Verify libtripi_engine.so.1 exports strictly the 25 public symbols
ENG_PUB_CNT="$(nm -D --defined-only "$TMP/lib_v12/libtripi_engine.so.1" | awk '$2 != "A" { print $3 }' | wc -l)"
if [[ "$ENG_PUB_CNT" -ne 25 ]]; then
    echo "FAIL: libtripi_engine.so.1 exported $ENG_PUB_CNT symbols (expected strictly 25)" >&2
    nm -D --defined-only "$TMP/lib_v12/libtripi_engine.so.1" >&2
    exit 1
fi

# 3a2. Pure ABI v1.2-only DSO (proves Python has_abi_v1_3=False & require_abi_v1_3 raises TriPiAbiError)
cat > "$TMP/v12_only_dso.c" <<'EOF'
#include "tripi_engine_abi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct TriPiEngine { int32_t tmax; };
uint32_t tripi_engine_abi_version(void) { return TRIPI_ENGINE_ABI_V1_2; }
int tripi_engine_check_abi(uint32_t expected, uint32_t *out_actual) {
    uint32_t actual = TRIPI_ENGINE_ABI_V1_2;
    if (out_actual) *out_actual = actual;
    uint32_t emaj = (expected >> 16) & 0xFFFFu;
    uint32_t emin = expected & 0xFFFFu;
    return (emaj == 1u && emin <= 2u) ? 0 : -1;
}
const char *tripi_engine_version_string(void) { return "1.17.0"; }
void tripi_abi_config_default(TriPiAbiEngineConfig *c) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
    c->struct_size = (uint32_t)sizeof(*c);
    c->tmax = 4096; c->kv_type = -1;
}
int tripi_abi_config_default_sized(TriPiAbiEngineConfig *c, size_t cap) {
    if (!c || cap < sizeof(*c)) return -1;
    tripi_abi_config_default(c);
    return 0;
}
void tripi_abi_gen_params_default(TriPiAbiGenParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->struct_size = (uint32_t)sizeof(*p);
    p->max_new = 128; p->top_k = 40; p->top_p = 0.95f; p->repeat_penalty = 1.0f; p->seed = 42ULL;
}
int tripi_abi_gen_params_default_sized(TriPiAbiGenParams *p, size_t cap) {
    if (!p || cap < sizeof(*p)) return -1;
    tripi_abi_gen_params_default(p);
    return 0;
}
int tripi_abi_gen_options_default_sized(TriPiAbiGenOptions *o, size_t cap) {
    if (!o || (cap != TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE && cap < TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE)) return -1;
    size_t n = (cap == TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE) ? TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE : TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE;
    memset(o, 0, n);
    o->struct_size = (uint32_t)n;
    o->abi_version = TRIPI_ENGINE_ABI_V1_2;
    return 0;
}
TriPiEngine *tripi_abi_engine_create(const TriPiAbiEngineConfig *c) {
    if (!c || c->struct_size != sizeof(*c) || !c->gguf_path) return NULL;
    TriPiEngine *e = (TriPiEngine *)calloc(1, sizeof(*e));
    if (e) e->tmax = c->tmax > 0 ? c->tmax : 4096;
    return e;
}
void tripi_abi_engine_destroy(TriPiEngine *e) { free(e); }
void tripi_abi_engine_reset(TriPiEngine *e) { (void)e; }
int  tripi_abi_engine_last_error(const TriPiEngine *e) { return e ? 0 : -1; }
int  tripi_abi_engine_info(const TriPiEngine *e, TriPiAbiEngineInfo *o) {
    if (!e || !o || o->struct_size != sizeof(*o)) return -1;
    memset(o, 0, sizeof(*o));
    o->struct_size = (uint32_t)sizeof(*o);
    snprintf(o->arch, sizeof(o->arch), "v12-only-mock");
    o->H = 8; o->vocab = 64; o->tmax = e->tmax;
    return 0;
}
size_t tripi_abi_engine_resolved_config_json(const TriPiEngine *e, char *b, size_t cap) {
    (void)e; if (b && cap >= 3u) memcpy(b, "{}", 3u); return 2u;
}
size_t tripi_abi_registry_count(void) { return 1u; }
const char *tripi_abi_registry_name(size_t i) { return i == 0u ? "dense" : NULL; }
int tripi_abi_engine_prefill(TriPiEngine *e, const int32_t *ids, int n, int pos0, bool dh, float *oh, int32_t *ot) {
    (void)oh;
    if (!e || !ids || n <= 0 || pos0 < 0) return -1;
    if (ot) *ot = dh ? ((ids[0] + pos0) & 63) : -1;
    return 0;
}
int tripi_abi_engine_step(TriPiEngine *e, int32_t t, int p, float *oh, int32_t *ot) {
    (void)oh;
    if (!e || p < 0) return -1;
    if (ot) *ot = (t + p + 1) & 63;
    return 0;
}
int tripi_abi_engine_generate_ids(TriPiEngine *e, const int32_t *p, int np, const TriPiAbiGenParams *gp,
                                  TriPiAbiTokenCallback cb, void *u, int32_t **oi, int *on, TriPiAbiGenStats *st) {
    if (!e || !p || np <= 0) return -1;
    int n = (gp && gp->max_new > 0) ? gp->max_new : 2; if (n > 8) n = 8;
    int32_t *ids = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!ids) return -1;
    for (int i = 0; i < n; i++) {
        ids[i] = (p[0] + i + 1) & 63;
        if (cb && cb(ids[i], "x", 1u, u) != 0) { n = i + 1; break; }
    }
    if (st) { memset(st, 0, sizeof(*st)); st->struct_size = (uint32_t)sizeof(*st); st->prompt_tokens = np; st->generated_tokens = n; snprintf(st->finish_reason, sizeof(st->finish_reason), "length"); }
    if (oi) *oi = ids; else free(ids);
    if (on) *on = n;
    return 0;
}
int tripi_abi_engine_generate_ids_ex(TriPiEngine *e, const int32_t *p, int np, const TriPiAbiGenParams *gp,
                                     const TriPiAbiGenOptions *o, TriPiAbiTokenCallback cb, void *u,
                                     int32_t **oi, int *on, TriPiAbiGenStats *st) {
    if (o && o->struct_size != TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE && o->struct_size != TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE) return -1;
    return tripi_abi_engine_generate_ids(e, p, np, gp, cb, u, oi, on, st);
}
int32_t tripi_abi_engine_vocab_size(const TriPiEngine *e) { return e ? 64 : -1; }
int tripi_abi_engine_encode(const TriPiEngine *e, const char *t, size_t l, bool ab, bool ps, int32_t *o, int32_t c, int32_t *on) {
    (void)e; (void)t; (void)l; (void)ab; (void)ps; (void)o; (void)c; if (on) *on = 0; return TRIPI_ABI_OK;
}
int tripi_abi_engine_decode(const TriPiEngine *e, const int32_t *i, int32_t n, bool ss, char *o, size_t c, size_t *ol) {
    (void)e; (void)i; (void)n; (void)ss; (void)o; (void)c; if (ol) *ol = 0u; return TRIPI_ABI_OK;
}
int tripi_abi_engine_decode_piece(const TriPiEngine *e, int32_t t, char *o, size_t c, size_t *ol) {
    (void)e; (void)t; (void)o; (void)c; if (ol) *ol = 0u; return TRIPI_ABI_OK;
}
void tripi_abi_free(void *p) { free(p); }
EOF
"$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -I"$ROOT/csrc" \
    -shared -Wl,-soname,libtripi_engine.so.1 -Wl,--version-script="$ROOT/csrc/exports/libtripi_engine.map" \
    "$TMP/v12_only_dso.c" -o "$TMP/lib_v12_only/libtripi_engine.so.1"

# 3b. Pure ABI v1.0-only DSO (exports ONLY TRIPI_ENGINE_1.0 symbols; NO v1.1 or v1.2 symbols!)
cat > "$TMP/v10.map" <<'EOF'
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

cat > "$TMP/v10_dso.c" <<'EOF'
#define TRIPI_ABI_V1_0_STANDALONE_CLIENT
#include "abi_v1_0_snapshot.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct TriPiEngine {
    int32_t tmax;
};

uint32_t tripi_engine_abi_version(void) { return TRIPI_ENGINE_ABI_VERSION; }
int tripi_engine_check_abi(uint32_t expected, uint32_t *out_actual) {
    uint32_t actual = TRIPI_ENGINE_ABI_VERSION;
    if (out_actual) *out_actual = actual;
    uint32_t emaj = (expected >> 16) & 0xFFFFu;
    uint32_t emin = expected & 0xFFFFu;
    if (emaj != 1u || emin > 0u) return -1;
    return 0;
}
const char *tripi_engine_version_string(void) { return "1.15.2"; }

void tripi_abi_config_default(TriPiAbiEngineConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->struct_size = (uint32_t)sizeof(*cfg);
    cfg->tmax = 4096;
    cfg->kv_type = -1;
    cfg->npu_policy = TRIPI_ABI_POLICY_AUTO;
}
void tripi_abi_gen_params_default(TriPiAbiGenParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->struct_size = (uint32_t)sizeof(*p);
    p->max_new = 128;
    p->top_k = 40;
    p->top_p = 0.95f;
    p->repeat_penalty = 1.0f;
    p->seed = 42ULL;
}
TriPiEngine *tripi_abi_engine_create(const TriPiAbiEngineConfig *cfg) {
    if (!cfg || cfg->struct_size != sizeof(*cfg) || !cfg->gguf_path || !cfg->gguf_path[0]) return NULL;
    TriPiEngine *e = (TriPiEngine *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->tmax = cfg->tmax > 0 ? cfg->tmax : 4096;
    return e;
}
void tripi_abi_engine_destroy(TriPiEngine *e) { free(e); }
void tripi_abi_engine_reset(TriPiEngine *e) { (void)e; }
int tripi_abi_engine_last_error(const TriPiEngine *e) { return e ? 0 : -1; }
int tripi_abi_engine_info(const TriPiEngine *e, TriPiAbiEngineInfo *out) {
    if (!e || !out || out->struct_size != sizeof(*out)) return -1;
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    snprintf(out->arch, sizeof(out->arch), "v10-legacy-mock");
    out->H = 8;
    out->vocab = 64;
    out->tmax = e->tmax;
    return 0;
}
size_t tripi_abi_engine_resolved_config_json(const TriPiEngine *e, char *buf, size_t cap) {
    (void)e;
    if (buf && cap >= 3u) memcpy(buf, "{}", 3u);
    return 2u;
}
size_t tripi_abi_registry_count(void) { return 1u; }
const char *tripi_abi_registry_name(size_t i) { return (i == 0u) ? "dense" : NULL; }
int tripi_abi_engine_prefill(TriPiEngine *e, const int32_t *ids, int n, int pos0,
                             bool do_head, float *out_h, int32_t *out_tok) {
    (void)out_h;
    if (!e || !ids || n <= 0 || pos0 < 0) return -1;
    if (out_tok) *out_tok = do_head ? ((ids[0] + pos0) & 63) : -1;
    return 0;
}
int tripi_abi_engine_step(TriPiEngine *e, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    (void)out_h;
    if (!e || pos < 0) return -1;
    if (out_tok) *out_tok = (tok + pos + 1) & 63;
    return 0;
}
int tripi_abi_engine_generate_ids(TriPiEngine *e, const int32_t *prompt_ids, int n_prompt,
                                  const TriPiAbiGenParams *params,
                                  TriPiAbiTokenCallback cb, void *cb_user,
                                  int32_t **out_ids_opt, int *out_n_ids_opt,
                                  TriPiAbiGenStats *out_stats) {
    if (!e || !prompt_ids || n_prompt <= 0) return -1;
    int n = (params && params->max_new > 0) ? params->max_new : 2;
    if (n > 8) n = 8;
    int32_t *ids = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!ids) return -1;
    int emitted = 0;
    for (int i = 0; i < n; i++) {
        ids[emitted++] = (prompt_ids[0] + i + 1) & 63;
        if (cb && cb(ids[emitted - 1], "x", 1u, cb_user) != 0) break;
    }
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->struct_size = (uint32_t)sizeof(*out_stats);
        out_stats->prompt_tokens = n_prompt;
        out_stats->generated_tokens = emitted;
        snprintf(out_stats->finish_reason, sizeof(out_stats->finish_reason), "length");
    }
    if (out_ids_opt) *out_ids_opt = ids;
    else free(ids);
    if (out_n_ids_opt) *out_n_ids_opt = emitted;
    return 0;
}
void tripi_abi_free(void *p) { free(p); }
EOF

"$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -I"$ROOT/tests/host" \
    -shared -Wl,-soname,libtripi_engine.so.1 -Wl,--version-script="$TMP/v10.map" \
    "$TMP/v10_dso.c" -o "$TMP/lib_v10/libtripi_engine.so.1"

# 3c. Major-mismatch v2.0 DSO
cat > "$TMP/v20_dso.c" <<'EOF'
#include <stdint.h>
uint32_t tripi_engine_abi_version(void) { return 0x00020000u; }
int tripi_engine_check_abi(uint32_t expected, uint32_t *out_actual) {
    (void)expected;
    if (out_actual) *out_actual = 0x00020000u;
    return -1;
}
const char *tripi_engine_version_string(void) { return "2.0.0"; }
EOF
"$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -shared \
    -Wl,-soname,libtripi_engine.so.1 "$TMP/v20_dso.c" -o "$TMP/lib_v20/libtripi_engine.so.1"

# 3d. Corrupt DSO (no TriPi ABI symbols)
cat > "$TMP/corrupt_dso.c" <<'EOF'
int unrelated_symbol(void) { return 42; }
EOF
"$CC" -std=gnu11 -O1 -g -fPIC -Wall -Wextra -Werror -shared \
    -Wl,-soname,libtripi_engine.so.1 "$TMP/corrupt_dso.c" -o "$TMP/lib_corrupt/libtripi_engine.so.1"

echo "== [4/6] Running Python conformance suite OUTSIDE source tree (/tmp)"
cp "$ROOT/bindings/python/tests/test_tripi_ctypes.py" "$TMP/test_tripi_ctypes.py"
(
    cd /tmp
    env -u TRIPI_LIB_DIR -u TRIPI_PREFIX \
        PYTHONPATH="$TMP/site-packages" \
        TRIPI_REPO_ROOT="$ROOT" \
        TRIPI_EXPECT_INSTALL_DIR="$TMP/site-packages" \
        TRIPI_LAYOUT_PROBE_JSON="$TMP/layout_probe.json" \
        TRIPI_TEST_LIB_V12="$TMP/lib_v12" \
        TRIPI_TEST_LIB_V12_ONLY="$TMP/lib_v12_only" \
        TRIPI_TEST_LIB_V10="$TMP/lib_v10" \
        TRIPI_TEST_LIB_V20="$TMP/lib_v20" \
        TRIPI_TEST_LIB_CORRUPT="$TMP/lib_corrupt" \
        TRIPI_TEST_LIB_MISSING="$TMP/lib_missing" \
        TRIPI_TEST_GGUF="$TMP/test_bpe.gguf" \
        "$PYTHON" -I -c "import sys, unittest; sys.path.insert(0, '$TMP/site-packages'); sys.path.insert(0, '$TMP'); res = unittest.main(module='test_tripi_ctypes', exit=False, verbosity=2); sys.exit(0 if res.result.wasSuccessful() else 1)"
)

echo "== [5/6] Verifying package-relative lib/ DSO discovery (zero-arg load_library with split 2-DSO \$ORIGIN)"
mkdir -p "$TMP/site-packages/tripi/lib"
cp "$TMP/lib_v12/libtripi_runtime_int.so.1" "$TMP/site-packages/tripi/lib/libtripi_runtime_int.so.1"
cp "$TMP/lib_v12/libtripi_engine.so.1" "$TMP/site-packages/tripi/lib/libtripi_engine.so.1"
(
    cd /tmp
    env -u TRIPI_LIB_DIR -u TRIPI_PREFIX \
        "$PYTHON" -I -c "
import sys
from pathlib import Path
sys.path.insert(0, '$TMP/site-packages')
import tripi
lib = tripi.load_library()
expected = str(Path('$TMP/site-packages/tripi/lib/libtripi_engine.so.1').resolve())
assert Path(lib.path).resolve() == Path(expected), f'expected {expected}, got {lib.path}'
assert lib.abi_version == tripi.TRIPI_ENGINE_ABI_V1_3
print('  Package-relative discovery PASS:', lib.path)
"
)

echo "== [6/6] Verifying PEP 517 build & offline pip wheel install compatibility (when available)"
if (cd /tmp && "$PYTHON" -c "import importlib.util, sys; s = importlib.util.find_spec('build'); sys.exit(0 if (s and s.origin and importlib.util.find_spec('build.__main__')) else 1)"); then
    (cd /tmp && "$PYTHON" -m build --no-isolation --wheel --outdir "$TMP/pep517_dist" "$ROOT/bindings/python") >/dev/null
    PEP440_VER="$("$PYTHON" -c 'import re, pathlib, sys; tm={"alpha":"a","a":"a","beta":"b","b":"b","rc":"rc"}; v=pathlib.Path(sys.argv[1]).read_text().strip(); m=re.match(r"^([0-9]+(?:\.[0-9]+)*)-(alpha|a|beta|b|rc)\.?([0-9]+)$", v); print(f"{m.group(1)}{tm[m.group(2)]}{m.group(3)}" if m else v)' "$ROOT/VERSION")"
    test -f "$TMP/pep517_dist/tripi-${PEP440_VER}-py3-none-any.whl"
    echo "  PEP 517 build --no-isolation --wheel: PASS"
else
    echo "  PEP 517 build module not installed; stdlib build_wheel.py already verified"
fi
if (cd /tmp && "$PYTHON" -c "import importlib.util, sys; s = importlib.util.find_spec('pip'); sys.exit(0 if (s and s.origin and importlib.util.find_spec('pip.__main__')) else 1)"); then
    (cd /tmp && "$PYTHON" -m pip install --quiet --no-index --no-deps --target "$TMP/pip_site" "$WHL_PATH")
    (
        cd /tmp
        "$PYTHON" -I -c "
import sys
from pathlib import Path
sys.path.insert(0, '$TMP/pip_site')
import tripi
assert str(Path(tripi.__file__).resolve()).startswith(str(Path('$TMP/pip_site').resolve()))
print('  pip --no-index --no-deps wheel install PASS:', tripi.__file__)
"
    )
fi

echo "test_python_abi_unit: ALL PASS"
