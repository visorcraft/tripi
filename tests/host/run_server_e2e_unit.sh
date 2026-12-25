#!/bin/bash
# Host-native real loopback HTTP/HTTPS E2E verification for csrc/tripi_server_app.{h,c}
# + Phase 4B modular server routes (Files/Batches/WebUI, Contextual/BERT Embeddings,
# Rerank, Recall Migrate, Guarded Media Fetch, Bounded PDF, Ollama Hub, R2 Scoped Recall
# & 40/60 Episodic Readback + live scripts/tripi_recall_mcp.py E2E, KV-Profile & Batch
# Backends).
#
# Compiles and links the REAL server application and all active subsystems under:
#   1. ASan + UBSan + LSan
#   2. ThreadSanitizer (TSan)
#
# Uses an isolated mktemp -d directory with trap cleanup (zero fixed /tmp paths).
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
CC=${CC:-gcc}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 4)}

W=$(mktemp -d "${TMPDIR:-/tmp}/tripi-server-e2e.XXXXXX")
trap 'rm -rf "$W"' EXIT

COMMON_FLAGS=(
    -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function
    -fno-omit-frame-pointer -I"$REPO/csrc" -I"$HERE"
)

SRCS=(
    "$HERE/test_server_e2e_unit.c"
    "$REPO/csrc/tripi_server_app.c"
    "$REPO/csrc/tripi_server_routes_files.c"
    "$REPO/csrc/tripi_server_routes_embed_rerank.c"
    "$REPO/csrc/tripi_server_routes_media_pdf.c"
    "$REPO/csrc/tripi_server_routes_ckpt.c"
    "$REPO/csrc/tripi_server_routes_imgedit.c"
    "$REPO/csrc/tripi_server_routes_audio.c"
    "$REPO/csrc/tripi_server_routes_video.c"
    "$REPO/csrc/tripi_server_http.c"
    "$REPO/csrc/tripi_server_lifecycle.c"
    "$REPO/csrc/tripi_server_admin.c"
    "$REPO/csrc/tripi_ollama.c"
    "$REPO/csrc/tripi_ollama_hub.c"
    "$REPO/csrc/tripi_responses.c"
    "$REPO/csrc/tripi_response_store.c"
    "$REPO/csrc/tripi_anthropic.c"
    "$REPO/csrc/tripi_gemini.c"
    "$REPO/csrc/tripi_fim_ctx.c"
    "$REPO/csrc/tripi_lora_registry.c"
    "$REPO/csrc/tripi_upload.c"
    "$REPO/csrc/tripi_artifacts.c"
    "$REPO/csrc/tripi_media_fetch.c"
    "$REPO/csrc/tripi_image_edit.c"
    "$REPO/csrc/tripi_pdf.c"
    "$REPO/csrc/tripi_ckpt_transfer.c"
    "$REPO/csrc/tripi_audio.c"
    "$REPO/csrc/tripi_whisper.c"
    "$REPO/csrc/tripi_kokoro.c"
    "$REPO/csrc/tripi_video_gen.c"
    "$REPO/csrc/tripi_wan21_vae.c"
    "$REPO/csrc/tripi_wan21.c"
    "$REPO/csrc/tripi_tls.c"
    "$REPO/csrc/tripi_scheduler.c"
    "$REPO/csrc/tripi_fanout.c"
    "$REPO/csrc/tripi_kv_profile.c"
    "$REPO/csrc/tripi_batch_backends.c"
    "$REPO/csrc/tripi_stream_policy.c"
    "$REPO/csrc/tripi_prompt.c"
    "$REPO/csrc/tripi_gen_compat.c"
    "$REPO/csrc/tripi_jinja.c"
    "$REPO/csrc/tripi_grammar.c"
    "$REPO/csrc/tripi_recall_plan.c"
    "$REPO/csrc/tripi_recall_arbiter.c"
    "$REPO/csrc/tripi_recall_migrate.c"
    "$REPO/csrc/tripi_episodic_archive.c"
    "$REPO/csrc/tripi_embed_static.c"
    "$REPO/csrc/tripi_embed.c"
    "$REPO/csrc/tripi_bert_enc.c"
    "$REPO/csrc/tripi_embed_batch.c"
    "$REPO/csrc/tripi_rerank.c"
    "$REPO/csrc/tripi_prefix_index.c"
    "$REPO/csrc/tripi_mkkv_cache.c"
    "$REPO/csrc/tripi_mkkv_route.c"
    "$REPO/csrc/tripi_hybrid_cache.c"
    "$REPO/csrc/tripi_auth.c"
    "$REPO/csrc/tripi_metrics.c"
    "$REPO/csrc/tripi_model_manager.c"
    "$REPO/csrc/tripi_server_models.c"
    "$REPO/csrc/tripi_strict_cfg.c"
    "$REPO/csrc/tripi_generate.c"
    "$REPO/csrc/tripi_spec_prefill.c"
    "$REPO/csrc/tripi_head_select.c"
    "$REPO/csrc/tripi_sampler.c"
    "$REPO/csrc/tripi_sampler_ext.c"
    "$REPO/csrc/tripi_stop_match.c"
    "$REPO/csrc/tripi_req_opts.c"
    "$REPO/csrc/tripi_config.c"
    "$REPO/csrc/tripi_tokenizer.c"
    "$REPO/csrc/tripi_gguf.c"
    "$REPO/csrc/tripi_hash.c"
    "$REPO/csrc/tripi_pld.c"
    "$REPO/csrc/tripi_json.c"
    "$REPO/csrc/tripi_tools.c"
    "$REPO/csrc/tripi_mkkv.c"
    "$REPO/csrc/tripi_png.c"
    "$REPO/csrc/tripi_safetensors.c"
    "$REPO/csrc/tripi_executor.c"
    "$REPO/csrc/tripi_anima_text.c"
    "$REPO/csrc/tripi_anima_vae.c"
    "$REPO/csrc/tripi_ideogram4.c"
    "$REPO/csrc/tripi_backend_bind.c"
    "$REPO/csrc/tripi_device_lease.c"
)

build_and_link() {
    local mode="$1"
    local san_flag="$2"
    local objdir="$W/obj_$mode"
    local bin="$W/test_server_e2e_$mode"
    mkdir -p "$objdir"

    local objs=()
    for src in "${SRCS[@]}"; do
        local base
        base=$(basename "$src" .c)
        objs+=("$objdir/${base}.o")
    done

    printf '%s\0' "${SRCS[@]}" | xargs -0 -P "$JOBS" -I{} bash -c '
        set -euo pipefail
        src="$1"; shift
        objdir="$1"; shift
        cc="$1"; shift
        base=$(basename "$src" .c)
        "$cc" "$@" -c "$src" -o "$objdir/${base}.o"
    ' _ {} "$objdir" "$CC" "${COMMON_FLAGS[@]}" "$san_flag"

    # Build real libtripi_recall.so in objdir so tripi_backend_bind resolves it via TRIPI_LIB_DIR
    # while "@self" resolves the in-process MongrelDB v0.70.4 test engine exported via -rdynamic.
    "$CC" "${COMMON_FLAGS[@]}" "$san_flag" -shared -fPIC \
        "$REPO/csrc/tripi_recall.c" -ldl -lm -pthread -o "$objdir/libtripi_recall.so"

    "$CC" "${COMMON_FLAGS[@]}" "$san_flag" -rdynamic "${objs[@]}" -ldl -lm -pthread -o "$bin"
}

echo "== [server-e2e] Building ASan+UBSan+LSan binary ($CC, ${#SRCS[@]} real TUs + libtripi_recall.so) =="
build_and_link asan "-fsanitize=address,undefined"
mkdir -p "$W/run_asan"
echo "== [server-e2e] Running ASan+UBSan+LSan real loopback HTTP/HTTPS + Phase 4B + MCP E2E suite =="
TRIPI_LIB_DIR="$W/obj_asan" \
TRIPI_E2E_REPO_ROOT="$REPO" \
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" \
UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
    "$W/test_server_e2e_asan" "$W/run_asan"

echo "== [server-e2e] Building ThreadSanitizer (TSan) binary ($CC, ${#SRCS[@]} real TUs + libtripi_recall.so) =="
build_and_link tsan "-fsanitize=thread"
mkdir -p "$W/run_tsan"
echo "== [server-e2e] Running ThreadSanitizer (TSan) real loopback HTTP/HTTPS + Phase 4B + MCP E2E suite =="
TRIPI_LIB_DIR="$W/obj_tsan" \
TRIPI_E2E_REPO_ROOT="$REPO" \
TSAN_OPTIONS="halt_on_error=1" \
    "$W/test_server_e2e_tsan" "$W/run_tsan"

echo "== [server-e2e] PASS (ASan+UBSan+LSan + TSan) =="
