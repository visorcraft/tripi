ifeq ($(origin CC),default)
CC := gcc
endif
USE_CCACHE ?= 1
CCACHE     ?= $(if $(filter 0,$(USE_CCACHE)),,$(shell command -v ccache 2>/dev/null))
CC_CMD     := $(if $(CCACHE),$(CCACHE) $(CC),$(CC))
GLSLC      ?= glslc
SOVERSION  := 1

PREFIX     ?= /usr/local
DESTDIR    ?=
BINDIR     := $(PREFIX)/bin
LIBDIR     := $(PREFIX)/lib
DATADIR      := $(PREFIX)/share/tripi
INCLUDEDIR   := $(PREFIX)/include/tripi
PKGCONFIGDIR := $(LIBDIR)/pkgconfig
CMAKEDIR     := $(LIBDIR)/cmake/TriPi
PC_PREFIX    ?= $${pcfiledir}/../..

HAS_URING     := $(shell test -f /usr/include/liburing.h && echo 1 || echo 0)
URING_CFLAGS  := $(if $(filter 1,$(HAS_URING)),-DTRIPI_HAS_LIBURING,)
URING_LDFLAGS := $(if $(filter 1,$(HAS_URING)),-luring,)
PATH_DEFS     := -DTRIPI_INSTALL_LIBDIR='"$(LIBDIR)"' -DTRIPI_INSTALL_DATADIR='"$(DATADIR)"'

# R3 LTO / PGO build knobs. Release builds default LTO on (iter 207: +7.0% prefill / +0.8%
# decode for LTO=1 alone, +26.8% prefill / +5.9% decode / -49.4% .text with LTO=1 PGO=use
# on Qwen3.5-35B-A3B; iter 213: neutral on Qwen3-30B-A3B). Use LTO=0 for fast dev builds.
# Host sanitizer targets compile with SAN_FLAGS and never inherit LTO/PGO.
LTO           ?= 1
PGO           ?=
PGO_DIR       ?= $(abspath $(BUILD)/pgo-data)
WERROR        ?= 0
WERROR_FLAGS  := $(if $(filter 1,$(WERROR)),-Werror,)
HOST_ARCH     := $(shell uname -m 2>/dev/null || echo aarch64)
IS_CLANG      := $(shell $(CC) --version 2>/dev/null | grep -qi clang && echo 1 || echo 0)
ARCH_CFLAGS   ?= $(if $(filter aarch64 arm64,$(HOST_ARCH)),-mcpu=cortex-a720+fp16+bf16+i8mm+dotprod,)
LTO_FLAGS     := $(if $(filter 1,$(LTO)),$(if $(filter 1,$(IS_CLANG)),-flto,-flto=auto),)
PGO_CFLAGS    := $(if $(filter gen,$(PGO)),-fprofile-generate=$(PGO_DIR),$(if $(filter use,$(PGO)),-fprofile-use=$(PGO_DIR) $(if $(filter 1,$(IS_CLANG)),,-fprofile-correction),))
PGO_LDFLAGS   := $(if $(filter gen,$(PGO)),-fprofile-generate=$(PGO_DIR),$(if $(filter use,$(PGO)),-fprofile-use=$(PGO_DIR),))
OPT_IPO_FLAGS := $(LTO_FLAGS) $(PGO_CFLAGS)
OPT_IPO_LD    := $(LTO_FLAGS) $(PGO_LDFLAGS)

BASE_CFLAGS   := -std=gnu11 -O3 $(ARCH_CFLAGS) -fno-math-errno -pthread -Wall -Wextra -Wno-unused-parameter $(WERROR_FLAGS) $(URING_CFLAGS) $(OPT_IPO_FLAGS)
CFLAGS        := $(BASE_CFLAGS) $(PATH_DEFS)
PIC_CFLAGS    := -fPIC -fvisibility=hidden
RPATH_FLAGS   := -Wl,-rpath,'$$ORIGIN:$$ORIGIN/../lib'
LDFLAGS       := $(OPT_IPO_LD) -lvulkan -ldl -lm -pthread

BUILD        := build
BUILD_SAN    := build-san
OBJ          := $(BUILD)/obj
OBJ_PIC      := $(BUILD)/obj_pic
OBJ_ENG      := $(BUILD)/obj_eng
TEST_OBJ     := $(BUILD)/obj_tests
SAN_OBJ      := $(BUILD_SAN)/obj
SAN_PIC      := $(BUILD_SAN)/obj_pic
SAN_ENG      := $(BUILD_SAN)/obj_eng
SAN_TEST_OBJ := $(BUILD_SAN)/obj_tests

SHADERS     := $(wildcard shaders/*.comp)
SPVS        := $(patsubst shaders/%.comp,$(BUILD)/%.spv,$(SHADERS))
RECIPES     := $(wildcard recipes/*.json)
WEBUI_FILES := webui/index.html webui/app.js webui/style.css
SQ          := '
SQ_ESC      := '\''
SH_QUOTE     = '$(subst $(SQ),$(SQ_ESC),$(1))'
GIT_REV     := $(shell if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then r=$$(git rev-parse --short HEAD); (git diff --quiet 2>/dev/null && git diff --cached --quiet 2>/dev/null) || r="$${r}-dirty"; echo "$$r"; else echo unknown; fi)
PROV_CFLAGS := $(subst $(SQ),,$(subst ",\",$(CFLAGS)))
PROV_DEFS   := -DTRIPI_GIT_REV='"$(GIT_REV)"' -DTRIPI_BUILD_CFLAGS='"$(PROV_CFLAGS)"'

# Content-sensitive configuration stamps so PREFIX/CFLAGS/HAS_URING/GIT_REV changes trigger exact rebuilds
CFLAGS_STAMP   := $(OBJ)/.cflags.stamp
PICFLAGS_STAMP := $(OBJ_PIC)/.picflags.stamp
PROV_STAMP     := $(OBJ)/.prov.stamp
SANFLAGS_STAMP := $(SAN_OBJ)/.sanflags.stamp
SANPIC_STAMP   := $(SAN_PIC)/.sanpicflags.stamp

SAN_FLAGS := -std=gnu11 -O1 -g $(ARCH_CFLAGS) -fno-omit-frame-pointer -fsanitize=address,undefined -pthread -Wall -Wextra -Wno-unused-parameter $(WERROR_FLAGS) $(URING_CFLAGS) $(PATH_DEFS)

define UPDATE_STAMP
mkdir -p "$(dir $(1))"; \
tmp="$(1).tmp.$$$$"; \
printf '%s\n' $(call SH_QUOTE,$(2)) > "$$tmp"; \
if cmp -s "$$tmp" "$(1)" 2>/dev/null; then rm -f "$$tmp"; else mv -f "$$tmp" "$(1)"; fi
endef

MAKE_DRY_RUN    := $(findstring n,$(firstword -$(MAKEFLAGS)))
NON_BUILD_GOALS := clean uninstall check-version check-docs ci-host ci-crosscheck test-ci-gates test-% fuzz fuzz-smoke wheel

ifeq ($(MAKE_DRY_RUN),)
ifneq ($(if $(MAKECMDGOALS),$(filter-out $(NON_BUILD_GOALS),$(MAKECMDGOALS)),all),)
$(shell $(call UPDATE_STAMP,$(CFLAGS_STAMP),$(CC_CMD) $(CFLAGS)))
$(shell $(call UPDATE_STAMP,$(PICFLAGS_STAMP),$(CC_CMD) $(CFLAGS) $(PIC_CFLAGS) -DTRIPI_QUANT_USE_COMMON))
$(shell $(call UPDATE_STAMP,$(PROV_STAMP),$(GIT_REV) $(CFLAGS)))
ifneq ($(filter sanitize $(BUILD_SAN)/%,$(MAKECMDGOALS)),)
$(shell $(call UPDATE_STAMP,$(SANFLAGS_STAMP),$(CC_CMD) $(SAN_FLAGS)))
$(shell $(call UPDATE_STAMP,$(SANPIC_STAMP),$(CC_CMD) $(SAN_FLAGS) $(PIC_CFLAGS) -DTRIPI_QUANT_USE_COMMON))
endif
endif
endif

V4_SRCS    := csrc/tripi_runtime.c csrc/tripi_workspace.c csrc/tripi_sequence.c csrc/tripi_v4_model.c \
              csrc/tripi_v4_pack.c csrc/tripi_v4_attn.c csrc/tripi_v4_dense.c \
              csrc/tripi_v4_gdn.c csrc/tripi_v4_moe.c csrc/tripi_v4_spec.c \
              csrc/tripi_v4_qwen4.c csrc/tripi_v4_gptoss.c \
              csrc/tripi_kv_page.c csrc/tripi_kv_hadamard.c csrc/tripi_qwen4_mhsp.c csrc/tripi_hybrid_cache.c \
              csrc/tripi_stream.c csrc/tripi_stream_policy.c csrc/tripi_hash.c \
              csrc/tripi_quant_common.c csrc/tripi_arena.c csrc/tripi_executor.c \
              csrc/tripi_mkkv.c
PUREC_SRCS := csrc/tripi_config.c csrc/tripi_req_opts.c csrc/tripi_head_select.c csrc/tripi_registry.c csrc/tripi_device_lease.c csrc/tripi_backend_bind.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_io.c csrc/tripi_pack_cache.c csrc/tripi_planner.c csrc/tripi_placement.c \
              csrc/tripi_tokenizer.c csrc/tripi_stop_match.c csrc/tripi_sampler.c csrc/tripi_sampler_ext.c csrc/tripi_grammar.c csrc/tripi_pld.c \
              csrc/tripi_json.c csrc/tripi_tools.c csrc/tripi_safetensors.c csrc/tripi_drafter.c csrc/tripi_dense27b.c \
              csrc/tripi_gemma4.c csrc/tripi_spec_prefill.c csrc/tripi_mkkv.c csrc/tripi_flung.c csrc/tripi_pixel.c csrc/tripi_mm.c \
              csrc/tripi_nemotron_h.c csrc/tripi_ideogram4.c \
              csrc/tripi_png.c csrc/tripi_anima_text.c csrc/tripi_anima_vae.c csrc/tripi_anima_dit.c \
              csrc/tripi_lora.c csrc/tripi_detect.c \
              csrc/tripi_engine_backend.c csrc/tripi_engine_load.c csrc/tripi_generate.c csrc/tripi_engine_c.c \
              csrc/tripi_engine_abi.c
RUNTIME_INT_SRCS := $(filter-out csrc/tripi_engine_abi.c,$(PUREC_SRCS)) csrc/tripi_executor.c

PUREC_OBJS           := $(patsubst csrc/%.c,$(OBJ)/%.o,$(PUREC_SRCS))
PUREC_SAN_OBJS       := $(patsubst csrc/%.c,$(SAN_OBJ)/%.o,$(PUREC_SRCS))
RUNTIME_INT_PIC_OBJS := $(patsubst csrc/%.c,$(OBJ_ENG)/%.o,$(RUNTIME_INT_SRCS))
RUNTIME_INT_SAN_OBJS := $(patsubst csrc/%.c,$(SAN_ENG)/%.o,$(RUNTIME_INT_SRCS))
ENGINE_PIC_OBJS      := $(OBJ_ENG)/tripi_engine_abi.o
ENGINE_SAN_OBJS      := $(SAN_ENG)/tripi_engine_abi.o
TEST_SRCS     := tests/test_json.c tests/test_pld_tok.c tests/test_spec_econ.c tests/test_registry.c tests/test_quant.c \
                 tests/test_stream_io.c tests/test_engine_spec.c tests/test_npu.c \
                 tests/test_mm_recall.c tests/test_serving.c tests/test_smol_engine.c tests/test_smol_serve.c \
                 tests/test_pixel.c tests/test_pixel_wire.c tests/test_glimmer_tools.c tests/test_glimmer.c \
                 tests/test_anima_pipe.c tests/test_anima_dit.c tests/test_anima_serve.c tests/test_detect.c
TEST_OBJS     := $(patsubst tests/%.c,$(TEST_OBJ)/%.o,$(TEST_SRCS))
TEST_SAN_OBJS := $(patsubst tests/%.c,$(SAN_TEST_OBJ)/%.o,$(TEST_SRCS))

V4_PIC_OBJS    := $(patsubst csrc/%.c,$(OBJ_PIC)/%.o,$(V4_SRCS))
V4_SAN_OBJS    := $(patsubst csrc/%.c,$(SAN_PIC)/%.o,$(V4_SRCS))

# Support both pre-split tripi_server.c and split tripi_server.c + tripi_server_app.c cleanly.
SERVER_APP_OBJ := $(if $(wildcard csrc/tripi_server_app.c),$(OBJ)/tripi_server_app.o,)

LIB_NAMES := cix v4 npu recall vpu vision runtime_int engine
LIBS_SO   := $(patsubst %,$(BUILD)/libtripi_%.so.$(SOVERSION),$(LIB_NAMES))
LIBS      := $(patsubst %,$(BUILD)/libtripi_%.so,$(LIB_NAMES))

# Production binaries installed by `make install` (excludes test/benchmark harnesses).
BINS := $(BUILD)/tripi-cli $(BUILD)/tripi-server $(BUILD)/tripi-index \
        $(BUILD)/tripi-pack-stream $(BUILD)/tripi-pack-npu $(BUILD)/tripi-build-tnpu \
        $(BUILD)/tripi-quantize $(BUILD)/tripi-lora-train $(BUILD)/tripi-capture-mkkv

# Verification & benchmark harnesses built by `make all`, installed only via `make install-tools`.
TOOL_BINS := $(BUILD)/tripi-bench $(BUILD)/tripi-test $(BUILD)/tripi-abi-test
ALL_BINS  := $(BINS) $(TOOL_BINS)

BENCHES := $(BUILD)/arch_bench \
           $(BUILD)/gpu_gemm_bench \
           $(BUILD)/gpu_tune_bench \
           $(BUILD)/gpu_head_bench \
           $(BUILD)/gpu_stream_worker \
           $(BUILD)/dmabuf_ct_probe

# Installed public headers matching the installed shared libraries (all self-contained in INCLUDEDIR)
PUB_HDRS := csrc/tripi_version.h csrc/tripi_engine_abi.h csrc/tripi_lora_types.h csrc/tripi_stream.h csrc/tripi_stream_policy.h csrc/tripi_v4.h \
            csrc/tripi_v4_families.h csrc/tripi_kv.h csrc/tripi_kv_hadamard.h csrc/tripi_npu.h csrc/tripi_cix.h csrc/tripi_vision.h \
            csrc/tripi_vpu.h csrc/tripi_recall.h

.PHONY: all clean check-version check-docs test strict-test bench install install-tools uninstall \
        ci-host ci-crosscheck test-ci-gates fuzz fuzz-smoke wheel deb package

all: check-version $(SPVS) $(LIBS) $(ALL_BINS) $(BENCHES)

check-version:
	@vfile=$$(tr -d ' \t\r\n' < VERSION); \
	vhdr=$$(sed -n 's/^#define[[:space:]]\+TRIPI_VERSION[[:space:]]\+"\([^"]*\)"/\1/p' csrc/tripi_version.h); \
	maj=$$(sed -n 's/^#define[[:space:]]\+TRIPI_VERSION_MAJOR[[:space:]]\+\([0-9]\+\)/\1/p' csrc/tripi_version.h); \
	min=$$(sed -n 's/^#define[[:space:]]\+TRIPI_VERSION_MINOR[[:space:]]\+\([0-9]\+\)/\1/p' csrc/tripi_version.h); \
	pat=$$(sed -n 's/^#define[[:space:]]\+TRIPI_VERSION_PATCH[[:space:]]\+\([0-9]\+\)/\1/p' csrc/tripi_version.h); \
	vnum="$$maj.$$min.$$pat"; \
	vcore="$${vfile%%[-+]*}"; \
	if [ -z "$$vfile" ] || [ "$$vfile" != "$$vhdr" ] || [ "$$vcore" != "$$vnum" ]; then \
	  echo "error: version mismatch: VERSION='$$vfile' TRIPI_VERSION='$$vhdr' MAJOR.MINOR.PATCH='$$vnum'" >&2; \
	  exit 1; \
	fi

$(BUILD) $(OBJ) $(OBJ_PIC) $(OBJ_ENG) $(TEST_OBJ) $(BUILD_SAN) $(SAN_OBJ) $(SAN_PIC) $(SAN_ENG) $(SAN_TEST_OBJ):
	mkdir -p $@

$(CFLAGS_STAMP): | $(OBJ)
	@$(call UPDATE_STAMP,$@,$(CC_CMD) $(CFLAGS))

$(PICFLAGS_STAMP): | $(OBJ_PIC)
	@$(call UPDATE_STAMP,$@,$(CC_CMD) $(CFLAGS) $(PIC_CFLAGS) -DTRIPI_QUANT_USE_COMMON)

$(PROV_STAMP): | $(OBJ)
	@$(call UPDATE_STAMP,$@,$(GIT_REV) $(CFLAGS))

$(SANFLAGS_STAMP): | $(SAN_OBJ)
	@$(call UPDATE_STAMP,$@,$(CC_CMD) $(SAN_FLAGS))

$(SANPIC_STAMP): | $(SAN_PIC)
	@$(call UPDATE_STAMP,$@,$(CC_CMD) $(SAN_FLAGS) $(PIC_CFLAGS) -DTRIPI_QUANT_USE_COMMON)

$(BUILD)/%.spv: shaders/%.comp | $(BUILD)
	$(GLSLC) -fshader-stage=compute --target-env=vulkan1.3 $< -o $@

# ---- Object-file compilation graph with automatic header/inc dependency tracking (-MMD -MP) ----
$(OBJ)/tripi_bench.o: csrc/tripi_bench.c $(CFLAGS_STAMP) $(PROV_STAMP) | $(OBJ)
	$(CC_CMD) $(CFLAGS) $(PROV_DEFS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(OBJ)/%.o: csrc/%.c $(CFLAGS_STAMP) | $(OBJ)
	$(CC_CMD) $(CFLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(OBJ_PIC)/%.o: csrc/%.c $(PICFLAGS_STAMP) | $(OBJ_PIC)
	$(CC_CMD) $(CFLAGS) $(PIC_CFLAGS) -DTRIPI_QUANT_USE_COMMON -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(OBJ_ENG)/%.o: csrc/%.c $(CFLAGS_STAMP) | $(OBJ_ENG)
	$(CC_CMD) $(CFLAGS) -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(TEST_OBJ)/%.o: tests/%.c $(CFLAGS_STAMP) | $(TEST_OBJ)
	$(CC_CMD) $(CFLAGS) -Icsrc -Itests -MMD -MP -MF $(@:.o=.d) -c $< -o $@

# ---- Shared libraries (explicit .so.$(SOVERSION) real targets + .so symlink rules) ----
define LINK_SHLIB
	$(CC) $(1) -shared -Wl,-soname,$(notdir $@) -Wl,--version-script=$(2) $(if $(findstring -fsanitize=,$(1)),,-Wl,--no-undefined) $(3) -o $@ $(4)
endef

$(BUILD)/libtripi_%.so: $(BUILD)/libtripi_%.so.$(SOVERSION)
	ln -sf $(notdir $<) $@

$(BUILD)/libtripi_cix.so.$(SOVERSION): $(OBJ_PIC)/tripi_cix.o $(OBJ_PIC)/tripi_vk_common.o $(OBJ_PIC)/tripi_executor.o csrc/exports/libtripi_cix.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_cix.map,$(OBJ_PIC)/tripi_cix.o $(OBJ_PIC)/tripi_vk_common.o $(OBJ_PIC)/tripi_executor.o,$(LDFLAGS))

$(BUILD)/libtripi_v4.so.$(SOVERSION): $(V4_PIC_OBJS) csrc/exports/libtripi_v4.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_v4.map,$(V4_PIC_OBJS),-lm -pthread $(URING_LDFLAGS))

$(BUILD)/libtripi_recall.so.$(SOVERSION): $(OBJ_PIC)/tripi_recall.o csrc/exports/libtripi_recall.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_recall.map,$(OBJ_PIC)/tripi_recall.o,-ldl -lm -pthread)

$(BUILD)/libtripi_vpu.so.$(SOVERSION): $(OBJ_PIC)/tripi_vpu.o csrc/exports/libtripi_vpu.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_vpu.map,$(OBJ_PIC)/tripi_vpu.o,-lm)

$(BUILD)/libtripi_vision.so.$(SOVERSION): $(OBJ_PIC)/tripi_vision.o $(OBJ_PIC)/tripi_quant_common.o $(OBJ_PIC)/tripi_executor.o $(OBJ_PIC)/tripi_vk_common.o csrc/exports/libtripi_vision.map $(BUILD)/valhall_vis_bf16.spv $(BUILD)/valhall_vis_i8.spv | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_vision.map,$(OBJ_PIC)/tripi_vision.o $(OBJ_PIC)/tripi_quant_common.o $(OBJ_PIC)/tripi_executor.o $(OBJ_PIC)/tripi_vk_common.o,$(LDFLAGS))

$(BUILD)/libtripi_npu.so.$(SOVERSION): $(OBJ_PIC)/tripi_npu.o $(OBJ_PIC)/tripi_npu_core.o $(OBJ_PIC)/tripi_hash.o csrc/exports/libtripi_npu.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_npu.map,$(OBJ_PIC)/tripi_npu.o $(OBJ_PIC)/tripi_npu_core.o $(OBJ_PIC)/tripi_hash.o,-lm -pthread)

$(BUILD)/libtripi_runtime_int.so.$(SOVERSION): $(RUNTIME_INT_PIC_OBJS) csrc/exports/libtripi_runtime_int.map $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_runtime_int.map,$(RUNTIME_INT_PIC_OBJS),-L$(BUILD) $(RPATH_FLAGS) -ltripi_v4 -ltripi_npu -ldl -lm -pthread)

$(BUILD)/libtripi_engine.so.$(SOVERSION): $(ENGINE_PIC_OBJS) csrc/exports/libtripi_engine.map $(BUILD)/libtripi_runtime_int.so | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_engine.map,$(ENGINE_PIC_OBJS),-L$(BUILD) $(RPATH_FLAGS) -ltripi_runtime_int)

# ---- Standalone Pure-C binaries ----
$(BUILD)/tripi-cli: $(OBJ)/tripi_cli.o $(OBJ)/tripi_prompt.o $(OBJ)/tripi_gen_compat.o $(OBJ)/tripi_jinja.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_kv_profile.o $(OBJ)/tripi_audio.o $(OBJ)/tripi_whisper.o $(OBJ)/tripi_kokoro.o $(OBJ)/tripi_video_gen.o $(OBJ)/tripi_wan21_vae.o $(OBJ)/tripi_wan21.o $(BUILD)/libtripi_engine.so $(BUILD)/libtripi_runtime_int.so $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_cli.o $(OBJ)/tripi_prompt.o $(OBJ)/tripi_gen_compat.o $(OBJ)/tripi_jinja.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_kv_profile.o $(OBJ)/tripi_audio.o $(OBJ)/tripi_whisper.o $(OBJ)/tripi_kokoro.o $(OBJ)/tripi_video_gen.o $(OBJ)/tripi_wan21_vae.o $(OBJ)/tripi_wan21.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -ltripi_runtime_int -ltripi_v4 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-server: $(OBJ)/tripi_server.o $(SERVER_APP_OBJ) $(OBJ)/tripi_server_routes_files.o $(OBJ)/tripi_server_routes_embed_rerank.o $(OBJ)/tripi_server_routes_media_pdf.o $(OBJ)/tripi_server_routes_ckpt.o $(OBJ)/tripi_server_routes_imgedit.o $(OBJ)/tripi_server_routes_audio.o $(OBJ)/tripi_server_routes_video.o $(OBJ)/tripi_server_http.o $(OBJ)/tripi_server_lifecycle.o $(OBJ)/tripi_server_admin.o $(OBJ)/tripi_ollama.o $(OBJ)/tripi_ollama_hub.o $(OBJ)/tripi_responses.o $(OBJ)/tripi_response_store.o $(OBJ)/tripi_anthropic.o $(OBJ)/tripi_gemini.o $(OBJ)/tripi_fim_ctx.o $(OBJ)/tripi_lora_registry.o $(OBJ)/tripi_upload.o $(OBJ)/tripi_artifacts.o $(OBJ)/tripi_media_fetch.o $(OBJ)/tripi_image_edit.o $(OBJ)/tripi_pdf.o $(OBJ)/tripi_ckpt_transfer.o $(OBJ)/tripi_audio.o $(OBJ)/tripi_whisper.o $(OBJ)/tripi_kokoro.o $(OBJ)/tripi_video_gen.o $(OBJ)/tripi_wan21_vae.o $(OBJ)/tripi_wan21.o $(OBJ)/tripi_tls.o $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_fanout.o $(OBJ)/tripi_kv_profile.o $(OBJ)/tripi_batch_backends.o $(OBJ)/tripi_prompt.o $(OBJ)/tripi_gen_compat.o $(OBJ)/tripi_jinja.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_recall_arbiter.o $(OBJ)/tripi_episodic_archive.o $(OBJ)/tripi_embed_static.o $(OBJ)/tripi_embed.o $(OBJ)/tripi_bert_enc.o $(OBJ)/tripi_embed_batch.o $(OBJ)/tripi_rerank.o $(OBJ)/tripi_recall_migrate.o $(OBJ)/tripi_prefix_index.o $(OBJ)/tripi_mkkv_cache.o $(OBJ)/tripi_mkkv_route.o $(OBJ)/tripi_hybrid_cache.o $(OBJ)/tripi_auth.o $(OBJ)/tripi_metrics.o $(OBJ)/tripi_model_manager.o $(OBJ)/tripi_server_models.o $(OBJ)/tripi_strict_cfg.o $(BUILD)/libtripi_engine.so $(BUILD)/libtripi_runtime_int.so $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_server.o $(SERVER_APP_OBJ) $(OBJ)/tripi_server_routes_files.o $(OBJ)/tripi_server_routes_embed_rerank.o $(OBJ)/tripi_server_routes_media_pdf.o $(OBJ)/tripi_server_routes_ckpt.o $(OBJ)/tripi_server_routes_imgedit.o $(OBJ)/tripi_server_routes_audio.o $(OBJ)/tripi_server_routes_video.o $(OBJ)/tripi_server_http.o $(OBJ)/tripi_server_lifecycle.o $(OBJ)/tripi_server_admin.o $(OBJ)/tripi_ollama.o $(OBJ)/tripi_ollama_hub.o $(OBJ)/tripi_responses.o $(OBJ)/tripi_response_store.o $(OBJ)/tripi_anthropic.o $(OBJ)/tripi_gemini.o $(OBJ)/tripi_fim_ctx.o $(OBJ)/tripi_lora_registry.o $(OBJ)/tripi_upload.o $(OBJ)/tripi_artifacts.o $(OBJ)/tripi_media_fetch.o $(OBJ)/tripi_image_edit.o $(OBJ)/tripi_pdf.o $(OBJ)/tripi_ckpt_transfer.o $(OBJ)/tripi_audio.o $(OBJ)/tripi_whisper.o $(OBJ)/tripi_kokoro.o $(OBJ)/tripi_video_gen.o $(OBJ)/tripi_wan21_vae.o $(OBJ)/tripi_wan21.o $(OBJ)/tripi_tls.o $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_fanout.o $(OBJ)/tripi_kv_profile.o $(OBJ)/tripi_batch_backends.o $(OBJ)/tripi_prompt.o $(OBJ)/tripi_gen_compat.o $(OBJ)/tripi_jinja.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_recall_arbiter.o $(OBJ)/tripi_episodic_archive.o $(OBJ)/tripi_embed_static.o $(OBJ)/tripi_embed.o $(OBJ)/tripi_bert_enc.o $(OBJ)/tripi_embed_batch.o $(OBJ)/tripi_rerank.o $(OBJ)/tripi_recall_migrate.o $(OBJ)/tripi_prefix_index.o $(OBJ)/tripi_mkkv_cache.o $(OBJ)/tripi_mkkv_route.o $(OBJ)/tripi_hybrid_cache.o $(OBJ)/tripi_auth.o $(OBJ)/tripi_metrics.o $(OBJ)/tripi_model_manager.o $(OBJ)/tripi_server_models.o $(OBJ)/tripi_strict_cfg.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -ltripi_runtime_int -ltripi_v4 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-index: $(OBJ)/tripi_index.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_recall_migrate.o $(OBJ)/tripi_backend_bind.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_tokenizer.o $(OBJ)/tripi_pld.o $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_recall.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_index.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_recall_migrate.o $(OBJ)/tripi_backend_bind.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_tokenizer.o $(OBJ)/tripi_pld.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_v4 -ldl -lm -pthread -o $@

$(BUILD)/tripi-pack-stream: $(OBJ)/tripi_pack_stream.o $(OBJ)/tripi_io.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(BUILD)/libtripi_v4.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_pack_stream.o $(OBJ)/tripi_io.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_v4 -lm -pthread -o $@

$(BUILD)/tripi-pack-npu: $(OBJ)/tripi_pack_npu.o $(OBJ)/tripi_io.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_safetensors.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(BUILD)/libtripi_v4.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_pack_npu.o $(OBJ)/tripi_io.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_safetensors.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_v4 -lm -pthread -o $@

$(BUILD)/tripi-build-tnpu: $(OBJ)/tripi_build_tnpu.o $(OBJ)/tripi_v3_asm.o $(OBJ)/tripi_g4_kernels.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_build_tnpu.o $(OBJ)/tripi_v3_asm.o $(OBJ)/tripi_g4_kernels.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-quantize: $(OBJ)/tripi_quantize_tool.o $(OBJ)/tripi_hf_convert.o $(OBJ)/tripi_safetensors.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_io.o | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_quantize_tool.o $(OBJ)/tripi_hf_convert.o $(OBJ)/tripi_safetensors.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_io.o -lm -o $@

$(BUILD)/tripi-lora-train: $(OBJ)/tripi_lora_train_tool.o $(OBJ)/tripi_lora_train.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_tokenizer.o $(OBJ)/tripi_executor.o | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_lora_train_tool.o $(OBJ)/tripi_lora_train.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_tokenizer.o $(OBJ)/tripi_executor.o -lm -pthread -o $@

$(BUILD)/tripi-capture-mkkv: $(OBJ)/tripi_capture_mkkv_tool.o $(BUILD)/libtripi_engine.so $(BUILD)/libtripi_runtime_int.so $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so $(BUILD)/libtripi_vpu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_capture_mkkv_tool.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -ltripi_runtime_int -ltripi_v4 -ltripi_npu -ltripi_vpu -ldl -lm -pthread -o $@

$(BUILD)/tripi-bench: $(OBJ)/tripi_bench.o $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_prefix_index.o $(OBJ)/tripi_spec_study.o $(OBJ)/tripi_audio.o $(OBJ)/tripi_whisper.o $(OBJ)/tripi_kokoro.o $(OBJ)/tripi_video_gen.o $(OBJ)/tripi_wan21_vae.o $(OBJ)/tripi_wan21.o $(OBJ)/tripi_bert_enc.o $(OBJ)/tripi_rerank.o $(OBJ)/tripi_lora_train.o $(BUILD)/libtripi_engine.so $(BUILD)/libtripi_runtime_int.so $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_bench.o $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_prefix_index.o $(OBJ)/tripi_spec_study.o $(OBJ)/tripi_audio.o $(OBJ)/tripi_whisper.o $(OBJ)/tripi_kokoro.o $(OBJ)/tripi_video_gen.o $(OBJ)/tripi_wan21_vae.o $(OBJ)/tripi_wan21.o $(OBJ)/tripi_bert_enc.o $(OBJ)/tripi_rerank.o $(OBJ)/tripi_lora_train.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -ltripi_runtime_int -ltripi_v4 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-test: $(OBJ)/tripi_test.o $(TEST_OBJS) $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_prefix_index.o $(BUILD)/libtripi_engine.so $(BUILD)/libtripi_runtime_int.so $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so $(BUILD)/libtripi_vpu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_test.o $(TEST_OBJS) $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_prefix_index.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -ltripi_runtime_int -ltripi_v4 -ltripi_npu -ltripi_vpu -ldl -lm -pthread -o $@

$(BUILD)/tripi-abi-test: $(TEST_OBJ)/test_abi_client.o $(BUILD)/libtripi_engine.so | $(BUILD)
	$(CC) $(CFLAGS) $(TEST_OBJ)/test_abi_client.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -o $@

# ---- Microbenchmarks ----
$(BUILD)/arch_bench: $(OBJ)/arch_bench.o $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/arch_bench.o -o $@ $(LDFLAGS)

$(BUILD)/gpu_gemm_bench: $(OBJ)/gpu_gemm_bench.o $(OBJ)/gpu_bench_common.o $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/gpu_gemm_bench.o $(OBJ)/gpu_bench_common.o -o $@ $(LDFLAGS)

$(BUILD)/gpu_tune_bench: $(OBJ)/gpu_tune_bench.o $(OBJ)/gpu_bench_common.o $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/gpu_tune_bench.o $(OBJ)/gpu_bench_common.o -o $@ $(LDFLAGS)

$(BUILD)/gpu_head_bench: $(OBJ)/gpu_head_bench.o $(OBJ)/gpu_bench_common.o $(BUILD)/libtripi_cix.so $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/gpu_head_bench.o $(OBJ)/gpu_bench_common.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_cix -o $@ $(LDFLAGS)

$(BUILD)/gpu_stream_worker: $(OBJ)/gpu_stream_worker.o $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/gpu_stream_worker.o -o $@ $(LDFLAGS)

$(BUILD)/dmabuf_ct_probe: $(OBJ)/dmabuf_ct_probe.o $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/dmabuf_ct_probe.o -o $@ $(LDFLAGS)

# ---- Test & Benchmark Targets ----
TEST_ARGS := $(if $(FILTER),--filter $(FILTER),)
TEST_DEPS := $(BUILD)/tripi-test $(BUILD)/tripi-abi-test $(BUILD)/tripi-cli $(BUILD)/tripi-server $(BUILD)/tripi-index \
             $(BUILD)/tripi-pack-stream $(BUILD)/tripi-pack-npu $(BUILD)/tripi-build-tnpu $(LIBS) $(SPVS)

test: check-version $(TEST_DEPS)
	./$(BUILD)/tripi-abi-test
	./$(BUILD)/tripi-test $(TEST_ARGS)

strict-test: check-version $(TEST_DEPS)
	./$(BUILD)/tripi-abi-test
	./$(BUILD)/tripi-test --strict-board $(TEST_ARGS)

bench: check-version $(BUILD)/tripi-bench $(LIBS) $(SPVS)
	./$(BUILD)/tripi-bench

# ---- Portable Host CI, Fuzzing & Python Wheel Targets ----
check-docs:
	python3 scripts/ci_check_docs.py

ci-host:
	bash scripts/ci_host_suites.sh

CROSSCHECK_FLAGS ?= --require-shaders --cross-link --check-reachability

ci-crosscheck:
	WERROR=$(WERROR) bash scripts/ci_crosscheck.sh $(CROSSCHECK_FLAGS)

test-ci-gates:
	bash tests/host/test_ci_gates.sh

fuzz:
	bash tests/fuzz/run_fuzz_smoke.sh --build-only $(BUILD)/fuzz

fuzz-smoke:
	bash tests/fuzz/run_fuzz_smoke.sh

wheel: check-version
	python3 bindings/python/build_wheel.py --out-dir dist

# ---- Install / Uninstall / Packaging ----
install: check-version $(SPVS) $(LIBS_SO) $(LIBS) $(BINS)
	set -e; \
	ver=$$(tr -d ' \t\r\n' < VERSION); \
	vmaj=$$(printf '%s' "$$ver" | cut -d. -f1); \
	vmin=$$(printf '%s' "$$ver" | cut -d. -f2); \
	vpat=$$(printf '%s' "$$ver" | cut -d. -f3 | sed 's/[^0-9].*//'); \
	install -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(LIBDIR)" "$(DESTDIR)$(PKGCONFIGDIR)" "$(DESTDIR)$(CMAKEDIR)" "$(DESTDIR)$(DATADIR)/shaders" "$(DESTDIR)$(DATADIR)/recipes" "$(DESTDIR)$(DATADIR)/webui" "$(DESTDIR)$(INCLUDEDIR)"; \
	install -m 0755 $(BINS) "$(DESTDIR)$(BINDIR)/"; \
	for name in $(LIB_NAMES); do \
	  install -m 0755 "$(BUILD)/libtripi_$$name.so.$(SOVERSION)" "$(DESTDIR)$(LIBDIR)/"; \
	  ln -sf "libtripi_$$name.so.$(SOVERSION)" "$(DESTDIR)$(LIBDIR)/libtripi_$$name.so"; \
	done; \
	install -m 0644 $(SPVS) "$(DESTDIR)$(DATADIR)/shaders/"; \
	install -m 0644 $(RECIPES) "$(DESTDIR)$(DATADIR)/recipes/"; \
	install -m 0644 $(WEBUI_FILES) "$(DESTDIR)$(DATADIR)/webui/"; \
	install -m 0644 $(PUB_HDRS) "$(DESTDIR)$(INCLUDEDIR)/"; \
	sed -e 's|@PREFIX@|$(PC_PREFIX)|g' -e "s|@VERSION@|$$ver|g" -e "s|@SOVERSION@|$(SOVERSION)|g" packaging/tripi.pc.in > "$(DESTDIR)$(PKGCONFIGDIR)/tripi.pc"; \
	sed -e "s|@VERSION@|$$ver|g" -e "s|@VERSION_MAJOR@|$$vmaj|g" -e "s|@VERSION_MINOR@|$$vmin|g" -e "s|@VERSION_PATCH@|$$vpat|g" -e "s|@SOVERSION@|$(SOVERSION)|g" packaging/TriPiConfig.cmake.in > "$(DESTDIR)$(CMAKEDIR)/TriPiConfig.cmake"; \
	sed -e "s|@VERSION@|$$ver|g" -e "s|@VERSION_MAJOR@|$$vmaj|g" -e "s|@VERSION_MINOR@|$$vmin|g" -e "s|@VERSION_PATCH@|$$vpat|g" -e "s|@SOVERSION@|$(SOVERSION)|g" packaging/TriPiConfigVersion.cmake.in > "$(DESTDIR)$(CMAKEDIR)/TriPiConfigVersion.cmake"; \
	chmod 0644 "$(DESTDIR)$(PKGCONFIGDIR)/tripi.pc" "$(DESTDIR)$(CMAKEDIR)/TriPiConfig.cmake" "$(DESTDIR)$(CMAKEDIR)/TriPiConfigVersion.cmake"

install-tools: check-version $(TOOL_BINS)
	set -e; \
	install -d "$(DESTDIR)$(BINDIR)"; \
	install -m 0755 $(TOOL_BINS) "$(DESTDIR)$(BINDIR)/"

uninstall:
	set -e; \
	for b in $(notdir $(ALL_BINS)); do rm -f "$(DESTDIR)$(BINDIR)/$$b"; done; \
	for name in $(LIB_NAMES); do rm -f "$(DESTDIR)$(LIBDIR)/libtripi_$$name.so.$(SOVERSION)" "$(DESTDIR)$(LIBDIR)/libtripi_$$name.so"; done; \
	for s in $(notdir $(SPVS)); do rm -f "$(DESTDIR)$(DATADIR)/shaders/$$s"; done; \
	for r in $(notdir $(RECIPES)); do rm -f "$(DESTDIR)$(DATADIR)/recipes/$$r"; done; \
	for w in $(notdir $(WEBUI_FILES)); do rm -f "$(DESTDIR)$(DATADIR)/webui/$$w"; done; \
	for h in $(notdir $(PUB_HDRS)); do rm -f "$(DESTDIR)$(INCLUDEDIR)/$$h"; done; \
	rm -f "$(DESTDIR)$(PKGCONFIGDIR)/tripi.pc" "$(DESTDIR)$(CMAKEDIR)/TriPiConfig.cmake" "$(DESTDIR)$(CMAKEDIR)/TriPiConfigVersion.cmake"; \
	rmdir "$(DESTDIR)$(PKGCONFIGDIR)" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(CMAKEDIR)" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(LIBDIR)/cmake" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(DATADIR)/shaders" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(DATADIR)/recipes" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(DATADIR)/webui" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(DATADIR)" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(INCLUDEDIR)" 2>/dev/null || true

deb: check-version $(SPVS) $(LIBS_SO) $(LIBS) $(BINS)
	bash packaging/build_deb.sh

package: check-version $(SPVS) $(LIBS_SO) $(LIBS) $(BINS)
	bash packaging/package_tarball.sh

clean:
	rm -rf $(BUILD) $(BUILD_SAN)

include mk/host_tests.mk
include mk/sanitize.mk

-include $(wildcard $(OBJ)/*.d $(OBJ_PIC)/*.d $(OBJ_ENG)/*.d $(TEST_OBJ)/*.d $(SAN_OBJ)/*.d $(SAN_PIC)/*.d $(SAN_ENG)/*.d $(SAN_TEST_OBJ)/*.d)
