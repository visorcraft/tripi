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

SHADERS   := $(wildcard shaders/*.comp)
SPVS      := $(patsubst shaders/%.comp,$(BUILD)/%.spv,$(SHADERS))
RECIPES   := $(wildcard recipes/*.json)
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
printf '%s\n' $(call SH_QUOTE,$(2)) > "$(1).tmp"; \
cmp -s "$(1).tmp" "$(1)" 2>/dev/null && rm -f "$(1).tmp" || mv "$(1).tmp" "$(1)"
endef

ifeq ($(filter clean uninstall,$(MAKECMDGOALS)),)
$(shell $(call UPDATE_STAMP,$(CFLAGS_STAMP),$(CC_CMD) $(CFLAGS)))
$(shell $(call UPDATE_STAMP,$(PICFLAGS_STAMP),$(CC_CMD) $(CFLAGS) $(PIC_CFLAGS)))
$(shell $(call UPDATE_STAMP,$(PROV_STAMP),$(GIT_REV) $(CFLAGS)))
ifneq ($(filter sanitize $(BUILD_SAN)/%,$(MAKECMDGOALS)),)
$(shell $(call UPDATE_STAMP,$(SANFLAGS_STAMP),$(CC_CMD) $(SAN_FLAGS)))
$(shell $(call UPDATE_STAMP,$(SANPIC_STAMP),$(CC_CMD) $(SAN_FLAGS) $(PIC_CFLAGS)))
endif
endif

V2_SRCS    := csrc/tripi_v2.c csrc/tripi_v2_pack.c csrc/tripi_v2_attn.c csrc/tripi_kv_page.c csrc/tripi_quant_common.c csrc/tripi_executor.c csrc/tripi_kv_hadamard.c csrc/tripi_qwen4_mhsp.c csrc/tripi_hybrid_cache.c csrc/tripi_hash.c
V4_SRCS    := csrc/tripi_runtime.c csrc/tripi_workspace.c csrc/tripi_sequence.c csrc/tripi_v4_model.c csrc/tripi_quant_common.c csrc/tripi_arena.c
PUREC_SRCS := csrc/tripi_config.c csrc/tripi_req_opts.c csrc/tripi_head_select.c csrc/tripi_registry.c csrc/tripi_device_lease.c csrc/tripi_backend_bind.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_io.c csrc/tripi_pack_cache.c csrc/tripi_planner.c csrc/tripi_placement.c \
              csrc/tripi_tokenizer.c csrc/tripi_stop_match.c csrc/tripi_sampler.c csrc/tripi_sampler_ext.c csrc/tripi_grammar.c csrc/tripi_pld.c \
              csrc/tripi_json.c csrc/tripi_tools.c csrc/tripi_safetensors.c csrc/tripi_drafter.c csrc/tripi_dense27b.c \
              csrc/tripi_gemma4.c csrc/tripi_spec_prefill.c csrc/tripi_mkkv.c csrc/tripi_flung.c csrc/tripi_pixel.c csrc/tripi_mm.c \
              csrc/tripi_nemotron_h.c csrc/tripi_ideogram4.c \
              csrc/tripi_png.c csrc/tripi_anima_text.c csrc/tripi_anima_vae.c csrc/tripi_anima_dit.c \
              csrc/tripi_lora.c csrc/tripi_detect.c \
              csrc/tripi_engine_backend.c csrc/tripi_engine_load.c csrc/tripi_generate.c csrc/tripi_engine_c.c \
              csrc/tripi_engine_abi.c

PUREC_OBJS     := $(patsubst csrc/%.c,$(OBJ)/%.o,$(PUREC_SRCS))
PUREC_SAN_OBJS := $(patsubst csrc/%.c,$(SAN_OBJ)/%.o,$(PUREC_SRCS))
ENGINE_PIC_OBJS := $(patsubst csrc/%.c,$(OBJ_ENG)/%.o,$(PUREC_SRCS))
ENGINE_SAN_OBJS := $(patsubst csrc/%.c,$(SAN_ENG)/%.o,$(PUREC_SRCS))
TEST_SRCS     := tests/test_json.c tests/test_pld_tok.c tests/test_spec_econ.c tests/test_registry.c tests/test_quant.c \
                 tests/test_stream_io.c tests/test_engine_spec.c tests/test_npu.c \
                 tests/test_mm_recall.c tests/test_serving.c tests/test_smol_engine.c tests/test_smol_serve.c \
                 tests/test_pixel.c tests/test_pixel_wire.c tests/test_glimmer_tools.c tests/test_glimmer.c \
                 tests/test_anima_pipe.c tests/test_anima_dit.c tests/test_anima_serve.c tests/test_detect.c
TEST_OBJS     := $(patsubst tests/%.c,$(TEST_OBJ)/%.o,$(TEST_SRCS))
TEST_SAN_OBJS := $(patsubst tests/%.c,$(SAN_TEST_OBJ)/%.o,$(TEST_SRCS))

V2_PIC_OBJS    := $(patsubst csrc/%.c,$(OBJ_PIC)/%.o,$(V2_SRCS))
V2_SAN_OBJS    := $(patsubst csrc/%.c,$(SAN_PIC)/%.o,$(V2_SRCS))
V4_PIC_OBJS    := $(patsubst csrc/%.c,$(OBJ_PIC)/%.o,$(V4_SRCS))
V4_SAN_OBJS    := $(patsubst csrc/%.c,$(SAN_PIC)/%.o,$(V4_SRCS))

LIB_NAMES := cix v2 v4 npu recall vpu vision engine
LIBS_SO   := $(patsubst %,$(BUILD)/libtripi_%.so.$(SOVERSION),$(LIB_NAMES))
LIBS      := $(patsubst %,$(BUILD)/libtripi_%.so,$(LIB_NAMES))

BINS := $(BUILD)/tripi-cli $(BUILD)/tripi-server $(BUILD)/tripi-index \
        $(BUILD)/tripi-pack-stream $(BUILD)/tripi-pack-npu $(BUILD)/tripi-build-tnpu \
        $(BUILD)/tripi-quantize $(BUILD)/tripi-lora-train $(BUILD)/tripi-capture-mkkv \
        $(BUILD)/tripi-bench $(BUILD)/tripi-test

BENCHES := $(BUILD)/arch_bench \
           $(BUILD)/gpu_gemm_bench \
           $(BUILD)/gpu_tune_bench \
           $(BUILD)/gpu_head_bench \
           $(BUILD)/gpu_stream_worker \
           $(BUILD)/dmabuf_ct_probe

# Installed public headers matching the installed shared libraries (all self-contained in INCLUDEDIR)
PUB_HDRS := csrc/tripi_version.h csrc/tripi_engine_abi.h csrc/tripi_v2.h csrc/tripi_lora_types.h csrc/tripi_stream.h csrc/tripi_stream_policy.h csrc/tripi_v4.h \
            csrc/tripi_kv.h csrc/tripi_kv_hadamard.h csrc/tripi_npu.h csrc/tripi_cix.h csrc/tripi_vision.h \
            csrc/tripi_vpu.h

.PHONY: all clean check-version test strict-test bench sanitize install uninstall \
        ci-host ci-crosscheck test-ci-gates fuzz fuzz-smoke wheel deb package \
        test-sched-unit test-registry-unit test-abi-smoke test-abi-compat \
        test-multi-instance test-npu-core-unit test-r8-unit test-tnpu-small-m \
        test-ollama-unit test-stream-policy-unit test-spec-econ-unit \
        test-placement-unit test-wire-models test-spec-moe-mask-unit \
        test-kv-hadamard-unit test-kv-compact-unit test-recall-pack-unit \
        test-moe-prune-unit test-gauntlet-unit test-recall-mcp-unit \
        test-lfm3-vl-unit test-mkkv-unit test-sampler-golden \
        test-api-transcript-goldens test-eval-harness-unit test-fuzz-corpus \
        test-strict-cfg-unit test-safetensors-portable-unit \
        test-req-opts-unit test-http-framing-unit test-python-abi-unit \
        test-model-catalog-unit test-hf-quantize-unit \
        test-prompt-unit test-auth-unit test-metrics-unit \
        test-server-lifecycle-unit test-head-select-unit \
        test-model-leases-unit test-spec-prefill-unit \
        test-recall-arbiter-unit test-sampler-controls-unit \
        test-sched-fairness-unit test-embed-static-unit \
        test-recall-isolation-unit test-prefix-index-unit \
        test-packaging-unit test-server-models-unit test-grammar-unit \
        test-sampler-ext-unit test-episodic-archive-unit \
        test-mkkv-route-unit test-jinja-unit \
        test-server-admin-unit test-gen-compat-unit \
        test-upload-unit test-tls-unit test-responses-unit \
        test-anthropic-gemini-unit test-fim-ctx-unit \
        test-lora-registry-unit test-embed-contextual-unit \
        test-bert-encoder-unit test-container-unit test-kv-batch-unit \
        test-ollama-hub-unit test-kv-page-unit test-rerank-migrate-unit \
        test-artifacts-fetch-unit test-fanout-unit test-image-edits-unit \
        test-pdf-webui-unit test-deploy-validation-unit \
        test-perf-spec-train-unit test-distributed-unit test-audio-video-unit \
        test-cascade-server-renderer

all: check-version $(SPVS) $(LIBS) $(BINS) $(BENCHES)

check-version:
	@vfile=$$(tr -d ' \t\r\n' < VERSION); \
	vhdr=$$(sed -n 's/^#define[[:space:]]\+TRIPI_VERSION[[:space:]]\+"\([^"]*\)"/\1/p' csrc/tripi_version.h); \
	maj=$$(sed -n 's/^#define[[:space:]]\+TRIPI_VERSION_MAJOR[[:space:]]\+\([0-9]\+\)/\1/p' csrc/tripi_version.h); \
	min=$$(sed -n 's/^#define[[:space:]]\+TRIPI_VERSION_MINOR[[:space:]]\+\([0-9]\+\)/\1/p' csrc/tripi_version.h); \
	pat=$$(sed -n 's/^#define[[:space:]]\+TRIPI_VERSION_PATCH[[:space:]]\+\([0-9]\+\)/\1/p' csrc/tripi_version.h); \
	vnum="$$maj.$$min.$$pat"; \
	if [ "$$vfile" != "$$vhdr" ] || [ "$$vfile" != "$$vnum" ]; then \
	  echo "error: version mismatch: VERSION='$$vfile' TRIPI_VERSION='$$vhdr' MAJOR.MINOR.PATCH='$$vnum'" >&2; \
	  exit 1; \
	fi

$(BUILD) $(OBJ) $(OBJ_PIC) $(OBJ_ENG) $(TEST_OBJ) $(BUILD_SAN) $(SAN_OBJ) $(SAN_PIC) $(SAN_ENG) $(SAN_TEST_OBJ):
	mkdir -p $@

$(CFLAGS_STAMP): | $(OBJ)
	@$(call UPDATE_STAMP,$@,$(CC_CMD) $(CFLAGS))

$(PICFLAGS_STAMP): | $(OBJ_PIC)
	@$(call UPDATE_STAMP,$@,$(CC_CMD) $(CFLAGS) $(PIC_CFLAGS))

$(PROV_STAMP): | $(OBJ)
	@$(call UPDATE_STAMP,$@,$(GIT_REV) $(CFLAGS))

$(SANFLAGS_STAMP): | $(SAN_OBJ)
	@$(call UPDATE_STAMP,$@,$(CC_CMD) $(SAN_FLAGS))

$(SANPIC_STAMP): | $(SAN_PIC)
	@$(call UPDATE_STAMP,$@,$(CC_CMD) $(SAN_FLAGS) $(PIC_CFLAGS))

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
	$(CC) $(1) -shared -Wl,-soname,$(notdir $@) -Wl,--version-script=$(2) $(3) -o $@ $(4)
endef

$(BUILD)/libtripi_%.so: $(BUILD)/libtripi_%.so.$(SOVERSION)
	ln -sf $(notdir $<) $@

$(BUILD)/libtripi_cix.so.$(SOVERSION): $(OBJ_PIC)/tripi_cix.o $(OBJ_PIC)/tripi_vk_common.o csrc/exports/libtripi_cix.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_cix.map,$(OBJ_PIC)/tripi_cix.o $(OBJ_PIC)/tripi_vk_common.o,$(LDFLAGS))

$(BUILD)/libtripi_v2.so.$(SOVERSION): $(V2_PIC_OBJS) $(OBJ_PIC)/tripi_stream.o $(OBJ_PIC)/tripi_stream_policy.o csrc/exports/libtripi_v2.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_v2.map,$(V2_PIC_OBJS) $(OBJ_PIC)/tripi_stream.o $(OBJ_PIC)/tripi_stream_policy.o,-lm -pthread $(URING_LDFLAGS))

$(BUILD)/libtripi_v4.so.$(SOVERSION): $(V4_PIC_OBJS) csrc/exports/libtripi_v4.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_v4.map,$(V4_PIC_OBJS),-lm -pthread)

$(BUILD)/libtripi_recall.so.$(SOVERSION): $(OBJ_PIC)/tripi_recall.o csrc/exports/libtripi_recall.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_recall.map,$(OBJ_PIC)/tripi_recall.o,-ldl -lm -pthread)

$(BUILD)/libtripi_vpu.so.$(SOVERSION): $(OBJ_PIC)/tripi_vpu.o csrc/exports/libtripi_vpu.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_vpu.map,$(OBJ_PIC)/tripi_vpu.o,-lm)

$(BUILD)/libtripi_vision.so.$(SOVERSION): $(OBJ_PIC)/tripi_vision.o $(OBJ_PIC)/tripi_quant_common.o $(OBJ_PIC)/tripi_executor.o $(OBJ_PIC)/tripi_vk_common.o csrc/exports/libtripi_vision.map $(BUILD)/valhall_vis_bf16.spv $(BUILD)/valhall_vis_i8.spv | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_vision.map,$(OBJ_PIC)/tripi_vision.o $(OBJ_PIC)/tripi_quant_common.o $(OBJ_PIC)/tripi_executor.o $(OBJ_PIC)/tripi_vk_common.o,$(LDFLAGS))

$(BUILD)/libtripi_npu.so.$(SOVERSION): $(OBJ_PIC)/tripi_npu.o $(OBJ_PIC)/tripi_npu_core.o $(OBJ_PIC)/tripi_hash.o csrc/exports/libtripi_npu.map | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_npu.map,$(OBJ_PIC)/tripi_npu.o $(OBJ_PIC)/tripi_npu_core.o $(OBJ_PIC)/tripi_hash.o,-lm -pthread)

$(BUILD)/libtripi_engine.so.$(SOVERSION): $(ENGINE_PIC_OBJS) csrc/exports/libtripi_engine.map $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(call LINK_SHLIB,$(CFLAGS),csrc/exports/libtripi_engine.map,$(ENGINE_PIC_OBJS),-L$(BUILD) $(RPATH_FLAGS) -ltripi_v2 -ltripi_npu -ldl -lm -pthread)

# ---- Standalone Pure-C binaries ----
$(BUILD)/tripi-cli: $(OBJ)/tripi_cli.o $(OBJ)/tripi_prompt.o $(OBJ)/tripi_gen_compat.o $(OBJ)/tripi_jinja.o $(OBJ)/tripi_recall_plan.o $(BUILD)/libtripi_engine.so $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_cli.o $(OBJ)/tripi_prompt.o $(OBJ)/tripi_gen_compat.o $(OBJ)/tripi_jinja.o $(OBJ)/tripi_recall_plan.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -ltripi_v2 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-server: $(OBJ)/tripi_server.o $(OBJ)/tripi_server_http.o $(OBJ)/tripi_server_lifecycle.o $(OBJ)/tripi_server_admin.o $(OBJ)/tripi_ollama.o $(OBJ)/tripi_ollama_hub.o $(OBJ)/tripi_responses.o $(OBJ)/tripi_response_store.o $(OBJ)/tripi_anthropic.o $(OBJ)/tripi_gemini.o $(OBJ)/tripi_fim_ctx.o $(OBJ)/tripi_lora_registry.o $(OBJ)/tripi_upload.o $(OBJ)/tripi_artifacts.o $(OBJ)/tripi_media_fetch.o $(OBJ)/tripi_image_edit.o $(OBJ)/tripi_pdf.o $(OBJ)/tripi_ckpt_transfer.o $(OBJ)/tripi_audio.o $(OBJ)/tripi_video_gen.o $(OBJ)/tripi_tls.o $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_fanout.o $(OBJ)/tripi_kv_profile.o $(OBJ)/tripi_batch_backends.o $(OBJ)/tripi_prompt.o $(OBJ)/tripi_gen_compat.o $(OBJ)/tripi_jinja.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_recall_arbiter.o $(OBJ)/tripi_episodic_archive.o $(OBJ)/tripi_embed_static.o $(OBJ)/tripi_embed.o $(OBJ)/tripi_bert_enc.o $(OBJ)/tripi_embed_batch.o $(OBJ)/tripi_rerank.o $(OBJ)/tripi_recall_migrate.o $(OBJ)/tripi_prefix_index.o $(OBJ)/tripi_mkkv_cache.o $(OBJ)/tripi_mkkv_route.o $(OBJ)/tripi_hybrid_cache.o $(OBJ)/tripi_auth.o $(OBJ)/tripi_metrics.o $(OBJ)/tripi_model_manager.o $(OBJ)/tripi_server_models.o $(OBJ)/tripi_strict_cfg.o $(BUILD)/libtripi_engine.so $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_server.o $(OBJ)/tripi_server_http.o $(OBJ)/tripi_server_lifecycle.o $(OBJ)/tripi_server_admin.o $(OBJ)/tripi_ollama.o $(OBJ)/tripi_ollama_hub.o $(OBJ)/tripi_responses.o $(OBJ)/tripi_response_store.o $(OBJ)/tripi_anthropic.o $(OBJ)/tripi_gemini.o $(OBJ)/tripi_fim_ctx.o $(OBJ)/tripi_lora_registry.o $(OBJ)/tripi_upload.o $(OBJ)/tripi_artifacts.o $(OBJ)/tripi_media_fetch.o $(OBJ)/tripi_image_edit.o $(OBJ)/tripi_pdf.o $(OBJ)/tripi_ckpt_transfer.o $(OBJ)/tripi_audio.o $(OBJ)/tripi_video_gen.o $(OBJ)/tripi_tls.o $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_fanout.o $(OBJ)/tripi_kv_profile.o $(OBJ)/tripi_batch_backends.o $(OBJ)/tripi_prompt.o $(OBJ)/tripi_gen_compat.o $(OBJ)/tripi_jinja.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_recall_arbiter.o $(OBJ)/tripi_episodic_archive.o $(OBJ)/tripi_embed_static.o $(OBJ)/tripi_embed.o $(OBJ)/tripi_bert_enc.o $(OBJ)/tripi_embed_batch.o $(OBJ)/tripi_rerank.o $(OBJ)/tripi_recall_migrate.o $(OBJ)/tripi_prefix_index.o $(OBJ)/tripi_mkkv_cache.o $(OBJ)/tripi_mkkv_route.o $(OBJ)/tripi_hybrid_cache.o $(OBJ)/tripi_auth.o $(OBJ)/tripi_metrics.o $(OBJ)/tripi_model_manager.o $(OBJ)/tripi_server_models.o $(OBJ)/tripi_strict_cfg.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -ltripi_v2 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-index: $(OBJ)/tripi_index.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_recall_migrate.o $(OBJ)/tripi_backend_bind.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_tokenizer.o $(OBJ)/tripi_pld.o $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_recall.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_index.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_recall_migrate.o $(OBJ)/tripi_backend_bind.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_tokenizer.o $(OBJ)/tripi_pld.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_v2 -ldl -lm -pthread -o $@

$(BUILD)/tripi-pack-stream: $(OBJ)/tripi_pack_stream.o $(OBJ)/tripi_io.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(BUILD)/libtripi_v2.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_pack_stream.o $(OBJ)/tripi_io.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_v2 -lm -pthread -o $@

$(BUILD)/tripi-pack-npu: $(OBJ)/tripi_pack_npu.o $(OBJ)/tripi_io.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_safetensors.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(BUILD)/libtripi_v2.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_pack_npu.o $(OBJ)/tripi_io.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_safetensors.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_v2 -lm -pthread -o $@

$(BUILD)/tripi-build-tnpu: $(OBJ)/tripi_build_tnpu.o $(OBJ)/tripi_v3_asm.o $(OBJ)/tripi_g4_kernels.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_build_tnpu.o $(OBJ)/tripi_v3_asm.o $(OBJ)/tripi_g4_kernels.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-quantize: $(OBJ)/tripi_quantize_tool.o $(OBJ)/tripi_hf_convert.o $(OBJ)/tripi_safetensors.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_io.o | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_quantize_tool.o $(OBJ)/tripi_hf_convert.o $(OBJ)/tripi_safetensors.o $(OBJ)/tripi_gguf.o $(OBJ)/tripi_hash.o $(OBJ)/tripi_json.o $(OBJ)/tripi_io.o -lm -o $@

$(BUILD)/tripi-lora-train: $(OBJ)/tripi_lora_train_tool.o $(OBJ)/tripi_lora_train.o | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_lora_train_tool.o $(OBJ)/tripi_lora_train.o -lm -pthread -o $@

$(BUILD)/tripi-capture-mkkv: $(OBJ)/tripi_capture_mkkv_tool.o $(PUREC_OBJS) $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so $(BUILD)/libtripi_vpu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_capture_mkkv_tool.o $(PUREC_OBJS) -L$(BUILD) $(RPATH_FLAGS) -ltripi_v2 -ltripi_v4 -ltripi_npu -ltripi_vpu -ldl -lm -pthread -o $@

$(BUILD)/tripi-bench: $(OBJ)/tripi_bench.o $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_prefix_index.o $(OBJ)/tripi_spec_study.o $(BUILD)/libtripi_engine.so $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_bench.o $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_prefix_index.o $(OBJ)/tripi_spec_study.o -L$(BUILD) $(RPATH_FLAGS) -ltripi_engine -ltripi_v2 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-test: $(OBJ)/tripi_test.o $(TEST_OBJS) $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_prefix_index.o $(PUREC_OBJS) $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so $(BUILD)/libtripi_vpu.so | $(BUILD)
	$(CC) $(CFLAGS) $(OBJ)/tripi_test.o $(TEST_OBJS) $(OBJ)/tripi_scheduler.o $(OBJ)/tripi_recall_plan.o $(OBJ)/tripi_prefix_index.o $(PUREC_OBJS) -L$(BUILD) $(RPATH_FLAGS) -ltripi_v2 -ltripi_v4 -ltripi_npu -ltripi_vpu -ldl -lm -pthread -o $@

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
TEST_DEPS := $(BUILD)/tripi-test $(BUILD)/tripi-cli $(BUILD)/tripi-server $(BUILD)/tripi-index \
             $(BUILD)/tripi-pack-stream $(BUILD)/tripi-pack-npu $(BUILD)/tripi-build-tnpu $(LIBS) $(SPVS)

test: check-version $(TEST_DEPS)
	./$(BUILD)/tripi-test $(TEST_ARGS)

strict-test: check-version $(TEST_DEPS)
	./$(BUILD)/tripi-test --strict-board $(TEST_ARGS)

bench: check-version $(BUILD)/tripi-bench $(LIBS) $(SPVS)
	./$(BUILD)/tripi-bench

# ---- Portable Host CI & ARM64 Cross-Compilation Gates ----
ci-host:
	bash scripts/ci_host_suites.sh

ci-crosscheck:
	WERROR=$(WERROR) bash scripts/ci_crosscheck.sh

test-ci-gates:
	bash tests/host/test_ci_gates.sh

# ---- Host-native scheduler unit test (opt-in) ----
# test-sched-unit is HOST-NATIVE (x86 or any other Linux host) and NOT part of `all`, `test`,
# `strict-test`, `sanitize` or `bench`: it compiles csrc/tripi_scheduler.c for the build machine and
# tests/host/test_sched_unit.c #includes that translation unit for white-box access to its statics
# (duplicate symbols, so it cannot join tripi-test).  It runs ASan+UBSan(+LSan), a 40-seed sweep of
# the randomized differential test and a ThreadSanitizer pass:
#     make test-sched-unit
# tests/host/mutate.sh (manual, not a make target) additionally checks that the suite fails on 12
# seeded scheduler defects.
test-mkkv-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Icsrc \
	  csrc/tripi_mkkv.c csrc/tripi_mkkv_cache.c csrc/tripi_hash.c csrc/tripi_pld.c tests/host/test_mkkv_unit.c -lm -pthread -o /tmp/tripi_test_mkkv_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_mkkv_unit && \
	  rm -f /tmp/tripi_test_mkkv_unit && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -fsanitize=thread -Icsrc \
	  csrc/tripi_mkkv.c csrc/tripi_mkkv_cache.c csrc/tripi_hash.c csrc/tripi_pld.c tests/host/test_mkkv_unit.c -lm -pthread -o /tmp/tripi_test_mkkv_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_mkkv_tsan && \
	  rm -f /tmp/tripi_test_mkkv_tsan

test-sched-unit:
	bash tests/host/run_sched_unit.sh

test-registry-unit:
	bash tests/host/run_registry_unit.sh

test-abi-smoke:
	bash tests/host/run_abi_smoke.sh

test-multi-instance:
	bash tests/host/run_multi_instance.sh

test-npu-core-unit:
	bash tests/host/run_npu_core_unit.sh

test-r8-unit:
	bash tests/host/run_r8_unit.sh

# ---- Host-native W3c small-M NPU geometry builder unit test (opt-in) ----
test-tnpu-small-m:
	mkdir -p $(BUILD)
	$(CC) -std=gnu11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Icsrc \
	  tests/host/test_tnpu_small_m.c -lm -o $(BUILD)/test_tnpu_small_m
	./$(BUILD)/test_tnpu_small_m
	rm -f $(BUILD)/test_tnpu_small_m

test-ollama-unit:
	bash tests/host/run_ollama_unit.sh

test-wire-models:
	bash tests/host/run_wire_models.sh

test-stream-policy-unit:
	bash tests/host/run_stream_policy_unit.sh

test-spec-econ-unit:
	bash tests/host/run_spec_econ_unit.sh

test-placement-unit:
	cc -std=gnu11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Icsrc \
	   tests/host/test_placement_unit.c csrc/tripi_placement.c csrc/tripi_planner.c -lm \
	   -o /tmp/tripi_test_placement_unit && /tmp/tripi_test_placement_unit && rm -f /tmp/tripi_test_placement_unit

test-spec-moe-mask-unit:
	cc -std=gnu11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Icsrc \
	   tests/host/test_spec_moe_mask_unit.c -lm -o /tmp/tripi_test_spec_moe_mask_unit && \
	   /tmp/tripi_test_spec_moe_mask_unit && rm -f /tmp/tripi_test_spec_moe_mask_unit

test-kv-hadamard-unit:
	cc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fsanitize=address,undefined -Icsrc \
	   tests/host/test_kv_hadamard_unit.c csrc/tripi_kv_hadamard.c -lm -o /tmp/tripi_test_kv_hadamard_unit && \
	   /tmp/tripi_test_kv_hadamard_unit && rm -f /tmp/tripi_test_kv_hadamard_unit

test-kv-compact-unit:
	cc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fsanitize=address,undefined -Icsrc \
	   tests/host/test_kv_compact_unit.c -lm -o /tmp/tripi_test_kv_compact_unit && \
	   /tmp/tripi_test_kv_compact_unit && rm -f /tmp/tripi_test_kv_compact_unit

test-recall-pack-unit:
	cc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fsanitize=address,undefined -Icsrc \
	   tests/host/test_recall_pack_unit.c csrc/tripi_recall_plan.c -lm -ldl -lpthread -o /tmp/tripi_test_recall_pack_unit && \
	   /tmp/tripi_test_recall_pack_unit && rm -f /tmp/tripi_test_recall_pack_unit

test-moe-prune-unit:
	cc -std=gnu11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Icsrc \
	   tests/host/test_moe_prune_unit.c -lm -o /tmp/tripi_test_moe_prune_unit && \
	   /tmp/tripi_test_moe_prune_unit && rm -f /tmp/tripi_test_moe_prune_unit

test-gauntlet-unit:
	bash tests/host/test_gauntlet_unit.sh

test-recall-mcp-unit:
	bash tests/host/test_recall_mcp_unit.sh

test-lfm3-vl-unit:
	cc -std=gnu11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Icsrc \
	   tests/host/test_lfm3_vl_unit.c csrc/tripi_mm.c csrc/tripi_backend_bind.c \
	   csrc/tripi_gguf.c csrc/tripi_json.c csrc/tripi_tokenizer.c csrc/tripi_png.c csrc/tripi_hash.c \
	   -lm -ldl -lpthread -o /tmp/tripi_test_lfm3_vl_unit && \
	   /tmp/tripi_test_lfm3_vl_unit && rm -f /tmp/tripi_test_lfm3_vl_unit

test-abi-compat:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fsanitize=address,undefined -fno-omit-frame-pointer -Icsrc \
	  tests/host/test_abi_compat.c csrc/tripi_engine_abi.c csrc/tripi_req_opts.c \
	  csrc/tripi_config.c csrc/tripi_sampler.c csrc/tripi_hash.c \
	  -lm -o /tmp/tripi_test_abi_compat && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_abi_compat && \
	  rm -f /tmp/tripi_test_abi_compat

test-sampler-golden:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fsanitize=address,undefined -fno-omit-frame-pointer -Icsrc \
	  tests/host/test_sampler_golden.c csrc/tripi_sampler.c -lm \
	  -o /tmp/tripi_test_sampler_golden && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_sampler_golden tests/host/fixtures/sampler_goldens_v1.dat && \
	  rm -f /tmp/tripi_test_sampler_golden

test-api-transcript-goldens:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fsanitize=address,undefined -fno-omit-frame-pointer -Icsrc \
	  tests/host/test_api_transcript_goldens.c \
	  csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_tokenizer.c \
	  csrc/tripi_stop_match.c csrc/tripi_tools.c csrc/tripi_server_http.c csrc/tripi_ollama.c \
	  -pthread -lm -o /tmp/tripi_test_api_transcript_goldens && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_api_transcript_goldens tests/host/fixtures/api_transcripts && \
	  rm -f /tmp/tripi_test_api_transcript_goldens

test-eval-harness-unit:
	bash tests/host/test_eval_harness_unit.sh

fuzz:
	bash tests/fuzz/run_fuzz_smoke.sh --build-only $(BUILD)/fuzz

fuzz-smoke:
	bash tests/fuzz/run_fuzz_smoke.sh

test-fuzz-corpus:
	bash tests/fuzz/run_fuzz_corpus.sh

test-strict-cfg-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_strict_cfg_unit.c csrc/tripi_strict_cfg.c csrc/tripi_json.c \
	  -lm -o /tmp/tripi_test_strict_cfg_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_strict_cfg_unit && \
	  rm -f /tmp/tripi_test_strict_cfg_unit

test-safetensors-portable-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -DTRIPI_DETECT_STANDALONE -Icsrc \
	  tests/host/test_safetensors_portable_unit.c csrc/tripi_safetensors.c csrc/tripi_lora.c \
	  csrc/tripi_detect.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c \
	  -lm -pthread -o /tmp/tripi_test_safetensors_portable_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_safetensors_portable_unit && \
	  rm -f /tmp/tripi_test_safetensors_portable_unit

wheel: check-version
	python3 bindings/python/build_wheel.py --out-dir dist

test-python-abi-unit:
	bash tests/host/test_python_abi_unit.sh

test-req-opts-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_req_opts_unit.c csrc/tripi_req_opts.c csrc/tripi_head_select.c \
	  csrc/tripi_spec_prefill.c csrc/tripi_scheduler.c \
	  csrc/tripi_generate.c csrc/tripi_sampler.c csrc/tripi_stop_match.c \
	  csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c \
	  -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free \
	  -lm -pthread -o /tmp/tripi_test_req_opts_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_req_opts_asan && rm -f /tmp/tripi_test_req_opts_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_req_opts_unit.c csrc/tripi_req_opts.c csrc/tripi_head_select.c \
	  csrc/tripi_spec_prefill.c csrc/tripi_scheduler.c \
	  csrc/tripi_generate.c csrc/tripi_sampler.c csrc/tripi_stop_match.c \
	  csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c \
	  -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free \
	  -lm -pthread -o /tmp/tripi_test_req_opts_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_req_opts_tsan && \
	  rm -f /tmp/tripi_test_req_opts_tsan

test-http-framing-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_http_framing_unit.c csrc/tripi_server_http.c \
	  csrc/tripi_json.c csrc/tripi_tools.c \
	  -pthread -lm -o /tmp/tripi_test_http_framing_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_http_framing_asan && rm -f /tmp/tripi_test_http_framing_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_http_framing_unit.c csrc/tripi_server_http.c \
	  csrc/tripi_json.c csrc/tripi_tools.c \
	  -pthread -lm -o /tmp/tripi_test_http_framing_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_http_framing_tsan && \
	  rm -f /tmp/tripi_test_http_framing_tsan

test-model-catalog-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_model_catalog_unit.c csrc/tripi_model_manager.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_json.c \
	  -lm -pthread -o /tmp/tripi_test_model_catalog_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_model_catalog_unit && \
	  rm -f /tmp/tripi_test_model_catalog_unit

test-hf-quantize-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_hf_quantize_unit.c csrc/tripi_hf_convert.c \
	  csrc/tripi_safetensors.c csrc/tripi_gguf.c csrc/tripi_hash.c \
	  csrc/tripi_json.c csrc/tripi_io.c csrc/tripi_tokenizer.c \
	  -lm -o /tmp/tripi_test_hf_quantize_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_hf_quantize_unit && \
	  rm -f /tmp/tripi_test_hf_quantize_unit

test-prompt-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_prompt_unit.c csrc/tripi_prompt.c csrc/tripi_tools.c \
	  csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c \
	  csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c \
	  csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c \
	  -lm -ldl -pthread -o /tmp/tripi_test_prompt_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_prompt_asan && rm -f /tmp/tripi_test_prompt_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_prompt_unit.c csrc/tripi_prompt.c csrc/tripi_tools.c \
	  csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c \
	  csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c \
	  csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c \
	  -lm -ldl -pthread -o /tmp/tripi_test_prompt_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_prompt_tsan && \
	  rm -f /tmp/tripi_test_prompt_tsan

test-auth-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_auth_unit.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c \
	  -pthread -lm -o /tmp/tripi_test_auth_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_auth_asan && rm -f /tmp/tripi_test_auth_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_auth_unit.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c \
	  -pthread -lm -o /tmp/tripi_test_auth_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_auth_tsan && \
	  rm -f /tmp/tripi_test_auth_tsan

test-metrics-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_metrics_unit.c csrc/tripi_metrics.c csrc/tripi_json.c \
	  -pthread -lm -o /tmp/tripi_test_metrics_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_metrics_asan && rm -f /tmp/tripi_test_metrics_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_metrics_unit.c csrc/tripi_metrics.c csrc/tripi_json.c \
	  -pthread -lm -o /tmp/tripi_test_metrics_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_metrics_tsan && \
	  rm -f /tmp/tripi_test_metrics_tsan

test-server-lifecycle-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_server_lifecycle_unit.c \
	  csrc/tripi_server_lifecycle.c csrc/tripi_server_http.c csrc/tripi_ollama.c \
	  csrc/tripi_scheduler.c csrc/tripi_generate.c csrc/tripi_head_select.c \
	  csrc/tripi_spec_prefill.c csrc/tripi_sampler.c \
	  csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c \
	  csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_json.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_server_lifecycle_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_server_lifecycle_asan && rm -f /tmp/tripi_test_server_lifecycle_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_server_lifecycle_unit.c \
	  csrc/tripi_server_lifecycle.c csrc/tripi_server_http.c csrc/tripi_ollama.c \
	  csrc/tripi_scheduler.c csrc/tripi_generate.c csrc/tripi_head_select.c \
	  csrc/tripi_spec_prefill.c csrc/tripi_sampler.c \
	  csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c \
	  csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_json.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_server_lifecycle_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_server_lifecycle_tsan && \
	  rm -f /tmp/tripi_test_server_lifecycle_tsan

test-head-select-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_head_select_unit.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c \
	  csrc/tripi_req_opts.c csrc/tripi_engine_c.c csrc/tripi_generate.c csrc/tripi_scheduler.c \
	  csrc/tripi_sampler.c csrc/tripi_stop_match.c csrc/tripi_config.c \
	  csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_registry.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_head_select_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_head_select_asan && rm -f /tmp/tripi_test_head_select_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_head_select_unit.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c \
	  csrc/tripi_req_opts.c csrc/tripi_engine_c.c csrc/tripi_generate.c csrc/tripi_scheduler.c \
	  csrc/tripi_sampler.c csrc/tripi_stop_match.c csrc/tripi_config.c \
	  csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_registry.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_head_select_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_head_select_tsan && \
	  rm -f /tmp/tripi_test_head_select_tsan

test-model-leases-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_model_leases_unit.c csrc/tripi_model_manager.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_json.c \
	  -lm -pthread -o /tmp/tripi_test_model_leases_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_model_leases_asan && rm -f /tmp/tripi_test_model_leases_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_model_leases_unit.c csrc/tripi_model_manager.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_json.c \
	  -lm -pthread -o /tmp/tripi_test_model_leases_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_model_leases_tsan && \
	  rm -f /tmp/tripi_test_model_leases_tsan

test-spec-prefill-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_spec_prefill_unit.c csrc/tripi_spec_prefill.c csrc/tripi_hash.c \
	  -lm -o /tmp/tripi_test_spec_prefill_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_spec_prefill_unit && \
	  rm -f /tmp/tripi_test_spec_prefill_unit

test-recall-arbiter-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_recall_arbiter_unit.c csrc/tripi_recall_arbiter.c \
	  csrc/tripi_recall_plan.c csrc/tripi_metrics.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -ldl -pthread -lm -o /tmp/tripi_test_recall_arbiter_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_recall_arbiter_asan && rm -f /tmp/tripi_test_recall_arbiter_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_recall_arbiter_unit.c csrc/tripi_recall_arbiter.c \
	  csrc/tripi_recall_plan.c csrc/tripi_metrics.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -ldl -pthread -lm -o /tmp/tripi_test_recall_arbiter_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_recall_arbiter_tsan && \
	  rm -f /tmp/tripi_test_recall_arbiter_tsan

test-sampler-controls-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_sampler_controls_unit.c csrc/tripi_sampler.c csrc/tripi_req_opts.c \
	  csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_engine_c.c \
	  csrc/tripi_generate.c csrc/tripi_stop_match.c csrc/tripi_config.c \
	  csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_registry.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_sampler_controls_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_sampler_controls_unit tests/host/fixtures/sampler_goldens_v1.dat && \
	  rm -f /tmp/tripi_test_sampler_controls_unit

test-sched-fairness-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_sched_fairness_unit.c csrc/tripi_scheduler.c \
	  csrc/tripi_req_opts.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c \
	  csrc/tripi_generate.c csrc/tripi_sampler.c csrc/tripi_stop_match.c \
	  csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c \
	  -lm -pthread -o /tmp/tripi_test_sched_fairness_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_sched_fairness_asan && rm -f /tmp/tripi_test_sched_fairness_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_sched_fairness_unit.c csrc/tripi_scheduler.c \
	  csrc/tripi_req_opts.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c \
	  csrc/tripi_generate.c csrc/tripi_sampler.c csrc/tripi_stop_match.c \
	  csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c \
	  -lm -pthread -o /tmp/tripi_test_sched_fairness_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_sched_fairness_tsan && \
	  rm -f /tmp/tripi_test_sched_fairness_tsan

test-embed-static-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_embed_static_unit.c \
	  csrc/tripi_embed_static.c csrc/tripi_recall_plan.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_embed_static_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_embed_static_asan && rm -f /tmp/tripi_test_embed_static_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_embed_static_unit.c \
	  csrc/tripi_embed_static.c csrc/tripi_recall_plan.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_embed_static_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_embed_static_tsan && \
	  rm -f /tmp/tripi_test_embed_static_tsan

test-recall-isolation-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -rdynamic \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_recall_isolation_unit.c \
	  csrc/tripi_recall_plan.c csrc/tripi_recall.c csrc/tripi_pld.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_recall_iso_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_recall_iso_asan && rm -f /tmp/tripi_test_recall_iso_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -rdynamic \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_recall_isolation_unit.c \
	  csrc/tripi_recall_plan.c csrc/tripi_recall.c csrc/tripi_pld.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_recall_iso_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_recall_iso_tsan && \
	  rm -f /tmp/tripi_test_recall_iso_tsan

test-prefix-index-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_prefix_index_unit.c csrc/tripi_prefix_index.c \
	  csrc/tripi_req_opts.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_prefix_index_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_prefix_index_asan && rm -f /tmp/tripi_test_prefix_index_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_prefix_index_unit.c csrc/tripi_prefix_index.c \
	  csrc/tripi_req_opts.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_prefix_index_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_prefix_index_tsan && \
	  rm -f /tmp/tripi_test_prefix_index_tsan

test-packaging-unit:
	bash tests/host/test_packaging_unit.sh

test-server-models-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_server_models_unit.c \
	  csrc/tripi_server_models.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_embed_static.c csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c \
	  csrc/tripi_server_http.c csrc/tripi_server_lifecycle.c csrc/tripi_ollama.c \
	  csrc/tripi_metrics.c csrc/tripi_scheduler.c csrc/tripi_generate.c \
	  csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_sampler.c \
	  csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c \
	  csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_pld.c \
	  csrc/tripi_json.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_server_models_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_server_models_asan && rm -f /tmp/tripi_test_server_models_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_server_models_unit.c \
	  csrc/tripi_server_models.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_embed_static.c csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c \
	  csrc/tripi_server_http.c csrc/tripi_server_lifecycle.c csrc/tripi_ollama.c \
	  csrc/tripi_metrics.c csrc/tripi_scheduler.c csrc/tripi_generate.c \
	  csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_sampler.c \
	  csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c \
	  csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_pld.c \
	  csrc/tripi_json.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_server_models_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_server_models_tsan && \
	  rm -f /tmp/tripi_test_server_models_tsan

test-grammar-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_grammar_unit.c csrc/tripi_grammar.c csrc/tripi_json.c \
	  csrc/tripi_tools.c csrc/tripi_sampler.c csrc/tripi_req_opts.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_grammar_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_grammar_asan && rm -f /tmp/tripi_test_grammar_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_grammar_unit.c csrc/tripi_grammar.c csrc/tripi_json.c \
	  csrc/tripi_tools.c csrc/tripi_sampler.c csrc/tripi_req_opts.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_grammar_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_grammar_tsan && \
	  rm -f /tmp/tripi_test_grammar_tsan

test-sampler-ext-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_sampler_ext_unit.c csrc/tripi_sampler_ext.c csrc/tripi_sampler.c \
	  -lm -o /tmp/tripi_test_sampler_ext_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_sampler_ext_unit && \
	  rm -f /tmp/tripi_test_sampler_ext_unit

test-episodic-archive-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -rdynamic \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_episodic_archive_unit.c \
	  csrc/tripi_episodic_archive.c csrc/tripi_recall_plan.c csrc/tripi_recall.c \
	  csrc/tripi_pld.c csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_episodic_archive_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_episodic_archive_asan && rm -f /tmp/tripi_test_episodic_archive_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -rdynamic \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_episodic_archive_unit.c \
	  csrc/tripi_episodic_archive.c csrc/tripi_recall_plan.c csrc/tripi_recall.c \
	  csrc/tripi_pld.c csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_episodic_archive_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_episodic_archive_tsan && \
	  rm -f /tmp/tripi_test_episodic_archive_tsan

test-mkkv-route-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_mkkv_route_unit.c csrc/tripi_mkkv_route.c \
	  csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_mkkv_route_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_mkkv_route_asan && rm -f /tmp/tripi_test_mkkv_route_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_mkkv_route_unit.c csrc/tripi_mkkv_route.c \
	  csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_mkkv_route_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_mkkv_route_tsan && \
	  rm -f /tmp/tripi_test_mkkv_route_tsan

test-jinja-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_jinja_unit.c csrc/tripi_jinja.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -o /tmp/tripi_test_jinja_unit && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_jinja_unit tests/host/fixtures/jinja && \
	  rm -f /tmp/tripi_test_jinja_unit

test-server-admin-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_server_admin_unit.c \
	  csrc/tripi_server_admin.c csrc/tripi_auth.c \
	  csrc/tripi_server_models.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_embed_static.c csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c \
	  csrc/tripi_server_http.c csrc/tripi_server_lifecycle.c csrc/tripi_ollama.c \
	  csrc/tripi_metrics.c csrc/tripi_scheduler.c csrc/tripi_generate.c \
	  csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_sampler.c \
	  csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c \
	  csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_pld.c \
	  csrc/tripi_json.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_server_admin_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_server_admin_asan && rm -f /tmp/tripi_test_server_admin_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_server_admin_unit.c \
	  csrc/tripi_server_admin.c csrc/tripi_auth.c \
	  csrc/tripi_server_models.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_embed_static.c csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c \
	  csrc/tripi_server_http.c csrc/tripi_server_lifecycle.c csrc/tripi_ollama.c \
	  csrc/tripi_metrics.c csrc/tripi_scheduler.c csrc/tripi_generate.c \
	  csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_sampler.c \
	  csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c \
	  csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_pld.c \
	  csrc/tripi_json.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_server_admin_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_server_admin_tsan && \
	  rm -f /tmp/tripi_test_server_admin_tsan

test-gen-compat-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_gen_compat_unit.c \
	  csrc/tripi_gen_compat.c csrc/tripi_generate.c csrc/tripi_engine_c.c \
	  csrc/tripi_scheduler.c csrc/tripi_sampler.c csrc/tripi_sampler_ext.c \
	  csrc/tripi_grammar.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c \
	  csrc/tripi_req_opts.c csrc/tripi_prompt.c csrc/tripi_jinja.c \
	  csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_gguf.c \
	  csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_metrics.c csrc/tripi_stop_match.c \
	  csrc/tripi_config.c csrc/tripi_pld.c csrc/tripi_registry.c \
	  csrc/tripi_json.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_gen_compat_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_gen_compat_asan && rm -f /tmp/tripi_test_gen_compat_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_gen_compat_unit.c \
	  csrc/tripi_gen_compat.c csrc/tripi_generate.c csrc/tripi_engine_c.c \
	  csrc/tripi_scheduler.c csrc/tripi_sampler.c csrc/tripi_sampler_ext.c \
	  csrc/tripi_grammar.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c \
	  csrc/tripi_req_opts.c csrc/tripi_prompt.c csrc/tripi_jinja.c \
	  csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_gguf.c \
	  csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_metrics.c csrc/tripi_stop_match.c \
	  csrc/tripi_config.c csrc/tripi_pld.c csrc/tripi_registry.c \
	  csrc/tripi_json.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_gen_compat_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_gen_compat_tsan && \
	  rm -f /tmp/tripi_test_gen_compat_tsan

test-upload-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_upload_unit.c csrc/tripi_upload.c csrc/tripi_auth.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_upload_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_upload_asan && rm -f /tmp/tripi_test_upload_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_upload_unit.c csrc/tripi_upload.c csrc/tripi_auth.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_upload_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_upload_tsan && \
	  rm -f /tmp/tripi_test_upload_tsan

test-tls-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_tls_unit.c csrc/tripi_tls.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_tls_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_tls_asan && rm -f /tmp/tripi_test_tls_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_tls_unit.c csrc/tripi_tls.c csrc/tripi_hash.c \
	  -ldl -lm -pthread -o /tmp/tripi_test_tls_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_tls_tsan && \
	  rm -f /tmp/tripi_test_tls_tsan

test-responses-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_responses_unit.c \
	  csrc/tripi_responses.c csrc/tripi_response_store.c csrc/tripi_server_http.c \
	  csrc/tripi_prompt.c csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_json.c \
	  csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_mm.c csrc/tripi_backend_bind.c \
	  csrc/tripi_recall_plan.c csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c \
	  -lm -ldl -pthread -o /tmp/tripi_test_responses_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_responses_asan && rm -f /tmp/tripi_test_responses_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_responses_unit.c \
	  csrc/tripi_responses.c csrc/tripi_response_store.c csrc/tripi_server_http.c \
	  csrc/tripi_prompt.c csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_json.c \
	  csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_mm.c csrc/tripi_backend_bind.c \
	  csrc/tripi_recall_plan.c csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c \
	  -lm -ldl -pthread -o /tmp/tripi_test_responses_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_responses_tsan && \
	  rm -f /tmp/tripi_test_responses_tsan

test-anthropic-gemini-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_anthropic_gemini_unit.c \
	  csrc/tripi_anthropic.c csrc/tripi_gemini.c \
	  csrc/tripi_prompt.c csrc/tripi_tools.c csrc/tripi_tokenizer.c \
	  csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c \
	  csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c \
	  csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_auth.c csrc/tripi_server_http.c \
	  -lm -ldl -pthread -o /tmp/tripi_test_anthropic_gemini_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_anthropic_gemini_asan && rm -f /tmp/tripi_test_anthropic_gemini_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_anthropic_gemini_unit.c \
	  csrc/tripi_anthropic.c csrc/tripi_gemini.c \
	  csrc/tripi_prompt.c csrc/tripi_tools.c csrc/tripi_tokenizer.c \
	  csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c \
	  csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c \
	  csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_auth.c csrc/tripi_server_http.c \
	  -lm -ldl -pthread -o /tmp/tripi_test_anthropic_gemini_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_anthropic_gemini_tsan && \
	  rm -f /tmp/tripi_test_anthropic_gemini_tsan

test-fim-ctx-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_fim_ctx_unit.c csrc/tripi_fim_ctx.c \
	  csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_fim_ctx_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_fim_ctx_asan && rm -f /tmp/tripi_test_fim_ctx_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_fim_ctx_unit.c csrc/tripi_fim_ctx.c \
	  csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_fim_ctx_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_fim_ctx_tsan && \
	  rm -f /tmp/tripi_test_fim_ctx_tsan

test-lora-registry-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_lora_registry_unit.c csrc/tripi_lora_registry.c \
	  csrc/tripi_req_opts.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_lora_reg_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_lora_reg_asan && rm -f /tmp/tripi_test_lora_reg_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_lora_registry_unit.c csrc/tripi_lora_registry.c \
	  csrc/tripi_req_opts.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_lora_reg_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_lora_reg_tsan && \
	  rm -f /tmp/tripi_test_lora_reg_tsan

test-embed-contextual-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_embed_contextual_unit.c \
	  csrc/tripi_embed.c csrc/tripi_embed_static.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_embed_ctx_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_embed_ctx_asan && rm -f /tmp/tripi_test_embed_ctx_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_embed_contextual_unit.c \
	  csrc/tripi_embed.c csrc/tripi_embed_static.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_embed_ctx_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_embed_ctx_tsan && \
	  rm -f /tmp/tripi_test_embed_ctx_tsan

test-bert-encoder-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_bert_encoder_unit.c \
	  csrc/tripi_bert_enc.c csrc/tripi_embed.c csrc/tripi_embed_static.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_bert_enc_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_bert_enc_asan && rm -f /tmp/tripi_test_bert_enc_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_bert_encoder_unit.c \
	  csrc/tripi_bert_enc.c csrc/tripi_embed.c csrc/tripi_embed_static.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_bert_enc_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_bert_enc_tsan && \
	  rm -f /tmp/tripi_test_bert_enc_tsan

test-container-unit:
	bash tests/host/test_container_unit.sh

test-kv-batch-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_kv_batch_unit.c csrc/tripi_kv_profile.c \
	  csrc/tripi_batch_backends.c csrc/tripi_stream_policy.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_kv_batch_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_kv_batch_asan && rm -f /tmp/tripi_test_kv_batch_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_kv_batch_unit.c csrc/tripi_kv_profile.c \
	  csrc/tripi_batch_backends.c csrc/tripi_stream_policy.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_kv_batch_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_kv_batch_tsan && \
	  rm -f /tmp/tripi_test_kv_batch_tsan

test-ollama-hub-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_ollama_hub_unit.c csrc/tripi_ollama_hub.c \
	  csrc/tripi_upload.c csrc/tripi_model_manager.c csrc/tripi_lora_registry.c \
	  csrc/tripi_req_opts.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_ollama_hub_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_ollama_hub_asan && rm -f /tmp/tripi_test_ollama_hub_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_ollama_hub_unit.c csrc/tripi_ollama_hub.c \
	  csrc/tripi_upload.c csrc/tripi_model_manager.c csrc/tripi_lora_registry.c \
	  csrc/tripi_req_opts.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_ollama_hub_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_ollama_hub_tsan && \
	  rm -f /tmp/tripi_test_ollama_hub_tsan

test-kv-page-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_kv_page_unit.c csrc/tripi_kv_page.c \
	  -lm -o /tmp/tripi_test_kv_page_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_kv_page_asan && rm -f /tmp/tripi_test_kv_page_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_kv_page_unit.c csrc/tripi_kv_page.c \
	  -lm -o /tmp/tripi_test_kv_page_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_kv_page_tsan && \
	  rm -f /tmp/tripi_test_kv_page_tsan

test-rerank-migrate-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_rerank_migrate_unit.c \
	  csrc/tripi_embed_batch.c csrc/tripi_rerank.c csrc/tripi_recall_migrate.c \
	  csrc/tripi_embed.c csrc/tripi_embed_static.c csrc/tripi_bert_enc.c \
	  csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_device_lease.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_rerank_mig_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_rerank_mig_asan && rm -f /tmp/tripi_test_rerank_mig_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_rerank_migrate_unit.c \
	  csrc/tripi_embed_batch.c csrc/tripi_rerank.c csrc/tripi_recall_migrate.c \
	  csrc/tripi_embed.c csrc/tripi_embed_static.c csrc/tripi_bert_enc.c \
	  csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_device_lease.c \
	  csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_rerank_mig_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_rerank_mig_tsan && \
	  rm -f /tmp/tripi_test_rerank_mig_tsan

test-artifacts-fetch-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_artifacts_fetch_unit.c csrc/tripi_artifacts.c \
	  csrc/tripi_media_fetch.c csrc/tripi_upload.c csrc/tripi_auth.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_art_fetch_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_art_fetch_asan && rm -f /tmp/tripi_test_art_fetch_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_artifacts_fetch_unit.c csrc/tripi_artifacts.c \
	  csrc/tripi_media_fetch.c csrc/tripi_upload.c csrc/tripi_auth.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_art_fetch_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_art_fetch_tsan && \
	  rm -f /tmp/tripi_test_art_fetch_tsan

test-fanout-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_fanout_unit.c csrc/tripi_fanout.c csrc/tripi_scheduler.c \
	  csrc/tripi_prefix_index.c csrc/tripi_sampler.c csrc/tripi_sampler_ext.c \
	  csrc/tripi_grammar.c csrc/tripi_req_opts.c csrc/tripi_head_select.c \
	  csrc/tripi_spec_prefill.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_gen_compat.c csrc/tripi_json.c csrc/tripi_hash.c \
	  csrc/tripi_stop_match.c csrc/tripi_pld.c \
	  -lm -pthread -o /tmp/tripi_test_fanout_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_fanout_asan && rm -f /tmp/tripi_test_fanout_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_fanout_unit.c csrc/tripi_fanout.c csrc/tripi_scheduler.c \
	  csrc/tripi_prefix_index.c csrc/tripi_sampler.c csrc/tripi_sampler_ext.c \
	  csrc/tripi_grammar.c csrc/tripi_req_opts.c csrc/tripi_head_select.c \
	  csrc/tripi_spec_prefill.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_gen_compat.c csrc/tripi_json.c csrc/tripi_hash.c \
	  csrc/tripi_stop_match.c csrc/tripi_pld.c \
	  -lm -pthread -o /tmp/tripi_test_fanout_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_fanout_tsan && \
	  rm -f /tmp/tripi_test_fanout_tsan

test-image-edits-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_image_edits_unit.c csrc/tripi_image_edit.c \
	  csrc/tripi_artifacts.c csrc/tripi_upload.c csrc/tripi_auth.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_png.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_img_edit_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_img_edit_asan && rm -f /tmp/tripi_test_img_edit_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_image_edits_unit.c csrc/tripi_image_edit.c \
	  csrc/tripi_artifacts.c csrc/tripi_upload.c csrc/tripi_auth.c \
	  csrc/tripi_strict_cfg.c csrc/tripi_png.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_img_edit_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_img_edit_tsan && \
	  rm -f /tmp/tripi_test_img_edit_tsan

test-pdf-webui-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_pdf_webui_unit.c csrc/tripi_pdf.c \
	  csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_pdf_webui_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_pdf_webui_asan && rm -f /tmp/tripi_test_pdf_webui_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_pdf_webui_unit.c csrc/tripi_pdf.c \
	  csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_pdf_webui_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_pdf_webui_tsan && \
	  rm -f /tmp/tripi_test_pdf_webui_tsan

test-deploy-validation-unit:
	bash tests/host/test_deploy_validation_unit.sh

test-perf-spec-train-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_perf_spec_train_unit.c csrc/tripi_lora_train.c \
	  csrc/tripi_spec_study.c csrc/tripi_spec_prefill.c csrc/tripi_lora.c \
	  csrc/tripi_safetensors.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c \
	  -lm -pthread -o /tmp/tripi_test_perf_spec_train_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_perf_spec_train_asan && rm -f /tmp/tripi_test_perf_spec_train_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_perf_spec_train_unit.c csrc/tripi_lora_train.c \
	  csrc/tripi_spec_study.c csrc/tripi_spec_prefill.c csrc/tripi_lora.c \
	  csrc/tripi_safetensors.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c \
	  -lm -pthread -o /tmp/tripi_test_perf_spec_train_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_perf_spec_train_tsan && \
	  rm -f /tmp/tripi_test_perf_spec_train_tsan

test-distributed-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_distributed_unit.c csrc/tripi_ckpt_transfer.c \
	  csrc/tripi_kv_profile.c csrc/tripi_hash.c csrc/tripi_json.c \
	  -lm -pthread -o /tmp/tripi_test_distributed_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_distributed_asan && rm -f /tmp/tripi_test_distributed_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_distributed_unit.c csrc/tripi_ckpt_transfer.c \
	  csrc/tripi_kv_profile.c csrc/tripi_hash.c csrc/tripi_json.c \
	  -lm -pthread -o /tmp/tripi_test_distributed_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_distributed_tsan && \
	  rm -f /tmp/tripi_test_distributed_tsan && \
	PYTHONDONTWRITEBYTECODE=1 python3 tests/host/test_replica_router_unit.py

test-audio-video-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_audio_video_unit.c csrc/tripi_audio.c \
	  csrc/tripi_video_gen.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_audio_video_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_audio_video_asan && rm -f /tmp/tripi_test_audio_video_asan && \
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=thread -Icsrc \
	  tests/host/test_audio_video_unit.c csrc/tripi_audio.c \
	  csrc/tripi_video_gen.c csrc/tripi_json.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_audio_video_tsan && \
	  TSAN_OPTIONS="halt_on_error=1" /tmp/tripi_test_audio_video_tsan && \
	  rm -f /tmp/tripi_test_audio_video_tsan

# ---- Sanitizer-instrumented build graph (ASan + UBSan) ----
$(SAN_OBJ)/%.o: csrc/%.c $(SANFLAGS_STAMP) | $(SAN_OBJ)
	$(CC_CMD) $(SAN_FLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(SAN_PIC)/%.o: csrc/%.c $(SANPIC_STAMP) | $(SAN_PIC)
	$(CC_CMD) $(SAN_FLAGS) $(PIC_CFLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(SAN_ENG)/%.o: csrc/%.c $(SANFLAGS_STAMP) | $(SAN_ENG)
	$(CC_CMD) $(SAN_FLAGS) -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(SAN_TEST_OBJ)/%.o: tests/%.c $(SANFLAGS_STAMP) | $(SAN_TEST_OBJ)
	$(CC_CMD) $(SAN_FLAGS) -Icsrc -Itests -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(BUILD_SAN)/libtripi_%.so: $(BUILD_SAN)/libtripi_%.so.$(SOVERSION)
	ln -sf $(notdir $<) $@

$(BUILD_SAN)/libtripi_v2.so.$(SOVERSION): $(V2_SAN_OBJS) $(SAN_PIC)/tripi_stream.o $(SAN_PIC)/tripi_stream_policy.o csrc/exports/libtripi_v2.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_v2.map,$(V2_SAN_OBJS) $(SAN_PIC)/tripi_stream.o $(SAN_PIC)/tripi_stream_policy.o,-lm -pthread $(URING_LDFLAGS))

$(BUILD_SAN)/libtripi_v4.so.$(SOVERSION): $(V4_SAN_OBJS) csrc/exports/libtripi_v4.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_v4.map,$(V4_SAN_OBJS),-lm -pthread)

$(BUILD_SAN)/libtripi_npu.so.$(SOVERSION): $(SAN_PIC)/tripi_npu.o $(SAN_PIC)/tripi_npu_core.o $(SAN_PIC)/tripi_hash.o csrc/exports/libtripi_npu.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_npu.map,$(SAN_PIC)/tripi_npu.o $(SAN_PIC)/tripi_npu_core.o $(SAN_PIC)/tripi_hash.o,-lm -pthread)

$(BUILD_SAN)/libtripi_vpu.so.$(SOVERSION): $(SAN_PIC)/tripi_vpu.o csrc/exports/libtripi_vpu.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_vpu.map,$(SAN_PIC)/tripi_vpu.o,-lm)

$(BUILD_SAN)/libtripi_recall.so.$(SOVERSION): $(SAN_PIC)/tripi_recall.o csrc/exports/libtripi_recall.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_recall.map,$(SAN_PIC)/tripi_recall.o,-ldl -lm -pthread)

$(BUILD_SAN)/libtripi_cix.so.$(SOVERSION): $(SAN_PIC)/tripi_cix.o $(SAN_PIC)/tripi_vk_common.o csrc/exports/libtripi_cix.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_cix.map,$(SAN_PIC)/tripi_cix.o $(SAN_PIC)/tripi_vk_common.o,-lvulkan -ldl -lm -pthread)

$(BUILD_SAN)/libtripi_vision.so.$(SOVERSION): $(SAN_PIC)/tripi_vision.o $(SAN_PIC)/tripi_executor.o $(SAN_PIC)/tripi_vk_common.o csrc/exports/libtripi_vision.map $(BUILD)/valhall_vis_bf16.spv $(BUILD)/valhall_vis_i8.spv | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_vision.map,$(SAN_PIC)/tripi_vision.o $(SAN_PIC)/tripi_executor.o $(SAN_PIC)/tripi_vk_common.o,-lvulkan -ldl -lm -pthread)

$(BUILD_SAN)/libtripi_engine.so.$(SOVERSION): $(ENGINE_SAN_OBJS) csrc/exports/libtripi_engine.map $(BUILD_SAN)/libtripi_v2.so $(BUILD_SAN)/libtripi_npu.so | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_engine.map,$(ENGINE_SAN_OBJS),-L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_v2 -ltripi_npu -ldl -lm -pthread)

SAN_LIBS := $(BUILD_SAN)/libtripi_v2.so $(BUILD_SAN)/libtripi_v4.so $(BUILD_SAN)/libtripi_npu.so \
            $(BUILD_SAN)/libtripi_vpu.so $(BUILD_SAN)/libtripi_recall.so $(BUILD_SAN)/libtripi_cix.so \
            $(BUILD_SAN)/libtripi_vision.so $(BUILD_SAN)/libtripi_engine.so

$(BUILD_SAN)/tripi-test-san: $(SAN_OBJ)/tripi_test.o $(TEST_SAN_OBJS) $(SAN_OBJ)/tripi_scheduler.o $(SAN_OBJ)/tripi_recall_plan.o $(SAN_OBJ)/tripi_prefix_index.o $(PUREC_SAN_OBJS) $(SAN_LIBS) | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_test.o $(TEST_SAN_OBJS) $(SAN_OBJ)/tripi_scheduler.o $(SAN_OBJ)/tripi_recall_plan.o $(SAN_OBJ)/tripi_prefix_index.o $(PUREC_SAN_OBJS) -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_v2 -ltripi_v4 -ltripi_npu -ltripi_vpu -ldl -lm -pthread -o $@

$(BUILD_SAN)/tripi-pack-stream-san: $(SAN_OBJ)/tripi_pack_stream.o $(SAN_OBJ)/tripi_io.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(BUILD_SAN)/libtripi_v2.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_pack_stream.o $(SAN_OBJ)/tripi_io.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_v2 -lm -pthread -o $@

$(BUILD_SAN)/tripi-pack-npu-san: $(SAN_OBJ)/tripi_pack_npu.o $(SAN_OBJ)/tripi_io.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_safetensors.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(BUILD_SAN)/libtripi_v2.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_pack_npu.o $(SAN_OBJ)/tripi_io.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_safetensors.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_v2 -lm -pthread -o $@

$(BUILD_SAN)/tripi-build-tnpu-san: $(SAN_OBJ)/tripi_build_tnpu.o $(SAN_OBJ)/tripi_v3_asm.o $(SAN_OBJ)/tripi_g4_kernels.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(BUILD_SAN)/libtripi_npu.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_build_tnpu.o $(SAN_OBJ)/tripi_v3_asm.o $(SAN_OBJ)/tripi_g4_kernels.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD_SAN)/tripi-quantize-san: $(SAN_OBJ)/tripi_quantize_tool.o $(SAN_OBJ)/tripi_hf_convert.o $(SAN_OBJ)/tripi_safetensors.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(SAN_OBJ)/tripi_io.o | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_quantize_tool.o $(SAN_OBJ)/tripi_hf_convert.o $(SAN_OBJ)/tripi_safetensors.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(SAN_OBJ)/tripi_io.o -lm -o $@

SAN_ENV := ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
sanitize: check-version $(SPVS) $(BUILD_SAN)/tripi-test-san $(BUILD_SAN)/tripi-pack-stream-san $(BUILD_SAN)/tripi-pack-npu-san $(BUILD_SAN)/tripi-build-tnpu-san
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter json_parser_writer_fuzz
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter pld_l1_l2_sentinels
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter pld_concurrent_snapshots
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter spec_gate_econ_controller
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter registry_conformance
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter v4_runtime_quant_tree
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter stream_crc32c_bounded
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter stream_f18_priority
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter phase7_sha256_hw
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter q3k_fast_slice_alignment
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter iq1m_fast_and_q2k_smmla
	$(SAN_ENV) TRIPI_TEST_CIX_LIB=./$(BUILD_SAN)/libtripi_cix.so ./$(BUILD_SAN)/tripi-test-san --filter w2_fused_topk_parity
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter loopres_router_and_state
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter six_models_architectures
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter f29_abi_visibility_paths
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter gguf_tokenizer_utf8_chat
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter engine_safety_0a
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter planner_policy_mem_0c
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter phase5_serving_sched_b1
	$(SAN_ENV) TRIPI_TEST_PACK_BIN=./$(BUILD_SAN)/tripi-pack-npu-san TRIPI_TEST_BUILD_BIN=./$(BUILD_SAN)/tripi-build-tnpu-san ./$(BUILD_SAN)/tripi-test-san --filter npu_packers_2b2
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter io_atomic_write
	$(SAN_ENV) TRIPI_TEST_PACK_STREAM_BIN=./$(BUILD_SAN)/tripi-pack-stream-san ./$(BUILD_SAN)/tripi-test-san --filter stream_pack_publication
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter recall_affinity_policy
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter bfmmla_4rows_m8_parity
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter stop_matching_char_2
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter sampler_isolation_3
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter smol_engine_api_and_kv
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter smol_serve_template_tools
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter smol_serve_tool_parse_stream
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter smol_serve_sched_multiturn
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter pixel_core_unit
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter pixel_wire_tokenizer_utf8
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter qwen_json_tool_parse
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter qwen_json_tool_stream
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter qwen4_tool_render
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter chatml_json_tool_render
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter qwen_tool_route
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter qwen4exp_chat_template_detect
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter tool_call_id_order
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter tool_choice_required
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter json_schema_subset
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter openai_usage_object
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter openai_error_object
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter glimmer_inkling2_tokenizer
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter glimmer_chat_template
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter glimmer_atem_parse_stream
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter glimmer_math_parity
	$(SAN_ENV) TRIPI_TEST_VISION_LIB=./$(BUILD_SAN)/libtripi_vision.so ./$(BUILD_SAN)/tripi-test-san --filter glimmer_vision_parity
	$(SAN_ENV) TRIPI_TEST_VISION_LIB=./$(BUILD_SAN)/libtripi_vision.so ./$(BUILD_SAN)/tripi-test-san --filter lfm3vl_vision_parity
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter v2_attn_parity
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter anima_png_and_base64
	$(SAN_ENV) TRIPI_MODELS_DIR=/nonexistent ./$(BUILD_SAN)/tripi-test-san --filter anima_dit_unit
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter detect_pool_heads_unit
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter lora_qwen35_runtime_parity
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter lora_universal_modular

# ---- Install / Uninstall / Packaging ----
install: check-version $(SPVS) $(LIBS_SO) $(LIBS) $(BINS)
	set -e; \
	ver=$$(tr -d ' \t\r\n' < VERSION); \
	vmaj=$$(printf '%s' "$$ver" | cut -d. -f1); \
	vmin=$$(printf '%s' "$$ver" | cut -d. -f2); \
	vpat=$$(printf '%s' "$$ver" | cut -d. -f3 | sed 's/[^0-9].*//'); \
	install -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(LIBDIR)" "$(DESTDIR)$(PKGCONFIGDIR)" "$(DESTDIR)$(CMAKEDIR)" "$(DESTDIR)$(DATADIR)/shaders" "$(DESTDIR)$(DATADIR)/recipes" "$(DESTDIR)$(INCLUDEDIR)"; \
	install -m 0755 $(BINS) "$(DESTDIR)$(BINDIR)/"; \
	for name in $(LIB_NAMES); do \
	  install -m 0755 "$(BUILD)/libtripi_$$name.so.$(SOVERSION)" "$(DESTDIR)$(LIBDIR)/"; \
	  ln -sf "libtripi_$$name.so.$(SOVERSION)" "$(DESTDIR)$(LIBDIR)/libtripi_$$name.so"; \
	done; \
	install -m 0644 $(SPVS) "$(DESTDIR)$(DATADIR)/shaders/"; \
	install -m 0644 $(RECIPES) "$(DESTDIR)$(DATADIR)/recipes/"; \
	install -m 0644 $(PUB_HDRS) "$(DESTDIR)$(INCLUDEDIR)/"; \
	sed -e 's|@PREFIX@|$(PC_PREFIX)|g' -e "s|@VERSION@|$$ver|g" -e "s|@SOVERSION@|$(SOVERSION)|g" packaging/tripi.pc.in > "$(DESTDIR)$(PKGCONFIGDIR)/tripi.pc"; \
	sed -e "s|@VERSION@|$$ver|g" -e "s|@VERSION_MAJOR@|$$vmaj|g" -e "s|@VERSION_MINOR@|$$vmin|g" -e "s|@VERSION_PATCH@|$$vpat|g" -e "s|@SOVERSION@|$(SOVERSION)|g" packaging/TriPiConfig.cmake.in > "$(DESTDIR)$(CMAKEDIR)/TriPiConfig.cmake"; \
	sed -e "s|@VERSION@|$$ver|g" -e "s|@VERSION_MAJOR@|$$vmaj|g" -e "s|@VERSION_MINOR@|$$vmin|g" -e "s|@VERSION_PATCH@|$$vpat|g" packaging/TriPiConfigVersion.cmake.in > "$(DESTDIR)$(CMAKEDIR)/TriPiConfigVersion.cmake"; \
	chmod 0644 "$(DESTDIR)$(PKGCONFIGDIR)/tripi.pc" "$(DESTDIR)$(CMAKEDIR)/TriPiConfig.cmake" "$(DESTDIR)$(CMAKEDIR)/TriPiConfigVersion.cmake"

uninstall:
	set -e; \
	for b in $(notdir $(BINS)); do rm -f "$(DESTDIR)$(BINDIR)/$$b"; done; \
	for name in $(LIB_NAMES); do rm -f "$(DESTDIR)$(LIBDIR)/libtripi_$$name.so.$(SOVERSION)" "$(DESTDIR)$(LIBDIR)/libtripi_$$name.so"; done; \
	for s in $(notdir $(SPVS)); do rm -f "$(DESTDIR)$(DATADIR)/shaders/$$s"; done; \
	for r in $(notdir $(RECIPES)); do rm -f "$(DESTDIR)$(DATADIR)/recipes/$$r"; done; \
	for h in $(notdir $(PUB_HDRS)); do rm -f "$(DESTDIR)$(INCLUDEDIR)/$$h"; done; \
	rm -f "$(DESTDIR)$(PKGCONFIGDIR)/tripi.pc" "$(DESTDIR)$(CMAKEDIR)/TriPiConfig.cmake" "$(DESTDIR)$(CMAKEDIR)/TriPiConfigVersion.cmake"; \
	rmdir "$(DESTDIR)$(PKGCONFIGDIR)" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(CMAKEDIR)" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(LIBDIR)/cmake" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(DATADIR)/shaders" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(DATADIR)/recipes" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(DATADIR)" 2>/dev/null || true; \
	rmdir "$(DESTDIR)$(INCLUDEDIR)" 2>/dev/null || true

deb: check-version $(SPVS) $(LIBS_SO) $(LIBS) $(BINS)
	bash packaging/build_deb.sh

package: check-version $(SPVS) $(LIBS_SO) $(LIBS) $(BINS)
	bash packaging/package_tarball.sh

clean:
	rm -rf $(BUILD) $(BUILD_SAN)

-include $(wildcard $(OBJ)/*.d $(OBJ_PIC)/*.d $(OBJ_ENG)/*.d $(TEST_OBJ)/*.d $(SAN_OBJ)/*.d $(SAN_PIC)/*.d $(SAN_ENG)/*.d $(SAN_TEST_OBJ)/*.d)

test-cascade-hybrid-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_cascade_hybrid_unit.c csrc/tripi_nemotron_h.c \
	  csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_hybrid_cache.c \
	  -lm -pthread -o /tmp/tripi_test_cascade_hybrid_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_cascade_hybrid_asan && rm -f /tmp/tripi_test_cascade_hybrid_asan

test-qwen4-hybrid-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_qwen4_hybrid_unit.c csrc/tripi_qwen4_mhsp.c \
	  csrc/tripi_hybrid_cache.c csrc/tripi_hash.c \
	  -lm -pthread -o /tmp/tripi_test_qwen4_hybrid_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_qwen4_hybrid_asan && rm -f /tmp/tripi_test_qwen4_hybrid_asan

test-hybridstate-route-unit:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_hybridstate_route_unit.c csrc/tripi_hybrid_cache.c \
	  csrc/tripi_batch_backends.c csrc/tripi_hash.c csrc/tripi_stream_policy.c \
	  csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_tools.c \
	  -lm -pthread -o /tmp/tripi_test_hybridstate_route_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_hybridstate_route_asan && rm -f /tmp/tripi_test_hybridstate_route_asan

test-cascade-server-renderer:
	$(CC) -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
	  -fno-omit-frame-pointer -fsanitize=address,undefined -Icsrc \
	  tests/host/test_cascade_server_renderer.c csrc/tripi_prompt.c csrc/tripi_tools.c \
	  csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c \
	  csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c \
	  csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c \
	  csrc/tripi_hybrid_cache.c \
	  -lm -ldl -pthread -o /tmp/tripi_test_cascade_server_renderer_asan && \
	  ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
	  /tmp/tripi_test_cascade_server_renderer_asan && \
	  rm -f /tmp/tripi_test_cascade_server_renderer_asan
