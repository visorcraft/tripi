CC      := gcc
GLSLC   := glslc
HAS_URING := $(shell test -f /usr/include/liburing.h && echo 1 || echo 0)
URING_CFLAGS  := $(if $(filter 1,$(HAS_URING)),-DTRIPI_HAS_LIBURING,)
URING_LDFLAGS := $(if $(filter 1,$(HAS_URING)),-luring,)
CFLAGS  := -std=gnu11 -O3 -mcpu=cortex-a720+fp16+bf16+i8mm+dotprod -fno-math-errno -pthread -Wall -Wextra -Wno-unused-parameter $(URING_CFLAGS)
LDFLAGS := -lvulkan -lm -pthread

BUILD   := build
BUILD_SAN := build-san
SHADERS := $(wildcard shaders/*.comp)
SPVS    := $(patsubst shaders/%.comp,$(BUILD)/%.spv,$(SHADERS))
GIT_REV := $(shell if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then r=$$(git rev-parse --short HEAD); git diff --quiet 2>/dev/null || r="$${r}-dirty"; echo "$$r"; else echo unknown; fi)
PROV_DEFS := -DTRIPI_GIT_REV='"$(GIT_REV)"' -DTRIPI_BUILD_CFLAGS='"$(CFLAGS)"'

QUANT_DEPS := csrc/tripi_quant.inc csrc/tripi_iq2_tables.inc
V4_SRCS    := csrc/tripi_runtime.c csrc/tripi_workspace.c csrc/tripi_sequence.c csrc/tripi_v4_model.c
V4_DEPS    := $(V4_SRCS) csrc/tripi_v4.h csrc/tripi_v4_internal.h \
              csrc/tripi_kv.h csrc/tripi_kv.inc csrc/tripi_attention.inc \
              csrc/tripi_moe.inc csrc/tripi_layers.inc csrc/tripi_mla.inc \
              csrc/tripi_spec.inc $(QUANT_DEPS)

LIBS := $(BUILD)/libtripi_cix.so \
        $(BUILD)/libtripi_v2.so \
        $(BUILD)/libtripi_v4.so \
        $(BUILD)/libtripi_npu.so \
        $(BUILD)/libtripi_recall.so \
        $(BUILD)/libtripi_vpu.so \
        $(BUILD)/libtripi_vision.so

PUREC_SRCS := csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_pack_cache.c csrc/tripi_planner.c csrc/tripi_tokenizer.c csrc/tripi_pld.c \
              csrc/tripi_json.c csrc/tripi_safetensors.c csrc/tripi_drafter.c csrc/tripi_dense27b.c csrc/tripi_gemma4.c csrc/tripi_mm.c csrc/tripi_engine_c.c
PUREC_HDRS := csrc/tripi_version.h csrc/tripi_gguf.h csrc/tripi_hash.h csrc/tripi_pack_cache.h csrc/tripi_planner.h csrc/tripi_tokenizer.h csrc/tripi_pld.h \
              csrc/tripi_json.h csrc/tripi_safetensors.h csrc/tripi_drafter.h csrc/tripi_dense27b.h csrc/tripi_gemma4.h csrc/tripi_mm.h csrc/tripi_engine_c.h csrc/tripi_npu.h csrc/tripi_v2.h

BINS := $(BUILD)/tripi-cli $(BUILD)/tripi-server $(BUILD)/tripi-index \
        $(BUILD)/tripi-pack-stream $(BUILD)/tripi-pack-npu $(BUILD)/tripi-build-tnpu \
        $(BUILD)/tripi-bench $(BUILD)/tripi-test

BENCHES := $(BUILD)/arch_bench \
           $(BUILD)/gpu_gemm_bench \
           $(BUILD)/gpu_tune_bench \
           $(BUILD)/gpu_head_bench \
           $(BUILD)/gpu_stream_worker \
           $(BUILD)/dmabuf_ct_probe

.PHONY: all clean check-version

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

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.spv: shaders/%.comp | $(BUILD)
	$(GLSLC) -fshader-stage=compute --target-env=vulkan1.3 $< -o $@

$(BUILD)/libtripi_cix.so: csrc/tripi_cix.c csrc/tripi_cix.h csrc/tripi_dflash2.inc csrc/tripi_gpu_v4.inc | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC csrc/tripi_cix.c -o $@ $(LDFLAGS)

$(BUILD)/libtripi_v2.so: csrc/tripi_v2.c csrc/tripi_v2.h csrc/tripi_stream.c csrc/tripi_stream.h $(QUANT_DEPS) csrc/tripi_qwen4.inc csrc/tripi_gptoss.inc csrc/tripi_moe_batch.inc | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC csrc/tripi_v2.c csrc/tripi_stream.c -o $@ -lm -pthread $(URING_LDFLAGS)

$(BUILD)/libtripi_v4.so: $(V4_DEPS) | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC $(V4_SRCS) -o $@ -lm -pthread

$(BUILD)/libtripi_recall.so: csrc/tripi_recall.c | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC csrc/tripi_recall.c -o $@ -ldl -lm -pthread

$(BUILD)/libtripi_vpu.so: csrc/tripi_vpu.c csrc/tripi_vpu.h | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC csrc/tripi_vpu.c -o $@ -lm

$(BUILD)/libtripi_vision.so: csrc/tripi_vision.c csrc/tripi_vision.h $(QUANT_DEPS) $(BUILD)/valhall_vis_bf16.spv $(BUILD)/valhall_vis_i8.spv | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC csrc/tripi_vision.c -o $@ $(LDFLAGS)

$(BUILD)/libtripi_npu.so: csrc/tripi_npu.c csrc/tripi_npu.h csrc/tripi_hash.c csrc/tripi_hash.h | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC csrc/tripi_npu.c csrc/tripi_hash.c -o $@ -lm -pthread

$(BUILD)/tripi-cli: csrc/tripi_cli.c $(PUREC_SRCS) $(PUREC_HDRS) $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) csrc/tripi_cli.c $(PUREC_SRCS) -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-server: csrc/tripi_server.c csrc/tripi_scheduler.c csrc/tripi_scheduler.h csrc/tripi_recall_plan.c csrc/tripi_recall_plan.h $(PUREC_SRCS) $(PUREC_HDRS) $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) csrc/tripi_server.c csrc/tripi_scheduler.c csrc/tripi_recall_plan.c $(PUREC_SRCS) -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-index: csrc/tripi_index.c csrc/tripi_recall_plan.c csrc/tripi_recall_plan.h csrc/tripi_gguf.c csrc/tripi_gguf.h csrc/tripi_hash.c csrc/tripi_hash.h csrc/tripi_json.c csrc/tripi_json.h csrc/tripi_tokenizer.c csrc/tripi_tokenizer.h csrc/tripi_pld.c csrc/tripi_pld.h csrc/tripi_version.h $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_recall.so | $(BUILD)
	$(CC) $(CFLAGS) csrc/tripi_index.c csrc/tripi_recall_plan.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c csrc/tripi_tokenizer.c csrc/tripi_pld.c -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -ldl -lm -pthread -o $@

$(BUILD)/tripi-pack-stream: csrc/tripi_pack_stream.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c csrc/tripi_gguf.h csrc/tripi_hash.h csrc/tripi_json.h csrc/tripi_stream.h $(BUILD)/libtripi_v2.so | $(BUILD)
	$(CC) $(CFLAGS) csrc/tripi_pack_stream.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -lm -pthread -o $@

$(BUILD)/tripi-pack-npu: csrc/tripi_pack_npu.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c csrc/tripi_gguf.h csrc/tripi_hash.h csrc/tripi_json.h csrc/tripi_v2.h csrc/tripi_version.h $(BUILD)/libtripi_v2.so | $(BUILD)
	$(CC) $(CFLAGS) csrc/tripi_pack_npu.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -lm -pthread -o $@

$(BUILD)/tripi-build-tnpu: csrc/tripi_build_tnpu.c csrc/tripi_v3_asm.c csrc/tripi_v3_asm.h csrc/tripi_g4_kernels.c csrc/tripi_g4_kernels.h csrc/tripi_gguf.c csrc/tripi_gguf.h csrc/tripi_hash.c csrc/tripi_hash.h csrc/tripi_json.c csrc/tripi_json.h csrc/tripi_npu.h csrc/tripi_version.h $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) csrc/tripi_build_tnpu.c csrc/tripi_v3_asm.c csrc/tripi_g4_kernels.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-bench: csrc/tripi_bench.c csrc/tripi_pmu.h csrc/tripi_recall_plan.c csrc/tripi_recall_plan.h $(PUREC_SRCS) $(PUREC_HDRS) $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_npu.so | $(BUILD)
	$(CC) $(CFLAGS) $(PROV_DEFS) csrc/tripi_bench.c csrc/tripi_recall_plan.c $(PUREC_SRCS) -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD)/tripi-test: csrc/tripi_test.c csrc/tripi_scheduler.c csrc/tripi_scheduler.h csrc/tripi_recall_plan.c csrc/tripi_recall_plan.h $(PUREC_SRCS) $(PUREC_HDRS) $(BUILD)/libtripi_v2.so $(BUILD)/libtripi_v4.so $(BUILD)/libtripi_npu.so $(BUILD)/libtripi_vpu.so | $(BUILD)
	$(CC) $(CFLAGS) csrc/tripi_test.c csrc/tripi_scheduler.c csrc/tripi_recall_plan.c $(PUREC_SRCS) -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -ltripi_v4 -ltripi_npu -ltripi_vpu -ldl -lm -pthread -o $@

.PHONY: test strict-test bench sanitize
TEST_ARGS := $(if $(FILTER),--filter $(FILTER),)
test: check-version $(BUILD)/tripi-test $(BUILD)/tripi-pack-npu $(BUILD)/tripi-build-tnpu $(LIBS) $(SPVS)
	./$(BUILD)/tripi-test $(TEST_ARGS)

strict-test: check-version $(BUILD)/tripi-test $(BUILD)/tripi-pack-npu $(BUILD)/tripi-build-tnpu $(LIBS) $(SPVS)
	./$(BUILD)/tripi-test --strict-board $(TEST_ARGS)

bench: check-version $(BUILD)/tripi-bench $(LIBS) $(SPVS)
	./$(BUILD)/tripi-bench

SAN_FLAGS := -std=gnu11 -O1 -g -mcpu=cortex-a720+fp16+bf16+i8mm+dotprod -fno-omit-frame-pointer -fsanitize=address,undefined -pthread -Wall -Wextra -Wno-unused-parameter $(URING_CFLAGS)
$(BUILD_SAN):
	mkdir -p $(BUILD_SAN)

$(BUILD_SAN)/libtripi_v2.so: csrc/tripi_v2.c csrc/tripi_v2.h csrc/tripi_stream.c csrc/tripi_stream.h $(QUANT_DEPS) csrc/tripi_qwen4.inc csrc/tripi_gptoss.inc csrc/tripi_moe_batch.inc | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) -shared -fPIC csrc/tripi_v2.c csrc/tripi_stream.c -o $@ -lm -pthread $(URING_LDFLAGS)

$(BUILD_SAN)/libtripi_v4.so: $(V4_DEPS) | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) -shared -fPIC $(V4_SRCS) -o $@ -lm -pthread

$(BUILD_SAN)/libtripi_npu.so: csrc/tripi_npu.c csrc/tripi_npu.h csrc/tripi_hash.c csrc/tripi_hash.h | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) -shared -fPIC csrc/tripi_npu.c csrc/tripi_hash.c -o $@ -lm -pthread

$(BUILD_SAN)/libtripi_vpu.so: csrc/tripi_vpu.c csrc/tripi_vpu.h | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) -shared -fPIC csrc/tripi_vpu.c -o $@ -lm

$(BUILD_SAN)/libtripi_recall.so: csrc/tripi_recall.c | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) -shared -fPIC csrc/tripi_recall.c -o $@ -ldl -lm -pthread

$(BUILD_SAN)/libtripi_cix.so: csrc/tripi_cix.c csrc/tripi_cix.h csrc/tripi_dflash2.inc csrc/tripi_gpu_v4.inc | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) -shared -fPIC csrc/tripi_cix.c -o $@ -lvulkan -lm -pthread

SAN_LIBS := $(BUILD_SAN)/libtripi_v2.so $(BUILD_SAN)/libtripi_v4.so $(BUILD_SAN)/libtripi_npu.so $(BUILD_SAN)/libtripi_vpu.so $(BUILD_SAN)/libtripi_recall.so $(BUILD_SAN)/libtripi_cix.so
$(BUILD_SAN)/tripi-test-san: csrc/tripi_test.c csrc/tripi_scheduler.c csrc/tripi_recall_plan.c $(PUREC_SRCS) $(PUREC_HDRS) $(SAN_LIBS) | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) csrc/tripi_test.c csrc/tripi_scheduler.c csrc/tripi_recall_plan.c $(PUREC_SRCS) -L$(BUILD_SAN) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -ltripi_v4 -ltripi_npu -ltripi_vpu -ldl -lm -pthread -o $@

$(BUILD_SAN)/tripi-pack-npu-san: csrc/tripi_pack_npu.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c csrc/tripi_gguf.h csrc/tripi_hash.h csrc/tripi_json.h csrc/tripi_v2.h csrc/tripi_version.h $(BUILD_SAN)/libtripi_v2.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) csrc/tripi_pack_npu.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c -L$(BUILD_SAN) -Wl,-rpath,'$$ORIGIN' -ltripi_v2 -lm -pthread -o $@

$(BUILD_SAN)/tripi-build-tnpu-san: csrc/tripi_build_tnpu.c csrc/tripi_v3_asm.c csrc/tripi_v3_asm.h csrc/tripi_g4_kernels.c csrc/tripi_g4_kernels.h csrc/tripi_gguf.c csrc/tripi_gguf.h csrc/tripi_hash.c csrc/tripi_hash.h csrc/tripi_json.c csrc/tripi_json.h csrc/tripi_npu.h csrc/tripi_version.h $(BUILD_SAN)/libtripi_npu.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) csrc/tripi_build_tnpu.c csrc/tripi_v3_asm.c csrc/tripi_g4_kernels.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c -L$(BUILD_SAN) -Wl,-rpath,'$$ORIGIN' -ltripi_npu -ldl -lm -pthread -o $@

SAN_ENV := ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
sanitize: check-version $(BUILD_SAN)/tripi-test-san $(BUILD_SAN)/tripi-pack-npu-san $(BUILD_SAN)/tripi-build-tnpu-san
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter json_parser_writer_fuzz
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter pld_l1_l2_sentinels
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter pld_concurrent_snapshots
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter v4_runtime_quant_tree
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter stream_crc32c_bounded
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter stream_f18_priority
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter phase7_sha256_hw
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter q3k_fast_slice_alignment
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter iq1m_fast_and_q2k_smmla
	$(SAN_ENV) TRIPI_TEST_CIX_LIB=./$(BUILD_SAN)/libtripi_cix.so ./$(BUILD_SAN)/tripi-test-san --filter w2_fused_topk_parity
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter gguf_tokenizer_utf8_chat
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter engine_safety_0a
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter planner_policy_mem_0c
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-test-san --filter phase5_serving_sched_b1
	$(SAN_ENV) TRIPI_TEST_PACK_BIN=./$(BUILD_SAN)/tripi-pack-npu-san TRIPI_TEST_BUILD_BIN=./$(BUILD_SAN)/tripi-build-tnpu-san ./$(BUILD_SAN)/tripi-test-san --filter npu_packers_2b2

$(BUILD)/arch_bench: csrc/arch_bench.c $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) csrc/arch_bench.c -o $@ $(LDFLAGS)

$(BUILD)/gpu_gemm_bench: csrc/gpu_gemm_bench.c $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) csrc/gpu_gemm_bench.c -o $@ $(LDFLAGS)

$(BUILD)/gpu_tune_bench: csrc/gpu_tune_bench.c $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) csrc/gpu_tune_bench.c -o $@ $(LDFLAGS)

$(BUILD)/gpu_head_bench: csrc/gpu_head_bench.c $(BUILD)/libtripi_cix.so $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) csrc/gpu_head_bench.c -L$(BUILD) -Wl,-rpath,'$$ORIGIN' -ltripi_cix -o $@ $(LDFLAGS)

$(BUILD)/gpu_stream_worker: csrc/gpu_stream_worker.c $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) csrc/gpu_stream_worker.c -o $@ $(LDFLAGS)

$(BUILD)/dmabuf_ct_probe: csrc/dmabuf_ct_probe.c $(SPVS) | $(BUILD)
	$(CC) $(CFLAGS) csrc/dmabuf_ct_probe.c -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD) $(BUILD_SAN)
