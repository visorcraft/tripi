# mk/sanitize.mk - ARM64 / CIX P1 board ASan + UBSan build graph and test suite.
#
# Included by the root Makefile. Mirrors the release DSO compilation flags
# (-DTRIPI_QUANT_USE_COMMON in $(SAN_PIC)/%.o and tripi_quant_common.o in
# libtripi_vision.so) so sanitizer builds stay strictly in parity with release.

.PHONY: sanitize

$(SAN_OBJ)/%.o: csrc/%.c $(SANFLAGS_STAMP) | $(SAN_OBJ)
	$(CC_CMD) $(SAN_FLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(SAN_PIC)/%.o: csrc/%.c $(SANPIC_STAMP) | $(SAN_PIC)
	$(CC_CMD) $(SAN_FLAGS) $(PIC_CFLAGS) -DTRIPI_QUANT_USE_COMMON -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(SAN_ENG)/%.o: csrc/%.c $(SANFLAGS_STAMP) | $(SAN_ENG)
	$(CC_CMD) $(SAN_FLAGS) -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(SAN_TEST_OBJ)/%.o: tests/%.c $(SANFLAGS_STAMP) | $(SAN_TEST_OBJ)
	$(CC_CMD) $(SAN_FLAGS) -Icsrc -Itests -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(BUILD_SAN)/libtripi_%.so: $(BUILD_SAN)/libtripi_%.so.$(SOVERSION)
	ln -sf $(notdir $<) $@

$(BUILD_SAN)/libtripi_v2.so.$(SOVERSION): $(V2_SAN_OBJS) $(SAN_PIC)/tripi_stream.o $(SAN_PIC)/tripi_stream_policy.o csrc/exports/libtripi_v2.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_v2.map,$(V2_SAN_OBJS) $(SAN_PIC)/tripi_stream.o $(SAN_PIC)/tripi_stream_policy.o,-lm -pthread $(URING_LDFLAGS))

$(BUILD_SAN)/libtripi_v4.so.$(SOVERSION): $(V4_SAN_OBJS) csrc/exports/libtripi_v4.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_v4.map,$(V4_SAN_OBJS),-lm -pthread $(URING_LDFLAGS))

$(BUILD_SAN)/libtripi_npu.so.$(SOVERSION): $(SAN_PIC)/tripi_npu.o $(SAN_PIC)/tripi_npu_core.o $(SAN_PIC)/tripi_hash.o csrc/exports/libtripi_npu.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_npu.map,$(SAN_PIC)/tripi_npu.o $(SAN_PIC)/tripi_npu_core.o $(SAN_PIC)/tripi_hash.o,-lm -pthread)

$(BUILD_SAN)/libtripi_vpu.so.$(SOVERSION): $(SAN_PIC)/tripi_vpu.o csrc/exports/libtripi_vpu.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_vpu.map,$(SAN_PIC)/tripi_vpu.o,-lm)

$(BUILD_SAN)/libtripi_recall.so.$(SOVERSION): $(SAN_PIC)/tripi_recall.o csrc/exports/libtripi_recall.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_recall.map,$(SAN_PIC)/tripi_recall.o,-ldl -lm -pthread)

$(BUILD_SAN)/libtripi_cix.so.$(SOVERSION): $(SAN_PIC)/tripi_cix.o $(SAN_PIC)/tripi_vk_common.o $(SAN_PIC)/tripi_executor.o csrc/exports/libtripi_cix.map | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_cix.map,$(SAN_PIC)/tripi_cix.o $(SAN_PIC)/tripi_vk_common.o $(SAN_PIC)/tripi_executor.o,-lvulkan -ldl -lm -pthread)

$(BUILD_SAN)/libtripi_vision.so.$(SOVERSION): $(SAN_PIC)/tripi_vision.o $(SAN_PIC)/tripi_quant_common.o $(SAN_PIC)/tripi_executor.o $(SAN_PIC)/tripi_vk_common.o csrc/exports/libtripi_vision.map $(BUILD)/valhall_vis_bf16.spv $(BUILD)/valhall_vis_i8.spv | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_vision.map,$(SAN_PIC)/tripi_vision.o $(SAN_PIC)/tripi_quant_common.o $(SAN_PIC)/tripi_executor.o $(SAN_PIC)/tripi_vk_common.o,-lvulkan -ldl -lm -pthread)

$(BUILD_SAN)/libtripi_runtime_int.so.$(SOVERSION): $(RUNTIME_INT_SAN_OBJS) csrc/exports/libtripi_runtime_int.map $(BUILD_SAN)/libtripi_v2.so $(BUILD_SAN)/libtripi_npu.so | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_runtime_int.map,$(RUNTIME_INT_SAN_OBJS),-L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_v2 -ltripi_npu -ldl -lm -pthread)

$(BUILD_SAN)/libtripi_engine.so.$(SOVERSION): $(ENGINE_SAN_OBJS) csrc/exports/libtripi_engine.map $(BUILD_SAN)/libtripi_runtime_int.so | $(BUILD_SAN)
	$(call LINK_SHLIB,$(SAN_FLAGS),csrc/exports/libtripi_engine.map,$(ENGINE_SAN_OBJS),-L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_runtime_int)

SAN_LIBS := $(BUILD_SAN)/libtripi_v2.so $(BUILD_SAN)/libtripi_v4.so $(BUILD_SAN)/libtripi_npu.so \
            $(BUILD_SAN)/libtripi_vpu.so $(BUILD_SAN)/libtripi_recall.so $(BUILD_SAN)/libtripi_cix.so \
            $(BUILD_SAN)/libtripi_vision.so $(BUILD_SAN)/libtripi_runtime_int.so $(BUILD_SAN)/libtripi_engine.so

$(BUILD_SAN)/tripi-test-san: $(SAN_OBJ)/tripi_test.o $(TEST_SAN_OBJS) $(SAN_OBJ)/tripi_scheduler.o $(SAN_OBJ)/tripi_recall_plan.o $(SAN_OBJ)/tripi_prefix_index.o $(SAN_LIBS) | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_test.o $(TEST_SAN_OBJS) $(SAN_OBJ)/tripi_scheduler.o $(SAN_OBJ)/tripi_recall_plan.o $(SAN_OBJ)/tripi_prefix_index.o -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_engine -ltripi_runtime_int -ltripi_v2 -ltripi_v4 -ltripi_npu -ltripi_vpu -ldl -lm -pthread -o $@

$(BUILD_SAN)/tripi-abi-test-san: $(SAN_TEST_OBJ)/test_abi_client.o $(BUILD_SAN)/libtripi_engine.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_TEST_OBJ)/test_abi_client.o -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_engine -o $@

$(BUILD_SAN)/tripi-pack-stream-san: $(SAN_OBJ)/tripi_pack_stream.o $(SAN_OBJ)/tripi_io.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(BUILD_SAN)/libtripi_v2.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_pack_stream.o $(SAN_OBJ)/tripi_io.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_v2 -lm -pthread -o $@

$(BUILD_SAN)/tripi-pack-npu-san: $(SAN_OBJ)/tripi_pack_npu.o $(SAN_OBJ)/tripi_io.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_safetensors.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(BUILD_SAN)/libtripi_v2.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_pack_npu.o $(SAN_OBJ)/tripi_io.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_safetensors.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_v2 -lm -pthread -o $@

$(BUILD_SAN)/tripi-build-tnpu-san: $(SAN_OBJ)/tripi_build_tnpu.o $(SAN_OBJ)/tripi_v3_asm.o $(SAN_OBJ)/tripi_g4_kernels.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(BUILD_SAN)/libtripi_npu.so | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_build_tnpu.o $(SAN_OBJ)/tripi_v3_asm.o $(SAN_OBJ)/tripi_g4_kernels.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o -L$(BUILD_SAN) $(RPATH_FLAGS) -ltripi_npu -ldl -lm -pthread -o $@

$(BUILD_SAN)/tripi-quantize-san: $(SAN_OBJ)/tripi_quantize_tool.o $(SAN_OBJ)/tripi_hf_convert.o $(SAN_OBJ)/tripi_safetensors.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(SAN_OBJ)/tripi_io.o | $(BUILD_SAN)
	$(CC) $(SAN_FLAGS) $(SAN_OBJ)/tripi_quantize_tool.o $(SAN_OBJ)/tripi_hf_convert.o $(SAN_OBJ)/tripi_safetensors.o $(SAN_OBJ)/tripi_gguf.o $(SAN_OBJ)/tripi_hash.o $(SAN_OBJ)/tripi_json.o $(SAN_OBJ)/tripi_io.o -lm -o $@

SAN_ENV := ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
sanitize: check-version $(SPVS) $(BUILD_SAN)/tripi-abi-test-san $(BUILD_SAN)/tripi-test-san $(BUILD_SAN)/tripi-pack-stream-san $(BUILD_SAN)/tripi-pack-npu-san $(BUILD_SAN)/tripi-build-tnpu-san
	$(SAN_ENV) ./$(BUILD_SAN)/tripi-abi-test-san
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
