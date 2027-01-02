# mk/host_tests.mk - Portable host-native ASan/UBSan/LSan/TSan unit test targets.
#
# Included by the root Makefile. Every C host test compiles and executes inside a
# unique mktemp directory under $(BUILD)/host-tests/<target>.XXXXXX with an EXIT
# cleanup trap so concurrent `make -j` invocations never collide on shared /tmp
# paths or leave stale binaries behind on failure.

HOST_TEST_DIR           := $(BUILD)/host-tests
HOST_TEST_CFLAGS        := -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter -fno-omit-frame-pointer -Icsrc
HOST_TEST_STRICT_CFLAGS := -std=gnu11 -O1 -g -Wall -Wextra -Werror -fno-omit-frame-pointer -Icsrc
HOST_TEST_O2_CFLAGS     := -std=gnu11 -O2 -Wall -Wextra -Werror -Icsrc
HOST_TEST_ASAN_ENV      := ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1"
HOST_TEST_TSAN_ENV      := TSAN_OPTIONS="halt_on_error=1"
HOST_TEST_REQ_WRAP      := -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free

define RUN_HOST_ASAN
	@set -eu; \
	mkdir -p "$(HOST_TEST_DIR)"; \
	d=$$(mktemp -d "$(HOST_TEST_DIR)/$@.XXXXXX"); \
	trap 'rm -rf "$$d"' EXIT; \
	$(CC) $(1) -fsanitize=address,undefined $(2) -o "$$d/bin_asan"; \
	$(HOST_TEST_ASAN_ENV) "$$d/bin_asan" $(3)
endef

define RUN_HOST_ASAN_TSAN
	@set -eu; \
	mkdir -p "$(HOST_TEST_DIR)"; \
	d=$$(mktemp -d "$(HOST_TEST_DIR)/$@.XXXXXX"); \
	trap 'rm -rf "$$d"' EXIT; \
	$(CC) $(1) -fsanitize=address,undefined $(2) -o "$$d/bin_asan"; \
	$(HOST_TEST_ASAN_ENV) "$$d/bin_asan" $(3); \
	$(CC) $(1) -fsanitize=thread $(2) -o "$$d/bin_tsan"; \
	$(HOST_TEST_TSAN_ENV) "$$d/bin_tsan" $(3)
endef

.PHONY: test-mkkv-unit test-sched-unit test-registry-unit test-abi-smoke \
        test-multi-instance test-npu-core-unit test-r8-unit test-tnpu-small-m \
        test-ollama-unit test-wire-models test-stream-policy-unit test-spec-econ-unit \
        test-placement-unit test-spec-moe-mask-unit test-kv-hadamard-unit test-kv-compact-unit \
        test-recall-pack-unit test-moe-prune-unit test-gauntlet-unit test-recall-mcp-unit \
        test-lfm3-vl-unit test-minicpmv47-unit test-abi-compat test-sampler-golden test-api-transcript-goldens \
        test-eval-harness-unit test-fuzz-corpus test-strict-cfg-unit test-safetensors-portable-unit \
        test-python-abi-unit test-req-opts-unit test-http-framing-unit test-model-catalog-unit \
        test-hf-quantize-unit test-prompt-unit test-auth-unit test-metrics-unit \
        test-server-lifecycle-unit test-head-select-unit test-model-leases-unit test-spec-prefill-unit \
        test-recall-arbiter-unit test-sampler-controls-unit test-sched-fairness-unit test-embed-static-unit \
        test-recall-isolation-unit test-prefix-index-unit test-packaging-unit test-server-models-unit \
        test-grammar-unit test-sampler-ext-unit test-episodic-archive-unit test-mkkv-route-unit \
        test-jinja-unit test-server-admin-unit test-gen-compat-unit test-upload-unit \
        test-tls-unit test-responses-unit test-anthropic-gemini-unit test-fim-ctx-unit \
        test-lora-registry-unit test-embed-contextual-unit test-bert-encoder-unit test-container-unit \
        test-kv-batch-unit test-ollama-hub-unit test-kv-page-unit test-rerank-migrate-unit \
        test-artifacts-fetch-unit test-fanout-unit test-image-edits-unit test-pdf-webui-unit \
        test-deploy-validation-unit test-perf-spec-train-unit test-distributed-unit test-audio-video-unit \
        test-whisper-kokoro-unit test-wan21-unit \
        test-cascade-hybrid-unit test-qwen4-hybrid-unit test-hybridstate-route-unit test-cascade-server-renderer \
        test-v4-families-unit test-server-e2e-unit test-mm-mhsp-v3-unit

test-mkkv-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_STRICT_CFLAGS),csrc/tripi_mkkv.c csrc/tripi_mkkv_cache.c csrc/tripi_hash.c csrc/tripi_pld.c tests/host/test_mkkv_unit.c -lm -pthread,)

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

test-tnpu-small-m:
	$(call RUN_HOST_ASAN,$(HOST_TEST_O2_CFLAGS),tests/host/test_tnpu_small_m.c -lm,)

test-ollama-unit:
	bash tests/host/run_ollama_unit.sh

test-wire-models:
	bash tests/host/run_wire_models.sh

test-stream-policy-unit:
	bash tests/host/run_stream_policy_unit.sh

test-spec-econ-unit:
	bash tests/host/run_spec_econ_unit.sh

test-placement-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_O2_CFLAGS),tests/host/test_placement_unit.c csrc/tripi_placement.c csrc/tripi_planner.c -lm,)

test-spec-moe-mask-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_O2_CFLAGS),tests/host/test_spec_moe_mask_unit.c -lm,)

test-kv-hadamard-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_kv_hadamard_unit.c csrc/tripi_kv_hadamard.c -lm,)

test-kv-compact-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_kv_compact_unit.c -lm,)

test-recall-pack-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS) -rdynamic,tests/host/test_recall_pack_unit.c csrc/tripi_recall_plan.c csrc/tripi_recall.c -lm -ldl -lpthread,)

test-moe-prune-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_O2_CFLAGS),tests/host/test_moe_prune_unit.c -lm,)

test-gauntlet-unit:
	bash tests/host/test_gauntlet_unit.sh

test-recall-mcp-unit:
	bash tests/host/test_recall_mcp_unit.sh

test-lfm3-vl-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_STRICT_CFLAGS),tests/host/test_lfm3_vl_unit.c csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_gguf.c csrc/tripi_json.c csrc/tripi_tokenizer.c csrc/tripi_png.c csrc/tripi_hash.c -lm -ldl -lpthread,)

test-minicpmv47-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_STRICT_CFLAGS),tests/host/test_minicpmv47_unit.c csrc/tripi_mm.c csrc/tripi_gguf.c csrc/tripi_json.c csrc/tripi_tokenizer.c csrc/tripi_png.c csrc/tripi_hash.c csrc/tripi_npu.c csrc/tripi_npu_core.c -lm -ldl -lpthread,)

test-abi-compat:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_abi_compat.c csrc/tripi_engine_abi.c csrc/tripi_req_opts.c csrc/tripi_config.c csrc/tripi_sampler.c csrc/tripi_hash.c -lm,)

test-sampler-golden:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_sampler_golden.c csrc/tripi_sampler.c -lm,tests/host/fixtures/sampler_goldens_v1.dat)

test-api-transcript-goldens:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_api_transcript_goldens.c csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_tokenizer.c csrc/tripi_stop_match.c csrc/tripi_tools.c csrc/tripi_server_http.c csrc/tripi_ollama.c -pthread -lm,tests/host/fixtures/api_transcripts)

test-eval-harness-unit:
	bash tests/host/test_eval_harness_unit.sh

test-fuzz-corpus:
	bash tests/fuzz/run_fuzz_corpus.sh

test-strict-cfg-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_strict_cfg_unit.c csrc/tripi_strict_cfg.c csrc/tripi_json.c -lm,)

test-safetensors-portable-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS) -DTRIPI_DETECT_STANDALONE,tests/host/test_safetensors_portable_unit.c csrc/tripi_safetensors.c csrc/tripi_lora.c csrc/tripi_detect.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c -lm -pthread,)

test-python-abi-unit:
	bash tests/host/test_python_abi_unit.sh

test-req-opts-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_req_opts_unit.c csrc/tripi_req_opts.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_scheduler.c csrc/tripi_generate.c csrc/tripi_sampler.c csrc/tripi_stop_match.c csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c $(HOST_TEST_REQ_WRAP) -lm -pthread,)

test-http-framing-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_http_framing_unit.c csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_tools.c -pthread -lm,)

test-model-catalog-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_model_catalog_unit.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_json.c -lm -pthread,)

test-hf-quantize-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_hf_quantize_unit.c csrc/tripi_hf_convert.c csrc/tripi_safetensors.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c csrc/tripi_io.c csrc/tripi_tokenizer.c -lm,)

test-prompt-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_prompt_unit.c csrc/tripi_prompt.c csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c -lm -ldl -pthread,)

test-auth-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_auth_unit.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c -pthread -lm,)

test-metrics-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_metrics_unit.c csrc/tripi_metrics.c csrc/tripi_json.c -pthread -lm,)

test-server-lifecycle-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_server_lifecycle_unit.c csrc/tripi_server_lifecycle.c csrc/tripi_server_http.c csrc/tripi_ollama.c csrc/tripi_scheduler.c csrc/tripi_generate.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_sampler.c csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_json.c csrc/tripi_tools.c -lm -pthread,)

test-head-select-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS) -Wno-unused-function,tests/host/test_head_select_unit.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_req_opts.c csrc/tripi_engine_c.c csrc/tripi_generate.c csrc/tripi_scheduler.c csrc/tripi_sampler.c csrc/tripi_stop_match.c csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_registry.c -ldl -lm -pthread,)

test-model-leases-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_model_leases_unit.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_json.c -lm -pthread,)

test-spec-prefill-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_spec_prefill_unit.c csrc/tripi_spec_prefill.c csrc/tripi_hash.c -lm,)

test-recall-arbiter-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_recall_arbiter_unit.c csrc/tripi_recall_arbiter.c csrc/tripi_recall_plan.c csrc/tripi_metrics.c csrc/tripi_json.c csrc/tripi_hash.c -ldl -pthread -lm,)

test-sampler-controls-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS) -Wno-unused-function,tests/host/test_sampler_controls_unit.c csrc/tripi_sampler.c csrc/tripi_req_opts.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_engine_c.c csrc/tripi_generate.c csrc/tripi_stop_match.c csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_registry.c -ldl -lm -pthread,tests/host/fixtures/sampler_goldens_v1.dat)

test-sched-fairness-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_sched_fairness_unit.c csrc/tripi_scheduler.c csrc/tripi_req_opts.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_generate.c csrc/tripi_sampler.c csrc/tripi_stop_match.c csrc/tripi_config.c csrc/tripi_hash.c csrc/tripi_pld.c -lm -pthread,)

test-embed-static-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_embed_static_unit.c csrc/tripi_embed_static.c csrc/tripi_recall_plan.c csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c -ldl -lm -pthread,)

test-recall-isolation-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS) -rdynamic,tests/host/test_recall_isolation_unit.c csrc/tripi_recall_plan.c csrc/tripi_recall.c csrc/tripi_pld.c csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_hash.c -ldl -lm -pthread,)

test-prefix-index-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_prefix_index_unit.c csrc/tripi_prefix_index.c csrc/tripi_req_opts.c csrc/tripi_hash.c -lm -pthread,)

test-packaging-unit:
	bash tests/host/test_packaging_unit.sh

test-server-models-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_server_models_unit.c csrc/tripi_server_models.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_embed_static.c csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c csrc/tripi_server_http.c csrc/tripi_server_lifecycle.c csrc/tripi_ollama.c csrc/tripi_metrics.c csrc/tripi_scheduler.c csrc/tripi_generate.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_sampler.c csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_json.c csrc/tripi_tools.c -lm -pthread,)

test-grammar-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_grammar_unit.c csrc/tripi_grammar.c csrc/tripi_json.c csrc/tripi_tools.c csrc/tripi_sampler.c csrc/tripi_req_opts.c csrc/tripi_hash.c -lm -pthread,)

test-sampler-ext-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_sampler_ext_unit.c csrc/tripi_sampler_ext.c csrc/tripi_sampler.c -lm,)

test-episodic-archive-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS) -rdynamic,tests/host/test_episodic_archive_unit.c csrc/tripi_episodic_archive.c csrc/tripi_recall_plan.c csrc/tripi_recall.c csrc/tripi_pld.c csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c -ldl -lm -pthread,)

test-mkkv-route-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_mkkv_route_unit.c csrc/tripi_mkkv_route.c csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c csrc/tripi_hash.c -lm -pthread,)

test-jinja-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_jinja_unit.c csrc/tripi_jinja.c csrc/tripi_json.c csrc/tripi_hash.c -lm,tests/host/fixtures/jinja)

test-server-admin-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_server_admin_unit.c csrc/tripi_server_admin.c csrc/tripi_auth.c csrc/tripi_server_models.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_embed_static.c csrc/tripi_mkkv_cache.c csrc/tripi_mkkv.c csrc/tripi_server_http.c csrc/tripi_server_lifecycle.c csrc/tripi_ollama.c csrc/tripi_metrics.c csrc/tripi_scheduler.c csrc/tripi_generate.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_sampler.c csrc/tripi_stop_match.c csrc/tripi_req_opts.c csrc/tripi_config.c csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_pld.c csrc/tripi_json.c csrc/tripi_tools.c -lm -pthread,)

test-gen-compat-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS) -Wno-unused-function,tests/host/test_gen_compat_unit.c csrc/tripi_gen_compat.c csrc/tripi_generate.c csrc/tripi_engine_c.c csrc/tripi_scheduler.c csrc/tripi_sampler.c csrc/tripi_sampler_ext.c csrc/tripi_grammar.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_req_opts.c csrc/tripi_prompt.c csrc/tripi_jinja.c csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c csrc/tripi_strict_cfg.c csrc/tripi_metrics.c csrc/tripi_stop_match.c csrc/tripi_config.c csrc/tripi_pld.c csrc/tripi_registry.c csrc/tripi_json.c csrc/tripi_hash.c -ldl -lm -pthread,)

test-upload-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_upload_unit.c csrc/tripi_upload.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-tls-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_tls_unit.c csrc/tripi_tls.c csrc/tripi_hash.c -ldl -lm -pthread,)

test-responses-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_responses_unit.c csrc/tripi_responses.c csrc/tripi_response_store.c csrc/tripi_server_http.c csrc/tripi_prompt.c csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c -lm -ldl -pthread,)

test-anthropic-gemini-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_anthropic_gemini_unit.c csrc/tripi_anthropic.c csrc/tripi_gemini.c csrc/tripi_prompt.c csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c csrc/tripi_auth.c csrc/tripi_server_http.c -lm -ldl -pthread,)

test-fim-ctx-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_fim_ctx_unit.c csrc/tripi_fim_ctx.c csrc/tripi_tokenizer.c csrc/tripi_gguf.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-lora-registry-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_lora_registry_unit.c csrc/tripi_lora_registry.c csrc/tripi_req_opts.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c -lm -pthread,)

test-embed-contextual-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_embed_contextual_unit.c csrc/tripi_embed.c csrc/tripi_embed_static.c csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-bert-encoder-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_bert_encoder_unit.c csrc/tripi_bert_enc.c csrc/tripi_embed.c csrc/tripi_embed_static.c csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-container-unit:
	bash tests/host/test_container_unit.sh

test-kv-batch-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_kv_batch_unit.c csrc/tripi_kv_profile.c csrc/tripi_batch_backends.c csrc/tripi_stream_policy.c csrc/tripi_hash.c -lm -pthread,)

test-ollama-hub-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_ollama_hub_unit.c csrc/tripi_ollama_hub.c csrc/tripi_upload.c csrc/tripi_model_manager.c csrc/tripi_lora_registry.c csrc/tripi_req_opts.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c -lm -pthread,)

test-kv-page-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_kv_page_unit.c csrc/tripi_kv_page.c -lm,)

test-rerank-migrate-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_rerank_migrate_unit.c csrc/tripi_embed_batch.c csrc/tripi_rerank.c csrc/tripi_recall_migrate.c csrc/tripi_embed.c csrc/tripi_embed_static.c csrc/tripi_bert_enc.c csrc/tripi_model_manager.c csrc/tripi_strict_cfg.c csrc/tripi_device_lease.c csrc/tripi_gguf.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-artifacts-fetch-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_artifacts_fetch_unit.c csrc/tripi_artifacts.c csrc/tripi_media_fetch.c csrc/tripi_upload.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-fanout-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_fanout_unit.c csrc/tripi_fanout.c csrc/tripi_scheduler.c csrc/tripi_prefix_index.c csrc/tripi_sampler.c csrc/tripi_sampler_ext.c csrc/tripi_grammar.c csrc/tripi_req_opts.c csrc/tripi_head_select.c csrc/tripi_spec_prefill.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_gen_compat.c csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_stop_match.c csrc/tripi_pld.c -lm -pthread,)

test-image-edits-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_image_edits_unit.c csrc/tripi_image_edit.c csrc/tripi_artifacts.c csrc/tripi_upload.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_png.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-pdf-webui-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_pdf_webui_unit.c csrc/tripi_pdf.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-deploy-validation-unit:
	bash tests/host/test_deploy_validation_unit.sh

test-perf-spec-train-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_perf_spec_train_unit.c csrc/tripi_lora_train.c csrc/tripi_spec_study.c csrc/tripi_spec_prefill.c csrc/tripi_lora.c csrc/tripi_safetensors.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_json.c csrc/tripi_tokenizer.c csrc/tripi_executor.c -lm -pthread,)

test-distributed-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_distributed_unit.c csrc/tripi_ckpt_transfer.c csrc/tripi_kv_profile.c csrc/tripi_hash.c csrc/tripi_json.c -lm -pthread,)
	PYTHONDONTWRITEBYTECODE=1 python3 tests/host/test_replica_router_unit.py

test-audio-video-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_audio_video_unit.c csrc/tripi_audio.c csrc/tripi_video_gen.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread,)

test-whisper-kokoro-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_whisper_kokoro_unit.c csrc/tripi_audio.c csrc/tripi_whisper.c csrc/tripi_kokoro.c csrc/tripi_server_routes_audio.c csrc/tripi_server_http.c csrc/tripi_safetensors.c csrc/tripi_gguf.c csrc/tripi_executor.c csrc/tripi_json.c csrc/tripi_tools.c csrc/tripi_hash.c -lm -pthread,)

test-wan21-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_wan21_unit.c csrc/tripi_wan21.c csrc/tripi_wan21_vae.c csrc/tripi_video_gen.c csrc/tripi_server_routes_video.c csrc/tripi_anima_text.c csrc/tripi_safetensors.c csrc/tripi_executor.c csrc/tripi_png.c csrc/tripi_artifacts.c csrc/tripi_upload.c csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_tools.c csrc/tripi_hash.c -lm -pthread,)

test-cascade-hybrid-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_cascade_hybrid_unit.c csrc/tripi_nemotron_h.c csrc/tripi_executor.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_hybrid_cache.c -lm -pthread,)

test-qwen4-hybrid-unit:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_qwen4_hybrid_unit.c csrc/tripi_qwen4_mhsp.c csrc/tripi_hybrid_cache.c csrc/tripi_hash.c -lm -pthread,)

test-hybridstate-route-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_hybridstate_route_unit.c csrc/tripi_hybrid_cache.c csrc/tripi_batch_backends.c csrc/tripi_hash.c csrc/tripi_stream_policy.c csrc/tripi_server_http.c csrc/tripi_json.c csrc/tripi_tools.c -lm -pthread,)

test-cascade-server-renderer:
	$(call RUN_HOST_ASAN,$(HOST_TEST_CFLAGS),tests/host/test_cascade_server_renderer.c csrc/tripi_prompt.c csrc/tripi_tools.c csrc/tripi_tokenizer.c csrc/tripi_json.c csrc/tripi_gguf.c csrc/tripi_hash.c csrc/tripi_mm.c csrc/tripi_backend_bind.c csrc/tripi_recall_plan.c csrc/tripi_pld.c csrc/tripi_req_opts.c csrc/tripi_strict_cfg.c csrc/tripi_hybrid_cache.c -lm -ldl -pthread,)

test-v4-families-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_v4_families_unit.c csrc/tripi_runtime.c csrc/tripi_workspace.c csrc/tripi_v4_pack.c csrc/tripi_v4_attn.c csrc/tripi_v4_dense.c csrc/tripi_v4_gdn.c csrc/tripi_v4_moe.c csrc/tripi_v4_spec.c csrc/tripi_v4_qwen4.c csrc/tripi_v4_gptoss.c csrc/tripi_kv_page.c csrc/tripi_kv_hadamard.c csrc/tripi_qwen4_mhsp.c csrc/tripi_hybrid_cache.c csrc/tripi_stream.c csrc/tripi_stream_policy.c csrc/tripi_hash.c csrc/tripi_arena.c csrc/tripi_executor.c csrc/tripi_mkkv.c -lm -pthread,)

test-server-e2e-unit:
	bash tests/host/run_server_e2e_unit.sh

test-mm-mhsp-v3-unit:
	$(call RUN_HOST_ASAN_TSAN,$(HOST_TEST_CFLAGS),tests/host/test_mm_mhsp_v3_unit.c csrc/tripi_mm.c csrc/tripi_gguf.c csrc/tripi_json.c csrc/tripi_tokenizer.c csrc/tripi_png.c csrc/tripi_runtime.c csrc/tripi_workspace.c csrc/tripi_v4_pack.c csrc/tripi_v4_attn.c csrc/tripi_v4_gdn.c csrc/tripi_v4_moe.c csrc/tripi_v4_spec.c csrc/tripi_kv_page.c csrc/tripi_kv_hadamard.c csrc/tripi_qwen4_mhsp.c csrc/tripi_hybrid_cache.c csrc/tripi_stream.c csrc/tripi_stream_policy.c csrc/tripi_hash.c csrc/tripi_arena.c csrc/tripi_executor.c csrc/tripi_mkkv.c -lm -ldl -pthread,)
