/*
 * test_harness.h - Private shared harness, fixtures, and case declarations for tripi-test.
 *
 * Counters (g_pass, g_fail, g_skip) and g_strict_board live in csrc/tripi_test.c.
 */
#ifndef TRIPI_TEST_HARNESS_H
#define TRIPI_TEST_HARNESS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/types.h>

extern int   g_skip;
extern bool  g_strict_board;
extern bool  g_board_unsafe;
extern pid_t g_board_unsafe_pid;

#define EXPECT(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return -1; \
    } \
} while (0)

/* Shared fixture helpers defined in csrc/tripi_test.c */
bool        path_is_file(const char *p);
bool        path_is_dir(const char *p);
const char *test_resolve_bin(const char *name, char *buf, size_t cap);
void        resolve_models_root(char *out, size_t cap);
int         run_argv_wait(const char *const argv[], const char *stderr_path);
int         run_argv_ok(const char *const argv[], const char *stderr_path);
bool        file_contains_str(const char *path, const char *needle);

/* Safe teardown for potentially GPU-active server subprocesses (never SIGKILL):
 *   SIGTERM -> bounded term_grace_ms wait -> SIGINT -> bounded int_grace_ms wait.
 * On hang: reports live PID, sets g_board_unsafe = true / g_board_unsafe_pid = pid
 * so tripi-test stops dependent hardware tests, leaves process running, returns -1.
 * Returns 0 on clean exit (exit status 0), 1 on non-zero/signaled exit, -1 on hang/error. */
int         test_stop_server_safe(pid_t pid, const char *label,
                                  int term_grace_ms, int int_grace_ms,
                                  int *out_wstatus, double *out_elapsed_ms);

/* Test cases in tests/ */
int test_json(void);
int test_pld(void);
int test_pld_concurrent_snapshots(void);
int test_spec_econ(void);
int test_registry_conformance(void);
int test_gguf_and_tokenizer(void);
int test_phase7_sha256_hw(void);
int test_f29_abi_visibility_paths(void);
int test_v4_runtime(void);
int test_q3k_fast_slice_alignment(void);
int test_iq1m_fast_and_q2k_smmla(void);
int test_f22_gqa_m1_flashdecoding(void);
int test_w2_fused_topk_parity(void);
int test_loopres_router_and_state(void);
int test_six_models_architectures(void);
int test_bfmmla_4rows_m8(void);
int test_stream_crc(void);
int test_stream_f18_priority(void);
int test_io_atomic_write(void);
int test_stream_pack_publication(void);
int test_inference_determinism(void);
int test_engine_safety_0a(void);
int test_planner_policy_mem_0c(void);
int test_silicon_opts_0d(void);
int test_spec_parity_sampler_1a(void);
int test_drafter_solospec_1b(void);
int test_stop_matching_char_2(void);
int test_spec_emit_contract_3(void);
int test_sampler_isolation_3(void);
int test_tnpu0001_validation_0a2(void);
int test_npu_q4m_packer(void);
int test_tnpu0002_dense27b_2a(void);
int test_tnpu0003_gemma4_2a(void);
int test_dense27b_hetero_3(void);
int test_gemma4_hetero_4(void);
int test_npu_packers_2b2(void);
int test_strict_board_matrix_7(void);
int test_mm_vision_vpu_5(void);
int test_recall_mongreldb(void);
int test_recall_linear_concurrent_f3(void);
int test_recall_affinity_policy(void);
int test_scheduler_sse_recall_6(void);
int test_phase5_serving_sched_b1(void);
int test_http_sse_server(void);
/* refactor: smol-engine */
int test_smol_engine_api_and_kv(void);
int test_smol_engine_batched_ckpt(void);
/* refactor: smol-serve */
int test_smol_serve_template_and_tools(void);
int test_smol_serve_tool_parse_and_stream(void);
int test_qwen_json_tool_parse(void);
int test_qwen_json_tool_stream(void);
int test_qwen4_tool_render(void);
int test_chatml_json_tool_render(void);
int test_qwen_tool_route(void);
int test_qwen4exp_chat_template_detect(void);
int test_tool_call_id_order(void);
int test_tool_choice_required(void);
int test_json_schema_subset(void);
int test_openai_usage_object(void);
int test_openai_error_object(void);
int test_smol_serve_sched_multiturn(void);
/* pixelLM-10M core */
int test_pixel_core_unit(void);
int test_pixel_core_board(void);
/* pixelLM-10M integration */
int test_pixel_wire_tokenizer_and_utf8(void);
int test_pixel_wire_engine_and_limits(void);
/* muse-glimmer 1.5 serving & tools */
int test_glimmer_inkling2_tokenizer(void);
int test_glimmer_chat_template(void);
int test_glimmer_atem_parse_and_stream(void);
/* Muse-Glimmer-1.5 core */
int test_glimmer_math_parity(void);
int test_glimmer_mkkv_continue_reset(void);
int test_glimmer_vision_parity(void);
int test_lfm3vl_vision_parity(void);
int test_v4_attn_parity(void);
/* Anima-Gem-2.9B pipeline (PNG, text encoder, Wan VAE) */
int test_anima_png_and_base64(void);
int test_anima_text_and_vae_board(void);
/* Anima-Gem-2.9B DiT core */
int test_anima_dit_unit(void);
int test_anima_cli_and_server_board(void);
/* EcoSlop-9B detection + runtime PEFT LoRA */
int test_detect_pool_heads_unit(void);
int test_lora_qwen35_runtime_parity(void);
int test_lora_universal_modular(void);
int test_detect_ecoslop_9b_board(void);

#endif /* TRIPI_TEST_HARNESS_H */
