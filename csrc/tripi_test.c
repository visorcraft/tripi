/*
 * tripi_test.c - Comprehensive Pure-C Test Suite for TriPi (Zero Python!).
 *
 * Tests:
 *   1. JSON parser/writer + malformed input fuzz safety
 *   2. Two-Level L1+L2 Prompt Lookup Drafter (PLD) with -1 corpus sentinels
 *   3. TriPi v4 runtime lifecycle, resource counters, MXFP4/FP8/Tree validation
 *   4. Hardware CRC32C & NVMe StreamStore bounded lifecycle
 *   5. GGUF single & multi-shard reader + BPE/SPM tokenizer roundtrip & streaming UTF-8
 *   6. Cortex-A520 MongrelDB v0.70.4 Recall ingest, FM-index, and Sparse BM25 query
 *   7. Pure-C Dense GQA & MoE inference determinism, stop strings, and sampling seed parity
 *   8. Pure-C HTTP/1.1 + SSE Server (health, auth, models, recall, chat, SSE, metrics, SIGTERM)
 */
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "tripi_paths.h"
#include "tripi_v4.h"
#include "../tests/test_harness.h"

static int g_pass = 0;
static int g_fail = 0;
int        g_skip = 0;
bool       g_strict_board = false;
bool       g_board_unsafe = false;
pid_t      g_board_unsafe_pid = -1;

static double test_mono_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int test_wait_pid_bounded(pid_t pid, int timeout_ms, int *out_wstatus) {
    int status = 0;
    double deadline = test_mono_now_sec() + ((timeout_ms > 0) ? ((double)timeout_ms * 1e-3) : 0.0);
    for (;;) {
        pid_t wr = waitpid(pid, &status, WNOHANG);
        if (wr == pid) {
            if (out_wstatus) *out_wstatus = status;
            return 1;
        }
        if (wr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (test_mono_now_sec() >= deadline) return 0;
        usleep(25000);
    }
}

int test_stop_server_safe(pid_t pid, const char *label,
                          int term_grace_ms, int int_grace_ms,
                          int *out_wstatus, double *out_elapsed_ms) {
    if (out_wstatus) *out_wstatus = 0;
    if (out_elapsed_ms) *out_elapsed_ms = 0.0;
    if (pid <= 0) return -1;

    const char *tag = (label && label[0]) ? label : "tripi-server";
    double t0 = test_mono_now_sec();
    int wstatus = 0;

    int exited = test_wait_pid_bounded(pid, 0, &wstatus);
    if (exited == 0) {
        if (kill(pid, SIGTERM) != 0 && errno != ESRCH) {
            fprintf(stderr, "  [FAIL] %s (pid=%ld): kill(SIGTERM) failed: %s\n",
                    tag, (long)pid, strerror(errno));
        }
        exited = test_wait_pid_bounded(pid, term_grace_ms, &wstatus);
    }

    if (exited == 0) {
        fprintf(stderr,
                "  [WARN] %s (pid=%ld) did not exit within %d ms after SIGTERM; sending SIGINT\n",
                tag, (long)pid, term_grace_ms);
        if (kill(pid, SIGINT) != 0 && errno != ESRCH) {
            fprintf(stderr, "  [FAIL] %s (pid=%ld): kill(SIGINT) failed: %s\n",
                    tag, (long)pid, strerror(errno));
        }
        exited = test_wait_pid_bounded(pid, int_grace_ms, &wstatus);
    }

    if (out_elapsed_ms) *out_elapsed_ms = (test_mono_now_sec() - t0) * 1e3;
    if (out_wstatus) *out_wstatus = wstatus;

    if (exited <= 0) {
        /* CIX P1 safety: NEVER escalate to SIGKILL against potentially GPU-active servers. */
        g_board_unsafe = true;
        g_board_unsafe_pid = pid;
        fprintf(stderr,
                "  [FAIL] [BOARD-UNSAFE] %s (pid=%ld) hung after SIGTERM (%d ms) + SIGINT (%d ms); "
                "leaving process running (never SIGKILL GPU-active process) and stopping dependent hardware tests\n",
                tag, (long)pid, term_grace_ms, int_grace_ms);
        return -1;
    }

    return (WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0) ? 0 : 1;
}

bool path_is_file(const char *p) {
    struct stat st;
    return (p && stat(p, &st) == 0 && S_ISREG(st.st_mode));
}

const char *test_resolve_bin(const char *name, char *buf, size_t cap) {
    if (!buf || cap == 0) return "";
    buf[0] = '\0';
    const char *env_dir = getenv("TRIPI_BIN_DIR");
    if (env_dir && env_dir[0] &&
        tripi_join_path(buf, cap, env_dir, name) == 0 && path_is_file(buf)) {
        return buf;
    }
    char exe[1024];
    if (tripi_exe_dir(exe, sizeof(exe)) == 0) {
        if (tripi_join_path(buf, cap, exe, name) == 0 && path_is_file(buf)) return buf;
    }
    buf[0] = '\0';
    return buf;
}

/* Safe argument-vector subprocess execution without shell interpolation (M6).
 * Returns waitpid status (use WIFEXITED/WEXITSTATUS), or -1 on fork/wait error. */
int run_argv_wait(const char *const argv[], const char *stderr_path) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDOUT_FILENO);
            if (!stderr_path) (void)dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        if (stderr_path) {
            int efd = open(stderr_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (efd >= 0) {
                (void)dup2(efd, STDERR_FILENO);
                close(efd);
            }
        }
        execv(argv[0], (char *const *)argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    return status;
}

int run_argv_ok(const char *const argv[], const char *stderr_path) {
    int st = run_argv_wait(argv, stderr_path);
    return (st >= 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : -1;
}

bool path_is_dir(const char *p) {
    struct stat st;
    return (p && stat(p, &st) == 0 && S_ISDIR(st.st_mode));
}

void resolve_models_root(char *out, size_t cap) {
    const char *env = getenv("TRIPI_MODELS_DIR");
    if (env && env[0]) { snprintf(out, cap, "%s", env); return; }
    const char *home = getenv("HOME");
    snprintf(out, cap, "%s/ai_models", home ? home : ".");
}

bool file_contains_str(const char *path, const char *needle) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 262144L) { fclose(f); return false; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return false; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    bool found = (strstr(buf, needle) != NULL);
    free(buf);
    return found;
}

typedef struct {
    const char *name;
    int (*fn)(void);
} TestCase;

int main(int argc, char **argv) {
    {
        uint32_t abi_got = tripi_v4_abi_version();
        if (abi_got != TRIPI_V4_ABI_VERSION) {
            fprintf(stderr, "tripi-test: libtripi_v4 ABI mismatch: runtime=0x%08x expected=0x%08x\n",
                    abi_got, (uint32_t)TRIPI_V4_ABI_VERSION);
            return 1;
        }
    }
    const char *filter = NULL;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--filter") == 0) {
            if (a + 1 >= argc || argv[a + 1][0] == '\0') {
                fprintf(stderr, "tripi-test: error: --filter requires a non-empty substring argument\n");
                return 1;
            }
            filter = argv[++a];
        } else if (strcmp(argv[a], "--strict-board") == 0 || strcmp(argv[a], "--fail-on-skip") == 0) {
            g_strict_board = true;
        }
    }
    TestCase suite[] = {
        { "json_parser_writer_fuzz",      test_json },
        { "pld_l1_l2_sentinels",          test_pld },
        { "pld_concurrent_snapshots",     test_pld_concurrent_snapshots },
        { "spec_gate_econ_controller",     test_spec_econ },
        { "registry_conformance",         test_registry_conformance },
        { "v4_runtime_quant_tree",        test_v4_runtime },
        { "stream_crc32c_bounded",        test_stream_crc },
        { "stream_f18_priority",          test_stream_f18_priority },
        { "phase7_sha256_hw",             test_phase7_sha256_hw },
        { "q3k_fast_slice_alignment",     test_q3k_fast_slice_alignment },
        { "iq1m_fast_and_q2k_smmla",      test_iq1m_fast_and_q2k_smmla },
        { "f22_gqa_m1_flashdecoding",     test_f22_gqa_m1_flashdecoding },
        { "w2_fused_topk_parity",         test_w2_fused_topk_parity },
        { "loopres_router_and_state",     test_loopres_router_and_state },
        { "six_models_architectures",     test_six_models_architectures },
        { "f29_abi_visibility_paths",     test_f29_abi_visibility_paths },
        { "gguf_tokenizer_utf8_chat",     test_gguf_and_tokenizer },
        { "recall_mongreldb_a520",        test_recall_mongreldb },
        { "recall_linear_concurrent_f3",  test_recall_linear_concurrent_f3 },
        { "dense_moe_determinism",        test_inference_determinism },
        { "engine_safety_0a",             test_engine_safety_0a },
        { "tnpu0001_validation_0a2",      test_tnpu0001_validation_0a2 },
        { "planner_policy_mem_0c",        test_planner_policy_mem_0c },
        { "silicon_opts_0d",              test_silicon_opts_0d },
        { "spec_parity_sampler_1a",       test_spec_parity_sampler_1a },
        { "drafter_solospec_1b",          test_drafter_solospec_1b },
        { "tnpu0002_dense27b_2a",         test_tnpu0002_dense27b_2a },
        { "tnpu0003_gemma4_2a",           test_tnpu0003_gemma4_2a },
        { "dense27b_hetero_3",            test_dense27b_hetero_3 },
        { "gemma4_hetero_4",              test_gemma4_hetero_4 },
        { "mm_vision_vpu_5",              test_mm_vision_vpu_5 },
        { "scheduler_sse_recall_6",       test_scheduler_sse_recall_6 },
        { "phase5_serving_sched_b1",      test_phase5_serving_sched_b1 },
        { "http_sse_auth_recall_server",  test_http_sse_server },
        { "npu_q4m_packer_byte_exact",    test_npu_q4m_packer },
        { "npu_packers_2b2",              test_npu_packers_2b2 },
        { "strict_board_matrix_7",        test_strict_board_matrix_7 },
        /* refactor: io */
        { "io_atomic_write",              test_io_atomic_write },
        { "stream_pack_publication",      test_stream_pack_publication },
        { "recall_affinity_policy",       test_recall_affinity_policy },
        /* refactor: kernels */
        { "bfmmla_4rows_m8_parity",       test_bfmmla_4rows_m8 },
        /* refactor: gen */
        { "stop_matching_char_2",         test_stop_matching_char_2 },
        { "spec_emit_contract_3",         test_spec_emit_contract_3 },
        { "sampler_isolation_3",          test_sampler_isolation_3 },
        /* refactor: smol-engine */
        { "smol_engine_api_and_kv",       test_smol_engine_api_and_kv },
        { "smol_engine_batched_ckpt",     test_smol_engine_batched_ckpt },
        /* refactor: smol-serve */
        { "smol_serve_template_tools",    test_smol_serve_template_and_tools },
        { "smol_serve_tool_parse_stream", test_smol_serve_tool_parse_and_stream },
        { "qwen_json_tool_parse",         test_qwen_json_tool_parse },
        { "qwen_json_tool_stream",        test_qwen_json_tool_stream },
        { "qwen4_tool_render",            test_qwen4_tool_render },
        { "chatml_json_tool_render",      test_chatml_json_tool_render },
        { "qwen_tool_route",              test_qwen_tool_route },
        { "qwen4exp_chat_template_detect", test_qwen4exp_chat_template_detect },
        { "tool_call_id_order",           test_tool_call_id_order },
        { "tool_choice_required",         test_tool_choice_required },
        { "json_schema_subset",           test_json_schema_subset },
        { "openai_usage_object",          test_openai_usage_object },
        { "openai_error_object",          test_openai_error_object },
        { "smol_serve_sched_multiturn",   test_smol_serve_sched_multiturn },
        /* pixelLM-10M core */
        { "pixel_core_unit",              test_pixel_core_unit },
        { "pixel_core_board",             test_pixel_core_board },
        /* pixelLM-10M integration */
        { "pixel_wire_tokenizer_utf8",    test_pixel_wire_tokenizer_and_utf8 },
        { "pixel_wire_engine_limits",     test_pixel_wire_engine_and_limits },
        /* muse-glimmer 1.5 serving & tools */
        { "glimmer_inkling2_tokenizer",   test_glimmer_inkling2_tokenizer },
        { "glimmer_chat_template",        test_glimmer_chat_template },
        { "glimmer_atem_parse_stream",    test_glimmer_atem_parse_and_stream },
        /* Muse-Glimmer-1.5 core */
        { "glimmer_math_parity",          test_glimmer_math_parity },
        { "glimmer_vision_parity",        test_glimmer_vision_parity },
        { "lfm3vl_vision_parity",         test_lfm3vl_vision_parity },
        { "v4_attn_parity",               test_v4_attn_parity },
        /* Anima-Gem-2.9B pipeline */
        { "anima_png_and_base64",         test_anima_png_and_base64 },
        { "anima_text_and_vae_board",     test_anima_text_and_vae_board },
        /* Anima-Gem-2.9B DiT core */
        { "anima_dit_unit",               test_anima_dit_unit },
        { "anima_cli_and_server_board",   test_anima_cli_and_server_board },
        /* EcoSlop-9B detection + runtime PEFT LoRA */
        { "detect_pool_heads_unit",       test_detect_pool_heads_unit },
        { "lora_qwen35_runtime_parity",   test_lora_qwen35_runtime_parity },
        { "lora_universal_modular",       test_lora_universal_modular },
        { "detect_ecoslop_9b_board",      test_detect_ecoslop_9b_board },
    };

    printf("=== TriPi Pure-C Test Suite%s ===\n", g_strict_board ? " (--strict-board)" : "");
    size_t matched = 0;
    size_t stopped_unsafe = 0;
    for (size_t i = 0; i < sizeof(suite) / sizeof(suite[0]); i++) {
        if (filter && strstr(suite[i].name, filter) == NULL) continue;
        matched++;
        if (g_board_unsafe) {
            stopped_unsafe++;
            continue;
        }
        int prev_skip = g_skip;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        int rc = suite[i].fn();
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        if (rc == 0 && !g_board_unsafe) {
            if (g_skip > prev_skip) {
                if (g_strict_board) {
                    g_fail++;
                    printf("  [FAIL] %-32s (%.2fs, skipped in --strict-board mode!)\n", suite[i].name, dt);
                } else {
                    printf("  [SKIP] %-32s (%.2fs)\n", suite[i].name, dt);
                }
            } else {
                g_pass++;
                printf("  [PASS] %-32s (%.2fs)\n", suite[i].name, dt);
            }
        } else {
            g_fail++;
            printf("  [FAIL] %-32s (%.2fs%s)\n", suite[i].name, dt,
                   g_board_unsafe ? ", board-unsafe!" : "");
        }
        if (g_board_unsafe) {
            fprintf(stderr,
                    "  [STOP] Board marked UNSAFE due to hung subprocess (pid=%ld); "
                    "stopping remaining dependent hardware tests.\n",
                    (long)g_board_unsafe_pid);
        }
        fflush(stdout);
    }
    if (filter && matched == 0) {
        fprintf(stderr, "tripi-test: error: --filter '%s' matched 0 test cases\n", filter);
        return 1;
    }
    if (matched == 0) {
        fprintf(stderr, "tripi-test: error: 0 test cases registered\n");
        return 1;
    }
    if (g_board_unsafe) {
        printf("=== Summary: %d passed, %d skipped, %d failed (%zu not run: board-unsafe pid=%ld) ===\n",
               g_pass, g_skip, g_fail, stopped_unsafe, (long)g_board_unsafe_pid);
        return 1;
    }
    printf("=== Summary: %d passed, %d skipped, %d failed ===\n", g_pass, g_skip, g_fail);
    if (g_skip > 0 && !g_strict_board) {
        fprintf(stderr, "WARNING: %d test(s) skipped due to absent models or hardware; "
                        "run with --strict-board on a provisioned board to enforce full coverage.\n", g_skip);
    }
    return (g_fail == 0) ? 0 : 1;
}
