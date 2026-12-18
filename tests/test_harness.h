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

extern int  g_skip;
extern bool g_strict_board;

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

/* Test cases in tests/ */
int test_json(void);
int test_pld(void);
int test_pld_concurrent_snapshots(void);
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

#endif /* TRIPI_TEST_HARNESS_H */
