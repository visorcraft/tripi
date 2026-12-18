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

#endif /* TRIPI_TEST_HARNESS_H */
