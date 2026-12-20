/*
 * tripi_v2_test_hooks.h - Internal test-only fault-injection hooks (NOT part of public ABI).
 */
#ifndef TRIPI_V2_TEST_HOOKS_H
#define TRIPI_V2_TEST_HOOKS_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

void tripi_v2_moe_set_spec_alloc_fail_for_test(int fail_after);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_V2_TEST_HOOKS_H */
