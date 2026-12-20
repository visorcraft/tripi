/*
 * tripi_quant_common.h - Single-definition declarations for out-of-line quant
 *                        tables and row dequantizers (R2 deduplication).
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

extern const uint64_t tripi_iq2xxs_grid[256];
extern const uint64_t tripi_iq2s_grid[1024];
extern const int8_t   tripi_iq2_even_signs[1024];
extern const uint32_t tripi_iq3xxs_grid[256];
extern const uint32_t tripi_iq3s_grid[512];
extern const uint64_t tripi_iq2xs_grid[512];
extern const uint64_t tripi_iq1s_grid[2048];
extern uint64_t       tripi_iq1m_grid_w[4096];
extern int32_t        tripi_iq1m_sc2_lut[64][2];

void   tripi_dequant_row(const uint8_t * restrict w_row, int ggml_type, int K, float * restrict out);
size_t tripi_ggml_row_bytes(int ggml_type, int K);
