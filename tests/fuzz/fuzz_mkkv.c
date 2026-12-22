/*
 * fuzz_mkkv.c - Fuzz target for MKKV v1/v2 parsing, numeric validation,
 *               offset-aware RoPE numeric validation, and bounded dequantization.
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_mkkv.c csrc/tripi_mkkv.c -lm
 */
#define _GNU_SOURCE

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "tripi_mkkv.h"

#define FUZZ_MKKV_MAX_BYTES (256u * 1024u)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_MKKV_MAX_BYTES) return 0;

    TriPiMkkvParsed parsed;
    char err[128] = {0};
    if (tripi_mkkv_parse(data, size, &parsed, err, sizeof(err)) != 0) {
        return 0;
    }

    /* Validate all BF16 values / F16 scales */
    int num_ok = tripi_mkkv_validate_numeric(&parsed, err, sizeof(err));

    /* Offset-aware RoPE numeric check (for both zero and positive offsets) */
    (void)tripi_mkkv_validate_numeric_at_offset(&parsed, 0, 128, 1000000.0, err, sizeof(err));
    (void)tripi_mkkv_validate_numeric_at_offset(&parsed, 16, 128, 1000000.0, err, sizeof(err));

    /* Exercise dequantization + RoPE rebase on small valid pages */
    if (num_ok == 0 && parsed.n_layers > 0 && parsed.n_tokens > 0 && parsed.n_tokens <= 8u) {
        const TriPiMkkvLayerView *lv = &parsed.layers[0];
        int32_t ring_cap = (int32_t)parsed.n_tokens + 4;
        size_t total_elems = (size_t)ring_cap * (size_t)parsed.n_kv_heads * (size_t)lv->head_dim;
        if (total_elems > 0 && total_elems <= 65536u) {
            uint16_t *dst_k = (uint16_t *)calloc(total_elems, sizeof(uint16_t));
            uint16_t *dst_v = (uint16_t *)calloc(total_elems, sizeof(uint16_t));
            if (dst_k && dst_v) {
                (void)tripi_mkkv_dequant_layer_to_f16(
                    lv, parsed.n_tokens, parsed.n_kv_heads,
                    dst_k, dst_v, ring_cap, 0, 0, 128, 1000000.0, err, sizeof(err));
                if (lv->is_global) {
                    (void)tripi_mkkv_dequant_layer_to_f16(
                        lv, parsed.n_tokens, parsed.n_kv_heads,
                        dst_k, dst_v, ring_cap, 2, 16, 128, 1000000.0, err, sizeof(err));
                }
            }
            free(dst_k);
            free(dst_v);
        }
    }

    return 0;
}
