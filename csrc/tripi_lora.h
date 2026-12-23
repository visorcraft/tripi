/*
 * tripi_lora.h - Universal Modular Runtime LoRA Loader, Stacker & Kernel (Pure GNU C11).
 *
 * Model-agnostic runtime LoRA support for unmerged base GGUFs:
 *   - Formats: HuggingFace PEFT SafeTensors (.safetensors / dir + adapter_config.json)
 *              AND llama.cpp GGUF LoRA adapters (.gguf)
 *   - Stacking: Merge up to TRIPI_MAX_LORAS adapters with independent scales into one
 *               flat TriPiLoraSpec (single GEMM pass per projection)
 *   - Portable kernel: tripi_lora_apply_f32() for backends outside libtripi_v2
 */
#ifndef TRIPI_LORA_H
#define TRIPI_LORA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "tripi_lora_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TriPiLoraAdapter TriPiLoraAdapter;

typedef struct {
    const char *path_or_dir;
    float       scale;
} TriPiLoraLoadItem;

/*
 * Parse a CLI --lora argument of the form "<path>" or "<path>:<scale>".
 * Checks stat(arg) first so literal paths containing ':' are preserved intact.
 * Returns 0 on success, -1 on invalid input.
 */
int tripi_lora_parse_cli_arg(const char *arg, char *out_path, size_t out_cap,
                             float *out_scale, bool *has_scale);

/* Open a single PEFT SafeTensors or GGUF LoRA adapter (file or directory). */
TriPiLoraAdapter *tripi_lora_open(const char *path_or_dir, float scale_override,
                                  int expected_nl, int expected_H, int expected_FF,
                                  char *err_buf, size_t err_cap);

/* Open and stack 1..TRIPI_MAX_LORAS adapters (any mix of .safetensors and .gguf). */
TriPiLoraAdapter *tripi_lora_open_stack(const TriPiLoraLoadItem *items, int n_items,
                                        int expected_nl, int expected_H, int expected_FF,
                                        char *err_buf, size_t err_cap);

/* Parse a PEFT LoRA adapter from an in-memory SafeTensors buffer (unit tests / fuzzing). */
TriPiLoraAdapter *tripi_lora_open_buffer(const uint8_t *st_buf, size_t st_size,
                                         float alpha_override, int rslora,
                                         float scale_override,
                                         int expected_nl, int expected_H, int expected_FF,
                                         char *err_buf, size_t err_cap);

void                 tripi_lora_close(TriPiLoraAdapter *ad);
const TriPiLoraSpec *tripi_lora_spec(const TriPiLoraAdapter *ad);
int                  tripi_lora_num_pairs(const TriPiLoraAdapter *ad);

/*
 * Portable FP32 LoRA accumulation with runtime scale multiplier:
 *   dst[t * dst_stride + dst_col_off .. +N) += scale_mult * ((x[t * K .. +K) @ A^T) @ B^T)
 * Non-finite or 0.0f scale_mult is a no-op; 1.0f runs the exact unscaled path.
 * mid_scratch must hold at least lm->rank floats (caller-provided or stack buffer).
 */
void tripi_lora_apply_f32_scaled(const TriPiLoraMatrix *lm, const float *x, int n,
                                 float *dst, int dst_stride, int dst_col_off,
                                 float scale_mult, float *mid_scratch);

/*
 * Portable FP32 LoRA accumulation (scale_mult = 1.0f):
 *   dst[t * dst_stride + dst_col_off .. +N) += (x[t * K .. +K) @ A^T) @ B^T
 * mid_scratch must hold at least lm->rank floats (caller-provided or stack buffer).
 */
void tripi_lora_apply_f32(const TriPiLoraMatrix *lm, const float *x, int n,
                          float *dst, int dst_stride, int dst_col_off,
                          float *mid_scratch);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_LORA_H */
