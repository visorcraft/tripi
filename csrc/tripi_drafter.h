/*
 * tripi_drafter.h - Pure-C External Speculative Drafters (DSpark, DFlash, DFlash2)
 *                   and SoloSpec LoRA Adapter (Zero Python!).
 *
 * Loads either:
 *   1. Pre-packed tripi_packed/{v2_dspark,v2_dflash2_gguf,v2_dflash,dspark}_*.{bin,json} via zero-copy mmap
 *   2. Raw HuggingFace Safetensors directory (config.json + *.safetensors) -> NEON Q4_g128/Q8 pack + cache
 *   3. Raw GGUF drafter (e.g. Qwen3.8-27B-DFlash2-Q4_K_M.gguf) -> NEON Q4_g128/Q8 pack + cache
 * Drives libtripi_cix.so's ARMv9.2 USMMLA/I8MM DSpark & DFlash2 kernels directly.
 */
#ifndef TRIPI_DRAFTER_H
#define TRIPI_DRAFTER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_gguf.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_DRAFTER_NONE    = 0,
    TRIPI_DRAFTER_DFLASH  = 1,
    TRIPI_DRAFTER_DSPARK  = 2,
    TRIPI_DRAFTER_DFLASH2 = 3,
} TriPiDrafterKind;

typedef struct {
    TriPiDrafterKind kind;
    int32_t          nl, H, FF, NH, NKV, HD, B, n_aux, head_N;
    int32_t          capture_layers[16];
    int32_t          mask_id;
    int32_t          swa_causal;
    int32_t          sample_from_anchor;
    bool             used_mmap_cache;
    bool             can_tree_verify;
    uint64_t         pack_bytes;
    double           load_s;
} TriPiDrafterInfo;

typedef struct TriPiDrafter TriPiDrafter;

/* Open DSpark / DFlash / DFlash2 drafter from directory, .gguf, or prepacked .json/.bin.
 * body_fmt/head_fmt: 0 = Q8_i8mm4, 1 = Q4_g128 (recommended). head_vocab: e.g. 32768 or 65536 (0=auto). */
TriPiDrafter *tripi_drafter_open(
    const char *drafter_path,
    const TriPiGguf *target_gguf,
    const TriPiTokenizer *target_tok,
    const char *spv_dir,
    int tmax,
    int body_fmt,
    int head_fmt,
    int head_vocab,
    char *err_buf,
    size_t err_cap
);

void tripi_drafter_close(TriPiDrafter *dr);
void tripi_drafter_info(const TriPiDrafter *dr, TriPiDrafterInfo *out);
void tripi_drafter_reset(TriPiDrafter *dr);
void tripi_drafter_set_ctx_len(TriPiDrafter *dr, int n);
int  tripi_drafter_get_ctx_len(const TriPiDrafter *dr);

/* Linear speculative drafting step (feeds aux_new[n_new_aux, n_aux * H] at ctx_pos0 and drafts n_draft tokens).
 * When do_draft == 0, only ingests target aux context into drafter KV cache (prefill priming). */
int tripi_drafter_step_linear(
    TriPiDrafter *dr,
    const float *aux_new,
    int n_new_aux,
    int ctx_pos0,
    int32_t anchor_tok,
    int anchor_pos,
    int n_draft,
    int do_draft,
    int32_t *out_toks
);

int tripi_drafter_step_linear_timed(
    TriPiDrafter *dr,
    const float *aux_new,
    int n_new_aux,
    int ctx_pos0,
    int32_t anchor_tok,
    int anchor_pos,
    int n_draft,
    int do_draft,
    int32_t *out_toks,
    double *out_ctx_ms,
    double *out_body_ms,
    double *out_head_ms,
    double *out_sel_ms
);

int tripi_drafter_max_draft(const TriPiDrafter *dr);
/* Return pointer to normalized draft probabilities [0..max_draft-1] from the most recent
 * tripi_drafter_step_linear*() call, or NULL if unavailable. */
const float *tripi_drafter_last_probs(const TriPiDrafter *dr);

/* ============================================================================
 * Pure-C SoloSpec LoRA Adapter (adapter_config.json + adapter_model.safetensors)
 * ============================================================================ */
typedef struct TriPiSoloSpecAdapter TriPiSoloSpecAdapter;

TriPiSoloSpecAdapter *tripi_solospec_open(
    const char *adapter_dir,
    int nl,
    int H,
    int wo_k,
    int gdn_nk,
    int gdn_nv,
    int gdn_dv,
    char *err_buf,
    size_t err_cap
);

int  tripi_solospec_attach(const TriPiSoloSpecAdapter *ss);
void tripi_solospec_detach(void);
void tripi_solospec_close(TriPiSoloSpecAdapter *ss);
int  tripi_solospec_rank(const TriPiSoloSpecAdapter *ss);
float tripi_solospec_scale(const TriPiSoloSpecAdapter *ss);

/* ============================================================================
 * Pure-C ZAYA1.5 Single-Forward Diffusion Draft + Markov Heads (draft-heads.safetensors)
 * ============================================================================ */
typedef struct {
    int32_t  H;
    int32_t  rank;
    int32_t  vocab;
    int32_t  head_N;
    int32_t  head_fmt;
    uint64_t pack_bytes;
    double   load_s;
} TriPiZayaHeadsInfo;

typedef struct TriPiZayaHeads TriPiZayaHeads;

TriPiZayaHeads *tripi_zaya_heads_open(
    const char *safetensors_path,
    const TriPiTokenizer *target_tok,
    int target_vocab,
    int H,
    int head_fmt,
    int head_vocab,
    char *err_buf,
    size_t err_cap
);

void tripi_zaya_heads_info(const TriPiZayaHeads *zh, TriPiZayaHeadsInfo *out);
void tripi_zaya_heads_draft(
    TriPiZayaHeads *zh,
    const float *h_canvas,
    int n_draft,
    int32_t prev_tok,
    float temp,
    float draft_temp_scale,
    uint64_t *rng_state,
    int32_t *out_toks,
    float *out_q_probs,
    double *out_head_ms,
    double *out_mk_ms
);
void tripi_zaya_heads_close(TriPiZayaHeads *zh);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_DRAFTER_H */
