/*
 * tripi_pixel.h - Native C11 + ARMv9.2 NEON backend for pixelLM-10M (Smarter10M).
 *
 * Tokenizer-free UTF-8 byte-level looped Video-DiT x PixelOmni language model:
 *   - Direct SafeTensors + config.json loading (directory or model.safetensors)
 *   - 24 virtual global KV layers (12 loops x 2 blocks) + 6 local KV layers (3 loops x 2 blocks)
 *   - 6-byte patch / 3-byte pixel scheduling with conditional R -> G -> B channel heads
 *   - Exact 8-state RFC-3629 UTF-8 finite-state machine (EOS_ID = 256 valid only in state 0)
 *   - BF16 strict-parity path, Q8_0 SDOT/I8MM throughput path, adaptive byte-level PLD,
 *     and stage-grouped continuous batching
 */
#ifndef TRIPI_PIXEL_H
#define TRIPI_PIXEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_PIXEL_EOS_ID                 256
#define TRIPI_PIXEL_VOCAB_SIZE             257
#define TRIPI_PIXEL_DEFAULT_PATCH_PIXELS   2
#define TRIPI_PIXEL_DEFAULT_BYTES_PER_PATCH 6
#define TRIPI_PIXEL_DEFAULT_MAX_PATCHES    128
#define TRIPI_PIXEL_DEFAULT_MAX_BYTES      768

typedef enum {
    TRIPI_PIXEL_QUANT_AUTO = 0, /* Q8_0 unless strict_parity != 0 (then BF16) */
    TRIPI_PIXEL_QUANT_BF16 = 1, /* BF16 weights */
    TRIPI_PIXEL_QUANT_Q8_0 = 2, /* Q8_0 packed weights (SDOT M=1, I8MM SMMLA M>=2) */
} TriPiPixelQuantMode;

typedef struct TriPiPixelModel TriPiPixelModel;
typedef struct TriPiPixelState TriPiPixelState;

typedef struct {
    int32_t n_threads;     /* 0 = auto (A720 worker pool) */
    int32_t quant_mode;    /* TriPiPixelQuantMode */
    int32_t strict_parity; /* 1 = strict PyTorch BF16 parity mode, 0 = fast */
    int32_t use_pld;       /* 1 = enable adaptive byte-level PLD by default when greedy */
} TriPiPixelConfig;

typedef struct {
    int32_t  patch_pixels;
    int32_t  bytes_per_patch;
    int32_t  max_patches;
    int32_t  max_bytes;
    int32_t  eos_id;
    int32_t  vocab_size;
    int32_t  global_dim;
    int32_t  global_heads;
    int32_t  global_layers;
    int32_t  global_loops;
    int32_t  local_dim;
    int32_t  local_heads;
    int32_t  local_layers;
    int32_t  local_loops;
    int32_t  n_threads;
    int32_t  quant_mode;    /* Resolved: TRIPI_PIXEL_QUANT_BF16 or TRIPI_PIXEL_QUANT_Q8_0 */
    int32_t  strict_parity;
    uint64_t n_params;
    uint64_t weight_bytes;
} TriPiPixelInfo;

typedef struct {
    int32_t  max_new_bytes;   /* Default 160 */
    float    temperature;     /* <= 0.0f for greedy */
    int32_t  top_k;           /* 0 = disabled */
    float    top_p;           /* Default 0.85f (used when temperature > 0) */
    uint64_t seed;            /* RNG seed for sampling */
    int32_t  use_pld;         /* -1 = model default, 0 = off, 1 = on */
    int32_t  pld_draft_bytes; /* 0 = auto (12..48 aligned to patch boundaries) */
} TriPiPixelGenParams;

typedef struct {
    int32_t prompt_bytes;
    int32_t generated_bytes;
    int32_t stopped_by_eos;
    int32_t hit_context_limit;
    double  prefill_s;
    double  decode_s;
    double  ttft_ms;
    int32_t global_passes;
    int32_t local_passes;
    int32_t pld_drafted;
    int32_t pld_accepted;
    int32_t pld_steps;
} TriPiPixelStats;

typedef struct {
    float   last_global_h[448];
    float   last_pctx[256];
    float   last_local_h[256];
    float   last_logits[257];
    int32_t valid;
} TriPiPixelDebugTrace;

/* Per-byte streaming callback. Return non-zero to stop generation early. */
typedef int (*TriPiPixelByteCb)(uint8_t byte_val, void *user);

void tripi_pixel_config_default(TriPiPixelConfig *cfg);
void tripi_pixel_gen_params_default(TriPiPixelGenParams *params);

/* Probe whether path is a pixelLM-10M directory or model.safetensors file. */
bool tripi_pixel_is_model_path(const char *path);

/* Exact 8-state RFC-3629 UTF-8 finite-state machine helpers.
 * class_id is 0..255 (byte) or 256 (EOS, valid only in state 0).
 * Returns next state in 0..7 if valid, or -1 if invalid. */
int tripi_pixel_utf8_next_state(int state, int class_id);
int tripi_pixel_utf8_state_after_bytes(int state, const uint8_t *bytes, size_t n_bytes);

/* Model lifecycle (immutable weights shared across concurrent TriPiPixelState instances). */
TriPiPixelModel *tripi_pixel_open(const char *path, const TriPiPixelConfig *cfg,
                                  char *err_buf, size_t err_cap);
void             tripi_pixel_destroy(TriPiPixelModel *m);
void             tripi_pixel_get_info(const TriPiPixelModel *m, TriPiPixelInfo *out);

/* Per-request state lifecycle. */
TriPiPixelState *tripi_pixel_state_create(const TriPiPixelModel *m);
void             tripi_pixel_state_reset(TriPiPixelState *st);
void             tripi_pixel_state_destroy(TriPiPixelState *st);
int              tripi_pixel_state_len(const TriPiPixelState *st);
int              tripi_pixel_state_utf8_state(const TriPiPixelState *st);

/* Prefill raw bytes (prompt_len == 0 is valid; embedded 0x00 bytes are supported).
 * Resets state before prefilling. Returns 0 on success, -1 on error (e.g. > max_bytes). */
int tripi_pixel_prefill(TriPiPixelModel *m, TriPiPixelState *st,
                        const uint8_t *prompt, size_t prompt_len);

/* Compute raw unmasked next-byte logits[257] at the current state without advancing. */
int tripi_pixel_logits(TriPiPixelModel *m, TriPiPixelState *st, float out_logits[257]);

/* Teacher-forced advance by a single byte (updates raw buffer, UTF-8 FSM, and KV state). */
int tripi_pixel_accept_byte(TriPiPixelModel *m, TriPiPixelState *st, uint8_t byte_val);

/* Decode one step: compute logits, apply RFC-3629 UTF-8 mask, sample/argmax, and if
 * class_id < 256 advance state. Sets *out_class_id to 0..255 or TRIPI_PIXEL_EOS_ID (256).
 * Returns 0 on success, -1 on error. */
int tripi_pixel_step(TriPiPixelModel *m, TriPiPixelState *st,
                     const TriPiPixelGenParams *params, int *out_class_id);

/* Speculative verification of draft[0..draft_len) with exact global/local KV rollback.
 * Writes accepted bytes (up to draft_len + 1 bonus byte) into out_accepted (caller provides
 * capacity >= draft_len + 1), sets *out_n_accepted and *out_eos (1 if EOS encountered).
 * Returns 0 on success, -1 on error. */
int tripi_pixel_verify(TriPiPixelModel *m, TriPiPixelState *st,
                       const uint8_t *draft, size_t draft_len,
                       const TriPiPixelGenParams *params,
                       uint8_t *out_accepted, size_t *out_n_accepted, int *out_eos);

/* End-to-end prefill + autoregressive (or adaptive PLD) generation.
 * prompt_len == 0 is supported. out_bytes may be NULL if only cb is used.
 * Returns number of generated bytes written/emitted (>= 0) on success, -1 on error. */
int tripi_pixel_generate(TriPiPixelModel *m, TriPiPixelState *st,
                         const uint8_t *prompt, size_t prompt_len,
                         const TriPiPixelGenParams *params,
                         uint8_t *out_bytes, size_t out_cap,
                         TriPiPixelByteCb cb, void *cb_user,
                         TriPiPixelStats *out_stats);

/* Stage-grouped continuous batching step across n_batch independent states.
 * params may be an array of n_batch entries or a single shared entry if n_batch == 1;
 * pass params[i] per stream (all streams use params[i]).
 * Sets out_class_ids[i] to 0..255 or TRIPI_PIXEL_EOS_ID. Returns 0 on success, -1 on error. */
int tripi_pixel_step_batch(TriPiPixelModel *m, TriPiPixelState **states,
                           const TriPiPixelGenParams *params, int n_batch,
                           int *out_class_ids);

/* Batched prefill + generation across n_batch independent streams.
 * out_stats (optional) receives per-stream stats[n_batch]. Returns 0 on success, -1 on error. */
int tripi_pixel_generate_batch(TriPiPixelModel *m, TriPiPixelState **states,
                               const uint8_t *const *prompts, const size_t *prompt_lens,
                               const TriPiPixelGenParams *params, int n_batch,
                               uint8_t **out_bytes, const size_t *out_caps,
                               TriPiPixelStats *out_stats);

/* Retrieve latest intermediate vectors for parity diagnostics. */
int tripi_pixel_get_debug_trace(const TriPiPixelState *st, TriPiPixelDebugTrace *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PIXEL_H */
