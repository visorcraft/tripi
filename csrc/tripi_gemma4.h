/*
 * tripi_gemma4.h - Pure-C 4-Complex Heterogeneous Gemma-4 Engine (E2B / E4B)
 * (Zhouyi V3 NPU TNPU0003/TNPU0004 + 7x Cortex-A720 + Mali-G720 GPU + Bounded-KV + DFlash/DSpark).
 */
#ifndef TRIPI_GEMMA4_H
#define TRIPI_GEMMA4_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_gguf.h"
#include "tripi_npu.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TriPiGemma4Runner TriPiGemma4Runner;
struct TriPiSpecPrefillProfile;

typedef struct {
    int32_t  nl;
    int32_t  H;
    int32_t  PLE;
    int32_t  vocab;
    int32_t  NH;
    int32_t  NKV;
    int32_t  FF;
    int32_t  ff_double_wide;
    int32_t  own_lim;
    int32_t  swa_stride;
    int32_t  kv_src_swa;
    int32_t  kv_src_glob;
    int32_t  vsame_glob;
    int32_t  w_swa;
    int32_t  hd_swa;
    int32_t  hd_glob;
    int32_t  max_ctx;
    float    final_logit_softcap;
    int32_t  max_m;
    int32_t  ple_rows;
    int32_t  global_kv_window;
    int32_t  global_kv_sinks;
    int32_t  local_kv_ring;
    int32_t  global_kv_ring;
    int32_t  tmax_rope;
    int32_t  n_aux_layers;
    int32_t  aux_layers[8];
    uint64_t kv_payload_bytes;     /* Exact FP16 Bounded-KV ring payload bytes (19.125 MiB E2B, 55.5 MiB E4B) */
    uint64_t chain_pack_bytes;
    uint64_t head_pack_bytes;
    uint64_t npu_wbuf_bytes;
    double   npu_open_s;
    double   npu_gm_preload_s;
    bool     is_split;
    bool     has_gpu_chain;
    bool     has_gpu_head;
    bool     chain_mmap_hit;
    bool     head_mmap_hit;
    double   load_s;
} TriPiGemma4Info;

typedef struct {
    uint64_t npu_jobs_submitted;
    uint64_t npu_jobs_completed;
    uint64_t gpu_head_dispatches;
    uint64_t gpu_chain_steps;
    uint64_t kv_only_chunks;
    uint64_t l14_continuations;
    uint64_t full_chunks;
    uint64_t n_rebases;
    double   npu_exec_s;
    double   head_exec_s;
    double   rebase_s;
} TriPiGemma4Stats;

/* Open Pure-C 4-complex Gemma-4 E2B runner from <npu_cache_dir> + base GGUF (embeddings/fallback).
 * Prefers tripi_gemma4_split.tnpu (4-complex NPU+CPU+GPU); falls back to tripi_gemma4.tnpu if unavailable. */
TriPiGemma4Runner *tripi_gemma4_open(
    const char *npu_cache_dir,
    const TriPiGguf *gguf,
    const char *spv_dir,
    bool allow_split,
    char *err_buf,
    size_t err_cap
);

void tripi_gemma4_close(TriPiGemma4Runner *r);
void tripi_gemma4_info(const TriPiGemma4Runner *r, TriPiGemma4Info *out);
void tripi_gemma4_stats(const TriPiGemma4Runner *r, TriPiGemma4Stats *out);
void tripi_gemma4_reset_stats(TriPiGemma4Runner *r);

/* Reset logical/physical sequence position and Bounded-KV rebase counters. */
void tripi_gemma4_reset(TriPiGemma4Runner *r);

/* Expose current logical and physical KV positions + rebase count. */
int32_t tripi_gemma4_phys_pos(const TriPiGemma4Runner *r);
int32_t tripi_gemma4_phys_offset(const TriPiGemma4Runner *r);
int32_t tripi_gemma4_rebase_count(const TriPiGemma4Runner *r);

/* Override RoPE rebase threshold (default 36864; > global_kv_window + 128) for multi-rebase verification. */
void tripi_gemma4_set_rebase_limit(TriPiGemma4Runner *r, int32_t limit);

/* Explicit DP KV-chunk planner (exposed for unit/strict-board testing).
 * Emits chunk sizes into out_chunks[]; sentinel -1 indicates standalone M=1 full tail. */
int tripi_gemma4_plan_kv_chunks(
    const TriPiGemma4Runner *r,
    int n_tokens,
    int pos0,
    int max_pm,
    bool use_cont,
    int *out_chunks,
    int max_chunks
);

/* Prefill `n` tokens (starting from current logical/physical position).
 * - If `return_aux == false`, uses DP KV-only (L0..14) + validated L14->L34 continuation when all
 *   contract prerequisites hold, with automatic Bounded-KV RoPE rebasing across arbitrary lengths.
 * - If `return_aux == true`, runs FULL_35L (or hybrid KV-only prefix + FULL_35L tail when
 *   `tail_aux_keep > 0 && n > tail_aux_keep`) and writes `[aux_n_rows, n_aux, H]` f32 into `out_aux`.
 * - If `do_head == true`:
 *     - When `out_logits_opt == NULL`, runs 3-way NPU+GPU+CPU argmax head -> `*out_tok`.
 *     - When `out_logits_opt != NULL`, computes exact `[vocab]` f32 logits for canonical sampling.
 * Returns 0 on success, <0 on error/quarantine. */
int tripi_gemma4_prefill(
    TriPiGemma4Runner *r,
    const int32_t *ids,
    int n,
    bool do_head,
    bool return_aux,
    int tail_aux_keep,
    float *out_aux,
    int *out_aux_rows,
    float *out_logits_opt,
    int32_t *out_tok
);

/* Attach/detach optional non-overlapping speculative-prefill phase profiler (T1).
 * Borrowed pointer owned by caller; NULL (default) incurs zero profiling overhead. */
void tripi_gemma4_set_spec_prefill_profile(
    TriPiGemma4Runner *r,
    struct TriPiSpecPrefillProfile *prof
);
struct TriPiSpecPrefillProfile *tripi_gemma4_get_spec_prefill_profile(
    const TriPiGemma4Runner *r
);

/* Prefill with optional explicit TriPiSpecPrefillProfile (saves/restores runner profile).
 * Preserves TRIPI_G4_TAIL_AUX semantics (0 requests full prompt where legal) and records
 * exact actual clamped auxiliary rows when prof_opt or attached profile is non-NULL. */
int tripi_gemma4_prefill_profiled(
    TriPiGemma4Runner *r,
    const int32_t *ids,
    int n,
    bool do_head,
    bool return_aux,
    int tail_aux_keep,
    float *out_aux,
    int *out_aux_rows,
    float *out_logits_opt,
    int32_t *out_tok,
    struct TriPiSpecPrefillProfile *prof_opt
);

/* Prefill with caller-provided float embeddings `[n, H]` and token IDs `[n]` (for multimodal vision splice). */
int tripi_gemma4_prefill_embeds(
    TriPiGemma4Runner *r,
    const float *embeds_f32,
    const int32_t *ids_for_ple,
    int n,
    bool do_head,
    bool return_aux,
    int tail_aux_keep,
    float *out_aux,
    int *out_aux_rows,
    float *out_logits_opt,
    int32_t *out_tok
);

/* Single-token decode step (M=1 FULL_35L + 3-way HEAD or full logits). Automatically rebases if needed. */
int tripi_gemma4_step(
    TriPiGemma4Runner *r,
    int32_t tok,
    bool capture_aux,
    float *out_aux_1row,
    float *out_logits_opt,
    int32_t *out_tok
);

/* Speculative verification batch (`1 <= m_ver <= 12`, padded into nearest supported geom `{1,4,8,12}`).
 * Executes FULL_35L + 3-way HEAD on `[toks[0..m_ver-1]]`, returning `m_ver` target argmax tokens
 * (and optional `[m_ver, n_aux, H]` aux hidden states). Caller commits `n_commit` tokens via
 * `tripi_gemma4_commit_pos(r, n_commit)` (zero stale KV rollback!). */
int tripi_gemma4_verify_batch(
    TriPiGemma4Runner *r,
    const int32_t *toks,
    int m_ver,
    int32_t *out_ids,
    float *out_aux_opt,
    float *out_logits_opt
);

/* Advance physical KV position by `n_commit` after `tripi_gemma4_verify_batch()`. */
void tripi_gemma4_commit_pos(TriPiGemma4Runner *r, int n_commit);

/* Fused parallel top-k sampled logits (W2: avoids writing/reading 1 MiB FP32 logits buffer). */
typedef struct {
    int32_t        top_k;          /* 1..256 */
    float          repeat_penalty; /* <= 1.0001f means none */
    const int32_t *recent_ids;
    int            n_recent;
    int32_t       *out_ids;        /* caller buffer [top_k], sorted desc by (val, -id) */
    float         *out_vals;       /* caller buffer [top_k], sorted desc by (val, -id) */
    int32_t        n_out;
} TriPiG4Topk;

bool tripi_gemma4_has_fused_topk(const TriPiGemma4Runner *r);
bool tripi_gemma4_has_kv_min_pos(const TriPiGemma4Runner *r);
bool tripi_gemma4_has_attn_sculpt(const TriPiGemma4Runner *r);
int  tripi_gemma4_set_attn_sculpt(TriPiGemma4Runner *r, int32_t rope_shift,
                                  const float *doc_bias, int32_t doc_bias_len);
int  tripi_gemma4_update_doc_bias(TriPiGemma4Runner *r,
                                  const float *doc_bias, int32_t doc_bias_len);
void tripi_gemma4_clear_attn_sculpt(TriPiGemma4Runner *r);
int  tripi_gemma4_prefill_topk(
    TriPiGemma4Runner *r,
    const float *embeds_opt,
    const int32_t *ids,
    int n,
    TriPiG4Topk *topk
);
int  tripi_gemma4_step_topk(
    TriPiGemma4Runner *r,
    int32_t tok,
    TriPiG4Topk *topk
);
int  tripi_gemma4_head_last_topk(
    TriPiGemma4Runner *r,
    TriPiG4Topk *topk
);
void tripi_gemma4_slot_detach_active(TriPiGemma4Runner *r);
int  tripi_gemma4_step_penalized(
    TriPiGemma4Runner *r,
    int32_t tok,
    bool capture_aux,
    float *out_aux_1row,
    float repeat_penalty,
    const int32_t *recent_ids,
    int n_recent,
    int32_t *out_tok
);
int  tripi_gemma4_verify_batch_penalized(
    TriPiGemma4Runner *r,
    const int32_t *toks,
    int m_ver,
    float repeat_penalty,
    const int32_t *committed_recent,
    int n_committed,
    int32_t *out_ids,
    float *out_aux_opt
);

int tripi_gemma4_is_quarantined(const TriPiGemma4Runner *r);
int tripi_gemma4_last_error(const TriPiGemma4Runner *r);

/* Tier 2 #8: Live MKKV v1/v2 page injection into bounded-KV Gemma-4 DMA rings. */
typedef struct {
    int32_t injected_tokens;
    int32_t n_layers_written;
    double  dequant_ms;
    double  inject_ms;
} TriPiMkkvInjectStats;

/* Effective global RoPE parameters matching tripi_gemma4_inject_mkkv_v2(). */
double   tripi_gemma4_rope_theta_global(const TriPiGemma4Runner *r);
int      tripi_gemma4_global_rope_dim(const TriPiGemma4Runner *r);
int32_t  tripi_gemma4_own_lim(const TriPiGemma4Runner *r);
uint64_t tripi_gemma4_global_layer_mask(const TriPiGemma4Runner *r);

struct TriPiMkkvHydratedPage;

/* Register optional invalidation callback invoked on live MKKV export/capture. */
void tripi_gemma4_set_mkkv_export_hook(TriPiGemma4Runner *r,
                                       void (*fn)(void *ctx),
                                       void *ctx);

/* Return codes for tripi_gemma4_inject_mkkv_v2{,_ex,_hydrated}:
 *   0 : injection succeeded
 *  -1 : preflight rejection (live runner KV state untouched)
 *  -2 : runner quarantined (live runner KV state untouched)
 *  -3 : post-mutation DMA/dequant failure (touched layers scrubbed & runner reset) */
int tripi_gemma4_inject_mkkv_v2(
    TriPiGemma4Runner *r,
    const uint8_t *blob,
    size_t blob_len,
    int32_t pos_offset,
    TriPiMkkvInjectStats *out_stats,
    char *err,
    size_t err_cap
);

int tripi_gemma4_inject_mkkv_v2_ex(
    TriPiGemma4Runner *r,
    const uint8_t *blob,
    size_t blob_len,
    int32_t pos_offset,
    int64_t captured_token_origin,
    TriPiMkkvInjectStats *out_stats,
    char *err,
    size_t err_cap
);

/* Inject an already-validated, already-RoPE-rebased hydrated FP16 page directly into DMA rings
 * (zero re-parse, zero re-validate, zero re-dequant/RoPE). */
int tripi_gemma4_inject_mkkv_hydrated(
    TriPiGemma4Runner *r,
    const struct TriPiMkkvHydratedPage *hp,
    int32_t pos_offset,
    TriPiMkkvInjectStats *out_stats,
    char *err,
    size_t err_cap
);

int tripi_gemma4_capture_mkkv_v2(
    TriPiGemma4Runner *r,
    uint8_t scope_id,
    const uint8_t *layer_quants_v2,
    int32_t n_tokens,
    uint8_t **out_blob,
    size_t *out_len,
    char *err,
    size_t err_cap
);

/* W4/W9.1: Multi-slot KV state management and batched head/forward (exact per-slot parity vs B=1) */
#define TRIPI_G4_MAX_SLOTS 16
int tripi_gemma4_slot_reset(TriPiGemma4Runner *r, int slot_id);
int tripi_gemma4_slot_free(TriPiGemma4Runner *r, int slot_id);
int tripi_gemma4_slot_copy(TriPiGemma4Runner *r, int dst_slot, int src_slot);
int tripi_gemma4_slot_save_live(TriPiGemma4Runner *r, int slot_id);
int tripi_gemma4_slot_load_live(TriPiGemma4Runner *r, int slot_id);
int tripi_gemma4_batch_forward(
    TriPiGemma4Runner *r,
    int B,
    const int *slot_ids,
    const int *pos0s,
    const int *lens,
    const int32_t *flat_ids,
    int is_verify,
    int32_t *out_argmax_opt,
    float *out_h_final_opt
);
int tripi_gemma4_logits_row(TriPiGemma4Runner *r, const float *h_raw, float *out_logits);
int tripi_gemma4_head_batch_argmax(TriPiGemma4Runner *r, const float *h_rows, int M_tok, int32_t *out_ids);
int tripi_gemma4_head_batch_topk(TriPiGemma4Runner *r, const float *h_rows, int M_tok, TriPiG4Topk *reqs);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_GEMMA4_H */
