/*
 * tripi_dense27b.h - Pure-C 3-Way Cooperative Dense-27B Engine
 * (Zhouyi V3 NPU TNPU0002 + 7x Cortex-A720 + Mali-G720 GPU Head).
 *
 * Supports 64-layer Hybrid GDN + Gated Full-Attention Dense-27B architectures:
 *   - Ternary-Bonsai-2.5-27B PQ2_0 (NPU tern + on-NPU 1024-pt FWHT Hadamard || A720 SMMLA)
 *   - Qwen3.8-27B UD-Q4_K_M        (NPU q4t 4.125 bpw || A720 USMMLA)
 */
#ifndef TRIPI_DENSE27B_H
#define TRIPI_DENSE27B_H

#include "tripi_gguf.h"
#include "tripi_npu.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TriPiDense27BRunner TriPiDense27BRunner;
struct TriPiRuntime;
struct TriPiV4Moe;

typedef struct {
    uint64_t chunks_run;
    uint64_t layers_run;
    uint64_t npu_jobs_submitted;
    uint64_t npu_jobs_completed;
    double   attn_s;
    double   wo_s;
    double   ffn_wall_s;
    double   cpu_ffn_s;
    double   npu_exec_s;
    double   exposed_npu_wait_s;
    double   merge_s;
} TriPiDense27BStats;

/* Open & validate TNPU0002 Dense-27B runner against loaded GGUF geometry and tensor types.
 * m1_cpu_override: -1 = auto (CPU M=1 for Bonsai tern, hetero for q4t), 0 = hetero M=1, 1 = CPU M=1. */
TriPiDense27BRunner *tripi_dense27b_open(
    const char *npu_cache_dir,
    const TriPiGguf *gguf,
    int model_nl,
    int model_H,
    int model_FF,
    int m1_cpu_override,
    char *err_buf,
    size_t err_cap
);

void tripi_dense27b_attach_v4(TriPiDense27BRunner *r, struct TriPiRuntime *rt, struct TriPiV4Moe *moe);
void tripi_dense27b_set_phase_threads(TriPiDense27BRunner *r, int prefill_threads, int decode_threads);
void tripi_dense27b_close(TriPiDense27BRunner *r);

void tripi_dense27b_info(const TriPiDense27BRunner *r, TriPiNpuDenseInfo *out);
void tripi_dense27b_stats(const TriPiDense27BRunner *r, TriPiDense27BStats *out);
void tripi_dense27b_reset_stats(TriPiDense27BRunner *r);
bool tripi_dense27b_uses_cpu_m1(const TriPiDense27BRunner *r);
void tripi_dense27b_set_cpu_m1(TriPiDense27BRunner *r, bool use_cpu_m1);
int  tripi_dense27b_is_quarantined(const TriPiDense27BRunner *r);
int  tripi_dense27b_last_error(const TriPiDense27BRunner *r);

/* Deterministic unsupported-M decomposition for prefill chunks (e.g. 5->4+1, 7->6+1, 49->48+1).
 * Returns number of chunks written into out_chunks, or -1 on error. */
int tripi_dense27b_plan_chunks(const TriPiDense27BRunner *r, int n, int *out_chunks, int max_chunks);

/* Smallest supported NPU geometry g >= n for single-pass speculative verification, or -1 if n > max_geom. */
int tripi_dense27b_pick_verify_geom(const TriPiDense27BRunner *r, int n);

/* Execute a single logical chunk of n tokens (ids OR embeds_opt) at pos0 through all 64 layers.
 * Automatically zero-pads rows [n..m_geom) on NPU while keeping CPU/KV/GDN/aux strictly on [0..n). */
int tripi_dense27b_forward_chunk(
    TriPiDense27BRunner *r,
    const int32_t *ids_opt,
    const float *embeds_opt,
    int n,
    int pos0
);

/* Prefill arbitrary length n tokens (decomposed cleanly across supported NPU geometries).
 * Optionally captures per-token all_h_norm [n * H] and/or aux [n * n_aux * H] across chunks. */
int tripi_dense27b_prefill(
    TriPiDense27BRunner *r,
    const int32_t *ids_opt,
    const float *embeds_opt,
    int n,
    int pos0,
    float *out_x_raw,
    float *out_h_norm,
    float *out_all_h_opt,
    float *out_all_aux_opt,
    int n_aux
);

/* Single-token decode step (respects independent M=1 CPU vs hetero policy). */
int tripi_dense27b_body_step(
    TriPiDense27BRunner *r,
    int32_t tok,
    int pos,
    float *out_x_raw,
    float *out_h_norm
);

/* Speculative verification pass for m_ver tokens (1..max_geom) in ONE coherent spec_capture transaction.
 * Writes normalized hidden states [m_ver * H] to out_h_all (required). Caller runs head (CPU or GPU+CPU). */
int tripi_dense27b_verify_body(
    TriPiDense27BRunner *r,
    const int32_t *toks,
    int m_ver,
    int pos0,
    float *out_h_all
);

/* Multi-slot batched forward (B=1..8) using Zhouyi V3 NPU FFN + 7x Cortex-A720 cooperation.
 * Caller handles head (GPU+CPU or CPU) when out_argmax_opt is NULL. Returns 0 on success. */
int tripi_dense27b_batch_forward(
    TriPiDense27BRunner *r,
    int B,
    const int32_t *slot_ids,
    const int32_t *pos0s,
    const int32_t *lens,
    const int32_t *flat_ids,
    int is_verify,
    int emit_all_h,
    float *out_h_final_opt,
    int32_t *out_argmax_opt
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_DENSE27B_H */
