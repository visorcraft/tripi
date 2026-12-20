#ifndef TRIPI_V4_INTERNAL_H
#define TRIPI_V4_INTERNAL_H

#include "tripi_v4.h"
#include "tripi_arena.h"

#include <pthread.h>
#include <stdatomic.h>

typedef void (*TriPiV4TaskFn)(int tid, int nt, void *ctx);

struct TriPiRuntime {
    int             initialized;
    int             nt;
    int             cpu_ids[TRIPI_V4_MAX_THREADS];
    double          w_pref[TRIPI_V4_MAX_THREADS + 1];
    pthread_t       threads[TRIPI_V4_MAX_THREADS];

    pthread_mutex_t dispatch_mu;
    _Atomic int     gen;
    _Atomic int     done_cnt;
    _Atomic int     stop;
    TriPiV4TaskFn   fn;
    void           *ctx;

    pthread_mutex_t mu;
    pthread_cond_t  cv;
    _Atomic int     sleeping;

    uint64_t          ram_limit_bytes;
    uint64_t          cma_limit_bytes;
    _Atomic uint64_t  ram_used_bytes;
    _Atomic uint64_t  ram_peak_bytes;
    _Atomic uint64_t  cma_used_bytes;
    _Atomic uint32_t  live_models;
    _Atomic uint32_t  live_workspaces;
    _Atomic uint32_t  live_sequences;
    _Atomic uint32_t  live_snapshots;
};

struct TriPiModel {
    TriPiRuntime    *rt;
    TriPiModelSpec   spec;
    TriPiLayerDesc  *layers;
    TriPiAttnWeights *attn_w;
    TriPiFfnWeights  *ffn_w;
    float           *rope_cos;
    float           *rope_sin;
    float           *rope_cos_swa;
    float           *rope_sin_swa;
    uint32_t         max_heads;
    uint32_t         max_kv_heads;
    uint32_t         max_head_dim;
    uint32_t         max_ff;
    uint32_t         max_experts;
    uint32_t         max_topk;
    uint32_t         rope_rot_dim;
    uint64_t         allocated_bytes;
};

struct TriPiWorkspace {
    TriPiRuntime   *rt;
    TriPiModel     *model;
    uint32_t        max_tokens;
    float          *x_buf;
    float          *h_buf;
    float          *q_buf;
    float          *qg_buf;
    float          *k_buf;
    float          *v_buf;
    float          *attn_buf;
    float          *o_buf;
    float          *gate_buf;
    float          *up_buf;
    float          *moe_out;
    float          *router_in;
    float          *router_logits;
    float          *sm_slot_out;
    float          *conv_in;
    float          *conv_mid;
    float          *gdn_qkv;
    float          *gdn_z;
    float          *gdn_alpha;
    float          *gdn_beta;
    float          *gdn_out;
    void           *q8k_buf;      // [max_tokens, max_k/256] TriPiQ8KBlock
    void           *q80_buf;      // [max_tokens, max_k/32]  TriPiQ80Block
    uint32_t           max_k;
    uint64_t           allocated_bytes;
    TriPiArena        *batch_arena;
    TriPiWorkerScratch worker_scratch;
    TriPiMemLedger     mem_ledger;
    int                accounted;
};

struct TriPiSequence {
    TriPiRuntime   *rt;
    TriPiModel     *model;
    uint32_t        capacity;
    uint32_t        position;
    TriPiKvFormat   k_fmt;
    TriPiKvFormat   v_fmt;
    uint64_t        rng_state;
    TriPiKvCache   *kv;           // [n_layers]
    float         **conv_state;   // [n_layers] ShortConv or GDN conv
    float         **gdn_state;    // [n_layers] GDN [NV*DK*DV]
    float          *last_hidden;  // [H]
    uint64_t        allocated_bytes;
};

struct TriPiSnapshot {
    TriPiRuntime   *rt;
    TriPiModel     *model;
    uint32_t        position;
    TriPiKvFormat   k_fmt;
    TriPiKvFormat   v_fmt;
    uint64_t        rng_state;
    uint32_t        n_layers;
    void          **k_data;       // [n_layers] deep copy of prefix [0..position)
    void          **v_data;       // [n_layers]
    size_t         *k_bytes;
    size_t         *v_bytes;
    float         **conv_state;   // [n_layers]
    float         **gdn_state;    // [n_layers]
    size_t         *conv_bytes;
    size_t         *gdn_bytes;
    float          *last_hidden;  // [H]
    uint64_t        allocated_bytes;
};

void *tripi_v4_alloc(TriPiRuntime *rt, size_t nbytes);
void  tripi_v4_free(TriPiRuntime *rt, void *ptr, size_t nbytes);
void  tripi_v4_parallel(TriPiRuntime *rt, TriPiV4TaskFn fn, void *ctx);
void  tripi_v4_split_range(const TriPiRuntime *rt, int tid, int total, int align, int *lo, int *hi);

#endif // TRIPI_V4_INTERNAL_H
