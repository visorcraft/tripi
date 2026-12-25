#ifndef TRIPI_V4_INTERNAL_H
#define TRIPI_V4_INTERNAL_H

#include "tripi_v4.h"
#include "tripi_arena.h"
#include "tripi_executor.h"

#include <pthread.h>
#include <stdatomic.h>

typedef void (*TriPiV4TaskFn)(int tid, int nt, void *ctx);

#define TRIPI_V4_FD_MAX_SPLITS 4
#define TRIPI_V4_FD_MAX_NH     64
#define TRIPI_V4_FD_MAX_HD     512
#define TRIPI_V4_FD_TILE       128

/* Per-workspace / per-handle Flash-Decode split-KV reduction scratch (zero globals!). */
typedef struct {
    float  *o;            /* [max_splits * max_nh * max_hd], 64B aligned */
    float  *m;            /* [max_splits * max_nh], 64B aligned */
    float  *l;            /* [max_splits * max_nh], 64B aligned */
    int     max_splits;
    int     max_nh;
    int     max_hd;
    size_t  owned_bytes;  /* >0 when allocated via tripi_v4_fd_scratch_init, 0 when arena-backed */
    int     arena_backed;
} TriPiV4FlashDecodeScratch;

struct TriPiV4AttnParams;

struct TriPiRuntime {
    int             initialized;
    _Atomic int     nt;         /* currently active worker count (1..n_spawned) */
    int             n_spawned;  /* spawned worker count (1..TRIPI_V4_MAX_THREADS) */
    int             cpu_ids[TRIPI_V4_MAX_THREADS];
    TriPiExecutor  *exec;

    /* Handle-scoped caller CPU affinity guards (zero global/TLS slot leaks). */
    pthread_mutex_t aff_mu;
    int             aff_mu_init;
    void           *aff_entries;
    size_t          aff_len;
    size_t          aff_cap;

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
    uint32_t                  max_k;
    uint64_t                  allocated_bytes;
    TriPiArena               *batch_arena;
    TriPiWorkerScratch        worker_scratch;
    TriPiV4FlashDecodeScratch fd;
    TriPiMemLedger            mem_ledger;
    int                       accounted;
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

TriPiExecutor *tripi_runtime_executor(TriPiRuntime *rt);

void *tripi_v4_alloc(TriPiRuntime *rt, size_t nbytes);
void  tripi_v4_free(TriPiRuntime *rt, void *ptr, size_t nbytes);
void  tripi_v4_parallel(TriPiRuntime *rt, TriPiV4TaskFn fn, void *ctx);
int   tripi_v4_parallel_nt(TriPiRuntime *rt, TriPiV4TaskFn fn, void *ctx);
void  tripi_v4_split_range(const TriPiRuntime *rt, int tid, int total, int align, int *lo, int *hi);
void  tripi_v4_split_range_nt(const TriPiRuntime *rt, int tid, int nt, int total, int align, int *lo, int *hi);

/* Standalone Flash-Decode scratch lifecycle (for family handles outside TriPiWorkspace). */
int   tripi_v4_fd_scratch_init(TriPiV4FlashDecodeScratch *fd, int max_splits, int max_nh, int max_hd);
int   tripi_v4_fd_scratch_ensure(TriPiV4FlashDecodeScratch *fd, int min_splits, int min_nh, int min_hd);
void  tripi_v4_fd_scratch_free(TriPiV4FlashDecodeScratch *fd);

/* Internal attention & Flash-Decode entrypoints parameterized by explicit runtime + fd scratch. */
void  tripi_v4_fd_merge_heads(const TriPiV4FlashDecodeScratch *fd, float *out_all, int NH, int HD, int splits);
int   tripi_v4_attn_exec(TriPiRuntime *rt, TriPiV4FlashDecodeScratch *fd, const struct TriPiV4AttnParams *params);
int   tripi_v4_attn_exec_m1_paged(
    TriPiRuntime *rt, TriPiV4FlashDecodeScratch *fd, const struct TriPiV4AttnParams *params,
    const uint32_t *selected_full_pages, uint32_t n_selected_full
);

static inline int tripi_v4_validate_batch_slots(int B, int max_batch, int max_slots, const int32_t *sids) {
    if (B <= 0 || max_batch <= 0 || max_slots <= 0 || B > max_batch || !sids) return -1;
    if (max_slots <= 64) {
        uint64_t seen = 0;
        for (int b = 0; b < B; b++) {
            int sid = sids[b];
            if (sid < 0 || sid >= max_slots) return -2;
            uint64_t bit = 1ULL << (unsigned)sid;
            if (seen & bit) return -3;
            seen |= bit;
        }
        return 0;
    }
    for (int b = 0; b < B; b++) {
        int sid = sids[b];
        if (sid < 0 || sid >= max_slots) return -2;
        for (int j = 0; j < b; j++) {
            if (sids[j] == sid) return -3;
        }
    }
    return 0;
}

static inline int v4_validate_batch_slots(int B, int max_batch, int max_slots, const int32_t *sids) {
    return tripi_v4_validate_batch_slots(B, max_batch, max_slots, sids);
}

#endif // TRIPI_V4_INTERNAL_H
