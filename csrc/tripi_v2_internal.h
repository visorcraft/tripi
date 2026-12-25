#ifndef TRIPI_V2_INTERNAL_H
#define TRIPI_V2_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

typedef void (*V2TaskFn)(int tid, int nt, void *ctx);

void v2_parallel(V2TaskFn fn, void *ctx);
int  v2_pool_active_nt(void);

typedef struct {
    const float  *q_all;    // [M, NH * HD]
    const void   *k_cache;  // [cap, NKV, kv_head_bytes] (FP16 or Q8_0)
    const void   *v_cache;  // [cap, NKV, kv_head_bytes] (FP16 or Q8_0)
    float        *out_all;  // [M, NH * HD]
    int           NH, NKV, HD, M, pos0, swa_window;
    float         scale;
    int           kv_sinks; // 0 = standard SWA/full; >0 = keep permanent anchors [0..kv_sinks) + recent [pos-(W-sinks)+1..pos]
    int           q_stride; // 0 => NH * HD (contiguous Q); >0 => strided Q row (e.g. fused QKV zero-copy)
    int           attn_mode; // 0 = causal, 1 = all-visible block [0..pos0+M), 2 = custom block_mask [M, M]
    const uint8_t *block_mask; // [M * bm_stride] when attn_mode == 2
    int           bm_stride;
    int           kv_type;       // 0 = FP16, 1 = Q8_0
    int           kv_ring_cap;   // 0 = linear [0..tmax), >0 = physically bounded ring capacity
    int           kv_ring_sinks; // permanent sink prefix preserved in [0..kv_ring_sinks)
} V2AttnCtx;

#define V2_FD_MAX_SPLITS 4
#define V2_FD_MAX_NH     64
#define V2_FD_MAX_HD     512
#define V2_F22_TILE      128

extern float g_v2_fd_o[V2_FD_MAX_SPLITS * V2_FD_MAX_NH * V2_FD_MAX_HD];
extern float g_v2_fd_m[V2_FD_MAX_SPLITS * V2_FD_MAX_NH];
extern float g_v2_fd_l[V2_FD_MAX_SPLITS * V2_FD_MAX_NH];

void v2_fd_lock(void);
void v2_fd_unlock(void);
void v2_fd_merge_heads(float *out_all, int NH, int HD, int splits);
void v2_run_attn(V2AttnCtx *ac);

static inline int v2_validate_batch_slots(int B, int max_batch, int max_slots, const int32_t *sids) {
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

#endif /* TRIPI_V2_INTERNAL_H */
