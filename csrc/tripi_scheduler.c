/*
 * tripi_scheduler.c - Single-Owner Continuous Batching Scheduler (B=1..8),
 *                     Immutable Split-Prefix Checkpoints, and Non-Blocking Backpressured SSE.
 */
#define _GNU_SOURCE

#include "tripi_scheduler.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_gemma4.h"
#include "tripi_grammar.h"
#include "tripi_head_select.h"
#include "tripi_pixel.h"
#include "tripi_pld.h"
#include "tripi_prefix_index.h"
#include "tripi_sampler_ext.h"
#include "tripi_stop_match.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_v4.h"
#include "tripi_v4_families.h"
#include "tripi_qwen4_mhsp.h"

/* Weak linkage for the T2B-1 engine-side hybrid-state wrappers so partial-linkage
 * host unit harnesses (test-sched-unit, test-sched-fairness-unit, ...) keep linking
 * without Makefile edits while full binaries link tripi_engine_c.c. */
#if defined(__GNUC__)
extern int tripi_engine_nh_chsp_restore(struct TriPiEngine *eng, const uint8_t *buf, size_t len,
                                     const uint8_t expected_model_fp[32],
                                     const uint8_t expected_tok_fp[32],
                                     const uint8_t expected_adapter_fp[32],
                                     char *err, size_t err_cap) __attribute__((weak));
extern void   tripi_engine_nh_chsp_reset(struct TriPiEngine *eng) __attribute__((weak));
extern int32_t tripi_engine_nh_chsp_pos(const struct TriPiEngine *eng) __attribute__((weak));
extern int tripi_engine_q4_mhsp_restore(struct TriPiEngine *eng, const uint8_t *buf, size_t len,
                                     const uint8_t expected_model_fp[32],
                                     const uint8_t expected_tok_fp[32],
                                     const uint8_t expected_adapter_fp[32],
                                     int *out_n_pos, char *err, size_t err_cap) __attribute__((weak));
extern void tripi_engine_q4_mhsp_reset_slot(struct TriPiEngine *eng) __attribute__((weak));
extern __typeof__(tripi_engine_set_mrope)                   tripi_engine_set_mrope                   __attribute__((weak));
extern __typeof__(tripi_engine_clear_mrope)                 tripi_engine_clear_mrope                 __attribute__((weak));
extern __typeof__(tripi_engine_prefill_embeds_ex)           tripi_engine_prefill_embeds_ex           __attribute__((weak));
extern __typeof__(tripi_engine_generate_embeds_resume_opts) tripi_engine_generate_embeds_resume_opts __attribute__((weak));
extern __typeof__(tripi_v4_moe_slot_save)                   tripi_v4_moe_slot_save                   __attribute__((weak));
extern __typeof__(tripi_v4_moe_slot_load)                   tripi_v4_moe_slot_load                   __attribute__((weak));
#endif

/* Weak linkage for optional R7 prefix index, E5 grammar, and X2 extended sampler symbols
 * so partial-linkage host unit harnesses (test-sched-fairness-unit, test-server-models-unit,
 * test-req-opts-unit, etc.) link cleanly without Makefile edits while full binaries link all. */
#if defined(__GNUC__)
extern __typeof__(tripi_prefix_index_config_default)     tripi_prefix_index_config_default     __attribute__((weak));
extern __typeof__(tripi_prefix_index_open)               tripi_prefix_index_open               __attribute__((weak));
extern __typeof__(tripi_prefix_index_close)              tripi_prefix_index_close              __attribute__((weak));
extern __typeof__(tripi_prefix_index_publish)            tripi_prefix_index_publish            __attribute__((weak));
extern __typeof__(tripi_prefix_index_find_longest)       tripi_prefix_index_find_longest       __attribute__((weak));
extern __typeof__(tripi_prefix_index_lease_read_payload) tripi_prefix_index_lease_read_payload __attribute__((weak));
extern __typeof__(tripi_prefix_index_lease_release)      tripi_prefix_index_lease_release      __attribute__((weak));

extern __typeof__(tripi_grammar_limits_default)          tripi_grammar_limits_default          __attribute__((weak));
extern __typeof__(tripi_grammar_compile)                 tripi_grammar_compile                 __attribute__((weak));
extern __typeof__(tripi_grammar_destroy)                 tripi_grammar_destroy                 __attribute__((weak));
extern __typeof__(tripi_grammar_validate_stops)          tripi_grammar_validate_stops          __attribute__((weak));
extern __typeof__(tripi_grammar_vocab_create_fn)         tripi_grammar_vocab_create_fn         __attribute__((weak));
extern __typeof__(tripi_grammar_vocab_destroy)           tripi_grammar_vocab_destroy           __attribute__((weak));
extern __typeof__(tripi_grammar_state_create)            tripi_grammar_state_create            __attribute__((weak));
extern __typeof__(tripi_grammar_state_destroy)           tripi_grammar_state_destroy           __attribute__((weak));
extern __typeof__(tripi_grammar_state_advance_token)     tripi_grammar_state_advance_token     __attribute__((weak));
extern __typeof__(tripi_grammar_can_accept_eos)          tripi_grammar_can_accept_eos          __attribute__((weak));
extern __typeof__(tripi_grammar_state_finish)            tripi_grammar_state_finish            __attribute__((weak));
extern __typeof__(tripi_grammar_allow_ctx_prepare)       tripi_grammar_allow_ctx_prepare       __attribute__((weak));
extern __typeof__(tripi_grammar_allow_token)             tripi_grammar_allow_token             __attribute__((weak));

extern __typeof__(tripi_penalty_window_init)             tripi_penalty_window_init             __attribute__((weak));
extern __typeof__(tripi_penalty_window_destroy)          tripi_penalty_window_destroy          __attribute__((weak));
extern __typeof__(tripi_penalty_window_push)             tripi_penalty_window_push             __attribute__((weak));
extern __typeof__(tripi_engine_sample_ex)                tripi_engine_sample_ex                __attribute__((weak));
extern __typeof__(tripi_engine_sample_ex_window)         tripi_engine_sample_ex_window         __attribute__((weak));
extern __typeof__(tripi_advanced_sampler_params_default) tripi_advanced_sampler_params_default __attribute__((weak));
extern __typeof__(tripi_mirostat_v2_state_init)          tripi_mirostat_v2_state_init          __attribute__((weak));
extern __typeof__(tripi_engine_sample_advanced)          tripi_engine_sample_advanced          __attribute__((weak));
extern __typeof__(tripi_engine_set_lora_scale_mult)      tripi_engine_set_lora_scale_mult      __attribute__((weak));

extern __typeof__(tripi_tok_vocab_size)                  tripi_tok_vocab_size                  __attribute__((weak));
extern __typeof__(tripi_tok_bos_id)                      tripi_tok_bos_id                      __attribute__((weak));
extern __typeof__(tripi_tok_pad_id)                      tripi_tok_pad_id                      __attribute__((weak));
extern __typeof__(tripi_tok_mask_id)                     tripi_tok_mask_id                     __attribute__((weak));
extern __typeof__(tripi_tok_mode)                        tripi_tok_mode                        __attribute__((weak));
extern __typeof__(tripi_sdec_push)                       tripi_sdec_push                       __attribute__((weak));

extern __typeof__(tripi_mkkv_sculpt_build_precite_bias)  tripi_mkkv_sculpt_build_precite_bias  __attribute__((weak));
extern __typeof__(tripi_gemma4_set_attn_sculpt)          tripi_gemma4_set_attn_sculpt          __attribute__((weak));
extern __typeof__(tripi_gemma4_clear_attn_sculpt)        tripi_gemma4_clear_attn_sculpt        __attribute__((weak));
extern __typeof__(tripi_gemma4_inject_mkkv_v2_ex)        tripi_gemma4_inject_mkkv_v2_ex        __attribute__((weak));
extern __typeof__(tripi_gemma4_inject_mkkv_hydrated)     tripi_gemma4_inject_mkkv_hydrated     __attribute__((weak));
extern __typeof__(tripi_v4_moe_inject_mkkv_v2_ex)        tripi_v4_moe_inject_mkkv_v2_ex        __attribute__((weak));
extern __typeof__(tripi_v4_moe_inject_mkkv_hydrated)     tripi_v4_moe_inject_mkkv_hydrated     __attribute__((weak));
extern __typeof__(tripi_v4_moe_mkkv_model_fp)            tripi_v4_moe_mkkv_model_fp            __attribute__((weak));
extern __typeof__(tripi_v4_moe_set_mkkv_model_fp)        tripi_v4_moe_set_mkkv_model_fp        __attribute__((weak));
extern __typeof__(tripi_v4_moe_reset_kv)                 tripi_v4_moe_reset_kv                 __attribute__((weak));
#endif

static double sched_mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t sched_mono_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t sched_mono_ms(void) {
    return sched_mono_ns() / 1000000ULL;
}

static struct timespec sched_ns_to_timespec(uint64_t ns) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ns / 1000000000ULL);
    ts.tv_nsec = (long)(ns % 1000000000ULL);
    return ts;
}

static void sched_cond_init_monotonic(pthread_cond_t *cv) {
    pthread_condattr_t attr;
    pthread_condattr_init(&attr);
    (void)pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    pthread_cond_init(cv, &attr);
    pthread_condattr_destroy(&attr);
}

static int min_i(int a, int b) { return (a < b) ? a : b; }
static int max_i(int a, int b) { return (a > b) ? a : b; }

static size_t read_mem_available_bytes(void) {
    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 4ULL << 30;
    char buf[2048];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return 4ULL << 30;
    buf[n] = '\0';
    const char *p = strstr(buf, "MemAvailable:");
    if (!p) return 4ULL << 30;
    p += 13;
    while (*p == ' ' || *p == '\t') p++;
    char *endp = NULL;
    unsigned long long kb = strtoull(p, &endp, 10);
    if (endp == p) return 4ULL << 30;
    return (size_t)kb * 1024u;
}

/* ============================================================================
 * Per-Request Non-Blocking Backpressured SSE Queue + Dual Refcounting
 *
 * W9.3: the queue is a byte ring plus a fragment-index ring owned by the request and allocated
 * once at request start. A pushed fragment is never malloc'd individually; both rings only grow
 * geometrically (and never shrink) if the sizing heuristic is exceeded.
 * ============================================================================ */
typedef struct {
    size_t   off;      /* start offset of the fragment in sse_buf */
    uint32_t len;
    int32_t  tok_id;
} SseFrag;

#define SSE_RING_MIN_BYTES   (64u << 10)  /* smallest byte ring */
#define SSE_RING_MAX_BYTES   (4u << 20)   /* largest byte ring allocated up front */
#define SSE_RING_SLACK_BYTES 4096u        /* > largest token piece (1024), so the hard-water cancel fires first */
#define SSE_FRAG_INIT_CAP    4096u        /* initial fragment-index entries (power of two) */
#define SSE_DRAIN_SLICE_FRAGS 256u        /* fragments detached per lock acquisition by drain_chunks */
#define SSE_DRAIN_SLICE_BYTES 8192u       /* byte budget of the drain scratch (incl. NUL per fragment) */

/* Fixed inline tenant table: max 256 queued/pending + max 64 active = 320 simultaneous
 * live tenants per scheduler. Zero per-submit heap allocations, no 256-slot table doubling. */
#define TRIPI_SCHED_MAX_TENANTS      (TRIPI_SCHED_MAX_QUEUED_CAP + TRIPI_SCHED_MAX_CAP_BATCH)
#define TRIPI_SCHED_TENANT_BITWORDS  ((TRIPI_SCHED_MAX_TENANTS + 63) / 64)

typedef enum {
    REQ_STATE_UNPUBLISHED = 0,
    REQ_STATE_QUEUED      = 1,
    REQ_STATE_ACTIVE      = 2,
    REQ_STATE_FINISHED    = 3,
} ReqQueueState;

typedef enum {
    SCHED_SEL_ANY          = 0, /* Idle scheduler: any request eligible */
    SCHED_SEL_BATCH_COMPAT = 1, /* Active continuous batch: only batch-eligible heads; drain if winner incompatible */
    SCHED_SEL_PIXELLM      = 2, /* PixelLM batcher: any PixelLM request */
} SchedSelectMode;

typedef struct {
    bool     in_use;
    char     tenant_id[TRIPI_SCHED_TENANT_ID_MAX];
    int      pending_count;     /* Pre-publication in-flight submit() allocations */
    int      queued_count;      /* Published entries currently linked in wait queue */
    int      active_count;      /* Entries currently running (single_active or active[]) */
    int      queued_by_prio[3]; /* [0]=BATCH, [1]=NORMAL, [2]=INTERACTIVE */
    uint64_t last_served_seq;   /* Monotonic fairness cursor for equal-priority rotation */
} SchedTenantSlot;

struct TriPiSchedReq {
    atomic_int         refcount;
    uint64_t           req_gen;
    TriPiScheduler    *owner;

    /* Immutable input payload (owned copy) */
    int32_t           *prompt_ids;
    float             *prompt_embeds;
    int32_t           *prompt_mrope_pos;
    int32_t            prompt_mrope_delta;
    int32_t            prompt_mrope_sec[3];
    int32_t            n_prompt;
    int32_t            prefix_len;
    int32_t            restored_prefix_len;
    TriPiPrefixIdentity prefix_id;
    char               ctx_key[TRIPI_SHA256_HEX];
    char               prefix_key[TRIPI_SHA256_HEX];
    bool               pin_checkpoint;
    bool               save_turn_checkpoint;
    bool               stream;
    TriPiGenParams     gp;
    TriPiReqOptions    opts;
    char             **stop_copies;
    const char       **stop_ptrs;
    int                n_stops;

    /* Runtime decode state (owned exclusively by inference thread while active) */
    int                slot_id;
    int32_t            pf_done;
    int32_t            pos;
    int32_t            cur_tok;
    bool               have_cur_tok;
    bool               prefix_hit;
    bool               prefix_saved;
    bool               checked_prefix;
    uint8_t           *mkkv_v2_blob;
    const uint8_t     *mkkv_v2_ref_blob;
    void              *mkkv_v2_ref;
    void              *mkkv_v2_ref_ctx;
    void             (*mkkv_v2_ref_release)(void *ctx, void *ref);
    size_t             mkkv_v2_len;
    int32_t            mkkv_pos_offset;
    int64_t            mkkv_captured_token_origin;
    const void        *mkkv_hydrated_page;
    void              *mkkv_hydrated_ctx;
    void             (*mkkv_hydrated_release)(void *ctx, void *page);
    bool               mkkv_hydrated_borrow_pending;
    /* T2B-1 hybrid-state continuation payload (ref transfers only on publication) */
    uint8_t           *hybrid_state_blob;
    const uint8_t     *hybrid_state_ref_blob;
    void              *hybrid_state_ref;
    void              *hybrid_state_ref_ctx;
    void             (*hybrid_state_ref_release)(void *ctx, void *ref);
    bool               hybrid_borrow_pending;
    size_t             hybrid_state_len;
    int32_t            hybrid_state_n_pos;
    int                hybrid_state_family;
    uint8_t            hybrid_expected_model_fp[32];
    uint8_t            hybrid_expected_tok_fp[32];
    uint8_t            hybrid_expected_adapter_fp[32];
    bool               hybrid_restored;
    double             hybrid_inject_ms;
    int32_t           *literal_hint_ids;
    int32_t            literal_hint_len;
    bool               mkkv_injected;
    int32_t            mkkv_tokens;
    double             mkkv_dequant_ms;
    double             mkkv_inject_ms;
    bool               has_mkkv_attn_sculpt;
    TriPiMkkvAttnSculpt mkkv_attn_sculpt;
    bool               mkkv_cite_lock_triggered;
    char               mkkv_cited_chunk_id[TRIPI_MKKV_CHUNK_ID_MAX_LEN + 1u];
    int                pinned_entry_idx; /* >= 0 while holding a checkpoint pin */
    uint64_t           rng_state;
    TriPiStreamDecoder sdec;
    TriPiStopMatcher   stop_matcher;
    int                tool_closes;
    char               tool_carry[16];
    size_t             tool_carry_len;
    TriPiPixelState   *pixel_state;
    int32_t           *gen_ids;
    int                n_gen;
    int                gen_cap;
    double             t_submit;
    double             t_pf_start;
    double             t_pf_end;
    double             t_last_tok;
    double            *itl_ms;
    int                n_itl;
    int                itl_cap;
    int32_t            passes;
    int32_t            drafted;
    int32_t            accepted;
    int32_t            pld_accepted;

    /* Per-request E4 / E5 / X2 extended sampler & grammar state (zero-alloc on legacy fast path) */
    bool                       has_ext_sampling;
    bool                       ext_state_inited;
    bool                       ext_state_failed;
    bool                       has_penalty_win;
    TriPiPenaltyWindow         penalty_win;
    bool                       has_adv_sampler;
    TriPiAdvancedSamplerParams adv_params;
    TriPiMirostatV2State       mirostat_st;
    bool                       has_grammar;
    TriPiGrammar              *grammar;
    TriPiGrammarVocab         *gvocab;
    TriPiGrammarState         *gstate;
    TriPiGrammarAllowCtx       gallow;
    bool                       grammar_hit_eos;
    bool                       has_last_sample_res;
    TriPiSampleResult          last_sample_res;

    /* Bounded SSE output queue + completion state (protected by mu) */
    pthread_mutex_t    mu;
    pthread_cond_t     done_cv;
    pthread_cond_t     drain_cv;
    int                wake_efd;
    /* W9.3 ring storage (protected by mu). sse_buf[0..sse_cap) holds fragment bytes; sse_frag is a
     * power-of-two index ring addressed by (sse_fhead + i) & (sse_fcap - 1). */
    uint8_t           *sse_buf;
    size_t             sse_cap;        /* 0 until allocated */
    size_t             sse_wpos;       /* write cursor: offset of the next free byte */
    SseFrag           *sse_frag;
    uint32_t            sse_fcap;      /* 0 until allocated; power of two */
    uint32_t            sse_fhead;     /* free-running index of the oldest queued fragment */
    uint32_t            sse_fcount;    /* queued fragments */
    size_t             queued_bytes;   /* bytes currently stored in sse_buf */
    size_t             high_water_bytes;
    size_t             hard_water_bytes;
    int                stall_deadline_ms;
    bool               paused;
    uint64_t           paused_since_ms;
    bool               client_closed;
    bool               cancelled;
    bool               timed_out;
    bool               done;
    int                status_rc;
    TriPiSchedFinishReason finish_reason;
    char               cancel_reason[32];
    TriPiGenStats      stats;

    /* S1 fairness, tenant, deadline & single-terminal-owner state (protected by owner->mu;
     * priority and tenant_id are immutable after creation). */
    TriPiSchedPriority     priority;
    char                   tenant_id[TRIPI_SCHED_TENANT_ID_MAX];
    int                    tenant_idx;
    uint64_t               enqueued_seq;
    uint64_t               deadline_ns;
    bool                   has_deadline;
    ReqQueueState          q_state;
    bool                   terminal_claimed;
    bool                   in_wait_queue;
    struct TriPiSchedReq  *q_prev;
    struct TriPiSchedReq  *q_next;
};

typedef struct {
    bool      valid;
    bool      complete;
    int       slot_id;
    int       pin_count;
    uint64_t  lru_tick;
    char      ctx_key_hex[TRIPI_SHA256_HEX];
    char      key_hex[TRIPI_SHA256_HEX];
    int32_t  *tokens;
    int32_t   n_tokens;
    bool      is_recurrent;
} PrefixEntry;

typedef struct {
    int (*fn)(void *ctx);
    void *ctx;
    int   rc;
    bool  started;
    bool  done;
} ExclusiveJob;

#define DISK_CKPT_INDEX_CAP          64
#define DISK_PREFETCH_SLOTS          8
#define DISK_CKPT_MAX_PENDING_BYTES  (512ULL << 20) /* 512 MiB byte-bounded async I/O queue */

enum {
    DISK_JOB_SAVE     = 1,
    DISK_JOB_PREFETCH = 2,
};

typedef struct {
    bool      valid;
    bool      on_disk;
    uint64_t  lru_tick;
    char      ctx_key_hex[TRIPI_SHA256_HEX];
    char      key_hex[TRIPI_SHA256_HEX];
    int32_t  *tokens;
    int32_t   n_tokens;
    uint64_t  file_bytes;
} DiskCkptIndexEntry;

typedef struct {
    bool      valid;
    bool      ready;
    uint64_t  req_gen;
    char      key_hex[TRIPI_SHA256_HEX];
    int32_t   n_tokens;
    int       load_rc;      /* 1 = valid blob ready, 0 = ENOENT, -1 = corrupt/rejected */
    uint8_t  *blob;
    size_t    blob_sz;
    uint64_t  file_bytes;
} DiskPrefetchSlot;

typedef struct DiskCkptJob {
    int                 kind;
    uint64_t            req_gen;
    uint64_t            save_seq;
    char                ctx_key_hex[TRIPI_SHA256_HEX];
    char                key_hex[TRIPI_SHA256_HEX];
    int32_t            *tokens;
    int32_t             n_tokens;
    uint8_t            *blob;
    size_t              blob_sz;
    uint64_t            queued_bytes;
    struct DiskCkptJob *next;
} DiskCkptJob;

struct TriPiScheduler {
    TriPiEngine          *eng;
    TriPiEngineInfo       info;
    TriPiSchedulerConfig  cfg;

    pthread_t             thread;
    bool                  thread_started;
    pthread_t             timer_thread;
    bool                  timer_thread_started;

    pthread_mutex_t       mu;
    pthread_cond_t        wake_cv;
    pthread_cond_t        excl_cv;
    pthread_cond_t        timer_cv;     /* CLOCK_MONOTONIC condvar for independent queue expiry */
    bool                  timer_cv_init;
    atomic_bool           stop;
    uint64_t              next_gen;
    uint64_t              lru_clock;

    /* Centralized wait queue + S1 fairness, tenant & monotonic deadline state (protected by mu) */
    TriPiSchedReq        *wait_head;
    TriPiSchedReq        *wait_tail;
    int                   n_waiting;
    int                   n_pending;
    int                   n_waiting_batch;
    int                   n_waiting_prio[3]; /* [0]=BATCH, [1]=NORMAL, [2]=INTERACTIVE */
    int                   in_flight_cancels; /* Detached queued cancels finishing outside s->mu */
    uint64_t              next_enq_seq;
    uint64_t              fair_service_tick;
    int                   starvation_limit;
    int                   consec_above_normal;
    int                   consec_above_batch;
    uint64_t              earliest_deadline_ns;
    bool                  has_earliest_deadline;
    SchedTenantSlot       tenants[TRIPI_SCHED_MAX_TENANTS];
    atomic_int            waiting_batch_atomic;
    atomic_int            eff_batch_atomic;
    TriPiSchedReq        *single_active;

    /* Short-lived /proc/meminfo cache (protected by mu) */
    size_t                cached_mem_avail;
    uint64_t              cached_mem_avail_ms;
    int                   mixed_pf_chunk;
    char                  checkpoint_dir[512];

    /* R7 opt-in cross-process longest-prefix checkpoint index (NULL when disabled) */
    char                  prefix_index_dir[512];
    TriPiPrefixIndex     *prefix_idx;

    /* P1-B: Byte-bounded background disk checkpoint worker + causal prefix index
     * Lock ordering: NEVER nest disk_mu with mu (always acquire independently). */
    pthread_t             disk_thread;
    bool                  disk_thread_started;
    bool                  disk_mu_init;        /* immutable after create */
    bool                  disk_worker_ready;   /* protected by disk_mu */
    pthread_mutex_t       disk_mu;
    pthread_cond_t        disk_cv;
    pthread_cond_t        disk_done_cv;
    bool                  disk_stop;
    DiskCkptJob          *disk_q_head;
    DiskCkptJob          *disk_q_tail;
    uint64_t              disk_pending_bytes;
    uint64_t              disk_max_pending_bytes;
    uint64_t              disk_save_seq;
    uint64_t              disk_lru_clock;
    char                  disk_saving_key[TRIPI_SHA256_HEX];
    DiskCkptIndexEntry    disk_index[DISK_CKPT_INDEX_CAP];
    DiskPrefetchSlot      disk_prefetches[DISK_PREFETCH_SLOTS];

    /* Optional exclusive barrier (e.g. Mali-G720 vision encode) */
    ExclusiveJob         *excl_job;

    /* Slot table (unified across active batch slots and immutable prefix checkpoints) */
    uint8_t               slot_state[TRIPI_SCHED_MAX_SLOTS]; /* 0=FREE, 1=ACTIVE, 2=CHECKPOINT */
    uint64_t              slot_gen[TRIPI_SCHED_MAX_SLOTS];
    bool                  slot_needs_release[TRIPI_SCHED_MAX_SLOTS]; /* pending MADV_DONTNEED reset */
    bool                  slot_clean[TRIPI_SCHED_MAX_SLOTS];         /* already MADV_DONTNEED-reset while idle */
    PrefixEntry           prefixes[TRIPI_SCHED_MAX_SLOTS];

    /* Active batch (inference thread exclusive; sized to max backend capability e.g. PixelLM B=64) */
    TriPiSchedReq        *active[TRIPI_SCHED_MAX_CAP_BATCH];
    int                   n_active;
    float                 active_lora_scale_mult;
    bool                  lora_scale_synced;

    /* Preallocated inference scratch (inference thread exclusive) */
    int32_t              *flat_ids;
    int32_t              *argmax_buf;
    float                *h_batch_buf;
    float                *h_greedy_buf;
    float                *h_sampled_buf;
    float                *logits_buf;

    /* Rolling committed-token economics per batch class (0:B=1, 1:B=2, 2:B=3..4, 3:B=5..8) */
    double                ewma_plain_ms[4];
    double                ewma_spec_ms[4];
    int                   spec_k_class[4];
    uint64_t              spec_steps_class[4];

    /* W9.2 adaptive batch size: marginal-throughput controller. Inference-thread exclusive except
     * the three fields marked (mu), which are read under sched->mu by sched_compute_effective_B_locked. */
    bool                  adaptive_b_enabled;   /* immutable after create; default OFF (opt-in) */
    double                mean_b_class[4];      /* EWMA of the observed decode batch size per class */
    uint32_t              samples_class[4];     /* plain decode steps observed per class */
    int                   adaptive_class;       /* chosen cap class; -1 = no evidence yet (never lowers B) */
    int                   adaptive_cand;        /* hysteresis: pending new winner */
    int                   adaptive_streak;      /* hysteresis: consecutive evaluations won by adaptive_cand */
    uint64_t              adaptive_switches;    /* hysteresis-confirmed class changes */
    int                   adaptive_cap_B;       /* (mu) per-step admission cap on top of eff_B; 0 = none */
    uint64_t              adaptive_steps;      /* (mu) admission steps counted while enabled */
    uint64_t              adaptive_last_explore;/* (mu) adaptive_steps value of the last exploration step */

    /* Telemetry (protected by mu) */
    TriPiSchedStats       stats;
};

static void efd_signal(int efd) {
    if (efd < 0) return;
    uint64_t one = 1;
    ssize_t r = write(efd, &one, sizeof(one));
    (void)r;
}

static void efd_drain(int efd) {
    if (efd < 0) return;
    uint64_t val = 0;
    while (read(efd, &val, sizeof(val)) > 0) {}
}

void tripi_scheduler_config_default(TriPiSchedulerConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_batch             = 4;
    cfg->max_total_slots       = TRIPI_SCHED_MAX_SLOTS;
    cfg->max_prefix_slots      = 8;
    cfg->kv_mem_budget_bytes   = 0;
    cfg->sse_high_water_bytes  = 64u * 1024u;
    cfg->sse_hard_water_bytes  = 256u * 1024u;
    cfg->sse_stall_deadline_ms = 5000;
    cfg->coalesce_us           = 0;
    cfg->force_batch_path      = false;
    cfg->max_queued            = 0; /* 0 = default TRIPI_SCHED_MAX_QUEUED_CAP (256) */
    cfg->max_queued_per_tenant = 0; /* 0 = per-tenant limit disabled (legacy default) */
    cfg->queue_timeout_ms      = 0; /* 0 = default policy timeout disabled */
}

int tripi_scheduler_config_validate(const TriPiSchedulerConfig *cfg,
                                    char *err_buf, size_t err_cap) {
    if (!cfg) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "NULL scheduler config");
        return -1;
    }
    if (cfg->max_queued < 0 || cfg->max_queued > TRIPI_SCHED_MAX_QUEUED_CAP) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "max_queued %d out of range [0, %d]",
                     cfg->max_queued, TRIPI_SCHED_MAX_QUEUED_CAP);
        }
        return -1;
    }
    if (cfg->max_queued_per_tenant < 0 || cfg->max_queued_per_tenant > TRIPI_SCHED_MAX_QUEUED_TENANT_CAP) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "max_queued_per_tenant %d out of range [0, %d]",
                     cfg->max_queued_per_tenant, TRIPI_SCHED_MAX_QUEUED_TENANT_CAP);
        }
        return -1;
    }
    if (cfg->max_queued > 0 && cfg->max_queued_per_tenant > 0 &&
        cfg->max_queued_per_tenant > cfg->max_queued) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "max_queued_per_tenant (%d) exceeds max_queued (%d)",
                     cfg->max_queued_per_tenant, cfg->max_queued);
        }
        return -1;
    }
    if (cfg->queue_timeout_ms < 0 || cfg->queue_timeout_ms > TRIPI_SCHED_MAX_QUEUE_TIMEOUT_MS) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "queue_timeout_ms %d out of range [0, %d]",
                     cfg->queue_timeout_ms, TRIPI_SCHED_MAX_QUEUE_TIMEOUT_MS);
        }
        return -1;
    }
    return 0;
}

int tripi_sched_submit_status_http(TriPiSchedSubmitStatus status) {
    switch (status) {
        case TRIPI_SCHED_OK:              return 200;
        case TRIPI_SCHED_ERR_INVALID:     return 400;
        case TRIPI_SCHED_ERR_FULL_GLOBAL: return 503;
        case TRIPI_SCHED_ERR_FULL_TENANT: return 429;
        case TRIPI_SCHED_ERR_SHUTDOWN:    return 503;
        case TRIPI_SCHED_ERR_OOM:         return 500;
        case TRIPI_SCHED_ERR_EXPIRED:     return 408;
        default:                          return 500;
    }
}

const char *tripi_sched_submit_status_str(TriPiSchedSubmitStatus status) {
    switch (status) {
        case TRIPI_SCHED_OK:              return "ok";
        case TRIPI_SCHED_ERR_INVALID:     return "invalid_request";
        case TRIPI_SCHED_ERR_FULL_GLOBAL: return "queue_full_global";
        case TRIPI_SCHED_ERR_FULL_TENANT: return "queue_full_tenant";
        case TRIPI_SCHED_ERR_SHUTDOWN:    return "scheduler_shutdown";
        case TRIPI_SCHED_ERR_OOM:         return "out_of_memory";
        case TRIPI_SCHED_ERR_EXPIRED:     return "queue_timeout";
        default:                          return "unknown";
    }
}

const char *tripi_sched_finish_reason_str(TriPiSchedFinishReason reason) {
    switch (reason) {
        case TRIPI_FINISH_NONE:         return "";
        case TRIPI_FINISH_STOP:         return "stop";
        case TRIPI_FINISH_LENGTH:       return "length";
        case TRIPI_FINISH_CANCELLED:    return "cancelled";
        case TRIPI_FINISH_TIMEOUT:      return "timeout";
        case TRIPI_FINISH_SHUTDOWN:     return "shutdown";
        case TRIPI_FINISH_BACKPRESSURE: return "backpressure";
        case TRIPI_FINISH_ERROR:        return "error";
        default:                        return "error";
    }
}

/* ---- W9.3 SSE ring storage ---- */

static void sse_ring_free(TriPiSchedReq *r) {
    free(r->sse_buf);
    free(r->sse_frag);
    r->sse_buf      = NULL;
    r->sse_cap      = 0;
    r->sse_wpos     = 0;
    r->sse_frag     = NULL;
    r->sse_fcap     = 0;
    r->sse_fhead    = 0;
    r->sse_fcount   = 0;
    r->queued_bytes = 0;
}

/* Allocate the per-request queue once (submit path). Sized from the hard-water mark so that the
 * hard-water cancel always fires before the byte ring can fill; returns 0 or -1 on OOM. */
static int sse_ring_init(TriPiSchedReq *r, size_t hard_water_bytes) {
    size_t cap = hard_water_bytes + SSE_RING_SLACK_BYTES;
    if (cap < hard_water_bytes) cap = SSE_RING_MAX_BYTES; /* size_t overflow: start at the cap, grow on demand */
    if (cap < SSE_RING_MIN_BYTES) cap = SSE_RING_MIN_BYTES;
    if (cap > SSE_RING_MAX_BYTES) cap = SSE_RING_MAX_BYTES;
    r->sse_buf  = (uint8_t *)malloc(cap);
    r->sse_frag = (SseFrag *)malloc((size_t)SSE_FRAG_INIT_CAP * sizeof(SseFrag));
    if (!r->sse_buf || !r->sse_frag) {
        sse_ring_free(r);
        return -1;
    }
    r->sse_cap   = cap;
    r->sse_fcap  = SSE_FRAG_INIT_CAP;
    r->sse_wpos  = 0;
    r->sse_fhead = 0;
    r->sse_fcount = 0;
    r->queued_bytes = 0;
    return 0;
}

/* Copy a fragment out of the byte ring, joining a wrapped fragment. dst must hold f->len bytes. */
static void sse_read_frag(const TriPiSchedReq *r, const SseFrag *f, char *dst) {
    size_t end = f->off + (size_t)f->len;
    if (end <= r->sse_cap) {
        memcpy(dst, r->sse_buf + f->off, f->len);
    } else {
        size_t n1 = r->sse_cap - f->off;
        memcpy(dst, r->sse_buf + f->off, n1);
        memcpy(dst + n1, r->sse_buf, (size_t)f->len - n1);
    }
}

/* Grow the byte ring to hold `need` bytes: the live region is unwrapped into the new buffer and the
 * fragment offsets are rebased. Under r->mu. Unreachable under the default sizing (see sse_ring_init). */
static int sse_ring_grow_bytes_locked(TriPiSchedReq *r, size_t need) {
    size_t ocap = r->sse_cap;
    size_t used = r->queued_bytes;
    size_t ncap = (ocap > 0) ? ocap : SSE_RING_MIN_BYTES;
    while (ncap < need) {
        if (ncap > (SIZE_MAX >> 1)) { ncap = need; break; }
        ncap <<= 1;
    }
    uint8_t *nb = (uint8_t *)malloc(ncap);
    if (!nb) return -1;
    size_t start = (ocap > 0) ? ((r->sse_wpos + ocap - used) % ocap) : 0;
    if (used > 0) {
        if (start + used <= ocap) {
            memcpy(nb, r->sse_buf + start, used);
        } else {
            size_t n1 = ocap - start;
            memcpy(nb, r->sse_buf + start, n1);
            memcpy(nb + n1, r->sse_buf, used - n1);
        }
    }
    uint32_t mask = r->sse_fcap ? (r->sse_fcap - 1u) : 0u;
    for (uint32_t i = 0; i < r->sse_fcount; i++) {
        SseFrag *f = &r->sse_frag[(r->sse_fhead + i) & mask];
        f->off = (f->off + ocap - start) % ocap;
    }
    free(r->sse_buf);
    r->sse_buf  = nb;
    r->sse_cap  = ncap;
    r->sse_wpos = used;
    return 0;
}

/* Make room for one more fragment of `len` bytes. Under r->mu. No-op (zero allocations) whenever the
 * rings are already sized; otherwise grows geometrically. Returns 0 or -1 on OOM. */
static int sse_ring_reserve_locked(TriPiSchedReq *r, size_t len) {
    if (len > 0xFFFFFFFFu) return -1;
    if (r->sse_fcount == r->sse_fcap) {
        if (r->sse_fcap > (UINT32_MAX >> 1)) return -1;
        uint32_t ocap = r->sse_fcap;
        uint32_t ncap = ocap ? (ocap << 1) : SSE_FRAG_INIT_CAP;
        SseFrag *nf = (SseFrag *)realloc(r->sse_frag, (size_t)ncap * sizeof(SseFrag));
        if (!nf) return -1;
        r->sse_frag = nf;
        r->sse_fcap = ncap;
        if (ocap > 0) {
            /* sse_fhead is free-running, so where (head + i) lands in the DOUBLED array would depend on
             * its high bits. Re-layout the entries contiguously at (masked head) + i and drop those bits so
             * head is a plain array index again. Only entries wrapped past the old end move (k of them,
             * k == masked head < ocap): source and destination never overlap. */
            uint32_t h = r->sse_fhead & (ocap - 1u);
            if (h + r->sse_fcount > ocap) {
                uint32_t k = h + r->sse_fcount - ocap;
                memcpy(nf + ocap, nf, (size_t)k * sizeof(SseFrag));
            }
            r->sse_fhead = h;
        }
    }
    if (r->queued_bytes + len > r->sse_cap) return sse_ring_grow_bytes_locked(r, r->queued_bytes + len);
    return 0;
}

/* Detach the oldest `n` fragments (`bytes` payload bytes in total) and apply the resume rule.
 * Under r->mu. Returns true when the scheduler owner must be woken (do that outside r->mu). */
static bool sse_ring_pop_locked(TriPiSchedReq *r, uint32_t n, size_t bytes) {
    r->sse_fhead  += n;
    r->sse_fcount -= n;
    if (r->queued_bytes >= bytes) r->queued_bytes -= bytes;
    else r->queued_bytes = 0;
    if (r->paused && r->queued_bytes <= (r->high_water_bytes / 2u)) {
        r->paused = false;
        pthread_cond_broadcast(&r->drain_cv);
        return true;
    }
    return false;
}

static void sched_wake_owner(TriPiScheduler *owner) {
    pthread_mutex_lock(&owner->mu);
    pthread_cond_broadcast(&owner->wake_cv);
    pthread_mutex_unlock(&owner->mu);
}

static void req_destroy(TriPiSchedReq *r) {
    if (!r) return;
    sse_ring_free(r);
    if (r->wake_efd >= 0) close(r->wake_efd);
    free(r->prompt_ids);
    free(r->prompt_embeds);
    free(r->prompt_mrope_pos);
    free(r->mkkv_v2_blob);
    if (r->mkkv_v2_ref && r->mkkv_v2_ref_release) {
        r->mkkv_v2_ref_release(r->mkkv_v2_ref_ctx, r->mkkv_v2_ref);
        r->mkkv_v2_ref = NULL;
    }
    if (r->mkkv_hydrated_page && r->mkkv_hydrated_release) {
        r->mkkv_hydrated_release(r->mkkv_hydrated_ctx, (void *)r->mkkv_hydrated_page);
        r->mkkv_hydrated_page = NULL;
    }
    free(r->hybrid_state_blob);
    if (r->hybrid_state_ref && r->hybrid_state_ref_release) {
        r->hybrid_state_ref_release(r->hybrid_state_ref_ctx, r->hybrid_state_ref);
        r->hybrid_state_ref = NULL;
    }
    free(r->literal_hint_ids);
    for (int i = 0; i < r->n_stops; i++) free(r->stop_copies[i]);
    free(r->stop_copies);
    free(r->stop_ptrs);
    if (r->gstate && tripi_grammar_state_destroy) {
        tripi_grammar_state_destroy(r->gstate);
        r->gstate = NULL;
    }
    if (r->gvocab && tripi_grammar_vocab_destroy) {
        tripi_grammar_vocab_destroy(r->gvocab);
        r->gvocab = NULL;
    }
    if (r->grammar && tripi_grammar_destroy) {
        tripi_grammar_destroy(r->grammar);
        r->grammar = NULL;
    }
    if (r->has_penalty_win && tripi_penalty_window_destroy) {
        tripi_penalty_window_destroy(&r->penalty_win);
        r->has_penalty_win = false;
    }
    tripi_req_opts_destroy(&r->opts);
    free(r->gen_ids);
    if (r->pixel_state) {
        tripi_pixel_state_destroy(r->pixel_state);
        r->pixel_state = NULL;
    }
    tripi_stop_match_free(&r->stop_matcher);
    free(r->itl_ms);
    pthread_cond_destroy(&r->drain_cv);
    pthread_cond_destroy(&r->done_cv);
    pthread_mutex_destroy(&r->mu);
    free(r);
}

void tripi_sched_req_release(TriPiSchedReq *req) {
    if (!req) return;
    if (atomic_fetch_sub_explicit(&req->refcount, 1, memory_order_acq_rel) == 1) {
        req_destroy(req);
    }
}

static size_t sched_estimate_slot_bytes(const TriPiScheduler *s) {
    size_t b = (size_t)s->info.kv_bytes;
    if (b < (8u << 20)) b = (8u << 20);
    return b;
}

static int sched_backend_max_batch(const TriPiEngineInfo *info) {
    if (!info) return 1;
    if (info->max_batch_cap > 0) {
        return min_i(info->max_batch_cap, TRIPI_SCHED_MAX_CAP_BATCH);
    }
    if (info->family == TRIPI_FAMILY_PIXELLM) return TRIPI_SCHED_MAX_CAP_BATCH;
    if (info->can_batch && !info->has_stream) return TRIPI_SCHED_MAX_BATCH;
    return 1;
}

static int sched_compute_effective_B_locked(TriPiScheduler *s) {
    int cap_b  = sched_backend_max_batch(&s->info);
    int compat = (s->info.family == TRIPI_FAMILY_PIXELLM)
               ? cap_b
               : ((s->info.can_batch && !s->info.has_stream) ? min_i(cap_b, TRIPI_SCHED_MAX_BATCH) : 1);
    int slot_pool = (s->info.family == TRIPI_FAMILY_PIXELLM)
                  ? cap_b
                  : (s->info.can_batch ? min_i(s->cfg.max_total_slots, TRIPI_SCHED_MAX_SLOTS) : 1);
    if (slot_pool < 1) slot_pool = 1;

    int pinned = 0;
    int entries = 0;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid) {
            entries++;
            if (s->prefixes[i].pin_count > 0 || !s->prefixes[i].complete) pinned++;
        }
    }

    int req_B = max_i(1, min_i(s->cfg.max_batch, compat));
    size_t per_slot = sched_estimate_slot_bytes(s);
    size_t budget = s->cfg.kv_mem_budget_bytes;
    int mem_cap = 1;
    if (budget == 0) {
        uint64_t now_ms = sched_mono_ms();
        size_t avail = 0;
        bool used_cache = (s->cached_mem_avail > 0 && now_ms >= s->cached_mem_avail_ms &&
                           (now_ms - s->cached_mem_avail_ms) < 500ULL);
        if (used_cache) {
            avail = s->cached_mem_avail;
        } else {
            avail = read_mem_available_bytes();
            s->cached_mem_avail    = avail;
            s->cached_mem_avail_ms = now_ms;
            s->stats.meminfo_reads++;
        }
        budget = avail / 4u;
        if (budget < (256u << 20)) budget = (256u << 20);
        mem_cap = (int)(budget / per_slot);
        if (mem_cap < 1) mem_cap = 1;
        /* Near admission limit under memory pressure: force a fresh /proc/meminfo read */
        if (used_cache && (mem_cap <= req_B || s->n_active + 1 >= mem_cap)) {
            avail = read_mem_available_bytes();
            s->cached_mem_avail    = avail;
            s->cached_mem_avail_ms = now_ms;
            s->stats.meminfo_reads++;
            budget = avail / 4u;
            if (budget < (256u << 20)) budget = (256u << 20);
            mem_cap = (int)(budget / per_slot);
            if (mem_cap < 1) mem_cap = 1;
        } else if (used_cache) {
            s->stats.meminfo_cache_hits++;
        }
    } else {
        mem_cap = (int)(budget / per_slot);
        if (mem_cap < 1) mem_cap = 1;
    }

    int avail_slots = slot_pool - pinned;
    if (avail_slots < 1) avail_slots = 1;

    int eff = min_i(min_i(req_B, avail_slots), min_i(mem_cap, compat));
    if (eff < 1) eff = 1;
    /* W9.2: the adaptive controller's per-step cap may only LOWER the cap above; it is 0 unless enabled */
    if (s->adaptive_cap_B > 0 && s->adaptive_cap_B < eff) eff = s->adaptive_cap_B;

    s->stats.compat_batch_cap    = compat;
    s->stats.mem_batch_cap       = mem_cap;
    s->stats.slot_pool_cap       = slot_pool;
    s->stats.prefix_entries      = entries;
    s->stats.prefix_pinned       = pinned;
    s->stats.effective_batch_cap = eff;
    atomic_store_explicit(&s->eff_batch_atomic, eff, memory_order_release);
    return eff;
}

static void sched_make_key_identity(const TriPiPrefixIdentity *id,
                                    int64_t captured_token_origin,
                                    TriPiKeyIdentity *out) {
    memset(out, 0, sizeof(*out));
    if (!id) {
        out->captured_token_origin = captured_token_origin;
        return;
    }
    out->template_id           = id->template_id;
    out->enable_thinking       = id->enable_thinking;
    out->media_digest          = id->media_digest;
    out->tenant_id             = id->tenant_id;
    out->conversation_id       = id->conversation_id;
    out->recall_digest         = id->recall_digest;
    out->captured_token_origin = captured_token_origin;
}

static void compute_ctx_key_origin(const TriPiEngineInfo *info, const TriPiPrefixIdentity *id,
                                   const TriPiReqOptions *opts, int64_t captured_token_origin,
                                   char out_hex[TRIPI_SHA256_HEX]) {
    TriPiKeyIdentity kid;
    sched_make_key_identity(id, captured_token_origin, &kid);
    (void)tripi_req_opts_hash_ctx_key_v2(info, &kid, opts, out_hex);
}

static void __attribute__((unused)) compute_ctx_key(const TriPiEngineInfo *info, const TriPiPrefixIdentity *id,
                            const TriPiReqOptions *opts, char out_hex[TRIPI_SHA256_HEX]) {
    compute_ctx_key_origin(info, id, opts, 0, out_hex);
}

static void compute_prefix_key_origin(const TriPiEngineInfo *info, const TriPiPrefixIdentity *id,
                                      const TriPiReqOptions *opts, int64_t captured_token_origin,
                                      const int32_t *toks, int32_t n_toks,
                                      char out_hex[TRIPI_SHA256_HEX]) {
    TriPiKeyIdentity kid;
    sched_make_key_identity(id, captured_token_origin, &kid);
    (void)tripi_req_opts_hash_prefix_key_v2(info, &kid, opts, toks, n_toks, out_hex);
}

static void __attribute__((unused)) compute_prefix_key(const TriPiEngineInfo *info, const TriPiPrefixIdentity *id,
                               const TriPiReqOptions *opts, const int32_t *toks, int32_t n_toks,
                               char out_hex[TRIPI_SHA256_HEX]) {
    compute_prefix_key_origin(info, id, opts, 0, toks, n_toks, out_hex);
}

/* ============================================================================
 * Slot & Prefix Checkpoint Management (under sched->mu)
 * ============================================================================ */
static inline void sched_g4_inval_cache(TriPiScheduler *s, TriPiG4CacheInvalReason reason) {
    if (s && s->eng && s->info.family == TRIPI_FAMILY_GEMMA4 &&
        tripi_g4_logits_cache_invalidate_eng) {
        tripi_g4_logits_cache_invalidate_eng(s->eng, reason);
    }
}

static void sched_query_head_caps(const TriPiScheduler *s,
                                  bool is_mkkv,
                                  bool has_prompt_embeds,
                                  bool has_literal_hints,
                                  TriPiFamilyPhaseCaps *out) {
    memset(out, 0, sizeof(*out));
    if (!s) return;
    TriPiHeadRuntimeCaps rt;
    memset(&rt, 0, sizeof(rt));
    rt.has_fused_topk    = s->info.has_fused_topk;
    rt.has_mtp           = s->info.has_mtp;
    rt.has_eagle3        = s->info.has_eagle3;
    rt.has_drafter       = s->info.has_drafter;
    rt.has_dflash        = s->info.has_drafter;
    rt.has_solospec      = s->info.has_solospec;
    rt.has_zaya_heads    = s->info.has_zaya_heads;
    rt.has_pld           = true;
    rt.has_literal_hints = has_literal_hints;
    rt.has_gpu_head      = s->info.has_gpu_head;
    rt.has_npu           = s->info.has_npu;
    rt.has_stream        = s->info.has_stream;
    rt.has_loopres       = s->info.has_loopres;
    rt.can_batch         = s->info.can_batch;
    rt.is_mkkv           = is_mkkv;
    rt.has_prompt_embeds = has_prompt_embeds;
    if (tripi_head_select_query_caps) {
        tripi_head_select_query_caps(&s->info, &rt, out);
        return;
    }
    /* Conservative fallback for partial-linkage host harnesses */
    out->family = s->info.family;
    out->max_topk_fast = 256;
    out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP | TRIPI_HPC_ARGMAX |
                      TRIPI_HPC_FULL_LOGITS | TRIPI_HPC_BATCHED_TOPK;
    if (s->info.can_batch) out->phase_caps |= TRIPI_HPC_BATCH_FORWARD | TRIPI_HPC_BATCH_HIDDEN_ROW;
    if (s->info.family == TRIPI_FAMILY_FLUNG) {
        out->phase_caps = TRIPI_HPC_SPECIALIZED_GEN;
        out->max_topk_fast = 0;
    } else if (s->info.family == TRIPI_FAMILY_PIXELLM) {
        out->phase_caps = TRIPI_HPC_PREFILL | TRIPI_HPC_STEP | TRIPI_HPC_FULL_LOGITS |
                          TRIPI_HPC_NATIVE_257_LOGITS | TRIPI_HPC_SPECIALIZED_GEN |
                          TRIPI_HPC_BATCH_FORWARD;
        out->max_topk_fast = 0;
    }
    out->family_spec_routes = TRIPI_SPEC_ROUTE_ALL_MASK;
    out->spec_routes        = TRIPI_SPEC_ROUTE_ALL_MASK;
}

static bool sched_opts_has_ext_sampling(const TriPiReqOptions *opts) {
    if (!opts) return false;
    return opts->min_p > 0.0f ||
           (opts->typical_p > 0.0f && opts->typical_p < 1.0f) ||
           fabsf(opts->presence_penalty) > 1e-6f ||
           fabsf(opts->frequency_penalty) > 1e-6f ||
           opts->penalty_window > 0 ||
           opts->dry_multiplier > 0.0f ||
           opts->xtc_probability > 0.0f ||
           opts->mirostat_mode != 0 ||
           opts->n_logit_biases > 0u ||
           opts->logprobs || opts->top_logprobs > 0 || opts->logprob_sink != NULL ||
           (opts->constraint_kind != TRIPI_CONSTRAINT_NONE && opts->constraint_strict);
}

static uint32_t sched_canon_f32_bits(float v) {
    if (v == 0.0f) v = 0.0f; /* normalize -0.0f to +0.0f */
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

/* S7: Batching compatibility predicate — only requests with identical ordered adapter
 * digests and canonical float32 scales may co-batch together. */
static bool sched_req_adapters_match(const TriPiSchedReq *a, const TriPiSchedReq *b) {
    if (!a || !b) return false;
    if (a->opts.n_adapters != b->opts.n_adapters) return false;
    for (size_t i = 0u; i < a->opts.n_adapters; i++) {
        const char *da = a->opts.adapters[i].adapter_digest ? a->opts.adapters[i].adapter_digest : "";
        const char *db = b->opts.adapters[i].adapter_digest ? b->opts.adapters[i].adapter_digest : "";
        if (strcmp(da, db) != 0) return false;
        if (sched_canon_f32_bits(a->opts.adapters[i].scale) !=
            sched_canon_f32_bits(b->opts.adapters[i].scale)) {
            return false;
        }
    }
    return true;
}

/* Synchronize engine LoRA scale multiplier at a quiescent boundary (single-stream launch or
 * idle-batch n_active == 0 -> 1 admission). */
static int sched_sync_lora_scale_for_req(TriPiScheduler *s, const TriPiSchedReq *r) {
    if (!s || !r) return -1;
    if (!s->info.has_lora) return 0;
    float target = (r->opts.n_adapters > 0u) ? r->opts.adapters[0].scale : 1.0f;
    if (s->lora_scale_synced &&
        sched_canon_f32_bits(s->active_lora_scale_mult) == sched_canon_f32_bits(target)) {
        return 0;
    }
#if defined(__GNUC__)
    if (!tripi_engine_set_lora_scale_mult) {
        s->active_lora_scale_mult = target;
        s->lora_scale_synced      = true;
        return 0;
    }
#endif
    int rc = tripi_engine_set_lora_scale_mult(s->eng, target);
    if (rc == 0) {
        s->active_lora_scale_mult = target;
        s->lora_scale_synced      = true;
    }
    return rc;
}

typedef struct {
    const TriPiTokenizer *tok;
    int32_t               tok_vocab;
    int32_t               bos_id;
    int32_t               pad_id;
    int32_t               mask_id;
    TriPiTokMode          mode;
    char                  scratch[512];
} SchedGrammarVocabFillCtx;

static bool sched_grammar_vocab_fill_cb(int32_t token_id, TriPiGrammarTokenInfo *out, void *user) {
    SchedGrammarVocabFillCtx *ctx = (SchedGrammarVocabFillCtx *)user;
    if (!ctx || !ctx->tok || !out) return false;
    memset(out, 0, sizeof(*out));
    if (token_id < 0 || token_id >= ctx->tok_vocab) {
        out->is_special = true;
        return true;
    }
    if (tripi_tok_is_eos(ctx->tok, token_id)) {
        out->is_eos     = true;
        out->is_special = true;
        return true;
    }
    if (ctx->mode == TRIPI_TOK_MODE_BYTES) {
        if (token_id < 256) {
            ctx->scratch[0] = (char)(uint8_t)token_id;
            out->bytes      = ctx->scratch;
            out->len        = 1u;
            return true;
        }
        out->is_special = true;
        return true;
    }
    if (token_id == ctx->bos_id || token_id == ctx->pad_id || token_id == ctx->mask_id) {
        out->is_special = true;
        return true;
    }
    if (!tripi_sdec_push) {
        out->is_special = true;
        return true;
    }
    TriPiStreamDecoder dec;
    tripi_sdec_init(&dec, ctx->tok, true);
    dec.first_emitted = true;
    size_t n = tripi_sdec_push(&dec, token_id, ctx->scratch, sizeof(ctx->scratch) - 16u);
    if (dec.pending_len > 0) {
        size_t pl = (size_t)dec.pending_len;
        if (pl > sizeof(dec.pending)) pl = sizeof(dec.pending);
        if (n + pl <= sizeof(ctx->scratch)) {
            memcpy(ctx->scratch + n, dec.pending, pl);
            n += pl;
        }
    }
    if (n == 0u) {
        out->is_special = true;
        return true;
    }
    out->bytes = ctx->scratch;
    out->len   = (uint32_t)n;
    return true;
}

static int sched_req_ensure_ext_state(TriPiScheduler *s, TriPiSchedReq *r) {
    if (!r || !r->has_ext_sampling) return 0;
    if (r->ext_state_inited) return r->ext_state_failed ? -1 : 0;
    r->ext_state_inited = true;

    const TriPiReqOptions *opts = &r->opts;
    bool want_grammar = (opts->constraint_kind != TRIPI_CONSTRAINT_NONE && opts->constraint_strict);
    bool want_adv     = (opts->dry_multiplier > 0.0f ||
                         opts->xtc_probability > 0.0f ||
                         opts->mirostat_mode != 0);
    bool want_ext_win = (opts->penalty_window > 64) || (want_adv && opts->dry_multiplier > 0.0f);

    if (want_adv) {
        if (opts->mirostat_mode == 1 ||
            (opts->xtc_probability > 0.0f && opts->mirostat_mode != 0) ||
            !tripi_engine_sample_advanced || !tripi_advanced_sampler_params_default) {
            r->ext_state_failed = true;
            return -1;
        }
        tripi_advanced_sampler_params_default(&r->adv_params);
        r->adv_params.dry.multiplier        = opts->dry_multiplier;
        r->adv_params.dry.base              = (opts->dry_base > 0.0f) ? opts->dry_base : TRIPI_DRY_DEFAULT_BASE;
        r->adv_params.dry.allowed_length    = (opts->dry_allowed_length > 0)
                                            ? opts->dry_allowed_length : TRIPI_DRY_DEFAULT_ALLOWED_LENGTH;
        r->adv_params.dry.penalty_last_n    = (opts->penalty_window > 0)
                                            ? opts->penalty_window : TRIPI_DRY_DEFAULT_PENALTY_LAST_N;
        r->adv_params.xtc.probability       = opts->xtc_probability;
        r->adv_params.xtc.threshold         = (opts->xtc_probability > 0.0f)
                                            ? ((opts->xtc_threshold > 0.0f) ? opts->xtc_threshold : 0.1f)
                                            : 0.0f;
        r->adv_params.mirostat_v2.enabled   = (opts->mirostat_mode == 2);
        r->adv_params.mirostat_v2.tau       = (opts->mirostat_tau > 0.0f) ? opts->mirostat_tau : 5.0f;
        r->adv_params.mirostat_v2.eta       = (opts->mirostat_eta > 0.0f) ? opts->mirostat_eta : 0.1f;
        if (r->adv_params.mirostat_v2.enabled) {
            if (!tripi_mirostat_v2_state_init ||
                tripi_mirostat_v2_state_init(&r->mirostat_st, r->adv_params.mirostat_v2.tau) != 0) {
                r->ext_state_failed = true;
                return -1;
            }
        }
        r->has_adv_sampler = true;
    }

    if (want_ext_win && tripi_penalty_window_init && tripi_penalty_window_destroy) {
        int32_t wsz = (opts->penalty_window > 0) ? opts->penalty_window : TRIPI_DRY_DEFAULT_PENALTY_LAST_N;
        if (tripi_penalty_window_init(&r->penalty_win, wsz, s->info.vocab) != 0) {
            r->ext_state_failed = true;
            return -1;
        }
        r->has_penalty_win = true;
        for (int i = 0; i < r->n_gen; i++) {
            if (tripi_penalty_window_push &&
                tripi_penalty_window_push(&r->penalty_win, r->gen_ids[i]) != 0) {
                r->ext_state_failed = true;
                return -1;
            }
        }
    }

    if (want_grammar) {
        const TriPiTokenizer *tok = s->eng ? tripi_engine_tokenizer(s->eng) : NULL;
        if (!tok || !tripi_grammar_compile || !tripi_grammar_limits_default ||
            !tripi_grammar_vocab_create_fn || !tripi_grammar_state_create ||
            !tripi_grammar_allow_ctx_prepare || !tripi_grammar_allow_token ||
            !tripi_grammar_state_advance_token || !tripi_grammar_state_finish) {
            r->ext_state_failed = true;
            return -1;
        }
        TriPiGrammarLimits glim;
        tripi_grammar_limits_default(&glim);
        glim.strict = true;
        TriPiGrammarStatus gst = TRIPI_GRAMMAR_OK;
        char gerr[256] = {0};
        r->grammar = tripi_grammar_compile(opts->constraint_kind,
                                           opts->constraint_spec,
                                           opts->constraint_spec_len,
                                           &glim, &gst, gerr, sizeof(gerr));
        if (!r->grammar) {
            if (s->eng && tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(s->eng, gerr[0] ? gerr : "tripi-sched: grammar compile failed");
            }
            r->ext_state_failed = true;
            return -1;
        }
        if (r->n_stops > 0 && r->stop_ptrs && tripi_grammar_validate_stops) {
            const char *act_stops[TRIPI_REQ_OPTS_MAX_STOPS + 32u];
            size_t n_act = 0u;
            for (int si = 0; si < r->n_stops && n_act < sizeof(act_stops) / sizeof(act_stops[0]); si++) {
                if (r->stop_ptrs[si] && r->stop_ptrs[si][0]) act_stops[n_act++] = r->stop_ptrs[si];
            }
            if (n_act > 0u &&
                tripi_grammar_validate_stops(r->grammar, act_stops, n_act, gerr, sizeof(gerr)) != TRIPI_GRAMMAR_OK) {
                if (s->eng && tripi_head_select_engine_set_error) {
                    tripi_head_select_engine_set_error(s->eng, gerr[0] ? gerr : "tripi-sched: stop conflicts with grammar");
                }
                r->ext_state_failed = true;
                return -1;
            }
        }
        int32_t tok_v     = tripi_tok_vocab_size ? tripi_tok_vocab_size(tok) : s->info.vocab;
        int32_t gvocab_sz = (s->info.vocab > 0) ? s->info.vocab : tok_v;
        SchedGrammarVocabFillCtx fctx;
        memset(&fctx, 0, sizeof(fctx));
        fctx.tok       = tok;
        fctx.tok_vocab = tok_v;
        fctx.bos_id    = tripi_tok_bos_id ? tripi_tok_bos_id(tok) : -1;
        fctx.pad_id    = tripi_tok_pad_id ? tripi_tok_pad_id(tok) : -1;
        fctx.mask_id   = tripi_tok_mask_id ? tripi_tok_mask_id(tok) : -1;
        fctx.mode      = tripi_tok_mode ? tripi_tok_mode(tok) : TRIPI_TOK_MODE_BPE;

        r->gvocab = tripi_grammar_vocab_create_fn(
            gvocab_sz, (uint64_t)(uintptr_t)tok, sched_grammar_vocab_fill_cb, &fctx);
        if (!r->gvocab) {
            r->ext_state_failed = true;
            return -1;
        }
        r->gstate = tripi_grammar_state_create(r->grammar);
        if (!r->gstate) {
            r->ext_state_failed = true;
            return -1;
        }
        r->has_grammar = true;
        for (int i = 0; i < r->n_gen; i++) {
            if (tripi_grammar_state_advance_token(r->gstate, r->gvocab, r->gen_ids[i]) != TRIPI_GRAMMAR_OK) {
                r->ext_state_failed = true;
                return -1;
            }
        }
    }
    return 0;
}

static void sched_decode_raw_tok_bytes(const TriPiTokenizer *tok, int32_t tid,
                                       char *out_buf, size_t out_cap, size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!out_buf || out_cap == 0u) return;
    out_buf[0] = '\0';
    if (!tok || !tripi_sdec_push) return;
    TriPiStreamDecoder dec;
    tripi_sdec_init(&dec, tok, true);
    dec.first_emitted = true;
    size_t n = tripi_sdec_push(&dec, tid, out_buf, out_cap - 1u);
    if (dec.pending_len > 0) {
        size_t pl = (size_t)dec.pending_len;
        if (pl > sizeof(dec.pending)) pl = sizeof(dec.pending);
        if (n + pl < out_cap) {
            memcpy(out_buf + n, dec.pending, pl);
            n += pl;
        }
    }
    out_buf[n] = '\0';
    if (out_len) *out_len = n;
}

static bool sched_deliver_token_logprob(const TriPiTokenizer *tok,
                                        TriPiSchedReq *r,
                                        int32_t tok_id,
                                        const char *piece_opt,
                                        size_t piece_len) {
    if (!r || !r->opts.logprobs || !r->opts.logprob_sink ||
        !r->has_last_sample_res || !r->last_sample_res.has_logprobs) {
        return true;
    }
    const TriPiSampleResult *sres = &r->last_sample_res;
    char tok_raw[256];
    size_t tok_raw_len = 0u;
    const char *bytes_ptr = piece_opt;
    size_t bytes_len = piece_len;
    if (!bytes_ptr || bytes_len == 0u) {
        sched_decode_raw_tok_bytes(tok, tok_id, tok_raw, sizeof(tok_raw), &tok_raw_len);
        bytes_ptr = tok_raw;
        bytes_len = tok_raw_len;
    }

    TriPiLogprobAltInfo alt_info[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS];
    char alt_bufs[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS][128];
    int32_t n_alt = sres->n_top_logprobs;
    if (n_alt < 0) n_alt = 0;
    if (n_alt > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) n_alt = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;

    for (int32_t k = 0; k < n_alt; k++) {
        int32_t atid = sres->top_logprobs[k].token_id;
        size_t alen = 0u;
        sched_decode_raw_tok_bytes(tok, atid, alt_bufs[k], sizeof(alt_bufs[k]), &alen);
        alt_info[k].token_id   = atid;
        alt_info[k].utf8_bytes = alt_bufs[k];
        alt_info[k].utf8_len   = alen;
        alt_info[k].logprob    = sres->top_logprobs[k].logprob;
    }

    TriPiTokenLogprob entry;
    memset(&entry, 0, sizeof(entry));
    entry.token_id           = tok_id;
    entry.utf8_bytes         = bytes_ptr ? bytes_ptr : "";
    entry.utf8_len           = bytes_len;
    entry.logprob            = sres->logprob;
    entry.draw_prob          = sres->draw_prob;
    entry.top_alternatives   = (n_alt > 0) ? alt_info : NULL;
    entry.n_top_alternatives = n_alt;

    r->has_last_sample_res = false;
    return (r->opts.logprob_sink(&entry, r->opts.logprob_sink_user) == 0);
}

/* R7: Publish a serialized checkpoint slot atomically into cross-process TriPiPrefixIndex. */
static size_t backend_slot_serialized_size(TriPiScheduler *s, int slot_id);
static int    backend_slot_serialize(TriPiScheduler *s, int slot_id, void *buf, size_t cap, size_t *out_bytes);
static int sched_prefix_index_publish_slot(TriPiScheduler *s,
                                           int slot_id,
                                           const TriPiPrefixIdentity *pid,
                                           const TriPiReqOptions *opts,
                                           int64_t captured_token_origin,
                                           const int32_t *toks,
                                           int32_t n_toks) {
    if (!s || !s->prefix_idx || !tripi_prefix_index_publish ||
        slot_id < 0 || !toks || n_toks < 16) {
        return 0;
    }
    size_t blob_sz = backend_slot_serialized_size(s, slot_id);
    if (blob_sz < 16u || blob_sz > TRIPI_PREFIX_INDEX_MAX_PAYLOAD_BYTES) return -1;
    uint8_t *blob = (uint8_t *)malloc(blob_sz);
    if (!blob) return -1;
    size_t written_sz = 0u;
    if (backend_slot_serialize(s, slot_id, blob, blob_sz, &written_sz) != 0 ||
        written_sz != blob_sz) {
        free(blob);
        return -1;
    }
    TriPiKeyIdentity kid;
    sched_make_key_identity(pid, captured_token_origin, &kid);
    TriPiPrefixPublishResult pres;
    memset(&pres, 0, sizeof(pres));
    int rc = tripi_prefix_index_publish(s->prefix_idx, &s->info, &kid, opts,
                                        toks, n_toks, blob, blob_sz, &pres);
    free(blob);
    if (rc == TRIPI_PREFIX_INDEX_OK) {
        pthread_mutex_lock(&s->mu);
        s->stats.disk_ckpt_saves++;
        s->stats.disk_ckpt_last_bytes = pres.file_bytes;
        pthread_mutex_unlock(&s->mu);
    }
    return rc;
}

static TriPiHeadRoute sched_decide_head(const TriPiScheduler *s,
                                        TriPiHeadPhase phase,
                                        const TriPiGenParams *gp,
                                        const TriPiReqOptions *opts,
                                        bool allow_native_special,
                                        TriPiHeadSelectDecision *out) {
    TriPiFamilyPhaseCaps caps;
    sched_query_head_caps(s, false, false, false, &caps);
    TriPiHeadSelectInput in;
    memset(&in, 0, sizeof(in));
    in.phase                = phase;
    in.vocab                = s ? s->info.vocab : 0;
    in.gp                   = gp;
    in.opts                 = opts;
    in.allow_native_special = allow_native_special;
    if (tripi_head_select_route) {
        return tripi_head_select_route(&caps, &in, out);
    }
    memset(out, 0, sizeof(*out));
    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(gp, in.vocab, &cs);
    bool has_ext = tripi_req_opts_has_sampling_extensions(opts) || sched_opts_has_ext_sampling(opts);
    if (caps.family == TRIPI_FAMILY_FLUNG) {
        out->route = TRIPI_HEAD_ROUTE_NATIVE_SPECIAL;
        return out->route;
    }
    if (caps.family == TRIPI_FAMILY_PIXELLM) {
        if (!has_ext && cs.repeat_penalty <= 1.0001f && allow_native_special) {
            out->route = TRIPI_HEAD_ROUTE_NATIVE_SPECIAL;
        } else {
            out->route = TRIPI_HEAD_ROUTE_FULL_LOGITS;
            out->use_native_257 = true;
            out->requires_full_logits = true;
        }
        return out->route;
    }
    if (has_ext) {
        out->route = TRIPI_HEAD_ROUTE_FULL_LOGITS;
        out->requires_full_logits = true;
        return out->route;
    }
    if (cs.greedy) {
        out->route = TRIPI_HEAD_ROUTE_ARGMAX;
        return out->route;
    }
    int eff_tk = (cs.temperature <= 1e-6f && cs.repeat_penalty > 1.0001f) ? 1 : cs.top_k;
    if (eff_tk >= 1 && eff_tk <= 256) {
        out->route = TRIPI_HEAD_ROUTE_TOPK;
        out->eff_top_k = eff_tk;
    } else {
        out->route = TRIPI_HEAD_ROUTE_FULL_LOGITS;
        out->requires_full_logits = true;
    }
    return out->route;
}

static int backend_slot_reset(TriPiScheduler *s, int slot_id) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v4_q4_slot_reset(tripi_engine_v4_q4(s->eng), slot_id);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v4_moe_slot_reset(tripi_engine_v4_moe(s->eng), slot_id);
    if (s->info.family == TRIPI_FAMILY_GEMMA4) {
        sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
        TriPiGemma4Runner *g4 = tripi_engine_gemma4_runner(s->eng);
        return g4 ? tripi_gemma4_slot_reset(g4, slot_id) : -1;
    }
    return -1;
}

/* Release physical KV pages (MADV_DONTNEED via backend_slot_reset) for any freed or evicted
 * slot that was not immediately re-claimed. Inference-thread exclusive; runs outside s->mu. */
static void sched_release_idle_slots(TriPiScheduler *s) {
    if (!s || !s->eng) return;
    if (s->info.family != TRIPI_FAMILY_QWEN4 &&
        s->info.family != TRIPI_FAMILY_MOE &&
        s->info.family != TRIPI_FAMILY_GEMMA4) {
        return;
    }
    int to_release[TRIPI_SCHED_MAX_SLOTS];
    int n_rel = 0;
    pthread_mutex_lock(&s->mu);
    for (int sid = 0; sid < TRIPI_SCHED_MAX_SLOTS; sid++) {
        if (s->slot_state[sid] == 0 && s->slot_needs_release[sid]) {
            s->slot_needs_release[sid] = false;
            to_release[n_rel++] = sid;
        }
    }
    pthread_mutex_unlock(&s->mu);
    for (int i = 0; i < n_rel; i++) {
        int sid = to_release[i];
        if (backend_slot_reset(s, sid) == 0) {
            pthread_mutex_lock(&s->mu);
            if (s->slot_state[sid] == 0 && !s->slot_needs_release[sid]) {
                s->slot_clean[sid] = true;
            }
            pthread_mutex_unlock(&s->mu);
        }
    }
}

static bool sched_has_idle_slots_to_release_locked(const TriPiScheduler *s) {
    if (!s || !s->eng) return false;
    if (s->info.family != TRIPI_FAMILY_QWEN4 &&
        s->info.family != TRIPI_FAMILY_MOE &&
        s->info.family != TRIPI_FAMILY_GEMMA4) {
        return false;
    }
    for (int sid = 0; sid < TRIPI_SCHED_MAX_SLOTS; sid++) {
        if (s->slot_state[sid] == 0 && s->slot_needs_release[sid]) return true;
    }
    return false;
}

static int backend_slot_copy(TriPiScheduler *s, int dst_slot, int src_slot) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v4_q4_slot_copy(tripi_engine_v4_q4(s->eng), dst_slot, src_slot);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v4_moe_slot_copy(tripi_engine_v4_moe(s->eng), dst_slot, src_slot);
    if (s->info.family == TRIPI_FAMILY_GEMMA4) {
        sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
        TriPiGemma4Runner *g4 = tripi_engine_gemma4_runner(s->eng);
        return g4 ? tripi_gemma4_slot_copy(g4, dst_slot, src_slot) : -1;
    }
    return -1;
}

static size_t backend_slot_serialized_size(TriPiScheduler *s, int slot_id) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v4_q4_slot_serialized_size(tripi_engine_v4_q4(s->eng), slot_id);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v4_moe_slot_serialized_size(tripi_engine_v4_moe(s->eng), slot_id);
    return 0;
}

static int backend_slot_serialize(TriPiScheduler *s, int slot_id, void *buf, size_t cap, size_t *out_bytes) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v4_q4_slot_serialize(tripi_engine_v4_q4(s->eng), slot_id, buf, cap, out_bytes);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v4_moe_slot_serialize(tripi_engine_v4_moe(s->eng), slot_id, buf, cap, out_bytes);
    return -1;
}

static int backend_slot_deserialize(TriPiScheduler *s, int slot_id, const void *buf, size_t len, int *out_n_pos) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v4_q4_slot_deserialize(tripi_engine_v4_q4(s->eng), slot_id, buf, len, out_n_pos);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v4_moe_slot_deserialize(tripi_engine_v4_moe(s->eng), slot_id, buf, len, out_n_pos);
    return -1;
}

/* ============================================================================
 * B1: Persistent TCKP0001 Disk Checkpoints (Atomic 0600 in 0700 dir, SHA-256 Bound)
 * ============================================================================ */
typedef struct {
    char     magic[8];          /* "TCKP0001" */
    uint32_t version;           /* TRIPI_KEY_ENCODING_VERSION (2); rejects legacy v1 cleanly */
    uint32_t family;
    uint32_t nl;
    uint32_t H;
    uint32_t NH;
    uint32_t NKV;
    uint32_t HD;
    uint32_t kv_type;
    int32_t  n_pos;
    uint32_t flags;             /* bit0 = has_recurrent */
    uint64_t payload_bytes;
    uint8_t  key_sha256[32];    /* SHA-256 of prefix_key_hex (binds model+tok+tmpl+kv+tenant+conv+prefix) */
    uint8_t  tokens_sha256[32]; /* SHA-256 of exact int32_t tokens[0..n_pos-1] */
    uint8_t  payload_sha256[32];/* SHA-256 of serialized backend state blob */
    uint8_t  header_sha256[32]; /* SHA-256 of preceding header bytes */
    uint8_t  reserved[72];
} TriPiDiskCkptHeader;

_Static_assert(sizeof(TriPiDiskCkptHeader) == 256, "TriPiDiskCkptHeader must be 256 bytes");

static int write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int read_all_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = read(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static void sched_sha256_raw(const void *data, size_t len, uint8_t out[TRIPI_SHA256_BYTES]) {
    TriPiSha256 h;
    tripi_sha256_init(&h);
    if (data && len > 0) tripi_sha256_update(&h, data, len);
    tripi_sha256_final(&h, out);
}

static int sched_disk_ckpt_write_blob(const char *checkpoint_dir, const TriPiEngineInfo *info,
                                      uint64_t req_gen, uint64_t save_seq,
                                      const char *key_hex, const int32_t *toks, int32_t n_toks,
                                      const uint8_t *blob, size_t blob_sz,
                                      uint64_t *out_total_bytes) {
    if (out_total_bytes) *out_total_bytes = 0;
    if (!checkpoint_dir || !checkpoint_dir[0] || !info || !key_hex || strlen(key_hex) != 64u ||
        !toks || n_toks <= 0 || !blob || blob_sz < 16u || blob_sz > (2ULL << 30)) {
        return -1;
    }

    TriPiDiskCkptHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "TCKP0001", 8u);
    hdr.version       = TRIPI_KEY_ENCODING_VERSION;
    hdr.family        = (uint32_t)info->family;
    hdr.nl            = (uint32_t)info->nl;
    hdr.H             = (uint32_t)info->H;
    hdr.NH            = (uint32_t)info->NH;
    hdr.NKV           = (uint32_t)info->NKV;
    hdr.HD            = (uint32_t)info->HD;
    hdr.kv_type       = (uint32_t)info->kv_type;
    hdr.n_pos         = n_toks;
    hdr.flags         = info->has_recurrent ? 1u : 0u;
    hdr.payload_bytes = (uint64_t)blob_sz;
    sched_sha256_raw(key_hex, 64u, hdr.key_sha256);
    sched_sha256_raw(toks, (size_t)n_toks * sizeof(int32_t), hdr.tokens_sha256);
    sched_sha256_raw(blob, blob_sz, hdr.payload_sha256);
    sched_sha256_raw(&hdr, offsetof(TriPiDiskCkptHeader, header_sha256), hdr.header_sha256);

    char tmp_path[640], dst_path[640];
    int n1 = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp.%ld.%llu.%llu.tckp",
                      checkpoint_dir, (long)getpid(),
                      (unsigned long long)req_gen, (unsigned long long)save_seq);
    int n2 = snprintf(dst_path, sizeof(dst_path), "%s/%s.tckp", checkpoint_dir, key_hex);
    if (n1 <= 0 || (size_t)n1 >= sizeof(tmp_path) || n2 <= 0 || (size_t)n2 >= sizeof(dst_path)) {
        return -5;
    }
    int fd = open(tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) return -6;
    int rc = 0;
    if (write_all_fd(fd, &hdr, sizeof(hdr)) != 0 ||
        write_all_fd(fd, blob, blob_sz) != 0 ||
        fsync(fd) != 0) {
        rc = -7;
    }
    if (close(fd) != 0) rc = -8;
    if (rc != 0) {
        unlink(tmp_path);
        return rc;
    }
    if (rename(tmp_path, dst_path) != 0) {
        unlink(tmp_path);
        return -9;
    }
    if (out_total_bytes) *out_total_bytes = (uint64_t)(sizeof(hdr) + blob_sz);
    return 0;
}

/* Reads and cryptographically verifies a disk checkpoint payload into a malloc'd buffer.
 * Returns: 1 = valid blob in *out_blob, 0 = not found (ENOENT), -1 = corrupt/incompatible. */
static int sched_disk_ckpt_read_blob(const char *checkpoint_dir, const TriPiEngineInfo *info,
                                     const char *key_hex, const int32_t *toks, int32_t n_toks,
                                     uint8_t **out_blob, size_t *out_blob_sz,
                                     uint64_t *out_total_bytes) {
    if (out_blob) *out_blob = NULL;
    if (out_blob_sz) *out_blob_sz = 0;
    if (out_total_bytes) *out_total_bytes = 0;
    if (!checkpoint_dir || !checkpoint_dir[0] || !info || !key_hex || strlen(key_hex) != 64u ||
        !toks || n_toks <= 0 || !out_blob || !out_blob_sz) {
        return 0;
    }

    char path[640];
    int n = snprintf(path, sizeof(path), "%s/%s.tckp", checkpoint_dir, key_hex);
    if (n <= 0 || (size_t)n >= sizeof(path)) return 0;

    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        return (errno == ENOENT) ? 0 : -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(TriPiDiskCkptHeader)) {
        close(fd);
        return -1;
    }
    TriPiDiskCkptHeader hdr;
    if (read_all_fd(fd, &hdr, sizeof(hdr)) != 0) {
        close(fd);
        return -1;
    }
    if (memcmp(hdr.magic, "TCKP0001", 8u) != 0 || hdr.version != TRIPI_KEY_ENCODING_VERSION) {
        close(fd);
        return -1;
    }
    uint8_t exp_hdr_sha[32];
    sched_sha256_raw(&hdr, offsetof(TriPiDiskCkptHeader, header_sha256), exp_hdr_sha);
    if (memcmp(exp_hdr_sha, hdr.header_sha256, 32u) != 0) {
        close(fd);
        return -1;
    }
    if (hdr.family  != (uint32_t)info->family ||
        hdr.nl      != (uint32_t)info->nl ||
        hdr.H       != (uint32_t)info->H ||
        hdr.NH      != (uint32_t)info->NH ||
        hdr.NKV     != (uint32_t)info->NKV ||
        hdr.HD      != (uint32_t)info->HD ||
        hdr.kv_type != (uint32_t)info->kv_type ||
        hdr.flags   != (info->has_recurrent ? 1u : 0u) ||
        hdr.n_pos   != n_toks ||
        hdr.payload_bytes < 16u ||
        hdr.payload_bytes > (2ULL << 30) ||
        (uint64_t)st.st_size != (uint64_t)sizeof(hdr) + hdr.payload_bytes) {
        close(fd);
        return -1;
    }
    uint8_t exp_key_sha[32], exp_tok_sha[32];
    sched_sha256_raw(key_hex, 64u, exp_key_sha);
    sched_sha256_raw(toks, (size_t)n_toks * sizeof(int32_t), exp_tok_sha);
    if (memcmp(exp_key_sha, hdr.key_sha256, 32u) != 0 ||
        memcmp(exp_tok_sha, hdr.tokens_sha256, 32u) != 0) {
        close(fd);
        return -1;
    }

    size_t blob_sz = (size_t)hdr.payload_bytes;
    uint8_t *blob = (uint8_t *)malloc(blob_sz);
    if (!blob) {
        close(fd);
        return -1;
    }
    if (read_all_fd(fd, blob, blob_sz) != 0) {
        free(blob);
        close(fd);
        return -1;
    }
    close(fd);

    uint8_t got_pay_sha[32];
    sched_sha256_raw(blob, blob_sz, got_pay_sha);
    if (memcmp(got_pay_sha, hdr.payload_sha256, 32u) != 0) {
        free(blob);
        return -1;
    }
    *out_blob = blob;
    *out_blob_sz = blob_sz;
    if (out_total_bytes) *out_total_bytes = (uint64_t)(sizeof(hdr) + blob_sz);
    return 1;
}

static void sched_disk_index_upsert_locked(TriPiScheduler *s, const char *ctx_key,
                                           const char *key_hex, const int32_t *toks,
                                           int32_t n_toks, bool on_disk, uint64_t file_bytes) {
    if (!key_hex || strlen(key_hex) != 64u || !toks || n_toks < 16) return;
    int free_idx = -1, lru_idx = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < DISK_CKPT_INDEX_CAP; i++) {
        DiskCkptIndexEntry *e = &s->disk_index[i];
        if (e->valid && strcmp(e->key_hex, key_hex) == 0) {
            e->lru_tick = ++s->disk_lru_clock;
            if (on_disk) e->on_disk = true;
            if (file_bytes > 0) e->file_bytes = file_bytes;
            return;
        }
        if (!e->valid && free_idx < 0) free_idx = i;
        if (e->valid && e->lru_tick < oldest) {
            oldest = e->lru_tick;
            lru_idx = i;
        }
    }
    int idx = (free_idx >= 0) ? free_idx : lru_idx;
    DiskCkptIndexEntry *e = &s->disk_index[idx];
    int32_t *cp = (int32_t *)malloc((size_t)n_toks * sizeof(int32_t));
    if (!cp) return;
    memcpy(cp, toks, (size_t)n_toks * sizeof(int32_t));
    free(e->tokens);
    memset(e, 0, sizeof(*e));
    e->valid      = true;
    e->on_disk    = on_disk;
    e->lru_tick   = ++s->disk_lru_clock;
    e->tokens     = cp;
    e->n_tokens   = n_toks;
    e->file_bytes = file_bytes;
    if (ctx_key && ctx_key[0]) {
        snprintf(e->ctx_key_hex, sizeof(e->ctx_key_hex), "%s", ctx_key);
    }
    snprintf(e->key_hex, sizeof(e->key_hex), "%s", key_hex);
}

static bool sched_disk_has_pending_save_locked(const TriPiScheduler *s, const char *key_hex);

/* Strictly causal longest-complete-prefix lookup in the in-memory disk checkpoint index.
 * Requires exact token match on [0 .. n_tokens - 1] with n_tokens < n_prompt; NEVER matches suffixes.
 * Only selects entries that are already persisted on disk OR currently queued/saving. */
static bool sched_disk_index_find_longest_locked(TriPiScheduler *s, const char *ctx_key,
                                                 const int32_t *toks, int32_t n_prompt,
                                                 char out_key_hex[TRIPI_SHA256_HEX],
                                                 int32_t *out_n_toks) {
    if (!ctx_key || !ctx_key[0] || !toks || n_prompt <= 16) return false;
    int best = -1;
    int32_t best_len = 0;
    for (int i = 0; i < DISK_CKPT_INDEX_CAP; i++) {
        DiskCkptIndexEntry *e = &s->disk_index[i];
        if (!e->valid || !e->tokens || e->n_tokens < 16 || e->n_tokens >= n_prompt) continue;
        if (!e->on_disk && !sched_disk_has_pending_save_locked(s, e->key_hex)) continue;
        if (e->n_tokens <= best_len) continue;
        if (strcmp(e->ctx_key_hex, ctx_key) != 0) continue;
        if (memcmp(e->tokens, toks, (size_t)e->n_tokens * sizeof(int32_t)) == 0) {
            best = i;
            best_len = e->n_tokens;
        }
    }
    if (best < 0) return false;
    s->disk_index[best].lru_tick = ++s->disk_lru_clock;
    if (out_key_hex) memcpy(out_key_hex, s->disk_index[best].key_hex, TRIPI_SHA256_HEX);
    if (out_n_toks) *out_n_toks = best_len;
    return true;
}

static bool sched_disk_has_pending_save_locked(const TriPiScheduler *s, const char *key_hex) {
    if (!key_hex || !key_hex[0]) return false;
    if (s->disk_saving_key[0] && strcmp(s->disk_saving_key, key_hex) == 0) return true;
    for (const DiskCkptJob *j = s->disk_q_head; j; j = j->next) {
        if (j->kind == DISK_JOB_SAVE && strcmp(j->key_hex, key_hex) == 0) return true;
    }
    return false;
}

static void sched_disk_job_free(DiskCkptJob *j) {
    if (!j) return;
    free(j->tokens);
    free(j->blob);
    free(j);
}

static void *sched_disk_worker_main(void *arg) {
    TriPiScheduler *s = (TriPiScheduler *)arg;
    for (;;) {
        pthread_mutex_lock(&s->disk_mu);
        while (!s->disk_q_head && !s->disk_stop) {
            pthread_cond_wait(&s->disk_cv, &s->disk_mu);
        }
        if (!s->disk_q_head && s->disk_stop) {
            pthread_mutex_unlock(&s->disk_mu);
            break;
        }
        DiskCkptJob *job = s->disk_q_head;
        s->disk_q_head = job->next;
        if (!s->disk_q_head) s->disk_q_tail = NULL;
        job->next = NULL;

        if (job->kind == DISK_JOB_SAVE) {
            memcpy(s->disk_saving_key, job->key_hex, TRIPI_SHA256_HEX);
            pthread_mutex_unlock(&s->disk_mu);

            uint64_t fbytes = 0;
            int wrc = sched_disk_ckpt_write_blob(s->checkpoint_dir, &s->info,
                                                 job->req_gen, job->save_seq,
                                                 job->key_hex, job->tokens, job->n_tokens,
                                                 job->blob, job->blob_sz, &fbytes);
            if (wrc == 0) {
                pthread_mutex_lock(&s->mu);
                s->stats.disk_ckpt_saves++;
                s->stats.disk_ckpt_last_bytes = fbytes;
                pthread_mutex_unlock(&s->mu);
            }

            pthread_mutex_lock(&s->disk_mu);
            s->disk_saving_key[0] = '\0';
            if (s->disk_pending_bytes >= job->queued_bytes) {
                s->disk_pending_bytes -= job->queued_bytes;
            } else {
                s->disk_pending_bytes = 0;
            }
            if (wrc == 0) {
                sched_disk_index_upsert_locked(s, job->ctx_key_hex, job->key_hex,
                                               job->tokens, job->n_tokens, true, fbytes);
            } else {
                /* Failed save must not leave an unpersisted index entry obscuring shorter valid prefixes */
                for (int i = 0; i < DISK_CKPT_INDEX_CAP; i++) {
                    DiskCkptIndexEntry *e = &s->disk_index[i];
                    if (e->valid && !e->on_disk && strcmp(e->key_hex, job->key_hex) == 0 &&
                        !sched_disk_has_pending_save_locked(s, job->key_hex)) {
                        free(e->tokens);
                        memset(e, 0, sizeof(*e));
                    }
                }
            }
            pthread_cond_broadcast(&s->disk_done_cv);
            pthread_mutex_unlock(&s->disk_mu);
            sched_disk_job_free(job);
        } else if (job->kind == DISK_JOB_PREFETCH) {
            /* Skip prefetch if stopping or if the request was already cancelled/discarded */
            int slot_idx = -1;
            if (!s->disk_stop) {
                for (int i = 0; i < DISK_PREFETCH_SLOTS; i++) {
                    if (s->disk_prefetches[i].valid && !s->disk_prefetches[i].ready &&
                        s->disk_prefetches[i].req_gen == job->req_gen) {
                        slot_idx = i;
                        break;
                    }
                }
            }
            if (slot_idx < 0) {
                pthread_cond_broadcast(&s->disk_done_cv);
                pthread_mutex_unlock(&s->disk_mu);
                sched_disk_job_free(job);
                continue;
            }
            pthread_mutex_unlock(&s->disk_mu);

            uint8_t *blob = NULL;
            size_t blob_sz = 0;
            uint64_t fbytes = 0;
            int lrc = sched_disk_ckpt_read_blob(s->checkpoint_dir, &s->info,
                                                job->key_hex, job->tokens, job->n_tokens,
                                                &blob, &blob_sz, &fbytes);

            pthread_mutex_lock(&s->disk_mu);
            bool still_live = (s->disk_prefetches[slot_idx].valid &&
                               !s->disk_prefetches[slot_idx].ready &&
                               s->disk_prefetches[slot_idx].req_gen == job->req_gen);
            if (still_live && !s->disk_stop) {
                /* Enforce pending-byte cap strictly on prefetched blobs too */
                uint64_t max_b = s->disk_max_pending_bytes ? s->disk_max_pending_bytes : DISK_CKPT_MAX_PENDING_BYTES;
                if (lrc == 1 && blob && (blob_sz > max_b || s->disk_pending_bytes + blob_sz > max_b)) {
                    free(blob);
                    blob = NULL;
                    blob_sz = 0;
                    lrc = 0;
                }
                s->disk_prefetches[slot_idx].load_rc    = lrc;
                s->disk_prefetches[slot_idx].blob       = blob;
                s->disk_prefetches[slot_idx].blob_sz    = blob_sz;
                s->disk_prefetches[slot_idx].file_bytes = fbytes;
                s->disk_prefetches[slot_idx].ready      = true;
                if (lrc == 1 && blob) s->disk_pending_bytes += blob_sz;
            } else {
                free(blob);
            }
            pthread_cond_broadcast(&s->disk_done_cv);
            pthread_mutex_unlock(&s->disk_mu);
            sched_disk_job_free(job);
        } else {
            pthread_mutex_unlock(&s->disk_mu);
            sched_disk_job_free(job);
        }
    }
    return NULL;
}

static int sched_disk_worker_start(TriPiScheduler *s) {
    if (!s || !s->checkpoint_dir[0]) return 0;
    if (!s->disk_mu_init) {
        pthread_mutex_init(&s->disk_mu, NULL);
        pthread_cond_init(&s->disk_cv, NULL);
        pthread_cond_init(&s->disk_done_cv, NULL);
        s->disk_mu_init = true;
    }
    if (s->disk_max_pending_bytes == 0) {
        s->disk_max_pending_bytes = DISK_CKPT_MAX_PENDING_BYTES;
    }
    pthread_mutex_lock(&s->disk_mu);
    s->disk_stop = false;
    s->disk_worker_ready = true;
    pthread_mutex_unlock(&s->disk_mu);
    if (pthread_create(&s->disk_thread, NULL, sched_disk_worker_main, s) != 0) {
        pthread_mutex_lock(&s->disk_mu);
        s->disk_worker_ready = false;
        s->disk_stop = true;
        pthread_mutex_unlock(&s->disk_mu);
        return -1;
    }
    s->disk_thread_started = true;
    return 0;
}

static void sched_disk_worker_stop(TriPiScheduler *s) {
    if (!s || !s->disk_mu_init) return;
    pthread_mutex_lock(&s->disk_mu);
    s->disk_stop = true;
    s->disk_worker_ready = false;
    pthread_cond_broadcast(&s->disk_cv);
    pthread_cond_broadcast(&s->disk_done_cv);
    pthread_mutex_unlock(&s->disk_mu);
    if (s->disk_thread_started) {
        pthread_join(s->disk_thread, NULL);
        s->disk_thread_started = false;
    }
}

static void sched_disk_worker_destroy(TriPiScheduler *s) {
    if (!s || !s->disk_mu_init) return;
    sched_disk_worker_stop(s);
    while (s->disk_q_head) {
        DiskCkptJob *j = s->disk_q_head;
        s->disk_q_head = j->next;
        sched_disk_job_free(j);
    }
    s->disk_q_tail = NULL;
    for (int i = 0; i < DISK_CKPT_INDEX_CAP; i++) {
        free(s->disk_index[i].tokens);
        memset(&s->disk_index[i], 0, sizeof(s->disk_index[i]));
    }
    for (int i = 0; i < DISK_PREFETCH_SLOTS; i++) {
        free(s->disk_prefetches[i].blob);
        memset(&s->disk_prefetches[i], 0, sizeof(s->disk_prefetches[i]));
    }
    s->disk_pending_bytes = 0;
    pthread_cond_destroy(&s->disk_done_cv);
    pthread_cond_destroy(&s->disk_cv);
    pthread_mutex_destroy(&s->disk_mu);
    s->disk_mu_init = false;
}

/* Enqueues a pre-serialized checkpoint payload onto the byte-bounded background disk worker.
 * Takes ownership of `blob` on success (0); caller retains/frees `blob` on non-zero error. */
static int sched_disk_ckpt_enqueue_blob(TriPiScheduler *s, uint64_t req_gen,
                                        const char *ctx_key, const char *key_hex,
                                        const int32_t *toks, int32_t n_toks,
                                        uint8_t *blob, size_t blob_sz) {
    if (!s || !s->disk_mu_init || !s->checkpoint_dir[0] || !key_hex ||
        strlen(key_hex) != 64u || !toks || n_toks < 16 || !blob || blob_sz < 16u) {
        return -EINVAL;
    }
    int32_t *tok_cp = (int32_t *)malloc((size_t)n_toks * sizeof(int32_t));
    DiskCkptJob *job = (DiskCkptJob *)calloc(1, sizeof(DiskCkptJob));
    if (!tok_cp || !job) {
        free(tok_cp);
        free(job);
        return -ENOMEM;
    }
    memcpy(tok_cp, toks, (size_t)n_toks * sizeof(int32_t));
    job->kind         = DISK_JOB_SAVE;
    job->req_gen      = req_gen;
    job->tokens       = tok_cp;
    job->n_tokens     = n_toks;
    job->blob         = blob;
    job->blob_sz      = blob_sz;
    job->queued_bytes = (uint64_t)blob_sz;
    if (ctx_key && ctx_key[0]) snprintf(job->ctx_key_hex, sizeof(job->ctx_key_hex), "%s", ctx_key);
    snprintf(job->key_hex, sizeof(job->key_hex), "%s", key_hex);

    pthread_mutex_lock(&s->disk_mu);
    uint64_t max_b = s->disk_max_pending_bytes ? s->disk_max_pending_bytes : DISK_CKPT_MAX_PENDING_BYTES;
    if (s->disk_stop || !s->disk_worker_ready ||
        job->queued_bytes > max_b || s->disk_pending_bytes + job->queued_bytes > max_b) {
        pthread_mutex_unlock(&s->disk_mu);
        job->blob = NULL; /* caller still owns blob on error */
        sched_disk_job_free(job);
        return -ENOSPC;
    }
    job->save_seq = ++s->disk_save_seq;
    s->disk_pending_bytes += job->queued_bytes;
    sched_disk_index_upsert_locked(s, ctx_key, key_hex, toks, n_toks, false, 0);
    if (s->disk_q_tail) s->disk_q_tail->next = job;
    else                s->disk_q_head = job;
    s->disk_q_tail = job;
    pthread_cond_signal(&s->disk_cv);
    pthread_mutex_unlock(&s->disk_mu);
    return 0;
}

static int sched_disk_ckpt_enqueue_save(TriPiScheduler *s, int slot_id, uint64_t req_gen,
                                        const char *ctx_key, const char *key_hex,
                                        const int32_t *toks, int32_t n_toks) {
    if (!s || !s->checkpoint_dir[0] || !key_hex || strlen(key_hex) != 64u || !toks || n_toks < 16) return -1;
    size_t blob_sz = backend_slot_serialized_size(s, slot_id);
    if (blob_sz < 16u || blob_sz > (2ULL << 30)) return -2;

    uint8_t *blob = (uint8_t *)malloc(blob_sz);
    if (!blob) return -3;
    size_t written_sz = 0;
    if (backend_slot_serialize(s, slot_id, blob, blob_sz, &written_sz) != 0 || written_sz != blob_sz) {
        free(blob);
        return -4;
    }
    if (s->disk_mu_init) {
        int rc = sched_disk_ckpt_enqueue_blob(s, req_gen, ctx_key, key_hex, toks, n_toks, blob, blob_sz);
        if (rc != 0) free(blob);
        return rc;
    }
    /* Synchronous fallback if disk worker was not started */
    uint64_t fbytes = 0;
    int rc = sched_disk_ckpt_write_blob(s->checkpoint_dir, &s->info, req_gen, 0,
                                        key_hex, toks, n_toks, blob, blob_sz, &fbytes);
    free(blob);
    if (rc == 0) {
        pthread_mutex_lock(&s->mu);
        s->stats.disk_ckpt_saves++;
        s->stats.disk_ckpt_last_bytes = fbytes;
        pthread_mutex_unlock(&s->mu);
    }
    return rc;
}

static void sched_disk_prefetch_start(TriPiScheduler *s, uint64_t req_gen,
                                      const char *ctx_key, const char *prefix_key,
                                      const int32_t *toks, int32_t n_prompt, int32_t prefix_len) {
    if (!s || !s->disk_mu_init || !s->checkpoint_dir[0] || !toks || n_prompt <= 16) return;

    char target_key[TRIPI_SHA256_HEX];
    target_key[0] = '\0';
    int32_t target_len = 0;

    pthread_mutex_lock(&s->disk_mu);
    if (s->disk_stop || !s->disk_worker_ready) {
        pthread_mutex_unlock(&s->disk_mu);
        return;
    }
    if (ctx_key && ctx_key[0]) {
        (void)sched_disk_index_find_longest_locked(s, ctx_key, toks, n_prompt, target_key, &target_len);
    }
    if (!target_key[0] && prefix_len >= 16 && prefix_len < n_prompt && prefix_key && strlen(prefix_key) == 64u) {
        memcpy(target_key, prefix_key, TRIPI_SHA256_HEX);
        target_len = prefix_len;
    }
    if (!target_key[0] || target_len < 16 || target_len >= n_prompt) {
        pthread_mutex_unlock(&s->disk_mu);
        return;
    }
    int slot_idx = -1;
    for (int i = 0; i < DISK_PREFETCH_SLOTS; i++) {
        if (!s->disk_prefetches[i].valid) { slot_idx = i; break; }
    }
    if (slot_idx < 0) {
        pthread_mutex_unlock(&s->disk_mu);
        return;
    }

    int32_t *tok_cp = (int32_t *)malloc((size_t)target_len * sizeof(int32_t));
    DiskCkptJob *job = (DiskCkptJob *)calloc(1, sizeof(DiskCkptJob));
    if (!tok_cp || !job) {
        free(tok_cp);
        free(job);
        pthread_mutex_unlock(&s->disk_mu);
        return;
    }
    memcpy(tok_cp, toks, (size_t)target_len * sizeof(int32_t));
    job->kind     = DISK_JOB_PREFETCH;
    job->req_gen  = req_gen;
    job->tokens   = tok_cp;
    job->n_tokens = target_len;
    memcpy(job->key_hex, target_key, TRIPI_SHA256_HEX);

    DiskPrefetchSlot *ps = &s->disk_prefetches[slot_idx];
    memset(ps, 0, sizeof(*ps));
    ps->valid    = true;
    ps->ready    = false;
    ps->req_gen  = req_gen;
    ps->n_tokens = target_len;
    memcpy(ps->key_hex, target_key, TRIPI_SHA256_HEX);

    if (s->disk_q_tail) s->disk_q_tail->next = job;
    else                s->disk_q_head = job;
    s->disk_q_tail = job;
    pthread_cond_signal(&s->disk_cv);
    pthread_mutex_unlock(&s->disk_mu);
}

static void sched_disk_prefetch_discard(TriPiScheduler *s, uint64_t req_gen) {
    if (!s || !s->disk_mu_init || req_gen == 0) return;
    pthread_mutex_lock(&s->disk_mu);
    bool discarded = false;
    for (int i = 0; i < DISK_PREFETCH_SLOTS; i++) {
        DiskPrefetchSlot *ps = &s->disk_prefetches[i];
        if (ps->valid && ps->req_gen == req_gen) {
            if (ps->ready && ps->blob) {
                if (s->disk_pending_bytes >= ps->blob_sz) s->disk_pending_bytes -= ps->blob_sz;
                else s->disk_pending_bytes = 0;
                free(ps->blob);
            }
            memset(ps, 0, sizeof(*ps));
            discarded = true;
        }
    }
    if (discarded) {
        pthread_cond_broadcast(&s->disk_done_cv);
    }
    pthread_mutex_unlock(&s->disk_mu);
}

/* Consumes a prefetched (or synchronously loaded) verified disk checkpoint blob for `r`.
 * Waits for any in-flight save of the target key so back-to-back requests never see ENOENT.
 * Returns: 1 = valid blob in *out_blob, 0 = not found, -1 = corrupt/rejected. */
static int sched_disk_ckpt_acquire_blob(TriPiScheduler *s, uint64_t req_gen,
                                        const char *ctx_key, const char *prefix_key,
                                        const int32_t *toks, int32_t n_prompt, int32_t prefix_len,
                                        char out_key_hex[TRIPI_SHA256_HEX], int32_t *out_n_toks,
                                        uint8_t **out_blob, size_t *out_blob_sz,
                                        uint64_t *out_total_bytes) {
    if (out_key_hex) out_key_hex[0] = '\0';
    if (out_n_toks) *out_n_toks = 0;
    if (out_blob) *out_blob = NULL;
    if (out_blob_sz) *out_blob_sz = 0;
    if (out_total_bytes) *out_total_bytes = 0;
    if (!s || !s->checkpoint_dir[0] || !toks || n_prompt <= 16) return 0;

    /* 1. Check if submit() already started an async prefetch for this exact req_gen */
    if (s->disk_mu_init) {
        pthread_mutex_lock(&s->disk_mu);
        int slot_idx = -1;
        for (int i = 0; i < DISK_PREFETCH_SLOTS; i++) {
            if (s->disk_prefetches[i].valid && s->disk_prefetches[i].req_gen == req_gen) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx >= 0) {
            while (s->disk_prefetches[slot_idx].valid &&
                   s->disk_prefetches[slot_idx].req_gen == req_gen &&
                   !s->disk_prefetches[slot_idx].ready && !s->disk_stop) {
                pthread_cond_wait(&s->disk_done_cv, &s->disk_mu);
            }
            DiskPrefetchSlot *ps = &s->disk_prefetches[slot_idx];
            if (ps->valid && ps->req_gen == req_gen && ps->ready) {
                int lrc = ps->load_rc;
                if (lrc == 1 && ps->blob) {
                    if (s->disk_pending_bytes >= ps->blob_sz) s->disk_pending_bytes -= ps->blob_sz;
                    else s->disk_pending_bytes = 0;
                    *out_blob = ps->blob;
                    *out_blob_sz = ps->blob_sz;
                    if (out_total_bytes) *out_total_bytes = ps->file_bytes;
                    if (out_key_hex) memcpy(out_key_hex, ps->key_hex, TRIPI_SHA256_HEX);
                    if (out_n_toks) *out_n_toks = ps->n_tokens;
                } else {
                    free(ps->blob);
                }
                memset(ps, 0, sizeof(*ps));
                pthread_mutex_unlock(&s->disk_mu);
                return lrc;
            }
            /* Prefetch slot was invalidated (request cancelled) or stopping: do not fall back to sync I/O */
            pthread_mutex_unlock(&s->disk_mu);
            return 0;
        } else {
            pthread_mutex_unlock(&s->disk_mu);
        }
    }

    /* 2. Direct fallback: resolve longest causal prefix in disk_index or explicit prefix_key,
     *    wait for any in-flight save for that key, then read+verify. */
    char target_key[TRIPI_SHA256_HEX];
    target_key[0] = '\0';
    int32_t target_len = 0;

    if (s->disk_mu_init) {
        pthread_mutex_lock(&s->disk_mu);
        if (ctx_key && ctx_key[0]) {
            (void)sched_disk_index_find_longest_locked(s, ctx_key, toks, n_prompt, target_key, &target_len);
        }
        if (!target_key[0] && prefix_len >= 16 && prefix_len < n_prompt && prefix_key && strlen(prefix_key) == 64u) {
            memcpy(target_key, prefix_key, TRIPI_SHA256_HEX);
            target_len = prefix_len;
        }
        while (target_key[0] && sched_disk_has_pending_save_locked(s, target_key) && !s->disk_stop) {
            pthread_cond_wait(&s->disk_done_cv, &s->disk_mu);
        }
        pthread_mutex_unlock(&s->disk_mu);
    } else if (prefix_len >= 16 && prefix_len < n_prompt && prefix_key && strlen(prefix_key) == 64u) {
        memcpy(target_key, prefix_key, TRIPI_SHA256_HEX);
        target_len = prefix_len;
    }

    if (!target_key[0] || target_len < 16 || target_len >= n_prompt) return 0;
    int lrc = sched_disk_ckpt_read_blob(s->checkpoint_dir, &s->info,
                                        target_key, toks, target_len,
                                        out_blob, out_blob_sz, out_total_bytes);
    if (lrc == 1) {
        if (out_key_hex) memcpy(out_key_hex, target_key, TRIPI_SHA256_HEX);
        if (out_n_toks) *out_n_toks = target_len;
        if (s->disk_mu_init && ctx_key && ctx_key[0]) {
            pthread_mutex_lock(&s->disk_mu);
            sched_disk_index_upsert_locked(s, ctx_key, target_key, toks, target_len,
                                           true, out_total_bytes ? *out_total_bytes : 0);
            pthread_mutex_unlock(&s->disk_mu);
        }
    }
    return lrc;
}

static int sched_disk_ckpt_load_for_req(TriPiScheduler *s, TriPiSchedReq *r,
                                        char out_key_hex[TRIPI_SHA256_HEX],
                                        int32_t *out_n_toks, uint64_t *out_total_bytes) {
    uint8_t *blob = NULL;
    size_t blob_sz = 0;
    int32_t n_toks = 0;
    int lrc = sched_disk_ckpt_acquire_blob(s, r->req_gen, r->ctx_key, r->prefix_key,
                                           r->prompt_ids, r->n_prompt, r->prefix_len,
                                           out_key_hex, &n_toks, &blob, &blob_sz, out_total_bytes);
    if (lrc != 1) return lrc;

    /* P1-2: backend_slot_deserialize may mutate KV + recurrent state before length-guard
     * rejection; mark slot dirty beforehand so fallback cold admission always resets it. */
    if (r->slot_id >= 0 && r->slot_id < TRIPI_SCHED_MAX_SLOTS) {
        pthread_mutex_lock(&s->mu);
        s->slot_clean[r->slot_id] = false;
        pthread_mutex_unlock(&s->mu);
    }

    int restored_pos = 0;
    int drc = backend_slot_deserialize(s, r->slot_id, blob, blob_sz, &restored_pos);
    free(blob);
    if (drc != 0 || restored_pos != n_toks) {
        return -1;
    }
    if (out_n_toks) *out_n_toks = restored_pos;
    return 1;
}

static int sched_evict_prefix_idx_locked(TriPiScheduler *s, int victim) {
    int sid = s->prefixes[victim].slot_id;
    free(s->prefixes[victim].tokens);
    memset(&s->prefixes[victim], 0, sizeof(PrefixEntry));
    if (sid >= 0 && sid < TRIPI_SCHED_MAX_SLOTS && s->slot_state[sid] == 2) {
        s->slot_state[sid]         = 0;
        s->slot_gen[sid]           = 0;
        s->slot_needs_release[sid] = true;
        s->slot_clean[sid]         = false;
    }
    s->stats.prefix_evictions++;
    return sid;
}

static int sched_evict_one_unpinned_prefix_locked(TriPiScheduler *s) {
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        PrefixEntry *pe = &s->prefixes[i];
        if (!pe->valid) continue;
        if (!pe->complete || pe->pin_count > 0) {
            continue;
        }
        if (pe->lru_tick < oldest) {
            oldest = pe->lru_tick;
            victim = i;
        }
    }
    if (victim < 0) {
        s->stats.prefix_evict_blocked++;
        return -1;
    }
    return sched_evict_prefix_idx_locked(s, victim);
}

/* Lineage-aware eviction: prefer superseding the longest unpinned strict-prefix ancestor
 * from the same context before evicting another conversation's checkpoint via LRU. */
static int sched_evict_for_prefix_locked(TriPiScheduler *s, const char *ctx_key_hex,
                                         const int32_t *toks, int32_t n_toks) {
    if (ctx_key_hex && ctx_key_hex[0] && toks && n_toks > 16) {
        int best_anc = -1;
        int32_t best_len = 0;
        for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
            PrefixEntry *pe = &s->prefixes[i];
            if (!pe->valid || !pe->complete || pe->pin_count > 0) continue;
            if (pe->n_tokens >= n_toks || pe->n_tokens <= best_len) continue;
            if (strcmp(pe->ctx_key_hex, ctx_key_hex) != 0) continue;
            if (memcmp(pe->tokens, toks, (size_t)pe->n_tokens * sizeof(int32_t)) == 0) {
                best_len = pe->n_tokens;
                best_anc = i;
            }
        }
        if (best_anc >= 0) {
            return sched_evict_prefix_idx_locked(s, best_anc);
        }
    }
    return sched_evict_one_unpinned_prefix_locked(s);
}

static int sched_alloc_active_slot_locked(TriPiScheduler *s, uint64_t req_gen) {
    int limit = min_i(s->cfg.max_total_slots, TRIPI_SCHED_MAX_SLOTS);
    for (int sid = 0; sid < limit; sid++) {
        if (s->slot_state[sid] == 0) {
            s->slot_state[sid]         = 1;
            s->slot_gen[sid]           = req_gen;
            s->slot_needs_release[sid] = false;
            return sid;
        }
    }
    int evicted = sched_evict_one_unpinned_prefix_locked(s);
    if (evicted >= 0 && evicted < limit) {
        s->slot_state[evicted]         = 1;
        s->slot_gen[evicted]           = req_gen;
        s->slot_needs_release[evicted] = false;
        return evicted;
    }
    return -1;
}

static void sched_free_active_slot_locked(TriPiScheduler *s, int sid, uint64_t req_gen) {
    if (sid < 0 || sid >= TRIPI_SCHED_MAX_SLOTS) return;
    if (s->slot_state[sid] == 1 && s->slot_gen[sid] == req_gen) {
        s->slot_state[sid]         = 0;
        s->slot_gen[sid]           = 0;
        s->slot_needs_release[sid] = true;
        s->slot_clean[sid]         = false;
    }
}

static int sched_find_prefix_locked(TriPiScheduler *s, const char *key_hex,
                                    const int32_t *toks, int32_t n_toks) {
    if (!key_hex || !key_hex[0] || !toks || n_toks <= 0) return -1;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        PrefixEntry *pe = &s->prefixes[i];
        if (!pe->valid || !pe->complete) continue;
        if (pe->n_tokens != n_toks) continue; /* Exact match (non-truncatable recurrent safe!) */
        if (strcmp(pe->key_hex, key_hex) != 0) continue;
        if (memcmp(pe->tokens, toks, (size_t)n_toks * sizeof(int32_t)) == 0) {
            pe->lru_tick = ++s->lru_clock;
            return i;
        }
    }
    return -1;
}

/* Find the longest complete checkpoint whose full token sequence is a strict prefix
 * of toks[0..n_toks-1] under the same context identity (100% recurrent-safe: never truncates). */
static int sched_find_longest_prefix_locked(TriPiScheduler *s, const char *ctx_key_hex,
                                            const int32_t *toks, int32_t n_toks) {
    if (!ctx_key_hex || !ctx_key_hex[0] || !toks || n_toks <= 16) return -1;
    int best = -1;
    int32_t best_len = 0;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        PrefixEntry *pe = &s->prefixes[i];
        if (!pe->valid || !pe->complete) continue;
        if (pe->n_tokens < 16 || pe->n_tokens >= n_toks || pe->n_tokens <= best_len) continue;
        if (strcmp(pe->ctx_key_hex, ctx_key_hex) != 0) continue;
        if (memcmp(pe->tokens, toks, (size_t)pe->n_tokens * sizeof(int32_t)) == 0) {
            best_len = pe->n_tokens;
            best = i;
        }
    }
    if (best >= 0) s->prefixes[best].lru_tick = ++s->lru_clock;
    return best;
}

static int sched_reserve_prefix_slot_locked(TriPiScheduler *s, const char *ctx_key_hex,
                                            const char *key_hex,
                                            const int32_t *toks, int32_t n_toks,
                                            int *out_entry_idx) {
    *out_entry_idx = -1;
    if (s->cfg.max_prefix_slots <= 0) return -1;
    int existing = sched_find_prefix_locked(s, key_hex, toks, n_toks);
    if (existing >= 0) return -2; /* Already cached */

    /* Count current prefix entries */
    int cur_prefixes = 0;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid) cur_prefixes++;
    }
    if (cur_prefixes >= s->cfg.max_prefix_slots) {
        if (sched_evict_for_prefix_locked(s, ctx_key_hex, toks, n_toks) < 0) return -1;
    }

    int limit = min_i(s->cfg.max_total_slots, TRIPI_SCHED_MAX_SLOTS);
    /* Prefer higher slot indices first (8..15) so active slots stay 0..7 when possible */
    int sid = -1;
    for (int i = limit - 1; i >= 0; i--) {
        if (s->slot_state[i] == 0) { sid = i; break; }
    }
    if (sid < 0) {
        sid = sched_evict_for_prefix_locked(s, ctx_key_hex, toks, n_toks);
        if (sid < 0 || sid >= limit) return -1;
    }

    int eidx = -1;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (!s->prefixes[i].valid) { eidx = i; break; }
    }
    if (eidx < 0) return -1;

    int32_t *tok_cp = (int32_t *)malloc((size_t)n_toks * sizeof(int32_t));
    if (!tok_cp) return -1;
    memcpy(tok_cp, toks, (size_t)n_toks * sizeof(int32_t));

    s->slot_state[sid]         = 2;
    s->slot_gen[sid]           = 0;
    s->slot_needs_release[sid] = false;
    s->slot_clean[sid]         = false;
    PrefixEntry *pe    = &s->prefixes[eidx];
    memset(pe, 0, sizeof(*pe));
    pe->valid        = true;
    pe->complete     = false; /* Invisible until slot copy completes! */
    pe->slot_id      = sid;
    pe->pin_count    = 1;     /* Protected while copying */
    pe->lru_tick     = ++s->lru_clock;
    snprintf(pe->ctx_key_hex, sizeof(pe->ctx_key_hex), "%s", ctx_key_hex ? ctx_key_hex : "");
    snprintf(pe->key_hex, sizeof(pe->key_hex), "%s", key_hex);
    pe->tokens       = tok_cp;
    pe->n_tokens     = n_toks;
    pe->is_recurrent = s->info.has_recurrent;
    *out_entry_idx   = eidx;
    return sid;
}

/* Zero-copy transfer of a finished active slot into an immutable turn-boundary checkpoint. */
static bool sched_transfer_active_to_prefix_locked(TriPiScheduler *s, int active_sid, uint64_t req_gen,
                                                   const char *ctx_key_hex, const char *key_hex,
                                                   const int32_t *toks, int32_t n_toks) {
    if (active_sid < 0 || active_sid >= TRIPI_SCHED_MAX_SLOTS) return false;
    if (s->slot_state[active_sid] != 1 || s->slot_gen[active_sid] != req_gen) return false;
    if (s->cfg.max_prefix_slots <= 0 || !toks || n_toks < 16) return false;
    if (sched_find_prefix_locked(s, key_hex, toks, n_toks) >= 0) return false;

    int cur_prefixes = 0;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid) cur_prefixes++;
    }
    if (cur_prefixes >= s->cfg.max_prefix_slots) {
        if (sched_evict_for_prefix_locked(s, ctx_key_hex, toks, n_toks) < 0) return false;
    }

    int eidx = -1;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (!s->prefixes[i].valid) { eidx = i; break; }
    }
    if (eidx < 0) return false;

    int32_t *tok_cp = (int32_t *)malloc((size_t)n_toks * sizeof(int32_t));
    if (!tok_cp) return false;
    memcpy(tok_cp, toks, (size_t)n_toks * sizeof(int32_t));

    s->slot_state[active_sid]         = 2;
    s->slot_gen[active_sid]           = 0;
    s->slot_needs_release[active_sid] = false;
    s->slot_clean[active_sid]         = false;
    PrefixEntry *pe           = &s->prefixes[eidx];
    memset(pe, 0, sizeof(*pe));
    pe->valid        = true;
    pe->complete     = true;
    pe->slot_id      = active_sid;
    pe->pin_count    = 0;
    pe->lru_tick     = ++s->lru_clock;
    snprintf(pe->ctx_key_hex, sizeof(pe->ctx_key_hex), "%s", ctx_key_hex ? ctx_key_hex : "");
    snprintf(pe->key_hex, sizeof(pe->key_hex), "%s", key_hex);
    pe->tokens       = tok_cp;
    pe->n_tokens     = n_toks;
    pe->is_recurrent = s->info.has_recurrent;
    s->stats.prefix_saves++;
    return true;
}

/* ============================================================================
 * Backpressure Queue Push / Pop & Stop-String Detection
 * ============================================================================ */
static bool req_push_piece(TriPiSchedReq *r, int32_t tok_id, const char *piece, size_t len) {
    if (!r->stream || len == 0) return true;

    bool was_empty = false, hit_pause = false, hit_hard = false;
    pthread_mutex_lock(&r->mu);
    if (r->client_closed || r->cancelled) {
        pthread_mutex_unlock(&r->mu);
        return false;
    }
    if (sse_ring_reserve_locked(r, len) != 0) {
        pthread_mutex_unlock(&r->mu);
        return false;
    }
    /* Append into the per-request ring (W9.3): no per-fragment allocation, a wrapping piece is split. */
    was_empty = (r->sse_fcount == 0u);
    size_t pos = r->sse_wpos;
    if (pos + len <= r->sse_cap) {
        memcpy(r->sse_buf + pos, piece, len);
    } else {
        size_t n1 = r->sse_cap - pos;
        memcpy(r->sse_buf + pos, piece, n1);
        memcpy(r->sse_buf, piece + n1, len - n1);
    }
    r->sse_wpos = (pos + len >= r->sse_cap) ? (pos + len - r->sse_cap) : (pos + len);
    SseFrag *f = &r->sse_frag[(r->sse_fhead + r->sse_fcount) & (r->sse_fcap - 1u)];
    f->off    = pos;
    f->len    = (uint32_t)len;
    f->tok_id = tok_id;
    r->sse_fcount++;
    r->queued_bytes += len;

    if (r->queued_bytes >= r->high_water_bytes && !r->paused) {
        r->paused = true;
        r->paused_since_ms = sched_mono_ms();
        hit_pause = true;
    }
    if (r->queued_bytes >= r->hard_water_bytes) {
        r->cancelled = true;
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "backpressure");
        hit_hard = true;
    }
    pthread_mutex_unlock(&r->mu);
    if (was_empty || hit_hard) efd_signal(r->wake_efd);

    if (hit_pause || hit_hard) {
        pthread_mutex_lock(&r->owner->mu);
        if (hit_pause) r->owner->stats.sse_pauses++;
        if (hit_hard)  r->owner->stats.sse_cancels++;
        pthread_mutex_unlock(&r->owner->mu);
    }
    return !hit_hard;
}

static bool req_check_backpressure(TriPiSchedReq *r, bool *out_paused) {
    *out_paused = false;
    bool cancel_stall = false;
    pthread_mutex_lock(&r->mu);
    if (r->client_closed || r->cancelled) {
        pthread_mutex_unlock(&r->mu);
        return false;
    }
    if (r->paused) {
        uint64_t now = sched_mono_ms();
        if (r->stall_deadline_ms > 0 && now >= r->paused_since_ms &&
            (int)(now - r->paused_since_ms) >= r->stall_deadline_ms) {
            r->cancelled = true;
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "backpressure");
            cancel_stall = true;
        } else {
            *out_paused = true;
        }
    }
    pthread_mutex_unlock(&r->mu);
    if (cancel_stall) {
        efd_signal(r->wake_efd);
        pthread_mutex_lock(&r->owner->mu);
        r->owner->stats.sse_cancels++;
        pthread_mutex_unlock(&r->owner->mu);
        return false;
    }
    return true;
}

static int cmp_dbl_asc(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static inline bool sched_is_stopped(const TriPiScheduler *s) {
    return atomic_load_explicit(&s->stop, memory_order_acquire);
}

static bool req_is_batch_eligible(const TriPiScheduler *s, const TriPiSchedReq *r);
static bool req_wants_single_stream(const TriPiScheduler *s, const TriPiSchedReq *r, int n_waiting);

/* ============================================================================
 * S1 Centralized Queue Admission, Tenant Accounting, Fairness & Expiry Helpers
 *
 * ALL wait-list manipulation across single-stream, continuous batch, PixelLM,
 * shutdown, cancel, expiry timer, and prefetch publication goes exclusively
 * through these helpers under s->mu so global & per-tenant pending/queued/active
 * counters, deadlines, and terminal ownership stay strictly atomic.
 * ============================================================================ */
static int sched_effective_max_queued(const TriPiScheduler *s) {
    if (s && s->cfg.max_queued > 0 && s->cfg.max_queued <= TRIPI_SCHED_MAX_QUEUED_CAP) {
        return s->cfg.max_queued;
    }
    return TRIPI_SCHED_MAX_QUEUED_CAP;
}

static int sched_effective_max_queued_per_tenant(const TriPiScheduler *s) {
    if (s && s->cfg.max_queued_per_tenant > 0 &&
        s->cfg.max_queued_per_tenant <= TRIPI_SCHED_MAX_QUEUED_TENANT_CAP) {
        return s->cfg.max_queued_per_tenant;
    }
    return 0; /* 0 = per-tenant limit disabled (legacy default) */
}

static int sched_prio_bucket(TriPiSchedPriority p) {
    if (p == TRIPI_PRIO_INTERACTIVE) return 2;
    if (p == TRIPI_PRIO_BATCH)       return 0;
    return 1; /* TRIPI_PRIO_NORMAL */
}

static int sched_tenant_find_locked(const TriPiScheduler *s, const char *tenant_id) {
    const char *key = tenant_id ? tenant_id : "";
    for (int i = 0; i < TRIPI_SCHED_MAX_TENANTS; i++) {
        if (s->tenants[i].in_use && strcmp(s->tenants[i].tenant_id, key) == 0) {
            return i;
        }
    }
    return -1;
}

/* Always succeeds under the 256 queued/pending + 64 active = 320 slot bound:
 * reuses an existing slot, takes an unused slot, or recycles the least-recently-served
 * completely idle slot (pending == queued == active == 0). */
static int sched_tenant_find_or_alloc_locked(TriPiScheduler *s, const char *tenant_id) {
    const char *key = tenant_id ? tenant_id : "";
    int free_idx = -1;
    int idle_victim = -1;
    uint64_t oldest_idle = UINT64_MAX;

    for (int i = 0; i < TRIPI_SCHED_MAX_TENANTS; i++) {
        SchedTenantSlot *t = &s->tenants[i];
        if (!t->in_use) {
            if (free_idx < 0) free_idx = i;
            continue;
        }
        if (strcmp(t->tenant_id, key) == 0) {
            return i;
        }
        if (t->pending_count == 0 && t->queued_count == 0 && t->active_count == 0) {
            if (t->last_served_seq <= oldest_idle) {
                oldest_idle = t->last_served_seq;
                idle_victim = i;
            }
        }
    }
    int idx = (free_idx >= 0) ? free_idx : idle_victim;
    if (idx < 0) return -1;
    SchedTenantSlot *t = &s->tenants[idx];
    memset(t, 0, sizeof(*t));
    t->in_use = true;
    snprintf(t->tenant_id, sizeof(t->tenant_id), "%s", key);
    return idx;
}

static TriPiSchedSubmitStatus sched_q_reserve_pending_locked(
    TriPiScheduler *s, const char *tenant_id, int *out_tidx
) {
    if (out_tidx) *out_tidx = -1;
    if (sched_is_stopped(s)) {
        s->stats.queue_rejections_shutdown++;
        return TRIPI_SCHED_ERR_SHUTDOWN;
    }
    int max_q = sched_effective_max_queued(s);
    if (s->n_waiting + s->n_pending >= max_q) {
        s->stats.queue_rejections_global++;
        return TRIPI_SCHED_ERR_FULL_GLOBAL;
    }
    int tidx = sched_tenant_find_or_alloc_locked(s, tenant_id);
    if (tidx < 0) {
        s->stats.queue_rejections_global++;
        return TRIPI_SCHED_ERR_FULL_GLOBAL;
    }
    int max_tq = sched_effective_max_queued_per_tenant(s);
    if (max_tq > 0 &&
        (s->tenants[tidx].queued_count + s->tenants[tidx].pending_count) >= max_tq) {
        s->stats.queue_rejections_tenant++;
        return TRIPI_SCHED_ERR_FULL_TENANT;
    }
    s->n_pending++;
    s->tenants[tidx].pending_count++;
    s->stats.pending_requests = s->n_pending;
    if (out_tidx) *out_tidx = tidx;
    return TRIPI_SCHED_OK;
}

static void sched_q_unreserve_pending_locked(TriPiScheduler *s, int tidx) {
    if (s->n_pending > 0) s->n_pending--;
    if (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS && s->tenants[tidx].pending_count > 0) {
        s->tenants[tidx].pending_count--;
    }
    s->stats.pending_requests = s->n_pending;
    if (s->n_pending == 0) pthread_cond_broadcast(&s->excl_cv);
}

static void sched_recompute_earliest_deadline_locked(TriPiScheduler *s) {
    bool found = false;
    uint64_t earliest = UINT64_MAX;
    for (TriPiSchedReq *r = s->wait_head; r; r = r->q_next) {
        if (r->in_wait_queue && !r->terminal_claimed && r->has_deadline) {
            if (!found || r->deadline_ns < earliest) {
                earliest = r->deadline_ns;
                found = true;
            }
        }
    }
    s->has_earliest_deadline = found;
    s->earliest_deadline_ns  = found ? earliest : 0ULL;
}

/* Detach any queued request (head, middle, or tail) in O(1) and maintain all counters atomically. */
static void sched_q_detach(TriPiScheduler *s, TriPiSchedReq *r) {
    if (!s || !r || !r->in_wait_queue) return;
    if (r->q_prev) r->q_prev->q_next = r->q_next;
    else           s->wait_head      = r->q_next;
    if (r->q_next) r->q_next->q_prev = r->q_prev;
    else           s->wait_tail      = r->q_prev;
    r->q_prev        = NULL;
    r->q_next        = NULL;
    r->in_wait_queue = false;

    if (s->n_waiting > 0) s->n_waiting--;
    int pb = sched_prio_bucket(r->priority);
    if (s->n_waiting_prio[pb] > 0) s->n_waiting_prio[pb]--;
    int tidx = r->tenant_idx;
    if (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS) {
        if (s->tenants[tidx].queued_count > 0) s->tenants[tidx].queued_count--;
        if (s->tenants[tidx].queued_by_prio[pb] > 0) s->tenants[tidx].queued_by_prio[pb]--;
    }
    if (req_is_batch_eligible(s, r) && s->n_waiting_batch > 0) {
        s->n_waiting_batch--;
        atomic_store_explicit(&s->waiting_batch_atomic, s->n_waiting_batch, memory_order_release);
    }
    s->stats.queued_requests = s->n_waiting;

    if (r->has_deadline && s->has_earliest_deadline && r->deadline_ns <= s->earliest_deadline_ns) {
        sched_recompute_earliest_deadline_locked(s);
    }
}

/* Single authoritative queue publication helper (called under s->mu after all fallible steps,
 * shutdown checks, and deadline checks succeed). Atomically converts pending -> queued and
 * transfers caller's borrowed MKKV ref ONLY upon publication (TRIPI_SCHED_OK). */
static void sched_q_push(TriPiScheduler *s, TriPiSchedReq *r,
                         const TriPiSchedSubmit *sub, bool borrow_mkkv_ref) {
    if (borrow_mkkv_ref && sub) {
        r->mkkv_v2_ref         = sub->mkkv_v2_ref;
        r->mkkv_v2_ref_ctx     = sub->mkkv_v2_ref_ctx;
        r->mkkv_v2_ref_release = sub->mkkv_v2_ref_release;
    }
    if (sub && r->mkkv_hydrated_borrow_pending) {
        r->mkkv_hydrated_page    = sub->mkkv_hydrated_page;
        r->mkkv_hydrated_ctx     = sub->mkkv_hydrated_ctx;
        r->mkkv_hydrated_release = sub->mkkv_hydrated_release;
        r->mkkv_hydrated_borrow_pending = false;
    }
    if (sub && r->hybrid_borrow_pending) {
        r->hybrid_state_ref         = sub->hybrid_state_ref;
        r->hybrid_state_ref_ctx     = sub->hybrid_state_ref_ctx;
        r->hybrid_state_ref_release = sub->hybrid_state_ref_release;
    }
    int tidx = r->tenant_idx;
    if (s->n_pending > 0) s->n_pending--;
    if (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS && s->tenants[tidx].pending_count > 0) {
        s->tenants[tidx].pending_count--;
    }
    if (s->n_pending == 0 && sched_is_stopped(s)) pthread_cond_broadcast(&s->excl_cv);

    r->enqueued_seq  = ++s->next_enq_seq;
    r->q_state       = REQ_STATE_QUEUED;
    r->in_wait_queue = true;
    r->q_prev        = s->wait_tail;
    r->q_next        = NULL;
    if (s->wait_tail) s->wait_tail->q_next = r;
    else              s->wait_head         = r;
    s->wait_tail = r;

    int pb = sched_prio_bucket(r->priority);
    s->n_waiting++;
    s->n_waiting_prio[pb]++;
    if (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS) {
        s->tenants[tidx].queued_count++;
        s->tenants[tidx].queued_by_prio[pb]++;
    }
    if (req_is_batch_eligible(s, r)) {
        s->n_waiting_batch++;
        atomic_store_explicit(&s->waiting_batch_atomic, s->n_waiting_batch, memory_order_release);
    }
    s->stats.total_submitted++;
    s->stats.queued_requests  = s->n_waiting;
    s->stats.pending_requests = s->n_pending;

    if (r->has_deadline) {
        if (!s->has_earliest_deadline || r->deadline_ns < s->earliest_deadline_ns) {
            s->earliest_deadline_ns  = r->deadline_ns;
            s->has_earliest_deadline = true;
            if (s->timer_cv_init) pthread_cond_signal(&s->timer_cv);
        }
    }
    pthread_cond_broadcast(&s->wake_cv);
}

/* Sweep & detach all expired waiting requests (including non-head entries!) under s->mu,
 * claiming single terminal ownership for each. Caller MUST finish them OUTSIDE s->mu. */
static int sched_q_sweep_expired_locked(TriPiScheduler *s, uint64_t now_ns,
                                        TriPiSchedReq **out_expired, int max_expired,
                                        int *io_n_expired) {
    if (!s || !s->wait_head || !s->has_earliest_deadline || now_ns < s->earliest_deadline_ns) {
        return 0;
    }
    if (!out_expired || !io_n_expired || *io_n_expired >= max_expired) {
        return 0;
    }
    int detached = 0;
    TriPiSchedReq *r = s->wait_head;
    while (r && *io_n_expired < max_expired) {
        TriPiSchedReq *next = r->q_next;
        if (r->q_state == REQ_STATE_QUEUED && !r->terminal_claimed &&
            r->has_deadline && now_ns >= r->deadline_ns) {
            sched_q_detach(s, r);
            r->terminal_claimed = true;
            r->q_state          = REQ_STATE_FINISHED;
            out_expired[(*io_n_expired)++] = r;
            detached++;
        }
        r = next;
    }
    return detached;
}

/* Fairness & priority winner peek (read-only under s->mu):
 *  - Strict FIFO within each (tenant, priority) class (only earliest enqueued_seq head per pair).
 *  - Equal-priority rotation across tenants via monotonic last_served_seq cursor (ties by FIFO).
 *  - Priority precedence: INTERACTIVE > NORMAL > BATCH.
 *  - Bounded starvation prevention: after STARVATION_MAX_TURNS consecutive higher-priority
 *    admissions while lower-priority work waits, promotes the waiting lower-priority class. */
static TriPiSchedReq *sched_q_peek_winner_locked(TriPiScheduler *s, bool *out_was_boost) {
    if (out_was_boost) *out_was_boost = false;
    if (!s || !s->wait_head) return NULL;

    uint64_t seen[3][TRIPI_SCHED_TENANT_BITWORDS];
    memset(seen, 0, sizeof(seen));
    TriPiSchedReq *best[3] = { NULL, NULL, NULL };
    uint64_t best_served[3] = { UINT64_MAX, UINT64_MAX, UINT64_MAX };

    for (TriPiSchedReq *r = s->wait_head; r; r = r->q_next) {
        if (!r->in_wait_queue || r->terminal_claimed || r->q_state != REQ_STATE_QUEUED) continue;
        int b = sched_prio_bucket(r->priority);
        int tidx = r->tenant_idx;
        if (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS) {
            int word = tidx >> 6;
            uint64_t bit = 1ULL << (unsigned)(tidx & 63);
            if (seen[b][word] & bit) {
                continue; /* Preserve strict FIFO per (tenant, priority): only consider head */
            }
            seen[b][word] |= bit;
        }
        uint64_t served = (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS)
                        ? s->tenants[tidx].last_served_seq : 0ULL;
        if (!best[b] || served < best_served[b] ||
            (served == best_served[b] && r->enqueued_seq < best[b]->enqueued_seq)) {
            best[b]        = r;
            best_served[b] = served;
        }
    }

    int lim = (s->starvation_limit > 0) ? s->starvation_limit : TRIPI_SCHED_STARVATION_MAX_TURNS;
    if (best[0] && (best[1] || best[2]) && s->consec_above_batch >= lim) {
        if (out_was_boost) *out_was_boost = true;
        return best[0];
    }
    if (best[1] && best[2] && s->consec_above_normal >= lim) {
        if (out_was_boost) *out_was_boost = true;
        return best[1];
    }
    if (best[2]) return best[2];
    if (best[1]) return best[1];
    return best[0];
}

static void sched_q_commit_select_locked(TriPiScheduler *s, TriPiSchedReq *r, bool was_boost) {
    int pb = sched_prio_bucket(r->priority);
    if (pb == 0) {
        s->consec_above_batch = 0;
    } else {
        if (s->n_waiting_prio[0] > 0) s->consec_above_batch++;
        else                          s->consec_above_batch = 0;
    }
    if (pb == 1) {
        s->consec_above_normal = 0;
    } else if (pb == 2) {
        if (s->n_waiting_prio[1] > 0) s->consec_above_normal++;
        else                          s->consec_above_normal = 0;
    }
    if (was_boost) {
        s->stats.queue_starvation_boosts++;
    }

    int tidx = r->tenant_idx;
    if (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS) {
        s->tenants[tidx].last_served_seq = ++s->fair_service_tick;
    }

    sched_q_detach(s, r);
    r->q_state = REQ_STATE_ACTIVE;
    if (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS) {
        s->tenants[tidx].active_count++;
    }
}

/* Centralized dequeue helper (called under s->mu):
 *  1. Checks deadlines & detaches expired waiters BEFORE any slot allocation.
 *  2. Selects the fairness/priority-winning eligible head.
 *  3. Enforces active-batch mode compatibility (signals *out_need_drain so active batches drain
 *     rather than starving incompatible waiting single-stream/MKKV/multimodal work).
 *  4. Allocates active slot when need_slot==true BEFORE detaching (zero state mutation on failure).
 *  5. Detaches winner, updates fairness/starvation cursors, and transitions it to ACTIVE. */
static TriPiSchedReq *sched_q_select_next(
    TriPiScheduler *s,
    SchedSelectMode mode,
    bool need_slot,
    bool reject_single_when_idle,
    int *out_slot_id,
    bool *out_need_drain,
    TriPiSchedReq **out_expired,
    int max_expired,
    int *io_n_expired
) {
    if (out_slot_id) *out_slot_id = -1;
    if (out_need_drain) *out_need_drain = false;
    if (!s || !s->wait_head) return NULL;

    /* Check deadlines on EVERY dequeue BEFORE slot allocation */
    (void)sched_q_sweep_expired_locked(s, sched_mono_ns(), out_expired, max_expired, io_n_expired);
    if (!s->wait_head) return NULL;

    bool was_boost = false;
    TriPiSchedReq *winner = sched_q_peek_winner_locked(s, &was_boost);
    if (!winner) return NULL;

    if (mode == SCHED_SEL_BATCH_COMPAT) {
        if (!req_is_batch_eligible(s, winner) ||
            (s->n_active > 0 && s->active[0] && !sched_req_adapters_match(s->active[0], winner))) {
            if (out_need_drain) *out_need_drain = true;
            return NULL;
        }
    }
    if (reject_single_when_idle && req_wants_single_stream(s, winner, s->n_waiting - 1)) {
        return NULL;
    }

    if (need_slot) {
        int sid = sched_alloc_active_slot_locked(s, winner->req_gen);
        if (sid < 0) return NULL;
        if (out_slot_id) *out_slot_id = sid;
    }

    sched_q_commit_select_locked(s, winner, was_boost);
    return winner;
}

/* Centralized cancel-in-queue helper (called under s->mu).
 * If `r` is currently queued and unclaimed, atomically detaches it, claims single terminal
 * ownership, increments in_flight_cancels, and returns true (caller MUST finish `r` OUTSIDE
 * s->mu via req_finish_ex). Otherwise wakes the scheduler and returns false. */
static bool sched_q_cancel(TriPiScheduler *s, TriPiSchedReq *r) {
    if (!s || !r) return false;
    if (r->q_state == REQ_STATE_QUEUED && !r->terminal_claimed) {
        sched_q_detach(s, r);
        r->terminal_claimed = true;
        r->q_state          = REQ_STATE_FINISHED;
        s->in_flight_cancels++;
        pthread_cond_broadcast(&s->wake_cv);
        if (s->timer_cv_init) pthread_cond_signal(&s->timer_cv);
        return true;
    }
    pthread_cond_broadcast(&s->wake_cv);
    return false;
}

/* Idempotent active->finished state transition under s->mu. */
static void sched_q_mark_finished_locked(TriPiScheduler *s, TriPiSchedReq *r) {
    if (!s || !r) return;
    if (r->q_state == REQ_STATE_ACTIVE) {
        int tidx = r->tenant_idx;
        if (tidx >= 0 && tidx < TRIPI_SCHED_MAX_TENANTS && s->tenants[tidx].active_count > 0) {
            s->tenants[tidx].active_count--;
        }
    }
    r->q_state          = REQ_STATE_FINISHED;
    r->terminal_claimed = true;
}

static void req_finish_ex(TriPiScheduler *s, TriPiSchedReq *r, int rc,
                          TriPiSchedFinishReason explicit_reason,
                          const char *reason_if_empty,
                          bool from_detached_cancel) {
    bool is_non_normal = (rc != 0 ||
                          explicit_reason == TRIPI_FINISH_TIMEOUT ||
                          explicit_reason == TRIPI_FINISH_CANCELLED ||
                          explicit_reason == TRIPI_FINISH_SHUTDOWN ||
                          explicit_reason == TRIPI_FINISH_BACKPRESSURE ||
                          explicit_reason == TRIPI_FINISH_ERROR);

    /* Flush trailing UTF-8 bytes ONLY on normal non-cancelled completion with generated tokens */
    if (r->stream && !is_non_normal && r->n_gen > 0) {
        pthread_mutex_lock(&r->mu);
        bool cflag = (r->cancelled || r->client_closed);
        pthread_mutex_unlock(&r->mu);
        if (!cflag) {
            char rem[64];
            size_t rl = tripi_sdec_finish(&r->sdec, rem, sizeof(rem));
            if (rl > 0) (void)req_push_piece(r, -1, rem, rl);
        }
    }

    double now = sched_mono_sec();
    double pf_s = (r->t_pf_end > r->t_pf_start) ? (r->t_pf_end - r->t_pf_start) : 0.0;
    double dec_s = (r->t_pf_end > 0.0 && now > r->t_pf_end) ? (now - r->t_pf_end) : 0.0;
    if (r->n_itl > 0) {
        qsort(r->itl_ms, (size_t)r->n_itl, sizeof(double), cmp_dbl_asc);
    }

    bool was_cancel = false;
    bool was_timeout = false;
    pthread_mutex_lock(&r->mu);
    if (r->stats.prompt_tokens == 0) {
        r->stats.prompt_tokens    = r->n_prompt;
        r->stats.generated_tokens = r->n_gen;
        r->stats.prefill_s        = pf_s;
        r->stats.decode_s         = dec_s;
        r->stats.pp_tps           = (pf_s > 1e-6) ? ((double)r->n_prompt / pf_s) : 0.0;
        r->stats.decode_tps       = (dec_s > 1e-6 && r->n_gen > 0) ? ((double)r->n_gen / dec_s) : 0.0;
        r->stats.ttft_ms          = (r->t_pf_end > r->t_submit) ? ((r->t_pf_end - r->t_submit) * 1e3) : (pf_s * 1e3);
        r->stats.passes           = r->passes;
        r->stats.drafted          = r->drafted;
        r->stats.accepted         = r->accepted;
        r->stats.pld_l1_accepted  = r->pld_accepted;
        r->stats.toks_per_pass    = (r->passes > 0) ? ((double)r->n_gen / (double)r->passes) : 1.0;
        if (r->n_itl > 0) {
            r->stats.itl_p50_ms = r->itl_ms[(int)(0.50 * (double)(r->n_itl - 1))];
            r->stats.itl_p95_ms = r->itl_ms[(int)(0.95 * (double)(r->n_itl - 1))];
            r->stats.itl_p99_ms = r->itl_ms[(int)(0.99 * (double)(r->n_itl - 1))];
        }
    }

    /* Classify authoritative typed finish reason once (TIMEOUT distinct from CANCELLED) */
    TriPiSchedFinishReason fin = explicit_reason;
    if (fin == TRIPI_FINISH_TIMEOUT) {
        r->timed_out = true;
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "%s",
                 (reason_if_empty && reason_if_empty[0]) ? reason_if_empty : "timeout");
        was_timeout = true;
    } else if (fin == TRIPI_FINISH_SHUTDOWN) {
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "shutdown");
        was_cancel = true;
    } else if (fin == TRIPI_FINISH_CANCELLED) {
        if (!r->stats.finish_reason[0]) {
            const char *cr = r->cancel_reason[0] ? r->cancel_reason
                           : ((reason_if_empty && reason_if_empty[0]) ? reason_if_empty : "cancelled");
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "%s", cr);
        }
        was_cancel = true;
    } else {
        if (r->stats.finish_reason[0] && strcmp(r->stats.finish_reason, "backpressure") == 0) {
            fin = TRIPI_FINISH_BACKPRESSURE;
            was_cancel = true;
        } else if (r->cancelled || r->client_closed) {
            fin = TRIPI_FINISH_CANCELLED;
            if (!r->stats.finish_reason[0]) {
                const char *cr = r->cancel_reason[0] ? r->cancel_reason
                               : ((reason_if_empty && reason_if_empty[0]) ? reason_if_empty : "cancelled");
                snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "%s", cr);
            }
            was_cancel = true;
        } else if (rc != 0 || fin == TRIPI_FINISH_ERROR ||
                   (r->stats.finish_reason[0] && strcmp(r->stats.finish_reason, "error") == 0) ||
                   (reason_if_empty && strcmp(reason_if_empty, "error") == 0)) {
            fin = TRIPI_FINISH_ERROR;
            if (!r->stats.finish_reason[0]) {
                snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "error");
            }
        } else if ((r->stats.finish_reason[0] && strcmp(r->stats.finish_reason, "length") == 0) ||
                   (reason_if_empty && strcmp(reason_if_empty, "length") == 0)) {
            fin = TRIPI_FINISH_LENGTH;
            if (!r->stats.finish_reason[0]) {
                snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "length");
            }
        } else {
            fin = TRIPI_FINISH_STOP;
            if (!r->stats.finish_reason[0]) {
                snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "%s",
                         (reason_if_empty && reason_if_empty[0]) ? reason_if_empty : "stop");
            }
        }
    }

    r->finish_reason = fin;
    r->status_rc     = rc;
    pthread_mutex_unlock(&r->mu);

    /* Discard any unconsumed disk prefetch strictly OUTSIDE s->mu */
    sched_disk_prefetch_discard(s, r->req_gen);

    /* Zero-copy turn-boundary checkpoint save for multi-turn agent conversations */
    int32_t *turn_toks = NULL;
    char     turn_key[TRIPI_SHA256_HEX];
    turn_key[0] = '\0';
    int32_t turn_pos = 0;
    if (rc == 0 && !was_cancel && !was_timeout && r->slot_id >= 0 && r->save_turn_checkpoint &&
        (r->opts.state_option_flags & TRIPI_STATE_OPT_NO_PREFIX_REUSE) == 0ULL &&
        r->prefix_len >= 16 && r->pos > r->prefix_len && r->pos <= r->n_prompt + r->n_gen &&
        s->cfg.max_prefix_slots > 0 && r->ctx_key[0]) {
        turn_pos = r->pos;
        turn_toks = (int32_t *)malloc((size_t)turn_pos * sizeof(int32_t));
        if (turn_toks) {
            int32_t n_pf = (turn_pos < r->n_prompt) ? turn_pos : r->n_prompt;
            if (n_pf > 0) memcpy(turn_toks, r->prompt_ids, (size_t)n_pf * sizeof(int32_t));
            int32_t n_gn = turn_pos - n_pf;
            if (n_gn > 0 && r->gen_ids && n_gn <= r->n_gen) {
                memcpy(turn_toks + n_pf, r->gen_ids, (size_t)n_gn * sizeof(int32_t));
            }
            compute_prefix_key_origin(&s->info, &r->prefix_id, &r->opts,
                                      r->mkkv_captured_token_origin,
                                      turn_toks, turn_pos, turn_key);
            if (s->prefix_idx) {
                (void)sched_prefix_index_publish_slot(s, r->slot_id, &r->prefix_id, &r->opts,
                                                      r->mkkv_captured_token_origin,
                                                      turn_toks, turn_pos);
            }
        }
    }

    /* Commit tenant active_count, slot release/prefix transfer, and terminal stats under s->mu
     * BEFORE publishing r->done = true so callers checking tripi_scheduler_tenant_counts() or
     * tripi_scheduler_stats() immediately after tripi_sched_req_wait_done() see drained state. */
    pthread_mutex_lock(&s->mu);
    sched_q_mark_finished_locked(s, r);
    if (r->pinned_entry_idx >= 0 && r->pinned_entry_idx < TRIPI_SCHED_MAX_SLOTS &&
        s->prefixes[r->pinned_entry_idx].pin_count > 0) {
        s->prefixes[r->pinned_entry_idx].pin_count--;
    }
    r->pinned_entry_idx = -1;
    bool released_slot = false;
    if (r->slot_id >= 0) {
        bool transferred = false;
        if (turn_toks && turn_key[0]) {
            transferred = sched_transfer_active_to_prefix_locked(
                s, r->slot_id, r->req_gen, r->ctx_key, turn_key, turn_toks, turn_pos);
        }
        if (!transferred) {
            sched_free_active_slot_locked(s, r->slot_id, r->req_gen);
            released_slot = true;
        }
        r->slot_id = -1;
    }
    if (was_timeout) {
        s->stats.total_expired++;
        s->stats.queue_timeouts++;
    } else if (was_cancel) {
        s->stats.total_cancelled++;
    } else {
        s->stats.total_completed++;
    }
    (void)sched_compute_effective_B_locked(s);
    pthread_mutex_unlock(&s->mu);
    free(turn_toks);

    /* Publish terminal completion strictly after scheduler accounting & prefix transfer commit. */
    pthread_mutex_lock(&r->mu);
    r->done = true;
    pthread_cond_broadcast(&r->done_cv);
    pthread_mutex_unlock(&r->mu);
    efd_signal(r->wake_efd);

    /* Complete detached-cancel barrier only after r->done is signaled so stop() never races it. */
    if (from_detached_cancel) {
        pthread_mutex_lock(&s->mu);
        if (s->in_flight_cancels > 0) s->in_flight_cancels--;
        if (s->in_flight_cancels == 0) pthread_cond_broadcast(&s->excl_cv);
        pthread_mutex_unlock(&s->mu);
    }

    /* Release scheduler's ref (exact-once per request) BEFORE reclaiming idle slot RSS,
     * and ONLY call sched_release_idle_slots when this (inference) thread freed an active slot
     * (never from timer or detached-cancel threads where r->slot_id == -1). */
    tripi_sched_req_release(r);
    if (released_slot && !from_detached_cancel) {
        sched_release_idle_slots(s);
    }
}

static void req_finish(TriPiScheduler *s, TriPiSchedReq *r, int rc, const char *reason_if_empty) {
    req_finish_ex(s, r, rc, TRIPI_FINISH_NONE, reason_if_empty, false);
}

static bool req_record_token(TriPiScheduler *s, TriPiSchedReq *r, int32_t tok_id, bool *out_stop) {
    *out_stop = false;
    const TriPiTokenizer *tok = tripi_engine_tokenizer(s->eng);
    if (tripi_tok_is_eos(tok, tok_id)) {
        if (r->has_grammar && r->gstate && r->gvocab && tripi_grammar_state_advance_token) {
            (void)tripi_grammar_state_advance_token(r->gstate, r->gvocab, tok_id);
            r->grammar_hit_eos = true;
        }
        r->has_last_sample_res = false;
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "stop");
        *out_stop = true;
        return true;
    }
    if (r->n_gen >= r->gen_cap) {
        int nc = r->gen_cap ? (r->gen_cap * 2) : 128;
        int32_t *ng = (int32_t *)realloc(r->gen_ids, (size_t)nc * sizeof(int32_t));
        if (!ng) return false;
        r->gen_ids = ng;
        r->gen_cap = nc;
    }
    r->gen_ids[r->n_gen++] = tok_id;

    if (r->has_penalty_win && tripi_penalty_window_push) {
        (void)tripi_penalty_window_push(&r->penalty_win, tok_id);
    }
    if (r->has_grammar && r->gstate && r->gvocab && tripi_grammar_state_advance_token) {
        if (tripi_grammar_state_advance_token(r->gstate, r->gvocab, tok_id) != TRIPI_GRAMMAR_OK) {
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "error");
            *out_stop = true;
            return false;
        }
    }

    double now = sched_mono_sec();
    if (r->t_last_tok > 0.0) {
        if (r->n_itl >= r->itl_cap) {
            int nc = r->itl_cap ? (r->itl_cap * 2) : 128;
            double *ni = (double *)realloc(r->itl_ms, (size_t)nc * sizeof(double));
            if (ni) { r->itl_ms = ni; r->itl_cap = nc; }
        }
        if (r->n_itl < r->itl_cap) r->itl_ms[r->n_itl++] = (now - r->t_last_tok) * 1e3;
    }
    r->t_last_tok = now;

    char piece[1024];
    size_t plen = 0;
    TriPiStopDecStatus ds = tripi_stop_decode_token(&r->sdec, &r->stop_matcher, tok_id,
                                                    piece, sizeof(piece), &plen);
    if (ds == TRIPI_STOP_DEC_ERR) {
        r->has_last_sample_res = false;
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "error");
        *out_stop = true;
        return false;
    }
    if (ds == TRIPI_STOP_DEC_MATCH) {
        r->has_last_sample_res = false;
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "stop");
        *out_stop = true;
        return true;
    }
    if (!sched_deliver_token_logprob(tok, r, tok_id, plen > 0 ? piece : NULL, plen)) {
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "cancelled");
        *out_stop = true;
        return false;
    }
    if (plen > 0) {
        if (!req_push_piece(r, tok_id, piece, plen)) {
            *out_stop = true;
            return false;
        }
        if (r->gp.stop_after_tool_calls > 0) {
            r->tool_closes += tripi_tool_close_count(r->tool_carry, &r->tool_carry_len, piece, plen);
            if (r->tool_closes >= r->gp.stop_after_tool_calls) {
                snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "stop");
                *out_stop = true;
                return true;
            }
        }
    }
    if (r->n_gen >= r->gp.max_new || r->pos + 1 >= s->info.tmax) {
        if (r->has_grammar && r->gstate && !r->grammar_hit_eos && tripi_grammar_state_finish &&
            tripi_grammar_state_finish(r->gstate, false) == TRIPI_GRAMMAR_INCOMPLETE) {
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "incomplete");
        } else {
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "length");
        }
        *out_stop = true;
    }
    return true;
}

/* ============================================================================
 * Path B: Single-Stream Fallback (Dense, Gemma-4, Dense-27B, GPT-OSS, Streaming, Multimodal)
 *         + Seamless Single-Stream -> Continuous-Batch Live Migration on Peer Arrival
 * ============================================================================ */
typedef struct {
    TriPiScheduler *sched;
    TriPiSchedReq  *req;
    bool            can_migrate;
} SingleCbCtx;

static bool single_yield_check(void *user) {
    SingleCbCtx *sc = (SingleCbCtx *)user;
    if (!sc->can_migrate || sched_is_stopped(sc->sched)) return false;
    return atomic_load_explicit(&sc->sched->waiting_batch_atomic, memory_order_acquire) > 0 &&
           atomic_load_explicit(&sc->sched->eff_batch_atomic, memory_order_acquire) >= 2;
}

static int single_token_cb(int32_t tok_id, const char *piece, size_t len, void *user) {
    SingleCbCtx *sc = (SingleCbCtx *)user;
    TriPiSchedReq *r = sc->req;
    if (sched_is_stopped(sc->sched)) return 1;
    if (len > 0) {
        if (r->stream && !req_push_piece(r, tok_id, piece, len)) return 1;
    }
    /* Wait on drain_cv if paused on high-water backpressure, cancel if stalled past deadline */
    bool cancel_stall = false;
    bool abort_req    = false;
    pthread_mutex_lock(&r->mu);
    for (;;) {
        if (r->client_closed || r->cancelled || sched_is_stopped(sc->sched)) {
            abort_req = true;
            break;
        }
        if (!r->paused) break;
        uint64_t now = sched_mono_ms();
        uint64_t elapsed = (now >= r->paused_since_ms) ? (now - r->paused_since_ms) : 0ULL;
        if (r->stall_deadline_ms > 0 && elapsed >= (uint64_t)r->stall_deadline_ms) {
            r->cancelled = true;
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "backpressure");
            cancel_stall = true;
            abort_req    = true;
            break;
        }
        uint64_t wait_ms = 50ULL;
        if (r->stall_deadline_ms > 0) {
            uint64_t rem = (uint64_t)r->stall_deadline_ms - elapsed;
            if (rem < wait_ms) wait_ms = rem;
        }
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_sec  += (time_t)(wait_ms / 1000ULL);
        ts.tv_nsec += (long)((wait_ms % 1000ULL) * 1000000ULL);
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        (void)pthread_cond_timedwait(&r->drain_cv, &r->mu, &ts);
    }
    pthread_mutex_unlock(&r->mu);
    if (cancel_stall) {
        efd_signal(r->wake_efd);
        pthread_mutex_lock(&r->owner->mu);
        r->owner->stats.sse_cancels++;
        pthread_mutex_unlock(&r->owner->mu);
    }
    return abort_req ? 1 : 0;
}

/* Reset any restored hybrid state so no page bytes can leak into the next turn.
 * Both wrappers are family-guarded inside the engine, so calling both is safe. */
static void sched_hybrid_reset(TriPiScheduler *s) {
    if (!s || !s->eng) return;
    if (tripi_engine_nh_chsp_reset)      tripi_engine_nh_chsp_reset(s->eng);
    if (tripi_engine_q4_mhsp_reset_slot) tripi_engine_q4_mhsp_reset_slot(s->eng);
    if (tripi_engine_clear_mrope)        tripi_engine_clear_mrope(s->eng);
}

static bool run_single_stream_request(TriPiScheduler *s, TriPiSchedReq *r) {
    if (sched_sync_lora_scale_for_req(s, r) != 0) {
        r->stats.finish_reason[0] = '\0';
        snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "error");
        pthread_mutex_lock(&s->mu);
        s->single_active = NULL;
        s->stats.active_requests = 0;
        pthread_mutex_unlock(&s->mu);
        req_finish(s, r, -EINVAL, "error");
        return false;
    }
    double t_req_pf_wall0 = sched_mono_sec();
    const uint8_t *mkkv_ptr = r->mkkv_v2_blob ? r->mkkv_v2_blob : r->mkkv_v2_ref_blob;
    bool is_mkkv = ((mkkv_ptr != NULL && r->mkkv_v2_len > 0) || r->mkkv_hydrated_page != NULL);
    bool has_hints = (r->literal_hint_ids != NULL && r->literal_hint_len > 0);
    const uint8_t *hybrid_ptr = r->hybrid_state_blob ? r->hybrid_state_blob : r->hybrid_state_ref_blob;
    bool is_hybrid = (hybrid_ptr != NULL && r->hybrid_state_len > 0);
    bool can_migrate = (!is_mkkv && !is_hybrid && !has_hints && s->info.can_batch && !s->info.has_stream &&
                        s->info.kv_window == 0 && r->prompt_embeds == NULL);
    if (can_migrate && tripi_spec_gate_caps) {
        TriPiFamilyPhaseCaps hcaps;
        sched_query_head_caps(s, is_mkkv, r->prompt_embeds != NULL, has_hints, &hcaps);
        TriPiHeadSelectDecision hdec;
        sched_decide_head(s, TRIPI_HEAD_PHASE_STEP, &r->gp, &r->opts, true, &hdec);
        TriPiSpecGateInput sgin;
        memset(&sgin, 0, sizeof(sgin));
        sgin.requested_routes = TRIPI_SPEC_ROUTE_HANDOFF;
        sgin.max_new          = r->gp.max_new;
        sgin.gp               = &r->gp;
        sgin.opts             = &r->opts;
        sgin.head_dec         = &hdec;
        sgin.is_multimodal    = (r->prompt_embeds != NULL);
        sgin.is_mkkv          = is_mkkv;
        sgin.has_kv_window    = (s->info.kv_window > 0);
        TriPiSpecGateDecision sgdec;
        double tg0 = sched_mono_sec();
        (void)tripi_spec_gate_caps(&hcaps, &sgin, &sgdec, NULL);
        double tg_us = (sched_mono_sec() - tg0) * 1e6;
        if (tripi_head_select_engine_record_gate) {
            tripi_head_select_engine_record_gate(s->eng, &sgin, &sgdec, tg_us);
        }
        can_migrate = ((sgdec.allowed_routes & TRIPI_SPEC_ROUTE_HANDOFF) != 0u);
    }
    TriPiGemma4Runner *g4 = (s->info.family == TRIPI_FAMILY_GEMMA4)
                          ? tripi_engine_gemma4_runner(s->eng)
                          : NULL;
    const bool muse_mkkv = tripi_engine_info_is_muse_mkkv(&s->info);
    TriPiV4Moe *moe = (s->info.family == TRIPI_FAMILY_MOE && s->eng != NULL)
                    ? tripi_engine_v4_moe(s->eng)
                    : NULL;
    int32_t resume_pos = 0;
    int32_t win_lim = (s->info.global_kv_window > 0) ? s->info.global_kv_window : s->info.tmax;
    bool g4_ckpt_eligible = (!is_mkkv && !is_hybrid && g4 != NULL && r->prompt_embeds == NULL &&
                             (r->opts.state_option_flags & TRIPI_STATE_OPT_NO_PREFIX_REUSE) == 0ULL &&
                             s->cfg.max_prefix_slots > 0 && r->ctx_key[0] != '\0');
    bool moe_mm_ckpt_eligible = (!is_mkkv && !is_hybrid && moe != NULL &&
                                 r->prompt_embeds != NULL && r->prompt_mrope_pos != NULL &&
                                 !s->info.has_loopres && s->info.kv_window == 0 &&
                                 (r->opts.state_option_flags & TRIPI_STATE_OPT_NO_PREFIX_REUSE) == 0ULL &&
                                 s->cfg.max_prefix_slots > 0 &&
                                 r->prefix_len >= 16 && r->prefix_len < r->n_prompt &&
                                 r->ctx_key[0] != '\0' && r->prefix_key[0] != '\0' &&
                                 r->prefix_id.media_digest[0] != '\0' &&
                                 tripi_v4_moe_slot_save != NULL &&
                                 tripi_v4_moe_slot_load != NULL &&
                                 tripi_engine_prefill_embeds_ex != NULL &&
                                 tripi_engine_set_mrope != NULL);
    bool moe_mm_restored = false;
    int32_t mkkv_kv_pos = 0;
    if (is_mkkv) {
        if (!g4 && !(muse_mkkv && moe)) {
            r->stats.finish_reason[0] = '\0';
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "error");
            pthread_mutex_lock(&s->mu);
            s->single_active = NULL;
            s->stats.active_requests = s->n_active;
            pthread_mutex_unlock(&s->mu);
            req_finish(s, r, -1, "error");
            return false;
        }
        char merr[256] = {0};
        int inj_rc = -1;
        int32_t inj_tokens = 0;
        double inj_dequant_ms = 0.0;
        double inj_inject_ms = 0.0;
        if (g4) {
            TriPiMkkvInjectStats mst;
            memset(&mst, 0, sizeof(mst));
            if (r->mkkv_hydrated_page != NULL && tripi_gemma4_inject_mkkv_hydrated) {
                inj_rc = tripi_gemma4_inject_mkkv_hydrated(
                    g4, (const struct TriPiMkkvHydratedPage *)r->mkkv_hydrated_page,
                    r->mkkv_pos_offset, &mst, merr, sizeof(merr));
            } else if (mkkv_ptr != NULL && r->mkkv_v2_len > 0u) {
                if (tripi_gemma4_inject_mkkv_v2_ex) {
                    inj_rc = tripi_gemma4_inject_mkkv_v2_ex(
                        g4, mkkv_ptr, r->mkkv_v2_len,
                        r->mkkv_pos_offset, r->mkkv_captured_token_origin,
                        &mst, merr, sizeof(merr));
                } else {
                    inj_rc = tripi_gemma4_inject_mkkv_v2(
                        g4, mkkv_ptr, r->mkkv_v2_len,
                        r->mkkv_pos_offset, &mst, merr, sizeof(merr));
                }
            }
            inj_tokens = mst.injected_tokens;
            inj_dequant_ms = mst.dequant_ms;
            inj_inject_ms = mst.inject_ms;
        } else {
            TriPiV4MoeMkkvInjectStats mst;
            memset(&mst, 0, sizeof(mst));
            const char *fp = (tripi_v4_moe_mkkv_model_fp) ? tripi_v4_moe_mkkv_model_fp(moe) : "";
            if ((!fp || !fp[0]) && s->info.model_fp[0] && tripi_v4_moe_set_mkkv_model_fp) {
                (void)tripi_v4_moe_set_mkkv_model_fp(moe, s->info.model_fp);
                fp = s->info.model_fp;
            }
            if (r->mkkv_hydrated_page != NULL && tripi_v4_moe_inject_mkkv_hydrated) {
                inj_rc = tripi_v4_moe_inject_mkkv_hydrated(
                    moe, (const struct TriPiMkkvHydratedPage *)r->mkkv_hydrated_page,
                    r->mkkv_pos_offset, &mst, merr, sizeof(merr));
            } else if (mkkv_ptr != NULL && r->mkkv_v2_len > 0u && tripi_v4_moe_inject_mkkv_v2_ex) {
                inj_rc = tripi_v4_moe_inject_mkkv_v2_ex(
                    moe, mkkv_ptr, r->mkkv_v2_len,
                    r->mkkv_pos_offset, r->mkkv_captured_token_origin,
                    fp, &mst, merr, sizeof(merr));
            }
            inj_tokens = mst.injected_tokens;
            inj_dequant_ms = mst.dequant_ms;
            inj_inject_ms = mst.inject_ms;
        }
        if (inj_rc != 0) {
            fprintf(stderr, "tripi-sched: MKKV injection failed: %s\n", merr[0] ? merr : "unknown error");
            if (g4) {
                /* Only invalidate/reset live runner KV state if mutation already began
                 * (inj_rc == -3); preflight rejections (-1 / -2) leave live KV intact. */
                if (inj_rc == -3) {
                    sched_g4_inval_cache(s, TRIPI_G4_INVAL_RESET);
                    tripi_gemma4_slot_detach_active(g4);
                    tripi_gemma4_reset(g4);
                }
            } else if (muse_mkkv && moe) {
                if (tripi_v4_moe_reset_kv) tripi_v4_moe_reset_kv(moe);
                tripi_engine_reset(s->eng);
            }
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "error");
            pthread_mutex_lock(&s->mu);
            s->single_active = NULL;
            s->stats.active_requests = s->n_active;
            pthread_mutex_unlock(&s->mu);
            req_finish(s, r, -1, "error");
            return false;
        }
        if (g4) sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
        r->mkkv_injected   = true;
        r->mkkv_tokens     = inj_tokens;
        r->mkkv_dequant_ms = inj_dequant_ms;
        r->mkkv_inject_ms  = inj_inject_ms;
        mkkv_kv_pos        = r->mkkv_pos_offset + inj_tokens;
        if (g4 && r->has_mkkv_attn_sculpt && r->mkkv_attn_sculpt.enabled) {
            size_t bias_cap = (size_t)r->mkkv_pos_offset + (size_t)r->mkkv_tokens;
            float *bias_buf = NULL;
            int32_t bias_len = 0;
            int s_rc = -1;
            if (tripi_mkkv_sculpt_build_precite_bias && tripi_gemma4_set_attn_sculpt) {
                if (bias_cap > 0u) {
                    bias_buf = (float *)malloc(bias_cap * sizeof(float));
                }
                if (bias_cap == 0u || bias_buf != NULL) {
                    s_rc = tripi_mkkv_sculpt_build_precite_bias(
                        &r->mkkv_attn_sculpt, (uint32_t)r->mkkv_tokens,
                        r->mkkv_pos_offset, bias_buf, bias_cap, &bias_len);
                    if (s_rc == 0) {
                        s_rc = tripi_gemma4_set_attn_sculpt(
                            g4, r->mkkv_attn_sculpt.decode_pos_shift,
                            bias_len > 0 ? bias_buf : NULL, bias_len);
                    }
                }
            }
            free(bias_buf);
            if (s_rc != 0) {
                fprintf(stderr, "tripi-sched: MKKV attention sculpt activation failed\n");
                if (tripi_gemma4_clear_attn_sculpt) tripi_gemma4_clear_attn_sculpt(g4);
                sched_g4_inval_cache(s, TRIPI_G4_INVAL_RESET);
                tripi_gemma4_slot_detach_active(g4);
                tripi_gemma4_reset(g4);
                snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "error");
                pthread_mutex_lock(&s->mu);
                s->single_active = NULL;
                s->stats.active_requests = s->n_active;
                pthread_mutex_unlock(&s->mu);
                req_finish(s, r, -1, "error");
                return false;
            }
        }
    }
    if (is_hybrid) {
        const int want_fam = r->hybrid_state_family;
        const bool fam_ok = (want_fam == 1 && s->info.family == TRIPI_FAMILY_NEMOTRON_H) ||
                            (want_fam == 2 && tripi_info_supports_q4_mhsp(&s->info));
        char herr[256] = {0};
        int hrc = -1;
        int restored_pos = -1;
        double t_hinj0 = sched_mono_sec();
        if (fam_ok && s->eng != NULL) {
            if (want_fam == 1) {
                if (tripi_engine_nh_chsp_restore) {
                    hrc = tripi_engine_nh_chsp_restore(s->eng, hybrid_ptr, r->hybrid_state_len,
                                                    r->hybrid_expected_model_fp,
                                                    r->hybrid_expected_tok_fp,
                                                    r->hybrid_expected_adapter_fp,
                                                    herr, sizeof(herr));
                }
                if (hrc == 0 && tripi_engine_nh_chsp_pos) restored_pos = (int)tripi_engine_nh_chsp_pos(s->eng);
            } else if (tripi_engine_q4_mhsp_restore) {
                hrc = tripi_engine_q4_mhsp_restore(s->eng, hybrid_ptr, r->hybrid_state_len,
                                                r->hybrid_expected_model_fp,
                                                r->hybrid_expected_tok_fp,
                                                r->hybrid_expected_adapter_fp,
                                                &restored_pos, herr, sizeof(herr));
            }
        }
        double hinj_ms = (sched_mono_sec() - t_hinj0) * 1e3;
        if (hrc != 0 || restored_pos != r->hybrid_state_n_pos) {
            fprintf(stderr, "tripi-sched: hybrid-state restore failed: %s\n",
                    herr[0] ? herr : (fam_ok ? "restored position mismatch" : "family mismatch"));
            sched_hybrid_reset(s);
            snprintf(r->stats.finish_reason, sizeof(r->stats.finish_reason), "error");
            pthread_mutex_lock(&s->mu);
            s->single_active = NULL;
            s->stats.active_requests = s->n_active;
            pthread_mutex_unlock(&s->mu);
            req_finish(s, r, -1, "error");
            return false;
        }
        r->hybrid_restored  = true;
        r->hybrid_inject_ms = hinj_ms;
        /* Prefill only the continuation tokens at pos0 = resume_pos. */
        resume_pos = r->hybrid_state_n_pos;
    }

    if (g4_ckpt_eligible && r->n_prompt > 16 && r->n_prompt <= win_lim) {
        int hit_idx = -1;
        int src_sid = -1;
        int32_t np = 0;
        pthread_mutex_lock(&s->mu);
        hit_idx = sched_find_longest_prefix_locked(s, r->ctx_key, r->prompt_ids, r->n_prompt);
        if (hit_idx >= 0) {
            s->prefixes[hit_idx].pin_count++;
            src_sid = s->prefixes[hit_idx].slot_id;
            np = s->prefixes[hit_idx].n_tokens;
        }
        pthread_mutex_unlock(&s->mu);

        if (hit_idx >= 0) {
            bool load_ok = false;
            if (np >= 16 && np < r->n_prompt) {
                sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
                tripi_gemma4_slot_detach_active(g4);
                load_ok = (tripi_gemma4_slot_load_live(g4, src_sid) == 0);
                /* Detach immediately so the immutable checkpoint slot is never overwritten. */
                tripi_gemma4_slot_detach_active(g4);
                sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
            }
            if (load_ok) {
                if (tripi_gemma4_phys_offset(g4) == 0 &&
                    tripi_gemma4_rebase_count(g4) == 0 &&
                    tripi_gemma4_phys_pos(g4) == np) {
                    resume_pos = np;
                    r->prefix_hit = true;
                    r->restored_prefix_len = np;
                    pthread_mutex_lock(&s->mu);
                    s->stats.prefix_hits++;
                    pthread_mutex_unlock(&s->mu);
                } else {
                    pthread_mutex_lock(&s->mu);
                    s->stats.prefix_misses++;
                    pthread_mutex_unlock(&s->mu);
                }
            } else {
                pthread_mutex_lock(&s->mu);
                s->stats.prefix_misses++;
                pthread_mutex_unlock(&s->mu);
            }
            pthread_mutex_lock(&s->mu);
            if (s->prefixes[hit_idx].pin_count > 0) s->prefixes[hit_idx].pin_count--;
            (void)sched_compute_effective_B_locked(s);
            pthread_mutex_unlock(&s->mu);
        } else {
            pthread_mutex_lock(&s->mu);
            s->stats.prefix_misses++;
            pthread_mutex_unlock(&s->mu);
        }
    }

    /* Suite 3 Arm C: Single-stream warm-RAM multimodal prefix checkpointing for TriPiV4Moe.
     * Strictly RAM-only (bounded by --max-prefix-slots, LRU-evicted, lost on restart),
     * keyed by (model_fp, tok_fp, adapter_fp, full_media_digest, prefix_token_sha256) at
     * the exact visual frame boundary `r->prefix_len` (never includes question tokens). */
    double pre_pf_s = 0.0;
    if (moe_mm_ckpt_eligible) {
        int hit_idx = -1;
        int src_sid = -1;
        int32_t np = 0;
        pthread_mutex_lock(&s->mu);
        hit_idx = sched_find_prefix_locked(s, r->prefix_key, r->prompt_ids, r->prefix_len);
        if (hit_idx >= 0) {
            s->prefixes[hit_idx].pin_count++;
            src_sid = s->prefixes[hit_idx].slot_id;
            np = s->prefixes[hit_idx].n_tokens;
        }
        pthread_mutex_unlock(&s->mu);

        if (hit_idx >= 0) {
            int loaded_pos = 0;
            bool load_ok = (np == r->prefix_len &&
                            tripi_v4_moe_slot_load(moe, src_sid, &loaded_pos) == 0 &&
                            loaded_pos == r->prefix_len);
            pthread_mutex_lock(&s->mu);
            if (load_ok) {
                s->stats.prefix_hits++;
            } else {
                s->stats.prefix_misses++;
            }
            if (s->prefixes[hit_idx].pin_count > 0) s->prefixes[hit_idx].pin_count--;
            (void)sched_compute_effective_B_locked(s);
            pthread_mutex_unlock(&s->mu);
            if (load_ok) {
                resume_pos = r->prefix_len;
                r->prefix_hit = true;
                r->restored_prefix_len = r->prefix_len;
                moe_mm_restored = true;
            }
        } else {
            pthread_mutex_lock(&s->mu);
            s->stats.prefix_misses++;
            int eidx = -1;
            int dst_sid = sched_reserve_prefix_slot_locked(
                s, r->ctx_key, r->prefix_key, r->prompt_ids, r->prefix_len, &eidx);
            pthread_mutex_unlock(&s->mu);

            if (dst_sid >= 0 && eidx >= 0) {
                tripi_engine_reset(s->eng);
                bool save_ok = false;
                double elapsed_pre = 0.0;
                if (tripi_engine_set_mrope(s->eng, r->prompt_mrope_pos, r->n_prompt,
                                           r->prompt_mrope_delta, r->prompt_mrope_sec) == 0) {
                    double t_pre0 = sched_mono_sec();
                    int prc = tripi_engine_prefill_embeds_ex(
                        s->eng, r->prompt_ids, r->prompt_embeds,
                        r->prefix_len, 0, false, NULL, NULL);
                    elapsed_pre = sched_mono_sec() - t_pre0;
                    if (prc == 0 && tripi_v4_moe_slot_save(moe, dst_sid, r->prefix_len) == 0) {
                        save_ok = true;
                    }
                }
                pthread_mutex_lock(&s->mu);
                if (save_ok) {
                    s->prefixes[eidx].complete = true;
                    s->stats.prefix_saves++;
                    if (s->prefixes[eidx].pin_count > 0) s->prefixes[eidx].pin_count--;
                } else {
                    free(s->prefixes[eidx].tokens);
                    memset(&s->prefixes[eidx], 0, sizeof(PrefixEntry));
                    s->slot_state[dst_sid]         = 0;
                    s->slot_needs_release[dst_sid] = true;
                    s->slot_clean[dst_sid]         = false;
                }
                (void)sched_compute_effective_B_locked(s);
                pthread_mutex_unlock(&s->mu);
                if (save_ok) {
                    resume_pos      = r->prefix_len;
                    pre_pf_s        = elapsed_pre;
                    moe_mm_restored = true;
                } else {
                    tripi_engine_reset(s->eng);
                    if (tripi_engine_clear_mrope) tripi_engine_clear_mrope(s->eng);
                    resume_pos = 0;
                }
            }
        }
    }

    /* Tier 2 #9: Save an immutable pre-decode checkpoint at pre_len = n_prompt - 1 on
     * bounded-KV Gemma-4 single-stream misses (and longer extensions of shorter hits)
     * so repeated prompts and same-prefix follow-ups get immediate prefix_hit: true
     * without overwriting the 512-tok SWA ring during decode. */
    int pre_pin_eidx = -1;
    int32_t pre_len = r->n_prompt - 1;
    if (g4_ckpt_eligible && r->n_prompt >= 32 && r->n_prompt <= win_lim &&
        resume_pos < pre_len && (r->pin_checkpoint || r->n_prompt >= 64)) {
        char pre_key[TRIPI_SHA256_HEX];
        compute_prefix_key_origin(&s->info, &r->prefix_id, &r->opts,
                                  r->mkkv_captured_token_origin,
                                  r->prompt_ids, pre_len, pre_key);
        int eidx = -1;
        pthread_mutex_lock(&s->mu);
        int dst_sid = sched_reserve_prefix_slot_locked(
            s, r->ctx_key, pre_key, r->prompt_ids, pre_len, &eidx);
        pthread_mutex_unlock(&s->mu);
        if (dst_sid >= 0 && eidx >= 0) {
            sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
            tripi_gemma4_slot_detach_active(g4);
            if (resume_pos == 0) tripi_gemma4_reset(g4);
            double t_pre0 = sched_mono_sec();
            int prc = tripi_gemma4_prefill(g4, r->prompt_ids + resume_pos, pre_len - resume_pos,
                                           false, false, 0, NULL, NULL, NULL, NULL);
            double elapsed_pre = sched_mono_sec() - t_pre0;
            bool save_ok = false;
            if (prc == 0 && tripi_gemma4_rebase_count(g4) == 0 &&
                tripi_gemma4_phys_offset(g4) == 0 && tripi_gemma4_phys_pos(g4) == pre_len) {
                tripi_gemma4_slot_detach_active(g4);
                save_ok = (tripi_gemma4_slot_save_live(g4, dst_sid) == 0);
                tripi_gemma4_slot_detach_active(g4);
            }
            sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
            pthread_mutex_lock(&s->mu);
            if (save_ok) {
                s->prefixes[eidx].complete = true;
                s->stats.prefix_saves++;
                /* Keep pre-decode checkpoint pinned until after post-decode save decision so a
                 * saturated cache cannot immediately evict our own n_prompt-1 slot (Codex R17 P1-04). */
                pre_pin_eidx = eidx;
            } else {
                free(s->prefixes[eidx].tokens);
                memset(&s->prefixes[eidx], 0, sizeof(PrefixEntry));
                s->slot_state[dst_sid]         = 0;
                s->slot_needs_release[dst_sid] = true;
                s->slot_clean[dst_sid]         = false;
            }
            (void)sched_compute_effective_B_locked(s);
            pthread_mutex_unlock(&s->mu);
            if (save_ok) {
                resume_pos = pre_len;
                pre_pf_s = elapsed_pre;
            } else {
                tripi_gemma4_slot_detach_active(g4);
                tripi_gemma4_reset(g4);
                resume_pos = 0;
                r->prefix_hit = false;
                r->restored_prefix_len = 0;
            }
        }
    }

    SingleCbCtx sc = { s, r, can_migrate };
    TriPiGenEmitHandoff handoff;
    memset(&handoff, 0, sizeof(handoff));
    handoff.sdec             = &r->sdec;
    handoff.stop_matcher     = &r->stop_matcher;
    handoff.literal_hint_ids = r->literal_hint_ids;
    handoff.literal_hint_len = r->literal_hint_len;
    if (is_mkkv && r->has_mkkv_attn_sculpt && r->mkkv_attn_sculpt.enabled) {
        handoff.mkkv_attn_sculpt        = &r->mkkv_attn_sculpt;
        handoff.mkkv_doc_tokens         = r->mkkv_tokens;
        handoff.mkkv_pos_offset         = r->mkkv_pos_offset;
        handoff.out_cite_lock_triggered = &r->mkkv_cite_lock_triggered;
        handoff.out_cited_chunk_id      = r->mkkv_cited_chunk_id;
    }
    int32_t *out_ids = NULL;
    int n_out = 0;
    TriPiGenStats st;
    memset(&st, 0, sizeof(st));
    double t_pf0 = sched_mono_sec();

    int mrope_rc = 0;
    if (!moe_mm_restored && r->prompt_mrope_pos && r->n_prompt > 0) {
        if (!tripi_engine_set_mrope) {
            mrope_rc = -1;
        } else {
            mrope_rc = tripi_engine_set_mrope(s->eng, r->prompt_mrope_pos, r->n_prompt,
                                              r->prompt_mrope_delta, r->prompt_mrope_sec);
        }
    }
    int rc = (mrope_rc != 0)
        ? mrope_rc
        : is_mkkv
        ? tripi_engine_generate_from_kv_opts(
            s->eng, r->prompt_ids, r->n_prompt, mkkv_kv_pos, &r->gp, &r->opts,
            r->stream ? single_token_cb : NULL,
            r->stream ? &sc : NULL,
            NULL, NULL,
            &r->rng_state,
            &handoff,
            &out_ids, &n_out, &st)
        : (resume_pos > 0 && !moe_mm_restored && r->prompt_embeds != NULL)
        ? (tripi_engine_generate_embeds_resume_opts
           ? tripi_engine_generate_embeds_resume_opts(
               s->eng, r->prompt_ids, r->prompt_embeds, r->n_prompt, resume_pos, &r->gp, &r->opts,
               r->stream ? single_token_cb : NULL,
               r->stream ? &sc : NULL,
               NULL, NULL,
               &r->rng_state,
               &handoff,
               &out_ids, &n_out, &st)
           : -1)
        : (resume_pos > 0)
        ? tripi_engine_generate_gemma4_resume_opts(
            s->eng, r->prompt_ids, r->n_prompt, resume_pos, &r->gp, &r->opts,
            r->stream ? single_token_cb : NULL,
            r->stream ? &sc : NULL,
            NULL, NULL,
            &r->rng_state,
            &handoff,
            &out_ids, &n_out, &st)
        : tripi_engine_generate_embeds_handoff_opts(
            s->eng, r->prompt_ids, r->prompt_embeds, r->n_prompt, &r->gp, &r->opts,
            r->stream ? single_token_cb : NULL,
            r->stream ? &sc : NULL,
            can_migrate ? single_yield_check : NULL,
            can_migrate ? &sc : NULL,
            &r->rng_state,
            &handoff,
            &out_ids, &n_out, &st);
    if ((r->prompt_mrope_pos || is_hybrid || moe_mm_restored) && tripi_engine_clear_mrope) {
        tripi_engine_clear_mrope(s->eng);
    }

    /* Reset restored hybrid state on EVERY exit path (success, cancel, error). */
    if (is_hybrid) sched_hybrid_reset(s);

    if (is_mkkv && g4) {
        /* Reset active KV positions and attention sculpt state on completion/cancel/error
         * so subsequent requests cannot attend to injected latent KV state or stale bias. */
        if (tripi_gemma4_clear_attn_sculpt) tripi_gemma4_clear_attn_sculpt(g4);
        sched_g4_inval_cache(s, TRIPI_G4_INVAL_RESET);
        tripi_gemma4_slot_detach_active(g4);
        tripi_gemma4_reset(g4);
    }
    if (is_mkkv && muse_mkkv && moe) {
        /* Muse Glimmer: always drop injected global KV and kv_min_pos after the turn. */
        if (tripi_v4_moe_reset_kv) tripi_v4_moe_reset_kv(moe);
        tripi_engine_reset(s->eng);
    }

    double pre_wall_s = (t_pf0 > t_req_pf_wall0) ? (t_pf0 - t_req_pf_wall0) : 0.0;
    if (pre_pf_s > 0.0) {
        st.prefill_s += pre_pf_s;
        st.pp_tps     = (st.prefill_s > 1e-9) ? ((double)r->n_prompt / st.prefill_s) : 0.0;
    }
    if (pre_wall_s > 0.0) {
        st.ttft_ms   += pre_wall_s * 1e3;
    }

    /* Seamless single-stream -> continuous-batch live migration on peer arrival */
    if (can_migrate && rc == 0 && strcmp(st.finish_reason, "yield") == 0 &&
        out_ids != NULL && n_out > 0 && n_out < r->gp.max_new &&
        (r->n_prompt + n_out - 1) < s->info.tmax) {
        int live_pos = r->n_prompt + n_out - 1;
        pthread_mutex_lock(&s->mu);
        int sid = sched_alloc_active_slot_locked(s, r->req_gen);
        pthread_mutex_unlock(&s->mu);
        if (sid >= 0) {
            if (tripi_engine_save_live_slot(s->eng, sid, live_pos) == 0) {
                r->slot_id        = sid;
                free(r->gen_ids);
                r->gen_ids        = out_ids;
                r->n_gen          = n_out;
                r->gen_cap        = n_out;
                r->pf_done        = r->n_prompt;
                r->pos            = live_pos;
                r->cur_tok        = out_ids[n_out - 1];
                r->have_cur_tok   = true;
                r->checked_prefix = true;
                r->prefix_saved   = true;
                r->passes         = st.passes + 1;
                r->drafted        = st.drafted;
                r->accepted       = st.accepted;
                r->pld_accepted   = st.pld_l1_accepted + st.pld_l2_accepted;
                r->t_pf_start     = t_pf0;
                r->t_pf_end       = t_pf0 + st.prefill_s;
                r->t_last_tok     = sched_mono_sec();
                r->stats.prompt_tokens = 0;
                r->stats.finish_reason[0] = '\0';
                pthread_mutex_lock(&s->mu);
                if (pre_pin_eidx >= 0 && s->prefixes[pre_pin_eidx].pin_count > 0) {
                    s->prefixes[pre_pin_eidx].pin_count--;
                    pre_pin_eidx = -1;
                }
                s->single_active = NULL;
                s->active[s->n_active++] = r;
                s->stats.active_requests = s->n_active;
                s->stats.single_to_batch_migrations++;
                if (s->n_active > s->stats.max_observed_batch) s->stats.max_observed_batch = s->n_active;
                pthread_mutex_unlock(&s->mu);
                return true;
            }
            pthread_mutex_lock(&s->mu);
            sched_free_active_slot_locked(s, sid, r->req_gen);
            pthread_mutex_unlock(&s->mu);
            sched_release_idle_slots(s);
        }
        rc = -1;
        snprintf(st.finish_reason, sizeof(st.finish_reason), "error");
    }

    if (out_ids && n_out > 0) {
        free(r->gen_ids);
        r->gen_ids = out_ids;
        r->n_gen   = n_out;
        r->gen_cap = n_out;
    } else {
        free(out_ids);
    }

    /* Save immutable post-turn checkpoint for bounded-KV Gemma-4 single-stream continuations
     * only when no RoPE rebase has occurred (so logical == physical KV positions). */
    if (rc == 0 && g4_ckpt_eligible && strcmp(st.finish_reason, "cancelled") != 0 &&
        strcmp(st.finish_reason, "error") != 0 && strcmp(st.finish_reason, "yield") != 0 &&
        tripi_gemma4_rebase_count(g4) == 0 && tripi_gemma4_phys_offset(g4) == 0) {
        int32_t live_pos = tripi_gemma4_phys_pos(g4);
        if (live_pos >= 16 && live_pos <= r->n_prompt + r->n_gen && live_pos < win_lim) {
            int32_t *turn_toks = (int32_t *)malloc((size_t)live_pos * sizeof(int32_t));
            if (turn_toks) {
                int32_t n_pf = (live_pos < r->n_prompt) ? live_pos : r->n_prompt;
                if (n_pf > 0) memcpy(turn_toks, r->prompt_ids, (size_t)n_pf * sizeof(int32_t));
                int32_t n_gn = live_pos - n_pf;
                if (n_gn > 0 && r->gen_ids && n_gn <= r->n_gen) {
                    memcpy(turn_toks + n_pf, r->gen_ids, (size_t)n_gn * sizeof(int32_t));
                }
                char turn_key[TRIPI_SHA256_HEX];
                compute_prefix_key_origin(&s->info, &r->prefix_id, &r->opts,
                                          r->mkkv_captured_token_origin,
                                          turn_toks, live_pos, turn_key);
                int eidx = -1;
                pthread_mutex_lock(&s->mu);
                int dst_sid = sched_reserve_prefix_slot_locked(
                    s, r->ctx_key, turn_key, turn_toks, live_pos, &eidx);
                pthread_mutex_unlock(&s->mu);
                if (dst_sid >= 0 && eidx >= 0) {
                    sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
                    tripi_gemma4_slot_detach_active(g4);
                    int src = tripi_gemma4_slot_save_live(g4, dst_sid);
                    tripi_gemma4_slot_detach_active(g4);
                    sched_g4_inval_cache(s, TRIPI_G4_INVAL_SLOT_CHANGE);
                    pthread_mutex_lock(&s->mu);
                    if (src == 0) {
                        s->prefixes[eidx].complete = true;
                        s->stats.prefix_saves++;
                    } else {
                        free(s->prefixes[eidx].tokens);
                        memset(&s->prefixes[eidx], 0, sizeof(PrefixEntry));
                        s->slot_state[dst_sid]         = 0;
                        s->slot_needs_release[dst_sid] = true;
                        s->slot_clean[dst_sid]         = false;
                    }
                    if (s->prefixes[eidx].pin_count > 0) s->prefixes[eidx].pin_count--;
                    (void)sched_compute_effective_B_locked(s);
                    pthread_mutex_unlock(&s->mu);
                }
                free(turn_toks);
            }
        }
    }

    if (pre_pin_eidx >= 0) {
        pthread_mutex_lock(&s->mu);
        if (s->prefixes[pre_pin_eidx].pin_count > 0) {
            s->prefixes[pre_pin_eidx].pin_count--;
        }
        (void)sched_compute_effective_B_locked(s);
        pthread_mutex_unlock(&s->mu);
        pre_pin_eidx = -1;
    }

    r->stats = st;
    /* Clear published single_active pointer under s->mu BEFORE releasing scheduler ref in req_finish */
    pthread_mutex_lock(&s->mu);
    s->single_active = NULL;
    s->stats.active_requests = s->n_active;
    pthread_mutex_unlock(&s->mu);
    req_finish(s, r, rc, st.finish_reason[0] ? st.finish_reason : (rc == 0 ? "stop" : "error"));
    return false;
}

/* ============================================================================
 * Path A: Multi-Slot Continuous Batching (B=1..8 on MoE & Qwen4) + Split-Prefix
 * ============================================================================ */
static inline bool sched_req_is_sampled(const TriPiScheduler *s, const TriPiSchedReq *r) {
    if (r && r->has_ext_sampling) return true;
    TriPiHeadSelectDecision dec;
    TriPiHeadRoute route = sched_decide_head(s, TRIPI_HEAD_PHASE_BATCH_DECODE,
                                             &r->gp, &r->opts, false, &dec);
    return (route != TRIPI_HEAD_ROUTE_ARGMAX);
}

/* Batching cannot help when the configured (or backend) batch cap is 1: the batch path at B=1
 * only adds chunked batch-prefill overhead over unchunked single-stream tripi_generate. */
static bool sched_batch_cap_is_one(const TriPiScheduler *s) {
    return min_i(s->cfg.max_batch, sched_backend_max_batch(&s->info)) <= 1;
}

/* The batch path owns the RAM split-prefix / conversation checkpoint cache, the disk checkpoint
 * store, and the cross-process prefix index. A request that can hit or seed any of them stays on
 * the batch path even at B=1 so prefix reuse semantics are unchanged. */
static bool req_can_use_batch_prefix_cache(const TriPiScheduler *s, const TriPiSchedReq *r) {
    if (s->cfg.max_prefix_slots <= 0 && s->checkpoint_dir[0] == '\0' && s->prefix_idx == NULL) {
        return false;
    }
    return (r->ctx_key[0] != '\0' && r->n_prompt > 16) ||
           (r->prefix_len >= 16 && r->prefix_len < r->n_prompt && r->prefix_key[0] != '\0');
}

static bool req_wants_single_stream(const TriPiScheduler *s, const TriPiSchedReq *r, int n_waiting) {
    if (r->mkkv_v2_blob != NULL || r->mkkv_v2_ref_blob != NULL ||
        r->has_mkkv_attn_sculpt || r->literal_hint_ids != NULL) return true;
    if (r->hybrid_state_blob != NULL || r->hybrid_state_ref_blob != NULL) return true;
    if (!s->info.can_batch || s->info.has_stream || r->prompt_embeds != NULL) return true;
    if (s->cfg.force_batch_path) return false;
    /* --max-batch 1: no peer can ever join, so plain requests without a batch-path prefix cache
     * opportunity take the same single-stream path as tripi-cli and multimodal requests. */
    if (sched_batch_cap_is_one(s) && !req_can_use_batch_prefix_cache(s, r)) return true;
    /* Preserve Gemma-4 single-stream NPU + Mali GPU head + DFlash path even when prefix_len >= 16
     * (system + user chat prompts); single-stream handles longest-prefix resume directly. */
    if (s->n_active == 0 && n_waiting == 0 && s->info.family == TRIPI_FAMILY_GEMMA4 &&
        (s->info.has_drafter || s->info.has_gpu_head)) {
        return true;
    }
    /* When idle single-user with no split-prefix checkpoint and single-stream accelerators active
     * (NPU prefill, GPU head, MTP/Drafter/SoloSpec), preserve full single-stream accelerator path. */
    if (s->n_active == 0 && n_waiting == 0 && r->prefix_len < 16 &&
        (s->info.has_npu || s->info.has_gpu_head || s->info.has_drafter ||
         s->info.has_solospec || tripi_engine_mtp_enabled(s->eng, &r->gp))) {
        return true;
    }
    return false;
}

static int batch_forward_dispatch(
    TriPiScheduler *s, int B, const int32_t *sids, const int32_t *pos0s,
    const int32_t *lens, const int32_t *flat_ids, int is_verify,
    int32_t *out_argmax, float *out_h_final
) {
    return tripi_engine_batch_forward(s->eng, B, sids, pos0s, lens, flat_ids, is_verify,
                                      out_argmax, out_h_final);
}

static int batch_snapshot_dispatch(TriPiScheduler *s, int B, const int32_t *sids) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v4_q4_batch_snapshot(tripi_engine_v4_q4(s->eng), B, sids);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v4_moe_batch_snapshot(tripi_engine_v4_moe(s->eng), B, sids);
    return -1;
}

static int batch_commit_dispatch(TriPiScheduler *s, int B, const int32_t *sids,
                                 const int32_t *pos0s, const int32_t *n_accs, const int32_t *m_vers) {
    if (s->info.family == TRIPI_FAMILY_QWEN4) return tripi_v4_q4_batch_commit(tripi_engine_v4_q4(s->eng), B, sids, pos0s, n_accs, m_vers);
    if (s->info.family == TRIPI_FAMILY_MOE)   return tripi_v4_moe_batch_commit(tripi_engine_v4_moe(s->eng), B, sids, pos0s, n_accs, m_vers);
    return -1;
}

static bool req_is_batch_eligible(const TriPiScheduler *s, const TriPiSchedReq *r) {
    return s->info.can_batch && !s->info.has_stream && r &&
           r->prompt_embeds == NULL && r->mkkv_v2_blob == NULL &&
           r->mkkv_v2_ref_blob == NULL && !r->has_mkkv_attn_sculpt &&
           r->literal_hint_ids == NULL &&
           r->hybrid_state_blob == NULL && r->hybrid_state_ref_blob == NULL;
}

static int batch_head_argmax_dispatch(TriPiScheduler *s, int M_tok, const float *h_rows, int32_t *out_ids) {
    if (M_tok <= 0) return 0;
    double th0 = sched_mono_sec();
    int rc = tripi_engine_head_batch_argmax(s->eng, h_rows, M_tok, out_ids);
    double head_ms = (sched_mono_sec() - th0) * 1e3;
    pthread_mutex_lock(&s->mu);
    s->stats.batch_head_ms += head_ms;
    s->stats.batch_head_calls++;
    pthread_mutex_unlock(&s->mu);
    return rc;
}

static int batch_class_idx(int B) {
    if (B <= 1) return 0;
    if (B == 2) return 1;
    if (B <= 4) return 2;
    return 3;
}

/* ============================================================================
 * W9.2: Adaptive Batch Size - marginal-throughput controller (default OFF, opt-in)
 *
 * The controller can only LOWER the batch that compatibility / slots / memory admit today.
 * Per class c it keeps the plain-decode EWMA of ms per committed token per request and the EWMA of
 * the observed batch size; mean_b / ewma_ms estimates the aggregate tokens/ms of that class.
 * ============================================================================ */
#define SCHED_ADAPTIVE_TRUSTED_MIN    8
#define SCHED_ADAPTIVE_MARGIN         0.05
#define SCHED_ADAPTIVE_EXPLORE_EVERY  16

static const int sched_class_min_b[4] = { 1, 2, 3, 5 };
static const int sched_class_max_b[4] = { 1, 2, 4, 8 };

/* Pure decision (no scheduler state): returns the cap class after hysteresis, or -1 when there is
 * no trusted evidence beyond B=1 (the caller then leaves B exactly as today).
 *
 *  - a class is trusted once samples[c] >= trusted_min and its estimate is a positive finite number;
 *  - the winner is the HIGHEST trusted class whose estimate is within `margin` of the best trusted
 *    estimate (the best class itself always qualifies, so an untrusted class is never chosen);
 *  - hysteresis: cur_class only changes once the same new winner has led 2 consecutive evaluations
 *    (*cand_io / *streak_io carry that state across calls). */
static int sched_adaptive_pick_class(const double *ewma_ms, const double *mean_b, const uint32_t *samples,
                                     int trusted_min, double margin, int cur_class,
                                     int *cand_io, int *streak_io) {
    double est[4];
    bool   trusted[4] = { false, false, false, false };
    int    best = -1;
    bool   trusted_above0 = false;
    for (int c = 0; c < 4; c++) {
        est[c] = (ewma_ms[c] > 0.0 && mean_b[c] > 0.0) ? (mean_b[c] / ewma_ms[c]) : 0.0;
        trusted[c] = (samples[c] >= (uint32_t)trusted_min) && isfinite(est[c]) && est[c] > 0.0;
        if (!trusted[c]) continue;
        if (c > 0) trusted_above0 = true;
        if (best < 0 || est[c] > est[best]) best = c;
    }

    int raw;
    if (!trusted_above0 || best < 0) {
        raw = -1; /* nothing beyond B=1 is trusted: no evidence against today's behaviour */
    } else {
        double floor_est = (1.0 - margin) * est[best];
        raw = best;
        for (int c = best + 1; c < 4; c++) {
            if (trusted[c] && est[c] >= floor_est) raw = c;
        }
    }

    if (raw < 0 || raw == cur_class) {
        *cand_io   = -1;
        *streak_io = 0;
        return raw;
    }
    if (raw == *cand_io && *streak_io > 0) *streak_io += 1;
    else { *cand_io = raw; *streak_io = 1; }
    if (*streak_io >= 2) {
        *cand_io   = -1;
        *streak_io = 0;
        return raw;
    }
    return cur_class;
}

/* Fold one plain decode observation (inference thread) and re-evaluate the cap class. */
static void sched_adaptive_observe(TriPiScheduler *s, int bc, int n_dec) {
    if (bc < 0 || bc > 3) return;
    double b = (double)n_dec;
    s->mean_b_class[bc] = (s->mean_b_class[bc] > 0.0)
                        ? (0.8 * s->mean_b_class[bc] + 0.2 * b) : b;
    if (s->samples_class[bc] < UINT32_MAX) s->samples_class[bc]++;
    if (!s->adaptive_b_enabled) return;
    int cls = sched_adaptive_pick_class(s->ewma_plain_ms, s->mean_b_class, s->samples_class,
                                        SCHED_ADAPTIVE_TRUSTED_MIN, SCHED_ADAPTIVE_MARGIN,
                                        s->adaptive_class, &s->adaptive_cand, &s->adaptive_streak);
    if (cls != s->adaptive_class) {
        s->adaptive_class = cls;
        s->adaptive_switches++;
    }
}

/* Publish controller telemetry. Under s->mu, inference thread (the source fields are its own). */
static void sched_adaptive_publish_locked(TriPiScheduler *s) {
    for (int c = 0; c < 4; c++) {
        s->stats.ewma_plain_ms_class[c] = s->ewma_plain_ms[c];
        s->stats.mean_b_class[c]        = s->mean_b_class[c];
        s->stats.samples_class[c]       = s->samples_class[c];
    }
    s->stats.adaptive_b_class    = s->adaptive_b_enabled ? s->adaptive_class : -1;
    s->stats.adaptive_b_switches = s->adaptive_switches;
}

/* W9.2 per-step admission cap. Under s->mu. Decides this step's cap from today's (unclamped) cap
 * `base_eff` and returns the batch to admit, which is never above base_eff. Identity when disabled. */
static int sched_adaptive_admission_cap_locked(TriPiScheduler *s, int base_eff) {
    if (!s->adaptive_b_enabled) return base_eff;
    s->adaptive_steps++;
    int cap = (s->adaptive_class >= 0 && s->adaptive_class < 4) ? sched_class_max_b[s->adaptive_class] : 0;
    if (cap <= 0 || cap >= base_eff) {
        s->adaptive_cap_B = 0;
        return base_eff;
    }
    /* Bounded exploration: with waiting demand and an untrusted class above the cap (but reachable
     * under today's cap), let the existing cap through for ONE step at most every 16 steps. */
    bool untrusted_above = false;
    for (int c = s->adaptive_class + 1; c < 4; c++) {
        if (sched_class_min_b[c] <= base_eff && s->samples_class[c] < SCHED_ADAPTIVE_TRUSTED_MIN) {
            untrusted_above = true;
        }
    }
    bool explore = untrusted_above && s->n_waiting > 0 &&
                   (s->adaptive_steps - s->adaptive_last_explore) >= SCHED_ADAPTIVE_EXPLORE_EVERY;
    if (explore) {
        s->adaptive_last_explore = s->adaptive_steps;
        s->adaptive_cap_B = 0;
        return base_eff;
    }
    s->adaptive_cap_B = cap;
    return cap;
}

static void sched_admit_batch_ex_locked(TriPiScheduler *s,
                                        TriPiSchedReq **out_expired,
                                        int max_expired,
                                        int *io_n_expired,
                                        TriPiSchedReq **out_scale_failed) {
    if (out_scale_failed) *out_scale_failed = NULL;
    /* W9.2: measure today's cap with no adaptive limit in force (the step cap is re-decided below,
     * still under s->mu), then apply this step's cap, which is never above it. */
    s->adaptive_cap_B = 0;
    int base_B = sched_compute_effective_B_locked(s);
    int eff_B = sched_adaptive_admission_cap_locked(s, base_B);
    if (eff_B != base_B) {
        s->stats.effective_batch_cap = eff_B;
        atomic_store_explicit(&s->eff_batch_atomic, eff_B, memory_order_release);
    }
    while (s->n_active < eff_B && s->wait_head) {
        int sid = -1;
        bool need_drain = false;
        SchedSelectMode mode = (s->n_active > 0) ? SCHED_SEL_BATCH_COMPAT : SCHED_SEL_ANY;
        TriPiSchedReq *r = sched_q_select_next(
            s, mode, /*need_slot=*/true,
            /*reject_single_when_idle=*/(s->n_active == 0),
            &sid, &need_drain, out_expired, max_expired, io_n_expired);
        if (!r) {
            if (need_drain) s->stats.queue_batch_drains++;
            break;
        }
        if (s->n_active == 0) {
            if (sched_sync_lora_scale_for_req(s, r) != 0) {
                sched_free_active_slot_locked(s, sid, r->req_gen);
                sched_q_mark_finished_locked(s, r);
                if (out_scale_failed) {
                    *out_scale_failed = r;
                } else if (out_expired && io_n_expired && *io_n_expired < max_expired) {
                    out_expired[(*io_n_expired)++] = r;
                }
                break;
            }
        }

        r->slot_id    = sid;
        r->t_pf_start = sched_mono_sec();
        r->pf_done    = 0;
        r->pos        = 0;

        /* Check immutable split-prefix / turn-boundary checkpoint cache (longest exact prefix match) */
        int hit_idx = -1;
        bool lookup_eligible = (r->ctx_key[0] != '\0' && r->n_prompt > 16) ||
                               (r->prefix_len >= 16 && r->prefix_len < r->n_prompt && r->prefix_key[0]);
        if (lookup_eligible) {
            if (r->ctx_key[0] != '\0' && r->n_prompt > 16) {
                hit_idx = sched_find_longest_prefix_locked(s, r->ctx_key, r->prompt_ids, r->n_prompt);
            }
            if (hit_idx < 0 && r->prefix_len >= 16 && r->prefix_len < r->n_prompt && r->prefix_key[0]) {
                hit_idx = sched_find_prefix_locked(s, r->prefix_key, r->prompt_ids, r->prefix_len);
            }
            if (hit_idx >= 0) {
                s->prefixes[hit_idx].pin_count++; /* Pin across copy! */
                r->pinned_entry_idx = hit_idx;
                s->stats.prefix_hits++;
            } else {
                s->stats.prefix_misses++;
            }
        }
        r->checked_prefix = true;
        s->active[s->n_active++] = r;
        s->stats.active_requests = s->n_active;
        s->stats.queued_requests = s->n_waiting;
        if (s->n_active > s->stats.max_observed_batch) s->stats.max_observed_batch = s->n_active;
    }
    (void)sched_compute_effective_B_locked(s);
}

static inline __attribute__((unused)) void sched_admit_batch_locked(TriPiScheduler *s) {
    sched_admit_batch_ex_locked(s, NULL, 0, NULL, NULL);
}

static void sched_prepare_newly_admitted(TriPiScheduler *s) {
    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        if (r->pf_done > 0 || r->have_cur_tok) continue;

        if (r->pinned_entry_idx >= 0) {
            /* RAM prefix hit: discard any speculative disk prefetch for this request */
            sched_disk_prefetch_discard(s, r->req_gen);
            pthread_mutex_lock(&s->mu);
            int src_sid = s->prefixes[r->pinned_entry_idx].slot_id;
            int32_t np  = s->prefixes[r->pinned_entry_idx].n_tokens;
            if (r->slot_id >= 0 && r->slot_id < TRIPI_SCHED_MAX_SLOTS) {
                s->slot_clean[r->slot_id] = false;
            }
            pthread_mutex_unlock(&s->mu);

            if (backend_slot_copy(s, r->slot_id, src_sid) == 0) {
                r->pf_done             = np;
                r->pos                 = np;
                r->prefix_hit          = true;
                r->restored_prefix_len = np;
                r->prefix_saved        = (np >= r->prefix_len);
            } else {
                backend_slot_reset(s, r->slot_id);
                r->pf_done = 0;
                r->pos     = 0;
            }
            if (!r->pin_checkpoint) {
                pthread_mutex_lock(&s->mu);
                if (r->pinned_entry_idx >= 0 && s->prefixes[r->pinned_entry_idx].pin_count > 0) {
                    s->prefixes[r->pinned_entry_idx].pin_count--;
                }
                r->pinned_entry_idx = -1;
                (void)sched_compute_effective_B_locked(s);
                pthread_mutex_unlock(&s->mu);
            }
        } else {
            bool restored_disk = false;
            /* R7: Opt-in cross-process longest-prefix discovery (verifies full v2 identity,
             * exact tokens, compatibility, and SHA-256 payload under flock LOCK_SH lease). */
            if (s->prefix_idx && tripi_prefix_index_find_longest &&
                tripi_prefix_index_lease_read_payload && tripi_prefix_index_lease_release &&
                (r->opts.state_option_flags & TRIPI_STATE_OPT_NO_PREFIX_REUSE) == 0ULL &&
                r->ctx_key[0] != '\0' && r->n_prompt > 16) {
                TriPiKeyIdentity kid;
                sched_make_key_identity(&r->prefix_id, r->mkkv_captured_token_origin, &kid);
                TriPiPrefixLease lease;
                memset(&lease, 0, sizeof(lease));
                int frc = tripi_prefix_index_find_longest(s->prefix_idx, &s->info, &kid, &r->opts,
                                                          r->prompt_ids, r->n_prompt, &lease);
                if (frc == TRIPI_PREFIX_INDEX_HIT && lease.valid &&
                    lease.n_tokens >= 16 && lease.n_tokens < r->n_prompt &&
                    lease.payload_bytes > 0u) {
                    uint8_t *pblob = (uint8_t *)malloc((size_t)lease.payload_bytes);
                    size_t plen_read = 0u;
                    bool loaded_ok = false;
                    if (pblob &&
                        tripi_prefix_index_lease_read_payload(&lease, pblob, (size_t)lease.payload_bytes, &plen_read) == 0 &&
                        plen_read == (size_t)lease.payload_bytes) {
                        /* P1-2: clear slot_clean before deserialize can write partial/mismatched state. */
                        if (r->slot_id >= 0 && r->slot_id < TRIPI_SCHED_MAX_SLOTS) {
                            pthread_mutex_lock(&s->mu);
                            s->slot_clean[r->slot_id] = false;
                            pthread_mutex_unlock(&s->mu);
                        }
                        int restored_pos = 0;
                        if (backend_slot_deserialize(s, r->slot_id, pblob, plen_read, &restored_pos) == 0 &&
                            restored_pos == lease.n_tokens) {
                            loaded_ok = true;
                        }
                    }
                    free(pblob);
                    int32_t loaded_len = lease.n_tokens;
                    uint64_t fbytes    = lease.file_bytes;
                    char loaded_key[TRIPI_SHA256_HEX];
                    memcpy(loaded_key, lease.prefix_key_hex, TRIPI_SHA256_HEX);
                    tripi_prefix_index_lease_release(s->prefix_idx, &lease);

                    if (loaded_ok) {
                        r->pf_done             = loaded_len;
                        r->pos                 = loaded_len;
                        r->prefix_hit          = true;
                        r->restored_prefix_len = loaded_len;
                        r->prefix_saved        = (loaded_len >= r->prefix_len);
                        restored_disk          = true;

                        int eidx = -1;
                        pthread_mutex_lock(&s->mu);
                        s->stats.disk_ckpt_hits++;
                        s->stats.disk_ckpt_last_bytes = fbytes;
                        s->stats.prefix_hits++;
                        if (s->stats.prefix_misses > 0) s->stats.prefix_misses--;
                        int dst_sid = sched_reserve_prefix_slot_locked(s, r->ctx_key, loaded_key, r->prompt_ids, loaded_len, &eidx);
                        pthread_mutex_unlock(&s->mu);
                        if (dst_sid >= 0 && eidx >= 0) {
                            int crc = backend_slot_copy(s, dst_sid, r->slot_id);
                            pthread_mutex_lock(&s->mu);
                            if (crc == 0) {
                                s->prefixes[eidx].complete = true;
                                if (r->pin_checkpoint) {
                                    if (r->pinned_entry_idx >= 0 && r->pinned_entry_idx < TRIPI_SCHED_MAX_SLOTS &&
                                        r->pinned_entry_idx != eidx && s->prefixes[r->pinned_entry_idx].pin_count > 0) {
                                        s->prefixes[r->pinned_entry_idx].pin_count--;
                                    }
                                    r->pinned_entry_idx = eidx;
                                } else {
                                    s->prefixes[eidx].pin_count--;
                                }
                            } else {
                                free(s->prefixes[eidx].tokens);
                                memset(&s->prefixes[eidx], 0, sizeof(PrefixEntry));
                                s->slot_state[dst_sid]         = 0;
                                s->slot_needs_release[dst_sid] = true;
                                s->slot_clean[dst_sid]         = false;
                            }
                            (void)sched_compute_effective_B_locked(s);
                            pthread_mutex_unlock(&s->mu);
                        }
                    } else {
                        pthread_mutex_lock(&s->mu);
                        s->stats.disk_ckpt_rejects++;
                        pthread_mutex_unlock(&s->mu);
                    }
                } else if (lease.valid) {
                    tripi_prefix_index_lease_release(s->prefix_idx, &lease);
                }
            }

            if (!restored_disk && s->checkpoint_dir[0] &&
                ((r->ctx_key[0] != '\0' && r->n_prompt > 16) ||
                 (r->prefix_len >= 16 && r->prefix_len < r->n_prompt && r->prefix_key[0]))) {
                uint64_t fbytes = 0;
                char loaded_key[TRIPI_SHA256_HEX];
                int32_t loaded_len = 0;
                int lrc = sched_disk_ckpt_load_for_req(s, r, loaded_key, &loaded_len, &fbytes);
                if (lrc == 1 && loaded_len >= 16 && loaded_len < r->n_prompt) {
                    r->pf_done             = loaded_len;
                    r->pos                 = loaded_len;
                    r->prefix_hit          = true;
                    r->restored_prefix_len = loaded_len;
                    r->prefix_saved        = (loaded_len >= r->prefix_len);
                    restored_disk          = true;

                    /* Also warm-populate RAM prefix cache so subsequent hits avoid disk I/O */
                    int eidx = -1;
                    pthread_mutex_lock(&s->mu);
                    s->stats.disk_ckpt_hits++;
                    s->stats.disk_ckpt_last_bytes = fbytes;
                    s->stats.prefix_hits++;
                    if (s->stats.prefix_misses > 0) s->stats.prefix_misses--;
                    int dst_sid = sched_reserve_prefix_slot_locked(s, r->ctx_key, loaded_key, r->prompt_ids, loaded_len, &eidx);
                    pthread_mutex_unlock(&s->mu);
                    if (dst_sid >= 0 && eidx >= 0) {
                        int crc = backend_slot_copy(s, dst_sid, r->slot_id);
                        pthread_mutex_lock(&s->mu);
                        if (crc == 0) {
                            s->prefixes[eidx].complete = true;
                            if (r->pin_checkpoint) {
                                if (r->pinned_entry_idx >= 0 && r->pinned_entry_idx < TRIPI_SCHED_MAX_SLOTS &&
                                    r->pinned_entry_idx != eidx && s->prefixes[r->pinned_entry_idx].pin_count > 0) {
                                    s->prefixes[r->pinned_entry_idx].pin_count--;
                                }
                                r->pinned_entry_idx = eidx;
                            } else {
                                s->prefixes[eidx].pin_count--;
                            }
                        } else {
                            free(s->prefixes[eidx].tokens);
                            memset(&s->prefixes[eidx], 0, sizeof(PrefixEntry));
                            s->slot_state[dst_sid]         = 0;
                            s->slot_needs_release[dst_sid] = true;
                            s->slot_clean[dst_sid]         = false;
                        }
                        (void)sched_compute_effective_B_locked(s);
                        pthread_mutex_unlock(&s->mu);
                    }
                } else if (lrc < 0) {
                    pthread_mutex_lock(&s->mu);
                    s->stats.disk_ckpt_rejects++;
                    pthread_mutex_unlock(&s->mu);
                }
            }
            bool already_clean = false;
            pthread_mutex_lock(&s->mu);
            if (r->slot_id >= 0 && r->slot_id < TRIPI_SCHED_MAX_SLOTS) {
                already_clean = s->slot_clean[r->slot_id];
                s->slot_clean[r->slot_id] = false;
            }
            pthread_mutex_unlock(&s->mu);
            if (!restored_disk && !already_clean) {
                backend_slot_reset(s, r->slot_id);
            }
        }
    }
}

static void sched_finish_active_slot(TriPiScheduler *s, int idx, int rc, const char *reason) {
    pthread_mutex_lock(&s->mu);
    TriPiSchedReq *r = s->active[idx];
    s->active[idx] = NULL;
    if (r && s->stats.active_requests > 0) s->stats.active_requests--;
    pthread_mutex_unlock(&s->mu);
    if (r) req_finish(s, r, rc, reason);
}

static void sched_compact_active(TriPiScheduler *s) {
    pthread_mutex_lock(&s->mu);
    int out = 0;
    for (int i = 0; i < s->n_active; i++) {
        if (s->active[i] != NULL) s->active[out++] = s->active[i];
    }
    for (int i = out; i < s->n_active; i++) s->active[i] = NULL;
    s->n_active = out;
    s->stats.active_requests = s->n_active;
    pthread_mutex_unlock(&s->mu);
}

static int32_t sample_row_from_h(TriPiScheduler *s, TriPiSchedReq *r, const float *h_row) {
    TriPiHeadSelectDecision dec;
    TriPiHeadRoute route = sched_decide_head(s, TRIPI_HEAD_PHASE_BATCH_DECODE,
                                             &r->gp, &r->opts, false, &dec);
    if (route == TRIPI_HEAD_ROUTE_REJECT) {
        if (s->eng && tripi_head_select_engine_set_error) {
            tripi_head_select_engine_set_error(s->eng, dec.error_msg);
        }
        return -1;
    }
    double th0 = sched_mono_sec();
    if (tripi_engine_logits(s->eng, h_row, s->logits_buf) != 0) return -1;
    double head_ms = (sched_mono_sec() - th0) * 1e3;
    double ts0 = sched_mono_sec();

    int32_t tok = -1;
    r->has_last_sample_res = false;

    if (r->has_ext_sampling) {
        /* E4 / E5 / X2 full exact sampler path (min_p, typical_p, presence/frequency penalties,
         * extended penalty_window, logit_bias, strict grammar mask, DRY/XTC/Mirostat v2, logprobs). */
        if (sched_req_ensure_ext_state(s, r) != 0) {
            return -1;
        }
        TriPiSamplerAllowFn allow_fn = NULL;
        void *allow_user             = NULL;
        if (r->has_grammar && r->gstate && r->gvocab &&
            tripi_grammar_allow_ctx_prepare && tripi_grammar_allow_token) {
            TriPiGrammarStatus mst = tripi_grammar_allow_ctx_prepare(&r->gallow, r->gstate, r->gvocab);
            if (mst != TRIPI_GRAMMAR_OK) {
                if (s->eng && tripi_head_select_engine_set_error) {
                    tripi_head_select_engine_set_error(s->eng, "tripi-sched: impossible grammar continuation");
                }
                return -1;
            }
            allow_fn   = tripi_grammar_allow_token;
            allow_user = &r->gallow;
        }

        TriPiSampleResult sres;
        memset(&sres, 0, sizeof(sres));
        int src = -1;
        if (r->has_adv_sampler && tripi_engine_sample_advanced) {
            src = tripi_engine_sample_advanced(
                s->logits_buf, s->info.vocab, &r->gp, &r->opts, &r->adv_params,
                r->adv_params.mirostat_v2.enabled ? &r->mirostat_st : NULL,
                r->has_penalty_win ? &r->penalty_win : NULL,
                r->gen_ids, r->n_gen, &r->rng_state, allow_fn, allow_user, &sres);
        } else if (r->has_penalty_win && tripi_engine_sample_ex_window) {
            src = tripi_engine_sample_ex_window(
                s->logits_buf, s->info.vocab, &r->gp, &r->opts, &r->penalty_win,
                &r->rng_state, allow_fn, allow_user, &sres);
        } else if (tripi_engine_sample_ex) {
            src = tripi_engine_sample_ex(
                s->logits_buf, s->info.vocab, &r->gp, &r->opts, &r->rng_state,
                r->gen_ids, r->n_gen, allow_fn, allow_user, &sres);
        } else {
            bool applied_rep = false;
            bool need_apply = tripi_head_opts_need_pre_rank_apply
                            ? tripi_head_opts_need_pre_rank_apply(&r->gp, &r->opts, NULL)
                            : false;
            if (need_apply && tripi_head_apply_pre_rank_transforms) {
                if (tripi_head_apply_pre_rank_transforms(s->logits_buf, s->info.vocab,
                                                         &r->gp, &r->opts, r->gen_ids, r->n_gen,
                                                         allow_fn, allow_user, &applied_rep) != 0) {
                    return -1;
                }
            }
            TriPiGenParams eff_gp = r->gp;
            if (applied_rep) eff_gp.repeat_penalty = 1.0f;
            sres.token_id = tripi_engine_sample(s->logits_buf, s->info.vocab, &eff_gp,
                                                &r->rng_state, r->gen_ids, r->n_gen);
            src = (sres.token_id >= 0 && sres.token_id < s->info.vocab) ? 0 : -1;
        }
        if (src == 0) {
            tok = sres.token_id;
            r->last_sample_res     = sres;
            r->has_last_sample_res = sres.has_logprobs;
        }
    } else {
        /* Legacy fast path: 100% preserved zero-overhead behavior when no extended options set */
        bool applied_rep = false;
        bool need_apply = tripi_head_opts_need_pre_rank_apply
                        ? tripi_head_opts_need_pre_rank_apply(&r->gp, &r->opts, NULL)
                        : false;
        if (need_apply && tripi_head_apply_pre_rank_transforms) {
            if (tripi_head_apply_pre_rank_transforms(s->logits_buf, s->info.vocab,
                                                     &r->gp, &r->opts, r->gen_ids, r->n_gen,
                                                     NULL, NULL, &applied_rep) != 0) {
                return -1;
            }
        }
        TriPiGenParams eff_gp = r->gp;
        if (applied_rep) eff_gp.repeat_penalty = 1.0f;
        tok = tripi_engine_sample(s->logits_buf, s->info.vocab, &eff_gp, &r->rng_state, r->gen_ids, r->n_gen);
    }

    double samp_ms = (sched_mono_sec() - ts0) * 1e3;
    pthread_mutex_lock(&s->mu);
    s->stats.batch_head_ms += head_ms;
    s->stats.batch_head_calls++;
    s->stats.batch_sampler_ms += samp_ms;
    s->stats.batch_sampler_calls++;
    pthread_mutex_unlock(&s->mu);
    if (tok < 0 || tok >= s->info.vocab) return -1;
    return tok;
}

/* W9.1 + E3: Batched sampled LM-head top-k handoff + per-request seeded sampling with
 * pre-candidate-discard routing via tripi_head_select_route(). Requests with pre-ranking
 * transforms, strict masks, logprobs, or unproven bounds bypass fast top-k directly to
 * exact full logits; unexpected head/logits errors propagate cleanly as -1 without stale emit. */
static void sched_sample_batch_from_h(
    TriPiScheduler *s,
    int n_rows,
    TriPiSchedReq **reqs,
    const float *h_rows,
    int32_t *out_toks
) {
    if (n_rows <= 0) return;
    int32_t top_ids[TRIPI_SCHED_MAX_BATCH][256];
    float   top_vals[TRIPI_SCHED_MAX_BATCH][256];
    TriPiHeadTopkReq tk_reqs[TRIPI_SCHED_MAX_BATCH];
    int     tk_map[TRIPI_SCHED_MAX_BATCH];
    bool    row_failed[TRIPI_SCHED_MAX_BATCH];
    int     n_tk = 0;

    for (int i = 0; i < n_rows; i++) {
        out_toks[i]   = -1;
        row_failed[i] = false;
        TriPiHeadSelectDecision dec;
        TriPiHeadRoute route = sched_decide_head(s, TRIPI_HEAD_PHASE_BATCH_DECODE,
                                                 &reqs[i]->gp, &reqs[i]->opts, false, &dec);
        if (route == TRIPI_HEAD_ROUTE_REJECT) {
            if (s->eng && tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(s->eng, dec.error_msg);
            }
            row_failed[i] = true;
            continue;
        }
        if (!reqs[i]->has_ext_sampling &&
            route == TRIPI_HEAD_ROUTE_TOPK && dec.eff_top_k >= 1 && dec.eff_top_k <= 256) {
            TriPiCanonSampler cs;
            tripi_canonicalize_sampler(&reqs[i]->gp, s->info.vocab, &cs);
            memcpy(s->h_sampled_buf + (size_t)n_tk * (size_t)s->info.H,
                   h_rows + (size_t)i * (size_t)s->info.H,
                   (size_t)s->info.H * sizeof(float));
            tk_reqs[n_tk].top_k          = dec.eff_top_k;
            tk_reqs[n_tk].repeat_penalty = cs.repeat_penalty;
            tk_reqs[n_tk].recent_ids     = reqs[i]->gen_ids;
            tk_reqs[n_tk].n_recent       = reqs[i]->n_gen;
            tk_reqs[n_tk].out_ids        = top_ids[n_tk];
            tk_reqs[n_tk].out_vals       = top_vals[n_tk];
            tk_reqs[n_tk].n_out          = 0;
            tk_map[n_tk]                 = i;
            n_tk++;
        }
    }

    if (n_tk > 0) {
        double th0 = sched_mono_sec();
        int hrc = tripi_engine_head_batch_topk(s->eng, s->h_sampled_buf, n_tk, tk_reqs);
        double head_ms = (sched_mono_sec() - th0) * 1e3;
        double ts0 = sched_mono_sec();
        if (hrc == 0) {
            for (int k = 0; k < n_tk; k++) {
                if (tk_reqs[k].n_out > 0) {
                    int idx = tk_map[k];
                    out_toks[idx] = tripi_engine_sample_topk(
                        tk_reqs[k].out_ids, tk_reqs[k].out_vals, tk_reqs[k].n_out,
                        s->info.vocab, &reqs[idx]->gp, &reqs[idx]->rng_state);
                }
            }
        } else if (hrc != TRIPI_OPS_ERR_UNSUPPORTED) {
            /* Unexpected logits/head failure: propagate as terminal error without stale fallback */
            for (int k = 0; k < n_tk; k++) {
                row_failed[tk_map[k]] = true;
                out_toks[tk_map[k]]   = -1;
            }
        }
        double samp_ms = (sched_mono_sec() - ts0) * 1e3;
        pthread_mutex_lock(&s->mu);
        s->stats.batch_head_ms += head_ms;
        s->stats.batch_head_calls++;
        s->stats.batch_sampler_ms += samp_ms;
        s->stats.batch_sampler_calls++;
        pthread_mutex_unlock(&s->mu);
    }

    for (int i = 0; i < n_rows; i++) {
        if (!row_failed[i] && out_toks[i] < 0) {
            out_toks[i] = sample_row_from_h(s, reqs[i], h_rows + (size_t)i * (size_t)s->info.H);
        }
    }
}

static int batch_pld_propose_l1(const TriPiSchedReq *r, int kmax, int32_t *out_draft) {
    if (!r || kmax <= 0 || !out_draft) return 0;
    const int n_total = r->n_prompt + r->n_gen;
    if (n_total < 4) return 0;
    /* Read token at logical stream index i (prompt_ids followed by gen_ids) */
    #define REQ_TOK_AT(idx) (((idx) < r->n_prompt) ? r->prompt_ids[(idx)] : r->gen_ids[(idx) - r->n_prompt])
    int max_n = (n_total - 1 < 8) ? (n_total - 1) : 8;
    for (int ng = max_n; ng >= 3; ng--) {
        int tail_start = n_total - ng;
        /* Search backwards from most recent occurrence for best locality */
        int limit_lo = (tail_start > 4096) ? (tail_start - 4096) : 0;
        for (int p = tail_start - 1; p >= limit_lo; p--) {
            if (REQ_TOK_AT(p + ng - 1) != REQ_TOK_AT(n_total - 1)) continue;
            bool match = true;
            for (int j = 0; j < ng - 1; j++) {
                if (REQ_TOK_AT(p + j) != REQ_TOK_AT(tail_start + j)) { match = false; break; }
            }
            if (match) {
                int avail = tail_start - (p + ng);
                int nd = (avail < kmax) ? avail : kmax;
                if (nd >= 2) {
                    for (int j = 0; j < nd; j++) out_draft[j] = REQ_TOK_AT(p + ng + j);
                    return nd;
                }
            }
        }
    }
    #undef REQ_TOK_AT
    return 0;
}

static void sched_step_active_batch(TriPiScheduler *s) {
    sched_prepare_newly_admitted(s);

    /* 1. Cancel any disconnected or backpressure-stalled requests first */
    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        bool paused = false;
        if (!req_check_backpressure(r, &paused)) {
            sched_finish_active_slot(s, i, 0, "cancelled");
        }
    }
    sched_compact_active(s);
    if (s->n_active == 0) return;

    /* 2. Check ready prefill and decode candidates (supports F16 mixed prefill + decode passengers!) */
    int32_t sids[TRIPI_SCHED_MAX_BATCH], pos0s[TRIPI_SCHED_MAX_BATCH], lens[TRIPI_SCHED_MAX_BATCH];
    int     idx_map[TRIPI_SCHED_MAX_BATCH];
    bool    is_pf_slot[TRIPI_SCHED_MAX_BATCH];
    bool    needs_tok[TRIPI_SCHED_MAX_BATCH];
    bool    is_sampled[TRIPI_SCHED_MAX_BATCH];
    int     dec_cands[TRIPI_SCHED_MAX_BATCH];
    int     n_pf_cands = 0, n_dec_cands = 0;

    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        bool paused = false;
        (void)req_check_backpressure(r, &paused);
        if (paused) continue;
        if (r->pf_done < r->n_prompt) {
            n_pf_cands++;
        } else if (r->have_cur_tok) {
            dec_cands[n_dec_cands++] = i;
        }
    }

    if (n_pf_cands > 0) {
        int n_tot = 0, total_rows = 0;
        bool any_needs_tok = false;
        int max_flat = (s->info.family == TRIPI_FAMILY_MOE && s->info.NE == 0 && s->info.has_npu)
                     ? 96 : TRIPI_SCHED_MAX_FLAT_ROWS;
        int pf_budget = (n_dec_cands > 0)
                      ? min_i(s->mixed_pf_chunk, max_flat - n_dec_cands)
                      : max_flat;
        if (pf_budget < 1) pf_budget = 1;

        for (int i = 0; i < s->n_active; i++) {
            TriPiSchedReq *r = s->active[i];
            if (r->pf_done >= r->n_prompt) continue;
            bool paused = false;
            (void)req_check_backpressure(r, &paused);
            if (paused) continue;

            /* Stop exactly at prefix_len boundary if we want to save an immutable checkpoint! */
            int32_t target_end = r->n_prompt;
            if (!r->prefix_saved && r->prefix_len >= 16 && r->prefix_len < r->n_prompt &&
                r->pf_done < r->prefix_len && r->prefix_key[0]) {
                target_end = r->prefix_len;
            }
            int32_t rem = target_end - r->pf_done;
            int32_t avail_rows = pf_budget - total_rows;
            if (avail_rows <= 0) break;
            int32_t chunk = (rem < avail_rows) ? rem : avail_rows;
            if (chunk <= 0) continue;

            sids[n_tot]       = r->slot_id;
            pos0s[n_tot]      = r->pf_done;
            lens[n_tot]       = chunk;
            idx_map[n_tot]    = i;
            is_pf_slot[n_tot] = true;
            needs_tok[n_tot]  = (r->pf_done + chunk == r->n_prompt);
            is_sampled[n_tot] = sched_req_is_sampled(s, r);
            if (needs_tok[n_tot]) any_needs_tok = true;
            memcpy(s->flat_ids + total_rows, r->prompt_ids + r->pf_done, (size_t)chunk * sizeof(int32_t));
            total_rows += chunk;
            n_tot++;
        }

        /* Carry ready active decode streams as 1-token passengers alongside chunked prefill */
        int n_dec_pass = 0;
        for (int d = 0; d < n_dec_cands && n_tot < TRIPI_SCHED_MAX_BATCH && total_rows < TRIPI_SCHED_MAX_FLAT_ROWS; d++) {
            int i = dec_cands[d];
            TriPiSchedReq *r = s->active[i];
            sids[n_tot]       = r->slot_id;
            pos0s[n_tot]      = r->pos;
            lens[n_tot]       = 1;
            idx_map[n_tot]    = i;
            is_pf_slot[n_tot] = false;
            needs_tok[n_tot]  = true;
            is_sampled[n_tot] = sched_req_is_sampled(s, r);
            any_needs_tok     = true;
            s->flat_ids[total_rows++] = r->cur_tok;
            n_dec_pass++;
            n_tot++;
        }

        if (n_tot > 0) {
            /* Emit ONLY the B final hidden rows when any slot needs a token (skips intermediate prefill LM heads!) */
            int rc = any_needs_tok
                   ? batch_forward_dispatch(s, n_tot, sids, pos0s, lens, s->flat_ids, 0, NULL, s->h_batch_buf)
                   : batch_forward_dispatch(s, n_tot, sids, pos0s, lens, s->flat_ids, 0, NULL, NULL);
            if (rc != 0) {
                for (int b = 0; b < n_tot; b++) {
                    sched_finish_active_slot(s, idx_map[b], rc, "error");
                }
                sched_compact_active(s);
                return;
            }

            /* Batched greedy argmax AND batched sampled top-k/logits ONLY for slots needing a token */
            int     greedy_pos[TRIPI_SCHED_MAX_BATCH];
            int32_t greedy_ids[TRIPI_SCHED_MAX_BATCH] = {0};
            int     n_greedy = 0;
            int     samp_pos[TRIPI_SCHED_MAX_BATCH];
            int32_t samp_ids[TRIPI_SCHED_MAX_BATCH] = {0};
            TriPiSchedReq *samp_reqs[TRIPI_SCHED_MAX_BATCH];
            int     n_samp = 0;
            if (any_needs_tok) {
                for (int b = 0; b < n_tot; b++) {
                    greedy_pos[b] = -1;
                    samp_pos[b]   = -1;
                    if (needs_tok[b] && !is_sampled[b]) {
                        memcpy(s->h_greedy_buf + (size_t)n_greedy * (size_t)s->info.H,
                               s->h_batch_buf  + (size_t)b        * (size_t)s->info.H,
                               (size_t)s->info.H * sizeof(float));
                        greedy_pos[b] = n_greedy++;
                    } else if (needs_tok[b] && is_sampled[b]) {
                        samp_reqs[n_samp] = s->active[idx_map[b]];
                        samp_pos[b]       = n_samp++;
                    }
                }
                if (n_greedy > 0) {
                    int hrc = batch_head_argmax_dispatch(s, n_greedy, s->h_greedy_buf, greedy_ids);
                    if (hrc != 0) {
                        for (int b = 0; b < n_tot; b++) {
                            sched_finish_active_slot(s, idx_map[b], hrc, "error");
                        }
                        sched_compact_active(s);
                        return;
                    }
                }
                if (n_samp > 0) {
                    /* Reuse pre-allocated s->h_greedy_buf (no longer needed after argmax) to avoid
                     * per-step hot-path malloc; disjoint from s->h_sampled_buf used inside sched_sample_batch_from_h. */
                    float *h_s_in = s->h_greedy_buf;
                    int si = 0;
                    for (int b = 0; b < n_tot; b++) {
                        if (samp_pos[b] >= 0) {
                            memcpy(h_s_in + (size_t)si * (size_t)s->info.H,
                                   s->h_batch_buf + (size_t)b * (size_t)s->info.H,
                                   (size_t)s->info.H * sizeof(float));
                            si++;
                        }
                    }
                    sched_sample_batch_from_h(s, n_samp, samp_reqs, h_s_in, samp_ids);
                }
            }

            for (int b = 0; b < n_tot; b++) {
                TriPiSchedReq *r = s->active[idx_map[b]];
                if (is_pf_slot[b]) {
                    r->pf_done += lens[b];
                    r->pos      = r->pf_done;

                    /* Publish immutable split-prefix checkpoint right at prefix_len boundary! */
                    if (!r->prefix_saved && r->prefix_len >= 16 && r->pf_done == r->prefix_len && r->prefix_key[0]) {
                        r->prefix_saved = true;
                        int eidx = -1;
                        pthread_mutex_lock(&s->mu);
                        int dst_sid = sched_reserve_prefix_slot_locked(s, r->ctx_key, r->prefix_key, r->prompt_ids, r->prefix_len, &eidx);
                        pthread_mutex_unlock(&s->mu);
                        if (dst_sid >= 0 && eidx >= 0) {
                            int crc = backend_slot_copy(s, dst_sid, r->slot_id);
                            pthread_mutex_lock(&s->mu);
                            if (crc == 0) {
                                s->prefixes[eidx].complete = true;
                                s->stats.prefix_saves++;
                                if (r->pin_checkpoint) {
                                    if (r->pinned_entry_idx >= 0 && r->pinned_entry_idx < TRIPI_SCHED_MAX_SLOTS &&
                                        r->pinned_entry_idx != eidx && s->prefixes[r->pinned_entry_idx].pin_count > 0) {
                                        s->prefixes[r->pinned_entry_idx].pin_count--;
                                    }
                                    r->pinned_entry_idx = eidx; /* Keep pin_count == 1 while active */
                                } else {
                                    s->prefixes[eidx].pin_count--;
                                }
                            } else {
                                free(s->prefixes[eidx].tokens);
                                memset(&s->prefixes[eidx], 0, sizeof(PrefixEntry));
                                s->slot_state[dst_sid]         = 0;
                                s->slot_needs_release[dst_sid] = true;
                                s->slot_clean[dst_sid]         = false;
                            }
                            (void)sched_compute_effective_B_locked(s);
                            pthread_mutex_unlock(&s->mu);
                        }
                        if (s->prefix_idx) {
                            (void)sched_prefix_index_publish_slot(s, r->slot_id, &r->prefix_id, &r->opts,
                                                                  r->mkkv_captured_token_origin,
                                                                  r->prompt_ids, r->prefix_len);
                        }
                        if (s->checkpoint_dir[0]) {
                            (void)sched_disk_ckpt_enqueue_save(s, r->slot_id, r->req_gen,
                                                               r->ctx_key, r->prefix_key,
                                                               r->prompt_ids, r->prefix_len);
                        }
                    }

                    if (r->pf_done == r->n_prompt) {
                        r->t_pf_end = sched_mono_sec();
                        r->passes++;
                        int32_t tok0 = (greedy_pos[b] >= 0)
                                     ? greedy_ids[greedy_pos[b]]
                                     : ((samp_pos[b] >= 0)
                                        ? samp_ids[samp_pos[b]]
                                        : sample_row_from_h(s, r, s->h_batch_buf + (size_t)b * (size_t)s->info.H));
                        bool stop = false;
                        if (tok0 < 0) {
                            sched_finish_active_slot(s, idx_map[b], -1, "error");
                        } else if (!req_record_token(s, r, tok0, &stop) || stop) {
                            sched_finish_active_slot(s, idx_map[b], 0, "stop");
                        } else {
                            r->cur_tok      = tok0;
                            r->have_cur_tok = true;
                        }
                    }
                } else {
                    /* Decode passenger step */
                    r->pos++;
                    r->passes++;
                    int32_t next_tok = (greedy_pos[b] >= 0)
                                     ? greedy_ids[greedy_pos[b]]
                                     : ((samp_pos[b] >= 0)
                                        ? samp_ids[samp_pos[b]]
                                        : sample_row_from_h(s, r, s->h_batch_buf + (size_t)b * (size_t)s->info.H));
                    bool stop = false;
                    if (next_tok < 0) {
                        sched_finish_active_slot(s, idx_map[b], -1, "error");
                    } else if (!req_record_token(s, r, next_tok, &stop) || stop) {
                        sched_finish_active_slot(s, idx_map[b], 0, "stop");
                    } else {
                        r->cur_tok = next_tok;
                    }
                }
            }
            pthread_mutex_lock(&s->mu);
            s->stats.batched_steps++;
            s->stats.batched_tokens += (uint64_t)total_rows;
            if (n_dec_pass > 0) s->stats.mixed_prefill_decode_steps++;
            pthread_mutex_unlock(&s->mu);
            sched_compact_active(s);
            return;
        }
    }

    /* 3. Continuous Batched Decode Step across all ready non-paused active requests */
    int n_dec = 0;
    bool dec_sampled = false;
    bool all_pld_eligible = true;
    bool any_pld_bypassed = false;
    TriPiFamilyPhaseCaps batch_caps;
    sched_query_head_caps(s, false, false, false, &batch_caps);
    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        if (!r->have_cur_tok) continue;
        bool paused = false;
        (void)req_check_backpressure(r, &paused);
        if (paused) continue;
        sids[n_dec]    = r->slot_id;
        pos0s[n_dec]   = r->pos;
        idx_map[n_dec] = i;
        TriPiHeadSelectDecision rdec;
        TriPiHeadRoute rroute = sched_decide_head(s, TRIPI_HEAD_PHASE_BATCH_DECODE,
                                                  &r->gp, &r->opts, false, &rdec);
        if (r->has_ext_sampling || rroute != TRIPI_HEAD_ROUTE_ARGMAX) {
            dec_sampled = true;
            all_pld_eligible = false;
        }
        bool want_pld_r = (r->gp.use_pld || r->gp.pld_policy == TRIPI_POLICY_ON);
        if (!want_pld_r || r->pos + 16 >= s->info.tmax) {
            all_pld_eligible = false;
        } else if (tripi_spec_gate_caps) {
            TriPiSpecGateInput sgin;
            memset(&sgin, 0, sizeof(sgin));
            sgin.requested_routes = TRIPI_SPEC_ROUTE_BATCHED_VERIFY | TRIPI_SPEC_ROUTE_PLD;
            sgin.forced_on_routes = (r->gp.pld_policy == TRIPI_POLICY_ON || r->gp.use_pld)
                                  ? (TRIPI_SPEC_ROUTE_BATCHED_VERIFY | TRIPI_SPEC_ROUTE_PLD) : 0u;
            sgin.max_new          = r->gp.max_new - r->n_gen;
            sgin.gp               = &r->gp;
            sgin.opts             = &r->opts;
            sgin.head_dec         = &rdec;
            sgin.is_batched       = true;
            sgin.has_kv_window    = (s->info.kv_window > 0);
            TriPiSpecGateDecision sgdec;
            double tg0 = sched_mono_sec();
            (void)tripi_spec_gate_caps(&batch_caps, &sgin, &sgdec, NULL);
            double tg_us = (sched_mono_sec() - tg0) * 1e6;
            if (tripi_head_select_engine_record_gate) {
                tripi_head_select_engine_record_gate(s->eng, &sgin, &sgdec, tg_us);
            }
            if ((sgdec.allowed_routes & (TRIPI_SPEC_ROUTE_BATCHED_VERIFY | TRIPI_SPEC_ROUTE_PLD)) !=
                (TRIPI_SPEC_ROUTE_BATCHED_VERIFY | TRIPI_SPEC_ROUTE_PLD)) {
                all_pld_eligible = false;
                if (sgdec.bypassed_routes != 0u) any_pld_bypassed = true;
            }
        } else if (r->opts.spec_disable_all == TRIPI_OPT_TRI_ON ||
                   r->opts.spec_prefill_mode == TRIPI_SPEC_PREFILL_OFF) {
            all_pld_eligible = false;
        }
        n_dec++;
    }
    if (n_dec == 0) {
        /* All active requests are currently paused on SSE backpressure; wait on wake_cv for drain/cancel/arrival */
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_nsec += 50000000L; /* 50 ms cap so stall deadlines still fire promptly */
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_mutex_lock(&s->mu);
        if (!sched_is_stopped(s) && !s->excl_job && s->n_waiting == 0) {
            (void)pthread_cond_timedwait(&s->wake_cv, &s->mu, &ts);
        }
        pthread_mutex_unlock(&s->mu);
        return;
    }

    int bc = batch_class_idx(n_dec);
    int cur_k = s->spec_k_class[bc];
    if (cur_k == 0 && all_pld_eligible && (s->spec_steps_class[bc] % 32u) == 0u) {
        cur_k = 3; /* Periodic re-probe */
    }
    if (cur_k > TRIPI_SCHED_MAX_VERIFY_ROW - 1) cur_k = TRIPI_SCHED_MAX_VERIFY_ROW - 1;

    /* Try batch-aware PLD speculative verification when beneficial */
    bool used_spec = false;
    if (all_pld_eligible && cur_k > 0) {
        int32_t draft_toks[TRIPI_SCHED_MAX_BATCH][TRIPI_SCHED_MAX_VERIFY_ROW];
        int32_t m_vers[TRIPI_SCHED_MAX_BATCH];
        int32_t any_draft = 0;
        int     tot_ver = 0;

        for (int b = 0; b < n_dec; b++) {
            TriPiSchedReq *r = s->active[idx_map[b]];
            draft_toks[b][0] = r->cur_tok;
            int kmax = min_i(cur_k, r->gp.max_new - r->n_gen - 1);
            if (r->opts.spec_max_draft_k > 0 && kmax > r->opts.spec_max_draft_k) {
                kmax = r->opts.spec_max_draft_k;
            }
            if (kmax > TRIPI_SCHED_MAX_VERIFY_ROW - 1) kmax = TRIPI_SCHED_MAX_VERIFY_ROW - 1;
            int nd = (kmax >= 2) ? batch_pld_propose_l1(r, kmax, &draft_toks[b][1]) : 0;
            m_vers[b] = 1 + nd;
            if (nd > 0) any_draft = 1;
            tot_ver += m_vers[b];
        }

        if (any_draft && tot_ver <= TRIPI_SCHED_MAX_FLAT_ROWS) {
            used_spec = true;
            double t0 = sched_mono_sec();
            int off = 0;
            for (int b = 0; b < n_dec; b++) {
                memcpy(s->flat_ids + off, draft_toks[b], (size_t)m_vers[b] * sizeof(int32_t));
                off += m_vers[b];
            }
            int rc = batch_snapshot_dispatch(s, n_dec, sids);
            if (rc == 0) rc = batch_forward_dispatch(s, n_dec, sids, pos0s, m_vers, s->flat_ids, 1, s->argmax_buf, NULL);
            if (rc != 0) {
                for (int b = 0; b < n_dec; b++) {
                    sched_finish_active_slot(s, idx_map[b], rc, "error");
                }
                sched_compact_active(s);
                return;
            }

            int32_t commit_rows[TRIPI_SCHED_MAX_BATCH];
            int total_committed = 0;
            off = 0;
            for (int b = 0; b < n_dec; b++) {
                TriPiSchedReq *r = s->active[idx_map[b]];
                int mv = m_vers[b];
                int n_acc = 0;
                int32_t bonus = s->argmax_buf[off];
                for (int j = 0; j < mv - 1; j++) {
                    if (s->argmax_buf[off + j] == draft_toks[b][j + 1]) {
                        n_acc++;
                        bonus = s->argmax_buf[off + j + 1];
                    } else {
                        bonus = s->argmax_buf[off + j];
                        break;
                    }
                }
                r->passes++;
                r->drafted      += (mv - 1);
                r->accepted     += n_acc;
                r->pld_accepted += n_acc;

                /* Row 0 (cur_tok) is already fed into KV/GDN at pos0; each accepted draft j
                 * occupies row 1+j at pos0+1+j. Bonus becomes next step's cur_tok at pos0+1+n_acc. */
                int rows_in_kv = 1;
                int emitted = 0;
                bool stopped = false;
                for (int j = 0; j < n_acc && !stopped; j++) {
                    rows_in_kv++;
                    emitted++;
                    r->pos = pos0s[b] + rows_in_kv;
                    if (!req_record_token(s, r, draft_toks[b][j + 1], &stopped)) stopped = true;
                }
                if (!stopped) {
                    emitted++;
                    r->pos = pos0s[b] + rows_in_kv;
                    if (!req_record_token(s, r, bonus, &stopped)) stopped = true;
                    else if (!stopped) r->cur_tok = bonus;
                }
                commit_rows[b] = max_i(1, min_i(rows_in_kv, mv));
                total_committed += emitted;
                if (stopped) {
                    sched_finish_active_slot(s, idx_map[b], 0, "stop");
                }
                off += mv;
            }
            (void)batch_commit_dispatch(s, n_dec, sids, pos0s, commit_rows, m_vers);

            double dt_ms = (sched_mono_sec() - t0) * 1e3;
            double ms_per_tok = dt_ms / (double)max_i(1, total_committed);
            s->ewma_spec_ms[bc] = (s->ewma_spec_ms[bc] > 0.0)
                                ? (0.8 * s->ewma_spec_ms[bc] + 0.2 * ms_per_tok) : ms_per_tok;
            s->spec_steps_class[bc]++;
            if (s->ewma_plain_ms[bc] > 0.0 && s->ewma_spec_ms[bc] > s->ewma_plain_ms[bc] * 1.05) {
                s->spec_k_class[bc] = max_i(0, cur_k - 1);
            } else if (total_committed > n_dec) {
                s->spec_k_class[bc] = min_i(6, cur_k + 1);
            }
            pthread_mutex_lock(&s->mu);
            s->stats.spec_k_current  = s->spec_k_class[bc];
            s->stats.batched_steps++;
            s->stats.batched_tokens += (uint64_t)total_committed;
            pthread_mutex_unlock(&s->mu);
            sched_compact_active(s);
        }
    }

    if (!used_spec) {
        double t0 = sched_mono_sec();
        for (int b = 0; b < n_dec; b++) {
            TriPiSchedReq *r = s->active[idx_map[b]];
            lens[b] = 1;
            s->flat_ids[b] = r->cur_tok;
        }
        int rc = 0;
        if (dec_sampled) {
            rc = batch_forward_dispatch(s, n_dec, sids, pos0s, lens, s->flat_ids, 0, NULL, s->h_batch_buf);
        } else {
            rc = batch_forward_dispatch(s, n_dec, sids, pos0s, lens, s->flat_ids, 0, s->argmax_buf, NULL);
        }
        if (rc != 0) {
            for (int b = 0; b < n_dec; b++) {
                sched_finish_active_slot(s, idx_map[b], rc, "error");
            }
            sched_compact_active(s);
            return;
        }
        int32_t dec_samp_ids[TRIPI_SCHED_MAX_BATCH];
        if (dec_sampled) {
            TriPiSchedReq *dec_reqs[TRIPI_SCHED_MAX_BATCH];
            for (int b = 0; b < n_dec; b++) dec_reqs[b] = s->active[idx_map[b]];
            sched_sample_batch_from_h(s, n_dec, dec_reqs, s->h_batch_buf, dec_samp_ids);
        }
        for (int b = 0; b < n_dec; b++) {
            TriPiSchedReq *r = s->active[idx_map[b]];
            r->pos++;
            r->passes++;
            int32_t next_tok = dec_sampled ? dec_samp_ids[b] : s->argmax_buf[b];
            bool stop = false;
            if (next_tok < 0) {
                sched_finish_active_slot(s, idx_map[b], -1, "error");
            } else if (!req_record_token(s, r, next_tok, &stop) || stop) {
                sched_finish_active_slot(s, idx_map[b], 0, "stop");
            } else {
                r->cur_tok = next_tok;
            }
        }
        double dt_ms = (sched_mono_sec() - t0) * 1e3;
        if (any_pld_bypassed && tripi_head_select_engine_record_fallback_cost) {
            tripi_head_select_engine_record_fallback_cost(s->eng, (uint64_t)n_dec, dt_ms);
        }
        double ms_per_tok = dt_ms / (double)max_i(1, n_dec);
        s->ewma_plain_ms[bc] = (s->ewma_plain_ms[bc] > 0.0)
                             ? (0.8 * s->ewma_plain_ms[bc] + 0.2 * ms_per_tok) : ms_per_tok;
        s->spec_steps_class[bc]++;
        sched_adaptive_observe(s, bc, n_dec); /* W9.2: mean-B EWMA + sample count + cap re-evaluation */
        pthread_mutex_lock(&s->mu);
        s->stats.spec_k_current  = s->spec_k_class[bc];
        s->stats.batched_steps++;
        s->stats.batched_tokens += (uint64_t)n_dec;
        sched_adaptive_publish_locked(s);
        pthread_mutex_unlock(&s->mu);
        sched_compact_active(s);
    }
}

static void sched_admit_pixellm_ex_locked(TriPiScheduler *s,
                                          TriPiSchedReq **out_expired,
                                          int max_expired,
                                          int *io_n_expired) {
    int cap_b = sched_backend_max_batch(&s->info);
    int max_b = min_i(max_i(1, s->cfg.max_batch), cap_b);
    while (s->n_active < max_b && s->wait_head) {
        TriPiSchedReq *r = sched_q_select_next(
            s, SCHED_SEL_PIXELLM, /*need_slot=*/false,
            /*reject_single_when_idle=*/false,
            NULL, NULL, out_expired, max_expired, io_n_expired);
        if (!r) break;
        s->active[s->n_active++] = r;
    }
    s->stats.active_requests = s->n_active;
    s->stats.queued_requests = s->n_waiting;
    if (s->n_active > s->stats.max_observed_batch) s->stats.max_observed_batch = s->n_active;
}

static inline __attribute__((unused)) void sched_admit_pixellm_locked(TriPiScheduler *s) {
    sched_admit_pixellm_ex_locked(s, NULL, 0, NULL);
}

static void sched_step_pixellm_batch(TriPiScheduler *s) {
    TriPiPixelModel *pm = tripi_engine_pixel_model(s->eng);
    if (!pm) return;

    TriPiSchedReq      *run_reqs[TRIPI_SCHED_MAX_CAP_BATCH];
    int                 run_idx[TRIPI_SCHED_MAX_CAP_BATCH];
    TriPiPixelState    *run_states[TRIPI_SCHED_MAX_CAP_BATCH];
    TriPiPixelGenParams run_params[TRIPI_SCHED_MAX_CAP_BATCH];
    int                 out_ids[TRIPI_SCHED_MAX_CAP_BATCH];
    int                 fin257_idx[TRIPI_SCHED_MAX_CAP_BATCH];
    int                 fin257_rc[TRIPI_SCHED_MAX_CAP_BATCH];
    const char         *fin257_reason[TRIPI_SCHED_MAX_CAP_BATCH];
    int n_run = 0;
    int n_257_progressed = 0;
    int n_fin257 = 0;

    for (int i = 0; i < s->n_active; i++) {
        TriPiSchedReq *r = s->active[i];
        if (!r) continue;
        pthread_mutex_lock(&r->mu);
        bool dead = r->client_closed || r->cancelled;
        bool paused = r->paused;
        pthread_mutex_unlock(&r->mu);
        if (dead) {
            sched_finish_active_slot(s, i, 0,
                r->stats.finish_reason[0] ? r->stats.finish_reason : "cancelled");
            continue;
        }
        if (!r->pixel_state) {
            r->t_pf_start = sched_mono_sec();
            r->pixel_state = tripi_pixel_state_create(pm);
            if (!r->pixel_state) {
                sched_finish_active_slot(s, i, -1, "error");
                continue;
            }
            uint8_t pbytes[TRIPI_PIXEL_DEFAULT_MAX_BYTES];
            if (r->n_prompt < 0 || r->n_prompt >= s->info.tmax ||
                r->n_prompt > (int)sizeof(pbytes)) {
                sched_finish_active_slot(s, i, -2, "error");
                continue;
            }
            bool bad_id = false;
            for (int k = 0; k < r->n_prompt; k++) {
                if (r->prompt_ids[k] < 0 || r->prompt_ids[k] > 255) { bad_id = true; break; }
                pbytes[k] = (uint8_t)r->prompt_ids[k];
            }
            if (bad_id || tripi_pixel_prefill(pm, r->pixel_state, pbytes, (size_t)r->n_prompt) != 0) {
                sched_finish_active_slot(s, i, -1, "error");
                continue;
            }
            r->pf_done    = r->n_prompt;
            r->pos        = r->n_prompt;
            r->t_pf_end   = sched_mono_sec();
            r->t_last_tok = r->t_pf_end;
        }
        if (paused) continue;

        /* E3: Check whether this PixelLM request requires native 257-way logits transforms */
        TriPiHeadSelectDecision pdec;
        TriPiHeadRoute proute = sched_decide_head(s, TRIPI_HEAD_PHASE_STEP,
                                                  &r->gp, &r->opts, true, &pdec);
        if (proute == TRIPI_HEAD_ROUTE_REJECT) {
            if (s->eng && tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(s->eng, pdec.error_msg);
            }
            sched_finish_active_slot(s, i, TRIPI_OPS_ERR_UNSUPPORTED, "error");
            continue;
        }
        if (proute == TRIPI_HEAD_ROUTE_FULL_LOGITS && pdec.use_native_257) {
            int cur_len = r->pos;
            int ustate = 0;
            if (tripi_pixel_state_query_257) {
                (void)tripi_pixel_state_query_257(r->pixel_state, &cur_len, &ustate);
            }
            if (cur_len >= s->info.tmax) {
                sched_finish_active_slot(s, i, 0, "length");
                continue;
            }
            float px_logits[TRIPI_PIXEL_VOCAB_SIZE];
            int lrc = tripi_pixel_extract_logits_257
                    ? tripi_pixel_extract_logits_257(pm, r->pixel_state, true, px_logits, &ustate)
                    : TRIPI_OPS_ERR_UNSUPPORTED;
            if (lrc != 0) {
                sched_finish_active_slot(s, i, lrc, "error");
                continue;
            }
            bool applied_rep = false;
            bool need_apply = tripi_head_opts_need_pre_rank_apply
                            ? tripi_head_opts_need_pre_rank_apply(&r->gp, &r->opts, NULL)
                            : false;
            if (need_apply && tripi_head_apply_pre_rank_transforms) {
                if (tripi_head_apply_pre_rank_transforms(px_logits, TRIPI_PIXEL_VOCAB_SIZE,
                                                         &r->gp, &r->opts, r->gen_ids, r->n_gen,
                                                         NULL, NULL, &applied_rep) != 0) {
                    sched_finish_active_slot(s, i, -1, "error");
                    continue;
                }
                if (tripi_pixel_apply_utf8_mask_257) {
                    tripi_pixel_apply_utf8_mask_257(px_logits, ustate);
                }
            }
            TriPiGenParams eff_gp = r->gp;
            if (applied_rep) eff_gp.repeat_penalty = 1.0f;
            int32_t cid = tripi_engine_sample(px_logits, TRIPI_PIXEL_VOCAB_SIZE,
                                              &eff_gp, &r->rng_state, r->gen_ids, r->n_gen);
            r->passes++;
            n_257_progressed++;
            if (cid == TRIPI_PIXEL_EOS_ID) {
                fin257_idx[n_fin257]    = i;
                fin257_rc[n_fin257]     = 0;
                fin257_reason[n_fin257] = "stop";
                n_fin257++;
                continue;
            }
            if (cid < 0 || cid > 255 || !tripi_pixel_advance_byte_257 ||
                tripi_pixel_advance_byte_257(pm, r->pixel_state, (uint8_t)cid, NULL, NULL) != 0) {
                fin257_idx[n_fin257]    = i;
                fin257_rc[n_fin257]     = -1;
                fin257_reason[n_fin257] = "error";
                n_fin257++;
                continue;
            }
            bool stop = false;
            bool ok = req_record_token(s, r, cid, &stop);
            r->pos++;
            if (!ok || stop) {
                fin257_idx[n_fin257]    = i;
                fin257_rc[n_fin257]     = ok ? 0 : -1;
                fin257_reason[n_fin257] = r->stats.finish_reason[0]
                                        ? r->stats.finish_reason
                                        : (ok ? "length" : "error");
                n_fin257++;
            }
            continue;
        }

        TriPiPixelGenParams pp;
        tripi_pixel_gen_params_default(&pp);
        pp.max_new_bytes = r->gp.max_new;
        pp.temperature   = r->gp.temperature;
        pp.top_k         = (r->gp.temperature <= 1e-6f) ? 0 : r->gp.top_k;
        if (r->gp.top_p > 0.0f && r->gp.top_p <= 1.0f) pp.top_p = r->gp.top_p;
        pp.seed          = r->rng_state;
        pp.use_pld       = 0;

        run_reqs[n_run]   = r;
        run_idx[n_run]    = i;
        run_states[n_run] = r->pixel_state;
        run_params[n_run] = pp;
        n_run++;
    }

    if (n_run == 0) {
        if (n_257_progressed > 0) {
            pthread_mutex_lock(&s->mu);
            s->stats.batched_steps++;
            s->stats.batched_tokens += (uint64_t)n_257_progressed;
            pthread_mutex_unlock(&s->mu);
        }
        for (int k = 0; k < n_fin257; k++) {
            sched_finish_active_slot(s, fin257_idx[k], fin257_rc[k], fin257_reason[k]);
        }
        sched_compact_active(s);
        if (n_257_progressed == 0) usleep(1000);
        return;
    }

    int rc = tripi_pixel_step_batch(pm, run_states, run_params, n_run, out_ids);
    if (rc != 0) {
        if (n_257_progressed > 0) {
            pthread_mutex_lock(&s->mu);
            s->stats.batched_steps++;
            s->stats.batched_tokens += (uint64_t)n_257_progressed;
            pthread_mutex_unlock(&s->mu);
        }
        for (int k = 0; k < n_fin257; k++) {
            sched_finish_active_slot(s, fin257_idx[k], fin257_rc[k], fin257_reason[k]);
        }
        for (int i = 0; i < n_run; i++) {
            sched_finish_active_slot(s, run_idx[i], -1, "error");
        }
        sched_compact_active(s);
        return;
    }

    /* Publish batch step counters BEFORE waking any completing requests via req_finish()
     * so callers inspecting tripi_scheduler_stats() right after wait_done see exact totals. */
    pthread_mutex_lock(&s->mu);
    s->stats.batched_steps++;
    s->stats.batched_tokens += (uint64_t)(n_run + n_257_progressed);
    pthread_mutex_unlock(&s->mu);

    for (int k = 0; k < n_fin257; k++) {
        sched_finish_active_slot(s, fin257_idx[k], fin257_rc[k], fin257_reason[k]);
    }

    for (int i = 0; i < n_run; i++) {
        TriPiSchedReq *r = run_reqs[i];
        int cid = out_ids[i];
        r->passes++;
        if (cid == TRIPI_PIXEL_EOS_ID) {
            sched_finish_active_slot(s, run_idx[i], 0, "stop");
            continue;
        }
        if (cid < 0 || cid > 255) {
            sched_finish_active_slot(s, run_idx[i], -1, "error");
            continue;
        }
        bool stop = false;
        bool ok = req_record_token(s, r, (int32_t)cid, &stop);
        r->pos++;
        if (!ok || stop) {
            sched_finish_active_slot(s, run_idx[i], ok ? 0 : -1,
                r->stats.finish_reason[0] ? r->stats.finish_reason : (ok ? "length" : "error"));
        }
    }

    sched_compact_active(s);
}

/* ============================================================================
 * Independent Monotonic Queue-Expiry Timer Thread (CLOCK_MONOTONIC)
 *
 * Wakes on earliest queued deadline EVEN WHILE scheduler_main is blocked in a
 * long engine prefill/decode call. Detaches expired waiting requests (including
 * non-head entries) under s->mu, then finishes them with TRIPI_FINISH_TIMEOUT
 * and discards disk prefetches strictly OUTSIDE s->mu.
 * ============================================================================ */
static void *sched_expiry_timer_main(void *arg) {
    TriPiScheduler *s = (TriPiScheduler *)arg;
    TriPiSchedReq *expired[TRIPI_SCHED_MAX_QUEUED_CAP];

    for (;;) {
        int n_exp = 0;
        pthread_mutex_lock(&s->mu);
        for (;;) {
            if (sched_is_stopped(s)) {
                pthread_mutex_unlock(&s->mu);
                return NULL;
            }
            uint64_t now_ns = sched_mono_ns();
            (void)sched_q_sweep_expired_locked(s, now_ns, expired,
                                               TRIPI_SCHED_MAX_QUEUED_CAP, &n_exp);
            if (n_exp > 0) {
                pthread_cond_broadcast(&s->wake_cv);
                break;
            }
            if (!s->has_earliest_deadline) {
                pthread_cond_wait(&s->timer_cv, &s->mu);
            } else {
                struct timespec ts = sched_ns_to_timespec(s->earliest_deadline_ns);
                (void)pthread_cond_timedwait(&s->timer_cv, &s->mu, &ts);
            }
        }
        pthread_mutex_unlock(&s->mu);

        for (int i = 0; i < n_exp; i++) {
            req_finish_ex(s, expired[i], -ETIMEDOUT, TRIPI_FINISH_TIMEOUT, "timeout", false);
        }
    }
}

/* ============================================================================
 * Single-Owner Scheduler Main Loop
 * ============================================================================ */

/* Phase 3A-3: Default to unpinned (-1, OS scheduler across available cores) so
 * concurrent models do not pile onto cpu0. Explicit opt-in via TRIPI_SCHED_PIN_CPU:
 *   - unset / empty / "-1" / "off" / "none": unpinned (default)
 *   - "v4" / "v2" / "auto" / "caller": tripi_runtime_pin_caller(rt)
 *   - non-negative integer N: pin scheduler thread to explicit CPU N */
static void sched_apply_optional_thread_pin(TriPiScheduler *s) {
    const char *e = getenv("TRIPI_SCHED_PIN_CPU");
    if (!e || !e[0]) return;
    if (strcmp(e, "-1") == 0 || strcmp(e, "off") == 0 || strcmp(e, "none") == 0) return;
    if (strcmp(e, "v4") == 0 || strcmp(e, "v2") == 0 || strcmp(e, "auto") == 0 || strcmp(e, "caller") == 0) {
        tripi_runtime_pin_caller((s && s->eng) ? tripi_engine_v4_runtime(s->eng) : NULL);
        return;
    }
    char *ep = NULL;
    long cpu = strtol(e, &ep, 10);
    if (ep && *ep == '\0' && cpu >= 0 && cpu < CPU_SETSIZE) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET((int)cpu, &cs);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
}

static void *scheduler_main(void *arg) {
    TriPiScheduler *s = (TriPiScheduler *)arg;
    /* Bind engine's R1 thread-local backend contexts on the scheduler worker thread
     * before any direct backend_slot_* / disk checkpoint calls. */
    if (s->eng) {
        (void)tripi_engine_bind_context(s->eng);
    }
    /* Leave scheduler thread unpinned by default so concurrent models spread across cores. */
    sched_apply_optional_thread_pin(s);

    TriPiSchedReq *expired[TRIPI_SCHED_MAX_QUEUED_CAP];
    for (;;) {
        TriPiSchedReq *single_req = NULL;
        ExclusiveJob  *excl = NULL;
        int n_exp = 0;

        pthread_mutex_lock(&s->mu);
        if (!sched_is_stopped(s) && s->n_active == 0 && s->n_waiting == 0 && !s->excl_job &&
            sched_has_idle_slots_to_release_locked(s)) {
            pthread_mutex_unlock(&s->mu);
            sched_release_idle_slots(s);
            continue;
        }
        while (!sched_is_stopped(s) && s->n_active == 0 && s->n_waiting == 0 && !s->excl_job) {
            pthread_cond_wait(&s->wake_cv, &s->mu);
        }
        if (sched_is_stopped(s)) {
            /* Detach and claim all remaining queued & active requests via centralized helpers */
            TriPiSchedReq *to_shutdown[TRIPI_SCHED_MAX_QUEUED_CAP + TRIPI_SCHED_MAX_CAP_BATCH];
            int n_sd = 0;
            while (s->wait_head && n_sd < (int)(sizeof(to_shutdown) / sizeof(to_shutdown[0]))) {
                TriPiSchedReq *r = s->wait_head;
                sched_q_detach(s, r);
                if (!r->terminal_claimed) {
                    r->terminal_claimed = true;
                    r->q_state          = REQ_STATE_FINISHED;
                    to_shutdown[n_sd++] = r;
                }
            }
            if (s->excl_job) {
                s->excl_job->rc   = -ECANCELED;
                s->excl_job->done = true;
                s->excl_job       = NULL;
                pthread_cond_broadcast(&s->excl_cv);
            }
            for (int i = 0; i < s->n_active; i++) {
                if (s->active[i]) {
                    TriPiSchedReq *r = s->active[i];
                    s->active[i] = NULL;
                    sched_q_mark_finished_locked(s, r);
                    if (n_sd < (int)(sizeof(to_shutdown) / sizeof(to_shutdown[0]))) {
                        to_shutdown[n_sd++] = r;
                    }
                }
            }
            s->n_active = 0;
            s->stats.active_requests = 0;
            pthread_mutex_unlock(&s->mu);
            for (int i = 0; i < n_sd; i++) {
                req_finish_ex(s, to_shutdown[i], -ECANCELED, TRIPI_FINISH_SHUTDOWN, "shutdown", false);
            }
            break;
        }

        /* Service exclusive barrier (e.g., Mali-G720 vision encode) between steps */
        if (s->excl_job) {
            excl = s->excl_job;
            excl->started = true;
            s->excl_job = NULL;
            pthread_mutex_unlock(&s->mu);
            excl->rc = excl->fn ? excl->fn(excl->ctx) : 0;
            pthread_mutex_lock(&s->mu);
            excl->done = true;
            pthread_cond_broadcast(&s->excl_cv);
            pthread_mutex_unlock(&s->mu);
            continue;
        }

        /* Sweep any expired queued requests BEFORE admission or coalescing */
        (void)sched_q_sweep_expired_locked(s, sched_mono_ns(), expired,
                                           TRIPI_SCHED_MAX_QUEUED_CAP, &n_exp);
        if (n_exp > 0 && s->n_active == 0 && s->n_waiting == 0) {
            pthread_mutex_unlock(&s->mu);
            for (int i = 0; i < n_exp; i++) {
                req_finish_ex(s, expired[i], -ETIMEDOUT, TRIPI_FINISH_TIMEOUT, "timeout", false);
            }
            continue;
        }

        /* Optional micro-coalescing ONLY when explicitly configured (>0) and batch starting */
        if (s->n_active == 0 && s->n_waiting == 1 && s->cfg.coalesce_us > 0 && s->info.can_batch) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            ts.tv_sec  += (time_t)(s->cfg.coalesce_us / 1000000);
            ts.tv_nsec += (long)(s->cfg.coalesce_us % 1000000) * 1000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
            while (!sched_is_stopped(s) && s->n_waiting == 1 && !s->excl_job) {
                if (pthread_cond_timedwait(&s->wake_cv, &s->mu, &ts) == ETIMEDOUT) break;
            }
            (void)sched_q_sweep_expired_locked(s, sched_mono_ns(), expired,
                                               TRIPI_SCHED_MAX_QUEUED_CAP, &n_exp);
        }

        if (s->info.family == TRIPI_FAMILY_PIXELLM) {
            if (s->n_active == 0 && s->n_waiting == 1 && !s->cfg.force_batch_path) {
                single_req = sched_q_select_next(
                    s, SCHED_SEL_PIXELLM, false, false,
                    NULL, NULL, expired, TRIPI_SCHED_MAX_QUEUED_CAP, &n_exp);
                if (single_req) {
                    s->single_active = single_req;
                    s->stats.active_requests = 1;
                    s->stats.queued_requests = s->n_waiting;
                    if (1 > s->stats.max_observed_batch) s->stats.max_observed_batch = 1;
                }
                pthread_mutex_unlock(&s->mu);
                for (int i = 0; i < n_exp; i++) {
                    req_finish_ex(s, expired[i], -ETIMEDOUT, TRIPI_FINISH_TIMEOUT, "timeout", false);
                }
                if (single_req) (void)run_single_stream_request(s, single_req);
                continue;
            }
            sched_admit_pixellm_ex_locked(s, expired, TRIPI_SCHED_MAX_QUEUED_CAP, &n_exp);
            pthread_mutex_unlock(&s->mu);
            for (int i = 0; i < n_exp; i++) {
                req_finish_ex(s, expired[i], -ETIMEDOUT, TRIPI_FINISH_TIMEOUT, "timeout", false);
            }
            if (s->n_active > 0) {
                sched_step_pixellm_batch(s);
            }
            continue;
        }

        if (s->n_active == 0 && s->wait_head) {
            TriPiSchedReq *peek = sched_q_peek_winner_locked(s, NULL);
            if (peek && req_wants_single_stream(s, peek, s->n_waiting - 1)) {
                single_req = sched_q_select_next(
                    s, SCHED_SEL_ANY, false, false,
                    NULL, NULL, expired, TRIPI_SCHED_MAX_QUEUED_CAP, &n_exp);
                if (single_req) {
                    s->single_active = single_req;
                    s->stats.active_requests = 1;
                    s->stats.queued_requests = s->n_waiting;
                    if (1 > s->stats.max_observed_batch) s->stats.max_observed_batch = 1;
                }
                pthread_mutex_unlock(&s->mu);
                for (int i = 0; i < n_exp; i++) {
                    req_finish_ex(s, expired[i], -ETIMEDOUT, TRIPI_FINISH_TIMEOUT, "timeout", false);
                }
                if (single_req) (void)run_single_stream_request(s, single_req);
                continue;
            }
        }

        TriPiSchedReq *scale_failed = NULL;
        sched_admit_batch_ex_locked(s, expired, TRIPI_SCHED_MAX_QUEUED_CAP, &n_exp, &scale_failed);
        pthread_mutex_unlock(&s->mu);
        for (int i = 0; i < n_exp; i++) {
            req_finish_ex(s, expired[i], -ETIMEDOUT, TRIPI_FINISH_TIMEOUT, "timeout", false);
        }
        if (scale_failed) {
            scale_failed->stats.finish_reason[0] = '\0';
            snprintf(scale_failed->stats.finish_reason, sizeof(scale_failed->stats.finish_reason), "error");
            req_finish_ex(s, scale_failed, -EINVAL, TRIPI_FINISH_ERROR, "error", false);
        }

        if (s->n_active > 0) {
            sched_step_active_batch(s);
        }
    }
    return NULL;
}

/* ============================================================================
 * Public Lifecycle & Submission API
 * ============================================================================ */
TriPiScheduler *tripi_scheduler_create(TriPiEngine *eng, const TriPiSchedulerConfig *cfg_opt) {
    if (!eng) return NULL;
    if (cfg_opt && tripi_scheduler_config_validate(cfg_opt, NULL, 0) != 0) {
        return NULL;
    }
    TriPiScheduler *s = (TriPiScheduler *)calloc(1, sizeof(TriPiScheduler));
    if (!s) return NULL;
    s->eng = eng;
    s->active_lora_scale_mult = 1.0f;
    s->lora_scale_synced      = false;
    tripi_engine_info(eng, &s->info);
    if (cfg_opt) s->cfg = *cfg_opt;
    else         tripi_scheduler_config_default(&s->cfg);

    int cap_b = sched_backend_max_batch(&s->info);
    if (s->cfg.max_batch <= 0) s->cfg.max_batch = s->info.can_batch ? 4 : (s->info.family == TRIPI_FAMILY_PIXELLM ? cap_b : 1);
    if (s->cfg.max_batch > cap_b) s->cfg.max_batch = cap_b;
    if (s->cfg.max_total_slots <= 0 || s->cfg.max_total_slots > TRIPI_SCHED_MAX_SLOTS) {
        s->cfg.max_total_slots = s->info.can_batch ? TRIPI_SCHED_MAX_SLOTS : 1;
    }
    if (!s->info.can_batch && s->info.family != TRIPI_FAMILY_PIXELLM) {
        s->cfg.max_batch        = 1;
        s->cfg.max_total_slots  = 1;
        s->cfg.max_prefix_slots = 0;
    } else if (s->info.family == TRIPI_FAMILY_PIXELLM) {
        if (s->cfg.max_batch <= 1) s->cfg.max_batch = cap_b;
        s->cfg.max_prefix_slots = 0;
    }
    if (s->cfg.sse_high_water_bytes == 0) s->cfg.sse_high_water_bytes = 64u * 1024u;
    if (s->cfg.sse_hard_water_bytes < s->cfg.sse_high_water_bytes) {
        s->cfg.sse_hard_water_bytes = s->cfg.sse_high_water_bytes * 4u;
    }
    if (s->cfg.sse_stall_deadline_ms <= 0) s->cfg.sse_stall_deadline_ms = 5000;
    s->starvation_limit = TRIPI_SCHED_STARVATION_MAX_TURNS;

    if (s->cfg.checkpoint_dir && s->cfg.checkpoint_dir[0]) {
        struct stat st;
        bool dir_ok = false;
        if (mkdir(s->cfg.checkpoint_dir, 0700) == 0) {
            dir_ok = true;
        } else if (errno == EEXIST && stat(s->cfg.checkpoint_dir, &st) == 0 && S_ISDIR(st.st_mode)) {
            (void)chmod(s->cfg.checkpoint_dir, 0700);
            dir_ok = true;
        }
        if (dir_ok) {
            snprintf(s->checkpoint_dir, sizeof(s->checkpoint_dir), "%s", s->cfg.checkpoint_dir);
        }
    }

    for (int i = 0; i < 4; i++) s->spec_k_class[i] = 3;
    atomic_init(&s->stop, false);
    atomic_init(&s->waiting_batch_atomic, 0);
    atomic_init(&s->eff_batch_atomic, 1);

    s->mixed_pf_chunk = 128;
    const char *mpf_env = getenv("TRIPI_SCHED_MIXED_PF_CHUNK");
    if (mpf_env && mpf_env[0]) {
        int v = atoi(mpf_env);
        if (v >= 16 && v < TRIPI_SCHED_MAX_FLAT_ROWS) s->mixed_pf_chunk = v;
    }

    /* W9.2: adaptive batch size is opt-in (TRIPI_SCHED_ADAPTIVE_B=1) and off by default: it has not
     * been measured on hardware yet. Read once; without batching there is nothing to adapt. */
    s->adaptive_class = -1;
    s->adaptive_cand  = -1;
    s->stats.adaptive_b_class = -1;
    if (s->info.can_batch) {
        const char *ab_env = getenv("TRIPI_SCHED_ADAPTIVE_B");
        s->adaptive_b_enabled = (ab_env != NULL && strcmp(ab_env, "1") == 0);
    }
    s->stats.adaptive_b_enabled = s->adaptive_b_enabled ? 1 : 0;

    s->flat_ids      = (int32_t *)malloc(TRIPI_SCHED_MAX_FLAT_ROWS * sizeof(int32_t));
    s->argmax_buf    = (int32_t *)malloc(TRIPI_SCHED_MAX_FLAT_ROWS * sizeof(int32_t));
    s->h_batch_buf   = (float   *)malloc((size_t)TRIPI_SCHED_MAX_BATCH * (size_t)s->info.H * sizeof(float));
    s->h_greedy_buf  = (float   *)malloc((size_t)TRIPI_SCHED_MAX_BATCH * (size_t)s->info.H * sizeof(float));
    s->h_sampled_buf = (float   *)malloc((size_t)TRIPI_SCHED_MAX_BATCH * (size_t)s->info.H * sizeof(float));
    s->logits_buf    = (float   *)malloc((size_t)s->info.vocab * sizeof(float));
    if (!s->flat_ids || !s->argmax_buf || !s->h_batch_buf || !s->h_greedy_buf || !s->h_sampled_buf || !s->logits_buf) {
        free(s->flat_ids); free(s->argmax_buf); free(s->h_batch_buf); free(s->h_greedy_buf); free(s->h_sampled_buf); free(s->logits_buf);
        free(s);
        return NULL;
    }

    pthread_mutex_init(&s->mu, NULL);
    sched_cond_init_monotonic(&s->wake_cv);
    pthread_cond_init(&s->excl_cv, NULL);
    sched_cond_init_monotonic(&s->timer_cv);
    s->timer_cv_init = true;

    pthread_mutex_lock(&s->mu);
    (void)sched_compute_effective_B_locked(s);
    s->stats.max_queued_cap            = sched_effective_max_queued(s);
    s->stats.max_queued_per_tenant_cap = sched_effective_max_queued_per_tenant(s);
    s->stats.queue_timeout_policy_ms   = s->cfg.queue_timeout_ms;
    pthread_mutex_unlock(&s->mu);

    if (s->checkpoint_dir[0]) {
        (void)sched_disk_worker_start(s);
    }

    /* R7: Opt-in cross-process longest-prefix index (default OFF unless TRIPI_PREFIX_INDEX_DIR
     * is set or tripi_scheduler_attach_prefix_index() is called). Keeps --checkpoint-dir intact. */
    {
        const char *px_env = getenv("TRIPI_PREFIX_INDEX_DIR");
        if (px_env && px_env[0] && tripi_prefix_index_config_default && tripi_prefix_index_open) {
            TriPiPrefixIndexConfig pxcfg;
            tripi_prefix_index_config_default(&pxcfg);
            pxcfg.dir               = px_env;
            pxcfg.min_prefix_tokens = 16;
            pxcfg.min_tail_tokens   = 1;
            s->prefix_idx = tripi_prefix_index_open(&pxcfg);
            if (s->prefix_idx) {
                snprintf(s->prefix_index_dir, sizeof(s->prefix_index_dir), "%s", px_env);
            } else {
                fprintf(stderr,
                        "[tripi-sched] warning: failed to open TRIPI_PREFIX_INDEX_DIR '%s'; "
                        "cross-process prefix index disabled for this scheduler\n",
                        px_env);
            }
        }
    }

    /* Restore creator thread's original affinity BEFORE spawning timer & scheduler threads
     * so neither child thread inherits a 1-core cpu0 pin left by engine init! */
    tripi_runtime_restore_caller_affinity(s->eng ? tripi_engine_v4_runtime(s->eng) : NULL);

    if (pthread_create(&s->timer_thread, NULL, sched_expiry_timer_main, s) != 0) {
        if (s->prefix_idx && tripi_prefix_index_close) {
            tripi_prefix_index_close(s->prefix_idx);
            s->prefix_idx = NULL;
        }
        sched_disk_worker_destroy(s);
        pthread_cond_destroy(&s->timer_cv);
        s->timer_cv_init = false;
        pthread_cond_destroy(&s->excl_cv);
        pthread_cond_destroy(&s->wake_cv);
        pthread_mutex_destroy(&s->mu);
        free(s->flat_ids); free(s->argmax_buf); free(s->h_batch_buf); free(s->h_greedy_buf); free(s->h_sampled_buf); free(s->logits_buf);
        free(s);
        return NULL;
    }
    s->timer_thread_started = true;

    if (pthread_create(&s->thread, NULL, scheduler_main, s) != 0) {
        pthread_mutex_lock(&s->mu);
        atomic_store_explicit(&s->stop, true, memory_order_release);
        pthread_cond_broadcast(&s->timer_cv);
        pthread_mutex_unlock(&s->mu);
        pthread_join(s->timer_thread, NULL);
        s->timer_thread_started = false;
        if (s->prefix_idx && tripi_prefix_index_close) {
        tripi_prefix_index_close(s->prefix_idx);
        s->prefix_idx = NULL;
    }
    sched_disk_worker_destroy(s);
        pthread_cond_destroy(&s->timer_cv);
        s->timer_cv_init = false;
        pthread_cond_destroy(&s->excl_cv);
        pthread_cond_destroy(&s->wake_cv);
        pthread_mutex_destroy(&s->mu);
        free(s->flat_ids); free(s->argmax_buf); free(s->h_batch_buf); free(s->h_greedy_buf); free(s->h_sampled_buf); free(s->logits_buf);
        free(s);
        return NULL;
    }
    s->thread_started = true;
    /* Restore creator thread's original affinity so accept/recall/HTTP workers never inherit 1-core A720 pin */
    tripi_runtime_restore_caller_affinity(s->eng ? tripi_engine_v4_runtime(s->eng) : NULL);
    return s;
}

void tripi_scheduler_stop(TriPiScheduler *s) {
    if (!s) return;
    pthread_mutex_lock(&s->mu);
    atomic_store_explicit(&s->stop, true, memory_order_release);
    /* Mark all active requests cancelled so single-stream and batch waits wake immediately */
    if (s->single_active) {
        pthread_mutex_lock(&s->single_active->mu);
        s->single_active->cancelled = true;
        if (!s->single_active->cancel_reason[0]) {
            snprintf(s->single_active->cancel_reason, sizeof(s->single_active->cancel_reason), "shutdown");
        }
        pthread_cond_broadcast(&s->single_active->drain_cv);
        pthread_mutex_unlock(&s->single_active->mu);
        efd_signal(s->single_active->wake_efd);
    }
    for (int i = 0; i < s->n_active; i++) {
        if (s->active[i]) {
            pthread_mutex_lock(&s->active[i]->mu);
            s->active[i]->cancelled = true;
            if (!s->active[i]->cancel_reason[0]) {
                snprintf(s->active[i]->cancel_reason, sizeof(s->active[i]->cancel_reason), "shutdown");
            }
            pthread_cond_broadcast(&s->active[i]->drain_cv);
            pthread_mutex_unlock(&s->active[i]->mu);
            efd_signal(s->active[i]->wake_efd);
        }
    }
    pthread_cond_broadcast(&s->wake_cv);
    pthread_cond_broadcast(&s->excl_cv);
    if (s->timer_cv_init) pthread_cond_broadcast(&s->timer_cv);
    pthread_mutex_unlock(&s->mu);

    if (s->timer_thread_started) {
        pthread_join(s->timer_thread, NULL);
        s->timer_thread_started = false;
    }
    if (s->thread_started) {
        pthread_join(s->thread, NULL);
        s->thread_started = false;
    }
    /* Wait for any detached queued cancel or in-flight submit_ex() finishing outside s->mu */
    pthread_mutex_lock(&s->mu);
    while (s->in_flight_cancels > 0 || s->n_pending > 0) {
        pthread_cond_wait(&s->excl_cv, &s->mu);
    }
    pthread_mutex_unlock(&s->mu);

    sched_disk_worker_stop(s);
}

void tripi_scheduler_destroy(TriPiScheduler *s) {
    if (!s) return;
    tripi_scheduler_stop(s);
    if (s->prefix_idx && tripi_prefix_index_close) {
        tripi_prefix_index_close(s->prefix_idx);
        s->prefix_idx = NULL;
    }
    sched_disk_worker_destroy(s);
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        free(s->prefixes[i].tokens);
    }
    if (s->eng) {
        tripi_engine_free_family_slots(s->eng);
    }
    if (s->timer_cv_init) {
        pthread_cond_destroy(&s->timer_cv);
        s->timer_cv_init = false;
    }
    pthread_cond_destroy(&s->excl_cv);
    pthread_cond_destroy(&s->wake_cv);
    pthread_mutex_destroy(&s->mu);
    free(s->flat_ids);
    free(s->argmax_buf);
    free(s->h_batch_buf);
    free(s->h_greedy_buf);
    free(s->h_sampled_buf);
    free(s->logits_buf);
    free(s);
}

int tripi_scheduler_run_exclusive(TriPiScheduler *s, int (*fn)(void *ctx), void *ctx) {
    if (!s || !fn) return -EINVAL;
    ExclusiveJob job = { fn, ctx, 0, false, false };
    pthread_mutex_lock(&s->mu);
    while (!sched_is_stopped(s) && s->excl_job != NULL) {
        pthread_cond_wait(&s->excl_cv, &s->mu);
    }
    if (sched_is_stopped(s)) {
        pthread_mutex_unlock(&s->mu);
        return -ECANCELED;
    }
    s->excl_job = &job;
    pthread_cond_broadcast(&s->wake_cv);
    while ((!job.done && !sched_is_stopped(s)) || (job.started && !job.done)) {
        pthread_cond_wait(&s->excl_cv, &s->mu);
    }
    if (!job.started && s->excl_job == &job) {
        s->excl_job = NULL;
    }
    int rc = job.done ? job.rc : -ECANCELED;
    pthread_mutex_unlock(&s->mu);
    return rc;
}

static char *sched_dup_str(const char *s) {
    size_t len = strlen(s);
    char *cp = (char *)malloc(len + 1u);
    if (!cp) return NULL;
    memcpy(cp, s, len + 1u);
    return cp;
}

static bool sched_stop_already_present(const char *const *stops, int n_stops, const char *cand) {
    for (int i = 0; i < n_stops; i++) {
        if (stops[i] && strcmp(stops[i], cand) == 0) return true;
    }
    return false;
}

static int sched_resolve_submit_policy(
    const TriPiScheduler *s,
    const TriPiSchedSubmit *sub,
    char out_tenant[TRIPI_SCHED_TENANT_ID_MAX],
    TriPiSchedPriority *out_prio,
    uint32_t *out_eff_timeout_ms
) {
    out_tenant[0] = '\0';
    *out_prio = TRIPI_PRIO_NORMAL;
    *out_eff_timeout_ms = 0u;

    /* 1. Validate and resolve authenticated tenant_id across sub->tenant_id, prefix_id, and opts */
    const char *t_sub  = (sub->tenant_id && sub->tenant_id[0] != '\0') ? sub->tenant_id : NULL;
    size_t pid_tlen    = strnlen(sub->prefix_id.tenant_id, sizeof(sub->prefix_id.tenant_id));
    if (pid_tlen >= sizeof(sub->prefix_id.tenant_id)) return -1; /* unterminated */
    const char *t_pid  = (pid_tlen > 0u) ? sub->prefix_id.tenant_id : NULL;
    const char *t_opts = (sub->opts && sub->opts->tenant_id && sub->opts->tenant_id[0] != '\0')
                       ? sub->opts->tenant_id : NULL;

    if (t_sub && strlen(t_sub) >= TRIPI_SCHED_TENANT_ID_MAX) return -1;
    if (t_opts && strlen(t_opts) >= TRIPI_SCHED_TENANT_ID_MAX) return -1;

    const char *eff_t = NULL;
    if (t_sub) eff_t = t_sub;
    if (t_pid) {
        if (eff_t && strcmp(eff_t, t_pid) != 0) return -1;
        eff_t = t_pid;
    }
    if (t_opts) {
        if (eff_t && strcmp(eff_t, t_opts) != 0) return -1;
        eff_t = t_opts;
    }
    if (eff_t) {
        snprintf(out_tenant, TRIPI_SCHED_TENANT_ID_MAX, "%s", eff_t);
    }

    /* 2. Validate and resolve priority (BATCH=-1, NORMAL=0, INTERACTIVE=1) */
    if (sub->priority != TRIPI_PRIO_BATCH &&
        sub->priority != TRIPI_PRIO_NORMAL &&
        sub->priority != TRIPI_PRIO_INTERACTIVE) {
        return -1;
    }
    TriPiSchedPriority prio = sub->priority;
    if (sub->opts && sub->opts->priority != 0) {
        TriPiSchedPriority op = (sub->opts->priority > 0) ? TRIPI_PRIO_INTERACTIVE : TRIPI_PRIO_BATCH;
        if (prio == TRIPI_PRIO_NORMAL) {
            prio = op;
        } else if (prio != op) {
            return -1;
        }
    }
    *out_prio = prio;

    /* 3. Validate and resolve queue_timeout_ms (0 inherits policy; capped by server policy) */
    if (sub->queue_timeout_ms > (uint32_t)TRIPI_SCHED_MAX_QUEUE_TIMEOUT_MS) return -1;
    uint32_t req_to = sub->queue_timeout_ms;
    if (sub->opts && sub->opts->timeout_ms > 0ULL) {
        if (sub->opts->timeout_ms > (uint64_t)TRIPI_SCHED_MAX_QUEUE_TIMEOUT_MS) return -1;
        uint32_t oto = (uint32_t)sub->opts->timeout_ms;
        if (req_to == 0u) req_to = oto;
        else if (req_to != oto) return -1;
    }
    uint32_t pol_to = (s->cfg.queue_timeout_ms > 0) ? (uint32_t)s->cfg.queue_timeout_ms : 0u;
    uint32_t eff_to = 0u;
    if (req_to == 0u) {
        eff_to = pol_to;
    } else if (pol_to > 0u && req_to > pol_to) {
        eff_to = pol_to; /* Capped by server policy */
    } else {
        eff_to = req_to;
    }
    *out_eff_timeout_ms = eff_to;
    return 0;
}

TriPiSchedReq *tripi_scheduler_submit_ex(TriPiScheduler *s, const TriPiSchedSubmit *sub,
                                         TriPiSchedSubmitStatus *out_status) {
    if (out_status) *out_status = TRIPI_SCHED_ERR_INVALID;
    if (!s || !sub) return NULL;
    if (s->info.family == TRIPI_FAMILY_PIXELLM) {
        if (sub->n_prompt < 0 || (sub->n_prompt > 0 && !sub->prompt_ids)) return NULL;
    } else {
        if (!sub->prompt_ids || sub->n_prompt <= 0) return NULL;
    }
    if (sub->gp.n_stop_strings < 0 || (sub->gp.n_stop_strings > 0 && !sub->gp.stop_strings)) {
        return NULL;
    }
    if ((sub->mkkv_v2_len > 0u && !sub->mkkv_v2_blob) ||
        (sub->literal_hint_len > 0 && !sub->literal_hint_ids)) {
        return NULL;
    }
    if (sub->mkkv_attn_sculpt && sub->mkkv_attn_sculpt->enabled &&
        (!sub->mkkv_v2_blob || sub->mkkv_v2_len == 0u)) {
        return NULL;
    }
    /* T2B-1 hybrid-state continuation: fail closed on every malformed combination. */
    if ((sub->hybrid_state_len > 0u && !sub->hybrid_state_blob) ||
        (sub->hybrid_state_blob && sub->hybrid_state_len == 0u)) {
        return NULL;
    }
    if (sub->hybrid_state_blob) {
        if (sub->hybrid_state_n_pos <= 0 || sub->hybrid_state_n_pos >= sub->n_prompt) return NULL;
        if (sub->hybrid_state_family != 1 && sub->hybrid_state_family != 2) return NULL;
        if (sub->mkkv_v2_blob || sub->mkkv_v2_len > 0u ||
            sub->literal_hint_ids || sub->literal_hint_len > 0) return NULL;
        if (sub->prompt_embeds && sub->hybrid_state_family != 2) return NULL;
    }
    if (sub->opts) {
        if (tripi_req_opts_validate(sub->opts, s->info.vocab, NULL, 0) != 0) {
            return NULL;
        }
        if (sub->prefix_id.conversation_id[0] != '\0' &&
            sub->opts->conversation_id && sub->opts->conversation_id[0] != '\0' &&
            strcmp(sub->prefix_id.conversation_id, sub->opts->conversation_id) != 0) {
            return NULL;
        }
    }

    char eff_tenant[TRIPI_SCHED_TENANT_ID_MAX];
    TriPiSchedPriority eff_prio = TRIPI_PRIO_NORMAL;
    uint32_t eff_timeout_ms = 0u;
    if (sched_resolve_submit_policy(s, sub, eff_tenant, &eff_prio, &eff_timeout_ms) != 0) {
        return NULL;
    }

    /* E3: Reject unsupported family + parameter combinations BEFORE queuing/inference.
     * Guarded on s->eng != NULL so white-box unit tests without an engine (s->eng == NULL)
     * never touch engine-side capability helpers. */
    if (s->eng != NULL) {
        TriPiHeadSelectDecision pre_dec;
        TriPiHeadRoute pre_route = sched_decide_head(s, TRIPI_HEAD_PHASE_PREFILL,
                                                     &sub->gp, sub->opts, true, &pre_dec);
        if (pre_route == TRIPI_HEAD_ROUTE_REJECT) {
            if (tripi_head_select_engine_set_error) {
                tripi_head_select_engine_set_error(s->eng, pre_dec.error_msg);
            }
            fprintf(stderr, "%s\n", pre_dec.error_msg[0] ? pre_dec.error_msg : "tripi-sched: unsupported head/parameter combination");
            return NULL;
        }
    }

    /* Capture monotonic submit time & deadline before reserving pending slot */
    uint64_t now_ns = sched_mono_ns();
    bool has_deadline = (eff_timeout_ms > 0u);
    uint64_t deadline_ns = has_deadline ? (now_ns + (uint64_t)eff_timeout_ms * 1000000ULL) : 0ULL;

    /* Reserve a bounded pending admission slot BEFORE any heap allocation (bounds both
     * pre-publication allocations and published wait-queue entries under s->mu). */
    int tidx = -1;
    pthread_mutex_lock(&s->mu);
    TriPiSchedSubmitStatus res_st = sched_q_reserve_pending_locked(s, eff_tenant, &tidx);
    pthread_mutex_unlock(&s->mu);
    if (res_st != TRIPI_SCHED_OK) {
        if (out_status) *out_status = res_st;
        return NULL;
    }

    TriPiSchedReq *r = (TriPiSchedReq *)calloc(1, sizeof(TriPiSchedReq));
    if (!r) {
        pthread_mutex_lock(&s->mu);
        sched_q_unreserve_pending_locked(s, tidx);
        pthread_mutex_unlock(&s->mu);
        if (out_status) *out_status = TRIPI_SCHED_ERR_OOM;
        return NULL;
    }

    atomic_init(&r->refcount, 2); /* 1 for caller, 1 for scheduler */
    r->owner                = s;
    r->slot_id              = -1;
    r->pinned_entry_idx     = -1;
    r->tenant_idx           = tidx;
    r->priority             = eff_prio;
    snprintf(r->tenant_id, sizeof(r->tenant_id), "%s", eff_tenant);
    r->has_deadline         = has_deadline;
    r->deadline_ns          = deadline_ns;
    r->q_state              = REQ_STATE_UNPUBLISHED;
    r->wake_efd             = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    r->t_submit             = sched_mono_sec();
    r->stream               = sub->stream;
    r->pin_checkpoint       = sub->pin_checkpoint;
    r->save_turn_checkpoint = sub->save_turn_checkpoint;
    r->gp                   = sub->gp;
    r->gp.stop_strings      = NULL;
    r->gp.n_stop_strings    = 0;
    r->rng_state            = sub->gp.seed ? sub->gp.seed : 42ULL;
    r->high_water_bytes     = s->cfg.sse_high_water_bytes;
    r->hard_water_bytes     = s->cfg.sse_hard_water_bytes;
    r->stall_deadline_ms    = s->cfg.sse_stall_deadline_ms;
    pthread_mutex_init(&r->mu, NULL);
    pthread_cond_init(&r->done_cv, NULL);
    sched_cond_init_monotonic(&r->drain_cv);
    tripi_sdec_init(&r->sdec, tripi_engine_tokenizer(s->eng), true);
    tripi_req_opts_init_default(&r->opts);
    if (r->wake_efd < 0) goto fail_oom;

    /* W9.3: streaming requests get their queue storage once, up front; non-streaming ones never use it */
    if (r->stream && sse_ring_init(r, r->hard_water_bytes) != 0) {
        goto fail_oom;
    }

    if (sub->opts) {
        if (tripi_req_opts_clone(sub->opts, &r->opts) != 0) {
            goto fail_oom;
        }
    }
    r->has_ext_sampling = sched_opts_has_ext_sampling(&r->opts);

    size_t palloc = (sub->n_prompt > 0) ? (size_t)sub->n_prompt : 1u;
    r->prompt_ids = (int32_t *)malloc(palloc * sizeof(int32_t));
    if (!r->prompt_ids) goto fail_oom;
    if (sub->n_prompt > 0) {
        memcpy(r->prompt_ids, sub->prompt_ids, (size_t)sub->n_prompt * sizeof(int32_t));
    } else {
        r->prompt_ids[0] = 0;
    }
    r->n_prompt = sub->n_prompt;

    if (sub->prompt_embeds) {
        size_t nb = (size_t)sub->n_prompt * (size_t)s->info.H * sizeof(float);
        r->prompt_embeds = (float *)malloc(nb);
        if (!r->prompt_embeds) goto fail_oom;
        memcpy(r->prompt_embeds, sub->prompt_embeds, nb);
    }
    if (sub->prompt_mrope_pos && sub->n_prompt > 0) {
        if ((size_t)sub->n_prompt > SIZE_MAX / (3u * sizeof(int32_t))) goto fail_oom;
        size_t nb = 3u * (size_t)sub->n_prompt * sizeof(int32_t);
        r->prompt_mrope_pos = (int32_t *)malloc(nb);
        if (!r->prompt_mrope_pos) goto fail_oom;
        memcpy(r->prompt_mrope_pos, sub->prompt_mrope_pos, nb);
        r->prompt_mrope_delta  = sub->prompt_mrope_delta;
        r->prompt_mrope_sec[0] = sub->prompt_mrope_sec[0];
        r->prompt_mrope_sec[1] = sub->prompt_mrope_sec[1];
        r->prompt_mrope_sec[2] = sub->prompt_mrope_sec[2];
    }

    bool borrow_mkkv_ref = (sub->mkkv_v2_ref != NULL && sub->mkkv_v2_ref_release != NULL &&
                            sub->mkkv_v2_blob != NULL && sub->mkkv_v2_len > 0);
    bool borrow_mkkv_hyd = (sub->mkkv_hydrated_page != NULL && sub->mkkv_hydrated_release != NULL);
    r->mkkv_hydrated_borrow_pending = borrow_mkkv_hyd;
    r->mkkv_captured_token_origin   = sub->mkkv_captured_token_origin;
    if (borrow_mkkv_ref) {
        r->mkkv_v2_ref_blob = sub->mkkv_v2_blob;
        r->mkkv_v2_len      = sub->mkkv_v2_len;
        r->mkkv_pos_offset  = sub->mkkv_pos_offset;
    } else if (sub->mkkv_v2_blob && sub->mkkv_v2_len > 0) {
        /* When a hydrated FP16 page is provided and tripi_gemma4_inject_mkkv_hydrated is linked,
         * skip deep-copying the raw compressed blob into TriPiSchedReq. */
        if (borrow_mkkv_hyd && tripi_gemma4_inject_mkkv_hydrated) {
            r->mkkv_pos_offset = sub->mkkv_pos_offset;
        } else {
            r->mkkv_v2_blob = (uint8_t *)malloc(sub->mkkv_v2_len);
            if (!r->mkkv_v2_blob) goto fail_oom;
            memcpy(r->mkkv_v2_blob, sub->mkkv_v2_blob, sub->mkkv_v2_len);
            r->mkkv_v2_len     = sub->mkkv_v2_len;
            r->mkkv_pos_offset = sub->mkkv_pos_offset;
        }
    } else if (borrow_mkkv_hyd) {
        r->mkkv_pos_offset = sub->mkkv_pos_offset;
    }

    if (sub->mkkv_attn_sculpt && sub->mkkv_attn_sculpt->enabled) {
        r->has_mkkv_attn_sculpt = true;
        r->mkkv_attn_sculpt     = *sub->mkkv_attn_sculpt;
    }

    bool borrow_hybrid_ref = (sub->hybrid_state_ref != NULL && sub->hybrid_state_ref_release != NULL &&
                              sub->hybrid_state_blob != NULL && sub->hybrid_state_len > 0u);
    r->hybrid_borrow_pending = borrow_hybrid_ref;
    if (borrow_hybrid_ref) {
        r->hybrid_state_ref_blob = sub->hybrid_state_blob;
        r->hybrid_state_len      = sub->hybrid_state_len;
    } else if (sub->hybrid_state_blob && sub->hybrid_state_len > 0u) {
        r->hybrid_state_blob = (uint8_t *)malloc(sub->hybrid_state_len);
        if (!r->hybrid_state_blob) goto fail_oom;
        memcpy(r->hybrid_state_blob, sub->hybrid_state_blob, sub->hybrid_state_len);
        r->hybrid_state_len = sub->hybrid_state_len;
    }
    if (sub->hybrid_state_blob && sub->hybrid_state_len > 0u) {
        r->hybrid_state_n_pos  = sub->hybrid_state_n_pos;
        r->hybrid_state_family = sub->hybrid_state_family;
        memcpy(r->hybrid_expected_model_fp, sub->hybrid_expected_model_fp, 32u);
        memcpy(r->hybrid_expected_tok_fp, sub->hybrid_expected_tok_fp, 32u);
        memcpy(r->hybrid_expected_adapter_fp, sub->hybrid_expected_adapter_fp, 32u);
    }

    if (sub->literal_hint_ids && sub->literal_hint_len > 0) {
        size_t hbytes = (size_t)sub->literal_hint_len * sizeof(int32_t);
        r->literal_hint_ids = (int32_t *)malloc(hbytes);
        if (!r->literal_hint_ids) goto fail_oom;
        memcpy(r->literal_hint_ids, sub->literal_hint_ids, hbytes);
        r->literal_hint_len = sub->literal_hint_len;
    }

    size_t max_stops = (size_t)((sub->gp.stop_strings && sub->gp.n_stop_strings > 0) ? sub->gp.n_stop_strings : 0) +
                       r->opts.n_stop_strings;
    if (max_stops > 0u) {
        r->stop_copies = (char **)calloc(max_stops, sizeof(char *));
        r->stop_ptrs   = (const char **)calloc(max_stops, sizeof(const char *));
        if (!r->stop_copies || !r->stop_ptrs) goto fail_oom;
        if (sub->gp.stop_strings && sub->gp.n_stop_strings > 0) {
            for (int i = 0; i < sub->gp.n_stop_strings; i++) {
                if (sub->gp.stop_strings[i] &&
                    !sched_stop_already_present(r->stop_ptrs, r->n_stops, sub->gp.stop_strings[i])) {
                    r->stop_copies[r->n_stops] = sched_dup_str(sub->gp.stop_strings[i]);
                    if (!r->stop_copies[r->n_stops]) goto fail_oom;
                    r->stop_ptrs[r->n_stops] = r->stop_copies[r->n_stops];
                    r->n_stops++;
                }
            }
        }
        for (size_t i = 0; i < r->opts.n_stop_strings; i++) {
            if (r->opts.stop_strings[i] &&
                !sched_stop_already_present(r->stop_ptrs, r->n_stops, r->opts.stop_strings[i])) {
                r->stop_copies[r->n_stops] = sched_dup_str(r->opts.stop_strings[i]);
                if (!r->stop_copies[r->n_stops]) goto fail_oom;
                r->stop_ptrs[r->n_stops] = r->stop_copies[r->n_stops];
                r->n_stops++;
            }
        }
        r->gp.stop_strings   = r->stop_ptrs;
        r->gp.n_stop_strings = r->n_stops;
        if (tripi_stop_match_init(&r->stop_matcher, r->stop_ptrs, r->n_stops) != 0) {
            goto fail_oom;
        }
    }

    bool is_hybrid_req = (r->hybrid_state_blob != NULL || r->hybrid_state_ref_blob != NULL);
    bool no_prefix_reuse = is_hybrid_req ||
                           ((r->opts.state_option_flags & TRIPI_STATE_OPT_NO_PREFIX_REUSE) != 0ULL);
    r->prefix_len = (!no_prefix_reuse && sub->prefix_len > 0 && sub->prefix_len < sub->n_prompt)
                  ? sub->prefix_len : 0;
    r->prefix_id  = sub->prefix_id;
    if (eff_tenant[0] != '\0' && r->prefix_id.tenant_id[0] == '\0') {
        snprintf(r->prefix_id.tenant_id, sizeof(r->prefix_id.tenant_id), "%s", eff_tenant);
    }
    bool has_conv = (r->prefix_id.conversation_id[0] != '\0') ||
                    (r->opts.conversation_id && r->opts.conversation_id[0] != '\0');
    bool moe_mm_prefix = (r->prompt_embeds != NULL && r->prompt_mrope_pos != NULL &&
                          s->info.family == TRIPI_FAMILY_MOE &&
                          !s->info.has_loopres && s->info.kv_window == 0 &&
                          r->prefix_len >= 16 && r->prefix_len < r->n_prompt &&
                          r->prefix_id.media_digest[0] != '\0');
    if (!no_prefix_reuse && !r->mkkv_v2_blob && !r->mkkv_v2_ref_blob && !borrow_mkkv_hyd &&
        ((!r->prompt_embeds && (r->prefix_len >= 16 || has_conv ||
                                (s->info.family == TRIPI_FAMILY_GEMMA4 && r->n_prompt >= 32))) ||
         moe_mm_prefix)) {
        compute_ctx_key_origin(&s->info, &r->prefix_id, &r->opts, r->mkkv_captured_token_origin, r->ctx_key);
    }
    if (!no_prefix_reuse && r->prefix_len >= 16 && (!r->prompt_embeds || moe_mm_prefix)) {
        compute_prefix_key_origin(&s->info, &r->prefix_id, &r->opts, r->mkkv_captured_token_origin,
                                  r->prompt_ids, r->prefix_len, r->prefix_key);
    }

    pthread_mutex_lock(&s->mu);
    if (sched_is_stopped(s)) {
        sched_q_unreserve_pending_locked(s, tidx);
        s->stats.queue_rejections_shutdown++;
        pthread_mutex_unlock(&s->mu);
        req_destroy(r);
        if (out_status) *out_status = TRIPI_SCHED_ERR_SHUTDOWN;
        return NULL;
    }
    if (r->has_deadline && sched_mono_ns() >= r->deadline_ns) {
        sched_q_unreserve_pending_locked(s, tidx);
        s->stats.queue_timeouts++;
        pthread_mutex_unlock(&s->mu);
        req_destroy(r);
        if (out_status) *out_status = TRIPI_SCHED_ERR_EXPIRED;
        return NULL;
    }
    r->req_gen = ++s->next_gen;
    s->stats.req_gen_last = r->req_gen;
    uint64_t assigned_gen = r->req_gen;
    bool want_disk_pf = (!no_prefix_reuse && s->disk_mu_init && s->checkpoint_dir[0] != '\0' &&
                         !r->prompt_embeds && !r->mkkv_v2_blob && !r->mkkv_v2_ref_blob && !borrow_mkkv_hyd &&
                         ((r->ctx_key[0] != '\0' && r->n_prompt > 16) ||
                          (r->prefix_len >= 16 && r->prefix_len < r->n_prompt && r->prefix_key[0])));
    if (!want_disk_pf) {
        sched_q_push(s, r, sub, borrow_mkkv_ref);
        pthread_mutex_unlock(&s->mu);
        if (out_status) *out_status = TRIPI_SCHED_OK;
        return r;
    }
    pthread_mutex_unlock(&s->mu);

    /* P1-B: Kick off async disk checkpoint pre-read + SHA-256 verification BEFORE publishing r
     * to the wait queue so admit/finish/cancel always observe it cleanly with zero lock nesting. */
    sched_disk_prefetch_start(s, assigned_gen, r->ctx_key, r->prefix_key,
                              r->prompt_ids, r->n_prompt, r->prefix_len);

    pthread_mutex_lock(&s->mu);
    if (sched_is_stopped(s)) {
        pthread_mutex_unlock(&s->mu);
        sched_disk_prefetch_discard(s, assigned_gen);
        pthread_mutex_lock(&s->mu);
        sched_q_unreserve_pending_locked(s, tidx);
        s->stats.queue_rejections_shutdown++;
        pthread_mutex_unlock(&s->mu);
        req_destroy(r);
        if (out_status) *out_status = TRIPI_SCHED_ERR_SHUTDOWN;
        return NULL;
    }
    if (r->has_deadline && sched_mono_ns() >= r->deadline_ns) {
        pthread_mutex_unlock(&s->mu);
        sched_disk_prefetch_discard(s, assigned_gen);
        pthread_mutex_lock(&s->mu);
        sched_q_unreserve_pending_locked(s, tidx);
        s->stats.queue_timeouts++;
        pthread_mutex_unlock(&s->mu);
        req_destroy(r);
        if (out_status) *out_status = TRIPI_SCHED_ERR_EXPIRED;
        return NULL;
    }
    sched_q_push(s, r, sub, borrow_mkkv_ref);
    pthread_mutex_unlock(&s->mu);
    if (out_status) *out_status = TRIPI_SCHED_OK;
    return r;

fail_oom:
    pthread_mutex_lock(&s->mu);
    sched_q_unreserve_pending_locked(s, tidx);
    pthread_mutex_unlock(&s->mu);
    req_destroy(r);
    if (out_status) *out_status = TRIPI_SCHED_ERR_OOM;
    return NULL;
}

TriPiSchedReq *tripi_scheduler_submit(TriPiScheduler *s, const TriPiSchedSubmit *sub) {
    TriPiSchedSubmitStatus st = TRIPI_SCHED_OK;
    return tripi_scheduler_submit_ex(s, sub, &st);
}

uint64_t tripi_sched_req_gen(const TriPiSchedReq *r) { return r ? r->req_gen : 0; }
int      tripi_sched_req_wake_fd(const TriPiSchedReq *r) { return r ? r->wake_efd : -1; }
bool     tripi_sched_req_was_prefix_hit(const TriPiSchedReq *r) { return r ? r->prefix_hit : false; }
int      tripi_sched_req_cached_tokens(const TriPiSchedReq *r) {
    if (!r) return 0;
    int cached = 0;
    if (r->prefix_hit && r->restored_prefix_len > 0) cached = r->restored_prefix_len;
    else if (r->mkkv_injected && r->mkkv_tokens > 0) cached = r->mkkv_tokens;
    else if (r->hybrid_restored && r->hybrid_state_n_pos > 0) cached = r->hybrid_state_n_pos;
    if (r->n_prompt > 0 && cached > r->n_prompt) cached = r->n_prompt;
    return cached;
}
const char *tripi_sched_req_prefix_key(const TriPiSchedReq *r) { return r ? r->prefix_key : ""; }
const char *tripi_sched_req_ctx_key(const TriPiSchedReq *r) { return r ? r->ctx_key : ""; }
const TriPiReqOptions *tripi_sched_req_options(const TriPiSchedReq *r) { return r ? &r->opts : NULL; }
bool     tripi_sched_req_was_mkkv_injected(const TriPiSchedReq *r) { return r ? r->mkkv_injected : false; }
int      tripi_sched_req_mkkv_tokens(const TriPiSchedReq *r) { return r ? r->mkkv_tokens : 0; }
double   tripi_sched_req_mkkv_dequant_ms(const TriPiSchedReq *r) { return r ? r->mkkv_dequant_ms : 0.0; }
double   tripi_sched_req_mkkv_inject_ms(const TriPiSchedReq *r) { return r ? r->mkkv_inject_ms : 0.0; }
bool     tripi_sched_req_mkkv_attn_sculpt_active(const TriPiSchedReq *r) {
    return r ? (r->mkkv_injected && r->has_mkkv_attn_sculpt) : false;
}
int32_t  tripi_sched_req_mkkv_decode_pos_shift(const TriPiSchedReq *r) {
    return (r && r->has_mkkv_attn_sculpt) ? r->mkkv_attn_sculpt.decode_pos_shift : 0;
}
bool     tripi_sched_req_mkkv_cite_lock_triggered(const TriPiSchedReq *r) {
    return r ? r->mkkv_cite_lock_triggered : false;
}
const char *tripi_sched_req_mkkv_cited_chunk_id(const TriPiSchedReq *r) {
    return r ? r->mkkv_cited_chunk_id : "";
}
bool     tripi_sched_req_was_hybrid_restored(const TriPiSchedReq *r) {
    return r ? r->hybrid_restored : false;
}
double   tripi_sched_req_hybrid_inject_ms(const TriPiSchedReq *r) {
    return r ? r->hybrid_inject_ms : 0.0;
}

bool tripi_sched_req_is_done(const TriPiSchedReq *r_const) {
    TriPiSchedReq *r = (TriPiSchedReq *)r_const;
    if (!r) return true;
    pthread_mutex_lock(&r->mu);
    bool d = r->done;
    pthread_mutex_unlock(&r->mu);
    return d;
}

bool tripi_sched_req_was_cancelled(const TriPiSchedReq *r_const) {
    TriPiSchedReq *r = (TriPiSchedReq *)r_const;
    if (!r) return false;
    pthread_mutex_lock(&r->mu);
    bool c = (r->cancelled || r->client_closed);
    pthread_mutex_unlock(&r->mu);
    return c;
}

bool tripi_sched_req_was_timed_out(const TriPiSchedReq *r_const) {
    TriPiSchedReq *r = (TriPiSchedReq *)r_const;
    if (!r) return false;
    pthread_mutex_lock(&r->mu);
    bool t = (r->timed_out || r->finish_reason == TRIPI_FINISH_TIMEOUT);
    pthread_mutex_unlock(&r->mu);
    return t;
}

TriPiSchedFinishReason tripi_sched_req_finish_reason(const TriPiSchedReq *r_const) {
    TriPiSchedReq *r = (TriPiSchedReq *)r_const;
    if (!r) return TRIPI_FINISH_NONE;
    pthread_mutex_lock(&r->mu);
    TriPiSchedFinishReason fr = r->finish_reason;
    pthread_mutex_unlock(&r->mu);
    return fr;
}

TriPiSchedPriority tripi_sched_req_priority(const TriPiSchedReq *r) {
    return r ? r->priority : TRIPI_PRIO_NORMAL;
}

const char *tripi_sched_req_tenant_id(const TriPiSchedReq *r) {
    return r ? r->tenant_id : "";
}

int tripi_sched_req_pop_chunk(TriPiSchedReq *r, int32_t *out_tok, char **out_data, size_t *out_len) {
    if (!r || !out_data || !out_len) return -1;
    *out_data = NULL;
    *out_len  = 0;
    if (out_tok) *out_tok = -1;

    bool wake_sched = false;
    pthread_mutex_lock(&r->mu);
    if (r->sse_fcount > 0u) {
        /* Copy the entry by value: once sse_fhead advances, a concurrent push may reuse the slot */
        SseFrag n = r->sse_frag[r->sse_fhead & (r->sse_fcap - 1u)];
        /* Public contract: the caller owns a NUL-terminated copy that outlives the queue storage */
        char *cp = (char *)malloc((size_t)n.len + 1u);
        if (!cp) {
            pthread_mutex_unlock(&r->mu);
            return -1;
        }
        sse_read_frag(r, &n, cp);
        cp[n.len] = '\0';
        wake_sched = sse_ring_pop_locked(r, 1u, (size_t)n.len);
        pthread_mutex_unlock(&r->mu);
        if (wake_sched) sched_wake_owner(r->owner);
        if (out_tok) *out_tok = n.tok_id;
        *out_data = cp;
        *out_len  = n.len;
        return 1;
    }
    bool done = r->done;
    efd_drain(r->wake_efd);
    pthread_mutex_unlock(&r->mu);
    return done ? -1 : 0;
}

int tripi_sched_req_drain_chunks(TriPiSchedReq *r, TriPiSseChunkCb cb, void *user) {
    if (!r) return -1;
    /* Snapshot semantics: exactly the fragments queued at call time, in order, each exactly once.
     * They are detached in slices into stack scratch so the callbacks never run under r->mu and the
     * inference thread keeps pushing meanwhile (later arrivals stay queued). Each delivered `data` is
     * NUL-terminated as before. No heap allocation for token-sized fragments. */
    SseFrag  fr[SSE_DRAIN_SLICE_FRAGS];
    char     bytes[SSE_DRAIN_SLICE_BYTES];
    uint32_t remaining = 0;        /* snapshot: fragment count at call time */
    uint32_t delivered = 0;
    bool     snap_taken = false;
    bool     done = false;

    for (;;) {
        pthread_mutex_lock(&r->mu);
        if (!snap_taken) {
            remaining  = r->sse_fcount;
            snap_taken = true;
        }
        if (delivered >= remaining || r->sse_fcount == 0u) {
            if (delivered == 0u) {
                done = r->done;
                efd_drain(r->wake_efd);
            }
            pthread_mutex_unlock(&r->mu);
            break;
        }
        /* Detach one slice. Bounded by the LIVE count, not only by the snapshot: a rival consumer
         * (pop_chunk / another drain) may have taken fragments while our callbacks ran unlocked. */
        uint32_t n = 0;
        size_t   boff = 0, slice_bytes = 0;
        while (n < SSE_DRAIN_SLICE_FRAGS && delivered + n < remaining && n < r->sse_fcount) {
            SseFrag f = r->sse_frag[(r->sse_fhead + n) & (r->sse_fcap - 1u)];
            if (boff + (size_t)f.len + 1u > sizeof(bytes)) break;
            sse_read_frag(r, &f, bytes + boff);
            bytes[boff + f.len] = '\0';
            fr[n].off    = boff;
            fr[n].len    = f.len;
            fr[n].tok_id = f.tok_id;
            boff       += (size_t)f.len + 1u;
            slice_bytes += (size_t)f.len;
            n++;
        }
        bool wake_sched = false;
        if (n == 0u) {
            /* Fragment larger than the scratch (no token piece is): deliver through a temporary copy */
            SseFrag f = r->sse_frag[r->sse_fhead & (r->sse_fcap - 1u)];
            char *tmp = (char *)malloc((size_t)f.len + 1u);
            if (!tmp) {
                pthread_mutex_unlock(&r->mu);
                break;
            }
            sse_read_frag(r, &f, tmp);
            tmp[f.len] = '\0';
            wake_sched = sse_ring_pop_locked(r, 1u, (size_t)f.len);
            pthread_mutex_unlock(&r->mu);
            if (wake_sched) sched_wake_owner(r->owner);
            if (cb) cb(f.tok_id, tmp, f.len, user);
            free(tmp);
            delivered++;
            continue;
        }
        wake_sched = sse_ring_pop_locked(r, n, slice_bytes);
        pthread_mutex_unlock(&r->mu);
        if (wake_sched) sched_wake_owner(r->owner);
        for (uint32_t i = 0; i < n; i++) {
            if (cb) cb(fr[i].tok_id, bytes + fr[i].off, fr[i].len, user);
        }
        delivered += n;
    }
    if (delivered > 0u) return (int)delivered;
    return done ? -1 : 0;
}

void tripi_sched_req_cancel(TriPiSchedReq *r, const char *reason) {
    if (!r) return;
    pthread_mutex_lock(&r->mu);
    r->client_closed = true;
    r->cancelled     = true;
    if (reason && reason[0] && !r->cancel_reason[0]) {
        snprintf(r->cancel_reason, sizeof(r->cancel_reason), "%s", reason);
    }
    pthread_cond_broadcast(&r->drain_cv);
    pthread_mutex_unlock(&r->mu);
    efd_signal(r->wake_efd);

    TriPiScheduler *s = r->owner;
    if (!s) return;
    pthread_mutex_lock(&s->mu);
    bool detached = sched_q_cancel(s, r);
    pthread_mutex_unlock(&s->mu);

    if (detached) {
        /* Single terminal owner for queued cancellation: finish & discard prefetch OUTSIDE s->mu */
        req_finish_ex(s, r, 0, TRIPI_FINISH_CANCELLED,
                      (reason && reason[0]) ? reason : "cancelled", true);
    } else {
        sched_disk_prefetch_discard(s, r->req_gen);
    }
}

int tripi_sched_req_wait_done(TriPiSchedReq *r, int32_t **out_ids_opt, int *out_n_ids_opt,
                              TriPiGenStats *out_stats_opt) {
    if (!r) return -EINVAL;
    pthread_mutex_lock(&r->mu);
    while (!r->done) {
        pthread_cond_wait(&r->done_cv, &r->mu);
    }
    int rc = r->status_rc;
    if (out_stats_opt) *out_stats_opt = r->stats;
    if (out_ids_opt && out_n_ids_opt) {
        *out_ids_opt   = NULL;
        *out_n_ids_opt = r->n_gen;
        if (r->n_gen > 0 && r->gen_ids) {
            int32_t *cp = (int32_t *)malloc((size_t)r->n_gen * sizeof(int32_t));
            if (cp) {
                memcpy(cp, r->gen_ids, (size_t)r->n_gen * sizeof(int32_t));
                *out_ids_opt = cp;
            }
        }
    }
    pthread_mutex_unlock(&r->mu);
    return rc;
}

int tripi_scheduler_pin_prefix(TriPiScheduler *s, const char *key_hex) {
    if (!s || !key_hex || !key_hex[0]) return -EINVAL;
    pthread_mutex_lock(&s->mu);
    int rc = -ENOENT;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid && s->prefixes[i].complete &&
            strcmp(s->prefixes[i].key_hex, key_hex) == 0) {
            s->prefixes[i].pin_count++;
            (void)sched_compute_effective_B_locked(s);
            rc = 0;
            break;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return rc;
}

int tripi_scheduler_unpin_prefix(TriPiScheduler *s, const char *key_hex) {
    if (!s || !key_hex || !key_hex[0]) return -EINVAL;
    pthread_mutex_lock(&s->mu);
    int rc = -ENOENT;
    for (int i = 0; i < TRIPI_SCHED_MAX_SLOTS; i++) {
        if (s->prefixes[i].valid && strcmp(s->prefixes[i].key_hex, key_hex) == 0) {
            if (s->prefixes[i].pin_count > 0) s->prefixes[i].pin_count--;
            (void)sched_compute_effective_B_locked(s);
            rc = 0;
            break;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return rc;
}

void tripi_scheduler_stats(TriPiScheduler *s, TriPiSchedStats *out) {
    if (!s || !out) return;
    pthread_mutex_lock(&s->mu);
    (void)sched_compute_effective_B_locked(s);
    s->stats.pending_requests          = s->n_pending;
    s->stats.max_queued_cap            = sched_effective_max_queued(s);
    s->stats.max_queued_per_tenant_cap = sched_effective_max_queued_per_tenant(s);
    s->stats.queue_timeout_policy_ms   = s->cfg.queue_timeout_ms;
    *out = s->stats;
    pthread_mutex_unlock(&s->mu);
}

void tripi_scheduler_tenant_counts(TriPiScheduler *s, const char *tenant_id,
                                   int *out_pending, int *out_queued, int *out_active) {
    if (out_pending) *out_pending = 0;
    if (out_queued)  *out_queued  = 0;
    if (out_active)  *out_active  = 0;
    if (!s) return;
    pthread_mutex_lock(&s->mu);
    int idx = sched_tenant_find_locked(s, tenant_id);
    if (idx >= 0) {
        if (out_pending) *out_pending = s->tenants[idx].pending_count;
        if (out_queued)  *out_queued  = s->tenants[idx].queued_count;
        if (out_active)  *out_active  = s->tenants[idx].active_count;
    }
    pthread_mutex_unlock(&s->mu);
}

/* R7: Programmatically attach (or detach when dir == NULL) a cross-process prefix index
 * on a scheduler instance without touching the existing --checkpoint-dir .tckp path. */
typedef struct {
    TriPiScheduler *sched;
    const char     *dir;
} SchedAttachPrefixCtx;

static int sched_attach_prefix_excl_cb(void *vctx) {
    SchedAttachPrefixCtx *ctx = (SchedAttachPrefixCtx *)vctx;
    TriPiScheduler *s = ctx->sched;
    if (s->prefix_idx && tripi_prefix_index_close) {
        tripi_prefix_index_close(s->prefix_idx);
        s->prefix_idx = NULL;
    }
    s->prefix_index_dir[0] = '\0';
    if (!ctx->dir || !ctx->dir[0]) return 0;
    if (!tripi_prefix_index_config_default || !tripi_prefix_index_open) return -ENOSYS;
    TriPiPrefixIndexConfig pxcfg;
    tripi_prefix_index_config_default(&pxcfg);
    pxcfg.dir               = ctx->dir;
    pxcfg.min_prefix_tokens = 16;
    pxcfg.min_tail_tokens   = 1;
    s->prefix_idx = tripi_prefix_index_open(&pxcfg);
    if (!s->prefix_idx) return -EIO;
    snprintf(s->prefix_index_dir, sizeof(s->prefix_index_dir), "%s", ctx->dir);
    return 0;
}

int tripi_scheduler_attach_prefix_index(TriPiScheduler *sched, const char *dir) {
    if (!sched) return -EINVAL;
    SchedAttachPrefixCtx ctx = { sched, dir };
    if (sched->thread_started) {
        return tripi_scheduler_run_exclusive(sched, sched_attach_prefix_excl_cb, &ctx);
    }
    return sched_attach_prefix_excl_cb(&ctx);
}
