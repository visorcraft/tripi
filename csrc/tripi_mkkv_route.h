/*
 * tripi_mkkv_route.h - Opt-In Automatic Resident MKKV Page Routing (R6).
 *
 * Server-only module (never exported in libtripi_engine.map, zero abort()/exit()).
 * Controlled by `--mkkv-auto-route` (default OFF) and `--mkkv-auto-route-shadow`
 * (`TRIPI_MKKV_AUTO_ROUTE=off|shadow|on`).
 *
 * Design & Safety Invariants:
 *   1. Strictly opt-in (default OFF) and restricted to proven zero-offset Gemma-4
 *      configurations:
 *        - `TRIPI_MKKV_ROUTE_ALLOWED_FULL_ZERO_OFFSET`: complete `FULL_0_23` prefix
 *          starting at `pos_offset == 0` (24 owning layers `[0..23]`, bounded by
 *          `local_kv_ring` and `max_page_tokens`).
 *        - `TRIPI_MKKV_ROUTE_ALLOWED_FA_5_11_17_23_ZERO`: global-only `FA_5_11_17_23`
 *          prefix starting at `pos_offset == 0` (4 global full-attention layers
 *          `[5, 11, 17, 23]`, supporting both uniform and mixed v2 presets such as
 *          `l23q8_restq4`, bounded by `global_kv_ring`, `kv_window`, `tmax`, and
 *          `max_global_page_tokens`).
 *      Unproven partial scopes (`TOP_17_23`, `DONOR_22_23`, `DONOR_23_ONLY`,
 *      `FA_PLUS_22`, `FA_PLUS_TOP17`, `TOP_11_23`) and ALL nonzero-offset /
 *      proportional-RoPE-rebased requests remain strictly EXCLUDED from automatic
 *      selection (fail closed).
 *   2. Executed BEFORE merging recall text (`tripi_mkkv_route_decide`):
 *      - Requires a single dominant authorized document (`doc_id` with score floor
 *        and cross-document dominance margin), `TRIPI_MKKV_PROV_SERVER_VERIFIED`
 *        provenance resolved via R4's `tripi_mkkv_cache_lookup_auto_by_doc()`, exact
 *        compatible replacement boundary (`offset == 0`, `FULL_0_23`, verified prefix
 *        token SHA-256 + `ctx_compat_sha256`), NO multimodal media, NO explicit manual
 *        MKKV handle/blob, and NO incompatible execution options (LoRA, grammar/schema/
 *        regex constraints, beam/multi-choice, literal hints).
 *      - Verifies all KV capacity and generation-room constraints using overflow-safe
 *        `uint64_t` checked arithmetic: `offset + page + tail <= kv_window` (when
 *        bounded), strict `< global_kv_ring`, `page <= local_kv_ring` (when local
 *        layers present), and strict `< tmax` with positive generation room (`max_new`).
 *      - Evaluates expected prefill savings against dequant+inject overhead, lost
 *        split-prefix checkpoint reuse, continuous-batching opportunity cost, and
 *        queue delay before selecting MKKV over warm text recall.
 *   3. On automatic selection (`ON` mode), returns ONE retained `TriPiMkkvPageRef *`
 *      with `disable_prefix_reuse = true`, `disable_checkpoint_save = true`, and
 *      `skip_recall_text_merge = true` (NEVER duplicating text or splicing arbitrary
 *      pages). In `SHADOW` mode, evaluates the full gate and telemetry without
 *      retaining references or mutating execution.
 *   4. Ownership & recovery (`TriPiMkkvRouteBinding`): guarantees exactly-once ref
 *      release on preflight miss, rejected submit, queue deadline, or client
 *      disconnect, and enforces a post-mutation clean-state reset guard that permits
 *      fallback recomputation ONLY before the first output token is emitted.
 */
#ifndef TRIPI_MKKV_ROUTE_H
#define TRIPI_MKKV_ROUTE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants, Policy Flags & Enums
 * ============================================================================ */

#define TRIPI_MKKV_ROUTE_FULL_0_23_LAYERS          24u
#define TRIPI_MKKV_ROUTE_FULL_0_23_LAYER_MASK      0x00FFFFFFULL
#define TRIPI_MKKV_ROUTE_FA_5_11_17_23_LAYERS      4u
#define TRIPI_MKKV_ROUTE_FA_5_11_17_23_LAYER_MASK  ((1ULL << 5) | (1ULL << 11) | (1ULL << 17) | (1ULL << 23))

#define TRIPI_MKKV_ROUTE_DEFAULT_MIN_TOKENS        128u
#define TRIPI_MKKV_ROUTE_DEFAULT_MAX_TOKENS        512u
#define TRIPI_MKKV_ROUTE_DEFAULT_MAX_GLOBAL_TOKENS 8192u
#define TRIPI_MKKV_ROUTE_DEFAULT_MIN_SCORE      2.5
#define TRIPI_MKKV_ROUTE_DEFAULT_MIN_MARGIN     0.50
#define TRIPI_MKKV_ROUTE_DEFAULT_PREFILL_MS_TOK 1.55   /* ~645 tok/s Gemma-4 fast prior */
#define TRIPI_MKKV_ROUTE_DEFAULT_MIN_SAVINGS_MS 50.0
#define TRIPI_MKKV_ROUTE_DEFAULT_MIN_REL_GAIN   0.15   /* aligns with R5 >=15% E2E gate */
#define TRIPI_MKKV_ROUTE_DEFAULT_BATCH_PEN_MS   35.0   /* per active/queued peer when B>1 */

/* Allowed automatic routing classes (bitmask).
 * Only proven zero-offset global/full scopes (`FULL_0_23`, `FA_5_11_17_23`, and
 * `GENERIC_GLOBAL` scope_id=8 with 100% global-layer coverage) have auto-route bits;
 * unproven partial scopes (`TOP_17_23`, `DONOR_*`, etc.) and all nonzero-offset /
 * RoPE-rebased modes are rejected unconditionally. */
enum {
    TRIPI_MKKV_ROUTE_ALLOWED_NONE                = 0u,
    TRIPI_MKKV_ROUTE_ALLOWED_FULL_ZERO_OFFSET    = (1u << 0),
    TRIPI_MKKV_ROUTE_ALLOWED_FA_5_11_17_23_ZERO  = (1u << 1),
    TRIPI_MKKV_ROUTE_ALLOWED_GENERIC_GLOBAL_ZERO = (1u << 2),
    TRIPI_MKKV_ROUTE_ALLOWED_PROVEN_MASK         = (TRIPI_MKKV_ROUTE_ALLOWED_FULL_ZERO_OFFSET |
                                                    TRIPI_MKKV_ROUTE_ALLOWED_FA_5_11_17_23_ZERO |
                                                    TRIPI_MKKV_ROUTE_ALLOWED_GENERIC_GLOBAL_ZERO),
};

typedef enum {
    TRIPI_MKKV_ROUTE_MODE_OFF    = 0, /* Default: off (manual handles only) */
    TRIPI_MKKV_ROUTE_MODE_SHADOW = 1, /* Shadow evaluation vs R5; never mutates request */
    TRIPI_MKKV_ROUTE_MODE_ON     = 2, /* Opt-in active automatic routing */
} TriPiMkkvRouteMode;

typedef enum {
    TRIPI_MKKV_ROUTE_REASON_NONE                    = 0,
    TRIPI_MKKV_ROUTE_REASON_ROUTED                  = 1,
    TRIPI_MKKV_ROUTE_REASON_SHADOW_WOULD_ROUTE      = 2,
    TRIPI_MKKV_ROUTE_REASON_DISABLED                = 3,
    TRIPI_MKKV_ROUTE_REASON_INVALID_INPUT           = 4,
    TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL       = 5,
    TRIPI_MKKV_ROUTE_REASON_EXPLICIT_MANUAL_MKKV    = 6,
    TRIPI_MKKV_ROUTE_REASON_HAS_MEDIA               = 7,
    TRIPI_MKKV_ROUTE_REASON_COUNT_ONLY              = 8,
    TRIPI_MKKV_ROUTE_REASON_RECALL_DISABLED         = 9,
    TRIPI_MKKV_ROUTE_REASON_INCOMPATIBLE_OPTIONS    = 10,
    TRIPI_MKKV_ROUTE_REASON_UNAUTHORIZED            = 11,
    TRIPI_MKKV_ROUTE_REASON_NO_DOMINANT_DOC         = 12,
    TRIPI_MKKV_ROUTE_REASON_APPROX_MODE_EXCLUDED    = 13,
    TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH         = 14,
    TRIPI_MKKV_ROUTE_REASON_EMPTY_TAIL              = 15,
    TRIPI_MKKV_ROUTE_REASON_CACHE_MISS              = 16,
    TRIPI_MKKV_ROUTE_REASON_UNTRUSTED_PROVENANCE    = 17,
    TRIPI_MKKV_ROUTE_REASON_QUANT_NOT_ALLOWED       = 18,
    TRIPI_MKKV_ROUTE_REASON_SIZE_OUT_OF_RANGE       = 19,
    TRIPI_MKKV_ROUTE_REASON_CTX_MISMATCH            = 20,
    TRIPI_MKKV_ROUTE_REASON_NUMERIC_OR_GEOM_INVALID = 21,
    TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW       = 22,
    TRIPI_MKKV_ROUTE_REASON_CAPACITY_WINDOW         = 23,
    TRIPI_MKKV_ROUTE_REASON_CAPACITY_RING           = 24,
    TRIPI_MKKV_ROUTE_REASON_CAPACITY_LOCAL_RING     = 25,
    TRIPI_MKKV_ROUTE_REASON_CAPACITY_TMAX           = 26,
    TRIPI_MKKV_ROUTE_REASON_NO_GEN_ROOM             = 27,
    TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST        = 28,
    TRIPI_MKKV_ROUTE_REASON_COUNT                   = 29,
} TriPiMkkvRouteReason;

typedef enum {
    TRIPI_MKKV_EXEC_INIT           = 0, /* Pre-submit / no KV mutation yet */
    TRIPI_MKKV_EXEC_SUBMITTED      = 1, /* Page ref transferred to scheduler */
    TRIPI_MKKV_EXEC_KV_MUTATED     = 2, /* MKKV injected into KV; zero output emitted yet */
    TRIPI_MKKV_EXEC_OUTPUT_EMITTED = 3, /* >= 1 output token emitted; retry forbidden */
    TRIPI_MKKV_EXEC_RESET_CLEAN    = 4, /* Clean KV reset completed; safe for text retry */
    TRIPI_MKKV_EXEC_FINISHED       = 5, /* Terminal (completed, cancelled, rejected, or error) */
} TriPiMkkvExecPhase;

/* ============================================================================
 * Configuration, Candidate & Decision Types
 * ============================================================================ */

typedef struct TriPiMkkvRouteConfig {
    TriPiMkkvRouteMode mode;                /* Default: TRIPI_MKKV_ROUTE_MODE_OFF */
    uint32_t           allowed_modes;       /* Default: TRIPI_MKKV_ROUTE_ALLOWED_PROVEN_MASK */
    uint8_t            allowed_quant_mask;  /* Default: BF16 | INT8_G32 | INT4_G32 */
    uint32_t           min_page_tokens;     /* Default: 128 */
    uint32_t           max_page_tokens;     /* Default: 512 (FULL_0_23 cap, bounded by local_kv_ring) */
    double             min_dominant_score;  /* Default: 2.5 */
    double             min_dominant_margin; /* Default: 0.50 (top doc vs 2nd distinct doc) */
    double             prefill_ms_per_tok;  /* Default: 1.55 ms/tok (learned/configured prior) */
    double             dequant_ms_per_tok_bf16; /* Default: 0.030 ms/tok */
    double             dequant_ms_per_tok_i8;   /* Default: 0.045 ms/tok */
    double             dequant_ms_per_tok_i4;   /* Default: 0.055 ms/tok */
    double             inject_fixed_ms;     /* Default: 4.0 ms (detach+reset+clear+DMA clean) */
    double             checkpoint_save_value_ms; /* Opportunity cost of forfeiting save (default 25.0 ms) */
    double             batch_penalty_per_peer_ms;/* Cost per active/queued batch peer (default 35.0 ms) */
    double             min_net_savings_ms;  /* Minimum positive net savings required (default 50.0 ms) */
    double             min_rel_ttft_gain;   /* Minimum relative savings vs text prefill (default 0.15) */
    uint32_t           max_global_page_tokens; /* Default: 8192 (FA_5_11_17_23 cap, bounded by global ring/window/tmax) */
} TriPiMkkvRouteConfig;

/* Candidate document from retrieval (evaluated BEFORE merging recall text). */
typedef struct TriPiMkkvRouteDocCandidate {
    const char *doc_id;
    const char *doc_rev; /* optional */
    double      score;
    bool        authorized;
} TriPiMkkvRouteDocCandidate;

/* Backend runner geometry & runtime load snapshot (read-only). */
typedef struct TriPiMkkvRouteBackendCtx {
    TriPiModelFamily family;
    const char      *model_fp;
    const char      *tokenizer_fp;
    const char      *adapter_digest; /* optional */
    int32_t          own_lim;        /* e.g. 24 for Gemma-4 42L, 15 for Gemma-4 E2B */
    int32_t          n_kv_heads;     /* e.g. 2 (E4B) or 1 (E2B) */
    int32_t          hd_swa;         /* e.g. 256 */
    int32_t          hd_glob;        /* e.g. 512 */
    int32_t          local_kv_ring;  /* e.g. 576 */
    int32_t          global_kv_ring; /* e.g. 2112 */
    int32_t          kv_window;      /* e.g. 2048 (0 = unbounded up to ring) */
    int32_t          tmax;           /* e.g. 4096 */
    int32_t          rope_dim;       /* global proportional RoPE dim (e.g. 128) */
    double           rope_base;      /* global proportional RoPE base (e.g. 1e6) */
    bool             can_batch;
    int32_t          active_batch_requests;
    int32_t          queued_requests;
    /* Optional explicit bitmask of owning global layers (bit l set iff l in [0, own_lim)
     * and is_swa[l] == 0). Required for scope_id=8 (generic_global) on >24L or non-E4B
     * Gemma-4 schedules (e.g. E2B 15L, 30L, 60L); 0 defaults to Bolt E4B [5,11,17,23] when own_lim==24. */
    uint64_t         expected_global_layer_mask;
} TriPiMkkvRouteBackendCtx;

/* Populate own_lim and expected_global_layer_mask from a model's is_swa[0..own_lim) schedule. */
static inline void tripi_mkkv_route_backend_set_global_layers(TriPiMkkvRouteBackendCtx *b,
                                                              const uint8_t *is_swa,
                                                              int32_t own_lim) {
    if (!b || !is_swa || own_lim <= 0 || own_lim > (int32_t)TRIPI_MKKV_GENERIC_MAX_LAYERS) return;
    uint64_t mask = 0ULL;
    for (int32_t l = 0; l < own_lim; l++) {
        if (is_swa[l] == 0u) mask |= (1ULL << (unsigned)l);
    }
    b->own_lim = own_lim;
    b->expected_global_layer_mask = mask;
}

/* Pre-merge routing input. */
typedef struct TriPiMkkvRouteInput {
    TriPiMkkvCache                   *cache;
    const TriPiMkkvRouteBackendCtx   *backend;

    /* Authenticated request identity & rendering context */
    const char                       *tenant_id;
    const char                       *template_id;
    const char                       *renderer_digest;
    bool                              enable_thinking;

    /* Request exclusion flags & execution options */
    bool                              has_manual_mkkv;
    bool                              has_media;
    bool                              count_only;
    bool                              recall_explicit_off;
    bool                              has_incompatible_lora;
    bool                              has_beam_search;
    bool                              has_literal_hints;
    int32_t                           n_choices; /* <= 1 eligible; > 1 incompatible */
    const TriPiReqOptions            *req_opts;

    /* Retrieval candidates evaluated BEFORE merging recall text */
    const TriPiMkkvRouteDocCandidate *candidates;
    size_t                            n_candidates;

    /* Exact replacement boundary verification */
    TriPiMkkvPosPolicy                requested_pos_policy; /* MUST be ZERO_OFFSET_EXACT */
    int32_t                           requested_pos_offset; /* MUST be 0 */
    const int32_t                    *rendered_prefix_tokens;
    size_t                            n_prefix_tokens;
    const char                       *expected_prefix_sha256; /* optional cross-check */
    const int32_t                    *full_prompt_tokens;     /* optional exact prefix-slice proof */
    size_t                            n_full_prompt_tokens;
    uint64_t                          tail_tokens;            /* remaining unreplaced tail (>= 1) */
    int64_t                           max_new;                /* positive generation room (>= 1) */

    /* Opportunity-cost inputs (all optional / 0 = defaults) */
    uint64_t                          expected_warm_prefix_hit_tokens;
    bool                              would_save_turn_checkpoint;
    double                            expected_queue_delay_ms;
    double                            prefill_ms_per_tok_override; /* <= 0 -> config/router EWMA */

    /* Optional request-level integrity pins enforced fail-closed on cache hits. */
    TriPiMkkvDigestPins               pins;
} TriPiMkkvRouteInput;

/* Routing decision returned by tripi_mkkv_route_decide(). */
typedef struct TriPiMkkvRouteDecision {
    TriPiMkkvRouteMode   mode;
    TriPiMkkvRouteReason reason;

    bool                 use_mkkv;               /* true ONLY in ON mode when all gates pass */
    bool                 shadow_would_route;     /* true in SHADOW mode when all gates pass */
    bool                 fallback_to_text;       /* true whenever caller must use text recall */
    bool                 skip_recall_text_merge; /* true iff use_mkkv (never duplicate text) */
    bool                 disable_prefix_reuse;   /* true iff use_mkkv */
    bool                 disable_checkpoint_save;/* true iff use_mkkv */

    /* Retained reference handle (non-NULL ONLY when use_mkkv == true).
     * Caller MUST transfer into TriPiMkkvRouteBinding or call tripi_mkkv_cache_release(). */
    TriPiMkkvPageRef    *page_ref;
    const uint8_t       *mkkv_blob;
    size_t               mkkv_len;
    int32_t              pos_offset;             /* Always 0 for proven exact auto-route */
    uint8_t              scope_id;
    uint8_t              quant_mask;
    uint32_t             replaced_prefix_tokens;
    uint64_t             tail_tokens;

    /* Provenance & audit metadata */
    char                 doc_id[TRIPI_MKKV_CACHE_DOC_ID_MAX_LEN + 1u];
    char                 page_handle[68];
    char                 compatible_prefix_sha256[TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u];
    char                 ctx_compat_sha256[TRIPI_MKKV_CACHE_SHA256_HEX_LEN + 1u];
    double               dominant_score;
    double               second_doc_score;
    double               score_margin;

    /* Opportunity-cost breakdown (never double-counted) */
    double               expected_prefill_savings_ms;
    double               est_dequant_ms;
    double               est_inject_ms;
    double               lost_prefix_reuse_ms;
    double               lost_checkpoint_save_ms;
    double               batching_opportunity_cost_ms;
    double               queue_delay_cost_ms;
    double               net_savings_ms;
    double               rel_ttft_gain;

    char                 detail[192];
} TriPiMkkvRouteDecision;

/* Lifecycle & leak-free ownership guard for one auto-routed request. */
typedef struct TriPiMkkvRouteBinding {
    TriPiMkkvCache    *cache;
    TriPiMkkvPageRef  *page_ref;
    bool               ref_transferred;
    bool               released;
    TriPiMkkvExecPhase phase;
    uint32_t           output_tokens_emitted;
    bool               kv_mutated;
    bool               kv_reset_done;
} TriPiMkkvRouteBinding;

/* Clean-state reset callback invoked before any post-mutation fallback retry
 * (e.g. detach active Gemma-4 slot + invalidate logits cache + tripi_gemma4_reset).
 * Must return 0 on clean reset, non-zero on failure. */
typedef int (*TriPiMkkvResetFn)(void *reset_ctx);

typedef struct TriPiMkkvRouteStats {
    TriPiMkkvRouteMode mode;
    uint64_t           decisions_total;
    uint64_t           routed_total;
    uint64_t           shadow_would_route_total;
    uint64_t           shadow_fallback_total;
    uint64_t           fallback_text_total;
    uint64_t           by_reason[TRIPI_MKKV_ROUTE_REASON_COUNT];
    uint64_t           shadow_r5_agreements;
    uint64_t           shadow_r5_disagreements;
    uint64_t           retry_resets_ok;
    uint64_t           retry_reset_failures;
    uint64_t           retry_blocked_after_output;
    double             total_expected_savings_ms;
    double             total_opportunity_cost_ms;
    uint64_t           numeric_scan_skipped_total;
} TriPiMkkvRouteStats;

typedef struct TriPiMkkvRouter TriPiMkkvRouter;

/* ============================================================================
 * Config, Enum & Overflow-Safe Arithmetic Helpers
 * ============================================================================ */

void               tripi_mkkv_route_config_default(TriPiMkkvRouteConfig *cfg);
int                tripi_mkkv_route_mode_parse(const char *s, TriPiMkkvRouteMode *out);
const char        *tripi_mkkv_route_mode_name(TriPiMkkvRouteMode mode);
const char        *tripi_mkkv_route_reason_str(TriPiMkkvRouteReason r);

/* Resolve mode precedence: explicit CLI flags > env TRIPI_MKKV_AUTO_ROUTE > default OFF.
 * Passing both --mkkv-auto-route and --mkkv-auto-route-shadow rejects as ambiguous (-1). */
int tripi_mkkv_route_resolve_mode(bool cli_on, bool cli_shadow,
                                  const char *env_val,
                                  TriPiMkkvRouteMode *out_mode);

/* Canonical + legacy env resolver:
 *   CLI > TRIPI_MONGRELKV_AUTO_ROUTE > TRIPI_MKKV_AUTO_ROUTE (legacy) > OFF.
 * When CLI is unset and both env vars are non-empty, both must parse cleanly and agree;
 * contradictory values fail closed (-1). */
int tripi_mkkv_route_resolve_mode_env(bool cli_on, bool cli_shadow,
                                      const char *env_mongrelkv,
                                      const char *env_legacy_mkkv,
                                      TriPiMkkvRouteMode *out_mode);

/* Checked unsigned 64-bit addition: returns true iff a + b overflows uint64_t. */
bool tripi_mkkv_route_checked_add_u64(uint64_t a, uint64_t b, uint64_t *out);

/* Standalone checked capacity validator (exposed for direct boundary testing):
 * Verifies:
 *   - pos_offset >= 0, page_tokens > 0, tail_tokens > 0, max_new > 0
 *   - no uint64_t overflow across offset + page + tail + max_new, and prompt <= INT32_MAX
 *   - if has_local: offset + page <= local_kv_ring
 *   - if kv_window > 0: offset + page + tail <= kv_window
 *   - strict: offset + page + tail < global_kv_ring
 *   - strict: offset + page + tail < tmax AND offset + page + tail + max_new <= tmax
 * Returns TRIPI_MKKV_ROUTE_REASON_NONE on success, or specific CAPACITY or NO_GEN_ROOM reason. */
TriPiMkkvRouteReason tripi_mkkv_route_check_capacity(
    int64_t pos_offset,
    uint64_t page_tokens,
    uint64_t tail_tokens,
    int64_t max_new,
    bool has_local,
    int32_t local_kv_ring,
    int32_t global_kv_ring,
    int32_t kv_window,
    int32_t tmax,
    char *detail,
    size_t detail_cap);

/* ============================================================================
 * Router Lifecycle, Pre-Merge Decision & Shadow Telemetry
 * ============================================================================ */

TriPiMkkvRouter   *tripi_mkkv_router_create(const TriPiMkkvRouteConfig *cfg);
void               tripi_mkkv_router_destroy(TriPiMkkvRouter *router);
TriPiMkkvRouteMode tripi_mkkv_router_mode(const TriPiMkkvRouter *router);

/* Execute pre-merge auto-routing decision BEFORE merging recall text.
 * Returns 0 on normal decision (either routed or clean fallback to text), -1 only if `out` is NULL.
 * When `out->use_mkkv == true`, `out->page_ref` holds 1 retained reference that the caller MUST
 * transfer to TriPiMkkvRouteBinding (or release via tripi_mkkv_cache_release). */
int tripi_mkkv_route_decide(TriPiMkkvRouter *router,
                            const TriPiMkkvRouteInput *in,
                            TriPiMkkvRouteDecision *out);

/* Record shadow comparison against an R5 ground-truth label (`r5_mkkv_won`). */
void tripi_mkkv_route_record_shadow_r5_compare(TriPiMkkvRouter *router,
                                               const TriPiMkkvRouteDecision *dec,
                                               bool r5_mkkv_won);

void   tripi_mkkv_router_snapshot(TriPiMkkvRouter *router, TriPiMkkvRouteStats *out);

/* Render bounded Prometheus 0.0.4 metrics for auto-routing & shadow telemetry.
 * Uses snprintf semantics (returns exact required length excluding NUL). */
size_t tripi_mkkv_route_format_prometheus(const TriPiMkkvRouteStats *snap,
                                          char *out, size_t out_cap);

/* ============================================================================
 * Leak-Free Reference Binding, Submit Wiring & Post-Mutation Clean-State Guard
 * ============================================================================ */

/* Canonical TriPiSchedSubmit.mkkv_v2_ref_release callback for TriPiMkkvCache. */
void tripi_mkkv_route_cache_release_cb(void *ctx, void *ref);

/* Move retained page_ref ownership from `dec` into `b` (nulls `dec->page_ref`). */
void tripi_mkkv_route_binding_init(TriPiMkkvRouteBinding *b,
                                   TriPiMkkvCache *cache,
                                   TriPiMkkvRouteDecision *dec);

/* Populate TriPiSchedSubmit (and optional TriPiReqOptions) from an active binding:
 * sets mkkv_v2_blob/len/ref/release_cb, forces pos_offset=0, prefix_len=0,
 * pin_checkpoint=false, save_turn_checkpoint=false, and TRIPI_STATE_OPT_NO_PREFIX_REUSE.
 * Returns 0 on success, -1 if binding has no active retained page_ref. */
int tripi_mkkv_route_binding_apply_submit(const TriPiMkkvRouteBinding *b,
                                          TriPiSchedSubmit *sub,
                                          TriPiReqOptions *req_opts_opt);

/* Call immediately after tripi_scheduler_submit[_ex]():
 * - submitted_ok == true : marks ref transferred to scheduler (scheduler will release).
 * - submitted_ok == false: immediately releases retained ref (zero leak on rejected submit). */
void tripi_mkkv_route_binding_on_submit_result(TriPiMkkvRouteBinding *b,
                                               bool submitted_ok);

/* Idempotent release helper safe on preflight miss, queue deadline, client disconnect,
 * error unwind, or normal exit. Never double-releases and never releases a ref already
 * transferred to the scheduler. */
void tripi_mkkv_route_binding_release(TriPiMkkvRouteBinding *b);

/* Track post-injection KV mutation and first emitted output token. */
void tripi_mkkv_route_binding_on_kv_mutated(TriPiMkkvRouteBinding *b);
void tripi_mkkv_route_binding_on_output_token(TriPiMkkvRouteBinding *b);

/* Post-mutation clean-state reset guard before any fallback retry to text recall.
 * - Strictly FORBIDDEN once >= 1 output token has been emitted (returns -1).
 * - If KV was mutated, requires `reset_fn != NULL` and `reset_fn(reset_ctx) == 0`;
 *   fails closed (-1) if reset fails.
 * - Releases any untransferred ref and transitions phase to TRIPI_MKKV_EXEC_RESET_CLEAN.
 * - Updates router retry counters when `router_opt != NULL`. */
int tripi_mkkv_route_binding_prepare_fallback_retry(TriPiMkkvRouteBinding *b,
                                                    TriPiMkkvRouter *router_opt,
                                                    TriPiMkkvResetFn reset_fn,
                                                    void *reset_ctx,
                                                    char *err,
                                                    size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MKKV_ROUTE_H */
