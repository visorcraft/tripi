/*
 * tripi_prompt.h - Shared Prompt Preparation, Tokenization, Split-Prefix Verification,
 *                  Tool-Parser Selection, Token Counting, and Protocol-Neutral Execution
 *                  Contract for TriPi (P1).
 *
 * Linked by BOTH `tripi-cli` and `tripi-server`. Accepts an explicit selected model
 * context (`TriPiPromptModelCtx`) so it works identically for a single engine OR an
 * S5 model lease.
 *
 * Key invariants:
 *   1. Original caller messages (`jmsgs`, `chat_msgs`, `raw_prompt`) are STRICTLY
 *      IMMUTABLE and are never mutated (even temporarily) during recall budgeting,
 *      prefix slicing, counting, or rendering.
 *   2. Exact same render + tokenize logic is used for stable prefix, tail, recall
 *      budget, count-only, and actual generation.
 *   3. A stable prefix MUST be an exact token-ID prefix after final rendering, have
 *      at least TRIPI_PROMPT_MIN_PREFIX_TOKENS (16) shared tokens, and leave a
 *      non-empty remaining tail (>= 1 token). Whenever a renderer depends on later
 *      messages or BPE merges cross the boundary, the prefix is shortened to the
 *      verified common token length or disabled.
 *   4. Private conversation history is strictly separated from injected recall evidence:
 *      the stable prefix never contains injected recall evidence and `prefix_id.recall_digest`
 *      is always empty at the split-prefix checkpoint boundary.
 *   5. Renderer (`TriPiToolShell` / `TriPiToolFormat`) and output tool parser
 *      (`TriPiToolParserMode`) are decoupled; the same resolved parser mode is used
 *      for both complete and fragmented streaming outputs.
 *   6. `tripi_prompt_count_only()` NEVER generates, NEVER archives, NEVER mutates
 *      history, and NEVER charges generation tokens.
 */
#ifndef TRIPI_PROMPT_H
#define TRIPI_PROMPT_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_engine_c.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_mm.h"
#include "tripi_recall_plan.h"
#include "tripi_req_opts.h"
#include "tripi_scheduler.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_PROMPT_MIN_PREFIX_TOKENS  16
#define TRIPI_PROMPT_MAX_STOPS          32
#define TRIPI_PROMPT_MAX_LITERAL_HINTS  64u
#define TRIPI_PROMPT_MAX_HINT_BYTES     256u
#define TRIPI_PROMPT_MAX_HINT_INTS      16384
#define TRIPI_PROMPT_PREFIX_CACHE_SLOTS 16

/* ============================================================================
 * Client Profiles, Tool Choice, Prefix Reuse & Count-Only Policies
 * ============================================================================ */

typedef enum {
    TRIPI_PROMPT_CLIENT_CLI    = 0,
    TRIPI_PROMPT_CLIENT_OPENAI = 1,
    TRIPI_PROMPT_CLIENT_OLLAMA = 2,
} TriPiPromptClient;

typedef enum {
    TRIPI_TOOL_CHOICE_AUTO     = 0,
    TRIPI_TOOL_CHOICE_NONE     = 1,
    TRIPI_TOOL_CHOICE_REQUIRED = 2,
    TRIPI_TOOL_CHOICE_FUNCTION = 3,
} TriPiPromptToolChoiceKind;

typedef enum {
    TRIPI_PREFIX_REUSE_ENABLED             = 0,
    TRIPI_PREFIX_REUSE_DISABLED_RAW        = 1,
    TRIPI_PREFIX_REUSE_DISABLED_MEDIA      = 2,
    TRIPI_PREFIX_REUSE_DISABLED_MKKV       = 3,
    TRIPI_PREFIX_REUSE_DISABLED_BY_OPT     = 4,
    TRIPI_PREFIX_REUSE_DISABLED_NO_SPLIT   = 5,
    TRIPI_PREFIX_REUSE_DISABLED_TOO_SHORT  = 6, /* verified common < 16 tokens */
    TRIPI_PREFIX_REUSE_DISABLED_EMPTY_TAIL = 7, /* verified common >= n_prompt */
    TRIPI_PREFIX_REUSE_DISABLED_DIVERGED   = 8, /* renderer depended on later msgs (< 16 common) */
} TriPiPrefixReuseReason;

typedef enum {
    /* Default count-only policy:
     * - Dynamic recall: skips live external store queries (counts explicit recall_evidence if given).
     * - Dynamic media: does not decode/encode media files or run ViT/VPU (counts media placeholders,
     *   or exact precomputed_mm visual tokens if caller supplied precomputed_mm).
     * - History: read-only snapshot; never mutates, archives, generates, or charges gen tokens. */
    TRIPI_COUNT_DYNAMIC_STATIC_ONLY      = 0,
    /* Read-only resolution policy:
     * - Dynamic recall: runs read-only recall retrieval & budget packing using the exact same
     *   render + tokenize pipeline as actual preparation (never writes/archives/mutates).
     * - Dynamic media: counts precomputed_mm if supplied, else media placeholders without I/O.
     * - History: read-only snapshot; never mutates, archives, generates, or charges gen tokens. */
    TRIPI_COUNT_DYNAMIC_RESOLVE_READONLY = 1,
} TriPiPromptCountDynamicPolicy;

/* ============================================================================
 * Explicit Selected Model Context (Single Engine OR S5 Model Lease)
 * ============================================================================ */

typedef struct TriPiPromptModelCtx {
    const TriPiTokenizer *tok;                      /* Required for tokenization & counting */
    const TriPiGguf      *gguf;                     /* Optional (needed only for multimodal splice) */
    TriPiMmContext       *mm;                       /* Optional (needed only for live multimodal encode) */
    char                  model_id[128];            /* Logical model ID / served alias */
    char                  model_namespace[128];     /* Optional S5 model namespace for v2 cache keys */
    char                  model_fp[65];             /* Model weights SHA-256/fingerprint */
    char                  tok_fp[65];               /* Tokenizer fingerprint */
    char                  arch[64];                 /* Model architecture (e.g. "qwen35moe", "gemma4") */
    TriPiModelFamily      family;                   /* TRIPI_FAMILY_* */
    char                  default_template[64];     /* Default template from GGUF / engine info */
    char                  template_override[64];    /* Explicit CLI/server --template override */
    int32_t               vocab;                    /* Vocabulary size */
    int32_t               tmax;                     /* Model maximum context length */
    int32_t               effective_context_window; /* Effective KV window (0 -> tmax) */
    int32_t               H;                        /* Hidden dimension (for multimodal splice) */
    bool                  has_vision;               /* True when vision projector is available */
    bool                  supports_tools;           /* True when model supports tool calling */
    bool                  is_image_gen;             /* True for text-to-image backends */
    TriPiToolParserMode   default_tool_parser;      /* Default --tool-parser mode (AUTO) */
    const char *const    *default_stops;            /* Optional explicit stop list (NULL -> template defaults) */
    int                   n_default_stops;          /* Count for default_stops (0 = NULL-terminated) */
    int                   default_add_bos;          /* -1 = tokenizer default, 0 = off, 1 = on */
    void                 *lease_ctx;                /* Optional opaque S5 lease handle (never dereferenced) */
    /* P3 embedded Jinja2 template source (append-only, safe to zero-init) */
    const char           *chat_template_source;     /* Optional borrowed raw tokenizer.chat_template source */
    size_t                chat_template_source_len; /* Length (0 -> strlen when chat_template_source != NULL) */
    bool                  legacy_jinja_flag;        /* Deprecated --jinja flag (keeps built-in + deprecation notice) */
} TriPiPromptModelCtx;

void tripi_prompt_model_ctx_init(TriPiPromptModelCtx *ctx);

void tripi_prompt_model_ctx_from_info(
    const TriPiEngineInfo *info,
    const TriPiTokenizer *tok,
    const TriPiGguf *gguf_opt,
    TriPiMmContext *mm_opt,
    const char *model_id,
    const char *template_override,
    TriPiToolParserMode default_tool_parser,
    TriPiPromptModelCtx *out
);

/* Header-inline engine helper so host tests without tripi_engine_c.c link cleanly. */
static inline void tripi_prompt_model_ctx_from_engine(
    const TriPiEngine *eng,
    TriPiMmContext *mm_opt,
    const char *model_id,
    const char *template_override,
    TriPiToolParserMode default_tool_parser,
    TriPiPromptModelCtx *out
) {
    if (!out) return;
    tripi_prompt_model_ctx_init(out);
    if (!eng) return;
    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);
    tripi_prompt_model_ctx_from_info(
        &info,
        tripi_engine_tokenizer(eng),
        tripi_engine_gguf(eng),
        mm_opt,
        model_id,
        template_override,
        default_tool_parser,
        out
    );
}

/* ============================================================================
 * Partitioned Prefix Token Cache (Optional, Thread-Safe)
 * ============================================================================ */

typedef struct {
    bool      valid;
    char      sha_hex[TRIPI_SHA256_HEX];
    size_t    text_len;
    int32_t  *ids;
    int32_t   n_ids;
    uint64_t  lru_tick;
} TriPiPromptPrefixCacheEntry;

typedef struct TriPiPromptPrefixCache {
    pthread_mutex_t             mu;
    bool                        initialized;
    TriPiPromptPrefixCacheEntry slots[TRIPI_PROMPT_PREFIX_CACHE_SLOTS];
    uint64_t                    lru_clock;
    uint64_t                    hits;
    uint64_t                    misses;
} TriPiPromptPrefixCache;

void tripi_prompt_prefix_cache_init(TriPiPromptPrefixCache *cache);
void tripi_prompt_prefix_cache_destroy(TriPiPromptPrefixCache *cache);
void tripi_prompt_prefix_cache_stats(TriPiPromptPrefixCache *cache, uint64_t *out_hits, uint64_t *out_misses);

/* ============================================================================
 * Recall Evidence & Read-Only Recall Provider Hooks
 * ============================================================================ */

/* External recall evidence kept strictly separate from private conversation history. */
typedef struct TriPiPromptRecallEvidence {
    const char *text;                /* Borrowed evidence text (NULL/empty = none) */
    size_t      len;
    bool        is_preformatted_turn;/* True if `text` is already a full packed user turn */
    const char *sources_csv;         /* Optional provenance CSV */
    double      top_score;
    double      query_ms;
} TriPiPromptRecallEvidence;

/* Optional read-only dynamic recall provider hook (for testing or custom arbiters).
 * Must NEVER archive, mutate history, or write to persistent stores.
 * Returns 0 on success (setting *out_injected=true and malloc'd *out_merged_turn if injecting),
 * or -1 on error. */
typedef int (*TriPiPromptRecallQueryFn)(
    const char *query_text,
    size_t query_len,
    int32_t max_prompt_toks,
    size_t dyn_max_chars,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    bool count_only,
    void *user,
    bool *out_injected,
    char **out_merged_turn,
    size_t *out_merged_len,
    double *out_top_score,
    char *out_sources_csv,
    size_t sources_cap
);

/* Optional custom renderer override (for template extensions & late-message dependency tests).
 * Must return newly malloc'd NUL-terminated string (setting *out_len) or NULL on error. */
typedef char *(*TriPiPromptCustomRenderFn)(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    const TriPiJson *jresponse_format,
    bool enable_thinking,
    bool add_generation_prompt,
    size_t *out_len,
    void *user
);

/* ============================================================================
 * Protocol-Neutral Prompt Request (Strictly Read-Only Inputs)
 * ============================================================================ */

typedef struct TriPiPromptRequest {
    TriPiPromptClient         client;
    bool                      is_chat;
    bool                      raw;

    /* Immutable conversation / prompt inputs */
    const TriPiJson          *jmsgs;              /* OpenAI or Ollama JSON messages array */
    bool                      ollama_messages;    /* True if jmsgs uses raw Ollama message format */
    const TriPiChatMessage   *chat_msgs;          /* Optional C message array (when jmsgs == NULL) */
    int                       n_chat_msgs;
    const char               *raw_prompt;         /* Raw prompt or single-turn user prompt */
    size_t                    raw_prompt_len;
    const char               *system_prompt;      /* Optional standalone system text */
    size_t                    system_prompt_len;
    const TriPiJson          *jimages;            /* Optional Ollama /api/generate top-level images */

    /* Tools, forced choice & output tool parser */
    const TriPiJson          *jtools;
    const TriPiJson          *jtool_choice;       /* JSON string/object (OpenAI or Ollama) */
    TriPiPromptToolChoiceKind tool_choice_kind;   /* Structured fallback when jtool_choice == NULL */
    const char               *forced_tool_name;   /* Used when tool_choice_kind == FUNCTION */
    bool                      parallel_tool_calls;/* Default true (false -> max_tool_calls = 1) */
    int                       max_tool_calls;     /* 0 = derive from parallel_tool_calls, >0 = explicit cap */
    TriPiToolParserMode       tool_parser;        /* AUTO = inherit model->default_tool_parser */
    bool                      tool_parser_explicit;

    /* Template, thinking & reasoning effort */
    const char               *template_override;
    const TriPiJson          *jchat_template_kwargs;
    bool                      enable_thinking;
    bool                      enable_thinking_explicit;
    const char               *reasoning_effort;       /* Top-level reasoning_effort */
    const char               *reasoning_obj_effort;   /* Optional reasoning.effort (checked for conflict) */
    const char               *current_date;           /* Optional YYYY-MM-DD (Glimmer) */

    /* Assistant prefill & response formatting */
    const char               *assistant_prefill;
    size_t                    assistant_prefill_len;
    const TriPiJson          *jresponse_format;       /* OpenAI response_format (or translated Ollama format) */

    /* Media placeholders & multimodal splice */
    const TriPiMmPrepared    *precomputed_mm;         /* Optional pre-encoded multimodal struct (borrowed) */
    bool                      media_placeholder_only; /* Render placeholders without decoding/ViT */
    bool                      skip_media_splice;      /* Skip embedding dequantization splice */

    /* Literal hints (Tier 2 #10) */
    const TriPiJson          *jliteral_hints;
    const char *const        *literal_hints;
    size_t                    n_literal_hints;

    /* Custom stop strings (user-supplied; template defaults appended when !raw) */
    const TriPiJson          *jstop;
    const char *const        *custom_stops;
    int                       n_custom_stops;

    /* Tokenization, context bounds & prefix reuse */
    int                       add_bos;                /* -2 = inherit model, -1 = auto, 0 = off, 1 = on */
    int32_t                   max_new;                /* Requested output cap (for recall budget / PixelLM) */
    bool                      enforce_context_limit;  /* Default true: reject n_prompt >= tmax */
    bool                      disable_prefix_reuse;   /* Force prefix_len = 0 */
    bool                      has_mkkv;               /* MKKV active -> disables normal split-prefix reuse */
    const char               *tenant_id;
    const char               *conversation_id;
    TriPiPromptPrefixCache   *prefix_cache;

    /* Strictly separated recall evidence OR dynamic recall store/provider */
    TriPiPromptRecallEvidence recall_evidence;
    TriPiRecallStore         *recall_store;
    TriPiPromptRecallQueryFn  recall_query_fn;
    void                     *recall_query_user;
    bool                      use_recall;
    bool                      use_recall_explicit;
    bool                      recall_auto_triggered;
    int                       recall_top_k;           /* <=0 -> default 4 */
    double                    recall_min_score;
    bool                      recall_min_score_explicit;

    /* Optional custom renderer hook */
    TriPiPromptCustomRenderFn custom_render_fn;
    void                     *custom_render_user;

    /* Internal owned normalized JSONs allocated by tripi_prompt_from_* helpers */
    TriPiJson                *_owned_jmsgs;
    TriPiJson                *_owned_jresponse_format;
    TriPiJson                *_owned_jtool_choice;
    TriPiJson                *_owned_jstop;

    /* P3 embedded Jinja2 template controls (append-only, safe to zero-init) */
    const char               *jinja_template_source;     /* Optional explicit raw Jinja source override */
    size_t                    jinja_template_source_len; /* Length (0 -> strlen when non-NULL) */
    bool                      legacy_jinja_flag;         /* Deprecated --jinja flag (keeps built-in + notice) */
    bool                      has_jinja_timestamp;       /* Deterministic UTC timestamp for strftime_now() */
    int64_t                   jinja_unix_timestamp_utc;

    /* Append-only: hybrid-state turn -> disables split-prefix reuse and turn checkpoints
     * exactly like has_mkkv (engine capture/restore hooks are a later milestone). */
    bool                      has_hybrid_state;

    /* Append-only: opt-in programmatic lexical corpus statistics (--recall-corpus-stats,
     * default OFF; explicitly distinct from LLM-only aggregation). */
    bool                      recall_corpus_stats;

    /* Append-only: per-request vision cache bypass (Suite 3 Arm A cold control). */
    bool                      disable_vision_cache;
} TriPiPromptRequest;

void tripi_prompt_req_init_default(TriPiPromptRequest *req, TriPiPromptClient client);
void tripi_prompt_req_free_owned(TriPiPromptRequest *req);

/* Normalize OpenAI /v1/chat/completions or /v1/completions JSON into TriPiPromptRequest
 * without mutating `j`. Caller must call tripi_prompt_req_free_owned(out_req). */
int tripi_prompt_from_openai_json(
    const TriPiJson *j,
    bool is_chat,
    TriPiPromptRequest *out_req,
    char *err,
    size_t err_cap
);

/* Normalize Ollama /api/chat or /api/generate JSON into TriPiPromptRequest without mutating `j`.
 * Supports Ollama images, format, options.stop, think, raw, tools, AND forwards forced tool_choice!
 * Caller must call tripi_prompt_req_free_owned(out_req). */
int tripi_prompt_from_ollama_json(
    const TriPiJson *j,
    bool is_chat,
    TriPiPromptRequest *out_req,
    char *err,
    size_t err_cap
);

/* Parse & validate OpenAI/Ollama tool_choice JSON node into kind + optional forced function name. */
int tripi_prompt_parse_tool_choice(
    const TriPiJson *jtool_choice,
    TriPiPromptToolChoiceKind *out_kind,
    char *out_forced_name,
    size_t out_forced_cap,
    char *err,
    size_t err_cap
);

/* ============================================================================
 * Prepared Prompt & Count-Only Results
 * ============================================================================ */

typedef struct TriPiPromptPrepared {
    char                      model_id[128];
    char                      model_namespace[128];
    char                      arch[64];
    char                      resolved_template[64];
    char                      renderer_digest[96];

    TriPiPromptClient         client;
    bool                      is_chat;
    bool                      raw_mode;

    /* Renderer vs decoupled output tool parser */
    TriPiToolRoute            tool_route;
    bool                      use_tool_prompt;
    bool                      use_qwen4_prompt;
    bool                      enable_thinking;
    bool                      starts_in_think;
    bool                      glimmer_mode;
    TriPiToolParserMode       requested_tool_parser;
    TriPiToolParserMode       resolved_tool_parser;
    TriPiToolParserMode       renderer_expected_parser;
    bool                      parse_tools;
    TriPiPromptToolChoiceKind tool_choice_kind;
    char                      forced_tool_name[256];
    int                       max_tool_calls;

    /* Rendered strings (owned, NUL-terminated) */
    char                     *rendered_prompt;
    size_t                    rendered_len;
    char                     *rendered_prefix;
    size_t                    rendered_prefix_len;

    /* Final prompt token IDs (+ optional multimodal soft embeddings) */
    int32_t                  *prompt_ids;
    int32_t                   n_prompt;
    float                    *prompt_embeds;
    TriPiMmPrepared           owned_mm;
    bool                      owns_mm;
    bool                      has_media;
    bool                      has_unencoded_media;
    int                       media_placeholder_count;
    char                      media_digest[65];

    /* Private history vs injected recall evidence accounting */
    int32_t                   private_history_msgs;
    int32_t                   stable_prefix_msgs;
    int32_t                   base_prompt_tokens;      /* Exact tokens of private history alone */
    int32_t                   recall_evidence_tokens;  /* Exact token delta from injected recall */
    bool                      recall_attempted;
    bool                      recall_injected;
    double                    recall_top_score;
    double                    recall_query_ms;
    char                      recall_sources_csv[512];

    /* Exact verified split-prefix reuse state */
    int32_t                   prefix_len;              /* 0 (disabled) or >=16 && < n_prompt */
    int32_t                   tail_len;                /* n_prompt - prefix_len */
    int32_t                   raw_prefix_tokens;
    int32_t                   verified_common_tokens;
    bool                      prefix_shortened;
    TriPiPrefixReuseReason    prefix_reason;
    TriPiPrefixIdentity       prefix_id;               /* recall_digest is ALWAYS "" */
    bool                      save_turn_checkpoint;

    /* Owned stop strings & borrowed pointer view (valid for lifetime of TriPiPromptPrepared) */
    char                    **owned_stops;
    const char              **stop_ptrs;
    int                       n_stops;

    /* Encoded literal hints (-1 delimited) */
    int32_t                  *literal_hint_ids;
    int32_t                   literal_hint_len;

    /* Cloned schema snapshots for self-contained output parsing & response_format validation */
    TriPiJson                *jtools_copy;
    TriPiJson                *jresponse_format_copy;
    int32_t                   clamped_max_new;

    /* Preparation timings */
    double                    prepare_ms;
    double                    media_prepare_ms;

    /* P3 Jinja2 template resolution telemetry (append-only, safe to zero-init) */
    bool                      used_jinja_template;
    bool                      jinja_deprecation_notice;
    char                      jinja_notice[256];
    char                      jinja_digest_hex[TRIPI_SHA256_HEX];

    /* Append-only: lowercase 64-hex SHA-256 of the final rendered prompt bytes. */
    char                      prompt_sha256[TRIPI_SHA256_HEX];

    /* Append-only: opt-in programmatic lexical corpus statistics telemetry. */
    bool                      recall_corpus_stats_used;
    uint64_t                  recall_corpus_total_terms;
    uint64_t                  recall_corpus_distinct_terms;

    /* Append-only: optional MiniCPM-V-4.7 Canvas M-RoPE [3 * n_prompt] (T, H, W) positions. */
    int32_t                  *prompt_mrope_pos;
    int32_t                   prompt_mrope_delta;
    int32_t                   prompt_mrope_sec[3];
    bool                      has_mrope;
    int32_t                   mm_last_frame_end;
} TriPiPromptPrepared;

typedef struct TriPiPromptCountResult {
    char                          model_id[128];
    int32_t                       prompt_tokens;
    int32_t                       base_prompt_tokens;
    int32_t                       recall_evidence_tokens;
    int32_t                       stable_prefix_tokens;
    int32_t                       tail_tokens;
    int32_t                       generation_tokens; /* ALWAYS 0 */
    bool                          has_media;
    bool                          has_unencoded_media;
    int                           media_placeholder_count;
    bool                          dynamic_recall_skipped;
    bool                          dynamic_recall_resolved;
    bool                          generated;         /* ALWAYS false */
    bool                          archived;          /* ALWAYS false */
    bool                          history_mutated;   /* ALWAYS false */
    TriPiPromptCountDynamicPolicy dynamic_policy;
    TriPiPrefixReuseReason        prefix_reason;
    TriPiToolParserMode           resolved_tool_parser;
    double                        prepare_ms;
    double                        recall_query_ms;
} TriPiPromptCountResult;

/* Prepare prompt, tokenize, verify split-prefix, encode literal hints, normalize stops,
 * and resolve decoupled output tool parser. Returns 0 on success, <0 on error. */
int  tripi_prompt_prepare(
    const TriPiPromptModelCtx *model,
    const TriPiPromptRequest *req,
    TriPiPromptPrepared *out,
    char *err,
    size_t err_cap
);
void tripi_prompt_prepared_free(TriPiPromptPrepared *prep);

/* Count tokens using the EXACT same render & tokenize pipeline as tripi_prompt_prepare().
 * NEVER generates, NEVER archives, NEVER mutates history, and NEVER charges generation tokens. */
int  tripi_prompt_count_only(
    const TriPiPromptModelCtx *model,
    const TriPiPromptRequest *req,
    TriPiPromptCountDynamicPolicy dynamic_policy,
    TriPiPromptCountResult *out,
    char *err,
    size_t err_cap
);

/* Exact token-ID split-prefix verifier (>=16 shared tokens, non-empty remaining tail required). */
int32_t tripi_prompt_verify_split_prefix(
    const int32_t *prefix_ids,
    int32_t n_prefix,
    const int32_t *full_ids,
    int32_t n_full,
    int32_t *out_common,
    bool *out_shortened,
    TriPiPrefixReuseReason *out_reason
);

/* Helper utilities wiring prepared state onto TriPiGenParams / TriPiReqOptions / TriPiPrefixIdentity. */
void tripi_prompt_apply_to_gen_params(const TriPiPromptPrepared *prep, TriPiGenParams *gp);
int  tripi_prompt_apply_to_req_opts(const TriPiPromptPrepared *prep, TriPiReqOptions *opts);
void tripi_prompt_fill_prefix_identity(const TriPiPromptPrepared *prep, TriPiPrefixIdentity *out);

/* ============================================================================
 * Parsed Blocks, Streaming Parser & Stop/Response-Format Helpers
 * ============================================================================ */

typedef enum {
    TRIPI_BLOCK_TEXT      = 0,
    TRIPI_BLOCK_THINKING  = 1,
    TRIPI_BLOCK_TOOL_CALL = 2,
} TriPiPromptBlockKind;

/* Non-owning typed view into parent TriPiPromptParsedBlocks (freed via tripi_prompt_parsed_blocks_free). */
typedef struct TriPiPromptBlock {
    TriPiPromptBlockKind kind;
    const char          *text;      /* TEXT or THINKING */
    size_t               text_len;
    const char          *tool_id;   /* TOOL_CALL */
    const char          *tool_name; /* TOOL_CALL */
    const char          *tool_args; /* TOOL_CALL JSON object string */
} TriPiPromptBlock;

typedef struct TriPiPromptParsedBlocks {
    TriPiPromptBlock    *blocks;       /* Ordered blocks: THINKING?, TEXT?, TOOL_CALL* */
    int                  n_blocks;
    char                *thinking;     /* Owned optional thinking text (NULL if empty) */
    size_t               thinking_len;
    char                *text;         /* Owned optional text content (NULL if empty) */
    size_t               text_len;
    TriPiParsedToolCall *tool_calls;   /* Owned array of parsed tool calls */
    int                  n_tool_calls;
} TriPiPromptParsedBlocks;

/* Parse complete output text using the exact resolved tool parser, forced_tool_name,
 * and max_tool_calls from `prep`. */
int  tripi_prompt_parse_output(
    const TriPiPromptPrepared *prep,
    const char *text,
    size_t len,
    uint64_t req_seq,
    TriPiPromptParsedBlocks *out
);
void tripi_prompt_parsed_blocks_free(TriPiPromptParsedBlocks *pb);

/* Detect whether `text` ends with (or contains) a stop string from stops[0..n_stops-1].
 * Returns true if matched (writing matched stop into out_matched and trimmed prefix len). */
bool tripi_prompt_match_stop_suffix(
    const char *text,
    size_t len,
    const char *const *stops,
    int n_stops,
    char *out_matched,
    size_t out_cap,
    size_t *out_trimmed_len
);

/* Validate content against response_format (json_object or json_schema subset). */
bool tripi_prompt_validate_response_format(
    const char *content,
    size_t len,
    const TriPiJson *jresponse_format
);

/* P2: Synthesize a strict JSON Schema for constrained tool-argument generation from
 * OpenAI/Ollama `tools[]` and `tool_choice`.
 *   - wrap_tool_call_envelope == false: emits the forced tool's `parameters` JSON Schema directly.
 *   - wrap_tool_call_envelope == true:  emits `{"name":{"const":"<fn>"},"arguments":<params>}`
 *     (or `{"anyOf":[...]}` when `tool_choice == "required"` and all tools have `strict: true`).
 * Returns:
 *   1 if a strict tool grammar schema was synthesized (caller frees `*out_schema_json`),
 *   0 if no strict tool constraint applies (prompt-only or tools disabled),
 *  -1 on validation error or OOM (writes actionable reason to `err`). */
int tripi_prompt_build_tool_grammar_schema(
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    bool wrap_tool_call_envelope,
    char **out_schema_json,
    size_t *out_schema_len,
    char *out_tool_name,
    size_t out_tool_name_cap,
    char *err,
    size_t err_cap
);

/* Protocol-neutral incremental streaming parser using the EXACT resolved parser mode. */
typedef enum {
    TRIPI_PROMPT_DELTA_TEXT      = 0,
    TRIPI_PROMPT_DELTA_THINKING  = 1,
    TRIPI_PROMPT_DELTA_TOOL_HEAD = 2,
    TRIPI_PROMPT_DELTA_TOOL_ARGS = 3,
} TriPiPromptDeltaKind;

typedef struct TriPiPromptDelta {
    TriPiPromptDeltaKind kind;
    int                  tool_index;
    const char          *id;
    const char          *name;
    const char          *data;
    size_t               len;
} TriPiPromptDelta;

typedef void (*TriPiPromptDeltaCb)(const TriPiPromptDelta *delta, void *user);

typedef struct TriPiPromptStreamParser {
    TriPiToolStreamParser inner;
    TriPiToolParserMode   resolved_mode;
    bool                  parse_tools;
    bool                  glimmer_mode;
    char                  forced_tool_name[256];
    int                   max_tool_calls;
    int                   emitted_tool_calls;
    bool                  suppress_cur_tool;
    TriPiPromptDeltaCb    cb;
    void                 *cb_user;
} TriPiPromptStreamParser;

void tripi_prompt_stream_init(
    TriPiPromptStreamParser *p,
    const TriPiPromptPrepared *prep,
    uint64_t req_seq,
    TriPiPromptDeltaCb cb,
    void *cb_user
);
void tripi_prompt_stream_feed(TriPiPromptStreamParser *p, const char *piece, size_t len);
void tripi_prompt_stream_finish(TriPiPromptStreamParser *p);
void tripi_prompt_stream_free(TriPiPromptStreamParser *p);

/* ============================================================================
 * Protocol-Neutral Execution Lifecycle (Submit / Drain / Cancel / Completion / Release)
 * ============================================================================ */

typedef struct TriPiPromptTiming {
    double prepare_ms;
    double recall_query_ms;
    double media_prepare_ms;
    double queue_wait_ms;
    double prefill_ms;
    double decode_ms;
    double ttft_ms;
    double total_ms;
    double pp_tps;
    double decode_tps;
} TriPiPromptTiming;

typedef struct TriPiPromptExecSubmitError {
    int  http_status;    /* 0 = unset (caller default, e.g. 503); e.g. 429, 503, 500 */
    int  retry_after_s;  /* >0 -> emit Retry-After response header */
    char type[64];       /* optional OpenAI/protocol error type (e.g. "rate_limit_error") */
    char code[64];       /* optional error code (e.g. "rate_limit_exceeded") */
} TriPiPromptExecSubmitError;

typedef struct TriPiPromptExecSubmitParams {
    const TriPiPromptModelCtx  *model;
    const TriPiPromptPrepared  *prep;
    const TriPiGenParams       *gp;
    const TriPiReqOptions      *opts;
    bool                        stream;
    uint64_t                    req_seq;
    TriPiPromptExecSubmitError *err_detail; /* Optional out-parameter (may be NULL) */
} TriPiPromptExecSubmitParams;

typedef struct TriPiPromptExecWaitOut {
    char         *raw_text;        /* Optional malloc'd output text (NULL if streamed) */
    size_t        raw_text_len;
    int32_t       prompt_tokens;
    int32_t       cached_tokens;
    int32_t       completion_tokens;
    bool          prefix_hit;
    bool          cancelled;
    char          finish_reason[32];
    char          matched_stop[256];
    TriPiGenStats gen_stats;
    double        queue_wait_ms;
} TriPiPromptExecWaitOut;

/* Protocol-neutral execution backend vtable (scheduler, direct engine, or mock). */
typedef struct TriPiPromptExecOps {
    int  (*submit)(void *user, const TriPiPromptExecSubmitParams *params,
                   void **out_backend_handle, char *err, size_t err_cap);
    int  (*wake_fd)(void *user, void *backend_handle);
    /* Drain raw UTF-8 output chunks into cb. Returns >0 chunks drained, 0 pending, -1 finished. */
    int  (*drain_raw)(void *user, void *backend_handle, TriPiSseChunkCb cb, void *cb_user);
    bool (*is_done)(void *user, void *backend_handle);
    bool (*was_cancelled)(void *user, void *backend_handle);
    void (*cancel)(void *user, void *backend_handle, const char *reason);
    int  (*wait_done)(void *user, void *backend_handle, TriPiPromptExecWaitOut *out);
    void (*release)(void *user, void *backend_handle);
} TriPiPromptExecOps;

typedef struct TriPiPromptCompletionResult {
    char                    model_id[128];
    int32_t                 prompt_tokens;
    int32_t                 cached_tokens;
    int32_t                 completion_tokens;
    int32_t                 total_tokens;
    int32_t                 base_prompt_tokens;
    int32_t                 recall_evidence_tokens;
    int32_t                 stable_prefix_tokens;
    bool                    prefix_hit;
    bool                    cancelled;
    bool                    response_format_valid;
    char                    finish_reason[32];
    char                    matched_stop[256];
    bool                    has_matched_stop;
    TriPiToolParserMode     tool_parser_used;
    TriPiPromptTiming       timing;
    char                   *raw_text;
    size_t                  raw_text_len;
    TriPiPromptParsedBlocks parsed;
} TriPiPromptCompletionResult;

typedef struct TriPiPromptExecHandle TriPiPromptExecHandle;

int  tripi_prompt_exec_submit(
    const TriPiPromptExecOps *ops,
    void *ops_user,
    const TriPiPromptModelCtx *model,
    const TriPiPromptPrepared *prep,
    const TriPiGenParams *gp,
    const TriPiReqOptions *opts,
    bool stream,
    uint64_t req_seq,
    TriPiPromptExecHandle **out_handle,
    char *err,
    size_t err_cap
);

int  tripi_prompt_exec_submit_ex(
    const TriPiPromptExecOps *ops,
    void *ops_user,
    const TriPiPromptModelCtx *model,
    const TriPiPromptPrepared *prep,
    const TriPiGenParams *gp,
    const TriPiReqOptions *opts,
    bool stream,
    uint64_t req_seq,
    TriPiPromptExecHandle **out_handle,
    TriPiPromptExecSubmitError *out_err_detail,
    char *err,
    size_t err_cap
);

int  tripi_prompt_exec_wake_fd(const TriPiPromptExecHandle *h);
int  tripi_prompt_exec_drain(TriPiPromptExecHandle *h, TriPiPromptDeltaCb cb, void *cb_user);
bool tripi_prompt_exec_is_done(const TriPiPromptExecHandle *h);
bool tripi_prompt_exec_was_cancelled(const TriPiPromptExecHandle *h);
void tripi_prompt_exec_cancel(TriPiPromptExecHandle *h, const char *reason);

int  tripi_prompt_exec_wait_completion(
    TriPiPromptExecHandle *h,
    TriPiPromptCompletionResult *out,
    char *err,
    size_t err_cap
);

void tripi_prompt_exec_release(TriPiPromptExecHandle *h);
void tripi_prompt_completion_free(TriPiPromptCompletionResult *res);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PROMPT_H */
