/*
 * tripi_stop_match.h - Private request-scoped stop-string matcher and
 *                      shared streaming decode+match helper.
 */
#ifndef TRIPI_STOP_MATCH_H
#define TRIPI_STOP_MATCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "tripi_engine_c.h"
#include "tripi_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *const *stops;      /* borrowed pointer array (valid for request lifetime) */
    size_t            *stop_lens;  /* owned array of active stop lengths, or NULL */
    int                n_stops;    /* number of entries in stops[] */
    int                n_active;   /* number of non-empty stop strings */
    size_t             max_len;    /* longest active stop string length in bytes */
    size_t             keep_len;   /* max bytes retained between pushes */
    char              *buf;        /* owned rolling window buffer, NULL when n_active == 0 */
    size_t             len;        /* valid bytes currently in buf */
    size_t             cap;        /* allocated capacity of buf */
} TriPiStopMatcher;

typedef enum {
    TRIPI_STOP_DEC_OK    = 0,
    TRIPI_STOP_DEC_MATCH = 1,
    TRIPI_STOP_DEC_ERR   = -1,
} TriPiStopDecStatus;

/* Initialize a request-scoped stop matcher borrowing stops[0..n_stops-1].
 * Skips allocation when there are no non-empty stops.
 * Returns 0 on success, -1 on invalid size arithmetic or allocation failure.
 */
int  tripi_stop_match_init(TriPiStopMatcher *m, const char *const *stops, int n_stops);

/* Free all owned buffers and zero the matcher (idempotent). */
void tripi_stop_match_free(TriPiStopMatcher *m);

/* Clear retained rolling suffix without releasing allocated buffers. */
void tripi_stop_match_reset(TriPiStopMatcher *m);

/* Feed decoded bytes into the matcher.
 * Returns 1 if a stop matched, 0 if no stop matched, -1 on allocation/overflow error.
 */
int  tripi_stop_match_push(TriPiStopMatcher *m, const char *piece, size_t plen);

/* Shared streaming UTF-8 decode + stop-string check for one token ID.
 * Writes decoded bytes into piece_buf[0..*out_plen-1] (null-terminated if piece_cap > 0).
 */
TriPiStopDecStatus tripi_stop_decode_token(
    TriPiStreamDecoder *sdec,
    TriPiStopMatcher *matcher,
    int32_t token_id,
    char *piece_buf,
    size_t piece_cap,
    size_t *out_plen
);

/* Private emission state handoff for single-stream -> continuous-batch live migration. */
struct TriPiMkkvAttnSculpt;
typedef struct {
    TriPiStreamDecoder *sdec;
    TriPiStopMatcher   *stop_matcher;
    const int32_t      *literal_hint_ids; /* optional flat -1-delimited hint token blocks (Tier 2 #10) */
    int32_t             literal_hint_len;
    /* p10b optional live post-citation cite-lock state (NULL = disabled) */
    const struct TriPiMkkvAttnSculpt *mkkv_attn_sculpt;
    int32_t                           mkkv_doc_tokens;
    int32_t                           mkkv_pos_offset;
    bool                             *out_cite_lock_triggered;
    char                             *out_cited_chunk_id; /* caller buffer >= 33 bytes */
} TriPiGenEmitHandoff;

/* Private generation entry point carrying optional caller-owned decoder/matcher state. */
int tripi_engine_generate_embeds_handoff(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    const float *prompt_embeds_opt,
    int n_prompt,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

/* Private generation entry point supporting bounded-KV Gemma-4 single-stream prefix resume. */
int tripi_engine_generate_gemma4_resume(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int resume_pos,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

/* Private generation entry point running ALL prompt_ids[0..n_prompt) on top of
 * pre-injected Gemma-4 KV state at kv_injected_pos (Tier 2 #8 MKKV v2). */
int tripi_engine_generate_gemma4_from_kv(
    TriPiEngine *eng,
    const int32_t *prompt_ids,
    int n_prompt,
    int kv_injected_pos,
    const TriPiGenParams *params,
    TriPiTokenCallback cb,
    void *cb_user,
    TriPiYieldCheck yield_fn,
    void *yield_user,
    uint64_t *io_rng_state,
    TriPiGenEmitHandoff *handoff_opt,
    int32_t **out_ids_opt,
    int *out_n_ids_opt,
    TriPiGenStats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_STOP_MATCH_H */
