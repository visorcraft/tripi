/*
 * tripi_stop_match.h - Private request-scoped stop-string matcher and
 *                      shared streaming decode+match helper.
 */
#ifndef TRIPI_STOP_MATCH_H
#define TRIPI_STOP_MATCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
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
    bool               suffix_only;/* legacy direct-mode compatibility flag */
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
int  tripi_stop_match_init(TriPiStopMatcher *m, const char *const *stops, int n_stops, bool suffix_only);

/* Free all owned buffers and zero the matcher (idempotent). */
void tripi_stop_match_free(TriPiStopMatcher *m);

/* Clear retained rolling suffix without releasing allocated buffers. */
void tripi_stop_match_reset(TriPiStopMatcher *m);

/* Seed retained rolling suffix from prior decoded text (used before handoff migration).
 * Returns 0 on success, -1 on allocation or size-overflow error.
 */
int  tripi_stop_match_seed(TriPiStopMatcher *m, const char *tail, size_t tail_len);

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

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_STOP_MATCH_H */
