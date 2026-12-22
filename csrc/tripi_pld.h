/*
 * tripi_pld.h - Pure-C Two-Level Prompt Lookup Drafter (L1 local + L2 repo corpus).
 * Zero model memory, O(1) indexed 2-gram/3-gram suffix lookup, microseconds per step.
 */
#ifndef TRIPI_PLD_H
#define TRIPI_PLD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TriPiPld TriPiPld;

/* Create a PLD drafter (min_ngram default 3, max_ngram default 12, min_proposal_len default 2). */
TriPiPld *tripi_pld_create(int min_ngram, int max_ngram, int min_proposal_len);
void      tripi_pld_destroy(TriPiPld *pld);

/* Reset L1 history (and optionally L2 corpus) and index initial prompt tokens. */
void tripi_pld_prefill(TriPiPld *pld, const int32_t *tokens, int n_tokens, int clear_corpus);

/* Append newly committed tokens to L1 history. */
void tripi_pld_commit(TriPiPld *pld, const int32_t *tokens, int n_tokens);

/* Add one L2 corpus token block (e.g. retrieved from Cortex-A520 MongrelDB).
 * Safe to call concurrently with generation: publishes an immutable ref-counted snapshot. */
int  tripi_pld_add_corpus_block(TriPiPld *pld, const int32_t *tokens, int n_tokens);
void tripi_pld_clear_corpus(TriPiPld *pld);

/* Pin / release the current immutable L2 corpus snapshot for request-boundary visibility. */
void tripi_pld_begin_request(TriPiPld *pld);
void tripi_pld_end_request(TriPiPld *pld);

/* Propose up to max_k continuation tokens given current token `cur`.
 * Returns number of drafted tokens (0 if miss).
 * out_source_opt: 1 = L1 local, 2 = L2 repo corpus, 0 = miss.
 */
int tripi_pld_propose(
    TriPiPld *pld,
    int32_t cur,
    int max_k,
    int32_t *out_draft,
    int *out_source_opt
);

/* Probe ONLY the pinned/published L2 corpus snapshot (never L1 prompt echoes).
 * Returns number of drafted tokens (0 if miss).
 */
int tripi_pld_propose_l2_only(
    TriPiPld *pld,
    int32_t cur,
    int max_k,
    int32_t *out_draft
);

typedef struct {
    uint64_t l1_proposals;
    uint64_t l1_proposed_tokens;
    uint64_t l2_proposals;
    uint64_t l2_proposed_tokens;
    uint64_t misses;
    int32_t  corpus_tokens;
} TriPiPldStats;

void tripi_pld_get_stats(const TriPiPld *pld, TriPiPldStats *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PLD_H */
