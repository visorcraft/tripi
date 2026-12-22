/*
 * tripi_pld.h - Pure-C Two-Level Prompt Lookup Drafter (L1 local + L2 repo corpus).
 * Zero model memory, O(1) indexed 2-gram/3-gram suffix lookup, microseconds per step.
 */
#ifndef TRIPI_PLD_H
#define TRIPI_PLD_H

#include <stdbool.h>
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
 * Safe to call concurrently with generation: publishes an immutable ref-counted snapshot.
 * Blocked automatically when the PLD privacy guard is active (returns 0). */
int  tripi_pld_add_corpus_block(TriPiPld *pld, const int32_t *tokens, int n_tokens);
/* Privacy-aware L2 corpus insertion: when is_private is true (or PLD privacy guard is set),
 * private conversation tokens and compressed private tool outputs are NEVER inserted into
 * shared L2 caches (returns 0 and increments stats.private_corpus_blocked). */
int  tripi_pld_add_corpus_block_ex(TriPiPld *pld, const int32_t *tokens, int n_tokens, bool is_private);
void tripi_pld_clear_corpus(TriPiPld *pld);

/* Privacy guard for shared PLD instances: when active, refuses ALL shared L2 corpus insertions
 * and scrubs L1 token history on tripi_pld_end_request(). */
void tripi_pld_set_private(TriPiPld *pld, bool is_private);
bool tripi_pld_is_private(const TriPiPld *pld);

/* Pin / release the current immutable L2 corpus snapshot for request-boundary visibility.
 * tripi_pld_begin_request_ex(..., true) marks the request private so L1 history is scrubbed
 * on tripi_pld_end_request() and private tokens never leak across requests. */
void tripi_pld_begin_request(TriPiPld *pld);
void tripi_pld_begin_request_ex(TriPiPld *pld, bool is_private);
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
    uint64_t private_corpus_blocked;
} TriPiPldStats;

void tripi_pld_get_stats(const TriPiPld *pld, TriPiPldStats *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_PLD_H */
