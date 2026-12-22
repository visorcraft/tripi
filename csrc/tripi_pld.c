/*
 * tripi_pld.c - Pure-C Two-Level Prompt Lookup Drafter (L1 local + L2 repo corpus).
 *
 * Thread-safety model:
 *   - L1 history is mutable and owned by the single active inference request.
 *   - L2 corpus blocks are published as immutable reference-counted snapshots under
 *     pub_mu. Concurrent recall ingestion allocates and indexes a new snapshot, swaps
 *     it into pld->published, and decrements the old snapshot's refcount.
 *   - tripi_pld_begin_request() pins pld->published into pld->pinned for the request
 *     lifetime (request-boundary visibility, zero lock contention during decode).
 */
#include "tripi_pld.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define PLD_HASH_BITS 16
#define PLD_HASH_SIZE (1u << PLD_HASH_BITS)
#define PLD_HASH_MASK (PLD_HASH_SIZE - 1u)
#define PLD_MAX_CANDS 48
#define PLD_MAX_CORPUS_BLOCKS 64
#define PLD_MAX_CORPUS_TOKENS 16384

typedef struct {
    int32_t *head;  /* [PLD_HASH_SIZE], -1 = empty */
    int32_t *next;  /* [node_cap], linked list of positions (newest first) */
    int32_t  cap;
} PosIndex;

typedef struct {
    atomic_int refcount;
    int32_t   *corp;
    int        corp_len;
    int        corp_real_tokens;
    PosIndex   idx2;
    PosIndex   idx3;
} PldCorpusSnapshot;

struct TriPiPld {
    int min_ngram;
    int max_ngram;
    int min_proposal_len;
    int bigram_max_span;

    /* L1 history (owned by active inference request) */
    int32_t *hist;
    int      hist_len;
    int      hist_cap;
    PosIndex l1_idx2;
    PosIndex l1_idx3;

    /* L2 corpus immutable ref-counted snapshots */
    pthread_mutex_t    pub_mu;
    PldCorpusSnapshot *published;
    PldCorpusSnapshot *pinned; /* non-NULL while inside begin_request..end_request */

    /* R2 Privacy guard: blocks private tokens/tool outputs from shared L2 & scrubs L1 */
    atomic_bool           is_private;
    bool                  request_private;
    atomic_uint_least64_t private_corpus_blocked;

    TriPiPldStats stats;
};

static inline uint32_t hash2(int32_t a, int32_t b) {
    uint64_t x = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x & PLD_HASH_MASK;
}

static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t x = ((uint64_t)(uint32_t)a * 0x9e3779b97f4a7c15ULL) ^
                 ((uint64_t)(uint32_t)b * 0xbf58476d1ce4e5b9ULL) ^
                 ((uint64_t)(uint32_t)c * 0x94d049bb133111ebULL);
    x ^= x >> 31;
    return (uint32_t)x & PLD_HASH_MASK;
}

static int pos_index_init(PosIndex *pi, int init_cap) {
    pi->head = (int32_t *)malloc(PLD_HASH_SIZE * sizeof(int32_t));
    pi->next = (int32_t *)malloc((size_t)(init_cap > 0 ? init_cap : 1) * sizeof(int32_t));
    pi->cap  = (init_cap > 0) ? init_cap : 1;
    if (!pi->head || !pi->next) {
        free(pi->head); free(pi->next);
        pi->head = NULL; pi->next = NULL; pi->cap = 0;
        return -1;
    }
    for (uint32_t i = 0; i < PLD_HASH_SIZE; i++) pi->head[i] = -1;
    return 0;
}

static void pos_index_clear(PosIndex *pi) {
    if (pi->head) {
        for (uint32_t i = 0; i < PLD_HASH_SIZE; i++) pi->head[i] = -1;
    }
}

static void pos_index_free(PosIndex *pi) {
    free(pi->head);
    free(pi->next);
    pi->head = NULL;
    pi->next = NULL;
    pi->cap  = 0;
}

static void pos_index_ensure(PosIndex *pi, int need) {
    if (need <= pi->cap) return;
    int ncap = pi->cap ? pi->cap : 1024;
    while (ncap < need) ncap *= 2;
    int32_t *nn = (int32_t *)realloc(pi->next, (size_t)ncap * sizeof(int32_t));
    if (!nn) return;
    pi->next = nn;
    pi->cap  = ncap;
}

static inline void pos_index_insert(PosIndex *pi, uint32_t bucket, int32_t pos) {
    if (!pi->head || !pi->next || pos < 0 || pos >= pi->cap) return;
    pi->next[pos] = pi->head[bucket];
    pi->head[bucket] = pos;
}

static void snapshot_release(PldCorpusSnapshot *snap) {
    if (!snap) return;
    if (atomic_fetch_sub_explicit(&snap->refcount, 1, memory_order_acq_rel) == 1) {
        free(snap->corp);
        pos_index_free(&snap->idx2);
        pos_index_free(&snap->idx3);
        free(snap);
    }
}

static PldCorpusSnapshot *snapshot_acquire_published(TriPiPld *pld) {
    pthread_mutex_lock(&pld->pub_mu);
    PldCorpusSnapshot *snap = pld->published;
    if (snap) atomic_fetch_add_explicit(&snap->refcount, 1, memory_order_relaxed);
    pthread_mutex_unlock(&pld->pub_mu);
    return snap;
}

static PldCorpusSnapshot *snapshot_build_append(const PldCorpusSnapshot *prev, const int32_t *tokens, int take) {
    int old_len  = prev ? prev->corp_len : 0;
    int old_real = prev ? prev->corp_real_tokens : 0;
    int new_len  = old_len + take + 1; /* +1 for -1 sentinel */

    PldCorpusSnapshot *s = (PldCorpusSnapshot *)calloc(1, sizeof(PldCorpusSnapshot));
    if (!s) return NULL;
    atomic_init(&s->refcount, 1);

    s->corp = (int32_t *)malloc((size_t)new_len * sizeof(int32_t));
    if (!s->corp || pos_index_init(&s->idx2, new_len) != 0 || pos_index_init(&s->idx3, new_len) != 0) {
        free(s->corp);
        pos_index_free(&s->idx2);
        pos_index_free(&s->idx3);
        free(s);
        return NULL;
    }

    if (prev && old_len > 0) {
        memcpy(s->corp, prev->corp, (size_t)old_len * sizeof(int32_t));
    }
    memcpy(s->corp + old_len, tokens, (size_t)take * sizeof(int32_t));
    s->corp[old_len + take] = -1; /* block boundary sentinel */
    s->corp_len = new_len;
    s->corp_real_tokens = old_real + take;

    /* Index all blocks respecting -1 sentinels */
    int run = 0;
    for (int i = 0; i < new_len; i++) {
        if (s->corp[i] < 0) {
            run = 0;
            continue;
        }
        if (run >= 1) pos_index_insert(&s->idx2, hash2(s->corp[i - 1], s->corp[i]), i);
        if (run >= 2) pos_index_insert(&s->idx3, hash3(s->corp[i - 2], s->corp[i - 1], s->corp[i]), i);
        run++;
    }
    return s;
}

static void pld_scrub_l1(TriPiPld *pld) {
    if (!pld) return;
    if (pld->hist && pld->hist_len > 0) {
        volatile int32_t *vp = (volatile int32_t *)pld->hist;
        int n = pld->hist_len;
        if (n > pld->hist_cap) n = pld->hist_cap;
        for (int i = 0; i < n; i++) vp[i] = 0;
    }
    pld->hist_len = 0;
    pos_index_clear(&pld->l1_idx2);
    pos_index_clear(&pld->l1_idx3);
}

TriPiPld *tripi_pld_create(int min_ngram, int max_ngram, int min_proposal_len) {
    TriPiPld *pld = (TriPiPld *)calloc(1, sizeof(TriPiPld));
    if (!pld) return NULL;
    pld->min_ngram        = (min_ngram >= 2) ? min_ngram : 2;
    pld->max_ngram        = (max_ngram >= pld->min_ngram) ? max_ngram : pld->min_ngram;
    pld->min_proposal_len = (min_proposal_len >= 1) ? min_proposal_len : 1;
    pld->bigram_max_span  = 3;
    atomic_init(&pld->is_private, false);
    atomic_init(&pld->private_corpus_blocked, 0u);

    pld->hist_cap = 4096;
    pld->hist     = (int32_t *)malloc((size_t)pld->hist_cap * sizeof(int32_t));
    if (!pld->hist ||
        pos_index_init(&pld->l1_idx2, pld->hist_cap) != 0 ||
        pos_index_init(&pld->l1_idx3, pld->hist_cap) != 0) {
        free(pld->hist);
        pos_index_free(&pld->l1_idx2);
        pos_index_free(&pld->l1_idx3);
        free(pld);
        return NULL;
    }
    pthread_mutex_init(&pld->pub_mu, NULL);
    return pld;
}

void tripi_pld_destroy(TriPiPld *pld) {
    if (!pld) return;
    pld_scrub_l1(pld);
    snapshot_release(pld->pinned);
    pld->pinned = NULL;
    pthread_mutex_lock(&pld->pub_mu);
    PldCorpusSnapshot *pub = pld->published;
    pld->published = NULL;
    pthread_mutex_unlock(&pld->pub_mu);
    snapshot_release(pub);
    pthread_mutex_destroy(&pld->pub_mu);

    free(pld->hist);
    pos_index_free(&pld->l1_idx2);
    pos_index_free(&pld->l1_idx3);
    free(pld);
}

void tripi_pld_set_private(TriPiPld *pld, bool is_private) {
    if (!pld) return;
    atomic_store_explicit(&pld->is_private, is_private, memory_order_release);
}

bool tripi_pld_is_private(const TriPiPld *pld) {
    if (!pld) return false;
    return atomic_load_explicit(&pld->is_private, memory_order_acquire);
}

void tripi_pld_begin_request_ex(TriPiPld *pld, bool is_private) {
    if (!pld) return;
    if (pld->request_private) {
        pld_scrub_l1(pld);
    }
    pld->request_private = is_private;
    snapshot_release(pld->pinned);
    pld->pinned = snapshot_acquire_published(pld);
}

void tripi_pld_begin_request(TriPiPld *pld) {
    tripi_pld_begin_request_ex(pld, false);
}

void tripi_pld_end_request(TriPiPld *pld) {
    if (!pld) return;
    snapshot_release(pld->pinned);
    pld->pinned = NULL;
    if (pld->request_private || atomic_load_explicit(&pld->is_private, memory_order_acquire)) {
        pld_scrub_l1(pld);
    }
    pld->request_private = false;
}

void tripi_pld_clear_corpus(TriPiPld *pld) {
    if (!pld) return;
    pthread_mutex_lock(&pld->pub_mu);
    PldCorpusSnapshot *old = pld->published;
    pld->published = NULL;
    pld->stats.corpus_tokens = 0;
    pthread_mutex_unlock(&pld->pub_mu);
    snapshot_release(old);
}

void tripi_pld_commit(TriPiPld *pld, const int32_t *tokens, int n_tokens) {
    if (!pld || !tokens || n_tokens <= 0) return;
    int need = pld->hist_len + n_tokens;
    if (need > pld->hist_cap) {
        int ncap = pld->hist_cap ? pld->hist_cap : 4096;
        while (ncap < need) ncap *= 2;
        int32_t *nh = (int32_t *)realloc(pld->hist, (size_t)ncap * sizeof(int32_t));
        if (!nh) return;
        pld->hist = nh;
        pld->hist_cap = ncap;
        pos_index_ensure(&pld->l1_idx2, ncap);
        pos_index_ensure(&pld->l1_idx3, ncap);
    }
    int start = pld->hist_len;
    memcpy(pld->hist + start, tokens, (size_t)n_tokens * sizeof(int32_t));
    pld->hist_len = need;

    for (int i = (start > 1 ? start : 1); i < need; i++) {
        pos_index_insert(&pld->l1_idx2, hash2(pld->hist[i - 1], pld->hist[i]), i);
        if (i >= 2) {
            pos_index_insert(&pld->l1_idx3, hash3(pld->hist[i - 2], pld->hist[i - 1], pld->hist[i]), i);
        }
    }
}

void tripi_pld_prefill(TriPiPld *pld, const int32_t *tokens, int n_tokens, int clear_corpus) {
    if (!pld) return;
    pld->hist_len = 0;
    pos_index_clear(&pld->l1_idx2);
    pos_index_clear(&pld->l1_idx3);
    if (clear_corpus) {
        tripi_pld_clear_corpus(pld);
        if (pld->pinned) {
            snapshot_release(pld->pinned);
            pld->pinned = NULL;
        }
    }
    if (tokens && n_tokens > 0) tripi_pld_commit(pld, tokens, n_tokens);
}

int tripi_pld_add_corpus_block_ex(TriPiPld *pld, const int32_t *tokens, int n_tokens, bool is_private) {
    if (!pld || !tokens || n_tokens < 2) return 0;
    if (is_private || atomic_load_explicit(&pld->is_private, memory_order_acquire)) {
        atomic_fetch_add_explicit(&pld->private_corpus_blocked, 1u, memory_order_relaxed);
        return 0;
    }

    pthread_mutex_lock(&pld->pub_mu);
    PldCorpusSnapshot *prev = pld->published;
    int cur_real = prev ? prev->corp_real_tokens : 0;
    int rem = PLD_MAX_CORPUS_TOKENS - cur_real;
    if (rem < 2) {
        pthread_mutex_unlock(&pld->pub_mu);
        return 0;
    }
    int take = (n_tokens < rem) ? n_tokens : rem;
    PldCorpusSnapshot *next = snapshot_build_append(prev, tokens, take);
    if (!next) {
        pthread_mutex_unlock(&pld->pub_mu);
        return 0;
    }
    pld->published = next;
    pld->stats.corpus_tokens = next->corp_real_tokens;
    pthread_mutex_unlock(&pld->pub_mu);

    snapshot_release(prev);
    return take;
}

int tripi_pld_add_corpus_block(TriPiPld *pld, const int32_t *tokens, int n_tokens) {
    return tripi_pld_add_corpus_block_ex(pld, tokens, n_tokens, false);
}

static int probe_index(
    const int32_t *src, int src_len,
    const PosIndex *idx2, const PosIndex *idx3,
    const int32_t *hist, int h_len, int32_t cur,
    int min_ng, int max_ng, int min_prop, int bigram_cap, int max_k,
    int32_t *out_draft
) {
    if (src_len < 2 || h_len + 1 < min_ng || max_k <= 0) return 0;

    /* 1. 3+ gram longest match (newest occurrence wins ties) */
    if (h_len >= 2 && max_ng >= 3 && idx3->head) {
        int32_t t0 = hist[h_len - 2], t1 = hist[h_len - 1];
        uint32_t b = hash3(t0, t1, cur);
        int best_pos = -1, best_mlen = 0;
        int checked = 0;
        for (int32_t p = idx3->head[b]; p >= 0 && checked < PLD_MAX_CANDS; p = idx3->next[p]) {
            if (p < 2 || p + 1 >= src_len) continue;
            if (src[p + 1] < 0) continue; /* sentinel */
            if (src[p] != cur || src[p - 1] != t1 || src[p - 2] != t0) continue;
            checked++;
            int mlen = 3;
            int lim = max_ng;
            if (p + 1 < lim) lim = p + 1;
            if (h_len + 1 < lim) lim = h_len + 1;
            while (mlen < lim && src[p - mlen] >= 0 && src[p - mlen] == hist[h_len - mlen]) {
                mlen++;
            }
            if (mlen > best_mlen) {
                best_mlen = mlen;
                best_pos  = p;
                if (mlen >= (max_ng < 8 ? max_ng : 8)) break;
            }
        }
        if (best_pos >= 0 && best_mlen >= (min_ng > 3 ? min_ng : 3)) {
            int got = 0;
            while (got < max_k && best_pos + 1 + got < src_len && src[best_pos + 1 + got] >= 0) {
                out_draft[got] = src[best_pos + 1 + got];
                got++;
            }
            if (got >= min_prop) return got;
        }
    }

    /* 2. 2-gram fallback if min_ngram <= 2 */
    if (min_ng <= 2 && h_len >= 1 && idx2->head) {
        int32_t t1 = hist[h_len - 1];
        uint32_t b = hash2(t1, cur);
        int cap_k = (max_k < bigram_cap) ? max_k : bigram_cap;
        int checked = 0;
        for (int32_t p = idx2->head[b]; p >= 0 && checked < PLD_MAX_CANDS; p = idx2->next[p]) {
            if (p < 1 || p + 1 >= src_len || src[p + 1] < 0) continue;
            if (src[p] != cur || src[p - 1] != t1) continue;
            checked++;
            int got = 0;
            while (got < cap_k && p + 1 + got < src_len && src[p + 1 + got] >= 0) {
                out_draft[got] = src[p + 1 + got];
                got++;
            }
            if (got >= min_prop) return got;
        }
    }
    return 0;
}

int tripi_pld_propose(
    TriPiPld *pld,
    int32_t cur,
    int max_k,
    int32_t *out_draft,
    int *out_source_opt
) {
    if (out_source_opt) *out_source_opt = 0;
    if (!pld || !out_draft || max_k <= 0) return 0;

    /* Probe L1 local prompt + output history first */
    int n = probe_index(
        pld->hist, pld->hist_len, &pld->l1_idx2, &pld->l1_idx3,
        pld->hist, pld->hist_len, cur,
        pld->min_ngram, pld->max_ngram, pld->min_proposal_len, pld->bigram_max_span, max_k,
        out_draft
    );
    if (n > 0) {
        pld->stats.l1_proposals++;
        pld->stats.l1_proposed_tokens += (uint64_t)n;
        if (out_source_opt) *out_source_opt = 1;
        return n;
    }

    /* Fallback to immutable ref-counted L2 corpus snapshot */
    PldCorpusSnapshot *snap = pld->pinned;
    bool temp_ref = false;
    if (!snap) {
        snap = snapshot_acquire_published(pld);
        temp_ref = (snap != NULL);
    }
    if (snap && snap->corp_len > 0) {
        n = probe_index(
            snap->corp, snap->corp_len, &snap->idx2, &snap->idx3,
            pld->hist, pld->hist_len, cur,
            pld->min_ngram, pld->max_ngram, pld->min_proposal_len, pld->bigram_max_span, max_k,
            out_draft
        );
        if (temp_ref) snapshot_release(snap);
        if (n > 0) {
            pld->stats.l2_proposals++;
            pld->stats.l2_proposed_tokens += (uint64_t)n;
            if (out_source_opt) *out_source_opt = 2;
            return n;
        }
    } else if (temp_ref) {
        snapshot_release(snap);
    }

    pld->stats.misses++;
    return 0;
}

int tripi_pld_propose_l2_only(
    TriPiPld *pld,
    int32_t cur,
    int max_k,
    int32_t *out_draft
) {
    if (!pld || !out_draft || max_k <= 0) return 0;

    PldCorpusSnapshot *snap = pld->pinned;
    bool temp_ref = false;
    if (!snap) {
        snap = snapshot_acquire_published(pld);
        temp_ref = (snap != NULL);
    }
    if (snap && snap->corp_len > 0) {
        int n = probe_index(
            snap->corp, snap->corp_len, &snap->idx2, &snap->idx3,
            pld->hist, pld->hist_len, cur,
            pld->min_ngram, pld->max_ngram, pld->min_proposal_len, pld->bigram_max_span, max_k,
            out_draft
        );
        if (temp_ref) snapshot_release(snap);
        if (n > 0) {
            pld->stats.l2_proposals++;
            pld->stats.l2_proposed_tokens += (uint64_t)n;
            return n;
        }
    } else if (temp_ref) {
        snapshot_release(snap);
    }

    pld->stats.misses++;
    return 0;
}

void tripi_pld_get_stats(const TriPiPld *pld, TriPiPldStats *out) {
    if (!pld || !out) return;
    *out = pld->stats;
    pthread_mutex_lock((pthread_mutex_t *)&pld->pub_mu);
    out->corpus_tokens = pld->published ? pld->published->corp_real_tokens : 0;
    pthread_mutex_unlock((pthread_mutex_t *)&pld->pub_mu);
    out->private_corpus_blocked = atomic_load_explicit(&pld->private_corpus_blocked, memory_order_relaxed);
}
