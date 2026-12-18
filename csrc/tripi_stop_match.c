/*
 * tripi_stop_match.c - Request-scoped stop-string matcher with explicit byte lengths.
 */
#include "tripi_stop_match.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

enum { TRIPI_STOP_LEGACY_SUFFIX_CAP = 256 };

static bool find_bytes(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) return false;
    if (nlen > hlen) return false;
    const char *cur = hay;
    size_t rem = hlen - nlen + 1u;
    unsigned char first = (unsigned char)needle[0];
    while (rem > 0) {
        const char *hit = (const char *)memchr(cur, (int)first, rem);
        if (!hit) return false;
        if (nlen == 1u || memcmp(hit + 1, needle + 1, nlen - 1u) == 0) return true;
        size_t adv = (size_t)(hit - cur) + 1u;
        cur += adv;
        rem -= adv;
    }
    return false;
}

static int ensure_cap(TriPiStopMatcher *m, size_t need) {
    if (need <= m->cap) return 0;
    size_t nc = (m->cap > 0) ? m->cap : 256u;
    while (nc < need) {
        if (nc > SIZE_MAX / 2u) {
            nc = need;
            break;
        }
        nc *= 2u;
    }
    char *nb = (char *)realloc(m->buf, nc);
    if (!nb) return -1;
    m->buf = nb;
    m->cap = nc;
    return 0;
}

int tripi_stop_match_init(TriPiStopMatcher *m, const char *const *stops, int n_stops, bool suffix_only) {
    if (!m) return -1;
    memset(m, 0, sizeof(*m));
    if (!stops || n_stops <= 0) return 0;

    int n_active = 0;
    size_t max_len = 0;
    for (int i = 0; i < n_stops; i++) {
        const char *s = stops[i];
        if (!s || !s[0]) continue;
        size_t sl = strlen(s);
        if (sl > (SIZE_MAX / 2u) - 1024u) return -1;
        if (sl > max_len) max_len = sl;
        n_active++;
    }
    if (n_active == 0) return 0;

    size_t *lens = (size_t *)calloc((size_t)n_stops, sizeof(size_t));
    if (!lens) return -1;
    for (int i = 0; i < n_stops; i++) {
        const char *s = stops[i];
        lens[i] = (s && s[0]) ? strlen(s) : 0u;
    }

    size_t keep_len = suffix_only ? (size_t)TRIPI_STOP_LEGACY_SUFFIX_CAP : (max_len - 1u);
    size_t init_cap = keep_len + 1024u;
    if (init_cap < keep_len) {
        free(lens);
        return -1;
    }
    char *buf = (char *)malloc(init_cap);
    if (!buf) {
        free(lens);
        return -1;
    }

    m->stops       = stops;
    m->stop_lens   = lens;
    m->n_stops     = n_stops;
    m->n_active    = n_active;
    m->max_len     = max_len;
    m->keep_len    = keep_len;
    m->buf         = buf;
    m->len         = 0;
    m->cap         = init_cap;
    m->suffix_only = suffix_only;
    return 0;
}

void tripi_stop_match_free(TriPiStopMatcher *m) {
    if (!m) return;
    free(m->buf);
    free(m->stop_lens);
    memset(m, 0, sizeof(*m));
}

void tripi_stop_match_reset(TriPiStopMatcher *m) {
    if (!m) return;
    m->len = 0;
}

int tripi_stop_match_seed(TriPiStopMatcher *m, const char *tail, size_t tail_len) {
    if (!m || m->n_active == 0 || !tail || tail_len == 0) return 0;
    size_t keep = (m->keep_len < tail_len) ? m->keep_len : tail_len;
    if (keep == 0) {
        m->len = 0;
        return 0;
    }
    if (ensure_cap(m, keep) != 0) return -1;
    memcpy(m->buf, tail + (tail_len - keep), keep);
    m->len = keep;
    return 0;
}

int tripi_stop_match_push(TriPiStopMatcher *m, const char *piece, size_t plen) {
    if (!m || m->n_active == 0 || !piece || plen == 0) return 0;

    if (m->suffix_only) {
        size_t cap = (size_t)TRIPI_STOP_LEGACY_SUFFIX_CAP;
        if (ensure_cap(m, cap) != 0) return -1;
        if (plen >= cap) {
            memcpy(m->buf, piece + (plen - cap), cap);
            m->len = cap;
        } else {
            if (m->len + plen > cap) {
                size_t drop = m->len + plen - cap;
                memmove(m->buf, m->buf + drop, m->len - drop);
                m->len -= drop;
            }
            memcpy(m->buf + m->len, piece, plen);
            m->len += plen;
        }
        for (int i = 0; i < m->n_stops; i++) {
            size_t sl = m->stop_lens[i];
            if (sl == 0) continue;
            if (sl <= m->len && memcmp(m->buf + m->len - sl, m->stops[i], sl) == 0) {
                return 1;
            }
        }
        return 0;
    }

    if (plen > SIZE_MAX - m->len) return -1;
    size_t need = m->len + plen;
    if (ensure_cap(m, need) != 0) return -1;
    memcpy(m->buf + m->len, piece, plen);
    m->len = need;

    for (int i = 0; i < m->n_stops; i++) {
        size_t sl = m->stop_lens[i];
        if (sl == 0) continue;
        if (find_bytes(m->buf, m->len, m->stops[i], sl)) {
            return 1;
        }
    }

    if (m->keep_len == 0) {
        m->len = 0;
    } else if (m->len > m->keep_len) {
        size_t drop = m->len - m->keep_len;
        memmove(m->buf, m->buf + drop, m->keep_len);
        m->len = m->keep_len;
    }
    return 0;
}

TriPiStopDecStatus tripi_stop_decode_token(
    TriPiStreamDecoder *sdec,
    TriPiStopMatcher *matcher,
    int32_t token_id,
    char *piece_buf,
    size_t piece_cap,
    size_t *out_plen
) {
    size_t plen = tripi_sdec_push(sdec, token_id, piece_buf, piece_cap);
    if (out_plen) *out_plen = plen;
    if (plen == 0 || !matcher || matcher->n_active == 0) return TRIPI_STOP_DEC_OK;
    int mrc = tripi_stop_match_push(matcher, piece_buf, plen);
    if (mrc > 0) return TRIPI_STOP_DEC_MATCH;
    if (mrc < 0) return TRIPI_STOP_DEC_ERR;
    return TRIPI_STOP_DEC_OK;
}
