/*
 * tripi_tokenizer.c - Pure-C GGUF tokenizer (BPE, SPM-BPE, SentencePiece Viterbi,
 * byte fallback, special tokens, UTF-8 streaming decoder, and chat templates).
 */
#define _GNU_SOURCE
#include "tripi_tokenizer.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char SPIECE_UNDERLINE[3] = { (char)0xE2, (char)0x96, (char)0x81 };

static const char *const KNOWN_SPECIALS[] = {
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|startoftext|>",
    "<|begin_of_text|>", "<|end_of_text|>",
    "<|start_header_id|>", "<|end_header_id|>",
    "<|eot_id|>", "<|eom_id|>",
    "<start_of_turn>", "<end_of_turn>",
    "<|turn>", "<turn|>", "<|think|>", "<|thought>", "<thought|>",
    "<|channel>", "<channel|>",
    "<think>", "</think>", "<tool_call>", "</tool_call>",
    "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
    "<|image>", "<|image|>", "<image|>", "<|video>", "<video|>",
    "<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>", "<|call|>",
    "<|eot|>", "<|eom|>", "<|finetune_right_pad|>", "<|patch|>",
    "<|image_start|>", "<|image_end|>", "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>",
    "<bos>", "<eos>", "<s>", "</s>",
    NULL
};

static const char *const KNOWN_EOS_STRS[] = {
    "<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>", "<|eot|>",
    "<end_of_turn>", "<turn|>", "<|return|>", "</s>", "<eos>",
    NULL
};

static const char *const PRESERVE_IN_TEXT[] = {
    "<think>", "</think>", "<|thought>", "<thought|>", "<tool_call>", "</tool_call>", NULL
};

typedef struct {
    char    *str;
    uint32_t len;
    int32_t  id;
} SpecialTok;

typedef struct {
    const char *a;
    uint32_t    alen;
    const char *b;
    uint32_t    blen;
    int32_t     rank;
} MergeEntry;

struct TriPiTokenizer {
    char          arch[64];
    char          pre[64];
    char          default_template[32];
    TriPiTokMode  mode;
    bool          use_inkling2_pre;
    int32_t       vocab_size;

    /* Owned contiguous token strings (copied from GGUF so tokenizer is independent of GGUF lifetime) */
    char         *str_pool;
    uint32_t     *tok_off;
    uint32_t     *tok_len;
    float        *scores;      /* optional [vocab_size] */
    int32_t      *tok_types;   /* optional [vocab_size] */

    /* Vocab hash table: 1-based token_id + 1 (0 = empty) */
    int32_t      *t2i_hash;
    uint32_t      t2i_mask;

    /* Merge rank hash table */
    char         *merge_pool;
    MergeEntry   *merges;
    uint32_t      n_merges;
    uint32_t     *merge_hash;  /* 1-based index into merges[] */
    uint32_t      merge_mask;

    /* Byte fallback (<0x00>..<0xFF>) */
    int32_t       byte_val_to_id[256];
    int16_t      *byte_id_to_val; /* [vocab_size], -1 if not a byte token */

    /* GPT-2 byte <-> unicode tables */
    char          b2u_utf8[256][4];
    uint8_t       b2u_len[256];
    int16_t       u2b[512];       /* codepoint < 512 -> byte val or -1 */

    /* Special & EOS sets */
    SpecialTok   *specials;
    uint32_t      n_specials;
    uint8_t       special_first_byte[256];
    uint8_t      *is_special_id;  /* [vocab_size] */
    uint8_t      *is_eos_id;      /* [vocab_size] */
    uint8_t      *skip_decode_id; /* [vocab_size] */

    /* SPM Viterbi helpers (F13: compact open-addressed byte trie) */
    uint32_t      max_spm_bytes;
    uint64_t     *spm_trie_edges; /* ((uint64_t)parent << 32) | ((uint64_t)byte << 24) | child; 0 = empty */
    uint32_t      spm_trie_mask;
    int32_t      *spm_trie_tok;   /* [spm_trie_nodes]: first-occurrence valid tok_id or -1 */
    uint32_t      spm_trie_nodes;

    int32_t       bos_id;
    int32_t       eos_id;
    int32_t       eot_id;
    int32_t       pad_id;
    int32_t       unk_id;
    int32_t       mask_id;
    bool          add_bos;
    bool          add_space_prefix;
    bool          spm_is_bpe;  /* SentencePiece BPE by scores[] (-rank), e.g. llama/mistral/nanbeige/ernie */
};

static inline uint64_t fnv1a_mem(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t fnv1a_pair(const char *a, uint32_t al, const char *b, uint32_t bl) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < al; i++) { h ^= (uint8_t)a[i]; h *= 1099511628211ULL; }
    h ^= 0xFFu; h *= 1099511628211ULL;
    for (uint32_t i = 0; i < bl; i++) { h ^= (uint8_t)b[i]; h *= 1099511628211ULL; }
    return h;
}

static uint32_t next_pow2(uint64_t v) {
    uint64_t p = 16;
    while (p < v && p < (1ULL << 30)) p <<= 1;
    return (uint32_t)p;
}

static int utf8_encode_cp(uint32_t cp, char out[4]) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp < 0x10000) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    } else {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
}

/* Decode one UTF-8 codepoint from s[0..rem-1], returning bytes consumed (>=1). */
static inline size_t utf8_decode_one(const char *s, size_t rem, uint32_t *out_cp) {
    uint8_t c0 = (uint8_t)s[0];
    if (c0 < 0x80) {
        *out_cp = c0;
        return 1;
    }
    if ((c0 & 0xE0) == 0xC0 && rem >= 2 && (((uint8_t)s[1] & 0xC0) == 0x80)) {
        *out_cp = ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)((uint8_t)s[1] & 0x3F);
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0 && rem >= 3 &&
        (((uint8_t)s[1] & 0xC0) == 0x80) && (((uint8_t)s[2] & 0xC0) == 0x80)) {
        *out_cp = ((uint32_t)(c0 & 0x0F) << 12) |
                  ((uint32_t)((uint8_t)s[1] & 0x3F) << 6) |
                  (uint32_t)((uint8_t)s[2] & 0x3F);
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0 && rem >= 4 &&
        (((uint8_t)s[1] & 0xC0) == 0x80) && (((uint8_t)s[2] & 0xC0) == 0x80) &&
        (((uint8_t)s[3] & 0xC0) == 0x80)) {
        *out_cp = ((uint32_t)(c0 & 0x07) << 18) |
                  ((uint32_t)((uint8_t)s[1] & 0x3F) << 12) |
                  ((uint32_t)((uint8_t)s[2] & 0x3F) << 6) |
                  (uint32_t)((uint8_t)s[3] & 0x3F);
        return 4;
    }
    *out_cp = 0xFFFDu;
    return 1;
}

static void init_gpt2_byte_tables(TriPiTokenizer *tok) {
    uint8_t in_direct[256] = {0};
    for (int i = 0; i < 512; i++) tok->u2b[i] = -1;
    for (int b = '!'; b <= '~'; b++) in_direct[b] = 1;
    for (int b = 0xA1; b <= 0xAC; b++) in_direct[b] = 1;
    for (int b = 0xAE; b <= 0xFF; b++) in_direct[b] = 1;

    uint32_t next_cp = 256;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = in_direct[b] ? (uint32_t)b : next_cp++;
        tok->b2u_len[b] = (uint8_t)utf8_encode_cp(cp, tok->b2u_utf8[b]);
        if (cp < 512) tok->u2b[cp] = (int16_t)b;
    }
}

static inline int32_t tok_lookup(const TriPiTokenizer *tok, const char *s, uint32_t len) {
    uint32_t slot = (uint32_t)fnv1a_mem(s, len) & tok->t2i_mask;
    while (tok->t2i_hash[slot] != 0) {
        int32_t id = tok->t2i_hash[slot] - 1;
        if (tok->tok_len[id] == len && memcmp(tok->str_pool + tok->tok_off[id], s, len) == 0) {
            return id;
        }
        slot = (slot + 1) & tok->t2i_mask;
    }
    return -1;
}

static inline int32_t tok_lookup_merge(
    const TriPiTokenizer *tok, const char *a, uint32_t al, const char *b, uint32_t bl
) {
    if (!tok->merge_hash) return -1;
    uint32_t slot = (uint32_t)fnv1a_pair(a, al, b, bl) & tok->merge_mask;
    while (tok->merge_hash[slot] != 0) {
        const MergeEntry *me = &tok->merges[tok->merge_hash[slot] - 1];
        if (me->alen == al && me->blen == bl &&
            memcmp(me->a, a, al) == 0 && memcmp(me->b, b, bl) == 0) {
            return me->rank;
        }
        slot = (slot + 1) & tok->merge_mask;
    }
    return -1;
}

static int parse_hex_byte_token(const char *s, uint32_t len) {
    /* Exact match for "<0xXX>" */
    if (len != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return -1;
    int hi = -1, lo = -1;
    for (int k = 0; k < 2; k++) {
        char c = s[3 + k];
        int v = -1;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') v = 10 + (c - 'A');
        if (v < 0) return -1;
        if (k == 0) hi = v; else lo = v;
    }
    return (hi << 4) | lo;
}

static int cmp_special_desc(const void *pa, const void *pb) {
    const SpecialTok *a = (const SpecialTok *)pa;
    const SpecialTok *b = (const SpecialTok *)pb;
    if (a->len != b->len) return (b->len > a->len) ? 1 : -1;
    return strcmp(a->str, b->str);
}

static bool str_in_list(const char *s, const char *const *lst) {
    for (int i = 0; lst[i] != NULL; i++) {
        if (strcmp(s, lst[i]) == 0) return true;
    }
    return false;
}

static bool arch_default_add_bos(const char *arch, TriPiTokMode mode) {
    if (strcmp(arch, "llama") == 0 || strcmp(arch, "gemma4") == 0 || strcmp(arch, "ernie4_5") == 0 ||
        strcmp(arch, "nanbeige") == 0 || strcmp(arch, "zaya1") == 0 ||
        strcmp(arch, "muse-glimmer") == 0 || strcmp(arch, "muse_glimmer") == 0) return true;
    if (strcmp(arch, "qwen2") == 0 || strcmp(arch, "qwen3") == 0 || strcmp(arch, "qwen3moe") == 0 ||
        strcmp(arch, "qwen35") == 0 || strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen4exp") == 0 ||
        strcmp(arch, "quokka") == 0 || strcmp(arch, "smallthinker") == 0 || strcmp(arch, "lfm2moe") == 0 ||
        strcmp(arch, "lfm3") == 0 || strcmp(arch, "flung") == 0 || strcmp(arch, "gpt-oss") == 0) {
        return false;
    }
    return (mode == TRIPI_TOK_MODE_SPM || mode == TRIPI_TOK_MODE_SPM_BPE);
}

TriPiTokenizer *tripi_tok_from_gguf(const TriPiGguf *g) {
    if (!g) return NULL;
    const TriPiGgufKv *kv_tok = tripi_gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (!kv_tok || kv_tok->vtype != TRIPI_GGUF_TYPE_ARRAY ||
        kv_tok->v.arr.elem_type != TRIPI_GGUF_TYPE_STRING || kv_tok->v.arr.count == 0) {
        fprintf(stderr, "tripi_tok: missing tokenizer.ggml.tokens\n");
        return NULL;
    }

    TriPiTokenizer *tok = (TriPiTokenizer *)calloc(1, sizeof(TriPiTokenizer));
    if (!tok) return NULL;
    snprintf(tok->arch, sizeof(tok->arch), "%s", tripi_gguf_arch(g));
    for (char *p = tok->arch; *p; p++) *p = (char)tolower((unsigned char)*p);
    snprintf(tok->pre, sizeof(tok->pre), "%s", tripi_gguf_get_str(g, "tokenizer.ggml.pre", ""));
    for (char *p = tok->pre; *p; p++) *p = (char)tolower((unsigned char)*p);
    const char *gguf_ct = tripi_gguf_get_str(g, "tokenizer.chat_template", NULL);
    snprintf(tok->default_template, sizeof(tok->default_template), "%s",
             tripi_chat_detect_template(tok->arch, gguf_ct, NULL));
    tok->use_inkling2_pre = (strcmp(tok->pre, "inkling2") == 0 ||
                             strcmp(tok->pre, "llama4") == 0 ||
                             strcmp(tok->arch, "muse-glimmer") == 0 ||
                             strcmp(tok->arch, "muse_glimmer") == 0);

    int32_t V = (int32_t)kv_tok->v.arr.count;
    tok->vocab_size = V;
    init_gpt2_byte_tables(tok);
    for (int i = 0; i < 256; i++) tok->byte_val_to_id[i] = -1;

    /* Pack all token strings into one contiguous pool */
    size_t pool_bytes = 0;
    for (int32_t i = 0; i < V; i++) pool_bytes += kv_tok->v.arr.data.strs[i].len + 1;
    tok->str_pool = (char *)malloc(pool_bytes ? pool_bytes : 1);
    tok->tok_off  = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    tok->tok_len  = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    tok->byte_id_to_val = (int16_t *)malloc((size_t)V * sizeof(int16_t));
    tok->is_special_id  = (uint8_t *)calloc((size_t)V, 1);
    tok->is_eos_id      = (uint8_t *)calloc((size_t)V, 1);
    tok->skip_decode_id = (uint8_t *)calloc((size_t)V, 1);
    if (!tok->str_pool || !tok->tok_off || !tok->tok_len || !tok->byte_id_to_val ||
        !tok->is_special_id || !tok->is_eos_id || !tok->skip_decode_id) {
        tripi_tok_free(tok);
        return NULL;
    }

    uint32_t tsz = next_pow2((uint64_t)V * 2 + 16);
    tok->t2i_hash = (int32_t *)calloc(tsz, sizeof(int32_t));
    if (!tok->t2i_hash) { tripi_tok_free(tok); return NULL; }
    tok->t2i_mask = tsz - 1;

    bool has_spiece = false;
    bool has_gpt2_space = false;
    size_t off = 0;
    for (int32_t i = 0; i < V; i++) {
        const TriPiGgufStr *s = &kv_tok->v.arr.data.strs[i];
        tok->tok_off[i] = (uint32_t)off;
        tok->tok_len[i] = s->len;
        if (s->len > 0) memcpy(tok->str_pool + off, s->data, s->len);
        tok->str_pool[off + s->len] = '\0';
        off += s->len + 1;

        /* Insert first occurrence into t2i */
        uint32_t slot = (uint32_t)fnv1a_mem(s->data, s->len) & tok->t2i_mask;
        bool dup = false;
        while (tok->t2i_hash[slot] != 0) {
            int32_t eid = tok->t2i_hash[slot] - 1;
            if (tok->tok_len[eid] == s->len && memcmp(tok->str_pool + tok->tok_off[eid], s->data, s->len) == 0) {
                dup = true;
                break;
            }
            slot = (slot + 1) & tok->t2i_mask;
        }
        if (!dup) tok->t2i_hash[slot] = i + 1;

        int bv = parse_hex_byte_token(s->data, s->len);
        tok->byte_id_to_val[i] = (int16_t)bv;
        if (bv >= 0 && tok->byte_val_to_id[bv] < 0) tok->byte_val_to_id[bv] = i;

        if (s->len >= 3 && memcmp(s->data, SPIECE_UNDERLINE, 3) == 0) has_spiece = true;
        if (!has_gpt2_space && s->len >= 2) {
            /* Check for U+0120 (\xC4\xA0) */
            for (uint32_t k = 0; k + 1 < s->len; k++) {
                if ((uint8_t)s->data[k] == 0xC4 && (uint8_t)s->data[k + 1] == 0xA0) {
                    has_gpt2_space = true;
                    break;
                }
            }
        }
    }

    /* Optional scores & token_type */
    const TriPiGgufKv *kv_sc = tripi_gguf_find_kv(g, "tokenizer.ggml.scores");
    if (kv_sc && kv_sc->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_sc->v.arr.count == (uint64_t)V) {
        tok->scores = (float *)malloc((size_t)V * sizeof(float));
        if (tok->scores) {
            for (int32_t i = 0; i < V; i++) tok->scores[i] = (float)tripi_gguf_arr_f64(&kv_sc->v.arr, (uint64_t)i);
        }
    }
    const TriPiGgufKv *kv_tt = tripi_gguf_find_kv(g, "tokenizer.ggml.token_type");
    if (kv_tt && kv_tt->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_tt->v.arr.count == (uint64_t)V) {
        tok->tok_types = (int32_t *)malloc((size_t)V * sizeof(int32_t));
        if (tok->tok_types) {
            for (int32_t i = 0; i < V; i++) tok->tok_types[i] = (int32_t)tripi_gguf_arr_i64(&kv_tt->v.arr, (uint64_t)i);
        }
    }

    /* Optional BPE merges */
    const TriPiGgufKv *kv_m = tripi_gguf_find_kv(g, "tokenizer.ggml.merges");
    if (kv_m && kv_m->vtype == TRIPI_GGUF_TYPE_ARRAY &&
        kv_m->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING && kv_m->v.arr.count > 0) {
        uint64_t nm = kv_m->v.arr.count;
        size_t mbytes = 0;
        for (uint64_t i = 0; i < nm; i++) mbytes += kv_m->v.arr.data.strs[i].len + 1;
        tok->merge_pool = (char *)malloc(mbytes ? mbytes : 1);
        tok->merges = (MergeEntry *)calloc((size_t)nm, sizeof(MergeEntry));
        uint32_t msz = next_pow2(nm * 2 + 16);
        tok->merge_hash = (uint32_t *)calloc(msz, sizeof(uint32_t));
        if (!tok->merge_pool || !tok->merges || !tok->merge_hash) { tripi_tok_free(tok); return NULL; }
        tok->merge_mask = msz - 1;
        size_t moff = 0;
        uint32_t valid = 0;
        for (uint64_t i = 0; i < nm; i++) {
            const TriPiGgufStr *ms = &kv_m->v.arr.data.strs[i];
            const char *sp = (const char *)memchr(ms->data, ' ', ms->len);
            if (!sp || sp == ms->data || (size_t)(sp - ms->data + 1) >= ms->len) continue;
            /* Ignore merges with >1 space (matches Python `len(parts) == 2`) */
            size_t al = (size_t)(sp - ms->data);
            size_t bl = ms->len - al - 1;
            if (memchr(sp + 1, ' ', bl) != NULL) continue;
            char *dst = tok->merge_pool + moff;
            memcpy(dst, ms->data, ms->len);
            dst[ms->len] = '\0';
            moff += ms->len + 1;
            MergeEntry *me = &tok->merges[valid];
            me->a    = dst;
            me->alen = (uint32_t)al;
            me->b    = dst + al + 1;
            me->blen = (uint32_t)bl;
            me->rank = (int32_t)i;
            uint32_t slot = (uint32_t)fnv1a_pair(me->a, me->alen, me->b, me->blen) & tok->merge_mask;
            bool exists = false;
            while (tok->merge_hash[slot] != 0) {
                const MergeEntry *e = &tok->merges[tok->merge_hash[slot] - 1];
                if (e->alen == me->alen && e->blen == me->blen &&
                    memcmp(e->a, me->a, e->alen) == 0 && memcmp(e->b, me->b, e->blen) == 0) {
                    exists = true;
                    break;
                }
                slot = (slot + 1) & tok->merge_mask;
            }
            if (!exists) {
                tok->merge_hash[slot] = valid + 1;
                valid++;
            }
        }
        tok->n_merges = valid;
    }

    /* Mode detection matching tripi/serving/tokenizer.py */
    const char *mtype = tripi_gguf_get_str(g, "tokenizer.ggml.model", "auto");
    if (strcasecmp(mtype, "gpt2") == 0 || strcasecmp(mtype, "bpe") == 0) {
        tok->mode = TRIPI_TOK_MODE_BPE;
    } else if (strcasecmp(mtype, "llama") == 0 || strcasecmp(mtype, "spm") == 0 ||
               strcasecmp(mtype, "sentencepiece") == 0 ||
               strcasecmp(mtype, "gemma4") == 0 || strcasecmp(mtype, "gemma3n") == 0) {
        tok->mode = (tok->n_merges > 0) ? TRIPI_TOK_MODE_SPM_BPE : TRIPI_TOK_MODE_SPM;
    } else {
        if (has_spiece && !has_gpt2_space) {
            tok->mode = (tok->n_merges > 0) ? TRIPI_TOK_MODE_SPM_BPE : TRIPI_TOK_MODE_SPM;
        } else if (tok->n_merges > 0 || has_gpt2_space) {
            tok->mode = TRIPI_TOK_MODE_BPE;
        } else {
            tok->mode = TRIPI_TOK_MODE_SPM;
        }
    }

    if (tripi_gguf_has_kv(g, "tokenizer.ggml.add_space_prefix")) {
        tok->add_space_prefix = tripi_gguf_get_bool(g, "tokenizer.ggml.add_space_prefix", false);
    } else if (strcasecmp(mtype, "gemma4") == 0 || strcasecmp(mtype, "gemma3n") == 0 ||
               strcmp(tok->arch, "gemma4") == 0 || strcmp(tok->arch, "gemma3n") == 0) {
        tok->add_space_prefix = false;
    } else {
        tok->add_space_prefix = (tok->mode == TRIPI_TOK_MODE_SPM || tok->mode == TRIPI_TOK_MODE_SPM_BPE);
    }

    tok->bos_id = (int32_t)tripi_gguf_get_i64(g, "tokenizer.ggml.bos_token_id", -1);
    tok->eos_id = (int32_t)tripi_gguf_get_i64(g, "tokenizer.ggml.eos_token_id", -1);
    tok->eot_id = (int32_t)tripi_gguf_get_i64(g, "tokenizer.ggml.eot_token_id", -1);
    tok->pad_id = (int32_t)tripi_gguf_get_i64(g, "tokenizer.ggml.padding_token_id", -1);
    tok->mask_id = (int32_t)tripi_gguf_get_i64(g, "tokenizer.ggml.mask_token_id", -1);
    int32_t unk = (int32_t)tripi_gguf_get_i64(g, "tokenizer.ggml.unknown_token_id", 0);
    tok->unk_id = (unk >= 0 && unk < V) ? unk : 0;

    if (tripi_gguf_has_kv(g, "tokenizer.ggml.add_bos_token")) {
        tok->add_bos = tripi_gguf_get_bool(g, "tokenizer.ggml.add_bos_token", false) && (tok->bos_id >= 0);
    } else {
        tok->add_bos = arch_default_add_bos(tok->arch, tok->mode) && (tok->bos_id >= 0);
    }

    /* Special tokens & EOS set */
    uint8_t *is_ctrl = (uint8_t *)calloc((size_t)V, 1);
    if (tok->tok_types) {
        for (int32_t i = 0; i < V; i++) {
            if ((tok->tok_types[i] == 3 || tok->tok_types[i] == 4) && tok->tok_len[i] > 0) {
                tok->is_special_id[i] = 1;
                if (tok->tok_types[i] == 3) is_ctrl[i] = 1;
            }
        }
    }
    for (int i = 0; KNOWN_SPECIALS[i] != NULL; i++) {
        int32_t id = tok_lookup(tok, KNOWN_SPECIALS[i], (uint32_t)strlen(KNOWN_SPECIALS[i]));
        if (id >= 0) tok->is_special_id[id] = 1;
    }
    if (tok->bos_id >= 0 && tok->bos_id < V && tok->tok_len[tok->bos_id] > 0) {
        tok->is_special_id[tok->bos_id] = 1;
        is_ctrl[tok->bos_id] = 1;
    }
    if (tok->eos_id >= 0 && tok->eos_id < V && tok->tok_len[tok->eos_id] > 0) {
        tok->is_special_id[tok->eos_id] = 1;
        is_ctrl[tok->eos_id] = 1;
    }

    if (tok->eos_id >= 0 && tok->eos_id < V) tok->is_eos_id[tok->eos_id] = 1;
    if (tok->eot_id >= 0 && tok->eot_id < V) tok->is_eos_id[tok->eot_id] = 1;
    for (int i = 0; KNOWN_EOS_STRS[i] != NULL; i++) {
        int32_t id = tok_lookup(tok, KNOWN_EOS_STRS[i], (uint32_t)strlen(KNOWN_EOS_STRS[i]));
        if (id >= 0) tok->is_eos_id[id] = 1;
    }

    uint32_t n_sp = 0;
    for (int32_t i = 0; i < V; i++) {
        if (tok->is_special_id[i]) n_sp++;
        if (is_ctrl[i] || tok->is_eos_id[i]) tok->skip_decode_id[i] = 1;
    }
    if (tok->pad_id >= 0 && tok->pad_id < V) tok->skip_decode_id[tok->pad_id] = 1;

    if (n_sp > 0) {
        tok->specials = (SpecialTok *)calloc(n_sp, sizeof(SpecialTok));
        uint32_t k = 0;
        for (int32_t i = 0; i < V; i++) {
            if (!tok->is_special_id[i]) continue;
            const char *sp = tok->str_pool + tok->tok_off[i];
            tok->specials[k].str = (char *)sp;
            tok->specials[k].len = tok->tok_len[i];
            tok->specials[k].id  = i;
            tok->special_first_byte[(uint8_t)sp[0]] = 1;
            if (str_in_list(sp, PRESERVE_IN_TEXT)) {
                tok->skip_decode_id[i] = 0;
            } else if ((strcmp(tok->pre, "inkling2") == 0 ||
                        strcmp(tok->arch, "muse-glimmer") == 0 ||
                        strcmp(tok->arch, "muse_glimmer") == 0) &&
                       (strcmp(sp, "<|start|>") == 0 ||
                        strcmp(sp, "<|message|>") == 0 ||
                        strcmp(sp, "<|eom|>") == 0)) {
                tok->skip_decode_id[i] = 0;
            } else if (str_in_list(sp, KNOWN_SPECIALS)) {
                tok->skip_decode_id[i] = 1;
            }
            k++;
        }
        tok->n_specials = k;
        qsort(tok->specials, tok->n_specials, sizeof(SpecialTok), cmp_special_desc);
    }
    free(is_ctrl);

    /* Detect SentencePiece BPE-by-score (llama.cpp LLAMA_VOCAB_TYPE_SPM: scores are -merge_rank).
     * Unigram Viterbi is only used for t5/ugm models or small log-prob tables without BPE rank scores. */
    if (tok->mode == TRIPI_TOK_MODE_SPM && tok->scores) {
        float min_sc = 0.0f;
        for (int32_t i = 0; i < V; i++) {
            if (tok->scores[i] < min_sc) min_sc = tok->scores[i];
        }
        bool is_ugm = (strcasecmp(mtype, "t5") == 0 || strcasecmp(mtype, "ugm") == 0 ||
                       strcasecmp(mtype, "unigram") == 0);
        if (!is_ugm && (strcasecmp(mtype, "llama") == 0 || min_sc < -100.0f)) {
            tok->spm_is_bpe = true;
        }
    }

    /* SPM max byte length + compact open-addressed byte trie (F13, Unigram Viterbi only) */
    tok->max_spm_bytes = 1;
    if (tok->mode == TRIPI_TOK_MODE_SPM && !tok->spm_is_bpe) {
        size_t tot_spm_bytes = 0;
        for (int32_t i = 0; i < V; i++) {
            if (tok->tok_len[i] == 0 || tok->byte_id_to_val[i] >= 0) continue;
            if (tok->tok_types && tok->tok_types[i] == 3) continue;
            if (tok->tok_len[i] > tok->max_spm_bytes) tok->max_spm_bytes = tok->tok_len[i];
            if (tok->tok_len[i] <= 128) tot_spm_bytes += tok->tok_len[i];
        }
        if (tok->max_spm_bytes > 128) tok->max_spm_bytes = 128;

        /* Build open-addressed byte trie: node 1 = root, child in [2..16777215], edge==0 empty. */
        uint32_t est_nodes = (uint32_t)(tot_spm_bytes < (size_t)V * 3u ? tot_spm_bytes + 64u : (size_t)V * 3u + 64u);
        if (est_nodes < 1024u) est_nodes = 1024u;
        uint32_t node_cap = est_nodes;
        uint32_t edge_cap = next_pow2((uint64_t)est_nodes * 2u + 64u);
        uint64_t *edges = (uint64_t *)calloc(edge_cap, sizeof(uint64_t));
        int32_t  *ntok  = (int32_t *)malloc((size_t)node_cap * sizeof(int32_t));
        if (edges && ntok) {
            uint32_t emask = edge_cap - 1u;
            uint32_t n_nodes = 2u; /* 0 unused, 1 = root */
            uint32_t n_edges = 0u;
            ntok[0] = -1;
            ntok[1] = -1;
            bool ok = true;

            for (int32_t tid = 0; tid < V && ok; tid++) {
                uint32_t tlen = tok->tok_len[tid];
                if (tlen == 0 || tlen > tok->max_spm_bytes || tok->byte_id_to_val[tid] >= 0) continue;
                if (tok->tok_types && tok->tok_types[tid] == 3) continue;
                const uint8_t *s = (const uint8_t *)(tok->str_pool + tok->tok_off[tid]);
                uint32_t cur = 1u;
                for (uint32_t b = 0; b < tlen; b++) {
                    uint64_t key = ((uint64_t)cur << 32) | ((uint64_t)s[b] << 24);
                    uint32_t slot = (uint32_t)(((key >> 24) * 0x9E3779B97F4A7C15ULL) >> 32) & emask;
                    uint32_t next = 0u;
                    for (;;) {
                        uint64_t ent = edges[slot];
                        if (ent == 0ULL) break;
                        if ((ent & 0xFFFFFFFFFF000000ULL) == key) {
                            next = (uint32_t)(ent & 0xFFFFFFULL);
                            break;
                        }
                        slot = (slot + 1u) & emask;
                    }
                    if (next == 0u) {
                        if (n_nodes >= 0x00FFFFFEu) { ok = false; break; }
                        if (n_nodes >= node_cap) {
                            uint32_t ncap = node_cap * 2u;
                            int32_t *nn = (int32_t *)realloc(ntok, (size_t)ncap * sizeof(int32_t));
                            if (!nn) { ok = false; break; }
                            ntok = nn;
                            node_cap = ncap;
                        }
                        if ((uint64_t)(n_edges + 1u) * 10u >= (uint64_t)edge_cap * 6u) {
                            uint32_t new_cap = edge_cap * 2u;
                            uint64_t *ne = (uint64_t *)calloc(new_cap, sizeof(uint64_t));
                            if (!ne) { ok = false; break; }
                            uint32_t nm = new_cap - 1u;
                            for (uint32_t k = 0; k < edge_cap; k++) {
                                uint64_t ent = edges[k];
                                if (ent == 0ULL) continue;
                                uint32_t ns = (uint32_t)(((ent >> 24) * 0x9E3779B97F4A7C15ULL) >> 32) & nm;
                                while (ne[ns] != 0ULL) ns = (ns + 1u) & nm;
                                ne[ns] = ent;
                            }
                            free(edges);
                            edges = ne;
                            edge_cap = new_cap;
                            emask = nm;
                            slot = (uint32_t)(((key >> 24) * 0x9E3779B97F4A7C15ULL) >> 32) & emask;
                            while (edges[slot] != 0ULL) slot = (slot + 1u) & emask;
                        }
                        next = n_nodes++;
                        ntok[next] = -1;
                        edges[slot] = key | (uint64_t)next;
                        n_edges++;
                    }
                    cur = next;
                }
                if (ok && ntok[cur] < 0) ntok[cur] = tid;
            }
            if (ok) {
                tok->spm_trie_edges = edges;
                tok->spm_trie_mask  = emask;
                tok->spm_trie_tok   = ntok;
                tok->spm_trie_nodes = n_nodes;
            } else {
                free(edges);
                free(ntok);
            }
        } else {
            free(edges);
            free(ntok);
        }
    }

    return tok;
}

void tripi_tok_free(TriPiTokenizer *tok) {
    if (!tok) return;
    free(tok->str_pool);
    free(tok->tok_off);
    free(tok->tok_len);
    free(tok->scores);
    free(tok->tok_types);
    free(tok->t2i_hash);
    free(tok->merge_pool);
    free(tok->merges);
    free(tok->merge_hash);
    free(tok->byte_id_to_val);
    free(tok->specials);
    free(tok->is_special_id);
    free(tok->is_eos_id);
    free(tok->skip_decode_id);
    free(tok->spm_trie_edges);
    free(tok->spm_trie_tok);
    free(tok);
}

int32_t      tripi_tok_vocab_size(const TriPiTokenizer *tok) { return tok ? tok->vocab_size : 0; }
TriPiTokMode tripi_tok_mode(const TriPiTokenizer *tok) { return tok ? tok->mode : TRIPI_TOK_MODE_BPE; }
int32_t      tripi_tok_bos_id(const TriPiTokenizer *tok) { return tok ? tok->bos_id : -1; }
int32_t      tripi_tok_eos_id(const TriPiTokenizer *tok) { return tok ? tok->eos_id : -1; }
int32_t      tripi_tok_eot_id(const TriPiTokenizer *tok) { return tok ? tok->eot_id : -1; }
int32_t      tripi_tok_pad_id(const TriPiTokenizer *tok) { return tok ? tok->pad_id : -1; }
int32_t      tripi_tok_unk_id(const TriPiTokenizer *tok) { return tok ? tok->unk_id : 0; }
int32_t      tripi_tok_mask_id(const TriPiTokenizer *tok) { return tok ? tok->mask_id : -1; }
bool         tripi_tok_add_bos_default(const TriPiTokenizer *tok) { return tok ? tok->add_bos : false; }
const char  *tripi_tok_arch(const TriPiTokenizer *tok) { return tok ? tok->arch : ""; }
const char  *tripi_tok_pre(const TriPiTokenizer *tok)  { return tok ? tok->pre : ""; }
const char  *tripi_tok_default_template(const TriPiTokenizer *tok) {
    return (tok && tok->default_template[0]) ? tok->default_template : "chatml";
}

bool tripi_tok_is_eos(const TriPiTokenizer *tok, int32_t id) {
    if (!tok || id < 0 || id >= tok->vocab_size) return false;
    return tok->is_eos_id[id] != 0;
}

TriPiTokenizer *tripi_tok_create_byte_identity(const char *arch, int32_t eos_id) {
    TriPiTokenizer *tok = (TriPiTokenizer *)calloc(1, sizeof(TriPiTokenizer));
    if (!tok) return NULL;
    snprintf(tok->arch, sizeof(tok->arch), "%s", (arch && arch[0]) ? arch : "pixellm");
    snprintf(tok->default_template, sizeof(tok->default_template), "%s",
             tripi_chat_detect_template(tok->arch, NULL, NULL));
    tok->mode = TRIPI_TOK_MODE_BYTES;

    int32_t eff_eos = (eos_id >= 256) ? eos_id : 256;
    tok->vocab_size = eff_eos + 1;
    tok->bos_id     = -1;
    tok->eos_id     = eff_eos;
    tok->eot_id     = -1;
    tok->pad_id     = -1;
    tok->unk_id     = -1;
    tok->mask_id    = -1;
    tok->add_bos    = false;
    tok->add_space_prefix = false;

    tok->str_pool       = (char *)calloc(257u, 1u);
    tok->tok_off        = (uint32_t *)calloc((size_t)tok->vocab_size, sizeof(uint32_t));
    tok->tok_len        = (uint32_t *)calloc((size_t)tok->vocab_size, sizeof(uint32_t));
    tok->byte_id_to_val = (int16_t *)malloc((size_t)tok->vocab_size * sizeof(int16_t));
    tok->is_special_id  = (uint8_t *)calloc((size_t)tok->vocab_size, 1u);
    tok->is_eos_id      = (uint8_t *)calloc((size_t)tok->vocab_size, 1u);
    tok->skip_decode_id = (uint8_t *)calloc((size_t)tok->vocab_size, 1u);
    if (!tok->str_pool || !tok->tok_off || !tok->tok_len || !tok->byte_id_to_val ||
        !tok->is_special_id || !tok->is_eos_id || !tok->skip_decode_id) {
        tripi_tok_free(tok);
        return NULL;
    }

    for (int i = 0; i < 256; i++) {
        tok->str_pool[i]       = (char)(uint8_t)i;
        tok->tok_off[i]        = (uint32_t)i;
        tok->tok_len[i]        = 1u;
        tok->byte_val_to_id[i] = i;
        tok->byte_id_to_val[i] = (int16_t)i;
    }
    tok->str_pool[256] = '\0';
    for (int32_t i = 256; i < tok->vocab_size; i++) {
        tok->tok_off[i]        = 256u;
        tok->tok_len[i]        = 0u;
        tok->byte_id_to_val[i] = -1;
        tok->is_special_id[i]  = 1u;
        tok->skip_decode_id[i] = 1u;
    }
    tok->is_eos_id[eff_eos] = 1u;
    return tok;
}

const char *tripi_tok_piece(const TriPiTokenizer *tok, int32_t id, uint32_t *out_len) {
    if (!tok || id < 0 || id >= tok->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = tok->tok_len[id];
    return tok->str_pool + tok->tok_off[id];
}

/* ============================================================================
 * Dynamic int32 vector helper
 * ============================================================================ */
typedef struct {
    int32_t *data;
    int32_t  len;
    int32_t  cap;
} IntVec;

static void iv_push(IntVec *v, int32_t x) {
    if (v->len >= v->cap) {
        int32_t ncap = (v->cap == 0) ? 256 : (v->cap * 2);
        int32_t *nd = (int32_t *)realloc(v->data, (size_t)ncap * sizeof(int32_t));
        if (!nd) return;
        v->data = nd;
        v->cap  = ncap;
    }
    v->data[v->len++] = x;
}

static void encode_utf8_bytes_fallback(const TriPiTokenizer *tok, const char *s, size_t n, IntVec *out) {
    for (size_t i = 0; i < n; i++) {
        uint8_t b = (uint8_t)s[i];
        int32_t bid = tok->byte_val_to_id[b];
        if (bid >= 0) {
            iv_push(out, bid);
        } else {
            int32_t tid = tok_lookup(tok, tok->b2u_utf8[b], tok->b2u_len[b]);
            iv_push(out, (tid >= 0) ? tid : tok->unk_id);
        }
    }
}

/* ============================================================================
 * BPE Merge Core (linked symbol list over contiguous byte buffer)
 * ============================================================================ */
typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t  prev;
    int32_t  next;
} BpeSym;

typedef struct {
    int32_t  rank;
    int32_t  left;
    uint32_t alen;
    uint32_t blen;
} BpeCand;

static inline bool bpe_cand_less(const BpeCand *a, const BpeCand *b) {
    return (a->rank < b->rank) || (a->rank == b->rank && a->left < b->left);
}

static void bpe_heap_push(BpeCand **heap, int *sz, int *cap, BpeCand c) {
    if (*sz >= *cap) {
        int ncap = (*cap == 0) ? 256 : (*cap * 2);
        BpeCand *nh = (BpeCand *)realloc(*heap, (size_t)ncap * sizeof(BpeCand));
        if (!nh) return;
        *heap = nh;
        *cap  = ncap;
    }
    int idx = (*sz)++;
    BpeCand *h = *heap;
    while (idx > 0) {
        int par = (idx - 1) >> 1;
        if (!bpe_cand_less(&c, &h[par])) break;
        h[idx] = h[par];
        idx = par;
    }
    h[idx] = c;
}

static BpeCand bpe_heap_pop(BpeCand *h, int *sz) {
    BpeCand top = h[0];
    int n = --(*sz);
    if (n > 0) {
        BpeCand last = h[n];
        int idx = 0;
        for (;;) {
            int l = (idx << 1) + 1;
            if (l >= n) break;
            int r = l + 1;
            int best = (r < n && bpe_cand_less(&h[r], &h[l])) ? r : l;
            if (!bpe_cand_less(&h[best], &last)) break;
            h[idx] = h[best];
            idx = best;
        }
        h[idx] = last;
    }
    return top;
}

static void bpe_merge_symbols(
    const TriPiTokenizer *tok,
    const char *buf,
    BpeSym *syms,
    int n_syms,
    IntVec *out
) {
    if (n_syms <= 0) return;
    if (n_syms == 1) {
        int32_t tid = tok_lookup(tok, buf + syms[0].off, syms[0].len);
        if (tid >= 0) iv_push(out, tid);
        else encode_utf8_bytes_fallback(tok, buf + syms[0].off, syms[0].len, out);
        return;
    }

    if (n_syms <= 32) {
        /* Small pre-tokenized words (GPT-2 BPE): keep zero-alloc stack path */
        int active = n_syms;
        while (active > 1) {
            int32_t best_rank = 0x7FFFFFFF;
            int best_i = -1;
            for (int i = 0; i >= 0; i = syms[i].next) {
                int j = syms[i].next;
                if (j < 0) break;
                int32_t r = tok_lookup_merge(tok, buf + syms[i].off, syms[i].len, buf + syms[j].off, syms[j].len);
                if (r >= 0 && r < best_rank) {
                    best_rank = r;
                    best_i = i;
                }
            }
            if (best_i < 0) break;

            const char *wa = buf + syms[best_i].off;
            uint32_t al = syms[best_i].len;
            int bj = syms[best_i].next;
            const char *wb = buf + syms[bj].off;
            uint32_t bl = syms[bj].len;

            int i = 0;
            while (i >= 0) {
                int j = syms[i].next;
                if (j < 0) break;
                if (syms[i].len == al && syms[j].len == bl &&
                    memcmp(buf + syms[i].off, wa, al) == 0 &&
                    memcmp(buf + syms[j].off, wb, bl) == 0) {
                    syms[i].len += syms[j].len;
                    int jn = syms[j].next;
                    syms[i].next = jn;
                    if (jn >= 0) syms[jn].prev = i;
                    active--;
                    i = jn;
                } else {
                    i = j;
                }
            }
        }
    } else {
        /* F13: O(N log N) min-heap BPE merger ordered by (rank, left_idx) with deferred lower-rank
         * flushing to preserve 100% exact left-to-right all-occurrences merge semantics on long SPM-BPE prompts. */
        int hcap = n_syms * 2 + 16;
        BpeCand *heap = (BpeCand *)malloc((size_t)hcap * sizeof(BpeCand));
        int hsz = 0;
        int dcap = 64, dsz = 0;
        BpeCand *def = (BpeCand *)malloc((size_t)dcap * sizeof(BpeCand));
        if (heap && def) {
            for (int i = 0; i >= 0; i = syms[i].next) {
                int j = syms[i].next;
                if (j < 0) break;
                int32_t r = tok_lookup_merge(tok, buf + syms[i].off, syms[i].len, buf + syms[j].off, syms[j].len);
                if (r >= 0) {
                    BpeCand c = { r, i, syms[i].len, syms[j].len };
                    bpe_heap_push(&heap, &hsz, &hcap, c);
                }
            }
            int32_t cur_rank = -1;
            while (hsz > 0) {
                BpeCand top = bpe_heap_pop(heap, &hsz);
                if (cur_rank >= 0 && top.rank > cur_rank && dsz > 0) {
                    bpe_heap_push(&heap, &hsz, &hcap, top);
                    for (int k = 0; k < dsz; k++) bpe_heap_push(&heap, &hsz, &hcap, def[k]);
                    dsz = 0;
                    cur_rank = -1;
                    continue;
                }
                int i = top.left;
                if (syms[i].len != top.alen) continue;
                int j = syms[i].next;
                if (j < 0 || syms[j].len != top.blen) continue;

                cur_rank = top.rank;
                syms[i].len += syms[j].len;
                syms[j].len = 0; /* dead sentinel */
                int jn = syms[j].next;
                syms[i].next = jn;
                if (jn >= 0) syms[jn].prev = i;

                int ip = syms[i].prev;
                if (ip >= 0 && syms[ip].len > 0) {
                    int32_t nr = tok_lookup_merge(tok, buf + syms[ip].off, syms[ip].len, buf + syms[i].off, syms[i].len);
                    if (nr >= 0) {
                        BpeCand nc = { nr, ip, syms[ip].len, syms[i].len };
                        if (nr < cur_rank) {
                            if (dsz >= dcap) {
                                int ndc = dcap * 2;
                                BpeCand *nd = (BpeCand *)realloc(def, (size_t)ndc * sizeof(BpeCand));
                                if (nd) { def = nd; dcap = ndc; }
                            }
                            if (dsz < dcap) def[dsz++] = nc;
                        } else {
                            bpe_heap_push(&heap, &hsz, &hcap, nc);
                        }
                    }
                }
                if (jn >= 0 && syms[jn].len > 0) {
                    int32_t nr = tok_lookup_merge(tok, buf + syms[i].off, syms[i].len, buf + syms[jn].off, syms[jn].len);
                    if (nr >= 0) {
                        BpeCand nc = { nr, i, syms[i].len, syms[jn].len };
                        if (nr < cur_rank) {
                            if (dsz >= dcap) {
                                int ndc = dcap * 2;
                                BpeCand *nd = (BpeCand *)realloc(def, (size_t)ndc * sizeof(BpeCand));
                                if (nd) { def = nd; dcap = ndc; }
                            }
                            if (dsz < dcap) def[dsz++] = nc;
                        } else {
                            bpe_heap_push(&heap, &hsz, &hcap, nc);
                        }
                    }
                }
                if (hsz == 0 && dsz > 0) {
                    for (int k = 0; k < dsz; k++) bpe_heap_push(&heap, &hsz, &hcap, def[k]);
                    dsz = 0;
                    cur_rank = -1;
                }
            }
        }
        free(heap);
        free(def);
    }

    for (int i = 0; i >= 0; i = syms[i].next) {
        int32_t tid = tok_lookup(tok, buf + syms[i].off, syms[i].len);
        if (tid >= 0) iv_push(out, tid);
        else encode_utf8_bytes_fallback(tok, buf + syms[i].off, syms[i].len, out);
    }
}

/* ============================================================================
 * GPT-2 / Qwen2 Pre-Tokenizer matching Python `_BPE_PRE_RE`:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   | (?:(?![\r\n])[\W_])?[^\W\d_]+
 *   | \d
 *   |  ?[^\s\w]+[\r\n]*
 *   | \s*[\r\n]+
 *   | \s+(?!\S)
 *   | \s+
 *   | [\s\S]
 * ============================================================================ */
static inline bool cp_is_newline(uint32_t cp) { return cp == '\n' || cp == '\r'; }

static inline bool cp_is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0xA0 || cp == 0x2000 || cp == 0x2001 || cp == 0x2002 || cp == 0x2003 || cp == 0x3000;
}

static inline bool cp_is_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }

static inline bool cp_is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (cp_is_space(cp)) return false;
    /* Unicode punctuation / symbol ranges excluded from \w */
    if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x2190 && cp <= 0x2BFF) ||
        (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF01 && cp <= 0xFF0F) ||
        (cp >= 0xFF1A && cp <= 0xFF20) || (cp >= 0xFF3B && cp <= 0xFF40) ||
        (cp >= 0xFF5B && cp <= 0xFF65) || (cp >= 0x1F000 && cp <= 0x1FFFF)) {
        return false;
    }
    return true;
}

static inline bool cp_is_word(uint32_t cp) {
    return cp == '_' || cp_is_digit(cp) || cp_is_letter(cp);
}

static inline bool cp_is_nonword_or_uscore(uint32_t cp) {
    return cp == '_' || !cp_is_word(cp);
}

static size_t next_bpe_pretoken(const char *s, size_t n) {
    if (n == 0) return 0;

    /* 1. Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[0] == '\'' && n >= 2) {
        char c1 = (char)tolower((unsigned char)s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (n >= 3) {
            char c2 = (char)tolower((unsigned char)s[2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }

    uint32_t cp0 = 0;
    size_t l0 = utf8_decode_one(s, n, &cp0);

    /* 2. (?:(?![\r\n])[\W_])?[^\W\d_]+ */
    if (cp_is_letter(cp0)) {
        size_t pos = l0;
        while (pos < n) {
            uint32_t cp = 0;
            size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
            if (!cp_is_letter(cp)) break;
            pos += cl;
        }
        return pos;
    }
    if (!cp_is_newline(cp0) && cp_is_nonword_or_uscore(cp0) && l0 < n) {
        uint32_t cp1 = 0;
        size_t l1 = utf8_decode_one(s + l0, n - l0, &cp1);
        if (cp_is_letter(cp1)) {
            size_t pos = l0 + l1;
            while (pos < n) {
                uint32_t cp = 0;
                size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
                if (!cp_is_letter(cp)) break;
                pos += cl;
            }
            return pos;
        }
    }

    /* 3. \d */
    if (cp_is_digit(cp0)) return l0;

    /* 4.  ?[^\s\w]+[\r\n]* */
    {
        size_t start = 0;
        if (s[0] == ' ' && n > 1) start = 1;
        uint32_t cp = 0;
        size_t cl = utf8_decode_one(s + start, n - start, &cp);
        if (!cp_is_space(cp) && !cp_is_word(cp)) {
            size_t pos = start + cl;
            while (pos < n) {
                size_t kl = utf8_decode_one(s + pos, n - pos, &cp);
                if (cp_is_space(cp) || cp_is_word(cp)) break;
                pos += kl;
            }
            while (pos < n && (s[pos] == '\r' || s[pos] == '\n')) pos++;
            return pos;
        }
    }

    /* 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+ */
    if (cp_is_space(cp0)) {
        size_t pos = l0;
        size_t last_nl_end = cp_is_newline(cp0) ? l0 : 0;
        while (pos < n) {
            uint32_t cp = 0;
            size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
            if (!cp_is_space(cp)) break;
            pos += cl;
            if (cp_is_newline(cp)) last_nl_end = pos;
        }
        if (last_nl_end > 0) return last_nl_end;
        /* \s+(?!\S): if followed by non-space and >1 space, leave the last space for next token */
        if (pos < n && pos > l0) {
            /* Back up one space codepoint */
            size_t prev = 0, cur = 0;
            while (cur < pos) {
                uint32_t cp = 0;
                size_t cl = utf8_decode_one(s + cur, pos - cur, &cp);
                prev = cur;
                cur += cl;
            }
            if (prev > 0) return prev;
        }
        return pos;
    }

    /* 8. Fallback single codepoint */
    return l0;
}

/* ============================================================================
 * inkling2 / llama4 / o200k Pre-Tokenizer:
 *   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   | \p{N}{1,3}
 *   |  ?[^\s\p{L}\p{N}]+[\r\n/]*
 *   | \s*[\r\n]+
 *   | \s+(?!\S)
 *   | \s+
 * ============================================================================ */
static inline bool inkling_is_space(uint32_t cp) {
    if (cp == ' ' || (cp >= '\t' && cp <= '\r')) return true;
    if (cp < 0x80) return false;
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

static inline bool inkling_is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp < 0x80) return false;
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE)) return true;
    if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9)) return true;
    if ((cp >= 0x0966 && cp <= 0x096F) || (cp >= 0x09E6 && cp <= 0x09EF)) return true;
    if ((cp >= 0x2070 && cp <= 0x2079) || (cp >= 0x2080 && cp <= 0x2089)) return true;
    if ((cp >= 0x2150 && cp <= 0x2189) || (cp >= 0x2460 && cp <= 0x249B)) return true;
    if ((cp >= 0xFF10 && cp <= 0xFF19)) return true;
    return false;
}

static inline bool inkling_is_mark(uint32_t cp) {
    if (cp < 0x300) return false;
    if (cp <= 0x36F) return true;                          /* Combining Diacritical Marks */
    if (cp >= 0x0483 && cp <= 0x0489) return true;
    if (cp >= 0x0591 && cp <= 0x05BD) return true;
    if (cp >= 0x0610 && cp <= 0x061A) return true;
    if (cp >= 0x064B && cp <= 0x065F) return true;
    if (cp == 0x0670) return true;
    if (cp >= 0x0900 && cp <= 0x0903) return true;
    if (cp >= 0x093A && cp <= 0x094F) return true;
    if (cp >= 0x0951 && cp <= 0x0957) return true;
    if (cp >= 0x0962 && cp <= 0x0963) return true;
    if (cp >= 0x1AB0 && cp <= 0x1AFF) return true;
    if (cp >= 0x1DC0 && cp <= 0x1DFF) return true;
    if (cp >= 0x20D0 && cp <= 0x20FF) return true;
    if (cp >= 0xFE00 && cp <= 0xFE0F) return true;
    if (cp >= 0xFE20 && cp <= 0xFE2F) return true;
    return false;
}

static inline bool inkling_is_upper_or_title(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp < 0x80) return false;
    if ((cp >= 0xC0 && cp <= 0xD6) || (cp >= 0xD8 && cp <= 0xDE)) return true;
    if (cp >= 0x100 && cp <= 0x17F) {
        if (cp == 0x138 || cp == 0x149 || cp == 0x17F) return false;
        if (cp == 0x178) return true;
        if (cp <= 0x137 || (cp >= 0x14A && cp <= 0x177)) return (cp & 1u) == 0u;
        return (cp & 1u) == 1u;
    }
    if (cp >= 0x0386 && cp <= 0x03AB) {
        return cp == 0x0386 || (cp >= 0x0388 && cp <= 0x038A) || cp == 0x038C ||
               cp == 0x038E || cp == 0x038F || (cp >= 0x0391 && cp <= 0x03A1) ||
               (cp >= 0x03A3 && cp <= 0x03AB);
    }
    if (cp >= 0x0400 && cp <= 0x042F) return true;
    if (cp >= 0x0460 && cp <= 0x0481) return (cp & 1u) == 0u;
    if (cp >= 0x048A && cp <= 0x04BF) return (cp & 1u) == 0u;
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;
    return false;
}

static inline bool inkling_is_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp < 0x80) return false;
    if (cp == 0xB5 || (cp >= 0xDF && cp <= 0xF6) || (cp >= 0xF8 && cp <= 0xFF)) return true;
    if (cp >= 0x100 && cp <= 0x17F) {
        if (cp == 0x138 || cp == 0x149 || cp == 0x17F) return true;
        if (cp == 0x178) return false;
        if (cp <= 0x137 || (cp >= 0x14A && cp <= 0x177)) return (cp & 1u) == 1u;
        return (cp & 1u) == 0u;
    }
    if (cp >= 0x03AC && cp <= 0x03CE) return true;
    if (cp >= 0x0430 && cp <= 0x045F) return true;
    if (cp >= 0x0460 && cp <= 0x0481) return (cp & 1u) == 1u;
    if (cp >= 0x048A && cp <= 0x04BF) return (cp & 1u) == 1u;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;
    return false;
}

static inline bool inkling_is_other_letter(uint32_t cp) {
    if (cp < 0x80) return false;
    if (cp == 0xAA || cp == 0xBA) return true;
    if (inkling_is_space(cp) || inkling_is_number(cp) || inkling_is_mark(cp) ||
        inkling_is_upper_or_title(cp) || inkling_is_lower(cp)) {
        return false;
    }
    /* Exclude punctuation, symbols, emoji, box drawing, math symbols */
    if (cp <= 0xBF || cp == 0xD7 || cp == 0xF7) return false;
    if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x20A0 && cp <= 0x20CF) ||
        (cp >= 0x2190 && cp <= 0x2BFF) || (cp >= 0x2E00 && cp <= 0x2E7F) ||
        (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFE30 && cp <= 0xFE6F) ||
        (cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65) ||
        (cp >= 0xFFE0 && cp <= 0xFFFF) || (cp >= 0x1F000 && cp <= 0x1FFFF)) {
        return false;
    }
    /* Common letter blocks: Latin Ext-B/C, Greek/Cyrillic Ext, Hebrew, Arabic, Devanagari, CJK, Hangul, Kana */
    if ((cp >= 0x0180 && cp <= 0x02FF) || (cp >= 0x0530 && cp <= 0x058F) ||
        (cp >= 0x05D0 && cp <= 0x05EA) || (cp >= 0x0620 && cp <= 0x064A) ||
        (cp >= 0x0671 && cp <= 0x06D5) || (cp >= 0x0904 && cp <= 0x0939) ||
        (cp >= 0x0958 && cp <= 0x0961) || (cp >= 0x3040 && cp <= 0x30FF) ||
        (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFF66 && cp <= 0xFFDC) || (cp >= 0x20000 && cp <= 0x2FA1F)) {
        return true;
    }
    return false;
}

static inline bool inkling_is_letter(uint32_t cp) {
    return inkling_is_upper_or_title(cp) || inkling_is_lower(cp) || inkling_is_other_letter(cp);
}

static inline bool inkling_is_A(uint32_t cp) {
    return inkling_is_upper_or_title(cp) || inkling_is_other_letter(cp) || inkling_is_mark(cp);
}

static inline bool inkling_is_B(uint32_t cp) {
    return inkling_is_lower(cp) || inkling_is_other_letter(cp) || inkling_is_mark(cp);
}

static size_t inkling_match_contraction(const char *s, size_t n) {
    if (n >= 2 && s[0] == '\'') {
        char c1 = (char)tolower((unsigned char)s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (n >= 3) {
            char c2 = (char)tolower((unsigned char)s[2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }
    return 0;
}

/* Match A* B+ starting at s[start..n-1]; returns end offset (> start) on match, or 0 on failure. */
static size_t inkling_match_branch1_body(const char *s, size_t n, size_t start) {
    size_t pos = start;
    size_t last_b_end = 0;
    while (pos < n) {
        uint32_t cp = 0;
        size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
        if (!inkling_is_A(cp)) break;
        pos += cl;
        if (inkling_is_B(cp)) last_b_end = pos;
    }
    size_t pa = pos;
    while (pos < n) {
        uint32_t cp = 0;
        size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
        if (!inkling_is_B(cp)) break;
        pos += cl;
    }
    size_t end_pos = (pos > pa) ? pos : last_b_end;
    if (end_pos == 0) return 0;
    end_pos += inkling_match_contraction(s + end_pos, n - end_pos);
    return end_pos;
}

/* Match A+ B* starting at s[start..n-1]; returns end offset (> start) on match, or 0 on failure. */
static size_t inkling_match_branch2_body(const char *s, size_t n, size_t start) {
    size_t pos = start;
    while (pos < n) {
        uint32_t cp = 0;
        size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
        if (!inkling_is_A(cp)) break;
        pos += cl;
    }
    if (pos == start) return 0;
    while (pos < n) {
        uint32_t cp = 0;
        size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
        if (!inkling_is_B(cp)) break;
        pos += cl;
    }
    pos += inkling_match_contraction(s + pos, n - pos);
    return pos;
}

static size_t next_inkling2_pretoken(const char *s, size_t n) {
    if (n == 0) return 0;

    uint32_t cp0 = 0;
    size_t l0 = utf8_decode_one(s, n, &cp0);
    bool can_opt_prefix = (!cp_is_newline(cp0) && !inkling_is_letter(cp0) && !inkling_is_number(cp0));

    /* Branch 1: [^\r\n\p{L}\p{N}]? A* B+ contraction? */
    if (can_opt_prefix && l0 < n) {
        size_t end1 = inkling_match_branch1_body(s, n, l0);
        if (end1 > 0) return end1;
    }
    {
        size_t end1 = inkling_match_branch1_body(s, n, 0);
        if (end1 > 0) return end1;
    }

    /* Branch 2: [^\r\n\p{L}\p{N}]? A+ B* contraction? */
    if (can_opt_prefix && l0 < n) {
        size_t end2 = inkling_match_branch2_body(s, n, l0);
        if (end2 > 0) return end2;
    }
    {
        size_t end2 = inkling_match_branch2_body(s, n, 0);
        if (end2 > 0) return end2;
    }

    /* Branch 3: \p{N}{1,3} */
    if (inkling_is_number(cp0)) {
        size_t pos = l0;
        int cnt = 1;
        while (pos < n && cnt < 3) {
            uint32_t cp = 0;
            size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
            if (!inkling_is_number(cp)) break;
            pos += cl;
            cnt++;
        }
        return pos;
    }

    /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
    {
        size_t start = (s[0] == ' ' && n > 1) ? 1u : 0u;
        uint32_t cp = 0;
        size_t cl = utf8_decode_one(s + start, n - start, &cp);
        if (!inkling_is_space(cp) && !inkling_is_letter(cp) && !inkling_is_number(cp)) {
            size_t pos = start + cl;
            while (pos < n) {
                size_t kl = utf8_decode_one(s + pos, n - pos, &cp);
                if (inkling_is_space(cp) || inkling_is_letter(cp) || inkling_is_number(cp)) break;
                pos += kl;
            }
            while (pos < n && (s[pos] == '\r' || s[pos] == '\n' || s[pos] == '/')) pos++;
            return pos;
        }
    }

    /* Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    if (inkling_is_space(cp0)) {
        size_t pos = l0;
        size_t last_nl_end = cp_is_newline(cp0) ? l0 : 0;
        while (pos < n) {
            uint32_t cp = 0;
            size_t cl = utf8_decode_one(s + pos, n - pos, &cp);
            if (!inkling_is_space(cp)) break;
            pos += cl;
            if (cp_is_newline(cp)) last_nl_end = pos;
        }
        if (last_nl_end > 0) return last_nl_end;
        if (pos < n && pos > l0) {
            size_t prev = 0, cur = 0;
            while (cur < pos) {
                uint32_t cp = 0;
                size_t cl = utf8_decode_one(s + cur, pos - cur, &cp);
                prev = cur;
                cur += cl;
            }
            if (prev > 0) return prev;
        }
        return pos;
    }

    return l0;
}

static void encode_bpe_segment(const TriPiTokenizer *tok, const char *text, size_t len, IntVec *out) {
    char stack_mapped[512];
    BpeSym stack_syms[256];
    size_t pos = 0;
    while (pos < len) {
        size_t step = tok->use_inkling2_pre
            ? next_inkling2_pretoken(text + pos, len - pos)
            : next_bpe_pretoken(text + pos, len - pos);
        if (step == 0) step = 1;

        /* Map raw UTF-8 bytes through GPT-2 bytes_to_unicode */
        size_t need = step * 2 + 4;
        char *mapped = (need <= sizeof(stack_mapped)) ? stack_mapped : (char *)malloc(need);
        BpeSym *syms = (step <= 256) ? stack_syms : (BpeSym *)malloc(step * sizeof(BpeSym));
        if (!mapped || !syms) {
            if (mapped != stack_mapped) free(mapped);
            if (syms != stack_syms) free(syms);
            return;
        }

        uint32_t mlen = 0;
        for (size_t i = 0; i < step; i++) {
            uint8_t b = (uint8_t)text[pos + i];
            uint8_t bl = tok->b2u_len[b];
            syms[i].off  = mlen;
            syms[i].len  = bl;
            syms[i].prev = (int32_t)i - 1;
            syms[i].next = (i + 1 < step) ? (int32_t)(i + 1) : -1;
            memcpy(mapped + mlen, tok->b2u_utf8[b], bl);
            mlen += bl;
        }
        mapped[mlen] = '\0';

        int32_t direct = tok_lookup(tok, mapped, mlen);
        if (direct >= 0) {
            iv_push(out, direct);
        } else {
            bpe_merge_symbols(tok, mapped, syms, (int)step, out);
        }

        if (mapped != stack_mapped) free(mapped);
        if (syms != stack_syms) free(syms);
        pos += step;
    }
}

/* ============================================================================
 * SentencePiece-BPE & SentencePiece Viterbi Encoders
 * ============================================================================ */
static char *spiece_normalize(const char *text, size_t len, bool prepend_space, size_t *out_len) {
    size_t cap = len * 3 + 4;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t k = 0;
    if (prepend_space) {
        memcpy(buf + k, SPIECE_UNDERLINE, 3);
        k += 3;
    }
    for (size_t i = 0; i < len; i++) {
        if (text[i] == ' ') {
            memcpy(buf + k, SPIECE_UNDERLINE, 3);
            k += 3;
        } else {
            buf[k++] = text[i];
        }
    }
    buf[k] = '\0';
    *out_len = k;
    return buf;
}

static void encode_spm_bpe_segment(const TriPiTokenizer *tok, const char *text, size_t len, bool prepend_space, IntVec *out) {
    if (len == 0) return;
    size_t nlen = 0;
    char *norm = spiece_normalize(text, len, prepend_space && tok->add_space_prefix, &nlen);
    if (!norm) return;

    /* Expand characters to symbol buffer (unknown chars -> <0xXX> tokens if in vocab) */
    size_t sym_cap = nlen + 16;
    char *sbuf = (char *)malloc(nlen * 6 + 16);
    BpeSym *syms = (BpeSym *)malloc(sym_cap * sizeof(BpeSym));
    if (!sbuf || !syms) { free(norm); free(sbuf); free(syms); return; }

    size_t soff = 0;
    int n_syms = 0;
    size_t p = 0;
    while (p < nlen) {
        uint32_t cp = 0;
        size_t cl = utf8_decode_one(norm + p, nlen - p, &cp);
        if (tok_lookup(tok, norm + p, (uint32_t)cl) >= 0) {
            syms[n_syms].off  = (uint32_t)soff;
            syms[n_syms].len  = (uint32_t)cl;
            syms[n_syms].prev = n_syms - 1;
            syms[n_syms].next = n_syms + 1;
            memcpy(sbuf + soff, norm + p, cl);
            soff += cl;
            n_syms++;
        } else {
            for (size_t b = 0; b < cl; b++) {
                char hex[8];
                snprintf(hex, sizeof(hex), "<0x%02X>", (uint8_t)norm[p + b]);
                if (tok_lookup(tok, hex, 6) >= 0) {
                    syms[n_syms].off  = (uint32_t)soff;
                    syms[n_syms].len  = 6;
                    syms[n_syms].prev = n_syms - 1;
                    syms[n_syms].next = n_syms + 1;
                    memcpy(sbuf + soff, hex, 6);
                    soff += 6;
                    n_syms++;
                } else {
                    syms[n_syms].off  = (uint32_t)soff;
                    syms[n_syms].len  = (uint32_t)cl;
                    syms[n_syms].prev = n_syms - 1;
                    syms[n_syms].next = n_syms + 1;
                    memcpy(sbuf + soff, norm + p, cl);
                    soff += cl;
                    n_syms++;
                    break;
                }
            }
        }
        p += cl;
    }
    if (n_syms > 0) syms[n_syms - 1].next = -1;
    bpe_merge_symbols(tok, sbuf, syms, n_syms, out);
    free(norm);
    free(sbuf);
    free(syms);
}

static void encode_spm_viterbi_segment(const TriPiTokenizer *tok, const char *text, size_t len, bool prepend_space, IntVec *out) {
    if (len == 0) return;
    size_t nlen = 0;
    char *norm = spiece_normalize(text, len, prepend_space && tok->add_space_prefix, &nlen);
    if (!norm) return;

    /* Index UTF-8 character boundaries [0..n_cp] and byte->cp map */
    size_t *cp_off = (size_t *)malloc((nlen + 1) * sizeof(size_t));
    int32_t *byte_to_cp = tok->spm_trie_edges ? (int32_t *)malloc((nlen + 1) * sizeof(int32_t)) : NULL;
    if (byte_to_cp) memset(byte_to_cp, -1, (nlen + 1) * sizeof(int32_t));
    size_t n_cp = 0;
    for (size_t p = 0; p < nlen; ) {
        if (byte_to_cp) byte_to_cp[p] = (int32_t)n_cp;
        cp_off[n_cp++] = p;
        uint32_t cp = 0;
        p += utf8_decode_one(norm + p, nlen - p, &cp);
    }
    cp_off[n_cp] = nlen;
    if (byte_to_cp) byte_to_cp[nlen] = (int32_t)n_cp;

    double  *best_sc   = (double *)malloc((n_cp + 1) * sizeof(double));
    int32_t *best_prev = (int32_t *)malloc((n_cp + 1) * sizeof(int32_t));
    int32_t *best_tok  = (int32_t *)malloc((n_cp + 1) * sizeof(int32_t));
    if (!cp_off || !best_sc || !best_prev || !best_tok) {
        free(norm); free(cp_off); free(byte_to_cp); free(best_sc); free(best_prev); free(best_tok);
        return;
    }
    for (size_t i = 0; i <= n_cp; i++) {
        best_sc[i]   = -INFINITY;
        best_prev[i] = -1;
        best_tok[i]  = -1;
    }
    best_sc[0] = 0.0;

    if (tok->spm_trie_edges && byte_to_cp) {
        const uint64_t *edges = tok->spm_trie_edges;
        const uint32_t  emask = tok->spm_trie_mask;
        const int32_t  *ntok  = tok->spm_trie_tok;
        const uint32_t  max_b = tok->max_spm_bytes;
        for (size_t i = 0; i < n_cp; i++) {
            double base = best_sc[i];
            if (!isfinite(base)) continue;
            bool matched_len1 = false;
            size_t b0 = cp_off[i];
            size_t lim = b0 + (size_t)max_b;
            if (lim > nlen) lim = nlen;
            uint32_t node = 1u;
            for (size_t p = b0; p < lim; p++) {
                uint64_t key = ((uint64_t)node << 32) | ((uint64_t)(uint8_t)norm[p] << 24);
                uint32_t slot = (uint32_t)(((key >> 24) * 0x9E3779B97F4A7C15ULL) >> 32) & emask;
                uint32_t next = 0u;
                for (;;) {
                    uint64_t ent = edges[slot];
                    if (ent == 0ULL) break;
                    if ((ent & 0xFFFFFFFFFF000000ULL) == key) {
                        next = (uint32_t)(ent & 0xFFFFFFULL);
                        break;
                    }
                    slot = (slot + 1u) & emask;
                }
                if (next == 0u) break;
                node = next;
                int32_t tid = ntok[node];
                if (tid >= 0) {
                    int32_t j = byte_to_cp[p + 1u];
                    if (j > (int32_t)i) {
                        if ((size_t)j == i + 1u) matched_len1 = true;
                        double sc = tok->scores ? (double)tok->scores[tid] : ((double)((size_t)j - i) - 0.5);
                        double cand = base + sc;
                        if (cand > best_sc[j]) {
                            best_sc[j]   = cand;
                            best_prev[j] = (int32_t)i;
                            best_tok[j]  = tid;
                        }
                    }
                }
            }
            if (!matched_len1) {
                size_t cbytes = cp_off[i + 1] - b0;
                double cand = base - 100.0 * (double)cbytes;
                if (cand > best_sc[i + 1]) {
                    best_sc[i + 1]   = cand;
                    best_prev[i + 1] = (int32_t)i;
                    best_tok[i + 1]  = -1;
                }
            }
        }
    } else {
        for (size_t i = 0; i < n_cp; i++) {
            double base = best_sc[i];
            if (!isfinite(base)) continue;
            bool matched_len1 = false;
            size_t b0 = cp_off[i];
            for (size_t j = i + 1; j <= n_cp; j++) {
                size_t blen = cp_off[j] - b0;
                if (blen > tok->max_spm_bytes) break;
                int32_t tid = tok_lookup(tok, norm + b0, (uint32_t)blen);
                if (tid >= 0 && tok->byte_id_to_val[tid] < 0 && !(tok->tok_types && tok->tok_types[tid] == 3)) {
                    if (j == i + 1) matched_len1 = true;
                    double sc = tok->scores ? (double)tok->scores[tid] : ((double)(j - i) - 0.5);
                    double cand = base + sc;
                    if (cand > best_sc[j]) {
                        best_sc[j]   = cand;
                        best_prev[j] = (int32_t)i;
                        best_tok[j]  = tid;
                    }
                }
            }
            if (!matched_len1) {
                size_t cbytes = cp_off[i + 1] - b0;
                double cand = base - 100.0 * (double)cbytes;
                if (cand > best_sc[i + 1]) {
                    best_sc[i + 1]   = cand;
                    best_prev[i + 1] = (int32_t)i;
                    best_tok[i + 1]  = -1;
                }
            }
        }
    }
    free(byte_to_cp);

    /* Backtrack spans */
    int32_t *span_s = (int32_t *)malloc((n_cp + 1) * sizeof(int32_t));
    int32_t *span_e = (int32_t *)malloc((n_cp + 1) * sizeof(int32_t));
    int32_t *span_t = (int32_t *)malloc((n_cp + 1) * sizeof(int32_t));
    size_t n_sp = 0;
    int32_t cur = (int32_t)n_cp;
    while (cur > 0 && best_prev[cur] >= 0) {
        span_s[n_sp] = best_prev[cur];
        span_e[n_sp] = cur;
        span_t[n_sp] = best_tok[cur];
        n_sp++;
        cur = best_prev[cur];
    }
    for (size_t k = n_sp; k > 0; k--) {
        int32_t tid = span_t[k - 1];
        if (tid >= 0) {
            iv_push(out, tid);
        } else {
            size_t b0 = cp_off[span_s[k - 1]];
            size_t b1 = cp_off[span_e[k - 1]];
            if (b1 - b0 == 3 && memcmp(norm + b0, SPIECE_UNDERLINE, 3) == 0) {
                encode_utf8_bytes_fallback(tok, " ", 1, out);
            } else {
                encode_utf8_bytes_fallback(tok, norm + b0, b1 - b0, out);
            }
        }
    }

    free(span_s); free(span_e); free(span_t);
    free(best_sc); free(best_prev); free(best_tok);
    free(cp_off);
    free(norm);
}

typedef struct {
    float    score;
    int32_t  left;
    int32_t  right;
    uint32_t alen;
    uint32_t blen;
} SpmCand;

static inline bool spm_cand_better(const SpmCand *a, const SpmCand *b) {
    if (a->score != b->score) return a->score > b->score;
    return a->left < b->left;
}

static void spm_heap_push(SpmCand **heap, int *sz, int *cap, SpmCand c) {
    if (*sz >= *cap) {
        int ncap = (*cap == 0) ? 256 : (*cap * 2);
        SpmCand *nh = (SpmCand *)realloc(*heap, (size_t)ncap * sizeof(SpmCand));
        if (!nh) return;
        *heap = nh;
        *cap  = ncap;
    }
    int idx = (*sz)++;
    SpmCand *h = *heap;
    while (idx > 0) {
        int par = (idx - 1) >> 1;
        if (!spm_cand_better(&c, &h[par])) break;
        h[idx] = h[par];
        idx = par;
    }
    h[idx] = c;
}

static SpmCand spm_heap_pop(SpmCand *h, int *sz) {
    SpmCand top = h[0];
    int n = --(*sz);
    if (n > 0) {
        SpmCand last = h[n];
        int idx = 0;
        for (;;) {
            int l = (idx << 1) + 1;
            if (l >= n) break;
            int r = l + 1;
            int best = (r < n && spm_cand_better(&h[r], &h[l])) ? r : l;
            if (!spm_cand_better(&h[best], &last)) break;
            h[idx] = h[best];
            idx = best;
        }
        h[idx] = last;
    }
    return top;
}

static inline bool spm_bpe_token_valid(const TriPiTokenizer *tok, int32_t tid) {
    if (tid < 0 || tid >= tok->vocab_size) return false;
    if (tok->byte_id_to_val[tid] >= 0) return false;
    if (tok->is_special_id[tid]) return false;
    if (tok->tok_types && (tok->tok_types[tid] == 3 || tok->tok_types[tid] == 5)) return false;
    return true;
}

/* Exact SentencePiece BPE-by-score (llama.cpp LLAMA_VOCAB_TYPE_SPM: scores[] = -merge_rank). */
static void encode_spm_score_bpe_segment(const TriPiTokenizer *tok, const char *text, size_t len, bool prepend_space, IntVec *out) {
    if (len == 0) return;
    size_t nlen = 0;
    char *norm = spiece_normalize(text, len, prepend_space && tok->add_space_prefix, &nlen);
    if (!norm) return;

    BpeSym *syms = (BpeSym *)malloc((nlen + 1) * sizeof(BpeSym));
    if (!syms) { free(norm); return; }
    int n_syms = 0;
    for (size_t p = 0; p < nlen; ) {
        uint32_t cp = 0;
        size_t cl = utf8_decode_one(norm + p, nlen - p, &cp);
        syms[n_syms].off  = (uint32_t)p;
        syms[n_syms].len  = (uint32_t)cl;
        syms[n_syms].prev = n_syms - 1;
        syms[n_syms].next = n_syms + 1;
        n_syms++;
        p += cl;
    }
    if (n_syms == 0) { free(syms); free(norm); return; }
    syms[n_syms - 1].next = -1;

    int hcap = n_syms * 2 + 16;
    int hsz = 0;
    SpmCand *heap = (SpmCand *)malloc((size_t)hcap * sizeof(SpmCand));
    if (heap) {
        for (int i = 0; i >= 0; i = syms[i].next) {
            int j = syms[i].next;
            if (j < 0) break;
            int32_t tid = tok_lookup(tok, norm + syms[i].off, syms[i].len + syms[j].len);
            if (spm_bpe_token_valid(tok, tid)) {
                SpmCand c = { tok->scores[tid], i, j, syms[i].len, syms[j].len };
                spm_heap_push(&heap, &hsz, &hcap, c);
            }
        }
        while (hsz > 0) {
            SpmCand top = spm_heap_pop(heap, &hsz);
            int i = top.left;
            int j = top.right;
            if (syms[i].len != top.alen || syms[i].next != j || syms[j].len != top.blen) continue;

            syms[i].len += syms[j].len;
            syms[j].len = 0;
            int jn = syms[j].next;
            syms[i].next = jn;
            if (jn >= 0) syms[jn].prev = i;

            int ip = syms[i].prev;
            if (ip >= 0 && syms[ip].len > 0) {
                int32_t tid = tok_lookup(tok, norm + syms[ip].off, syms[ip].len + syms[i].len);
                if (spm_bpe_token_valid(tok, tid)) {
                    SpmCand nc = { tok->scores[tid], ip, i, syms[ip].len, syms[i].len };
                    spm_heap_push(&heap, &hsz, &hcap, nc);
                }
            }
            if (jn >= 0 && syms[jn].len > 0) {
                int32_t tid = tok_lookup(tok, norm + syms[i].off, syms[i].len + syms[jn].len);
                if (spm_bpe_token_valid(tok, tid)) {
                    SpmCand nc = { tok->scores[tid], i, jn, syms[i].len, syms[jn].len };
                    spm_heap_push(&heap, &hsz, &hcap, nc);
                }
            }
        }
        free(heap);
    }

    for (int i = 0; i >= 0; i = syms[i].next) {
        if (syms[i].len == 0) continue;
        int32_t tid = tok_lookup(tok, norm + syms[i].off, syms[i].len);
        if (spm_bpe_token_valid(tok, tid)) {
            iv_push(out, tid);
        } else if (syms[i].len == 3 && memcmp(norm + syms[i].off, SPIECE_UNDERLINE, 3) == 0) {
            encode_utf8_bytes_fallback(tok, " ", 1, out);
        } else {
            encode_utf8_bytes_fallback(tok, norm + syms[i].off, syms[i].len, out);
        }
    }
    free(syms);
    free(norm);
}

static void encode_plain(const TriPiTokenizer *tok, const char *text, size_t len, bool prepend_space, IntVec *out) {
    if (len == 0) return;
    if (tok->mode == TRIPI_TOK_MODE_BPE) {
        encode_bpe_segment(tok, text, len, out);
    } else if (tok->mode == TRIPI_TOK_MODE_SPM_BPE) {
        encode_spm_bpe_segment(tok, text, len, prepend_space, out);
    } else if (tok->spm_is_bpe && tok->scores) {
        encode_spm_score_bpe_segment(tok, text, len, prepend_space, out);
    } else {
        encode_spm_viterbi_segment(tok, text, len, prepend_space, out);
    }
}

int32_t tripi_tok_encode(
    const TriPiTokenizer *tok,
    const char *text,
    size_t text_len,
    int add_bos,
    bool allow_special,
    int32_t **out_ids
) {
    if (!tok || !out_ids) return -1;
    *out_ids = NULL;
    if (tok->mode == TRIPI_TOK_MODE_BYTES) {
        size_t alloc_n = (text_len > 0) ? text_len : 1u;
        int32_t *ids = (int32_t *)malloc(alloc_n * sizeof(int32_t));
        if (!ids) return -1;
        if (text && text_len > 0) {
            for (size_t i = 0; i < text_len; i++) {
                ids[i] = (int32_t)(uint8_t)text[i];
            }
        } else {
            ids[0] = 0;
        }
        *out_ids = ids;
        return (int32_t)text_len;
    }
    IntVec v = { NULL, 0, 0 };
    bool use_bos = (add_bos < 0) ? tok->add_bos : (add_bos != 0);
    if (use_bos && tok->bos_id >= 0) iv_push(&v, tok->bos_id);
    if (!text || text_len == 0) {
        *out_ids = v.data;
        return v.len;
    }

    if (!allow_special || tok->n_specials == 0) {
        encode_plain(tok, text, text_len, true, &v);
        *out_ids = v.data;
        return v.len;
    }

    bool at_start = true;
    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < text_len) {
        int32_t matched_id = -1;
        uint32_t matched_len = 0;
        if (tok->special_first_byte[(uint8_t)text[pos]]) {
            size_t rem = text_len - pos;
            for (uint32_t s = 0; s < tok->n_specials; s++) {
                uint32_t sl = tok->specials[s].len;
                if (sl <= rem && memcmp(text + pos, tok->specials[s].str, sl) == 0) {
                    matched_id  = tok->specials[s].id;
                    matched_len = sl;
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                encode_plain(tok, text + seg_start, pos - seg_start, at_start, &v);
                at_start = false;
            }
            if (!(matched_id == tok->bos_id && v.len == 1 && v.data[0] == tok->bos_id)) {
                iv_push(&v, matched_id);
            }
            at_start = false;
            pos += matched_len;
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (text_len > seg_start) {
        encode_plain(tok, text + seg_start, text_len - seg_start, at_start, &v);
    }

    *out_ids = v.data;
    return v.len;
}

/* ============================================================================
 * Incremental UTF-8-Safe Streaming Decoder
 * ============================================================================ */
static size_t append_bytes(char *dst, size_t cap, size_t cur, const void *src, size_t n) {
    if (cap == 0) return cur;
    size_t avail = (cur < cap - 1) ? (cap - 1 - cur) : 0;
    size_t cp = (n < avail) ? n : avail;
    if (cp > 0) memcpy(dst + cur, src, cp);
    return cur + cp;
}

static bool utf8_rfc3629_cont_valid(uint8_t c0, int pos, uint8_t ck) {
    if (pos == 1) {
        if (c0 == 0xE0) return (ck >= 0xA0 && ck <= 0xBF);
        if (c0 == 0xED) return (ck >= 0x80 && ck <= 0x9F);
        if (c0 == 0xF0) return (ck >= 0x90 && ck <= 0xBF);
        if (c0 == 0xF4) return (ck >= 0x80 && ck <= 0x8F);
    }
    return (ck & 0xC0) == 0x80;
}

/* Strict RFC-3629 UTF-8 streaming flush with errors="ignore" semantics
 * (buffers valid incomplete prefixes, emits complete valid sequences including 0x00,
 * and drops invalid bytes rather than emitting U+FFFD). */
static size_t flush_valid_utf8_ignore(uint8_t *pend, int *plen, char *out, size_t cap, size_t cur) {
    int i = 0;
    int n = *plen;
    while (i < n) {
        uint8_t c0 = pend[i];
        int need = 0;
        if (c0 < 0x80) need = 1;
        else if (c0 >= 0xC2 && c0 <= 0xDF) need = 2;
        else if (c0 >= 0xE0 && c0 <= 0xEF) need = 3;
        else if (c0 >= 0xF0 && c0 <= 0xF4) need = 4;
        else {
            i++;
            continue;
        }
        if (i + need > n) {
            bool ok_prefix = true;
            for (int k = 1; i + k < n; k++) {
                if (!utf8_rfc3629_cont_valid(c0, k, pend[i + k])) { ok_prefix = false; break; }
            }
            if (ok_prefix) break;
            i++;
            continue;
        }
        bool ok = true;
        for (int k = 1; k < need; k++) {
            if (!utf8_rfc3629_cont_valid(c0, k, pend[i + k])) { ok = false; break; }
        }
        if (ok) {
            cur = append_bytes(out, cap, cur, pend + i, (size_t)need);
            i += need;
        } else {
            i++;
        }
    }
    int rem = n - i;
    if (rem > 0 && i > 0) memmove(pend, pend + i, (size_t)rem);
    *plen = rem;
    return cur;
}

static size_t flush_valid_utf8(uint8_t *pend, int *plen, char *out, size_t cap, size_t cur) {
    int i = 0;
    int n = *plen;
    while (i < n) {
        uint8_t c0 = pend[i];
        int need = 1;
        if (c0 < 0x80) need = 1;
        else if ((c0 & 0xE0) == 0xC0) need = 2;
        else if ((c0 & 0xF0) == 0xE0) need = 3;
        else if ((c0 & 0xF8) == 0xF0) need = 4;
        else {
            /* Invalid lead byte -> U+FFFD */
            cur = append_bytes(out, cap, cur, "\xEF\xBF\xBD", 3);
            i++;
            continue;
        }
        if (i + need > n) {
            /* Check if remaining bytes are valid continuation bytes */
            bool ok_prefix = true;
            for (int k = i + 1; k < n; k++) {
                if ((pend[k] & 0xC0) != 0x80) { ok_prefix = false; break; }
            }
            if (ok_prefix) break; /* hold back incomplete sequence */
            cur = append_bytes(out, cap, cur, "\xEF\xBF\xBD", 3);
            i++;
            continue;
        }
        bool ok = true;
        for (int k = 1; k < need; k++) {
            if ((pend[i + k] & 0xC0) != 0x80) { ok = false; break; }
        }
        if (ok) {
            cur = append_bytes(out, cap, cur, pend + i, (size_t)need);
            i += need;
        } else {
            cur = append_bytes(out, cap, cur, "\xEF\xBF\xBD", 3);
            i++;
        }
    }
    int rem = n - i;
    if (rem > 0 && i > 0) memmove(pend, pend + i, (size_t)rem);
    *plen = rem;
    return cur;
}

void tripi_sdec_init(TriPiStreamDecoder *dec, const TriPiTokenizer *tok, bool skip_special) {
    memset(dec, 0, sizeof(*dec));
    dec->tok = tok;
    dec->skip_special = skip_special;
}

size_t tripi_sdec_push(TriPiStreamDecoder *dec, int32_t token_id, char *out_buf, size_t out_cap) {
    if (!dec || !dec->tok || !out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    const TriPiTokenizer *tok = dec->tok;
    if (token_id < 0 || token_id >= tok->vocab_size) return 0;
    if (dec->skip_special && tok->skip_decode_id[token_id]) return 0;

    const char *s = tok->str_pool + tok->tok_off[token_id];
    uint32_t slen = tok->tok_len[token_id];
    size_t cur = 0;

    if (tok->is_special_id[token_id]) {
        if (dec->pending_len > 0) {
            cur = flush_valid_utf8(dec->pending, &dec->pending_len, out_buf, out_cap, cur);
            if (dec->pending_len > 0) {
                cur = append_bytes(out_buf, out_cap, cur, "\xEF\xBF\xBD", 3);
                dec->pending_len = 0;
            }
        }
        cur = append_bytes(out_buf, out_cap, cur, s, slen);
        dec->first_emitted = true;
        out_buf[cur] = '\0';
        return cur;
    }

    int16_t bv = tok->byte_id_to_val[token_id];
    if (bv >= 0) {
        if (dec->pending_len < (int)sizeof(dec->pending)) {
            dec->pending[dec->pending_len++] = (uint8_t)bv;
        }
        if (tok->mode == TRIPI_TOK_MODE_BYTES) {
            cur = flush_valid_utf8_ignore(dec->pending, &dec->pending_len, out_buf, out_cap, cur);
        } else {
            cur = flush_valid_utf8(dec->pending, &dec->pending_len, out_buf, out_cap, cur);
        }
        if (cur > 0) dec->first_emitted = true;
        out_buf[cur] = '\0';
        return cur;
    }

    if (tok->mode == TRIPI_TOK_MODE_BPE) {
        size_t p = 0;
        while (p < slen) {
            uint32_t cp = 0;
            size_t cl = utf8_decode_one(s + p, slen - p, &cp);
            if (cp < 512 && tok->u2b[cp] >= 0) {
                if (dec->pending_len >= (int)sizeof(dec->pending) - 1) {
                    cur = flush_valid_utf8(dec->pending, &dec->pending_len, out_buf, out_cap, cur);
                }
                dec->pending[dec->pending_len++] = (uint8_t)tok->u2b[cp];
            } else {
                if (dec->pending_len > 0) {
                    cur = flush_valid_utf8(dec->pending, &dec->pending_len, out_buf, out_cap, cur);
                }
                cur = append_bytes(out_buf, out_cap, cur, s + p, cl);
            }
            p += cl;
        }
        if (dec->pending_len > 0) {
            cur = flush_valid_utf8(dec->pending, &dec->pending_len, out_buf, out_cap, cur);
        }
        if (cur > 0) dec->first_emitted = true;
        out_buf[cur] = '\0';
        return cur;
    }

    /* SentencePiece / SPM-BPE mode */
    if (dec->pending_len > 0) {
        cur = flush_valid_utf8(dec->pending, &dec->pending_len, out_buf, out_cap, cur);
    }
    size_t p = 0;
    bool strip_lead = (!dec->first_emitted && tok->add_space_prefix);
    while (p < slen) {
        if (p + 3 <= slen && memcmp(s + p, SPIECE_UNDERLINE, 3) == 0) {
            if (strip_lead && cur == 0) {
                strip_lead = false;
            } else {
                cur = append_bytes(out_buf, out_cap, cur, " ", 1);
            }
            p += 3;
        } else {
            if (strip_lead && cur == 0 && s[p] == ' ') {
                strip_lead = false;
                p++;
                continue;
            }
            strip_lead = false;
            cur = append_bytes(out_buf, out_cap, cur, s + p, 1);
            p++;
        }
    }
    if (cur > 0) dec->first_emitted = true;
    out_buf[cur] = '\0';
    return cur;
}

size_t tripi_sdec_finish(TriPiStreamDecoder *dec, char *out_buf, size_t out_cap) {
    if (!dec || !out_buf || out_cap == 0) return 0;
    out_buf[0] = '\0';
    if (dec->pending_len <= 0) return 0;
    if (dec->tok && dec->tok->mode == TRIPI_TOK_MODE_BYTES) {
        size_t cur = flush_valid_utf8_ignore(dec->pending, &dec->pending_len, out_buf, out_cap, 0);
        dec->pending_len = 0; /* drop incomplete trailing UTF-8 bytes (errors="ignore") */
        out_buf[cur] = '\0';
        return cur;
    }
    size_t cur = flush_valid_utf8(dec->pending, &dec->pending_len, out_buf, out_cap, 0);
    if (dec->pending_len > 0) {
        cur = append_bytes(out_buf, out_cap, cur, "\xEF\xBF\xBD", 3);
        dec->pending_len = 0;
    }
    out_buf[cur] = '\0';
    return cur;
}

char *tripi_tok_decode(
    const TriPiTokenizer *tok,
    const int32_t *ids,
    int32_t n_ids,
    bool skip_special,
    size_t *out_len
) {
    size_t cap = (size_t)(n_ids > 0 ? n_ids : 1) * 8 + 64;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t len = 0;
    TriPiStreamDecoder dec;
    tripi_sdec_init(&dec, tok, skip_special);
    char chunk[1024];
    for (int32_t i = 0; i < n_ids; i++) {
        size_t n = tripi_sdec_push(&dec, ids[i], chunk, sizeof(chunk));
        if (n > 0) {
            if (len + n + 16 > cap) {
                while (len + n + 16 > cap) cap *= 2;
                char *nb = (char *)realloc(buf, cap);
                if (!nb) { free(buf); return NULL; }
                buf = nb;
            }
            memcpy(buf + len, chunk, n);
            len += n;
        }
    }
    size_t tail = tripi_sdec_finish(&dec, chunk, sizeof(chunk));
    if (tail > 0) {
        if (len + tail + 1 > cap) {
            buf = (char *)realloc(buf, len + tail + 1);
            if (!buf) return NULL;
        }
        memcpy(buf + len, chunk, tail);
        len += tail;
    }
    buf[len] = '\0';
    if (out_len) *out_len = len;
    return buf;
}

/* ============================================================================
 * Chat Templates (matching tripi/serving/templates.py)
 * ============================================================================ */
typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_append(StrBuf *sb, const char *s, size_t n) {
    if (n == 0) return;
    if (sb->len + n + 1 > sb->cap) {
        size_t ncap = (sb->cap == 0) ? 512 : sb->cap;
        while (sb->len + n + 1 > ncap) ncap *= 2;
        char *nb = (char *)realloc(sb->buf, ncap);
        if (!nb) return;
        sb->buf = nb;
        sb->cap = ncap;
    }
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
}

static void sb_str(StrBuf *sb, const char *s) {
    if (s) sb_append(sb, s, strlen(s));
}

static bool qwen4exp_template_is_qwen35(const char *tmpl) {
    if (!tmpl || !tmpl[0]) return false;
    if (strstr(tmpl, "<think>\\n\\n</think>\\n\\n") != NULL ||
        strstr(tmpl, "<think>\n\n</think>\n\n") != NULL) {
        return true;
    }
    bool has_q4_off = (strstr(tmpl, "effort == 'off'") != NULL ||
                       strstr(tmpl, "effort == \"off\"") != NULL ||
                       strstr(tmpl, "'off')") != NULL ||
                       strstr(tmpl, "\"off\")") != NULL);
    if (!has_q4_off &&
        (strstr(tmpl, "<tool_response>") != NULL ||
         strstr(tmpl, "enable_thinking is defined and enable_thinking is false") != NULL)) {
        return true;
    }
    return false;
}

const char *tripi_chat_detect_template(
    const char *arch,
    const char *gguf_chat_template,
    const char *template_override
) {
    if (template_override && template_override[0]) return template_override;
    if (!arch) return "chatml";
    if (strcmp(arch, "qwen4exp") == 0) {
        return qwen4exp_template_is_qwen35(gguf_chat_template) ? "qwen35" : "qwen4";
    }
    if (strcmp(arch, "qwen35") == 0 || strcmp(arch, "qwen35moe") == 0 ||
        strcmp(arch, "qwen3moe") == 0 || strcmp(arch, "qwen3") == 0 ||
        strcmp(arch, "quokka") == 0 || strcmp(arch, "nanbeige") == 0 ||
        strcmp(arch, "nemotron_h_moe") == 0 || strcmp(arch, "nemotron_h") == 0) return "qwen35";
    if (strcmp(arch, "lfm3") == 0) return "lfm3";
    if (strcmp(arch, "flung") == 0) return "flung";
    if (strcmp(arch, "pixellm") == 0) return "pixellm";
    if (strcmp(arch, "zaya1") == 0) return "zaya1";
    if (strcmp(arch, "gemma4") == 0 || strcmp(arch, "gemma3n") == 0) return "gemma4";
    if (strcmp(arch, "gemma3") == 0 || strcmp(arch, "gemma2") == 0) return "gemma";
    if (strcmp(arch, "llama") == 0) return "llama3";
    if (strcmp(arch, "ernie4_5") == 0) return "ernie4_5";
    if (strcmp(arch, "gpt-oss") == 0) return "harmony";
    if (strcmp(arch, "muse-glimmer") == 0 || strcmp(arch, "muse_glimmer") == 0) return "muse-glimmer";
    return "chatml";
}

static const char *resolve_template_id(const char *arch, const char *override) {
    return tripi_chat_detect_template(arch, NULL, override);
}

const char *const *tripi_chat_stop_strings(const char *arch, const char *template_override) {
    static const char *const STOP_CHATML[]  = { "<|im_end|>", "<|endoftext|>", NULL };
    static const char *const STOP_ZAYA1[]   = { "<|im_end|>", "<eos>", NULL };
    static const char *const STOP_GEMMA4[]  = { "<turn|>", "<eos>", NULL };
    static const char *const STOP_GEMMA[]   = { "<end_of_turn>", "<eos>", NULL };
    static const char *const STOP_LLAMA3[]  = { "<|eot_id|>", "<|end_of_text|>", NULL };
    static const char *const STOP_ERNIE[]   = { "</s>", "\nUser:", NULL };
    static const char *const STOP_HARMONY[] = { "<|return|>", "<|endoftext|>", NULL };
    static const char *const STOP_GLIMMER[] = { "<|eot|>", "<|end_of_text|>", NULL };
    static const char *const STOP_PLAIN[]   = { "\nUser:", "</s>", NULL };
    static const char *const STOP_NONE[]    = { NULL };

    const char *tid = resolve_template_id(arch, template_override);
    if (strcmp(tid, "pixellm") == 0 || strcmp(tid, "raw") == 0) return STOP_NONE;
    if (strcmp(tid, "zaya1") == 0)   return STOP_ZAYA1;
    if (strcmp(tid, "gemma4") == 0)  return STOP_GEMMA4;
    if (strcmp(tid, "gemma") == 0)   return STOP_GEMMA;
    if (strcmp(tid, "llama3") == 0)  return STOP_LLAMA3;
    if (strcmp(tid, "ernie4_5") == 0) return STOP_ERNIE;
    if (strcmp(tid, "harmony") == 0) return STOP_HARMONY;
    if (strcmp(tid, "muse-glimmer") == 0 || strcmp(tid, "glimmer") == 0) return STOP_GLIMMER;
    if (strcmp(tid, "plain") == 0)   return STOP_PLAIN;
    return STOP_CHATML;
}

char *tripi_chat_render(
    const char *arch,
    const char *template_override,
    const TriPiChatMessage *msgs,
    int n_msgs,
    bool enable_thinking,
    size_t *out_len
) {
    const char *tid = resolve_template_id(arch, template_override);
    StrBuf sb = { NULL, 0, 0 };

    if (strcmp(tid, "qwen4") == 0) {
        sb_str(&sb, "<|im_start|>system\nReasoning effort is set to ");
        sb_str(&sb, enable_thinking ? "high" : "off");
        sb_str(&sb, ".<|im_end|>\n");
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            if (strcmp(role, "assistant") == 0) {
                sb_str(&sb, "<|im_start|>assistant\n<think></think>");
                sb_str(&sb, c);
                sb_str(&sb, "<|im_end|>\n");
            } else {
                sb_str(&sb, "<|im_start|>"); sb_str(&sb, role); sb_str(&sb, "\n");
                sb_str(&sb, c); sb_str(&sb, "<|im_end|>\n");
            }
        }
        sb_str(&sb, enable_thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
    } else if (strcmp(tid, "qwen35") == 0) {
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            sb_str(&sb, "<|im_start|>"); sb_str(&sb, role); sb_str(&sb, "\n");
            sb_str(&sb, c); sb_str(&sb, "<|im_end|>\n");
        }
        sb_str(&sb, enable_thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    } else if (strcmp(tid, "lfm3") == 0) {
        sb_str(&sb, "<|startoftext|>");
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            sb_str(&sb, "<|im_start|>"); sb_str(&sb, role); sb_str(&sb, "\n");
            if (strcmp(role, "assistant") == 0 && strstr(c, "<think>") == NULL) sb_str(&sb, "<think></think>");
            sb_str(&sb, c); sb_str(&sb, "<|im_end|>\n");
        }
        sb_str(&sb, enable_thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
    } else if (strcmp(tid, "flung") == 0) {
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            sb_str(&sb, "<|im_start|>"); sb_str(&sb, role); sb_str(&sb, "\n");
            sb_str(&sb, c); sb_str(&sb, "<|im_end|>\n");
        }
        sb_str(&sb, "<|im_start|>assistant\n");
    } else if (strcmp(tid, "zaya1") == 0) {
        bool has_sys = (n_msgs > 0 && msgs[0].role &&
                        (strcmp(msgs[0].role, "system") == 0 || strcmp(msgs[0].role, "developer") == 0));
        if (!has_sys) sb_str(&sb, "<|im_start|>system\n<|im_end|>\n");
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            sb_str(&sb, "<|im_start|>"); sb_str(&sb, role); sb_str(&sb, "\n");
            sb_str(&sb, c); sb_str(&sb, "<|im_end|>\n");
        }
        sb_str(&sb, enable_thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>\n\n");
    } else if (strcmp(tid, "gemma4") == 0) {
        bool has_sys = (n_msgs > 0 && msgs[0].role &&
                        (strcmp(msgs[0].role, "system") == 0 || strcmp(msgs[0].role, "developer") == 0));
        if (enable_thinking && !has_sys) {
            sb_str(&sb, "<|turn>system\n<|think|>\n<turn|>\n");
        }
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            if (strcmp(role, "assistant") == 0) role = "model";
            sb_str(&sb, "<|turn>"); sb_str(&sb, role); sb_str(&sb, "\n");
            if (i == 0 && enable_thinking && strcmp(role, "system") == 0) sb_str(&sb, "<|think|>\n");
            sb_str(&sb, c); sb_str(&sb, "<turn|>\n");
        }
        sb_str(&sb, "<|turn>model\n");
    } else if (strcmp(tid, "gemma") == 0) {
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            if (strcmp(role, "assistant") == 0) role = "model";
            sb_str(&sb, "<start_of_turn>"); sb_str(&sb, role); sb_str(&sb, "\n");
            sb_str(&sb, c); sb_str(&sb, "<end_of_turn>\n");
        }
        sb_str(&sb, "<start_of_turn>model\n");
    } else if (strcmp(tid, "llama3") == 0) {
        sb_str(&sb, "<|begin_of_text|>");
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            sb_str(&sb, "<|start_header_id|>"); sb_str(&sb, role); sb_str(&sb, "<|end_header_id|>\n\n");
            sb_str(&sb, c); sb_str(&sb, "<|eot_id|>");
        }
        sb_str(&sb, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if (strcmp(tid, "ernie4_5") == 0) {
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
                sb_str(&sb, c); sb_str(&sb, "\n");
            } else if (strcmp(role, "assistant") == 0) {
                sb_str(&sb, "Assistant: "); sb_str(&sb, c); sb_str(&sb, "</s>");
            } else {
                sb_str(&sb, "User: "); sb_str(&sb, c); sb_str(&sb, "\n");
            }
        }
        sb_str(&sb, "Assistant: ");
    } else if (strcmp(tid, "harmony") == 0) {
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            sb_str(&sb, "<|start|>"); sb_str(&sb, role); sb_str(&sb, "<|message|>");
            sb_str(&sb, c); sb_str(&sb, "<|end|>");
        }
        sb_str(&sb, "<|start|>assistant");
    } else if (strcmp(tid, "muse-glimmer") == 0 || strcmp(tid, "glimmer") == 0) {
        bool has_sys0 = (n_msgs > 0 && msgs[0].role &&
                         (strcmp(msgs[0].role, "system") == 0 || strcmp(msgs[0].role, "developer") == 0));
        sb_str(&sb, "<|begin_of_text|><|start|>system<|message|>"
                    "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                    "Knowledge cutoff: 2026-02-28.");
        if (has_sys0 && msgs[0].content && msgs[0].content[0]) {
            sb_str(&sb, "\n\n");
            sb_str(&sb, msgs[0].content);
        }
        sb_str(&sb, enable_thinking ? "\n\nReasoning strength: 512." : "\n\nReasoning strength: 8.");
        sb_str(&sb, "\n\nUse the appropriate recipient for each message:\n\n"
                    "- \"self\": private reasoning and tool planning.\n"
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
                    "including messages sent to the user before or between tool calls.\n"
                    "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
                    "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                    "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>");
        for (int i = has_sys0 ? 1 : 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "assistant") == 0) {
                sb_str(&sb, "<|start|>assistant to=user<|message|>");
                sb_str(&sb, c);
                sb_str(&sb, "<|eot|>");
            } else {
                sb_str(&sb, "<|start|>"); sb_str(&sb, role); sb_str(&sb, "<|message|>");
                sb_str(&sb, c); sb_str(&sb, "<|eot|>");
            }
        }
        sb_str(&sb, "<|start|>assistant");
    } else if (strcmp(tid, "pixellm") == 0 || strcmp(tid, "raw") == 0) {
        /* Raw UTF-8 pass-through with no invented chat template or special tokens. */
        for (int i = 0; i < n_msgs; i++) {
            const char *c = msgs[i].content ? msgs[i].content : "";
            size_t clen = strlen(c);
            if (clen == 0) continue;
            if (sb.len > 0 && sb.buf[sb.len - 1] != '\n') sb_str(&sb, "\n");
            sb_append(&sb, c, clen);
        }
    } else if (strcmp(tid, "plain") == 0) {
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
                sb_str(&sb, "System: "); sb_str(&sb, c); sb_str(&sb, "\n");
            } else if (strcmp(role, "assistant") == 0) {
                sb_str(&sb, "Assistant: "); sb_str(&sb, c); sb_str(&sb, "\n");
            } else {
                sb_str(&sb, "User: "); sb_str(&sb, c); sb_str(&sb, "\n");
            }
        }
        sb_str(&sb, "Assistant: ");
    } else {
        /* ChatML default */
        bool has_sys = (n_msgs > 0 && msgs[0].role &&
                        (strcmp(msgs[0].role, "system") == 0 || strcmp(msgs[0].role, "developer") == 0));
        if (!has_sys) {
            sb_str(&sb, "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
        }
        for (int i = 0; i < n_msgs; i++) {
            const char *role = msgs[i].role ? msgs[i].role : "user";
            const char *c    = msgs[i].content ? msgs[i].content : "";
            if (strcmp(role, "developer") == 0) role = "system";
            sb_str(&sb, "<|im_start|>"); sb_str(&sb, role); sb_str(&sb, "\n");
            sb_str(&sb, c); sb_str(&sb, "<|im_end|>\n");
        }
        sb_str(&sb, enable_thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n");
    }

    if (!sb.buf) sb.buf = strdup("");
    if (out_len) *out_len = sb.len;
    return sb.buf;
}
