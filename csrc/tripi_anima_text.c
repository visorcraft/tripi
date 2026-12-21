/*
 * tripi_anima_text.c - HF tokenizer.json (Qwen2/3 BPE + T5 Unigram SPM),
 * Qwen3-0.6B SafeTensors encoder, and 6-layer AnimaLLMAdapter.
 */
#define _GNU_SOURCE

#include "tripi_anima.h"
#include "tripi_json.h"
#include "tripi_safetensors.h"
#include "tripi_cpu_topo.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define ANIMA_HAS_NEON 1
#else
#define ANIMA_HAS_NEON 0
#endif

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool file_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static bool dir_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

/* =========================================================================
 * Config defaults & Anima model detection
 * ========================================================================= */

void tripi_anima_config_default(TriPiAnimaGenConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->prompt          = NULL;
    cfg->negative_prompt = "";
    cfg->width           = 512;
    cfg->height          = 512;
    cfg->steps           = 28;
    cfg->cfg_scale       = 4.5f;
    cfg->shift           = 3.0f;
    cfg->seed            = 42ULL;
    cfg->sampler         = TRIPI_ANIMA_SAMPLER_EULER;
    cfg->quant           = TRIPI_ANIMA_QUANT_Q8;
    cfg->teacache_thresh = 0.0f;
    /* W8: Opt-in quality-guarded TeaCache threshold (default 0.0 = off).
     * TRIPI_ANIMA_TEACACHE=auto selects conservative 0.10; explicit floats clamp to [0.0, 0.35]. */
    const char *tc_env = getenv("TRIPI_ANIMA_TEACACHE");
    if (tc_env && tc_env[0]) {
        if (strcmp(tc_env, "auto") == 0 || strcmp(tc_env, "AUTO") == 0) {
            cfg->teacache_thresh = 0.10f;
        } else {
            float v = strtof(tc_env, NULL);
            if (v < 0.0f) v = 0.0f;
            if (v > 0.35f) v = 0.35f;
            cfg->teacache_thresh = v;
        }
    }
    cfg->use_npu         = true;
    cfg->use_gpu         = true;
    cfg->vae_tiling      = false;
    cfg->n_threads       = 0;
    cfg->dit_path        = NULL;
    cfg->npu_pack_dir    = NULL;
}

bool tripi_anima_is_model_dir(const char *path) {
    if (!path || !path[0]) return false;
    char buf[1024];
    if (dir_exists(path)) {
        snprintf(buf, sizeof(buf), "%s/diffusers_merged/text_encoder/model.safetensors", path);
        if (file_exists(buf)) return true;
        snprintf(buf, sizeof(buf), "%s/text_encoder/model.safetensors", path);
        if (file_exists(buf)) return true;
        static const char *ANIMA_CKPTS[] = {
            "%s/Anima-Gem-2.9B-v3.safetensors",
            "%s/Anima-Gem-2.9B-v2.safetensors",
            "%s/Anima-Gem-2.9B-v1.1.safetensors",
            "%s/Anima-Gem-2.9B-v1.safetensors",
        };
        for (size_t i = 0; i < sizeof(ANIMA_CKPTS) / sizeof(ANIMA_CKPTS[0]); i++) {
            snprintf(buf, sizeof(buf), ANIMA_CKPTS[i], path);
            if (file_exists(buf)) return true;
        }
    } else if (file_exists(path)) {
        size_t n = strlen(path);
        if (n > 12 && strcmp(path + n - 12, ".safetensors") == 0) {
            TriPiSafetensors *st = tripi_st_open(path, NULL, 0);
            if (st) {
                bool is_anima = (tripi_st_find(st, "net.llm_adapter.embed.weight") != NULL) ||
                                (tripi_st_find(st, "net.blocks.0.self_attn.q_proj.weight") != NULL) ||
                                (tripi_st_find(st, "transformer_blocks.0.attn1.to_q.weight") != NULL);
                tripi_st_close(st);
                return is_anima;
            }
        }
    }
    return false;
}

/* =========================================================================
 * Hash & UTF-8 helpers
 * ========================================================================= */

static uint64_t fnv1a_bytes(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static size_t utf8_decode(const char *s, size_t len, uint32_t *cp) {
    if (len == 0) { *cp = 0; return 0; }
    uint8_t c0 = (uint8_t)s[0];
    if (c0 < 0x80u) { *cp = c0; return 1; }
    if ((c0 & 0xE0u) == 0xC0u && len >= 2) {
        *cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((uint8_t)s[1] & 0x3Fu);
        return 2;
    }
    if ((c0 & 0xF0u) == 0xE0u && len >= 3) {
        *cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
              ((uint32_t)((uint8_t)s[1] & 0x3Fu) << 6) |
              (uint32_t)((uint8_t)s[2] & 0x3Fu);
        return 3;
    }
    if ((c0 & 0xF8u) == 0xF0u && len >= 4) {
        *cp = ((uint32_t)(c0 & 0x07u) << 18) |
              ((uint32_t)((uint8_t)s[1] & 0x3Fu) << 12) |
              ((uint32_t)((uint8_t)s[2] & 0x3Fu) << 6) |
              (uint32_t)((uint8_t)s[3] & 0x3Fu);
        return 4;
    }
    *cp = c0;
    return 1;
}

static size_t utf8_encode(uint32_t cp, char *out) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp < 0x10000u) {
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

static bool cp_is_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    if (cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
        cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return true;
    return false;
}

static bool cp_is_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

static bool cp_is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    /* Latin-1 supplement letters, Latin Extended, Greek, Cyrillic, CJK, Kana, Hangul */
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00F6u) ||
        (cp >= 0x00F8u && cp <= 0x02FFu) || (cp >= 0x0370u && cp <= 0x052Fu) ||
        (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3400u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu)) return true;
    return false;
}

/* =========================================================================
 * 1. HuggingFace tokenizer.json Loader (Qwen2/3 BPE & T5 Unigram SPM)
 * ========================================================================= */

typedef enum {
    HF_TOK_BPE     = 0,
    HF_TOK_UNIGRAM = 1,
} HfTokKind;

typedef struct {
    char    *str;
    uint32_t len;
    int32_t  id;
} HfSpecialTok;

typedef struct {
    char    *piece;
    uint32_t len;
    float    score; /* Unigram log-prob */
} HfPiece;

typedef struct {
    uint64_t hash;
    int32_t  id; /* -1 = empty */
} StrToIdSlot;

typedef struct {
    uint64_t key;  /* ((uint64_t)a << 32) | (uint32_t)b */
    int32_t  rank; /* -1 = empty */
} MergeSlot;

struct TriPiHfTokenizer {
    HfTokKind     kind;
    int32_t       vocab_size;
    int32_t       unk_id;
    int32_t       eos_id;
    int32_t       pad_id;
    bool          append_eos;
    bool          metaspace_prepend;
    bool          whitespace_split;

    HfPiece      *pieces;
    int32_t       pieces_cap;
    uint32_t      max_piece_len;

    StrToIdSlot  *str2id;
    size_t        str2id_mask;

    MergeSlot    *merges;
    size_t        merges_mask;

    HfSpecialTok *specials;
    int32_t       n_specials;

    /* GPT-2 byte-to-unicode table (UTF-8 string per byte 0..255) */
    char          byte_utf8[256][4];
    uint8_t       byte_utf8_len[256];
};

static void init_gpt2_byte_table(TriPiHfTokenizer *t) {
    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33; b <= 126; b++) direct[b] = true;
    for (int b = 161; b <= 172; b++) direct[b] = true;
    for (int b = 174; b <= 255; b++) direct[b] = true;

    uint32_t extra = 256;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        t->byte_utf8_len[b] = (uint8_t)utf8_encode(cp, t->byte_utf8[b]);
    }
}

static size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

static int32_t hf_lookup_piece(const TriPiHfTokenizer *t, const char *s, size_t len) {
    if (!t->str2id || len == 0) return -1;
    uint64_t h = fnv1a_bytes(s, len);
    size_t idx = (size_t)h & t->str2id_mask;
    for (;;) {
        int32_t id = t->str2id[idx].id;
        if (id < 0) return -1;
        if (t->str2id[idx].hash == h &&
            t->pieces[id].len == (uint32_t)len &&
            memcmp(t->pieces[id].piece, s, len) == 0) {
            return id;
        }
        idx = (idx + 1u) & t->str2id_mask;
    }
}

static void hf_insert_piece(TriPiHfTokenizer *t, int32_t id, const char *s, size_t len) {
    uint64_t h = fnv1a_bytes(s, len);
    size_t idx = (size_t)h & t->str2id_mask;
    for (;;) {
        if (t->str2id[idx].id < 0) {
            t->str2id[idx].hash = h;
            t->str2id[idx].id = id;
            return;
        }
        if (t->str2id[idx].hash == h &&
            t->pieces[t->str2id[idx].id].len == (uint32_t)len &&
            memcmp(t->pieces[t->str2id[idx].id].piece, s, len) == 0) {
            return;
        }
        idx = (idx + 1u) & t->str2id_mask;
    }
}

static int32_t hf_lookup_merge(const TriPiHfTokenizer *t, int32_t a, int32_t b) {
    if (!t->merges) return -1;
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint64_t h = key * 11400714819323198485ULL;
    size_t idx = (size_t)(h >> 32) & t->merges_mask;
    for (;;) {
        int32_t r = t->merges[idx].rank;
        if (r < 0) return -1;
        if (t->merges[idx].key == key) return r;
        idx = (idx + 1u) & t->merges_mask;
    }
}

static void hf_insert_merge(TriPiHfTokenizer *t, int32_t a, int32_t b, int32_t rank) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint64_t h = key * 11400714819323198485ULL;
    size_t idx = (size_t)(h >> 32) & t->merges_mask;
    for (;;) {
        if (t->merges[idx].rank < 0) {
            t->merges[idx].key = key;
            t->merges[idx].rank = rank;
            return;
        }
        if (t->merges[idx].key == key) return;
        idx = (idx + 1u) & t->merges_mask;
    }
}

static int cmp_special_len_desc(const void *pa, const void *pb) {
    const HfSpecialTok *a = (const HfSpecialTok *)pa;
    const HfSpecialTok *b = (const HfSpecialTok *)pb;
    if (b->len != a->len) return (b->len > a->len) ? 1 : -1;
    return a->id - b->id;
}

TriPiHfTokenizer *tripi_hf_tok_load(const char *path, char *err, size_t err_cap) {
    TriPiJson *root = tripi_json_parse_file(path);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        set_err(err, err_cap, "failed to parse tokenizer JSON: %s", path ? path : "(null)");
        tripi_json_free(root);
        return NULL;
    }

    const TriPiJson *model = tripi_json_get(root, "model");
    if (!model || model->type != TRIPI_JSON_OBJECT) {
        set_err(err, err_cap, "tokenizer.json missing model object");
        tripi_json_free(root);
        return NULL;
    }
    const char *mtype = tripi_json_get_str(model, "type", "");
    TriPiHfTokenizer *t = (TriPiHfTokenizer *)calloc(1, sizeof(*t));
    if (!t) {
        tripi_json_free(root);
        return NULL;
    }
    t->unk_id = -1;
    t->eos_id = -1;
    t->pad_id = -1;
    init_gpt2_byte_table(t);

    if (strcmp(mtype, "BPE") == 0) {
        t->kind = HF_TOK_BPE;
    } else if (strcmp(mtype, "Unigram") == 0) {
        t->kind = HF_TOK_UNIGRAM;
    } else {
        set_err(err, err_cap, "unsupported HF tokenizer model type: %s", mtype);
        tripi_json_free(root);
        free(t);
        return NULL;
    }

    /* Inspect pre_tokenizer & post_processor */
    const TriPiJson *pre = tripi_json_get(root, "pre_tokenizer");
    if (pre && pre->type == TRIPI_JSON_OBJECT) {
        const char *pt = tripi_json_get_str(pre, "type", "");
        if (strcmp(pt, "Sequence") == 0) {
            const TriPiJson *arr = tripi_json_get(pre, "pretokenizers");
            for (size_t i = 0; i < tripi_json_len(arr); i++) {
                const TriPiJson *sub = tripi_json_at(arr, i);
                const char *st = tripi_json_get_str(sub, "type", "");
                if (strcmp(st, "WhitespaceSplit") == 0) t->whitespace_split = true;
                if (strcmp(st, "Metaspace") == 0) t->metaspace_prepend = true;
            }
        } else if (strcmp(pt, "Metaspace") == 0) {
            t->metaspace_prepend = true;
        }
    }

    const TriPiJson *post = tripi_json_get(root, "post_processor");
    if (post && post->type == TRIPI_JSON_OBJECT) {
        const char *pt = tripi_json_get_str(post, "type", "");
        if (strcmp(pt, "TemplateProcessing") == 0) {
            const TriPiJson *single = tripi_json_get(post, "single");
            for (size_t i = 0; i < tripi_json_len(single); i++) {
                const TriPiJson *item = tripi_json_at(single, i);
                const TriPiJson *sp = tripi_json_get(item, "SpecialToken");
                if (sp && strcmp(tripi_json_get_str(sp, "id", ""), "</s>") == 0) {
                    t->append_eos = true;
                }
            }
        }
    }

    /* Determine vocab capacity from model.vocab + added_tokens */
    int32_t max_id = 0;
    const TriPiJson *jvocab = tripi_json_get(model, "vocab");
    if (t->kind == HF_TOK_BPE) {
        if (!jvocab || jvocab->type != TRIPI_JSON_OBJECT) {
            set_err(err, err_cap, "BPE tokenizer missing vocab object");
            tripi_json_free(root);
            tripi_hf_tok_free(t);
            return NULL;
        }
        for (size_t i = 0; i < jvocab->v.obj.len; i++) {
            int32_t id = (int32_t)jvocab->v.obj.vals[i]->v.num;
            if (id > max_id) max_id = id;
        }
    } else {
        if (!jvocab || jvocab->type != TRIPI_JSON_ARRAY) {
            set_err(err, err_cap, "Unigram tokenizer missing vocab array");
            tripi_json_free(root);
            tripi_hf_tok_free(t);
            return NULL;
        }
        max_id = (int32_t)jvocab->v.arr.len - 1;
        t->unk_id = (int32_t)tripi_json_get_i64(model, "unk_id", 2);
    }

    const TriPiJson *added = tripi_json_get(root, "added_tokens");
    if (added && added->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < added->v.arr.len; i++) {
            int32_t id = (int32_t)tripi_json_get_i64(added->v.arr.items[i], "id", -1);
            if (id > max_id) max_id = id;
        }
    }

    t->vocab_size = max_id + 1;
    t->pieces_cap = t->vocab_size;
    t->pieces = (HfPiece *)calloc((size_t)t->pieces_cap, sizeof(HfPiece));
    size_t ht_cap = next_pow2((size_t)t->vocab_size * 2u + 64u);
    t->str2id = (StrToIdSlot *)malloc(ht_cap * sizeof(StrToIdSlot));
    if (!t->pieces || !t->str2id) {
        tripi_json_free(root);
        tripi_hf_tok_free(t);
        return NULL;
    }
    for (size_t i = 0; i < ht_cap; i++) {
        t->str2id[i].hash = 0;
        t->str2id[i].id = -1;
    }
    t->str2id_mask = ht_cap - 1u;

    /* Populate vocab */
    if (t->kind == HF_TOK_BPE) {
        for (size_t i = 0; i < jvocab->v.obj.len; i++) {
            const char *k = jvocab->v.obj.keys[i];
            int32_t id = (int32_t)jvocab->v.obj.vals[i]->v.num;
            if (id < 0 || id >= t->pieces_cap) continue;
            size_t kl = strlen(k);
            t->pieces[id].piece = (char *)malloc(kl + 1u);
            if (!t->pieces[id].piece) continue;
            memcpy(t->pieces[id].piece, k, kl + 1u);
            t->pieces[id].len = (uint32_t)kl;
            if (kl > t->max_piece_len) t->max_piece_len = (uint32_t)kl;
            hf_insert_piece(t, id, k, kl);
        }
    } else {
        for (size_t i = 0; i < jvocab->v.arr.len; i++) {
            const TriPiJson *pair = jvocab->v.arr.items[i];
            if (!pair || pair->type != TRIPI_JSON_ARRAY || pair->v.arr.len < 2) continue;
            const TriPiJson *ps = pair->v.arr.items[0];
            const TriPiJson *sc = pair->v.arr.items[1];
            if (!ps || ps->type != TRIPI_JSON_STRING || !sc || sc->type != TRIPI_JSON_NUMBER) continue;
            int32_t id = (int32_t)i;
            size_t kl = ps->v.str.len;
            t->pieces[id].piece = (char *)malloc(kl + 1u);
            if (!t->pieces[id].piece) continue;
            memcpy(t->pieces[id].piece, ps->v.str.s, kl + 1u);
            t->pieces[id].len = (uint32_t)kl;
            t->pieces[id].score = (float)sc->v.num;
            if (kl > t->max_piece_len) t->max_piece_len = (uint32_t)kl;
            hf_insert_piece(t, id, ps->v.str.s, kl);
        }
    }

    /* Populate added_tokens */
    if (added && added->type == TRIPI_JSON_ARRAY && added->v.arr.len > 0) {
        t->specials = (HfSpecialTok *)calloc(added->v.arr.len, sizeof(HfSpecialTok));
        if (t->specials) {
            for (size_t i = 0; i < added->v.arr.len; i++) {
                const TriPiJson *at = added->v.arr.items[i];
                int32_t id = (int32_t)tripi_json_get_i64(at, "id", -1);
                const char *content = tripi_json_get_str(at, "content", NULL);
                if (id < 0 || id >= t->pieces_cap || !content || !content[0]) continue;
                size_t cl = strlen(content);
                if (!t->pieces[id].piece) {
                    t->pieces[id].piece = (char *)malloc(cl + 1u);
                    if (t->pieces[id].piece) {
                        memcpy(t->pieces[id].piece, content, cl + 1u);
                        t->pieces[id].len = (uint32_t)cl;
                        hf_insert_piece(t, id, content, cl);
                    }
                }
                if (strcmp(content, "</s>") == 0 || strcmp(content, "<|endoftext|>") == 0) {
                    t->eos_id = id;
                } else if (strcmp(content, "<pad>") == 0) {
                    t->pad_id = id;
                } else if (strcmp(content, "<unk>") == 0 && t->unk_id < 0) {
                    t->unk_id = id;
                }
                HfSpecialTok *sp = &t->specials[t->n_specials++];
                sp->str = (char *)malloc(cl + 1u);
                if (sp->str) {
                    memcpy(sp->str, content, cl + 1u);
                    sp->len = (uint32_t)cl;
                    sp->id = id;
                } else {
                    t->n_specials--;
                }
            }
            if (t->n_specials > 1) {
                qsort(t->specials, (size_t)t->n_specials, sizeof(HfSpecialTok), cmp_special_len_desc);
            }
        }
    }

    /* Populate BPE merges */
    if (t->kind == HF_TOK_BPE) {
        const TriPiJson *jmerges = tripi_json_get(model, "merges");
        if (jmerges && jmerges->type == TRIPI_JSON_ARRAY && jmerges->v.arr.len > 0) {
            size_t mcap = next_pow2(jmerges->v.arr.len * 2u + 64u);
            t->merges = (MergeSlot *)malloc(mcap * sizeof(MergeSlot));
            if (!t->merges) {
                tripi_json_free(root);
                tripi_hf_tok_free(t);
                return NULL;
            }
            for (size_t i = 0; i < mcap; i++) {
                t->merges[i].key = 0;
                t->merges[i].rank = -1;
            }
            t->merges_mask = mcap - 1u;

            for (size_t i = 0; i < jmerges->v.arr.len; i++) {
                const TriPiJson *m = jmerges->v.arr.items[i];
                const char *s1 = NULL, *s2 = NULL;
                size_t l1 = 0, l2 = 0;
                if (m && m->type == TRIPI_JSON_ARRAY && m->v.arr.len == 2 &&
                    m->v.arr.items[0]->type == TRIPI_JSON_STRING &&
                    m->v.arr.items[1]->type == TRIPI_JSON_STRING) {
                    s1 = m->v.arr.items[0]->v.str.s;
                    l1 = m->v.arr.items[0]->v.str.len;
                    s2 = m->v.arr.items[1]->v.str.s;
                    l2 = m->v.arr.items[1]->v.str.len;
                } else if (m && m->type == TRIPI_JSON_STRING) {
                    const char *sp = strchr(m->v.str.s, ' ');
                    if (sp) {
                        s1 = m->v.str.s;
                        l1 = (size_t)(sp - s1);
                        s2 = sp + 1;
                        l2 = m->v.str.len - l1 - 1u;
                    }
                }
                if (s1 && s2) {
                    int32_t id1 = hf_lookup_piece(t, s1, l1);
                    int32_t id2 = hf_lookup_piece(t, s2, l2);
                    if (id1 >= 0 && id2 >= 0) {
                        hf_insert_merge(t, id1, id2, (int32_t)i);
                    }
                }
            }
        }
    }

    tripi_json_free(root);
    return t;
}

void tripi_hf_tok_free(TriPiHfTokenizer *t) {
    if (!t) return;
    if (t->pieces) {
        for (int32_t i = 0; i < t->pieces_cap; i++) free(t->pieces[i].piece);
        free(t->pieces);
    }
    free(t->str2id);
    free(t->merges);
    if (t->specials) {
        for (int32_t i = 0; i < t->n_specials; i++) free(t->specials[i].str);
        free(t->specials);
    }
    free(t);
}

int32_t tripi_hf_tok_vocab_size(const TriPiHfTokenizer *tok) { return tok ? tok->vocab_size : 0; }
int32_t tripi_hf_tok_eos_id(const TriPiHfTokenizer *tok)     { return tok ? tok->eos_id : -1; }
int32_t tripi_hf_tok_pad_id(const TriPiHfTokenizer *tok)     { return tok ? tok->pad_id : -1; }

/* ---- Qwen2/3 GPT-2 regex pre-tokenizer + BPE ---- */

static size_t qwen2_next_chunk(const char *s, size_t len) {
    if (len == 0) return 0;

    /* 1. (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[0] == '\'' && len >= 2) {
        char c1 = (char)tolower((unsigned char)s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (len >= 3) {
            char c2 = (char)tolower((unsigned char)s[2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }

    uint32_t cp0 = 0;
    size_t n0 = utf8_decode(s, len, &cp0);

    /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (cp_is_letter(cp0)) {
        size_t pos = n0;
        while (pos < len) {
            uint32_t cp = 0;
            size_t cn = utf8_decode(s + pos, len - pos, &cp);
            if (!cp_is_letter(cp)) break;
            pos += cn;
        }
        return pos;
    }
    if (cp0 != '\r' && cp0 != '\n' && !cp_is_digit(cp0) && n0 < len) {
        uint32_t cp1 = 0;
        size_t n1 = utf8_decode(s + n0, len - n0, &cp1);
        if (cp_is_letter(cp1)) {
            size_t pos = n0 + n1;
            while (pos < len) {
                uint32_t cp = 0;
                size_t cn = utf8_decode(s + pos, len - pos, &cp);
                if (!cp_is_letter(cp)) break;
                pos += cn;
            }
            return pos;
        }
    }

    /* 3. \p{N} (single digit in Qwen2/3) */
    if (cp_is_digit(cp0)) return n0;

    /* 4.  ?[^\s\p{L}\p{N}]+[\r\n]* */
    {
        size_t pos = 0;
        if (s[0] == ' ' && len > 1) {
            uint32_t cp1 = 0;
            utf8_decode(s + 1, len - 1, &cp1);
            if (!cp_is_space(cp1) && !cp_is_letter(cp1) && !cp_is_digit(cp1)) {
                pos = 1;
            }
        }
        if (pos == 1 || (!cp_is_space(cp0) && !cp_is_letter(cp0) && !cp_is_digit(cp0))) {
            while (pos < len) {
                uint32_t cp = 0;
                size_t cn = utf8_decode(s + pos, len - pos, &cp);
                if (cp_is_space(cp) || cp_is_letter(cp) || cp_is_digit(cp)) break;
                pos += cn;
            }
            while (pos < len && (s[pos] == '\r' || s[pos] == '\n')) pos++;
            return pos;
        }
    }

    /* 5. \s*[\r\n]+ */
    if (cp_is_space(cp0)) {
        size_t pos = 0;
        size_t last_nl = 0;
        while (pos < len) {
            uint32_t cp = 0;
            size_t cn = utf8_decode(s + pos, len - pos, &cp);
            if (!cp_is_space(cp)) break;
            pos += cn;
            if (cp == '\r' || cp == '\n') last_nl = pos;
        }
        if (last_nl > 0) return last_nl;

        /* 6. \s+(?!\S) | \s+ */
        if (pos < len) {
            /* Followed by non-space: back off last single space if pos > n0 */
            size_t prev = 0, p = 0;
            while (p < pos) {
                uint32_t cp = 0;
                size_t cn = utf8_decode(s + p, pos - p, &cp);
                prev = p;
                p += cn;
            }
            if (prev > 0) return prev;
        }
        return pos;
    }

    return n0;
}

static int32_t encode_bpe_chunk(
    const TriPiHfTokenizer *t,
    const char *chunk,
    size_t len,
    int32_t *out,
    int32_t cap
) {
    if (len == 0) return 0;

    /* Map raw bytes to GPT-2 unicode string, then look up single-byte token IDs */
    int32_t stack_ids[256];
    int32_t *ids = (len <= 256) ? stack_ids : (int32_t *)malloc(len * sizeof(int32_t));
    if (!ids) return -1;

    int32_t n = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)chunk[i];
        int32_t id = hf_lookup_piece(t, t->byte_utf8[b], t->byte_utf8_len[b]);
        if (id >= 0) ids[n++] = id;
    }

    /* Repeatedly apply best-rank merge */
    char merged_buf[2048];
    while (n >= 2) {
        int32_t best_rank = 0x7FFFFFFF;
        int32_t best_pos = -1;
        for (int32_t i = 0; i + 1 < n; i++) {
            int32_t r = hf_lookup_merge(t, ids[i], ids[i + 1]);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_pos = i;
            }
        }
        if (best_pos < 0) break;

        /* Merge all non-overlapping occurrences of (a, b) with best_rank?
         * Standard HF BPE merges the pair (a, b) wherever it appears left-to-right. */
        int32_t a = ids[best_pos];
        int32_t b = ids[best_pos + 1];
        uint32_t la = t->pieces[a].len;
        uint32_t lb = t->pieces[b].len;
        int32_t ab_id = -1;
        if (la + lb < sizeof(merged_buf)) {
            memcpy(merged_buf, t->pieces[a].piece, la);
            memcpy(merged_buf + la, t->pieces[b].piece, lb);
            ab_id = hf_lookup_piece(t, merged_buf, la + lb);
        } else {
            char *tmp = (char *)malloc(la + lb + 1u);
            if (tmp) {
                memcpy(tmp, t->pieces[a].piece, la);
                memcpy(tmp + la, t->pieces[b].piece, lb);
                ab_id = hf_lookup_piece(t, tmp, la + lb);
                free(tmp);
            }
        }
        if (ab_id < 0) break;

        int32_t w = 0;
        for (int32_t i = 0; i < n; ) {
            if (i + 1 < n && ids[i] == a && ids[i + 1] == b) {
                ids[w++] = ab_id;
                i += 2;
            } else {
                ids[w++] = ids[i++];
            }
        }
        n = w;
    }

    int32_t copy = n < cap ? n : cap;
    for (int32_t i = 0; i < copy; i++) out[i] = ids[i];
    if (ids != stack_ids) free(ids);
    return copy;
}

/* ---- T5 Unigram SentencePiece Viterbi ---- */

static int32_t encode_unigram_word(
    const TriPiHfTokenizer *t,
    const char *word,
    size_t len,
    int32_t *out,
    int32_t cap
) {
    if (len == 0) return 0;

    /* Prepend U+2581 ("▁" = 0xE2 0x96 0x81) if metaspace_prepend */
    size_t mlen = len + (t->metaspace_prepend ? 3u : 0u);
    char stack_buf[512];
    char *buf = (mlen < sizeof(stack_buf)) ? stack_buf : (char *)malloc(mlen + 1u);
    if (!buf) return -1;

    if (t->metaspace_prepend) {
        buf[0] = (char)0xE2u;
        buf[1] = (char)0x96u;
        buf[2] = (char)0x81u;
        memcpy(buf + 3, word, len);
    } else {
        memcpy(buf, word, len);
    }
    buf[mlen] = '\0';

    /* Viterbi DP over byte positions 0..mlen */
    double *best_score = (double *)malloc((mlen + 1u) * sizeof(double));
    int32_t *best_prev = (int32_t *)malloc((mlen + 1u) * sizeof(int32_t));
    int32_t *best_id   = (int32_t *)malloc((mlen + 1u) * sizeof(int32_t));
    if (!best_score || !best_prev || !best_id) {
        free(best_score); free(best_prev); free(best_id);
        if (buf != stack_buf) free(buf);
        return -1;
    }
    for (size_t i = 0; i <= mlen; i++) {
        best_score[i] = -1e30;
        best_prev[i] = -1;
        best_id[i] = -1;
    }
    best_score[0] = 0.0;

    const double UNK_PENALTY = -100.0;
    size_t max_plen = t->max_piece_len > 0 ? t->max_piece_len : 64u;

    for (size_t i = 0; i < mlen; ) {
        uint32_t cp = 0;
        size_t clen = utf8_decode(buf + i, mlen - i, &cp);
        if (best_score[i] > -1e29) {
            bool matched_any = false;
            size_t lim = mlen - i;
            if (lim > max_plen) lim = max_plen;
            for (size_t l = 1; l <= lim; l++) {
                /* Only test UTF-8 codepoint boundaries */
                if (i + l < mlen && (((uint8_t)buf[i + l] & 0xC0u) == 0x80u)) continue;
                int32_t id = hf_lookup_piece(t, buf + i, l);
                if (id >= 0 && id != t->unk_id) {
                    double sc = best_score[i] + (double)t->pieces[id].score;
                    if (sc > best_score[i + l]) {
                        best_score[i + l] = sc;
                        best_prev[i + l] = (int32_t)i;
                        best_id[i + l] = id;
                    }
                    matched_any = true;
                }
            }
            if (!matched_any) {
                double sc = best_score[i] + UNK_PENALTY;
                if (sc > best_score[i + clen]) {
                    best_score[i + clen] = sc;
                    best_prev[i + clen] = (int32_t)i;
                    best_id[i + clen] = t->unk_id >= 0 ? t->unk_id : 2;
                }
            }
        }
        i += clen;
    }

    /* Backtrack */
    int32_t *rev = (int32_t *)malloc((mlen + 1u) * sizeof(int32_t));
    int32_t n = 0;
    if (rev) {
        int32_t cur = (int32_t)mlen;
        while (cur > 0 && best_prev[cur] >= 0) {
            rev[n++] = best_id[cur];
            cur = best_prev[cur];
        }
    }

    /* Fuse consecutive unk_id tokens (SentencePiece standard) and reverse */
    int32_t written = 0;
    int32_t prev_emitted = -1;
    for (int32_t i = n - 1; i >= 0 && written < cap; i--) {
        int32_t id = rev[i];
        if (id == t->unk_id && prev_emitted == t->unk_id) continue;
        out[written++] = id;
        prev_emitted = id;
    }

    free(rev);
    free(best_score);
    free(best_prev);
    free(best_id);
    if (buf != stack_buf) free(buf);
    return written;
}

static int32_t encode_plain_segment(
    const TriPiHfTokenizer *t,
    const char *seg,
    size_t len,
    int32_t *out,
    int32_t cap
) {
    int32_t total = 0;
    if (t->kind == HF_TOK_BPE) {
        size_t pos = 0;
        while (pos < len && total < cap) {
            size_t clen = qwen2_next_chunk(seg + pos, len - pos);
            if (clen == 0) clen = 1;
            int32_t k = encode_bpe_chunk(t, seg + pos, clen, out + total, cap - total);
            if (k < 0) return -1;
            total += k;
            pos += clen;
        }
    } else {
        /* WhitespaceSplit + Metaspace + Unigram Viterbi */
        size_t pos = 0;
        while (pos < len && total < cap) {
            while (pos < len) {
                uint32_t cp = 0;
                size_t cn = utf8_decode(seg + pos, len - pos, &cp);
                if (!cp_is_space(cp)) break;
                pos += cn;
            }
            if (pos >= len) break;
            size_t start = pos;
            while (pos < len) {
                uint32_t cp = 0;
                size_t cn = utf8_decode(seg + pos, len - pos, &cp);
                if (cp_is_space(cp)) break;
                pos += cn;
            }
            int32_t k = encode_unigram_word(t, seg + start, pos - start, out + total, cap - total);
            if (k < 0) return -1;
            total += k;
        }
    }
    return total;
}

int32_t tripi_hf_tok_encode(
    const TriPiHfTokenizer *t,
    const char *text,
    size_t text_len,
    int32_t *out_ids,
    int32_t max_ids
) {
    if (!t || !out_ids || max_ids <= 0) return -1;
    if (!text) text_len = 0;

    int32_t body_cap = (t->append_eos && t->eos_id >= 0) ? (max_ids - 1) : max_ids;
    if (body_cap < 0) body_cap = 0;

    int32_t total = 0;
    size_t pos = 0;
    size_t seg_start = 0;

    while (pos < text_len && total < body_cap) {
        int32_t matched_sp = -1;
        for (int32_t s = 0; s < t->n_specials; s++) {
            uint32_t sl = t->specials[s].len;
            if (sl > 0 && pos + sl <= text_len &&
                memcmp(text + pos, t->specials[s].str, sl) == 0) {
                matched_sp = s;
                break;
            }
        }
        if (matched_sp >= 0) {
            if (pos > seg_start) {
                int32_t k = encode_plain_segment(t, text + seg_start, pos - seg_start,
                                                 out_ids + total, body_cap - total);
                if (k < 0) return -1;
                total += k;
            }
            if (total < body_cap) {
                out_ids[total++] = t->specials[matched_sp].id;
            }
            pos += t->specials[matched_sp].len;
            seg_start = pos;
        } else {
            pos++;
        }
    }

    if (seg_start < text_len && total < body_cap) {
        int32_t k = encode_plain_segment(t, text + seg_start, text_len - seg_start,
                                         out_ids + total, body_cap - total);
        if (k < 0) return -1;
        total += k;
    }

    if (t->append_eos && t->eos_id >= 0 && total < max_ids) {
        out_ids[total++] = t->eos_id;
    }
    return total;
}

/* =========================================================================
 * BF16 / Math / Threadpool Primitives for Qwen3-0.6B & AnimaLLMAdapter
 * ========================================================================= */

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static inline float gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

static void rmsnorm_f32_bf16w(
    float *dst,
    const float *src,
    const uint16_t *w_bf16,
    int dim,
    float eps
) {
    float ss = 0.0f;
#if ANIMA_HAS_NEON
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t v = vld1q_f32(src + i);
        acc = vfmaq_f32(acc, v, v);
    }
    ss = vaddvq_f32(acc);
    for (; i < dim; i++) ss += src[i] * src[i];
#else
    for (int i = 0; i < dim; i++) ss += src[i] * src[i];
#endif
    float inv = 1.0f / sqrtf(ss / (float)dim + eps);
    for (int i = 0; i < dim; i++) {
        dst[i] = src[i] * inv * bf16_to_f32(w_bf16[i]);
    }
}

static void apply_rope_rotate_half(
    float *vec, /* [n_heads, head_dim] */
    int n_heads,
    int head_dim,
    const float *cos_row, /* [head_dim/2] */
    const float *sin_row  /* [head_dim/2] */
) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + (size_t)h * (size_t)head_dim;
        for (int i = 0; i < half; i++) {
            float x1 = v[i];
            float x2 = v[i + half];
            float c = cos_row[i];
            float s = sin_row[i];
            v[i]        = x1 * c - x2 * s;
            v[i + half] = x2 * c + x1 * s;
        }
    }
}

static void precompute_rope(
    float *cos_tbl, /* [max_pos, head_dim/2] */
    float *sin_tbl, /* [max_pos, head_dim/2] */
    int max_pos,
    int head_dim,
    float theta
) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        double inv_freq = 1.0 / pow((double)theta, (double)(2 * i) / (double)head_dim);
        for (int p = 0; p < max_pos; p++) {
            double ang = (double)p * inv_freq;
            cos_tbl[(size_t)p * (size_t)half + (size_t)i] = (float)cos(ang);
            sin_tbl[(size_t)p * (size_t)half + (size_t)i] = (float)sin(ang);
        }
    }
}

/* Dot product of f32[K] with bf16[K] */
static inline float dot_f32_bf16(const float *a, const uint16_t *b, int K) {
#if ANIMA_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        uint16x8_t bu = vld1q_u16(b + k);
        uint32x4_t lo = vshll_n_u16(vget_low_u16(bu), 16);
        uint32x4_t hi = vshll_n_u16(vget_high_u16(bu), 16);
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k),     vreinterpretq_f32_u32(lo));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4), vreinterpretq_f32_u32(hi));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < K; k++) sum += a[k] * bf16_to_f32(b[k]);
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < K; k++) sum += a[k] * bf16_to_f32(b[k]);
    return sum;
#endif
}

typedef struct {
    const float    *X;      /* [M, K] */
    const uint16_t *W_bf16; /* [N, K] */
    const uint16_t *B_bf16; /* [N] or NULL */
    float          *Y;      /* [M, N] */
    int             M;
    int             N;
    int             K;
    int             n_start;
    int             n_end;
} Bf16GemmTask;

static void *bf16_gemm_worker(void *arg) {
    const Bf16GemmTask *t = (const Bf16GemmTask *)arg;
    for (int n = t->n_start; n < t->n_end; n++) {
        const uint16_t *wrow = t->W_bf16 + (size_t)n * (size_t)t->K;
        float bias = t->B_bf16 ? bf16_to_f32(t->B_bf16[n]) : 0.0f;
        for (int m = 0; m < t->M; m++) {
            const float *xrow = t->X + (size_t)m * (size_t)t->K;
            t->Y[(size_t)m * (size_t)t->N + (size_t)n] = dot_f32_bf16(xrow, wrow, t->K) + bias;
        }
    }
    return NULL;
}

static void linear_f32_bf16w(
    float *Y,               /* [M, N] */
    const float *X,         /* [M, K] */
    const uint16_t *W_bf16, /* [N, K] */
    const uint16_t *B_bf16, /* [N] or NULL */
    int M, int N, int K,
    int n_threads
) {
    if (n_threads <= 1 || N < 64 || (size_t)M * (size_t)N * (size_t)K < 65536u) {
        Bf16GemmTask task = { X, W_bf16, B_bf16, Y, M, N, K, 0, N };
        bf16_gemm_worker(&task);
        return;
    }
    if (n_threads > 8) n_threads = 8;
    pthread_t th[8];
    Bf16GemmTask tasks[8];
    int active = 0;
    for (int i = 0; i < n_threads; i++) {
        int s = (N * i) / n_threads;
        int e = (N * (i + 1)) / n_threads;
        if (s >= e) continue;
        tasks[active] = (Bf16GemmTask){ X, W_bf16, B_bf16, Y, M, N, K, s, e };
        active++;
    }
    for (int i = 1; i < active; i++) {
        pthread_create(&th[i], NULL, bf16_gemm_worker, &tasks[i]);
    }
    bf16_gemm_worker(&tasks[0]);
    for (int i = 1; i < active; i++) {
        pthread_join(th[i], NULL);
    }
}

/* =========================================================================
 * 2. Qwen3-0.6B + 6-layer AnimaLLMAdapter Weight Structures & Loader
 * ========================================================================= */

#define QWEN3_LAYERS 28
#define QWEN3_DIM    1024
#define QWEN3_FF     3072
#define QWEN3_NH     16
#define QWEN3_NKV    8
#define QWEN3_HD     128
#define QWEN3_EPS    1e-6f
#define QWEN3_THETA  1000000.0f

#define ADAPTER_LAYERS 6
#define ADAPTER_DIM    1024
#define ADAPTER_FF     4096
#define ADAPTER_NH     16
#define ADAPTER_HD     64
#define ADAPTER_EPS    1e-6f
#define ADAPTER_THETA  10000.0f

typedef struct {
    const uint16_t *input_ln;
    const uint16_t *q_proj;
    const uint16_t *k_proj;
    const uint16_t *v_proj;
    const uint16_t *o_proj;
    const uint16_t *q_norm;
    const uint16_t *k_norm;
    const uint16_t *post_ln;
    const uint16_t *gate_proj;
    const uint16_t *up_proj;
    const uint16_t *down_proj;
} Qwen3LayerW;

typedef struct {
    const uint16_t *norm_sa;
    const uint16_t *sa_q, *sa_k, *sa_v, *sa_o;
    const uint16_t *sa_q_norm, *sa_k_norm;
    const uint16_t *norm_ca;
    const uint16_t *ca_q, *ca_k, *ca_v, *ca_o;
    const uint16_t *ca_q_norm, *ca_k_norm;
    const uint16_t *norm_mlp;
    const uint16_t *mlp0_w, *mlp0_b;
    const uint16_t *mlp2_w, *mlp2_b;
} AdapterBlockW;

struct TriPiAnimaTextEncoder {
    int               n_threads;
    TriPiHfTokenizer *qwen_tok;
    TriPiHfTokenizer *t5_tok;

    TriPiSafetensors *qwen_st;
    const uint16_t   *qwen_embed;
    int32_t           qwen_vocab;
    Qwen3LayerW       qwen_layers[QWEN3_LAYERS];
    const uint16_t   *qwen_norm;

    TriPiSafetensors *adapter_st;
    const uint16_t   *adapter_embed;
    int32_t           adapter_vocab;
    AdapterBlockW     adapter_blocks[ADAPTER_LAYERS];
    const uint16_t   *adapter_out_w;
    const uint16_t   *adapter_out_b;
    const uint16_t   *adapter_norm;
};

static const uint16_t *req_bf16(const TriPiSafetensors *st, const char *name, char *err, size_t err_cap) {
    const TriPiStTensor *t = tripi_st_find(st, name);
    if (!t) {
        set_err(err, err_cap, "missing tensor: %s", name);
        return NULL;
    }
    if (t->dtype != TRIPI_ST_BF16) {
        set_err(err, err_cap, "expected BF16 tensor for %s (got dtype %d)", name, (int)t->dtype);
        return NULL;
    }
    return (const uint16_t *)t->ptr;
}

static const uint16_t *req_bf16_fmt(const TriPiSafetensors *st, char *err, size_t err_cap, const char *fmt, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    return req_bf16(st, name, err, err_cap);
}

TriPiAnimaTextEncoder *tripi_anima_text_load(
    const char *model_dir,
    const char *dit_path_override,
    int n_threads,
    char *err,
    size_t err_cap
) {
    if (!model_dir || !model_dir[0]) {
        set_err(err, err_cap, "model_dir is empty");
        return NULL;
    }

    TriPiAnimaTextEncoder *enc = (TriPiAnimaTextEncoder *)calloc(1, sizeof(*enc));
    if (!enc) return NULL;

    if (n_threads <= 0) {
        const TriPiCpuTopo *topo = tripi_cpu_topo();
        enc->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        enc->n_threads = n_threads;
    }

    char p_qtok[1024], p_t5tok[1024], p_qwen[1024], p_adapt[1024];

    /* Resolve diffusers_merged/ or flat directory layout */
    snprintf(p_qtok, sizeof(p_qtok), "%s/diffusers_merged/tokenizer/tokenizer.json", model_dir);
    if (!file_exists(p_qtok)) {
        snprintf(p_qtok, sizeof(p_qtok), "%s/tokenizer/tokenizer.json", model_dir);
    }
    snprintf(p_t5tok, sizeof(p_t5tok), "%s/diffusers_merged/t5_tokenizer/tokenizer.json", model_dir);
    if (!file_exists(p_t5tok)) {
        snprintf(p_t5tok, sizeof(p_t5tok), "%s/t5_tokenizer/tokenizer.json", model_dir);
    }
    snprintf(p_qwen, sizeof(p_qwen), "%s/diffusers_merged/text_encoder/model.safetensors", model_dir);
    if (!file_exists(p_qwen)) {
        snprintf(p_qwen, sizeof(p_qwen), "%s/text_encoder/model.safetensors", model_dir);
    }

    /* Adapter weights: prefer dit_path_override -> Anima-Gem-2.9B-v3/v2/v1.1/v1 -> diffusers_merged/llm_adapter */
    const char *adapt_prefix = "net.llm_adapter.";
    p_adapt[0] = '\0';
    if (dit_path_override && file_exists(dit_path_override)) {
        snprintf(p_adapt, sizeof(p_adapt), "%s", dit_path_override);
    } else {
        static const char *ADAPT_CKPTS[] = {
            "%s/Anima-Gem-2.9B-v3.safetensors",
            "%s/Anima-Gem-2.9B-v2.safetensors",
            "%s/Anima-Gem-2.9B-v1.1.safetensors",
            "%s/Anima-Gem-2.9B-v1.safetensors",
        };
        bool found_ckpt = false;
        for (size_t i = 0; i < sizeof(ADAPT_CKPTS) / sizeof(ADAPT_CKPTS[0]); i++) {
            snprintf(p_adapt, sizeof(p_adapt), ADAPT_CKPTS[i], model_dir);
            if (file_exists(p_adapt)) { found_ckpt = true; break; }
        }
        if (!found_ckpt) {
            snprintf(p_adapt, sizeof(p_adapt), "%s/diffusers_merged/llm_adapter/diffusion_pytorch_model.safetensors", model_dir);
            adapt_prefix = "";
            if (!file_exists(p_adapt)) {
                snprintf(p_adapt, sizeof(p_adapt), "%s/llm_adapter/diffusion_pytorch_model.safetensors", model_dir);
            }
        }
    }

    enc->qwen_tok = tripi_hf_tok_load(p_qtok, err, err_cap);
    if (!enc->qwen_tok) { tripi_anima_text_free(enc); return NULL; }

    enc->t5_tok = tripi_hf_tok_load(p_t5tok, err, err_cap);
    if (!enc->t5_tok) { tripi_anima_text_free(enc); return NULL; }

    enc->qwen_st = tripi_st_open(p_qwen, err, err_cap);
    if (!enc->qwen_st) { tripi_anima_text_free(enc); return NULL; }

    /* Detect optional "model." prefix in Qwen3-0.6B weights */
    const char *qp = tripi_st_find(enc->qwen_st, "embed_tokens.weight") ? "" : "model.";
    const TriPiStTensor *qemb = tripi_st_find_fmt(enc->qwen_st, "%sembed_tokens.weight", qp);
    if (!qemb || qemb->dtype != TRIPI_ST_BF16 || qemb->ndims != 2 || qemb->dims[1] != QWEN3_DIM) {
        set_err(err, err_cap, "invalid Qwen3 embed_tokens.weight");
        tripi_anima_text_free(enc);
        return NULL;
    }
    enc->qwen_embed = (const uint16_t *)qemb->ptr;
    enc->qwen_vocab = (int32_t)qemb->dims[0];
    enc->qwen_norm  = req_bf16_fmt(enc->qwen_st, err, err_cap, "%snorm.weight", qp);
    if (!enc->qwen_norm) { tripi_anima_text_free(enc); return NULL; }

    for (int l = 0; l < QWEN3_LAYERS; l++) {
        Qwen3LayerW *lw = &enc->qwen_layers[l];
        lw->input_ln  = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.input_layernorm.weight", qp, l);
        lw->q_proj    = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.self_attn.q_proj.weight", qp, l);
        lw->k_proj    = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.self_attn.k_proj.weight", qp, l);
        lw->v_proj    = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.self_attn.v_proj.weight", qp, l);
        lw->o_proj    = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.self_attn.o_proj.weight", qp, l);
        lw->q_norm    = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.self_attn.q_norm.weight", qp, l);
        lw->k_norm    = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.self_attn.k_norm.weight", qp, l);
        lw->post_ln   = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.post_attention_layernorm.weight", qp, l);
        lw->gate_proj = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.mlp.gate_proj.weight", qp, l);
        lw->up_proj   = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.mlp.up_proj.weight", qp, l);
        lw->down_proj = req_bf16_fmt(enc->qwen_st, err, err_cap, "%slayers.%d.mlp.down_proj.weight", qp, l);
        if (!lw->input_ln || !lw->q_proj || !lw->k_proj || !lw->v_proj || !lw->o_proj ||
            !lw->q_norm || !lw->k_norm || !lw->post_ln || !lw->gate_proj || !lw->up_proj || !lw->down_proj) {
            tripi_anima_text_free(enc);
            return NULL;
        }
    }

    /* Load AnimaLLMAdapter */
    enc->adapter_st = tripi_st_open(p_adapt, err, err_cap);
    if (!enc->adapter_st) { tripi_anima_text_free(enc); return NULL; }

    if (!tripi_st_find_fmt(enc->adapter_st, "%sembed.weight", adapt_prefix)) {
        adapt_prefix = (adapt_prefix[0] != '\0') ? "" : "net.llm_adapter.";
    }
    const TriPiStTensor *aemb = tripi_st_find_fmt(enc->adapter_st, "%sembed.weight", adapt_prefix);
    if (!aemb || aemb->dtype != TRIPI_ST_BF16 || aemb->ndims != 2 || aemb->dims[1] != ADAPTER_DIM) {
        set_err(err, err_cap, "invalid AnimaLLMAdapter embed.weight in %s", p_adapt);
        tripi_anima_text_free(enc);
        return NULL;
    }
    enc->adapter_embed = (const uint16_t *)aemb->ptr;
    enc->adapter_vocab = (int32_t)aemb->dims[0];
    enc->adapter_out_w = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sout_proj.weight", adapt_prefix);
    enc->adapter_out_b = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sout_proj.bias", adapt_prefix);
    enc->adapter_norm  = req_bf16_fmt(enc->adapter_st, err, err_cap, "%snorm.weight", adapt_prefix);
    if (!enc->adapter_out_w || !enc->adapter_out_b || !enc->adapter_norm) {
        tripi_anima_text_free(enc);
        return NULL;
    }

    for (int l = 0; l < ADAPTER_LAYERS; l++) {
        AdapterBlockW *bw = &enc->adapter_blocks[l];
        bw->norm_sa   = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.norm_self_attn.weight", adapt_prefix, l);
        bw->sa_q      = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.self_attn.q_proj.weight", adapt_prefix, l);
        bw->sa_k      = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.self_attn.k_proj.weight", adapt_prefix, l);
        bw->sa_v      = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.self_attn.v_proj.weight", adapt_prefix, l);
        bw->sa_o      = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.self_attn.o_proj.weight", adapt_prefix, l);
        bw->sa_q_norm = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.self_attn.q_norm.weight", adapt_prefix, l);
        bw->sa_k_norm = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.self_attn.k_norm.weight", adapt_prefix, l);

        bw->norm_ca   = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.norm_cross_attn.weight", adapt_prefix, l);
        bw->ca_q      = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.cross_attn.q_proj.weight", adapt_prefix, l);
        bw->ca_k      = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.cross_attn.k_proj.weight", adapt_prefix, l);
        bw->ca_v      = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.cross_attn.v_proj.weight", adapt_prefix, l);
        bw->ca_o      = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.cross_attn.o_proj.weight", adapt_prefix, l);
        bw->ca_q_norm = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.cross_attn.q_norm.weight", adapt_prefix, l);
        bw->ca_k_norm = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.cross_attn.k_norm.weight", adapt_prefix, l);

        bw->norm_mlp  = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.norm_mlp.weight", adapt_prefix, l);
        bw->mlp0_w    = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.mlp.0.weight", adapt_prefix, l);
        bw->mlp0_b    = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.mlp.0.bias", adapt_prefix, l);
        bw->mlp2_w    = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.mlp.2.weight", adapt_prefix, l);
        bw->mlp2_b    = req_bf16_fmt(enc->adapter_st, err, err_cap, "%sblocks.%d.mlp.2.bias", adapt_prefix, l);

        if (!bw->norm_sa || !bw->sa_q || !bw->sa_k || !bw->sa_v || !bw->sa_o || !bw->sa_q_norm || !bw->sa_k_norm ||
            !bw->norm_ca || !bw->ca_q || !bw->ca_k || !bw->ca_v || !bw->ca_o || !bw->ca_q_norm || !bw->ca_k_norm ||
            !bw->norm_mlp || !bw->mlp0_w || !bw->mlp0_b || !bw->mlp2_w || !bw->mlp2_b) {
            tripi_anima_text_free(enc);
            return NULL;
        }
    }

    return enc;
}

void tripi_anima_text_free(TriPiAnimaTextEncoder *enc) {
    if (!enc) return;
    tripi_hf_tok_free(enc->qwen_tok);
    tripi_hf_tok_free(enc->t5_tok);
    tripi_st_close(enc->qwen_st);
    tripi_st_close(enc->adapter_st);
    free(enc);
}

const TriPiHfTokenizer *tripi_anima_text_qwen_tok(const TriPiAnimaTextEncoder *enc) {
    return enc ? enc->qwen_tok : NULL;
}

const TriPiHfTokenizer *tripi_anima_text_t5_tok(const TriPiAnimaTextEncoder *enc) {
    return enc ? enc->t5_tok : NULL;
}

/* =========================================================================
 * Forward Pass: Qwen3-0.6B (28L, GQA 16/8, HD=128, QK-Norm, RoPE 1e6, Causal)
 * ========================================================================= */

int tripi_anima_qwen3_forward(
    TriPiAnimaTextEncoder *enc,
    const int32_t *input_ids,
    int S,
    float *out_hidden
) {
    if (!enc || !input_ids || !out_hidden || S <= 0 || S > TRIPI_ANIMA_TEXT_SEQ_LEN) return -1;

    float *x      = (float *)malloc((size_t)S * QWEN3_DIM * sizeof(float));
    float *xn     = (float *)malloc((size_t)S * QWEN3_DIM * sizeof(float));
    float *q      = (float *)malloc((size_t)S * (QWEN3_NH * QWEN3_HD) * sizeof(float));
    float *k      = (float *)malloc((size_t)S * (QWEN3_NKV * QWEN3_HD) * sizeof(float));
    float *v      = (float *)malloc((size_t)S * (QWEN3_NKV * QWEN3_HD) * sizeof(float));
    float *attn_o = (float *)malloc((size_t)S * (QWEN3_NH * QWEN3_HD) * sizeof(float));
    float *proj   = (float *)malloc((size_t)S * QWEN3_DIM * sizeof(float));
    float *gate   = (float *)malloc((size_t)S * QWEN3_FF * sizeof(float));
    float *up     = (float *)malloc((size_t)S * QWEN3_FF * sizeof(float));
    float *scores = (float *)malloc((size_t)S * sizeof(float));
    float *cos_t  = (float *)malloc((size_t)S * (QWEN3_HD / 2) * sizeof(float));
    float *sin_t  = (float *)malloc((size_t)S * (QWEN3_HD / 2) * sizeof(float));

    if (!x || !xn || !q || !k || !v || !attn_o || !proj || !gate || !up || !scores || !cos_t || !sin_t) {
        free(x); free(xn); free(q); free(k); free(v); free(attn_o);
        free(proj); free(gate); free(up); free(scores); free(cos_t); free(sin_t);
        return -1;
    }

    precompute_rope(cos_t, sin_t, S, QWEN3_HD, QWEN3_THETA);

    /* Token embedding lookup */
    for (int t = 0; t < S; t++) {
        int32_t id = input_ids[t];
        if (id < 0 || id >= enc->qwen_vocab) id = 0;
        const uint16_t *row = enc->qwen_embed + (size_t)id * QWEN3_DIM;
        float *dst = x + (size_t)t * QWEN3_DIM;
        for (int d = 0; d < QWEN3_DIM; d++) dst[d] = bf16_to_f32(row[d]);
    }

    const float scale = 1.0f / sqrtf((float)QWEN3_HD);
    const int kv_rep = QWEN3_NH / QWEN3_NKV; /* 2 */

    for (int l = 0; l < QWEN3_LAYERS; l++) {
        const Qwen3LayerW *lw = &enc->qwen_layers[l];

        for (int t = 0; t < S; t++) {
            rmsnorm_f32_bf16w(xn + (size_t)t * QWEN3_DIM, x + (size_t)t * QWEN3_DIM,
                              lw->input_ln, QWEN3_DIM, QWEN3_EPS);
        }

        linear_f32_bf16w(q, xn, lw->q_proj, NULL, S, QWEN3_NH * QWEN3_HD,  QWEN3_DIM, enc->n_threads);
        linear_f32_bf16w(k, xn, lw->k_proj, NULL, S, QWEN3_NKV * QWEN3_HD, QWEN3_DIM, enc->n_threads);
        linear_f32_bf16w(v, xn, lw->v_proj, NULL, S, QWEN3_NKV * QWEN3_HD, QWEN3_DIM, enc->n_threads);

        /* Per-head QK-Norm + RoPE */
        for (int t = 0; t < S; t++) {
            float *qt = q + (size_t)t * (QWEN3_NH * QWEN3_HD);
            float *kt = k + (size_t)t * (QWEN3_NKV * QWEN3_HD);
            for (int h = 0; h < QWEN3_NH; h++) {
                rmsnorm_f32_bf16w(qt + (size_t)h * QWEN3_HD, qt + (size_t)h * QWEN3_HD,
                                  lw->q_norm, QWEN3_HD, QWEN3_EPS);
            }
            for (int h = 0; h < QWEN3_NKV; h++) {
                rmsnorm_f32_bf16w(kt + (size_t)h * QWEN3_HD, kt + (size_t)h * QWEN3_HD,
                                  lw->k_norm, QWEN3_HD, QWEN3_EPS);
            }
            const float *cr = cos_t + (size_t)t * (QWEN3_HD / 2);
            const float *sr = sin_t + (size_t)t * (QWEN3_HD / 2);
            apply_rope_rotate_half(qt, QWEN3_NH, QWEN3_HD, cr, sr);
            apply_rope_rotate_half(kt, QWEN3_NKV, QWEN3_HD, cr, sr);
        }

        /* Causal GQA attention */
        for (int t = 0; t < S; t++) {
            for (int h = 0; h < QWEN3_NH; h++) {
                int kvh = h / kv_rep;
                const float *qh = q + (size_t)t * (QWEN3_NH * QWEN3_HD) + (size_t)h * QWEN3_HD;
                float max_s = -1e30f;
                for (int j = 0; j <= t; j++) {
                    const float *kh = k + (size_t)j * (QWEN3_NKV * QWEN3_HD) + (size_t)kvh * QWEN3_HD;
                    float dot = 0.0f;
                    for (int d = 0; d < QWEN3_HD; d++) dot += qh[d] * kh[d];
                    float sc = dot * scale;
                    scores[j] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int j = 0; j <= t; j++) {
                    scores[j] = expf(scores[j] - max_s);
                    sum_e += scores[j];
                }
                float inv_e = 1.0f / sum_e;
                float *oh = attn_o + (size_t)t * (QWEN3_NH * QWEN3_HD) + (size_t)h * QWEN3_HD;
                memset(oh, 0, QWEN3_HD * sizeof(float));
                for (int j = 0; j <= t; j++) {
                    float w = scores[j] * inv_e;
                    const float *vh = v + (size_t)j * (QWEN3_NKV * QWEN3_HD) + (size_t)kvh * QWEN3_HD;
                    for (int d = 0; d < QWEN3_HD; d++) oh[d] += w * vh[d];
                }
            }
        }

        linear_f32_bf16w(proj, attn_o, lw->o_proj, NULL, S, QWEN3_DIM, QWEN3_NH * QWEN3_HD, enc->n_threads);
        for (size_t i = 0; i < (size_t)S * QWEN3_DIM; i++) x[i] += proj[i];

        /* SwiGLU MLP */
        for (int t = 0; t < S; t++) {
            rmsnorm_f32_bf16w(xn + (size_t)t * QWEN3_DIM, x + (size_t)t * QWEN3_DIM,
                              lw->post_ln, QWEN3_DIM, QWEN3_EPS);
        }
        linear_f32_bf16w(gate, xn, lw->gate_proj, NULL, S, QWEN3_FF, QWEN3_DIM, enc->n_threads);
        linear_f32_bf16w(up,   xn, lw->up_proj,   NULL, S, QWEN3_FF, QWEN3_DIM, enc->n_threads);
        for (size_t i = 0; i < (size_t)S * QWEN3_FF; i++) {
            gate[i] = silu_f32(gate[i]) * up[i];
        }
        linear_f32_bf16w(proj, gate, lw->down_proj, NULL, S, QWEN3_DIM, QWEN3_FF, enc->n_threads);
        for (size_t i = 0; i < (size_t)S * QWEN3_DIM; i++) x[i] += proj[i];
    }

    /* Final RMSNorm */
    for (int t = 0; t < S; t++) {
        rmsnorm_f32_bf16w(out_hidden + (size_t)t * QWEN3_DIM, x + (size_t)t * QWEN3_DIM,
                          enc->qwen_norm, QWEN3_DIM, QWEN3_EPS);
    }

    free(x); free(xn); free(q); free(k); free(v); free(attn_o);
    free(proj); free(gate); free(up); free(scores); free(cos_t); free(sin_t);
    return 0;
}

/* =========================================================================
 * Forward Pass: 6-Layer AnimaLLMAdapter (Self-Attn + Cross-Attn + GELU MLP)
 * ========================================================================= */

static void adapter_attn(
    float *out,              /* [Tq, 1024] */
    const float *x,          /* [Tq, 1024] */
    const float *ctx,        /* [Tk, 1024] */
    int Tq, int Tk,
    const uint16_t *wq, const uint16_t *wk, const uint16_t *wv, const uint16_t *wo,
    const uint16_t *q_norm, const uint16_t *k_norm,
    const float *cos_t, const float *sin_t,
    float *q, float *k, float *v, float *attn_o, float *scores,
    int n_threads
) {
    linear_f32_bf16w(q, x,   wq, NULL, Tq, ADAPTER_DIM, ADAPTER_DIM, n_threads);
    linear_f32_bf16w(k, ctx, wk, NULL, Tk, ADAPTER_DIM, ADAPTER_DIM, n_threads);
    linear_f32_bf16w(v, ctx, wv, NULL, Tk, ADAPTER_DIM, ADAPTER_DIM, n_threads);

    for (int t = 0; t < Tq; t++) {
        float *qt = q + (size_t)t * ADAPTER_DIM;
        for (int h = 0; h < ADAPTER_NH; h++) {
            rmsnorm_f32_bf16w(qt + (size_t)h * ADAPTER_HD, qt + (size_t)h * ADAPTER_HD,
                              q_norm, ADAPTER_HD, ADAPTER_EPS);
        }
        apply_rope_rotate_half(qt, ADAPTER_NH, ADAPTER_HD,
                               cos_t + (size_t)t * (ADAPTER_HD / 2),
                               sin_t + (size_t)t * (ADAPTER_HD / 2));
    }
    for (int t = 0; t < Tk; t++) {
        float *kt = k + (size_t)t * ADAPTER_DIM;
        for (int h = 0; h < ADAPTER_NH; h++) {
            rmsnorm_f32_bf16w(kt + (size_t)h * ADAPTER_HD, kt + (size_t)h * ADAPTER_HD,
                              k_norm, ADAPTER_HD, ADAPTER_EPS);
        }
        apply_rope_rotate_half(kt, ADAPTER_NH, ADAPTER_HD,
                               cos_t + (size_t)t * (ADAPTER_HD / 2),
                               sin_t + (size_t)t * (ADAPTER_HD / 2));
    }

    const float scale = 1.0f / sqrtf((float)ADAPTER_HD);
    for (int t = 0; t < Tq; t++) {
        for (int h = 0; h < ADAPTER_NH; h++) {
            const float *qh = q + (size_t)t * ADAPTER_DIM + (size_t)h * ADAPTER_HD;
            float max_s = -1e30f;
            for (int j = 0; j < Tk; j++) {
                const float *kh = k + (size_t)j * ADAPTER_DIM + (size_t)h * ADAPTER_HD;
                float dot = 0.0f;
                for (int d = 0; d < ADAPTER_HD; d++) dot += qh[d] * kh[d];
                float sc = dot * scale;
                scores[j] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            for (int j = 0; j < Tk; j++) {
                scores[j] = expf(scores[j] - max_s);
                sum_e += scores[j];
            }
            float inv_e = 1.0f / sum_e;
            float *oh = attn_o + (size_t)t * ADAPTER_DIM + (size_t)h * ADAPTER_HD;
            memset(oh, 0, ADAPTER_HD * sizeof(float));
            for (int j = 0; j < Tk; j++) {
                float w = scores[j] * inv_e;
                const float *vh = v + (size_t)j * ADAPTER_DIM + (size_t)h * ADAPTER_HD;
                for (int d = 0; d < ADAPTER_HD; d++) oh[d] += w * vh[d];
            }
        }
    }

    linear_f32_bf16w(out, attn_o, wo, NULL, Tq, ADAPTER_DIM, ADAPTER_DIM, n_threads);
}

int tripi_anima_adapter_forward(
    TriPiAnimaTextEncoder *enc,
    const float *qwen_hidden,
    int S,
    const int32_t *t5_ids,
    int T,
    float *out_adapted
) {
    if (!enc || !qwen_hidden || !t5_ids || !out_adapted ||
        S <= 0 || S > TRIPI_ANIMA_TEXT_SEQ_LEN || T <= 0 || T > TRIPI_ANIMA_TEXT_SEQ_LEN) {
        return -1;
    }

    int max_pos = S > T ? S : T;
    float *x      = (float *)malloc((size_t)T * ADAPTER_DIM * sizeof(float));
    float *xn     = (float *)malloc((size_t)T * ADAPTER_DIM * sizeof(float));
    float *q      = (float *)malloc((size_t)T * ADAPTER_DIM * sizeof(float));
    float *k      = (float *)malloc((size_t)max_pos * ADAPTER_DIM * sizeof(float));
    float *v      = (float *)malloc((size_t)max_pos * ADAPTER_DIM * sizeof(float));
    float *attn_o = (float *)malloc((size_t)T * ADAPTER_DIM * sizeof(float));
    float *proj   = (float *)malloc((size_t)T * ADAPTER_DIM * sizeof(float));
    float *ff     = (float *)malloc((size_t)T * ADAPTER_FF * sizeof(float));
    float *scores = (float *)malloc((size_t)max_pos * sizeof(float));
    float *cos_t  = (float *)malloc((size_t)max_pos * (ADAPTER_HD / 2) * sizeof(float));
    float *sin_t  = (float *)malloc((size_t)max_pos * (ADAPTER_HD / 2) * sizeof(float));

    if (!x || !xn || !q || !k || !v || !attn_o || !proj || !ff || !scores || !cos_t || !sin_t) {
        free(x); free(xn); free(q); free(k); free(v); free(attn_o);
        free(proj); free(ff); free(scores); free(cos_t); free(sin_t);
        return -1;
    }

    precompute_rope(cos_t, sin_t, max_pos, ADAPTER_HD, ADAPTER_THETA);

    /* T5 token embedding lookup */
    for (int t = 0; t < T; t++) {
        int32_t id = t5_ids[t];
        if (id < 0 || id >= enc->adapter_vocab) id = 0;
        const uint16_t *row = enc->adapter_embed + (size_t)id * ADAPTER_DIM;
        float *dst = x + (size_t)t * ADAPTER_DIM;
        for (int d = 0; d < ADAPTER_DIM; d++) dst[d] = bf16_to_f32(row[d]);
    }

    for (int l = 0; l < ADAPTER_LAYERS; l++) {
        const AdapterBlockW *bw = &enc->adapter_blocks[l];

        /* Self-attention */
        for (int t = 0; t < T; t++) {
            rmsnorm_f32_bf16w(xn + (size_t)t * ADAPTER_DIM, x + (size_t)t * ADAPTER_DIM,
                              bw->norm_sa, ADAPTER_DIM, ADAPTER_EPS);
        }
        adapter_attn(proj, xn, xn, T, T, bw->sa_q, bw->sa_k, bw->sa_v, bw->sa_o,
                     bw->sa_q_norm, bw->sa_k_norm, cos_t, sin_t, q, k, v, attn_o, scores, enc->n_threads);
        for (size_t i = 0; i < (size_t)T * ADAPTER_DIM; i++) x[i] += proj[i];

        /* Cross-attention (queries from x, keys/values from qwen_hidden) */
        for (int t = 0; t < T; t++) {
            rmsnorm_f32_bf16w(xn + (size_t)t * ADAPTER_DIM, x + (size_t)t * ADAPTER_DIM,
                              bw->norm_ca, ADAPTER_DIM, ADAPTER_EPS);
        }
        adapter_attn(proj, xn, qwen_hidden, T, S, bw->ca_q, bw->ca_k, bw->ca_v, bw->ca_o,
                     bw->ca_q_norm, bw->ca_k_norm, cos_t, sin_t, q, k, v, attn_o, scores, enc->n_threads);
        for (size_t i = 0; i < (size_t)T * ADAPTER_DIM; i++) x[i] += proj[i];

        /* GELU MLP */
        for (int t = 0; t < T; t++) {
            rmsnorm_f32_bf16w(xn + (size_t)t * ADAPTER_DIM, x + (size_t)t * ADAPTER_DIM,
                              bw->norm_mlp, ADAPTER_DIM, ADAPTER_EPS);
        }
        linear_f32_bf16w(ff, xn, bw->mlp0_w, bw->mlp0_b, T, ADAPTER_FF, ADAPTER_DIM, enc->n_threads);
        for (size_t i = 0; i < (size_t)T * ADAPTER_FF; i++) ff[i] = gelu_exact_f32(ff[i]);
        linear_f32_bf16w(proj, ff, bw->mlp2_w, bw->mlp2_b, T, ADAPTER_DIM, ADAPTER_FF, enc->n_threads);
        for (size_t i = 0; i < (size_t)T * ADAPTER_DIM; i++) x[i] += proj[i];
    }

    /* Final out_proj + RMSNorm */
    linear_f32_bf16w(proj, x, enc->adapter_out_w, enc->adapter_out_b, T, ADAPTER_DIM, ADAPTER_DIM, enc->n_threads);
    for (int t = 0; t < T; t++) {
        rmsnorm_f32_bf16w(out_adapted + (size_t)t * ADAPTER_DIM, proj + (size_t)t * ADAPTER_DIM,
                          enc->adapter_norm, ADAPTER_DIM, ADAPTER_EPS);
    }

    free(x); free(xn); free(q); free(k); free(v); free(attn_o);
    free(proj); free(ff); free(scores); free(cos_t); free(sin_t);
    return 0;
}

/* =========================================================================
 * End-to-End Prompt Encoding (pipeline.py _encode_prompt parity)
 * ========================================================================= */

static bool is_blank_prompt(const char *s) {
    if (!s) return true;
    while (*s) {
        if (!isspace((unsigned char)*s)) return false;
        s++;
    }
    return true;
}

int tripi_anima_text_encode(
    TriPiAnimaTextEncoder *enc,
    const char *prompt,
    float *out_embeds_512x1024,
    int *out_n_tokens,
    char *err,
    size_t err_cap
) {
    if (!enc || !out_embeds_512x1024) {
        set_err(err, err_cap, "invalid arguments to tripi_anima_text_encode");
        return -1;
    }

    /* Empty/whitespace-only prompt returns exact zeros (pipeline.py line 85-87) */
    if (is_blank_prompt(prompt)) {
        memset(out_embeds_512x1024, 0,
               (size_t)TRIPI_ANIMA_TEXT_SEQ_LEN * TRIPI_ANIMA_TEXT_DIM * sizeof(float));
        if (out_n_tokens) *out_n_tokens = 0;
        return 0;
    }

    int32_t qwen_ids[TRIPI_ANIMA_TEXT_SEQ_LEN];
    int32_t t5_ids[TRIPI_ANIMA_TEXT_SEQ_LEN];
    size_t plen = strlen(prompt);

    int32_t nq = tripi_hf_tok_encode(enc->qwen_tok, prompt, plen, qwen_ids, TRIPI_ANIMA_TEXT_SEQ_LEN);
    int32_t nt = tripi_hf_tok_encode(enc->t5_tok,   prompt, plen, t5_ids,   TRIPI_ANIMA_TEXT_SEQ_LEN);
    if (nq <= 0 || nt <= 0) {
        set_err(err, err_cap, "tokenization failed (nq=%d, nt=%d)", nq, nt);
        return -1;
    }

    float *qwen_hidden = (float *)malloc((size_t)nq * QWEN3_DIM * sizeof(float));
    if (!qwen_hidden) {
        set_err(err, err_cap, "OOM allocating qwen_hidden");
        return -1;
    }

    if (tripi_anima_qwen3_forward(enc, qwen_ids, nq, qwen_hidden) != 0) {
        free(qwen_hidden);
        set_err(err, err_cap, "Qwen3-0.6B forward failed");
        return -1;
    }

    if (tripi_anima_adapter_forward(enc, qwen_hidden, nq, t5_ids, nt, out_embeds_512x1024) != 0) {
        free(qwen_hidden);
        set_err(err, err_cap, "AnimaLLMAdapter forward failed");
        return -1;
    }
    free(qwen_hidden);

    /* Zero-pad remaining rows nt..511 */
    if (nt < TRIPI_ANIMA_TEXT_SEQ_LEN) {
        memset(out_embeds_512x1024 + (size_t)nt * TRIPI_ANIMA_TEXT_DIM, 0,
               (size_t)(TRIPI_ANIMA_TEXT_SEQ_LEN - nt) * TRIPI_ANIMA_TEXT_DIM * sizeof(float));
    }
    if (out_n_tokens) *out_n_tokens = nt;
    return 0;
}
