/*
 * tripi_anima_text.c - HF tokenizer.json (Qwen2/3 BPE + T5 Unigram SPM),
 * Qwen3-0.6B SafeTensors encoder, and 6-layer AnimaLLMAdapter.
 */
#define _GNU_SOURCE

#include "tripi_anima.h"
#include "tripi_executor.h"
#include "tripi_json.h"
#include "tripi_math_neon.h"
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

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#include "tripi_arm_bfmmla.h"
#define ANIMA_TEXT_HAS_BFMMLA 1
#else
#define ANIMA_TEXT_HAS_BFMMLA 0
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
    float a = fabsf(x * 0.7071067811865475244f);
    if (a > 6.0f) return (x >= 0.0f) ? x : 0.0f;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e = poly * tripi_fast_exp_f32(-(a * a));
    return (x >= 0.0f) ? (0.5f * x * (2.0f - e)) : (0.5f * x * e);
}

#if ANIMA_HAS_NEON
static inline float32x4_t atxt_gelu_exact_f32x4(float32x4_t v) {
    const float32x4_t inv_sqrt2 = vdupq_n_f32(0.7071067811865475244f);
    const float32x4_t p_c       = vdupq_n_f32(0.3275911f);
    const float32x4_t a1        = vdupq_n_f32(0.254829592f);
    const float32x4_t a2        = vdupq_n_f32(-0.284496736f);
    const float32x4_t a3        = vdupq_n_f32(1.421413741f);
    const float32x4_t a4        = vdupq_n_f32(-1.453152027f);
    const float32x4_t a5        = vdupq_n_f32(1.061405429f);
    const float32x4_t one       = vdupq_n_f32(1.0f);
    const float32x4_t two       = vdupq_n_f32(2.0f);
    const float32x4_t half      = vdupq_n_f32(0.5f);
    const float32x4_t zero      = vdupq_n_f32(0.0f);
    const float32x4_t max_a     = vdupq_n_f32(6.0f);

    float32x4_t a_raw = vabsq_f32(vmulq_f32(v, inv_sqrt2));
    float32x4_t a = vminq_f32(a_raw, max_a);
    float32x4_t t = vdivq_f32(one, vfmaq_f32(one, p_c, a));
    float32x4_t poly = vfmaq_f32(a4, a5, t);
    poly = vfmaq_f32(a3, poly, t);
    poly = vfmaq_f32(a2, poly, t);
    poly = vfmaq_f32(a1, poly, t);
    poly = vmulq_f32(poly, t);
    float32x4_t e = vmulq_f32(poly, tripi_fast_exp_f32x4(vnegq_f32(vmulq_f32(a, a))));
    uint32x4_t ge_zero = vcgeq_f32(v, zero);
    float32x4_t fac = vbslq_f32(ge_zero, vsubq_f32(two, e), e);
    float32x4_t res = vmulq_f32(vmulq_f32(half, v), fac);
    float32x4_t sat = vbslq_f32(ge_zero, v, zero);
    return vbslq_f32(vcgtq_f32(a_raw, max_a), sat, res);
}
#endif

#if ANIMA_TEXT_HAS_BFMMLA
static void *atxt_alloc64(size_t bytes) {
    if (bytes == 0u) bytes = 64u;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64u, sz) != 0) return NULL;
    return p;
}
#endif

static void rmsnorm_f32_bf16w(
    float *dst,
    const float *src,
    const uint16_t *w_bf16,
    int dim,
    float eps
) {
    if (dim <= 0) return;
    tripi_rmsnorm_f32_bf16w(dst, src, w_bf16, (size_t)dim, eps);
}

static void apply_rope_rotate_half(
    float *vec, /* [n_heads, head_dim] */
    int n_heads,
    int head_dim,
    const float *cos_row, /* [head_dim/2] */
    const float *sin_row  /* [head_dim/2] */
) {
    if (n_heads <= 0 || head_dim < 2) return;
    tripi_rope_f32(vec, (size_t)n_heads, (size_t)head_dim, (size_t)head_dim,
                   cos_row, sin_row, TRIPI_ROPE_NEOX);
}

static void precompute_rope(
    float *cos_tbl, /* [max_pos, head_dim/2] */
    float *sin_tbl, /* [max_pos, head_dim/2] */
    int max_pos,
    int head_dim,
    float theta
) {
    if (max_pos <= 0 || head_dim < 2) return;
    tripi_rope_precompute_f32(cos_tbl, sin_tbl, (size_t)max_pos, (size_t)head_dim, (double)theta);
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

#if ANIMA_TEXT_HAS_BFMMLA
/* Register-clean 8x8 BFMMLA microkernel (0 Q-register spills on GCC 16, 2x fewer X loads) */
static __attribute__((noinline)) void atxt_bfmmla_8rows_m8(
    const bfloat16_t * restrict wb, int K,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float out[8][8]
) {
    const bfloat16_t *w0 = wb + (size_t)0 * (size_t)K;
    const bfloat16_t *w1 = wb + (size_t)1 * (size_t)K;
    const bfloat16_t *w2 = wb + (size_t)2 * (size_t)K;
    const bfloat16_t *w3 = wb + (size_t)3 * (size_t)K;
    const bfloat16_t *w4 = wb + (size_t)4 * (size_t)K;
    const bfloat16_t *w5 = wb + (size_t)5 * (size_t)K;
    const bfloat16_t *w6 = wb + (size_t)6 * (size_t)K;
    const bfloat16_t *w7 = wb + (size_t)7 * (size_t)K;

    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);

    const bfloat16_t *xp0 = x_pairs;
    const bfloat16_t *xp1 = (mpairs >= 2) ? (x_pairs + (size_t)1 * (size_t)nk4 * 8u) : xp0;
    const bfloat16_t *xp2 = (mpairs >= 3) ? (x_pairs + (size_t)2 * (size_t)nk4 * 8u) : xp0;
    const bfloat16_t *xp3 = (mpairs >= 4) ? (x_pairs + (size_t)3 * (size_t)nk4 * 8u) : xp0;

    int g = 0;
    if (mpairs == 4) {
        for (; g + 2 <= nk4; g += 2) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0l = vld1q_bf16(xp0 + xo), x0h = vld1q_bf16(xp0 + xo + 8u);
            bfloat16x8_t x1l = vld1q_bf16(xp1 + xo), x1h = vld1q_bf16(xp1 + xo + 8u);
            bfloat16x8_t x2l = vld1q_bf16(xp2 + xo), x2h = vld1q_bf16(xp2 + xo + 8u);
            bfloat16x8_t x3l = vld1q_bf16(xp3 + xo), x3h = vld1q_bf16(xp3 + xo + 8u);

            bfloat16x8_t ra = vld1q_bf16(w0 + wo), rb = vld1q_bf16(w1 + wo);
            bfloat16x8_t wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            bfloat16x8_t wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c00 = vbfmmlaq_f32(c00, wl, x0l); c00 = vbfmmlaq_f32(c00, wh, x0h);
            c01 = vbfmmlaq_f32(c01, wl, x1l); c01 = vbfmmlaq_f32(c01, wh, x1h);
            c02 = vbfmmlaq_f32(c02, wl, x2l); c02 = vbfmmlaq_f32(c02, wh, x2h);
            c03 = vbfmmlaq_f32(c03, wl, x3l); c03 = vbfmmlaq_f32(c03, wh, x3h);

            ra = vld1q_bf16(w2 + wo); rb = vld1q_bf16(w3 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c10 = vbfmmlaq_f32(c10, wl, x0l); c10 = vbfmmlaq_f32(c10, wh, x0h);
            c11 = vbfmmlaq_f32(c11, wl, x1l); c11 = vbfmmlaq_f32(c11, wh, x1h);
            c12 = vbfmmlaq_f32(c12, wl, x2l); c12 = vbfmmlaq_f32(c12, wh, x2h);
            c13 = vbfmmlaq_f32(c13, wl, x3l); c13 = vbfmmlaq_f32(c13, wh, x3h);

            ra = vld1q_bf16(w4 + wo); rb = vld1q_bf16(w5 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c20 = vbfmmlaq_f32(c20, wl, x0l); c20 = vbfmmlaq_f32(c20, wh, x0h);
            c21 = vbfmmlaq_f32(c21, wl, x1l); c21 = vbfmmlaq_f32(c21, wh, x1h);
            c22 = vbfmmlaq_f32(c22, wl, x2l); c22 = vbfmmlaq_f32(c22, wh, x2h);
            c23 = vbfmmlaq_f32(c23, wl, x3l); c23 = vbfmmlaq_f32(c23, wh, x3h);

            ra = vld1q_bf16(w6 + wo); rb = vld1q_bf16(w7 + wo);
            wl = vcombine_bf16(vget_low_bf16(ra), vget_low_bf16(rb));
            wh = vcombine_bf16(vget_high_bf16(ra), vget_high_bf16(rb));
            c30 = vbfmmlaq_f32(c30, wl, x0l); c30 = vbfmmlaq_f32(c30, wh, x0h);
            c31 = vbfmmlaq_f32(c31, wl, x1l); c31 = vbfmmlaq_f32(c31, wh, x1h);
            c32 = vbfmmlaq_f32(c32, wl, x2l); c32 = vbfmmlaq_f32(c32, wh, x2h);
            c33 = vbfmmlaq_f32(c33, wl, x3l); c33 = vbfmmlaq_f32(c33, wh, x3h);
            __asm__ volatile("" : "+r"(g));
        }
        for (; g < nk4; g++) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0 = vld1q_bf16(xp0 + xo), x1 = vld1q_bf16(xp1 + xo);
            bfloat16x8_t x2 = vld1q_bf16(xp2 + xo), x3 = vld1q_bf16(xp3 + xo);
            bfloat16x8_t wp = vcombine_bf16(vld1_bf16(w0 + wo), vld1_bf16(w1 + wo));
            c00 = vbfmmlaq_f32(c00, wp, x0); c01 = vbfmmlaq_f32(c01, wp, x1);
            c02 = vbfmmlaq_f32(c02, wp, x2); c03 = vbfmmlaq_f32(c03, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w2 + wo), vld1_bf16(w3 + wo));
            c10 = vbfmmlaq_f32(c10, wp, x0); c11 = vbfmmlaq_f32(c11, wp, x1);
            c12 = vbfmmlaq_f32(c12, wp, x2); c13 = vbfmmlaq_f32(c13, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w4 + wo), vld1_bf16(w5 + wo));
            c20 = vbfmmlaq_f32(c20, wp, x0); c21 = vbfmmlaq_f32(c21, wp, x1);
            c22 = vbfmmlaq_f32(c22, wp, x2); c23 = vbfmmlaq_f32(c23, wp, x3);
            wp = vcombine_bf16(vld1_bf16(w6 + wo), vld1_bf16(w7 + wo));
            c30 = vbfmmlaq_f32(c30, wp, x0); c31 = vbfmmlaq_f32(c31, wp, x1);
            c32 = vbfmmlaq_f32(c32, wp, x2); c33 = vbfmmlaq_f32(c33, wp, x3);
        }
    } else {
        for (; g < nk4; g++) {
            size_t xo = (size_t)g * 8u, wo = (size_t)g * 4u;
            bfloat16x8_t x0 = vld1q_bf16(xp0 + xo);
            bfloat16x8_t x1 = (mpairs >= 2) ? vld1q_bf16(xp1 + xo) : x0;
            bfloat16x8_t x2 = (mpairs >= 3) ? vld1q_bf16(xp2 + xo) : x0;
            bfloat16x8_t wp = vcombine_bf16(vld1_bf16(w0 + wo), vld1_bf16(w1 + wo));
            c00 = vbfmmlaq_f32(c00, wp, x0);
            if (mpairs >= 2) c01 = vbfmmlaq_f32(c01, wp, x1);
            if (mpairs >= 3) c02 = vbfmmlaq_f32(c02, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w2 + wo), vld1_bf16(w3 + wo));
            c10 = vbfmmlaq_f32(c10, wp, x0);
            if (mpairs >= 2) c11 = vbfmmlaq_f32(c11, wp, x1);
            if (mpairs >= 3) c12 = vbfmmlaq_f32(c12, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w4 + wo), vld1_bf16(w5 + wo));
            c20 = vbfmmlaq_f32(c20, wp, x0);
            if (mpairs >= 2) c21 = vbfmmlaq_f32(c21, wp, x1);
            if (mpairs >= 3) c22 = vbfmmlaq_f32(c22, wp, x2);
            wp = vcombine_bf16(vld1_bf16(w6 + wo), vld1_bf16(w7 + wo));
            c30 = vbfmmlaq_f32(c30, wp, x0);
            if (mpairs >= 2) c31 = vbfmmlaq_f32(c31, wp, x1);
            if (mpairs >= 3) c32 = vbfmmlaq_f32(c32, wp, x2);
            __asm__ volatile("" : "+r"(g));
        }
    }

    vst1q_f32(out[0],     vcombine_f32(vget_low_f32(c00),  vget_low_f32(c01)));
    vst1q_f32(out[1],     vcombine_f32(vget_high_f32(c00), vget_high_f32(c01)));
    vst1q_f32(out[2],     vcombine_f32(vget_low_f32(c10),  vget_low_f32(c11)));
    vst1q_f32(out[3],     vcombine_f32(vget_high_f32(c10), vget_high_f32(c11)));
    vst1q_f32(out[4],     vcombine_f32(vget_low_f32(c20),  vget_low_f32(c21)));
    vst1q_f32(out[5],     vcombine_f32(vget_high_f32(c20), vget_high_f32(c21)));
    vst1q_f32(out[6],     vcombine_f32(vget_low_f32(c30),  vget_low_f32(c31)));
    vst1q_f32(out[7],     vcombine_f32(vget_high_f32(c30), vget_high_f32(c31)));
    if (mpairs >= 3) {
        vst1q_f32(out[0] + 4, vcombine_f32(vget_low_f32(c02),  vget_low_f32(c03)));
        vst1q_f32(out[1] + 4, vcombine_f32(vget_high_f32(c02), vget_high_f32(c03)));
        vst1q_f32(out[2] + 4, vcombine_f32(vget_low_f32(c12),  vget_low_f32(c13)));
        vst1q_f32(out[3] + 4, vcombine_f32(vget_high_f32(c12), vget_high_f32(c13)));
        vst1q_f32(out[4] + 4, vcombine_f32(vget_low_f32(c22),  vget_low_f32(c23)));
        vst1q_f32(out[5] + 4, vcombine_f32(vget_high_f32(c22), vget_high_f32(c23)));
        vst1q_f32(out[6] + 4, vcombine_f32(vget_low_f32(c32),  vget_low_f32(c33)));
        vst1q_f32(out[7] + 4, vcombine_f32(vget_high_f32(c32), vget_high_f32(c33)));
    }
}

static __attribute__((noinline)) void atxt_bfmmla_4rows_m8(
    const bfloat16_t * restrict w0, const bfloat16_t * restrict w1,
    const bfloat16_t * restrict w2, const bfloat16_t * restrict w3,
    const bfloat16_t * restrict x_pairs, int nk4, int mpairs,
    float o0[8], float o1[8], float o2[8], float o3[8]
) {
    tripi_bfmmla_4rows_m8(w0, w1, w2, w3, x_pairs, nk4, mpairs, o0, o1, o2, o3);
}

typedef struct {
    const float *X;
    bfloat16_t  *x_packed;
    int          M;
    int          K;
    int          n_blks;
} AtxtPackXCtx;

static void atxt_pack_x_worker(int tid, int nt, void *arg) {
    const AtxtPackXCtx *c = (const AtxtPackXCtx *)arg;
    const int nk4 = c->K / 4;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;
    const int b0 = (tid * c->n_blks) / nt;
    const int b1 = ((tid + 1) * c->n_blks) / nt;
    const float z4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int bi = b0; bi < b1; bi++) {
        int m0 = bi * 8;
        int mc = (c->M - m0 < 8) ? (c->M - m0) : 8;
        int mpairs = (mc + 1) / 2;
        bfloat16_t *blk_dst = c->x_packed + (size_t)bi * blk_stride;
        for (int p = 0; p < mpairs; p++) {
            int ma = m0 + 2 * p;
            int mb = ma + 1;
            const float *xa = c->X + (size_t)ma * (size_t)c->K;
            const float *xb = (mb < c->M) ? (c->X + (size_t)mb * (size_t)c->K) : NULL;
            bfloat16_t *pd = blk_dst + (size_t)p * (size_t)nk4 * 8u;
            for (int g = 0; g < nk4; g++) {
                float32x4_t va = vld1q_f32(xa + g * 4);
                float32x4_t vb = xb ? vld1q_f32(xb + g * 4) : vld1q_f32(z4);
                vst1q_bf16(pd + (size_t)g * 8u, vcombine_bf16(vcvt_bf16_f32(va), vcvt_bf16_f32(vb)));
            }
        }
    }
}

static void atxt_pack_x_bf16(TriPiExecutor *exec, const float *X, int M, int K, bfloat16_t *x_packed) {
    if (!x_packed || M <= 0 || K <= 0 || (K & 3) != 0) return;
    int n_blks = (M + 7) / 8;
    AtxtPackXCtx ctx = { X, x_packed, M, K, n_blks };
    if (exec && n_blks >= 2 && (size_t)M * (size_t)K >= 32768u) {
        tripi_executor_dispatch(exec, atxt_pack_x_worker, &ctx);
    } else {
        atxt_pack_x_worker(0, 1, &ctx);
    }
}
#endif

typedef struct {
    const float    *X;      /* [M, K] */
    const uint16_t *W_bf16; /* [N, K] */
    const uint16_t *B_bf16; /* [N] or NULL */
    float          *Y;      /* [M, N] */
    int                  M;
    int                  N;
    int                  K;
    const TriPiExecutor *exec;
#if ANIMA_TEXT_HAS_BFMMLA
    const bfloat16_t    *x_packed;
    int                  n_blks;
#endif
} Bf16GemmCtx;

static void bf16_gemm_exec_worker(int tid, int nt, void *arg) {
    const Bf16GemmCtx *t = (const Bf16GemmCtx *)arg;
    int n_start = 0, n_end = 0;
    if (t->exec) tripi_executor_split_range(t->exec, tid, nt, t->N, 8, &n_start, &n_end);
    else { n_start = (t->N * tid) / nt; n_end = (t->N * (tid + 1)) / nt; }
    if (n_start >= n_end) return;

#if ANIMA_TEXT_HAS_BFMMLA
    if (t->x_packed && (t->K & 3) == 0) {
        const int nk4 = t->K / 4;
        const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;
        const bfloat16_t *wb = (const bfloat16_t *)t->W_bf16;
        /* W-outer 8x8 BFMMLA: reads every weight byte from DRAM ONCE while sweeping all M blocks */
        int oc = n_start;
        for (; oc + 8 <= n_end; oc += 8) {
            const bfloat16_t *wbase = wb + (size_t)oc * (size_t)t->K;
            float b0 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 0]) : 0.0f;
            float b1 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 1]) : 0.0f;
            float b2 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 2]) : 0.0f;
            float b3 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 3]) : 0.0f;
            float b4 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 4]) : 0.0f;
            float b5 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 5]) : 0.0f;
            float b6 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 6]) : 0.0f;
            float b7 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 7]) : 0.0f;
            for (int bi = 0; bi < t->n_blks; bi++) {
                int m0 = bi * 8;
                int mc = (t->M - m0 < 8) ? (t->M - m0) : 8;
                int mpairs = (mc + 1) / 2;
                float out8[8][8];
                atxt_bfmmla_8rows_m8(wbase, t->K,
                                     t->x_packed + (size_t)bi * blk_stride,
                                     nk4, mpairs, out8);
                for (int m = 0; m < mc; m++) {
                    float *ym = t->Y + (size_t)(m0 + m) * (size_t)t->N + oc;
                    ym[0] = out8[0][m] + b0; ym[1] = out8[1][m] + b1;
                    ym[2] = out8[2][m] + b2; ym[3] = out8[3][m] + b3;
                    ym[4] = out8[4][m] + b4; ym[5] = out8[5][m] + b5;
                    ym[6] = out8[6][m] + b6; ym[7] = out8[7][m] + b7;
                }
            }
        }
        for (; oc + 4 <= n_end; oc += 4) {
            const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)t->K;
            const bfloat16_t *w1 = wb + (size_t)(oc + 1) * (size_t)t->K;
            const bfloat16_t *w2 = wb + (size_t)(oc + 2) * (size_t)t->K;
            const bfloat16_t *w3 = wb + (size_t)(oc + 3) * (size_t)t->K;
            float b0 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 0]) : 0.0f;
            float b1 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 1]) : 0.0f;
            float b2 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 2]) : 0.0f;
            float b3 = t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + 3]) : 0.0f;
            for (int bi = 0; bi < t->n_blks; bi++) {
                int m0 = bi * 8;
                int mc = (t->M - m0 < 8) ? (t->M - m0) : 8;
                int mpairs = (mc + 1) / 2;
                float o0[8], o1[8], o2[8], o3[8];
                atxt_bfmmla_4rows_m8(w0, w1, w2, w3,
                                     t->x_packed + (size_t)bi * blk_stride,
                                     nk4, mpairs, o0, o1, o2, o3);
                for (int m = 0; m < mc; m++) {
                    float *ym = t->Y + (size_t)(m0 + m) * (size_t)t->N + oc;
                    ym[0] = o0[m] + b0; ym[1] = o1[m] + b1;
                    ym[2] = o2[m] + b2; ym[3] = o3[m] + b3;
                }
            }
        }
        if (oc < n_end) {
            int rem = n_end - oc;
            const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)t->K;
            const bfloat16_t *w1 = (rem > 1) ? wb + (size_t)(oc + 1) * (size_t)t->K : w0;
            const bfloat16_t *w2 = (rem > 2) ? wb + (size_t)(oc + 2) * (size_t)t->K : w0;
            for (int bi = 0; bi < t->n_blks; bi++) {
                int m0 = bi * 8;
                int mc = (t->M - m0 < 8) ? (t->M - m0) : 8;
                int mpairs = (mc + 1) / 2;
                float o0[8], o1[8], o2[8], o3[8];
                atxt_bfmmla_4rows_m8(w0, w1, w2, w0,
                                     t->x_packed + (size_t)bi * blk_stride,
                                     nk4, mpairs, o0, o1, o2, o3);
                float *outs[3] = { o0, o1, o2 };
                for (int m = 0; m < mc; m++) {
                    float *ym = t->Y + (size_t)(m0 + m) * (size_t)t->N + oc;
                    for (int r = 0; r < rem; r++) {
                        ym[r] = outs[r][m] + (t->B_bf16 ? bf16_to_f32(t->B_bf16[oc + r]) : 0.0f);
                    }
                }
            }
        }
        return;
    }
#endif

    int n = n_start;
#if ANIMA_HAS_NEON
    for (; n + 4 <= n_end; n += 4) {
        const uint16_t *w0 = t->W_bf16 + (size_t)(n + 0) * (size_t)t->K;
        const uint16_t *w1 = t->W_bf16 + (size_t)(n + 1) * (size_t)t->K;
        const uint16_t *w2 = t->W_bf16 + (size_t)(n + 2) * (size_t)t->K;
        const uint16_t *w3 = t->W_bf16 + (size_t)(n + 3) * (size_t)t->K;
        float b0 = t->B_bf16 ? bf16_to_f32(t->B_bf16[n + 0]) : 0.0f;
        float b1 = t->B_bf16 ? bf16_to_f32(t->B_bf16[n + 1]) : 0.0f;
        float b2 = t->B_bf16 ? bf16_to_f32(t->B_bf16[n + 2]) : 0.0f;
        float b3 = t->B_bf16 ? bf16_to_f32(t->B_bf16[n + 3]) : 0.0f;
        for (int m = 0; m < t->M; m++) {
            const float *xr = t->X + (size_t)m * (size_t)t->K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 4 <= t->K; k += 4) {
                float32x4_t xv = vld1q_f32(xr + k);
                a0 = vfmaq_f32(a0, xv, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w0 + k), 16)));
                a1 = vfmaq_f32(a1, xv, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w1 + k), 16)));
                a2 = vfmaq_f32(a2, xv, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w2 + k), 16)));
                a3 = vfmaq_f32(a3, xv, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w3 + k), 16)));
            }
            float32x4_t sums = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
            float s[4];
            vst1q_f32(s, sums);
            for (; k < t->K; k++) {
                float xv = xr[k];
                s[0] += xv * bf16_to_f32(w0[k]); s[1] += xv * bf16_to_f32(w1[k]);
                s[2] += xv * bf16_to_f32(w2[k]); s[3] += xv * bf16_to_f32(w3[k]);
            }
            float *ym = t->Y + (size_t)m * (size_t)t->N + n;
            ym[0] = s[0] + b0; ym[1] = s[1] + b1; ym[2] = s[2] + b2; ym[3] = s[3] + b3;
        }
    }
#endif
    for (; n < n_end; n++) {
        const uint16_t *wrow = t->W_bf16 + (size_t)n * (size_t)t->K;
        float bias = t->B_bf16 ? bf16_to_f32(t->B_bf16[n]) : 0.0f;
        for (int m = 0; m < t->M; m++) {
            const float *xrow = t->X + (size_t)m * (size_t)t->K;
            t->Y[(size_t)m * (size_t)t->N + (size_t)n] = dot_f32_bf16(xrow, wrow, t->K) + bias;
        }
    }
}

static void linear_f32_bf16w_prepacked(
    TriPiExecutor *exec,
    float *Y,               /* [M, N] */
    const float *X,         /* [M, K] */
    const void *x_packed,   /* Optional pre-packed BF16 X (when ANIMA_TEXT_HAS_BFMMLA) */
    const uint16_t *W_bf16, /* [N, K] */
    const uint16_t *B_bf16, /* [N] or NULL */
    int M, int N, int K
) {
    Bf16GemmCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.X      = X;
    ctx.W_bf16 = W_bf16;
    ctx.B_bf16 = B_bf16;
    ctx.Y      = Y;
    ctx.M      = M;
    ctx.N      = N;
    ctx.K      = K;
    ctx.exec   = exec;
#if ANIMA_TEXT_HAS_BFMMLA
    ctx.x_packed = (const bfloat16_t *)x_packed;
    ctx.n_blks   = (M + 7) / 8;
#else
    (void)x_packed;
#endif
    if (!exec || N < 32 || (size_t)M * (size_t)N * (size_t)K < 65536u) {
        bf16_gemm_exec_worker(0, 1, &ctx);
        return;
    }
    tripi_executor_dispatch(exec, bf16_gemm_exec_worker, &ctx);
}

static void linear_f32_bf16w(
    TriPiExecutor *exec,
    void *x_pack_scratch,
    float *Y,
    const float *X,
    const uint16_t *W_bf16,
    const uint16_t *B_bf16,
    int M, int N, int K
) {
#if ANIMA_TEXT_HAS_BFMMLA
    bfloat16_t *xp = (bfloat16_t *)x_pack_scratch;
    if (xp && (K & 3) == 0) {
        atxt_pack_x_bf16(exec, X, M, K, xp);
    } else {
        xp = NULL;
    }
    linear_f32_bf16w_prepacked(exec, Y, X, xp, W_bf16, B_bf16, M, N, K);
#else
    (void)x_pack_scratch;
    linear_f32_bf16w_prepacked(exec, Y, X, NULL, W_bf16, B_bf16, M, N, K);
#endif
}

typedef struct {
    float          *dst;
    const float    *src;
    const uint16_t *w_bf16;
    int             S;
    int             dim;
    float           eps;
} AtxtRmsNormCtx;

static void atxt_rmsnorm_worker(int tid, int nt, void *arg) {
    const AtxtRmsNormCtx *c = (const AtxtRmsNormCtx *)arg;
    int t0 = (tid * c->S) / nt;
    int t1 = ((tid + 1) * c->S) / nt;
    for (int t = t0; t < t1; t++) {
        rmsnorm_f32_bf16w(c->dst + (size_t)t * (size_t)c->dim,
                          c->src + (size_t)t * (size_t)c->dim,
                          c->w_bf16, c->dim, c->eps);
    }
}

static void atxt_rmsnorm_rows(TriPiExecutor *exec, float *dst, const float *src,
                              const uint16_t *w_bf16, int S, int dim, float eps) {
    AtxtRmsNormCtx ctx = { dst, src, w_bf16, S, dim, eps };
    if (exec && S >= 8) tripi_executor_dispatch(exec, atxt_rmsnorm_worker, &ctx);
    else atxt_rmsnorm_worker(0, 1, &ctx);
}

typedef struct {
    float       *gate;
    const float *up;
    size_t       n;
    int          is_gelu; /* 0 = silu(gate)*up, 1 = gelu_exact(gate) */
} AtxtActCtx;

static void atxt_act_worker(int tid, int nt, void *arg) {
    const AtxtActCtx *c = (const AtxtActCtx *)arg;
    size_t i0 = ((size_t)tid * c->n) / (size_t)nt;
    size_t i1 = ((size_t)(tid + 1) * c->n) / (size_t)nt;
    size_t i = i0;
    if (!c->is_gelu) {
#if ANIMA_HAS_NEON
        for (; i + 4u <= i1; i += 4u) {
            float32x4_t g = tripi_silu_f32x4(vld1q_f32(c->gate + i));
            vst1q_f32(c->gate + i, vmulq_f32(g, vld1q_f32(c->up + i)));
        }
#endif
        for (; i < i1; i++) c->gate[i] = silu_f32(c->gate[i]) * c->up[i];
    } else {
#if ANIMA_HAS_NEON
        for (; i + 4u <= i1; i += 4u) {
            vst1q_f32(c->gate + i, atxt_gelu_exact_f32x4(vld1q_f32(c->gate + i)));
        }
#endif
        for (; i < i1; i++) c->gate[i] = gelu_exact_f32(c->gate[i]);
    }
}

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    float       *out;
    int          Tq, Tk;
    int          nh, nkv, hd;
    int          causal;
    float        scale;
} AtxtAttnCtx;

static void atxt_attn_worker(int tid, int nt, void *arg) {
    const AtxtAttnCtx *c = (const AtxtAttnCtx *)arg;
    const int total = c->Tq * c->nh;
    const int u0 = (tid * total) / nt;
    const int u1 = ((tid + 1) * total) / nt;
    const int q_stride  = c->nh * c->hd;
    const int kv_stride = c->nkv * c->hd;
    const int kv_rep    = c->nh / c->nkv;
    const int hd        = c->hd;
    const float scale   = c->scale;

    float acc[128]; /* Max hd is QWEN3_HD=128 */
    float sc_blk[64];

    for (int u = u0; u < u1; u++) {
        int t = u / c->nh;
        int h = u - t * c->nh;
        int kvh = h / kv_rep;
        int k_end = c->causal ? (t + 1) : c->Tk;
        const float *qh = c->q + (size_t)t * (size_t)q_stride + (size_t)h * (size_t)hd;
        float *oh = c->out + (size_t)t * (size_t)q_stride + (size_t)h * (size_t)hd;

        memset(acc, 0, (size_t)hd * sizeof(float));
        float m_run = -1e30f;
        float l_run = 0.0f;

        for (int kb = 0; kb < k_end; kb += 64) {
            int cnt = (k_end - kb < 64) ? (k_end - kb) : 64;
            float tmax = -1e30f;
            for (int j = 0; j < cnt; j++) {
                const float *kh = c->k + (size_t)(kb + j) * (size_t)kv_stride + (size_t)kvh * (size_t)hd;
                float dot = 0.0f;
#if ANIMA_HAS_NEON
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                int d = 0;
                for (; d + 8 <= hd; d += 8) {
                    a0 = vfmaq_f32(a0, vld1q_f32(qh + d),     vld1q_f32(kh + d));
                    a1 = vfmaq_f32(a1, vld1q_f32(qh + d + 4), vld1q_f32(kh + d + 4));
                }
                dot = vaddvq_f32(vaddq_f32(a0, a1));
                for (; d < hd; d++) dot += qh[d] * kh[d];
#else
                for (int d = 0; d < hd; d++) dot += qh[d] * kh[d];
#endif
                float sv = dot * scale;
                sc_blk[j] = sv;
                if (sv > tmax) tmax = sv;
            }

            float nm = (tmax > m_run) ? tmax : m_run;
            float alpha = (l_run > 0.0f) ? expf(m_run - nm) : 0.0f;
            l_run *= alpha;
            m_run = nm;
#if ANIMA_HAS_NEON
            float32x4_t va = vdupq_n_f32(alpha);
            int d0 = 0;
            for (; d0 + 4 <= hd; d0 += 4) vst1q_f32(acc + d0, vmulq_f32(vld1q_f32(acc + d0), va));
            for (; d0 < hd; d0++) acc[d0] *= alpha;

            float32x4_t vnm = vdupq_n_f32(nm);
            int j = 0;
            for (; j + 4 <= cnt; j += 4) {
                float32x4_t w4 = tripi_fast_exp_f32x4(vsubq_f32(vld1q_f32(sc_blk + j), vnm));
                vst1q_f32(sc_blk + j, w4);
                l_run += vaddvq_f32(w4);
            }
            for (; j < cnt; j++) {
                float w = expf(sc_blk[j] - nm);
                sc_blk[j] = w;
                l_run += w;
            }
            for (int d = 0; d < hd; d += 8) {
                float32x4_t o0 = vld1q_f32(acc + d);
                float32x4_t o1 = vld1q_f32(acc + d + 4);
                for (int jj = 0; jj < cnt; jj++) {
                    const float *vh = c->v + (size_t)(kb + jj) * (size_t)kv_stride + (size_t)kvh * (size_t)hd + d;
                    float w = sc_blk[jj];
                    o0 = vfmaq_n_f32(o0, vld1q_f32(vh),     w);
                    o1 = vfmaq_n_f32(o1, vld1q_f32(vh + 4), w);
                }
                vst1q_f32(acc + d,     o0);
                vst1q_f32(acc + d + 4, o1);
            }
#else
            for (int d = 0; d < hd; d++) acc[d] *= alpha;
            for (int j = 0; j < cnt; j++) {
                float w = expf(sc_blk[j] - nm);
                sc_blk[j] = w;
                l_run += w;
            }
            for (int j = 0; j < cnt; j++) {
                float w = sc_blk[j];
                const float *vh = c->v + (size_t)(kb + j) * (size_t)kv_stride + (size_t)kvh * (size_t)hd;
                for (int d = 0; d < hd; d++) acc[d] += w * vh[d];
            }
#endif
        }

        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#if ANIMA_HAS_NEON
        float32x4_t vil = vdupq_n_f32(inv_l);
        int d = 0;
        for (; d + 4 <= hd; d += 4) vst1q_f32(oh + d, vmulq_f32(vld1q_f32(acc + d), vil));
        for (; d < hd; d++) oh[d] = acc[d] * inv_l;
#else
        for (int d = 0; d < hd; d++) oh[d] = acc[d] * inv_l;
#endif
    }
}

static void atxt_add_inplace(float *dst, const float *src, size_t n) {
    size_t i = 0u;
#if ANIMA_HAS_NEON
    for (; i + 8u <= n; i += 8u) {
        vst1q_f32(dst + i,      vaddq_f32(vld1q_f32(dst + i),      vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4u, vaddq_f32(vld1q_f32(dst + i + 4u), vld1q_f32(src + i + 4u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] += src[i];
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
    int               caller_cpu;
    TriPiExecutor    *exec;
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

    const TriPiCpuTopo *topo = tripi_cpu_topo();
    if (n_threads <= 0) {
        enc->n_threads = (topo && topo->valid) ? 8 : 4;
    } else {
        enc->n_threads = n_threads;
    }
    if (enc->n_threads > TRIPI_EXEC_MAX_THREADS) enc->n_threads = TRIPI_EXEC_MAX_THREADS;
    enc->caller_cpu = (topo && topo->valid) ? topo->big[0] : -1;
    if (enc->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads  = enc->n_threads;
        ecfg.pin_caller = false;
        int big_cpus[8];
        if (topo && topo->valid && enc->n_threads <= 8) {
            for (int i = 0; i < enc->n_threads; i++) big_cpus[i] = topo->big[i];
            ecfg.cpu_ids = big_cpus;
        }
        enc->exec = tripi_executor_create(&ecfg);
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
    if (enc->exec) tripi_executor_destroy(enc->exec);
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
    float *cos_t  = (float *)malloc((size_t)S * (QWEN3_HD / 2) * sizeof(float));
    float *sin_t  = (float *)malloc((size_t)S * (QWEN3_HD / 2) * sizeof(float));
#if ANIMA_TEXT_HAS_BFMMLA
    size_t max_k = (size_t)QWEN3_FF;
    size_t xpack_bytes = (size_t)((S + 7) / 8) * 4u * (max_k / 4u) * 8u * sizeof(bfloat16_t);
    void *x_pack = atxt_alloc64(xpack_bytes);
#else
    void *x_pack = NULL;
#endif

    if (!x || !xn || !q || !k || !v || !attn_o || !proj || !gate || !up || !cos_t || !sin_t
#if ANIMA_TEXT_HAS_BFMMLA
        || !x_pack
#endif
    ) {
        free(x); free(xn); free(q); free(k); free(v); free(attn_o);
        free(proj); free(gate); free(up); free(cos_t); free(sin_t); free(x_pack);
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

    for (int l = 0; l < QWEN3_LAYERS; l++) {
        const Qwen3LayerW *lw = &enc->qwen_layers[l];

        atxt_rmsnorm_rows(enc->exec, xn, x, lw->input_ln, S, QWEN3_DIM, QWEN3_EPS);

        /* Pack xn ONCE and reuse across Q, K, and V projections */
#if ANIMA_TEXT_HAS_BFMMLA
        atxt_pack_x_bf16(enc->exec, xn, S, QWEN3_DIM, (bfloat16_t *)x_pack);
#endif
        linear_f32_bf16w_prepacked(enc->exec, q, xn, x_pack, lw->q_proj, NULL, S, QWEN3_NH * QWEN3_HD,  QWEN3_DIM);
        linear_f32_bf16w_prepacked(enc->exec, k, xn, x_pack, lw->k_proj, NULL, S, QWEN3_NKV * QWEN3_HD, QWEN3_DIM);
        linear_f32_bf16w_prepacked(enc->exec, v, xn, x_pack, lw->v_proj, NULL, S, QWEN3_NKV * QWEN3_HD, QWEN3_DIM);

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

        /* Parallel + vectorized causal GQA attention */
        {
            AtxtAttnCtx actx = { q, k, v, attn_o, S, S, QWEN3_NH, QWEN3_NKV, QWEN3_HD, 1, scale };
            if (enc->exec && S * QWEN3_NH >= 32) tripi_executor_dispatch(enc->exec, atxt_attn_worker, &actx);
            else atxt_attn_worker(0, 1, &actx);
        }

        linear_f32_bf16w(enc->exec, x_pack, proj, attn_o, lw->o_proj, NULL, S, QWEN3_DIM, QWEN3_NH * QWEN3_HD);
        atxt_add_inplace(x, proj, (size_t)S * QWEN3_DIM);

        /* SwiGLU MLP: pack xn ONCE for gate_proj + up_proj */
        atxt_rmsnorm_rows(enc->exec, xn, x, lw->post_ln, S, QWEN3_DIM, QWEN3_EPS);
#if ANIMA_TEXT_HAS_BFMMLA
        atxt_pack_x_bf16(enc->exec, xn, S, QWEN3_DIM, (bfloat16_t *)x_pack);
#endif
        linear_f32_bf16w_prepacked(enc->exec, gate, xn, x_pack, lw->gate_proj, NULL, S, QWEN3_FF, QWEN3_DIM);
        linear_f32_bf16w_prepacked(enc->exec, up,   xn, x_pack, lw->up_proj,   NULL, S, QWEN3_FF, QWEN3_DIM);
        {
            AtxtActCtx sw = { gate, up, (size_t)S * QWEN3_FF, 0 };
            if (enc->exec && sw.n >= 4096u) tripi_executor_dispatch(enc->exec, atxt_act_worker, &sw);
            else atxt_act_worker(0, 1, &sw);
        }
        linear_f32_bf16w(enc->exec, x_pack, proj, gate, lw->down_proj, NULL, S, QWEN3_DIM, QWEN3_FF);
        atxt_add_inplace(x, proj, (size_t)S * QWEN3_DIM);
    }

    /* Final RMSNorm */
    atxt_rmsnorm_rows(enc->exec, out_hidden, x, enc->qwen_norm, S, QWEN3_DIM, QWEN3_EPS);

    free(x); free(xn); free(q); free(k); free(v); free(attn_o);
    free(proj); free(gate); free(up); free(cos_t); free(sin_t); free(x_pack);
    return 0;
}

/* =========================================================================
 * Forward Pass: 6-Layer AnimaLLMAdapter (Self-Attn + Cross-Attn + GELU MLP)
 * ========================================================================= */

static void adapter_attn(
    TriPiExecutor *exec,
    void *x_pack,
    float *out,              /* [Tq, 1024] */
    const float *x,          /* [Tq, 1024] */
    const float *ctx,        /* [Tk, 1024] */
    int Tq, int Tk,
    const uint16_t *wq, const uint16_t *wk, const uint16_t *wv, const uint16_t *wo,
    const uint16_t *q_norm, const uint16_t *k_norm,
    const float *cos_t, const float *sin_t,
    float *q, float *k, float *v, float *attn_o
) {
    if (x == ctx && Tq == Tk) {
#if ANIMA_TEXT_HAS_BFMMLA
        atxt_pack_x_bf16(exec, x, Tq, ADAPTER_DIM, (bfloat16_t *)x_pack);
#endif
        linear_f32_bf16w_prepacked(exec, q, x, x_pack, wq, NULL, Tq, ADAPTER_DIM, ADAPTER_DIM);
        linear_f32_bf16w_prepacked(exec, k, x, x_pack, wk, NULL, Tk, ADAPTER_DIM, ADAPTER_DIM);
        linear_f32_bf16w_prepacked(exec, v, x, x_pack, wv, NULL, Tk, ADAPTER_DIM, ADAPTER_DIM);
    } else {
        linear_f32_bf16w(exec, x_pack, q, x, wq, NULL, Tq, ADAPTER_DIM, ADAPTER_DIM);
#if ANIMA_TEXT_HAS_BFMMLA
        atxt_pack_x_bf16(exec, ctx, Tk, ADAPTER_DIM, (bfloat16_t *)x_pack);
#endif
        linear_f32_bf16w_prepacked(exec, k, ctx, x_pack, wk, NULL, Tk, ADAPTER_DIM, ADAPTER_DIM);
        linear_f32_bf16w_prepacked(exec, v, ctx, x_pack, wv, NULL, Tk, ADAPTER_DIM, ADAPTER_DIM);
    }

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
    {
        AtxtAttnCtx actx = { q, k, v, attn_o, Tq, Tk, ADAPTER_NH, ADAPTER_NH, ADAPTER_HD, 0, scale };
        if (exec && Tq * ADAPTER_NH >= 32) tripi_executor_dispatch(exec, atxt_attn_worker, &actx);
        else atxt_attn_worker(0, 1, &actx);
    }

    linear_f32_bf16w(exec, x_pack, out, attn_o, wo, NULL, Tq, ADAPTER_DIM, ADAPTER_DIM);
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
    float *cos_t  = (float *)malloc((size_t)max_pos * (ADAPTER_HD / 2) * sizeof(float));
    float *sin_t  = (float *)malloc((size_t)max_pos * (ADAPTER_HD / 2) * sizeof(float));
#if ANIMA_TEXT_HAS_BFMMLA
    size_t xpack_bytes = (size_t)((max_pos + 7) / 8) * 4u * ((size_t)ADAPTER_FF / 4u) * 8u * sizeof(bfloat16_t);
    void *x_pack = atxt_alloc64(xpack_bytes);
#else
    void *x_pack = NULL;
#endif

    if (!x || !xn || !q || !k || !v || !attn_o || !proj || !ff || !cos_t || !sin_t
#if ANIMA_TEXT_HAS_BFMMLA
        || !x_pack
#endif
    ) {
        free(x); free(xn); free(q); free(k); free(v); free(attn_o);
        free(proj); free(ff); free(cos_t); free(sin_t); free(x_pack);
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
        atxt_rmsnorm_rows(enc->exec, xn, x, bw->norm_sa, T, ADAPTER_DIM, ADAPTER_EPS);
        adapter_attn(enc->exec, x_pack, proj, xn, xn, T, T, bw->sa_q, bw->sa_k, bw->sa_v, bw->sa_o,
                     bw->sa_q_norm, bw->sa_k_norm, cos_t, sin_t, q, k, v, attn_o);
        atxt_add_inplace(x, proj, (size_t)T * ADAPTER_DIM);

        /* Cross-attention (queries from x, keys/values from qwen_hidden) */
        atxt_rmsnorm_rows(enc->exec, xn, x, bw->norm_ca, T, ADAPTER_DIM, ADAPTER_EPS);
        adapter_attn(enc->exec, x_pack, proj, xn, qwen_hidden, T, S, bw->ca_q, bw->ca_k, bw->ca_v, bw->ca_o,
                     bw->ca_q_norm, bw->ca_k_norm, cos_t, sin_t, q, k, v, attn_o);
        atxt_add_inplace(x, proj, (size_t)T * ADAPTER_DIM);

        /* GELU MLP */
        atxt_rmsnorm_rows(enc->exec, xn, x, bw->norm_mlp, T, ADAPTER_DIM, ADAPTER_EPS);
        linear_f32_bf16w(enc->exec, x_pack, ff, xn, bw->mlp0_w, bw->mlp0_b, T, ADAPTER_FF, ADAPTER_DIM);
        {
            AtxtActCtx ge = { ff, NULL, (size_t)T * ADAPTER_FF, 1 };
            if (enc->exec && ge.n >= 4096u) tripi_executor_dispatch(enc->exec, atxt_act_worker, &ge);
            else atxt_act_worker(0, 1, &ge);
        }
        linear_f32_bf16w(enc->exec, x_pack, proj, ff, bw->mlp2_w, bw->mlp2_b, T, ADAPTER_DIM, ADAPTER_FF);
        atxt_add_inplace(x, proj, (size_t)T * ADAPTER_DIM);
    }

    /* Final out_proj + RMSNorm */
    linear_f32_bf16w(enc->exec, x_pack, proj, x, enc->adapter_out_w, enc->adapter_out_b, T, ADAPTER_DIM, ADAPTER_DIM);
    atxt_rmsnorm_rows(enc->exec, out_adapted, proj, enc->adapter_norm, T, ADAPTER_DIM, ADAPTER_EPS);

    free(x); free(xn); free(q); free(k); free(v); free(attn_o);
    free(proj); free(ff); free(cos_t); free(sin_t); free(x_pack);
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

static int atxt_encode_impl(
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

int tripi_anima_text_encode(
    TriPiAnimaTextEncoder *enc,
    const char *prompt,
    float *out_embeds_512x1024,
    int *out_n_tokens,
    char *err,
    size_t err_cap
) {
    TriPiExecAffGuard aff;
    memset(&aff, 0, sizeof(aff));
    if (enc && enc->caller_cpu >= 0) tripi_executor_aff_guard_enter(enc->caller_cpu, &aff);
    int rc = atxt_encode_impl(enc, prompt, out_embeds_512x1024, out_n_tokens, err, err_cap);
    if (aff.active) tripi_executor_aff_guard_leave(&aff);
    return rc;
}
