/*
 * tripi_tokenizer.h - Pure-C GGUF tokenizer (BPE, SPM-BPE, SentencePiece Viterbi,
 * byte fallback, special tokens, UTF-8 streaming decoder, and chat templates).
 */
#ifndef TRIPI_TOKENIZER_H
#define TRIPI_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "tripi_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIPI_TOK_MODE_BPE     = 0,
    TRIPI_TOK_MODE_SPM_BPE = 1,
    TRIPI_TOK_MODE_SPM     = 2,
    TRIPI_TOK_MODE_BYTES   = 3,
} TriPiTokMode;

typedef struct TriPiTokenizer TriPiTokenizer;

/* Construct tokenizer directly from an opened TriPiGguf (reads tokenizer.ggml.*). */
TriPiTokenizer *tripi_tok_from_gguf(const TriPiGguf *g);
/* Construct identity byte tokenizer (0..255 raw bytes + optional eos_id, e.g. 256). */
TriPiTokenizer *tripi_tok_create_byte_identity(const char *arch, int32_t eos_id);
void            tripi_tok_free(TriPiTokenizer *tok);

/* Metadata & IDs */
int32_t      tripi_tok_vocab_size(const TriPiTokenizer *tok);
TriPiTokMode tripi_tok_mode(const TriPiTokenizer *tok);
int32_t      tripi_tok_bos_id(const TriPiTokenizer *tok);
int32_t      tripi_tok_eos_id(const TriPiTokenizer *tok);
int32_t      tripi_tok_eot_id(const TriPiTokenizer *tok);
int32_t      tripi_tok_pad_id(const TriPiTokenizer *tok);
int32_t      tripi_tok_unk_id(const TriPiTokenizer *tok);
int32_t      tripi_tok_mask_id(const TriPiTokenizer *tok);
bool         tripi_tok_add_bos_default(const TriPiTokenizer *tok);
bool         tripi_tok_is_eos(const TriPiTokenizer *tok, int32_t id);
const char  *tripi_tok_piece(const TriPiTokenizer *tok, int32_t id, uint32_t *out_len);
const char  *tripi_tok_arch(const TriPiTokenizer *tok);
const char  *tripi_tok_pre(const TriPiTokenizer *tok);
const char  *tripi_tok_default_template(const TriPiTokenizer *tok);

/* Encode UTF-8 text into token IDs.
 * add_bos: -1 = model default, 0 = false, 1 = true.
 * allow_special: true to split on special/control tokens.
 * Returns number of tokens written to *out_ids (caller frees *out_ids), or -1 on error.
 */
int32_t tripi_tok_encode(
    const TriPiTokenizer *tok,
    const char *text,
    size_t text_len,
    int add_bos,
    bool allow_special,
    int32_t **out_ids
);

/* Decode token ID array into newly allocated null-terminated UTF-8 string (caller frees). */
char *tripi_tok_decode(
    const TriPiTokenizer *tok,
    const int32_t *ids,
    int32_t n_ids,
    bool skip_special,
    size_t *out_len
);

/* Incremental UTF-8-safe streaming token decoder for CLI & SSE responses */
typedef struct {
    const TriPiTokenizer *tok;
    bool                  skip_special;
    bool                  first_emitted;
    uint8_t               pending[16];
    int                   pending_len;
} TriPiStreamDecoder;

void   tripi_sdec_init(TriPiStreamDecoder *dec, const TriPiTokenizer *tok, bool skip_special);
/* Push one token ID; writes completed valid UTF-8 into out_buf (null-terminated) and returns byte len. */
size_t tripi_sdec_push(TriPiStreamDecoder *dec, int32_t token_id, char *out_buf, size_t out_cap);
/* Flush any trailing incomplete UTF-8 bytes at end of stream. */
size_t tripi_sdec_finish(TriPiStreamDecoder *dec, char *out_buf, size_t out_cap);

/* Chat template formatting */
typedef struct {
    const char *role;
    const char *content;
} TriPiChatMessage;

/* Resolve effective chat template ID from arch, optional GGUF tokenizer.chat_template,
 * and optional explicit override (template_override always wins).
 */
const char *tripi_chat_detect_template(
    const char *arch,
    const char *gguf_chat_template,
    const char *template_override
);

/* Render chat messages into a newly allocated prompt string (caller frees).
 * template_override: NULL or "" to auto-select from arch ("chatml", "qwen35", "qwen4",
 * "gemma4", "gemma", "llama3", "ernie4_5", "lfm3", "flung", "zaya1", "harmony",
 * "muse-glimmer", "pixellm", "plain").
 */
char *tripi_chat_render(
    const char *arch,
    const char *template_override,
    const TriPiChatMessage *msgs,
    int n_msgs,
    bool enable_thinking,
    size_t *out_len
);

/* Return default stop strings for the resolved chat template (NULL-terminated array). */
const char *const *tripi_chat_stop_strings(const char *arch, const char *template_override);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_TOKENIZER_H */
