/*
 * tripi_tools.h - Qwen3.5 / SmolSwarm-9B chat template rendering and XML tool-call
 *                 parsing (non-streaming and incremental SSE streaming).
 */
#ifndef TRIPI_TOOLS_H
#define TRIPI_TOOLS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_json.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Render OpenAI messages + optional tools using the SmolSwarm-9B / Qwen3.5 chat template.
 * - jmsgs: JSON array of OpenAI message objects.
 * - jtools: optional JSON array of OpenAI tool definitions (may be NULL).
 * - jtool_choice: optional JSON string ("auto"/"none"/"required") or object (may be NULL).
 * - enable_thinking: true -> "<think>\n", false -> "<think>\n\n</think>\n\n".
 * - add_generation_prompt: true for full prompt, false for prefix-boundary slices.
 * - max_msgs: if > 0 and < len(jmsgs), renders only messages[0..max_msgs-1] using the
 *             full-conversation last_query_index so the result is a byte-exact prefix.
 * Returns newly allocated NUL-terminated string (caller frees) or NULL on error.
 */
char *tripi_tools_render_qwen35(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    bool enable_thinking,
    bool add_generation_prompt,
    size_t max_msgs,
    size_t *out_len
);

typedef enum {
    TRIPI_TOOL_FMT_JSON = 0,
    TRIPI_TOOL_FMT_XML  = 1,
    TRIPI_TOOL_FMT_ATEM = 2,
} TriPiToolFormat;

/* Explicit output tool-call parser mode (--tool-parser), decoupled from prompt renderer. */
typedef enum {
    TRIPI_TOOL_PARSER_AUTO         = 0,
    TRIPI_TOOL_PARSER_QWEN35_XML   = 1,
    TRIPI_TOOL_PARSER_QWEN4_JSON   = 2,
    TRIPI_TOOL_PARSER_QWEN4_XML    = 3,
    TRIPI_TOOL_PARSER_CHATML_JSON  = 4,
    TRIPI_TOOL_PARSER_GLIMMER_ATEM = 5,
    TRIPI_TOOL_PARSER_NONE         = 6,
} TriPiToolParserMode;

/* Parse "--tool-parser" string into TriPiToolParserMode (0 on success, -1 on unknown). */
int         tripi_tool_parser_mode_parse(const char *s, TriPiToolParserMode *out);
/* Return canonical string name for TriPiToolParserMode. */
const char *tripi_tool_parser_mode_name(TriPiToolParserMode mode);

char *tripi_tools_render_qwen4(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    TriPiToolFormat format,
    const char *effort,
    bool add_generation_prompt,
    size_t max_msgs,
    size_t *out_len
);

char *tripi_tools_render_json_chatml(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    bool enable_thinking,
    bool add_generation_prompt,
    size_t max_msgs,
    size_t *out_len
);

/* Render OpenAI messages + optional tools using the Muse Glimmer 1.5 chat template.
 * - reasoning_effort: "low" (8), "medium" (32), "high" (256), "xhigh" (512), or NULL/"xhigh" default.
 * - current_date: optional YYYY-MM-DD string (may be NULL).
 */
char *tripi_tools_render_glimmer(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    const TriPiJson *jresponse_format,
    const char *reasoning_effort,
    const char *current_date,
    bool add_generation_prompt,
    size_t max_msgs,
    size_t *out_len
);

typedef enum {
    TRIPI_TOOL_SHELL_LEGACY  = 0, /* tripi_chat_render */
    TRIPI_TOOL_SHELL_QWEN35  = 1,
    TRIPI_TOOL_SHELL_QWEN4   = 2,
    TRIPI_TOOL_SHELL_CHATML  = 3, /* tripi_tools_render_json_chatml */
    TRIPI_TOOL_SHELL_GLIMMER = 4, /* tripi_tools_render_glimmer */
} TriPiToolShell;

typedef struct {
    TriPiToolShell  shell;
    TriPiToolFormat format;
    char            effort[8];     /* qwen4 only; otherwise "" */
    bool            enable_thinking;
    int             err;           /* 0 ok, 1 thinking/effort conflict, 2 bad tool_call_format */
} TriPiToolRoute;

int tripi_tools_route(
    const char *arch,
    const char *template_override,
    const TriPiJson *chat_template_kwargs,
    bool request_enable_thinking,
    bool enable_thinking_explicit,
    const char *reasoning_effort,
    TriPiToolRoute *out
);

/* Find the largest safe prefix-checkpoint message count (< len(jmsgs)) for multi-turn
 * conversations (stopping before the final user message or trailing tool-response group).
 */
size_t tripi_tools_prefix_msg_count(const TriPiJson *jmsgs);
size_t *tripi_tools_message_order(const TriPiJson *jmsgs, size_t limit, size_t *out_n);

typedef struct {
    char *id;        /* e.g. "call_1_0" */
    char *name;      /* function name */
    char *arguments; /* valid JSON object string */
} TriPiParsedToolCall;

typedef struct {
    char                *reasoning_content; /* optional <think>...</think> text (NULL if empty) */
    char                *content;           /* non-tool-call text (NULL if empty) */
    TriPiParsedToolCall *calls;
    int                  n_calls;
} TriPiToolParseResult;

void tripi_tool_parse_result_free(TriPiToolParseResult *res);

/* Parse Qwen3.5 model output into optional reasoning_content, content, and OpenAI tool_calls.
 * - jtools: optional OpenAI tools array used for schema-aware parameter JSON typing.
 * - req_seq: monotonic request sequence used to build unique call IDs.
 * - max_calls: 0 = unlimited (parallel_tool_calls=true), >0 = cap (e.g. 1 when false).
 * Returns 0 on success, -1 on invalid args or OOM.
 */
int tripi_tools_parse_output(
    const char *text,
    size_t len,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    TriPiToolParseResult *out
);

/* Explicit-format variant of tripi_tools_parse_output().
 * TRIPI_TOOL_PARSER_AUTO matches tripi_tools_parse_output() identically;
 * TRIPI_TOOL_PARSER_NONE disables tool-call extraction while preserving text/thinking;
 * explicit modes parse ONLY their corresponding wire format.
 */
int tripi_tools_parse_output_mode(
    const char *text,
    size_t len,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    TriPiToolParserMode mode,
    TriPiToolParseResult *out
);

const char *tripi_tool_choice_forced_name(const TriPiJson *jtool_choice);
void tripi_tools_keep_named_calls(TriPiToolParseResult *res, const char *forced_name);
int tripi_tool_close_count(char carry[16], size_t *carry_len, const char *piece, size_t n);
int tripi_schema_validate(const TriPiJson *value, const TriPiJson *schema, char *err, size_t err_cap);
char *tripi_tools_apply_response_format(char *prompt, size_t *io_len, const TriPiJson *jrf);
void tripi_format_usage(TriPiJsonBuf *jb, int prompt_tokens, int completion_tokens, int cached_tokens);
void tripi_format_error(TriPiJsonBuf *jb, const char *type, const char *code,
                        const char *param, const char *message);

typedef enum {
    TRIPI_SSE_DELTA_CONTENT   = 0,
    TRIPI_SSE_DELTA_REASONING = 1,
    TRIPI_SSE_DELTA_TOOL_HEAD = 2, /* id, type="function", function.name, arguments="" */
    TRIPI_SSE_DELTA_TOOL_ARGS = 3, /* function.arguments JSON string */
} TriPiSseDeltaKind;

typedef struct {
    TriPiSseDeltaKind kind;
    int               tool_index;
    const char       *id;
    const char       *name;
    const char       *data;
    size_t            len;
} TriPiSseDelta;

typedef void (*TriPiSseDeltaCb)(const TriPiSseDelta *delta, void *user);

typedef struct {
    const TriPiJson *jtools;
    uint64_t         req_seq;
    int              max_calls;
    bool             parse_tools;
    int              state; /* 0=THINK, 1=TEXT, 2=TOOL_CALL */
    int              body_kind; /* 0 unknown, 1 xml <function=>, 2 json object, -1 other */
    int              n_tool_calls;
    bool             emitted_head;
    bool             skip_leading_nl;
    char             cur_id[64];
    char             cur_name[256];
    char            *buf;
    size_t           buf_len;
    size_t           buf_cap;
    TriPiSseDeltaCb  cb;
    void            *cb_user;
    bool             glimmer_mode;
    bool             glimmer_in_tool;
    uint8_t          parser_mode;      /* TriPiToolParserMode (0..6); fits in LP64 tail padding */
    bool             glimmer_seen_hdr; /* fits in LP64 tail padding; preserves 408-byte ABI size */
} TriPiToolStreamParser;

#if defined(__LP64__)
#if defined(__cplusplus)
static_assert(sizeof(TriPiToolStreamParser) == 408u,
              "TriPiToolStreamParser ABI size must remain 408 bytes on LP64");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(TriPiToolStreamParser) == 408u,
               "TriPiToolStreamParser ABI size must remain 408 bytes on LP64");
#endif
#endif

void tripi_tool_stream_init(
    TriPiToolStreamParser *p,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    bool parse_tools,
    bool starts_in_think,
    TriPiSseDeltaCb cb,
    void *cb_user
);
void tripi_tool_stream_set_glimmer(TriPiToolStreamParser *p, bool enable);
void tripi_tool_stream_set_mode(TriPiToolStreamParser *p, TriPiToolParserMode mode);
void tripi_tool_stream_feed(TriPiToolStreamParser *p, const char *piece, size_t len);
void tripi_tool_stream_finish(TriPiToolStreamParser *p);
void tripi_tool_stream_free(TriPiToolStreamParser *p);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_TOOLS_H */
