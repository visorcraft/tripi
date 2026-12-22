/*
 * tripi_tools.c - Qwen3.5 / SmolSwarm-9B chat template rendering and XML tool-call
 *                 parsing (non-streaming and incremental SSE streaming).
 */
#define _GNU_SOURCE

#include "tripi_tools.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static void trim_span(const char *s, size_t len, const char **out_s, size_t *out_len) {
    size_t a = 0;
    while (a < len && is_ascii_ws(s[a])) a++;
    size_t b = len;
    while (b > a && is_ascii_ws(s[b - 1])) b--;
    *out_s   = s + a;
    *out_len = b - a;
}

static char *dup_span(const char *s, size_t len) {
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    if (len > 0) memcpy(out, s, len);
    out[len] = '\0';
    return out;
}

static const char *mem_find(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) return hay;
    if (hlen < nlen) return NULL;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0) return hay + i;
    }
    return NULL;
}

static const char *mem_rfind(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (nlen == 0) return hay + hlen;
    if (hlen < nlen) return NULL;
    for (size_t i = hlen - nlen + 1u; i > 0; i--) {
        size_t pos = i - 1u;
        if (hay[pos] == needle[0] && memcmp(hay + pos, needle, nlen) == 0) return hay + pos;
    }
    return NULL;
}

/* ============================================================================
 * Qwen3.5 / SmolSwarm-9B Chat Template Renderer
 * Matches HuggingFaceSwarms/SmolSwarm-9B chat_template.jinja exactly.
 * ============================================================================ */
static void render_content_node(const TriPiJson *jc, TriPiJsonBuf *out) {
    if (!jc || jc->type == TRIPI_JSON_NULL) return;
    if (jc->type == TRIPI_JSON_STRING) {
        tripi_jb_raw(out, jc->v.str.s ? jc->v.str.s : "", jc->v.str.len);
        return;
    }
    if (jc->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < jc->v.arr.len; i++) {
            const TriPiJson *it = jc->v.arr.items[i];
            if (!it || it->type != TRIPI_JSON_OBJECT) continue;
            const char *itype = tripi_json_get_str(it, "type", "");
            if (tripi_json_get(it, "image") || tripi_json_get(it, "image_url") ||
                strcmp(itype, "image") == 0) {
                tripi_jb_puts(out, "<|vision_start|><|image_pad|><|vision_end|>");
            } else if (tripi_json_get(it, "video") || strcmp(itype, "video") == 0) {
                tripi_jb_puts(out, "<|vision_start|><|video_pad|><|vision_end|>");
            } else {
                const TriPiJson *jt = tripi_json_get(it, "text");
                if (jt && jt->type == TRIPI_JSON_STRING) {
                    tripi_jb_raw(out, jt->v.str.s ? jt->v.str.s : "", jt->v.str.len);
                }
            }
        }
    }
}

static char *render_content_trimmed(const TriPiJson *jc, size_t *out_len) {
    TriPiJsonBuf tmp;
    tripi_jb_init(&tmp, 128u);
    render_content_node(jc, &tmp);
    const char *ts = NULL;
    size_t tl = 0;
    if (tmp.buf) trim_span(tmp.buf, tmp.len, &ts, &tl);
    char *res = dup_span(ts ? ts : "", tl);
    tripi_jb_free(&tmp);
    if (out_len) *out_len = res ? tl : 0;
    return res;
}

static bool is_system_role(const char *role) {
    return role && (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0);
}

static bool tool_choice_is_none(const TriPiJson *jtool_choice) {
    return jtool_choice && jtool_choice->type == TRIPI_JSON_STRING &&
           jtool_choice->v.str.s && strcmp(jtool_choice->v.str.s, "none") == 0;
}

static bool tool_choice_is_required(const TriPiJson *jtool_choice) {
    return jtool_choice && jtool_choice->type == TRIPI_JSON_STRING &&
           jtool_choice->v.str.s && strcmp(jtool_choice->v.str.s, "required") == 0;
}

static const char *tool_choice_forced_name(const TriPiJson *jtool_choice) {
    if (!jtool_choice || jtool_choice->type != TRIPI_JSON_OBJECT) return NULL;
    const TriPiJson *jfn = tripi_json_get(jtool_choice, "function");
    if (jfn && jfn->type == TRIPI_JSON_OBJECT) {
        const char *name = tripi_json_get_str(jfn, "name", NULL);
        if (name && name[0]) return name;
    }
    const char *name = tripi_json_get_str(jtool_choice, "name", NULL);
    return (name && name[0]) ? name : NULL;
}

const char *tripi_tool_choice_forced_name(const TriPiJson *jtool_choice) {
    return tool_choice_forced_name(jtool_choice);
}

static bool tool_matches_filter(const TriPiJson *tool, const char *forced_name) {
    if (!forced_name) return true;
    if (!tool || tool->type != TRIPI_JSON_OBJECT) return false;
    const TriPiJson *jfn = tripi_json_get(tool, "function");
    const char *name = (jfn && jfn->type == TRIPI_JSON_OBJECT)
                     ? tripi_json_get_str(jfn, "name", NULL)
                     : tripi_json_get_str(tool, "name", NULL);
    return name && strcmp(name, forced_name) == 0;
}

size_t tripi_tools_prefix_msg_count(const TriPiJson *jmsgs) {
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len <= 1u) return 0;
    size_t n = jmsgs->v.arr.len;
    const TriPiJson *last = jmsgs->v.arr.items[n - 1u];
    const char *last_role = (last && last->type == TRIPI_JSON_OBJECT)
                          ? tripi_json_get_str(last, "role", "user")
                          : "user";
    if (strcmp(last_role, "tool") == 0) {
        /* Stop right before the trailing contiguous group of tool responses */
        size_t i = n - 1u;
        while (i > 0) {
            const TriPiJson *prev = jmsgs->v.arr.items[i - 1u];
            const char *pr = (prev && prev->type == TRIPI_JSON_OBJECT)
                           ? tripi_json_get_str(prev, "role", "")
                           : "";
            if (strcmp(pr, "tool") != 0) break;
            i--;
        }
        return i;
    }
    /* Otherwise stop before the final user message */
    for (size_t i = n; i > 0; i--) {
        const TriPiJson *m = jmsgs->v.arr.items[i - 1u];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "user");
        if (strcmp(role, "user") == 0) return i - 1u;
    }
    return 0;
}

static const char *msg_role(const TriPiJson *m) {
    if (!m || m->type != TRIPI_JSON_OBJECT) return "";
    return tripi_json_get_str(m, "role", "");
}

size_t *tripi_tools_message_order(const TriPiJson *jmsgs, size_t limit, size_t *out_n) {
    if (out_n) *out_n = 0;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || limit == 0) return NULL;
    if (limit > jmsgs->v.arr.len) limit = jmsgs->v.arr.len;
    size_t *order = (size_t *)malloc(limit * sizeof(size_t));
    if (!order) return NULL;
    for (size_t i = 0; i < limit; i++) order[i] = i;

    size_t i = 0;
    while (i < limit) {
        const TriPiJson *m = jmsgs->v.arr.items[order[i]];
        if (strcmp(msg_role(m), "assistant") != 0) { i++; continue; }
        const TriPiJson *jtcs = tripi_json_get(m, "tool_calls");
        size_t start = i + 1u;
        size_t end = start;
        while (end < limit && strcmp(msg_role(jmsgs->v.arr.items[order[end]]), "tool") == 0) end++;
        size_t ntool = end - start;
        bool reorder = ntool > 1 && jtcs && jtcs->type == TRIPI_JSON_ARRAY && jtcs->v.arr.len == ntool;
        int *pos = reorder ? (int *)malloc(ntool * sizeof(int)) : NULL;
        if (reorder && !pos) { free(order); return NULL; }
        if (reorder) {
            for (size_t k = 0; k < ntool && reorder; k++) {
                const char *cid = tripi_json_get_str(jmsgs->v.arr.items[order[start + k]], "tool_call_id", NULL);
                pos[k] = -1;
                if (!cid || !cid[0]) { reorder = false; break; }
                for (size_t c = 0; c < jtcs->v.arr.len; c++) {
                    const char *id = tripi_json_get_str(jtcs->v.arr.items[c], "id", NULL);
                    if (id && strcmp(id, cid) == 0) {
                        if (pos[k] >= 0) { reorder = false; break; }
                        pos[k] = (int)c;
                    }
                }
                if (pos[k] < 0) reorder = false;
            }
            if (reorder) {
                for (size_t a = 0; a < ntool && reorder; a++) {
                    for (size_t b = a + 1u; b < ntool; b++) {
                        if (pos[a] == pos[b]) reorder = false;
                    }
                }
            }
            if (reorder) {
                size_t *tmp = (size_t *)malloc(ntool * sizeof(size_t));
                if (!tmp) { free(pos); free(order); return NULL; }
                for (size_t k = 0; k < ntool; k++) tmp[pos[k]] = order[start + k];
                for (size_t k = 0; k < ntool; k++) order[start + k] = tmp[k];
                free(tmp);
            }
        }
        free(pos);
        i = (end > i) ? end : (i + 1u);
    }
    if (out_n) *out_n = limit;
    return order;
}

static void render_tool_call_args_obj(const TriPiJson *jargs, TriPiJsonBuf *jb) {
    if (!jargs || jargs->type != TRIPI_JSON_OBJECT) return;
    for (size_t k = 0; k < jargs->v.obj.len; k++) {
        const char *aname = jargs->v.obj.keys[k] ? jargs->v.obj.keys[k] : "";
        const TriPiJson *aval = jargs->v.obj.vals[k];
        tripi_jb_puts(jb, "<parameter=");
        tripi_jb_puts(jb, aname);
        tripi_jb_puts(jb, ">\n");
        if (aval) {
            if (aval->type == TRIPI_JSON_STRING) {
                tripi_jb_raw(jb, aval->v.str.s ? aval->v.str.s : "", aval->v.str.len);
            } else {
                tripi_jb_json(jb, aval);
            }
        }
        tripi_jb_puts(jb, "\n</parameter>\n");
    }
}

char *tripi_tools_render_qwen35(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    bool enable_thinking,
    bool add_generation_prompt,
    size_t max_msgs,
    size_t *out_len
) {
    if (out_len) *out_len = 0;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len == 0) return NULL;

    size_t total_msgs = jmsgs->v.arr.len;
    size_t limit = (max_msgs > 0 && max_msgs < total_msgs) ? max_msgs : total_msgs;
    size_t order_n = 0;
    size_t *order = tripi_tools_message_order(jmsgs, limit, &order_n);
    if (!order) return NULL;

    /* Compute ns.last_query_index over the full conversation (matches chat_template.jinja) */
    size_t last_query_index = total_msgs - 1u;
    for (size_t ri = total_msgs; ri > 0; ri--) {
        size_t idx = ri - 1u;
        const TriPiJson *m = jmsgs->v.arr.items[idx];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "user");
        if (strcmp(role, "user") == 0) {
            size_t clen = 0;
            char *c = render_content_trimmed(tripi_json_get(m, "content"), &clen);
            bool is_tool_resp = (c && clen >= 31u &&
                                 memcmp(c, "<tool_response>", 15u) == 0 &&
                                 memcmp(c + clen - 16u, "</tool_response>", 16u) == 0);
            free(c);
            if (!is_tool_resp) {
                last_query_index = idx;
                break;
            }
        }
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 2048u);
    if (!jb.buf) { free(order); return NULL; }

    /* Determine active tools (honoring tool_choice="none" and forced function filter) */
    bool include_tools = (jtools && jtools->type == TRIPI_JSON_ARRAY && jtools->v.arr.len > 0 &&
                          !tool_choice_is_none(jtool_choice));
    const char *forced_name = include_tools ? tool_choice_forced_name(jtool_choice) : NULL;
    if (forced_name) {
        bool any_match = false;
        for (size_t i = 0; i < jtools->v.arr.len; i++) {
            if (tool_matches_filter(jtools->v.arr.items[i], forced_name)) {
                any_match = true;
                break;
            }
        }
        if (!any_match) forced_name = NULL;
    }

    const TriPiJson *m0 = jmsgs->v.arr.items[0];
    const char *m0_role = (m0 && m0->type == TRIPI_JSON_OBJECT)
                        ? tripi_json_get_str(m0, "role", "user")
                        : "user";

    if (include_tools) {
        tripi_jb_puts(&jb, "<|im_start|>system\n");
        tripi_jb_puts(&jb, "# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (size_t i = 0; i < jtools->v.arr.len; i++) {
            const TriPiJson *t = jtools->v.arr.items[i];
            if (!tool_matches_filter(t, forced_name)) continue;
            tripi_jb_putc(&jb, '\n');
            tripi_jb_json(&jb, t);
        }
        tripi_jb_puts(&jb, "\n</tools>");
        tripi_jb_puts(&jb,
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n"
            "<function=example_function_name>\n"
            "<parameter=example_parameter_1>\n"
            "value_1\n"
            "</parameter>\n"
            "<parameter=example_parameter_2>\n"
            "This is the value for the second parameter\n"
            "that can span\n"
            "multiple lines\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n\n"
            "<IMPORTANT>\n"
            "Reminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n");
        if (tool_choice_is_required(jtool_choice)) {
            tripi_jb_puts(&jb, "</IMPORTANT>\nYou MUST call a function.\n");
        } else {
            tripi_jb_puts(&jb,
                "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
                "</IMPORTANT>");
        }
        if (is_system_role(m0_role)) {
            size_t slen = 0;
            char *sc = render_content_trimmed(tripi_json_get(m0, "content"), &slen);
            if (sc && slen > 0) {
                tripi_jb_puts(&jb, "\n\n");
                tripi_jb_raw(&jb, sc, slen);
            }
            free(sc);
        }
        tripi_jb_puts(&jb, "<|im_end|>\n");
    } else if (is_system_role(m0_role)) {
        size_t slen = 0;
        char *sc = render_content_trimmed(tripi_json_get(m0, "content"), &slen);
        tripi_jb_puts(&jb, "<|im_start|>system\n");
        if (sc && slen > 0) tripi_jb_raw(&jb, sc, slen);
        tripi_jb_puts(&jb, "<|im_end|>\n");
        free(sc);
    }

    for (size_t oi = 0; oi < order_n; oi++) {
        size_t i = order[oi];
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "user");

        if (is_system_role(role)) {
            if (i == 0) continue;
            size_t slen = 0;
            char *sc = render_content_trimmed(tripi_json_get(m, "content"), &slen);
            tripi_jb_puts(&jb, "<|im_start|>system\n");
            if (sc && slen > 0) tripi_jb_raw(&jb, sc, slen);
            tripi_jb_puts(&jb, "<|im_end|>\n");
            free(sc);
            continue;
        }

        size_t clen = 0;
        char *content = render_content_trimmed(tripi_json_get(m, "content"), &clen);
        if (!content) {
            free(order);
            tripi_jb_free(&jb);
            return NULL;
        }

        if (strcmp(role, "user") == 0) {
            tripi_jb_puts(&jb, "<|im_start|>user\n");
            tripi_jb_raw(&jb, content, clen);
            tripi_jb_puts(&jb, "<|im_end|>\n");
        } else if (strcmp(role, "assistant") == 0) {
            const char *rc_ptr = "";
            size_t      rc_len = 0;
            const char *c_ptr  = content;
            size_t      c_len  = clen;

            const TriPiJson *jrc = tripi_json_get(m, "reasoning_content");
            if (jrc && jrc->type == TRIPI_JSON_STRING && jrc->v.str.s) {
                trim_span(jrc->v.str.s, jrc->v.str.len, &rc_ptr, &rc_len);
            } else {
                const char *close_t = mem_find(content, clen, "</think>", 8u);
                if (close_t) {
                    const char *pre_end = close_t;
                    while (pre_end > content && pre_end[-1] == '\n') pre_end--;
                    const char *open_t = mem_rfind(content, (size_t)(pre_end - content), "<think>", 7u);
                    const char *rstart = open_t ? (open_t + 7u) : content;
                    while (rstart < pre_end && *rstart == '\n') rstart++;
                    trim_span(rstart, (size_t)(pre_end - rstart), &rc_ptr, &rc_len);

                    const char *post = close_t + 8u;
                    const char *cend = content + clen;
                    while (post < cend && *post == '\n') post++;
                    c_ptr = post;
                    c_len = (size_t)(cend - post);
                }
            }

            if (i > last_query_index) {
                tripi_jb_puts(&jb, "<|im_start|>assistant\n<think>\n");
                tripi_jb_raw(&jb, rc_ptr, rc_len);
                tripi_jb_puts(&jb, "\n</think>\n\n");
                tripi_jb_raw(&jb, c_ptr, c_len);
            } else {
                tripi_jb_puts(&jb, "<|im_start|>assistant\n");
                tripi_jb_raw(&jb, c_ptr, c_len);
            }

            const TriPiJson *jtcs = tripi_json_get(m, "tool_calls");
            if (jtcs && jtcs->type == TRIPI_JSON_ARRAY && jtcs->v.arr.len > 0) {
                const char *ct_ptr = NULL;
                size_t ct_len = 0;
                trim_span(c_ptr, c_len, &ct_ptr, &ct_len);

                for (size_t ti = 0; ti < jtcs->v.arr.len; ti++) {
                    const TriPiJson *tc = jtcs->v.arr.items[ti];
                    if (!tc || tc->type != TRIPI_JSON_OBJECT) continue;
                    const TriPiJson *jfn = tripi_json_get(tc, "function");
                    if (jfn && jfn->type == TRIPI_JSON_OBJECT) tc = jfn;
                    const char *fname = tripi_json_get_str(tc, "name", "");
                    if (ti == 0) {
                        if (ct_len > 0) tripi_jb_puts(&jb, "\n\n<tool_call>\n<function=");
                        else            tripi_jb_puts(&jb, "<tool_call>\n<function=");
                    } else {
                        tripi_jb_puts(&jb, "\n<tool_call>\n<function=");
                    }
                    tripi_jb_puts(&jb, fname);
                    tripi_jb_puts(&jb, ">\n");

                    const TriPiJson *jargs = tripi_json_get(tc, "arguments");
                    if (jargs) {
                        if (jargs->type == TRIPI_JSON_OBJECT) {
                            render_tool_call_args_obj(jargs, &jb);
                        } else if (jargs->type == TRIPI_JSON_STRING && jargs->v.str.s && jargs->v.str.len > 0) {
                            TriPiJson *parsed_args = tripi_json_parse(jargs->v.str.s, jargs->v.str.len);
                            if (parsed_args && parsed_args->type == TRIPI_JSON_OBJECT) {
                                render_tool_call_args_obj(parsed_args, &jb);
                            }
                            tripi_json_free(parsed_args);
                        }
                    }
                    tripi_jb_puts(&jb, "</function>\n</tool_call>");
                }
            }
            tripi_jb_puts(&jb, "<|im_end|>\n");
        } else if (strcmp(role, "tool") == 0) {
            const char *prev_role = "";
            if (oi > 0) {
                const TriPiJson *pm = jmsgs->v.arr.items[order[oi - 1u]];
                if (pm && pm->type == TRIPI_JSON_OBJECT) prev_role = tripi_json_get_str(pm, "role", "");
            }
            const char *next_role = "";
            if (oi + 1u < order_n) {
                const TriPiJson *nm = jmsgs->v.arr.items[order[oi + 1u]];
                if (nm && nm->type == TRIPI_JSON_OBJECT) next_role = tripi_json_get_str(nm, "role", "");
            }
            if (oi == 0 || strcmp(prev_role, "tool") != 0) {
                tripi_jb_puts(&jb, "<|im_start|>user");
            }
            tripi_jb_puts(&jb, "\n<tool_response>\n");
            tripi_jb_raw(&jb, content, clen);
            tripi_jb_puts(&jb, "\n</tool_response>");
            if (oi + 1u == order_n || strcmp(next_role, "tool") != 0) {
                tripi_jb_puts(&jb, "<|im_end|>\n");
            }
        } else {
            /* Unknown role fallback */
            tripi_jb_puts(&jb, "<|im_start|>");
            tripi_jb_puts(&jb, role);
            tripi_jb_putc(&jb, '\n');
            tripi_jb_raw(&jb, content, clen);
            tripi_jb_puts(&jb, "<|im_end|>\n");
        }

        free(content);
    }

    if (add_generation_prompt) {
        tripi_jb_puts(&jb, "<|im_start|>assistant\n");
        if (enable_thinking) {
            tripi_jb_puts(&jb, "<think>\n");
        } else {
            tripi_jb_puts(&jb, "<think>\n\n</think>\n\n");
        }
    }

    free(order);
    if (!jb.buf) return NULL;
    if (out_len) *out_len = jb.len;
    return jb.buf;
}

static char *render_content_raw(const TriPiJson *jc, size_t *out_len) {
    TriPiJsonBuf tmp;
    tripi_jb_init(&tmp, 128u);
    if (!tmp.buf) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    render_content_node(jc, &tmp);
    if (out_len) *out_len = tmp.len;
    return tmp.buf;
}

static const char *normalize_effort(const char *effort) {
    if (effort && (strcmp(effort, "off") == 0 || strcmp(effort, "low") == 0 ||
                   strcmp(effort, "high") == 0 || strcmp(effort, "xhigh") == 0)) {
        return effort;
    }
    return "off";
}

static void append_tools_schema_list(TriPiJsonBuf *jb, const TriPiJson *jtools, const char *forced_name) {
    tripi_jb_puts(jb, "<tools>\n");
    if (jtools && jtools->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < jtools->v.arr.len; i++) {
            const TriPiJson *t = jtools->v.arr.items[i];
            if (!tool_matches_filter(t, forced_name)) continue;
            tripi_jb_json(jb, t);
            tripi_jb_putc(jb, '\n');
        }
    }
    tripi_jb_puts(jb, "</tools>\n\n");
}

static void append_json_instructions(TriPiJsonBuf *jb, const TriPiJson *jtools, const char *forced_name, bool require_call) {
    tripi_jb_puts(jb,
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n");
    append_tools_schema_list(jb, jtools, forced_name);
    tripi_jb_puts(jb,
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n<tool_call>\n"
        "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    if (require_call) tripi_jb_puts(jb, "\nYou MUST call a function.");
}

static void append_xml_instructions(TriPiJsonBuf *jb, const TriPiJson *jtools, const char *forced_name, bool require_call) {
    tripi_jb_puts(jb,
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n");
    append_tools_schema_list(jb, jtools, forced_name);
    tripi_jb_puts(jb,
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    if (require_call) tripi_jb_puts(jb, "\nYou MUST call a function.");
}

static void append_json_arguments_value(const TriPiJson *jargs, TriPiJsonBuf *jb) {
    if (!jargs || jargs->type == TRIPI_JSON_NULL) {
        tripi_jb_puts(jb, "{}");
        return;
    }
    if (jargs->type == TRIPI_JSON_STRING) {
        const char *as = NULL;
        size_t al = 0;
        trim_span(jargs->v.str.s ? jargs->v.str.s : "", jargs->v.str.len, &as, &al);
        TriPiJson *parsed = (al > 0) ? tripi_json_parse(as, al) : NULL;
        if (parsed && (parsed->type == TRIPI_JSON_OBJECT || parsed->type == TRIPI_JSON_ARRAY)) {
            tripi_jb_json(jb, parsed);
        } else {
            tripi_jb_puts(jb, "{}");
        }
        tripi_json_free(parsed);
        return;
    }
    tripi_jb_json(jb, jargs);
}

static void append_one_json_call(TriPiJsonBuf *jb, const TriPiJson *tc) {
    if (!tc || tc->type != TRIPI_JSON_OBJECT) return;
    const TriPiJson *fn = tripi_json_get(tc, "function");
    if (fn && fn->type == TRIPI_JSON_OBJECT) tc = fn;
    const char *name = tripi_json_get_str(tc, "name", "");
    tripi_jb_puts(jb, "<tool_call>\n{\"name\":");
    tripi_jb_str(jb, name, strlen(name));
    tripi_jb_puts(jb, ",\"arguments\":");
    append_json_arguments_value(tripi_json_get(tc, "arguments"), jb);
    tripi_jb_puts(jb, "}\n</tool_call>");
}

static void append_one_xml_call(TriPiJsonBuf *jb, const TriPiJson *tc) {
    if (!tc || tc->type != TRIPI_JSON_OBJECT) return;
    const TriPiJson *fn = tripi_json_get(tc, "function");
    if (fn && fn->type == TRIPI_JSON_OBJECT) tc = fn;
    const char *name = tripi_json_get_str(tc, "name", "");
    tripi_jb_puts(jb, "<tool_call>\n<function=");
    tripi_jb_puts(jb, name);
    tripi_jb_puts(jb, ">\n");
    const TriPiJson *jargs = tripi_json_get(tc, "arguments");
    if (jargs && jargs->type == TRIPI_JSON_OBJECT) {
        render_tool_call_args_obj(jargs, jb);
    } else if (jargs && jargs->type == TRIPI_JSON_STRING && jargs->v.str.s && jargs->v.str.len > 0) {
        TriPiJson *parsed = tripi_json_parse(jargs->v.str.s, jargs->v.str.len);
        if (parsed && parsed->type == TRIPI_JSON_OBJECT) render_tool_call_args_obj(parsed, jb);
        tripi_json_free(parsed);
    }
    tripi_jb_puts(jb, "</function>\n</tool_call>");
}

char *tripi_tools_render_qwen4(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    TriPiToolFormat format,
    const char *effort,
    bool add_generation_prompt,
    size_t max_msgs,
    size_t *out_len
) {
    if (out_len) *out_len = 0;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len == 0) return NULL;
    size_t total = jmsgs->v.arr.len;
    size_t limit = (max_msgs > 0 && max_msgs < total) ? max_msgs : total;
    size_t order_n = 0;
    size_t *order = tripi_tools_message_order(jmsgs, limit, &order_n);
    if (!order) return NULL;
    const char *eff = normalize_effort(effort);

    bool include_tools = (jtools && jtools->type == TRIPI_JSON_ARRAY && jtools->v.arr.len > 0 &&
                          !tool_choice_is_none(jtool_choice));
    const char *forced = include_tools ? tool_choice_forced_name(jtool_choice) : NULL;
    if (forced) {
        bool any = false;
        for (size_t i = 0; i < jtools->v.arr.len; i++) {
            if (tool_matches_filter(jtools->v.arr.items[i], forced)) { any = true; break; }
        }
        if (!any) forced = NULL;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 2048u);
    if (!jb.buf) { free(order); return NULL; }

    tripi_jb_puts(&jb, "<|im_start|>system\nReasoning effort is set to ");
    tripi_jb_puts(&jb, eff);
    tripi_jb_putc(&jb, '.');
    if (include_tools) {
        bool req = tool_choice_is_required(jtool_choice);
        if (format == TRIPI_TOOL_FMT_XML) append_xml_instructions(&jb, jtools, forced, req);
        else                               append_json_instructions(&jb, jtools, forced, req);
    }
    tripi_jb_puts(&jb, "<|im_end|>\n");

    for (size_t oi = 0; oi < order_n; oi++) {
        size_t i = order[oi];
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "user");
        if (strcmp(role, "developer") == 0) role = "system";

        size_t clen = 0;
        char *content = render_content_raw(tripi_json_get(m, "content"), &clen);
        if (!content) { free(order); tripi_jb_free(&jb); return NULL; }

        if (strcmp(role, "assistant") == 0) {
            const char *rc = "";
            size_t rc_len = 0;
            const TriPiJson *jrc = tripi_json_get(m, "reasoning_content");
            if (!jrc) jrc = tripi_json_get(m, "reasoning");
            if (jrc && jrc->type == TRIPI_JSON_STRING && jrc->v.str.s) {
                trim_span(jrc->v.str.s, jrc->v.str.len, &rc, &rc_len);
            }
            tripi_jb_puts(&jb, "<|im_start|>assistant\n<think>");
            tripi_jb_raw(&jb, rc, rc_len);
            tripi_jb_puts(&jb, "</think>");
            tripi_jb_raw(&jb, content, clen);

            const TriPiJson *jtcs = tripi_json_get(m, "tool_calls");
            if (jtcs && jtcs->type == TRIPI_JSON_ARRAY) {
                const char *ts = NULL;
                size_t tl = 0;
                trim_span(content, clen, &ts, &tl);
                bool first = true;
                for (size_t ti = 0; ti < jtcs->v.arr.len; ti++) {
                    if (first && tl > 0) {
                        tripi_jb_puts(&jb, format == TRIPI_TOOL_FMT_XML ? "\n\n" : "\n");
                    }
                    first = false;
                    if (format == TRIPI_TOOL_FMT_XML) append_one_xml_call(&jb, jtcs->v.arr.items[ti]);
                    else                              append_one_json_call(&jb, jtcs->v.arr.items[ti]);
                }
            }
            tripi_jb_puts(&jb, "<|im_end|>\n");
        } else {
            tripi_jb_puts(&jb, "<|im_start|>");
            tripi_jb_puts(&jb, role);
            tripi_jb_putc(&jb, '\n');
            tripi_jb_raw(&jb, content, clen);
            tripi_jb_puts(&jb, "<|im_end|>\n");
        }
        free(content);
    }

    if (add_generation_prompt) {
        if (strcmp(eff, "off") == 0) tripi_jb_puts(&jb, "<|im_start|>assistant\n<think></think>");
        else                         tripi_jb_puts(&jb, "<|im_start|>assistant\n<think>");
    }
    free(order);
    if (!jb.buf) return NULL;
    if (out_len) *out_len = jb.len;
    return jb.buf;
}

char *tripi_tools_render_json_chatml(
    const TriPiJson *jmsgs,
    const TriPiJson *jtools,
    const TriPiJson *jtool_choice,
    bool enable_thinking,
    bool add_generation_prompt,
    size_t max_msgs,
    size_t *out_len
) {
    if (out_len) *out_len = 0;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len == 0) return NULL;
    size_t total = jmsgs->v.arr.len;
    size_t limit = (max_msgs > 0 && max_msgs < total) ? max_msgs : total;
    size_t order_n = 0;
    size_t *order = tripi_tools_message_order(jmsgs, limit, &order_n);
    if (!order) return NULL;

    bool include_tools = (jtools && jtools->type == TRIPI_JSON_ARRAY && jtools->v.arr.len > 0 &&
                          !tool_choice_is_none(jtool_choice));
    const char *forced = include_tools ? tool_choice_forced_name(jtool_choice) : NULL;
    if (forced) {
        bool any = false;
        for (size_t i = 0; i < jtools->v.arr.len; i++) {
            if (tool_matches_filter(jtools->v.arr.items[i], forced)) { any = true; break; }
        }
        if (!any) forced = NULL;
    }

    const TriPiJson *m0 = jmsgs->v.arr.items[0];
    const char *m0_role = (m0 && m0->type == TRIPI_JSON_OBJECT)
                        ? tripi_json_get_str(m0, "role", "user") : "user";
    bool m0_system = is_system_role(m0_role);

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 2048u);
    if (!jb.buf) { free(order); return NULL; }

    if (include_tools && m0_system) {
        size_t slen = 0;
        char *sc = render_content_raw(tripi_json_get(m0, "content"), &slen);
        if (!sc) { free(order); tripi_jb_free(&jb); return NULL; }
        tripi_jb_puts(&jb, "<|im_start|>system\n");
        tripi_jb_raw(&jb, sc, slen);
        free(sc);
        append_json_instructions(&jb, jtools, forced, tool_choice_is_required(jtool_choice));
        tripi_jb_puts(&jb, "<|im_end|>\n");
    } else if (include_tools) {
        tripi_jb_puts(&jb, "<|im_start|>system\n");
        tripi_jb_puts(&jb, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                           "You are provided with function signatures within <tools></tools> XML tags:\n");
        append_tools_schema_list(&jb, jtools, forced);
        tripi_jb_puts(&jb,
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n"
            "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        if (tool_choice_is_required(jtool_choice)) tripi_jb_puts(&jb, "\nYou MUST call a function.");
        tripi_jb_puts(&jb, "<|im_end|>\n");
    } else if (!m0_system) {
        tripi_jb_puts(&jb, "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
    }

    for (size_t oi = 0; oi < order_n; oi++) {
        size_t i = order[oi];
        const TriPiJson *m = jmsgs->v.arr.items[i];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "user");
        if (strcmp(role, "developer") == 0) role = "system";
        if (i == 0 && include_tools && m0_system) continue;

        size_t clen = 0;
        char *content = render_content_raw(tripi_json_get(m, "content"), &clen);
        if (!content) { free(order); tripi_jb_free(&jb); return NULL; }

        if (strcmp(role, "tool") == 0) {
            const char *prev = "";
            if (oi > 0) {
                const TriPiJson *pm = jmsgs->v.arr.items[order[oi - 1u]];
                if (pm && pm->type == TRIPI_JSON_OBJECT) prev = tripi_json_get_str(pm, "role", "");
            }
            const char *next = "";
            if (oi + 1u < order_n) {
                const TriPiJson *nm = jmsgs->v.arr.items[order[oi + 1u]];
                if (nm && nm->type == TRIPI_JSON_OBJECT) next = tripi_json_get_str(nm, "role", "");
            }
            if (oi == 0 || strcmp(prev, "tool") != 0) tripi_jb_puts(&jb, "<|im_start|>user");
            tripi_jb_puts(&jb, "\n<tool_response>\n");
            tripi_jb_raw(&jb, content, clen);
            tripi_jb_puts(&jb, "\n</tool_response>");
            if (oi + 1u == order_n || strcmp(next, "tool") != 0) tripi_jb_puts(&jb, "<|im_end|>\n");
        } else if (strcmp(role, "assistant") == 0) {
            tripi_jb_puts(&jb, "<|im_start|>assistant\n");
            tripi_jb_raw(&jb, content, clen);
            const TriPiJson *jtcs = tripi_json_get(m, "tool_calls");
            if (jtcs && jtcs->type == TRIPI_JSON_ARRAY && jtcs->v.arr.len > 0) {
                const char *ts = NULL;
                size_t tl = 0;
                trim_span(content, clen, &ts, &tl);
                for (size_t ti = 0; ti < jtcs->v.arr.len; ti++) {
                    if (ti == 0 && tl > 0) tripi_jb_putc(&jb, '\n');
                    append_one_json_call(&jb, jtcs->v.arr.items[ti]);
                }
            }
            tripi_jb_puts(&jb, "<|im_end|>\n");
        } else {
            tripi_jb_puts(&jb, "<|im_start|>");
            tripi_jb_puts(&jb, role);
            tripi_jb_putc(&jb, '\n');
            tripi_jb_raw(&jb, content, clen);
            tripi_jb_puts(&jb, "<|im_end|>\n");
        }
        free(content);
    }

    if (add_generation_prompt) {
        if (enable_thinking) tripi_jb_puts(&jb, "<|im_start|>assistant\n<think>\n");
        else                 tripi_jb_puts(&jb, "<|im_start|>assistant\n");
    }
    free(order);
    if (!jb.buf) return NULL;
    if (out_len) *out_len = jb.len;
    return jb.buf;
}

/* ============================================================================
 * Muse Glimmer 1.5 Chat Template Renderer (ATEM XML)
 * Matches meta-models/Muse-Glimmer-1.5-30B chat_template.jinja.
 * ============================================================================ */
static void glimmer_esc(TriPiJsonBuf *jb, const char *s, size_t len) {
    if (!s || len == 0) return;
    size_t i = 0;
    while (i < len) {
        if (s[i] == '<') {
            if (i + 1u < len && s[i + 1u] == '|') {
                tripi_jb_raw(jb, "< |", 3u);
                i += 2u;
                continue;
            }
            if (i + 7u <= len && memcmp(s + i, "<image>", 7u) == 0) {
                tripi_jb_raw(jb, "< image>", 8u);
                i += 7u;
                continue;
            }
            if (i + 7u <= len && memcmp(s + i, "<video>", 7u) == 0) {
                tripi_jb_raw(jb, "< video>", 8u);
                i += 7u;
                continue;
            }
        }
        tripi_jb_putc(jb, s[i]);
        i++;
    }
}

static void glimmer_esc_header(TriPiJsonBuf *jb, const char *s, size_t len) {
    if (!s || len == 0) return;
    TriPiJsonBuf tmp;
    tripi_jb_init(&tmp, len + 16u);
    if (!tmp.buf) return;
    glimmer_esc(&tmp, s, len);
    for (size_t i = 0; i < tmp.len; i++) {
        char c = tmp.buf[i];
        tripi_jb_putc(jb, (c == '\r' || c == '\n') ? ' ' : c);
    }
    tripi_jb_free(&tmp);
}

static void glimmer_esc_attr(TriPiJsonBuf *jb, const char *s, size_t len) {
    if (!s || len == 0) return;
    TriPiJsonBuf tmp;
    tripi_jb_init(&tmp, len + 16u);
    if (!tmp.buf) return;
    glimmer_esc_header(&tmp, s, len);
    for (size_t i = 0; i < tmp.len; i++) {
        char c = tmp.buf[i];
        if (c == '&')      tripi_jb_raw(jb, "&amp;", 5u);
        else if (c == '"') tripi_jb_raw(jb, "&quot;", 6u);
        else if (c == '\'') tripi_jb_raw(jb, "&#39;", 5u);
        else if (c == '<') tripi_jb_raw(jb, "&lt;", 4u);
        else if (c == '>') tripi_jb_raw(jb, "&gt;", 4u);
        else               tripi_jb_putc(jb, c);
    }
    tripi_jb_free(&tmp);
}

static void glimmer_esc_json_str(TriPiJsonBuf *jb, const char *s, size_t len) {
    TriPiJsonBuf tmp;
    tripi_jb_init(&tmp, len + 16u);
    if (!tmp.buf) return;
    tripi_jb_str(&tmp, s ? s : "", len);
    glimmer_esc(jb, tmp.buf, tmp.len);
    tripi_jb_free(&tmp);
}

static void glimmer_esc_json_node(TriPiJsonBuf *jb, const TriPiJson *node) {
    TriPiJsonBuf tmp;
    tripi_jb_init(&tmp, 128u);
    if (!tmp.buf) return;
    tripi_jb_json(&tmp, node);
    glimmer_esc(jb, tmp.buf, tmp.len);
    tripi_jb_free(&tmp);
}

static void glimmer_render_content(const TriPiJson *jc, TriPiJsonBuf *out) {
    if (!jc || jc->type == TRIPI_JSON_NULL) return;
    if (jc->type == TRIPI_JSON_STRING) {
        glimmer_esc(out, jc->v.str.s ? jc->v.str.s : "", jc->v.str.len);
        return;
    }
    if (jc->type == TRIPI_JSON_ARRAY) {
        for (size_t i = 0; i < jc->v.arr.len; i++) {
            const TriPiJson *it = jc->v.arr.items[i];
            if (!it || it->type != TRIPI_JSON_OBJECT) continue;
            const char *itype = tripi_json_get_str(it, "type", "");
            if (strcmp(itype, "image") == 0 || strcmp(itype, "input_image") == 0 ||
                strcmp(itype, "image_url") == 0) {
                tripi_jb_puts(out, "<|patch|>");
            } else if (strcmp(itype, "video") == 0 || strcmp(itype, "input_video") == 0 ||
                       strcmp(itype, "video_url") == 0) {
                tripi_jb_puts(out, "<|video|>");
            } else if (strcmp(itype, "text") == 0 || strcmp(itype, "input_text") == 0 ||
                       strcmp(itype, "output_text") == 0) {
                const TriPiJson *jt = tripi_json_get(it, "text");
                if (jt && jt->type == TRIPI_JSON_STRING) {
                    glimmer_esc(out, jt->v.str.s ? jt->v.str.s : "", jt->v.str.len);
                }
            }
        }
    }
}

static void glimmer_rewrite_effort_phrases(const char *s, size_t len, TriPiJsonBuf *out) {
    static const char *const PATS[4] = {
        "Reasoning effort", "Reasoning Effort", "reasoning effort", "REASONING EFFORT"
    };
    static const char *const REPS[4] = {
        "Reasoning strength", "Reasoning Strength", "reasoning strength", "REASONING STRENGTH"
    };
    size_t i = 0;
    while (i < len) {
        bool matched = false;
        if (i + 16u <= len) {
            for (int k = 0; k < 4; k++) {
                if (memcmp(s + i, PATS[k], 16u) == 0) {
                    tripi_jb_raw(out, REPS[k], 18u);
                    i += 16u;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            tripi_jb_putc(out, s[i]);
            i++;
        }
    }
}

static bool contains_ci(const char *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return true;
    if (!hay || hlen < nlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j])) j++;
        if (j == nlen) return true;
    }
    return false;
}

static int glimmer_effort_to_strength(const char *effort) {
    if (!effort || !effort[0] || strcmp(effort, "xhigh") == 0) return 512;
    if (strcmp(effort, "high") == 0)   return 256;
    if (strcmp(effort, "medium") == 0) return 32;
    if (strcmp(effort, "low") == 0)    return 8;
    return -1;
}

static void glimmer_fn_line(TriPiJsonBuf *jb, const char *name, const TriPiJson *fn, bool deferred) {
    const char *desc = (fn && fn->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(fn, "description", "") : "";
    const TriPiJson *params = (fn && fn->type == TRIPI_JSON_OBJECT) ? tripi_json_get(fn, "parameters") : NULL;
    if (deferred) {
        TriPiJsonBuf dbuf;
        tripi_jb_init(&dbuf, strlen(desc) + 64u);
        if (dbuf.buf) {
            if (desc[0]) { tripi_jb_puts(&dbuf, desc); tripi_jb_putc(&dbuf, ' '); }
            tripi_jb_puts(&dbuf, "[deferred: use tool_search to load full schema]");
            tripi_jb_puts(jb, "\n{\"name\": ");
            glimmer_esc_json_str(jb, name, strlen(name));
            tripi_jb_puts(jb, ", \"description\": ");
            glimmer_esc_json_str(jb, dbuf.buf, dbuf.len);
            tripi_jb_puts(jb, ", \"defer_loading\": true}");
            tripi_jb_free(&dbuf);
        }
        return;
    }

    TriPiJsonBuf pbuf;
    tripi_jb_init(&pbuf, 128u);
    if (!pbuf.buf) return;
    if (!params || params->type != TRIPI_JSON_OBJECT || params->v.obj.len == 0) {
        tripi_jb_puts(&pbuf, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    } else if (!tripi_json_get(params, "additionalProperties")) {
        tripi_jb_json(&pbuf, params);
        if (pbuf.len > 0 && pbuf.buf[pbuf.len - 1u] == '}') {
            pbuf.len--;
            pbuf.buf[pbuf.len] = '\0';
            tripi_jb_puts(&pbuf, ", \"additionalProperties\": false}");
        }
    } else {
        tripi_jb_json(&pbuf, params);
    }

    tripi_jb_puts(jb, "\n{\"name\": ");
    glimmer_esc_json_str(jb, name, strlen(name));
    tripi_jb_puts(jb, ", \"description\": ");
    glimmer_esc_json_str(jb, desc, strlen(desc));
    tripi_jb_puts(jb, ", \"parameters\": ");
    glimmer_esc(jb, pbuf.buf, pbuf.len);
    tripi_jb_putc(jb, '}');
    tripi_jb_free(&pbuf);
}

static void glimmer_render_tool_defs(TriPiJsonBuf *jb, const TriPiJson *jtools,
                                     const char *forced_name, bool required) {
    tripi_jb_puts(jb,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
        "parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n");

    TriPiJsonBuf meta, fns;
    tripi_jb_init(&meta, 128u);
    tripi_jb_init(&fns, 512u);
    if (!meta.buf || !fns.buf) { tripi_jb_free(&meta); tripi_jb_free(&fns); return; }

    bool loose = false;
    for (size_t i = 0; i < jtools->v.arr.len; i++) {
        const TriPiJson *tool = jtools->v.arr.items[i];
        if (!tool || tool->type != TRIPI_JSON_OBJECT) continue;
        const char *ttype = tripi_json_get_str(tool, "type", "");
        if (strcmp(ttype, "namespace") == 0) {
            const char *ns_name = tripi_json_get_str(tool, "name", "");
            const char *ns_desc = tripi_json_get_str(tool, "description", "");
            const TriPiJson *jdef = tripi_json_get(tool, "defer_loading");
            bool ns_def = (jdef && jdef->type == TRIPI_JSON_BOOL && jdef->v.b);
            const TriPiJson *members = tripi_json_get(tool, "tools");

            TriPiJsonBuf nd;
            tripi_jb_init(&nd, strlen(ns_desc) + 64u);
            if (nd.buf) {
                if (ns_desc[0]) tripi_jb_puts(&nd, ns_desc);
                if (ns_def) {
                    if (ns_desc[0]) tripi_jb_putc(&nd, ' ');
                    tripi_jb_puts(&nd, "[deferred: use tool_search to discover functions]");
                }
                tripi_jb_puts(&meta, "\n{\"name\": ");
                glimmer_esc_json_str(&meta, ns_name, strlen(ns_name));
                tripi_jb_puts(&meta, ", \"description\": ");
                glimmer_esc_json_str(&meta, nd.buf, nd.len);
                tripi_jb_puts(&meta, ns_def ? ", \"has_deferred_functions\": true}" : "}");
                tripi_jb_free(&nd);
            }
            if (members && members->type == TRIPI_JSON_ARRAY) {
                bool any_t = false, any_f = false;
                for (size_t m = 0; m < members->v.arr.len; m++) {
                    const TriPiJson *mem = members->v.arr.items[m];
                    if (!mem || mem->type != TRIPI_JSON_OBJECT) continue;
                    const TriPiJson *mfn = tripi_json_get(mem, "function");
                    if (!mfn || mfn->type != TRIPI_JSON_OBJECT) mfn = mem;
                    const TriPiJson *md = tripi_json_get(mfn, "defer_loading");
                    bool is_false = (md && md->type == TRIPI_JSON_BOOL && !md->v.b);
                    if (is_false) any_f = true; else any_t = true;
                }
                for (size_t m = 0; m < members->v.arr.len; m++) {
                    const TriPiJson *mem = members->v.arr.items[m];
                    if (!mem || mem->type != TRIPI_JSON_OBJECT) continue;
                    const TriPiJson *mfn = tripi_json_get(mem, "function");
                    if (!mfn || mfn->type != TRIPI_JSON_OBJECT) mfn = mem;
                    const char *mn = tripi_json_get_str(mfn, "name", "");
                    const TriPiJson *md = tripi_json_get(mfn, "defer_loading");
                    bool eager = any_t && any_f && (md && md->type == TRIPI_JSON_BOOL && !md->v.b);
                    if (!ns_def || eager) {
                        size_t qcap = strlen(ns_name) + strlen(mn) + 2u;
                        char *qname = (char *)malloc(qcap);
                        if (qname) {
                            snprintf(qname, qcap, "%s.%s", ns_name, mn);
                            if (!forced_name || strcmp(qname, forced_name) == 0) {
                                bool mdef = ns_def ? (!eager) : (md && md->type == TRIPI_JSON_BOOL && md->v.b);
                                glimmer_fn_line(&fns, qname, mfn, mdef);
                            }
                            free(qname);
                        }
                    }
                }
            }
        } else {
            if (!tool_matches_filter(tool, forced_name)) continue;
            const TriPiJson *fn = tripi_json_get(tool, "function");
            if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = tool;
            const char *fname = tripi_json_get_str(fn, "name", "");
            const TriPiJson *fdef = tripi_json_get(fn, "defer_loading");
            bool is_def = (fdef && fdef->type == TRIPI_JSON_BOOL && fdef->v.b);
            if (!loose) {
                tripi_jb_puts(&meta, "\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            glimmer_fn_line(&fns, fname, fn, is_def);
        }
    }

    tripi_jb_puts(jb, "// Tool metadata");
    tripi_jb_raw(jb, meta.buf, meta.len);
    tripi_jb_puts(jb, "\n// Function schemas");
    tripi_jb_raw(jb, fns.buf, fns.len);
    tripi_jb_free(&meta);
    tripi_jb_free(&fns);

    tripi_jb_puts(jb,
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
        "as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather "
        "than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
        "that can span\n"
        "\"multiple\" lines\n"
        "</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
        "across separate messages in the same assistant turn, one per message.");
    if (required) {
        tripi_jb_puts(jb, "\nYou MUST invoke a tool to answer the user's request.");
    }
}

static int cmp_cstr_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static void glimmer_render_valid_recipients(TriPiJsonBuf *jb, const TriPiJson *jtools,
                                            const char *forced_name, bool include_tools) {
    tripi_jb_puts(jb,
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
        "including messages sent to the user before or between tool calls.\n");

    char **tnames = NULL;
    size_t n_tnames = 0, cap_tnames = 0;

    if (include_tools && jtools && jtools->type == TRIPI_JSON_ARRAY) {
        bool have_first = false;
        for (size_t i = 0; i < jtools->v.arr.len; i++) {
            const TriPiJson *tool = jtools->v.arr.items[i];
            if (!tool || tool->type != TRIPI_JSON_OBJECT) continue;
            const char *ttype = tripi_json_get_str(tool, "type", "");
            char *entry = NULL;
            if (strcmp(ttype, "namespace") == 0) {
                const char *ns = tripi_json_get_str(tool, "name", "");
                size_t el = strlen(ns) + 3u;
                entry = (char *)malloc(el);
                if (entry) snprintf(entry, el, "%s.*", ns);
            } else if (!have_first && tool_matches_filter(tool, forced_name)) {
                const TriPiJson *fn = tripi_json_get(tool, "function");
                if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = tool;
                const char *fn_name = tripi_json_get_str(fn, "name", "");
                size_t el = strlen(fn_name) + 24u;
                entry = (char *)malloc(el);
                if (entry) snprintf(entry, el, "[func_name] (e.g., %s)", fn_name);
                have_first = true;
            }
            if (entry) {
                bool dup = false;
                for (size_t k = 0; k < n_tnames; k++) {
                    if (strcmp(tnames[k], entry) == 0) { dup = true; break; }
                }
                if (dup) {
                    free(entry);
                } else {
                    if (n_tnames >= cap_tnames) {
                        size_t ncap = cap_tnames ? cap_tnames * 2u : 8u;
                        char **nt = (char **)realloc(tnames, ncap * sizeof(char *));
                        if (!nt) { free(entry); break; }
                        tnames = nt;
                        cap_tnames = ncap;
                    }
                    tnames[n_tnames++] = entry;
                }
            }
        }
        if (n_tnames > 1u) qsort(tnames, n_tnames, sizeof(char *), cmp_cstr_ptr);
        tripi_jb_puts(jb, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }

    tripi_jb_puts(jb,
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
        "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
        "# Valid recipients: \"self\", \"commentary\"");
    for (size_t i = 0; i < n_tnames; i++) {
        tripi_jb_puts(jb, ", \"");
        glimmer_esc_header(jb, tnames[i], strlen(tnames[i]));
        tripi_jb_putc(jb, '"');
        free(tnames[i]);
    }
    free(tnames);
    tripi_jb_puts(jb, ", \"user\".");
}

static void glimmer_render_atem_tc(const TriPiJson *tc, TriPiJsonBuf *jb) {
    if (!tc || tc->type != TRIPI_JSON_OBJECT) return;
    const TriPiJson *fn = tripi_json_get(tc, "function");
    if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = tc;
    const char *fname = tripi_json_get_str(fn, "name", "");
    const TriPiJson *jargs = tripi_json_get(fn, "arguments");
    TriPiJson *parsed_args = NULL;
    if (jargs && jargs->type == TRIPI_JSON_STRING && jargs->v.str.s) {
        parsed_args = tripi_json_parse(jargs->v.str.s, jargs->v.str.len);
        if (parsed_args && parsed_args->type == TRIPI_JSON_OBJECT) jargs = parsed_args;
    }

    tripi_jb_puts(jb, "<atem:function_calls>\n<atem:invoke name=\"");
    glimmer_esc_attr(jb, fname, strlen(fname));
    tripi_jb_puts(jb, "\">\n");
    if (jargs && jargs->type == TRIPI_JSON_OBJECT) {
        for (size_t k = 0; k < jargs->v.obj.len; k++) {
            const char *key = jargs->v.obj.keys[k] ? jargs->v.obj.keys[k] : "";
            const TriPiJson *val = jargs->v.obj.vals[k];
            tripi_jb_puts(jb, "<atem:parameter name=\"");
            glimmer_esc_attr(jb, key, strlen(key));
            tripi_jb_puts(jb, "\">");
            if (!val || val->type == TRIPI_JSON_NULL) {
                tripi_jb_puts(jb, "null");
            } else if (val->type == TRIPI_JSON_BOOL) {
                tripi_jb_puts(jb, val->v.b ? "true" : "false");
            } else if (val->type == TRIPI_JSON_STRING) {
                glimmer_esc(jb, val->v.str.s ? val->v.str.s : "", val->v.str.len);
            } else {
                glimmer_esc_json_node(jb, val);
            }
            tripi_jb_puts(jb, "</atem:parameter>\n");
        }
    }
    tripi_jb_puts(jb, "</atem:invoke>\n</atem:function_calls>");
    tripi_json_free(parsed_args);
}

static const char *glimmer_resolve_tool_name(const TriPiJson *jmsgs, const TriPiJson *m) {
    const char *tname = tripi_json_get_str(m, "name", NULL);
    if (tname && tname[0]) return tname;
    const char *tcid = tripi_json_get_str(m, "tool_call_id", NULL);
    if (tcid && tcid[0] && jmsgs && jmsgs->type == TRIPI_JSON_ARRAY) {
        const char *found = NULL;
        for (size_t i = 0; i < jmsgs->v.arr.len; i++) {
            const TriPiJson *am = jmsgs->v.arr.items[i];
            if (!am || am->type != TRIPI_JSON_OBJECT) continue;
            const TriPiJson *jtcs = tripi_json_get(am, "tool_calls");
            if (!jtcs || jtcs->type != TRIPI_JSON_ARRAY) continue;
            for (size_t k = 0; k < jtcs->v.arr.len; k++) {
                const TriPiJson *tc = jtcs->v.arr.items[k];
                if (!tc || tc->type != TRIPI_JSON_OBJECT) continue;
                const char *id = tripi_json_get_str(tc, "id", NULL);
                if (id && strcmp(id, tcid) == 0) {
                    const TriPiJson *fn = tripi_json_get(tc, "function");
                    if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = tc;
                    const char *fn_name = tripi_json_get_str(fn, "name", NULL);
                    if (fn_name && fn_name[0]) found = fn_name;
                }
            }
        }
        if (found) return found;
        return tcid;
    }
    return "tool";
}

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
) {
    if (out_len) *out_len = 0;
    if (!jmsgs || jmsgs->type != TRIPI_JSON_ARRAY || jmsgs->v.arr.len == 0) return NULL;
    int strength = glimmer_effort_to_strength(reasoning_effort);
    if (strength < 0) return NULL;

    size_t total_msgs = jmsgs->v.arr.len;
    size_t limit = (max_msgs > 0 && max_msgs < total_msgs) ? max_msgs : total_msgs;
    size_t order_n = 0;
    size_t *order = tripi_tools_message_order(jmsgs, limit, &order_n);
    if (!order) return NULL;

    bool include_tools = (jtools && jtools->type == TRIPI_JSON_ARRAY && jtools->v.arr.len > 0 &&
                          !tool_choice_is_none(jtool_choice));
    const char *forced_name = include_tools ? tool_choice_forced_name(jtool_choice) : NULL;
    if (forced_name) {
        bool any = false;
        for (size_t i = 0; i < jtools->v.arr.len; i++) {
            if (tool_matches_filter(jtools->v.arr.items[i], forced_name)) { any = true; break; }
        }
        if (!any) forced_name = NULL;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 2048u);
    if (!jb.buf) { free(order); return NULL; }

    /* Extract optional leading system/developer instructions */
    const TriPiJson *m0 = jmsgs->v.arr.items[order[0]];
    const char *m0_role = (m0 && m0->type == TRIPI_JSON_OBJECT) ? tripi_json_get_str(m0, "role", "user") : "user";
    bool has_lead_sys = is_system_role(m0_role);
    TriPiJsonBuf instr;
    tripi_jb_init(&instr, 256u);
    if (has_lead_sys && instr.buf) {
        TriPiJsonBuf raw_sys;
        tripi_jb_init(&raw_sys, 256u);
        if (raw_sys.buf) {
            glimmer_render_content(tripi_json_get(m0, "content"), &raw_sys);
            glimmer_rewrite_effort_phrases(raw_sys.buf, raw_sys.len, &instr);
            tripi_jb_free(&raw_sys);
        }
    }

    /* BOS + System block */
    tripi_jb_puts(&jb,
        "<|begin_of_text|><|start|>system<|message|>"
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.");
    if (current_date && current_date[0]) {
        tripi_jb_puts(&jb, "\n\nCurrent date: ");
        tripi_jb_puts(&jb, current_date);
        tripi_jb_putc(&jb, '.');
    }
    if (instr.buf && instr.len > 0) {
        tripi_jb_puts(&jb, "\n\n");
        tripi_jb_raw(&jb, instr.buf, instr.len);
    }
    if (include_tools) {
        tripi_jb_puts(&jb, "\n\n");
        glimmer_render_tool_defs(&jb, jtools, forced_name, tool_choice_is_required(jtool_choice));
    }
    if (jresponse_format && jresponse_format->type == TRIPI_JSON_OBJECT) {
        const char *rft = tripi_json_get_str(jresponse_format, "type", "");
        if (strcmp(rft, "json_schema") == 0) {
            const TriPiJson *js = tripi_json_get(jresponse_format, "json_schema");
            const TriPiJson *schema = (js && js->type == TRIPI_JSON_OBJECT) ? tripi_json_get(js, "schema") : NULL;
            if (schema && schema->type == TRIPI_JSON_OBJECT) {
                tripi_jb_puts(&jb,
                    "\n\nIn your final response to the user's latest message the output must adhere to the "
                    "following json schema: ");
                glimmer_esc_json_node(&jb, schema);
            }
        }
    }
    if (!contains_ci(instr.buf ? instr.buf : "", instr.len, "reasoning strength:")) {
        tripi_jb_printf(&jb, "\n\nReasoning strength: %d.", strength);
    }
    tripi_jb_free(&instr);
    tripi_jb_puts(&jb, "\n\n");
    glimmer_render_valid_recipients(&jb, jtools, forced_name, include_tools);
    tripi_jb_puts(&jb, "<|eot|>");

    /* Remaining messages */
    size_t start_oi = has_lead_sys ? 1u : 0u;
    for (size_t oi = start_oi; oi < order_n; oi++) {
        const TriPiJson *m = jmsgs->v.arr.items[order[oi]];
        if (!m || m->type != TRIPI_JSON_OBJECT) continue;
        const char *role = tripi_json_get_str(m, "role", "user");
        const char *next_role = NULL;
        if (oi + 1u < order_n) {
            const TriPiJson *nm = jmsgs->v.arr.items[order[oi + 1u]];
            if (nm && nm->type == TRIPI_JSON_OBJECT) next_role = tripi_json_get_str(nm, "role", "");
        }
        const char *end_tok = (next_role && strcmp(next_role, role) == 0) ? "<|eom|>" : "<|eot|>";

        if (is_system_role(role)) {
            tripi_jb_puts(&jb, "<|start|>");
            tripi_jb_puts(&jb, role);
            tripi_jb_puts(&jb, "<|message|>");
            glimmer_render_content(tripi_json_get(m, "content"), &jb);
            tripi_jb_puts(&jb, "<|eot|>");
        } else if (strcmp(role, "user") == 0) {
            tripi_jb_puts(&jb, "<|start|>user<|message|>");
            const TriPiJson *jrt = tripi_json_get(m, "render_timestamp");
            const char *ts = tripi_json_get_str(m, "timestamp", NULL);
            if (jrt && jrt->type == TRIPI_JSON_BOOL && jrt->v.b && ts && ts[0]) {
                tripi_jb_putc(&jb, '[');
                glimmer_esc_header(&jb, ts, strlen(ts));
                tripi_jb_puts(&jb, "] ");
            }
            glimmer_render_content(tripi_json_get(m, "content"), &jb);
            tripi_jb_puts(&jb, "<|eot|>");
        } else if (strcmp(role, "tool") == 0) {
            const char *tname = glimmer_resolve_tool_name(jmsgs, m);
            tripi_jb_puts(&jb, "<|start|>tool ");
            glimmer_esc_header(&jb, tname, strlen(tname));
            tripi_jb_puts(&jb, "<|message|><tool_output name=\"");
            glimmer_esc_attr(&jb, tname, strlen(tname));
            tripi_jb_puts(&jb, "\">\n");
            glimmer_render_content(tripi_json_get(m, "content"), &jb);
            tripi_jb_puts(&jb, "\n</tool_output><|eot|>");
        } else if (strcmp(role, "assistant") == 0) {
            const char *reas = tripi_json_get_str(m, "reasoning_content", NULL);
            if (!reas || !reas[0]) reas = tripi_json_get_str(m, "reasoning", NULL);
            if (reas && reas[0]) {
                tripi_jb_puts(&jb, "<|start|>assistant to=self<|message|>");
                glimmer_esc(&jb, reas, strlen(reas));
                tripi_jb_puts(&jb, "<|eom|>");
            }

            TriPiJsonBuf body;
            tripi_jb_init(&body, 128u);
            if (body.buf) glimmer_render_content(tripi_json_get(m, "content"), &body);

            const TriPiJson *jtcs = tripi_json_get(m, "tool_calls");
            if (jtcs && jtcs->type == TRIPI_JSON_ARRAY && jtcs->v.arr.len > 0) {
                if (body.buf && body.len > 0) {
                    tripi_jb_puts(&jb, "<|start|>assistant to=commentary<|message|>");
                    tripi_jb_raw(&jb, body.buf, body.len);
                    tripi_jb_puts(&jb, "<|eom|>");
                }
                for (size_t ti = 0; ti < jtcs->v.arr.len; ti++) {
                    const TriPiJson *tc = jtcs->v.arr.items[ti];
                    if (!tc || tc->type != TRIPI_JSON_OBJECT) continue;
                    const TriPiJson *fn = tripi_json_get(tc, "function");
                    if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = tc;
                    const char *fname = tripi_json_get_str(fn, "name", "");
                    tripi_jb_puts(&jb, "<|start|>assistant to=");
                    glimmer_esc_header(&jb, fname, strlen(fname));
                    tripi_jb_puts(&jb, "<|message|>");
                    glimmer_render_atem_tc(tc, &jb);
                    tripi_jb_puts(&jb, (ti + 1u == jtcs->v.arr.len) ? end_tok : "<|eom|>");
                }
            } else if ((body.buf && body.len > 0) || !(reas && reas[0])) {
                const char *recip = tripi_json_get_str(m, "recipient", NULL);
                if (!recip || !recip[0]) recip = "user";
                bool end_turn = false;
                if (strcmp(recip, "user") == 0) {
                    end_turn = true;
                } else if (strcmp(recip, "self") == 0 || strcmp(recip, "commentary") == 0) {
                    end_turn = false;
                } else {
                    const TriPiJson *jet = tripi_json_get(m, "end_turn");
                    if (jet && jet->type == TRIPI_JSON_BOOL) end_turn = jet->v.b;
                }
                tripi_jb_puts(&jb, "<|start|>assistant to=");
                glimmer_esc_header(&jb, recip, strlen(recip));
                tripi_jb_puts(&jb, "<|message|>");
                if (body.buf && body.len > 0) tripi_jb_raw(&jb, body.buf, body.len);
                tripi_jb_puts(&jb, end_turn ? "<|eot|>" : "<|eom|>");
            }
            tripi_jb_free(&body);
        }
    }

    if (add_generation_prompt) {
        tripi_jb_puts(&jb, "<|start|>assistant");
    }

    free(order);
    if (!jb.buf) return NULL;
    if (out_len) *out_len = jb.len;
    return jb.buf;
}

static bool route_arch_glimmer(const char *a) {
    return a && (strcmp(a, "muse-glimmer") == 0 || strcmp(a, "muse_glimmer") == 0);
}

static bool route_arch_qwen35(const char *a) {
    return a && (strcmp(a, "qwen35") == 0 || strcmp(a, "qwen35moe") == 0 ||
                 strcmp(a, "qwen3") == 0 || strcmp(a, "qwen3moe") == 0 ||
                 strcmp(a, "quokka") == 0 || strcmp(a, "nanbeige") == 0 ||
                 strcmp(a, "nemotron_h_moe") == 0 || strcmp(a, "nemotron_h") == 0);
}

int tripi_tools_route(
    const char *arch,
    const char *template_override,
    const TriPiJson *chat_template_kwargs,
    bool request_enable_thinking,
    bool enable_thinking_explicit,
    const char *reasoning_effort,
    TriPiToolRoute *out
) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->format = TRIPI_TOOL_FMT_JSON;

    const char *tid = (template_override && template_override[0]) ? template_override : NULL;
    bool glimmer = (tid && (strcmp(tid, "muse-glimmer") == 0 || strcmp(tid, "muse_glimmer") == 0 ||
                            strcmp(tid, "glimmer") == 0)) ||
                   (!tid && route_arch_glimmer(arch));

    if (glimmer) {
        const char *fmt = NULL;
        const char *effort_kw = NULL;
        if (chat_template_kwargs && chat_template_kwargs->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *jf = tripi_json_get(chat_template_kwargs, "tool_call_format");
            if (jf) {
                if (jf->type != TRIPI_JSON_STRING || !jf->v.str.s) { out->err = 2; return 0; }
                fmt = jf->v.str.s;
                if (strcmp(fmt, "atem") != 0 && strcmp(fmt, "xml") != 0) { out->err = 2; return 0; }
            }
            const TriPiJson *je = tripi_json_get(chat_template_kwargs, "reasoning_effort");
            if (je) {
                if (je->type != TRIPI_JSON_STRING || !je->v.str.s ||
                    glimmer_effort_to_strength(je->v.str.s) < 0) {
                    out->err = 2;
                    return 0;
                }
                effort_kw = je->v.str.s;
            }
            const TriPiJson *js = tripi_json_get(chat_template_kwargs, "reasoning_strength");
            if (js) {
                if (js->type != TRIPI_JSON_STRING || !js->v.str.s ||
                    glimmer_effort_to_strength(js->v.str.s) < 0) {
                    out->err = 2;
                    return 0;
                }
                if (effort_kw && strcmp(effort_kw, js->v.str.s) != 0) { out->err = 1; return 0; }
                effort_kw = js->v.str.s;
            }
        }
        if (reasoning_effort && reasoning_effort[0]) {
            if (glimmer_effort_to_strength(reasoning_effort) < 0) { out->err = 2; return 0; }
            if (effort_kw && strcmp(effort_kw, reasoning_effort) != 0) { out->err = 1; return 0; }
            effort_kw = reasoning_effort;
        }
        const char *resolved = effort_kw
            ? effort_kw
            : ((enable_thinking_explicit && !request_enable_thinking) ? "low" : "xhigh");
        out->shell = TRIPI_TOOL_SHELL_GLIMMER;
        out->format = TRIPI_TOOL_FMT_ATEM;
        snprintf(out->effort, sizeof(out->effort), "%s", resolved);
        out->enable_thinking = true;
        return 0;
    }

    const char *fmt = NULL;
    const char *effort_kw = NULL;
    if (chat_template_kwargs && chat_template_kwargs->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *jf = tripi_json_get(chat_template_kwargs, "tool_call_format");
        if (jf) {
            if (jf->type != TRIPI_JSON_STRING || !jf->v.str.s) { out->err = 2; return 0; }
            fmt = jf->v.str.s;
            if (strcmp(fmt, "json") != 0 && strcmp(fmt, "xml") != 0) { out->err = 2; return 0; }
        }
        const TriPiJson *je = tripi_json_get(chat_template_kwargs, "reasoning_effort");
        if (je) {
            if (je->type != TRIPI_JSON_STRING || !je->v.str.s) { out->err = 2; return 0; }
            effort_kw = je->v.str.s;
            if (strcmp(effort_kw, "off") != 0 && strcmp(effort_kw, "low") != 0 &&
                strcmp(effort_kw, "high") != 0 && strcmp(effort_kw, "xhigh") != 0) {
                out->err = 2;
                return 0;
            }
        }
    }

    if (reasoning_effort && reasoning_effort[0]) {
        if (strcmp(reasoning_effort, "off") != 0 && strcmp(reasoning_effort, "low") != 0 &&
            strcmp(reasoning_effort, "high") != 0 && strcmp(reasoning_effort, "xhigh") != 0) {
            out->err = 2;
            return 0;
        }
        if (effort_kw && strcmp(effort_kw, reasoning_effort) != 0) {
            out->err = 1;
            return 0;
        }
        effort_kw = reasoning_effort;
    }

    if (enable_thinking_explicit && effort_kw) {
        bool effort_off = strcmp(effort_kw, "off") == 0;
        if (request_enable_thinking && effort_off) { out->err = 1; return 0; }
        if (!request_enable_thinking && !effort_off) { out->err = 1; return 0; }
    }

    const char *resolved_effort = effort_kw
        ? effort_kw
        : (request_enable_thinking ? "high" : "off");
    snprintf(out->effort, sizeof(out->effort), "%s", resolved_effort);
    out->enable_thinking = strcmp(resolved_effort, "off") != 0;

    bool qwen35 = (tid && strcmp(tid, "qwen35") == 0) || (!tid && route_arch_qwen35(arch));
    bool qwen4  = (tid && strcmp(tid, "qwen4") == 0) || (!tid && arch && strcmp(arch, "qwen4exp") == 0);

    if (!fmt) {
        if (qwen35) {
            out->shell = TRIPI_TOOL_SHELL_QWEN35;
            out->format = TRIPI_TOOL_FMT_XML;
        } else if (qwen4) {
            out->shell = TRIPI_TOOL_SHELL_QWEN4;
            out->format = TRIPI_TOOL_FMT_JSON;
        } else {
            out->shell = TRIPI_TOOL_SHELL_LEGACY;
        }
        return 0;
    }
    if (strcmp(fmt, "json") == 0) {
        if (qwen35) { out->err = 2; return 0; }
        if (qwen4) {
            out->shell = TRIPI_TOOL_SHELL_QWEN4;
            out->format = TRIPI_TOOL_FMT_JSON;
        } else {
            out->shell = TRIPI_TOOL_SHELL_CHATML;
            out->format = TRIPI_TOOL_FMT_JSON;
        }
        return 0;
    }
    /* fmt == "xml" */
    if (qwen4) {
        out->shell = TRIPI_TOOL_SHELL_QWEN4;
        out->format = TRIPI_TOOL_FMT_XML;
    } else {
        out->shell = TRIPI_TOOL_SHELL_QWEN35;
        out->format = TRIPI_TOOL_FMT_XML;
    }
    return 0;
}

/* ============================================================================
 * Schema-Aware Parameter Typing & Single <tool_call> Block Parser
 * ============================================================================ */
static const char *lookup_param_schema_type(const TriPiJson *jtools, const char *fn_name, const char *param_name) {
    if (!jtools || jtools->type != TRIPI_JSON_ARRAY || !fn_name || !param_name) return NULL;
    for (size_t i = 0; i < jtools->v.arr.len; i++) {
        const TriPiJson *t = jtools->v.arr.items[i];
        if (!t || t->type != TRIPI_JSON_OBJECT) continue;
        const TriPiJson *fn = tripi_json_get(t, "function");
        if (!fn || fn->type != TRIPI_JSON_OBJECT) fn = t;
        const char *name = tripi_json_get_str(fn, "name", NULL);
        if (!name || strcmp(name, fn_name) != 0) continue;
        const TriPiJson *params = tripi_json_get(fn, "parameters");
        if (!params || params->type != TRIPI_JSON_OBJECT) return NULL;
        const TriPiJson *props = tripi_json_get(params, "properties");
        if (!props || props->type != TRIPI_JSON_OBJECT) return NULL;
        const TriPiJson *prop = tripi_json_get(props, param_name);
        if (!prop || prop->type != TRIPI_JSON_OBJECT) return NULL;
        const char *ptype = tripi_json_get_str(prop, "type", NULL);
        return ptype;
    }
    return NULL;
}

static void emit_param_json_value(TriPiJsonBuf *jb, const char *val, size_t vlen, const char *schema_type) {
    if (schema_type && strcmp(schema_type, "string") == 0) {
        tripi_jb_str(jb, val, vlen);
        return;
    }

    const char *ts = NULL;
    size_t tl = 0;
    trim_span(val, vlen, &ts, &tl);

    if (schema_type && strcmp(schema_type, "boolean") == 0) {
        if ((tl == 4u && (memcmp(ts, "true", 4u) == 0 || memcmp(ts, "True", 4u) == 0))) {
            tripi_jb_raw(jb, "true", 4u);
            return;
        }
        if ((tl == 5u && (memcmp(ts, "false", 5u) == 0 || memcmp(ts, "False", 5u) == 0))) {
            tripi_jb_raw(jb, "false", 5u);
            return;
        }
        tripi_jb_str(jb, val, vlen);
        return;
    }

    if (schema_type && (strcmp(schema_type, "integer") == 0 || strcmp(schema_type, "number") == 0)) {
        if (tl > 0) {
            TriPiJson *jn = tripi_json_parse(ts, tl);
            if (jn && jn->type == TRIPI_JSON_NUMBER) {
                tripi_jb_json(jb, jn);
                tripi_json_free(jn);
                return;
            }
            tripi_json_free(jn);
        }
        tripi_jb_str(jb, val, vlen);
        return;
    }

    if (schema_type && (strcmp(schema_type, "object") == 0 || strcmp(schema_type, "array") == 0)) {
        if (tl > 0) {
            TriPiJson *jo = tripi_json_parse(ts, tl);
            if (jo && ((strcmp(schema_type, "object") == 0 && jo->type == TRIPI_JSON_OBJECT) ||
                       (strcmp(schema_type, "array") == 0 && jo->type == TRIPI_JSON_ARRAY))) {
                tripi_jb_json(jb, jo);
                tripi_json_free(jo);
                return;
            }
            tripi_json_free(jo);
        }
        tripi_jb_str(jb, val, vlen);
        return;
    }

    /* No explicit schema type: infer JSON object/array/boolean/null/number safely, else string */
    if (tl > 0) {
        if (tl == 4u && memcmp(ts, "True", 4u) == 0) { tripi_jb_raw(jb, "true", 4u); return; }
        if (tl == 5u && memcmp(ts, "False", 5u) == 0) { tripi_jb_raw(jb, "false", 5u); return; }
        char c0 = ts[0];
        if (c0 == '{' || c0 == '[' || c0 == 't' || c0 == 'f' || c0 == 'n' ||
            c0 == '-' || isdigit((unsigned char)c0)) {
            TriPiJson *jp = tripi_json_parse(ts, tl);
            if (jp && jp->type != TRIPI_JSON_STRING) {
                tripi_jb_json(jb, jp);
                tripi_json_free(jp);
                return;
            }
            tripi_json_free(jp);
        }
    }
    tripi_jb_str(jb, val, vlen);
}

/* Parse interior of one <tool_call>...</tool_call> block.
 * Returns 0 on success (caller frees *out_name and *out_args), -1 if malformed.
 */
static int parse_single_tool_call_inner(
    const char *inner,
    size_t inner_len,
    const TriPiJson *jtools,
    char **out_name,
    char **out_args
) {
    *out_name = NULL;
    *out_args = NULL;

    const char *fn_open = mem_find(inner, inner_len, "<function=", 10u);
    if (!fn_open) return -1;
    const char *name_s = fn_open + 10u;
    const char *inner_end = inner + inner_len;
    const char *fn_gt = mem_find(name_s, (size_t)(inner_end - name_s), ">", 1u);
    if (!fn_gt) return -1;

    const char *tn_s = NULL;
    size_t tn_len = 0;
    trim_span(name_s, (size_t)(fn_gt - name_s), &tn_s, &tn_len);
    if (tn_len == 0) return -1;

    char *fname = dup_span(tn_s, tn_len);
    if (!fname) return -1;

    const char *body_s = fn_gt + 1u;
    const char *fn_close = mem_rfind(body_s, (size_t)(inner_end - body_s), "</function>", 11u);
    const char *body_e = fn_close ? fn_close : inner_end;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) { free(fname); return -1; }
    tripi_jb_putc(&jb, '{');

    int n_params = 0;
    const char *cur = body_s;
    while (cur < body_e) {
        const char *p_open = mem_find(cur, (size_t)(body_e - cur), "<parameter=", 11u);
        if (!p_open) break;
        const char *pk_s = p_open + 11u;
        const char *p_gt = mem_find(pk_s, (size_t)(body_e - pk_s), ">", 1u);
        if (!p_gt) break;

        const char *tk_s = NULL;
        size_t tk_len = 0;
        trim_span(pk_s, (size_t)(p_gt - pk_s), &tk_s, &tk_len);

        const char *val_s = p_gt + 1u;
        const char *p_close = mem_find(val_s, (size_t)(body_e - val_s), "</parameter>", 12u);
        if (!p_close) break;

        const char *val_e = p_close;
        /* Strip exactly ONE leading newline and ONE trailing newline (preserves multiline indentation) */
        if (val_s < val_e && val_s[0] == '\r') val_s++;
        if (val_s < val_e && val_s[0] == '\n') val_s++;
        if (val_e > val_s && val_e[-1] == '\n') val_e--;
        if (val_e > val_s && val_e[-1] == '\r') val_e--;

        if (tk_len > 0) {
            char *pkey = dup_span(tk_s, tk_len);
            if (pkey) {
                if (n_params > 0) tripi_jb_putc(&jb, ',');
                tripi_jb_str(&jb, pkey, tk_len);
                tripi_jb_putc(&jb, ':');
                const char *stype = lookup_param_schema_type(jtools, fname, pkey);
                emit_param_json_value(&jb, val_s, (size_t)(val_e - val_s), stype);
                n_params++;
                free(pkey);
            }
        }
        cur = p_close + 12u;
    }

    tripi_jb_putc(&jb, '}');
    if (!jb.buf) { free(fname); return -1; }
    *out_name = fname;
    *out_args = jb.buf;
    return 0;
}
/* ============================================================================
 * Non-Streaming Full Output Parser
 * ============================================================================ */
void tripi_tool_parse_result_free(TriPiToolParseResult *res) {
    if (!res) return;
    free(res->reasoning_content);
    free(res->content);
    for (int i = 0; i < res->n_calls; i++) {
        free(res->calls[i].id);
        free(res->calls[i].name);
        free(res->calls[i].arguments);
    }
    free(res->calls);
    memset(res, 0, sizeof(*res));
}

/* JSON tool body: {"name":"...","arguments": <object|array|json-string>}.
 * Also accepts {"function":{"name","arguments"}} when the top-level name is absent.
 * arguments missing, null, or "" becomes "{}". A string that parses as an object
 * or array is unwrapped so OpenAI function.arguments is that JSON text, not a
 * JSON string of JSON. Any other arguments value is re-serialized with tripi_jb_json.
 */
static int parse_json_tool_call_inner(const char *inner, size_t inner_len,
                                      char **out_name, char **out_args) {
    *out_name = NULL;
    *out_args = NULL;
    const char *s = NULL;
    size_t n = 0;
    trim_span(inner, inner_len, &s, &n);
    if (n == 0 || s[0] != '{') return -1;

    TriPiJson *j = tripi_json_parse(s, n);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        return -1;
    }

    const char *name = tripi_json_get_str(j, "name", NULL);
    const TriPiJson *jargs = tripi_json_get(j, "arguments");
    if (!name || !name[0]) {
        const TriPiJson *fn = tripi_json_get(j, "function");
        if (fn && fn->type == TRIPI_JSON_OBJECT) {
            name = tripi_json_get_str(fn, "name", NULL);
            jargs = tripi_json_get(fn, "arguments");
        }
    }
    if (!name || !name[0]) {
        tripi_json_free(j);
        return -1;
    }

    char *fname = strdup(name);
    if (!fname) {
        tripi_json_free(j);
        return -1;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 64u);
    if (!jb.buf) {
        free(fname);
        tripi_json_free(j);
        return -1;
    }

    if (!jargs || jargs->type == TRIPI_JSON_NULL) {
        tripi_jb_puts(&jb, "{}");
    } else if (jargs->type == TRIPI_JSON_STRING) {
        const char *as = NULL;
        size_t al = 0;
        trim_span(jargs->v.str.s ? jargs->v.str.s : "", jargs->v.str.len, &as, &al);
        TriPiJson *innerj = (al > 0) ? tripi_json_parse(as, al) : NULL;
        if (innerj && (innerj->type == TRIPI_JSON_OBJECT || innerj->type == TRIPI_JSON_ARRAY)) {
            tripi_jb_json(&jb, innerj);
        } else if (al == 0) {
            tripi_jb_puts(&jb, "{}");
        } else {
            tripi_jb_raw(&jb, as, al);
        }
        tripi_json_free(innerj);
    } else {
        tripi_jb_json(&jb, jargs);
    }
    tripi_json_free(j);
    if (!jb.buf) {
        free(fname);
        return -1;
    }
    *out_name = fname;
    *out_args = jb.buf;
    return 0;
}

/* ============================================================================
 * ATEM XML Tool-Call Parser (<atem:function_calls> / <atem:invoke> / <atem:parameter>)
 * ============================================================================ */
static char *xml_unescape_dup(const char *s, size_t len) {
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    size_t w = 0, i = 0;
    while (i < len) {
        if (s[i] == '&') {
            if (i + 5u <= len && memcmp(s + i, "&amp;", 5u) == 0)       { out[w++] = '&';  i += 5u; continue; }
            if (i + 6u <= len && memcmp(s + i, "&quot;", 6u) == 0)      { out[w++] = '"';  i += 6u; continue; }
            if (i + 5u <= len && memcmp(s + i, "&#39;", 5u) == 0)       { out[w++] = '\''; i += 5u; continue; }
            if (i + 6u <= len && memcmp(s + i, "&apos;", 6u) == 0)      { out[w++] = '\''; i += 6u; continue; }
            if (i + 4u <= len && memcmp(s + i, "&lt;", 4u) == 0)        { out[w++] = '<';  i += 4u; continue; }
            if (i + 4u <= len && memcmp(s + i, "&gt;", 4u) == 0)        { out[w++] = '>';  i += 4u; continue; }
        }
        out[w++] = s[i++];
    }
    out[w] = '\0';
    return out;
}

/* Extract name="..." or name='...' attribute from an opening ATEM tag header. */
static int atem_parse_name_attr(const char *hdr, size_t hdr_len, char **out_name) {
    *out_name = NULL;
    const char *cur = hdr;
    const char *end = hdr + hdr_len;
    while (cur < end) {
        const char *np = mem_find(cur, (size_t)(end - cur), "name=", 5u);
        if (!np) return -1;
        if (np > hdr && !is_ascii_ws(np[-1])) {
            cur = np + 5u;
            continue;
        }
        const char *vs = np + 5u;
        if (vs >= end || (*vs != '"' && *vs != '\'')) {
            cur = vs;
            continue;
        }
        char q = *vs++;
        const char *ve = (const char *)memchr(vs, q, (size_t)(end - vs));
        if (!ve) return -1;
        if (ve == vs) return -1;
        *out_name = xml_unescape_dup(vs, (size_t)(ve - vs));
        return *out_name ? 0 : -1;
    }
    return -1;
}

/* Parse a single <atem:invoke name="...">...</atem:invoke> block. */
static int parse_single_atem_invoke(
    const char *inv,
    size_t inv_len,
    const TriPiJson *jtools,
    char **out_name,
    char **out_args
) {
    *out_name = NULL;
    *out_args = NULL;

    const char *inv_open = mem_find(inv, inv_len, "<atem:invoke", 12u);
    if (!inv_open) return -1;
    const char *inv_end = inv + inv_len;
    const char *hdr_s = inv_open + 12u;
    const char *hdr_gt = (const char *)memchr(hdr_s, '>', (size_t)(inv_end - hdr_s));
    if (!hdr_gt) return -1;

    char *fname = NULL;
    if (atem_parse_name_attr(hdr_s, (size_t)(hdr_gt - hdr_s), &fname) != 0) return -1;

    const char *body_s = hdr_gt + 1u;
    const char *inv_close = mem_rfind(body_s, (size_t)(inv_end - body_s), "</atem:invoke>", 14u);
    const char *body_e = inv_close ? inv_close : inv_end;

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    if (!jb.buf) { free(fname); return -1; }
    tripi_jb_putc(&jb, '{');

    int n_params = 0;
    const char *cur = body_s;
    while (cur < body_e) {
        const char *p_open = mem_find(cur, (size_t)(body_e - cur), "<atem:parameter", 15u);
        if (!p_open) break;
        const char *ph_s = p_open + 15u;
        const char *p_gt = (const char *)memchr(ph_s, '>', (size_t)(body_e - ph_s));
        if (!p_gt) break;

        char *pkey = NULL;
        int pk_rc = atem_parse_name_attr(ph_s, (size_t)(p_gt - ph_s), &pkey);
        const char *val_s = p_gt + 1u;
        const char *p_close = mem_find(val_s, (size_t)(body_e - val_s), "</atem:parameter>", 17u);
        if (!p_close) { free(pkey); break; }

        if (pk_rc == 0 && pkey && pkey[0]) {
            if (n_params > 0) tripi_jb_putc(&jb, ',');
            tripi_jb_str(&jb, pkey, strlen(pkey));
            tripi_jb_putc(&jb, ':');
            const char *stype = lookup_param_schema_type(jtools, fname, pkey);
            /* ATEM preserves exact whitespace for string values (no newline stripping). */
            emit_param_json_value(&jb, val_s, (size_t)(p_close - val_s), stype);
            n_params++;
        }
        free(pkey);
        cur = p_close + 17u;
    }

    tripi_jb_putc(&jb, '}');
    if (!jb.buf) { free(fname); return -1; }
    *out_name = fname;
    *out_args = jb.buf;
    return 0;
}

static int append_parsed_call(
    TriPiToolParseResult *out,
    int *cap,
    uint64_t req_seq,
    char *fname,
    char *fargs
) {
    if (out->n_calls >= *cap) {
        int ncap = *cap ? (*cap * 2) : 4;
        TriPiParsedToolCall *nc = (TriPiParsedToolCall *)realloc(
            out->calls, (size_t)ncap * sizeof(TriPiParsedToolCall));
        if (!nc) {
            free(fname);
            free(fargs);
            return -1;
        }
        out->calls = nc;
        *cap = ncap;
    }
    char idbuf[64];
    snprintf(idbuf, sizeof(idbuf), "call_%llu_%d", (unsigned long long)req_seq, out->n_calls);
    out->calls[out->n_calls].id        = strdup(idbuf);
    out->calls[out->n_calls].name      = fname;
    out->calls[out->n_calls].arguments = fargs;
    out->n_calls++;
    return 0;
}

/* Parse all <atem:invoke>...</atem:invoke> blocks inside <atem:function_calls>...</atem:function_calls>.
 * Returns number of valid invokes seen (>0), 0 if malformed/none, or -1 on OOM.
 */
static int parse_atem_block_calls(
    const char *inner,
    size_t inner_len,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    TriPiToolParseResult *out,
    int *cap
) {
    int found = 0;
    const char *cur = inner;
    const char *end = inner + inner_len;
    while (cur < end) {
        const char *inv_open = mem_find(cur, (size_t)(end - cur), "<atem:invoke", 12u);
        if (!inv_open) break;
        const char *inv_close = mem_find(inv_open + 12u, (size_t)(end - (inv_open + 12u)), "</atem:invoke>", 14u);
        if (!inv_close) break;
        const char *inv_end = inv_close + 14u;
        char *fname = NULL, *fargs = NULL;
        if (parse_single_atem_invoke(inv_open, (size_t)(inv_end - inv_open), jtools, &fname, &fargs) == 0) {
            found++;
            if (max_calls <= 0 || out->n_calls < max_calls) {
                if (append_parsed_call(out, cap, req_seq, fname, fargs) != 0) return -1;
            } else {
                free(fname);
                free(fargs);
            }
        }
        cur = inv_end;
    }
    return found;
}

static bool parser_mode_allows_xml(TriPiToolParserMode mode) {
    return mode == TRIPI_TOOL_PARSER_AUTO ||
           mode == TRIPI_TOOL_PARSER_QWEN35_XML ||
           mode == TRIPI_TOOL_PARSER_QWEN4_XML;
}

static bool parser_mode_allows_json(TriPiToolParserMode mode) {
    return mode == TRIPI_TOOL_PARSER_AUTO ||
           mode == TRIPI_TOOL_PARSER_QWEN4_JSON ||
           mode == TRIPI_TOOL_PARSER_CHATML_JSON;
}

static bool parser_mode_allows_tc_tag(TriPiToolParserMode mode) {
    return parser_mode_allows_xml(mode) || parser_mode_allows_json(mode);
}

static bool parser_mode_allows_atem(TriPiToolParserMode mode) {
    return mode == TRIPI_TOOL_PARSER_AUTO ||
           mode == TRIPI_TOOL_PARSER_GLIMMER_ATEM;
}

static bool parser_mode_allows_glimmer_env(TriPiToolParserMode mode) {
    return mode == TRIPI_TOOL_PARSER_AUTO ||
           mode == TRIPI_TOOL_PARSER_GLIMMER_ATEM ||
           mode == TRIPI_TOOL_PARSER_NONE;
}

int tripi_tool_parser_mode_parse(const char *s, TriPiToolParserMode *out) {
    if (!s || !s[0] || !out) return -1;
    if (strcmp(s, "auto") == 0)         { *out = TRIPI_TOOL_PARSER_AUTO;         return 0; }
    if (strcmp(s, "qwen35_xml") == 0)   { *out = TRIPI_TOOL_PARSER_QWEN35_XML;   return 0; }
    if (strcmp(s, "qwen4_json") == 0)   { *out = TRIPI_TOOL_PARSER_QWEN4_JSON;   return 0; }
    if (strcmp(s, "qwen4_xml") == 0)    { *out = TRIPI_TOOL_PARSER_QWEN4_XML;    return 0; }
    if (strcmp(s, "chatml_json") == 0)  { *out = TRIPI_TOOL_PARSER_CHATML_JSON;  return 0; }
    if (strcmp(s, "glimmer_atem") == 0) { *out = TRIPI_TOOL_PARSER_GLIMMER_ATEM; return 0; }
    if (strcmp(s, "none") == 0)         { *out = TRIPI_TOOL_PARSER_NONE;         return 0; }
    return -1;
}

const char *tripi_tool_parser_mode_name(TriPiToolParserMode mode) {
    switch (mode) {
        case TRIPI_TOOL_PARSER_AUTO:         return "auto";
        case TRIPI_TOOL_PARSER_QWEN35_XML:   return "qwen35_xml";
        case TRIPI_TOOL_PARSER_QWEN4_JSON:   return "qwen4_json";
        case TRIPI_TOOL_PARSER_QWEN4_XML:    return "qwen4_xml";
        case TRIPI_TOOL_PARSER_CHATML_JSON:  return "chatml_json";
        case TRIPI_TOOL_PARSER_GLIMMER_ATEM: return "glimmer_atem";
        case TRIPI_TOOL_PARSER_NONE:         return "none";
        default:                             return "unknown";
    }
}

static int parse_body_tools_and_text(
    const char *cur,
    const char *end,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    TriPiToolParserMode mode,
    TriPiToolParseResult *out,
    int *cap,
    TriPiJsonBuf *cbuf
) {
    bool allow_tc   = parser_mode_allows_tc_tag(mode);
    bool allow_xml  = parser_mode_allows_xml(mode);
    bool allow_json = parser_mode_allows_json(mode);
    bool allow_atem = parser_mode_allows_atem(mode);

    if (!allow_tc && !allow_atem) {
        if (end > cur) tripi_jb_raw(cbuf, cur, (size_t)(end - cur));
        return 0;
    }

    while (cur < end) {
        const char *tc_open   = allow_tc   ? mem_find(cur, (size_t)(end - cur), "<tool_call>", 11u) : NULL;
        const char *atem_open = allow_atem ? mem_find(cur, (size_t)(end - cur), "<atem:function_calls>", 21u) : NULL;
        if (!tc_open && !atem_open) {
            tripi_jb_raw(cbuf, cur, (size_t)(end - cur));
            break;
        }
        bool is_atem = (atem_open && (!tc_open || atem_open < tc_open));
        if (is_atem) {
            if (atem_open > cur) tripi_jb_raw(cbuf, cur, (size_t)(atem_open - cur));
            const char *inner_s = atem_open + 21u;
            const char *atem_close = mem_find(inner_s, (size_t)(end - inner_s), "</atem:function_calls>", 22u);
            if (!atem_close) {
                tripi_jb_raw(cbuf, atem_open, (size_t)(end - atem_open));
                break;
            }
            int rc = parse_atem_block_calls(inner_s, (size_t)(atem_close - inner_s),
                                            jtools, req_seq, max_calls, out, cap);
            if (rc < 0) return -1;
            if (rc == 0) {
                tripi_jb_raw(cbuf, atem_open, (size_t)((atem_close + 22u) - atem_open));
            }
            cur = atem_close + 22u;
        } else {
            if (tc_open > cur) tripi_jb_raw(cbuf, cur, (size_t)(tc_open - cur));
            const char *inner_s = tc_open + 11u;
            const char *tc_close = mem_find(inner_s, (size_t)(end - inner_s), "</tool_call>", 12u);
            if (!tc_close) {
                tripi_jb_raw(cbuf, tc_open, (size_t)(end - tc_open));
                break;
            }
            if (max_calls <= 0 || out->n_calls < max_calls) {
                char *fname = NULL, *fargs = NULL;
                const char *tscan = NULL;
                size_t tlen = 0;
                trim_span(inner_s, (size_t)(tc_close - inner_s), &tscan, &tlen);
                int parsed = -1;
                if (tlen > 0 && tscan[0] == '{') {
                    if (allow_json) {
                        parsed = parse_json_tool_call_inner(inner_s, (size_t)(tc_close - inner_s), &fname, &fargs);
                    }
                } else {
                    if (allow_xml) {
                        parsed = parse_single_tool_call_inner(inner_s, (size_t)(tc_close - inner_s), jtools, &fname, &fargs);
                    }
                }
                if (parsed == 0) {
                    if (append_parsed_call(out, cap, req_seq, fname, fargs) != 0) return -1;
                } else {
                    tripi_jb_raw(cbuf, tc_open, (size_t)((tc_close + 12u) - tc_open));
                }
            }
            cur = tc_close + 12u;
        }
    }
    return 0;
}

static bool glimmer_looks_like_envelope(const char *s, size_t len) {
    size_t i = 0;
    while (i < len && is_ascii_ws(s[i])) i++;
    if (i >= len) return false;
    bool has_hdr = false;
    if (i + 3u <= len && memcmp(s + i, "to=", 3u) == 0) has_hdr = true;
    else if (i + 18u <= len && memcmp(s + i, "<|start|>assistant", 18u) == 0) has_hdr = true;
    if (!has_hdr) return false;
    return mem_find(s + i, len - i, "<|message|>", 11u) != NULL;
}

static void glimmer_extract_recipient(const char *hdr, size_t hlen, char *out, size_t cap) {
    out[0] = '\0';
    const char *tp = mem_find(hdr, hlen, "to=", 3u);
    if (!tp) return;
    const char *rs = tp + 3u;
    const char *ts = NULL;
    size_t tl = 0;
    trim_span(rs, (size_t)((hdr + hlen) - rs), &ts, &tl);
    if (tl >= cap) tl = cap - 1u;
    if (tl > 0) memcpy(out, ts, tl);
    out[tl] = '\0';
}

int tripi_tools_parse_output_mode(
    const char *text,
    size_t len,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    TriPiToolParserMode mode,
    TriPiToolParseResult *out
) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if ((int)mode < (int)TRIPI_TOOL_PARSER_AUTO || (int)mode > (int)TRIPI_TOOL_PARSER_NONE) {
        return -1;
    }
    if (!text || len == 0) return 0;

    /* 0. Muse Glimmer multi-message envelope: to=self / to=commentary / to=<tool> / to=user */
    if (parser_mode_allows_glimmer_env(mode) && glimmer_looks_like_envelope(text, len)) {
        TriPiJsonBuf rbuf, cbuf;
        tripi_jb_init(&rbuf, 256u);
        tripi_jb_init(&cbuf, len + 16u);
        if (!rbuf.buf || !cbuf.buf) {
            tripi_jb_free(&rbuf);
            tripi_jb_free(&cbuf);
            return -1;
        }
        int cap = 0;
        const char *cur = text;
        const char *end = text + len;
        while (cur < end) {
            const char *msg_tok = mem_find(cur, (size_t)(end - cur), "<|message|>", 11u);
            if (!msg_tok) break;
            char recip[128];
            glimmer_extract_recipient(cur, (size_t)(msg_tok - cur), recip, sizeof(recip));
            const char *body_s = msg_tok + 11u;
            const char *eom = mem_find(body_s, (size_t)(end - body_s), "<|eom|>", 7u);
            const char *nxt = mem_find(body_s, (size_t)(end - body_s), "<|start|>", 9u);
            const char *body_e = end;
            size_t skip = 0;
            if (eom && (!nxt || eom < nxt)) { body_e = eom; skip = 7u; }
            else if (nxt) { body_e = nxt; skip = 0; }

            if (strcmp(recip, "self") == 0) {
                const char *ts = NULL;
                size_t tl = 0;
                trim_span(body_s, (size_t)(body_e - body_s), &ts, &tl);
                if (tl > 0) {
                    if (rbuf.len > 0) tripi_jb_putc(&rbuf, '\n');
                    tripi_jb_raw(&rbuf, ts, tl);
                }
            } else {
                if (parse_body_tools_and_text(body_s, body_e, jtools, req_seq, max_calls,
                                              mode, out, &cap, &cbuf) != 0) {
                    tripi_jb_free(&rbuf);
                    tripi_jb_free(&cbuf);
                    tripi_tool_parse_result_free(out);
                    return -1;
                }
            }
            cur = body_e + skip;
        }
        if (rbuf.len > 0) out->reasoning_content = dup_span(rbuf.buf, rbuf.len);
        if (out->n_calls > 0) {
            const char *ts = NULL;
            size_t tl = 0;
            trim_span(cbuf.buf, cbuf.len, &ts, &tl);
            if (tl > 0) out->content = dup_span(ts, tl);
        } else if (cbuf.len > 0) {
            out->content = dup_span(cbuf.buf, cbuf.len);
        }
        tripi_jb_free(&rbuf);
        tripi_jb_free(&cbuf);
        return 0;
    }

    /* 1. Extract optional <think>...</think> prefix */
    const char *cur = text;
    const char *end = text + len;
    const char *close_t = mem_find(cur, (size_t)(end - cur), "</think>", 8u);
    if (close_t) {
        const char *open_t = mem_find(cur, (size_t)(close_t - cur), "<think>", 7u);
        const char *rs = open_t ? (open_t + 7u) : cur;
        const char *ts = NULL;
        size_t tl = 0;
        trim_span(rs, (size_t)(close_t - rs), &ts, &tl);
        if (tl > 0) out->reasoning_content = dup_span(ts, tl);
        cur = close_t + 8u;
        while (cur < end && (*cur == '\n' || *cur == '\r')) cur++;
    }

    /* 2. Scan for <tool_call> and <atem:function_calls> blocks and collect surrounding text */
    TriPiJsonBuf cbuf;
    tripi_jb_init(&cbuf, (size_t)(end - cur) + 16u);
    if (!cbuf.buf) { tripi_tool_parse_result_free(out); return -1; }

    int cap = 0;
    if (parse_body_tools_and_text(cur, end, jtools, req_seq, max_calls, mode, out, &cap, &cbuf) != 0) {
        tripi_jb_free(&cbuf);
        tripi_tool_parse_result_free(out);
        return -1;
    }

    if (out->n_calls > 0) {
        const char *ts = NULL;
        size_t tl = 0;
        trim_span(cbuf.buf, cbuf.len, &ts, &tl);
        if (tl > 0) out->content = dup_span(ts, tl);
    } else if (cbuf.len > 0) {
        out->content = dup_span(cbuf.buf, cbuf.len);
    }
    tripi_jb_free(&cbuf);
    return 0;
}

int tripi_tools_parse_output(
    const char *text,
    size_t len,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    TriPiToolParseResult *out
) {
    return tripi_tools_parse_output_mode(text, len, jtools, req_seq, max_calls,
                                         TRIPI_TOOL_PARSER_AUTO, out);
}

void tripi_tools_keep_named_calls(TriPiToolParseResult *res, const char *forced_name) {
    if (!res || !forced_name || !forced_name[0]) return;
    int w = 0;
    for (int i = 0; i < res->n_calls; i++) {
        if (res->calls[i].name && strcmp(res->calls[i].name, forced_name) == 0) {
            if (w != i) res->calls[w] = res->calls[i];
            w++;
        } else {
            free(res->calls[i].id);
            free(res->calls[i].name);
            free(res->calls[i].arguments);
        }
    }
    res->n_calls = w;
}

int tripi_tool_close_count(char carry[16], size_t *carry_len, const char *piece, size_t n) {
    static const char tag[] = "</tool_call>";
    const size_t tlen = 12;
    int found = 0;
    size_t cl = (carry_len && *carry_len < 16u) ? *carry_len : 0;
    /* Matches that start inside carry and finish in this piece. */
    if (cl > 0 && piece && n > 0) {
        char edge[16 + 12];
        size_t take = n < (tlen - 1u) ? n : (tlen - 1u);
        memcpy(edge, carry, cl);
        memcpy(edge + cl, piece, take);
        size_t elen = cl + take;
        for (size_t i = 0; i < cl && i + tlen <= elen; i++) {
            if (memcmp(edge + i, tag, tlen) == 0) found++;
        }
    }
    /* Matches that lie entirely inside piece. */
    if (piece && n >= tlen) {
        for (size_t i = 0; i + tlen <= n; i++) {
            if (memcmp(piece + i, tag, tlen) == 0) found++;
        }
    }
    size_t keep = 0;
    if (piece && n > 0) {
        size_t maxk = n < (tlen - 1u) ? n : (tlen - 1u);
        for (size_t k = maxk; k > 0; k--) {
            if (memcmp(piece + n - k, tag, k) == 0) { keep = k; break; }
        }
    }
    if (keep > 0 && piece) memcpy(carry, piece + n - keep, keep);
    if (carry_len) *carry_len = keep;
    return found;
}

static void schema_err(char *err, size_t cap, const char *msg) {
    if (!err || cap == 0) return;
    snprintf(err, cap, "%s", msg);
}

static bool json_text_equal(const TriPiJson *a, const TriPiJson *b) {
    TriPiJsonBuf xa, xb;
    tripi_jb_init(&xa, 64);
    tripi_jb_init(&xb, 64);
    tripi_jb_json(&xa, a);
    tripi_jb_json(&xb, b);
    bool eq = xa.buf && xb.buf && strcmp(xa.buf, xb.buf) == 0;
    tripi_jb_free(&xa);
    tripi_jb_free(&xb);
    return eq;
}

int tripi_schema_validate(const TriPiJson *value, const TriPiJson *schema, char *err, size_t err_cap) {
    if (!value || !schema || schema->type != TRIPI_JSON_OBJECT) {
        schema_err(err, err_cap, "schema must be an object");
        return -1;
    }
    if (tripi_json_get(schema, "oneOf") || tripi_json_get(schema, "anyOf") || tripi_json_get(schema, "$ref")) {
        schema_err(err, err_cap, "unsupported schema keyword");
        return -1;
    }
    const TriPiJson *jtype = tripi_json_get(schema, "type");
    if (jtype && jtype->type == TRIPI_JSON_ARRAY) {
        schema_err(err, err_cap, "unsupported schema keyword");
        return -1;
    }
    if (jtype && jtype->type == TRIPI_JSON_STRING) {
        const char *t = jtype->v.str.s ? jtype->v.str.s : "";
        bool ok = false;
        if (strcmp(t, "object") == 0) ok = value->type == TRIPI_JSON_OBJECT;
        else if (strcmp(t, "array") == 0) ok = value->type == TRIPI_JSON_ARRAY;
        else if (strcmp(t, "string") == 0) ok = value->type == TRIPI_JSON_STRING;
        else if (strcmp(t, "boolean") == 0) ok = value->type == TRIPI_JSON_BOOL;
        else if (strcmp(t, "null") == 0) ok = value->type == TRIPI_JSON_NULL;
        else if (strcmp(t, "number") == 0) ok = value->type == TRIPI_JSON_NUMBER;
        else if (strcmp(t, "integer") == 0) {
            ok = value->type == TRIPI_JSON_NUMBER && trunc(value->v.num) == value->v.num;
        } else {
            schema_err(err, err_cap, "unsupported schema keyword");
            return -1;
        }
        if (!ok) { schema_err(err, err_cap, "type mismatch"); return -1; }
    }
    if (value->type == TRIPI_JSON_NUMBER) {
        const TriPiJson *mn = tripi_json_get(schema, "minimum");
        const TriPiJson *mx = tripi_json_get(schema, "maximum");
        if (mn && mn->type == TRIPI_JSON_NUMBER && value->v.num < mn->v.num) {
            schema_err(err, err_cap, "below minimum"); return -1;
        }
        if (mx && mx->type == TRIPI_JSON_NUMBER && value->v.num > mx->v.num) {
            schema_err(err, err_cap, "above maximum"); return -1;
        }
    }
    const TriPiJson *jenum = tripi_json_get(schema, "enum");
    if (jenum && jenum->type == TRIPI_JSON_ARRAY) {
        bool hit = false;
        for (size_t i = 0; i < jenum->v.arr.len; i++) {
            if (json_text_equal(value, jenum->v.arr.items[i])) { hit = true; break; }
        }
        if (!hit) { schema_err(err, err_cap, "not in enum"); return -1; }
    }
    const TriPiJson *props = tripi_json_get(schema, "properties");
    if (value->type == TRIPI_JSON_OBJECT && props && props->type == TRIPI_JSON_OBJECT) {
        const TriPiJson *req = tripi_json_get(schema, "required");
        if (req && req->type == TRIPI_JSON_ARRAY) {
            for (size_t i = 0; i < req->v.arr.len; i++) {
                const TriPiJson *rk = req->v.arr.items[i];
                if (!rk || rk->type != TRIPI_JSON_STRING || !tripi_json_get(value, rk->v.str.s)) {
                    schema_err(err, err_cap, "missing required");
                    return -1;
                }
            }
        }
        const TriPiJson *add = tripi_json_get(schema, "additionalProperties");
        bool closed = add && add->type == TRIPI_JSON_BOOL && add->v.b == false;
        for (size_t i = 0; i < value->v.obj.len; i++) {
            const char *key = value->v.obj.keys[i] ? value->v.obj.keys[i] : "";
            const TriPiJson *ps = tripi_json_get(props, key);
            if (!ps) {
                if (closed) { schema_err(err, err_cap, "additional property"); return -1; }
                continue;
            }
            if (tripi_schema_validate(value->v.obj.vals[i], ps, err, err_cap) != 0) return -1;
        }
    }
    const TriPiJson *items = tripi_json_get(schema, "items");
    if (value->type == TRIPI_JSON_ARRAY && items && items->type == TRIPI_JSON_OBJECT) {
        for (size_t i = 0; i < value->v.arr.len; i++) {
            if (tripi_schema_validate(value->v.arr.items[i], items, err, err_cap) != 0) return -1;
        }
    }
    return 0;
}

char *tripi_tools_apply_response_format(char *prompt, size_t *io_len, const TriPiJson *jrf) {
    if (!prompt || !jrf || jrf->type != TRIPI_JSON_OBJECT) return prompt;
    const char *rft = tripi_json_get_str(jrf, "type", NULL);
    if (!rft || (strcmp(rft, "json_object") != 0 && strcmp(rft, "json_schema") != 0)) return prompt;

    const TriPiJson *schema = NULL;
    if (strcmp(rft, "json_schema") == 0) {
        const TriPiJson *js = tripi_json_get(jrf, "json_schema");
        if (js && js->type == TRIPI_JSON_OBJECT) {
            const TriPiJson *inner = tripi_json_get(js, "schema");
            if (inner && inner->type == TRIPI_JSON_OBJECT) schema = inner;
            else if (tripi_json_get(js, "type") || tripi_json_get(js, "properties")) schema = js;
        }
    }

    TriPiJsonBuf instr;
    tripi_jb_init(&instr, 256u);
    if (!instr.buf) return prompt;
    tripi_jb_puts(&instr, "Respond with a single JSON value and no Markdown fence.");
    if (schema) {
        tripi_jb_putc(&instr, '\n');
        tripi_jb_json(&instr, schema);
    }

    size_t plen = io_len ? *io_len : strlen(prompt);
    TriPiJsonBuf out;
    tripi_jb_init(&out, plen + instr.len + 64u);
    if (!out.buf) { tripi_jb_free(&instr); return prompt; }

    const char *sys_open = "<|im_start|>system\n";
    size_t sys_open_len = 19u;
    const char *im_end = "<|im_end|>\n";
    if (plen >= sys_open_len && memcmp(prompt, sys_open, sys_open_len) == 0) {
        const char *endp = mem_find(prompt + sys_open_len, plen - sys_open_len, im_end, 11u);
        if (endp) {
            size_t head = (size_t)(endp - prompt);
            tripi_jb_raw(&out, prompt, head);
            tripi_jb_puts(&out, "\n\n");
            tripi_jb_raw(&out, instr.buf, instr.len);
            tripi_jb_raw(&out, endp, plen - head);
        } else {
            tripi_jb_raw(&out, prompt, plen);
        }
    } else {
        tripi_jb_puts(&out, "<|im_start|>system\n");
        tripi_jb_raw(&out, instr.buf, instr.len);
        tripi_jb_puts(&out, "<|im_end|>\n");
        tripi_jb_raw(&out, prompt, plen);
    }
    tripi_jb_free(&instr);
    if (!out.buf) return prompt;
    free(prompt);
    if (io_len) *io_len = out.len;
    return out.buf;
}

void tripi_format_usage(TriPiJsonBuf *jb, int prompt_tokens, int completion_tokens, int cached_tokens) {
    if (!jb) return;
    if (cached_tokens < 0) cached_tokens = 0;
    tripi_jb_printf(jb,
        "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
        prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_tokens);
}

void tripi_format_error(TriPiJsonBuf *jb, const char *type, const char *code,
                        const char *param, const char *message) {
    if (!jb) return;
    tripi_jb_puts(jb, "{\"error\":{\"message\":");
    tripi_jb_cstr(jb, message ? message : "");
    tripi_jb_puts(jb, ",\"type\":");
    tripi_jb_cstr(jb, type ? type : "invalid_request_error");
    tripi_jb_puts(jb, ",\"param\":");
    if (param) tripi_jb_cstr(jb, param);
    else tripi_jb_puts(jb, "null");
    tripi_jb_puts(jb, ",\"code\":");
    if (code) tripi_jb_cstr(jb, code);
    else tripi_jb_puts(jb, "null");
    tripi_jb_puts(jb, "}}");
}

/* ============================================================================
 * Incremental SSE Streaming Tool-Call Parser
 * ============================================================================ */
enum {
    TS_STATE_THINK         = 0,
    TS_STATE_TEXT          = 1,
    TS_STATE_TOOL_CALL     = 2,
    TS_STATE_ATEM_CALL     = 3,
    TS_STATE_GLIMMER_HDR   = 4,
    TS_STATE_GLIMMER_THINK = 5,
};

static void ts_buf_append(TriPiToolStreamParser *p, const char *s, size_t n) {
    if (n == 0) return;
    if (p->buf_len + n + 1u > p->buf_cap) {
        size_t ncap = p->buf_cap ? p->buf_cap * 2u : 512u;
        while (ncap < p->buf_len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(p->buf, ncap);
        if (!nb) return;
        p->buf = nb;
        p->buf_cap = ncap;
    }
    memcpy(p->buf + p->buf_len, s, n);
    p->buf_len += n;
    p->buf[p->buf_len] = '\0';
}

static void ts_buf_consume(TriPiToolStreamParser *p, size_t n) {
    if (n >= p->buf_len) {
        p->buf_len = 0;
        if (p->buf) p->buf[0] = '\0';
        return;
    }
    memmove(p->buf, p->buf + n, p->buf_len - n);
    p->buf_len -= n;
    p->buf[p->buf_len] = '\0';
}

/* Return length of longest suffix of buf that is a strict prefix of tag. */
static size_t partial_tag_suffix(const char *buf, size_t blen, const char *tag, size_t tlen) {
    size_t max_k = (blen < tlen - 1u) ? blen : (tlen - 1u);
    for (size_t k = max_k; k > 0; k--) {
        if (memcmp(buf + blen - k, tag, k) == 0) return k;
    }
    return 0;
}

static void ts_emit_text(TriPiToolStreamParser *p, TriPiSseDeltaKind kind, const char *s, size_t n) {
    if (!p->cb || n == 0) return;
    TriPiSseDelta d;
    memset(&d, 0, sizeof(d));
    d.kind = kind;
    d.data = s;
    d.len  = n;
    p->cb(&d, p->cb_user);
}

void tripi_tool_stream_init(
    TriPiToolStreamParser *p,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    bool parse_tools,
    bool starts_in_think,
    TriPiSseDeltaCb cb,
    void *cb_user
) {
    memset(p, 0, sizeof(*p));
    p->jtools      = jtools;
    p->req_seq     = req_seq;
    p->max_calls   = max_calls;
    p->parse_tools = parse_tools;
    p->state       = starts_in_think ? TS_STATE_THINK : TS_STATE_TEXT;
    p->cb          = cb;
    p->cb_user     = cb_user;
}

void tripi_tool_stream_set_glimmer(TriPiToolStreamParser *p, bool enable) {
    if (!p) return;
    p->glimmer_mode = enable;
    p->glimmer_in_tool = false;
    p->glimmer_seen_hdr = false;
    if (enable) p->state = TS_STATE_GLIMMER_HDR;
}

void tripi_tool_stream_set_mode(TriPiToolStreamParser *p, TriPiToolParserMode mode) {
    if (!p) return;
    if ((int)mode < (int)TRIPI_TOOL_PARSER_AUTO || (int)mode > (int)TRIPI_TOOL_PARSER_NONE) return;
    p->parser_mode = (uint8_t)mode;
    if (mode == TRIPI_TOOL_PARSER_NONE) {
        p->parse_tools = false;
    } else if (mode == TRIPI_TOOL_PARSER_GLIMMER_ATEM) {
        if (!p->glimmer_mode && p->state == TS_STATE_TEXT) {
            p->glimmer_mode = true;
            p->glimmer_in_tool = false;
            p->glimmer_seen_hdr = false;
            p->state = TS_STATE_GLIMMER_HDR;
        }
    } else if (mode != TRIPI_TOOL_PARSER_AUTO) {
        p->glimmer_mode = false;
        p->glimmer_in_tool = false;
        p->glimmer_seen_hdr = false;
        if (p->state == TS_STATE_GLIMMER_HDR) p->state = TS_STATE_TEXT;
    }
}

/* Scan one JSON string starting at buf[i] == '"'.
 * Returns 1 and sets *val and *vlen to the raw interior (escapes still present),
 * 0 if the closing quote is not in buf yet, -1 if i does not point at a quote.
 */
static int scan_json_string(const char *buf, size_t len, size_t i,
                            const char **val, size_t *vlen, size_t *out_i) {
    if (i >= len || buf[i] != '"') return -1;
    i++;
    size_t start = i;
    while (i < len) {
        if (buf[i] == '\\') {
            if (i + 1u >= len) return 0;
            i += 2u;
            continue;
        }
        if (buf[i] == '"') {
            *val = buf + start;
            *vlen = (size_t)(i - start);
            *out_i = i + 1u;
            return 1;
        }
        i++;
    }
    return 0;
}

/* 1: first object key is a complete unescaped "name" string (copied to out).
 * 0: need more bytes. -1: not this shape (wait for </tool_call> and full parse).
 * Names that contain a backslash skip the early head; the close path unescapes.
 */
static int json_first_name_ready(const char *buf, size_t len, char *out, size_t cap) {
    size_t i = 0;
    while (i < len && is_ascii_ws(buf[i])) i++;
    if (i >= len) return 0;
    if (buf[i] != '{') return -1;
    i++;
    while (i < len && is_ascii_ws(buf[i])) i++;
    if (i >= len) return 0;
    const char *key = NULL;
    size_t klen = 0;
    size_t ni = 0;
    int ks = scan_json_string(buf, len, i, &key, &klen, &ni);
    if (ks == 0) return 0;
    if (ks < 0) return -1;
    if (klen != 4 || memcmp(key, "name", 4) != 0 || memchr(key, '\\', klen) != NULL) return -1;
    i = ni;
    while (i < len && is_ascii_ws(buf[i])) i++;
    if (i >= len) return 0;
    if (buf[i] != ':') return -1;
    i++;
    while (i < len && is_ascii_ws(buf[i])) i++;
    if (i >= len) return 0;
    const char *val = NULL;
    size_t vlen = 0;
    int vs = scan_json_string(buf, len, i, &val, &vlen, &ni);
    if (vs == 0) return 0;
    if (vs < 0 || vlen == 0 || vlen + 1u > cap || memchr(val, '\\', vlen) != NULL) return -1;
    memcpy(out, val, vlen);
    out[vlen] = '\0';
    return 1;
}

static void ts_emit_tool_head(TriPiToolStreamParser *p) {
    if (!p->cb) return;
    TriPiSseDelta d;
    memset(&d, 0, sizeof(d));
    d.kind = TRIPI_SSE_DELTA_TOOL_HEAD;
    d.tool_index = p->n_tool_calls;
    d.id = p->cur_id;
    d.name = p->cur_name;
    d.data = "";
    d.len = 0;
    p->cb(&d, p->cb_user);
}

static void ts_pump(TriPiToolStreamParser *p) {
    for (;;) {
        if (p->buf_len == 0) return;

        if (p->state == TS_STATE_GLIMMER_HDR) {
            const char *msg_tok = mem_find(p->buf, p->buf_len, "<|message|>", 11u);
            if (msg_tok) {
                char recip[128];
                glimmer_extract_recipient(p->buf, (size_t)(msg_tok - p->buf), recip, sizeof(recip));
                ts_buf_consume(p, (size_t)((msg_tok + 11u) - p->buf));
                p->glimmer_seen_hdr = true;
                if (strcmp(recip, "self") == 0) {
                    p->state = TS_STATE_GLIMMER_THINK;
                    p->glimmer_in_tool = false;
                } else if (strcmp(recip, "user") == 0 || strcmp(recip, "commentary") == 0 || !recip[0]) {
                    p->state = TS_STATE_TEXT;
                    p->glimmer_in_tool = false;
                } else {
                    p->state = TS_STATE_TEXT;
                    p->glimmer_in_tool = true;
                }
                continue;
            }
            /* Safety fallback if non-envelope text or bare ATEM call arrives */
            size_t ws = 0;
            while (ws < p->buf_len && is_ascii_ws(p->buf[ws])) ws++;
            bool could_be_hdr = true;
            if (ws < p->buf_len) {
                size_t rem = p->buf_len - ws;
                const char *s = p->buf + ws;
                size_t cmp_to = rem < 3u ? rem : 3u;
                size_t cmp_st = rem < 9u ? rem : 9u;
                if (memcmp(s, "to=", cmp_to) != 0 && memcmp(s, "<|start|>", cmp_st) != 0) {
                    could_be_hdr = false;
                }
            }
            if (!could_be_hdr ||
                mem_find(p->buf, p->buf_len, "<atem:function_calls>", 21u) != NULL ||
                memchr(p->buf, '\n', p->buf_len) != NULL) {
                p->state = TS_STATE_TEXT;
                p->glimmer_in_tool = false;
                continue;
            }
            return;
        }

        if (p->state == TS_STATE_GLIMMER_THINK) {
            const char *eom = mem_find(p->buf, p->buf_len, "<|eom|>", 7u);
            if (eom) {
                size_t before = (size_t)(eom - p->buf);
                if (before > 0) ts_emit_text(p, TRIPI_SSE_DELTA_REASONING, p->buf, before);
                ts_buf_consume(p, before + 7u);
                p->state = TS_STATE_GLIMMER_HDR;
                continue;
            }
            size_t hold = partial_tag_suffix(p->buf, p->buf_len, "<|eom|>", 7u);
            size_t emit = p->buf_len - hold;
            if (emit > 0) {
                ts_emit_text(p, TRIPI_SSE_DELTA_REASONING, p->buf, emit);
                ts_buf_consume(p, emit);
            }
            return;
        }

        if (p->state == TS_STATE_THINK) {
            const char *close_t = mem_find(p->buf, p->buf_len, "</think>", 8u);
            if (close_t) {
                size_t before = (size_t)(close_t - p->buf);
                if (before > 0) ts_emit_text(p, TRIPI_SSE_DELTA_REASONING, p->buf, before);
                ts_buf_consume(p, before + 8u);
                p->state = TS_STATE_TEXT;
                p->skip_leading_nl = true;
                continue;
            }
            size_t hold = partial_tag_suffix(p->buf, p->buf_len, "</think>", 8u);
            size_t emit = p->buf_len - hold;
            if (emit > 0) {
                ts_emit_text(p, TRIPI_SSE_DELTA_REASONING, p->buf, emit);
                ts_buf_consume(p, emit);
            }
            return;
        }

        if (p->state == TS_STATE_TEXT) {
            if (p->skip_leading_nl) {
                size_t skip = 0;
                while (skip < p->buf_len && (p->buf[skip] == '\n' || p->buf[skip] == '\r')) skip++;
                if (skip > 0) ts_buf_consume(p, skip);
                if (p->buf_len == 0) return;
                p->skip_leading_nl = false;
            }

            TriPiToolParserMode pm = (TriPiToolParserMode)p->parser_mode;
            bool allow_tc   = p->parse_tools && parser_mode_allows_tc_tag(pm);
            bool allow_atem = p->parse_tools && parser_mode_allows_atem(pm);
            bool allow_think_tag = (!p->glimmer_mode || !p->glimmer_seen_hdr);

            const char *think_open = allow_think_tag ? mem_find(p->buf, p->buf_len, "<think>", 7u) : NULL;
            const char *tc_open    = allow_tc   ? mem_find(p->buf, p->buf_len, "<tool_call>", 11u) : NULL;
            const char *atem_open  = allow_atem ? mem_find(p->buf, p->buf_len, "<atem:function_calls>", 21u) : NULL;
            const char *eom_tok    = p->glimmer_mode ? mem_find(p->buf, p->buf_len, "<|eom|>", 7u) : NULL;
            const char *start_tok  = p->glimmer_mode ? mem_find(p->buf, p->buf_len, "<|start|>", 9u) : NULL;

            const char *earliest = NULL;
            int kind = 0; /* 1=tc, 2=atem, 3=eom, 4=start, 5=think */
            if (tc_open) { earliest = tc_open; kind = 1; }
            if (atem_open && (!earliest || atem_open < earliest)) { earliest = atem_open; kind = 2; }
            if (eom_tok && (!earliest || eom_tok < earliest)) { earliest = eom_tok; kind = 3; }
            if (start_tok && (!earliest || start_tok < earliest)) { earliest = start_tok; kind = 4; }
            if (think_open && (!earliest || think_open < earliest)) { earliest = think_open; kind = 5; }

            if (earliest) {
                size_t before = (size_t)(earliest - p->buf);
                if (p->n_tool_calls > 0 || p->glimmer_in_tool) {
                    const char *ts = NULL;
                    size_t tl = 0;
                    trim_span(p->buf, before, &ts, &tl);
                    if (tl > 0) ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, before);
                } else if (before > 0) {
                    ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, before);
                }
                if (kind == 1) {
                    ts_buf_consume(p, before + 11u);
                    p->state = TS_STATE_TOOL_CALL;
                    p->body_kind = 0;
                    p->emitted_head = false;
                    p->cur_id[0] = '\0';
                    p->cur_name[0] = '\0';
                } else if (kind == 2) {
                    ts_buf_consume(p, before + 21u);
                    p->state = TS_STATE_ATEM_CALL;
                    p->emitted_head = false;
                    p->cur_id[0] = '\0';
                    p->cur_name[0] = '\0';
                } else if (kind == 3) {
                    ts_buf_consume(p, before + 7u);
                    p->state = TS_STATE_GLIMMER_HDR;
                    p->glimmer_in_tool = false;
                } else if (kind == 4) {
                    ts_buf_consume(p, before);
                    p->state = TS_STATE_GLIMMER_HDR;
                    p->glimmer_in_tool = false;
                } else {
                    ts_buf_consume(p, before + 7u);
                    p->state = TS_STATE_THINK;
                }
                continue;
            }

            size_t hold = 0;
            if (allow_think_tag) {
                size_t ht = partial_tag_suffix(p->buf, p->buf_len, "<think>", 7u);
                if (ht > hold) hold = ht;
            }
            if (allow_tc) {
                size_t h1 = partial_tag_suffix(p->buf, p->buf_len, "<tool_call>", 11u);
                if (h1 > hold) hold = h1;
            }
            if (allow_atem) {
                size_t h2 = partial_tag_suffix(p->buf, p->buf_len, "<atem:function_calls>", 21u);
                if (h2 > hold) hold = h2;
            }
            if (p->glimmer_mode) {
                size_t h3 = partial_tag_suffix(p->buf, p->buf_len, "<|eom|>", 7u);
                size_t h4 = partial_tag_suffix(p->buf, p->buf_len, "<|start|>", 9u);
                if (h3 > hold) hold = h3;
                if (h4 > hold) hold = h4;
            }
            /* If we already emitted a tool call or are inside a tool message, hold pure whitespace */
            if (p->n_tool_calls > 0 || p->glimmer_in_tool) {
                bool all_ws = true;
                for (size_t i = 0; i < p->buf_len - hold; i++) {
                    if (!is_ascii_ws(p->buf[i])) { all_ws = false; break; }
                }
                if (all_ws) return;
            }
            size_t emit = p->buf_len - hold;
            if (emit > 0) {
                ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, emit);
                ts_buf_consume(p, emit);
            }
            return;
        }

        if (p->state == TS_STATE_ATEM_CALL) {
            bool allowed = (p->max_calls <= 0 || p->n_tool_calls < p->max_calls);
            const char *fc_close = mem_find(p->buf, p->buf_len, "</atem:function_calls>", 22u);
            size_t scan_lim = fc_close ? (size_t)(fc_close - p->buf) : p->buf_len;

            if (allowed && !p->emitted_head) {
                const char *inv_open = mem_find(p->buf, scan_lim, "<atem:invoke", 12u);
                if (inv_open) {
                    const char *hs = inv_open + 12u;
                    const char *gt = (const char *)memchr(hs, '>', (size_t)((p->buf + scan_lim) - hs));
                    if (gt) {
                        char *fname = NULL;
                        if (atem_parse_name_attr(hs, (size_t)(gt - hs), &fname) == 0 &&
                            fname && strlen(fname) < sizeof(p->cur_name)) {
                            snprintf(p->cur_name, sizeof(p->cur_name), "%s", fname);
                            snprintf(p->cur_id, sizeof(p->cur_id), "call_%llu_%d",
                                     (unsigned long long)p->req_seq, p->n_tool_calls);
                            p->emitted_head = true;
                            ts_emit_tool_head(p);
                        }
                        free(fname);
                    }
                }
            }

            const char *inv_close = mem_find(p->buf, scan_lim, "</atem:invoke>", 14u);
            if (inv_close) {
                size_t inv_end_off = (size_t)((inv_close + 14u) - p->buf);
                if (allowed) {
                    char *fname = NULL, *fargs = NULL;
                    if (parse_single_atem_invoke(p->buf, inv_end_off, p->jtools, &fname, &fargs) == 0) {
                        if (!p->emitted_head) {
                            snprintf(p->cur_id, sizeof(p->cur_id), "call_%llu_%d",
                                     (unsigned long long)p->req_seq, p->n_tool_calls);
                            snprintf(p->cur_name, sizeof(p->cur_name), "%s", fname);
                            p->emitted_head = true;
                            ts_emit_tool_head(p);
                        }
                        if (p->cb && fargs) {
                            TriPiSseDelta da;
                            memset(&da, 0, sizeof(da));
                            da.kind = TRIPI_SSE_DELTA_TOOL_ARGS;
                            da.tool_index = p->n_tool_calls;
                            da.id = p->cur_id;
                            da.name = p->cur_name;
                            da.data = fargs;
                            da.len = strlen(fargs);
                            p->cb(&da, p->cb_user);
                        }
                        p->n_tool_calls++;
                        free(fname);
                        free(fargs);
                    }
                }
                ts_buf_consume(p, inv_end_off);
                p->emitted_head = false;
                p->cur_id[0] = '\0';
                p->cur_name[0] = '\0';
                continue;
            }

            if (fc_close) {
                ts_buf_consume(p, scan_lim + 22u);
                p->state = TS_STATE_TEXT;
                p->emitted_head = false;
                p->cur_id[0] = '\0';
                p->cur_name[0] = '\0';
                continue;
            }
            return;
        }

        if (p->state == TS_STATE_TOOL_CALL) {
            bool allowed = (p->max_calls <= 0 || p->n_tool_calls < p->max_calls);

            if (p->body_kind == 0) {
                size_t i = 0;
                while (i < p->buf_len && is_ascii_ws(p->buf[i])) i++;
                if (i >= p->buf_len) return;
                TriPiToolParserMode pm = (TriPiToolParserMode)p->parser_mode;
                if (p->buf[i] == '{') {
                    p->body_kind = parser_mode_allows_json(pm) ? 2 : -1;
                } else if (p->buf[i] == '<') {
                    size_t remain = p->buf_len - i;
                    if (remain < 10u && memcmp(p->buf + i, "<function=", remain) == 0) return;
                    if (remain < 12u && memcmp(p->buf + i, "</tool_call>", remain) == 0) return;
                    if (remain >= 10u && memcmp(p->buf + i, "<function=", 10u) == 0) {
                        p->body_kind = parser_mode_allows_xml(pm) ? 1 : -1;
                    } else {
                        p->body_kind = -1;
                    }
                } else {
                    p->body_kind = -1;
                }
            }

            if (p->body_kind == 2 && allowed && !p->emitted_head) {
                char name[256];
                int nr = json_first_name_ready(p->buf, p->buf_len, name, sizeof(name));
                if (nr == 1) {
                    snprintf(p->cur_name, sizeof(p->cur_name), "%s", name);
                    snprintf(p->cur_id, sizeof(p->cur_id), "call_%llu_%d",
                             (unsigned long long)p->req_seq, p->n_tool_calls);
                    p->emitted_head = true;
                    ts_emit_tool_head(p);
                }
            }

            if (p->body_kind == 1 && allowed && !p->emitted_head) {
                const char *fn_open = mem_find(p->buf, p->buf_len, "<function=", 10u);
                if (fn_open) {
                    const char *ns = fn_open + 10u;
                    const char *gt = mem_find(ns, (size_t)((p->buf + p->buf_len) - ns), ">", 1u);
                    if (gt) {
                        const char *tn_s = NULL;
                        size_t tn_len = 0;
                        trim_span(ns, (size_t)(gt - ns), &tn_s, &tn_len);
                        if (tn_len > 0 && tn_len < sizeof(p->cur_name)) {
                            memcpy(p->cur_name, tn_s, tn_len);
                            p->cur_name[tn_len] = '\0';
                            snprintf(p->cur_id, sizeof(p->cur_id), "call_%llu_%d",
                                     (unsigned long long)p->req_seq, p->n_tool_calls);
                            p->emitted_head = true;
                            ts_emit_tool_head(p);
                        }
                    }
                }
            }

            const char *tc_close = mem_find(p->buf, p->buf_len, "</tool_call>", 12u);
            if (!tc_close) return;

            size_t inner_len = (size_t)(tc_close - p->buf);
            if (allowed && (p->body_kind == 1 || p->body_kind == 2)) {
                char *fname = NULL;
                char *fargs = NULL;
                int parsed = (p->body_kind == 2)
                    ? parse_json_tool_call_inner(p->buf, inner_len, &fname, &fargs)
                    : parse_single_tool_call_inner(p->buf, inner_len, p->jtools, &fname, &fargs);
                if (parsed == 0) {
                    if (!p->emitted_head) {
                        snprintf(p->cur_id, sizeof(p->cur_id), "call_%llu_%d",
                                 (unsigned long long)p->req_seq, p->n_tool_calls);
                        snprintf(p->cur_name, sizeof(p->cur_name), "%s", fname);
                        p->emitted_head = true;
                        ts_emit_tool_head(p);
                    }
                    if (p->cb && fargs) {
                        TriPiSseDelta da;
                        memset(&da, 0, sizeof(da));
                        da.kind = TRIPI_SSE_DELTA_TOOL_ARGS;
                        da.tool_index = p->n_tool_calls;
                        da.id = p->cur_id;
                        da.name = p->cur_name;
                        da.data = fargs;
                        da.len = strlen(fargs);
                        p->cb(&da, p->cb_user);
                    }
                    p->n_tool_calls++;
                    free(fname);
                    free(fargs);
                } else if (!p->emitted_head) {
                    ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, "<tool_call>", 11u);
                    ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, inner_len + 12u);
                }
            } else if (!allowed) {
                /* Drop the extra call. Same as the previous XML cap. */
            } else if (!p->emitted_head) {
                ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, "<tool_call>", 11u);
                ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, inner_len + 12u);
            }

            ts_buf_consume(p, inner_len + 12u);
            p->state = TS_STATE_TEXT;
            p->body_kind = 0;
            p->emitted_head = false;
            continue;
        }
    }
}

void tripi_tool_stream_feed(TriPiToolStreamParser *p, const char *piece, size_t len) {
    if (!p || !piece || len == 0) return;
    ts_buf_append(p, piece, len);
    ts_pump(p);
}

void tripi_tool_stream_finish(TriPiToolStreamParser *p) {
    if (!p || p->buf_len == 0) return;
    if (p->state == TS_STATE_THINK || p->state == TS_STATE_GLIMMER_THINK) {
        ts_emit_text(p, TRIPI_SSE_DELTA_REASONING, p->buf, p->buf_len);
    } else if (p->state == TS_STATE_TEXT) {
        if (p->n_tool_calls > 0 || p->glimmer_in_tool) {
            const char *ts = NULL;
            size_t tl = 0;
            trim_span(p->buf, p->buf_len, &ts, &tl);
            if (tl > 0) ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, p->buf_len);
        } else {
            ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, p->buf_len);
        }
    } else if (p->state == TS_STATE_GLIMMER_HDR) {
        if (p->n_tool_calls > 0) {
            const char *ts = NULL;
            size_t tl = 0;
            trim_span(p->buf, p->buf_len, &ts, &tl);
            if (tl > 0) ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, p->buf_len);
        } else {
            ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, p->buf_len);
        }
    } else if (p->state == TS_STATE_TOOL_CALL && !p->emitted_head) {
        ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, "<tool_call>", 11u);
        ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, p->buf_len);
    } else if (p->state == TS_STATE_ATEM_CALL && !p->emitted_head) {
        ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, "<atem:function_calls>", 21u);
        ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, p->buf_len);
    }
    ts_buf_consume(p, p->buf_len);
}

void tripi_tool_stream_free(TriPiToolStreamParser *p) {
    if (!p) return;
    free(p->buf);
    p->buf = NULL;
    p->buf_len = p->buf_cap = 0;
}
