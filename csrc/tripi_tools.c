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

static bool route_arch_qwen35(const char *a) {
    return a && (strcmp(a, "qwen35") == 0 || strcmp(a, "qwen35moe") == 0 ||
                 strcmp(a, "qwen3") == 0 || strcmp(a, "qwen3moe") == 0 ||
                 strcmp(a, "quokka") == 0 || strcmp(a, "nanbeige") == 0);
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

    const char *tid = (template_override && template_override[0]) ? template_override : NULL;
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

int tripi_tools_parse_output(
    const char *text,
    size_t len,
    const TriPiJson *jtools,
    uint64_t req_seq,
    int max_calls,
    TriPiToolParseResult *out
) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!text || len == 0) return 0;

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

    /* 2. Scan for <tool_call>...</tool_call> blocks and collect any surrounding text */
    TriPiJsonBuf cbuf;
    tripi_jb_init(&cbuf, (size_t)(end - cur) + 16u);
    if (!cbuf.buf) { tripi_tool_parse_result_free(out); return -1; }

    int cap = 0;
    while (cur < end) {
        const char *tc_open = mem_find(cur, (size_t)(end - cur), "<tool_call>", 11u);
        if (!tc_open) {
            tripi_jb_raw(&cbuf, cur, (size_t)(end - cur));
            break;
        }
        if (tc_open > cur) {
            tripi_jb_raw(&cbuf, cur, (size_t)(tc_open - cur));
        }
        const char *inner_s = tc_open + 11u;
        const char *tc_close = mem_find(inner_s, (size_t)(end - inner_s), "</tool_call>", 12u);
        if (!tc_close) {
            /* Unclosed block: preserve as raw text rather than silently dropping */
            tripi_jb_raw(&cbuf, tc_open, (size_t)(end - tc_open));
            break;
        }

        if (max_calls <= 0 || out->n_calls < max_calls) {
            char *fname = NULL, *fargs = NULL;
            const char *tscan = NULL;
            size_t tlen = 0;
            trim_span(inner_s, (size_t)(tc_close - inner_s), &tscan, &tlen);
            int parsed = (tlen > 0 && tscan[0] == '{')
                ? parse_json_tool_call_inner(inner_s, (size_t)(tc_close - inner_s), &fname, &fargs)
                : parse_single_tool_call_inner(inner_s, (size_t)(tc_close - inner_s), jtools, &fname, &fargs);
            if (parsed == 0) {
                if (out->n_calls >= cap) {
                    int ncap = cap ? cap * 2 : 4;
                    TriPiParsedToolCall *nc = (TriPiParsedToolCall *)realloc(
                        out->calls, (size_t)ncap * sizeof(TriPiParsedToolCall));
                    if (!nc) {
                        free(fname);
                        free(fargs);
                        tripi_jb_free(&cbuf);
                        tripi_tool_parse_result_free(out);
                        return -1;
                    }
                    out->calls = nc;
                    cap = ncap;
                }
                char idbuf[64];
                snprintf(idbuf, sizeof(idbuf), "call_%llu_%d", (unsigned long long)req_seq, out->n_calls);
                out->calls[out->n_calls].id        = strdup(idbuf);
                out->calls[out->n_calls].name      = fname;
                out->calls[out->n_calls].arguments = fargs;
                out->n_calls++;
            } else {
                /* Malformed <tool_call> block: preserve as text */
                tripi_jb_raw(&cbuf, tc_open, (size_t)((tc_close + 12u) - tc_open));
            }
        }
        cur = tc_close + 12u;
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
    TS_STATE_THINK     = 0,
    TS_STATE_TEXT      = 1,
    TS_STATE_TOOL_CALL = 2,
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

            if (!p->parse_tools) {
                ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, p->buf_len);
                ts_buf_consume(p, p->buf_len);
                return;
            }

            const char *tc_open = mem_find(p->buf, p->buf_len, "<tool_call>", 11u);
            if (tc_open) {
                size_t before = (size_t)(tc_open - p->buf);
                /* Trim pure whitespace between consecutive tool calls */
                if (p->n_tool_calls > 0) {
                    const char *ts = NULL;
                    size_t tl = 0;
                    trim_span(p->buf, before, &ts, &tl);
                    if (tl > 0) ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, before);
                } else if (before > 0) {
                    ts_emit_text(p, TRIPI_SSE_DELTA_CONTENT, p->buf, before);
                }
                ts_buf_consume(p, before + 11u);
                p->state = TS_STATE_TOOL_CALL;
                p->body_kind = 0;
                p->emitted_head = false;
                p->cur_id[0] = '\0';
                p->cur_name[0] = '\0';
                continue;
            }

            size_t hold = partial_tag_suffix(p->buf, p->buf_len, "<tool_call>", 11u);
            /* If we already emitted a tool call, hold whitespace so inter-call newlines don't leak as content */
            if (p->n_tool_calls > 0) {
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

        if (p->state == TS_STATE_TOOL_CALL) {
            bool allowed = (p->max_calls <= 0 || p->n_tool_calls < p->max_calls);

            if (p->body_kind == 0) {
                size_t i = 0;
                while (i < p->buf_len && is_ascii_ws(p->buf[i])) i++;
                if (i >= p->buf_len) return;
                if (p->buf[i] == '{') {
                    p->body_kind = 2;
                } else if (p->buf[i] == '<') {
                    size_t remain = p->buf_len - i;
                    if (remain < 10u && memcmp(p->buf + i, "<function=", remain) == 0) return;
                    if (remain < 12u && memcmp(p->buf + i, "</tool_call>", remain) == 0) return;
                    if (remain >= 10u && memcmp(p->buf + i, "<function=", 10u) == 0) p->body_kind = 1;
                    else p->body_kind = -1;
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
    if (p->state == TS_STATE_THINK) {
        ts_emit_text(p, TRIPI_SSE_DELTA_REASONING, p->buf, p->buf_len);
    } else if (p->state == TS_STATE_TEXT) {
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
    }
    ts_buf_consume(p, p->buf_len);
}

void tripi_tool_stream_free(TriPiToolStreamParser *p) {
    if (!p) return;
    free(p->buf);
    p->buf = NULL;
    p->buf_len = p->buf_cap = 0;
}
