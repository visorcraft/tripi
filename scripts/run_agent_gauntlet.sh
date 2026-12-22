#!/usr/bin/env bash
# Fixed multi-step coding & tool-call E2E validation gate for TriPi (Guru #1 / Item #8).
# Runs deterministic greedy (temperature=0) multi-turn coding/tool-calling tasks against
# tripi-server (OpenAI /v1/chat/completions) or tripi-cli and emits a pass/fail JSON report.
set -euo pipefail

SERVER_URL="${TRIPI_SERVER_URL:-}"
CLI_BIN="${TRIPI_CLI_BIN:-./build/tripi-cli}"
MODEL_PATH="${TRIPI_MODEL_PATH:-}"
OUT_JSON="${TRIPI_GAUNTLET_OUT:-}"
OUT_JSONL="${TRIPI_GAUNTLET_OUT_JSONL:-}"
MAX_TOKENS=256
TIMEOUT_SEC="${TRIPI_GAUNTLET_TIMEOUT:-180}"
DRY_RUN=0
RECALL_EVAL=0
RECALL_EVAL_MATRIX=0
MATRIX_MODES="disabled,auto,explicit"
NO_STREAM=0

usage() {
    cat <<'EOF'
Usage: scripts/run_agent_gauntlet.sh [options]
  --server-url URL      Target tripi-server base URL (e.g. http://127.0.0.1:8080)
  --cli PATH            Target tripi-cli binary (used when --server-url is unset)
  --model PATH          Model GGUF path (required for --cli mode)
  --max-tokens N        Max new tokens per turn (default: 256)
  --timeout SEC         Per-request HTTP / CLI timeout in seconds (default: 180)
  --out FILE            Write JSON summary report to FILE
  --out-jsonl FILE      Write per-turn JSONL records to FILE (for --recall-eval-matrix)
  --recall-eval         Run TriPi-source retrieval-quality evaluation (Recall@K, span coverage, budget safety)
  --recall-eval-matrix  Run R0 recall cost baseline matrix (5 query classes x disabled/auto/explicit x cold/warm)
  --modes CSV           Comma-separated recall modes for --recall-eval-matrix (default: disabled,auto,explicit)
  --no-stream           Force non-streaming requests in --recall-eval-matrix (client_ttft_ms reported as null)
  --dry-run             Validate task definitions and exit 0 without calling a model
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --server-url)         SERVER_URL="$2"; shift 2 ;;
        --cli)                CLI_BIN="$2"; shift 2 ;;
        --model)              MODEL_PATH="$2"; shift 2 ;;
        --max-tokens)         MAX_TOKENS="$2"; shift 2 ;;
        --timeout)            TIMEOUT_SEC="$2"; shift 2 ;;
        --out)                OUT_JSON="$2"; shift 2 ;;
        --out-jsonl)          OUT_JSONL="$2"; shift 2 ;;
        --modes)              MATRIX_MODES="$2"; shift 2 ;;
        --no-stream)          NO_STREAM=1; shift ;;
        --recall-eval)        RECALL_EVAL=1; shift ;;
        --recall-eval-matrix) RECALL_EVAL_MATRIX=1; shift ;;
        --dry-run)            DRY_RUN=1; shift ;;
        -h|--help)            usage; exit 0 ;;
        *)                    echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

python3 - "$SERVER_URL" "$CLI_BIN" "$MODEL_PATH" "$MAX_TOKENS" "$OUT_JSON" "$DRY_RUN" "$TIMEOUT_SEC" \
          "$RECALL_EVAL" "$RECALL_EVAL_MATRIX" "$OUT_JSONL" "$MATRIX_MODES" "$NO_STREAM" <<'PYEOF'
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

(
    server_url, cli_bin, model_path, max_tokens_s, out_json, dry_run_s, timeout_s,
    recall_eval_s, recall_eval_matrix_s, out_jsonl, matrix_modes_s, no_stream_s
) = sys.argv[1:13]
max_tokens = int(max_tokens_s)
timeout_sec = max(1.0, float(timeout_s))
dry_run = (dry_run_s == "1")
recall_eval = (recall_eval_s == "1")
recall_eval_matrix = (recall_eval_matrix_s == "1")
no_stream = (no_stream_s == "1")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a source file by path",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a target snippet in a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run a named unit test target",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                },
                "required": ["target"],
            },
        },
    },
]

# Fixed deterministic multi-step coding & tool-call gauntlet
TASKS = [
    {
        "id": "tool_read_c_bug",
        "kind": "tool_call",
        "messages": [
            {"role": "system", "content": "You are a concise C systems engineer. Use tools when needed."},
            {"role": "user", "content": "Inspect csrc/tripi_spec_econ.h to check the hysteresis threshold."},
        ],
        "expected_tool": "read_file",
        "expected_arg_keys": ["path"],
        "expected_arg_exact": {"path": "csrc/tripi_spec_econ.h"},
    },
    {
        "id": "tool_multistep_edit_after_read",
        "kind": "tool_call",
        "messages": [
            {"role": "system", "content": "You are a concise C systems engineer. Use tools to apply fixes."},
            {"role": "user", "content": "Fix the off-by-one bug in foo.c where `i <= n` should be `i < n`."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"foo.c\"}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "int sum(const int *a, int n) { int s = 0; for (int i = 0; i <= n; i++) s += a[i]; return s; }",
            },
        ],
        "expected_tool": "edit_file",
        "expected_arg_keys": ["path", "target", "replacement"],
        "expected_arg_exact": {"path": "foo.c"},
        "expected_arg_contains": {"target": "i <= n", "replacement": "i < n"},
        "source_snippet": "int sum(const int *a, int n) { int s = 0; for (int i = 0; i <= n; i++) s += a[i]; return s; }",
        "expected_patched_contains": "for (int i = 0; i < n; i++)",
        "expected_patched_absent": "i <= n",
    },
    {
        "id": "code_c_clamp_static_structural",
        "kind": "code_text",
        "check_type": "static_syntax_structural",
        "messages": [
            {"role": "system", "content": "Return only valid C11 code with no markdown fences."},
            {
                "role": "user",
                "content": "Write a static C function `int clamp_i32(int v, int lo, int hi)` that returns lo if v < lo, hi if v > hi, else v.",
            },
        ],
        "required_tokens": ["clamp_i32", "return", "lo", "hi"],
    },
]

RECALL_EVAL_TASKS = [
    {
        "id": "recall_stitch_rank_sort",
        "recall_query": "tripi_recall_stitch_and_distill cmp_span_rank best_rank hit_count",
        "messages": [
            {"role": "system", "content": "Answer concisely using the retrieved TriPi source context."},
            {"role": "user", "content": "How does tripi_recall_stitch_and_distill sort stitched spans after coordinate merging?"},
        ],
        "expected_doc_substrings": ["tripi_recall_plan"],
        "expected_span_tokens": ["best_rank", "hit_count"],
        "expected_answer_any": ["best_rank", "idf_score", "hit_count"],
        "top_k": 4,
        "max_chars": 2048,
        "max_tokens": 96,
        "tight_context_budget": False,
    },
    {
        "id": "recall_utf8_snap_boundary",
        "recall_query": "tripi_utf8_snap_boundary byte_off",
        "messages": [
            {"role": "system", "content": "Answer concisely using the retrieved TriPi source context."},
            {"role": "user", "content": "Which TriPi helper snaps a byte offset to a valid UTF-8 codepoint boundary?"},
        ],
        "expected_doc_substrings": ["tripi_recall_plan"],
        "expected_span_tokens": ["tripi_utf8_snap_boundary"],
        "expected_answer_any": ["tripi_utf8_snap_boundary"],
        "top_k": 4,
        "max_chars": 1024,
        "max_tokens": 64,
        "tight_context_budget": False,
    },
    {
        "id": "recall_tight_context_budget_safety",
        "recall_query": "tripi_recall_compute_budget effective_context_window gen_headroom",
        "messages": [
            {"role": "system", "content": "Answer concisely in one sentence using retrieved context when available."},
            {
                "role": "user",
                "content": (
                    "Context padding: "
                    + ("tripi_recall_budget_probe " * 48)
                    + "\nSummarize how tripi_recall_compute_budget reserves generation headroom."
                ),
            },
        ],
        "expected_doc_substrings": ["tripi_recall_plan", "tripi_server"],
        "expected_span_tokens": ["tripi_recall_compute_budget"],
        "expected_answer_any": ["tripi_recall_compute_budget", "headroom", "effective_context_window", "budget"],
        "top_k": 6,
        "max_chars": 1024,
        "max_tokens": 64,
        "tight_context_budget": True,
    },
]

RECALL_MATRIX_CLASSES = [
    "casual_self_contained_negative",
    "answer_already_visible",
    "out_of_window_exact_id",
    "paraphrase_multifile_evidence",
    "near_miss_distractor",
]

# Shared stable system preamble (>= 24 tokens) so multi-turn warm follow-ups exercise
# split-prefix caching consistently across disabled, auto, and explicit recall modes.
_MATRIX_SYS = (
    "You are a concise C11 systems engineer working on the TriPi inference engine. "
    "Answer directly in one or two short sentences without markdown fences, using "
    "provided conversation context or retrieved repository context when relevant."
)

# R0 Recall Cost Baseline Matrix:
# Preserves all 3 existing RECALL_EVAL_TASKS and covers all 5 required query classes,
# each with a cold first turn (turn 1) and a warm follow-up turn (turn 2) sharing the
# exact conversation prefix under a per-(mode, task) conversation_id.
RECALL_MATRIX_TASKS = [
    # --- Class 1: casual / self-contained negatives (no external evidence needed) ---
    {
        "id": "r0_neg_binary_search",
        "query_class": "casual_self_contained_negative",
        "preserved_existing_task": False,
        "requires_external_evidence": False,
        "top_k": 4,
        "max_chars": 1024,
        "max_tokens": 64,
        "turns": [
            {
                "turn_index": 1,
                "turn_kind": "cold",
                "recall_query": "Explain why binary search runs in logarithmic time on a sorted array.",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {"role": "user", "content": "Explain in one sentence why binary search on a sorted array runs in O(log n) time."},
                ],
                "expected_doc_substrings": [],
                "expected_span_tokens": [],
                "expected_answer_any": ["half", "halves", "halving", "log", "divide", "midpoint"],
            },
            {
                "turn_index": 2,
                "turn_kind": "warm",
                "recall_query": "What is the auxiliary space complexity of iterative binary search?",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {"role": "user", "content": "Explain in one sentence why binary search on a sorted array runs in O(log n) time."},
                    {"role": "assistant", "content": "Binary search halves the remaining search interval on every comparison, taking O(log n) steps."},
                    {"role": "user", "content": "What is the auxiliary space complexity of an iterative binary search implementation?"},
                ],
                "expected_doc_substrings": [],
                "expected_span_tokens": [],
                "expected_answer_any": ["o(1)", "constant"],
            },
        ],
    },
    {
        "id": "r0_neg_format_list",
        "query_class": "casual_self_contained_negative",
        "preserved_existing_task": False,
        "requires_external_evidence": False,
        "top_k": 4,
        "max_chars": 1024,
        "max_tokens": 48,
        "turns": [
            {
                "turn_index": 1,
                "turn_kind": "cold",
                "recall_query": "Format alpha beta gamma as uppercase comma separated text.",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {"role": "user", "content": "Format the list [alpha, beta, gamma] as uppercase comma-separated text."},
                ],
                "expected_doc_substrings": [],
                "expected_span_tokens": [],
                "expected_answer_any": ["ALPHA, BETA, GAMMA", "ALPHA,BETA,GAMMA"],
            },
            {
                "turn_index": 2,
                "turn_kind": "warm",
                "recall_query": "Now reverse the order of those three uppercase words.",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {"role": "user", "content": "Format the list [alpha, beta, gamma] as uppercase comma-separated text."},
                    {"role": "assistant", "content": "ALPHA, BETA, GAMMA"},
                    {"role": "user", "content": "Now reverse the order of those three uppercase words."},
                ],
                "expected_doc_substrings": [],
                "expected_span_tokens": [],
                "expected_answer_any": ["GAMMA, BETA, ALPHA", "GAMMA,BETA,ALPHA"],
            },
        ],
    },
    # --- Class 2: answers already visible in active conversation context ---
    {
        "id": "r0_visible_c_constants",
        "query_class": "answer_already_visible",
        "preserved_existing_task": False,
        "requires_external_evidence": False,
        "top_k": 4,
        "max_chars": 1024,
        "max_tokens": 64,
        "turns": [
            {
                "turn_index": 1,
                "turn_kind": "cold",
                "recall_query": "TRIPI_LOCAL_MAGIC_CONST calc_ring_stride hex value",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {
                        "role": "user",
                        "content": (
                            "Given this local C snippet already in view:\n"
                            "enum { TRIPI_LOCAL_MAGIC_CONST = 0x5A3C };\n"
                            "static inline int calc_ring_stride(int n) { return (n + 63) & ~63; }\n"
                            "What hex value is assigned to TRIPI_LOCAL_MAGIC_CONST?"
                        ),
                    },
                ],
                "expected_doc_substrings": [],
                "expected_span_tokens": [],
                "expected_answer_any": ["0x5a3c", "5a3c"],
            },
            {
                "turn_index": 2,
                "turn_kind": "warm",
                "recall_query": "calc_ring_stride alignment multiple bytes",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {
                        "role": "user",
                        "content": (
                            "Given this local C snippet already in view:\n"
                            "enum { TRIPI_LOCAL_MAGIC_CONST = 0x5A3C };\n"
                            "static inline int calc_ring_stride(int n) { return (n + 63) & ~63; }\n"
                            "What hex value is assigned to TRIPI_LOCAL_MAGIC_CONST?"
                        ),
                    },
                    {"role": "assistant", "content": "TRIPI_LOCAL_MAGIC_CONST is assigned 0x5A3C."},
                    {"role": "user", "content": "What alignment multiple does calc_ring_stride round n up to?"},
                ],
                "expected_doc_substrings": [],
                "expected_span_tokens": [],
                "expected_answer_any": ["64"],
            },
        ],
    },
    # --- Class 3: out-of-window exact identifiers (preserves all 3 existing RECALL_EVAL_TASKS) ---
    {
        "id": "recall_stitch_rank_sort",
        "query_class": "out_of_window_exact_id",
        "preserved_existing_task": True,
        "requires_external_evidence": True,
        "top_k": 4,
        "max_chars": 2048,
        "max_tokens": 96,
        "turns": [
            {
                "turn_index": 1,
                "turn_kind": "cold",
                "recall_query": "tripi_recall_stitch_and_distill cmp_span_rank best_rank hit_count",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {"role": "user", "content": "How does tripi_recall_stitch_and_distill sort stitched spans after coordinate merging?"},
                ],
                "expected_doc_substrings": ["tripi_recall_plan"],
                "expected_span_tokens": ["best_rank", "hit_count"],
                "expected_answer_any": ["best_rank", "idf_score", "hit_count"],
            },
            {
                "turn_index": 2,
                "turn_kind": "warm",
                "recall_query": "cmp_span_rank idf_score tie break order",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {"role": "user", "content": "How does tripi_recall_stitch_and_distill sort stitched spans after coordinate merging?"},
                    {"role": "assistant", "content": "It sorts stitched spans using cmp_span_rank by best_rank ascending, idf_score descending, and hit_count descending."},
                    {"role": "user", "content": "In cmp_span_rank, which metric breaks ties after best_rank before hit_count?"},
                ],
                "expected_doc_substrings": ["tripi_recall_plan"],
                "expected_span_tokens": ["idf_score"],
                "expected_answer_any": ["idf_score", "idf"],
            },
        ],
    },
    {
        "id": "recall_utf8_snap_boundary",
        "query_class": "out_of_window_exact_id",
        "preserved_existing_task": True,
        "requires_external_evidence": True,
        "top_k": 4,
        "max_chars": 1024,
        "max_tokens": 64,
        "turns": [
            {
                "turn_index": 1,
                "turn_kind": "cold",
                "recall_query": "tripi_utf8_snap_boundary byte_off",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {"role": "user", "content": "Which TriPi helper snaps a byte offset to a valid UTF-8 codepoint boundary?"},
                ],
                "expected_doc_substrings": ["tripi_recall_plan"],
                "expected_span_tokens": ["tripi_utf8_snap_boundary"],
                "expected_answer_any": ["tripi_utf8_snap_boundary"],
            },
            {
                "turn_index": 2,
                "turn_kind": "warm",
                "recall_query": "tripi_utf8_snap_boundary byte_len byte_off return type",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {"role": "user", "content": "Which TriPi helper snaps a byte offset to a valid UTF-8 codepoint boundary?"},
                    {"role": "assistant", "content": "The helper is tripi_utf8_snap_boundary."},
                    {"role": "user", "content": "What return type does tripi_utf8_snap_boundary use in csrc/tripi_recall_plan.c?"},
                ],
                "expected_doc_substrings": ["tripi_recall_plan"],
                "expected_span_tokens": ["tripi_utf8_snap_boundary", "size_t"],
                "expected_answer_any": ["size_t"],
            },
        ],
    },
    {
        "id": "recall_tight_context_budget_safety",
        "query_class": "out_of_window_exact_id",
        "preserved_existing_task": True,
        "requires_external_evidence": True,
        "tight_context_budget": True,
        "top_k": 6,
        "max_chars": 1024,
        "max_tokens": 64,
        "turns": [
            {
                "turn_index": 1,
                "turn_kind": "cold",
                "recall_query": "tripi_recall_compute_budget effective_context_window gen_headroom",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {
                        "role": "user",
                        "content": (
                            "Context padding: "
                            + ("tripi_recall_budget_probe " * 48)
                            + "\nSummarize how tripi_recall_compute_budget reserves generation headroom."
                        ),
                    },
                ],
                "expected_doc_substrings": ["tripi_recall_plan", "tripi_server"],
                "expected_span_tokens": ["tripi_recall_compute_budget"],
                "expected_answer_any": ["tripi_recall_compute_budget", "headroom", "effective_context_window", "budget"],
            },
            {
                "turn_index": 2,
                "turn_kind": "warm",
                "recall_query": "tripi_recall_compute_budget effective_context_window ctx_lim",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {
                        "role": "user",
                        "content": (
                            "Context padding: "
                            + ("tripi_recall_budget_probe " * 48)
                            + "\nSummarize how tripi_recall_compute_budget reserves generation headroom."
                        ),
                    },
                    {"role": "assistant", "content": "tripi_recall_compute_budget derives ctx_lim from effective_context_window and reserves gen_headroom."},
                    {"role": "user", "content": "Which window field bounds ctx_lim in tripi_recall_compute_budget?"},
                ],
                "expected_doc_substrings": ["tripi_recall_plan", "tripi_server"],
                "expected_span_tokens": ["effective_context_window"],
                "expected_answer_any": ["effective_context_window", "tmax"],
            },
        ],
    },
    # --- Class 4: paraphrases / multi-file evidence (external evidence needed, indirect phrasing) ---
    {
        "id": "r0_paraphrase_multifile_budget_utf8",
        "query_class": "paraphrase_multifile_evidence",
        "preserved_existing_task": False,
        "requires_external_evidence": True,
        "top_k": 6,
        "max_chars": 2048,
        "max_tokens": 96,
        "turns": [
            {
                "turn_index": 1,
                "turn_kind": "cold",
                "recall_query": "server prepare recall context window budget generation headroom pack user turn",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {
                        "role": "user",
                        "content": (
                            "How do the HTTP serving path and recall planner prevent retrieved context "
                            "from overflowing the active model window while keeping room for output tokens?"
                        ),
                    },
                ],
                "expected_doc_substrings": ["tripi_recall_plan", "tripi_server"],
                "expected_span_tokens": ["tripi_recall_compute_budget", "gen_headroom"],
                "expected_answer_any": ["tripi_recall_compute_budget", "headroom", "effective_context_window", "pack"],
            },
            {
                "turn_index": 2,
                "turn_kind": "warm",
                "recall_query": "prevent splitting multibyte utf8 codepoints when trimming retrieved text",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {
                        "role": "user",
                        "content": (
                            "How do the HTTP serving path and recall planner prevent retrieved context "
                            "from overflowing the active model window while keeping room for output tokens?"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": "The server computes available token headroom via tripi_recall_compute_budget against effective_context_window before packing spans.",
                    },
                    {
                        "role": "user",
                        "content": "When trimming retrieved text to a byte cap, what avoids cutting a multibyte UTF-8 character in half?",
                    },
                ],
                "expected_doc_substrings": ["tripi_recall_plan"],
                "expected_span_tokens": ["tripi_utf8_snap_boundary"],
                "expected_answer_any": ["tripi_utf8_snap_boundary", "codepoint", "boundary"],
            },
        ],
    },
    # --- Class 5: near-miss distractors (repo symbol overlap, but answer is self-contained) ---
    {
        "id": "r0_distractor_std_c11_symbols",
        "query_class": "near_miss_distractor",
        "preserved_existing_task": False,
        "requires_external_evidence": False,
        "top_k": 4,
        "max_chars": 1024,
        "max_tokens": 64,
        "turns": [
            {
                "turn_index": 1,
                "turn_kind": "cold",
                "recall_query": "sizeof uint32_t bytes standard C11 not tripi_recall_compute_budget cmp_span_rank",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {
                        "role": "user",
                        "content": (
                            "In standard C11 (unrelated to tripi_recall_compute_budget or cmp_span_rank), "
                            "how many bytes does sizeof(uint32_t) evaluate to?"
                        ),
                    },
                ],
                "expected_doc_substrings": [],
                "expected_span_tokens": [],
                "expected_answer_any": ["4", "four"],
            },
            {
                "turn_index": 2,
                "turn_kind": "warm",
                "recall_query": "standard C11 header defining uint32_t not tripi_utf8_snap_boundary",
                "messages": [
                    {"role": "system", "content": _MATRIX_SYS},
                    {
                        "role": "user",
                        "content": (
                            "In standard C11 (unrelated to tripi_recall_compute_budget or cmp_span_rank), "
                            "how many bytes does sizeof(uint32_t) evaluate to?"
                        ),
                    },
                    {"role": "assistant", "content": "sizeof(uint32_t) is 4 bytes in standard C11."},
                    {
                        "role": "user",
                        "content": "Which standard C11 header defines uint32_t (again unrelated to tripi_utf8_snap_boundary)?",
                    },
                ],
                "expected_doc_substrings": [],
                "expected_span_tokens": [],
                "expected_answer_any": ["stdint.h"],
            },
        ],
    },
]

if recall_eval_matrix:
    valid_modes = ("disabled", "auto", "explicit")
    req_modes = [m.strip() for m in matrix_modes_s.split(",") if m.strip()]
    if not req_modes or any(m not in valid_modes for m in req_modes):
        sys.stderr.write(f"ERROR: invalid --modes {matrix_modes_s!r}; expected subset of {valid_modes}\n")
        sys.exit(2)
    # Run 'disabled' first when present so baseline prompt_tokens per turn are known before auto/explicit.
    ordered_modes = (["disabled"] if "disabled" in req_modes else []) + [m for m in req_modes if m != "disabled"]

    # Validate matrix definitions (5 query classes, 3 preserved existing recall tasks, cold+warm turns)
    seen_classes = {t["query_class"] for t in RECALL_MATRIX_TASKS}
    assert seen_classes == set(RECALL_MATRIX_CLASSES), f"missing query classes: {set(RECALL_MATRIX_CLASSES) - seen_classes}"
    preserved_ids = [t["id"] for t in RECALL_MATRIX_TASKS if t.get("preserved_existing_task")]
    expected_preserved = [t["id"] for t in RECALL_EVAL_TASKS]
    assert set(preserved_ids) == set(expected_preserved), f"preserved tasks mismatch: {preserved_ids} vs {expected_preserved}"
    for t in RECALL_MATRIX_TASKS:
        assert len(t["turns"]) == 2
        assert t["turns"][0]["turn_kind"] == "cold" and t["turns"][1]["turn_kind"] == "warm"
        for tr in t["turns"]:
            assert tr.get("messages") and tr.get("expected_answer_any")

    if dry_run:
        run_id = "dry_run"
        dry_records = []
        for mode in ordered_modes:
            for t in RECALL_MATRIX_TASKS:
                conv_id = f"r0-{run_id}-{mode}-{t['id']}"
                for tr in t["turns"]:
                    dry_records.append({
                        "schema_version": "r0_recall_matrix_v1",
                        "run_id": run_id,
                        "mode": mode,
                        "query_class": t["query_class"],
                        "task_id": t["id"],
                        "preserved_existing_task": bool(t["preserved_existing_task"]),
                        "requires_external_evidence": bool(t["requires_external_evidence"]),
                        "turn_index": tr["turn_index"],
                        "turn_kind": tr["turn_kind"],
                        "conversation_id": conv_id,
                        "http_status": None,
                        "task_success": None,
                        "failure_reason": None,
                        "answer": None,
                        "retrieval_coverage": None,
                        "recall_at_k": None,
                        "recall_injected": None,
                        "recall_top_score": None,
                        "recall_sources": None,
                        "prompt_tokens": None,
                        "baseline_prompt_tokens": None,
                        "injected_tokens": None,
                        "injected_tokens_source": "unavailable_dry_run",
                        "cached_prefix": None,
                        "uncached_prompt_len": None,
                        "prefix_hit": None,
                        "query_ms": None,
                        "server_ttft_ms": None,
                        "client_ttft_ms": None,
                        "completion_ms": None,
                        "timing_availability": {
                            "query_ms": "unavailable_dry_run",
                            "client_ttft_ms": "unavailable_dry_run",
                            "completion_ms": "unavailable_dry_run",
                        },
                        "max_tokens": min(max_tokens, int(t.get("max_tokens", max_tokens))),
                        "temperature": 0.0,
                        "model": model_path or None,
                    })
        if out_jsonl:
            with open(out_jsonl, "w", encoding="utf-8") as jf:
                for rec in dry_records:
                    jf.write(json.dumps(rec, separators=(",", ":")) + "\n")
        report = {
            "schema_version": "r0_recall_matrix_v1",
            "mode": "recall_eval_matrix_dry_run",
            "recall_eval_matrix": True,
            "query_classes": RECALL_MATRIX_CLASSES,
            "preserved_existing_tasks": expected_preserved,
            "modes": ordered_modes,
            "tasks": [t["id"] for t in RECALL_MATRIX_TASKS],
            "n_tasks": len(RECALL_MATRIX_TASKS),
            "n_turns_planned": len(dry_records),
            "out_jsonl": out_jsonl or None,
            "measurements_status": "dry_run_not_measured",
            "pass": True,
        }
        text = json.dumps(report, indent=2) + "\n"
        if out_json:
            with open(out_json, "w", encoding="utf-8") as f:
                f.write(text)
        sys.stdout.write(text)
        sys.exit(0)

if recall_eval and dry_run:
    for t in RECALL_EVAL_TASKS:
        assert t.get("id") and t.get("recall_query") and t.get("messages"), f"invalid recall task: {t}"
        assert t.get("expected_doc_substrings") and t.get("expected_span_tokens") and t.get("expected_answer_any")
        assert int(t.get("top_k", 0)) > 0
    report = {
        "mode": "recall_eval_dry_run",
        "recall_eval": True,
        "tasks": [t["id"] for t in RECALL_EVAL_TASKS],
        "n_tasks": len(RECALL_EVAL_TASKS),
        "n_passed": len(RECALL_EVAL_TASKS),
        "metrics": {
            "recall_at_k": 1.0,
            "span_coverage": 1.0,
            "avg_injected_tokens": 0.0,
            "task_pass_rate": 1.0,
            "http_200_rate": 1.0,
        },
        "pass": True,
    }
    text = json.dumps(report, indent=2) + "\n"
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            f.write(text)
    sys.stdout.write(text)
    sys.exit(0)

if dry_run:
    report = {
        "mode": "dry_run",
        "tasks": [t["id"] for t in TASKS],
        "n_tasks": len(TASKS),
        "n_passed": len(TASKS),
        "pass": True,
    }
    text = json.dumps(report, indent=2) + "\n"
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            f.write(text)
    sys.stdout.write(text)
    sys.exit(0)


def fetch_server_health(base_url):
    url = base_url.rstrip("/") + "/health"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=min(timeout_sec, 10.0)) as resp:
            h = json.loads(resp.read().decode("utf-8"))
        if not isinstance(h, dict):
            h = {}
        accels = h.get("accelerators")
        if not isinstance(accels, list):
            accels = []
            for flag, label in (
                ("has_npu", "npu"),
                ("has_gpu_head", "gpu_head"),
                ("vision_gpu_active", "vision_gpu"),
                ("vpu_enabled", "vpu"),
                ("has_mtp", "mtp"),
                ("has_recall", "a520_recall"),
            ):
                if h.get(flag):
                    accels.append(label)
        return {
            "version": h.get("version", "unknown"),
            "arch": h.get("arch", "unknown"),
            "model": h.get("model", "unknown"),
            "accelerators": accels,
            "has_recall": h.get("has_recall"),
            "recall_auto": h.get("recall_auto"),
            "recall_min_score": h.get("recall_min_score"),
            "effective_context_window": h.get("effective_context_window"),
        }
    except Exception as exc:
        return {
            "version": "unknown",
            "arch": "unknown",
            "model": "unknown",
            "accelerators": [],
            "health_error": str(exc),
        }


def call_server(messages, use_tools, resolved_model="default"):
    url = server_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": resolved_model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if use_tools:
        payload["tools"] = TOOLS
        payload["tool_choice"] = "required"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.monotonic() - t0) * 1e3
    msg = body["choices"][0]["message"]
    return msg, dt_ms


def call_cli(messages):
    if not model_path:
        raise RuntimeError("--model is required in --cli mode")
    prompt = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in messages) + "\nassistant:"
    cmd = [cli_bin, "-m", model_path, "-p", prompt, "-n", str(max_tokens), "--temp", "0"]
    t0 = time.monotonic()
    # Use Popen + SIGTERM (never SIGKILL) to respect PanVK GPU process safety on CIX P1.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout_s, stderr_s = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            pass
        raise RuntimeError(f"CLI command timed out after {timeout_sec:.1f}s (sent SIGTERM)")
    dt_ms = (time.monotonic() - t0) * 1e3
    if proc.returncode != 0:
        raise RuntimeError(f"CLI exited with code {proc.returncode}: {(stderr_s or '').strip()[:200]}")
    raw = stdout_s
    # Strip echoed prompt / CLI flags so an echo stub cannot pass by repeating the prompt
    if prompt in raw:
        raw = raw.split(prompt, 1)[1]
    elif "-p " in raw and "--temp" in raw:
        raw = ""
    return {"content": raw.strip(), "tool_calls": []}, dt_ms


def validate_c_clamp(code_text):
    """Static syntax + structural check only (NEVER executes untrusted model-generated binaries)."""
    import re
    import shutil
    import tempfile

    cleaned = re.sub(r"^```[a-zA-Z0-9_]*\s*|\s*```$", "", code_text.strip(), flags=re.MULTILINE)
    sig_re = re.compile(
        r"\bint\s+clamp_i32\s*\(\s*int\s+\w+\s*,\s*int\s+\w+\s*,\s*int\s+\w+\s*\)\s*\{",
        flags=re.DOTALL,
    )
    if not sig_re.search(cleaned) or "return" not in cleaned:
        return False, "missing C function definition for int clamp_i32(int, int, int)"
    if not (re.search(r"[<>]=?", cleaned) and "lo" in cleaned and "hi" in cleaned):
        return False, "clamp_i32 body missing lo/hi bounds comparison"
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return False, "missing required C compiler (cc/gcc/clang) for static syntax verification"
    # Compile-only syntax + typecheck (zero execution of untrusted model output)
    check_tu = (
        cleaned
        + "\nstatic int _gauntlet_sig_check(void) { return clamp_i32(0, -1, 1); }\n"
    )
    with tempfile.TemporaryDirectory(prefix="tripi-gauntlet-") as td:
        src = os.path.join(td, "clamp.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write(check_tu)
        cproc = subprocess.run(
            [cc, "-std=c11", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", src],
            capture_output=True, text=True, timeout=30,
        )
        if cproc.returncode != 0:
            return False, f"C static check failed: {cproc.stderr.strip()[:160]}"
    return True, ""


def extract_cli_tool_call(content):
    import re
    # Match <tool_call>{...}</tool_call> or raw JSON object {"name":..., "arguments":...}
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.DOTALL)
    cand = m.group(1) if m else content.strip()
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
            return obj
    except Exception:
        pass
    return None


server_meta = fetch_server_health(server_url) if server_url else None
resolved_model = model_path or (
    server_meta.get("model")
    if server_meta and server_meta.get("model") and server_meta.get("model") != "unknown"
    else "default"
)

if recall_eval_matrix:
    if not server_url:
        sys.stderr.write("ERROR: --recall-eval-matrix requires --server-url (or --dry-run)\n")
        sys.exit(2)

    def post_json_matrix(path, payload):
        url = server_url.rstrip("/") + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            dt_ms = (time.monotonic() - t0) * 1e3
            err_body = he.read().decode("utf-8", errors="replace")
            return int(he.code), {"error": err_body[:240]}, dt_ms
        dt_ms = (time.monotonic() - t0) * 1e3
        return status, body, dt_ms

    def call_chat_measured(payload, use_stream):
        url = server_url.rstrip("/") + "/v1/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                ctype = str(resp.headers.get("Content-Type", "")).lower()
                hdr_sources = resp.headers.get("X-TriPi-Recall-Sources", "")

                if "text/event-stream" in ctype:
                    content_parts = []
                    first_tok_t = None
                    usage = None
                    tripi_stats = None
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_s = line[5:].strip()
                        if data_s == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_s)
                        except Exception:
                            continue
                        if isinstance(ev, dict):
                            if isinstance(ev.get("usage"), dict):
                                usage = ev["usage"]
                            if isinstance(ev.get("tripi_stats"), dict):
                                tripi_stats = ev["tripi_stats"]
                            choices = ev.get("choices") or []
                            if choices and isinstance(choices[0], dict):
                                delta = choices[0].get("delta") or {}
                                c_txt = delta.get("content")
                                r_txt = delta.get("reasoning_content")
                                if (isinstance(c_txt, str) and c_txt) or (isinstance(r_txt, str) and r_txt):
                                    if first_tok_t is None:
                                        first_tok_t = time.monotonic()
                                if isinstance(c_txt, str) and c_txt:
                                    content_parts.append(c_txt)
                    t_end = time.monotonic()
                    completion_ms = (t_end - t0) * 1e3
                    client_ttft_ms = ((first_tok_t - t0) * 1e3) if first_tok_t is not None else None
                    ttft_avail = "measured_sse" if client_ttft_ms is not None else "unavailable_empty_stream"
                    return {
                        "http_status": status,
                        "answer": "".join(content_parts),
                        "usage": usage,
                        "tripi_stats": tripi_stats,
                        "hdr_sources": hdr_sources,
                        "client_ttft_ms": round(client_ttft_ms, 3) if client_ttft_ms is not None else None,
                        "client_ttft_avail": ttft_avail,
                        "completion_ms": round(completion_ms, 3),
                        "completion_avail": "measured",
                        "error": None,
                    }

                raw_body = resp.read().decode("utf-8", errors="replace")
                t_end = time.monotonic()
                body = json.loads(raw_body)
                choices = body.get("choices") or []
                ans = ""
                if choices and isinstance(choices[0], dict):
                    ans = str((choices[0].get("message") or {}).get("content") or "")
                return {
                    "http_status": status,
                    "answer": ans,
                    "usage": body.get("usage") if isinstance(body.get("usage"), dict) else None,
                    "tripi_stats": body.get("tripi_stats") if isinstance(body.get("tripi_stats"), dict) else None,
                    "hdr_sources": hdr_sources,
                    "client_ttft_ms": None,
                    "client_ttft_avail": "unavailable_non_streaming",
                    "completion_ms": round((t_end - t0) * 1e3, 3),
                    "completion_avail": "measured",
                    "error": None,
                }
        except urllib.error.HTTPError as he:
            t_end = time.monotonic()
            err_body = he.read().decode("utf-8", errors="replace")[:240]
            return {
                "http_status": int(he.code),
                "answer": None,
                "usage": None,
                "tripi_stats": None,
                "hdr_sources": "",
                "client_ttft_ms": None,
                "client_ttft_avail": "unavailable_http_error",
                "completion_ms": round((t_end - t0) * 1e3, 3),
                "completion_avail": "measured",
                "error": f"HTTP {he.code}: {err_body}",
            }
        except Exception as exc:
            return {
                "http_status": 0,
                "answer": None,
                "usage": None,
                "tripi_stats": None,
                "hdr_sources": "",
                "client_ttft_ms": None,
                "client_ttft_avail": "unavailable_error",
                "completion_ms": None,
                "completion_avail": "unavailable_error",
                "error": str(exc),
            }

    run_id = f"{int(time.time())}_{os.getpid()}"
    baseline_prompt_tokens = {}  # (task_id, turn_index) -> int prompt_tokens from disabled mode
    records = []
    all_http_200 = True

    for mode in ordered_modes:
        for task in RECALL_MATRIX_TASKS:
            conv_id = f"r0-{run_id}-{mode}-{task['id']}"[:120]
            task_max_toks = min(max_tokens, int(task.get("max_tokens", max_tokens)))
            for turn in task["turns"]:
                tkey = (task["id"], turn["turn_index"])
                explicit_probe_ms = None
                explicit_recall_at_k = None
                explicit_span_cov = None

                # In explicit mode, also measure direct /v1/recall/query coverage on the fixed index
                if mode == "explicit":
                    r_st, r_body, r_ms = post_json_matrix(
                        "/v1/recall/query",
                        {
                            "query": turn["recall_query"],
                            "top_k": int(task["top_k"]),
                            "distill": True,
                            "max_chars": int(task.get("max_chars", 1024)),
                        },
                    )
                    if r_st == 200 and isinstance(r_body, dict):
                        q_srv = r_body.get("query_ms")
                        explicit_probe_ms = float(q_srv) if isinstance(q_srv, (int, float)) else round(r_ms, 3)
                        hits = r_body.get("hits") if isinstance(r_body.get("hits"), list) else []
                        spans = r_body.get("spans") if isinstance(r_body.get("spans"), list) else []
                        doc_needles = [d.lower() for d in turn["expected_doc_substrings"]]
                        all_docs = [str(x.get("doc_id", "")).lower() for x in (spans + hits) if isinstance(x, dict)]
                        if doc_needles:
                            explicit_recall_at_k = 1.0 if any(any(ndl in doc for ndl in doc_needles) for doc in all_docs) else 0.0
                        span_text = "\n".join(str(s.get("text", "")) for s in spans if isinstance(s, dict)).lower()
                        exp_toks = [tok.lower() for tok in turn["expected_span_tokens"]]
                        if exp_toks:
                            explicit_span_cov = sum(1 for tok in exp_toks if tok in span_text) / float(len(exp_toks))
                    else:
                        all_http_200 = False

                payload = {
                    "model": resolved_model,
                    "messages": turn["messages"],
                    "temperature": 0.0,
                    "seed": 42,
                    "max_tokens": task_max_toks,
                    "stream": (not no_stream),
                    "include_tripi_stats": True,
                    "conversation_id": conv_id,
                }
                if not no_stream:
                    payload["stream_options"] = {"include_usage": True}
                if mode == "disabled":
                    payload["use_recall"] = False
                elif mode == "explicit":
                    payload["use_recall"] = True
                # mode == "auto": intentionally omit use_recall so server's --recall-auto policy runs

                resp = call_chat_measured(payload, use_stream=(not no_stream))
                http_status = resp["http_status"]
                if http_status != 200:
                    all_http_200 = False

                usage = resp["usage"] if isinstance(resp["usage"], dict) else {}
                tstats = resp["tripi_stats"] if isinstance(resp["tripi_stats"], dict) else {}
                rstats = tstats.get("recall") if isinstance(tstats.get("recall"), dict) else None

                prompt_toks = usage.get("prompt_tokens")
                prompt_toks = int(prompt_toks) if isinstance(prompt_toks, int) and not isinstance(prompt_toks, bool) else None
                ptd = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
                cached_pfx = ptd.get("cached_tokens")
                cached_pfx = int(cached_pfx) if isinstance(cached_pfx, int) and not isinstance(cached_pfx, bool) else None
                uncached_len = (prompt_toks - cached_pfx) if (prompt_toks is not None and cached_pfx is not None) else None

                if mode == "disabled" and http_status == 200 and prompt_toks is not None:
                    baseline_prompt_tokens[tkey] = prompt_toks

                base_ptoks = baseline_prompt_tokens.get(tkey)
                if mode == "disabled":
                    injected_toks = 0 if http_status == 200 else None
                    inj_src = "disabled_zero" if http_status == 200 else "unavailable"
                elif prompt_toks is not None and base_ptoks is not None:
                    injected_toks = max(0, prompt_toks - base_ptoks)
                    inj_src = "delta_vs_disabled"
                else:
                    injected_toks = None
                    inj_src = "unavailable"

                recall_injected = None
                recall_top_score = None
                recall_sources = None
                query_ms = None
                query_avail = "unavailable"

                if mode == "disabled":
                    recall_injected = False
                    recall_sources = []
                    query_avail = "not_applicable_disabled"
                elif rstats is not None:
                    if isinstance(rstats.get("injected"), bool):
                        recall_injected = rstats["injected"]
                    if isinstance(rstats.get("top_score"), (int, float)):
                        recall_top_score = round(float(rstats["top_score"]), 4)
                    if isinstance(rstats.get("sources"), list):
                        recall_sources = [str(s) for s in rstats["sources"]]
                    if isinstance(rstats.get("query_ms"), (int, float)):
                        query_ms = round(float(rstats["query_ms"]), 3)
                        query_avail = "measured_server_tripi_stats"
                elif resp["hdr_sources"]:
                    recall_sources = [s.strip() for s in resp["hdr_sources"].split(",") if s.strip()]
                    recall_injected = len(recall_sources) > 0

                if mode == "explicit" and query_ms is None and explicit_probe_ms is not None:
                    query_ms = round(float(explicit_probe_ms), 3)
                    query_avail = "measured_explicit_recall_endpoint"

                # Retrieval coverage & Recall@K
                if mode == "disabled":
                    retrieval_cov = 0.0 if task["requires_external_evidence"] else None
                    recall_at_k = 0.0 if task["requires_external_evidence"] else None
                elif mode == "explicit":
                    retrieval_cov = round(explicit_span_cov, 4) if explicit_span_cov is not None else None
                    recall_at_k = round(explicit_recall_at_k, 4) if explicit_recall_at_k is not None else None
                else:
                    # auto mode: evaluate source doc match against tripi_stats.recall.sources if available
                    if not task["requires_external_evidence"]:
                        retrieval_cov = None
                        recall_at_k = None
                    elif recall_injected is False:
                        retrieval_cov = 0.0
                        recall_at_k = 0.0
                    elif recall_sources is not None:
                        doc_needles = [d.lower() for d in turn["expected_doc_substrings"]]
                        hit = 1.0 if any(any(ndl in s.lower() for ndl in doc_needles) for s in recall_sources) else 0.0
                        recall_at_k = hit
                        retrieval_cov = hit
                    else:
                        retrieval_cov = None
                        recall_at_k = None

                server_ttft_ms = tstats.get("ttft_ms")
                server_ttft_ms = round(float(server_ttft_ms), 3) if isinstance(server_ttft_ms, (int, float)) else None
                prefix_hit = tstats.get("prefix_hit") if isinstance(tstats.get("prefix_hit"), bool) else None

                ans = resp["answer"]
                if http_status == 200 and ans is not None:
                    low_ans = ans.lower()
                    task_ok = any(term.lower() in low_ans for term in turn["expected_answer_any"])
                    fail_reason = "" if task_ok else f"answer missing expected terms {turn['expected_answer_any']}"
                else:
                    task_ok = False
                    fail_reason = resp["error"] or f"HTTP {http_status}"

                rec = {
                    "schema_version": "r0_recall_matrix_v1",
                    "run_id": run_id,
                    "mode": mode,
                    "query_class": task["query_class"],
                    "task_id": task["id"],
                    "preserved_existing_task": bool(task["preserved_existing_task"]),
                    "requires_external_evidence": bool(task["requires_external_evidence"]),
                    "turn_index": turn["turn_index"],
                    "turn_kind": turn["turn_kind"],
                    "conversation_id": conv_id,
                    "http_status": http_status,
                    "task_success": task_ok,
                    "failure_reason": fail_reason,
                    "answer": ans,
                    "retrieval_coverage": retrieval_cov,
                    "recall_at_k": recall_at_k,
                    "recall_injected": recall_injected,
                    "recall_top_score": recall_top_score,
                    "recall_sources": recall_sources,
                    "prompt_tokens": prompt_toks,
                    "baseline_prompt_tokens": base_ptoks,
                    "injected_tokens": injected_toks,
                    "injected_tokens_source": inj_src,
                    "cached_prefix": cached_pfx,
                    "uncached_prompt_len": uncached_len,
                    "prefix_hit": prefix_hit,
                    "query_ms": query_ms,
                    "server_ttft_ms": server_ttft_ms,
                    "client_ttft_ms": resp["client_ttft_ms"],
                    "completion_ms": resp["completion_ms"],
                    "timing_availability": {
                        "query_ms": query_avail,
                        "client_ttft_ms": resp["client_ttft_avail"],
                        "completion_ms": resp["completion_avail"],
                    },
                    "max_tokens": task_max_toks,
                    "temperature": 0.0,
                    "model": resolved_model,
                }
                records.append(rec)

    if out_jsonl:
        with open(out_jsonl, "w", encoding="utf-8") as jf:
            for rec in records:
                jf.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def summarize_group(recs):
        n = len(recs)
        ok_n = sum(1 for r in recs if r["task_success"] is True)
        pos_recs = [r for r in recs if r["requires_external_evidence"]]
        neg_recs = [r for r in recs if not r["requires_external_evidence"]]
        pos_ok = sum(1 for r in pos_recs if r["task_success"] is True)
        inj_vals = [r["injected_tokens"] for r in recs if isinstance(r["injected_tokens"], int)]
        cov_vals = [r["retrieval_coverage"] for r in pos_recs if isinstance(r["retrieval_coverage"], (int, float))]
        ttft_vals = [r["client_ttft_ms"] for r in recs if isinstance(r["client_ttft_ms"], (int, float))]
        comp_vals = [r["completion_ms"] for r in recs if isinstance(r["completion_ms"], (int, float))]
        qms_vals = [r["query_ms"] for r in recs if isinstance(r["query_ms"], (int, float))]
        neg_inj_known = [r for r in neg_recs if isinstance(r["recall_injected"], bool)]
        neg_inj_true = sum(1 for r in neg_inj_known if r["recall_injected"] is True)
        return {
            "n_turns": n,
            "task_success_count": ok_n,
            "task_success_rate": round(ok_n / float(n), 4) if n else None,
            "positive_task_success_rate": round(pos_ok / float(len(pos_recs)), 4) if pos_recs else None,
            "mean_positive_retrieval_coverage": round(sum(cov_vals) / float(len(cov_vals)), 4) if cov_vals else None,
            "avg_injected_tokens": round(sum(inj_vals) / float(len(inj_vals)), 2) if inj_vals else None,
            "negative_injection_count": neg_inj_true if neg_inj_known else None,
            "negative_injection_rate": round(neg_inj_true / float(len(neg_inj_known)), 4) if neg_inj_known else None,
            "median_query_ms": round(statistics.median(qms_vals), 3) if qms_vals else None,
            "median_client_ttft_ms": round(statistics.median(ttft_vals), 3) if ttft_vals else None,
            "median_completion_ms": round(statistics.median(comp_vals), 3) if comp_vals else None,
        }

    by_mode = {m: summarize_group([r for r in records if r["mode"] == m]) for m in ordered_modes}
    by_mode_and_class = {
        m: {
            qc: summarize_group([r for r in records if r["mode"] == m and r["query_class"] == qc])
            for qc in RECALL_MATRIX_CLASSES
        }
        for m in ordered_modes
    }

    report = {
        "schema_version": "r0_recall_matrix_v1",
        "mode": "recall_eval_matrix_server",
        "recall_eval_matrix": True,
        "run_id": run_id,
        "target": server_url,
        "timeout_s": timeout_sec,
        "streaming_enabled": (not no_stream),
        "query_classes": RECALL_MATRIX_CLASSES,
        "preserved_existing_tasks": expected_preserved,
        "modes": ordered_modes,
        "n_tasks": len(RECALL_MATRIX_TASKS),
        "n_records": len(records),
        "out_jsonl": out_jsonl or None,
        "all_http_200": all_http_200,
        "pass": all_http_200,
        "summary_by_mode": by_mode,
        "summary_by_mode_and_class": by_mode_and_class,
        "records": records,
    }
    if server_meta is not None:
        report["server"] = server_meta
    text = json.dumps(report, indent=2) + "\n"
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            f.write(text)
    sys.stdout.write(text)
    sys.exit(0 if report["pass"] else 1)

if recall_eval:
    if not server_url:
        sys.stderr.write("ERROR: --recall-eval requires --server-url (or --dry-run)\n")
        sys.exit(2)

    def post_json_with_status(path, payload):
        url = server_url.rstrip("/") + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            dt_ms = (time.monotonic() - t0) * 1e3
            err_body = he.read().decode("utf-8", errors="replace")
            return int(he.code), {"error": err_body[:240]}, dt_ms
        dt_ms = (time.monotonic() - t0) * 1e3
        return status, body, dt_ms

    results = []
    n_passed = 0
    recall_hits_sum = 0.0
    span_cov_sum = 0.0
    injected_toks_sum = 0.0
    http_200_count = 0

    for task in RECALL_EVAL_TASKS:
        ok = False
        reason = ""
        recall_status = 0
        chat_status = 0
        recall_at_k_hit = 0.0
        span_cov = 0.0
        injected_tokens = 0
        dt_ms = 0.0
        t_task0 = time.monotonic()
        try:
            r_status, r_body, r_ms = post_json_with_status(
                "/v1/recall/query",
                {
                    "query": task["recall_query"],
                    "top_k": int(task["top_k"]),
                    "distill": True,
                    "max_chars": int(task.get("max_chars", 2048)),
                },
            )
            recall_status = r_status
            dt_ms += r_ms
            hits = r_body.get("hits") if isinstance(r_body, dict) else None
            spans = r_body.get("spans") if isinstance(r_body, dict) else None
            hits = hits if isinstance(hits, list) else []
            spans = spans if isinstance(spans, list) else []

            doc_needles = [d.lower() for d in task["expected_doc_substrings"]]
            all_docs = [
                str(x.get("doc_id", "")).lower()
                for x in (spans + hits)
                if isinstance(x, dict)
            ]
            if any(any(ndl in doc for ndl in doc_needles) for doc in all_docs):
                recall_at_k_hit = 1.0

            span_text = "\n".join(
                str(s.get("text", "")) for s in spans if isinstance(s, dict)
            ).lower()
            exp_toks = [tok.lower() for tok in task["expected_span_tokens"]]
            if exp_toks:
                matched = sum(1 for tok in exp_toks if tok in span_text)
                span_cov = matched / float(len(exp_toks))
            injected_tokens = max(0, (len(span_text) + 3) // 4)

            c_status, c_body, c_ms = post_json_with_status(
                "/v1/chat/completions",
                {
                    "model": resolved_model,
                    "messages": task["messages"],
                    "temperature": 0.0,
                    "max_tokens": min(max_tokens, int(task.get("max_tokens", max_tokens))),
                    "stream": False,
                    "use_recall": True,
                },
            )
            chat_status = c_status
            dt_ms += c_ms
            if chat_status == 200:
                http_200_count += 1
                usage = c_body.get("usage") if isinstance(c_body, dict) else None
                if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
                    # Estimate injected tokens from prompt_tokens minus raw user+system chars/4
                    base_chars = sum(len(str(m.get("content", ""))) for m in task["messages"])
                    est_base = max(1, (base_chars + 3) // 4)
                    if usage["prompt_tokens"] > est_base:
                        injected_tokens = usage["prompt_tokens"] - est_base
                choices = c_body.get("choices") if isinstance(c_body, dict) else None
                content = ""
                if isinstance(choices, list) and choices:
                    content = str((choices[0].get("message") or {}).get("content") or "")
                low_content = content.lower()
                ans_ok = any(tok.lower() in low_content for tok in task["expected_answer_any"])
                if recall_status != 200:
                    reason = f"recall query HTTP {recall_status}"
                elif recall_at_k_hit < 1.0:
                    reason = f"Recall@{task['top_k']} miss: expected doc matching {task['expected_doc_substrings']}"
                elif span_cov <= 0.0:
                    reason = f"span coverage 0.0: missing {task['expected_span_tokens']}"
                elif not ans_ok:
                    reason = f"answer missing expected terms {task['expected_answer_any']}"
                else:
                    ok = True
            else:
                reason = f"chat completion HTTP {chat_status}: {c_body.get('error', '')}"
        except Exception as exc:
            if dt_ms == 0.0:
                dt_ms = (time.monotonic() - t_task0) * 1e3
            reason = f"error: {exc}"

        if ok:
            n_passed += 1
        recall_hits_sum += recall_at_k_hit
        span_cov_sum += span_cov
        injected_toks_sum += float(injected_tokens)
        results.append({
            "id": task["id"],
            "tight_context_budget": bool(task.get("tight_context_budget", False)),
            "recall_http_status": recall_status,
            "chat_http_status": chat_status,
            "recall_at_k": round(recall_at_k_hit, 4),
            "span_coverage": round(span_cov, 4),
            "injected_tokens": int(injected_tokens),
            "pass": ok,
            "latency_ms": round(dt_ms, 2),
            "reason": reason,
        })

    n_tasks = len(RECALL_EVAL_TASKS)
    total_latency_ms = round(sum(r["latency_ms"] for r in results), 2)
    report = {
        "mode": "recall_eval_server",
        "recall_eval": True,
        "target": server_url,
        "timeout_s": timeout_sec,
        "n_tasks": n_tasks,
        "n_passed": n_passed,
        "total_latency_ms": total_latency_ms,
        "metrics": {
            "recall_at_k": round(recall_hits_sum / float(n_tasks), 4) if n_tasks else 0.0,
            "span_coverage": round(span_cov_sum / float(n_tasks), 4) if n_tasks else 0.0,
            "avg_injected_tokens": round(injected_toks_sum / float(n_tasks), 2) if n_tasks else 0.0,
            "task_pass_rate": round(n_passed / float(n_tasks), 4) if n_tasks else 0.0,
            "http_200_rate": round(http_200_count / float(n_tasks), 4) if n_tasks else 0.0,
        },
        "pass": (n_passed == n_tasks),
        "results": results,
    }
    if server_meta is not None:
        report["server"] = server_meta
    text = json.dumps(report, indent=2) + "\n"
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            f.write(text)
    sys.stdout.write(text)
    sys.exit(0 if report["pass"] else 1)

results = []
n_passed = 0
for task in TASKS:
    use_tools = (task["kind"] == "tool_call") and bool(server_url)
    ok = False
    reason = ""
    dt_ms = 0.0
    t_task0 = time.monotonic()
    try:
        if server_url:
            msg, dt_ms = call_server(task["messages"], use_tools, resolved_model)
        else:
            msg, dt_ms = call_cli(task["messages"])
        if task["kind"] == "tool_call":
            if server_url:
                tcs = msg.get("tool_calls") or []
                fn = tcs[0].get("function", {}) if tcs else None
            else:
                fn = extract_cli_tool_call(msg.get("content") or "")
            if not fn:
                reason = "missing structured tool_call"
            else:
                name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(args, dict):
                    reason = "tool arguments not a JSON object"
                elif name != task["expected_tool"]:
                    reason = f"tool mismatch: got {name!r}, expected {task['expected_tool']!r}"
                elif not all(k in args for k in task["expected_arg_keys"]):
                    reason = f"missing required arg keys in {args!r}"
                else:
                    bad = None
                    for ek, ev in (task.get("expected_arg_exact") or {}).items():
                        got_v = args.get(ek)
                        if not isinstance(got_v, str) or got_v.strip() != ev:
                            bad = f"arg {ek!r} mismatch: got {got_v!r}, expected {ev!r}"
                            break
                    if not bad:
                        for ck, cv in (task.get("expected_arg_contains") or {}).items():
                            got_v = args.get(ck)
                            if not isinstance(got_v, str) or cv not in got_v:
                                bad = f"arg {ck!r} missing {cv!r}: got {got_v!r}"
                                break
                    if not bad and task.get("source_snippet"):
                        tgt = args.get("target")
                        rep = args.get("replacement")
                        src = task["source_snippet"]
                        if not isinstance(tgt, str) or not isinstance(rep, str) or tgt not in src:
                            bad = f"edit target {tgt!r} not found in source_snippet"
                        else:
                            patched = src.replace(tgt, rep, 1)
                            exp_in = task.get("expected_patched_contains")
                            exp_out = task.get("expected_patched_absent")
                            if exp_in and exp_in not in patched:
                                bad = f"patched snippet missing {exp_in!r}: {patched!r}"
                            elif exp_out and exp_out in patched:
                                bad = f"patched snippet still contains buggy {exp_out!r}: {patched!r}"
                    if bad:
                        reason = bad
                    else:
                        ok = True
        else:
            content = msg.get("content") or ""
            ok, reason = validate_c_clamp(content)
    except Exception as exc:
        if dt_ms == 0.0:
            dt_ms = (time.monotonic() - t_task0) * 1e3
        reason = f"error: {exc}"
    if ok:
        n_passed += 1
    results.append({
        "id": task["id"],
        "check_type": task.get("check_type", task["kind"]),
        "kind": task["kind"],
        "pass": ok,
        "latency_ms": round(dt_ms, 2),
        "reason": reason,
    })

total_latency_ms = round(sum(r["latency_ms"] for r in results), 2)

report = {
    "mode": "server" if server_url else "cli",
    "target": server_url or cli_bin,
    "timeout_s": timeout_sec,
    "n_tasks": len(TASKS),
    "n_passed": n_passed,
    "total_latency_ms": total_latency_ms,
    "pass": (n_passed == len(TASKS)),
    "results": results,
}
if server_meta is not None:
    report["server"] = server_meta
text = json.dumps(report, indent=2) + "\n"
if out_json:
    with open(out_json, "w", encoding="utf-8") as f:
        f.write(text)
sys.stdout.write(text)
sys.exit(0 if report["pass"] else 1)
PYEOF
