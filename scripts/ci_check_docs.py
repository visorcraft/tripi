#!/usr/bin/env python3
"""scripts/ci_check_docs.py - Automated documentation & repository truth sync gate.

Zero external dependencies (Python 3 stdlib only).

Verifies:
  (a) Live host verification manifest counts (scripts/ci_host_suites.sh) match
      AGENTS.md, docs/CI_AND_TESTING.md, and README.md.
  (b) Live csrc/tripi_test.c registration count & mk/sanitize.mk filter count
      match AGENTS.md and docs/CI_AND_TESTING.md.
  (c) csrc/exports/libtripi_engine.map exports strictly the 25 public symbols
      with zero wildcards; libtripi_runtime_int.map and libtripi_v4.map have
      zero wildcards; all Makefile LIB_NAMES export maps hide local symbols,
      have zero bare catch-all/unprefixed wildcards, and leak no internal/test
      hooks.
  (d) bench/scoreboard.json total_models & total_targets match actual JSON
      entries, docs/models/*.md count, and README.md / docs/BENCHMARKS.md /
      docs/models/README.md.
  (e) docs/BENCHMARKS.md matches bench/litert_lm_op6p_results.json verbatim
      (483.28, 549.28, 30.87, 44.2, etc.) and contains ZERO retired legacy
      Python benchmark tables or pre-Pure-C numbers.
  (f) docs/LONG_CONTEXT_AND_RECALL.md documents opt-in --recall-corpus-stats as
      a programmatic lexical counter, separates no_llm retrieval coverage from
      live Pure-C LLM RULER 128K (verified verbatim against
      bench/ruler_128k_pure_c_live_v200.json: 0.44% / 77.19% / 89.47%), and
      reports BOTH unseen blind seeds (20261216 and v441) verbatim from
      bench/ruler_13task_128k_*.json.
  (g) ZERO internal hostnames (e.g. agent-orange) or private LAN URLs anywhere
      in README.md, AGENTS.md, CHANGELOG.md, docs/**/*.md, bench/scoreboard.json,
      or bench/ruler_128k_pure_c_live_v200.json; zero active-arch libtripi_v2 /
      TriPi::v2 claims.
  (h) VERSION == csrc/tripi_version.h (TRIPI_VERSION and MAJOR.MINOR.PATCH).
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys


PUBLIC_ENGINE_ABI_EXPORTS = {
    "tripi_engine_abi_version",
    "tripi_engine_check_abi",
    "tripi_engine_version_string",
    "tripi_abi_config_default",
    "tripi_abi_gen_params_default",
    "tripi_abi_engine_create",
    "tripi_abi_engine_destroy",
    "tripi_abi_engine_reset",
    "tripi_abi_engine_last_error",
    "tripi_abi_engine_info",
    "tripi_abi_engine_resolved_config_json",
    "tripi_abi_registry_count",
    "tripi_abi_registry_name",
    "tripi_abi_engine_prefill",
    "tripi_abi_engine_step",
    "tripi_abi_engine_generate_ids",
    "tripi_abi_free",
    "tripi_abi_config_default_sized",
    "tripi_abi_gen_params_default_sized",
    "tripi_abi_gen_options_default_sized",
    "tripi_abi_engine_generate_ids_ex",
    "tripi_abi_engine_vocab_size",
    "tripi_abi_engine_encode",
    "tripi_abi_engine_decode",
    "tripi_abi_engine_decode_piece",
}

LEGACY_BENCH_FORBIDDEN = [
    (r"##\s+Pure-C baseline 9-target scoreboard", "retired 9-target archived scoreboard"),
    (r"##\s+Reference 13-model llama\.cpp comparison", "retired pre-Pure-C 13-model llama.cpp table"),
    (r"##\s+Backend and workload breakdowns", "retired pre-Pure-C backend breakdowns"),
    (r"##\s+Cooperative inference on 27B dense models", "retired pre-Pure-C 27B cooperative section"),
    (r"##\s+Two concurrent agents", "retired pre-Pure-C two-agent Python section"),
    (r"##\s+NEON stochastic verification", "retired pre-Pure-C NEON stochastic section"),
    (r"##\s+Fleet optimization pass", "retired pre-Pure-C fleet optimization section"),
    (r"NumPy fallbacks", "legacy Python NumPy fallback claim"),
    (r"160\.1\s*/\s*-\s*/\s*137\.0", "legacy mismatched LiteRT-LM numbers (160.1 / - / 137.0)"),
    (r"\b811\.4\b", "retired pre-Pure-C Gemma4 256t number (811.4)"),
    (r"741\.95\s*/\s*88\.47", "retired pre-Pure-C Gemma4 llama.cpp table row"),
    (r"1,165\.01\s*/\s*99\.91", "retired pre-Pure-C ERNIE llama.cpp table row"),
]

INTERNAL_HOST_PATTERNS = [
    (re.compile(r"\bagent-orange\b", re.I), "internal hostname 'agent-orange'"),
    (re.compile(r"\borange-pi-6-plus\.local\b", re.I), "internal mDNS hostname 'orange-pi-6-plus.local'"),
    (
        re.compile(r"https?://(?:10\.|192\.168\.|172\.(?:1[6-9]|2[0-9]|3[0-1])\.)[0-9.]+", re.I),
        "private RFC 1918 LAN URL",
    ),
]

ACTIVE_ARCH_DOCS = [
    "README.md",
    "AGENTS.md",
    "docs/ARCHITECTURE.md",
    "docs/BENCHMARKS.md",
    "docs/C_ABI.md",
    "docs/INSTALLATION.md",
    "docs/LONG_CONTEXT_AND_RECALL.md",
    "docs/MULTIMODAL_AND_SERVING.md",
    "docs/PYTHON.md",
]


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_makefile_tree(root):
    parts = []
    mk_main = os.path.join(root, "Makefile")
    if os.path.isfile(mk_main):
        parts.append(read_text(mk_main))
    mk_dir = os.path.join(root, "mk")
    if os.path.isdir(mk_dir):
        for fn in sorted(os.listdir(mk_dir)):
            if fn.endswith(".mk"):
                parts.append(read_text(os.path.join(mk_dir, fn)))
    return "\n".join(parts)


def extract_py_list_entries(script_text, var_name):
    m = re.search(rf"^{var_name}\s*=\s*\[(.*?)^\]", script_text, re.M | re.S)
    if not m:
        return []
    body = m.group(1)
    return re.findall(r'^\s*\(\s*"([^"]+)"', body, re.M)


def check_a_manifest_sync(root):
    errors = []
    host_script = os.path.join(root, "scripts", "ci_host_suites.sh")
    if not os.path.isfile(host_script):
        return [f"missing {host_script}"], {}

    proc = subprocess.run(
        ["bash", host_script, "--check-manifest-only"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = msg[-1] if msg else f"rc={proc.returncode}"
        errors.append(f"ci_host_suites.sh --check-manifest-only failed: {tail}")

    txt = read_text(host_script)
    make_entries = extract_py_list_entries(txt, "MAKE_MANIFEST")
    sec9_entries = extract_py_list_entries(txt, "SECTION9_MANIFEST")
    standalone_entries = extract_py_list_entries(txt, "STANDALONE_MANIFEST")
    dry_entries = extract_py_list_entries(txt, "DRY_RUN_MANIFEST")
    n_make = len(make_entries)
    n_sec9 = len(sec9_entries)
    n_standalone = len(standalone_entries)
    n_dry = len(dry_entries)
    n_total = n_make + n_sec9 + n_standalone + n_dry

    if n_make == 0 or n_total == 0:
        errors.append("failed to parse manifest arrays from scripts/ci_host_suites.sh")
        return errors, {}

    agents_txt = read_text(os.path.join(root, "AGENTS.md"))
    if not re.search(rf"\*\*{n_total}-entry portable host verification manifest\*\*", agents_txt):
        errors.append(f"AGENTS.md missing '**{n_total}-entry portable host verification manifest**'")
    if not re.search(rf"`{n_make}`\s+Make targets", agents_txt):
        errors.append(f"AGENTS.md missing '`{n_make}` Make targets'")

    ci_doc = read_text(os.path.join(root, "docs", "CI_AND_TESTING.md"))
    if not re.search(rf"\*\*{n_total} manifest entries\*\*", ci_doc):
        errors.append(f"docs/CI_AND_TESTING.md missing '**{n_total} manifest entries**'")
    if not re.search(rf"###\s+2\.1 Make Host Targets \({n_make} Entries\)", ci_doc):
        errors.append(f"docs/CI_AND_TESTING.md missing '### 2.1 Make Host Targets ({n_make} Entries)'")
    if not re.search(rf"^\s*total:\s*{n_total}\b", ci_doc, re.M):
        errors.append(f"docs/CI_AND_TESTING.md gate template missing 'total: {n_total}'")

    # Verify table row count inside §2.1 matches n_make
    m_s21 = re.search(r"###\s+2\.1 Make Host Targets.*?(?=###\s+2\.2)", ci_doc, re.S)
    if m_s21:
        rows = re.findall(r"^\|\s*\d+\s*\|\s*`test-[^`]+`\s*\|", m_s21.group(0), re.M)
        if len(rows) != n_make:
            errors.append(
                f"docs/CI_AND_TESTING.md §2.1 has {len(rows)} Make target rows, expected {n_make}"
            )
    else:
        errors.append("docs/CI_AND_TESTING.md missing §2.1 Make Host Targets table")

    readme_txt = read_text(os.path.join(root, "README.md"))
    if not re.search(rf"`?{n_total}`?-entry portable host manifest", readme_txt) and not re.search(
        rf"\({n_total} entries:\s*{n_make} Make targets", readme_txt
    ):
        errors.append(f"README.md missing synced host manifest count ({n_total} entries / {n_make} Make targets)")

    return errors, {
        "total": n_total,
        "make": n_make,
        "section9": n_sec9,
        "standalone": n_standalone,
        "dry_run": n_dry,
    }


def check_b_board_and_sanitize_counts(root):
    errors = []
    test_c = read_text(os.path.join(root, "csrc", "tripi_test.c"))
    m = re.search(r"TestCase\s+suite\[\]\s*=\s*\{(.*?)\};", test_c, re.S)
    entries = re.findall(r'\{\s*"([^"]+)"\s*,\s*([a-zA-Z0-9_]+)\s*\}', m.group(1)) if m else []
    n_reg = len(entries)

    mk_all = load_makefile_tree(root)
    san_filters = re.findall(r"tripi-test-san\s+--filter\s+([a-zA-Z0-9_]+)", mk_all)
    n_san = len(san_filters)

    if n_reg == 0 or n_san == 0:
        errors.append(f"failed to parse live board counts (tripi_test={n_reg}, sanitize={n_san})")
        return errors, {}

    agents_txt = read_text(os.path.join(root, "AGENTS.md"))
    if not re.search(rf"`{n_reg}`\s+live registered cases", agents_txt):
        errors.append(f"AGENTS.md missing '`{n_reg}` live registered cases'")
    if not re.search(rf"\({n_san}\s+filtered cases\)", agents_txt):
        errors.append(f"AGENTS.md missing '({n_san} filtered cases)'")

    ci_doc = read_text(os.path.join(root, "docs", "CI_AND_TESTING.md"))
    if not re.search(rf"`{n_reg}`\s+registered cases", ci_doc):
        errors.append(f"docs/CI_AND_TESTING.md missing '`{n_reg}` registered cases'")
    if not re.search(rf"^\s*registered_cases:\s*{n_reg}\b", ci_doc, re.M):
        errors.append(f"docs/CI_AND_TESTING.md template missing 'registered_cases: {n_reg}'")
    if not re.search(rf"^\s*filtered_cases:\s*{n_san}\b", ci_doc, re.M):
        errors.append(f"docs/CI_AND_TESTING.md template missing 'filtered_cases: {n_san}'")

    return errors, {"tripi_test_registered": n_reg, "sanitize_filters": n_san}


def check_c_export_maps(root):
    errors = []
    exports_dir = os.path.join(root, "csrc", "exports")
    if not os.path.isdir(exports_dir):
        return [f"missing {exports_dir}"], {}

    mk_all = load_makefile_tree(root)
    joined = re.sub(r"\\\n[ \t]*", " ", mk_all)
    m_libs = re.search(r"^LIB_NAMES\s*:=\s*(.*)$", joined, re.M)
    lib_names = [tok.strip() for tok in m_libs.group(1).split() if tok.strip()] if m_libs else []

    map_files = sorted(glob.glob(os.path.join(exports_dir, "*.map")))
    basenames = {os.path.basename(p) for p in map_files}
    for lib in lib_names:
        exp = f"libtripi_{lib}.map"
        if exp not in basenames:
            errors.append(f"missing export map csrc/exports/{exp} for Makefile LIB_NAMES entry '{lib}'")

    engine_sym_count = 0
    for mp in map_files:
        base = os.path.basename(mp)
        stripped = re.sub(r"/\*.*?\*/", "", read_text(mp), flags=re.S)
        strict_no_wild = base in ("libtripi_engine.map", "libtripi_runtime_int.map", "libtripi_v4.map")
        if not re.search(r"\blocal\s*:\s*\*\s*;", stripped):
            errors.append(f"csrc/exports/{base}: missing explicit 'local: *;' hiding rule")

        glob_matches = list(re.finditer(r"\bglobal\s*:(.*?)(?:\blocal\s*:|\})", stripped, flags=re.S))
        if not glob_matches:
            errors.append(f"csrc/exports/{base}: missing 'global:' section")
            continue

        all_syms = []
        for mg in glob_matches:
            body = mg.group(1)
            if strict_no_wild and ("*" in body or "?" in body):
                errors.append(f"csrc/exports/{base}: wildcard forbidden in global: section")
            syms = [s.strip() for s in re.findall(r"([A-Za-z0-9_*?]+)\s*;", body)]
            if not syms:
                errors.append(f"csrc/exports/{base}: empty 'global:' section")
            for sym in syms:
                if not strict_no_wild and ("*" in sym or "?" in sym):
                    if sym in ("*", "?") or not sym.startswith("tripi_"):
                        errors.append(f"csrc/exports/{base}: unsafe wildcard '{sym}' in global: section")
                if "for_test" in sym or sym.startswith(("tripi_eng_", "tripi_server_", "tripi_sched_")):
                    errors.append(f"csrc/exports/{base}: forbidden internal/test export '{sym}'")
            all_syms.extend(syms)

        if base == "libtripi_engine.map":
            engine_sym_count = len(all_syms)
            got = set(all_syms)
            if engine_sym_count != 25 or len(got) != 25 or got != PUBLIC_ENGINE_ABI_EXPORTS:
                errors.append(
                    f"csrc/exports/libtripi_engine.map must export strictly the 25 public ABI symbols "
                    f"(got {engine_sym_count}, diff={sorted(got ^ PUBLIC_ENGINE_ABI_EXPORTS)})"
                )

    for rel in ("AGENTS.md", "docs/CI_AND_TESTING.md", "docs/C_ABI.md"):
        doc_txt = read_text(os.path.join(root, rel))
        if not re.search(r"`?25`?\s+(?:explicitly named |explicit )?public(?:\s+[`A-Za-z0-9_.-]+)*\s+symbols", doc_txt):
            errors.append(f"{rel} does not document the 25 public symbols of libtripi_engine.map")

    return errors, {"map_files": len(map_files), "engine_public_symbols": engine_sym_count}


def check_d_scoreboard_sync(root):
    errors = []
    sb_path = os.path.join(root, "bench", "scoreboard.json")
    with open(sb_path, "r", encoding="utf-8") as f:
        sb = json.load(f)

    total_models = sb.get("total_models")
    total_targets = sb.get("total_targets")
    models = sb.get("models", [])
    actual_targets = len(models)
    model_dirs = {
        "whisper"
        if m.get("arch") == "whisper"
        else (os.path.dirname(m.get("model_rel_path", "")) or m.get("model_rel_path", ""))
        for m in models
    }
    actual_model_dirs = len(model_dirs)
    model_guides = [
        p for p in glob.glob(os.path.join(root, "docs", "models", "*.md"))
        if os.path.basename(p) != "README.md"
    ]
    actual_guides = len(model_guides)

    if total_targets != actual_targets:
        errors.append(
            f"bench/scoreboard.json total_targets={total_targets} != len(models)={actual_targets}"
        )
    if total_models != actual_model_dirs:
        errors.append(
            f"bench/scoreboard.json total_models={total_models} != distinct model dirs ({actual_model_dirs})"
        )
    if total_models != actual_guides:
        errors.append(
            f"bench/scoreboard.json total_models={total_models} != docs/models/*.md count ({actual_guides})"
        )

    pat = re.compile(rf"`?{total_models}`?\s+models\s*/\s*`?{total_targets}`?\s+targets")
    for rel in ("README.md", "docs/BENCHMARKS.md", "docs/models/README.md"):
        txt = read_text(os.path.join(root, rel))
        if not pat.search(txt):
            errors.append(
                f"{rel} missing synchronized scoreboard count '{total_models} models / {total_targets} targets'"
            )

    return errors, {
        "total_models": total_models,
        "total_targets": total_targets,
        "docs_model_guides": actual_guides,
    }


def check_e_benchmarks_and_litert(root):
    errors = []
    litert_path = os.path.join(root, "bench", "litert_lm_op6p_results.json")
    with open(litert_path, "r", encoding="utf-8") as f:
        lr = json.load(f)

    cli = lr["cli_benchmark_runs3"]
    api = lr["real_text_python_api_7t_ynnpack_128tok"]
    required_verbatim = {
        "7T 256t prefill": f"{cli['cpu_7t_ynnpack_p256_spec_off']['prefill_tps']}",
        "7T 1024t prefill": f"{cli['cpu_7t_ynnpack_p1024_spec_off']['prefill_tps']}",
        "4T 1024t prefill": f"{cli['cpu_4t_fastest_a720_p1024_spec_off']['prefill_tps']}",
        "8T 256t prefill": f"{cli['cpu_8t_ynnpack_p256_spec_off']['prefill_tps']}",
        "7T plain GeoMean": f"{api['spec_off']['gmean_tps']}",
        "7T spec GeoMean": f"{api['spec_on_mtp']['gmean_tps']}",
    }

    bench_md = read_text(os.path.join(root, "docs", "BENCHMARKS.md"))
    m_litert = re.search(
        r"##\s+Gemma 4 E2B versus Google LiteRT-LM(.*?)(?=^##\s+|\Z)",
        bench_md,
        re.M | re.S,
    )
    if not m_litert:
        errors.append("docs/BENCHMARKS.md missing '## Gemma 4 E2B versus Google LiteRT-LM' section")
    else:
        sec = m_litert.group(1)
        for label, val in required_verbatim.items():
            if not re.search(rf"(?<![0-9.]){re.escape(val)}(?![0-9.])", sec):
                errors.append(
                    f"docs/BENCHMARKS.md LiteRT-LM section missing verbatim {label} value '{val}' "
                    f"from bench/litert_lm_op6p_results.json"
                )
        if "VK_ERROR_DEVICE_LOST" not in sec:
            errors.append("docs/BENCHMARKS.md LiteRT-LM section missing Mali-G720 PanVK failure note")

    for rel in ("docs/BENCHMARKS.md", "README.md"):
        txt = read_text(os.path.join(root, rel))
        for pat, desc in LEGACY_BENCH_FORBIDDEN:
            if re.search(pat, txt, re.M):
                errors.append(f"{rel} still contains {desc} (pattern: {pat})")

    return errors, {"litert_verbatim_checked": required_verbatim}


def check_f_recall_dual_seed(root):
    errors = []
    s1_path = os.path.join(root, "bench", "ruler_13task_128k_p1_unseen_20261216.json")
    s2_path = os.path.join(root, "bench", "ruler_13task_128k_v441_unseen_blind.json")
    live_path = os.path.join(root, "bench", "ruler_128k_pure_c_live_v200.json")
    with open(s1_path, "r", encoding="utf-8") as f:
        s1 = json.load(f)
    with open(s2_path, "r", encoding="utf-8") as f:
        s2 = json.load(f)
    with open(live_path, "r", encoding="utf-8") as f:
        live = json.load(f)

    s1_b = f"{s1['summary']['macro_track_b_coverage_pct']:.2f}%"
    s1_c = f"{s1['summary']['macro_track_c_coverage_pct']:.2f}%"
    s1_qa1 = f"{s1['tasks']['qa_1']['track_b_coverage_pct']:.1f}%"
    s2_b = f"{s2['summary']['macro_track_b_coverage_pct']:.2f}%"
    s2_c = f"{s2['summary']['macro_track_c_coverage_pct']:.2f}%"
    s2_qa1 = f"{s2['tasks']['qa_1']['track_b_coverage_pct']:.1f}%"
    live_a = f"{live['summary']['overall_8task_macro_track_a_no_recall_pct']:.2f}%"
    live_b = f"{live['summary']['overall_8task_macro_track_b_a520_retrieval_pct']:.2f}%"
    live_c = f"{live['summary']['overall_8task_macro_track_c_a520_plus_stats_pct']:.2f}%"

    doc = read_text(os.path.join(root, "docs", "LONG_CONTEXT_AND_RECALL.md"))
    for tok, desc in [
        ("--recall-corpus-stats", "opt-in --recall-corpus-stats flag"),
        ("programmatic_lexical_counter", "programmatic lexical counter mode tag"),
        ("no_llm", "explicit no_llm retrieval-coverage separation"),
        ("20261216", "unseen blind seed 20261216"),
        ("v441", "unseen blind seed v441"),
        ("ruler_13task_128k_v441_unseen_blind.json", "v441 JSON citation"),
        ("ruler_128k_pure_c_live_v200.json", "live Pure-C v2.0.0 RULER 128K JSON citation"),
        (s1_b, f"seed 20261216 Track B ({s1_b})"),
        (s1_c, f"seed 20261216 Track C ({s1_c})"),
        (s1_qa1, f"seed 20261216 qa_1 ({s1_qa1})"),
        (s2_b, f"seed v441 Track B ({s2_b})"),
        (s2_c, f"seed v441 Track C ({s2_c})"),
        (s2_qa1, f"seed v441 qa_1 ({s2_qa1})"),
        (live_a, f"live Pure-C RULER 128K Track A ({live_a})"),
        (live_b, f"live Pure-C RULER 128K Track B ({live_b})"),
        (live_c, f"live Pure-C RULER 128K Track C ({live_c})"),
    ]:
        if tok not in doc:
            errors.append(f"docs/LONG_CONTEXT_AND_RECALL.md missing {desc} ('{tok}')")

    return errors, {
        "seed_20261216": {"track_b": s1_b, "track_c": s1_c, "qa_1": s1_qa1},
        "seed_v441": {"track_b": s2_b, "track_c": s2_c, "qa_1": s2_qa1},
        "live_v200_ruler_128k": {"track_a": live_a, "track_b": live_b, "track_c": live_c},
    }


def check_g_public_docs_hygiene(root):
    errors = []
    md_files = []
    for top in ("README.md", "AGENTS.md", "CHANGELOG.md"):
        p = os.path.join(root, top)
        if os.path.isfile(p):
            md_files.append(p)
    for dirpath, _, filenames in os.walk(os.path.join(root, "docs")):
        for fn in sorted(filenames):
            if fn.endswith(".md"):
                md_files.append(os.path.join(dirpath, fn))
    md_files = sorted(set(md_files))

    for p in md_files + [
        os.path.join(root, "bench", "scoreboard.json"),
        os.path.join(root, "bench", "ruler_128k_pure_c_live_v200.json"),
    ]:
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, root)
        txt = read_text(p)
        for lineno, line in enumerate(txt.splitlines(), 1):
            for rx, desc in INTERNAL_HOST_PATTERNS:
                m = rx.search(line)
                if m:
                    errors.append(f"{rel}:{lineno}: forbidden {desc}: {m.group(0)}")

    v2_rx = re.compile(r"\b(?:libtripi_v2(?:\.so(?:\.1)?)?|TriPi::v2)\b")
    for rel in ACTIVE_ARCH_DOCS:
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            continue
        for lineno, line in enumerate(read_text(p).splitlines(), 1):
            m = v2_rx.search(line)
            if m:
                errors.append(f"{rel}:{lineno}: stale legacy runtime claim '{m.group(0)}' in active doc")

    return errors, {"public_markdown_files_scanned": len(md_files)}


def check_h_version_sync(root):
    errors = []
    vfile = read_text(os.path.join(root, "VERSION")).strip()
    hdr = read_text(os.path.join(root, "csrc", "tripi_version.h"))
    m_str = re.search(r'^#define\s+TRIPI_VERSION\s+"([^"]+)"', hdr, re.M)
    m_maj = re.search(r"^#define\s+TRIPI_VERSION_MAJOR\s+([0-9]+)", hdr, re.M)
    m_min = re.search(r"^#define\s+TRIPI_VERSION_MINOR\s+([0-9]+)", hdr, re.M)
    m_pat = re.search(r"^#define\s+TRIPI_VERSION_PATCH\s+([0-9]+)", hdr, re.M)

    vhdr = m_str.group(1) if m_str else ""
    vnum = f"{m_maj.group(1)}.{m_min.group(1)}.{m_pat.group(1)}" if (m_maj and m_min and m_pat) else ""
    vcore = re.split(r"[-+]", vfile, maxsplit=1)[0] if vfile else ""
    semver_ok = bool(re.match(r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$", vfile))

    if not semver_ok or vfile != vhdr or vcore != vnum:
        errors.append(
            f"VERSION sync failed: VERSION='{vfile}' TRIPI_VERSION='{vhdr}' MAJOR.MINOR.PATCH='{vnum}'"
        )

    return errors, {"version": vfile, "header_numeric": vnum}


def main():
    ap = argparse.ArgumentParser(description="TriPi automated documentation & repository truth sync gate.")
    ap.add_argument(
        "--root",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Repository root directory (default: parent of scripts/)",
    )
    ap.add_argument("--json", dest="json_out", default="", help="Optional path for JSON report")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-check PASS lines")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    checks = [
        ("a_manifest_sync", check_a_manifest_sync),
        ("b_board_sanitize_counts", check_b_board_and_sanitize_counts),
        ("c_export_maps", check_c_export_maps),
        ("d_scoreboard_sync", check_d_scoreboard_sync),
        ("e_benchmarks_litert", check_e_benchmarks_and_litert),
        ("f_recall_dual_seed", check_f_recall_dual_seed),
        ("g_public_docs_hygiene", check_g_public_docs_hygiene),
        ("h_version_sync", check_h_version_sync),
    ]

    report = {"root": root, "ok": True, "checks": {}}
    all_errors = []

    for name, fn in checks:
        errs, details = fn(root)
        ok = len(errs) == 0
        report["checks"][name] = {"ok": ok, "details": details, "errors": errs}
        if not ok:
            report["ok"] = False
            for e in errs:
                all_errors.append(f"[{name}] {e}")
                sys.stderr.write(f"[FAIL] {name}: {e}\n")
        elif not args.quiet:
            print(f"[PASS] {name}: {json.dumps(details, sort_keys=True)}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)

    if not report["ok"]:
        sys.stderr.write(f"ci_check_docs.py: FAILED ({len(all_errors)} error(s))\n")
        return 1

    if not args.quiet:
        print(f"ci_check_docs.py: PASS (all {len(checks)}/{len(checks)} doc-sync checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
