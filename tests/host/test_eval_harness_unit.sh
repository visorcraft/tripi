#!/usr/bin/env bash
# Host-native unit test for scripts/eval/ref_eval.py and scripts/eval/board_eval_driver.py (Task A6).
# Verifies:
#   1. Strided causal window partitioning & overlap masking (every token scored once).
#   2. Known analytical reference reproduces exact perplexity & canonical SHA-256 within tolerance.
#   3. Quantized perturbation passes q8_0 profile and fails strict fp32_ref profile.
#   4. Deliberately mismatched tokenizer (sha256, vocab_size, bos_token_id) is detected & fails.
#   5. Deliberately misaligned token sequence / wrong BOS is detected & fails.
#   6. Single deliberately divergent logit row is detected (reporting exact worst_kl_row_idx) & fails.
#   7. Non-finite (NaN/Inf) logits are detected & fail.
#   8. TriPiLmEvalAdapter verifies loglikelihood, is_greedy, continuation-only masking,
#      rolling strided perplexity, and BOS mismatch rejection.
#   9. board_eval_driver.py validates dry-run plans (prefill/step/accel/batch), mock board CLI
#      token alignment match & mismatch detection, and strict host vs board provenance separation.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REF_EVAL="${ROOT}/scripts/eval/ref_eval.py"
BOARD_DRV="${ROOT}/scripts/eval/board_eval_driver.py"

python3 - "$ROOT" "$REF_EVAL" "$BOARD_DRV" <<'PYEOF'
import copy
import http.server
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import threading

root, ref_eval_py, board_drv_py = sys.argv[1:4]
sys.path.insert(0, os.path.join(root, "scripts", "eval"))
import ref_eval  # noqa: E402


def make_known_reference_trace(origin="host_reference"):
    """
    Construct a deterministic 6-token sequence (BOS=1 + 5 target tokens) with vocab=8
    and exact analytical log-softmax probabilities so perplexity can be checked independently.
    """
    # At every position t, set target logit = ln(4) and all other 7 logits = 0.0
    # => P(target) = 4 / (4 + 7) = 4/11 => NLL = ln(11/4) => exact analytical PPL = 11/4 = 2.75!
    token_ids = [1, 3, 5, 2, 7, 4]
    ln4 = math.log(4.0)
    logits = []
    for pos in range(len(token_ids) - 1):
        tgt = token_ids[pos + 1]
        row = [0.0] * 8
        row[tgt] = ln4
        logits.append(row)
    return {
        "measurement_origin": origin,
        "pin": {
            "model_id": "tripi-ref-unit-v1",
            "model_sha256": "11" * 32,
            "tokenizer_id": "unit-bpe-v1",
            "tokenizer_sha256": "22" * 32,
            "vocab_size": 8,
            "bos_token_id": 1,
            "eos_token_id": 0,
            "add_bos": True,
            "dataset_id": "unit-analytical-split",
            "dataset_split": "test",
            "dataset_sha256": "33" * 32,
        },
        "scoring_policy": {
            "context_len": 4,
            "stride": 2,
            "bos_policy": "required",
            "logprob_dtype": "fp64",
        },
        "prompt_text": "BOS alpha beta gamma delta eps",
        "token_ids": token_ids,
        "scored_mask": [True, True, True, True, True],
        "logits": logits,
    }


def run_cli(*args):
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        timeout=20,
    )


# 1. Context stride & overlap target-masking invariant
p_win = run_cli(ref_eval_py, "verify-windows", "--seq-len", "37", "--context-len", "8", "--stride", "3")
assert p_win.returncode == 0, p_win.stderr
wdoc = json.loads(p_win.stdout)
assert wdoc["pass"] is True and wdoc["total_scored_tokens"] == 36, wdoc

wins = ref_eval.build_strided_windows(list(range(10)), context_len=4, stride=2)
# Check that overlapping prefix targets in windows >= 1 are masked (-100)
assert wins[0]["targets"] == [1, 2, 3], wins[0]
assert wins[1]["targets"][0] == -100 and wins[1]["targets"][1:] == [4, 5], wins[1]

with tempfile.TemporaryDirectory(prefix="tripi-eval-unit-") as td:
    ref_trace = make_known_reference_trace("host_reference")
    ref_path = os.path.join(td, "ref.json")
    with open(ref_path, "w", encoding="utf-8") as f:
        json.dump(ref_trace, f)

    # 2. Known analytical reference reproduces exact PPL = 2.75 and deterministic SHA-256
    p_ppl1 = run_cli(ref_eval_py, "ppl", "--trace", ref_path)
    p_ppl2 = run_cli(ref_eval_py, "ppl", "--trace", ref_path)
    assert p_ppl1.returncode == 0 and p_ppl2.returncode == 0
    ppl1 = json.loads(p_ppl1.stdout)
    ppl2 = json.loads(p_ppl2.stdout)
    assert abs(ppl1["perplexity"] - 2.75) < 1e-12, ppl1
    assert ppl1["reference_sha256"] == ppl2["reference_sha256"]
    assert ppl1["measurement_origin"] == "host_reference"

    # 3. Reference vs slightly perturbed board candidate passes q8_0 and fails strict fp32_ref
    cand_q8 = copy.deepcopy(ref_trace)
    cand_q8["measurement_origin"] = "board_tripi_engine"
    for r in cand_q8["logits"]:
        for j in range(len(r)):
            r[j] += 0.02 if (j % 2 == 0) else -0.02
    cand_q8_path = os.path.join(td, "cand_q8.json")
    with open(cand_q8_path, "w", encoding="utf-8") as f:
        json.dump(cand_q8, f)

    p_q8 = run_cli(ref_eval_py, "compare", "--ref", ref_path, "--cand", cand_q8_path, "--profile", "q8_0")
    assert p_q8.returncode == 0, f"q8_0 compare failed: {p_q8.stdout}\n{p_q8.stderr}"
    d_q8 = json.loads(p_q8.stdout)
    assert d_q8["pass"] is True
    assert d_q8["reference_origin"] == "host_reference"
    assert d_q8["candidate_origin"] == "board_tripi_engine"
    assert d_q8["origins_distinct"] is True
    assert d_q8["measured_deviations"]["max_abs_logit_diff"] <= 0.021

    p_fp32 = run_cli(ref_eval_py, "compare", "--ref", ref_path, "--cand", cand_q8_path, "--profile", "fp32_ref")
    assert p_fp32.returncode == 1, f"expected fp32_ref failure: {p_fp32.stdout}"
    d_fp32 = json.loads(p_fp32.stdout)
    assert d_fp32["pass"] is False and len(d_fp32["failures"]) >= 1

    # 4. Deliberately mismatched tokenizer (tokenizer_sha256, vocab_size, bos_token_id) -> FAIL
    for field, bad_val in [
        ("tokenizer_sha256", "ff" * 32),
        ("tokenizer_id", "wrong-tokenizer-v9"),
        ("vocab_size", 16),
        ("bos_token_id", 2),
    ]:
        bad_tok = copy.deepcopy(ref_trace)
        bad_tok["pin"][field] = bad_val
        if field == "bos_token_id":
            bad_tok["token_ids"][0] = 2
        if field == "vocab_size":
            bad_tok["logits"] = [row + [0.0] * 8 for row in bad_tok["logits"]]
        bp = os.path.join(td, f"bad_tok_{field}.json")
        with open(bp, "w", encoding="utf-8") as f:
            json.dump(bad_tok, f)
        p_bt = run_cli(ref_eval_py, "compare", "--ref", ref_path, "--cand", bp, "--profile", "q4_k_m")
        assert p_bt.returncode == 2, f"expected TOKENIZER_MISMATCH on {field}, got rc={p_bt.returncode}"
        dbt = json.loads(p_bt.stdout)
        assert dbt["pass"] is False and dbt["error_code"] == "TOKENIZER_MISMATCH", dbt

    # 5. Deliberately misaligned token sequence -> FAIL with TOKEN_ALIGNMENT_MISMATCH
    bad_align = copy.deepcopy(ref_trace)
    bad_align["token_ids"][3] = 6
    ba_path = os.path.join(td, "bad_align.json")
    with open(ba_path, "w", encoding="utf-8") as f:
        json.dump(bad_align, f)
    p_ba = run_cli(ref_eval_py, "compare", "--ref", ref_path, "--cand", ba_path, "--profile", "q4_k_m")
    assert p_ba.returncode == 2
    dba = json.loads(p_ba.stdout)
    assert dba["pass"] is False and dba["error_code"] == "TOKEN_ALIGNMENT_MISMATCH", dba

    # 6. Single deliberately divergent logit row (row 3 of 5 corrupted while others match exactly!) -> FAIL
    div_row = copy.deepcopy(ref_trace)
    div_row["measurement_origin"] = "board_tripi_engine"
    div_row["logits"][3] = [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0]  # wrong winner & huge KL on row 3 only
    dr_path = os.path.join(td, "div_row.json")
    with open(dr_path, "w", encoding="utf-8") as f:
        json.dump(div_row, f)
    p_dr = run_cli(ref_eval_py, "compare", "--ref", ref_path, "--cand", dr_path, "--profile", "q8_0")
    assert p_dr.returncode == 1, f"divergent row unexpectedly passed: {p_dr.stdout}"
    ddr = json.loads(p_dr.stdout)
    assert ddr["pass"] is False
    assert ddr["measured_deviations"]["worst_kl_row_idx"] == 3, ddr
    assert ddr["measured_deviations"]["worst_abs_row_idx"] == 3, ddr
    assert any("max_kl" in msg for msg in ddr["failures"]), ddr["failures"]

    # 7. Non-finite logit value -> FAIL with NONFINITE_LOGIT
    nf_trace = copy.deepcopy(ref_trace)
    nf_trace["logits"][2][1] = float("nan")
    nf_path = os.path.join(td, "nan_trace.json")
    with open(nf_path, "w", encoding="utf-8") as f:
        json.dump(nf_trace, f, allow_nan=True)
    p_nf = run_cli(ref_eval_py, "compare", "--ref", ref_path, "--cand", nf_path, "--profile", "q4_k_m")
    assert p_nf.returncode == 2
    dnf = json.loads(p_nf.stdout)
    assert dnf["pass"] is False and dnf["error_code"] == "NONFINITE_LOGIT", dnf

    # 8. lm-eval-harness adapter checks (loglikelihood, continuation masking, rolling stride, BOS check)
    vocab_map = {"BOS": 1, "a": 2, "b": 3, "c": 4, "d": 5, "e": 6}

    def mock_encode(text, add_bos):
        toks = [vocab_map[w] for w in text.split() if w]
        if add_bos and (not toks or toks[0] != 1):
            toks = [1] + toks
        return toks

    def mock_logits(input_ids):
        # Predict next token deterministically: after token x, put logit ln(3) on token (x % 6) + 1
        rows = []
        for x in input_ids:
            row = [0.0] * 8
            pred = (x % 6) + 1
            row[pred] = math.log(3.0)
            rows.append(row)
        return rows

    adapter = ref_eval.TriPiLmEvalAdapter(
        encode_fn=mock_encode,
        logits_fn=mock_logits,
        bos_token_id=1,
        eos_token_id=0,
        add_bos=True,
        context_len=4,
        stride=2,
        measurement_origin="host_reference",
        generate_fn=lambda ctx, kw: "ok",
    )
    # Context "a" -> [1, 2]; continuation " b c" -> full [1, 2, 3, 4]
    # Note: after 2 -> pred is 3 (greedy match!); after 3 -> pred is 4 (greedy match!)
    # Each continuation token has P = 3 / (3 + 7) = 0.3 -> sum_ll = 2 * ln(0.3)
    # Context token 2 (after BOS 1) MUST be masked out!
    ll_res = adapter.loglikelihood([("a", " b c")])
    exp_ll = 2.0 * math.log(3.0 / 10.0)
    assert abs(ll_res[0][0] - exp_ll) < 1e-12 and ll_res[0][1] is True, ll_res

    # Non-greedy continuation: after 2 pred is 3, but continuation asks for " d" (id 5)
    ll_ng = adapter.loglikelihood([("a", " d")])
    exp_ng = math.log(1.0 / 10.0)
    assert abs(ll_ng[0][0] - exp_ng) < 1e-12 and ll_ng[0][1] is False, ll_ng

    # Rolling perplexity across 6 tokens [1, 2, 3, 4, 5, 6] with context_len=4, stride=2
    # Every step predicts (x % 6) + 1 -> exact match for all 5 targets -> 5 * ln(0.3)
    roll_res = adapter.loglikelihood_rolling([("a b c d e",)])
    assert abs(roll_res[0][0] - 5.0 * math.log(3.0 / 10.0)) < 1e-12, roll_res

    # BOS mismatch inside lm-eval adapter must raise EvalVerificationError
    bad_adapter = ref_eval.TriPiLmEvalAdapter(
        encode_fn=lambda text, add_bos: [2, 3, 4],  # omits BOS=1 even though add_bos=True!
        logits_fn=mock_logits,
        bos_token_id=1,
        eos_token_id=0,
        add_bos=True,
        context_len=4,
        stride=2,
    )
    try:
        bad_adapter.loglikelihood([("a", " b")])
        raise AssertionError("expected BOS_MISMATCH from adapter")
    except ref_eval.EvalVerificationError as exc:
        assert exc.code == "BOS_MISMATCH", exc

    # 9. board_eval_driver.py: dry-run plans + mock CLI alignment verification (pass & fail)
    for m in ("tokenize", "prefill", "step", "accel", "batch"):
        p_bd = run_cli(board_drv_py, "--manifest", ref_path, "--mode", m, "--dry-run")
        assert p_bd.returncode == 0, f"board dry-run {m} failed: {p_bd.stderr}"
        bd = json.loads(p_bd.stdout)
        assert bd["measurement_origin"] == "board_tripi_driver_dry_run"
        assert bd["execution_mode"] == m and bd["pass"] is True
        assert bd["logits"] is None and bd["perplexity"] is None

    # Mock tripi-cli returning matching vs mismatched token IDs
    mock_cli = os.path.join(td, "mock_tripi_cli")
    with open(mock_cli, "w", encoding="utf-8") as f:
        f.write("""#!/usr/bin/env python3
import json, os, sys
ids = [1, 3, 5, 2, 7, 4] if os.environ.get("MOCK_TOK_OK", "1") == "1" else [1, 3, 5, 9, 7, 4]
if "--tokenize-file" in sys.argv:
    print(json.dumps({"n": len(ids), "ids": ids, "decoded": "ok"}))
else:
    print(json.dumps({"arch": "unit", "prompt_tokens": len(ids), "generated_tokens": 2, "prompt_ids": ids, "token_ids": [4, 0]}))
""")
    os.chmod(mock_cli, os.stat(mock_cli).st_mode | stat.S_IXUSR)
    fake_model = os.path.join(td, "fake.gguf")
    with open(fake_model, "wb") as f:
        f.write(b"GGUF_MOCK")

    p_tok_ok = run_cli(board_drv_py, "--manifest", ref_path, "--mode", "tokenize",
                       "--cli", mock_cli, "--model", fake_model)
    assert p_tok_ok.returncode == 0, p_tok_ok.stdout + p_tok_ok.stderr
    d_tok_ok = json.loads(p_tok_ok.stdout)
    assert d_tok_ok["measurement_origin"] == "board_tripi_engine"
    assert d_tok_ok["token_alignment_verified"] is True
    assert d_tok_ok["logits_status"] == "unavailable_via_cli_bench"

    env_bad = os.environ.copy()
    env_bad["MOCK_TOK_OK"] = "0"
    p_tok_bad = subprocess.run(
        [sys.executable, board_drv_py, "--manifest", ref_path, "--mode", "step",
         "--cli", mock_cli, "--model", fake_model],
        capture_output=True, text=True, env=env_bad, timeout=20,
    )
    assert p_tok_bad.returncode == 1
    d_tok_bad = json.loads(p_tok_bad.stdout)
    assert d_tok_bad["pass"] is False and d_tok_bad["error_code"] == "TOKEN_ALIGNMENT_MISMATCH"
    assert d_tok_bad["first_mismatch_index"] == 3

    # Mock tripi-server for --mode batch consistency check
    class _BatchHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            body = json.dumps({
                "id": "cmpl-batch-mock",
                "choices": [{"index": 0, "text": "deterministic batch reply", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 6, "completion_tokens": 4},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BatchHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        p_bat = run_cli(
            board_drv_py, "--manifest", ref_path, "--mode", "batch",
            "--server-url", f"http://127.0.0.1:{srv.server_address[1]}", "--batch-size", "3",
        )
        assert p_bat.returncode == 0, p_bat.stdout + p_bat.stderr
        d_bat = json.loads(p_bat.stdout)
        assert d_bat["measurement_origin"] == "board_tripi_engine"
        assert d_bat["execution_mode"] == "batch" and d_bat["pass"] is True
        assert d_bat["batch_result"]["batch_outputs_identical"] is True
        assert d_bat["batch_result"]["logits_status"] == "unavailable_via_completions_endpoint"
    finally:
        srv.shutdown()
        srv.server_close()

print("PASS: test_eval_harness_unit (stride/masking, analytical PPL, q8_0/fp32_ref tolerances, tokenizer/alignment/row-divergence/NaN detection, lm-eval adapter, board driver)")
PYEOF
