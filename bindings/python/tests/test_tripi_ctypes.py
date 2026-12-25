"""Conformance test suite for the TriPi pure-Python ctypes ABI binding (D1)."""
from __future__ import annotations

import codecs
import ctypes
import gc
import json
import os
import threading
import unittest
from pathlib import Path

import tripi
from tripi import (
    ABI_STRUCTS,
    EXPECTED_LP64_LAYOUT,
    TRIPI_ABI_ERR_INVALID_TOKEN_ID,
    TRIPI_ENGINE_ABI_V1_0,
    TRIPI_ENGINE_ABI_V1_1,
    TRIPI_ENGINE_ABI_V1_2,
    TRIPI_ENGINE_ABI_V1_3,
    Engine,
    EngineConfig,
    GenOptions,
    GenParams,
    LogitBias,
    LogprobAlt,
    Policy,
    TokenLogprob,
    TriPiAbiError,
    TriPiClosedError,
    TriPiEngineError,
    TriPiLibraryNotFoundError,
    inspect_ctypes_layout,
    load_library,
    verify_lp64_layout,
)


class _CustomCallbackError(Exception):
    pass


class TestInstalledPackageIsolation(unittest.TestCase):
    def test_imported_outside_source_tree(self) -> None:
        expect_dir = os.environ.get("TRIPI_EXPECT_INSTALL_DIR", "").strip()
        if not expect_dir:
            self.skipTest("TRIPI_EXPECT_INSTALL_DIR not set")
        pkg_path = Path(tripi.__file__).resolve()
        install_root = Path(expect_dir).resolve()
        self.assertTrue(
            str(pkg_path).startswith(str(install_root) + os.sep),
            f"Expected tripi to import from {install_root}, got {pkg_path}",
        )
        repo_root = os.environ.get("TRIPI_REPO_ROOT", "").strip()
        if repo_root:
            self.assertFalse(
                str(pkg_path).startswith(str(Path(repo_root).resolve()) + os.sep),
                f"tripi unexpectedly imported from source tree: {pkg_path}",
            )


class TestStructLayoutParity(unittest.TestCase):
    def test_python_matches_frozen_lp64_invariants(self) -> None:
        py_layout = inspect_ctypes_layout()
        self.assertEqual(set(py_layout.keys()), set(EXPECTED_LP64_LAYOUT.keys()))
        for struct_name, (exp_size, exp_align, exp_fields) in EXPECTED_LP64_LAYOUT.items():
            got = py_layout[struct_name]
            self.assertEqual(got["size"], exp_size, f"{struct_name} sizeof mismatch")
            self.assertEqual(got["align"], exp_align, f"{struct_name} alignof mismatch")
            self.assertEqual(got["fields"], exp_fields, f"{struct_name} field offset/size mismatch")

    def test_python_matches_compiled_c_probe(self) -> None:
        probe_path = os.environ.get("TRIPI_LAYOUT_PROBE_JSON", "").strip()
        if not probe_path:
            self.skipTest("TRIPI_LAYOUT_PROBE_JSON not set")
        c_layout = json.loads(Path(probe_path).read_text(encoding="utf-8"))
        py_layout = inspect_ctypes_layout()
        self.assertEqual(set(py_layout.keys()), set(c_layout.keys()))
        for struct_name, c_info in c_layout.items():
            py_info = py_layout[struct_name]
            self.assertEqual(py_info["size"], c_info["size"], f"{struct_name} C vs Python sizeof")
            self.assertEqual(py_info["align"], c_info["align"], f"{struct_name} C vs Python alignof")
            c_fields = {k: tuple(v) for k, v in c_info["fields"].items()}
            self.assertEqual(py_info["fields"], c_fields, f"{struct_name} C vs Python field layout")
            # Double-check ctypes struct_size field starts at offset 0 and is 4 bytes when present
            if "struct_size" in c_fields:
                self.assertEqual(c_fields["struct_size"], (0, 4))
            self.assertEqual(ctypes.sizeof(ABI_STRUCTS[struct_name]), c_info["size"])


class TestLibraryDiscoveryAndAbiNegotiation(unittest.TestCase):
    def test_missing_lib_dir_raises(self) -> None:
        missing = os.environ.get("TRIPI_TEST_LIB_MISSING", "/nonexistent/tripi_missing_dso_dir")
        with self.assertRaises(TriPiLibraryNotFoundError):
            load_library(lib_dir=missing)

    def test_missing_env_dir_raises(self) -> None:
        missing = os.environ.get("TRIPI_TEST_LIB_MISSING", "/nonexistent/tripi_missing_dso_dir")
        old = os.environ.get("TRIPI_LIB_DIR")
        os.environ["TRIPI_LIB_DIR"] = missing
        try:
            with self.assertRaises(TriPiLibraryNotFoundError):
                load_library()
        finally:
            if old is None:
                os.environ.pop("TRIPI_LIB_DIR", None)
            else:
                os.environ["TRIPI_LIB_DIR"] = old

    def test_major_mismatch_v20_rejected(self) -> None:
        v20_dir = os.environ.get("TRIPI_TEST_LIB_V20", "").strip()
        if not v20_dir:
            self.skipTest("TRIPI_TEST_LIB_V20 not set")
        with self.assertRaises(TriPiAbiError) as ctx:
            load_library(lib_dir=v20_dir)
        self.assertIn("2.0", str(ctx.exception))

    def test_corrupt_dso_missing_negotiation_rejected(self) -> None:
        bad_dir = os.environ.get("TRIPI_TEST_LIB_CORRUPT", "").strip()
        if not bad_dir:
            self.skipTest("TRIPI_TEST_LIB_CORRUPT not set")
        with self.assertRaises(TriPiAbiError):
            load_library(lib_dir=bad_dir)

    def test_v10_dso_negotiates_and_degrades_gracefully(self) -> None:
        v10_dir = os.environ.get("TRIPI_TEST_LIB_V10", "").strip()
        if not v10_dir:
            self.skipTest("TRIPI_TEST_LIB_V10 not set")

        # Requiring v1.2 against a v1.0 DSO fails cleanly via tripi_engine_check_abi
        with self.assertRaises(TriPiAbiError):
            load_library(lib_dir=v10_dir, min_abi_version=TRIPI_ENGINE_ABI_V1_2)

        # Default load succeeds with v1.0, WITHOUT looking up missing v1.1/v1.2 symbols
        lib = load_library(lib_dir=v10_dir)
        self.assertEqual(lib.abi_version, TRIPI_ENGINE_ABI_V1_0)
        self.assertEqual((lib.abi_major, lib.abi_minor), (1, 0))
        self.assertFalse(lib.has_abi_v1_1)
        self.assertFalse(lib.has_abi_v1_2)
        self.assertFalse(lib.has_abi_v1_3)
        self.assertIsNone(lib.tripi_abi_engine_generate_ids_ex)
        self.assertIsNone(lib.tripi_abi_engine_encode)

        with Engine("/virtual/v10_model.gguf", lib=lib, tmax=512) as eng:
            info = eng.info()
            self.assertEqual(info.arch, "v10-legacy-mock")
            self.assertEqual(info.tmax, 512)
            self.assertEqual(eng.resolved_config_json(), "{}")
            eng.reset()
            self.assertEqual(eng.last_error(), 0)
            tok0 = eng.prefill([1, 2, 3], pos0=0)
            self.assertGreaterEqual(tok0, 0)
            tok1 = eng.step(tok0, pos=3)
            self.assertGreaterEqual(tok1, 0)

            res = eng.generate_ids([1, 2], GenParams(max_new=3, seed=7))
            self.assertEqual(len(res.ids), 3)
            self.assertEqual(res.stats.generated_tokens, 3)

            # v1.1 and v1.2 operations raise clear TriPiAbiError on v1.0 DSO
            with self.assertRaises(TriPiAbiError):
                eng.generate_ids_ex([1, 2], GenParams(max_new=2), GenOptions())
            with self.assertRaises(TriPiAbiError):
                eng.vocab_size()
            with self.assertRaises(TriPiAbiError):
                eng.encode("hello")
            with self.assertRaises(TriPiAbiError):
                eng.decode([1, 2])
            with self.assertRaises(TriPiAbiError):
                eng.decode_piece(1)

    def test_v12_only_dso_degrades_v13_options_cleanly(self) -> None:
        v12_only_dir = os.environ.get("TRIPI_TEST_LIB_V12_ONLY", "").strip()
        if not v12_only_dir:
            self.skipTest("TRIPI_TEST_LIB_V12_ONLY not set")
        with self.assertRaises(TriPiAbiError):
            load_library(lib_dir=v12_only_dir, min_abi_version=TRIPI_ENGINE_ABI_V1_3)

        lib = load_library(lib_dir=v12_only_dir, min_abi_version=TRIPI_ENGINE_ABI_V1_2)
        self.assertEqual(lib.abi_version, TRIPI_ENGINE_ABI_V1_2)
        self.assertTrue(lib.has_abi_v1_1)
        self.assertTrue(lib.has_abi_v1_2)
        self.assertFalse(lib.has_abi_v1_3)

        with Engine("/virtual/v12_only.gguf", lib=lib, tmax=512) as eng:
            # v1.1/v1.2 default GenOptions (64-byte struct) succeeds on v1.2 DSO
            res = eng.generate_ids_ex([1, 2], GenParams(max_new=2), GenOptions())
            self.assertEqual(len(res.ids), 2)
            # v1.3 sampler / logprob controls raise TriPiAbiError on pre-v1.3 DSO
            with self.assertRaises(TriPiAbiError):
                eng.generate_ids_ex([1, 2], GenParams(max_new=2), GenOptions(min_p=0.1))
            with self.assertRaises(TriPiAbiError):
                eng.generate_ids_ex([1, 2], GenParams(max_new=2), GenOptions(logprobs=True, top_logprobs=2))
            with self.assertRaises(TriPiAbiError):
                eng.generate_ids_ex([1, 2], GenParams(max_new=2), GenOptions(logit_biases={1: 1.0}))


class TestV12EngineConformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        v12_dir = os.environ.get("TRIPI_TEST_LIB_V12", "").strip()
        gguf_path = os.environ.get("TRIPI_TEST_GGUF", "").strip()
        if not v12_dir or not gguf_path:
            raise unittest.SkipTest("TRIPI_TEST_LIB_V12 / TRIPI_TEST_GGUF not set")
        cls.v12_dir = v12_dir
        cls.gguf_path = gguf_path
        cls.lib = load_library(lib_dir=v12_dir, min_abi_version=TRIPI_ENGINE_ABI_V1_2)

    def test_abi_version_and_env_discovery(self) -> None:
        verify_lp64_layout()
        self.assertEqual(self.lib.abi_version, TRIPI_ENGINE_ABI_V1_3)
        self.assertTrue(self.lib.has_abi_v1_1)
        self.assertTrue(self.lib.has_abi_v1_2)
        self.assertTrue(self.lib.has_abi_v1_3)
        self.assertEqual(self.lib.version_string, tripi.__version__)
        self.assertIn("dense", self.lib.registry_names())

        old = os.environ.get("TRIPI_LIB_DIR")
        os.environ["TRIPI_LIB_DIR"] = self.v12_dir
        try:
            env_lib = load_library()
            self.assertEqual(env_lib.abi_version, TRIPI_ENGINE_ABI_V1_3)
        finally:
            if old is None:
                os.environ.pop("TRIPI_LIB_DIR", None)
            else:
                os.environ["TRIPI_LIB_DIR"] = old

    def test_tokenizer_encode_decode_and_partial_utf8(self) -> None:
        with Engine(self.gguf_path, lib=self.lib, tmax=1024) as eng:
            vocab = eng.vocab_size()
            self.assertEqual(vocab, 264)

            # Empty input with/without BOS
            self.assertEqual(eng.encode("", add_bos=False), [])
            self.assertEqual(eng.encode("", add_bos=True), [256])

            # BOS + special token parsing
            text = "<|im_start|>hi \U0001f600<|im_end|>"
            ids_sp = eng.encode(text, add_bos=True, parse_special=True)
            self.assertEqual(ids_sp[0], 256)
            self.assertEqual(ids_sp[1], 257)
            self.assertEqual(ids_sp[-1], 258)

            # parse_special=False must not emit special token IDs 257 or 258
            ids_lit = eng.encode(text, add_bos=False, parse_special=False)
            self.assertGreater(len(ids_lit), len(ids_sp))
            self.assertNotIn(257, ids_lit)
            self.assertNotIn(258, ids_lit)

            # Decode round-trip with skip_special=True and skip_special=False
            self.assertEqual(eng.decode(ids_sp, skip_special=True), "hi \U0001f600")
            self.assertEqual(
                eng.decode(ids_sp, skip_special=False),
                "<s><|im_start|>hi \U0001f600<|im_end|>",
            )
            self.assertEqual(eng.decode([], skip_special=True), "")

            # Bytes input with embedded NUL survives explicit text_len
            nul_ids = eng.encode(b"a\x00b", add_bos=False, parse_special=False)
            self.assertEqual(nul_ids, [ord("a"), 0, ord("b")])
            self.assertEqual(eng.decode_bytes(nul_ids, skip_special=True), b"a\x00b")

            # Truncated partial UTF-8 sequence in decode() -> U+FFFD replacement
            self.assertEqual(eng.decode([0xF0, 0x9F], skip_special=True), "\ufffd")

            # Raw piece bytes via decode_piece() assemble partial multi-byte UTF-8 cleanly
            inc = codecs.getincrementaldecoder("utf-8")("strict")
            pieces = [eng.decode_piece(tid) for tid in (0xF0, 0x9F, 0x98, 0x80)]
            self.assertEqual(pieces, [b"\xf0", b"\x9f", b"\x98", b"\x80"])
            assembled = "".join(inc.decode(p, final=False) for p in pieces) + inc.decode(b"", final=True)
            self.assertEqual(assembled, "\U0001f600")

            # Multi-byte GPT-2 space token & empty piece
            self.assertEqual(eng.decode_piece(260), b" world")
            self.assertEqual(eng.decode_piece(263), b"")

            # Invalid token IDs raise TriPiEngineError with TRIPI_ABI_ERR_INVALID_TOKEN_ID
            for bad_id in (-1, vocab, vocab + 50):
                with self.assertRaises(TriPiEngineError) as dec_ctx:
                    eng.decode([bad_id])
                self.assertEqual(dec_ctx.exception.code, TRIPI_ABI_ERR_INVALID_TOKEN_ID)
                with self.assertRaises(TriPiEngineError) as piece_ctx:
                    eng.decode_piece(bad_id)
                self.assertEqual(piece_ctx.exception.code, TRIPI_ABI_ERR_INVALID_TOKEN_ID)

    def test_info_config_prefill_step_and_lifecycle(self) -> None:
        cfg = EngineConfig(
            gguf_path=self.gguf_path,
            tmax=1024,
            kv_type=1,
            npu_policy=Policy.OFF,
            gpu_head_policy=Policy.OFF,
        )
        eng = Engine(cfg, lib=self.lib)
        self.assertFalse(eng.closed)
        info = eng.info()
        self.assertEqual(info.arch, "py-abi-v12-bpe")
        self.assertEqual(info.tmax, 1024)
        self.assertEqual(info.kv_type, 1)
        self.assertEqual(info.H, 16)

        parsed_cfg = json.loads(eng.resolved_config_json())
        self.assertEqual(parsed_cfg["tmax"], 1024)
        self.assertEqual(parsed_cfg["kv_type"], "q8_0")

        tok0, h0 = eng.prefill([10, 20, 30], pos0=0, do_head=True, return_hidden=True)
        self.assertGreaterEqual(tok0, 0)
        self.assertEqual(len(h0), 16)
        tok1, h1 = eng.step(tok0, pos=3, return_hidden=True)
        self.assertGreaterEqual(tok1, 0)
        self.assertEqual(len(h1), 16)
        eng.reset()
        self.assertEqual(eng.last_error(), 0)

        # Idempotent close + post-close TriPiClosedError
        eng.close()
        self.assertTrue(eng.closed)
        eng.close()
        with self.assertRaises(TriPiClosedError):
            eng.info()
        with self.assertRaises(TriPiClosedError):
            eng.encode("hi")

        # Invalid path / embedded NUL / conflicting kwargs rejection
        with self.assertRaises(ValueError):
            Engine("/tmp/bad\x00path.gguf", lib=self.lib)
        with self.assertRaises(TypeError):
            Engine(EngineConfig(self.gguf_path), lib=self.lib, tmax=512)
        with self.assertRaises(TriPiEngineError):
            Engine("/nonexistent/model.gguf", lib=self.lib)

        # GC __del__ safety on unclosed engine
        ephemeral = Engine(self.gguf_path, lib=self.lib)
        self.assertFalse(ephemeral.closed)
        del ephemeral
        gc.collect()

    def test_generation_pinning_free_cancel_and_exception_propagation(self) -> None:
        returned_addrs = []
        freed_addrs = []
        orig_free = self.lib.tripi_abi_free
        orig_gen = self.lib.tripi_abi_engine_generate_ids
        orig_gen_ex = self.lib.tripi_abi_engine_generate_ids_ex

        def spy_gen(*args):
            rc = orig_gen(*args)
            out_ptr_ref = args[6]
            if out_ptr_ref is not None:
                val = out_ptr_ref._obj.value
                if val:
                    returned_addrs.append(int(val))
            return rc

        def spy_gen_ex(*args):
            rc = orig_gen_ex(*args)
            out_ptr_ref = args[7]
            if out_ptr_ref is not None:
                val = out_ptr_ref._obj.value
                if val:
                    returned_addrs.append(int(val))
            return rc

        def spy_free(ptr: ctypes.c_void_p) -> None:
            addr = ptr.value if isinstance(ptr, ctypes.c_void_p) else int(ptr or 0)
            freed_addrs.append(addr)
            orig_free(ptr)

        self.lib.tripi_abi_engine_generate_ids = spy_gen
        self.lib.tripi_abi_engine_generate_ids_ex = spy_gen_ex
        self.lib.tripi_abi_free = spy_free
        try:
            with Engine(self.gguf_path, lib=self.lib, tmax=512) as eng:
                prompt = [5, 17, 29]
                params = GenParams(
                    max_new=6,
                    temperature=0.0,
                    seed=1234,
                    stop_strings=("STOP_TOKEN",),
                )

                # Reject bare string passed as stop_strings or prompt_ids
                with self.assertRaises(TypeError):
                    eng.generate_ids(prompt, GenParams(stop_strings="</s>"))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    eng.generate_ids("123", params)  # type: ignore[arg-type]

                # 1. generate_ids vs generate_ids_ex parity + streaming raw bytes (incl. NUL + partial UTF-8)
                streamed_a = []
                res_a = eng.generate_ids(
                    prompt,
                    params,
                    callback=lambda tid, piece: streamed_a.append((tid, piece)),
                )
                self.assertEqual(len(res_a.ids), 6)
                self.assertEqual(res_a.stats.prompt_tokens, 3)
                self.assertEqual(res_a.stats.generated_tokens, 6)
                self.assertEqual(res_a.stats.finish_reason, "length")
                self.assertEqual(len(streamed_a), 6)
                # Harness emits embedded NUL on step 0 and split UTF-8 😀 bytes on steps 1 & 2
                self.assertEqual(streamed_a[0][1], b"a\x00b")
                self.assertEqual((streamed_a[1][1] + streamed_a[2][1]).decode("utf-8"), "\U0001f600")
                self.assertEqual(freed_addrs, returned_addrs)
                self.assertEqual(len(freed_addrs), 1)
                self.assertGreater(freed_addrs[-1], 0)

                eng.reset()
                res_b = eng.generate_ids_ex(prompt, params, GenOptions())
                self.assertEqual(res_b.ids, res_a.ids)
                self.assertEqual(freed_addrs, returned_addrs)

                # Preserved v1.1 and v1.2 caller options accepted on v1.3 runtime
                eng.reset()
                res_v11 = eng.generate_ids_ex(
                    prompt, params, GenOptions(abi_version=TRIPI_ENGINE_ABI_V1_1)
                )
                self.assertEqual(res_v11.ids, res_a.ids)
                eng.reset()
                res_v12 = eng.generate_ids_ex(
                    prompt, params, GenOptions(abi_version=TRIPI_ENGINE_ABI_V1_2)
                )
                self.assertEqual(res_v12.ids, res_a.ids)

                # Unknown option flags fail cleanly without leaking
                with self.assertRaises(TriPiEngineError):
                    eng.generate_ids_ex(prompt, params, GenOptions(flags=1))

                # Stop string pinning: harness checks params->stop_strings for "STOP_AT_2"
                res_stop = eng.generate_ids(
                    prompt,
                    GenParams(max_new=6, seed=1234, stop_strings=("ignored", "STOP_AT_2")),
                )
                self.assertEqual(len(res_stop.ids), 2)
                self.assertEqual(res_stop.stats.finish_reason, "stop")

                # 2. Callback cancellation (return True / non-zero on 2nd token)
                cancel_seen = []

                def cancel_cb(tid: int, piece: bytes):
                    cancel_seen.append(tid)
                    return len(cancel_seen) >= 2

                res_cancel = eng.generate_ids_ex(prompt, params, None, callback=cancel_cb)
                self.assertEqual(len(cancel_seen), 2)
                self.assertEqual(res_cancel.ids, res_a.ids[:2])
                self.assertEqual(res_cancel.stats.finish_reason, "cancelled")
                self.assertEqual(freed_addrs, returned_addrs)

                # 3. Callback raises Python exception: MUST cancel native loop, run tripi_abi_free()
                #    on the EXACT returned native pointer, and re-raise AFTER native cleanup!
                frees_before = len(freed_addrs)
                exc_seen = []

                def exploding_cb(tid: int, piece: bytes):
                    exc_seen.append(tid)
                    if len(exc_seen) == 2:
                        raise _CustomCallbackError("callback boom on token 2")
                    return 0

                with self.assertRaises(_CustomCallbackError) as exc_ctx:
                    eng.generate_ids_ex(prompt, params, GenOptions(), callback=exploding_cb)
                self.assertEqual(str(exc_ctx.exception), "callback boom on token 2")
                self.assertEqual(len(exc_seen), 2)
                self.assertEqual(len(freed_addrs), frees_before + 1)
                self.assertEqual(freed_addrs, returned_addrs)

                # Engine must remain healthy and unlocked after callback exception
                after = eng.generate_ids(prompt, GenParams(max_new=2, seed=99))
                self.assertEqual(len(after.ids), 2)
                self.assertEqual(freed_addrs, returned_addrs)
        finally:
            self.lib.tripi_abi_engine_generate_ids = orig_gen
            self.lib.tripi_abi_engine_generate_ids_ex = orig_gen_ex
            self.lib.tripi_abi_free = orig_free

    def test_per_engine_rlock_reentrancy_and_thread_serialization(self) -> None:
        with Engine(self.gguf_path, lib=self.lib, tmax=512) as eng:
            # 1. Re-entrant callback on same thread may call decode_piece() & info() without deadlocking
            decoded_in_cb = []

            def reentrant_cb(tid: int, _piece: bytes):
                _ = eng.info()
                decoded_in_cb.append(eng.decode_piece(tid % 256))
                return 0

            res = eng.generate_ids([1, 2], GenParams(max_new=4, seed=11), callback=reentrant_cb)
            self.assertEqual(len(res.ids), 4)
            self.assertEqual(len(decoded_in_cb), 4)

            # 2. 8 concurrent threads share one Engine; native atomic in_flight guard fails on any race
            barrier = threading.Barrier(8)
            errors = []

            def worker(tid_idx: int) -> None:
                try:
                    barrier.wait(timeout=5.0)
                    for step_i in range(20):
                        ids = eng.encode("hi \U0001f600", add_bos=True)
                        self.assertEqual(eng.decode(ids, skip_special=True), "hi \U0001f600")
                        _ = eng.decode_piece(0xF0)
                        t = eng.prefill([1, 2], pos0=0)
                        _ = eng.step(t, pos=2)
                        g = eng.generate_ids([1, 2], GenParams(max_new=3, seed=tid_idx * 100 + step_i))
                        self.assertEqual(len(g.ids), 3)
                        self.assertEqual(eng.last_error(), 0)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=30.0)
                self.assertFalse(th.is_alive(), "worker thread hung")
            self.assertEqual(errors, [], f"Concurrent thread serialization failures: {errors!r}")

    def test_abi_v13_sampler_controls_logit_biases_and_logprob_callback(self) -> None:
        returned_addrs = []
        freed_addrs = []
        orig_free = self.lib.tripi_abi_free
        orig_gen_ex = self.lib.tripi_abi_engine_generate_ids_ex

        def spy_gen_ex(*args):
            rc = orig_gen_ex(*args)
            out_ptr_ref = args[7]
            if out_ptr_ref is not None:
                val = out_ptr_ref._obj.value
                if val:
                    returned_addrs.append(int(val))
            return rc

        def spy_free(ptr: ctypes.c_void_p) -> None:
            addr = ptr.value if isinstance(ptr, ctypes.c_void_p) else int(ptr or 0)
            freed_addrs.append(addr)
            orig_free(ptr)

        self.lib.tripi_abi_engine_generate_ids_ex = spy_gen_ex
        self.lib.tripi_abi_free = spy_free
        try:
            with Engine(self.gguf_path, lib=self.lib, tmax=512) as eng:
                prompt = [5, 17, 29]
                params = GenParams(max_new=4, temperature=0.0, seed=42)

                # 1. Strong positive logit_bias via dict forces target token 42 via real tripi_sampler.c
                lp_events: list[TokenLogprob] = []
                opts_bias_dict = GenOptions(
                    min_p=0.05,
                    typical_p=0.95,
                    presence_penalty=0.25,
                    frequency_penalty=0.15,
                    penalty_window=32,
                    logit_biases={42: 50.0, 43: 10.0},
                    logprobs=True,
                    top_logprobs=3,
                    logprob_callback=lambda ev: lp_events.append(ev),
                )
                res_dict = eng.generate_ids_ex(prompt, params, opts_bias_dict)
                self.assertEqual(len(res_dict.ids), 4)
                self.assertEqual(res_dict.ids[0], 42)
                self.assertEqual(len(lp_events), 4)
                for idx, ev in enumerate(lp_events):
                    self.assertIsInstance(ev, TokenLogprob)
                    self.assertEqual(ev.token_id, res_dict.ids[idx])
                    self.assertIsInstance(ev.utf8_bytes, bytes)
                    self.assertLessEqual(ev.logprob, 0.0)
                    self.assertGreater(ev.draw_prob, 0.0)
                    self.assertLessEqual(ev.draw_prob, 1.0001)
                    self.assertEqual(len(ev.top_alternatives), 3)
                    for alt in ev.top_alternatives:
                        self.assertIsInstance(alt, LogprobAlt)
                        self.assertIsInstance(alt.utf8_bytes, bytes)
                        self.assertLessEqual(alt.logprob, 0.0)
                    # Top alternatives must be sorted descending by logprob
                    self.assertGreaterEqual(
                        ev.top_alternatives[0].logprob, ev.top_alternatives[1].logprob
                    )
                    self.assertGreaterEqual(
                        ev.top_alternatives[1].logprob, ev.top_alternatives[2].logprob
                    )
                # Confirm borrowed utf8_bytes survived callback return as copied Python bytes
                self.assertEqual(lp_events[0].utf8_bytes, b"*")  # ASCII 42 == '*'

                # 2. Sequence of LogitBias & (token_id, bias) tuples + logprob_callback kwarg
                eng.reset()
                lp_kw: list[TokenLogprob] = []
                res_seq = eng.generate_ids_ex(
                    prompt,
                    params,
                    GenOptions(
                        logit_biases=[LogitBias(44, 50.0), (45, 10.0)],
                        logprobs=True,
                        top_logprobs=2,
                    ),
                    logprob_callback=lambda ev: lp_kw.append(ev),
                )
                self.assertEqual(res_seq.ids[0], 44)
                self.assertEqual(len(lp_kw), 4)
                self.assertEqual(len(lp_kw[0].top_alternatives), 2)

                # 3. Convenience: passing logprob_callback with options=None auto-enables v1.3 logprobs
                eng.reset()
                lp_auto: list[TokenLogprob] = []
                res_auto = eng.generate_ids_ex(
                    prompt,
                    GenParams(max_new=3, temperature=0.8, top_k=20, top_p=0.9, seed=77),
                    None,
                    logprob_callback=lambda ev: lp_auto.append(ev),
                )
                self.assertEqual(len(res_auto.ids), 3)
                self.assertEqual(len(lp_auto), 3)

                # 4. Logprob callback cancellation (return True on 2nd token)
                eng.reset()
                cancel_lps: list[TokenLogprob] = []

                def cancel_lp(ev: TokenLogprob):
                    cancel_lps.append(ev)
                    return len(cancel_lps) >= 2

                res_cancel = eng.generate_ids_ex(
                    prompt,
                    GenParams(max_new=5, temperature=0.0, seed=42),
                    GenOptions(logprobs=True, top_logprobs=2, logprob_callback=cancel_lp),
                )
                self.assertEqual(len(cancel_lps), 2)
                self.assertEqual(len(res_cancel.ids), 2)
                self.assertEqual(res_cancel.stats.finish_reason, "cancelled")

                # 5. Logprob callback exception: frees exact native buffer, unlocks engine, re-raises
                frees_before = len(freed_addrs)
                exc_lps: list[TokenLogprob] = []

                def exploding_lp(ev: TokenLogprob):
                    exc_lps.append(ev)
                    if len(exc_lps) == 2:
                        raise _CustomCallbackError("logprob callback boom on token 2")
                    return 0

                with self.assertRaises(_CustomCallbackError) as lp_exc:
                    eng.generate_ids_ex(
                        prompt,
                        GenParams(max_new=5, temperature=0.0, seed=42),
                        GenOptions(logprobs=True, top_logprobs=2, logprob_callback=exploding_lp),
                    )
                self.assertEqual(str(lp_exc.exception), "logprob callback boom on token 2")
                self.assertEqual(len(exc_lps), 2)
                self.assertEqual(len(freed_addrs), frees_before + 1)
                self.assertEqual(freed_addrs, returned_addrs)

                # Engine remains healthy after logprob callback exception
                res_after = eng.generate_ids_ex(
                    prompt, GenParams(max_new=2, temperature=0.0, seed=9), GenOptions(logprobs=True)
                )
                self.assertEqual(len(res_after.ids), 2)
                self.assertEqual(freed_addrs, returned_addrs)

                # 6. Validation errors: conflicting callback args, pre-v1.3 version with v1.3 fields,
                #    logprob_callback with logprobs=False, OOB logit bias, bad range min_p/top_logprobs
                with self.assertRaises(ValueError):
                    eng.generate_ids_ex(
                        prompt,
                        params,
                        GenOptions(logprobs=True, logprob_callback=lambda ev: None),
                        logprob_callback=lambda ev: None,
                    )
                with self.assertRaises(ValueError):
                    eng.generate_ids_ex(
                        prompt,
                        params,
                        GenOptions(abi_version=TRIPI_ENGINE_ABI_V1_2, min_p=0.1),
                    )
                with self.assertRaises(TriPiEngineError):
                    eng.generate_ids_ex(
                        prompt,
                        params,
                        GenOptions(logprobs=False, logprob_callback=lambda ev: None),
                    )
                with self.assertRaises(TriPiEngineError):
                    eng.generate_ids_ex(
                        prompt, params, GenOptions(logit_biases={999999: 1.0})
                    )
                with self.assertRaises(TriPiEngineError):
                    eng.generate_ids_ex(prompt, params, GenOptions(min_p=1.5))
                with self.assertRaises(TriPiEngineError):
                    eng.generate_ids_ex(prompt, params, GenOptions(logprobs=True, top_logprobs=25))
                with self.assertRaises(TypeError):
                    eng.generate_ids_ex(
                        prompt, params, GenOptions(logit_biases="bad")  # type: ignore[arg-type]
                    )
        finally:
            self.lib.tripi_abi_engine_generate_ids_ex = orig_gen_ex
            self.lib.tripi_abi_free = orig_free


if __name__ == "__main__":
    unittest.main(verbosity=2)
