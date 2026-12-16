# SPDX-License-Identifier: MIT
# Adapted from Basalt tools/quality_suite/test_score.py (https://github.com/jesdga95/basalt, commit 8ae27925).
# Copyright (c) 2026 Jesús Gulfo. MIT License; the full text is in LICENSE-basalt in this directory.
# Changes for llama.cpp: tests of the shared helpers on synthetic data. The changes are under the llama.cpp licence (MIT, the ggml authors).
import json
import math
import os
import struct
import subprocess
import unittest

from helpers import REF_ARGS, World, fp, np, qc, tmpdir


class TestConfigAndFormats(unittest.TestCase):
    def test_qs_p_01_defaults_and_overlay(self):
        d = qc.load_config(None)
        self.assertEqual((d["qsuite_tau"], d["qsuite_cap"], d["qsuite_tail_samples"]), (1e-6, 256, 8))
        self.assertEqual(d["qsuite_max_new"]["code"], 768)
        p = os.path.join(tmpdir(), "c.json")
        qc.jdump(p, {"qsuite_cap": 64, "qsuite_max_new": {"chat": 5}, "extra": 1})
        c = qc.load_config(p)
        self.assertEqual(c["qsuite_cap"], 64)
        self.assertEqual(c["qsuite_max_new"]["chat"], 5)
        self.assertEqual(c["qsuite_max_new"]["code"], 768)      # dicts are merged
        self.assertEqual(c["extra"], 1)
        self.assertEqual(qc.DEFAULTS["qsuite_cap"], 256)         # the defaults are not mutated

    def test_qs_p_02_safetensors_golden_bytes(self):
        p = os.path.join(tmpdir(), "g.st")
        qc.st_save(p, {"b": np.array([5, 6, 7], np.uint8), "a": np.array([1, 2], np.int32)}, {"k": "v"})
        hdr = (b'{"__metadata__":{"k":"v"},"a":{"dtype":"I32","shape":[2],"data_offsets":[0,8]},'
               b'"b":{"dtype":"U8","shape":[3],"data_offsets":[8,11]}}')
        hdr += b" " * (-len(hdr) % 8)
        want = struct.pack("<Q", len(hdr)) + hdr + struct.pack("<2i", 1, 2) + bytes([5, 6, 7])
        self.assertEqual(qc.read_bytes(p), want)
        self.assertEqual(len(hdr) % 8, 0)

    def test_qs_p_03_safetensors_round_trip_and_refusals(self):
        d = tmpdir()
        t = {"x": np.arange(5, dtype=np.int64), "y": np.array([1.5, -2.0], np.float32), "z": np.zeros(0, np.int32)}
        p = os.path.join(d, "r.st")
        qc.st_save(p, t, {"m": "1"})
        t2, m2 = qc.st_load(p)
        self.assertEqual(m2, {"m": "1"})
        for k in t:
            self.assertTrue(np.array_equal(t[k], t2[k]) and t[k].dtype == t2[k].dtype)
        raw = qc.read_bytes(p)
        trunc = os.path.join(d, "t.st")
        qc.write_bytes(trunc, raw[:-3])
        with self.assertRaises(ValueError):
            qc.st_load(trunc)

        def with_header(h, data=b"\0" * 16):
            hb = json.dumps(h).encode()
            hb += b" " * (-len(hb) % 8)
            q = os.path.join(d, "h.st")
            qc.write_bytes(q, struct.pack("<Q", len(hb)) + hb + data)
            return q
        with self.assertRaises(ValueError):       # overlapping
            qc.st_load(with_header({"a": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
                                    "b": {"dtype": "U8", "shape": [8], "data_offsets": [4, 12]}}))
        with self.assertRaises(ValueError):       # out of range
            qc.st_load(with_header({"a": {"dtype": "U8", "shape": [32], "data_offsets": [0, 32]}}))
        with self.assertRaises(ValueError):       # unknown dtype
            qc.st_load(with_header({"a": {"dtype": "F4", "shape": [2], "data_offsets": [0, 8]}}))
        big = os.path.join(d, "big.st")
        qc.write_bytes(big, struct.pack("<Q", 200 * 1000 * 1000) + b"{}")
        with self.assertRaises(ValueError):       # a header over 100 MB
            qc.st_load(big)

    def test_qs_p_04_splitmix64_and_uniforms(self):
        s, out = 0, []
        for _ in range(3):
            s, z = qc.splitmix64(s)
            out.append(z)
        self.assertEqual(out, [0xe220a8397b1dcdaf, 0x6e789e6aa1b965f4, 0x06c45d188009454f])
        want, (st, z) = [], (5 ^ (3 << 32) ^ 7, 0)
        for _ in range(2):
            st, z = qc.splitmix64(st)
            want.append((z >> 11) * 2.0 ** -53)
        self.assertEqual(qc.uniforms(5, 3, 7, 2), want)
        self.assertTrue(all(0 <= u < 1 for u in qc.uniforms(1, 2, 3, 50)))
        # the numpy stream is the same sequence
        st, vals = 9, []
        for _ in range(4):
            st, z = qc.splitmix64(st)
            vals.append(z)
        self.assertEqual([int(x) for x in qc.splitmix_stream(9, 4)], vals)

    def test_qs_p_05_log_softmax(self):
        rng = np.random.default_rng(1)
        lg = rng.normal(size=500).astype(np.float32) * 20
        lp, top = qc.log_softmax(lg)
        self.assertLess(abs(np.exp(lp).sum() - 1), 1e-12)
        self.assertEqual(top, int(np.argmax(lg)))
        lp2, top2 = qc.log_softmax(np.array([1.0, 3.0, 3.0, 2.0], np.float32))
        self.assertEqual(top2, 1)                       # ties go to the smaller id
        lp3, _ = qc.log_softmax(np.array([1e4, 1e4 + 1], np.float32))
        self.assertTrue(np.all(np.isfinite(lp3)))

    def test_qs_p_06_head_cut(self):
        p = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
        lp = np.log(p)
        self.assertEqual(list(qc.head_cut(lp, 1e-6, 256)), [0, 1, 2, 3, 4])     # tie 3,4 goes to the smaller id first
        self.assertEqual(list(qc.head_cut(lp, 0.15, 256)), [0, 1, 2])           # cumulative 0.9 >= 0.85
        self.assertEqual(list(qc.head_cut(lp, 1e-6, 2)), [0, 1])                # the cap
        self.assertEqual(len(qc.head_cut(lp, 0.99, 256)), 1)                    # k >= 1
        tie = np.log(np.array([0.25, 0.25, 0.25, 0.25]))
        self.assertEqual(list(qc.head_cut(tie, 0.4, 256)), [0, 1, 2])

    def test_qs_p_07_tail_mass_is_direct(self):
        V = 1000
        p = np.full(V, 1e-15)
        p[7] = 1.0 - 999e-15
        lp = np.log(p)
        direct = qc.tail_mass(lp, [7])
        self.assertLess(abs(direct - 999e-15) / 999e-15, 1e-12)
        subtract = 1.0 - float(np.exp(lp[7]))
        self.assertGreater(abs(subtract - 999e-15) / 999e-15, 1e-6)            # 1 - sum(head) cancels

    def test_qs_p_08_tail_samples(self):
        # exact ids on a fixed case
        p = np.full(10, 0.1)
        lp = np.log(p)
        head = [0, 1]
        Lp = qc.tail_mass(lp, head)
        got = qc.tail_sample(lp, head, Lp, 3, 0, 0, 0)
        us = sorted(qc.uniforms(0, 0, 0, 3))
        c = np.cumsum(np.exp(lp[2:]))
        want = [2 + next(i for i, x in enumerate(c) if x > u * Lp) for u in us]
        self.assertEqual(list(got), want)
        self.assertEqual(list(got), sorted(got))
        self.assertTrue(set(got) <= set(range(2, 10)))
        # frequencies match p_T within 4 binomial SDs
        pt = np.array([0.4, 0.3, 0.2, 0.1]) * 0.5
        lp = np.log(np.concatenate([[0.5], pt]))
        Lp = qc.tail_mass(lp, [0])
        n = 20000
        cnt = np.zeros(5)
        for r in range(n):
            for i in qc.tail_sample(lp, [0], Lp, 1, 3, r, 11):
                cnt[i] += 1
        for j, q in enumerate([0.4, 0.3, 0.2, 0.1], start=1):
            sd = math.sqrt(n * q * (1 - q))
            self.assertLess(abs(cnt[j] - n * q), 4 * sd)
        # boundary rule: draws beyond the cumulative sum take the last tail id with p > 0
        with np.errstate(divide="ignore"):
            lp = np.log(np.array([0.5, 0.2, 0.2, 0.0]))
        ids = qc.tail_sample(lp, [0], 1.0, 200, 0, 0, 0)       # Lp larger than the true tail mass: some u * Lp > c[-1]
        self.assertEqual(max(ids), 2)
        self.assertNotIn(3, ids)
        self.assertEqual(len(qc.tail_sample(lp, [0], 0.0, 8, 0, 0, 0)), 0)

    def test_qs_p_09_roles(self):
        r = qc.roles_from_corpus({"ids": [1, 5, 6, 7, 8, 2], "n_prompt": 3, "bos": 1})
        self.assertEqual(list(r), [0, 2, 2, 1, 1, 1])                # the EOG stays role 1
        r = qc.roles_from_corpus({"ids": [5, 6, 7, 8], "n_prompt": 2, "bos": 0})
        self.assertEqual(list(r), [2, 2, 1, 1])

    def test_qs_p_10_rows_for_mode(self):
        rec = {"ids": [1, 5, 6, 7, 8, 2], "n_prompt": 3, "bos": 1}
        self.assertEqual(qc.rows_for_mode(rec, "serve"), [2, 3, 4])            # n_prompt-1 .. n-2
        self.assertEqual(qc.rows_for_mode(rec, "batch", (1, 2)), [0, 1, 2, 3, 4])
        self.assertEqual(qc.rows_for_mode(rec, "batch", (1,)), [2, 3, 4])
        self.assertNotIn(5, qc.rows_for_mode(rec, "batch"))                   # never the last token

    def test_qs_p_11_smoke_slice(self):
        self.assertEqual(qc.smoke_convs(25, 10), [0, 10, 20])
        self.assertEqual(len(qc.smoke_convs(180, 10)), 18)
        self.assertEqual(qc.smoke_convs(3, 1), [0, 1, 2])

    def test_qs_p_12_request_round_trip(self):
        d = tmpdir()
        p = os.path.join(d, "r.bin")
        seqs = [{"tokens": np.array([1, 5, 6, 7], np.int32), "n_prompt": 2, "conv_index": 3,
                 "rows": [(1, np.array([6, 9], np.int32), np.array([4], np.int32)), (2, np.array([7], np.int32), np.array([], np.int32))]},
                {"tokens": np.array([1, 2], np.int32), "n_prompt": 1, "conv_index": 5, "rows": []}]
        qc.write_request(p, seqs, fp.V, fp.VOCAB_SHA, True)
        r = qc.read_request(p)
        self.assertEqual((r["n_vocab"], r["serve"], r["vocab_sha256"]), (fp.V, True, fp.VOCAB_SHA))
        self.assertEqual(r["seqs"][0]["conv_index"], 3)
        self.assertEqual([list(h) for _, h, _ in r["seqs"][0]["rows"]], [[6, 9], [7]])
        self.assertEqual(qc.request_shape(r), ([2, 1], [1, 0]))
        raw = qc.read_bytes(p)
        for bad in (b"XXXX" + raw[4:], raw[:-2], raw + b"\0\0\0\0"):
            q = os.path.join(d, "bad.bin")
            qc.write_bytes(q, bad)
            with self.assertRaises(qc.FormatError):
                qc.read_request(q)
        with self.assertRaises(qc.FormatError):
            qc.write_request(p, [{"tokens": [1, 2], "n_prompt": 1, "conv_index": 0, "rows": [(1, [1], [])]}], fp.V, fp.VOCAB_SHA, True)
        with self.assertRaises(qc.FormatError):
            qc.write_request(p, seqs, fp.V, "short", True)

    def test_qs_p_13_projector_outputs(self):
        w = World(n_prompts=2)
        rc, out_dir, _ = w.build("serve", "r13")
        self.assertEqual(rc, 0)
        t, md = qc.st_load(os.path.join(out_dir, "ref.serve.safetensors"))
        from build_reference import make_request
        seqs = make_request(t, md, "full", "assistant")
        req = os.path.join(out_dir, "q.bin")
        qc.write_request(req, seqs, fp.V, fp.VOCAB_SHA, True)
        out = os.path.join(out_dir, "o.bin")
        env = dict(os.environ)
        rc = subprocess.run([w.projector, "project", "--qs-request", req, "--qs-out", out, "--qs-mode", "serve", "-m", w.model]
                            + REF_ARGS.split(), env=env).returncode
        self.assertEqual(rc, 0)
        req_d = qc.read_request(req)
        ks, ms = qc.request_shape(req_d)
        o = qc.read_qspj(out, ks, ms)
        self.assertEqual(len(o["lp"]), len(ks))
        self.assertTrue(all(len(x) == k + m for x, k, m in zip(o["lp"], ks, ms)))
        with self.assertRaises(qc.FormatError):
            qc.read_qspj(out, [k + 1 for k in ks], ms)             # a size mismatch is refused
        qc.write_qsrf(os.path.join(out_dir, "rf.bin"), fp.V, [{"seq_index": 0, "pos": 1, "leftover": 0.5, "target_lp": -1.0, "top1": 3,
                                                               "head_ids": [3, 4], "head_lp": [-0.7, -1.2], "tail_ids": [9], "tail_lp": [-3.0]}])
        nv, rows = qc.read_qsrf(os.path.join(out_dir, "rf.bin"))
        self.assertEqual((nv, rows[0]["pos"], list(rows[0]["tail_ids"])), (fp.V, 1, [9]))
        qc.write_qsdp(os.path.join(out_dir, "dp.bin"), 4, [(0, 1, np.arange(4, dtype=np.float32))])
        got = list(qc.iter_qsdp(os.path.join(out_dir, "dp.bin")))
        self.assertEqual((got[0][0], got[0][1], list(got[0][2])), (0, 1, [0.0, 1.0, 2.0, 3.0]))
        with open(os.path.join(out_dir, "dp.bin"), "ab") as f:
            f.truncate(os.path.getsize(os.path.join(out_dir, "dp.bin")) - 4)
        with self.assertRaises(qc.FormatError):
            list(qc.iter_qsdp(os.path.join(out_dir, "dp.bin")))

    def test_qs_p_14_sidecar(self):
        w = World(n_prompts=2)
        rc, out_dir, _ = w.build("serve", "r14")
        s = qc.read_sidecar(os.path.join(out_dir, "corpus.jsonl.json"))
        self.assertTrue(s["ok"] and s["fit_params"] is False)
        bad = os.path.join(out_dir, "bad.json")
        d = dict(s)
        d.pop("projector_sha256")
        qc.jdump(bad, d)
        with self.assertRaises(qc.FormatError):
            qc.read_sidecar(bad)
        qc.jdump(bad, {"format": "llama-qsuite-sidecar-v1", "mode": "project", "ok": False, "argv": [], "failure": "x"})
        self.assertFalse(qc.read_sidecar(bad)["ok"])        # a failure sidecar needs only the basics


class TestEnvAndPaths(unittest.TestCase):
    def test_qs_p_42_scrubbed_env(self):
        base = {"LLAMA_ARG_N_GPU_LAYERS": "9", "LLAMA_EXT_ZERO_COPY": "1", "GGML_BACKEND_PATH": "/x", "CUDA_VISIBLE_DEVICES": "0",
                "PATH": "/usr/bin", "HOME": "/h"}
        e = qc.scrubbed_env({"LLAMA_EXT_MODEL_TUNE": "0"}, base)
        self.assertEqual(e, {"CUDA_VISIBLE_DEVICES": "0", "PATH": "/usr/bin", "HOME": "/h", "LLAMA_EXT_MODEL_TUNE": "0"})
        # end to end: the fake projector records the LLAMA_/GGML_/CUDA_ names it saw; the build must not pass inherited ones
        w = World(n_prompts=2)
        old = {k: os.environ.get(k) for k in ("LLAMA_ARG_THREADS", "GGML_VK_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
        os.environ.update({"LLAMA_ARG_THREADS": "99", "GGML_VK_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "0"})
        try:
            rc, out_dir, _ = w.build("serve", "r42")
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(rc, 0)
        for f in ("corpus.jsonl", "ref_rows.serve.bin", "self_project.serve.bin"):
            env = qc.read_sidecar(os.path.join(out_dir, f + ".json"))["env"]
            self.assertNotIn("LLAMA_ARG_THREADS", env)
            self.assertNotIn("GGML_VK_VISIBLE_DEVICES", env)
            self.assertEqual(env.get("LLAMA_EXT_MODEL_TUNE"), "0")
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")          # kept and recorded

    def test_qs_p_43_optimizer_import(self):
        code = ("import sys; sys.path.insert(0, %r); import qs_common as q; q.ensure_optimizer_path(); "
                "import opt.kld, opt.store, opt.steps, opt.config, opt.common; "
                "assert q.env_scrub_prefixes() is opt.kld.ENV_SCRUB; print('IMPORTED')" % os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        r = subprocess.run([__import__("sys").executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertIn("IMPORTED", r.stdout, r.stderr)
        self.assertTrue(qc.optimizer_path().endswith(os.path.join("tools", "optimizer")))

    def test_qs_p_44_context_size(self):
        self.assertEqual(qc.context_size({"qsuite_max_len": 4096, "qsuite_n_ctx": None}), 4096)
        self.assertEqual(qc.context_size({"qsuite_max_len": 4000, "qsuite_n_ctx": None}), 4096)
        self.assertEqual(qc.context_size({"qsuite_max_len": 4096, "qsuite_n_ctx": 8192}), 8192)
        with self.assertRaises(ValueError):
            qc.context_size({"qsuite_max_len": 4096, "qsuite_n_ctx": 2048})


if __name__ == "__main__":
    unittest.main()
