# SPDX-License-Identifier: MIT
# Adapted from Basalt tools/quality_suite/test_score.py (https://github.com/jesdga95/basalt, commit 8ae27925).
# Copyright (c) 2026 Jesús Gulfo. MIT License; the full text is in LICENSE-basalt in this directory.
# Changes for llama.cpp: tests of the reference builder on synthetic data and the fake projector. The changes are under the llama.cpp licence (MIT, the ggml authors).
import json
import os
import unittest

from helpers import REF_ARGS, World, br, direct_reference, fp, np, qc, run_cli


class TestRefArgs(unittest.TestCase):
    def test_qs_p_15_check_ref_args(self):
        self.assertEqual(br.check_ref_args(REF_ARGS), [])
        self.assertEqual(br.check_ref_args(REF_ARGS.replace("--fit off", "--fit=off")), [])
        self.assertEqual(br.check_ref_args(REF_ARGS.replace("-ngl 0", "-ngl all")), [])

        def bad(args, needle):
            probs = br.check_ref_args(args)
            self.assertTrue(any(needle in p for p in probs), (args, probs))
        bad(REF_ARGS.replace("--fit off", "--fit on"), "--fit")
        bad(REF_ARGS.replace("--fit off ", ""), "--fit")
        bad(REF_ARGS.replace("-ngl 0", "-ngl auto"), "-ngl")
        bad(REF_ARGS.replace("-ngl 0 ", ""), "-ngl")
        bad(REF_ARGS.replace("-ngl 0", "-ngl -1"), "-ngl")
        bad(REF_ARGS.replace("-fa off", "-fa auto"), "-fa")
        bad(REF_ARGS.replace("-fa off", ""), "-fa")
        for flag in ("-c 4096", "-t 2", "-b 512", "-ub 512", "-ctk f16", "-ctv f16", "-dev none"):
            bad(REF_ARGS.replace(flag, ""), flag.split()[0])
        bad(REF_ARGS.replace("-dev none", "-dev CUDA0,CUDA1"), "several devices")
        self.assertEqual(br.check_ref_args(REF_ARGS.replace("-dev none", "-dev CUDA0,CUDA1 -sm none")), [])
        self.assertEqual(br.check_ref_args(REF_ARGS.replace("-dev none", "-dev CUDA0,CUDA1 -ts 1,0")), [])
        self.assertEqual(br.check_ref_args(REF_ARGS.replace("-dev none", "-dev CUDA0")), [])
        bad(REF_ARGS + " --chat-template chatml", "chat-template")
        self.assertEqual(br.check_ref_args(REF_ARGS.split()), [])        # a list works too

    def test_qs_p_15b_network_and_extra_file_options_refused(self):
        # the names the projector refuses (llama-qsuite.cpp is_network_option), normalised like the parser; never values or paths
        for opt in ("-hf a/b", "-hfr a/b", "--hf-repo a/b", "--hf-repo=a/b", "--hf_repo a/b", "-hff f", "--hf-file f", "-hft T", "--hf-token=T",
                    "-mu http://x/y", "--model-url http://x/y", "--model_url=http://x/y", "-dr x/y", "--docker-repo x/y", "-mmu u",
                    "--mmproj-url u", "--spec-draft-hf a/b", "-hfd a/b", "-hfrd a/b", "--hf-repo-draft a/b"):
            probs = br.check_ref_args(REF_ARGS + " " + opt)
            self.assertTrue(any("network" in p for p in probs), (opt, probs))
        for opt in ("--lora x.gguf", "--lora-scaled x.gguf 0.5", "--control-vector c.gguf", "--control_vector=c.gguf", "--preset p.ini", "--config c.ini"):
            probs = br.check_ref_args(REF_ARGS + " " + opt)
            self.assertTrue(any("outside the model identity" in p for p in probs), (opt, probs))
        self.assertEqual(br.check_ref_args(REF_ARGS + " --alias my-hf-model.gguf -m /models/x-hf.gguf"), [])   # values are never matched
        self.assertTrue(br.check_ref_args(REF_ARGS.split() + ["--hf_repo=a/b"]))                                # a list works too


class TestAssemble(unittest.TestCase):
    def setUp(self):
        self.recs = [{"id": "a", "kind": "chat", "ids": [1, 5, 6, 7], "n_prompt": 2, "bos": 1, "stop": "cap"},
                     {"id": "b", "kind": "code", "ids": [1, 8, 9], "n_prompt": 2, "bos": 1, "stop": "eog"}]
        self.rows = [
            {"seq_index": 1, "pos": 1, "leftover": 0.0, "target_lp": -0.5, "top1": 9, "head_ids": [9], "head_lp": [-0.5], "tail_ids": [], "tail_lp": []},
            {"seq_index": 0, "pos": 1, "leftover": 0.25, "target_lp": -1.0, "top1": 6, "head_ids": [6, 3], "head_lp": [-1.0, -2.0],
             "tail_ids": [4], "tail_lp": [-3.0]},
            {"seq_index": 0, "pos": 2, "leftover": 0.1, "target_lp": -0.1, "top1": 7, "head_ids": [7], "head_lp": [-0.1], "tail_ids": [2, 2], "tail_lp": [-4.0, -4.0]}]

    def test_qs_p_16_assemble_layout(self):
        meta = {"mode": "serve", "n_vocab": 64}
        t, md = br.assemble(self.recs, self.rows, meta)
        self.assertEqual(list(t["conv_off"]), [0, 4, 7])
        self.assertEqual(list(t["tokens"]), [1, 5, 6, 7, 1, 8, 9])
        self.assertEqual(list(t["roles"]), [0, 2, 1, 1, 0, 2, 1])
        self.assertEqual(list(t["row_off"]), [0, 0, 2, 3, 3, 3, 4, 4])
        self.assertEqual(list(t["topk_ids"]), [6, 3, 7, 9])
        self.assertEqual(list(t["leftover"]), list(np.array([0, 0.25, 0.1, 0, 0, 0, 0], np.float32)))
        self.assertEqual(list(t["tail_off"]), [0, 0, 1, 3, 3, 3, 3, 3])
        self.assertEqual(list(t["tail_ids"]), [4, 2, 2])
        self.assertEqual(t["target_lp"][5], np.float32(-0.5))
        self.assertEqual(t["topk_lp"].dtype, np.float32)
        self.assertEqual(md["n_convs"], "2")
        self.assertEqual(md["ids"], '["a","b"]')
        self.assertEqual(md["format"], br.FORMAT)
        self.assertEqual(md["mode"], "serve")
        with self.assertRaises(ValueError):
            br.assemble(self.recs, self.rows + [self.rows[0]], meta)       # duplicate row
        bad = dict(self.rows[0], pos=2)
        with self.assertRaises(ValueError):
            br.assemble(self.recs, [bad], meta)                            # the last token has no row


class TestVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.md, cls.recs = direct_reference(4, "serve")

    def names(self, t, md):
        return {n: ok for n, ok, _ in br.verify(t, md)}

    def test_qs_p_17_verify_checks_and_defects(self):
        good = self.names(self.t, self.md)
        self.assertTrue(all(good.values()), good)
        self.assertGreaterEqual(len(good), 10)

        def mut(fn, md_fn=None):
            t = {k: v.copy() for k, v in self.t.items()}
            md = dict(self.md)
            fn(t)
            if md_fn:
                md_fn(md)
            return self.names(t, md)
        g = int(np.nonzero(np.diff(self.t["row_off"]) > 0)[0][0])
        a = int(self.t["row_off"][g])

        def swap(t):
            t["topk_lp"][a], t["topk_lp"][a + 1] = t["topk_lp"][a + 1], t["topk_lp"][a]
        self.assertFalse(mut(swap)["head_lp_nonincreasing"])
        self.assertFalse(mut(lambda t: t["topk_ids"].__setitem__(a + 1, t["topk_ids"][a]))["head_ids_unique_in_vocab"])
        self.assertFalse(mut(lambda t: t["topk_ids"].__setitem__(a, 999))["head_ids_unique_in_vocab"])
        self.assertFalse(mut(lambda t: t["leftover"].__setitem__(g, t["leftover"][g] + 1e-3))["mass_sums_to_one"])
        self.assertFalse(mut(lambda t: t["target_lp"].__setitem__(g, np.nan))["target_lp_finite"])

        self.assertFalse(mut(lambda t: t["row_off"].__setitem__(slice(1, None), t["row_off"][1:][::-1]))["offsets_monotone"])
        self.assertFalse(mut(lambda t: None, lambda md: md.pop("ref_key"))["metadata_complete"])
        self.assertFalse(mut(lambda t: None, lambda md: md.__setitem__("settings", "{bad"))["metadata_complete"])

        t2 = {k: v.copy() for k, v in self.t.items()}
        e = int(t2["row_off"][g + 1])
        t2["topk_ids"] = np.delete(t2["topk_ids"], np.arange(a, e))
        t2["topk_lp"] = np.delete(t2["topk_lp"], np.arange(a, e))
        k = np.diff(t2["row_off"])
        k[g] = 0
        t2["row_off"] = np.concatenate([[0], np.cumsum(k)]).astype(np.int64)
        self.assertFalse(self.names(t2, self.md)["rows_where_mode_says"])
        # a tail id inside the head, and a tail sample on a row whose f32 leftover is 0
        tr = [i for i in range(len(self.t["tail_off"]) - 1) if self.t["tail_off"][i + 1] > self.t["tail_off"][i]]
        if tr:
            h = tr[0]
            t3 = {k_: v.copy() for k_, v in self.t.items()}
            t3["tail_ids"][int(t3["tail_off"][h])] = t3["topk_ids"][int(t3["row_off"][h])]
            self.assertFalse(self.names(t3, self.md)["tail_outside_head"])
            self.assertFalse(mut(lambda t: t["leftover"].__setitem__(h, 0.0))["tail_samples_iff_leftover"])
        # leftover above tau on a row that is not cap-hit: one f32 ulp is tolerated, more is not
        short = [i for i in np.nonzero(np.diff(self.t["row_off"]) > 0)[0] if np.diff(self.t["row_off"])[i] < 8]
        if short:
            s = short[0]
            tau32 = np.float32(1e-6)
            ok_edge = mut(lambda t: t["leftover"].__setitem__(s, np.nextafter(tau32, np.float32(1))))
            self.assertTrue(ok_edge["leftover_below_tau_unless_cap"])
            self.assertFalse(mut(lambda t: t["leftover"].__setitem__(s, 2e-6))["leftover_below_tau_unless_cap"])

    def test_qs_p_17c_offsets_start_at_zero_and_tail_ids_in_range(self):
        t = {k: v.copy() for k, v in self.t.items()}
        t["row_off"] = t["row_off"] + 1
        self.assertFalse(self.names(t, self.md)["offsets_monotone"])
        t = {k: v.copy() for k, v in self.t.items()}
        if len(t["tail_ids"]):
            t["tail_ids"][0] = 10 ** 6
            self.assertFalse(self.names(t, self.md)["tail_outside_head"])

    def test_qs_p_17b_f32_zero_leftover_draws_nothing(self):
        # a leftover that is 0 in float32 draws no tail samples, and verify accepts it
        t, md, _ = direct_reference(2, "serve", cap=64)
        z = np.nonzero((np.diff(t["row_off"]) > 0) & (t["leftover"] == 0))[0]
        for g in z:
            self.assertEqual(t["tail_off"][g + 1], t["tail_off"][g])
        self.assertTrue(all(ok for _, ok, _ in br.verify(t, md)))

    def test_qs_p_17d_lq_floor_exception_in_self_project(self):
        # rows so sharp that f32(Lp) = 0 while the projector floors Lq to 2^-149: bitwise self_project must still pass, and count them
        w = World(n_prompts=4)
        rc, out, text = w.build("serve", "sharp", env={"FAKE_SKEW": "60"})
        self.assertEqual(rc, 0, text)
        comp = qc.jload(os.path.join(out, "ref.serve.safetensors.json"))
        sp = comp["release"]["self_project"]
        self.assertTrue(sp["ok"])
        self.assertGreater(sp["lq_floor_exception_rows"], 0)
        # a genuinely different leftover is still refused
        t, md = qc.st_load(os.path.join(out, "ref.serve.safetensors"))
        self.assertGreater(int((t["leftover"] == 0).sum()), 0)

    def test_qs_p_18_greedy_consistency(self):
        n, eq = br.greedy_consistency(self.t)
        self.assertGreater(n, 0)
        self.assertEqual(n, eq)
        t = {k: v.copy() for k, v in self.t.items()}
        g = int(np.nonzero(np.diff(t["row_off"]) > 0)[0][0])
        t["tokens"][g + 1] = (t["tokens"][g + 1] + 1) % 60
        self.assertEqual(br.greedy_consistency(t)[0] - br.greedy_consistency(t)[1], 1)


class TestRequests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.md, cls.recs = direct_reference(6, "batch")

    def test_qs_p_19_make_request(self):
        full = br.make_request(self.t, self.md, "full", "all")
        rows = sum(len(s["rows"]) for s in full)
        self.assertEqual(rows, int((np.diff(self.t["row_off"]) > 0).sum()))
        a = br.make_request(self.t, self.md, "full", "assistant")
        o = br.make_request(self.t, self.md, "full", "other")
        self.assertEqual(sum(len(s["rows"]) for s in a) + sum(len(s["rows"]) for s in o), rows)
        sm = br.make_request(self.t, self.md, "smoke", "all")
        self.assertEqual([s["conv_index"] for s in sm], [0, 2, 4])          # smoke_stride 2
        s0 = full[0]
        self.assertEqual(s0["n_prompt"], self.recs[0]["n_prompt"])
        pos, head, tail = s0["rows"][0]
        g = int(self.t["conv_off"][0]) + pos
        self.assertEqual(list(head), list(self.t["topk_ids"][self.t["row_off"][g]:self.t["row_off"][g + 1]]))
        mr = br.make_request(self.t, self.md, "full", "all", max_rows=10)
        n_mr = sum(len(s["rows"]) for s in mr)
        self.assertLessEqual(n_mr, 10)
        self.assertGreaterEqual(n_mr, 5)
        for s in full:
            self.assertTrue(all(p < len(s["tokens"]) - 1 for p, _, _ in s["rows"]))

    def test_qs_p_20_slim(self):
        s = br.slim(self.t, [1])
        self.assertEqual(int((np.diff(s["row_off"]) > 0).sum()), int(((np.diff(self.t["row_off"]) > 0)[:-1] & (self.t["roles"][1:] == 1)).sum()))
        for g in np.nonzero(np.diff(s["row_off"]) > 0)[0]:
            a, b = self.t["row_off"][g], self.t["row_off"][g + 1]
            self.assertEqual(list(s["topk_ids"][s["row_off"][g]:s["row_off"][g + 1]]), list(self.t["topk_ids"][a:b]))
            ta, tb = self.t["tail_off"][g], self.t["tail_off"][g + 1]
            self.assertEqual(list(s["tail_ids"][s["tail_off"][g]:s["tail_off"][g + 1]]), list(self.t["tail_ids"][ta:tb]))
        self.assertEqual(s["topk_ids"].dtype, np.int32)
        with self.assertRaises(ValueError):
            br.slim(self.t, [1], tau=1e-5)
        with self.assertRaises(ValueError):
            br.slim(self.t, [1], cap=8, tail_samples=1)


class TestBuildCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = World()
        cls.rc, cls.out, cls.stdout = cls.w.build("both", "ref21")

    def test_qs_p_21_build_end_to_end(self):
        self.assertEqual(self.rc, 0, self.stdout)
        self.assertIn("BUILD serve", self.stdout)
        self.assertIn("BUILD batch", self.stdout)
        for mode in ("serve", "batch"):
            p = os.path.join(self.out, "ref.%s.safetensors" % mode)
            comp = qc.jload(p + ".json")
            self.assertFalse(comp["released"])                 # until the bias check
            self.assertIsNone(comp["bias"])
            self.assertTrue(comp["release"]["self_project"]["ok"])
            self.assertTrue(all(c["ok"] for c in comp["release"]["verify"]))
            self.assertTrue(comp["pre_release_ok"])
            t, md = qc.st_load(p)
            self.assertEqual(md["mode"], mode)
            self.assertEqual(len(md["ref_key"]), 12)
            self.assertEqual(qc.jload(p + ".json")["file_sha256"], qc.file_sha256(p))
            self.assertEqual(sorted(json.loads(md["licences"])), ["repo0", "repo1"])
        t, md = qc.st_load(os.path.join(self.out, "ref.serve.safetensors"))
        n, eq = br.greedy_consistency(t)
        self.assertEqual(n, eq)
        self.assertEqual(json.loads(md["settings"])["n_ctx"], 4096)
        self.assertIn("LLAMA_EXT_MODEL_TUNE", md["ref_env"])
        # the two modes have different keys, the same prompts
        k2 = qc.st_load(os.path.join(self.out, "ref.batch.safetensors"))[1]["ref_key"]
        self.assertNotEqual(md["ref_key"], k2)

    def test_qs_p_21b_build_refusals(self):
        w = self.w
        rc, _, _ = w.build("serve", "bad1", ref_args=REF_ARGS.replace("--fit off", "--fit on"))
        self.assertEqual(rc, 2)
        rc, _, _ = w.build("serve", "bad2", ref_args=REF_ARGS.replace("-c 4096", "-c 2048"))
        self.assertEqual(rc, 2)
        bad = os.path.join(w.dir, "prompts_bad.jsonl")
        lines = qc.read_jsonl(w.prompts)[::-1]
        with open(bad, "w") as f:
            for r in lines:
                f.write(json.dumps(r) + "\n")
        argv = ["build", "--projector", w.projector, "--model", w.model, "--prompts", bad, "--manifest", w.manifest,
                "--ref-args", REF_ARGS, "--work-dir", w.work, "--config", w.config, "--out-dir", os.path.join(w.dir, "bad3"), "--no-store"]
        self.assertEqual(run_cli(br, argv)[0], 2)                  # the ids are not the manifest's, in its order
        argv2 = argv[:]
        argv2[argv2.index(bad)] = w.prompts
        argv2.remove("--no-store")
        self.assertEqual(run_cli(br, argv2)[0], 2)                 # no measurements_store and no --no-store

    def test_qs_p_22_request_cli(self):
        p = os.path.join(self.out, "ref.serve.safetensors")
        o = os.path.join(self.out, "r22.bin")
        rc, out, _ = run_cli(br, ["request", "--ref", p, "--out", o, "--slice", "smoke", "--role", "assistant"])
        self.assertEqual(rc, 0)
        r = qc.read_request(o)
        self.assertTrue(r["serve"])
        self.assertEqual(r["vocab_sha256"], fp.VOCAB_SHA)
        self.assertIn("REQUEST", out)
        rc, _, _ = run_cli(br, ["request", "--ref", p, "--out", o, "--max-rows", "7"])
        self.assertEqual(rc, 0)
        self.assertLessEqual(sum(len(s["rows"]) for s in qc.read_request(o)["seqs"]), 7)

    def test_qs_p_23_verify_cli(self):
        p = os.path.join(self.out, "ref.serve.safetensors")
        rc, out, _ = run_cli(br, ["verify", "--ref", p, "--json", os.path.join(self.out, "v.json")])
        self.assertEqual(rc, 0)
        self.assertIn("VERIFY mass_sums_to_one PASS", out)
        t, md = qc.st_load(p)
        t["leftover"] = t["leftover"] + np.float32(0.01) * (t["leftover"] > 0)
        t["leftover"][np.nonzero(np.diff(t["row_off"]) > 0)[0][0]] += np.float32(0.2)
        q = os.path.join(self.out, "defect.safetensors")
        qc.st_save(q, t, md)
        rc, out, _ = run_cli(br, ["verify", "--ref", q])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL", out)

    def test_qs_p_25_slim_cli(self):
        p = os.path.join(self.out, "ref.batch.safetensors")
        o = os.path.join(self.out, "slim.safetensors")
        self.assertEqual(run_cli(br, ["slim", "--ref", p, "--out", o, "--roles", "1"])[0], 0)
        t, md = qc.st_load(o)
        rows = np.diff(t["row_off"]) > 0
        self.assertTrue(np.all(t["roles"][1:][rows[:-1]] == 1))
        self.assertEqual(run_cli(br, ["slim", "--ref", p, "--out", o, "--roles", "1", "--tau", "1e-5"])[0], 2)


if __name__ == "__main__":
    unittest.main()
