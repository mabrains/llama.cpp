# SPDX-License-Identifier: MIT
# Adapted from Basalt tools/quality_suite/test_score.py (https://github.com/jesdga95/basalt, commit 8ae27925).
# Copyright (c) 2026 Jesús Gulfo. MIT License; the full text is in LICENSE-basalt in this directory.
# Changes for llama.cpp: tests of the scorer, the gates, the sessions, the bias check and the store records on synthetic data. The changes are under the llama.cpp licence (MIT, the ggml authors).
import json
import math
import os
import unittest

from helpers import REF_ARGS, World, br, direct_reference, fp, np, qc, run_cli, score, tmpdir


def joined(conv, k, m, rh, rt, Lp, rtgt, rtop1, th, tt, Lq, ttgt, ttop1, n_convs, role=None, cap=None):
    R = len(k)
    return score.make_joined(conv, role if role is not None else [1] * R, k, m, rh, rt, Lp, rtgt, rtop1, th, tt, Lq, ttgt, ttop1, n_convs, cap)


def synthetic_rows(n_conv, per_conv, rng, k=3, shift=0.05):
    """Rows with a head of k entries and no tail: a test that differs from the reference by `shift` noise."""
    conv, rh, th, Lp, Lq = [], [], [], [], []
    for c in range(n_conv):
        for _ in range(per_conv):
            p = rng.dirichlet(np.ones(k + 1))
            head, left = p[:k], p[k]
            q_head = head * np.exp(rng.normal(scale=shift, size=k))
            conv.append(c)
            rh.append(np.log(head))
            th.append(np.log(q_head))
            Lp.append(left)
            Lq.append(max(1.0 - q_head.sum(), 1e-3))
    R = len(conv)
    return joined(conv, [k] * R, [0] * R, np.concatenate(rh), [], Lp, np.zeros(R), [0] * R, np.concatenate(th), [], Lq,
                  np.zeros(R), [0] * R, n_conv)


class TestPerRow(unittest.TestCase):
    def test_qs_p_27_per_row_estimators(self):
        # K_b is Basalt's formula on a toy case
        a = np.log([0.5, 0.3])
        c = np.log([0.4, 0.35])
        Lp, Lq = 0.2, 0.25
        d = joined([0], [2], [0], a, [], [Lp], [-1.0], [0], c, [], [Lq], [-1.1], [0], 1)
        pr = score.per_row(d)
        want = float(np.sum(np.exp(a) * (a - c)) + Lp * np.log(Lp / Lq))
        self.assertAlmostEqual(pr["kld_bucket"][0], want, places=12)
        self.assertEqual(pr["tail_term"][0], 0.0)
        self.assertEqual(pr["same"][0], 1.0)
        self.assertAlmostEqual(pr["dp"][0], 0.4 - 0.5, places=12)
        self.assertAlmostEqual(pr["nll_ref"][0], 1.0)
        # an unbiased correction: the mean over 2000 seeds is within 3 SE of the exact KL, K_b is low
        rng = np.random.default_rng(5)
        V, cap, m = 200, 6, 8
        lp_p = np.log(rng.dirichlet(np.full(V, 0.5)))
        lp_q = np.log(np.exp(lp_p) * np.exp(rng.normal(scale=0.7, size=V)))
        lp_q -= np.log(np.exp(lp_q).sum())
        exact = float(np.sum(np.exp(lp_p) * (lp_p - lp_q)))
        head = qc.head_cut(lp_p, 1e-6, cap)
        Lp = float(np.float32(qc.tail_mass(lp_p, head)))
        Lq = float(np.float32(qc.tail_mass(lp_q, head)))
        rows = 2000
        rt, tt = [], []
        for s in range(rows):
            ids = qc.tail_sample(lp_p, head, Lp, m, 0, s, 0)
            rt.append(lp_p[ids].astype(np.float32))
            tt.append(lp_q[ids].astype(np.float32))
        d = joined(list(range(rows)), [cap] * rows, [m] * rows, np.tile(lp_p[head].astype(np.float32), rows), np.concatenate(rt),
                   [Lp] * rows, [0] * rows, [int(head[0])] * rows, np.tile(lp_q[head].astype(np.float32), rows), np.concatenate(tt),
                   [Lq] * rows, [0] * rows, [int(head[0])] * rows, rows, cap=cap)
        pr = score.per_row(d)
        mean, se = pr["kld"].mean(), pr["kld"].std(ddof=1) / math.sqrt(rows)
        self.assertLess(abs(mean - exact), 3 * se, (mean, exact, se))
        self.assertLess(pr["kld_bucket"].mean(), exact - 5 * 1e-6)
        self.assertGreater(se, 0)
        self.assertEqual(int(pr["cap_hit"].sum()), rows)
        # q proportional to p on the tail: the tail term is exactly 0
        lp_q2 = lp_p.copy()
        mask = np.ones(V, bool)
        mask[head] = False
        lp_q2[mask] += math.log(0.5)
        lp_q2[head] += np.array([0.1, -0.1, 0.0, 0.05, -0.05, 0.02])
        Lq2 = float(qc.tail_mass(lp_q2, head))
        Lp_exact = float(qc.tail_mass(lp_p, head))
        ids = qc.tail_sample(lp_p, head, Lp_exact, m, 1, 0, 0)
        d2 = joined([0], [cap], [m], lp_p[head], lp_p[ids], [Lp_exact], [0], [int(head[0])], lp_q2[head], lp_q2[ids], [Lq2], [0], [int(head[0])], 1)
        self.assertLess(abs(score.per_row(d2)["tail_term"][0]), 1e-9)
        # a non-finite log-probability gives an infinite row
        th = lp_q2[head].copy()
        th[2] = -np.inf
        d3 = joined([0], [cap], [m], lp_p[head], lp_p[ids], [Lp], [0], [int(head[0])], th, lp_q2[ids], [Lq2], [0], [int(head[0])], 1)
        pr3 = score.per_row(d3)
        self.assertTrue(np.isinf(pr3["kld"][0]) and pr3["nonfinite"][0])
        d4 = joined([0], [cap], [m], lp_p[head], lp_p[ids], [Lp], [0], [int(head[0])], lp_q2[head], lp_q2[ids], [np.nan], [0], [int(head[0])], 1)
        self.assertTrue(score.per_row(d4)["nonfinite"][0])

    def test_qs_p_28_bootstrap_indices(self):
        a = score.bootstrap_indices(30, 50, 7)
        self.assertEqual(a, score.bootstrap_indices(30, 50, 7))
        self.assertNotEqual(a, score.bootstrap_indices(30, 50, 8))
        flat = np.array(a).ravel()
        self.assertTrue(flat.min() == 0 and flat.max() == 29)
        cnt = np.bincount(flat, minlength=30)
        self.assertTrue(np.all(cnt > 20) and np.all(cnt < 90))         # uniform coverage (mean 50)
        u = (qc.splitmix_stream(7, 3) >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
        self.assertEqual(a[0][:3], [int(x) for x in np.floor(u * 30)])   # idx = floor(u * C) from the splitmix64 stream

    def test_qs_p_29_summarize(self):
        # identical conversations -> every resample gives the same statistics, SE 0
        rng = np.random.default_rng(1)
        base = synthetic_rows(1, 10, rng)
        reps = 12
        d = joined(np.repeat(np.arange(reps), 10), np.tile(base["k"], reps), np.zeros(10 * reps, int), np.tile(base["rh"], reps), [],
                   np.tile(base["Lp"], reps), np.zeros(10 * reps), np.zeros(10 * reps, int), np.tile(base["th"], reps), [],
                   np.tile(base["Lq"], reps), np.zeros(10 * reps), np.zeros(10 * reps, int), reps)
        pr = score.per_row(d)
        st, info = score.summarize(d, pr, np.ones(len(pr["kld"]), bool), 200, 0)
        self.assertLess(st["kld"][1], 1e-12)
        self.assertEqual((info["n_rows"], info["n_convs"]), (120, 12))
        self.assertLessEqual(st["kld"][2], st["kld"][0] + 1e-12)
        self.assertAlmostEqual(st["kld"][0], pr["kld"].mean())

        # the SE shrinks about 1/sqrt(C)
        def se_for(C):
            r = np.random.default_rng(3)
            d = synthetic_rows(C, 6, r, shift=0.4)
            pr = score.per_row(d)
            return score.summarize(d, pr, np.ones(len(pr["kld"]), bool), 800, 0)[0]["kld"][1]
        ratio = se_for(20) / se_for(80)
        self.assertGreater(ratio, 1.5)
        self.assertLess(ratio, 2.8)

    def test_qs_p_30_paired(self):
        rng = np.random.default_rng(2)
        dA = synthetic_rows(30, 8, rng, shift=0.3)
        # B differs from A by a small independent bump, so the two are strongly correlated
        dB = dict(dA)
        dB["th"] = dA["th"] + rng.normal(scale=0.02, size=len(dA["th"]))
        pA, pB = score.per_row(dA), score.per_row(dB)
        mask = np.ones(len(pA["kld"]), bool)
        pp = score.paired(dA, pA, dB, pB, mask, 400, 0)
        self.assertAlmostEqual(pp["KLD"]["diff"], pp["KLD"]["A"] - pp["KLD"]["B"], places=12)
        self.assertAlmostEqual(pp["KLD"]["A"], pA["kld"].mean(), places=12)
        self.assertLess(pp["KLD"]["paired_se"], pp["KLD"]["unpaired_se"])
        self.assertIn("top1", pp)
        other = dict(dA, conv=dA["conv"][::-1].copy())
        with self.assertRaises(score.SessionError):
            score.paired(dA, pA, other, pB, mask, 10, 0)


class TestReviewFixes(unittest.TestCase):
    def test_qs_p_30b_paired_empty_mask_is_nan(self):
        rng = np.random.default_rng(3)
        dA = synthetic_rows(6, 4, rng)
        pA = score.per_row(dA)
        pp = score.paired(dA, pA, dA, pA, np.zeros(len(pA["kld"]), bool), 50, 0)
        for name in ("KLD", "top1", "kld_bucket"):
            self.assertTrue(all(math.isnan(v) for v in pp[name].values()))

    def test_qs_p_32b_lp_tolerance_has_an_ulp_part(self):
        x = -(40.0 + 1.5e-6)                         # f32 spacing at 40 is 3.8e-6: the stored value is off by 1.5e-6
        stored = np.float32(x)
        self.assertGreater(abs(float(stored) - x), 1e-6)
        self.assertLessEqual(abs(float(stored) - x), float(score._lp_tol(stored)))
        self.assertAlmostEqual(float(score._lp_tol(np.float32(-1.0))), 1e-6 + 0.5 * 2.0 ** -23 * 1.0, places=12)
        self.assertGreater(abs(float(stored) - (x - 3e-6)), float(score._lp_tol(stored)))

    def test_qs_p_34d_expect_identical_takes_the_reference_tune_setting(self):
        w = World(n_prompts=4)
        rc, out, text = w.build("serve", "ref_n6")
        self.assertEqual(rc, 0, text)
        ref = os.path.join(out, "ref.serve.safetensors")
        so = os.path.join(w.dir, "s_n6")
        args = w.session_args(ref, so, candidates=[("a", REF_ARGS), ("b", REF_ARGS)], allow_unreleased=True, expect_identical=["a"],
                              candidate_envs={"b": {"X_Y": "1"}})
        plan = {p["name"]: p for p in score.plan_session(ref, args)}
        self.assertEqual(plan["a"]["env"].get("LLAMA_EXT_MODEL_TUNE"), "0")
        self.assertNotIn("LLAMA_EXT_MODEL_TUNE", plan["b"]["env"])


def make_session(noise=(), cands=(), same_proj=True, deterministic=True, released=True, expect=(), cfg=None, control_out="c"):
    runs = [{"name": "control_start", "role": "control_start", "ok": True, "out_sha256": control_out,
             "projector_sha256": "P" if same_proj else "Q"}]
    for n in noise:
        runs.append({"name": n[0], "role": "noise", "ok": True, "out_sha256": n[1] if len(n) > 1 else "n"})
    for n in cands:
        runs.append({"name": n[0], "role": "candidate", "ok": n[2] if len(n) > 2 else True, "out_sha256": n[1] if len(n) > 1 else "x"})
    runs.append({"name": "control_end", "role": "control_end", "ok": True, "out_sha256": control_out})
    return {"mode": "serve", "runs": runs, "deterministic": deterministic, "ref": {"released": released, "projector_sha256": "P"},
            "expect_identical": list(expect), "cfg": dict({"qsuite_gate_k_se": 2, "qsuite_budget_k": None}, **(cfg or {}))}


def st(dkld, dkld_se, dtop1=0.0, dtop1_se=0.001, **kw):
    d = {"kld": 0.01, "kld_se": 0.001, "top1": 0.99, "dkld": dkld, "dkld_se": dkld_se, "dtop1": dtop1, "dtop1_se": dtop1_se,
         "kld_bucket": 0.0, "tail_term": 0.0, "nonfinite_rows": 0}
    d.update(kw)
    return d


class TestGates(unittest.TestCase):
    CTRL = {"kld": 0.0, "kld_se": 0.0, "top1": 1.0}

    def verdicts(self, session, stats, **kw):
        g = score.decide(session, dict({"control_start": self.CTRL}, **stats), **kw)
        return g, {n: c["verdicts"] for n, c in g["candidates"].items()}

    def test_qs_p_31_gate_boundaries(self):
        k = 2.0
        thr = 0.001 + k * math.hypot(0.0003, 0.0002)
        s = make_session(noise=[("noise_ub256",)], cands=[("a",), ("b",), ("c",)])
        stats = {"noise_ub256": st(0.001, 0.0002, 0.002, 0.0004), "a": st(thr, 0.0003, 0.0, 0.0004),
                 "b": st(thr + 1e-9, 0.0003, 0.0, 0.0004), "c": st(0.0, 0.0003, 0.002 + k * math.hypot(0.0004, 0.0004), 0.0004)}
        g, v = self.verdicts(s, stats)
        self.assertEqual(v["a"]["lossless"], "pass")           # exactly at the threshold
        self.assertEqual(v["b"]["lossless"], "fail")           # one epsilon above
        self.assertEqual(v["a"]["top1"], "pass")
        self.assertEqual(v["c"]["top1"], "pass")               # exactly at the top-1 threshold
        stats["c"]["dtop1"] += 1e-9
        self.assertEqual(self.verdicts(s, stats)[1]["c"]["top1"], "fail")
        self.assertEqual(g["candidates"]["a"]["numbers"]["noise_bound"], 0.001)
        self.assertEqual(g["candidates"]["a"]["numbers"]["threshold_kld"], thr)
        self.assertEqual(g["exit"], 1)                          # b fails
        # noise bound is the maximum over variants, 0 when no variant is positive
        s2 = make_session(noise=[("n1",), ("n2",)], cands=[("a",)])
        g2, v2 = self.verdicts(s2, {"n1": st(-0.002, 0.0001), "n2": st(-0.001, 0.0001), "a": st(0.0002, 0.0001)})
        self.assertEqual(g2["candidates"]["a"]["numbers"]["noise_bound"], 0.0)
        self.assertEqual(v2["a"]["lossless"], "pass")           # 0.0002 <= 0 + 2 * hypot(1e-4, 0)
        self.assertEqual(self.verdicts(s2, {"n1": st(-0.002, 0.0001), "n2": st(-0.001, 0.0001), "a": st(0.0003, 0.0001)})[1]["a"]["lossless"], "fail")
        # no noise at all: no verdict, exit 3
        s3 = make_session(cands=[("a",)])
        g3, v3 = self.verdicts(s3, {"a": st(0.0, 0.0001)})
        self.assertEqual((v3["a"]["lossless"], v3["a"]["top1"], g3["exit"]), ("no_verdict", "no_verdict", 3))
        # all variants byte-identical to the control
        s4 = make_session(noise=[("n1", "c")], cands=[("a",)])
        g4, _ = self.verdicts(s4, {"n1": st(0.0, 0.0), "a": st(0.0, 0.0)})
        self.assertTrue(g4["noise_all_identical"])
        self.assertEqual(g4["exit"], 0)
        # a non-finite row can never pass
        g5, v5 = self.verdicts(s, dict(stats, a=st(0.0, 0.0001, nonfinite_rows=3)))
        self.assertEqual(v5["a"]["lossless"], "fail")

    def test_qs_p_31b_identical_budget_stale_noise_modes(self):
        s = make_session(noise=[("n1",)], cands=[("same", "c"), ("diff", "z")], expect=["same", "diff"])
        stats = {"n1": st(0.001, 0.0001), "same": st(0.0, 0.0001), "diff": st(0.0, 0.0001)}
        g, v = self.verdicts(s, stats)
        self.assertEqual((v["same"]["identical"], v["diff"]["identical"]), ("pass", "fail"))
        s = make_session(noise=[("n1",)], cands=[("same", "c")], expect=["same"], deterministic=False)
        g, v = self.verdicts(s, {"n1": st(0.001, 0.0001), "same": st(0.0, 0.0001)})
        self.assertEqual(v["same"]["identical"], "nondeterministic")
        self.assertEqual(g["exit"], 3)
        self.assertFalse(g["session_deterministic"])
        # budget: pass iff delta <= budget_k * N
        s = make_session(noise=[("n1",)], cands=[("ok",), ("big",)], cfg={"qsuite_budget_k": 3})
        g, v = self.verdicts(s, {"n1": st(0.001, 0.0001), "ok": st(0.003, 0.0001), "big": st(0.0031, 0.0001)})
        self.assertEqual((v["ok"]["budget"], v["big"]["budget"]), ("pass", "fail"))
        g, v = self.verdicts(s, {"n1": st(-0.001, 0.0001), "ok": st(0.0, 0.0001), "big": st(0.0, 0.0001)})
        self.assertEqual(v["ok"]["budget"], "no_noise")
        self.assertEqual(self.verdicts(make_session(noise=[("n1",)], cands=[("ok",)]), {"n1": st(0.001, 0.0001), "ok": st(0.0, 0.0001)})[1]["ok"]["budget"],
                         "not_configured")
        # staleness: the control binary is the reference's, and KLD(control) is above the noise
        s = make_session(noise=[("n1",)], cands=[("a",)])
        stale = {"control_start": {"kld": 0.01, "kld_se": 0.001, "top1": 0.99}, "n1": st(0.001, 0.0002), "a": st(0.0, 0.0001)}
        g = score.decide(s, stale)
        self.assertTrue(g["reference_stale"])
        self.assertEqual(g["exit"], 3)
        self.assertEqual(g["candidates"]["a"]["verdicts"]["lossless"], "no_verdict")
        near = dict(stale, control_start={"kld": 0.002, "kld_se": 0.001, "top1": 0.99})
        self.assertFalse(score.decide(s, near)["reference_stale"])
        other_bin = make_session(noise=[("n1",)], cands=[("a",)], same_proj=False)
        self.assertFalse(score.decide(other_bin, stale)["reference_stale"])       # a build comparison: the check is skipped
        # an unreleased reference gives no verdicts unless allowed
        s = make_session(noise=[("n1",)], cands=[("a",)], released=False)
        g = score.decide(s, {"control_start": self.CTRL, "n1": st(0.001, 0.0001), "a": st(0.0, 0.0001)})
        self.assertEqual(g["exit"], 3)
        s["allow_unreleased"] = True
        self.assertEqual(score.decide(s, {"control_start": self.CTRL, "n1": st(0.001, 0.0001), "a": st(0.0, 0.0001)})["exit"], 0)
        # noise across modes: the larger of both bounds
        s = make_session(noise=[("n1",)], cands=[("a",)])
        st_a = {"n1": st(0.001, 0.0001), "a": st(0.004, 0.0001)}
        self.assertEqual(self.verdicts(s, st_a)[1]["a"]["lossless"], "fail")
        g, v = self.verdicts(s, st_a, other_noise={"kld": [(0.005, 0.0002)], "top1": []})
        self.assertEqual(v["a"]["lossless"], "pass")
        self.assertEqual(g["candidates"]["a"]["numbers"]["noise_bound"], 0.005)
        # a failed candidate run is a failure
        s = make_session(noise=[("n1",)], cands=[("a", "x", False)])
        g = score.decide(s, {"control_start": self.CTRL, "n1": st(0.001, 0.0001)})
        self.assertEqual(g["exit"], 1)


class TestRankCheck(unittest.TestCase):
    def test_qs_p_33_rank_check(self):
        scores = {"scores": {"a": 0.01, "b": 0.02, "c": 0.0201}, "se": {"a": 0.001, "b": 0.001, "c": 0.001},
                  "pairs": {"a|b": {"diff": -0.01, "se": 0.0005}, "b|c": {"diff": -0.0001, "se": 0.001}, "a|c": {"diff": -0.0101, "se": 0.0005}}}
        agree = {"a": {"kld_mean": 0.011, "kld_mean_err": 0.0005}, "b": {"kld_mean": 0.021, "kld_mean_err": 0.0005},
                 "c": {"kld_mean": 0.0209, "kld_mean_err": 0.0005}}
        r = score.rank_check(scores, agree, 2.0)
        self.assertTrue(r["agrees_with_t12_within_ci"])
        orders = {(p["a"], p["b"]): (p["suite_order"], p["t12_order"]) for p in r["pairs"]}
        self.assertEqual(orders[("a", "b")], ("a<b", "a<b"))
        self.assertEqual(orders[("b", "c")][0], "none")                  # not significant
        disagree = dict(agree, a={"kld_mean": 0.05, "kld_mean_err": 0.0005})   # T12 says a is the worst
        r2 = score.rank_check(scores, disagree, 2.0)
        self.assertFalse(r2["agrees_with_t12_within_ci"])
        self.assertTrue(any(p["disagree"] for p in r2["pairs"]))
        # a pair that is significant in one and not in the other is not a disagreement
        mild = dict(agree, b={"kld_mean": 0.0111, "kld_mean_err": 0.01})
        self.assertTrue(score.rank_check(scores, mild, 2.0)["agrees_with_t12_within_ci"])
        self.assertEqual(r["k_se"], 2.0)


class TestWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["FAKE_UB_NOISE"] = "1e-4"
        cls.w = World()
        rc, cls.out, _ = cls.w.build("serve", "ref")
        assert rc == 0
        cls.ref = os.path.join(cls.out, "ref.serve.safetensors")
        cls.cases = {}

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("FAKE_UB_NOISE", None)

    def run_project(self, name, env=None, args=REF_ARGS, mode="serve"):
        import subprocess
        t, md = qc.st_load(self.ref)
        req = os.path.join(self.out, "r26.bin")
        if not os.path.exists(req):
            qc.write_request(req, br.make_request(t, md, "full", "assistant"), fp.V, fp.VOCAB_SHA, True)
        out = os.path.join(self.out, name + ".bin")
        e = qc.scrubbed_env(env or {})
        subprocess.run([self.w.projector, "project", "--qs-request", req, "--qs-out", out, "--qs-mode", mode, "-m", self.w.model] + args.split(),
                       env=e, check=True, capture_output=True)
        return out

    def test_qs_p_26_load_test(self):
        out = self.run_project("same")
        d = score.load_test(self.ref, out)
        t, md = qc.st_load(self.ref)
        self.assertEqual(len(d["conv"]), int(((np.diff(t["row_off"]) > 0)).sum()))
        pr = score.per_row(d)
        self.assertLess(np.abs(pr["kld"]).max(), 1e-9)                   # the same configuration reproduces the reference
        self.assertTrue(np.all(pr["same"] == 1.0))
        self.assertTrue(np.all(d["role"] == 1))
        self.assertEqual(d["cap"], 8)
        # a changed request is refused
        req = os.path.join(self.out, "r26.bin")
        raw = bytearray(qc.read_bytes(req))
        raw[-1] ^= 1
        bad = os.path.join(self.out, "r26_bad.bin")
        qc.write_bytes(bad, bytes(raw))
        side = qc.jload(out + ".json")
        side["argv"] = [bad if a == req else a for a in side["argv"]]
        out2 = os.path.join(self.out, "tampered.bin")
        qc.write_bytes(out2, qc.read_bytes(out))
        qc.jdump(out2 + ".json", side)
        with self.assertRaises(score.SessionError):
            score.load_test(self.ref, out2)
        # a failed run is refused
        side = qc.jload(out + ".json")
        side["ok"], side["failure"] = False, "boom"
        out3 = os.path.join(self.out, "failed.bin")
        qc.write_bytes(out3, qc.read_bytes(out))
        qc.jdump(out3 + ".json", side)
        with self.assertRaises(score.SessionError):
            score.load_test(self.ref, out3)

    def test_qs_p_35_score_cli(self):
        out = self.run_project("lossy", env={"FAKE_PERTURB": "0.3"})
        js = os.path.join(self.out, "s35.json")
        rc, text, _ = run_cli(score, ["score", "--ref", self.ref, "--test", out, "--boot", "100", "--json", js, "--by-kind", "--config", self.w.config])
        self.assertEqual(rc, 0)
        for key in ("KLD (K_hat)", "kld_bucket", "tail_term", "Same top p", "PPL ratio", "cap_hit_rows", "kind chat"):
            self.assertIn(key, text)
        j = qc.jload(js)
        self.assertGreater(j["stats"]["kld"][0], 0.01)
        self.assertLess(j["stats"]["top1"][0], 1.0)
        self.assertEqual(len(j["stats"]["kld"]), 4)
        self.assertIn("chat", j["by_kind"])
        self.assertEqual(run_cli(score, ["score", "--ref", self.ref])[0], 2)           # a usage error
        self.assertEqual(run_cli(score, ["score", "--ref", self.ref, "--test", os.path.join(self.out, "nope.bin")])[0], 2)
        rc, text, _ = run_cli(score, ["score", "--ref", self.ref, "--test", out, "--slice", "smoke", "--boot", "50", "--config", self.w.config])
        self.assertEqual(rc, 0)

    def test_qs_p_36_paired_cli(self):
        a = self.run_project("pa", env={"FAKE_PERTURB": "0.3"})
        b = self.run_project("pb", env={"FAKE_PERTURB": "0.1"})
        js = os.path.join(self.out, "p36.json")
        rc, text, _ = run_cli(score, ["paired", "--ref", self.ref, "--a", a, "--b", b, "--boot", "100", "--json", js])
        self.assertEqual(rc, 0)
        j = qc.jload(js)["paired"]
        self.assertAlmostEqual(j["KLD"]["diff"], j["KLD"]["A"] - j["KLD"]["B"], places=10)
        self.assertGreater(j["KLD"]["diff"], 0)
        self.assertIn("paired", text)
        self.assertEqual(run_cli(score, ["paired", "--ref", self.ref, "--a", a])[0], 2)

    def session(self, name, candidates, **kw):
        out = os.path.join(self.w.dir, name)
        args = self.w.session_args(self.ref, out, candidates=candidates, allow_unreleased=True, **kw)
        return score.run_session(args), out

    def test_qs_p_34_run_session(self):
        os.environ["FAKE_VISIBLE"] = "1"
        try:
            s, out = self.session("s34", [("cand_a", REF_ARGS), ("cand_b", REF_ARGS.replace("-ub 512", "-ub 128"))],
                                  candidate_envs={"cand_a": {"FAKE_PERTURB": "0.3", "LLAMA_EXT_ZERO_COPY": "1"}})
        finally:
            os.environ.pop("FAKE_VISIBLE", None)
        names = [r["name"] for r in s["runs"]]
        self.assertEqual(names, ["control_start", "noise_ub256", "cand_a", "cand_b", "control_end"])
        self.assertTrue(all(r["ok"] for r in s["runs"]))
        self.assertTrue(s["deterministic"])
        env = {r["name"]: qc.read_sidecar(r["sidecar"])["env"] for r in s["runs"]}
        for n in ("control_start", "noise_ub256", "control_end"):
            self.assertEqual(env[n].get("LLAMA_EXT_MODEL_TUNE"), "0")
        self.assertNotIn("LLAMA_EXT_MODEL_TUNE", env["cand_a"])        # candidates bring their own environment
        self.assertEqual(env["cand_a"].get("LLAMA_EXT_ZERO_COPY"), "1")
        for r in s["runs"]:
            self.assertEqual(qc.read_sidecar(r["sidecar"])["n_ctx"], 4096)    # -c from the reference
        by = {r["name"]: r for r in s["runs"]}
        self.assertEqual(by["noise_ub256"]["args_diff"], {"added": ["-ub 256"], "removed": ["-ub 512"]})
        self.assertEqual(by["cand_a"]["args_diff"], {"added": [], "removed": []})
        self.assertTrue(os.path.exists(os.path.join(out, "session.json")))
        # noise variants come from kld_noise_variants and skip the control's own -ub
        plan = score.noise_variants(REF_ARGS.split(), {"kld_noise_variants": [512, 128], "qsuite_noise_threads": [4]})
        self.assertEqual([n for n, _ in plan], ["noise_ub128", "noise_t4"])
        self.assertEqual(qc.arg_value(plan[0][1], "-ub"), "128")
        small_b = score.noise_variants("--fit off -b 64 -ub 32".split(), {"kld_noise_variants": [256]})
        self.assertEqual(qc.arg_value(small_b[0][1], "-b"), "256")     # -b is raised to the new -ub
        # refusals
        with self.assertRaises(score.SessionError):
            self.session("s34b", [("x", REF_ARGS.replace("-c 4096", "-c 8192"))])
        with self.assertRaises(score.SessionError):
            self.session("s34c", [("x", REF_ARGS.replace("--fit off", "--fit on"))])
        with self.assertRaises(score.SessionError):
            self.session("s34d", [("x", REF_ARGS.replace("-ngl 0", "-ngl auto"))])
        with self.assertRaises(score.SessionError):
            self.session("s34e", [("x", REF_ARGS + " -m other.gguf")])
        d, _ = self.session("s34f", [("x", REF_ARGS)], dry_run=True)
        self.assertTrue(d["dry_run"])
        self.assertFalse(os.path.exists(os.path.join(self.w.dir, "s34f")))
        with self.assertRaises(score.SessionError):                       # no store configured and no --no-store
            score.run_session(self.w.session_args(self.ref, os.path.join(self.w.dir, "s34g"), no_store=False))

    def sess_argv(self, out, *extra):
        return ["session", "--ref", self.ref, "--projector", self.w.projector, "--model", self.w.model, "--work-dir", self.w.work,
                "--config", self.w.config, "--out-dir", out] + list(extra)

    def test_qs_p_34b_reference_env_applies_to_control(self):
        w = World(n_prompts=4)
        rc, out, text = w.build("serve", "ref_env", env={"FAKE_SKEW": "1.5"})
        self.assertEqual(rc, 0, text)
        ref = os.path.join(out, "ref.serve.safetensors")
        env = qc.jload(os.path.join(out, "ref.serve.safetensors.json"))["metadata"]["ref_env"]
        self.assertEqual(json.loads(env), {"LLAMA_EXT_MODEL_TUNE": "0", "FAKE_SKEW": "1.5"})
        so = os.path.join(w.dir, "s")
        # candidates bring their own environment
        cenv = {"same": {"FAKE_SKEW": "1.5"}}
        score.run_session(w.session_args(ref, so, candidates=[("same", REF_ARGS)], allow_unreleased=True, candidate_envs=cenv))
        rc, text, _ = run_cli(score, ["gate", "--session", os.path.join(so, "session.json"), "--json", os.path.join(so, "g.json")])
        g = qc.jload(os.path.join(so, "g.json"))
        self.assertFalse(g["reference_stale"], g["stats"])
        self.assertEqual(g["stats"]["control_start"]["kld"], 0.0)
        self.assertEqual(rc, 0, (text, g["candidates"], g["stats"]))

    def test_qs_p_34c_env_refusals_and_identity(self):
        w = World(n_prompts=2)
        for bad in ("LLAMA_ARG_THREADS=3", "GGML_CUDA_X=1", "LLAMA_EXT_MODEL_TUNE=1", "MY_TOKEN=abc"):
            rc, _, _ = w.build("serve", "bad_env", env=dict([bad.split("=")]))
            self.assertEqual(rc, 2, bad)
        with self.assertRaises(score.SessionError):
            score.plan_session(qc.st_load(self.ref), self.w.session_args(self.ref, "x", candidates=[("a", REF_ARGS)],
                                                                         candidate_envs={"a": {"LLAMA_ARG_THREADS": "3"}}))
        for nm in ("control_start", "noise_x", "a/b", "dup"):
            cands = [("dup", REF_ARGS), ("dup", REF_ARGS)] if nm == "dup" else [(nm, REF_ARGS)]
            with self.assertRaises(score.SessionError):
                score.plan_session(qc.st_load(self.ref), self.w.session_args(self.ref, "x", candidates=cands))
        with self.assertRaises(score.SessionError):
            score.plan_session(qc.st_load(self.ref), self.w.session_args(self.ref, "x", candidates=[("a", REF_ARGS)], expect_identical=["zz"]))
        # a model identity that was not computed is refused unless allowed
        os.environ["FAKE_MODEL_SOURCE"] = "given"
        try:
            rc, _, _ = w.build("serve", "given")
            self.assertEqual(rc, 2)
            rc, out, _ = w.build("serve", "given", extra=["--allow-unverified-model"])
            self.assertEqual(rc, 0)
        finally:
            os.environ.pop("FAKE_MODEL_SOURCE")
        gref = os.path.join(out, "ref.serve.safetensors")
        self.assertEqual(run_cli(br, ["verify", "--ref", gref])[0], 1)
        self.assertEqual(run_cli(br, ["verify", "--ref", gref, "--allow-unverified-model"])[0], 0)
        t = self.run_project("same_given")
        self.assertEqual(run_cli(score, ["score", "--ref", gref, "--test", t])[0], 2)

    def test_qs_p_41b_session_store_records_scores_and_allowlisted_env(self):
        class FakeStore:
            events = []

            @staticmethod
            def init(s):
                pass

            @staticmethod
            def event(*a, **k):
                FakeStore.events.append(a)
                return {"id": "id%d" % len(FakeStore.events)}

        class FakeSession:
            def __init__(self, work, cfg, ui):
                pass
        os.environ["SOME_API_KEY"] = "sekret"
        try:
            cfg = dict(self.w.cfg, measurements_store=os.path.join(self.w.dir, "m.jsonl"))
            a = self.w.session_args(self.ref, os.path.join(self.w.dir, "s41"), candidates=[("a", REF_ARGS)], allow_unreleased=True,
                                    no_store=False, cfg=cfg, store_mod=FakeStore, session_cls=FakeSession)
            s = score.run_session(a)
        finally:
            os.environ.pop("SOME_API_KEY")
        self.assertEqual(len(FakeStore.events), len(s["runs"]))
        self.assertEqual(s["store_records"], ["id%d" % i for i in range(1, len(s["runs"]) + 1)])
        by = {e[5]["label"]: e for e in FakeStore.events}
        for e in FakeStore.events:
            self.assertTrue(all(k.startswith(qc.RECORD_ENV_PREFIXES) for k in e[4]), e[4])
            self.assertNotIn("PATH", e[4])
            self.assertFalse(any("KEY" in k for k in e[4]))
            self.assertEqual(e[4].get("LLAMA_EXT_MODEL_TUNE", "0") if e[5]["role"] != "candidate" else "0", "0")
        self.assertIn("kld", by["a"][6])
        self.assertIn("dkld", by["a"][6])
        self.assertIn("kld", by["control_start"][6])

    def test_qs_p_37_session_cli(self):
        out = os.path.join(self.w.dir, "s37")
        cands = ["--candidate", "same=%s" % REF_ARGS, "--candidate", "lossy=%s" % REF_ARGS, "--candidate-env", "lossy:FAKE_PERTURB=0.3"]
        rc, text, _ = run_cli(score, self.sess_argv(out, "--no-store", "--allow-unreleased", "--expect-identical", "same", *cands))
        self.assertEqual(rc, 1, text)                                     # the lossy candidate fails
        g = qc.jload(os.path.join(out, "gates.json"))
        self.assertEqual(g["candidates"]["same"]["verdicts"]["lossless"], "pass")
        self.assertEqual(g["candidates"]["same"]["verdicts"]["identical"], "pass")
        self.assertEqual(g["candidates"]["lossy"]["verdicts"]["lossless"], "fail")
        self.assertEqual(g["candidates"]["lossy"]["verdicts"]["top1"], "fail")
        self.assertFalse(g["reference_stale"])
        self.assertTrue(g["session_deterministic"])
        self.assertEqual(g["exit"], 1)
        self.assertIn("GATE lossy", text)
        one = ["--candidate", "same=%s" % REF_ARGS]
        # only the lossless candidate: exit 0; an unreleased reference: exit 3
        self.assertEqual(run_cli(score, self.sess_argv(os.path.join(self.w.dir, "s37b"), "--no-store", "--allow-unreleased", *one))[0], 0)
        out3 = os.path.join(self.w.dir, "s37c")
        self.assertEqual(run_cli(score, self.sess_argv(out3, "--no-store", *one))[0], 3)
        # exit 2 for a refusal and for no store
        bad = ["--candidate", "bad=%s" % REF_ARGS.replace("--fit off", "--fit on")]
        self.assertEqual(run_cli(score, self.sess_argv(out3, "--no-store", *bad))[0], 2)
        self.assertEqual(run_cli(score, self.sess_argv(out3))[0], 2)
        rc, text, _ = run_cli(score, self.sess_argv(out3, "--dry-run", "--no-store", *one))
        self.assertEqual(rc, 0)
        self.assertIn("PLAN control_start", text)
        # no noise variants: no verdicts, exit 3
        out4 = os.path.join(self.w.dir, "s37d")
        self.assertEqual(run_cli(score, self.sess_argv(out4, "--no-store", "--allow-unreleased", "--noise", "none", *one))[0], 3)

    def test_qs_p_38_gate_cli(self):
        ok = os.path.join(self.w.dir, "s38ok")
        score.run_session(self.w.session_args(self.ref, ok, candidates=[("same", REF_ARGS)], allow_unreleased=True))
        rc, text, _ = run_cli(score, ["gate", "--session", os.path.join(ok, "session.json"), "--json", os.path.join(ok, "g.json")])
        self.assertEqual(rc, 0, text)
        self.assertEqual(qc.jload(os.path.join(ok, "g.json"))["exit"], 0)
        lossy = os.path.join(self.w.dir, "s38bad")
        score.run_session(self.w.session_args(self.ref, lossy, candidates=[("lossy", REF_ARGS)], allow_unreleased=True,
                                              candidate_envs={"lossy": {"FAKE_PERTURB": "0.3"}}))
        self.assertEqual(run_cli(score, ["gate", "--session", os.path.join(lossy, "session.json")])[0], 1)
        # the noise bound of the other mode's session: the larger of both
        rc, _, _ = run_cli(score, ["gate", "--session", os.path.join(lossy, "session.json"), "--other-session", os.path.join(ok, "session.json")])
        self.assertEqual(rc, 1)
        # not released: exit 3
        unrel = os.path.join(self.w.dir, "s38unrel")
        score.run_session(self.w.session_args(self.ref, unrel, candidates=[("same", REF_ARGS)]))
        self.assertEqual(run_cli(score, ["gate", "--session", os.path.join(unrel, "session.json")])[0], 3)
        self.assertEqual(run_cli(score, ["gate"])[0], 2)
        self.assertEqual(run_cli(score, ["gate", "--session", os.path.join(self.w.dir, "no_such.json")])[0], 2)

    def test_qs_p_40_rank_check_cli(self):
        out = os.path.join(self.w.dir, "s38")
        a = self.w.session_args(self.ref, out, candidates=[("lo", REF_ARGS), ("hi", REF_ARGS)], allow_unreleased=True,
                                candidate_envs={"lo": {"FAKE_PERTURB": "0.1"}, "hi": {"FAKE_PERTURB": "0.4"}})
        score.run_session(a)
        k1, k2 = os.path.join(out, "k1.json"), os.path.join(out, "k2.json")
        qc.jdump(k1, {"candidate": {"kld_mean": 0.001, "kld_mean_err": 0.0001}})
        qc.jdump(k2, {"candidate": {"kld_mean": 0.05, "kld_mean_err": 0.0001}})
        rc, text, _ = run_cli(score, ["rank-check", "--session", os.path.join(out, "session.json"), "--kld-json", "lo=" + k1, "hi=" + k2,
                                      "--out", os.path.join(out, "rc.json"), "--scores-csv", os.path.join(out, "s.csv")])
        self.assertEqual(rc, 0, text)
        r = qc.jload(os.path.join(out, "rc.json"))
        self.assertTrue(r["agrees_with_t12_within_ci"])
        rows = qc.read_bytes(os.path.join(out, "s.csv")).decode().splitlines()
        self.assertEqual(rows[0], "preset,score,ci_low,ci_high")
        self.assertEqual(len(rows), 3)
        qc.jdump(k1, {"candidate": {"kld_mean": 0.05, "kld_mean_err": 0.0001}})
        qc.jdump(k2, {"candidate": {"kld_mean": 0.001, "kld_mean_err": 0.0001}})
        rc, _, _ = run_cli(score, ["rank-check", "--session", os.path.join(out, "session.json"), "--kld-json", "lo=" + k1, "hi=" + k2,
                                   "--out", os.path.join(out, "rc2.json")])
        self.assertEqual(rc, 1)
        self.assertFalse(qc.jload(os.path.join(out, "rc2.json"))["agrees_with_t12_within_ci"])


class TestBias(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = World(n_prompts=40, config={"qsuite_max_new": {"chat": 60, "code": 60}, "qsuite_smoke_stride": 1})
        rc, cls.out, text = cls.w.build("serve", "ref")
        assert rc == 0, text
        cls.ref = os.path.join(cls.out, "ref.serve.safetensors")

    def bias_argv(self, out, env=("FAKE_PERTURB=0.5",), cfg=None, rows=None):
        argv = ["bias-check", "--ref", self.ref, "--projector", self.w.projector, "--model", self.w.model, "--cand-args", REF_ARGS,
                "--work-dir", self.w.work, "--config", cfg or self.w.config, "--out-dir", out, "--no-store"]
        for e in env:
            argv += ["--cand-env", e]
        if rows:
            argv += ["--rows", str(rows)]
        return argv

    def test_qs_p_24_bias_check(self):
        out = os.path.join(self.w.dir, "b24")
        rc, text, err = run_cli(br, self.bias_argv(out))
        j = qc.jload(os.path.join(out, "bias.json"))
        self.assertEqual(rc, 0, (text, err, j["reasons"], j["bias_hat"], j["bias_bucket"], j["kl_full_mean"]))
        self.assertTrue(j["release"])
        self.assertLess(j["bias_bucket"][0], 0)                                   # Basalt's estimator is low on cap-hit rows
        self.assertLess(abs(j["bias_hat"][0]), abs(j["bias_bucket"][0]) / 3)       # the correction removes most of it
        self.assertLessEqual(abs(j["bias_hat"][0]), j["bias_limit"])               # noise only: within 10% KLD + 3 SE(tail samples), at 8 samples
        self.assertGreater(j["se_tail"], 0)
        self.assertEqual(qc.st_load(self.ref)[1]["settings"].count('"tail_samples":8'), 1)
        self.assertEqual(j["ref_matches_dump"]["mismatched"], 0)
        self.assertGreater(j["ref_matches_dump"]["matched"], 100)
        self.assertEqual(sorted(j["caps"]), ["1024", "256", "4096", "64"])
        self.assertFalse(os.path.exists(os.path.join(out, "dump.ref.bin")) or os.path.exists(os.path.join(out, "dump.cand.bin")))
        comp = qc.jload(self.ref + ".json")
        self.assertTrue(comp["released"])
        self.assertEqual(comp["bias"]["release"], True)
        # a candidate that does not differ is refused as too close to measure
        out2 = os.path.join(self.w.dir, "b24b")
        rc, text, _ = run_cli(br, self.bias_argv(out2, env=()))
        self.assertEqual(rc, 1)
        j2 = qc.jload(os.path.join(out2, "bias.json"))
        self.assertTrue(any("too close" in r for r in j2["reasons"]))
        # the disk floor refuses before any dump
        cfgp = os.path.join(self.w.dir, "cfg_floor.json")
        c = qc.jload(self.w.config)
        c["disk_floor_gib"] = 10 ** 9
        qc.jdump(cfgp, c)
        out3 = os.path.join(self.w.dir, "b24c")
        rc, _, err = run_cli(br, self.bias_argv(out3, cfg=cfgp))
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(os.path.join(out3, "dump.ref.bin")))
        # a candidate with a placement that depends on free memory is refused
        argv = self.bias_argv(os.path.join(self.w.dir, "b24d"))
        argv[argv.index(REF_ARGS)] = REF_ARGS.replace("--fit off", "--fit on")
        self.assertEqual(run_cli(br, argv)[0], 2)

    def test_qs_p_39_bias_cli(self):
        t, md = qc.st_load(self.ref)
        out = os.path.join(self.w.dir, "b39")
        os.makedirs(out)
        req = os.path.join(out, "q.bin")
        qc.write_request(req, br.make_request(t, md, "smoke", "assistant", 800), fp.V, fp.VOCAB_SHA, True)
        import subprocess
        dumps = {}
        for nm, env in (("ref", {}), ("cand", {"FAKE_PERTURB": "0.5"}), ("same", {})):
            d = os.path.join(out, nm + ".bin")
            subprocess.run([self.w.projector, "dump", "--qs-request", req, "--qs-out", d, "--qs-mode", "serve", "-m", self.w.model] + REF_ARGS.split(),
                           env=qc.scrubbed_env(env), check=True, capture_output=True)
            dumps[nm] = d
        js = os.path.join(out, "b.json")
        rc, text, _ = run_cli(score, ["bias", "--ref", self.ref, "--req", req, "--dump-ref", dumps["ref"], "--dump-cand", dumps["cand"],
                                      "--config", self.w.config, "--json", js])
        self.assertEqual(rc, 0, text)
        self.assertTrue(qc.jload(js)["release"])
        rc, _, _ = run_cli(score, ["bias", "--ref", self.ref, "--req", req, "--dump-ref", dumps["ref"], "--dump-cand", dumps["same"],
                                   "--config", self.w.config])
        self.assertEqual(rc, 1)                                               # too close to measure bias
        self.assertEqual(run_cli(score, ["bias", "--ref", self.ref])[0], 2)

    def test_qs_p_32_bias_math(self):
        t, md = qc.st_load(self.ref)
        out = os.path.join(self.w.dir, "b32")
        os.makedirs(out)
        seqs = br.make_request(t, md, "smoke", "assistant", 300)
        req = os.path.join(out, "q.bin")
        qc.write_request(req, seqs, fp.V, fp.VOCAB_SHA, True)
        dumps = {}
        for nm, env in (("ref", {}), ("cand", {"FAKE_PERTURB": "0.5"})):
            import subprocess
            d = os.path.join(out, nm + ".bin")
            subprocess.run([self.w.projector, "dump", "--qs-request", req, "--qs-out", d, "--qs-mode", "serve", "-m", self.w.model] + REF_ARGS.split(),
                           env=qc.scrubbed_env(env), check=True, capture_output=True)
            dumps[nm] = d
        res = score.bias((t, md), req, dumps["ref"], dumps["cand"], self.w.cfg)
        for key in ("rows", "convs", "kl_full_mean", "kld_bucket_mean", "kld_hat_mean", "bias_bucket", "bias_hat", "caps", "ref_matches_dump", "release", "reasons"):
            self.assertIn(key, res)
        self.assertGreater(res["rows"], 100)
        self.assertEqual(res["ref_matches_dump"]["mismatched"], 0)
        # the exact KL of the dump is what the estimators are compared with
        kl = [score._kl_full(*(qc.log_softmax(x)[0] for x in (a[2], b[2]))) for a, b in zip(qc.iter_qsdp(dumps["ref"]), qc.iter_qsdp(dumps["cand"]))]
        self.assertGreater(res["kl_full_mean"][0], 0)
        self.assertLess(abs(float(np.mean(kl)) - res["kl_full_mean"][0]) / max(res["kl_full_mean"][1], 1e-12), 3.5)
        # the caps table: a higher cap shrinks the Basalt estimator's bias
        caps = res["caps"]
        self.assertLess(abs(caps["4096"][0]), abs(caps["64"][0]) + 1e-12)
        # a reference whose stored rows disagree with the dump is not released
        bad = {k: v.copy() for k, v in t.items()}
        bad["topk_lp"][0] += np.float32(0.5)
        r2 = score.bias((bad, md), req, dumps["ref"], dumps["cand"], self.w.cfg)
        self.assertFalse(r2["release"])
        self.assertGreater(r2["ref_matches_dump"]["mismatched"], 0)


class TestInjectedBias(unittest.TestCase):
    def test_qs_p_24b_real_bias_fails_release(self):
        # no tail samples: K_hat is Basalt's low-biased K_b, a real bias that the allowance must not hide
        w = World(n_prompts=40, config={"qsuite_max_new": {"chat": 60, "code": 60}, "qsuite_tail_samples": 0, "qsuite_smoke_stride": 1})
        rc, out, text = w.build("serve", "ref")
        self.assertEqual(rc, 0, text)
        ref = os.path.join(out, "ref.serve.safetensors")
        bo = os.path.join(w.dir, "bb")
        rc, _, _ = run_cli(br, ["bias-check", "--ref", ref, "--projector", w.projector, "--model", w.model, "--cand-args", REF_ARGS,
                                "--cand-env", "FAKE_PERTURB=0.5", "--work-dir", w.work, "--config", w.config, "--out-dir", bo, "--no-store"])
        self.assertEqual(rc, 1)
        j = qc.jload(os.path.join(bo, "bias.json"))
        self.assertFalse(j["release"])
        self.assertGreater(abs(j["bias_hat"][0]), j["bias_limit"])
        self.assertTrue(any("exceeds" in r for r in j["reasons"]))

    def test_qs_p_24c_double_leftover_redraw(self):
        # the tail draw uses the double leftover; a float32 leftover gives a different draw for some rows
        rng = np.random.default_rng(3)
        V, cap, m = 20000, 4, 8
        lp = np.log(rng.dirichlet(np.full(V, 50.0)))
        head = qc.head_cut(lp, 1e-6, cap)
        Lp = qc.tail_mass(lp, head)
        hit = None
        for pos in range(40000):
            a = qc.tail_sample(lp, head, Lp, m, 0, 0, pos)
            b = qc.tail_sample(lp, head, float(np.float32(Lp)), m, 0, 0, pos)
            if not np.array_equal(a, b):
                hit = pos
                break
        self.assertIsNotNone(hit, "no row where the float32 leftover changes the draw")
        # a reference row built with the double leftover is a match in the bias check
        lq = lp + rng.normal(scale=0.5, size=V)
        lq -= np.log(np.exp(lq).sum())
        ids = [fp.BOS] + [3] * hit + [4]
        rec = {"id": "x", "kind": "chat", "ids": ids, "n_prompt": hit + 1, "bos": 1, "stop": "cap"}
        tail = qc.tail_sample(lp, head, Lp, m, 0, 0, hit)
        row = {"seq_index": 0, "pos": hit, "leftover": float(np.float32(Lp)), "target_lp": float(np.float32(lp[4])), "top1": int(np.argmax(lp)),
               "head_ids": head, "head_lp": lp[head].astype(np.float32), "tail_ids": tail, "tail_lp": lp[tail].astype(np.float32)}
        meta = {"mode": "serve", "n_vocab": V, "settings": {"tau": 1e-6, "cap": cap, "tail_samples": m, "seed": 0}}
        t, md = br.assemble([rec], [row], meta)
        seqs = br.make_request(t, md, "full", "assistant")
        d = tmpdir()
        req = os.path.join(d, "q.bin")
        qc.write_request(req, seqs, V, "a" * 64, True)
        qc.write_qsdp(os.path.join(d, "p.bin"), V, [(0, hit, lp.astype(np.float32))])
        qc.write_qsdp(os.path.join(d, "q.dump"), V, [(0, hit, lq.astype(np.float32))])
        res = score.bias((t, md), req, os.path.join(d, "p.bin"), os.path.join(d, "q.dump"), qc.load_config(None))
        self.assertEqual(res["ref_matches_dump"]["mismatched"], 0)
        self.assertEqual(res["ref_matches_dump"]["matched"], 1)

    def test_qs_p_24d_short_or_wrong_dump_fails_loudly(self):
        t, md, _ = direct_reference(3, "serve")
        seqs = br.make_request(t, md, "full", "assistant")
        d = tmpdir()
        req = os.path.join(d, "q.bin")
        qc.write_request(req, seqs, fp.V, fp.VOCAB_SHA, True)
        rows = [(i, pos, np.zeros(fp.V, np.float32)) for i, s in enumerate(seqs) for pos, _, _ in s["rows"]]
        qc.write_qsdp(os.path.join(d, "full.bin"), fp.V, rows)
        qc.write_qsdp(os.path.join(d, "short.bin"), fp.V, rows[:3])
        qc.write_qsdp(os.path.join(d, "vocab.bin"), fp.V + 1, [(i, p, np.zeros(fp.V + 1, np.float32)) for i, p, _ in rows])
        for bad in ("short.bin", "vocab.bin"):
            with self.assertRaises(score.SessionError):
                score.bias((t, md), req, os.path.join(d, "full.bin"), os.path.join(d, bad), qc.load_config(None))


class TestStore(unittest.TestCase):
    def test_qs_p_41_store_record(self):
        import qs_store

        class FakeStore:
            calls = []

            @staticmethod
            def init(s):
                FakeStore.calls.append(("init", s))

            @staticmethod
            def event(*a, **k):
                FakeStore.calls.append(("event", a, k))
                return {"id": "x"}

        class FakeSession:
            def __init__(self, work, cfg, ui):
                self.work, self.cfg, self.ui = work, cfg, ui
        w = World(n_prompts=2)
        cfg = dict(w.cfg, measurements_store=os.path.join(w.dir, "m.jsonl"))
        r = qs_store.record(w.work, cfg, "/bin", "m.gguf", ["a"], {"E": "1"}, {"role": "control", "mode": "serve"}, {"kld": 0.0},
                            ok=True, store_mod=FakeStore, session_cls=FakeSession)
        self.assertEqual(r, {"id": "x"})
        kind, args, kw = FakeStore.calls[1]
        self.assertIsNone(args[0])                                      # event(kind None, bin_dir, model, argv, env, workload, results)
        self.assertEqual(args[5]["kind"], "quality-suite")
        self.assertEqual(args[5]["tool"], "llama-qsuite")
        self.assertEqual(args[5]["role"], "control")
        self.assertEqual(FakeStore.calls[0][1].cfg["measurements_store"], cfg["measurements_store"])
        with self.assertRaises(qs_store.StoreRefused):
            qs_store.record(w.work, w.cfg, "/bin", "m", [], {}, {}, {}, store_mod=FakeStore, session_cls=FakeSession)

    def test_qs_p_41c_aborted_session_keeps_its_records(self):
        class FakeStore:
            calls = []

            @staticmethod
            def init(s):
                pass

            @staticmethod
            def event(*a, **k):
                FakeStore.calls.append((a, k))
                return {"id": "r%d" % len(FakeStore.calls)}

        class FakeSession:
            def __init__(self, work, cfg, ui):
                pass
        w = World(n_prompts=4)
        rc, out, text = w.build("serve", "ref")
        self.assertEqual(rc, 0, text)
        ref = os.path.join(out, "ref.serve.safetensors")
        cfg = dict(w.cfg, measurements_store=os.path.join(w.dir, "m.jsonl"))
        args = w.session_args(ref, os.path.join(w.dir, "sa"), candidates=[("a", REF_ARGS)], allow_unreleased=True, cfg=cfg, no_store=False,
                              candidate_envs={"a": {"FAKE_ALL_SHA": "x"}}, store_mod=FakeStore, session_cls=FakeSession)
        with self.assertRaises(score.SessionError):                      # the sameness check aborts after the runs ran
            score.run_session(args)
        labels = [a[5]["label"] for a, _ in FakeStore.calls]
        self.assertIn("control_start", labels)
        self.assertIn("a", labels)
        self.assertTrue(all(k["ok"] for _, k in FakeStore.calls))


class TestBiasHardening(unittest.TestCase):
    """RB1 (non-finite and zero-mass candidates), RS1 (resolution), RS3 (se_tail, tail count, identity)."""
    V, CAP, M, HIT = 2000, 4, 8, 3

    @classmethod
    def rows(cls, n=8, scale=0.5):
        """A reference of n one-row conversations and the reference and candidate log-probabilities of each."""
        rng = np.random.default_rng(11)
        recs, rowsl, lps, lqs = [], [], [], []
        for c in range(n):
            lp = np.log(rng.dirichlet(np.full(cls.V, 20.0)))
            lq = lp + rng.normal(scale=scale, size=cls.V)
            lq -= np.log(np.exp(lq).sum())
            head = qc.head_cut(lp, 1e-6, cls.CAP)
            Lp = qc.tail_mass(lp, head)
            tail = qc.tail_sample(lp, head, Lp, cls.M, 0, c, cls.HIT)
            recs.append({"id": "%012x" % c, "kind": "chat", "ids": [fp.BOS] + [3] * cls.HIT + [4], "n_prompt": cls.HIT + 1, "bos": 1, "stop": "cap"})
            rowsl.append({"seq_index": c, "pos": cls.HIT, "leftover": float(np.float32(Lp)), "target_lp": float(np.float32(lp[4])),
                          "top1": int(np.argmax(lp)), "head_ids": head, "head_lp": lp[head].astype(np.float32), "tail_ids": tail,
                          "tail_lp": lp[tail].astype(np.float32)})
            lps.append(lp)
            lqs.append(lq)
        return recs, rowsl, lps, lqs

    def run_bias(self, mutate=None, cfg_over=None, n=8):
        recs, rowsl, lps, lqs = self.rows(n)
        if mutate:
            mutate(lqs)
        meta = {"mode": "serve", "n_vocab": self.V, "settings": {"tau": 1e-6, "cap": self.CAP, "tail_samples": self.M, "seed": 0}}
        t, md = br.assemble(recs, rowsl, meta)
        seqs = br.make_request(t, md, "full", "assistant")
        d = tmpdir()
        req = os.path.join(d, "q.bin")
        qc.write_request(req, seqs, self.V, "a" * 64, True)
        qc.write_qsdp(os.path.join(d, "p.bin"), self.V, [(c, self.HIT, lp.astype(np.float32)) for c, lp in enumerate(lps)])
        qc.write_qsdp(os.path.join(d, "q.dump"), self.V, [(c, self.HIT, np.asarray(lq, np.float64).astype(np.float32)) for c, lq in enumerate(lqs)])
        cfg = qc.load_config(None)
        cfg.update(cfg_over or {})
        return score.bias((t, md), req, os.path.join(d, "p.bin"), os.path.join(d, "q.dump"), cfg), (recs, rowsl, lps, lqs)

    def test_qs_p_24e_nan_rows_refuse_release(self):
        def nan_rows(lqs):
            for c in (1, 4, 6):
                lqs[c] = np.full(self.V, np.nan)
        res, _ = self.run_bias(nan_rows)
        self.assertFalse(res["release"])
        self.assertTrue(any("non-finite" in r and "3 non-finite rows" in r for r in res["reasons"]), res["reasons"])
        self.assertEqual(res["nonfinite_rows"], 3)

    def test_qs_p_24f_zero_tail_mass_is_infinite_kl(self):
        def zero_mass(lqs):
            for c in (0, 5):
                lq = np.full(self.V, -np.inf)
                lq[:self.CAP * 4] = np.log(np.full(self.CAP * 4, 1.0 / (self.CAP * 4)))   # all mass on ids that are not the whole vocabulary
                lqs[c] = lq
        res, _ = self.run_bias(zero_mass)               # a bare ValueError (log 0) before the guard
        self.assertFalse(res["release"])
        self.assertTrue(any("non-finite" in r for r in res["reasons"]), res["reasons"])
        self.assertGreaterEqual(res["nonfinite_rows"], 1)

    def test_qs_p_24g_se_tail_and_resolution(self):
        res, (recs, rowsl, lps, lqs) = self.run_bias()
        # an independent recomputation of SE_tail = sqrt(sum v_r) / n with v_r = Lp^2 var(terms, ddof=1) / m
        v = 0.0
        for lp, lq, row in zip(lps, lqs, rowsl):
            Lp = qc.tail_mass(lp, row["head_ids"])
            lq32 = np.asarray(lq, np.float32).astype(np.float64)
            lq32 = lq32 - np.log(np.exp(lq32).sum())
            Lq = qc.tail_mass(lq32, row["head_ids"])
            tail = row["tail_ids"]
            terms = (row["tail_lp"].astype(np.float64) - math.log(Lp)) - (lq32[tail] - math.log(Lq))
            v += Lp * Lp * float(np.var(terms, ddof=1)) / len(terms)
        self.assertAlmostEqual(res["se_tail"], math.sqrt(v) / len(rowsl), delta=1e-4 * res["se_tail"])
        self.assertAlmostEqual(res["bias_limit"], 0.1 * res["kl_full_mean"][0] + 3 * res["se_tail"], delta=1e-9)   # the S5 allowance
        self.assertAlmostEqual(res["bias_resolution"], res["bias_limit"] / res["kl_full_mean"][0], delta=1e-9)
        # a coarser bias fraction raises the limit; the note appears when the tail noise dominates
        res2, _ = self.run_bias(cfg_over={"qsuite_bias_frac": 1e-4})
        self.assertTrue(any("raise" in n for n in res2["notes"]), res2["notes"])
        for r in res["reasons"] + res2["reasons"]:
            if "|bias|" in r:
                self.assertNotRegex(r, r"\|bias\| -")                       # the magnitude, not the signed value

    def test_qs_p_17d_only_first_row_offset_shifted(self):
        t, md, _ = direct_reference(3, "serve", cap=8)
        t = {k: v.copy() for k, v in t.items()}
        t["row_off"][0] = 1                                                 # the end offset still matches
        names = {n: ok for n, ok, _ in br.verify(t, md)}
        self.assertFalse(names["offsets_monotone"])

    def test_qs_p_17e_tail_count_must_equal_m(self):
        t, md, _ = direct_reference(4, "serve", cap=4)
        h = [i for i in range(len(t["tail_off"]) - 1) if t["tail_off"][i + 1] - t["tail_off"][i] > 1]
        self.assertTrue(h)
        g = h[0]
        t2 = {k: v.copy() for k, v in t.items()}
        e = int(t2["tail_off"][g + 1]) - 1
        t2["tail_ids"] = np.delete(t2["tail_ids"], e)
        t2["tail_lp"] = np.delete(t2["tail_lp"], e)
        to = t2["tail_off"].copy()
        to[g + 1:] -= 1
        t2["tail_off"] = to
        names = {n: ok for n, ok, _ in br.verify(t2, md)}
        self.assertTrue(names["offsets_monotone"])
        self.assertFalse(names["tail_samples_iff_leftover"])

    def test_qs_p_24h_bias_check_refuses_unverified_identity(self):
        w = World(n_prompts=4)
        rc, out, text = w.build("serve", "ref")
        self.assertEqual(rc, 0, text)
        ref = os.path.join(out, "ref.serve.safetensors")
        t, md = qc.st_load(ref)
        md["model_sha256_source"] = "given"
        bad = os.path.join(w.dir, "bad.safetensors")
        qc.st_save(bad, t, md)
        argv = ["bias-check", "--ref", bad, "--projector", w.projector, "--model", w.model, "--cand-args", REF_ARGS, "--cand-env", "FAKE_PERTURB=0.5",
                "--work-dir", w.work, "--config", w.config, "--out-dir", os.path.join(w.dir, "bb"), "--no-store"]
        self.assertEqual(run_cli(br, argv)[0], 2)
        self.assertFalse(os.path.exists(os.path.join(w.dir, "bb", "bias.json")))


class TestModelIdentityAll(unittest.TestCase):
    def test_qs_p_34e_model_sha256_all_carried_and_compared(self):
        w = World(n_prompts=4)
        rc, out, text = w.build("serve", "ref")
        self.assertEqual(rc, 0, text)
        ref = os.path.join(out, "ref.serve.safetensors")
        t, md = qc.st_load(ref)
        self.assertEqual(len(md["model_sha256_all"]), 64)
        self.assertEqual(json.loads(md["model_files"])[0]["sha256"], md["model_sha256"])
        # the sidecar's entries (file, bytes, sha256) and model_files_of (file, bytes) agree
        mf = qc.model_files_of(w.model)
        self.assertEqual(mf, [{"file": f["file"], "bytes": f["bytes"]} for f in json.loads(md["model_files"])])
        self.assertTrue(all(set(f) == {"file", "bytes"} for f in mf))
        s = score.run_session(w.session_args(ref, os.path.join(w.dir, "s1"), candidates=[("a", REF_ARGS)], allow_unreleased=True))
        self.assertEqual(s["ref"]["model_sha256_all"], md["model_sha256_all"])
        self.assertEqual(s["model_sha256_all"], md["model_sha256_all"])
        self.assertEqual(s["model_files"][0]["sha256"], md["model_sha256"])
        self.assertTrue(all(r["model_sha256_all"] == md["model_sha256_all"] for r in s["runs"] if r["ok"]))
        # a candidate whose shard 1 is the same but whose set of files differs is refused
        with self.assertRaises(score.SessionError) as cm:
            score.run_session(w.session_args(ref, os.path.join(w.dir, "s2"), candidates=[("a", REF_ARGS)], allow_unreleased=True,
                                             candidate_envs={"a": {"FAKE_ALL_SHA": "x"}}))
        self.assertIn("model_sha256_all", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
