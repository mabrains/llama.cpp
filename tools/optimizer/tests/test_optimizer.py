"""Unit tests for the optimizer's pure logic (no GPU, no network).  python3 -I -m unittest discover tools/optimizer/tests"""
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from opt import buildopts, capabilities, common, config, features, flow, modelsflow, recommend, gguf, kld, kvbias, kvslope, longctx, memory, modelinfo, models, quiet, redact, pipeline, retrieval, runtune, tunetable  # noqa: E402


def _s(b, s):
    e = s.encode()
    b.write(struct.pack("<Q", len(e)))
    b.write(e)


def tiny_gguf(path, arch="testarch", n_vocab=300):
    """A minimal valid GGUF: a few KVs (one long string array), two F32 tensors."""
    b = io.BytesIO()
    b.write(b"GGUF")
    b.write(struct.pack("<IQQ", 3, 2, 4))
    _s(b, "general.architecture")
    b.write(struct.pack("<I", 8))
    _s(b, arch)
    _s(b, arch + ".block_count")
    b.write(struct.pack("<II", 4, 1))
    _s(b, "tokenizer.ggml.tokens")
    b.write(struct.pack("<IIQ", 9, 8, n_vocab))
    for i in range(n_vocab):
        _s(b, "tok%d" % i)
    _s(b, arch + ".context_length")
    b.write(struct.pack("<II", 4, 4096))
    for name, dims, off in (("token_embd.weight", [8, 4], 0), ("blk.0.attn_q.weight", [8, 8], 128)):
        _s(b, name)
        b.write(struct.pack("<I", len(dims)))
        for d in dims:
            b.write(struct.pack("<Q", d))
        b.write(struct.pack("<IQ", 0, off))
    pos = b.tell()
    b.write(b"\0" * ((pos + 31) // 32 * 32 - pos))
    b.write(b"\1" * (128 + 256))
    with open(path, "wb") as f:
        f.write(b.getvalue())


class T(unittest.TestCase):
    def test_gguf_roundtrip_and_skip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            tiny_gguf(p)
            sc = {}
            h = gguf.read_local(p, sc)
            self.assertEqual(h["kv"]["general.architecture"], "testarch")
            self.assertEqual(h["kv"]["tokenizer.ggml.tokens"]["n"], 300)
            self.assertEqual([t[0] for t in h["tensors"]], ["token_embd.weight", "blk.0.attn_q.weight"])
            self.assertEqual([t[4] for t in h["tensors"]], [128, 256])
            self.assertTrue(sc)                       # the long array's length was learned
            h2 = gguf.read_local(p, sc)               # second read skips it
            self.assertEqual(h2["tensors"], h["tensors"])

    def test_fingerprint_stable_and_sensitive(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.gguf"), os.path.join(d, "b.gguf")
            tiny_gguf(a)
            tiny_gguf(b, arch="otherarch")
            fa, fb = tunetable.fingerprint(gguf.read_local(a)), tunetable.fingerprint(gguf.read_local(b))
            self.assertNotEqual(fa, fb)
            self.assertEqual(fa, tunetable.fingerprint(gguf.read_local(a)))
            txt = tunetable.render([{"fingerprint": fa, "label": "x", "defaults": {"n_ubatch": 64}, "env": {"GGML_X": 1}}], "test")
            self.assertIn("LLAMA_TUNE_ENTRY(0x%016xULL" % fa, txt)

    def test_fnv_reference(self):
        # FNV-1a 64 reference value for "a"
        self.assertEqual(tunetable.fnv1a(tunetable.FNV_OFFSET, "a"), 0xaf63dc4c8601ec8c)

    def test_redact(self):
        r = redact.redact({"os": {"hostname": "h"}, "x": "/home/someone/file", "u": "GPU-01234567-89ab-cdef-0123-456789abcdef"},
                          ids={"someone"})
        self.assertNotIn("hostname", r["os"])
        self.assertEqual(r["x"], "<path>")
        self.assertEqual(r["u"], "<uuid>")

    def test_parse_entry(self):
        self.assertEqual(models.parse_entry("https://huggingface.co/collections/A/b-123")["kind"], "collection")
        self.assertEqual(models.parse_entry("org/name")["kind"], "repo")
        self.assertEqual(models.parse_entry("Model3.8-27B")["kind"], "search")
        self.assertEqual(models.parse_entry("org:Someone")["kind"], "org")

    def test_kv_candidates_one_per_bit_class(self):
        fa = {"vec": {128: {("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q4_1", "q4_1"), ("q5_1", "q5_1")}}, "mma_f16": {(128, 128)},
              "tile_f16": set(), "mma_kv": {}}
        bits = {"f16": 16, "q8_0": 8.5, "q4_0": 4.5, "q4_1": 5.0, "q5_1": 6.0}
        got = buildopts.kv_candidates(list(bits), {"head_dim_k": 128, "head_dim_v": 128}, fa, bits.get)
        self.assertEqual(got, ["f16", "q8_0", "q4_0"])

    def test_pareto_and_merge(self):
        def c(tg, ctx, kvb, sw=0):
            return {"decode_tps_at_ctx": tg, "ctx": ctx, "quality_proxy": {"kv_bits": kvb}, "drafting": "off", "vision": "none",
                    "switches": sw, "ub": 1, "kv": "x", "env": {}}
        cs = [c(50, 8192, 8.5), c(49.5, 8400, 8.5, 1), c(40, 32768, 8.5), c(30, 16384, 8.5)]
        kept, other = flow.pareto_merge(cs, 0.05, 0.10)
        # a speed difference within the tolerance does not count, so the longer context wins
        self.assertEqual(sorted((k["decode_tps_at_ctx"], k["ctx"]) for k in kept), [(40, 32768), (49.5, 8400)])
        self.assertTrue({o["dropped"] for o in other} <= {"dominated", "near-duplicate"})
        self.assertEqual(len(other), 2)

    def test_quiet_gpu_rule(self):
        snap = {"loadavg": [0.1, 0.1, 0.1], "cpus": 8, "top_cpu": [], "mem": None, "psi_memory": None,
                "gpus": [{"index": 0, "util_pct": 0, "processes": [{"pid": 1, "name": "x", "used_mib": 900}]}]}
        cq, gf, _ = quiet.assess(snap)
        self.assertTrue(cq)
        self.assertFalse(gf)

    def test_quiet_instant_ignores_own_load_average(self):
        # right after our own run the 1-minute load average is still high; the CPUs busy now are what counts then
        snap = {"loadavg": [8.0, 6.0, 4.0], "cpus": 24, "cpu_busy": 0.6, "top_cpu": [], "mem": None, "psi_memory": None, "gpus": []}
        self.assertFalse(quiet.assess(snap)[0])
        self.assertTrue(quiet.assess(snap, instant=True)[0])
        busy = dict(snap, cpu_busy=6.0)
        cq, _, why = quiet.assess(busy, instant=True)
        self.assertFalse(cq)
        self.assertIn("CPUs busy", why[0])

    def test_sweep_best_per_context(self):
        from opt import sweep
        runs = [{"ctx": 32768, "quant": "A", "tg_at_ctx": 30.0, "quality_proxy": 3.5,
                 "parallel_long": {"1": {"decode_tok_s": 30.0}, "4": {"decode_tok_s": 70.0, "prompt_tokens_each": 8064}}},
                {"ctx": 32768, "quant": "B", "tg_at_ctx": 28.0, "quality_proxy": 4.5,
                 "parallel_long": {"1": {"decode_tok_s": 28.0}, "4": {"decode_tok_s": 75.0, "prompt_tokens_each": 8064}}},
                {"ctx": 32768, "quant": "C", "tg_at_ctx": 20.0, "quality_proxy": 5.0},
                {"ctx": 131072, "quant": "A", "tg_at_ctx": None}]
        b = sweep.best(runs, slack=0.10)
        self.assertEqual(list(b), ["32768"])                                   # a context without a result is left out
        self.assertEqual(b["32768"]["fastest"]["quant"], "A")
        self.assertEqual(b["32768"]["best_quality_within_slack"]["quant"], "B")  # C is better but 33% slower
        self.assertEqual((b["32768"]["most_throughput_parallel_long"]["quant"], b["32768"]["most_throughput_parallel_long"]["requests"]),
                         ("B", 4))

    def test_e_cpu_inverts_the_moe_estimate(self):
        from opt.modelsflow import e_cpu_from_decode, MIB
        rd, bw, ram_bw, eg, ec, frac, ssd = {"gpu": 900.0, "cpu": 300.0}, 280e9, 100e9, 0.6, 0.35, 0.2, 4.0
        t = rd["gpu"] * MIB / (bw * eg) + rd["cpu"] * MIB * (1 - frac) / (ram_bw * ec) + rd["cpu"] * MIB * frac / (ssd * 1e9)
        self.assertAlmostEqual(e_cpu_from_decode(1 / t, rd, bw, ram_bw, eg, frac, ssd), ec, places=3)
        self.assertIsNone(e_cpu_from_decode(1e6, rd, bw, ram_bw, eg))      # faster than the GPU part alone: no answer

    def test_cgroup_memory_tightest_level(self):
        from opt.common import cgroup_memory
        with tempfile.TemporaryDirectory() as d:
            pc = os.path.join(d, "cgroup")
            with open(pc, "w") as f:
                f.write("0::/user.slice/user-1.slice/session-1.scope\n")
            files = {"user.slice/user-1.slice/session-1.scope": {"memory.max": "max", "memory.high": "max", "memory.current": "100"},
                     "user.slice/user-1.slice": {"memory.max": str(12 << 30), "memory.high": str(10 << 30),
                                                 "memory.current": str(3 << 30),
                                                 "memory.stat": "anon 1\nactive_file %d\ninactive_file %d\n" % (1 << 30, 1 << 30)},
                     "user.slice": {"memory.max": "max", "memory.current": str(5 << 30)}}
            for sub, kv in files.items():
                os.makedirs(os.path.join(d, "root", sub), exist_ok=True)
                for k, v in kv.items():
                    with open(os.path.join(d, "root", sub, k), "w") as f:
                        f.write(v + "\n")
            cg = cgroup_memory(pc, os.path.join(d, "root"))
            t = cg["tightest"]
            self.assertEqual(t["cgroup"], "/user.slice/user-1.slice")
            self.assertEqual(t["limit_bytes"], 10 << 30)        # memory.high counts before memory.max
            self.assertEqual(t["in_use_bytes"], 1 << 30)        # 3 GiB charged, 2 GiB of it reclaimable page cache
            self.assertEqual(t["room_bytes"], 9 << 30)
            self.assertEqual(len(cg["levels"]), 1)              # levels without a limit are left out
            self.assertIsNone(cgroup_memory(os.path.join(d, "missing"), d))


class TMeasure(unittest.TestCase):
    def test_find_variant_and_generated_text(self):
        from opt import modelsflow
        mj = {"bases": {"org/Base": {"variants": [{"repo": "q/Base-GGUF", "quant": "Q4_K_M"}, {"repo": "q/Base-GGUF", "quant": "Q8_0"}]}}}
        self.assertEqual(modelsflow._find_variant(mj, "org/Base:Q8_0")[1]["quant"], "Q8_0")
        self.assertEqual(modelsflow._find_variant(mj, "q/Base-GGUF:Q4_K_M")[0], "org/Base")
        self.assertEqual(modelsflow._find_variant(mj, "Q4_K_M")[1]["quant"], "Q4_K_M")
        self.assertIsNone(modelsflow._find_variant(mj, "other/Base:Q8_0")[1])
        self.assertEqual(flow._generated({"reasoning": "think ", "content": "answer"}), "think answer")
        self.assertEqual(flow._generated({"content": None}), "")


class TRules(unittest.TestCase):
    def test_min_ctx_one_source(self):
        from opt import config
        cfg = config.load()
        self.assertEqual(config.min_ctx(cfg), config.DEFAULTS["min_ctx"])
        cfg["requirements"] = {"org/Base": {"min_ctx": 8192}}
        self.assertEqual(config.min_ctx(cfg, "org/Base"), 8192)
        self.assertEqual(config.min_ctx(cfg, "other"), config.DEFAULTS["min_ctx"])

    def test_phantom_disk_rule(self):
        import shutil
        from opt import phantom
        with tempfile.TemporaryDirectory() as d:
            free = shutil.disk_usage(d).free
            cfg = {"disk_floor_gib": 0, "phantom_reserve_gib": 0}
            self.assertTrue(phantom.fits_disk(os.path.join(d, "x.gguf"), 1, cfg)[0])
            self.assertFalse(phantom.fits_disk(os.path.join(d, "x.gguf"), free + 1, cfg)[0])
            cfg = {"disk_floor_gib": free / 2 ** 30, "phantom_reserve_gib": 1}
            self.assertFalse(phantom.fits_disk(os.path.join(d, "x.gguf"), 1, cfg)[0])

    def test_reasoning_tasks_load(self):
        from opt import runtune
        tasks, path = runtune.load_reasoning_tasks({})
        self.assertGreaterEqual(len(tasks), 3)
        self.assertTrue(all(q["messages"] and q["id"] for q in tasks))


class TConfigs(unittest.TestCase):
    def test_build_configs_and_ini(self):
        class S:
            cfg = {"bench_prompt": 512, "merge_speed_frac": "auto", "merge_ctx_frac": 0.1}
            state = {}
        rec = {"model": "m", "threads": 8, "threads_rule": "rule (8)", "placement": {"args": ["-ngl", "-1"]},
               "features": {"drafting": {"values": ["off", "on"], "drafters": [{"kind": "draft-mtp"}]}},
               "stages": {"A": [{"tg": 30.0, "tg_sd": 0.3, "pp": 700, "pp_sd": 10}],
                          "C": [{"point": {"ub": 256, "kv": "q8_0", "env": {}, "pp": 700, "tg": 30.0, "vram_peak_mib": 7000},
                                 "slope_mib_per_token": 0.04, "verified": {"ctx": 30000, "tg": 25.0, "pp": 600, "vram_peak_mib": 7300,
                                                                           "ctx_kind": "verified by filling the context"}},
                                {"point": {"ub": 128, "kv": "q4_0", "env": {"GGML_X": "0"}, "pp": 600, "tg": 29.0, "vram_peak_mib": 6500},
                                 "slope_mib_per_token": 0.02, "verified": {"ctx": 60000, "tg": 22.0, "pp": 500, "vram_peak_mib": 7300,
                                                                           "ctx_kind": "verified by filling the context"}}]},
               "server": {"D": {"no-draft": {"summary": {"decode_tps": 30.0}, "vram_peak_mib": 7000},
                                "draft-mtp:n2": {"summary": {"decode_tps": 45.0, "acceptance": 0.7}, "vram_peak_mib": 7200}}}}
        orig = flow.probe.bench_default
        flow.probe.bench_default = lambda b, f: "f16"
        try:
            kept, other, prm = flow.build_configs(S(), "m", rec, 1.75)
        finally:
            flow.probe.bench_default = orig
        self.assertTrue(kept)
        names = {c["preset"] for c in kept}
        self.assertTrue(any("draft" in n for n in names))
        ini = flow.render_ini(kept, {"m": rec}, {"m": "/x/m.gguf"}, True, "test")
        self.assertIn("[m@", ini)
        self.assertIn("n-gpu-layers = all", ini)
        self.assertIn("fit = off", ini)
        self.assertIn("env.GGML_X = 0", ini)


class TFollowups(unittest.TestCase):
    def _rec(self):
        def pt(ub, kv, tg):
            return {"ub": ub, "kv": kv, "env": {}, "tg": tg, "pp": 100}
        return {"stages": {"A": [pt(512, "f16", 30)],
                           "C": [{"point": pt(128, "q8_0", 24), "verified": {"ctx": 20992}},
                                 {"point": pt(128, "q4_0", 23), "verified": {"ctx": 39680}},
                                 {"point": pt(512, "f16", 25), "verified": {"ctx": 4352}}]}}

    def test_point_holding(self):
        rec = self._rec()
        p, c = flow.point_holding(rec, 16384)
        self.assertEqual((p["kv"], c), ("q8_0", 16384))          # the fastest point that holds the context
        p, c = flow.point_holding(rec, 32768)
        self.assertEqual((p["kv"], c), ("q4_0", 32768))
        p, c = flow.point_holding(rec, 65536)
        self.assertEqual((p["kv"], c), ("q4_0", 39680))          # none holds it: the largest limit, context cut
        self.assertEqual([flow.point_key(p_) for p_, _ in flow.held_points(rec)], ["ub128_q4_0", "ub128_q8_0", "ub512_f16"])

    def test_best_drafter_uses_its_own_reference(self):
        D = {"no-draft": {"summary": {"decode_tps": 24.0}, "point": "ub128_q8_0"},
             "no-draft@ub128_q4_0": {"summary": {"decode_tps": 20.0}, "point": "ub128_q4_0"},
             "draft-mtp:n2": {"summary": {"decode_tps": 22.0}, "ref": "no-draft@ub128_q4_0", "point": "ub128_q4_0"}}
        feats = {"drafting": {"drafters": [{"kind": "draft-mtp", "model": "/x/mtp.gguf"}]}}
        key, extra, pk = flow.best_drafter(D, feats)
        self.assertEqual((key, pk), ("draft-mtp:n2", "ub128_q4_0"))   # faster than its reference at the same point
        self.assertIn("-md", extra)
        D["no-draft@ub128_q4_0"]["summary"]["decode_tps"] = 23.0
        self.assertEqual(flow.best_drafter(D, feats)[0], None)

    def test_draft_ladder_config(self):
        self.assertEqual(flow.draft_ladder({"draft_n_max": [2]}, None), [2])
        self.assertEqual(flow.draft_ladder({"draft_n_max": 3}, None), [1, 2, 3])

    def test_oom_detection(self):
        self.assertTrue(flow._oom({"failure": "exited rc=1", "log_tail": "cudaMalloc failed: out of memory"}))
        self.assertFalse(flow._oom({"failure": "exited rc=1", "log_tail": "tensor 'x' not found"}))

    def test_reuse_rule(self):
        from opt import store

        class S:
            cfg = {}
        store.ACTIVE["s"] = S()
        busy = {"machine": {"state": {"quiet": False, "power_limit_w": 50.0}}, "outcome": {"ok": True}}
        quiet_now = {"quiet": True, "power_limit_w": 50.0}
        self.assertFalse(store._reusable(busy, quiet_now))                       # speed under load: measure again
        self.assertTrue(store._reusable(busy, quiet_now, load_sensitive=False))  # token counts: reuse
        self.assertFalse(store._reusable(busy, {"quiet": False, "power_limit_w": 80.0}))  # other power limit
        S.cfg = {"remeasure": True}
        self.assertFalse(store._reusable(busy, {"quiet": False, "power_limit_w": 50.0}))
        store.ACTIVE["s"] = None

    def test_speed_history_server_row(self):
        from opt import speedhist

        def rec(i, n, tps, dn=0, da=0):
            return {"id": "r%d" % i, "ts": "t", "outcome": {"ok": True}, "settings": {"argv": ["-c", "16384"], "env": {}},
                    "results": {"predicted_n": n, "predicted_tps": tps, "draft_n": dn, "draft_accepted": da},
                    "build": {"build_dir": "b", "cmake_options": {"GGML_CUDA": "ON", "FETCHCONTENT_SOURCE_DIR_CCCL": "/x"}},
                    "model": {"file": "m.gguf"}, "machine": {"state": {"power_limit_w": 50.0}}}
        row = speedhist.row_for_server([rec(0, 100, 50.0, 60, 30), rec(1, 100, 25.0, 40, 20)], "m", "on", {"key": "draft-mtp:n2"}, "src")[0]
        self.assertAlmostEqual(row["value"], 33.33, places=2)                  # tokens / decode time, not the mean of rates
        self.assertIn("acceptance 0.5", row["notes"])
        self.assertEqual(row["cmake_options"], "GGML_CUDA=ON")                 # source locations do not identify a build
        self.assertEqual(row["store_ids"], "r0;r1")


class TStore(unittest.TestCase):
    def test_synthetic_runs_have_their_own_key(self):
        from opt import store

        class S:
            cfg, state, work = {}, {}, "."
        store.ACTIVE["s"] = S()
        mach, wl = {"fingerprint": "f", "state": {}}, {"tool": "llama-bench", "test": "tg128"}
        try:
            store.register_phantom("/x/a.gguf", {"sha256": "abc", "fill": "synthetic"})
            store.register_phantom("/x/b.gguf", {"sha256": "abc"})
            syn = store.base_record(None, None, "/x/a.gguf", ["-t", "8"], {}, wl, mach=mach)
            ph = store.base_record(None, None, "/x/b.gguf", ["-t", "8"], {}, wl, mach=mach)
            self.assertEqual((syn["kind"], ph["kind"]), ("synthetic-measured", "phantom-measured"))
            self.assertNotEqual(syn["key"], ph["key"])
            self.assertEqual(ph["key"], store._key("f", None, None, "abc", None, ["-t", "8"], {}, wl))   # other keys unchanged
        finally:
            store.PHANTOMS.pop("/x/a.gguf", None)
            store.PHANTOMS.pop("/x/b.gguf", None)
            store.ACTIVE["s"] = None

    def test_phantom_names(self):
        from opt import store
        self.assertTrue(store.is_phantom_name("/x/bonsai27b-phantom.gguf"))
        self.assertTrue(store.is_phantom_name("/x/org__repo__Q4_K.phantom.gguf"))
        self.assertFalse(store.is_phantom_name("/x/phantomx-7b.gguf"))
        self.assertFalse(store.is_phantom_name("/x/model-Q8_0.gguf"))


class TRunEnv(unittest.TestCase):
    def test_table_disabled_in_measurements(self):
        from opt import bench
        with tempfile.TemporaryDirectory() as new, tempfile.TemporaryDirectory() as old:
            with open(os.path.join(new, "libllama-common.so.1.1.0"), "wb") as f:
                f.write(b"..." + bench.TABLE_ENV.encode() + b"...")
            with open(os.path.join(old, "libllama-common.so.1.1.0"), "wb") as f:
                f.write(b"...")
            e = bench.run_env({}, new)                       # a build with the narrow switch: only the table goes off
            self.assertEqual(e[bench.TABLE_ENV], "0")
            self.assertNotEqual(e.get(bench.ALL_EXT_ENV), "0")
            self.assertEqual(bench.run_env({}, old)[bench.ALL_EXT_ENV], "0")    # an older build: everything goes off
            e = bench.run_env({bench.TABLE_ENV: "1", bench.ALL_EXT_ENV: "1"}, new)   # the hook and router tests
            self.assertEqual((e[bench.TABLE_ENV], e[bench.ALL_EXT_ENV]), ("1", "1"))
            self.assertEqual(bench.run_env({bench.ALL_EXT_ENV: "0"}, new)[bench.ALL_EXT_ENV], "0")  # an explicit off
            self.assertEqual(bench.run_env({"GGML_X": "0"}, new)["GGML_X"], "0")


class TLoadCheckRunArg(unittest.TestCase):
    def test_refused_run_args(self):
        from opt import loadcheck
        for a in ("--tools", "--tools=all", "--ui-mcp-proxy", "--agent", "--connect", "--connect=http://x", "--mcp-config", "--MCP-server=x"):
            self.assertTrue(loadcheck.refused_run_arg(a), a)
        for a in ("--no-warmup", "-ngl", "--cache-ram=0", "8"):
            self.assertIsNone(loadcheck.refused_run_arg(a), a)

    def test_run_args_reach_every_run_once(self):
        from unittest import mock
        from opt import loadcheck, runtune, quiet, flow
        calls = []

        def fake_run(bin_dir, path, argv, env, prompts, port, logp, n, load_sensitive=False):
            calls.append(list(argv))
            return {"results": [{"content": "391", "predicted_n": 3}], "failure": None}

        class S:
            cfg = {"min_ctx": 4096}
            state = {}
            work = "/nonexistent-work"
            ui = None
        lp = {"text": {"messages": [], "n_predict": 4, "expect": "391"}, "draft": {"prompts": [], "n_predict": 4},
              "image": {"text": "x", "n_predict": 4}}
        t = {"name": "m", "path": "/nonexistent/m.gguf", "facts": {}}
        with mock.patch.object(runtune, "server_run", fake_run), mock.patch.object(quiet, "wait_quiet"), \
                mock.patch.object(flow, "model_extras", return_value=([], [])), mock.patch.object(flow, "chat_template", return_value=""), \
                mock.patch.object(flow, "spec_default_nmax", return_value=None), mock.patch.object(loadcheck, "fit_target_default", return_value=None), \
                mock.patch.object(loadcheck.features, "detect_all", return_value={}), mock.patch.object(loadcheck.probe, "threads_rule", return_value=(4, "")), \
                mock.patch.object(loadcheck.config, "min_ctx", return_value=4096), mock.patch.object(loadcheck, "_acceptance", return_value=None):
            r = loadcheck.check_model(S(), t, "/nonexistent/bin", {}, {}, lp, "/nonexistent-out", None, ["--no-warmup", "--cache-ram=0"])
        self.assertTrue(r["ok"])
        self.assertEqual(len(calls), 1)
        argv = calls[0]
        self.assertEqual(argv.count("--no-warmup"), 1)
        self.assertEqual(argv.count("--cache-ram=0"), 1)
        self.assertLess(argv.index("--fit"), argv.index("--no-warmup"))

    def test_cli_bin_dir_runs(self):
        """--bin-dir once raised UnboundLocalError: a local `import os` further down _run shadowed the module."""
        with tempfile.TemporaryDirectory() as w:
            r = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "optimize.py"), "--work-dir", w, "hook-test", "--bin-dir", os.path.join(w, "nobin")],
                               capture_output=True, text=True, timeout=120)
        self.assertNotIn("UnboundLocalError", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_cli_refuses_tools(self):
        r = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "optimize.py"),
                            "check-load", "--run-arg=--tools"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)


class TLoadCheck(unittest.TestCase):
    def test_cause_and_verdict(self):
        from opt import loadcheck
        tail = ("I load_model: loading\nE llama_model_load: error loading model: check_tensor_dims: tensor 'x' not found\n"
                "E srv  server_run_i: exiting due to model loading error\n")
        self.assertIn("check_tensor_dims", loadcheck._cause(tail))
        self.assertIn("out of memory", loadcheck._cause("E a: failed to load\nE cudaMalloc failed: out of memory\n"))
        ok, err = loadcheck._verdict("target", {"results": [{"content": "391", "predicted_n": 3}]}, {}, "391")
        self.assertTrue(ok)
        ok, err = loadcheck._verdict("target", {"results": [{"content": "390", "predicted_n": 3}]}, {}, "391")
        self.assertFalse(ok)
        ok, err = loadcheck._verdict("drafter", {"results": [{"content": "x", "predicted_n": 9, "draft_n": 6, "draft_accepted": 0}]}, {})
        self.assertFalse(ok)
        ok, err = loadcheck._verdict("drafter", {"results": [{"content": "x", "predicted_n": 9, "draft_n": 6, "draft_accepted": 2}]}, {})
        self.assertTrue(ok)
        # drafts accepted, then a later request failed: the answer stays yes, the failure is a note
        ok, err = loadcheck._verdict("drafter", {"results": [{"content": "x", "predicted_n": 9, "draft_n": 6, "draft_accepted": 2},
                                                             {"id": "b", "error": "Remote end closed connection"}]}, {})
        self.assertTrue(ok)
        self.assertIn("1 of 2 requests failed", err)
        ok, err = loadcheck._verdict("drafter", {"results": [{"id": "a", "error": "boom"}]}, {})
        self.assertFalse(ok)
        ok, err = loadcheck._verdict("mmproj", {"failure": "exited rc=1", "log_tail": tail, "results": []}, {})
        self.assertFalse(ok)
        self.assertIn("check_tensor_dims", err)
        self.assertFalse(loadcheck._placement_matters({"failure": "exited rc=1", "log_tail": tail}))
        self.assertTrue(loadcheck._placement_matters({"failure": "exited rc=1", "log_tail": "cudaMalloc failed: out of memory"}))


class TLoadCheckMoe(unittest.TestCase):
    LOG = ("0.00.615.922 I load_tensors:   CPU_Mapped model buffer size =   265.23 MiB\n"
           "0.01.217.373 I llama_kv_cache:      CUDA0 KV buffer size =  1024.00 MiB\n"
           "0.34.964.517 I sched_reserve:      CUDA0 compute buffer size =   184.69 MiB\n"
           "0.34.964.524 I sched_reserve:  CUDA_Host compute buffer size =    60.02 MiB\n")

    def test_is_moe_from_gguf_only(self):
        from opt.modelinfo import is_moe
        self.assertTrue(is_moe({"n_expert": 128}))
        self.assertFalse(is_moe({"n_expert": 1}))
        self.assertTrue(is_moe({"n_expert": None, "params": {"routed": 5}}))
        self.assertTrue(is_moe({}, [["blk.3.ffn_down_exps.weight", [1], 0, 0, 4]]))
        self.assertFalse(is_moe({"n_expert": 0, "params": {"routed": 0}}, [["blk.3.ffn_down.weight", [1], 0, 0, 4]]))
        self.assertFalse(is_moe({}))

    def test_parse_buffers(self):
        from opt import loadcheck
        b = loadcheck.parse_buffers(self.LOG)
        self.assertEqual(b[0], ("CPU_Mapped", "model", 265.23))
        self.assertEqual(b[1], ("CUDA0", "KV", 1024.0))
        self.assertEqual([x for x in b if x[1] == "compute"], [("CUDA0", "compute", 184.69), ("CUDA_Host", "compute", 60.02)])
        self.assertEqual(loadcheck.parse_buffers(""), [])
        real = ("0.00.600.000 I layer_inp_dev_alloc: CUDA0 layer input buffer size = 100.00 MiB (5 layers)\n"
                "0.00.610.000 I llama_context:  CUDA_Host  output buffer size =     0.95 MiB\n"
                "0.00.615.922 I load_tensors:   CPU_Mapped model buffer size =   265.23 MiB\n")
        self.assertEqual(loadcheck.parse_buffers(real), [("CUDA0", "layer input", 100.0), ("CUDA_Host", "output", 0.95),
                                                         ("CPU_Mapped", "model", 265.23)])

    def test_bisection_converges_and_is_bounded(self):
        import math
        from opt import loadcheck
        for n_layers, first in ((40, 7), (40, 1), (40, 40), (9, 5), (1, 1), (2, 2)):
            best, probes = loadcheck.bisect_ncmoe(n_layers, lambda n, first=first: n >= first)
            self.assertEqual(best, first, (n_layers, first))
            self.assertLessEqual(len(probes), math.ceil(math.log2(n_layers)) + 1 if n_layers > 1 else 1)
        best, probes = loadcheck.bisect_ncmoe(40, lambda n: False)
        self.assertIsNone(best)
        self.assertLessEqual(len(probes), math.ceil(math.log2(40)) + 1)
        # seeded with the known success at n_layers (= --cpu-moe): it is never probed again
        best, probes = loadcheck.bisect_ncmoe(40, lambda n: n >= 7, known=40)
        self.assertEqual(best, 7)
        self.assertNotIn(40, probes)
        self.assertLessEqual(len(probes), math.ceil(math.log2(40)) + 1)
        self.assertEqual(loadcheck.bisect_ncmoe(40, lambda n: False, known=40), (40, [20, 30, 35, 38, 39]))

    def _run(self, facts, loads_from, cpu_moe_ok=("--no-op-offload",), loader_error_at=None, drafter=None):
        from unittest import mock
        from opt import loadcheck, runtune, quiet, flow
        calls = []

        def fake_run(bin_dir, path, argv, env, prompts, port, logp, n, load_sensitive=False):
            calls.append(list(argv))
            if "-dev" in argv:
                ok = True
            elif "--cpu-moe" in argv:
                ok = bool(cpu_moe_ok) and all(x in argv for x in cpu_moe_ok)
            elif "--n-cpu-moe" in argv:
                ok = int(argv[argv.index("--n-cpu-moe") + 1]) >= loads_from
            else:
                ok = False
            if "--n-cpu-moe" in argv and loader_error_at == int(argv[argv.index("--n-cpu-moe") + 1]):
                return {"results": [], "failure": "exited rc=1", "log_tail": "E llama_model_load: error loading model: bad tensor"}
            if ok:
                return {"results": [{"content": "391", "predicted_n": 3, "draft_n": 4, "draft_accepted": 2}], "failure": None}
            return {"results": [], "failure": "oom", "log_tail": "cudaMalloc failed: out of memory"}

        class S:
            cfg = {"min_ctx": 4096}
            state = {}
            work = "/nonexistent-work"
            ui = None
        lp = {"text": {"messages": [], "n_predict": 4, "expect": "391"}, "draft": {"prompts": [{"id": "a", "messages": []}], "n_predict": 4},
              "image": {"text": "x", "n_predict": 4}}
        t = {"name": "m", "path": "/nonexistent/m.gguf", "facts": facts}
        with mock.patch.object(runtune, "server_run", fake_run), mock.patch.object(quiet, "wait_quiet"), \
                mock.patch.object(flow, "model_extras", return_value=([], [])), mock.patch.object(flow, "chat_template", return_value=""), \
                mock.patch.object(flow, "spec_default_nmax", return_value=4), mock.patch.object(loadcheck, "fit_target_default", return_value=None), \
                mock.patch.object(loadcheck.features, "detect_all", return_value={"drafting": {"drafters": [drafter]}} if drafter else {}), mock.patch.object(loadcheck.probe, "threads_rule", return_value=(4, "")), \
                mock.patch.object(loadcheck.config, "min_ctx", return_value=4096), mock.patch.object(loadcheck, "_acceptance", return_value=None):
            return loadcheck.check_model(S(), t, "/nonexistent/bin", {}, {}, lp, "/nonexistent-out", None, None), calls

    def test_bisection_after_the_first_cpu_moe_success(self):
        r, calls = self._run({"n_expert": 64, "n_main": 40, "n_layer": 41}, 7)
        c = r["checks"][0]
        self.assertTrue(c["ok"])
        how = [a["placement"] for a in c["attempts"]]
        self.assertTrue(how[0].startswith("fit:"))  # no tuned point: planned is absent
        i = next(i for i, h in enumerate(how) if h.startswith("fit at ubatch"))
        self.assertIn("--cpu-moe, --fit off", how[i + 1])
        self.assertIn("--cpu-moe --no-op-offload", how[i + 2])
        self.assertFalse(c["attempts"][i + 1]["ok"])
        self.assertTrue(c["attempts"][i + 2]["ok"])
        fl = c["attempts"][i + 1]["flags"]
        self.assertEqual(fl[fl.index("--fit") + 1], "off")
        # the bisection reuses the successful rung's flags with --n-cpu-moe N instead of --cpu-moe
        for a in c["attempts"][i + 3:]:
            self.assertIn("--no-op-offload", a["flags"])
            self.assertNotIn("--cpu-moe", a["flags"])
        n = [a["n_cpu_moe"] for a in c["attempts"][i + 3:]]
        self.assertLessEqual(len(n), 7)
        self.assertNotIn(40, n)
        self.assertTrue(c["placement"].endswith("N=7"))
        self.assertEqual(c["attempts"][i + 2]["n_cpu_moe"], 40)   # the --cpu-moe success is kept in the record
        self.assertFalse(any("-dev" in x for x in calls))
        d, calls = self._run({"n_expert": 0, "n_main": 40}, 7)
        self.assertEqual(d["checks"][0]["attempts"][-1]["placement"], "everything on the CPU (no GPU offload)")
        self.assertFalse(any(("--cpu-moe" in x or "--n-cpu-moe" in x) for x in calls))

    def test_non_memory_failure_cuts_the_bisection_short(self):
        r, calls = self._run({"n_expert": 64, "n_main": 40}, 7, loader_error_at=10)
        c = r["checks"][0]
        self.assertTrue(c["ok"])
        self.assertTrue(c["bisect_cut_short"])
        self.assertIn("N=10", c["bisect_cut_reason"])
        n = [x[x.index("--n-cpu-moe") + 1] for x in calls if "--n-cpu-moe" in x]
        self.assertEqual(n[-1], "10")  # no probe after the failing one
        self.assertEqual(c["attempts"][-1]["n_cpu_moe"], 10)
        r2, _ = self._run({"n_expert": 64, "n_main": 40}, 7)
        self.assertFalse(r2["checks"][0]["bisect_cut_short"])

    def test_drafter_file_moe_rungs(self):
        with tempfile.TemporaryDirectory() as d:
            dm = os.path.join(d, "d.gguf")
            with open(dm, "wb") as f:
                f.write(b"x" * 1024)
            r, calls = self._run({"n_expert": 64, "n_main": 40}, 7, drafter={"kind": "draft-mtp", "model": dm})
        c = next(x for x in r["checks"] if x["check"] == "drafter")
        how = [a["placement"] for a in c["attempts"]]
        i = next(i for i, h in enumerate(how) if "--cpu-moe" in h)
        self.assertGreater(i, how.index("fit, drafter on the CPU"))  # the existing drafter rungs come first
        self.assertIn("--cpu-moe, --fit off", how[i])
        self.assertIn("drafter on the GPU", how[i])
        self.assertNotIn("-ngld 0", " ".join(c["attempts"][i]["flags"]))
        self.assertTrue(c["ok"])
        self.assertTrue(c["placement"].endswith("N=7"))
        self.assertIn("-ngld", c["attempts"][i]["flags"])

    def test_plain_cpu_moe_success_bisects_without_op_offload_flag(self):
        r, calls = self._run({"n_expert": 64, "n_main": 40}, 7, cpu_moe_ok=("--cpu-moe",))
        c = r["checks"][0]
        self.assertTrue(c["ok"])
        self.assertTrue(c["placement"].endswith("N=7"))
        self.assertFalse(any("--no-op-offload" in x for x in calls))

    def test_no_bisection_and_cpu_only_last_when_cpu_moe_fails(self):
        r, calls = self._run({"n_expert": 64, "n_main": 40}, 7, cpu_moe_ok=())
        c = r["checks"][0]
        self.assertTrue(c["ok"])
        self.assertEqual(c["attempts"][-1]["placement"], "everything on the CPU (no GPU offload)")
        self.assertFalse(any("--n-cpu-moe" in x for x in calls))


class TSplitMoe(unittest.TestCase):
    """Split GGUFs and MoE placement in the models step (no GPU, no network)."""

    def test_merge_shards_keeps_each_shard_header(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.gguf"), os.path.join(d, "b.gguf")
            tiny_gguf(a, n_vocab=300)
            tiny_gguf(b, n_vocab=20)
            ha, hb = gguf.read_local(a), gguf.read_local(b)
            m = gguf.merge_shards([ha, hb])
            self.assertEqual(m["shard_files"], [{"data_start": ha["data_start"], "file_size": ha["file_size"]},
                                                {"data_start": hb["data_start"], "file_size": hb["file_size"]}])
            self.assertNotEqual(ha["data_start"], hb["data_start"])

    def test_sparse_header_file_per_shard(self):
        from opt import memory

        class Src:
            def __init__(self, path):
                self.b = open(path, "rb").read()

            def read_at(self, off, n):
                return self.b[off:off + n]

        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.gguf")
            tiny_gguf(a)
            h = gguf.read_local(a)
            out = os.path.join(d, "sparse", "m-00002-of-00002.gguf")
            memory.sparse_header_file(Src(a), {"data_start": h["data_start"], "file_size": 1 << 30}, out)
            self.assertEqual(os.path.getsize(out), 1 << 30)
            with open(out, "rb") as f:
                self.assertEqual(f.read(h["data_start"]), open(a, "rb").read()[:h["data_start"]])

    def test_split_projection_end_to_end(self):
        """Two synthetic shards served by a local range server: only headers are fetched, one sparse file per shard
        with the real name, and the (fake) llama-fit-params gets the first shard."""
        import http.server
        import threading
        from opt import hf as hfmod

        served, ranges = {}, []

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                b = served.get(self.path.rsplit("/", 1)[-1])
                if b is None:
                    self.send_error(404)
                    return
                a, z = self.headers["Range"].split("=")[1].split("-")
                a, z = int(a), min(int(z), len(b) - 1)
                ranges.append((self.path.rsplit("/", 1)[-1], a, z))
                body = b[a:z + 1]
                self.send_response(206)
                self.send_header("Content-Range", "bytes %d-%d/%d" % (a, z, len(b)))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        with tempfile.TemporaryDirectory() as d:
            names = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
            for nm, nv in zip(names, (300, 20)):
                p = os.path.join(d, "src_" + nm)
                tiny_gguf(p, n_vocab=nv)
                with open(p, "rb") as f:
                    served[nm] = f.read() + b"\2" * (1 << 20)         # weights far beyond the header
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with mock.patch.object(hfmod, "API", "http://127.0.0.1:%d" % srv.server_address[1]):
                    hf = hfmod.HF(os.path.join(d, "hfc"), min_gap_s=0)
                    files = [(nm, len(served[nm]), None) for nm in names]
                    hs = [gguf.read_header(hfmod.RemoteSource(hf, "o/r", nm, "main", sz), {}, chunk=1 << 10)
                          for nm, sz, _ in files]
                    m = gguf.merge_shards(hs)
                    first = memory.sparse_shard_files(hf, "o/r", "main", files, m["shard_files"], os.path.join(d, "sp"))
            finally:
                srv.shutdown()
                srv.server_close()
                th.join()
            self.assertTrue(ranges)
            for nm in names:
                ds = next(x["data_start"] for x, n in zip(m["shard_files"], names) if n == nm)
                mine = [r for r in ranges if r[0] == nm]
                self.assertTrue(mine)
                self.assertTrue(all(z < ds + 1024 for _, a, z in mine), mine)     # no weight bytes (1 MiB of them)
                self.assertTrue(all(z - a < 1 << 20 for _, a, z in mine))
            self.assertEqual(sorted(os.listdir(os.path.join(d, "sp"))), names)
            for nm in names:
                self.assertEqual(os.path.getsize(os.path.join(d, "sp", nm)), len(served[nm]))
            self.assertEqual(first, os.path.join(d, "sp", names[0]))
            os.makedirs(os.path.join(d, "bin"))
            exe = os.path.join(d, "bin", "llama-fit-params")
            with open(exe, "w") as f:
                f.write("#!/bin/sh\necho \"$@\" > '%s'\necho 'CUDA0 100 20 5'\n" % os.path.join(d, "argv.txt"))
            os.chmod(exe, 0o755)
            proj = memory.project(os.path.join(d, "bin"), first, ["-c", "1024"])
            self.assertTrue(proj["ok"])
            with open(os.path.join(d, "argv.txt")) as f:
                argv = f.read().split()
            self.assertEqual(argv[argv.index("-m") + 1], os.path.join(d, "sp", names[0]))
            self.assertNotIn(names[1], argv)

    def test_placement_bytes_moe(self):
        from opt import modelsflow as mf
        t = lambda name, size: [name, [1], 0, 0, size]  # noqa: E731
        h = {"tensors": [t("token_embd.weight", 1000), t("per_layer_token_embd.weight", 5000), t("output.weight", 300),
                         t("blk.0.attn_qkv.weight", 100), t("blk.0.ffn_up_exps.weight", 800),
                         t("blk.1.attn_qkv.weight", 100), t("blk.1.ffn_up_exps.weight", 800),
                         t("blk.2.nextn.eh_proj.weight", 50), t("blk.2.ffn_up_exps.weight", 800)]}
        f = {"n_main": 2, "n_expert": 8, "n_expert_used": 2}
        allg = mf.placement_bytes(h, f, ["-ngl", "999"])
        self.assertEqual((allg["gpu_resident"], allg["cpu_resident"], allg["lookup"]), (2100, 0, 6000))
        self.assertAlmostEqual(allg["gpu_read"], 300 + 200 + 1600 * 0.25)
        cm = mf.placement_bytes(h, f, ["-ngl", "999", "-cmoe"])
        self.assertEqual((cm["gpu_resident"], cm["cpu_resident"], cm["cpu_routed"]), (500, 1600, 1600))
        self.assertAlmostEqual(cm["cpu_read"], 400)
        n1 = mf.placement_bytes(h, f, ["-ngl", "999", "-ncmoe", "1"])
        self.assertEqual((n1["cpu_routed"], n1["gpu_routed"]), (800, 800))
        ot = mf.placement_bytes(h, f, ["-ngl", "999", "-ot", '"blk\\.1\\.ffn_(up|down)_exps=CPU"'])
        self.assertEqual((ot["cpu_routed"], ot["gpu_routed"]), (800, 800))
        self.assertEqual(mf.placement_bytes(h, f, ["-ngl", "1"])["gpu_resident"], 300)

    def test_synthetic_shard(self):
        from opt import synth
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.gguf")
            tiny_gguf(a)
            sh = synth.shard_headers(gguf.read_local(a))[0]
            t0, t1 = sorted(sh["tensors"], key=lambda t: t[3])
            pool = {0: bytes(range(256)) * 4}
            out = os.path.join(d, "s.gguf")
            w = synth.write_synthetic(synth.LocalSource(a), sh, out, {"disk_floor_gib": 0, "phantom_reserve_gib": 0},
                                      pool, holes=[t1[0]])
            with open(out, "rb") as fo, open(a, "rb") as fa:
                data, orig = fo.read(), fa.read()
            self.assertEqual((len(data), w["data_bytes"]), (sh["file_size"], t0[4]))
            self.assertEqual(data[:sh["data_start"]], orig[:sh["data_start"]])
            a0 = sh["data_start"] + t0[3]
            self.assertEqual(data[a0:a0 + t0[4]], (pool[0] * (t0[4] // len(pool[0]) + 1))[:t0[4]])
            a1 = sh["data_start"] + t1[3]
            self.assertEqual(data[a1:a1 + t1[4]], bytes(t1[4]))

    def test_synthetic_float_roles(self):
        from opt import synth
        role = synth.float_role
        self.assertEqual(role("blk.3.ssm_a", 0), "decay")
        self.assertEqual(role("blk.3.ssm_dt.bias", 0), "dt_bias")
        self.assertEqual(role("blk.3.ssm_conv1d.weight", 0), "conv")
        self.assertEqual(role("blk.0.ple_conv1d.weight", 1), "conv")
        self.assertEqual(role("blk.3.ffn_gate_inp.weight", 0), "router")
        self.assertEqual(role("blk.3.ffn_gate_inp_shexp.weight", 0), "small")
        self.assertEqual(role("blk.3.attn_q.bias", 0), "small")
        self.assertEqual(role("blk.3.attn_k_norm.weight", 0), "norm")
        self.assertIsNone(role("blk.3.ffn_gate_inp.weight", 8))      # a quantized router: its type's pool
        self.assertIsNone(role("token_embd.weight", 0))
        self.assertEqual(synth.pool_key("blk.3.ssm_a", 0), (0, "decay"))
        self.assertEqual(synth.pool_key("token_embd.weight", 0), 0)
        # the routers of different layers start at different phases of the router pool
        sh = {"data_start": 0, "tensors": [("blk.0.ffn_gate_inp.weight", [4, 4], 0, 0, 64),
                                           ("blk.1.ffn_gate_inp.weight", [4, 4], 0, 64, 64)]}
        tiles = {(0, "router"): b"x" * synth.POOL}
        segs = synth._segments(sh, b"", tiles, ())
        self.assertEqual([s[2] for s in segs[1:]], ["tile", "tile"])
        self.assertNotEqual(segs[1][4], segs[2][4])
        self.assertTrue(all(s[4] % 4 == 0 for s in segs[1:]))

    def test_route_check_verdict(self):
        from opt import routecheck as rc
        good = ('{"depth": 0, "tokens": 64, "moe_layers": 40, "n_expert": 256, "n_used": 8, "distinct": 160.2, '
                '"distinct_uniform": 223.4, "overlap": 0.08, "overlap_uniform": 0.031, "logit_sd": 0.67, '
                '"prefill_distinct": null, "logits_nonfinite": 0}\nnoise line\n')
        rows = rc.parse(good)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rc.verdict(rows)[0])
        collapsed = dict(rows[0], distinct=8.0, overlap=1.0)
        self.assertFalse(rc.verdict([collapsed])[0])
        self.assertTrue(rc.verdict([collapsed], synthetic=False)[0])                      # a real file routes as it does
        self.assertFalse(rc.verdict([dict(rows[0], logit_sd=None)], synthetic=False)[0])  # ... but must stay finite
        self.assertFalse(rc.verdict([dict(rows[0], logit_sd=None)])[0])
        self.assertFalse(rc.verdict([dict(rows[0], logits_nonfinite=3)])[0])
        dense = {"depth": 0, "tokens": 64, "moe_layers": 0, "distinct": None, "logits_nonfinite": 0}
        self.assertTrue(rc.verdict([dense])[0])
        self.assertFalse(rc.verdict([])[0])
        self.assertEqual(rc.placement(["-ngl", 999, "-ncmoe", 31, "-fa", "on"]), ("999", "31"))
        self.assertEqual(rc.placement(["-ngl", "999", "-ub", "512"]), ("999", "0"))

    def test_sweep_real_file_first(self):
        from opt import sweep
        base = {"repo": "r", "kv": "q8_0", "ctx": 32768, "parallel_long": {}}
        runs = [dict(base, quant="Q3", fill="synthetic (opt.synth)", tg_at_ctx=40.0, quality_proxy=3.5),
                dict(base, quant="Q3", fill="real file", tg_at_ctx=20.0, quality_proxy=3.5),
                dict(base, quant="Q4", fill="synthetic (opt.synth)", tg_at_ctx=19.0, quality_proxy=4.5)]
        b = sweep.best(runs, 0.10)["32768"]
        self.assertEqual((b["fastest"]["quant"], b["fastest"]["fill"]), ("Q3", "real file"))
        self.assertEqual(b["best_quality_within_slack"]["quant"], "Q4")
        with tempfile.TemporaryDirectory() as d:
            sh = [{"file_size": 10, "tensors": [("a", [1], 0, 0, 8)]}, {"file_size": 6, "tensors": [("tbl", [1], 0, 0, 6)]}]
            for n, size in (("m-00001-of-00002.gguf", 10), ("m-00002-of-00002.gguf", 6)):
                with open(os.path.join(d, n), "wb") as fh:
                    fh.write(b"\0" * size)
            files = ["Q/m-00001-of-00002.gguf", "Q/m-00002-of-00002.gguf"]
            paths, why = sweep.local_shards(os.path.join(d, "m-00001-of-00002.gguf"), files, sh)
            self.assertEqual([os.path.basename(p) for p in paths], ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"])
            self.assertTrue(sweep.data_heavy(sh[0], ["tbl"]))
            self.assertFalse(sweep.data_heavy(sh[1], ["tbl"]))
            sh[1]["file_size"] = 7
            self.assertIsNone(sweep.local_shards(os.path.join(d, "m-00001-of-00002.gguf"), files, sh)[0])
            # a header without the listing's sizes: the copy must reach the end of its last tensor
            sh = [{"data_start": 2, "file_size": None, "tensors": [("a", [1], 0, 0, 8)]},
                  {"data_start": 0, "file_size": None, "tensors": [("tbl", [1], 0, 0, 6)]}]
            paths, why = sweep.local_shards(os.path.join(d, "m-00001-of-00002.gguf"), files, sh)
            self.assertIsNotNone(paths, why)
            self.assertEqual([x["file_size"] for x in sh], [10, 6])
            sh = [{"data_start": 4, "file_size": None, "tensors": [("a", [1], 0, 0, 8)]},
                  {"data_start": 0, "file_size": None, "tensors": [("tbl", [1], 0, 0, 6)]}]
            paths, why = sweep.local_shards(os.path.join(d, "m-00001-of-00002.gguf"), files, sh)
            self.assertIsNone(paths)
            self.assertIn("tensors end at byte 12", why)

    def test_sweep_calibration_inputs(self):
        from opt import modelsflow as mf
        rd = {"gpu": 300.0, "cpu": 400.0}
        bw, ram_bw = 280e9, 70e9
        # forward model: GPU part + RAM-resident CPU part + paged share at 2 GB/s
        ec, frac, g = 0.5, 0.2, 2.0
        t = rd["gpu"] * mf.MIB / bw + rd["cpu"] * mf.MIB * (1 - frac) / (ram_bw * ec) + rd["cpu"] * mf.MIB * frac / (g * 1e9)
        self.assertAlmostEqual(mf.paging_rate_from_decode(1 / t, rd, bw, ram_bw, 1.0, ec, frac), g, places=2)
        self.assertIsNone(mf.paging_rate_from_decode(1 / t, rd, bw, ram_bw, 1.0, ec, 0.0))
        self.assertIsNone(mf.paging_rate_from_decode(1000.0, rd, bw, ram_bw, 1.0, ec, frac))   # faster than the rest allows
        t0 = rd["gpu"] * mf.MIB / bw + rd["cpu"] * mf.MIB / (ram_bw * ec)
        self.assertAlmostEqual(mf.e_cpu_from_decode(1 / t0, rd, bw, ram_bw), ec, places=3)
        r = {"kind": "moe-plan", "tg_short": 19.7, "parallel_short": {"1": {"decode_tok_s": 23.0}}}
        self.assertEqual(mf.sweep_decode(r), (23.0, "batched-bench short decode"))
        self.assertEqual(mf.sweep_decode({"tg_short": 19.7}), (19.7, "llama-bench tg"))
        self.assertFalse(mf.sweep_usable(dict(r, fill="synthetic (opt.synth)")))                       # before the check
        self.assertFalse(mf.sweep_usable(dict(r, fill="synthetic (opt.synth)", routing_check={"ok": False})))
        self.assertTrue(mf.sweep_usable(dict(r, fill="synthetic (opt.synth)", routing_check={"ok": True})))
        self.assertTrue(mf.sweep_usable(dict(r, fill="real file", routing_check={"ok": None})))
        self.assertFalse(mf.sweep_usable(dict(r, kind="vram", fill="real file")))

    def test_bench_argv_override_separator(self):
        # llama.cpp's fit prints the CLI form; llama-bench splits test configurations on ',' and overrides on ';'
        from opt import bench
        fit = ["-ngl", "42", "-ot", r"blk\.12\.ffn_down.*=CPU,blk\.13\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"]
        self.assertEqual(bench.bench_argv(fit + ["-p", 512, "-n", "128,256"]),
                         ["-ngl", "42", "-ot", r"blk\.12\.ffn_down.*=CPU;blk\.13\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU",
                          "-p", "512", "-n", "128,256"])
        self.assertEqual(bench.bench_argv(["-ngl", "999", "-ncmoe", "29"]), ["-ngl", "999", "-ncmoe", "29"])

    def test_tune_placement_margin_for_split(self):
        # a split placement is fitted again leaving the measured unaccounted VRAM plus the configured margin free;
        # a whole-GPU placement stays as fitted
        import json
        import types
        from opt import probe
        with tempfile.TemporaryDirectory() as td:
            recs = {}
            for name, arch, un in (("a", "archA", [300, 500]), ("b", "archB", [100]), ("c", "archC", [900])):
                g = os.path.join(td, name + ".gguf")
                tiny_gguf(g, arch=arch)
                rp = os.path.join(td, name + ".json")
                with open(rp, "w") as fh:
                    json.dump({"path": g, "stages": {"A": [{"unaccounted_mib": u} for u in un] + [{"failure": "oom", "unaccounted_mib": 5000}]}}, fh)
                recs[name] = rp
            s = types.SimpleNamespace(state={"runtune": recs, "caps": {"vram_mib": 8000}}, cfg={"vram_margin_frac": 0.02})
            self.assertEqual(flow.unaccounted_vram(s, "archA")[0], 500)                # same architecture: its largest
            self.assertEqual(flow.unaccounted_vram(s, "other")[0], 500)                # else the median of 500/100/900
            self.assertEqual(flow.unaccounted_vram(types.SimpleNamespace(state={}), "x"), (0, "none measured"))
            prof = {"gpus": [{"vendor": "NVIDIA", "measured": {"vram_free_mib_with_context": 7600}}]}
            calls = []

            def fake_fit(bin_dir, path, ctx, margin, extra=()):
                calls.append(margin)
                line = "-c 640 -ngl 42 -ot blk\\.13\\.ffn_up_exps=CPU" if margin < 600 else "-c 640 -ngl 42 -ot blk\\.12\\.ffn_up_exps=CPU"
                return line.split(), {"fitted": line, "rc": 0}
            real = probe.fitted_placement
            probe.fitted_placement = fake_fit
            try:
                ngl, rec = flow.tune_placement(s, "bin", "m.gguf", {"n_layer": 41, "arch": "other"}, prof, 640)
                # margin = 500 (median) + (7600 - 7448) configured; budget_mib = 7600 - 2% = 7448
                self.assertEqual(calls, [0, 500 + 152])
                self.assertEqual(ngl, ["-ngl", "42", "-ot", "blk\\.12\\.ffn_up_exps=CPU"])
                self.assertTrue(rec["split"])
                self.assertEqual(rec["margin_mib"], 652)
                calls.clear()
                probe.fitted_placement = lambda *a, **k: (calls.append(a[3]) or ["-c", "640", "-ngl", "-1"], {"fitted": "-c 640 -ngl -1"})
                ngl, rec = flow.tune_placement(s, "bin", "m.gguf", {"n_layer": 41}, prof, 640)
                self.assertEqual((ngl, calls, rec["split"]), (["-ngl", "-1"], [0], False))
            finally:
                probe.fitted_placement = real
        self.assertTrue(flow.is_split(["-ngl", "30"], 41))
        self.assertFalse(flow.is_split(["-ngl", "42"], 41))
        self.assertTrue(flow.is_split(["-ngl", "999", "-ncmoe", "29"], 41))

    def test_speed_tolerance_auto_without_noise(self):
        # "auto" with no noise measure (a model whose stage A has no repeat spread) fell through to float("auto")
        self.assertEqual(flow.speed_tolerance("auto", None, None), 0.05)
        self.assertEqual(flow.speed_tolerance(None, 0.0, None), 0.05)
        self.assertAlmostEqual(flow.speed_tolerance("auto", 0.01, 0.03), 0.06)
        self.assertEqual(flow.speed_tolerance(0.1, 0.5, 0.5), 0.1)
        self.assertEqual(flow.speed_tolerance("0.08", None, None), 0.08)

    def test_extras_of_a_split_quant_folder(self):
        # <repo>/<quant>/<name>-<quant>-0000N-of-0000M.gguf: the projector and drafter sit at the repo root and in its MTP/
        with tempfile.TemporaryDirectory() as td:
            repo = os.path.join(td, "Model-GGUF")
            for sub in ("Q3_K_XL", "MTP", "IQ4_XS"):
                os.makedirs(os.path.join(repo, sub))
            target = os.path.join(repo, "Q3_K_XL", "Model-Q3_K_XL-00001-of-00002.gguf")
            tiny_gguf(target)
            tiny_gguf(os.path.join(repo, "IQ4_XS", "Model-IQ4_XS-00001-of-00002.gguf"))     # another quant: not a drafter
            tiny_gguf(os.path.join(repo, "mmproj-F16.gguf"), arch="clip")
            tiny_gguf(os.path.join(repo, "MTP", "draft.gguf"), arch="draftarch")
            tiny_gguf(os.path.join(td, "stray-mmproj.gguf"), arch="clip")                   # outside the repo
            facts = {"arch": "testarch"}
            proj, draft = flow.model_extras(target, facts)
            self.assertEqual([p["name"] for p in proj], ["mmproj-F16.gguf"])
            self.assertEqual([d["name"] for d in draft], ["draft.gguf"])
            # a single-file model keeps the old rule: nothing from the folder above
            single = os.path.join(td, "Other-Q4", "Other-Q4.gguf")
            os.makedirs(os.path.dirname(single))
            tiny_gguf(single)
            self.assertEqual(flow.model_extras(single, facts), ([], []))

    def test_depth_speed_never_extrapolated_upward(self):
        # a split model's shallow reading can be the slower one (noise, first-touch page faults): the deeper measured
        # value stands at a computed longer context instead of a rising line (it gave 57.5 tok/s from 26.2 and 33.8)
        class S:
            cfg = {"bench_prompt": 512, "merge_speed_frac": "auto", "merge_ctx_frac": 0.1}
            state = {}

        def rec(tg0, tg1):
            return {"model": "m", "threads": 8, "placement": {"args": ["-ngl", "42"]}, "features": {},
                    "stages": {"A": [{"tg": tg0, "pp": 200}],
                               "C": [{"point": {"ub": 256, "kv": "q4_0", "env": {}, "pp": 200, "tg": tg0, "vram_peak_mib": 7000},
                                      "slope_mib_per_token": 0.007,
                                      "verified": {"ctx": 18560, "computed_ctx": 74752, "tg": tg1, "pp": 300, "vram_peak_mib": 7100}}]}}
        orig = flow.probe.bench_default
        flow.probe.bench_default = lambda b, f: "f16"
        try:
            up = flow.build_configs(S(), "m", rec(26.15, 33.78), 4.2)[0]
            down = flow.build_configs(S(), "m", rec(34.0, 30.0), 4.2)[0]
        finally:
            flow.probe.bench_default = orig
        c = max(up, key=lambda x: x["ctx"])
        self.assertEqual((c["ctx"], c["decode_tps_at_ctx"]), (74752, 33.78))
        self.assertIn("not extrapolated", c["speed_kind"])
        c = max(down, key=lambda x: x["ctx"])
        self.assertLess(c["decode_tps_at_ctx"], 30.0)                                  # a falling line is extrapolated
        self.assertIn("extrapolated linearly", c["speed_kind"])

    def test_server_oom_text(self):
        from opt import bench
        self.assertTrue(bench.is_oom_text("CUDA error: the resource allocation failed\n current device: 0, in function cublas_handle"))
        self.assertTrue(bench.is_oom_text("allocating 979.55 MiB on device 0: cudaMalloc failed: out of memory"))
        self.assertFalse(bench.is_oom_text("CUDA error: an illegal memory access was encountered"))
        self.assertTrue(flow._oom({"failure": "server exited", "log_tail": "the resource allocation failed"}))

    def test_server_crash_on_first_request_is_classified(self):
        # the server passes /health, the first request fails and the process outlives it (crash handler): the run
        # waits for the exit and reads the log end, so out of memory and asserts are told apart
        from opt import bench, runtune, store

        def make(tail):
            class FakeServer:
                def __init__(self, *a, **k):
                    self.vs, self.dead = None, False

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def ready(self):
                    return True

                def alive(self):
                    return not self.dead

                def wait_exit(self, timeout=30):
                    self.dead = True
                    return True

                def log_tail(self, n=4000):
                    return tail
            return FakeServer

        def boom(*a, **k):
            raise OSError("Remote end closed connection without response")
        saved = (bench.Server, runtune._chat, store.enabled)
        runtune._chat, store.enabled = boom, (lambda: False)
        try:
            cases = (("x\n.../ggml-backend.cpp:346: GGML_ASSERT(buffer) failed\nptrace", "assert: ggml-backend.cpp:346: GGML_ASSERT(buffer) failed"),
                     ("CUDA error: the resource allocation failed\n in function cublas_handle", "oom"),
                     ("nothing useful", "server exited"))
            for tail, want in cases:
                bench.Server = make(tail)
                r = runtune.server_run("bin", "m.gguf", [], {}, [{"id": "a", "messages": []}, {"id": "b", "messages": []}],
                                       18089, os.devnull, 8, reuse=False)
                self.assertEqual(r["failure"], want)
                self.assertEqual(len(r["results"]), 1)                                 # stopped once the server died
        finally:
            bench.Server, runtune._chat, store.enabled = saved

    def test_drafters_sharing_a_kind_get_their_own_keys(self):
        # a model's own MTP layer and an MTP sidecar file: one key each (they overwrote each other's record and log)
        ds = [{"kind": "draft-mtp"}, {"kind": "draft-mtp", "model": "/m/MTP/mtp-Model-Q4_K.gguf"}, {"kind": "draft-dflash", "model": "/m/d.gguf"}]
        ids = [flow.drafter_id(d, ds) for d in ds]
        self.assertEqual(ids, ["draft-mtp", "draft-mtp@mtp-model-q4-k", "draft-dflash"])
        feats = {"drafting": {"drafters": ds}}
        self.assertEqual(flow.drafter_for_key("draft-mtp@mtp-model-q4-k:n3", feats), ("draft-mtp", "3", ds[1]))
        self.assertEqual(flow.drafter_for_key("draft-mtp:n1", feats), ("draft-mtp", "1", ds[0]))
        self.assertEqual(flow.drafter_for_key("draft-dflash:n2", feats)[2], ds[2])

    def test_split_model_drafter_gets_its_own_placement(self):
        # a drafter that runs out of VRAM next to a split model at every point is measured on a placement fitted with
        # its room free; its gain counts against the normal no-draft run and its preset carries that placement
        import types
        from opt import runtune
        base = ["-ngl", "42", "-ot", "blk\\.12\\.ffn_up_exps=CPU"]
        moved = ["-ngl", "42", "-ot", "blk\\.10\\.ffn_up_exps=CPU"]
        with tempfile.TemporaryDirectory() as td:
            side = os.path.join(td, "mtp-Model-Q4_K.gguf")
            with open(side, "wb") as fh:
                fh.write(b"\0" * (3 * 2 ** 20))
            feats = {"drafting": {"values": ["off", "on"], "drafters": [{"kind": "draft-mtp", "model": side}]}}
            pt = {"ub": 256, "kv": "f16", "env": {}, "tg": 30.0, "pp": 200, "vram_peak_mib": 7000}
            rec = {"placement": {"args": base, "fit": {"split": True, "margin_mib": 656}},
                   "stages": {"A": [pt], "C": [{"point": pt, "verified": {"ctx": 131072}}]}}
            runs, margins = [], []

            def fake_run(bin_dir, model, args, env, prompts, port, logp, n_predict, **kw):
                runs.append(os.path.basename(logp))
                if "--spec-type" in args and list(args[:4]) == base:
                    return {"results": [], "failure": "oom", "log_tail": "cudaMalloc failed: out of memory"}
                tps, dn = (40.0, 10) if "--spec-type" in args else ((30.0, 0) if list(args[:4]) == base else (27.0, 0))
                return {"results": [{"id": "x", "predicted_n": 100, "predicted_tps": tps, "draft_n": dn, "draft_accepted": dn // 2}],
                        "vram_peak_mib": 7100}

            def fake_fit(s_, bin_dir, path, facts, prof, fit_ctx, margin=None):
                margins.append(margin[0])
                return moved, {"split": True, "margin_mib": margin[0], "margin_source": margin[1]}
            saved = (runtune.server_run, runtune.tokens_agreement, flow.tune_placement, flow.quiet.wait_quiet)
            runtune.server_run, runtune.tokens_agreement, flow.tune_placement = fake_run, (lambda *a: 1.0), fake_fit
            flow.quiet.wait_quiet = lambda *a, **k: None
            try:
                s = types.SimpleNamespace(cfg={"min_ctx": 16384, "draft_n_max": [1, 2], "draft_fit_points": 2, "probe_seed": 1,
                                               "bench_prompt": 512, "bench_gen": 128}, ui=None, work=td, profile=lambda: {})
                t = {"name": "m", "path": "/m/model.gguf", "facts": {"n_layer": 41}}
                out = flow.server_stages(s, t, rec, feats, [], feats["drafting"]["drafters"], "bin", 8, base, ("D",))
            finally:
                runtune.server_run, runtune.tokens_agreement, flow.tune_placement, flow.quiet.wait_quiet = saved
            D = out["D"]
            self.assertEqual(margins, [656 + 3])                                         # its file's MiB on top of the margin
            self.assertEqual(D["draft-mtp:n1"]["placement"]["args"], moved)
            self.assertEqual(D["draft-mtp:n1"]["ref"], "no-draft")                       # gain against the normal placement
            self.assertEqual(D["draft-mtp:n1"]["ref_same_placement"], "no-draft@ub256_f16_m659")
            self.assertEqual(D["no-draft@ub256_f16_m659"]["summary"]["decode_tps"], 27.0)
            key, extra, pk = flow.best_drafter(D, feats)
            self.assertEqual((key, flow.drafter_placement(D, key)), ("draft-mtp:n1", moved))
            rec2 = dict(rec, model="m", threads=8, features=feats, server={"D": D},
                        stages={"A": [pt], "C": [{"point": pt, "slope_mib_per_token": 0.02,
                                                  "verified": {"ctx": 32768, "tg": 29.0, "pp": 200, "vram_peak_mib": 7100}}]})
            orig = flow.probe.bench_default
            flow.probe.bench_default = lambda b, f: "f16"
            try:
                kept = flow.build_configs(types.SimpleNamespace(cfg={"bench_prompt": 512, "merge_speed_frac": "auto"}, state={}), "m", rec2, 4.2)[0]
            finally:
                flow.probe.bench_default = orig
            dc = next(c for c in kept if c["drafting"] == "on")
            self.assertAlmostEqual(dc["draft"]["gain"], 40.0 / 30.0, places=3)
            ini = flow.render_ini([dc], {"m": rec2}, {"m": "/m/model.gguf"}, True, "test")
            self.assertIn("override-tensor = blk\\.10\\.ffn_up_exps=CPU", ini)
            self.assertIn("659 MiB left free for the drafter", ini)
            self.assertIn("model-draft = " + side, ini)

    def test_compute_perf_parse(self):
        from opt import compute
        line = ("  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=1,k=2048,m_v=0,ids_offset=0,skip=0,"
                "scale_gran=0,scale_view=0):             10494 runs -    96.67 us/run -  25.17 MFLOP/run - "
                "\x1b[1;34m260.33 GFLOPS\x1b[0m")
        r = compute.parse(line)[0]
        self.assertEqual((r["op"], r["params"]["n_used"], r["us"]), ("MUL_MAT_ID", "8", 96.67))
        self.assertAlmostEqual(r["flops"] / 1e9, 260.33)
        self.assertAlmostEqual(compute.weight_bytes(r), 8 * 768 * 2048 * 4.5 / 8)

    def test_tree_pagination_link(self):
        from opt.hf import API, HF
        nxt = API + "/api/models/o/r/tree/main?expand=true&recursive=true&limit=50&cursor=abc"
        self.assertEqual(HF._next_link({"Link": '<%s>; rel="next"' % nxt}), nxt)
        self.assertIsNone(HF._next_link({"Link": '<https://example.com/x>; rel="next"'}))
        self.assertIsNone(HF._next_link({}))


class TLevelZeroConstants(unittest.TestCase):
    """The stype values of device_probe.py against the installed Level Zero header (skipped when it is absent)."""
    HEADERS = ("/usr/include/level_zero/ze_api.h", "/usr/local/include/level_zero/ze_api.h")

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hwdetect"))
        import device_probe
        cls.dp = device_probe

    def header_values(self):
        import re
        for h in self.HEADERS:
            if os.path.exists(h):
                with open(h, encoding="utf-8", errors="replace") as fh:
                    return dict((m.group(1), int(m.group(2), 16)) for m in
                                re.finditer(r"^\s*(ZE_STRUCTURE_TYPE_\w+)\s*=\s*(0x[0-9a-fA-F]+)", fh.read(), re.M))
        return None

    def test_pinned_values(self):
        want = {"DRIVER_PROPERTIES": 0x1, "DEVICE_PROPERTIES": 0x3, "DEVICE_COMPUTE_PROPERTIES": 0x4, "DEVICE_MODULE_PROPERTIES": 0x5,
                "DEVICE_MEMORY_PROPERTIES": 0x7, "DEVICE_MEMORY_ACCESS_PROPERTIES": 0x8, "DEVICE_EXTERNAL_MEMORY_PROPERTIES": 0xc,
                "CONTEXT_DESC": 0xd, "DEVICE_MEM_ALLOC_DESC": 0x15, "HOST_MEM_ALLOC_DESC": 0x16, "PCI_EXT_PROPERTIES": 0x10008}
        for k, v in want.items():
            self.assertEqual(getattr(self.dp, "ZE_STRUCTURE_TYPE_" + k), v, k)

    def test_all_stypes_match_installed_header(self):
        hv = self.header_values()
        if hv is None:
            self.skipTest("no Level Zero header installed")
        names = [n for n in dir(self.dp) if n.startswith("ZE_STRUCTURE_TYPE_") and n != "ZE_STRUCTURE_TYPE_INTEL_DEVICE_MODULE_DP_EXP_PROPERTIES"]
        self.assertGreaterEqual(len(names), 11)
        for n in names:
            self.assertIn(n, hv, n)
            self.assertEqual(getattr(self.dp, n), hv[n], n)

    def test_parses_a_fake_memory_properties_struct(self):
        raw = struct.pack("<i4xQIII4xQ", 0x7, 0, 0, 4800, 64, 30 * 2 ** 30) + b"DDR".ljust(256, b"\0")
        m = self.dp.ZeDeviceMemoryProperties.from_buffer_copy(raw)
        self.assertEqual((m.stype, m.maxClockRate, m.maxBusWidth, m.totalSize, m.name), (0x7, 4800, 64, 30 * 2 ** 30, b"DDR"))

    def test_parses_a_fake_pci_struct(self):
        raw = struct.pack("<i4xQIIIIiiq", 0x10008, 0, 0, 2, 0, 0, 4, 8, 16 * 10 ** 9)
        p = self.dp.ZeDevicePciExtProperties.from_buffer_copy(raw)
        self.assertEqual((p.stype, p.bus, p.genVersion, p.width, p.maxBandwidth), (0x10008, 2, 4, 8, 16 * 10 ** 9))


class TCheckExtOff(unittest.TestCase):
    """check_ext_off.py on a fake git repo: a copy of the script with its registry and allow-list, a two-file tree
    (C++ plus a header, and a CUDA file where g++ is present), and a build dir with compile_commands.json. The real
    script runs as a subprocess. No GPU, no CUDA toolkit headers (--nvcc-include is an empty folder)."""

    SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_ext_off.py")
    GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@invalid", "-c", "commit.gpgsign=false"]

    def fake_repo(self, files, entries=None, write_commands=True):
        """Commit `files` (relpath -> text) as the base revision; returns (root, build dir). The build dir holds a
        CMakeCache.txt with a 120a arch and, if write_commands, compile_commands.json (default: one entry per .cpp)."""
        root = os.path.realpath(tempfile.mkdtemp(prefix="ext_off_repo_"))
        self.addCleanup(shutil.rmtree, root, True)
        build = os.path.realpath(tempfile.mkdtemp(prefix="ext_off_build_"))
        self.addCleanup(shutil.rmtree, build, True)
        tests = os.path.join(root, "tools", "optimizer", "tests")
        os.makedirs(tests)
        shutil.copy(self.SCRIPT, tests)
        self.write(root, "tools/optimizer/tests/ext_options.txt", "FAKE_EXT_X\n")
        self.write(root, "tools/optimizer/tests/ext_unconditional.txt", "# test allow-list\n")
        for rel, text in files.items():
            self.write(root, rel, text)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        subprocess.run(self.GIT + ["commit", "-q", "-m", "base"], cwd=root, check=True)
        self.write(build, "CMakeCache.txt", "CMAKE_CUDA_ARCHITECTURES:STRING=120a-real\n")
        if write_commands:
            if entries is None:
                entries = [{"directory": root, "command": "g++ -std=c++17 -c %s" % rel, "file": rel}
                           for rel in files if rel.endswith(".cpp")]
            self.write(build, "compile_commands.json", json.dumps(entries))
        return root, build

    @staticmethod
    def write(root, rel, text):
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)

    def invoke(self, root, build, *extra, scratch=True, option=True, base="HEAD"):
        """Run the script in root; returns (rc, stdout + stderr). Leave scratch/option out to test usage errors."""
        empty = tempfile.mkdtemp(prefix="ext_off_nvcc_")
        self.addCleanup(shutil.rmtree, empty, True)
        argv = [sys.executable, "-I", os.path.join(root, "tools", "optimizer", "tests", "check_ext_off.py"),
                "--base", base, "--build-dir", build, "--cxx", "g++", "--cc", "gcc", "--nvcc-include", empty]
        if option:
            argv += ["--option", "FAKE_EXT_X"]
        if scratch:
            argv += ["--scratch", os.path.join(build, "scratch")]
        p = subprocess.run(argv + list(extra), cwd=root, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    BASE_CPP = ("int base_fn(void) { return 2; }\n"
                "#ifdef FAKE_EXT_X\n"
                "int ext_fn(void) { return 1; }\n"
                "#endif\n")
    BASE_H = ("#ifndef FAKE_H\n#define FAKE_H\n"
              "static inline int h_fn(void) { return 5; }\n"
              "#ifdef FAKE_EXT_X\n"
              "static inline int h_ext(void) { return 6; }\n"
              "#endif\n#endif\n")

    def test_guarded_change_is_identical(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP, "h.h": self.BASE_H})
        self.write(root, "a.cpp", self.BASE_CPP.replace("return 1", "return 3"))
        self.write(root, "h.h", self.BASE_H.replace("return 6", "return 60"))
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"(?m)^a\.cpp\s+identical with the switch OFF")
        self.assertRegex(out, r"(?m)^h\.h\s+identical with the switch OFF")
        self.assertIn("0 differ", out)

    def test_unguarded_leak_in_cpp_differs(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        self.write(root, "a.cpp", self.BASE_CPP.replace("return 2", "return 4"))
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^a\.cpp\s+DIFFERS \(host pass\)")
        self.assertIn("first difference", out)

    def test_unguarded_leak_in_header_differs(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP, "h.h": self.BASE_H})
        self.write(root, "h.h", self.BASE_H.replace("return 5", "return 50"))
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^h\.h\s+DIFFERS")

    def test_new_non_empty_file_differs(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        self.write(root, "n.cpp", "// FAKE_EXT_X\nint new_fn(void) { return 7; }\n")
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^n\.cpp\s+new file: DIFFERS \(NOT EMPTY")

    def test_new_guarded_file_compiles_to_nothing(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        self.write(root, "n.cpp", "#ifdef FAKE_EXT_X\nint new_fn(void) { return 7; }\n#endif\n")
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"(?m)^n\.cpp\s+new file: compiles to nothing")

    def test_unpreprocessable_file_differs(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        self.write(root, "bad.cpp", "// FAKE_EXT_X\n#include \"no_such_header_ext_off.h\"\n")
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^bad\.cpp\s+DIFFERS \(cannot be preprocessed")

    def test_cuda_guarded_identical_and_leak_differs(self):
        if shutil.which("g++") is None:
            self.skipTest("no g++ on this machine")
        base = "#ifdef FAKE_EXT_X\nint ext_k(void) { return 1; }\n#endif\nint base_k(void) { return 2; }\n"
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP, "k.cu": base})
        self.write(root, "k.cu", base.replace("return 1", "return 3"))
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"(?m)^k\.cu\s+identical with the switch OFF")
        self.assertIn("CUDA device passes: __CUDA_ARCH__=1200", out)
        self.write(root, "k.cu", base.replace("return 2", "return 9"))
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^k\.cu\s+DIFFERS \(host pass\)")

    def test_rerun_with_the_same_scratch(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        self.write(root, "a.cpp", self.BASE_CPP.replace("return 1", "return 3"))
        for _ in range(2):
            rc, out = self.invoke(root, build)
            self.assertEqual(rc, 0, out)

    def test_foreign_build_is_refused(self):
        entries = [{"directory": "/nonexistent/other-tree", "command": "g++ -std=c++17 -c a.cpp", "file": "a.cpp"}]
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP}, entries=entries)
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 2, out)
        self.assertIn("names another source tree", out)
        rc, out = self.invoke(root, build, "--allow-foreign-build")
        self.assertEqual(rc, 0, out)
        self.assertIn("[fixed include dirs]", out)

    def test_missing_compile_commands_is_refused(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP}, write_commands=False)
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 2, out)
        self.assertIn("compile_commands.json is missing", out)

    def test_build_defining_the_option_is_refused(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP}, write_commands=False)
        entries = [{"directory": root, "command": "g++ -std=c++17 -DFAKE_EXT_X=1 -c a.cpp", "file": "a.cpp"}]
        self.write(build, "compile_commands.json", json.dumps(entries))
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 2, out)
        self.assertIn("defines FAKE_EXT_X", out)

    def test_usage_errors_exit_2(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        rc, out = self.invoke(root, build, scratch=False)
        self.assertEqual(rc, 2, out)
        self.assertIn("--scratch", out)
        rc, out = self.invoke(root, build, "--option", "bad name")
        self.assertEqual(rc, 2, out)
        self.assertIn("not an option name", out)
        rc, out = self.invoke(root, build, "--options", os.path.join(build, "no-such-registry"))
        self.assertEqual(rc, 2, out)
        self.assertIn("cannot read the option registry", out)
        empty = os.path.join(build, "empty-registry")
        self.write(build, "empty-registry", "# nothing\n")
        rc, out = self.invoke(root, build, "--options", empty, option=False)
        self.assertEqual(rc, 2, out)
        self.assertIn("no ext options", out)
        rc, out = self.invoke(root, build, base="no-such-revision")
        self.assertEqual(rc, 2, out)
        self.assertIn("unknown base revision", out)

    def test_unconditional_change_needs_the_allow_list(self):
        # b.cpp mentions no option and changes unconditionally; a.cpp loses its guard entirely (S5)
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP, "b.cpp": "int b_fn(void) { return 1; }\n"})
        self.write(root, "b.cpp", "int b_fn(void) { return 9; }\n")
        self.write(root, "a.cpp", "int base_fn(void) { return 2; }\n")
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^b\.cpp\s+UNCHECKED")
        self.assertRegex(out, r"(?m)^a\.cpp\s+UNCHECKED")
        self.assertIn("2 UNCHECKED", out)
        allow = os.path.join(root, "tools", "optimizer", "tests", "ext_unconditional.txt")
        with open(allow, "w", encoding="utf-8") as fh:
            fh.write("b.cpp  # test: an unconditional change on purpose\n")
        rc, out = self.invoke(root, build)
        self.assertRegex(out, r"(?m)^b\.cpp\s+unconditional change since HEAD, allow-listed: test")
        self.assertRegex(out, r"(?m)^a\.cpp\s+UNCHECKED")
        self.assertEqual(rc, 1, out)

    SYCL_REL = "ggml/src/ggml-sycl/s.cpp"
    SYCL_TEXT = "#ifdef FAKE_EXT_X\nint s_fn(void) { return 1; }\n#endif\n"

    def test_sycl_file_needs_sycl_pass_logs(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        self.write(root, self.SYCL_REL, self.SYCL_TEXT)
        rc, out = self.invoke(root, build)           # no logs: not preprocessed by this compiler
        self.assertEqual(rc, 1, out)
        self.assertIn("NEEDS SYCL PASS", out)
        logs = []
        for n in ("host", "device"):                 # the SYCL passes (g++ stands in for icpx)
            rc, out = self.invoke(root, build, "--sycl-pass")
            self.assertEqual(rc, 0, out)
            self.assertRegex(out, r"(?m)^#RESULT ggml/src/ggml-sycl/s\.cpp ok [0-9a-f]{40}$")
            logs.append(os.path.join(build, "sycl_%s.log" % n))
            self.write(build, "sycl_%s.log" % n, out)
        rc, out = self.invoke(root, build, "--sycl-log", logs[0])      # one pass is not enough
        self.assertEqual(rc, 1, out)
        self.assertIn("at least two", out)
        rc, out = self.invoke(root, build, "--sycl-log", logs[0], "--sycl-log", logs[1])
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"(?m)^ggml/src/ggml-sycl/s\.cpp\s+identical/new-and-empty with the switch OFF in 2 SYCL")
        self.write(root, self.SYCL_REL, self.SYCL_TEXT + "// edited after the pass\n")   # the file moved on
        rc, out = self.invoke(root, build, "--sycl-log", logs[0], "--sycl-log", logs[1])
        self.assertEqual(rc, 1, out)
        self.assertIn("file changed since", out)

    def test_sycl_log_of_another_base_or_with_differences_is_refused(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        self.write(root, self.SYCL_REL, self.SYCL_TEXT)
        rc, out = self.invoke(root, build, "--sycl-pass")
        self.assertEqual(rc, 0, out)
        good = out
        self.write(build, "other.log", good.replace("#BASE ", "#BASE 0000"))
        self.write(build, "differ.log", good.replace("s.cpp ok", "s.cpp differ"))
        for name, msg in (("other.log", "other base"), ("differ.log", "file not covered")):
            lp = os.path.join(build, name)
            rc, out = self.invoke(root, build, "--sycl-log", lp, "--sycl-log", lp)
            self.assertEqual(rc, 1, out)
            self.assertIn(msg, out)
        self.write(build, "junk.log", "nothing\n")
        rc, out = self.invoke(root, build, "--sycl-log", os.path.join(build, "junk.log"))
        self.assertEqual(rc, 2, out)

    def test_allow_listed_file_that_gains_an_option_is_compared_with_its_pre_option_text(self):
        root, build = self.fake_repo({"c.cpp": "int c_fn(void) { return 1; }\n"})
        base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        allow = os.path.join(root, "tools", "optimizer", "tests", "ext_unconditional.txt")
        with open(allow, "w", encoding="utf-8") as fh:
            fh.write("c.cpp  # test: an allowed unconditional change\n")
        self.write(root, "c.cpp", "int c_fn(void) { return 2; }\n")                  # allowed change
        subprocess.run(self.GIT + ["commit", "-q", "-am", "allowed change"], cwd=root, check=True)
        pre = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        guarded = "int c_fn(void) { return 2; }\n#ifdef FAKE_EXT_X\nint c_ext(void) { return 3; }\n#endif\n"
        self.write(root, "c.cpp", guarded)                                            # now mentions the option
        subprocess.run(self.GIT + ["commit", "-q", "-am", "add the option"], cwd=root, check=True)
        rc, out = self.invoke(root, build, base=base)
        self.assertEqual(rc, 0, out)
        self.assertIn("pre-option text (commit %s)" % pre[:9], out)
        self.assertRegex(out, r"(?m)^c\.cpp\s+identical with the switch OFF")
        self.write(root, "c.cpp", guarded.replace("return 2", "return 5"))            # an unguarded leak
        rc, out = self.invoke(root, build, base=base)
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"(?m)^c\.cpp\s+DIFFERS")

    def test_allow_list_entry_needs_a_reason(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        allow = os.path.join(root, "tools", "optimizer", "tests", "ext_unconditional.txt")
        with open(allow, "w", encoding="utf-8") as fh:
            fh.write("b.cpp\n")
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 2, out)
        self.assertIn("a reason is required", out)

    def test_stale_allow_list_entry_is_reported(self):
        root, build = self.fake_repo({"a.cpp": self.BASE_CPP})
        allow = os.path.join(root, "tools", "optimizer", "tests", "ext_unconditional.txt")
        with open(allow, "w", encoding="utf-8") as fh:
            fh.write("gone.cpp  # listed but not changed\n")
        rc, out = self.invoke(root, build)
        self.assertEqual(rc, 0, out)
        self.assertIn("gone.cpp", out)
        self.assertIn("stale", out)


class TRunGate(unittest.TestCase):
    """run_gate.py with subprocess.Popen replaced by a fake: every verdict comes from canned output and result files."""

    def setUp(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import run_gate
        self.rg = run_gate
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="run_gate_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for d in ("on/bin", "off", "work"):
            os.makedirs(os.path.join(self.tmp, d))
        tbo = os.path.join(self.tmp, "on", "bin", "test-backend-ops")
        with open(tbo, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(tbo, 0o755)
        self.work = os.path.join(self.tmp, "work")
        self.targets = os.path.join(self.tmp, "t.args")
        self.set_targets("--target a=/m/a.gguf --target 'b=/m/b c.gguf'\n")
        self.out = os.path.join(self.tmp, "gate.json")
        self.calls = []
        self.hook = {"models": {"a": dict(ready=True, request_tps=1.0, fingerprints_equal=True, picked_right_entry=True,
                                          matched="e", expected="e")}}
        self.load = {"a": {"checks": [{"check": "load", "ok": True}]}}

    def set_targets(self, text):
        with open(self.targets, "w") as f:
            f.write(text)

    def fake(self, bad=None, raises=None, outputs=None):
        outputs = outputs or {}
        test = self

        class P:
            pid = 99999999

            def __init__(self, argv, **kw):
                test.calls.append(argv)
                joined = " ".join(argv)
                if raises and raises in joined:
                    raise OSError("boom")
                ok = not (bad and bad in joined)
                self.returncode, self.out = self.canned(argv, joined, ok)

            def canned(self, argv, joined, ok):
                for k, v in outputs.items():
                    if k in joined:
                        return 0, v
                if "test_optimizer.py" in joined:
                    return (0 if ok else 1), "Ran 61 tests in 1s\n\n" + ("OK" if ok else "FAILED (failures=1)")
                if "lint.sh" in joined:
                    return (0 if ok else 1), "lint: all steps passed\n" if ok else "lint: failed: flake8\n"
                if "test-backend-ops" in joined:
                    n = "10/10" if ok else "9/10"
                    return (0 if ok else 1), "\x1b[1;32mOK\x1b[0m\n  %s tests passed\n  Backend CUDA0: \x1b[1;32mOK\x1b[0m\n" % n
                if "hook-test" in joined:
                    with open(os.path.join(test.work, "hook_test.json"), "w") as f:
                        json.dump(test.hook, f)
                if "check-load" in joined:
                    tag = argv[argv.index("--tag") + 1]
                    with open(os.path.join(test.work, "load_check.json"), "w") as f:
                        json.dump({"models": {k + "@" + tag: v for k, v in test.load.items()}}, f)
                if "check_ext_off" in joined:
                    return 0 if ok else 2, "checked 8 files for 1 options\n" if ok else "refused: bad build\n"
                return 0, "done\n"

            def communicate(self, timeout=None):
                return self.out, None

            def wait(self, timeout=None):
                return self.returncode

        return P

    def run_gate(self, config=None, ignore_load=None, **kw):
        from unittest import mock
        args = self.rg.argparse.Namespace(on=os.path.join(self.tmp, "on"), off=os.path.join(self.tmp, "off"), base="B",
                                          ops="RMS_NORM,MUL", targets_args=self.targets, out=self.out, skip_build=False,
                                          work_dir=self.work, timeout=5)
        if config is not None:
            args.config = config
        if ignore_load is not None:
            args.ignore_load = ignore_load
        with mock.patch("subprocess.Popen", self.fake(**kw)), mock.patch("os.killpg"):
            return self.rg.run_gate(args)

    def check(self, res, name):
        return [c for c in res["checks"] if c["name"] == name][0]

    def test_all_pass(self):
        res = self.run_gate()
        self.assertTrue(res["all_ok"], res)
        names = [c["name"] for c in res["checks"]]
        self.assertEqual(names, ["unit tests", "ext-off check", "lint", "test-backend-ops RMS_NORM",
                                 "test-backend-ops MUL", "optimize.py hook-test", "optimize.py check-load"])
        with open(self.out) as f:
            on_disk = json.load(f)
        self.assertEqual(on_disk["base"], "B")
        self.assertTrue(all(os.path.exists(c["log"]) and c["ok"] for c in on_disk["checks"]))
        hook = [c for c in self.calls if "hook-test" in c][0]
        self.assertIn("b=/m/b c.gguf", hook)

    def optimize_calls(self):
        return [c for c in self.calls if "optimize.py" in " ".join(c)]

    def test_default_has_no_config_or_ignore_load(self):
        res = self.run_gate()
        for c in self.optimize_calls():
            self.assertNotIn("--config", c)
            self.assertNotIn("--ignore-load", c)
        self.assertNotIn("config", res)
        self.assertNotIn("ignore_load", res)
        self.assertTrue(all("ignore_load" not in c for c in res["checks"]))

    def test_config_is_passed_to_every_optimize_call(self):
        cfg = os.path.join(self.tmp, "cfg.json")
        res = self.run_gate(config=cfg)
        calls = self.optimize_calls()
        self.assertEqual(len(calls), 2)
        for c in calls:
            self.assertEqual(c[c.index("--config") + 1], cfg)
            # a global option: before the subcommand
            self.assertLess(c.index("--config"), min(c.index(s) for s in ("hook-test", "check-load") if s in c))
            self.assertNotIn("--ignore-load", c)
        self.assertEqual(res["config"], cfg)
        with open(self.out) as f:
            self.assertEqual(json.load(f)["config"], cfg)

    def test_ignore_load_is_passed_and_recorded(self):
        res = self.run_gate(ignore_load=True)
        calls = self.optimize_calls()
        self.assertEqual(len(calls), 2)
        for c in calls:
            self.assertIn("--ignore-load", c)
            self.assertLess(c.index("--ignore-load"), min(c.index(s) for s in ("hook-test", "check-load") if s in c))
        self.assertTrue(res["ignore_load"])
        with open(self.out) as f:
            on_disk = json.load(f)
        self.assertTrue(on_disk["ignore_load"])
        tagged = sorted(c["name"] for c in on_disk["checks"] if c.get("ignore_load"))
        self.assertEqual(tagged, ["optimize.py check-load", "optimize.py hook-test"])

    def test_ignore_load_tags_the_steps_even_without_targets(self):
        self.set_targets("--no-target\n")
        res = self.run_gate(ignore_load=True)
        self.assertTrue(self.check(res, "optimize.py hook-test")["ignore_load"])
        self.assertEqual(self.optimize_calls(), [])

    def test_failing_op_flips_all_ok(self):
        res = self.run_gate(bad="-o MUL")
        self.assertFalse(res["all_ok"])
        bad = [c for c in res["checks"] if not c["ok"]]
        self.assertEqual([c["name"] for c in bad], ["test-backend-ops MUL"])
        self.assertIn("9/10", bad[0]["summary"])

    def test_exit_2_of_ext_off_is_a_failure_with_message(self):
        c = self.check(self.run_gate(bad="check_ext_off.py"), "ext-off check")
        self.assertFalse(c["ok"])
        self.assertIn("refused: bad build", c["summary"])

    def test_ext_off_that_checked_nothing_fails(self):
        c = self.check(self.run_gate(outputs={"check_ext_off": "checked 0 files for 1 options\n"}), "ext-off check")
        self.assertFalse(c["ok"])
        self.assertIn("nothing checked", c["summary"])

    def test_unstartable_check_is_recorded_not_raised(self):
        res = self.run_gate(raises="lint.sh")
        self.assertFalse(res["all_ok"])
        self.assertIn("could not run", self.check(res, "lint")["summary"])
        self.assertTrue(os.path.exists(self.out))

    def test_ops_zero_of_zero_and_empty_output_fail(self):
        for text in ("  0/0 tests passed\n  Backend CUDA0: OK\n", ""):
            ok, why = self.rg.judge_ops(0, text)
            self.assertFalse(ok, text)
        self.assertEqual(self.rg.strip_ansi("\x1b[1;31mFAIL\x1b[0m"), "FAIL")

    def test_missing_binary(self):
        os.remove(os.path.join(self.tmp, "on", "bin", "test-backend-ops"))
        res = self.run_gate()
        self.assertFalse(res["all_ok"])
        self.assertIn("not found", self.check(res, "test-backend-ops MUL")["summary"])

    def test_hook_test_exit_0_with_failing_results_fails(self):
        for key, val, text in (("ready", False, "ready: false"), ("fingerprints_equal", False, "fingerprints_equal: false"),
                               ("picked_right_entry", False, "picked_right_entry: false"), ("request_tps", None, "request failed")):
            self.hook["models"]["a"][key] = val
            c = self.check(self.run_gate(), "optimize.py hook-test")
            self.assertFalse(c["ok"], key)
            self.assertIn(text, c["summary"])
            self.hook["models"]["a"][key] = 1.0 if key == "request_tps" else True

    def test_hook_test_without_expected_entry_is_trivial(self):
        self.hook["models"]["a"].update(expected=None, matched=None)
        c = self.check(self.run_gate(), "optimize.py hook-test")
        self.assertFalse(c["ok"])
        self.assertIn("trivial", c["summary"])
        self.hook["models"] = {}
        self.assertIn("no model checked", self.check(self.run_gate(), "optimize.py hook-test")["summary"])

    def test_check_load_failure_and_no_model(self):
        self.load["a"]["checks"].append({"check": "mtp", "ok": False, "error": "no acceptance"})
        c = self.check(self.run_gate(), "optimize.py check-load")
        self.assertFalse(c["ok"])
        self.assertIn("no acceptance", c["summary"])
        self.load = {}
        c = self.check(self.run_gate(), "optimize.py check-load")
        self.assertFalse(c["ok"])
        self.assertIn("no model checked", c["summary"])

    def test_empty_targets_file_fails_without_running(self):
        self.set_targets("  \n")
        res = self.run_gate()
        for n in ("optimize.py hook-test", "optimize.py check-load"):
            self.assertFalse(self.check(res, n)["ok"])
        self.assertFalse([c for c in self.calls if "hook-test" in c])

    def test_usage_errors(self):
        with self.assertRaises(SystemExit) as e:
            self.rg.main(["--on", "a", "--off", "b", "--base", "B", "--ops", " , ", "--targets-args", "t", "--out", "o",
                          "--work-dir", self.work])
        self.assertEqual(e.exception.code, 2)
        with self.assertRaises(SystemExit) as e:
            self.rg.main(["--on", "a", "--off", "b", "--base", "B", "--ops", "X", "--targets-args", "t", "--out", "o",
                          "--work-dir", self.work])
        self.assertEqual(e.exception.code, 2)  # no session.json in the work dir

    def test_timeout_kills_a_session_leader_grandchild(self):
        pidfile = os.path.join(self.tmp, "sl.pid")
        argv = ["sh", "-c", "setsid sh -c 'echo $$ > \"%s\"; exec sleep 60' & while [ ! -s \"%s\" ]; do sleep 0.1; done; wait"
                % (pidfile, pidfile)]
        import time
        t0 = time.time()
        c = self.rg.record("slow", argv, os.path.join(self.tmp, "sl.log"), self.rg.judge_exit, timeout=2)
        self.assertLess(time.time() - t0, 20)
        self.assertFalse(c["ok"])
        with open(pidfile) as f:
            pid = int(f.read())
        for _ in range(50):
            if not os.path.exists("/proc/%d" % pid) or self.rg._zombie(pid):
                break
            time.sleep(0.1)
        else:
            os.kill(pid, 9)
            self.fail("session-leader grandchild survived")

    def test_timeout_kills_the_grandchild(self):
        pidfile = os.path.join(self.tmp, "gc.pid")
        c = self.rg.record("slow", ["sh", "-c", "sleep 60 & echo $! > '%s'; wait" % pidfile],
                           os.path.join(self.tmp, "slow.log"), self.rg.judge_exit, timeout=1)
        self.assertFalse(c["ok"])
        self.assertIn("timed out", c["summary"])
        with open(pidfile) as f:
            pid = int(f.read())
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except OSError:
                break
            import time
            time.sleep(0.1)
        else:
            os.kill(pid, 9)
            self.fail("grandchild survived the timeout")


class TKvBias(unittest.TestCase):
    def _text(self, n):
        import random
        r = random.Random(n)
        words = ["alpha", "bravo", "river", "stone", "light", "garden", "engine", "paper", "window", "market", "silver", "quiet"]
        return " ".join(r.choice(words) + str(r.randint(0, 999)) for _ in range(n))

    def test_degenerate_by_compression_ratio(self):
        self.assertTrue(kvbias.degenerate("the same line again. " * 200, 4.0))
        self.assertFalse(kvbias.degenerate(self._text(300), 4.0))
        self.assertFalse(kvbias.degenerate("short", 4.0))      # too short to judge

    def test_build_corpus_drops_empty_and_degenerate(self):
        prompts = [{"id": "a", "messages": []}, {"id": "b", "messages": []}, {"id": "c", "messages": []}, {"id": "d", "messages": []}]
        seen = []

        def chat(messages, n, extra):
            seen.append((n, extra))
            i = len(seen)
            return {"text": {1: self._text(300), 2: "", 3: "loop " * 400, 4: self._text(301)}[i], "tokens": 400}
        corpus, info = kvbias.build_corpus(chat, prompts, 1600, 4.0, {"chat_template_kwargs": {"enable_thinking": False}},
                                           answer_tokens=400, max_rounds=1, min_bytes=0)
        self.assertEqual(info["used"], ["a", "d"])
        self.assertEqual(set(info["dropped"]), {"b", "c"})
        self.assertEqual([n for n, _ in seen], [400] * 4)
        self.assertTrue(all(e == {"chat_template_kwargs": {"enable_thinking": False}} for _, e in seen))
        self.assertNotIn("failure", info)       # 800 of 1600 tokens is half: enough
        corpus2, info2 = kvbias.build_corpus(lambda m, n, e: {"text": "x " * 5, "tokens": 5}, prompts, 1600, 4.0,
                                             max_rounds=1, min_bytes=0)
        self.assertIn("too small", info2["failure"])
        self.assertTrue(corpus)

    def test_cache_path_stays_inside_work(self):
        from opt import common
        good = "a" * 64
        with tempfile.TemporaryDirectory() as d:
            work = os.path.join(d, "work")
            os.makedirs(work)
            c = kvbias.cache_dir(work, good, "deadbeef")
            self.assertTrue(os.path.realpath(c).startswith(os.path.realpath(os.path.join(work, "kvbias")) + os.sep))
            for bad_sha, b8 in (("../../x" + "a" * 57, "deadbeef"), (good, "../../ab"), (good, "zzzzzzzz"), (good, "dead")):
                with self.assertRaises(ValueError):
                    kvbias.cache_dir(work, bad_sha, b8)
            model = os.path.join(d, "m.gguf")
            with open(model, "wb") as f:
                f.write(b"GGUFfake")
            real = common.sha256_file(model)
            for token in ("../../evil", "G" * 64, "a" * 63):
                with open(os.path.join(d, "SHA256SUMS"), "w") as f:
                    f.write("%s  m.gguf\n" % token)
                for fn in ("sha256_cache.json",):
                    if os.path.exists(os.path.join(work, fn)):
                        os.remove(os.path.join(work, fn))
                self.assertEqual(common.file_sha256_cached(model, work), real)
            st = os.stat(model)
            import hashlib
            key = hashlib.sha1(("%s|%d|%d" % (os.path.abspath(model), st.st_size, int(st.st_mtime))).encode()).hexdigest()
            with open(os.path.join(work, "sha256_cache.json"), "w") as f:
                json.dump({key: "../../x"}, f)
            self.assertEqual(common.file_sha256_cached(model, work), real)

    def test_corpus_rounds_reach_the_budget_with_short_answers(self):
        prompts = [{"id": "p%d" % i, "messages": [{"role": "user", "content": "q%d" % i}]} for i in range(6)]
        calls = []

        def chat(messages, n, extra):
            calls.append((len(messages), n))
            i = len(calls)
            return {"text": self._text(60 + i), "tokens": 100}      # answers far below the cap
        corpus, info = kvbias.build_corpus(chat, prompts, 1000, 4.0, answer_tokens=600, max_rounds=4, min_bytes=1000)
        self.assertNotIn("failure", info, info)
        self.assertGreaterEqual(info["tokens"], 1000)
        self.assertGreater(info["rounds"], 1)
        self.assertTrue(any(c[0] == 3 for c in calls))              # a continuation: prompt + answer + "Continue."
        _, small = kvbias.build_corpus(lambda m, n, e: {"text": self._text(5), "tokens": 900}, prompts, 1000, 4.0,
                                       max_rounds=1, min_bytes=20000)
        self.assertIn("bytes", small["failure"])

    def test_seed_prompts_and_short_commit(self):
        ps = kvbias.load_prompts({})
        self.assertEqual(len(ps), 24)
        with tempfile.TemporaryDirectory() as d:
            tool = os.path.join(d, "llama-kv-mean-center")
            with open(tool, "w") as f:
                f.write("x")
            orig = kvbias.store.build_id
            kvbias.store.build_id = lambda b: {"commit": "abc"}
            try:
                self.assertEqual(kvbias.build_tag(d), kvbias.sha256_file(tool)[:8])
            finally:
                kvbias.store.build_id = orig

    def test_step_refuses_phantoms_records_and_generates(self):
        import json as _json
        from opt import store
        with tempfile.TemporaryDirectory() as d:
            binp = os.path.join(d, "bin")
            os.makedirs(binp)
            with open(os.path.join(binp, "llama-kv-mean-center"), "w") as f:
                f.write("#!/bin/sh\nwhile [ $# -gt 0 ]; do [ \"$1\" = -o ] && echo b > \"$2\"; shift; done\n")
            os.chmod(os.path.join(binp, "llama-kv-mean-center"), 0o755)
            model = os.path.join(d, "m.gguf")
            with open(model, "wb") as f:
                f.write(b"GGUFfake")
            work = os.path.join(d, "work")
            os.makedirs(work)
            storef = os.path.join(d, "store.jsonl")

            class S:
                cfg = {"measurements_store": storef, "kvbias_tokens": 10}
                state = {}

                def __init__(self):
                    self.work = work

                def profile(self):
                    return {"cpu": {"physical_cores": 4}}

                def save(self):
                    pass
            s = S()
            s.state = {}
            old = kvbias.generate_corpus
            kvbias.generate_corpus = lambda b, m, a, c, lp, port=None: ("text " * 50 + "\n", {"bytes": 251, "tokens": 50, "log_path": lp})
            store.ACTIVE["s"] = s
            try:
                out = kvbias.step_kv_bias(s, [{"name": "ph", "path": model, "kind": "phantom"}, {"name": "real", "path": model, "kind": "real"}],
                                          bin_dir=binp)
            finally:
                kvbias.generate_corpus = old
                store.ACTIVE["s"] = None
            self.assertFalse(out["ph"]["ok"])
            self.assertIn("refused", out["ph"]["failure"])
            self.assertTrue(out["real"]["ok"], out["real"])
            recs = [_json.loads(x) for x in open(storef)]
            self.assertEqual([r["workload"]["kind"] for r in recs], ["kv_bias"])
            self.assertTrue(recs[0]["results"]["corpus_log_path"].endswith(".log"))
            self.assertIn("real", s.state["kvbias"])

    def test_generate_corpus_with_a_stub_server(self):
        from opt import bench

        class Srv:
            failure = None

            def __init__(self, *a, **k):
                self.posts = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def ready(self, timeout=0):
                return True

            def post(self, path, body, timeout=0):
                self.posts.append(body)
                return {"choices": [{"message": {"content": "answer %d " % len(self.posts) * 40}}], "usage": {"completion_tokens": 120}}

            def log_tail(self, n=0):
                return ""
        orig = bench.Server
        bench.Server = Srv
        try:
            cfg = {"kvbias_tokens": 200, "kvbias_min_bytes": 10, "kvbias_max_gzip_ratio": 1000}
            corpus, info = kvbias.generate_corpus("/nonexistent", "m.gguf", [], cfg, "/x/log.log")
        finally:
            bench.Server = orig
        self.assertNotIn("failure", info, info)
        self.assertEqual(info["log_path"], "/x/log.log")
        self.assertGreaterEqual(info["tokens"], 200)
        self.assertIn("answer 1", corpus)

    def test_cache_and_runner_with_a_fake_tool(self):
        import json as _json
        with tempfile.TemporaryDirectory() as d:
            binp = os.path.join(d, "bin")
            os.makedirs(binp)
            calls = os.path.join(d, "calls.txt")
            tool = os.path.join(binp, "llama-kv-mean-center")
            with open(tool, "w") as f:
                f.write("#!/bin/sh\necho \"$@\" >> %s\nenv | grep '^KVB_' >> %s\nout=\n"
                        "while [ $# -gt 0 ]; do [ \"$1\" = -o ] && out=$2; shift; done\necho bias > \"$out\"\n" % (calls, calls))
            os.chmod(tool, 0o755)
            model = os.path.join(d, "m.gguf")
            with open(model, "wb") as f:
                f.write(b"GGUFfake")
            work = os.path.join(d, "work")
            os.makedirs(work)
            cfg = {"kvbias_env": {"KVB_X": "1"}, "kvbias_tokens": 1000}
            corpus_text = self._text(400) + "\n"
            gen = [0]

            def fake_gen(bin_dir, model, args, cfg, log_path, port=None):
                gen[0] += 1
                return corpus_text, {"bytes": len(corpus_text), "tokens": 900, "used": ["a"], "dropped": {}, "log_path": log_path}
            orig = kvbias.generate_corpus
            kvbias.generate_corpus = fake_gen
            try:
                r1 = kvbias.ensure(work, cfg, binp, model, threads=3)
                self.assertTrue(r1["ok"], r1)
                self.assertFalse(r1["reused"])
                self.assertTrue(r1["bias"].endswith("kv-mean-center.gguf"))
                self.assertIn(os.path.join("kvbias", r1["model_sha256"][:8], r1["build_id8"]), r1["bias"])
                line = open(calls).read()
                self.assertIn("-ctk q4_0 -fa on -t 3", line)
                self.assertEqual(kvbias.ensure(work, cfg, binp, model, threads=7)["reused"], True)   # threads: not in the key      # the serving flags, threads passed
                self.assertIn("KVB_X=1", line)
                meta = _json.load(open(os.path.join(r1["cache_dir"], "kv-bias.json")))
                self.assertEqual(meta["flags"], ["-ctk", "q4_0", "-fa", "on"])
                self.assertTrue(meta["corpus_log_path"].endswith(".log"))
                self.assertEqual(meta["corpus_sha256"], r1["corpus_sha256"])
                r2 = kvbias.ensure(work, cfg, binp, model, threads=3)
                self.assertTrue(r2["reused"])
                self.assertEqual(gen[0], 1)
                for k, v in (("kvbias_request_extra", {"reasoning_effort": "none"}), ("kvbias_max_gzip_ratio", 3.0),
                             ("kvbias_answer_tokens", 100), ("kvbias_server_args", None)):
                    n0 = gen[0]
                    cfgx = dict(cfg, **{k: v}) if v is not None else cfg
                    r = kvbias.ensure(work, cfgx, binp, model, server_args=["-c", "999"] if v is None else (), threads=3)
                    self.assertFalse(r["reused"], k)
                    self.assertEqual(gen[0], n0 + 1)
                    kvbias.ensure(work, cfg, binp, model, threads=3)         # back to the base recipe: rebuilt again
                os.environ["LLAMA_ATTN_ROT_DISABLE"] = "1"                   # an ambient switch changes the key
                try:
                    self.assertFalse(kvbias.ensure(work, cfg, binp, model, threads=3)["reused"])
                finally:
                    del os.environ["LLAMA_ATTN_ROT_DISABLE"]
                kvbias.ensure(work, cfg, binp, model, threads=3)
                cfg2 = dict(cfg, kvbias_flags=["-ctk", "q4_0", "-fa", "off"])     # flags changed: rebuilt
                g0 = gen[0]
                self.assertFalse(kvbias.ensure(work, cfg2, binp, model, threads=3)["reused"])
                self.assertEqual(gen[0], g0 + 1)
                cfg3 = dict(cfg2, kvbias_tokens=2000)                              # token budget changed: rebuilt
                self.assertFalse(kvbias.ensure(work, cfg3, binp, model, threads=3)["reused"])
                with open(os.path.join(r1["cache_dir"], "corpus.txt"), "a") as f:    # corpus edited: rebuilt
                    f.write("x")
                self.assertFalse(kvbias.ensure(work, cfg3, binp, model, threads=3)["reused"])
                with open(model, "wb") as f:                                         # model changed: another cache dir
                    f.write(b"GGUFother")
                r5 = kvbias.ensure(work, cfg3, binp, model, threads=3)
                self.assertNotEqual(r5["cache_dir"], r1["cache_dir"])
                os.chmod(tool, 0o644)                                                # tool not runnable: a clean failure
                r6 = kvbias.ensure(work, cfg3, binp, model, threads=3, force=True)
                self.assertFalse(r6["ok"])
                self.assertIn("llama-kv-mean-center", r6["failure"])
                kvbias.generate_corpus = lambda *a, **k: ("", {"failure": "no usable response"})
                self.assertIn("corpus:", kvbias.ensure(work, cfg3, binp, model, threads=3, force=True)["failure"])
            finally:
                kvbias.generate_corpus = orig


KLD_SAMPLE = """kl_divergence: computing over 2 chunks, n_ctx=512, batch_size=2048, n_seq=4

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1       9.9225 ±    1.5812      -0.00250 ±    0.00291       0.00094 ±    0.00009     0.723 ±  0.089 %    98.824 ±  0.677 %
   2       8.9832 ±    0.9863      -0.00228 ±    0.00206       0.00089 ±    0.00006     0.765 ±  0.063 %    98.039 ±  0.615 %

====== Perplexity statistics ======
Mean PPL(Q)                   :   8.983169 ±   0.986345
Mean PPL(base)                :   9.003641 ±   0.990259

====== KL divergence statistics ======
Mean    KLD:   @MEAN@ ±   0.000055
Maximum KLD:   0.012177
99.9%   KLD:   0.011666
99.0%   KLD:   0.005908
95.0%   KLD:   0.002666
90.0%   KLD:   0.001962
Median  KLD:   0.000593
Minimum KLD:  -0.000017

====== Token probability statistics ======
Same top p: 98.039 ± 0.615 %
"""


def kld_sample(mean):
    return KLD_SAMPLE.replace("@MEAN@", mean)


class KldTests(unittest.TestCase):
    def test_parse_summary_and_chunks(self):
        r = kld.parse(kld_sample("0.000890"))
        self.assertAlmostEqual(r["kld_mean"], 0.00089)
        self.assertAlmostEqual(r["kld_mean_err"], 0.000055)
        self.assertAlmostEqual(r["kld_p999"], 0.011666)
        self.assertAlmostEqual(r["kld_max"], 0.012177)
        self.assertAlmostEqual(r["same_top_p"], 98.039)
        self.assertAlmostEqual(r["ppl_base"], 9.003641)
        self.assertEqual([c["chunk"] for c in r["chunks"]], [1, 2])
        self.assertAlmostEqual(r["chunks"][0]["kld"], 0.00094)
        self.assertAlmostEqual(r["chunks"][1]["same_top_p"], 98.039)

    def test_parse_rejects_other_formats(self):
        with self.assertRaises(kld.ParseError):
            kld.parse("Final estimate: PPL = 8.1 +/- 0.2\n")
        with self.assertRaises(kld.ParseError):
            kld.parse(kld_sample("0.1").replace("Same top p:", "Same top q:"))

    def test_lossless_uses_noise(self):
        noise = {"kld_mean": 0.0010, "kld_mean_err": 0.0001}
        self.assertTrue(kld.lossless({"kld_mean": 0.0011, "kld_mean_err": 0.0001}, noise))
        self.assertFalse(kld.lossless({"kld_mean": 0.01, "kld_mean_err": 0.0001}, noise))
        self.assertIsNone(kld.lossless({"kld_mean": 0.01}, None))
        zero = {"kld_mean": 0.0, "kld_mean_err": 0.0, "kld_max": 0.0}
        cand = {"kld_mean": 0.0003, "kld_mean_err": 0.00005}
        self.assertTrue(kld.bit_identical(zero))
        self.assertFalse(kld.bit_identical({"kld_mean": 0.0001, "kld_mean_err": 0, "kld_max": 0.01}))
        self.assertFalse(kld.lossless(cand, zero))
        self.assertTrue(kld.lossless(cand, zero, abs_floor=0.0005))

    def test_flag_helpers(self):
        self.assertEqual(kld.with_ubatch(["-ctk", "f16", "-ub", "512", "-t", "4"], 256), ["-ctk", "f16", "-t", "4", "-ub", "256"])
        self.assertEqual(kld.ubatch_of(["-ub", "128"], 512), "128")
        self.assertEqual(kld.ubatch_of([], 512), "512")
        self.assertEqual(kld.parse_env(["A=1", "B=x=y"]), {"A": "1", "B": "x=y"})
        with self.assertRaises(SystemExit):
            kld.parse_env(["nope"])
        self.assertEqual(kld.count_chunks(2100, 512, 0), 4)
        self.assertEqual(kld.count_chunks(9000, 512, 8), 8)
        self.assertGreater(kld.base_bytes_estimate(100000, 512, 8), 100000 * 2 * 512 * 8)

    def test_measure_with_a_fake_perplexity(self):
        from opt import store
        with tempfile.TemporaryDirectory() as d:
            binp = os.path.join(d, "bin")
            os.makedirs(binp)
            tool = os.path.join(binp, "llama-perplexity")
            samples = {"cand": kld_sample("0.020000"), "noise": kld_sample("0.000100")}
            with open(tool, "w") as f:
                f.write("#!/usr/bin/env python3\nimport sys, os\na = sys.argv[1:]\n"
                        "if '--kl-divergence' not in a:\n"
                        "    open(a[a.index('--kl-divergence-base') + 1], 'wb').write(b'x' * 1000)\n"
                        "    print('saved'); sys.exit(0)\n"
                        "assert os.environ.get('LLAMA_EXT_MODEL_TUNE') == '0' or 'q8_0' in a, os.environ.get('LLAMA_EXT_MODEL_TUNE')\n"
                        "print(%r if 'q8_0' in a else %r)\n" % (samples["cand"], samples["noise"]))
            os.chmod(tool, 0o755)
            model, corpus = os.path.join(d, "m.gguf"), os.path.join(d, "c.txt")
            with open(model, "wb") as f:
                f.write(b"GGUFfake")
            with open(corpus, "w") as f:
                f.write("some corpus text\n" * 50)
            work = os.path.join(d, "work")
            os.makedirs(work)
            storef = os.path.join(d, "store.jsonl")

            class S:
                cfg = {"measurements_store": storef}
                state = {}
                work = ""

                def profile(self):
                    return None

                def save(self):
                    pass
            s = S()
            s.work = work
            old = kld.n_vocab
            kld.n_vocab = lambda m: 1000
            store.ACTIVE["s"] = s
            try:
                res = kld.measure(work, {"measurements_store": storef, "kld_chunks": 2}, binp, model, ["-ctk", "q8_0"],
                                  {"X": "1"}, ["-ngl", "0"], corpus, 4)
            finally:
                kld.n_vocab = old
                store.ACTIVE["s"] = None
            self.assertTrue(res["ok"], res)
            self.assertAlmostEqual(res["candidate"]["kld_mean"], 0.02)
            self.assertAlmostEqual(res["noise"]["kld_mean"], 0.0001)
            self.assertEqual(res["noise"]["ubatch"], "256")
            self.assertFalse(res["lossless_within_noise"])
            self.assertFalse(res["noise_bit_identical"])
            self.assertEqual(res["reference"]["base_bytes"], 1000)
            self.assertEqual(res["flags"]["candidate"][-2:], ["-ctk", "q8_0"])
            self.assertEqual(len(res["corpus_sha256"]), 64)
            self.assertEqual(os.listdir(os.path.join(work, "kld")).count("logs"), 1)
            self.assertFalse([f for f in os.listdir(os.path.join(work, "kld")) if f.startswith("base-")])   # base dir deleted
            recs = [json.loads(x) for x in open(storef)]
            self.assertEqual([r["workload"]["role"] for r in recs], ["reference", "candidate", "noise"])
            self.assertEqual([r["workload"].get("label") for r in recs], ["kld:m.gguf:reference", "kld:m.gguf:candidate", "kld:m.gguf:noise"])
            self.assertIs(recs[2]["workload"]["noise_bit_identical"], False)
            self.assertTrue(all(r["workload"]["kind"] == "kld" and r["workload"]["corpus_sha256"] == res["corpus_sha256"] for r in recs))

    def _fake_ppl_env(self, d, counter):
        binp = os.path.join(d, "bin")
        os.makedirs(binp)
        tool = os.path.join(binp, "llama-perplexity")
        with open(tool, "w") as f:
            f.write("#!/usr/bin/env python3\nimport sys, os\na = sys.argv[1:]\n"
                    "open(%r, 'a').write(os.environ.get('LLAMA_EXT_MODEL_TUNE', '-') + ('K' if '--kl-divergence' in a else 'R') + '\\n')\n"
                    "if '--kl-divergence' not in a:\n"
                    "    open(a[a.index('--kl-divergence-base') + 1], 'wb').write(b'x' * 1000)\n"
                    "    print('0.25.670.392 I Final estimate: PPL = 8.5000 +/- 0.2500'); sys.exit(0)\n"
                    "print(%r)\n" % (counter, kld_sample("0.020000")))
        os.chmod(tool, 0o755)
        model, corpus = os.path.join(d, "m.gguf"), os.path.join(d, "c.txt")
        with open(model, "wb") as f:
            f.write(b"GGUFfake")
        with open(corpus, "w") as f:
            f.write("some corpus text\n" * 50)
        work = os.path.join(d, "work")
        os.makedirs(work)
        return binp, model, corpus, work

    def test_parse_ppl_line(self):
        self.assertEqual(kld.parse_ppl("0.25.1 I Final estimate: PPL = 312.7604 +/- 102.04303\n"), (312.7604, 102.04303))
        self.assertEqual(kld.parse_ppl("nothing"), (None, None))

    def test_reference_only_keeps_and_reuses_base_dir(self):
        with tempfile.TemporaryDirectory() as d:
            counter = os.path.join(d, "calls.txt")
            binp, model, corpus, work = self._fake_ppl_env(d, counter)
            keep = os.path.join(d, "bases")
            old = kld.n_vocab
            kld.n_vocab = lambda m: 1000
            try:
                r1 = kld.measure(work, {"kld_chunks": 2}, binp, model, corpus_file=corpus, reference_only=True, base_dir_keep=keep)
                r2 = kld.measure(work, {"kld_chunks": 2, "kld_reference_only": True, "kld_base_dir": keep}, binp, model,
                                 corpus_file=corpus)
                r3 = kld.measure(work, {"kld_chunks": 2}, binp, model, ["-ctk", "q8_0"], corpus_file=corpus, base_dir_keep=keep)
            finally:
                kld.n_vocab = old
            self.assertTrue(r1["ok"] and r1["reference_only"] and "candidate" not in r1 and "noise" not in r1)
            self.assertEqual((r1["reference"]["ppl"], r1["reference"]["ppl_err"]), (8.5, 0.25))
            self.assertFalse(r1["base_reused"])
            self.assertTrue(r2["base_reused"] and r2["reference"]["ppl"] == 8.5 and r2["base_file"] == r1["base_file"])
            self.assertTrue(os.path.getsize(r1["base_file"]) == 1000 and not os.path.exists(r1["base_file"] + ".part"))
            self.assertEqual(len([f for f in os.listdir(keep) if f.endswith(".bin")]), 1)
            self.assertTrue(r3["ok"] and r3["base_reused"] and "candidate" in r3 and "noise" in r3)
            calls = open(counter).read().split()
            self.assertEqual(calls.count("0R"), 1)           # the reference ran once
            # candidate and noise runs pin the tune switch like the reference
            self.assertEqual(r3["env"]["candidate"], {"LLAMA_EXT_MODEL_TUNE": "0"})
            self.assertEqual([c for c in calls if c.endswith("K")], ["0K", "0K"])

    def test_candidate_env_may_override_tune_pin(self):
        with tempfile.TemporaryDirectory() as d:
            binp, model, corpus, work = self._fake_ppl_env(d, os.path.join(d, "calls.txt"))
            old = kld.n_vocab
            kld.n_vocab = lambda m: 1000
            try:
                r = kld.measure(work, {"kld_chunks": 2}, binp, model, candidate_env={"LLAMA_EXT_MODEL_TUNE": "1"}, corpus_file=corpus)
            finally:
                kld.n_vocab = old
            self.assertEqual(r["env"]["candidate"], {"LLAMA_EXT_MODEL_TUNE": "1"})
            self.assertEqual(r["env"]["reference"], {"LLAMA_EXT_MODEL_TUNE": "0"})

    def test_measure_refuses_when_disk_floor_is_crossed(self):
        with tempfile.TemporaryDirectory() as d:
            binp = os.path.join(d, "bin")
            os.makedirs(binp)
            with open(os.path.join(binp, "llama-perplexity"), "w"):
                pass
            model, corpus = os.path.join(d, "m.gguf"), os.path.join(d, "c.txt")
            with open(model, "wb") as f:
                f.write(b"GGUFfake")
            with open(corpus, "w") as f:
                f.write("x\n")
            old = kld.n_vocab
            kld.n_vocab = lambda m: 1000
            try:
                res = kld.measure(d, {"disk_floor_gib": 10 ** 9}, binp, model, corpus_file=corpus)
            finally:
                kld.n_vocab = old
            self.assertFalse(res["ok"])
            self.assertIn("floor", res["failure"])
            self.assertFalse([f for f in os.listdir(os.path.join(d, "kld")) if f.startswith("base-")])


class TRopeScaling(unittest.TestCase):
    """GGUF rope-scaling facts and their reconciliation with a card (synthetic headers)."""

    @staticmethod
    def facts(extra):
        kv = {"general.architecture": "x", "x.block_count": 2, "x.embedding_length": 64, "x.attention.head_count": 4,
              "x.context_length": 4096, "x.rope.freq_base": 1e6}
        kv.update({"x." + k: v for k, v in extra.items()})
        return modelinfo.facts_from_header({"kv": kv, "tensors": [], "file_size": 0})

    def test_only_gguf_keys(self):
        f = self.facts({"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0,
                        "rope.scaling.original_context_length": 4096, "rope.scaling.yarn_beta_fast": 32.0,
                        "rope.scaling.alpha": 1.5, "rope.scaling.attn_factor": 0.9, "rope.scaling.finetuned": True})
        self.assertEqual(f["rope_scaling"], {"type": "yarn", "factor": 4.0, "original_context_length": 4096,
                                             "yarn_beta_fast": 32.0, "alpha": 1.5, "attn_factor": 0.9,
                                             "finetuned": True})
        self.assertIn("rope.freq_base", f["rope"])
        rec = models.Analyzer.reconcile_rope_scaling(f["rope_scaling"], None)
        self.assertEqual((rec["source"], rec["conflict"], rec["card"]), ("gguf", False, None))
        self.assertEqual(self.facts({})["rope_scaling"], {})

    def test_only_card(self):
        rec = models.Analyzer.reconcile_rope_scaling({}, {"type": "yarn", "factor": 4.0, "orig_ctx": 262144})
        self.assertEqual((rec["source"], rec["conflict"], rec["gguf"]), ("card", False, None))
        none = models.Analyzer.reconcile_rope_scaling({}, None)
        self.assertEqual((none["source"], none["card"], none["conflict"]), ("gguf", None, False))

    def test_conflict_is_flagged_not_resolved(self):
        g = {"type": "yarn", "factor": 2.0}
        rec = models.Analyzer.reconcile_rope_scaling(g, {"type": "yarn", "factor": 4.0})
        self.assertTrue(rec["conflict"])
        self.assertIn("factor", rec["message"])
        self.assertEqual(rec["gguf"]["factor"], 2.0)
        self.assertEqual(rec["card"]["factor"], 4.0)
        ok = models.Analyzer.reconcile_rope_scaling(g, {"type": "yarn", "factor": 2.0})
        self.assertEqual((ok["source"], ok["conflict"]), ("both", False))
        ty = models.Analyzer.reconcile_rope_scaling({"type": "linear", "factor": 4.0}, {"type": "yarn", "factor": 4.0})
        self.assertTrue(ty["conflict"])


class TKvOptions(unittest.TestCase):
    """longctx.kv_options: KV types, mixed pairs, PQ2_0M, KV4+bias, -nkvo, with coverage (P1a-T04a)."""
    CAPS = {"kv_types": ["f16", "q8_0", "q4_0", "pq2_0m"], "fa_quants": "f16-f16,q8_0-q8_0,q4_0-q4_0,f16-q8_0"}

    def _find(self, opts, k, v, bias=False, nkvo=False):
        r = [o for o in opts if (o["k"], o["v"], o["bias"], o["nkvo"]) == (k, v, bias, nkvo)]
        return r[0] if r else None

    def test_uniform_types_and_coverage(self):
        o = longctx.kv_options(self.CAPS, {}, {})
        self.assertEqual(self._find(o, "q8_0", "q8_0")["coverage"], "compiled")
        self.assertEqual(self._find(o, "f16", "f16")["coverage"], "compiled")

    def test_mixed_pair_only_when_in_fa_quants(self):
        o = longctx.kv_options(self.CAPS, {}, {})
        self.assertEqual(self._find(o, "f16", "q8_0")["coverage"], "compiled")
        self.assertIsNone(self._find(o, "q8_0", "q4_0"))

    def test_pq2_0m_needs_build_coverage_and_acceptance(self):
        o = longctx.kv_options(self.CAPS, {}, {})
        self.assertEqual(self._find(o, "pq2_0m", "pq2_0m")["coverage"], "needs build coverage")
        o = longctx.kv_options(dict(self.CAPS, kv_types=["f16", "q4_0"]), {}, {})
        self.assertIsNone(self._find(o, "pq2_0m", "pq2_0m"))

    def test_kv4_bias_needs_q4_0_and_flag(self):
        o = longctx.kv_options(self.CAPS, {}, {})
        b = self._find(o, "q4_0", "q4_0", bias=True)
        self.assertIn("--kv-mean-center", b["notes"][0])
        o = longctx.kv_options(dict(self.CAPS, flags=["-ctk"]), {}, {})
        self.assertIsNone(self._find(o, "q4_0", "q4_0", bias=True))
        o = longctx.kv_options(dict(self.CAPS, kv_types=["f16", "q8_0"]), {}, {})
        self.assertFalse([x for x in o if x["bias"]])

    def test_nkvo_twins_quote_fa_dependence_and_can_be_off(self):
        o = longctx.kv_options(self.CAPS, {}, {})
        n = self._find(o, "f16", "f16", nkvo=True)
        self.assertIn("flash attention", " ".join(n["notes"]))
        self.assertIsNone(self._find(o, "q4_0", "q4_0", bias=True, nkvo=True))
        o = longctx.kv_options(self.CAPS, {}, {"kv_nkvo": False})
        self.assertFalse([x for x in o if x["nkvo"]])

    def test_all_pairs_build_and_no_cache_model(self):
        o = longctx.kv_options(dict(self.CAPS, fa_quants="all"), {}, {})
        self.assertTrue(all(x["coverage"] == "compiled" for x in o))
        self.assertEqual(longctx.kv_options(self.CAPS, {"kv": False}, {}), [])


class TKvSlopes(unittest.TestCase):
    """opt.kvslope: stage C dry runs per KV option, parsed from llama-fit-params output in memory.project's format (P1a-T04b)."""
    # per option: (CUDA0 context MiB at 4096, at 32768, Host context MiB at 4096, at 32768)
    CTX = {("q8_0", "q8_0", False): (100, 800, 0, 0), ("q4_0", "q4_0", False): (60, 460, 0, 0), ("f16", "f16", True): (0, 0, 200, 1600)}

    def _fit(self, args):
        a = list(args)
        c = int(a[a.index("-c") + 1])
        key = (a[a.index("-ctk") + 1], a[a.index("-ctv") + 1], "-nkvo" in a)
        lo, hi, hlo, hhi = self.CTX[key]
        f = (c - 4096) / float(32768 - 4096)
        return "CUDA0 5000 %d 300\nHost 1000 %d 20\n" % (round(lo + (hi - lo) * f), round(hlo + (hhi - hlo) * f))

    def _project(self, bin_dir, model, args):
        with mock.patch.object(memory, "run",
                               lambda cmd, timeout=0: (0, self._fit(cmd), "")):
            return memory.project(bin_dir, model, args)

    def test_slopes_and_fixed_parts(self):
        opts = [{"k": "q8_0", "v": "q8_0", "bias": False, "nkvo": False, "coverage": "compiled"},
                {"k": "f16", "v": "f16", "bias": False, "nkvo": True, "coverage": "compiled"}]
        r = kvslope.run("/b", "/m.gguf", ["-ngl", "99", "-fa", "on"], opts, "/w", [32768, 4096], project=self._project)
        a, b = r
        mib = 1 << 20
        self.assertEqual(a["key"], "q8_0-q8_0")
        self.assertAlmostEqual(a["vram_per_token"], 700.0 / 28672 * mib, places=3)
        self.assertAlmostEqual(a["fixed_vram"], (100 - 700.0 / 28672 * 4096) * mib, places=3)
        self.assertEqual(a["ram_per_token"], 0)
        self.assertEqual(a["model_vram"], 5000 * mib)
        self.assertEqual(b["key"], "f16-f16+nkvo")
        self.assertAlmostEqual(b["ram_per_token"], 1400.0 / 28672 * mib, places=3)
        self.assertEqual(b["vram_per_token"], 0)
        self.assertIn("-nkvo", b["args"])

    def test_bias_option_uses_cached_file_or_is_skipped(self):
        opts = [{"k": "q4_0", "v": "q4_0", "bias": True, "nkvo": False, "coverage": "compiled"}]
        r = kvslope.run("/b", "/m.gguf", [], opts, "/w", [4096, 32768], project=self._project)
        self.assertIn("no KV bias file", r[0]["skipped"])
        with mock.patch.object(kvslope, "find_bias", lambda *a: "/w/bias.gguf"):
            r = kvslope.run("/b", "/m.gguf", [], opts, "/w", [4096, 32768], project=self._project)
        self.assertEqual(r[0]["args"][-2:], ["--kv-mean-center", "/w/bias.gguf"])
        self.assertAlmostEqual(r[0]["vram_per_token"], 400.0 / 28672 * (1 << 20), places=3)

    def test_failed_dry_run_is_recorded_not_raised(self):
        opts = [{"k": "q8_0", "v": "q8_0", "bias": False, "nkvo": False}]
        bad = lambda *a: {"ok": False, "devices": {}, "stderr_tail": "boom"}  # noqa: E731
        r = kvslope.run("/b", "/m.gguf", [], opts, "/w", [4096, 32768], project=bad)
        self.assertIn("boom", r[0]["skipped"])

    def test_find_bias_needs_the_cache_files(self):
        with tempfile.TemporaryDirectory() as w:
            m = os.path.join(w, "m.gguf")
            open(m, "wb").write(b"x")
            with mock.patch.object(kvslope, "file_sha256_cached", lambda *a: "ab" * 32), \
                    mock.patch.object(kvbias, "build_tag", lambda b: "cdcdcdcd"):
                self.assertIsNone(kvslope.find_bias(w, "/b", m))
                d = kvbias.cache_dir(w, "ab" * 32, "cdcdcdcd")
                os.makedirs(d)
                open(os.path.join(d, kvbias.BIAS_NAME), "wb").write(b"g")
                self.assertIsNone(kvslope.find_bias(w, "/b", m))
                open(os.path.join(d, kvbias.META_NAME), "w").write("{}")
                self.assertEqual(kvslope.find_bias(w, "/b", m), os.path.join(d, kvbias.BIAS_NAME))


class TTuneRunDry(unittest.TestCase):
    """tune-run --dry-only (placement + KV slopes, no timed runs) and the missing-build-dir handling."""

    def _bin(self, w):
        b = os.path.join(w, "bin")
        os.makedirs(b, exist_ok=True)
        for n in ("llama-fit-params", "llama-bench", "llama-server"):
            open(os.path.join(b, n), "w").close()
        return b

    def _session(self, w, b):
        s = types.SimpleNamespace(work=w, cfg={"bench_prompt": 512, "bench_gen": 128, "check_bin_dir": b}, state={},
                                  profile=lambda: {}, save=lambda: None)
        return s

    def _run(self, s, stages=("C",)):
        t = {"name": "m", "path": "/m.gguf", "facts": {"n_layer": 4}}
        boom = mock.Mock(side_effect=AssertionError("timed run"))
        with mock.patch.object(flow.capabilities, "server_caps", lambda b: {}), \
                mock.patch.object(flow, "tune_placement", mock.Mock(return_value=(["-ngl", "99"], {"split": False}))) as tp, \
                mock.patch.object(flow, "kv_slopes", mock.Mock(return_value={"options": [{"key": "f16-f16"}]})) as ks, \
                mock.patch.object(flow.runtune, "tune_model", boom), mock.patch.object(flow.runtune, "verify_contexts", boom), \
                mock.patch.object(flow, "server_stages", boom):
            flow.step_tune_run_dry(s, [t], stages)
        return tp, ks

    def test_dry_only_runs_fit_and_slopes_only(self):
        with tempfile.TemporaryDirectory() as w:
            tp, ks = self._run(self._session(w, self._bin(w)))
            self.assertEqual((tp.call_count, ks.call_count), (1, 1))
            rec = json.load(open(os.path.join(w, "runtune", "m", "runtune.json")))
            self.assertTrue(rec["kv_slopes_dry"])
            self.assertEqual(rec["placement"]["args"], ["-ngl", "99"])
            self.assertEqual(rec["kv_slopes"]["options"][0]["key"], "f16-f16")

    def test_dry_only_keeps_measured_stages(self):
        with tempfile.TemporaryDirectory() as w:
            p = os.path.join(w, "runtune", "m", "runtune.json")
            os.makedirs(os.path.dirname(p))
            json.dump({"stages": {"A": [{"tg": 30.0}]}, "server": {"D": {}}, "placement": {"args": ["-ngl", "1"]}}, open(p, "w"))
            self._run(self._session(w, self._bin(w)))
            rec = json.load(open(p))
            self.assertEqual(rec["stages"]["A"], [{"tg": 30.0}])
            self.assertIn("server", rec)
            self.assertEqual(rec["placement"]["args"], ["-ngl", "99"])

    def test_dry_only_refuses_other_stages(self):
        with tempfile.TemporaryDirectory() as w:
            for st in (("A", "C"), ("A",), ("C", "D")):
                with self.assertRaisesRegex(ValueError, "--stages C"):
                    self._run(self._session(w, self._bin(w)), st)

    def test_missing_build_dir_message(self):
        with tempfile.TemporaryDirectory() as w:
            gone = os.path.join(w, "gone", "bin")
            with self.assertRaises(flow.BuildMissing) as c:
                flow.tune_bin(self._session(w, gone))
            self.assertEqual(str(c.exception), "build dir %s is missing: re-run build-union or pass --bin-dir" % gone)
            b = self._bin(w)
            os.remove(os.path.join(b, "llama-bench"))
            with self.assertRaises(flow.BuildMissing):
                flow.tune_bin(self._session(w, b))
            self.assertEqual(flow.tune_bin(self._session(w, b), ("llama-fit-params",)), b)

    def test_ub_ladder_falls_back(self):
        from opt import runtune
        with mock.patch.object(runtune.probe, "bench_default", lambda b, f: None):
            self.assertEqual(runtune.ub_ladder("/gone", 64), [512, 256, 128, 64])
            self.assertEqual(runtune.ub_ladder("/gone", 64, 256), [256, 128, 64])
        with mock.patch.object(runtune.probe, "bench_default", lambda b, f: "1024"):
            self.assertEqual(runtune.ub_ladder("/b", 256, 512), [1024, 512, 256])


class TLongctx(unittest.TestCase):
    """YaRN arguments for a requested context (plan 6.3)."""
    POL = {"yarn": "on", "yarn_scale_policy": "ratio", "yarn_scale_step": 0.5}
    EXT = {"type": "yarn", "factor": 4.0, "orig_ctx": 262144}

    def test_below_native_has_no_rope_flags(self):
        r = longctx.yarn_args(100000, {"native_ctx": 262144, "extension": self.EXT}, self.POL)
        self.assertEqual((r["flags"], r["on"], r["scale"]), ([], False, None))
        self.assertEqual(r["max_ctx"], 262144 * 4)

    def test_exactly_native_has_no_rope_flags(self):
        r = longctx.yarn_args(262144, {"native_ctx": 262144, "extension": self.EXT}, self.POL)
        self.assertEqual((r["flags"], r["on"]), ([], False))

    def test_ratio_rounds_up_to_the_step(self):
        # 300000 / 262144 = 1.144 -> the smallest multiple of 0.5 at or above it: 1.5
        r = longctx.yarn_args(300000, {"native_ctx": 262144, "extension": self.EXT}, self.POL)
        self.assertTrue(r["on"])
        self.assertEqual(r["scale"], 1.5)
        self.assertEqual(r["flags"], ["--rope-scaling", "yarn", "--rope-scale", "1.5", "--yarn-orig-ctx", "262144"])
        self.assertEqual(r["max_ctx"], 1048576)

    def test_ratio_scale_is_capped_at_the_factor(self):
        # ratio 300000 / 262144 = 1.144 rounds up to 1.5, above the stated factor 1.3: the cap gives 1.3
        facts = {"native_ctx": 262144, "extension": {"type": "yarn", "factor": 1.3, "orig_ctx": 262144}}
        r = longctx.yarn_args(300000, facts, self.POL)
        self.assertTrue(r["on"])
        self.assertEqual(r["scale"], 1.3)
        self.assertEqual(longctx.yarn_args(300000, facts, dict(self.POL, yarn_scale_policy="card"))["scale"], 1.3)
        self.assertEqual(longctx.yarn_args(270000, facts, self.POL)["scale"], 1.3)  # 1.03 -> 1.5 -> cap 1.3

    def test_beyond_stated_extension_is_infeasible(self):
        r = longctx.yarn_args(2000000, {"native_ctx": 262144, "extension": self.EXT}, self.POL)
        self.assertFalse(r["on"])
        self.assertTrue(r["reason"].startswith("infeasible"))
        self.assertEqual(r["max_ctx"], 1048576)

    def test_missing_extension_is_infeasible_at_native(self):
        r = longctx.yarn_args(300000, {"native_ctx": 262144}, self.POL)
        self.assertEqual((r["on"], r["flags"], r["max_ctx"]), (False, [], 262144))
        self.assertTrue(r["reason"].startswith("infeasible"))

    def test_toggle_off_is_infeasible(self):
        r = longctx.yarn_args(300000, {"native_ctx": 262144, "extension": self.EXT}, dict(self.POL, yarn="off"))
        self.assertFalse(r["on"])
        self.assertEqual(r["max_ctx"], 262144)
        self.assertTrue(r["reason"].startswith("infeasible"))

    def test_gguf_rope_keys_are_used_when_present(self):
        facts = {"native_ctx": 262144, "rope_scaling": {"type": "yarn", "factor": 4.0, "original_context_length": 262144}}
        r = longctx.yarn_args(300000, facts, self.POL)
        self.assertEqual((r["on"], r["scale"]), (True, 1.5))
        self.assertEqual(longctx.yarn_args(300000, {"native_ctx": 262144, "rope_scaling": {}}, self.POL)["on"], False)

    def test_ratio_is_relative_to_orig_ctx_when_orig_is_below_native(self):
        facts = {"native_ctx": 131072, "extension": {"type": "yarn", "factor": 4.0, "orig_ctx": 32768}}
        r = longctx.yarn_args(200000, facts, self.POL)   # max = 32768 x 4 = 131072 < 200000
        self.assertFalse(r["on"])
        self.assertEqual(r["max_ctx"], 131072)
        facts8 = {"native_ctx": 131072, "extension": {"type": "yarn", "factor": 8.0, "orig_ctx": 32768}}
        r = longctx.yarn_args(200000, facts8, self.POL)  # 200000 / 32768 = 6.1 -> 6.5 (step 0.5), under the cap 8
        self.assertTrue(r["on"])
        self.assertEqual(r["scale"], 6.5)
        self.assertEqual(r["flags"][3], "6.5")
        self.assertEqual(longctx.yarn_args(131072, facts8, self.POL)["on"], False)

    def test_detect_yarn_policy_overrides_come_from_cfg(self):
        ext = {"type": "yarn", "factor": 4.0, "orig_ctx": 262144}
        base = {"caps": {"has__rope_scaling": True}, "extension": ext, "facts": {"native_ctx": 262144}, "ctx": 300000}
        self.assertIn("1.5", features.detect_yarn(base)["requires"]["on"]["flags"])
        card = dict(base, cfg={"yarn_scale_policy": "card", "yarn": "on", "yarn_scale_step": 0.5})
        self.assertEqual(features.detect_yarn(card)["requires"]["on"]["flags"][3], "4.0")
        off = dict(base, cfg={"yarn": "off"})
        self.assertEqual(features.detect_yarn(off)["requires"]["on"]["flags"], ["--rope-scaling", "--rope-scale", "--yarn-orig-ctx"])
        self.assertIn("orig_ctx x factor", features.detect_yarn(base)["requires"]["on"]["context"])

    def test_detect_yarn_requires_come_from_yarn_args(self):
        caps = {"has__rope_scaling": True}
        ctx = {"caps": caps, "extension": self.EXT, "facts": {"native_ctx": 262144}, "ctx": 300000, "source": "x", "kind": "y"}
        req = features.detect_yarn(ctx)["requires"]["on"]
        self.assertEqual(req["flags"], ["--rope-scaling", "yarn", "--rope-scale", "1.5", "--yarn-orig-ctx", "262144"])
        self.assertIsNone(features.detect_yarn({"caps": {}, "extension": self.EXT, "facts": {}}))


class TRetrieval(unittest.TestCase):
    tok = retrieval.WordTokenizer()

    def test_deterministic_and_seeded(self):
        a = retrieval.items(self.tok, [600], {"retrieval_depths": [0.5]})
        b = retrieval.items(self.tok, [600], {"retrieval_depths": [0.5]})
        self.assertEqual(json.dumps(a), json.dumps(b))
        c = retrieval.items(self.tok, [600], {"retrieval_depths": [0.5], "retrieval_seed": 7})
        self.assertNotEqual(a[0]["prompt"], c[0]["prompt"])

    def test_length_fits_target(self):
        for n in (300, 1000, 3000):
            for task in ("single", "multikey", "multivalue"):
                it = retrieval.build_item(self.tok, task, 0.5, n)
                self.assertLessEqual(it["tokens"], n)
                self.assertGreater(it["tokens"], n - 40)
                self.assertEqual(it["tokens"], self.tok.count(it["prompt"]))

    def test_needle_depth(self):
        for d in (0.0, 0.1, 0.5, 0.9, 1.0):
            it = retrieval.build_item(self.tok, "single", d, 2000)
            self.assertAlmostEqual(it["needle_fraction"], d, delta=0.05)
            self.assertIn(retrieval.needle_sentence(it["key"], it["expected"][0]), it["prompt"])

    def test_tasks_shape(self):
        mk = retrieval.build_item(self.tok, "multikey", 0.5, 1500)
        self.assertEqual(len(mk["others"]), 3)
        for v in mk["others"]:
            self.assertIn(v, mk["prompt"])
        mv = retrieval.build_item(self.tok, "multivalue", 0.5, 1500)
        self.assertEqual(len(mv["expected"]), 4)
        self.assertEqual(len(mv["expected"][0]), 7)
        self.assertEqual(mv["prompt"].count("The access code for " + mv["key"]), 4)

    def test_pool_haystack_and_too_small_target(self):
        it = retrieval.build_item(self.tok, "single", 0.5, 400, pool=["Alpha beta gamma.", "Delta epsilon."])
        self.assertIn("Delta epsilon.", it["prompt"])
        with self.assertRaises(ValueError):
            retrieval.build_item(self.tok, "single", 0.5, 10)

    def test_lengths(self):
        self.assertEqual(retrieval.lengths(16384, 65536, 64), [16320, 32704, 65472])
        self.assertEqual(retrieval.lengths(16384, 16384, 64), [16320])

    def test_score_edge_cases(self):
        it = {"task": "single", "expected": ["1234567"], "others": []}

        def ok(a):
            return retrieval.score(it, a)["passed"]
        self.assertTrue(ok("1234567"))
        self.assertTrue(ok("  1234567.\n"))
        self.assertTrue(ok("The access code is 1234567, as stated."))
        self.assertTrue(ok("1,234,567"))
        self.assertTrue(ok("<think>maybe 7654321 or 1111111</think>\n1234567"))
        self.assertFalse(ok(""))
        self.assertFalse(ok("I could not find it."))
        self.assertFalse(ok("12345678"))
        self.assertFalse(ok("<think>the code is 1234567 but let me check"))
        self.assertTrue(ok("It is 0000000 or 1234567"))
        multi = {"task": "multikey", "expected": ["1234567"], "others": ["7654321"]}
        self.assertFalse(retrieval.score(multi, "1234567 and 7654321")["passed"])
        self.assertTrue(retrieval.score(multi, "1234567")["passed"])
        mv = {"task": "multivalue", "expected": ["1111111", "2222222"], "others": []}
        self.assertTrue(retrieval.score(mv, "1111111, 2222222")["passed"])
        part = retrieval.score(mv, "1111111")
        self.assertFalse(part["passed"])
        self.assertEqual(part["missing"], ["2222222"])

    def test_verdict(self):
        rows = [{"task": "single", "target_tokens": 100, "passed": True}] * 3 + \
               [{"task": "multikey", "target_tokens": 100, "passed": True}] * 9 + \
               [{"task": "multikey", "target_tokens": 100, "passed": False}] + \
               [{"task": "single", "target_tokens": 200, "passed": False}]
        v = retrieval.verdict(rows)
        self.assertTrue(v[100]["ok"])
        self.assertFalse(v[200]["ok"])

    def test_server_tokenizer_unix_and_errors(self):
        import http.server
        import socketserver
        import threading

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(n))
                if self.path == "/tokenize":
                    out = {"tokens": list(range(len(body["content"].split())))}
                else:
                    out = {"prompt": "<s>user x\n"}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        class S(socketserver.UnixStreamServer):
            def get_request(self):
                r, _ = super().get_request()
                return r, ("local", 0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.sock")
            srv = S(path, H)
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                t = retrieval.ServerTokenizer("unix:" + path, timeout=5)
                self.assertEqual(t.count("a b c"), 3)
                self.assertEqual(t.template_overhead(), 1)
            finally:
                srv.shutdown()
                srv.server_close()
                th.join()
            with self.assertRaises(retrieval.TokenizerError) as cm:    # the socket is closed now
                t.count("a b")
            self.assertIn(path, str(cm.exception))
        with self.assertRaises(retrieval.TokenizerError):
            retrieval.ServerTokenizer("ftp://x")
        self.assertIsNone(retrieval.ServerTokenizer("unix:" + path).template_overhead())

    def test_reasoning_blocks(self):
        it = {"task": "single", "expected": ["1234567"], "others": []}

        def ok(a):
            return retrieval.score(it, a)["passed"]
        self.assertFalse(ok("candidate 1234567 maybe\n</think>\n9999999"))      # lone closer: only the text after it
        self.assertTrue(ok("wrong 9999999 first\n</think>\n1234567"))
        self.assertTrue(ok("a <think>x 1</think> b </think> 1234567"))
        self.assertFalse(ok("<think>1234567"))
        harmony = "<|channel|>analysis<|message|>maybe 9999999<|end|><|start|>assistant<|channel|>final<|message|>1234567<|return|>"
        self.assertTrue(ok(harmony))
        self.assertFalse(ok("<|channel|>analysis<|message|>1234567<|end|>"))
        self.assertFalse(ok(harmony.replace("1234567", "7654321")))
        self.assertFalse(ok("<|channel>thought\n1234567<channel|>9999999"))
        self.assertTrue(ok("<|channel>thought\n9999999<channel|>1234567"))
        self.assertFalse(ok("<|channel>thought\n1234567"))

    def test_digit_joining(self):
        it = {"task": "single", "expected": ["1234567"], "others": []}

        def ok(a):
            return retrieval.score(it, a)["passed"]
        self.assertTrue(ok("1,234,567"))
        self.assertTrue(ok("1.234.567."))
        self.assertTrue(ok("1234567"))
        self.assertFalse(ok("12.34567"))
        self.assertFalse(ok("1234,567"))
        self.assertFalse(ok("1234-567"))

    def test_call_count_is_logarithmic(self):
        class C:
            n = 0
            w = retrieval.WordTokenizer()

            def count(self, t):
                self.n += 1
                return self.w.count(t)
        small, big = C(), C()
        a = retrieval.build_item(small, "single", 0.5, 2000)
        b = retrieval.build_item(big, "single", 0.5, 64000)
        self.assertEqual(a["tokenize_calls"], small.n)
        self.assertLess(a["tokenize_calls"], 40)
        self.assertLess(b["tokenize_calls"], 60)
        self.assertLessEqual(b["tokens"], 64000)
        self.assertGreater(b["tokens"], 64000 - 60)

    def test_target_fraction_and_spread(self):
        for task in ("multikey", "multivalue"):
            for d in (0.1, 0.5, 0.9):
                it = retrieval.build_item(self.tok, task, d, 3000)
                self.assertAlmostEqual(it["needle_fraction"], d, delta=0.05)
        mv = retrieval.build_item(self.tok, "multivalue", 0.5, 3000)
        pos = sorted(mv["prompt"].index(v) for v in mv["expected"])
        gaps = [b - a for a, b in zip(pos, pos[1:])]
        self.assertGreater(min(gaps), 200)           # not adjacent

    def test_template_reserve_and_pass_rule(self):
        self.assertEqual(retrieval.reserve_for(self.tok), 64 + 64)
        self.assertEqual(retrieval.lengths(1024, 2048, tok=self.tok), [1024 - 128, 2048 - 128])

        class T:
            def template_overhead(self):
                return 10
        self.assertEqual(retrieval.reserve_for(T(), {"retrieval_max_tokens": 5}), 15)
        with self.assertRaises(ValueError):
            retrieval.verdict([], {"retrieval_pass": "lenient"})


class TFaPairs(unittest.TestCase):
    def test_collect_f16_first_dedupe_reasons(self):
        pairs, why, dropped = buildopts.collect_fa_pairs([("m1", ["q8_0-q8_0", "f16-q8_0"]), ("m2", ["q8_0-q8_0", "bogus"]),
                                                          ("config fa_pairs", ["F16-Q8_0"])])
        self.assertEqual(dropped, [])
        self.assertEqual(pairs, ["f16-f16", "q8_0-q8_0", "f16-q8_0"])
        self.assertEqual(why["q8_0-q8_0"], "m1, m2")
        self.assertEqual(why["f16-q8_0"], "m1, config fa_pairs")

    def test_pair_of_profile_and_run_record(self):
        self.assertEqual(buildopts.pair_of_profile({"kv": "q8_0"}), "q8_0-q8_0")
        self.assertEqual(buildopts.pair_of_profile({"kv": "f16", "kv_v": "q8_0"}), "f16-q8_0")
        self.assertEqual(buildopts.pair_of_profile({"cache_type_k": "q4_0", "cache_type_v": "q8_0"}), "q4_0-q8_0")
        self.assertIsNone(buildopts.pair_of_profile({"ub": 512}))
        self.assertEqual(buildopts.run_profile_pairs({"server_point": {"kv": "q8_0"}}), ["q8_0-q8_0"])
        self.assertEqual(buildopts.run_profile_pairs({}), [])

    def test_unknown_type_dropped_with_reason(self):
        pairs, why, dropped = buildopts.collect_fa_pairs([("cfg", ["q8_0-q8_0", "q3_k-q8_0"])], ["f16", "q8_0"])
        self.assertEqual(pairs, ["f16-f16", "q8_0-q8_0"])
        self.assertEqual(len(dropped), 1)
        self.assertIn("q3_k", dropped[0])

    def test_cmake_fa_types_read_from_the_tree(self):
        d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        os.makedirs(os.path.join(d, "ggml", "cmake"))
        with open(os.path.join(d, "ggml", "cmake", "common.cmake"), "w") as f:
            f.write("function(x)\n    set(FA_TYPES q4_0 q8_0 f16 pq2_0m)\nendfunction()\n")
        self.assertEqual(buildopts.cmake_fa_types(d), ["q4_0", "q8_0", "f16", "pq2_0m"])
        self.assertIsNone(buildopts.cmake_fa_types(os.path.join(d, "none")))
        shutil.rmtree(d)

    def test_nearest_rule(self):
        comp = buildopts.compiled_pairs("f16-f16,q8_0-q8_0,q8_0-q4_0")   # the build's own separator is ','
        self.assertEqual(comp, buildopts.compiled_pairs("f16-f16;q8_0-q8_0;q8_0-q4_0"))
        self.assertEqual(buildopts.nearest_compiled_pair("q8_0-f16", comp), "q8_0-q4_0")   # same K type
        self.assertEqual(buildopts.nearest_compiled_pair("q4_0-q4_0", comp), "f16-f16")    # no same K: f16-f16
        self.assertIsNone(buildopts.compiled_pairs("all"))
        self.assertIsNone(buildopts.compiled_pairs(None))

    def test_check_refuse_and_warn(self):
        prof = [("a", "f16-f16"), ("b", "f16-q8_0"), ("c", "q8_0-q8_0")]
        r = buildopts.check_fa_pairs(prof, "f16-f16;q8_0-q8_0")
        self.assertEqual(r["ok"], ["a", "c"])
        self.assertEqual([x["name"] for x in r["refused"]], ["b"])
        self.assertEqual(r["refused"][0]["nearest"], "f16-f16")
        self.assertIn("f16-f16", r["refused"][0]["message"])
        w = buildopts.check_fa_pairs(prof, "f16-f16;q8_0-q8_0", "warn")
        self.assertEqual((w["refused"], [x["name"] for x in w["warned"]]), ([], ["b"]))
        self.assertEqual(buildopts.check_fa_pairs(prof, None)["refused"], [])

    def test_coverage_builds_mixed_pairs(self):
        fa = {"vec": {128: {("f16", "f16"), ("q8_0", "q8_0")}}, "mma_f16": {(128, 128)}, "tile_f16": set(), "mma_kv": {}}
        facts = {"head_dim_k": 128, "head_dim_v": 128, "types": {}}
        prof = {"gpus": [{"vendor": "NVIDIA", "name": "g", "compute_capability": "12.0", "access": {"ok": True}}]}
        with mock.patch.object(buildopts, "fa_head_dims", return_value=fa), \
                mock.patch.object(buildopts, "cuda_toolkit", return_value={"version": "13", "path": "/x"}), \
                mock.patch.object(buildopts, "cuda_archs", return_value=["120a"]), \
                mock.patch.object(buildopts, "cccl_version", return_value=None):
            flags, reasons, pm = buildopts.coverage(prof, [{"name": "m", "facts": facts, "kv_types": ["q8_0"], "fa_pairs": ["f16-q8_0", "q4_0-q4_0"]}],
                                                    fa_pairs=["q8_0-f16"])
        self.assertEqual(flags["GGML_CUDA_FA_QUANTS"], "f16-f16;q8_0-q8_0;f16-q8_0;q8_0-f16")
        self.assertEqual(pm["m"]["fa_pairs_unsupported"], ["q4_0-q4_0"])
        self.assertTrue(any(r.startswith("f16-q8_0: m") for r in reasons["GGML_CUDA_FA_QUANTS"]))

    def test_presets_step_refuses_uncompiled_pair(self):
        from opt import flow
        said = []
        s = types.SimpleNamespace(state={"union_build": {"bin_dir": "/fake"}}, cfg={}, ui=types.SimpleNamespace(say=said.append))
        sel = [{"preset": "a", "kv": "q8_0"}, {"preset": "b", "kv": "f16", "kv_v": "q8_0"}]
        with mock.patch.object(flow.capabilities, "backend_features", return_value={"features": {"FA_QUANTS": "f16-f16,q8_0-q8_0"}}):
            dropped = []
            out = flow.refuse_uncompiled_pairs(s, sel, dropped)
            self.assertEqual([c["preset"] for c in out], ["a"])
            self.assertEqual(dropped[0]["preset"], "b")
            self.assertTrue(any("nearest compiled pair: f16-f16" in m for m in said))
            s.cfg["fa_pair_policy"] = "warn"
            self.assertEqual(len(flow.refuse_uncompiled_pairs(s, sel, [])), 2)
            # auto: a foreign build (no union build of ours in the session) only warns
            s.cfg["fa_pair_policy"] = "auto"
            s.state = {}
            with mock.patch.object(flow, "chosen_bin", return_value="/install/bin"):
                self.assertEqual(len(flow.refuse_uncompiled_pairs(s, sel, [])), 2)

    def test_features_from_system_info_line_and_cmake_cache(self):
        line = ("system_info: n_threads = 8 (n_threads_batch = 8) / 24 | CUDA : ARCHS = 1200 | USE_GRAPHS = 1 | "
                "FA_QUANTS = f16-f16,q8_0-q8_0,q4_0-q4_0 | PEER_MAX_BATCH_SIZE = 128 | CPU : SSE3 = 1 | SSSE3 = 1 |")
        f = capabilities.parse_system_info(line)
        self.assertEqual(f["FA_QUANTS"], "f16-f16,q8_0-q8_0,q4_0-q4_0")
        self.assertEqual(f["ARCHS"], "1200")
        self.assertNotIn("SSE3", f)
        d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        os.makedirs(os.path.join(d, "bin"))
        with open(os.path.join(d, "CMakeCache.txt"), "w") as fh:
            fh.write("GGML_CUDA_FA_QUANTS:STRING=f16-f16;Q8_0-Q8_0\n")
        self.assertEqual(capabilities.cmake_cache_features(os.path.join(d, "bin")), {"FA_QUANTS": "f16-f16,q8_0-q8_0"})
        shutil.rmtree(d)

    def test_backend_features_registry_then_cache(self):
        reg = json.dumps({"CPU": {"AVX": "1"}, "CUDA": {"ARCHS": "1200", "FA_QUANTS": "f16-f16,q8_0-q8_0"}})
        with mock.patch.object(capabilities, "run", return_value=(0, reg + "\n", "")):
            r = capabilities.backend_features("/x/bin")
        self.assertEqual((r["source"], r["features"]["FA_QUANTS"]), ("backend registry", "f16-f16,q8_0-q8_0"))
        with mock.patch.object(capabilities, "run", return_value=(1, "", "boom")):
            self.assertEqual(capabilities.backend_features("/nonexistent/bin")["source"], "none")


class TLongctxPlan(unittest.TestCase):
    """longctx.plan: limits per KV option, YaRN toggle states, Pareto reduction, nearest feasible context (P1a-T05a).
    A synthetic 9B-like fixture: native 262144, YaRN factor 4 from 262144, invented slopes."""
    GIB = 1 << 30
    FACTS = {"native_ctx": 262144, "extension": {"type": "yarn", "factor": 4.0, "orig_ctx": 262144}}
    BUD = {"vram_bytes": 8 * GIB, "vram_margin_bytes": GIB // 5, "vram_unaccounted_bytes": GIB // 2, "ram_bytes": 4 * GIB}

    @staticmethod
    def opt(k, v, vram_pt, ram_pt=0, nkvo=False, bias=False, **kw):
        o = {"key": "%s-%s%s%s" % (k, v, "+bias" if bias else "", "+nkvo" if nkvo else ""), "k": k, "v": v, "bias": bias,
             "nkvo": nkvo, "coverage": "compiled", "args": ["-ctk", k, "-ctv", v], "vram_per_token": vram_pt,
             "ram_per_token": ram_pt, "fixed_vram": 0, "fixed_ram": 0, "model_vram": 5 * (1 << 30), "compute_vram": 1 << 29,
             "model_ram": 0, "compute_ram": 0}
        o.update(kw)
        return o

    def options(self):
        return [self.opt("q8_0", "q8_0", 3000), self.opt("q4_0", "q4_0", 1500),
                self.opt("f16", "f16", 8000, ram_pt=0)]

    def test_yarn_on_goes_past_native_when_memory_allows(self):
        r = longctx.plan(self.options(), self.FACTS, {"yarn": "on"}, self.BUD, model="m")
        by = {c["option"]: c for c in r["configs"]}
        self.assertEqual(by["q4_0-q4_0"]["ctx"], 1048576)       # capped by orig x factor, memory would allow ~1.2M
        self.assertTrue(by["q4_0-q4_0"]["yarn"])
        self.assertIn("--rope-scaling", by["q4_0-q4_0"]["flags"])
        self.assertEqual(by["q4_0-q4_0"]["name"], "m@long-1024k-yarn")
        self.assertEqual(by["q4_0-q4_0"]["bound_by"], "the stated extension")
        self.assertTrue(0 < by["q8_0-q8_0"]["ctx"] < 1048576 and by["q8_0-q8_0"]["bound_by"] == "VRAM")
        self.assertNotIn("f16-f16", by)                          # 8000 B/token: below native, same as the plain state
        self.assertIsNone(by["q4_0-q4_0"]["kld_cost"])
        self.assertIsNone(by["q4_0-q4_0"]["retrieval_verdict"])

    def test_toggle_off_never_exceeds_native_and_has_no_rope_flags(self):
        r = longctx.plan(self.options(), self.FACTS, {"yarn": "off"}, self.BUD, model="m")
        self.assertTrue(r["configs"])
        for c in r["configs"]:
            self.assertFalse(c["yarn"])
            self.assertLessEqual(c["ctx"], 262144)
            self.assertNotIn("--rope-scaling", c["flags"])
            self.assertNotIn("yarn", c["name"])

    def test_both_states_and_pareto(self):
        r = longctx.plan(self.options(), self.FACTS, {"yarn": ["off", "on"]}, self.BUD, model="m")
        off = [c for c in r["configs"] if not c["yarn"]]
        self.assertEqual(sorted(c["option"] for c in off), ["f16-f16", "q8_0-q8_0"])   # q4_0: same ctx as q8_0, fewer bits
        self.assertTrue(any(d["option"] == "q4_0-q4_0" and d["by"] == "q8_0-q8_0" for d in r["dropped"]))
        self.assertEqual(sorted(c["option"] for c in r["configs"] if c["yarn"]), ["q4_0-q4_0", "q8_0-q8_0"])

    def test_ram_budget_binds_nkvo(self):
        o = [self.opt("q8_0", "q8_0", 0, ram_pt=2000, nkvo=True, model_vram=1 << 30)]
        r = longctx.plan(o, self.FACTS, {"yarn": "on"}, dict(self.BUD, ram_bytes=self.GIB), model="m")
        c = r["configs"][0]
        self.assertEqual(c["bound_by"], "RAM budget")
        self.assertEqual(c["ctx"], (self.GIB // 2000) // 1024 * 1024)

    def test_request_above_max_reports_nearest_feasible(self):
        r = longctx.plan(self.options(), self.FACTS, {"yarn": "off"}, dict(self.BUD, requests=[100000, 600000]), model="m")
        self.assertEqual([x["request"] for x in r["infeasible_requests"]], [600000])
        self.assertEqual(r["infeasible_requests"][0]["nearest_feasible"], 262144)
        self.assertEqual(r["infeasible_requests"][0]["bound_by"], "native context")
        r = longctx.plan(self.options(), self.FACTS, {"yarn": "on"}, dict(self.BUD, requests=[2000000]), model="m")
        self.assertEqual(r["infeasible_requests"][0]["nearest_feasible"], 1048576)

    def test_skipped_option_and_nothing_fits(self):
        o = [{"key": "q4_0-q4_0+bias", "k": "q4_0", "v": "q4_0", "bias": True, "nkvo": False, "skipped": "no bias file"},
             self.opt("f16", "f16", 8000, model_vram=9 * (1 << 30))]
        r = longctx.plan(o, self.FACTS, {"yarn": "on"}, dict(self.BUD, requests=[4096]), model="m")
        self.assertEqual(r["configs"], [])
        self.assertEqual(len(r["skipped"]), 2)
        self.assertIsNone(r["infeasible_requests"][0]["nearest_feasible"])

    def test_name_collision_and_separator(self):
        o = [self.opt("q8_0", "q8_0", 3000), self.opt("q8_0", "q8_0", 3000, nkvo=True, ram_pt=0)]
        o[1]["key"] = "q8_0-q8_0+nkvo"
        r = longctx.plan(o, self.FACTS, {"yarn": "off"}, self.BUD, cfg={"preset_separator": "~"}, model="m")
        self.assertTrue(all(c["name"].startswith("m~long-256k") for c in r["configs"]))


class TContextPlanIntegration(unittest.TestCase):
    """flow.context_plan / step_context_plan (recommend --dry) and the plan fields (P1a-T05b). Invented slopes; no model is loaded."""
    GIB = 1 << 30
    FACTS = {"native_ctx": 262144, "arch": "x", "rope_scaling": {"type": "yarn", "factor": 4.0, "original_context_length": 262144}}
    PROF = {"gpus": [{"vendor": "NVIDIA", "measured": {"vram_free_mib_with_context": 8192}}]}

    def setUp(self):
        p = mock.patch.object(flow.common, "cgroup_memory", return_value=None)
        p.start()
        self.addCleanup(p.stop)

    def _s(self, w, ram=None):
        st = {"ram_budget": {"budget_bytes": ram}} if ram else {}
        return types.SimpleNamespace(work=w, cfg={"vram_margin_frac": 0.02, "min_ctx": 16384, "yarn": "on", "yarn_scale_policy": "ratio",
                                                  "yarn_scale_step": 0.5, "ctx_round": 1024, "preset_separator": "@"},
                                     state=st, profile=lambda: self.PROF, save=lambda: None)

    @staticmethod
    def _rec(extra=(), dry=True):
        o = TLongctxPlan.opt
        opts = [o("q8_0", "q8_0", 3000), o("q4_0", "q4_0", 1500, coverage="needs build coverage"),
                {"key": "f8_e4m3-f8_e4m3", "k": "f8_e4m3", "v": "f8_e4m3", "bias": False, "nkvo": False,
                 "skipped": "dry run failed: Inappropriate ioctl\nterminate called\n  what():  failed to create llama_context from model\n"},
                {"key": "q4_0-q4_0+bias", "k": "q4_0", "v": "q4_0", "bias": True, "nkvo": False,
                 "skipped": "no KV bias file cached for this model and build (run the kv-bias step first)"}] + list(extra)
        return {"kv_slopes": {"options": opts}, "kv_slopes_dry": dry}

    def test_plan_lists_skipped_options_with_one_line_reasons(self):
        with tempfile.TemporaryDirectory() as w:
            p = flow.context_plan(self._s(w), "m", self.FACTS, self._rec())
        self.assertTrue(p["dry"])
        why = {x["option"]: x["reason"] for x in p["skipped"]}
        self.assertEqual(why["f8_e4m3-f8_e4m3"], "dry run failed: failed to create llama_context from model")
        self.assertIn("kv-bias step", why["q4_0-q4_0+bias"])
        self.assertTrue(all("\n" not in r for r in why.values()))
        self.assertGreater(p["max_ctx"], 262144)
        self.assertEqual(p["max_option"], "q4_0-q4_0")
        c = next(c for c in p["configs"] if c["option"] == "q4_0-q4_0" and c["yarn"])
        self.assertEqual((c["coverage"], c["kv_bytes"]), ("needs build coverage", 1500 * c["ctx"]))

    def test_no_slopes_is_an_error_record_not_a_crash(self):
        with tempfile.TemporaryDirectory() as w:
            p = flow.context_plan(self._s(w), "m", self.FACTS, {"stages": {}})
        self.assertIn("no KV slopes", p["error"])

    def test_dry_dump_fields(self):
        with tempfile.TemporaryDirectory() as w:
            for n, rec in (("a", self._rec()), ("b", {"stages": {}})):
                os.makedirs(os.path.join(w, "runtune", n))
                json.dump(rec, open(os.path.join(w, "runtune", n, "runtune.json"), "w"))
            ts = [{"name": n, "path": "/%s.gguf" % n, "facts": self.FACTS} for n in ("a", "b", "c")]
            out = flow.step_recommend(self._s(w, ram=3 * self.GIB), dry=True, targets=ts, plan_out=os.path.join(w, "plan.json"))
            on_disk = json.load(open(os.path.join(w, "plan.json")))
        self.assertEqual(on_disk["max_planned_ctx"], out["max_planned_ctx"])
        self.assertIsInstance(on_disk["kv_bytes_at_max_planned_ctx"], int)
        self.assertEqual(on_disk["kv_bytes_at_max_planned_ctx"], 1500 * on_disk["max_planned_ctx"])
        self.assertEqual(on_disk["ram_budget_bytes"], 3 * self.GIB)
        self.assertEqual(on_disk["max_planned_model"], "a")
        self.assertIn("error", on_disk["models"]["b"])
        self.assertIn("error", on_disk["models"]["c"])            # no record at all

    def test_ram_budget_zero_when_not_measured(self):
        with tempfile.TemporaryDirectory() as w:
            os.makedirs(os.path.join(w, "runtune", "a"))
            json.dump(self._rec(), open(os.path.join(w, "runtune", "a", "runtune.json"), "w"))
            out = flow.step_recommend(self._s(w), dry=True, targets=[{"name": "a", "path": "/a", "facts": self.FACTS}],
                                      plan_out=os.path.join(w, "plan.json"))
        self.assertEqual(out["ram_budget_bytes"], 0)
        self.assertFalse(out["models"]["a"]["budgets"]["ram_budget_measured"])

    def test_nothing_fits_gives_zero_not_a_crash(self):
        with tempfile.TemporaryDirectory() as w:
            s = self._s(w)
            s.profile = lambda: {"gpus": []}
            p = flow.context_plan(s, "m", self.FACTS, self._rec())
        self.assertEqual((p["max_ctx"], p["configs"]), (0, []))
        self.assertTrue(p["infeasible_requests"])

    def test_extension_makes_yarn_configs_above_native(self):
        ext = {"type": "yarn", "factor": 4.0, "orig_ctx": 262144, "kind": "card"}
        facts = {"native_ctx": 262144, "arch": "x"}
        with tempfile.TemporaryDirectory() as w:
            s = self._s(w, ram=64 * self.GIB)
            p = flow.context_plan(s, "m", facts, self._rec(), ext)
            self.assertEqual(p["extension_source"], "card")
            y = [c for c in p["configs"] if c["yarn"]]
            self.assertTrue(y)
            self.assertTrue(all(c["above_native"] and c["yarn_scale"] <= 4.0 and "--rope-scaling" in c["flags"] for c in y))
            self.assertTrue(all(not c["above_native"] for c in p["configs"] if not c["yarn"]))
            self.assertLessEqual(max(c["ctx"] for c in p["configs"] if not c["yarn"]), 262144)
            q = flow.context_plan(s, "m", facts, self._rec(), None)
            self.assertEqual((q["extension_source"], q["max_ctx"]), ("none", 262144))
            # config requirements name the extension; a model that is native-wide never gets YaRN
            s.cfg["requirements"] = {"m": {"extension": ext}}
            self.assertEqual(flow.context_plan(s, "m", facts, self._rec())["extension_source"], "config requirements")
            self.assertFalse([c for c in flow.context_plan(s, "m", dict(facts, native_ctx=1048576), self._rec(), ext)["configs"] if c["yarn"]])

    def test_extension_from_models_step_by_local_variant(self):
        with tempfile.TemporaryDirectory() as w:
            s = self._s(w)
            mp = os.path.join(w, "models.json")
            json.dump({"bases": {"A/B": {"specs": {"extension": {"factor": 4.0, "orig_ctx": 100, "kind": "card"}},
                                         "variants": [{"local": "/x/m.gguf"}]}}}, open(mp, "w"))
            s.state["models"] = mp
            self.assertEqual(flow.extension_for(s, "m", "/x/m.gguf")[1], "card (models step, A/B)")
            self.assertEqual(flow.extension_for(s, "m", "/x/other.gguf"), (None, None))

    def test_compiled_option_ranks_first_and_max_ctx_compiled(self):
        o = TLongctxPlan.opt
        rec = {"kv_slopes": {"options": [o("bf16", "bf16", 3000, coverage="needs build coverage"), o("f16", "f16", 3000),
                                         o("q4_0", "q4_0", 600, coverage="needs build coverage")]}}
        with tempfile.TemporaryDirectory() as w:
            p = flow.context_plan(self._s(w), "m", {"native_ctx": 262144, "arch": "x"}, rec)
        self.assertEqual((p["max_option"], p["max_coverage"]), ("f16-f16", "compiled"))     # native cap: ties go to the compiled option
        self.assertEqual(p["max_option_compiled"], "f16-f16")
        self.assertLessEqual(p["max_ctx_compiled"], p["max_ctx"])
        tie = flow._best([{"ctx": 5, "coverage": "needs build coverage", "kv_bits": 16.0, "option": "a"},
                          {"ctx": 5, "coverage": "compiled", "kv_bits": 16.0, "option": "b"}])
        self.assertEqual(tie["option"], "b")

    def test_ram_budget_provenance_and_staleness(self):
        with tempfile.TemporaryDirectory() as w:
            s = self._s(w)
            self.assertFalse(flow.ram_budget_info(s)["measured"])
            self.assertIn("RAM not checked", flow.ram_budget_info(s)["note"])
            p = flow.context_plan(s, "m", self.FACTS, self._rec())
            self.assertFalse(p["budgets"]["ram_checked"])
            s.state["ram_budget"] = {"budget_bytes": 5, "at": "T", "limited_by": "cgroup /u",
                                     "cgroup": {"cgroup": "/u", "high_bytes": 10, "max_bytes": 12, "limit_bytes": 10}}
            now = {"levels": [{"cgroup": "/u", "high_bytes": 10, "max_bytes": 12, "limit_bytes": 10, "room_bytes": 1}]}
            with mock.patch.object(flow.common, "cgroup_memory", return_value=now):
                self.assertFalse(flow.ram_budget_info(s)["stale"])
            now["levels"][0]["high_bytes"] = 99
            with mock.patch.object(flow.common, "cgroup_memory", return_value=now):
                i = flow.ram_budget_info(s)
            self.assertTrue(i["stale"])
            self.assertEqual((i["at"], i["limited_by"]), ("T", "cgroup /u"))
            self.assertIn("STALE", i["note"])

    def test_dry_dump_carries_staleness_and_provenance(self):
        with tempfile.TemporaryDirectory() as w:
            os.makedirs(os.path.join(w, "runtune", "a"))
            json.dump(dict(self._rec(), path="/a.gguf"), open(os.path.join(w, "runtune", "a", "runtune.json"), "w"))
            s = self._s(w)
            s.state["ram_budget"] = {"budget_bytes": 3 * self.GIB, "at": "T", "cgroup": {"cgroup": "/u", "high_bytes": 1, "max_bytes": 2}}
            now = {"levels": [{"cgroup": "/u", "high_bytes": 9, "max_bytes": 2, "limit_bytes": 2, "room_bytes": 1}]}
            with mock.patch.object(flow.common, "cgroup_memory", return_value=now):
                out = flow.step_recommend(s, dry=True, targets=[{"name": "a", "path": "/a.gguf", "facts": self.FACTS}],
                                          plan_out=os.path.join(w, "plan.json"))
        self.assertTrue(out["ram_budget_stale"])
        self.assertEqual(out["ram_budget_at"], "T")
        self.assertTrue(out["warnings"])
        self.assertIn("max_planned_ctx_compiled", out)
        with self.assertRaises(SystemExit):
            flow.step_context_plan(self._s("/nonexistent"), [], "/nonexistent/p.json")

    def test_pageable_weights_overflow_instead_of_rejecting(self):
        o = TLongctxPlan.opt
        big = {"model_ram": 20 * self.GIB}
        rec = {"kv_slopes": {"options": [o("q8_0", "q8_0", 3000, **big), o("q8_0", "q8_0", 0, ram_pt=3000, nkvo=True, **big),
                                         o("q4_0", "q4_0", 1500, model_ram=0)]}}
        with tempfile.TemporaryDirectory() as w:
            p = flow.context_plan(self._s(w, ram=3 * self.GIB), "m", {"native_ctx": 262144, "arch": "x"}, rec)
        by = {c["option"]: c for c in p["configs"] + p["dropped"]}
        self.assertEqual(by["q8_0-q8_0"]["ssd_overflow_bytes"], 17 * self.GIB)
        self.assertIn("weights paged from SSD: slow", by["q8_0-q8_0"]["notes"])
        self.assertGreater(by["q8_0-q8_0+nkvo"]["ssd_overflow_bytes"], 17 * self.GIB)       # KV in RAM adds to it
        self.assertGreater(by["q8_0-q8_0+nkvo"]["ctx"], 0)
        self.assertEqual(by["q4_0-q4_0"]["ssd_overflow_bytes"], 0)
        names = [c["option"] for c in p["configs"]]
        self.assertLess(names.index("q4_0-q4_0"), names.index("q8_0-q8_0"))                    # no overflow first
        self.assertFalse([x for x in p["skipped"] if "RAM" in x["reason"]])

    def test_fit_table_and_recommendation_paths(self):
        with tempfile.TemporaryDirectory() as w:
            os.makedirs(os.path.join(w, "runtune", "other"))
            json.dump(dict(self._rec(), path="/models/f.gguf"), open(os.path.join(w, "runtune", "other", "runtune.json"), "w"))
            s = self._s(w, ram=8 * self.GIB)
            self.assertEqual(flow.local_record(s, "/models/f.gguf")[0], "other")
            self.assertEqual(flow.local_record(s, "/models/none.gguf"), (None, None))
            rec = {"specs": {"extension": {"factor": 4.0, "orig_ctx": 262144, "kind": "card"}},
                   "variants": [{"local": "/models/f.gguf", "fit": {"tier": "vram"}}, {"local": None, "fit": {}}, {"error": "x"}]}
            with mock.patch.object(modelsflow.gguf, "read_local", return_value={}), \
                    mock.patch.object(modelsflow.modelinfo, "facts_from_header", return_value=self.FACTS):
                modelsflow.attach_context_plans(s, rec)
                self.assertEqual(rec["variants"][0]["fit"]["context_plan"]["extension_source"], "card")
                self.assertNotIn("context_plan", rec["variants"][1]["fit"])
                self.assertIsNone(recommend._context_plan(s, None, []))
                self.assertIsNone(recommend._context_plan(s, "/models/nope.gguf", []))
                r = recommend._context_plan(s, "/models/f.gguf", [], rec["specs"]["extension"])
            self.assertEqual(r["model"], "other")
            self.assertGreater(r["max_ctx"], 262144)

    def test_headline_prefers_configs_that_fit_ram(self):
        o = TLongctxPlan.opt
        g = {"model_ram": 2 * self.GIB}
        rec = {"kv_slopes": {"options": [o("q8_0", "q8_0", 100000, **g), o("q4_0", "q4_0", 0, ram_pt=6000, nkvo=True, **g)]}}
        with tempfile.TemporaryDirectory() as w:
            os.makedirs(os.path.join(w, "runtune", "a"))
            json.dump(dict(rec, path="/a.gguf"), open(os.path.join(w, "runtune", "a", "runtune.json"), "w"))
            s = self._s(w, ram=3 * self.GIB)
            p = flow.context_plan(s, "a", {"native_ctx": 262144, "arch": "x"}, rec)
            out = flow.step_recommend(s, dry=True, targets=[{"name": "a", "path": "/a.gguf", "facts": {"native_ctx": 262144, "arch": "x"}}],
                                      plan_out=os.path.join(w, "plan.json"))
        self.assertEqual(p["max_option"], "q8_0-q8_0")
        self.assertEqual(p["max_ssd_overflow_bytes"], 0)
        self.assertGreater(p["max_ctx_with_overflow"], p["max_ctx"])
        self.assertEqual(p["max_option_with_overflow"], "q4_0-q4_0+nkvo")
        self.assertGreater(p["max_overflow_bytes_with_overflow"], 0)
        self.assertEqual((out["max_planned_ctx"], out["max_planned_ctx_ssd_overflow_bytes"]), (p["max_ctx"], 0))
        self.assertEqual(out["max_planned_ctx_with_overflow"], p["max_ctx_with_overflow"])
        self.assertGreater(out["max_planned_ssd_overflow_bytes_with_overflow"], 0)
        # when nothing fits RAM the overflow config is the headline and says so
        rec2 = {"kv_slopes": {"options": [o("q8_0", "q8_0", 100000, model_ram=20 * self.GIB)]}}
        with tempfile.TemporaryDirectory() as w:
            q = flow.context_plan(self._s(w, ram=3 * self.GIB), "b", {"native_ctx": 262144, "arch": "x"}, rec2)
        self.assertGreater(q["max_ssd_overflow_bytes"], 0)
        self.assertEqual(q["max_ctx"], q["max_ctx_with_overflow"])

    def test_card_longer_than_the_file_is_refused(self):
        ext = {"type": "yarn", "factor": 4.0, "orig_ctx": 262144, "kind": "card"}
        with tempfile.TemporaryDirectory() as w:
            p = flow.context_plan(self._s(w, ram=64 * self.GIB), "m", {"native_ctx": 131072, "arch": "x"}, self._rec(), ext)
        self.assertIn("refused", p["extension_source"])
        self.assertIn("exceeds the file's native context 131072", p["extension_source"])
        self.assertFalse([c for c in p["configs"] + p["dropped"] if c["yarn"]])
        self.assertLessEqual(p["max_ctx"], 131072)

    def test_extension_from_gguf_base_model_repo_url(self):
        ext = {"factor": 4.0, "orig_ctx": 262144, "kind": "card"}
        with tempfile.TemporaryDirectory() as w:
            s = self._s(w)
            mp = os.path.join(w, "models.json")
            bases = {"Q/M-1": {"specs": {"extension": ext}, "variants": []}, "Q/Other": {"specs": {"extension": {"factor": 2}}, "variants": []}}
            json.dump({"bases": bases}, open(mp, "w"))
            s.state["models"] = mp
            kv = {"kv": {"general.base_model.0.repo_url": "https://huggingface.co/Q/M-1"}}
            with mock.patch.object(flow.gguf, "read_local", return_value=kv):
                self.assertEqual(flow.extension_for(s, "m", "/x/q.gguf"), (ext, "card (models step, Q/M-1)"))
            with mock.patch.object(flow.gguf, "read_local", return_value={"kv": {"general.base_model.0.repo_url": "https://huggingface.co/Z/None"}}):
                self.assertEqual(flow.extension_for(s, "m", "/x/q.gguf"), (None, None))


class THFOffline(unittest.TestCase):
    """hf_offline: the cache is the only source; nothing opens a URL (no network in these tests)."""

    @staticmethod
    def _fill(hf, path, data, age_s=0, params=None):
        url = "https://huggingface.co" + path
        if params:
            import urllib.parse
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params, doseq=True)
        cp = hf._cache_path(url)
        with open(cp, "w") as f:
            json.dump(data, f)
        import time as _t
        old = _t.time() - age_s
        os.utime(cp, (old, old))

    def test_offline_hit_ignores_ttl(self):
        from opt import hf as hfmod
        with tempfile.TemporaryDirectory() as d, mock.patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            hf = hfmod.HF(os.path.join(d, "hfc"), min_gap_s=0, ttl_s=10, offline=True)
            self._fill(hf, "/api/collections/x/y", {"items": [1]}, age_s=100000)
            self.assertEqual(hf.collection("x/y"), {"items": [1]})
            self._fill(hf, "/x/r/resolve/main/config.json", {"a": 1}, age_s=100000)
            self.assertEqual(hf.raw_json("x/r", "config.json"), {"a": 1})
            self.assertEqual(hf.stats["cache_hits"], 2)
            fresh = hfmod.HF(os.path.join(d, "hfc"), min_gap_s=0, ttl_s=10)
            self.assertFalse(fresh.offline)

    def test_offline_miss_is_an_error_without_network(self):
        from opt import hf as hfmod
        with tempfile.TemporaryDirectory() as d, mock.patch("urllib.request.urlopen", side_effect=AssertionError("network")), \
                mock.patch("urllib.request.build_opener", side_effect=AssertionError("network")):
            hf = hfmod.HF(os.path.join(d, "hfc"), min_gap_s=0, offline=True)
            with self.assertRaises(hfmod.HFError) as c:
                hf.model_info("o/r")
            self.assertEqual(c.exception.code, "offline")
            self.assertIn("o/r", str(c.exception))
            self.assertIn("not in the HF cache", str(c.exception))
            with self.assertRaises(hfmod.HFError):
                hf.read_range("o/r", "f.gguf", "main", 0, 10)
            self.assertIsNone(hf.raw_json("o/r", "config.json"))
            hf._token = "secret"
            self.assertEqual(hf.check_token(), "anonymous")        # no whoami request

    def test_offline_header_and_text_from_cache(self):
        from opt import hf as hfmod
        with tempfile.TemporaryDirectory() as d, mock.patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            hf = hfmod.HF(os.path.join(d, "hfc"), min_gap_s=0, offline=True)
            an = models.Analyzer(hf, d)
            self.assertEqual(an._small_text("o/r", "README.md", "main"), "")
            self.assertEqual(os.listdir(os.path.join(d, "hf_cache")).count("gguf_skip.json"), 0)
            key = __import__("hashlib").sha1(b"o/r|main|f.gguf").hexdigest()[:20]
            with open(os.path.join(an.hdr_dir, key + ".json"), "w") as f:
                json.dump({"file_size": 5, "data_start": 1}, f)
            self.assertEqual(an.remote_header("o/r", "main", [("f.gguf", 5, None)])["file_size"], 5)
            with self.assertRaises(hfmod.HFError):
                an.remote_header("o/r", "main", [("other.gguf", 5, None)])

    def test_cli_exit_2_on_offline_miss(self):
        import runpy
        from opt import hf as hfmod
        with tempfile.TemporaryDirectory() as d:
            argv = ["optimize.py", "--work-dir", d, "--hf-offline", "--batch", "--allow-in-tree", "models", "--refit"]
            seen = {}

            def boom(cmd, s, args, targets):
                seen["offline"] = s.cfg["hf_offline"]
                raise hfmod.HFError("offline", "https://huggingface.co/api/models/o/r")
            sys_path = list(sys.path)
            with mock.patch.object(sys, "argv", argv), mock.patch("opt.steps.resolve_targets", return_value=[]), \
                    mock.patch("opt.store.init"):
                mod = runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "optimize.py"),
                                     run_name="optimize_under_test")
                with mock.patch.dict(mod["main"].__globals__, {"_run": boom}):
                    with self.assertRaises(SystemExit) as c, mock.patch("sys.stderr", new=io.StringIO()) as err:
                        mod["main"]()
            sys.path[:] = sys_path
            self.assertEqual(c.exception.code, 2)
            self.assertTrue(seen["offline"])
            self.assertIn("not in the HF cache", err.getvalue())


class FakeLlamaServer:
    """A fake llama-server on a local port: /tokenize (words and punctuation), /v1/chat/completions that answers from the needle
    sentences in the prompt (mode "ok"), with an empty content and a reasoning text ("think"), or a wrong number ("wrong")."""
    def __init__(self, mode="ok", tps=2000.0):
        import http.server
        import threading
        outer = self
        self.mode, self.tps, self.bodies = mode, tps, []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    out, code = {"tokens": list(range(len(re.findall(r"\w+|[^\w\s]", body["content"]))))}, 200
                elif self.path == "/v1/chat/completions":
                    outer.bodies.append(body)
                    out, code = outer.answer(body), 200
                else:
                    out, code = {"error": "not found"}, 404
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def answer(self, body):
        prompt = body["messages"][0]["content"]
        m = re.search(r"access code for (\w+ \w+)[?,]", prompt.split("\n\n")[-1])
        vals = re.findall(r"The access code for %s is (\d+)\." % re.escape(m.group(1)), prompt)
        text = ", ".join(vals)
        msg = {"content": text}
        if self.mode == "think":
            msg = {"content": "", "reasoning_content": "let me think about " + text}
        elif self.mode == "wrong":
            msg = {"content": "1234567"}
        n = len(re.findall(r"\w+|[^\w\s]", prompt))
        return {"choices": [{"message": msg, "finish_reason": "stop"}], "timings": {"prompt_n": n, "prompt_per_second": self.tps}}

    # the bench.Server surface stage_l uses
    def url(self, path):
        return "http://127.0.0.1:%d%s" % (self.port, path)

    def post(self, path, body, timeout=900):
        import urllib.request
        req = urllib.request.Request(self.url(path), data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def alive(self):
        return True

    def wait_exit(self, timeout=30):
        return False

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class TLongCheck(unittest.TestCase):
    CFG = {"retrieval_depths": [0.1, 0.9], "retrieval_tasks": ["single", "multikey", "multivalue"], "retrieval_request_timeout_s": 30}

    def run_grid(self, mode="ok", **kw):
        fake = FakeLlamaServer(mode)
        try:
            return runtune.stage_l(fake, dict(self.CFG, **kw.pop("cfg", {})), kw.pop("ctx", 1200), 600, **kw), fake
        finally:
            fake.close()

    def test_grid_has_a_cell_per_task_length_depth(self):
        g, fake = self.run_grid()
        self.assertEqual(g["lengths"], [472, 1072])
        self.assertEqual(g["n_items"], 2 * 3 * 2)
        self.assertEqual(len(g["cells"]), 12)
        self.assertTrue(all(c["pass"] is True for c in g["cells"]), [c for c in g["cells"] if not c["pass"]])
        self.assertEqual({(c["task"], c["length"], c["depth"]) for c in g["cells"]},
                         {(t, n, d) for t in ("single", "multikey", "multivalue") for n in (472, 1072) for d in (0.1, 0.9)})
        for key in ("duration_s", "measured_prefill_tps", "n_items", "budget_margin"):
            self.assertIn(key, g)
        self.assertEqual(g["budget_margin"], 0.5)
        self.assertEqual(g["measured_prefill_tps"], 2000.0)
        self.assertTrue(g["verdict"][472]["ok"] and g["verdict"][1072]["ok"])
        self.assertTrue(g["thinking_off_ok"])
        b = fake.bodies[0]                                   # greedy, thinking off, no prompt cache, small answer budget
        self.assertEqual((b["temperature"], b["top_k"], b["max_tokens"], b["cache_prompt"]), (0, 1, 64, False))
        self.assertEqual(b["chat_template_kwargs"], {"enable_thinking": False})

    def test_wrong_answers_fail_the_length(self):
        g, _ = self.run_grid("wrong")
        self.assertTrue(all(c["pass"] is False for c in g["cells"]))
        self.assertFalse(g["verdict"][472]["ok"])
        self.assertEqual(g["cells"][0]["answer"], "1234567")

    def test_thinking_not_off_is_recorded(self):
        g, _ = self.run_grid("think")
        self.assertFalse(g["thinking_off_ok"])
        self.assertTrue(all(c["pass"] is False and c["reasoning_chars"] > 0 for c in g["cells"]))

    def test_budget_skips_items_instead_of_failing_them(self):
        # 472-token prompts at 10 tok/s take ~47 s each: with a 60 s budget only the first item fits
        fake = FakeLlamaServer("ok", tps=10.0)
        try:
            g = runtune.stage_l(fake, dict(self.CFG), 1200, 600, budget_s=60)
        finally:
            fake.close()
        ran = [c for c in g["cells"] if c["pass"] is not None]
        self.assertEqual(len(ran), 1)
        self.assertEqual(g["n_items"], 12)
        self.assertTrue(all(c["skipped"] == "budget" for c in g["cells"] if c["pass"] is None))
        self.assertTrue(g["budget_exhausted"])
        self.assertIsNone(g["verdict"])                       # an incomplete grid has no verdict

    def test_server_args_with_tools_agent_mcp_or_connect_are_refused(self):
        for bad in (["--tools", "x"], ["--tools=all"], ["--ui-mcp-proxy"], ["--agent"], ["--mcp-config", "f"], ["--connect=h"]):
            with self.assertRaises(ValueError, msg=str(bad)):
                runtune.refuse_server_args(["-c", 4096] + bad)
        runtune.refuse_server_args(["-c", 4096, "-ctk", "q8_0", "-m", "/models/mcp-tools/x.gguf"])   # values are not options
        with mock.patch.object(runtune.bench, "Server", side_effect=AssertionError("server started")):
            with self.assertRaises(ValueError):
                runtune.run_long_check("/bin", "/m.gguf", ["--tools", "x"], {}, self.CFG, 1200, 600, 1, None, "n", "/nonexistent/o.json")

    def test_run_long_check_writes_the_grid(self):
        fake = FakeLlamaServer()

        class Srv:
            def __init__(self, *a, **k):
                self.vs, self.failure = None, None

            def __enter__(self):
                return types.SimpleNamespace(url=fake.url, post=fake.post, alive=fake.alive, wait_exit=fake.wait_exit,
                                             ready=lambda timeout=0: True, vs=None, port=fake.port)

            def __exit__(self, *a):
                pass
        try:
            with tempfile.TemporaryDirectory() as d, mock.patch.object(runtune.bench, "Server", Srv):
                out = os.path.join(d, "g", "c.json")
                g = runtune.run_long_check("/bin", "/m.gguf", ["-c", 1200], {}, dict(self.CFG), 1200, 600, 1, None, "m@long-1k", out)
                with open(out) as f:
                    saved = json.load(f)
            self.assertEqual(saved["config"], "m@long-1k")
            self.assertEqual(len(saved["cells"]), 12)
            self.assertEqual(saved["args"], ["-c", "1200"])
            self.assertTrue(g["verdict"])
        finally:
            fake.close()

    def test_s1_prefixed_and_embedded_flag_names_are_refused(self):
        from opt import loadcheck
        for bad in ("--tools-runtime", "--allow-unauthenticated-tools=1", "--connect-code", "--Agent-mode", "-mcp", "--x-MCP-y=1"):
            self.assertTrue(loadcheck.refused_run_arg(bad), bad)
            with self.assertRaises(ValueError, msg=bad):
                runtune.refuse_server_args([bad])
        for ok in ("--no-warmup", "-ngl", "--cache-ram=0", "/models/agent/tools.gguf"):
            self.assertIsNone(loadcheck.refused_run_arg(ok), ok)

    def test_s2_env_routes_are_refused_and_scrubbed(self):
        from opt import bench
        for k in ("LLAMA_ARG_TOOLS", "LLAMA_ARG_MCP_CONFIG", "llama_arg_agent", "LLAMA_ARG_CONNECT_X"):
            with self.assertRaises(ValueError, msg=k):
                runtune.refuse_server_args(["-c", 1], {k: "1"})
        runtune.refuse_server_args(["-c", 1], {"LLAMA_ARG_CTX_SIZE": "4096", "TOOLS": "1"})
        with mock.patch.dict(os.environ, {"LLAMA_ARG_TOOLS": "all", "LLAMA_ARG_N_GPU_LAYERS": "9"}):
            env = bench.run_env({}, None)
        self.assertNotIn("LLAMA_ARG_TOOLS", env)
        self.assertEqual(env["LLAMA_ARG_N_GPU_LAYERS"], "9")
        with mock.patch.object(runtune.bench, "Server", side_effect=AssertionError("server started")):
            with self.assertRaises(ValueError):
                runtune.run_long_check("/bin", "/m.gguf", ["-c", 1], {"LLAMA_ARG_MCP": "x"}, self.CFG, 1200, 600, 1, None, "n", "/x.json")

    def test_s3_any_reasoning_means_thinking_not_off(self):
        fake = FakeLlamaServer("ok")
        real = fake.answer
        n = [0]

        def mixed(body):
            n[0] += 1
            r = real(body)
            if n[0] == 3:
                r["choices"][0]["message"]["reasoning_content"] = "hmm"
            return r
        fake.answer = mixed
        try:
            g = runtune.stage_l(fake, dict(self.CFG), 1200, 600)
        finally:
            fake.close()
        self.assertFalse(g["thinking_off_ok"])

    def test_s4_item_error_is_neither_pass_nor_fail_and_fails_the_verdict(self):
        fake = FakeLlamaServer()
        try:
            g = runtune.stage_l(fake, dict(self.CFG, retrieval_depths=[0.5], retrieval_tasks=["single"]), 1200, 140)
        finally:
            fake.close()
        bad = [c for c in g["cells"] if c.get("error")]
        self.assertTrue(bad)
        self.assertTrue(all(c["pass"] is None for c in bad))
        self.assertEqual(g["n_errors"], len(bad))
        self.assertFalse(g["verdict"][bad[0]["length"]]["ok"])
        self.assertIn("counts them as failed", g["verdict_note"])        # N7: the grid says so

    def test_unknown_config_name_is_an_error(self):
        s = types.SimpleNamespace(cfg={"min_ctx": 600}, state={}, work="/nonexistent", profile=lambda: {})
        t = {"name": "m", "path": "/m.gguf", "facts": {}}
        with mock.patch.object(flow, "context_plan", return_value={"configs": [{"name": "m@long-1k"}]}):
            with self.assertRaises(ValueError) as cm:
                runtune.step_long_check(s, [t], bin_dir="/bin", names={"nope"})
        self.assertIn("nope", str(cm.exception))

    def test_ubatch_comes_from_verified_points_not_from_speed(self):
        rec = {"stages": {"C": [{"point": {"ub": 512, "kv": "q8_0", "tg": 99}, "verified": {"ctx": 8192}},
                                {"point": {"ub": 128, "kv": "q8_0", "tg": 1}, "verified": {"ctx": 8192}},
                                {"point": {"ub": 256, "kv": "q4_0", "tg": 50}, "verified": {"ctx": 65536}}], "A": []}}
        self.assertEqual(runtune.long_check_ub(rec, 4096, "q8_0")[:2], (128, {}))
        self.assertEqual(runtune.long_check_ub(rec, 4096, "q4_0")[:2], (256, {}))
        # N2: no literal fallback; the build's default, recorded as a fallback, else nothing
        with mock.patch.object(runtune.probe, "bench_default", return_value="512"):
            self.assertEqual(runtune.long_check_ub({}, 4096, "f16", "/bin"), (512, {}, "fallback: the build's default -ub"))
        with mock.patch.object(runtune.probe, "bench_default", return_value=None):
            self.assertIsNone(runtune.long_check_ub({}, 4096, "f16", "/bin")[0])


class TP1aT11Fixes(unittest.TestCase):
    """The P1a-T11 review findings (B1, S1-S5, nits): compute growth, verified plans, long-check arguments, build coverage,
    stale RAM budgets, the KLD environment, file YaRN, card-stated maximum contexts. Invented numbers; nothing is loaded."""
    GIB = 1 << 30
    MIB = 1 << 20
    BUD = {"vram_bytes": 8 * GIB, "vram_margin_bytes": GIB // 5, "vram_unaccounted_bytes": GIB // 2, "ram_bytes": None}
    EXT = {"native_ctx": 262144, "extension": {"type": "yarn", "factor": 4.0, "orig_ctx": 262144}}

    @staticmethod
    def proj(gpu, host=None):
        """A memory.project result: gpu/host = (model, context, compute) MiB."""
        d = {"CUDA0": dict(zip(("model_mib", "context_mib", "compute_mib"), gpu))}
        if host:
            d["Host"] = dict(zip(("model_mib", "context_mib", "compute_mib"), host))
        return {"ok": True, "devices": d, "stderr_tail": ""}

    # ---- B1: compute growth ---------------------------------------------------------------------------------------------
    def test_b1_compute_slopes_are_fitted_like_the_kv_columns(self):
        s = kvslope.slopes_from(self.proj((5000, 0, 300), (0, 200, 20)), self.proj((5000, 0, 1700), (0, 1600, 76)), 4096, 32768)
        self.assertAlmostEqual(s["compute_vram_per_token"], 1400.0 / 28672 * self.MIB, places=3)
        self.assertAlmostEqual(s["compute_vram_fixed"], (300 - 1400.0 / 28672 * 4096) * self.MIB, places=1)
        self.assertAlmostEqual(s["compute_ram_per_token"], 56.0 / 28672 * self.MIB, places=3)
        self.assertEqual(s["compute_vram"], 1700 * self.MIB)          # the old column (largest) is kept
        flat = kvslope.slopes_from(self.proj((5000, 100, 300)), self.proj((5000, 800, 280)), 4096, 32768)
        self.assertEqual((flat["compute_vram_per_token"], flat["compute_vram_fixed"]), (0, 300 * self.MIB))   # never negative

    def test_b1_nkvo_option_is_vram_bounded_when_compute_grows(self):
        o = TLongctxPlan.opt("q8_0", "q8_0", 0, ram_pt=2000, nkvo=True, model_vram=5 * self.GIB)
        self.assertIsNone(longctx.option_limits(o, self.BUD)["mem"])          # old record: no compute slope, unbounded
        o2 = dict(o, compute_vram_per_token=6000.0, compute_vram_fixed=300 * self.MIB)
        lim = longctx.option_limits(o2, self.BUD)
        self.assertEqual(lim["binding"], "VRAM")
        want = (longctx.vram_avail(self.BUD) - 5 * self.GIB - 300 * self.MIB) // 6000
        self.assertLess(want, 262144 * 4)
        self.assertEqual(lim["vram"], want)
        r = longctx.plan([o2], self.EXT, {"yarn": "on"}, self.BUD, model="m")
        self.assertEqual(r["configs"][0]["ctx"], want // 1024 * 1024)
        self.assertEqual(r["configs"][0]["bound_by"], "VRAM")
        self.assertTrue(r["configs"][0]["compute_growth"])
        self.assertFalse(r["warnings"])
        self.assertIn("compute growth", longctx.plan([o], self.EXT, {"yarn": "on"}, self.BUD, model="m")["warnings"][0])

    def test_b1_kept_configs_are_verified_rebound_or_dropped(self):
        GIB = self.GIB
        good = TLongctxPlan.opt("q4_0", "q4_0", 1500, ctx_points=[4096, 32768])
        fail = TLongctxPlan.opt("f16", "f16", 300, ctx_points=[4096, 32768], bias=True)       # its own Pareto group
        calls = []

        def verify(o, ctx, flags):
            calls.append((o["key"], ctx))
            if o["bias"]:
                return {"ok": False, "error": "dry run failed: boom"}
            # the real projection grows twice as fast as the slopes say beyond 32K (an unmodelled buffer)
            need = 5 * GIB + (1 << 29) + 1500 * ctx + 1500 * max(0, ctx - 32768)
            return {"ok": True, "vram_bytes": need, "ram_hard_bytes": 0, "model_ram_bytes": 0}
        r = longctx.plan([good, fail], self.EXT, {"yarn": "on"}, self.BUD, model="m", verify=verify)
        c = next(c for c in r["configs"] if c["option"] == "q4_0-q4_0")
        self.assertTrue(c["verified"])
        self.assertGreater(c["rebound_from"], c["ctx"])
        self.assertTrue(c["bound_by"].startswith("dry projection (VRAM)"))
        self.assertGreaterEqual(len(c["verify_log"]), 2)
        self.assertFalse(c["verify_log"][0]["fits"])
        self.assertTrue(c["verify_log"][-1]["fits"])
        self.assertLessEqual(c["verify_log"][-1]["vram_bytes"], longctx.vram_avail(self.BUD))
        d = next(d for d in r["dropped"] if d["option"] == "f16-f16+bias")
        self.assertIn("dry projection failed", d["dropped"])
        self.assertFalse([x for x in r["configs"] if x["option"] == "f16-f16+bias"])
        self.assertEqual(r["verification"]["unfit"], 1)
        self.assertGreaterEqual(r["verification"]["rebound"], 1)
        self.assertEqual(r["verification"]["projections"], len(calls))
        # never fits: dropped with the reason after the configured tries
        r2 = longctx.plan([good], self.EXT, {"yarn": "on"}, self.BUD, cfg={"plan_verify_tries": 2}, model="m",
                          verify=lambda o, ctx, f: {"ok": True, "vram_bytes": 99 * GIB, "ram_hard_bytes": 0})
        self.assertFalse([x for x in r2["configs"] if x["yarn"]])
        self.assertTrue(any("does not fit" in x.get("dropped", "") or "covers it" in x.get("dropped", "") for x in r2["dropped"]))

    def test_b1_context_plan_projects_with_the_slope_runs_arguments(self):
        o = TLongctxPlan.opt
        rec = {"kv_slopes": {"options": [o("q8_0", "q8_0", 3000)], "base_args": ["-ngl", "99", "-fa", "on", "-ub", "256"]}}
        seen = []

        def project(bin_dir, path, args):
            seen.append(list(args))
            return self.proj((5120, 100, 400), (0, 0, 10))
        with tempfile.TemporaryDirectory() as w:
            model = os.path.join(w, "m.gguf")
            with open(model, "wb") as f:
                f.write(b"GGUF")
            binp = os.path.join(w, "bin")
            os.makedirs(binp)
            open(os.path.join(binp, "llama-fit-params"), "w").close()
            rec["kv_slopes"]["bin_dir"] = binp
            s = TContextPlanIntegration._s(types.SimpleNamespace(PROF=TContextPlanIntegration.PROF), w)
            with mock.patch.object(flow.common, "cgroup_memory", return_value=None):
                p = flow.context_plan(s, "m", {"native_ctx": 262144, "arch": "x"}, rec, path=model, project=project)
                q = flow.context_plan(s, "m", {"native_ctx": 262144, "arch": "x"}, dict(rec, kv_slopes=dict(rec["kv_slopes"], bin_dir=w)),
                                      path=model, project=project)
        c = p["configs"][0]
        self.assertTrue(c["verified"])
        self.assertEqual((c["ub"], c["base_args"]), (256, ["-ngl", "99", "-fa", "on", "-ub", "256"]))
        self.assertEqual(seen[0][:6], ["-ngl", "99", "-fa", "on", "-ub", "256"])
        self.assertEqual(seen[0][-2:], ["-c", str(c["ctx"])])
        self.assertIn("dry projection", p["verification"]["method"])
        self.assertIn("max_extrapolated", p)                                   # N10
        self.assertIsNone(q["configs"][0]["verified"])                          # no llama-fit-params: not verified, says why
        self.assertIn("no llama-fit-params", q["verification"]["method"])

    def test_b1_long_check_uses_the_plan_ubatch(self):
        rec = {"stages": {"C": [{"point": {"ub": 512, "kv": "q8_0", "env": {"GGML_X": "1"}}, "verified": {"ctx": 900000}},
                                {"point": {"ub": 256, "kv": "q8_0", "env": {"GGML_Y": "1"}}, "verified": {"ctx": 8192}}]},
               "placement": {"args": ["-ngl", "12"]}}
        c = {"name": "m@long-64k", "ctx": 65536, "kv": "q8_0/q8_0", "flags": ["-ctk", "q8_0", "-ctv", "q8_0"],
             "base_args": ["-ngl", "99", "-fa", "on", "-ub", "256", "-c", "4096"], "ub": 256}
        s = types.SimpleNamespace(cfg={}, work="/nonexistent")
        with mock.patch.object(runtune.probe, "bench_default", return_value="2048"):
            args, env, why, src = runtune.long_check_args(s, {"path": "/m.gguf"}, rec, c, "/bin", 8)
            self.assertIsNone(why)
            self.assertEqual(args[args.index("-ub") + 1], "256")
            self.assertEqual(args[args.index("-ngl") + 1], "99")
            self.assertEqual(args[args.index("-b") + 1], "2048")
            self.assertEqual(args.count("-c"), 1)
            self.assertEqual(args[args.index("-c") + 1], "65536")
            self.assertEqual(env, {"GGML_Y": "1"})                       # the tuned point at the planned ubatch
            self.assertIn("plan", src["ub"])
            old = dict(c)
            del old["base_args"], old["ub"]
            args2, _, _, src2 = runtune.long_check_args(s, {"path": "/m.gguf"}, rec, old, "/bin", 8)
        self.assertEqual(args2[args2.index("-ub") + 1], "512")                  # an older plan: the record's point
        self.assertEqual(src2["placement"], "run-tuning record")

    # ---- S1, S2: long-check skips uncompiled pairs and carries a stale RAM budget ---------------------------------------
    def _lc(self, names=None, stale=False):
        s = types.SimpleNamespace(cfg={"min_ctx": 600}, state={}, work="/nonexistent", profile=lambda: {})
        t = {"name": "m", "path": "/m.gguf", "facts": {}}
        plan = {"configs": [{"name": "m@a", "kv": "q8_0/q8_0", "ctx": 4096, "verified": True},
                            {"name": "m@b", "kv": "q4_0/f16", "ctx": 4096, "verified": True}],
                "ram_budget_stale": stale, "ram_budget_warning": "STALE: the cgroup high_bytes differ" if stale else None}
        ran = []

        def fake_run(*a, **k):
            ran.append((a[9], k.get("plan_info")))
            return {"verdict": {}, "n_items": 1, "ram_budget_stale": (k.get("plan_info") or {}).get("ram_budget_stale")}
        with mock.patch.object(flow, "context_plan", return_value=plan), \
                mock.patch.object(flow, "build_fa_caps", return_value={"fa_quants": "f16-f16;q8_0-q8_0", "cuda": True}), \
                mock.patch.object(runtune, "long_check_args", return_value=(["-c", "4096"], {}, None, {"ub": "plan"})), \
                mock.patch.object(runtune, "run_long_check", side_effect=fake_run):
            out = runtune.step_long_check(s, [t], bin_dir="/bin", names=names)
        return out["m"], ran

    def test_s1_uncompiled_pair_is_skipped_unless_named(self):
        res, ran = self._lc()
        self.assertEqual(res["m@b"]["skipped"], "needs build coverage")
        self.assertEqual([n for n, _ in ran], ["m@a"])
        res, ran = self._lc(names={"m@b"})
        self.assertEqual([n for n, _ in ran], ["m@b"])
        self.assertNotIn("skipped", res["m@b"])
        self.assertEqual(ran[0][1]["coverage"], "needs build coverage")

    def test_s2_stale_ram_budget_reaches_long_check_and_recommend(self):
        res, ran = self._lc(stale=True)
        self.assertTrue(res["ram_budget_stale"])
        self.assertIn("STALE", res["ram_budget_warning"])
        self.assertTrue(ran[0][1]["ram_budget_stale"] and "STALE" in ran[0][1]["ram_budget_warning"])
        # run_long_check copies it into the grid and the store event
        fake = FakeLlamaServer()

        class Srv:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return types.SimpleNamespace(url=fake.url, post=fake.post, alive=fake.alive, wait_exit=fake.wait_exit,
                                             ready=lambda timeout=0: True, vs=None, port=fake.port)

            def __exit__(self, *a):
                pass
        from opt import store
        try:
            with tempfile.TemporaryDirectory() as d, mock.patch.object(runtune.bench, "Server", Srv), \
                    mock.patch.object(store, "event") as ev:
                g = runtune.run_long_check("/bin", "/m.gguf", ["-c", 1200], {}, dict(TLongCheck.CFG), 1200, 600, 1, None, "m@a",
                                           os.path.join(d, "g.json"), plan_info={"ram_budget_stale": True, "ram_budget_warning": "STALE x"})
        finally:
            fake.close()
        self.assertTrue(g["ram_budget_stale"])
        self.assertTrue(ev.call_args[0][5]["ram_budget_stale"])
        # recommend (non-dry) logs the plan's warnings and records the flag
        with tempfile.TemporaryDirectory() as w:
            mp = os.path.join(w, "models.json")
            with open(mp, "w") as f:
                json.dump({"bases": {"A/B": {"variants": [{"quant": "Q4", "local": "/m.gguf"}]}}}, f)
            s = types.SimpleNamespace(cfg={"min_ctx": 600}, state={"models": mp}, work=w, profile=lambda: {}, save=lambda: None,
                                      ui=types.SimpleNamespace(say=lambda *a: None))
            plan = {"warnings": ["STALE: the cgroup high_bytes differ"], "ram_budget_stale": True}
            with mock.patch.object(recommend, "rank_variants", return_value=([{"quant": "Q4", "local": "/m.gguf"}], [])), \
                    mock.patch.object(recommend, "_context_plan", return_value=plan), \
                    mock.patch.object(recommend, "build_for_variant", return_value=None), \
                    mock.patch.object(recommend, "two_device_suggestion", return_value=None), \
                    mock.patch.object(recommend, "log") as lg:
                out = recommend.run(s, priorities=["quality"])
        self.assertTrue(out["bases"]["A/B"]["by_priority"]["quality"]["ram_budget_stale"])
        self.assertIn("STALE", out["warnings"][0])
        self.assertIn("STALE", lg.call_args[0][0])

    def test_s2_context_plan_has_top_level_staleness(self):
        t = TContextPlanIntegration
        with tempfile.TemporaryDirectory() as w:
            s = t._s(types.SimpleNamespace(PROF=t.PROF), w)
            s.state["ram_budget"] = {"budget_bytes": 3 * self.GIB, "at": "T", "cgroup": {"cgroup": "/u", "high_bytes": 1, "max_bytes": 2}}
            now = {"levels": [{"cgroup": "/u", "high_bytes": 9, "max_bytes": 2, "limit_bytes": 2, "room_bytes": 1}]}
            with mock.patch.object(flow.common, "cgroup_memory", return_value=now):
                p = flow.context_plan(s, "m", t.FACTS, t._rec())
            self.assertTrue(p["ram_budget_stale"])
            self.assertIn("STALE", p["ram_budget_warning"])
            self.assertIn(p["ram_budget_warning"], p["warnings"])
            with mock.patch.object(flow.common, "cgroup_memory", return_value=None):
                self.assertFalse(flow.context_plan(t._s(types.SimpleNamespace(PROF=t.PROF), w), "m", t.FACTS, t._rec())["ram_budget_stale"])

    # ---- S3: the KLD reference environment and common args ----------------------------------------------------------------
    def test_s3_kld_runs_get_a_scrubbed_environment(self):
        with tempfile.TemporaryDirectory() as d:
            seen = os.path.join(d, "env.txt")
            binp = os.path.join(d, "bin")
            os.makedirs(binp)
            tool = os.path.join(binp, "llama-perplexity")
            with open(tool, "w") as f:
                f.write("#!/usr/bin/env python3\nimport sys, os\na = sys.argv[1:]\n"
                        "open(%r, 'a').write(' '.join(sorted(k for k in os.environ if k.startswith(('LLAMA_', 'GGML_')))) + '\\n')\n"
                        "if '--kl-divergence' not in a:\n"
                        "    open(a[a.index('--kl-divergence-base') + 1], 'wb').write(b'x' * 1000)\n"
                        "    print('saved'); sys.exit(0)\n"
                        "print(%r)\n" % (seen, kld_sample("0.020000")))
            os.chmod(tool, 0o755)
            model, corpus = os.path.join(d, "m.gguf"), os.path.join(d, "c.txt")
            with open(model, "wb") as f:
                f.write(b"GGUFfake")
            with open(corpus, "w") as f:
                f.write("some corpus text\n" * 50)
            work = os.path.join(d, "work")
            os.makedirs(work)
            old = kld.n_vocab
            kld.n_vocab = lambda m: 1000
            try:
                with mock.patch.dict(os.environ, {"LLAMA_ARG_N_GPU_LAYERS": "9", "GGML_CUDA_X": "1", "LLAMA_EXT_ZERO_COPY": "1"}):
                    r = kld.measure(work, {"kld_chunks": 2}, binp, model, ["-ctk", "q8_0"], {"GGML_CAND": "1"}, ["-ngl", "0"], corpus, 4)
            finally:
                kld.n_vocab = old
            with open(seen) as f:
                txt = f.read()
            lines = txt.split("\n")
            self.assertTrue(r["ok"], r)
            self.assertEqual(lines[0], "LLAMA_EXT_MODEL_TUNE")                    # reference: only what the step sets
            self.assertIn("GGML_CAND", lines[1])                                    # candidate: its own env, nothing inherited
            self.assertNotIn("LLAMA_ARG_N_GPU_LAYERS", txt)
            self.assertEqual(r["env_scrubbed"], ["GGML_CUDA_X", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_EXT_ZERO_COPY"])
            self.assertEqual(r["env_effective"]["reference"], {"LLAMA_EXT_MODEL_TUNE": "0"})
            logs = [os.path.join(dp, f) for dp, _, fs in os.walk(work) for f in fs if f.endswith("-reference.log")]
            self.assertEqual(len(logs), 1)
            with open(logs[0]) as f:
                self.assertIn("# effective env", f.read())

    def test_s3_common_args_may_not_change_the_reference(self):
        ok = ["-np", "1", "-t", "8", "--fit", "on", "-ngl", "99", "-lm", "mmap", "--cpu-moe"]
        kld.refuse_common_args(ok)
        for bad in (["-ctk", "q8_0"], ["--cache-type-v=q4_0"], ["--rope-scaling", "yarn"], ["--yarn-orig-ctx", "4096"],
                    ["--kv-mean-center", "/b.gguf"], ["-lm", "zero-copy"], ["--load-mode=zero-copy"], ["-c", "4096"],
                    ["-ub", "64"], ["--chunks", "9"]):
            with self.assertRaises(SystemExit, msg=str(bad)):
                kld.refuse_common_args(ok + bad)
        with self.assertRaises(SystemExit):                                     # a flag named in kld_ref_args
            kld.refuse_common_args(["-fa", "off"], ["-ctk", "f16", "-fa", "on"])
        with self.assertRaises(SystemExit):
            kld.measure("/nonexistent", {}, "/nonexistent", "/m.gguf", common_args=["-ctv", "q8_0"])

    def test_n11_corpus_cache_key_is_one_per_build(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "llama-perplexity"), "wb") as f:
                f.write(b"tool")
            with mock.patch.object(kld.store, "build_id", return_value={"commit": "ABCDEF0123456"}):
                self.assertEqual(kld.build_key(d), "abcdef01")
            with mock.patch.object(kld.store, "build_id", return_value={"commit": "unknown"}):
                self.assertEqual(kld.build_key(d), kld.sha256_file(os.path.join(d, "llama-perplexity"))[:8])
            open(os.path.join(d, "llama-kv-mean-center"), "w").close()      # another tool does not change the key
            with mock.patch.object(kld.store, "build_id", return_value=None):
                self.assertEqual(kld.build_key(d), kld.sha256_file(os.path.join(d, "llama-perplexity"))[:8])

    # ---- S4: YaRN stated by the file ------------------------------------------------------------------------------------
    FILE_YARN = {"native_ctx": 262144, "rope_scaling": {"type": "yarn", "factor": 4.0, "original_context_length": 65536}}

    def test_s4_file_yarn_on_and_off_states(self):
        on = longctx.yarn_args(100000, self.FILE_YARN, {"yarn": "on"})
        self.assertEqual((on["on"], on["source"], on["flags"], on["scale"]), (True, "file", [], 4.0))
        off = longctx.yarn_args(100000, self.FILE_YARN, {"yarn": "off"})
        self.assertEqual((off["on"], off["flags"]), (False, ["--rope-scaling", "none"]))
        plain = longctx.yarn_args(100000, {"native_ctx": 262144}, {"yarn": "off"})
        self.assertEqual((plain["on"], plain["flags"]), (False, []))
        r = longctx.plan([TLongctxPlan.opt("q4_0", "q4_0", 1500)], self.FILE_YARN, {"yarn": ["off", "on"]}, self.BUD, model="m")
        y = [c for c in r["configs"] if c["yarn"]]
        n = [c for c in r["configs"] if not c["yarn"]]
        self.assertTrue(y and n)
        self.assertTrue(all(c["yarn_source"] == "file" and "--rope-scaling" not in c["flags"] and longctx.YARN_FILE_NOTE in c["notes"]
                            for c in y))
        self.assertTrue(all(c["flags"][:2] == ["--rope-scaling", "none"] and longctx.ROPE_OFF_NOTE in c["notes"] for c in n))
        self.assertTrue(all(c["ctx"] <= 262144 for c in r["configs"]))

    def test_n1_ratio_scale_is_relative_to_orig_ctx(self):
        f = {"native_ctx": 131072, "extension": {"type": "yarn", "factor": 4.0, "orig_ctx": 65536}}
        self.assertEqual(longctx.yarn_args(200000, f, {"yarn": "on", "yarn_scale_step": 0.5})["scale"], 3.5)

    # ---- S5: maximum context stated by the card ------------------------------------------------------------------------------
    def test_s5_stated_max_ctx_is_parsed_generically(self):
        card = ("- Context Length: 262,144 natively and extensible up to 1,010,000 tokens.\n"
                "vllm serve X --max-model-len 1000000 --hf-overrides '{\"rope_scaling\": {\"rope_type\": \"yarn\", \"factor\": 4.0}}'\n"
                "llama-server --context-length 2000000\n")
        st = models.stated_max_ctx(card, 262144)
        self.assertEqual(st["max_ctx"], 1000000)
        self.assertIn("--max-model-len", st["max_ctx_source"])
        self.assertEqual(sorted(x["ctx"] for x in st["max_ctx_stated"]), [1000000, 1010000])   # the yarn-less line is not read
        self.assertEqual(models.stated_max_ctx("context window of up to 128K tokens", 32768)["max_ctx"], 131072)
        self.assertIsNone(models.stated_max_ctx("generates up to 8,192 tokens; extended up to 32k tokens", 32768))
        self.assertIsNone(models.stated_max_ctx("", 0))

    def test_s5_card_maximum_caps_the_plan(self):
        ext = {"type": "yarn", "factor": 4.0, "orig_ctx": 262144, "max_ctx": 1000000, "max_ctx_source": "card text"}
        f = {"native_ctx": 262144, "extension": ext}
        a = longctx.yarn_args(1000000, f, {"yarn": "on"})
        self.assertTrue(a["on"])
        self.assertEqual((a["max_ctx"], a["cap_by"]), (1000000, "the stated maximum context (card text)"))
        b = longctx.yarn_args(1048576, f, {"yarn": "on"})
        self.assertFalse(b["on"])
        self.assertIn("stated maximum context", b["reason"])
        r = longctx.plan([TLongctxPlan.opt("q4_0", "q4_0", 1000)], f, {"yarn": "on"}, dict(self.BUD, vram_bytes=16 * self.GIB), model="m")
        self.assertEqual(r["configs"][0]["ctx"], 1000000 // 1024 * 1024)
        self.assertIn("stated maximum", r["configs"][0]["bound_by"])

    def test_s5_extension_from_card_records_the_maximum(self):
        class HF:
            offline = False

            def raw_json(self, *a):
                return {"max_position_embeddings": 262144}
        card = ('"rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 262144}\n'
                "Context Length: 262,144 natively and extensible up to 1,000,000 tokens.\n")
        with tempfile.TemporaryDirectory() as w, mock.patch.object(models, "tree_archs", return_value=set()):
            an = models.Analyzer(HF(), w)
            with mock.patch.object(models.Analyzer, "_small_text", return_value=card):
                e = an.extension_from_card("Q/M")
            with mock.patch.object(models.Analyzer, "_small_text", return_value=card.splitlines()[0]):
                e2 = an.extension_from_card("Q/M")
        self.assertEqual((e["factor"], e["orig_ctx"], e["max_ctx"]), (4.0, 262144, 1000000))
        self.assertIn("extensible up to", e["max_ctx_source"])
        self.assertIn("Q/M", e["max_ctx_source"])
        self.assertNotIn("max_ctx", e2)

    # ---- nits ---------------------------------------------------------------------------------------------------------------
    def test_n4_unreported_fa_pairs_of_a_cuda_build_are_unknown(self):
        caps = {"kv_types": ["f16", "q8_0"], "fa_quants": None}
        self.assertEqual({o["coverage"] for o in longctx.kv_options(dict(caps, cuda=True), {}, {})}, {"unknown"})
        self.assertEqual({o["coverage"] for o in longctx.kv_options(dict(caps, cuda=False), {}, {})}, {"compiled"})
        self.assertEqual(longctx.pair_coverage("q8_0", "f16", {"fa_quants": "q8_0-q8_0", "cuda": True}), "needs build coverage")
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "libggml-cuda.so"), "w").close()
            with mock.patch.object(flow.capabilities, "backend_features", return_value=None):
                self.assertEqual(flow.build_fa_caps(d)["cuda"], True)
                self.assertEqual(flow.build_fa_caps(os.path.join(d, "none"))["cuda"], False)

    def test_n2_slope_ubatch_fallback_is_recorded(self):
        s = types.SimpleNamespace(cfg={"slope_ctx_points": [4096, 32768]}, work="/nonexistent")
        with mock.patch.object(flow, "build_fa_caps", return_value={"fa_quants": None, "cuda": False}), \
                mock.patch.object(flow.probe, "bench_default", return_value=None), \
                mock.patch.object(flow.kvslope, "run", return_value=[]) as kr:
            r = flow.kv_slopes(s, "/bin", {"kv_types": ["f16"]}, {"path": "/m.gguf"}, {}, ["-ngl", "99"])
        self.assertIn("fallback", r["ub_source"])
        self.assertEqual(r["base_args"], ["-ngl", "99", "-fa", "on", "-ub", "512"])
        self.assertEqual(r["bin_dir"], "/bin")
        self.assertEqual(kr.call_args[0][2], ["-ngl", "99", "-fa", "on", "-ub", 512])

    def test_n3_template_overhead_uses_the_request_fields(self):
        tok = retrieval.ServerTokenizer("http://127.0.0.1:1", template_extra={"chat_template_kwargs": {"enable_thinking": False}})
        sent = []

        def post(route, payload):
            sent.append((route, payload))
            return {"prompt": "<s> x </s>"} if route == "/apply-template" else {"tokens": payload["content"].split()}
        tok.post = post
        self.assertEqual(tok.template_overhead(), 2)
        self.assertEqual(sent[0][1]["chat_template_kwargs"], {"enable_thinking": False})
        with mock.patch.object(retrieval, "ServerTokenizer", wraps=retrieval.ServerTokenizer) as st:
            TLongCheck().run_grid()
        kw = st.call_args[1]["template_extra"]
        self.assertEqual(kw["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("cache_prompt", kw)


class TAllPipeline(unittest.TestCase):
    """P1a-T15: kv-bias, tune-run, stage Q, stage L and presets in `all`; questions, batch keys, stale budget, summary."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.t = {"name": "m", "path": "/m.gguf", "facts": {}}
        kv = lambda k, v, *x: ["-ctk", k, "-ctv", v] + list(x)  # noqa: E731
        self.plan = {"configs": [
            {"name": "m@f16", "option": "f16", "kv": "f16/f16", "ctx": 4096, "flags": kv("f16", "f16"), "coverage": "compiled",
             "base_args": ["-ngl", "99", "-fa", "on", "-ub", "256"]},
            {"name": "m@q8", "option": "q8", "kv": "q8_0/q8_0", "ctx": 8192, "flags": kv("q8_0", "q8_0"), "coverage": "compiled",
             "base_args": ["-ngl", "99", "-fa", "on", "-ub", "256", "-t", "4"]},
            {"name": "m@q4", "option": "q4", "kv": "q4_0/q4_0", "ctx": 16384, "flags": kv("q4_0", "q4_0"), "coverage": "needs build coverage",
             "base_args": ["-ngl", "99"]},
            {"name": "m@yarn", "option": "f16", "kv": "f16/f16", "ctx": 32768, "flags": kv("f16", "f16", "--rope-scaling", "yarn"),
             "base_args": ["-ngl", "99"]}], "max_ctx": 32768}

    def session(self, cfg=None, interactive=False, answers=None, stale=False):
        ui = common.UI(interactive, answers=answers)
        s = types.SimpleNamespace(cfg=dict(config.DEFAULTS, **(cfg or {})), state={}, work=self.tmp, ui=ui, profile=lambda: {},
                                  save=lambda: None)
        self.doc = {"models": {"m": self.plan}}
        self.stale = stale
        return s

    def run_all(self, s, kld_costs=None, long_verdict=None, bias_raises=False, tune_raises=False, targets=None):
        calls = []

        def fake_kld(s_, model, bin_dir, cand, env, common_args, corpus, out, **kw):
            calls.append(("kld", list(cand), list(common_args)))
            return {"ok": True, "candidate": {"kld_mean": (kld_costs or {}).get(cand[1], 0.002), "kld_p999": 0.1, "same_top_p": 0.97},
                    "noise": {"kld_mean": 0.0001}, "lossless_within_noise": False}

        def fake_long(s_, targets, bin_dir=None, **kw):
            calls.append(("long", s_.cfg.get("retrieval_budget_s")))
            return {"m": {"m@f16": {"verdict": long_verdict or {4096: {"ok": True}}},
                          "m@q8": {"verdict": {4096: {"ok": True}, 8192: {"ok": True}}},
                          "m@q4": {"skipped": "needs build coverage"}}}

        def fake_bias(*a, **k):
            calls.append(("bias",))
            if bias_raises:
                raise SystemExit("kv-bias: no llama-kv-mean-center")
            return {"m": {"ok": True}}

        def fake_tune(*a, **k):
            calls.append(("tune",))
            if tune_raises:
                raise RuntimeError("boom")
        ri = {"measured": True, "bytes": 1, "stale": self.stale, "note": "STALE: the cgroup high_bytes differ" if self.stale else "ok"}
        with mock.patch.object(flow, "ram_budget_info", return_value=ri), \
                mock.patch.object(flow, "step_context_plan", side_effect=lambda *a, **k: calls.append(("plan",)) or self.doc), \
                mock.patch.object(flow, "step_tune_run", side_effect=fake_tune), \
                mock.patch.object(flow, "step_presets", side_effect=lambda *a, **k: calls.append(("presets",))), \
                mock.patch.object(kvbias, "step_kv_bias", side_effect=fake_bias), \
                mock.patch.object(kld, "step_kld", side_effect=fake_kld), \
                mock.patch.object(runtune, "step_long_check", side_effect=fake_long), \
                mock.patch.object(modelsflow, "_bin", return_value="/bin"), \
                mock.patch.object(common.UI, "say"):
            try:
                sm = pipeline.run(s, targets or [self.t])
            except SystemExit:
                self.calls = calls
                raise
        return sm, calls

    def test_steps_run_in_order_and_the_summary_has_limits_costs_verdicts(self):
        sm, calls = self.run_all(self.session())
        # kv-bias first (stage C needs the bias file), then tune-run, the plan, KLD, long check, presets
        self.assertEqual([c[0] for c in calls], ["bias", "tune", "plan", "kld", "kld", "kld", "long", "presets"])
        self.assertEqual(calls[3][1], ["-ctk", "q8_0", "-ctv", "q8_0"])
        self.assertEqual(calls[3][2], ["-ngl", "99"])           # -fa, -ub and -t are the step's own
        self.assertEqual(calls[5][1], ["-ctk", "f16", "-ctv", "f16", "--rope-scaling", "yarn"])
        rows = {r["name"]: r for r in sm["models"]["m"]["configurations"]}
        self.assertEqual(rows["m@q8"]["kld_mean"], 0.002)
        self.assertEqual(rows["m@q8"]["confirmed_ctx"], 8192)
        self.assertEqual(rows["m@f16"]["kld_note"], "precise-KV reference")       # real flag shape: no KLD run for it
        self.assertIn("skipped", rows["m@q4"]["long_check"])
        md = open(os.path.join(self.tmp, "all_summary.md")).read()
        self.assertIn("m@q8", md)
        self.assertNotIn("tok/s", md)
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "all_summary.json")))

    def test_reference_detection(self):
        s = self.session()
        self.assertTrue(pipeline.is_reference(s, {"flags": ["-ctv", "f16", "-ctk", "f16"]}))
        self.assertTrue(pipeline.is_reference(s, {"flags": ["--cache-type-k", "f16", "--cache-type-v", "f16"]}))
        self.assertFalse(pipeline.is_reference(s, {"flags": ["-ctk", "f16", "-ctv", "f16", "-nkvo"]}))
        self.assertFalse(pipeline.is_reference(s, {"flags": ["-ctk", "f16", "-ctv", "f16", "--kv-mean-center", "<bias file>"]}))
        self.assertFalse(pipeline.is_reference(s, {"flags": ["-ctk", "q8_0", "-ctv", "f16"]}))

    def test_every_step_is_skippable_by_a_config_key(self):
        sm, calls = self.run_all(self.session({"all_skip": ["tune-run", "kld", "presets"]}))
        self.assertEqual([c[0] for c in calls], ["bias", "plan", "long"])
        self.assertEqual(sm["steps"]["skipped"], ["kld", "presets", "tune-run"])
        with self.assertRaises(SystemExit):
            pipeline.skipped_steps(self.session({"all_skip": ["nope"]}))

    def test_kld_budget_moves_options_to_other_options(self):
        sm, _ = self.run_all(self.session({"kld_budget": 0.001}))
        m = sm["models"]["m"]
        self.assertEqual([r["name"] for r in m["other_options"]], ["m@q8", "m@q4", "m@yarn"])
        self.assertEqual([r["name"] for r in m["configurations"]], ["m@f16"])

    def test_stale_budget_is_refused_in_batch_before_any_step(self):
        with self.assertRaises(pipeline.StaleBudget) as cm:
            self.run_all(self.session(stale=True))
        self.assertIn("all_stale_budget_ok", str(cm.exception))
        self.assertEqual(self.calls, [])                    # no kv-bias, tune-run, plan or anything else ran
        sm, calls = self.run_all(self.session({"all_stale_budget_ok": True}, stale=True))
        self.assertTrue(sm["ram_budget_stale"])
        self.assertIn("stale", open(os.path.join(self.tmp, "all_summary.md")).read())

    def test_stale_budget_asks_first_when_interactive(self):
        with self.assertRaises(pipeline.StaleBudget):
            self.run_all(self.session(interactive=True, answers=[""], stale=True))          # the stale question: the default, no
        self.assertEqual(self.calls, [])
        s = self.session(interactive=True, answers=["y"] + ["y"] * 5 + ["", ""] + [""], stale=True)
        sm, _ = self.run_all(s)
        self.assertTrue(sm["ram_budget_stale"])

    def test_interactive_questions_set_d1_d2_d5(self):
        # steps first (5), then D2 and D1 (before anything runs), then D5 after the plan
        s = self.session(interactive=True, answers=["y"] * 5 + ["0.005", "0.75", "1800"])
        sm, calls = self.run_all(s)
        self.assertEqual(s.cfg["kld_budget"], 0.005)
        self.assertEqual(s.cfg["retrieval_multi_min"], 0.75)
        self.assertEqual(s.cfg["retrieval_budget_s"], 1800.0)
        self.assertIn(("long", 1800.0), calls)

    def test_invalid_answer_keeps_the_current_value(self):
        s = self.session({"retrieval_multi_min": 0.9}, interactive=True, answers=["y"] * 5 + ["", "75", ""])
        self.run_all(s)
        self.assertEqual(s.cfg["retrieval_multi_min"], 0.9)

    def test_interactive_no_skips_a_step(self):
        s = self.session(interactive=True, answers=["y", "n", "y", "y", "y", "", "", ""])
        sm, calls = self.run_all(s)
        self.assertNotIn("bias", [c[0] for c in calls])
        self.assertIn("kv-bias", sm["steps"]["skipped"])

    def test_dry_mode_loads_nothing_and_does_not_project(self):
        sm, calls = self.run_all(self.session({"all_dry": True}))
        self.assertEqual([c[0] for c in calls], ["plan"])
        self.assertTrue(sm["dry"] and sm["plan_unverified"])
        self.assertTrue(all(r["kld_mean"] is None for r in sm["models"]["m"]["configurations"]))
        self.assertIn("unverified", open(os.path.join(self.tmp, "all_summary.md")).read())

    def test_dry_mode_runs_the_real_plan_without_fit_params(self):
        s = self.session({"all_dry": True, "plan_verify": True})
        seen = []

        def fake_plan(s_, name, facts, rec, *a, **k):
            seen.append(s_.cfg["plan_verify"])
            return {"model": name, "configs": [], "error": "x"}
        with mock.patch.object(flow, "ram_budget_info", return_value={"measured": False, "bytes": None, "note": "n"}), \
                mock.patch.object(flow, "local_record", return_value=(None, {})), \
                mock.patch.object(flow, "context_plan", side_effect=fake_plan), \
                mock.patch.object(memory, "project", side_effect=AssertionError("llama-fit-params called")), \
                mock.patch.object(modelsflow, "_bin", return_value="/bin"), mock.patch.object(common.UI, "say"):
            pipeline.run(s, [self.t])
        self.assertEqual(seen, [False])
        self.assertTrue(s.cfg["plan_verify"])               # restored
        real = flow.plan_projector(types.SimpleNamespace(cfg={"plan_verify": False}), {}, "/m.gguf")
        self.assertIsNone(real[0])

    def test_failing_steps_are_recorded_and_the_summary_is_written(self):
        sm, calls = self.run_all(self.session(), bias_raises=True)
        self.assertIn("kv-bias", sm["failed"])
        self.assertIn("presets", [c[0] for c in calls])
        self.assertIn("kv-bias", open(os.path.join(self.tmp, "all_summary.md")).read())
        sm, calls = self.run_all(self.session(), tune_raises=True)
        self.assertIn("tune-run", sm["failed"])
        self.assertNotIn("presets", [c[0] for c in calls])

    def test_all_batch_config_runs_dry_from_the_command_line(self):
        cfgf = os.path.join(self.tmp, "c.json")
        json.dump({"all_dry": True, "measurements_store": None}, open(cfgf, "w"))
        work = os.path.join(self.tmp, "w")
        os.makedirs(work)
        mod = self.load_main()
        argv = ["optimize.py", "--work-dir", work, "--batch", "--config", cfgf, "all", "--target", "m=/m.gguf"]
        doc = {"models": {"m": self.plan}}
        with mock.patch.object(sys, "argv", argv), mock.patch.object(mod.steps, "resolve_targets", return_value=[self.t]), \
                mock.patch.object(flow, "ram_budget_info", return_value={"measured": False, "bytes": None, "note": "n"}), \
                mock.patch.object(flow, "step_context_plan", return_value=doc), \
                mock.patch.object(modelsflow, "_bin", return_value="/bin"), \
                mock.patch.object(flow, "step_tune_run", side_effect=AssertionError("ran")), \
                mock.patch.object(kld, "step_kld", side_effect=AssertionError("ran")), \
                mock.patch.object(runtune, "step_long_check", side_effect=AssertionError("ran")), \
                mock.patch.object(common.UI, "say"):
            mod.main()
        sm = json.load(open(os.path.join(work, "all_summary.json")))
        self.assertTrue(sm["dry"])

    def load_main(self):
        optimize = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "optimize.py")
        spec = importlib.util.spec_from_file_location("optimize_main", optimize)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_stale_budget_exits_2_and_no_subcommand_does_not_crash(self):
        work = os.path.join(self.tmp, "w")
        os.makedirs(work)
        mod = self.load_main()
        ri = {"measured": True, "bytes": 1, "stale": True, "note": "STALE: x"}
        for argv in (["optimize.py", "--work-dir", work, "--batch", "all", "--target", "m=/m.gguf"],
                     ["optimize.py", "--work-dir", work, "--batch", "--target", "m=/m.gguf"]):
            with mock.patch.object(sys, "argv", argv), mock.patch.object(mod.steps, "resolve_targets", return_value=[self.t]), \
                    mock.patch.object(flow, "ram_budget_info", return_value=ri), \
                    mock.patch.object(modelsflow, "_bin", return_value="/bin"), \
                    mock.patch.object(flow, "step_tune_run", side_effect=AssertionError("ran")):
                try:
                    mod.main()
                except SystemExit as e:
                    self.assertEqual(e.code, 2)             # the stale refusal; the no-subcommand call is also `all`

    def test_confirmed_limit_is_capped_by_a_failing_length(self):
        self.assertEqual(pipeline.confirmed_limit({"4096": {"ok": True}, "8192": {"ok": False}}), (4096, 4096))
        self.assertEqual(pipeline.confirmed_limit({"4096": {"ok": False}, "8192": {"ok": True}}), (None, 8192))
        self.assertEqual(pipeline.confirmed_limit(None), (None, None))

    def test_time_estimate_is_per_model_and_counts_doubling_lengths(self):
        s = self.session({"retrieval_depths": [0.5], "retrieval_tasks": ["single"], "min_ctx": 1024})
        os.makedirs(os.path.join(self.tmp, "longcheck", "m"))
        json.dump({"measured_prefill_tps": 100.0}, open(os.path.join(self.tmp, "longcheck", "m", "a.json"), "w"))
        est, n = pipeline.estimate_long_check_s(s, [self.t, {"name": "other"}], {"m": {"configs": [
            {"ctx": 4096, "coverage": "compiled"}, {"ctx": 8192, "coverage": "needs build coverage"}]}})
        self.assertEqual(n, 1)
        self.assertGreater(est, 4096 / 100.0 * 1.5)        # more than the planned context alone: 1k, 2k, 4k
        self.assertEqual(pipeline.estimate_long_check_s(s, [{"name": "other"}], {})[0], None)

    def test_kv_bias_runs_before_the_plan_so_the_bias_option_reaches_stage_q(self):
        sm, calls = self.run_all(self.session())
        self.assertLess([c[0] for c in calls].index("bias"), [c[0] for c in calls].index("tune"))


if __name__ == "__main__":
    unittest.main()
