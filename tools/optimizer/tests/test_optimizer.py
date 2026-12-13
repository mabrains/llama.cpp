"""Unit tests for the optimizer's pure logic (no GPU, no network).  python3 -I -m unittest discover tools/optimizer/tests"""
import io
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from opt import buildopts, flow, gguf, models, quiet, redact, tunetable  # noqa: E402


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

    def test_tree_pagination_link(self):
        from opt.hf import API, HF
        nxt = API + "/api/models/o/r/tree/main?expand=true&recursive=true&limit=50&cursor=abc"
        self.assertEqual(HF._next_link({"Link": '<%s>; rel="next"' % nxt}), nxt)
        self.assertIsNone(HF._next_link({"Link": '<https://example.com/x>; rel="next"'}))
        self.assertIsNone(HF._next_link({}))


if __name__ == "__main__":
    unittest.main()
