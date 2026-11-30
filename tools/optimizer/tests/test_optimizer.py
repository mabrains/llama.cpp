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
    _s(b, "general.architecture"); b.write(struct.pack("<I", 8)); _s(b, arch)
    _s(b, arch + ".block_count"); b.write(struct.pack("<II", 4, 1))
    _s(b, "tokenizer.ggml.tokens"); b.write(struct.pack("<IIQ", 9, 8, n_vocab))
    for i in range(n_vocab):
        _s(b, "tok%d" % i)
    _s(b, arch + ".context_length"); b.write(struct.pack("<II", 4, 4096))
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


if __name__ == "__main__":
    unittest.main()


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
