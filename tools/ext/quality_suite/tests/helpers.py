# SPDX-License-Identifier: MIT
# Part of the Basalt-derived quality suite; see LICENSE-basalt.
"""Shared test helpers: path setup, a synthetic world (fake projector, model, prompts, manifest, config) and a direct
synthetic reference."""
import contextlib
import io
import json
import os
import stat
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.dirname(HERE)
if SUITE not in sys.path:
    sys.path.insert(0, SUITE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import build_reference as br  # noqa: E402
import fake_projector as fp  # noqa: E402
import qs_common as qc  # noqa: E402
import score  # noqa: E402

REF_ARGS = "--fit off -ngl 0 -dev none -c 4096 -t 2 -b 512 -ub 512 -ctk f16 -ctv f16 -fa off"
CONFIG = {"qsuite_cap": 8, "qsuite_max_new": {"chat": 20, "code": 20}, "qsuite_min_new": 4, "qsuite_boot": 200,
          "qsuite_tail_samples": 8, "qsuite_smoke_stride": 2, "kld_noise_variants": [256]}


def tmpdir():
    d = tempfile.mkdtemp(prefix="qs-test-", dir=os.environ.get("TMPDIR") or None)
    return d


class World:
    """A synthetic model, prompts and manifest, the fake projector as an executable, and a config file."""

    def __init__(self, n_prompts=8, config=None):
        self.dir = tmpdir()
        d = self.dir
        self.model = os.path.join(d, "model.gguf")
        with open(self.model, "wb") as f:
            f.write(b"fake model bytes")
        self.projector = os.path.join(d, "projector")
        with open(self.projector, "w") as f:
            f.write("#!/bin/sh\nexec %s -I %s \"$@\"\n" % (sys.executable, os.path.join(HERE, "fake_projector.py")))
        os.chmod(self.projector, os.stat(self.projector).st_mode | stat.S_IXUSR)
        self.prompts = os.path.join(d, "prompts.jsonl")
        items = []
        with open(self.prompts, "w") as f:
            for i in range(n_prompts):
                kind = "chat" if i % 2 == 0 else "code"
                pid = "%012x" % (0xabc000 + i)
                f.write(json.dumps({"id": pid, "kind": kind, "messages": [{"role": "user", "content": "prompt %d about %s" % (i, kind)}]}) + "\n")
                items.append({"id": pid, "kind": kind, "repo": "repo%d" % (i % 2)})
        self.manifest = os.path.join(d, "manifest.json")
        qc.jdump(self.manifest, {"format": 1, "seed": 7, "repos": {"repo0": {"license": "mit"}, "repo1": {"license": "apache-2.0"}},
                                 "items": items})
        self.config = os.path.join(d, "config.json")
        cfg = dict(CONFIG)
        cfg.update(config or {})
        qc.jdump(self.config, cfg)
        self.cfg = qc.load_config(self.config)
        self.work = os.path.join(d, "work")
        os.makedirs(self.work)

    def build(self, mode="serve", out="ref", ref_args=REF_ARGS, env=None, extra=()):
        out_dir = os.path.join(self.dir, out)
        argv = ["build", "--projector", self.projector, "--model", self.model, "--prompts", self.prompts,
                "--manifest", self.manifest, "--ref-args", ref_args, "--work-dir", self.work, "--config", self.config,
                "--out-dir", out_dir, "--mode", mode, "--no-store"] + list(extra)
        for k, v in (env or {}).items():
            argv += ["--ref-env", "%s=%s" % (k, v)]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = br.main(argv)
        return rc, out_dir, buf.getvalue()

    def session_args(self, ref_path, out_dir, **kw):
        a = {"ref_path": ref_path, "projector": self.projector, "model": self.model, "work_dir": self.work, "cfg": self.cfg,
             "out_dir": out_dir, "mode": "serve", "slice": "full", "candidates": [], "no_store": True}
        a.update(kw)
        return a


def direct_reference(n_convs=4, mode="serve", cap=8, tail=8, seed=0, tau=1e-6, perturb=0.0, gen=12):
    """A reference built in Python from the fake model (no subprocess): (tensors, metadata, corpus_recs)."""
    recs = []
    for c in range(n_convs):
        toks = [fp.BOS] + [3 + (c * 7 + j) % 50 for j in range(5)]
        ids = list(toks)
        for _ in range(gen):
            ids.append(int(np.argmax(fp.logits_of(ids, perturb, 0, 512, 1.0))))
        recs.append({"id": "%012x" % c, "kind": "chat" if c % 2 == 0 else "code", "ids": ids, "n_prompt": len(toks), "stop": "cap", "bos": 1})
    sel = [1] if mode == "serve" else [1, 2]
    rows = []
    for c, r in enumerate(recs):
        for pos in qc.rows_for_mode(r, mode, sel):
            lp, top1 = qc.log_softmax(fp.logits_of(r["ids"][:pos + 1], perturb, 0, 512, 1.0))
            head = qc.head_cut(lp, tau, cap)
            Lp = qc.tail_mass(lp, head)
            tl = qc.tail_sample(lp, head, Lp, tail, seed, c, pos) if np.float32(Lp) > 0 else np.zeros(0, np.int32)
            rows.append({"seq_index": c, "pos": pos, "leftover": float(np.float32(Lp)), "target_lp": float(np.float32(lp[r["ids"][pos + 1]])), "top1": top1,
                         "head_ids": head, "head_lp": lp[head].astype(np.float32), "tail_ids": tl, "tail_lp": lp[tl].astype(np.float32)})
    meta = dummy_meta(mode, cap, tail, seed, tau, len(recs))
    tensors, md = br.assemble(recs, rows, meta)
    md["ref_key"] = br.ref_key(md)
    return tensors, md, recs


def dummy_meta(mode, cap, tail, seed, tau, n):
    sha = "a" * 64
    return {"mode": mode, "reference_engine": "fake", "model_file": "m.gguf", "model_sha256": sha, "model_sha256_all": sha, "model_files": [], "model_sha256_source": "computed",
            "n_vocab": fp.V, "vocab_sha256": fp.VOCAB_SHA, "build_commit": "fake", "projector_sha256": sha, "binary_files": [],
            "ref_args": REF_ARGS.split(), "ref_env": {}, "settings": {"tau": tau, "cap": cap, "tail_samples": tail, "seed": seed,
                                                                      "n_ctx": 4096, "qs_roles": [1] if mode == "serve" else [1, 2],
                                                                      "smoke_stride": 2},
            "generation": {}, "corpus_sha256": sha, "prompts_sha256": sha, "manifest_sha256": sha, "manifest_format": 1,
            "manifest_seed": 7, "sources": ["r"] * n, "licences": {"r": "mit"}}


def run_cli(module, argv):
    """(exit code, stdout, stderr) of module.main(argv)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = module.main(argv)
    return rc, out.getvalue(), err.getvalue()


__all__ = ["br", "fp", "qc", "score", "np", "World", "direct_reference", "run_cli", "REF_ARGS", "tmpdir"]
