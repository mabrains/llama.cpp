#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Part of the Basalt-derived quality suite; see LICENSE-basalt.
"""A synthetic V=64 "model" that speaks the real file formats of llama-qsuite (corpus, reference, project, dump).
The logits are a deterministic function of the last tokens of the prefix. Environment controls:
  FAKE_PERTURB   scale of a prefix-dependent perturbation added to the logits (a "lossy candidate")
  FAKE_UB_NOISE  scale of a tiny perturbation that depends on -ub (run-to-run noise)
  FAKE_FAIL      exit 1 before doing anything
  FAKE_SKEW      multiplies the logit scale (flat rows hit the cap)"""
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import qs_common as qc  # noqa: E402

V, BOS, EOG = 64, 1, 2
VOCAB_SHA = hashlib.sha256(b"".join(("tok%d" % i).encode() + b"\0" for i in range(V))).hexdigest()


def logits_of(prefix, perturb, ub_noise, ub, skew):
    h = hashlib.sha256(np.asarray(prefix[-3:], dtype="<i4").tobytes()).digest()
    rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
    x = rng.normal(size=V) * 3.0 * skew
    if perturb:
        r2 = np.random.default_rng(int.from_bytes(h[8:16], "little"))
        x = x + perturb * r2.normal(size=V)
    if ub_noise:
        r3 = np.random.default_rng(int.from_bytes(h[16:24], "little"))
        x = x + ub_noise * (ub % 7 + 1) * r3.normal(size=V)
    return x.astype(np.float32)


def split(argv):
    qs, rest, i = {}, [], 0
    while i < len(argv):
        if argv[i].startswith("--qs-"):
            qs.setdefault(argv[i], []).append(argv[i + 1])
            i += 2
        else:
            rest.append(argv[i])
            i += 1
    return qs, rest


def main():
    mode, argv = sys.argv[1], sys.argv[2:]
    qs, rest = split(argv)
    one = lambda k, d=None: qs.get(k, [d])[-1]  # noqa: E731
    out = one("--qs-out")
    t0 = time.time()
    side = {"format": "llama-qsuite-sidecar-v1", "mode": mode, "qs_mode": one("--qs-mode"), "ok": False, "failure": None,
            "argv": sys.argv[1:], "started": t0}
    if os.environ.get("FAKE_FAIL"):
        side["failure"] = "FAKE_FAIL"
        qc.jdump(out + ".json", side)
        return 1
    pa = qc.parse_args(rest)
    val = {f: v for f, v in pa}
    model = val["-m"]
    n_ctx = int(val.get("-c", 0))
    ub = int(val.get("-ub", 512))
    perturb = float(os.environ.get("FAKE_PERTURB", 0))
    ubn = float(os.environ.get("FAKE_UB_NOISE", 0))
    skew = float(os.environ.get("FAKE_SKEW", 1))

    def lg(prefix):
        return logits_of(prefix, perturb, ubn, ub, skew)
    exe = os.path.abspath(__file__)
    exe_sha = qc.file_sha256(exe)
    bins = [{"file": "libllama.so", "sha256": hashlib.sha256(b"libllama").hexdigest()},
            {"file": "libggml-base.so", "sha256": hashlib.sha256(b"libggml-base").hexdigest()}]
    proj = hashlib.sha256((exe_sha + json.dumps(bins)).encode()).hexdigest()
    env = {k: v for k, v in os.environ.items() if k.startswith(("LLAMA_", "GGML_", "CUDA_", "OMP_"))
           and not any(w in k for w in ("TOKEN", "KEY", "SECRET", "PASSWORD"))}
    side.update({"env": env, "model_file": os.path.basename(model), "model_sha256": qc.file_sha256(model), "model_sha256_source": os.environ.get("FAKE_MODEL_SOURCE", "computed"),
                 "model_files": [{"file": os.path.basename(model), "bytes": os.path.getsize(model), "sha256": qc.file_sha256(model)}],
                 "model_sha256_all": hashlib.sha256((qc.file_sha256(model) + os.environ.get("FAKE_ALL_SHA", "")).encode()).hexdigest(), "n_vocab": V,
                 "vocab_sha256": VOCAB_SHA, "build_commit": "fake0000", "build_number": 0, "projector_sha256": proj,
                 "binary_files": bins, "devices": [], "devices_used": [val.get("-dev")], "split_mode": val.get("-sm", "layer"),
                 "main_gpu": 0, "tensor_split": [], "n_ctx": n_ctx, "n_batch": int(val.get("-b", 512)), "n_ubatch": ub,
                 "n_threads": int(val.get("-t", 1)), "type_k": val.get("-ctk"), "type_v": val.get("-ctv"),
                 "flash_attn": val.get("-fa"), "n_gpu_layers": val.get("-ngl"), "tensor_overrides": [], "fit_params": False})
    if mode == "corpus":
        prompts = qc.read_jsonl(one("--qs-prompts"))
        mx = {}
        for kv in qs.get("--qs-max-new", []):
            k, _, v = kv.partition("=")
            mx[k] = int(v)
        max_len, min_new = int(one("--qs-max-len", 4096)), int(one("--qs-min-new", 64))
        skipped, lines = [], []
        for p in prompts:
            text = " ".join(m["content"] for m in p["messages"])
            toks = [BOS] + [ord(c) % 60 + 3 for c in text[:12]]
            if len(toks) > max_len - min_new:
                skipped.append({"id": p["id"], "reason": "too long"})
                continue
            ids = list(toks)
            stop = "cap"
            for _ in range(mx.get(p["kind"], 32)):
                if len(ids) >= max_len:
                    stop = "ctx"
                    break
                nxt = int(np.argmax(lg(ids)))
                ids.append(nxt)
                if nxt == EOG:
                    stop = "eog"
                    break
            lines.append({"id": p["id"], "kind": p["kind"], "ids": ids, "n_prompt": len(toks), "stop": stop, "bos": 1})
        with open(out, "w") as f:
            for r in lines:
                f.write(json.dumps(r) + "\n")
        side.update({"skipped": skipped, "generation": {"greedy": True, "thinking": "off", "max_new": mx, "max_len": max_len,
                                                        "min_new": min_new}, "input_sha256": qc.file_sha256(one("--qs-prompts"))})
    elif mode == "reference":
        recs = qc.read_jsonl(one("--qs-corpus"))
        qmode = one("--qs-mode")
        roles = [int(x) for x in one("--qs-roles", "1,2").split(",")]
        tau, cap, m, seed = float(one("--qs-tau")), int(one("--qs-cap")), int(one("--qs-tail")), int(one("--qs-seed"))
        rows = []
        for c, r in enumerate(recs):
            ids = r["ids"]
            for pos in qc.rows_for_mode(r, qmode, roles):
                lp, top1 = qc.log_softmax(lg(ids[:pos + 1]))
                head = qc.head_cut(lp, tau, cap)
                Lp = qc.tail_mass(lp, head)
                tail = qc.tail_sample(lp, head, Lp, m, seed, c, pos) if np.float32(Lp) > 0 else np.zeros(0, np.int32)
                rows.append({"seq_index": c, "pos": pos, "leftover": float(np.float32(Lp)), "target_lp": float(np.float32(lp[ids[pos + 1]])), "top1": top1,
                             "head_ids": head, "head_lp": lp[head].astype(np.float32), "tail_ids": tail,
                             "tail_lp": lp[tail].astype(np.float32)})
        qc.write_qsrf(out, V, rows)
        side["input_sha256"] = qc.file_sha256(one("--qs-corpus"))
    elif mode in ("project", "dump"):
        req = qc.read_request(one("--qs-request"))
        if req["vocab_sha256"] != VOCAB_SHA:
            side["failure"] = "vocab mismatch"
            qc.jdump(out + ".json", side)
            return 3
        prows, drows = [], []
        for si, s in enumerate(req["seqs"]):
            toks = [int(t) for t in s["tokens"]]
            if n_ctx < len(toks):
                side["failure"] = "n_ctx too small"
                qc.jdump(out + ".json", side)
                return 2
            for pos, head, tail in s["rows"]:
                x = lg(toks[:pos + 1])
                if mode == "dump":
                    drows.append((si, pos, x))
                    continue
                lp, top1 = qc.log_softmax(x)
                Lq_d = qc.tail_mass(lp, head)
                Lq = float(np.float32(Lq_d))
                if Lq == 0.0 and Lq_d > 0.0:         # the C++ floors only when the double sum is > 0
                    Lq = 2.0 ** -149
                at = np.concatenate([head, tail]).astype(np.int64)
                prows.append((Lq, float(np.float32(lp[toks[pos + 1]])), top1, lp[at].astype(np.float32)))
        (qc.write_qsdp if mode == "dump" else qc.write_qspj)(out, V, drows if mode == "dump" else prows)
        side["input_sha256"] = qc.file_sha256(one("--qs-request"))
    else:
        return 2
    side.update({"ok": True, "output_sha256": qc.file_sha256(out), "n_rows": 0, "ended": time.time(), "seconds": time.time() - t0})
    qc.jdump(out + ".json", side)
    return 0


if __name__ == "__main__":
    sys.exit(main())
