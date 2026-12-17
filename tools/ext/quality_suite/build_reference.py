#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Adapted from Basalt tools/quality_suite/extract.py, make_req.py and slim_ref.py (https://github.com/jesdga95/basalt, commit 8ae27925).
# Copyright (c) 2026 Jesús Gulfo. MIT License; the full text is in LICENSE-basalt in this directory.
# Changes for llama.cpp: the reference comes from llama-qsuite (fp32 log-probabilities, explicit placement, tail samples) instead of vLLM. The changes are under the llama.cpp licence (MIT, the ggml authors).
"""Reference builder of the quality suite: corpus, reference rows, the safetensors file, the release checks, requests,
the bias check and slim.

Method and file format adapted from Basalt's quality suite (MIT, Jesús Gulfo)."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import qs_common as qc  # noqa: E402

REQUIRED_META = ("format", "compat", "row_semantics", "roles", "mode", "reference_engine", "model_file", "model_sha256", "model_sha256_all",
                 "model_files", "model_sha256_source", "n_vocab", "vocab_sha256", "build_commit", "projector_sha256", "binary_files", "ref_args",
                 "ref_env", "settings", "generation", "corpus_sha256", "prompts_sha256", "manifest_sha256",
                 "manifest_format", "manifest_seed", "ids", "kinds", "sources", "licences", "n_convs", "ref_key", "created")
FORMAT = "llama-qsuite-reference-v1"
GIB = 2 ** 30


# ---------------------------------------------------------------------------------------------------- arguments
def check_ref_args(args):
    """The problems of a reference configuration (empty = fine): every run-dependent value must be explicit."""
    pa = qc.parse_args(args)
    have = {}
    for f, v in pa:
        have[f] = v
    probs = []
    names = {f for f, _ in pa}
    for flag, label in (("-c", "-c N"), ("-t", "-t N"), ("-b", "-b N"), ("-ub", "-ub N"), ("-ctk", "-ctk T"),
                        ("-ctv", "-ctv T"), ("-dev", "-dev D (or -dev none)")):
        if flag not in names:
            probs.append("missing %s" % label)
    fit = have.get("--fit")
    if "--fit" not in names or str(fit).lower() not in ("off", "0", "false", "no"):
        probs.append("--fit must be off (placement may not depend on free memory)")
    ngl = have.get("-ngl")
    if "-ngl" not in names:
        probs.append("missing -ngl N (or -ngl all)")
    elif str(ngl).lower() in ("auto", "-1") or ngl is None:
        probs.append("-ngl must be a number or all, not auto")
    fa = have.get("-fa")
    if "-fa" not in names:
        probs.append("missing -fa on|off")
    elif str(fa).lower() not in ("on", "off", "1", "0", "true", "false"):
        probs.append("-fa must be on or off, not auto")
    dev = have.get("-dev")
    if dev and str(dev).lower() != "none" and len([x for x in str(dev).split(",") if x]) > 1:
        sm = have.get("-sm")
        if not ((sm is not None and str(sm).lower() == "none") or "-ts" in names):
            probs.append("several devices need -sm none or an explicit -ts")
    if any(f.startswith("--chat-template") for f, _ in pa):
        probs.append("--chat-template* is not allowed")
    toks = [qc.option_name(t) for t in (__import__("shlex").split(args) if isinstance(args, str) else list(args))]
    bad = sorted({t for t in toks if t in qc.NETWORK_OPTIONS})
    if bad:
        probs.append("network-fetch options are refused (local files only): %s" % ", ".join(bad))
    bad = sorted({t for t in toks if t in qc.EXTRA_FILE_OPTIONS})
    if bad:
        probs.append("options that load files outside the model identity are refused: %s" % ", ".join(bad))
    return probs


# ---------------------------------------------------------------------------------------------------- assemble
def _enc(v):
    return v if isinstance(v, str) else json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def assemble(corpus_recs, qsrf_rows, meta):
    """Pack the corpus records and the QSRF rows into the reference tensors and metadata."""
    lens = [len(r["ids"]) for r in corpus_recs]
    conv_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    N = int(conv_off[-1])
    tokens = np.concatenate([np.asarray(r["ids"], np.int32) for r in corpus_recs]) if lens else np.zeros(0, np.int32)
    roles = np.concatenate([qc.roles_from_corpus(r) for r in corpus_recs]) if lens else np.zeros(0, np.uint8)
    k_arr = np.zeros(N, np.int64)
    m_arr = np.zeros(N, np.int64)
    leftover = np.zeros(N, np.float32)
    target = np.zeros(N, np.float32)
    by_g = {}
    for r in qsrf_rows:
        c, pos = int(r["seq_index"]), int(r["pos"])
        if not 0 <= c < len(lens) or not 0 <= pos < lens[c] - 1:
            raise ValueError("reference row (seq %d, pos %d) is outside the corpus" % (c, pos))
        g = int(conv_off[c]) + pos
        if g in by_g:
            raise ValueError("duplicate reference row (seq %d, pos %d)" % (c, pos))
        by_g[g] = r
        k_arr[g], m_arr[g] = len(r["head_ids"]), len(r["tail_ids"])
        leftover[g], target[g] = r["leftover"], r["target_lp"]
    ids_l, lp_l, tid_l, tlp_l = [], [], [], []
    for g in sorted(by_g):
        r = by_g[g]
        ids_l.append(np.asarray(r["head_ids"], np.int32))
        lp_l.append(np.asarray(r["head_lp"], np.float32))
        tid_l.append(np.asarray(r["tail_ids"], np.int32))
        tlp_l.append(np.asarray(r["tail_lp"], np.float32))
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)  # noqa: E731
    tensors = {"tokens": tokens, "roles": roles, "conv_off": conv_off,
               "row_off": np.concatenate([[0], np.cumsum(k_arr)]).astype(np.int64),
               "topk_ids": cat(ids_l, np.int32), "topk_lp": cat(lp_l, np.float32), "leftover": leftover,
               "target_lp": target, "tail_off": np.concatenate([[0], np.cumsum(m_arr)]).astype(np.int64),
               "tail_ids": cat(tid_l, np.int32), "tail_lp": cat(tlp_l, np.float32)}
    md = {"format": FORMAT, "compat": "basalt-quality-v2-reference (core tensors)",
          "row_semantics": "row i = distribution over token i+1 given tokens 0..i; stored where the mode says (never at a conversation's last token)",
          "roles": "0 BOS 1 assistant 2 other", "n_convs": len(corpus_recs),
          "ids": [r["id"] for r in corpus_recs], "kinds": [r.get("kind", "") for r in corpus_recs],
          "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for k, v in meta.items():
        md[k] = v
    md.setdefault("sources", [])
    md.setdefault("licences", {})
    return tensors, {k: _enc(v) for k, v in md.items()}


# ---------------------------------------------------------------------------------------------------- release checks
def _settings(metadata):
    try:
        return json.loads(metadata.get("settings", "{}")) or {}
    except ValueError:
        return {}


def verify(tensors, metadata, allow_unverified_model=False):
    """Release check 1: [(name, ok, detail)]. The model identity must have been computed from the file."""
    res = []
    ro, to, co = tensors["row_off"], tensors["tail_off"], tensors["conv_off"]
    N = len(tensors["tokens"])
    st = _settings(metadata)
    tau, cap = float(st.get("tau", 1e-6)), int(st.get("cap", 256))
    n_vocab = int(metadata.get("n_vocab", 2 ** 31 - 1) or 2 ** 31 - 1)
    mode = metadata.get("mode", "serve")
    sel = set(int(x) for x in st.get("qs_roles", [1, 2]))

    def add(name, ok, detail=""):
        res.append((name, bool(ok), detail))
    src = metadata.get("model_sha256_source")
    add("model_identity_computed", src == "computed" or allow_unverified_model, "model_sha256_source: %s" % src)
    mono = all(len(x) >= 1 and np.all(np.diff(x) >= 0) for x in (ro, to, co))
    add("offsets_monotone", mono and ro[0] == 0 and to[0] == 0 and co[0] == 0 and ro[-1] == len(tensors["topk_ids"]) and to[-1] == len(tensors["tail_ids"]) and co[-1] == N and len(ro) == N + 1 and len(to) == N + 1,
        "row_off, tail_off and conv_off are non-decreasing and end at the array lengths")
    if not mono:
        return res + [("rest_skipped", False, "offsets are broken")]
    k = np.diff(ro)
    m = np.diff(to)
    last = co[1:] - 1
    add("no_row_at_last_token", bool(np.all(k[last[co[1:] > co[:-1]]] == 0)), "")
    exp = np.zeros(N, bool)
    roles = tensors["roles"]
    for c in range(len(co) - 1):
        a, b = int(co[c]), int(co[c + 1])
        if b - a >= 2:
            tr = roles[a + 1:b]
            exp[a:b - 1] = (tr == 1) if mode == "serve" else np.isin(tr, list(sel))
    add("rows_where_mode_says", bool(np.array_equal(k > 0, exp)), "mode %s" % mode)
    ok_ids, ok_sorted, ok_mass, ok_left, ok_tail_iff, ok_tail_out = True, True, True, True, True, True
    ulp_tau = float(np.nextafter(np.float32(tau), np.float32(1.0)))
    bad = []
    for g in np.nonzero(k > 0)[0]:
        a, b = int(ro[g]), int(ro[g + 1])
        ids, lp = tensors["topk_ids"][a:b], tensors["topk_lp"][a:b].astype(np.float64)
        left = float(tensors["leftover"][g])
        if len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= n_vocab:
            ok_ids = False
            bad.append(("ids", int(g)))
        if np.any(np.diff(lp) > 0):
            ok_sorted = False
        if abs(float(np.sum(np.exp(lp))) + left - 1.0) > 1e-5:
            ok_mass = False
        if b - a < cap and left > ulp_tau:
            ok_left = False
        t0, t1 = int(to[g]), int(to[g + 1])
        want = left > 0 and int(st.get("tail_samples", 8)) > 0
        if (t1 > t0) != want or (want and t1 - t0 != int(st.get("tail_samples", 8))):
            ok_tail_iff = False
        if t1 > t0 and (np.any(np.isin(tensors["tail_ids"][t0:t1], ids)) or tensors["tail_ids"][t0:t1].min() < 0
                        or tensors["tail_ids"][t0:t1].max() >= n_vocab):
            ok_tail_out = False
    for g in np.nonzero((k == 0) & (m > 0))[0]:
        ok_tail_iff = False
    add("head_ids_unique_in_vocab", ok_ids)
    add("head_lp_nonincreasing", ok_sorted)
    add("mass_sums_to_one", ok_mass, "|sum(exp(topk_lp)) + leftover - 1| <= 1e-5")
    add("leftover_below_tau_unless_cap", ok_left, "leftover <= tau (one f32 ulp) unless k == cap")
    add("tail_samples_iff_leftover", ok_tail_iff, "tail samples exist iff the stored f32 leftover > 0 and m > 0")
    add("tail_outside_head", ok_tail_out)
    rows = k > 0
    add("target_lp_finite", bool(np.all(np.isfinite(tensors["target_lp"][rows])) and np.all(np.isfinite(tensors["topk_lp"]))
                                 and np.all(np.isfinite(tensors["tail_lp"]))))
    miss = [x for x in REQUIRED_META if x not in metadata]
    ok_json = True
    for key in ("settings", "ref_args", "ref_env", "generation", "ids", "kinds", "sources", "licences", "model_files", "binary_files"):
        try:
            json.loads(metadata.get(key, "null"))
        except ValueError:
            ok_json = False
    add("metadata_complete", not miss and ok_json, "missing: %s" % ", ".join(miss) if miss else "")
    return res


def greedy_consistency(tensors):
    """(assistant rows, rows whose top-1 equals the next token)."""
    ro, roles = tensors["row_off"], tensors["roles"]
    n = eq = 0
    for g in np.nonzero(np.diff(ro) > 0)[0]:
        if roles[g + 1] == 1:
            n += 1
            eq += int(tensors["topk_ids"][ro[g]] == tensors["tokens"][g + 1])
    return n, eq


def _first_assistant(roles_conv):
    w = np.nonzero(roles_conv == 1)[0]
    return int(w[0]) if len(w) else len(roles_conv)


def make_request(tensors, metadata, slice="full", role="assistant", max_rows=None, stride=None):
    """The request sequences for the existing rows of the chosen slice and role."""
    co, ro, to, roles = tensors["conv_off"], tensors["row_off"], tensors["tail_off"], tensors["roles"]
    st = _settings(metadata)
    stride = stride or int(st.get("smoke_stride", 10))
    convs = qc.smoke_convs(len(co) - 1, stride) if slice == "smoke" else range(len(co) - 1)
    want = {"assistant": (1,), "other": (2,), "all": (1, 2)}[role]
    sel = []
    for c in convs:
        a, b = int(co[c]), int(co[c + 1])
        for g in range(a, b - 1):
            if ro[g + 1] > ro[g] and roles[g + 1] in want:
                sel.append((c, g - a, g))
    if max_rows:
        step = -(-len(sel) // int(max_rows))
        sel = sel[::max(1, step)]
    seqs, cur = [], None
    for c, pos, g in sel:
        if cur is None or cur["conv_index"] != c:
            a, b = int(co[c]), int(co[c + 1])
            cur = {"tokens": tensors["tokens"][a:b], "n_prompt": _first_assistant(roles[a:b]), "conv_index": c, "rows": []}
            seqs.append(cur)
        cur["rows"].append((pos, tensors["topk_ids"][ro[g]:ro[g + 1]], tensors["tail_ids"][to[g]:to[g + 1]]))
    return seqs


def slim(tensors, keep_roles, **recut):
    """Drop the rows whose target role is not kept. Never re-cuts: tau, cap and tail options are refused."""
    bad = [k for k, v in recut.items() if v is not None]
    if bad:
        raise ValueError("slim cannot re-cut the heads (%s): build the reference again" % ", ".join(bad))
    ro, to, roles = tensors["row_off"], tensors["tail_off"], tensors["roles"]
    N = len(tensors["tokens"])
    keep = np.zeros(N, bool)
    keep[:-1] = np.isin(roles[1:], list(keep_roles))
    keep &= np.diff(ro) > 0
    k = np.where(keep, np.diff(ro), 0)
    m = np.where(keep, np.diff(to), 0)
    ei = np.concatenate([np.arange(ro[g], ro[g + 1]) for g in np.nonzero(keep)[0]] or [np.zeros(0, np.int64)]).astype(np.int64)
    ti = np.concatenate([np.arange(to[g], to[g + 1]) for g in np.nonzero(keep)[0]] or [np.zeros(0, np.int64)]).astype(np.int64)
    out = dict(tensors)
    out.update({"row_off": np.concatenate([[0], np.cumsum(k)]).astype(np.int64), "tail_off": np.concatenate([[0], np.cumsum(m)]).astype(np.int64),
                "topk_ids": tensors["topk_ids"][ei], "topk_lp": tensors["topk_lp"][ei],
                "tail_ids": tensors["tail_ids"][ti], "tail_lp": tensors["tail_lp"][ti],
                "leftover": np.where(keep, tensors["leftover"], 0).astype(np.float32),
                "target_lp": np.where(keep, tensors["target_lp"], 0).astype(np.float32)})
    return out


# ---------------------------------------------------------------------------------------------------- ref key and runs
def ref_key(meta):
    st = _settings(meta)
    parts = [meta["model_sha256"], meta.get("model_sha256_all"), meta["build_commit"], meta["projector_sha256"], qc.normalize_args(json.loads(meta["ref_args"])),
             json.loads(meta["ref_env"]), st.get("limit_per_kind"), meta["mode"], st.get("tau"), st.get("cap"), st.get("tail_samples"), st.get("seed"),
             meta["prompts_sha256"], meta["manifest_sha256"]]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def _extras(ref_env):
    """The variables the suite sets itself: LLAMA_EXT_MODEL_TUNE=0 and the user's --ref-env (no scrubbed prefixes)."""
    bad = [k for k in (ref_env or {}) if k.startswith(("LLAMA_ARG_", "LLAMA_EXT_", "GGML_")) or qc.secret_name(k)]
    if bad:
        raise BuildError("--ref-env may not set %s (the scrub removes them; LLAMA_EXT_MODEL_TUNE is always 0)" % ", ".join(bad), 2)
    e = {"LLAMA_EXT_MODEL_TUNE": "0"}
    e.update(ref_env or {})
    return e


def _env(ref_env):
    return qc.scrubbed_env(_extras(ref_env))


def _parse_kv(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = v
    return out


class BuildError(Exception):
    def __init__(self, msg, code=1):
        super().__init__(msg)
        self.code = code


def _store(a, cfg, bin_dir, model, argv, env, workload, results, ok, failure, log):
    if a.get("no_store") or not cfg.get("measurements_store"):
        return
    import qs_store
    qs_store.record(a["work_dir"], cfg, bin_dir, model, argv, qc.record_env(env), workload, results, ok=ok, failure=failure, log_path=log,
                    store_mod=a.get("store_mod"), session_cls=a.get("session_cls"))


def _run(a, cfg, cmd, env, log, workload, outputs=()):
    rc = qc.run_logged(cmd, env, log)
    side = cmd[cmd.index("--qs-out") + 1] + ".json" if "--qs-out" in cmd else None
    ok = rc == 0
    failure = None if ok else "exit %d" % rc
    if side:
        try:
            sd = qc.read_sidecar(side)
            if sd.get("ok") is False:
                ok = False
                failure = failure or str(sd.get("failure") or "sidecar ok:false")
        except (ValueError, OSError) as e:
            ok, failure = False, str(e)
    out_sha = qc.file_sha256(cmd[cmd.index("--qs-out") + 1]) if side and os.path.exists(cmd[cmd.index("--qs-out") + 1]) else None
    _store(a, cfg, os.path.dirname(os.path.abspath(cmd[0])), a["model"], cmd, env, workload, {"exit": rc, "out_sha256": out_sha}, ok, failure, log)
    if not ok:
        raise BuildError("%s failed (%s); see %s" % (cmd[1], failure, log), 3 if rc == 3 else 1)
    return qc.read_sidecar(side) if side else {}


def build(a):
    """The build subcommand; `a` is a dict (see main)."""
    cfg = a["cfg"]
    _extras(a.get("ref_env"))
    ref_args = __import__("shlex").split(a["ref_args"]) if isinstance(a["ref_args"], str) else list(a["ref_args"])
    probs = check_ref_args(ref_args)
    if probs:
        raise BuildError("reference configuration refused: " + "; ".join(probs), 2)
    n_ctx = qc.context_size(cfg)
    if int(qc.arg_value(ref_args, "-c")) != n_ctx:
        raise BuildError("-c must be the reference's one n_ctx (%d)" % n_ctx, 2)
    if not a.get("no_store") and not cfg.get("measurements_store"):
        raise BuildError("the config has no measurements_store; pass --no-store", 2)
    prompts = qc.read_jsonl(a["prompts"])
    manifest = qc.jload(a["manifest"])
    mids = [it["id"] for it in manifest["items"]]
    if [p["id"] for p in prompts] != mids:
        raise BuildError("the prompt ids are not the manifest's item ids in the same order", 2)
    by_id = {it["id"]: it for it in manifest["items"]}
    out = a["out_dir"]
    os.makedirs(out, exist_ok=True)
    pfile = a["prompts"]
    if a.get("limit_per_kind"):
        cnt, keep = {}, []
        for p in prompts:
            cnt[p["kind"]] = cnt.get(p["kind"], 0) + 1
            if cnt[p["kind"]] <= a["limit_per_kind"]:
                keep.append(p)
        pfile = os.path.join(out, "prompts.limited.jsonl")
        with open(pfile, "w") as f:
            for p in keep:
                f.write(json.dumps(p) + "\n")
    env = _env(a.get("ref_env"))
    base = [a["projector"]]
    common = ["-m", a["model"]] + ref_args
    corpus = os.path.join(out, "corpus.jsonl")
    mx = cfg["qsuite_max_new"]
    cmd = base + ["corpus", "--qs-prompts", pfile, "--qs-out", corpus, "--qs-max-len", str(cfg["qsuite_max_len"]),
                  "--qs-min-new", str(cfg["qsuite_min_new"])]
    for kd in sorted(mx):
        cmd += ["--qs-max-new", "%s=%s" % (kd, mx[kd])]
    cside = _run(a, cfg, cmd + common, env, corpus + ".log", {"role": "reference", "mode": "corpus", "label": "corpus"})
    recs = qc.read_jsonl(corpus)
    corpus_sha = qc.file_sha256(corpus)
    modes = ["serve", "batch"] if a.get("mode", "both") == "both" else [a["mode"]]
    results = {}
    for mode in modes:
        results[mode] = _build_mode(a, cfg, mode, recs, corpus, corpus_sha, cside, by_id, manifest, env, base, common, ref_args, n_ctx, out)
    return results


def _build_mode(a, cfg, mode, recs, corpus, corpus_sha, cside, by_id, manifest, env, base, common, ref_args, n_ctx, out):
    roles_sel = [1] if mode == "serve" else [1, 2]
    qsrf = os.path.join(out, "ref_rows.%s.bin" % mode)
    cmd = base + ["reference", "--qs-corpus", corpus, "--qs-out", qsrf, "--qs-mode", mode, "--qs-roles", ",".join(map(str, roles_sel)),
                  "--qs-tau", repr(cfg["qsuite_tau"]), "--qs-cap", str(cfg["qsuite_cap"]), "--qs-tail", str(cfg["qsuite_tail_samples"]),
                  "--qs-seed", str(cfg["qsuite_seed"])] + common
    for attempt in (1, 2):
        side = _run(a, cfg, cmd, env, qsrf + ".log", {"role": "reference", "mode": mode, "label": "reference_%s" % mode})
        nv, rows = qc.read_qsrf(qsrf)
        meta = _meta(a, cfg, mode, recs, corpus_sha, cside, side, by_id, manifest, ref_args, n_ctx, roles_sel)
        if meta["model_sha256_source"] != "computed" and not a.get("allow_unverified_model"):
            raise BuildError("the model identity was not computed from the file (source: %s); pass --allow-unverified-model" %
                             meta["model_sha256_source"], 2)
        tensors, md = assemble(recs, rows, meta)
        n, eq = greedy_consistency(tensors)
        if mode != "serve" or n == eq:
            break
    if mode == "serve" and n != eq:
        raise BuildError("nondeterministic reference configuration: top-1 differs from the next token on %d of %d rows (twice)" % (n - eq, n), 1)
    md["ref_key"] = ref_key(md)
    path = os.path.join(out, "ref.%s.safetensors" % mode)
    qc.st_save(path, tensors, md)
    ver = verify(tensors, md, bool(a.get("allow_unverified_model")))
    sp = _self_project(a, cfg, tensors, md, env, base, common, out, mode)
    ok_ver = all(x[1] for x in ver)
    comp = {"ref_key": md["ref_key"], "file_sha256": qc.file_sha256(path), "metadata": {k: v for k, v in md.items() if k != "ids"},
            "n_tokens": int(len(tensors["tokens"])), "rows_by_role": _rows_by_role(tensors),
            "mean_k": float(np.diff(tensors["row_off"])[np.diff(tensors["row_off"]) > 0].mean()) if len(tensors["topk_ids"]) else 0.0,
            "cap_hit_rows": int((np.diff(tensors["row_off"]) >= int(cfg["qsuite_cap"])).sum()),
            "rows_leftover_gt_tau": int((tensors["leftover"] > cfg["qsuite_tau"]).sum()),
            "release": {"verify": [{"name": n_, "ok": o, "detail": d} for n_, o, d in ver],
                        "greedy_consistency": {"rows": n, "equal": eq, "applies": mode == "serve"},
                        "self_project": sp},
            "greedy_consistency": {"rows": n, "equal": eq}, "released": False, "bias": None,
            "skipped": side.get("skipped", cside.get("skipped", []))}
    comp["pre_release_ok"] = bool(ok_ver and sp["ok"] and (mode != "serve" or n == eq))
    with open(path + ".json", "w") as f:
        json.dump(comp, f, indent=1)
    return {"path": path, "ref_key": md["ref_key"], "verify_ok": ok_ver, "self_project_ok": sp["ok"], "greedy": [n, eq]}


def _rows_by_role(tensors):
    has = np.diff(tensors["row_off"]) > 0
    return {str(r): int((has[:-1] & (tensors["roles"][1:] == r)).sum()) for r in (1, 2)}


def _meta(a, cfg, mode, recs, corpus_sha, cside, side, by_id, manifest, ref_args, n_ctx, roles_sel):
    prompts_sha, manifest_sha = qc.file_sha256(a["prompts"]), qc.file_sha256(a["manifest"])
    eff = {k: side.get(k) for k in ("n_ctx", "n_batch", "n_ubatch", "n_threads", "type_k", "type_v", "flash_attn", "n_gpu_layers",
                                    "tensor_overrides", "devices_used", "split_mode", "main_gpu", "tensor_split")}
    eff.update({"tau": cfg["qsuite_tau"], "cap": cfg["qsuite_cap"], "tail_samples": cfg["qsuite_tail_samples"],
                "seed": cfg["qsuite_seed"], "qs_roles": roles_sel, "smoke_stride": cfg["qsuite_smoke_stride"]})
    eff["n_ctx"] = eff.get("n_ctx") or n_ctx
    eff["limit_per_kind"] = a.get("limit_per_kind")
    cuda = {k: v for k, v in (side.get("env") or {}).items() if k.startswith("CUDA_") and not qc.secret_name(k)}
    ref_env = _extras(a.get("ref_env"))          # exactly what ran
    ref_env.update(cuda)
    srcs = [by_id[r["id"]].get("repo", "") for r in recs]
    lic = {by_id[r["id"]].get("repo", ""): manifest["repos"].get(by_id[r["id"]].get("repo", ""), {}).get("license", "") for r in recs}
    return {"mode": mode, "reference_engine": "llama.cpp llama-qsuite (%s)" % side.get("build_commit", ""),
            "model_file": side.get("model_file"), "model_sha256": side.get("model_sha256"),
            "model_files": side.get("model_files") or qc.model_files_of(a["model"]), "model_sha256_all": side.get("model_sha256_all"),
            "model_sha256_source": side.get("model_sha256_source", "unknown"), "n_vocab": side.get("n_vocab"), "vocab_sha256": side.get("vocab_sha256"),
            "build_commit": side.get("build_commit"), "projector_sha256": side.get("projector_sha256"),
            "binary_files": side.get("binary_files", []), "ref_args": ref_args, "ref_env": ref_env, "settings": eff,
            "generation": cside.get("generation", {}), "corpus_sha256": corpus_sha, "prompts_sha256": prompts_sha,
            "manifest_sha256": manifest_sha, "manifest_format": manifest.get("format"), "manifest_seed": manifest.get("seed"),
            "sources": srcs, "licences": lic}


def _self_project(a, cfg, tensors, md, env, base, common, out, mode):
    seqs = make_request(tensors, md, "full", "assistant" if mode == "serve" else "all")
    req = os.path.join(out, "req.%s.full.bin" % mode)
    qc.write_request(req, seqs, int(md["n_vocab"]), md["vocab_sha256"], mode == "serve")
    pj = os.path.join(out, "self_project.%s.bin" % mode)
    cmd = base + ["project", "--qs-request", req, "--qs-out", pj, "--qs-mode", mode] + common
    _run(a, cfg, cmd, env, pj + ".log", {"role": "reference", "mode": mode, "label": "self_project_%s" % mode})
    req_d = qc.read_request(req)
    ks, ms = qc.request_shape(req_d)
    o = qc.read_qspj(pj, ks, ms)
    co, ro, to = tensors["conv_off"], tensors["row_off"], tensors["tail_off"]
    diff, i, floored = 0, 0, 0
    tiny = np.float32(2.0 ** -149).tobytes()
    for s in req_d["seqs"]:
        for pos, head, tail in s["rows"]:
            g = int(co[s["conv_index"]]) + pos
            exp_lp = np.concatenate([tensors["topk_lp"][ro[g]:ro[g + 1]], tensors["tail_lp"][to[g]:to[g + 1]]]).astype("<f4")
            lo, sl = o["leftover"][i].tobytes(), tensors["leftover"][g].tobytes()
            # the projector floors its leftover to 2^-149 while the reference stores f32(Lp) = 0 (spec release check 3, exception)
            fl = bool(tensors["leftover"][g] == 0 and lo == tiny)
            same = (np.array_equal(o["lp"][i].view("<u4"), exp_lp.view("<u4")) and (lo == sl or fl)
                    and o["target_lp"][i].tobytes() == tensors["target_lp"][g].tobytes() and int(o["top1"][i]) == int(head[0]))
            diff += not same
            floored += bool(same and fl)
            i += 1
    return {"ok": diff == 0, "rows": i, "mismatched_rows": diff, "bitwise": True, "lq_floor_exception_rows": floored}


# ---------------------------------------------------------------------------------------------------- bias-check
def bias_check(a):
    import score
    cfg = a["cfg"]
    tensors, meta = qc.st_load(a["ref"])
    st = _settings(meta)
    mode = meta["mode"]
    if meta.get("model_sha256_source") != "computed" and not a.get("allow_unverified_model"):
        raise BuildError("the reference's model identity was not computed from the file; pass --allow-unverified-model", 2)
    n_ctx = int(st["n_ctx"])
    ref_args = qc.set_arg(json.loads(meta["ref_args"]), "-c", n_ctx)
    cand_args = qc.set_arg(__import__("shlex").split(a["cand_args"]), "-c", n_ctx)
    cenv = _parse_kv(a.get("cand_env"))
    if [k for k in cenv if k.startswith("LLAMA_ARG_") or qc.secret_name(k)]:
        raise BuildError("--cand-env may not set LLAMA_ARG_* or secret-looking names", 2)
    for nm, args_ in (("reference", ref_args), ("candidate", cand_args)):
        pr = check_ref_args(args_)
        if pr:
            raise BuildError("%s configuration refused: %s" % (nm, "; ".join(pr)), 2)
    seqs = make_request(tensors, meta, "smoke", "assistant" if mode == "serve" else "all", int(a.get("rows") or cfg["qsuite_bias_rows"]),
                        stride=int(cfg["qsuite_smoke_stride"]))
    n_rows = sum(len(s["rows"]) for s in seqs)
    need = n_rows * int(meta["n_vocab"]) * 4 * 2
    out = a["out_dir"]
    os.makedirs(out, exist_ok=True)
    free = shutil.disk_usage(out).free
    if free - need < float(cfg["disk_floor_gib"]) * GIB:
        raise BuildError("the dumps need %.2f GiB and would leave less than disk_floor_gib free" % (need / GIB), 2)
    req = os.path.join(out, "req.bias.bin")
    qc.write_request(req, seqs, int(meta["n_vocab"]), meta["vocab_sha256"], mode == "serve")
    dumps = []
    try:
        for nm, args_, extra in (("ref", ref_args, {}), ("cand", cand_args, cenv)):
            env = qc.scrubbed_env(json.loads(meta["ref_env"]) if nm == "ref" else extra)
            d = os.path.join(out, "dump.%s.bin" % nm)
            dumps.append(d)
            cmd = [a["projector"], "dump", "--qs-request", req, "--qs-out", d, "--qs-mode", mode, "-m", a["model"]] + [str(x) for x in args_]
            _run({"no_store": a.get("no_store"), "work_dir": a["work_dir"], "model": a["model"]}, cfg, cmd, env, d + ".log",
                 {"role": "bias", "mode": mode, "label": "bias_dump_" + nm})
        res = score.bias((tensors, meta), req, dumps[0], dumps[1], cfg)
    finally:
        for d in dumps:
            if os.path.exists(d):
                os.remove(d)
    with open(os.path.join(out, "bias.json"), "w") as f:
        json.dump(score._jsonable(res), f, indent=1)
    cp = a["ref"] + ".json"
    if os.path.exists(cp):
        comp = qc.jload(cp)
        comp["bias"] = res
        comp["released"] = bool(res["release"] and comp.get("pre_release_ok"))
        with open(cp, "w") as f:
            json.dump(score._jsonable(comp), f, indent=1)
    return res


# ---------------------------------------------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=qc.CREDIT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--projector", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--ref-args", required=True)
    p.add_argument("--ref-env", action="append")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--config")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", default="both", choices=["serve", "batch", "both"])
    p.add_argument("--limit-per-kind", type=int)
    p.add_argument("--allow-unverified-model", action="store_true")
    p.add_argument("--no-store", action="store_true")
    p = sub.add_parser("request")
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--slice", default="full", choices=["full", "smoke"])
    p.add_argument("--role", default="assistant", choices=["assistant", "other", "all"])
    p.add_argument("--max-rows", type=int)
    p = sub.add_parser("verify")
    p.add_argument("--ref", required=True)
    p.add_argument("--allow-unverified-model", action="store_true")
    p.add_argument("--json")
    p = sub.add_parser("bias-check")
    p.add_argument("--ref", required=True)
    p.add_argument("--projector", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--cand-args", required=True)
    p.add_argument("--cand-env", action="append")
    p.add_argument("--allow-unverified-model", action="store_true")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--config")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--rows", type=int)
    p.add_argument("--no-store", action="store_true")
    p = sub.add_parser("slim")
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--roles", required=True)
    for opt in ("--tau", "--cap", "--tail"):
        p.add_argument(opt, help="refused: slim never re-cuts")
    return ap


def main(argv=None):
    ap = build_parser()
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        if a.cmd == "build":
            cfg = qc.load_config(a.config)
            d = vars(a).copy()
            d.update(cfg=cfg, ref_env=_parse_kv(a.ref_env))
            res = build(d)
            for mode, r in res.items():
                print("BUILD %s ref_key=%s verify=%s self_project=%s greedy=%d/%d path=%s" %
                      (mode, r["ref_key"], "PASS" if r["verify_ok"] else "FAIL", "PASS" if r["self_project_ok"] else "FAIL",
                       r["greedy"][1], r["greedy"][0], r["path"]))
            return 0 if all(r["verify_ok"] and r["self_project_ok"] for r in res.values()) else 1
        if a.cmd == "request":
            tensors, meta = qc.st_load(a.ref)
            seqs = make_request(tensors, meta, a.slice, a.role, a.max_rows)
            qc.write_request(a.out, seqs, int(meta["n_vocab"]), meta["vocab_sha256"], meta["mode"] == "serve")
            print("REQUEST %s sequences=%d rows=%d" % (a.out, len(seqs), sum(len(s["rows"]) for s in seqs)))
            return 0
        if a.cmd == "verify":
            tensors, meta = qc.st_load(a.ref)
            res = verify(tensors, meta, a.allow_unverified_model)
            for n, ok, d in res:
                print("VERIFY %s %s %s" % (n, "PASS" if ok else "FAIL", d))
            if a.json:
                with open(a.json, "w") as f:
                    json.dump([{"name": n, "ok": o, "detail": d} for n, o, d in res], f, indent=1)
            return 0 if all(r[1] for r in res) else 1
        if a.cmd == "bias-check":
            d = vars(a).copy()
            d.update(cfg=qc.load_config(a.config))
            r = bias_check(d)
            print("BIAS release=%s bias_hat=%.3g bias_bucket=%.3g" % (r["release"], r["bias_hat"][0], r["bias_bucket"][0]))
            return 0 if r["release"] else 1
        if a.cmd == "slim":
            if a.tau or a.cap or a.tail:
                print("slim: re-cutting is refused; build the reference again", file=sys.stderr)
                return 2
            tensors, meta = qc.st_load(a.ref)
            roles_kept = [int(x) for x in a.roles.split(",")]
            st = _settings(meta)
            st["qs_roles"] = roles_kept
            meta = dict(meta, settings=_enc(st), slimmed_from=meta.get("ref_key", ""))
            meta["ref_key"] = hashlib.sha256((meta["slimmed_from"] + "|" + ",".join(map(str, roles_kept))).encode()).hexdigest()[:12]
            qc.st_save(a.out, slim(tensors, roles_kept), meta)
            return 0
    except BuildError as e:
        print("%s: %s" % (a.cmd, e), file=sys.stderr)
        return e.code
    except (qc.FormatError, ValueError, OSError) as e:
        print("%s: %s" % (a.cmd, e), file=sys.stderr)
        return 2
    except Exception as e:   # qs_store.StoreRefused and friends
        print("%s: %s" % (a.cmd, e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
