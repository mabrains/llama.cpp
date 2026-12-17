#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Adapted from Basalt tools/quality_suite/score.py (https://github.com/jesdga95/basalt, commit 8ae27925).
# Copyright (c) 2026 Jesús Gulfo. MIT License; the full text is in LICENSE-basalt in this directory.
# Changes for llama.cpp: tail-sample correction, all-row PPL, conversation bootstrap with splitmix64, paired sessions, gates from measured noise. The changes are under the llama.cpp licence (MIT, the ggml authors).
"""Scorer of the quality suite: KLD (top-k with leftover bucket plus an unbiased tail correction), top-1 agreement, PPL,
conversation bootstrap, paired A/B, same-session control and noise, gates, bias check and rank check.

Method and file format adapted from Basalt's quality suite (MIT, Jesús Gulfo).
Exit codes of gate and session: 0 every requested verdict passes, 1 a verdict fails or a run failed, 2 usage or
refusal, 3 no verdict (stale or unreleased reference, nondeterministic identity check, no noise for a budget)."""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import qs_common as qc  # noqa: E402

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOVERDICT = 0, 1, 2, 3
STAT_NAMES = ("kld", "kld_bucket", "tail_term", "top1", "dp_mean", "dp_rms", "ppl_test", "ppl_ref", "ln_ppl_ratio", "ppl_ratio")


class SessionError(Exception):
    def __init__(self, msg, code=EXIT_USAGE):
        super().__init__(msg)
        self.code = code


# ---------------------------------------------------------------------------------------------------- loading
def model_identity_check(meta, allow=False):
    """Refuse a reference whose model identity was not computed from the file, unless explicitly allowed."""
    src = meta.get("model_sha256_source")
    if src != "computed" and not allow:
        raise SessionError("the reference's model identity was not computed from the file (source: %s); "
                           "pass --allow-unverified-model to accept it" % src)


def load_ref(path):
    return qc.st_load(path)


def _ref_pair(ref):
    return load_ref(ref) if isinstance(ref, str) else ref


def make_joined(conv, role, k, m, rh, rt, Lp, rtgt, rtop1, th, tt, Lq, ttgt, ttop1, n_convs, cap=None, kinds=None):
    """The reference and the test numbers of the selected rows, as flat arrays (head and tail entries are concatenated
    per row). All per-row arrays have one entry per row; rh/th (head) and rt/tt (tail) are flat."""
    return {"conv": np.asarray(conv, np.int64), "role": np.asarray(role, np.uint8), "k": np.asarray(k, np.int64),
            "m": np.asarray(m, np.int64), "rh": np.asarray(rh, np.float64), "rt": np.asarray(rt, np.float64),
            "Lp": np.asarray(Lp, np.float64), "rtgt": np.asarray(rtgt, np.float64), "rtop1": np.asarray(rtop1, np.int64),
            "th": np.asarray(th, np.float64), "tt": np.asarray(tt, np.float64), "Lq": np.asarray(Lq, np.float64),
            "ttgt": np.asarray(ttgt, np.float64), "ttop1": np.asarray(ttop1, np.int64), "n_convs": int(n_convs),
            "cap": cap, "kinds": kinds}


def request_path_of(sidecar, test_path):
    argv = sidecar.get("argv") or []
    for i, a in enumerate(argv):
        if a == "--qs-request" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--qs-request="):
            return a.split("=", 1)[1]
    if sidecar.get("request"):
        return sidecar["request"]
    raise SessionError("%s: the sidecar does not name its request" % test_path)


def load_test(ref, test_path):
    """Join the reference, the request and the projector output (checks the request sha256 and the vocabulary)."""
    tensors, meta = _ref_pair(ref)
    side = qc.read_sidecar(test_path + ".json")
    if not side.get("ok"):
        raise SessionError("%s: the run failed (%s)" % (test_path, side.get("failure")))
    req_path = request_path_of(side, test_path)
    if qc.file_sha256(req_path) != side.get("input_sha256"):
        raise SessionError("%s: the request %s changed since the run" % (test_path, req_path))
    if side.get("output_sha256") and qc.file_sha256(test_path) != side["output_sha256"]:
        raise SessionError("%s: the output does not match its sidecar" % test_path)
    req = qc.read_request(req_path)
    if req["vocab_sha256"] != meta.get("vocab_sha256"):
        raise SessionError("%s: the request's vocabulary is not the reference's" % req_path, 3)
    ks, ms = qc.request_shape(req)
    out = qc.read_qspj(test_path, ks, ms)
    conv_off, ro, to = tensors["conv_off"], tensors["row_off"], tensors["tail_off"]
    roles = tensors["roles"]
    conv, role, th, tt, rh, rt, top_ref = [], [], [], [], [], [], []
    Lp, rtgt = [], []
    i = 0
    for s in req["seqs"]:
        c = s["conv_index"]
        for pos, head, tail in s["rows"]:
            g = int(conv_off[c]) + pos
            a, b = int(ro[g]), int(ro[g + 1])
            t0, t1 = int(to[g]), int(to[g + 1])
            if len(head) < 1 or not np.array_equal(s["tokens"], tensors["tokens"][int(conv_off[c]):int(conv_off[c + 1])]):
                raise SessionError("%s: request conversation %d does not match the reference" % (req_path, c))
            if b - a != len(head) or not np.array_equal(tensors["topk_ids"][a:b], head) or \
               not np.array_equal(tensors["tail_ids"][t0:t1], tail):
                raise SessionError("%s: request row (conv %d, pos %d) is not a row of this reference" % (req_path, c, pos))
            conv.append(c)
            role.append(roles[g + 1])
            rh.append(tensors["topk_lp"][a:b])
            rt.append(tensors["tail_lp"][t0:t1])
            Lp.append(tensors["leftover"][g])
            rtgt.append(tensors["target_lp"][g])
            top_ref.append(int(tensors["topk_ids"][a]))
            lp = out["lp"][i]
            th.append(lp[:len(head)])
            tt.append(lp[len(head):])
            i += 1
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)  # noqa: E731
    cap = (json.loads(meta.get("settings", "{}")) or {}).get("cap")
    return make_joined(conv, role, ks, ms, cat(rh), cat(rt), Lp, rtgt, top_ref, cat(th), cat(tt), out["leftover"],
                       out["target_lp"], out["top1"], len(conv_off) - 1, cap, json.loads(meta.get("kinds", "[]")))


# ---------------------------------------------------------------------------------------------------- per-row numbers
def per_row(d):
    """The estimators of the File format, vectorised: K_b (bucket), the tail term, K_hat = K_b + tail term, same top-1,
    dp, the NLLs of the target, and the non-finite flag (a non-finite log-probability gives an infinite KLD)."""
    k, m = d["k"], d["m"]
    R = len(k)
    with np.errstate(all="ignore"):
        seg_h = np.repeat(np.arange(R), k)
        seg_t = np.repeat(np.arange(R), m)
        a, c = d["rh"], d["th"]
        p = np.exp(a)
        head = np.bincount(seg_h, weights=p * (a - c), minlength=R)
        Lp, Lq = d["Lp"], d["Lq"]
        lead = np.where(Lp > 0, Lp * (np.log(Lp) - np.log(Lq)), 0.0)
        kb = head + lead
        lnLp = np.log(np.where(Lp > 0, Lp, 1.0))
        lnLq = np.log(Lq)
        terms = (d["rt"] - lnLp[seg_t]) - (d["tt"] - lnLq[seg_t])
        tsum = np.bincount(seg_t, weights=terms, minlength=R)
        tail = np.where((Lp > 0) & (m > 0), Lp * tsum / np.maximum(m, 1), 0.0)
        bad_h = np.bincount(seg_h, weights=(~np.isfinite(c)).astype(float), minlength=R)
        bad_t = np.bincount(seg_t, weights=(~np.isfinite(d["tt"])).astype(float), minlength=R)
        nonfinite = (bad_h + bad_t > 0) | ~np.isfinite(Lq) | ~np.isfinite(d["ttgt"]) | ~np.isfinite(kb)
        khat = kb + tail
        khat = np.where(nonfinite, np.inf, khat)
        kb = np.where(nonfinite, np.inf, kb)
        tail = np.where(nonfinite, 0.0, tail)
        first = np.concatenate([[0], np.cumsum(k)[:-1]]).astype(np.int64) if R else np.zeros(0, np.int64)
        dp = np.exp(c[first]) - np.exp(a[first]) if R else np.zeros(0)
        dp = np.where(np.isfinite(dp), dp, 0.0)
    return {"kld": khat, "kld_bucket": kb, "tail_term": tail, "same": (d["rtop1"] == d["ttop1"]).astype(np.float64),
            "dp": dp, "nll_ref": -d["rtgt"], "nll_test": -d["ttgt"], "nonfinite": nonfinite,
            "cap_hit": (k >= d["cap"]) if d.get("cap") else np.zeros(R, bool)}


# ---------------------------------------------------------------------------------------------------- bootstrap
def _boot_idx(C, B, seed):
    u = (qc.splitmix_stream(seed, B * C) >> np.uint64(11)).astype(np.float64) * 2.0 ** -53
    return np.minimum((u * C).astype(np.int64), C - 1).reshape(B, C)


def bootstrap_indices(n_convs, B, seed):
    """idx[b][c] = floor(u * n_convs) from the splitmix64 stream of the seed."""
    return _boot_idx(n_convs, B, seed).tolist()


def _kept(conv, n_convs, mask):
    cm = conv[mask]
    keep = np.unique(cm)
    remap = -np.ones(n_convs, np.int64)
    remap[keep] = np.arange(len(keep))
    return remap[cm], len(keep)


def _stat_defs():
    return {
        "kld": lambda s: s["kl"] / s["one"], "kld_bucket": lambda s: s["kb"] / s["one"],
        "tail_term": lambda s: s["tail"] / s["one"], "top1": lambda s: s["same"] / s["one"],
        "dp_mean": lambda s: s["dp"] / s["one"], "dp_rms": lambda s: np.sqrt(s["dp2"] / s["one"]),
        "ppl_test": lambda s: np.exp(s["nq"] / s["one"]), "ppl_ref": lambda s: np.exp(s["nb"] / s["one"]),
        "ln_ppl_ratio": lambda s: s["dn"] / s["one"], "ppl_ratio": lambda s: np.exp(s["dn"] / s["one"]),
    }


def summarize(d, pr, mask, B, seed=0):
    """(stats, info): stats[name] = (value, bootstrap SE over conversations, ci_low, ci_high); info has the counts, the
    naive per-token SE and the KLD percentiles."""
    mask = np.asarray(mask, bool)
    c, nk = _kept(d["conv"], d["n_convs"], mask)
    kl = pr["kld"][mask]
    cols = {"kl": kl, "kb": pr["kld_bucket"][mask], "tail": pr["tail_term"][mask], "same": pr["same"][mask],
            "dp": pr["dp"][mask], "dp2": pr["dp"][mask] ** 2, "dn": (pr["nll_test"] - pr["nll_ref"])[mask],
            "nq": pr["nll_test"][mask], "nb": pr["nll_ref"][mask], "one": np.ones(len(kl))}
    stats = {}
    info = {"n_rows": int(len(kl)), "n_convs": int(nk), "nonfinite_rows": int(pr["nonfinite"][mask].sum()),
            "cap_hit_rows": int(pr["cap_hit"][mask].sum())}
    if len(kl) == 0:
        for n in STAT_NAMES:
            stats[n] = (float("nan"),) * 4
        info.update(kld_naive_se=float("nan"), kld_pct={})
        return stats, info
    with np.errstate(all="ignore"):
        S = {n: np.bincount(c, weights=v, minlength=nk) for n, v in cols.items()}
        idx = _boot_idx(nk, B, seed)
        full = {n: v.sum() for n, v in S.items()}
        bs = {n: v[idx].sum(1) for n, v in S.items()}
        for name, f in _stat_defs().items():
            val = float(f(full))
            b = f(bs)
            if np.isfinite(val) and np.all(np.isfinite(b)):
                lo, hi = np.percentile(b, [2.5, 97.5])
                stats[name] = (val, float(b.std(ddof=1)) if B > 1 else 0.0, float(lo), float(hi))
            else:
                stats[name] = (val, float("nan"), float("nan"), float("nan"))
        info["kld_naive_se"] = float(kl.std(ddof=1) / np.sqrt(len(kl))) if len(kl) > 1 else float("nan")
        info["kld_pct"] = dict(zip(["median", "p90", "p95", "p99", "p99.9", "max"],
                                   (float(x) for x in np.percentile(kl, [50, 90, 95, 99, 99.9, 100]))))
    return stats, info


def _lp_tol(stored):
    """Tolerance for a stored f32 log-prob against the double: 1e-6 plus half an f32 ulp of the value (N1)."""
    a = np.abs(np.asarray(stored, dtype=np.float32))
    return 1e-6 + 0.5 * np.spacing(a).astype(np.float64)


def paired(dA, pA, dB, pB, mask, B, seed=0):
    """A, B and A - B on the same rows with the paired and the unpaired SE."""
    for key in ("conv", "k", "m", "role"):
        if not np.array_equal(dA[key], dB[key]):
            raise SessionError("paired: A and B are not on the same rows (%s differs)" % key)
    mask = np.asarray(mask, bool)
    c, nk = _kept(dA["conv"], dA["n_convs"], mask)
    if not nk:
        nan = {"A": math.nan, "A_se": math.nan, "B": math.nan, "B_se": math.nan, "diff": math.nan, "paired_se": math.nan, "unpaired_se": math.nan}
        return {name: dict(nan) for name in ("KLD", "top1", "kld_bucket")}
    idx = _boot_idx(nk, B, seed)
    res = {}
    with np.errstate(all="ignore"):
        cnt = np.bincount(c, minlength=nk).astype(float)
        for name, a, b in (("KLD", pA["kld"], pB["kld"]), ("top1", pA["same"], pB["same"]),
                           ("kld_bucket", pA["kld_bucket"], pB["kld_bucket"])):
            a, b = a[mask], b[mask]
            sa, sb = (np.bincount(c, weights=v, minlength=nk) for v in (a, b))
            sd = np.bincount(c, weights=a - b, minlength=nk)
            f = lambda s: s[idx].sum(1) / cnt[idx].sum(1)  # noqa: E731
            ase, bse, dse = (float(f(x).std(ddof=1)) for x in (sa, sb, sd))
            res[name] = {"A": float(sa.sum() / cnt.sum()), "A_se": ase, "B": float(sb.sum() / cnt.sum()), "B_se": bse,
                         "diff": float(sd.sum() / cnt.sum()), "paired_se": dse, "unpaired_se": float(math.hypot(ase, bse))}
    return res


def role_mask(d, role):
    r = d["role"]
    return {"assistant": r == 1, "other": r == 2, "all": r > 0}[role]


# ---------------------------------------------------------------------------------------------------- gates
def noise_bound(vals):
    """(N, s_N): the largest positive difference over the variants and the SE of that variant; (0, 0) when none is positive."""
    best, se = 0.0, 0.0
    for v, s in vals:
        if v > best:
            best, se = v, s
    return best, se


def decide(session, stats, other_noise=None):
    """The verdicts from stored numbers. `stats`: control_start -> {kld, kld_se, ...}; every other run name ->
    {kld, kld_se, top1, dkld, dkld_se, dtop1 (the drop vs the control), dtop1_se, kld_bucket, tail_term, nonfinite_rows}."""
    cfg = session.get("cfg", {})
    k = float(cfg.get("qsuite_gate_k_se", 2))
    budget_k = cfg.get("qsuite_budget_k")
    runs = {r["name"]: r for r in session["runs"]}
    deterministic = bool(session.get("deterministic", True))
    ref = session.get("ref", {})
    noise = [r for r in session["runs"] if r["role"] == "noise" and r.get("ok")]
    cands = [r for r in session["runs"] if r["role"] == "candidate"]
    nvals = [(stats[r["name"]]["dkld"], stats[r["name"]]["dkld_se"]) for r in noise if r["name"] in stats]
    tvals = [(stats[r["name"]]["dtop1"], stats[r["name"]]["dtop1_se"]) for r in noise if r["name"] in stats]
    if other_noise:
        nvals += [tuple(x) for x in other_noise.get("kld", [])]
        tvals += [tuple(x) for x in other_noise.get("top1", [])]
    have_noise = bool(nvals)
    N, sN = noise_bound(nvals)
    N1, sN1 = noise_bound(tvals)
    c0 = runs.get("control_start", {})
    start_out = c0.get("out_sha256")
    all_identical = bool(noise) and all(r.get("out_sha256") == start_out for r in noise)
    cs = stats.get("control_start", {})
    stale = False
    if cs and c0.get("projector_sha256") and c0.get("projector_sha256") == ref.get("projector_sha256"):
        thr = N + k * math.hypot(cs.get("kld_se", 0.0), sN)
        stale = bool(cs["kld"] > thr)
    unreleased = (not ref.get("released", False)) and not session.get("allow_unreleased", False)
    out = {"candidates": {}, "reference_stale": stale, "noise_all_identical": all_identical,
           "session_deterministic": deterministic, "unreleased": unreleased}
    exit_code = EXIT_OK
    any_run_failed = any(not r.get("ok") for r in session["runs"] if r["role"] != "noise") or \
        any(not r.get("ok") for r in noise)
    expect = set(session.get("expect_identical", []))
    no_verdict = False
    failed = False
    for r in cands:
        nm = r["name"]
        st = stats.get(nm)
        reasons = []
        v = {"lossless": "no_verdict", "top1": "no_verdict", "identical": "not_requested", "budget": "not_configured"}
        num = {"noise_bound": N, "noise_se": sN, "noise_bound_top1": N1, "noise_se_top1": sN1}
        if not r.get("ok") or st is None:
            reasons.append("the run failed: %s" % r.get("failure"))
            v.update(lossless="fail", top1="fail")
            failed = True
        else:
            num.update(kld=st["kld"], kld_se=st["kld_se"], delta_kld=st["dkld"], delta_kld_se=st["dkld_se"],
                       top1=st["top1"], delta_top1=st["dtop1"], delta_top1_se=st["dtop1_se"],
                       kld_bucket=st.get("kld_bucket"), tail_term=st.get("tail_term"),
                       nonfinite_rows=st.get("nonfinite_rows", 0))
            num["threshold_kld"] = N + k * math.hypot(st["dkld_se"], sN) if have_noise else None
            num["threshold_top1"] = N1 + k * math.hypot(st["dtop1_se"], sN1) if have_noise else None
            if unreleased or stale:
                reasons.append("stale reference: rebuild it with explicit placement" if stale else "the reference is not released")
            elif not have_noise:
                reasons.append("no noise variant: no verdict")
            else:
                nf = st.get("nonfinite_rows", 0) > 0
                bad = [x for x in ("dkld", "dkld_se", "dtop1", "dtop1_se") if not math.isfinite(st[x])]
                v["lossless"] = "pass" if (not nf and not bad and st["dkld"] <= num["threshold_kld"]) else "fail"
                v["top1"] = "pass" if (not bad and st["dtop1"] <= num["threshold_top1"]) else "fail"
                if nf:
                    reasons.append("non-finite log-probabilities in %d rows" % st["nonfinite_rows"])
                if bad:
                    reasons.append("non-finite numbers (%s): the gate fails" % ", ".join(bad))
            if nm in expect and not (unreleased or stale):
                if not deterministic:
                    v["identical"] = "nondeterministic"
                else:
                    v["identical"] = "pass" if r.get("out_sha256") == start_out else "fail"
            if budget_k is not None and not (unreleased or stale):
                if not have_noise or N == 0:
                    v["budget"] = "no_noise"
                else:
                    v["budget"] = "pass" if (math.isfinite(st["dkld"]) and st["dkld"] <= budget_k * N) else "fail"
        for val in v.values():
            failed = failed or val == "fail"
            no_verdict = no_verdict or val in ("no_verdict", "nondeterministic", "no_noise")
        out["candidates"][nm] = {"name": nm, "mode": session.get("mode"), "numbers": num, "verdicts": v, "reasons": reasons}
    if any_run_failed or failed:
        exit_code = EXIT_FAIL
    elif stale or unreleased or no_verdict:
        exit_code = EXIT_NOVERDICT
    out["exit"] = exit_code
    return out


def gate(session, stats, other_noise=None):
    return decide(session, stats, other_noise)


def score_runs(session, ref, B=None, seed=None, role="assistant"):
    """Load the outputs of the ok runs, score them against the reference and pair them with control_start."""
    tensors_meta = _ref_pair(ref)
    cfg = session.get("cfg", {})
    B = B or int(cfg.get("qsuite_boot", 2000))
    seed = cfg.get("qsuite_seed", 0) if seed is None else seed
    loaded = {}
    for r in session["runs"]:
        if r.get("ok") and r.get("out") and os.path.exists(r["out"]):
            d = load_test(tensors_meta, r["out"])
            loaded[r["name"]] = (d, per_row(d))
    stats, extra = {}, {}
    if "control_start" not in loaded:
        return stats, extra
    dC, pC = loaded["control_start"]
    mask = role_mask(dC, role)
    sC, _ = summarize(dC, pC, mask, B, seed)
    stats["control_start"] = {"kld": sC["kld"][0], "kld_se": sC["kld"][1], "top1": sC["top1"][0]}
    for name, (d, pr) in loaded.items():
        if name == "control_start":
            continue
        s, info = summarize(d, pr, mask, B, seed)
        pp = paired(d, pr, dC, pC, mask, B, seed)
        stats[name] = {"kld": s["kld"][0], "kld_se": s["kld"][1], "top1": s["top1"][0], "kld_bucket": s["kld_bucket"][0],
                       "tail_term": s["tail_term"][0], "nonfinite_rows": info["nonfinite_rows"],
                       "dkld": pp["KLD"]["diff"], "dkld_se": pp["KLD"]["paired_se"],
                       "dtop1": -pp["top1"]["diff"], "dtop1_se": pp["top1"]["paired_se"]}
    extra["loaded"] = loaded
    extra["mask"] = mask
    return stats, extra


def other_noise_of(session2, stats2):
    """The noise numbers of another mode's session (for the larger-of-both rule)."""
    nz = [r for r in session2["runs"] if r["role"] == "noise" and r.get("ok") and r["name"] in stats2]
    return {"kld": [(stats2[r["name"]]["dkld"], stats2[r["name"]]["dkld_se"]) for r in nz],
            "top1": [(stats2[r["name"]]["dtop1"], stats2[r["name"]]["dtop1_se"]) for r in nz]}


# ---------------------------------------------------------------------------------------------------- bias check
def _kl_full(lp_p, lp_q):
    pp = np.exp(lp_p)
    with np.errstate(all="ignore"):
        t = np.where(pp > 0, pp * (lp_p - lp_q), 0.0)
    return float(np.cumsum(t)[-1])


def _ln(x):
    """ln x with ln 0 = -inf (a zero tail mass makes the KL infinite) and NaN for a NaN or negative input."""
    if x > 0:
        return math.log(x)
    return -math.inf if x == 0 else math.nan


def bias(ref, req, dump_ref, dump_cand, cfg=None, caps=(64, 256, 1024, 4096)):
    """Release check 4: K_hat and K_b against the exact full-vocabulary KL on the dumped rows, plus the recomputation of
    the stored rows from the reference dump. `req` is the request (path or dict); the dumps are paths."""
    cfg = cfg or qc.load_config(None)
    tensors, meta = _ref_pair(ref)
    if isinstance(req, str):
        req = qc.read_request(req)
    st = json.loads(meta.get("settings", "{}"))
    tau, cap, m_ = float(st.get("tau", cfg["qsuite_tau"])), int(st.get("cap", cfg["qsuite_cap"])), int(st.get("tail_samples", cfg["qsuite_tail_samples"]))
    seed = int(st.get("seed", 0))
    conv_off, ro, to = tensors["conv_off"], tensors["row_off"], tensors["tail_off"]
    rows = [(si, s["conv_index"], pos, head, tail) for si, s in enumerate(req["seqs"]) for pos, head, tail in s["rows"]]
    for nm, d in (("reference", dump_ref), ("candidate", dump_cand)):
        nv, nr = qc.qsdp_header(d)
        if nv != int(meta["n_vocab"]):
            raise SessionError("bias: the %s dump has n_vocab %d, the reference %s" % (nm, nv, meta["n_vocab"]))
        if nr != len(rows):
            raise SessionError("bias: the %s dump has %d rows, the request %d" % (nm, nr, len(rows)))
    kl, khat, kb, convs, tvar = [], [], [], [], []
    nonfinite = 0
    capk = {c: [] for c in caps}
    match = {"matched": 0, "boundary": 0, "mismatched": 0}
    for (seq, pos, lg_p), (seq2, pos2, lg_q), (si, c, rpos, head, tail) in zip(qc.iter_qsdp(dump_ref), qc.iter_qsdp(dump_cand), rows):
        if pos != rpos or pos2 != rpos or seq != si or seq2 != si:
            raise SessionError("bias: dump rows do not follow the request")
        lp_p, top_p = qc.log_softmax(lg_p)
        lp_q, _ = qc.log_softmax(lg_q)
        g = int(conv_off[c]) + pos
        a, b = int(ro[g]), int(ro[g + 1])
        t0, t1 = int(to[g]), int(to[g + 1])
        h2 = qc.head_cut(lp_p, tau, cap)
        Lp2 = qc.tail_mass(lp_p, h2)
        # the draw uses the double leftover, and only when its float32 value is > 0 (as the projector does)
        tail2 = qc.tail_sample(lp_p, h2, Lp2, m_, seed, c, pos) if np.float32(Lp2) > 0 else np.zeros(0, np.int32)
        sid, slp = tensors["topk_ids"][a:b], tensors["topk_lp"][a:b]
        same_ids = len(sid) == len(h2) and (np.array_equal(sid, h2) or np.array_equal(np.sort(sid), np.sort(h2)))   # a tie only reorders
        ok = bool(same_ids and np.all(np.abs(lp_p[sid] - slp.astype(np.float64)) <= _lp_tol(slp))
                  and abs(Lp2 - float(tensors["leftover"][g])) <= 1e-5 * max(Lp2, 1e-30) + 1e-30
                  and int(top_p) == int(sid[0])
                  and abs(lp_p[tokens_at(tensors, g + 1)] - float(tensors["target_lp"][g])) <= float(_lp_tol(tensors["target_lp"][g])))
        if ok and not np.array_equal(tail2, tensors["tail_ids"][t0:t1]):
            near = qc.tail_boundary_hits(lp_p, h2, Lp2, m_, seed, c, pos)
            ok = near > 0
            if ok:
                match["boundary"] += 1
                match["matched"] -= 1
        match["matched" if ok else "mismatched"] += 1
        # estimators from the stored head and tail ids against the candidate dump
        lq_h = lp_q[head]
        Lq = qc.tail_mass(lp_q, head)
        Lp = float(tensors["leftover"][g])
        p = np.exp(slp.astype(np.float64))
        Kb = float(np.sum(p * (slp.astype(np.float64) - lq_h))) + (Lp * (_ln(Lp) - _ln(Lq)) if Lp > 0 else 0.0)
        tr, tv = 0.0, 0.0
        if Lp > 0 and len(tail):
            with np.errstate(all="ignore"):
                terms = (tensors["tail_lp"][t0:t1].astype(np.float64) - _ln(Lp)) - (lp_q[tail] - _ln(Lq))
                tr = Lp * float(np.mean(terms))
                tv = Lp * Lp * (float(np.var(terms, ddof=1)) / len(terms) if len(terms) > 1 else float(terms[0]) ** 2)
        tvar.append(tv)
        full = _kl_full(lp_p, lp_q)
        kl.append(full)
        kb.append(Kb)
        khat.append(Kb + tr)
        if not all(math.isfinite(x) for x in (full, Kb, Kb + tr, tv)):
            nonfinite += 1
        convs.append(c)
        for cp in caps:
            hc = qc.head_cut(lp_p, tau, min(cp, len(lp_p)))
            Lc = qc.tail_mass(lp_p, hc)
            Lqc = qc.tail_mass(lp_q, hc)
            kc = float(np.sum(np.exp(lp_p[hc]) * (lp_p[hc] - lp_q[hc]))) + (Lc * (_ln(Lc) - _ln(Lqc)) if Lc > 0 else 0.0)
            capk[cp].append(kc - full)
    kl, khat, kb, convs = np.array(kl), np.array(khat), np.array(kb), np.array(convs)
    B = int(cfg["qsuite_boot"])
    seed_b = cfg.get("qsuite_seed", 0)

    def boot(v):
        c, nk = _kept(convs, int(convs.max()) + 1 if len(convs) else 1, np.ones(len(convs), bool))
        S = np.bincount(c, weights=v, minlength=nk)
        cnt = np.bincount(c, minlength=nk).astype(float)
        idx = _boot_idx(nk, B, seed_b)
        return float(S.sum() / cnt.sum()), float((S[idx].sum(1) / cnt[idx].sum(1)).std(ddof=1))
    with np.errstate(all="ignore"):
        return _bias_result(cfg, boot, kl, khat, kb, tvar, capk, convs, match, nonfinite, caps)


def _bias_result(cfg, boot, kl, khat, kb, tvar, capk, convs, match, nonfinite, caps):
    kfull = boot(kl)
    b_hat = boot(khat - kl)
    b_buck = boot(kb - kl)
    k_se = float(cfg["qsuite_gate_k_se"])
    reasons, notes = [], []
    release = True
    # (rev 1.2, coordinator decision after P5-T17 review S5): the allowance covers the tail-sample noise of the estimate
    se_tail = math.sqrt(float(np.sum(tvar))) / max(len(tvar), 1)
    frac = float(cfg["qsuite_bias_frac"])
    limit = frac * kfull[0] + 3.0 * se_tail
    finite = all(math.isfinite(x) for x in (kfull[0], kfull[1], b_hat[0], limit))
    if not finite or nonfinite:
        # every comparison below is False on NaN: refuse here, with the reason
        release = False
        reasons.append("non-finite KL or bias (%d non-finite rows)" % nonfinite)
    else:
        if kfull[0] <= k_se * kfull[1]:
            release = False
            reasons.append("too close to measure bias: the candidate's KL is not above %g SE" % k_se)
        if abs(b_hat[0]) > limit:
            release = False
            reasons.append("|bias| %.3g exceeds %g x KLD + 3 x SE(tail samples) = %.3g" % (abs(b_hat[0]), frac, limit))
        if 3.0 * se_tail > frac * kfull[0]:
            notes.append("3 x SE(tail samples) %.3g exceeds %g x KLD %.3g: release certifies |bias| <= %.3g only; raise "
                         "qsuite_bias_rows or the tail samples for a %g%% certificate" % (3.0 * se_tail, frac, frac * kfull[0], limit, 100 * frac))
    if match["mismatched"]:
        release = False
        reasons.append("%d stored rows do not match the reference dump" % match["mismatched"])
    res = float(limit / kfull[0]) if math.isfinite(limit) and kfull[0] > 0 and math.isfinite(kfull[0]) else None
    return {"rows": int(len(kl)), "convs": int(len(np.unique(convs))), "kl_full_mean": list(kfull),
            "kld_bucket_mean": list(boot(kb)), "kld_hat_mean": list(boot(khat)), "bias_bucket": list(b_buck),
            "bias_hat": list(b_hat), "se_tail": se_tail, "bias_limit": limit, "bias_resolution": res, "nonfinite_rows": int(nonfinite),
            "caps": {str(c): list(boot(np.array(v))) for c, v in capk.items()},
            "ref_matches_dump": match, "release": bool(release), "reasons": reasons, "notes": notes}


def tokens_at(tensors, g):
    return int(tensors["tokens"][g])


# ---------------------------------------------------------------------------------------------------- rank check
def _order(diff, se, k_se):
    """'a<b' when a is significantly lower, 'b<a' when b is, else 'none'."""
    if diff + k_se * se < 0:
        return "a<b"
    if -diff + k_se * se < 0:
        return "b<a"
    return "none"


def rank_check(session_scores, kld_results, k_se=2.0):
    """session_scores: {"scores": {name: score}, "se": {name: se}, "pairs": {"a|b": {"diff": a - b, "se": paired SE}}}.
    kld_results: {name: {"kld_mean", "kld_mean_err"}} from kld.py. A pair disagrees when both orders are significant and opposite."""
    names = sorted(set(session_scores["scores"]) & set(kld_results))
    pairs, bad = [], 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pr = session_scores.get("pairs", {}).get("%s|%s" % (a, b))
            if pr is None:
                rv = session_scores.get("pairs", {}).get("%s|%s" % (b, a))
                pr = {"diff": -rv["diff"], "se": rv["se"]} if rv else None
            if pr is None:
                se = math.hypot(session_scores.get("se", {}).get(a, 0.0), session_scores.get("se", {}).get(b, 0.0))
                pr = {"diff": session_scores["scores"][a] - session_scores["scores"][b], "se": se}
            ta, tb = kld_results[a], kld_results[b]
            t_diff = ta["kld_mean"] - tb["kld_mean"]
            t_se = math.hypot(ta["kld_mean_err"] if ta["kld_mean_err"] is not None else math.inf,
                              tb["kld_mean_err"] if tb["kld_mean_err"] is not None else math.inf)
            so, to = _order(pr["diff"], pr["se"], k_se), _order(t_diff, t_se, k_se)
            dis = so != "none" and to != "none" and so != to
            bad += dis
            pairs.append({"a": a, "b": b, "suite_diff": pr["diff"], "suite_se": pr["se"], "t12_diff": t_diff,
                          "t12_se": t_se, "suite_order": so, "t12_order": to, "disagree": bool(dis)})
    return {"agrees_with_t12_within_ci": bad == 0, "k_se": k_se, "pairs": pairs}


# ---------------------------------------------------------------------------------------------------- session
def _tokens(args):
    import shlex
    return shlex.split(args) if isinstance(args, str) else list(args)


def args_diff(base, other):
    """The flag/value pairs added and removed against the control's arguments (for reading, not for running)."""
    def pairs(x):
        return ["%s %s" % (f, v) if v is not None else f for f, v in qc.parse_args(x)]
    a, b = pairs(base), pairs(other)
    return {"added": [x for x in b if x not in a], "removed": [x for x in a if x not in b]}


def noise_variants(control_args, cfg):
    """(name, args) for each -ub value u of kld_noise_variants other than the control's, and each -t of qsuite_noise_threads."""
    out = []
    ub = qc.arg_value(control_args, "-ub")
    b = qc.arg_value(control_args, "-b")
    for u in cfg.get("kld_noise_variants", []):
        if ub is not None and int(ub) == int(u):
            continue
        a = qc.set_arg(control_args, "-ub", u)
        if b is not None and int(b) < int(u):
            a = qc.set_arg(a, "-b", u)
        out.append(("noise_ub%s" % u, a))
    for t in cfg.get("qsuite_noise_threads", []):
        out.append(("noise_t%s" % t, qc.set_arg(control_args, "-t", t)))
    return out


def plan_session(ref, args):
    """The ordered run plan (without running): dicts with name, role, bin, args, env."""
    tensors, meta = _ref_pair(ref)
    import build_reference as br
    cfg = args["cfg"]
    st = json.loads(meta["settings"])
    n_ctx = int(st["n_ctx"])
    control = qc.set_arg(json.loads(meta["ref_args"]), "-c", n_ctx)
    cbin = args.get("control_bin") or args["projector"]
    base_env = dict(json.loads(meta["ref_env"]))      # the reference's recorded environment (it holds LLAMA_EXT_MODEL_TUNE=0)
    names = [nm for nm, _ in args.get("candidates", [])]
    reserved = {"control_start", "control_end"}
    for nm in names:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", nm) or nm in reserved or nm.startswith("noise_"):
            raise SessionError("candidate name %r is not allowed" % nm)
    if len(set(names)) != len(names):
        raise SessionError("duplicate candidate names")
    for nm in args.get("expect_identical", []):
        if nm not in names:
            raise SessionError("--expect-identical names an unknown candidate: %s" % nm)
    for nm, env in args.get("candidate_envs", {}).items():
        bad = [k for k in env if k.startswith("LLAMA_ARG_") or qc.secret_name(k)]
        if bad:
            raise SessionError("candidate %s: environment %s is refused" % (nm, ", ".join(bad)))
    plan = [{"name": "control_start", "role": "control_start", "bin": cbin, "args": control, "env": dict(base_env)}]
    for nm, a in noise_variants(control, cfg):
        plan.append({"name": nm, "role": "noise", "bin": cbin, "args": a, "env": dict(base_env)})
    for nm, full in args.get("candidates", []):
        a = _tokens(full)
        if qc.arg_value(a, "-c") is not None and int(qc.arg_value(a, "-c")) != n_ctx:
            raise SessionError("candidate %s: -c differs from the reference's n_ctx %d" % (nm, n_ctx))
        if qc.arg_value(a, "-m") not in (None, args["model"]):
            raise SessionError("candidate %s: -m differs from the session's model" % nm)
        a = qc.set_arg(a, "-c", n_ctx)
        a = [t for t in a]
        cand_env = dict(args.get("candidate_envs", {}).get(nm, {}))
        if nm in args.get("expect_identical", []) and "LLAMA_EXT_MODEL_TUNE" in base_env:
            cand_env.setdefault("LLAMA_EXT_MODEL_TUNE", base_env["LLAMA_EXT_MODEL_TUNE"])   # N6: same tune setting as the reference
        plan.append({"name": nm, "role": "candidate", "bin": args.get("candidate_bins", {}).get(nm, args["projector"]),
                     "args": a, "env": cand_env})
    plan.append({"name": "control_end", "role": "control_end", "bin": cbin, "args": control, "env": dict(base_env)})
    for p in plan:
        if p["role"] != "control_end":
            probs = br.check_ref_args(p["args"])
            if probs:
                raise SessionError("run %s: %s" % (p["name"], "; ".join(probs)))
    if qc.arg_value(control, "-m") not in (None, args["model"]):
        raise SessionError("the reference's -m differs from the session's model")
    return plan


def run_session(args):
    """Runs control_start, the noise variants, the candidates and control_end on one request; returns the session dict."""
    import build_reference as br
    cfg = args["cfg"]
    ref = _ref_pair(args["ref_path"]) if "ref_path" in args else _ref_pair(args["ref"])
    tensors, meta = ref
    model_identity_check(meta, args.get("allow_unverified_model"))
    for k in ("ref_path", "out_dir", "work_dir", "model", "projector", "control_bin"):
        if args.get(k):
            args[k] = os.path.abspath(args[k])
    if not args.get("no_store") and not cfg.get("measurements_store") and not args.get("dry_run"):
        raise SessionError("the config has no measurements_store; pass --no-store")
    plan = plan_session(ref, args)
    if args.get("dry_run"):
        return {"dry_run": True, "plan": plan}
    mode, sl = args.get("mode", "serve"), args.get("slice", "full")
    out_dir = args["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    seqs = br.make_request(tensors, meta, sl, "assistant" if mode == "serve" else "all", None,
                           stride=int(cfg["qsuite_smoke_stride"]))
    req = os.path.join(out_dir, "req.%s.%s.bin" % (mode, sl))
    qc.write_request(req, seqs, int(meta["n_vocab"]), meta["vocab_sha256"], mode == "serve")
    req_sha = qc.file_sha256(req)
    runs, pending = [], []
    control_tokens = qc.parse_args(plan[0]["args"])
    for p in plan:
        out = os.path.join(out_dir, "%s.%s.bin" % (p["name"], mode))
        log_path = out + ".log"
        cmd = [p["bin"], "project", "--qs-request", req, "--qs-out", out, "--qs-mode", mode, "-m", args["model"]] + \
            [str(x) for x in p["args"] if True]
        # the model is passed once: drop a -m the args carry
        cmd = _dedupe_model(cmd)
        env = qc.scrubbed_env(p["env"])
        rec_env = qc.record_env(env)
        t0 = time.time()
        with open(log_path, "w") as lf:
            rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        side_path = out + ".json"
        side = {}
        ok = rc == 0 and os.path.exists(out) and os.path.exists(side_path)
        failure = None if ok else "exit %s" % rc
        if os.path.exists(side_path):
            try:
                side = qc.read_sidecar(side_path)
                ok = ok and bool(side.get("ok"))
                failure = failure or side.get("failure")
            except (ValueError, OSError) as e:
                ok, failure = False, str(e)
        rec = {"name": p["name"], "role": p["role"], "bin": p["bin"], "bin_sha256": qc.file_sha256(p["bin"]) if os.path.exists(p["bin"]) else None,
               "args": [str(x) for x in p["args"]], "args_diff": args_diff(plan[0]["args"], p["args"]),
               "env": rec_env, "out": out, "out_sha256": qc.file_sha256(out) if os.path.exists(out) else None,
               "sidecar": side_path, "ok": bool(ok), "failure": failure, "log": log_path,
               "projector_sha256": side.get("projector_sha256"), "model_sha256_all": side.get("model_sha256_all"),
               "seconds": round(time.time() - t0, 3)}
        runs.append(rec)
        pending.append((p, cmd, rec_env, rec))
        if p["role"] == "control_start" and not ok:
            break
    stats_box = {}
    try:
        _check_sameness(runs, meta, req_sha)
    except BaseException:
        _store_runs(args, cfg, mode, sl, meta, req_sha, pending, stats_box, {"store_records": []})     # an aborted session keeps what ran
        raise
    c0 = next((r for r in runs if r["role"] == "control_start"), {})
    c1 = next((r for r in runs if r["role"] == "control_end"), {})
    ref_info = {"path": args.get("ref_path"), "file_sha256": qc.file_sha256(args["ref_path"]) if args.get("ref_path") else None,
                "ref_key": meta.get("ref_key"), "released": bool(args.get("released", _released(args))),
                "projector_sha256": meta.get("projector_sha256"), "model_sha256": meta.get("model_sha256"),
                "model_sha256_all": meta.get("model_sha256_all"), "model_files": json.loads(meta["model_files"]) if meta.get("model_files") else None}
    session = {"format": "llama-qsuite-session-v1", "ref": ref_info,
               "mode": mode, "slice": sl, "request_sha256": req_sha, "runs": runs,
               "deterministic": bool(c0.get("out_sha256") and c0.get("out_sha256") == c1.get("out_sha256")),
               "noise_variants": [r["name"] for r in runs if r["role"] == "noise"], "cfg": gate_cfg(cfg),
               "expect_identical": list(args.get("expect_identical", [])), "allow_unreleased": bool(args.get("allow_unreleased")),
               "model": os.path.basename(args["model"]), "model_sha256_all": c0.get("model_sha256_all"),
               "model_files": _sidecar_files(c0), "started": plan and time.strftime("%Y-%m-%dT%H:%M:%S"), "control_args": control_tokens and plan[0]["args"]}
    session["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    session["store_records"] = []
    try:
        if not args.get("no_store") and cfg.get("measurements_store"):
            stats_box.update(score_runs(session, ref)[0])
    finally:
        _store_runs(args, cfg, mode, sl, meta, req_sha, pending, stats_box, session)
    with open(os.path.join(out_dir, "session.json"), "w") as f:
        json.dump(session, f, indent=1)
    return session


def _store_runs(args, cfg, mode, sl, meta, req_sha, pending, stats, session):
    """One store event per run; with the scores when they exist (an aborted session still records what ran)."""
    if args.get("no_store") or not cfg.get("measurements_store"):
        return
    import qs_store
    for p, cmd, rec_env, rec in pending:
        nums = {k: v for k, v in (stats.get(p["name"]) or {}).items() if isinstance(v, (int, float))}
        r = qs_store.record(args["work_dir"], cfg, os.path.dirname(os.path.abspath(p["bin"])), args["model"], cmd, rec_env,
                            {"role": {"control_start": "control", "control_end": "control"}.get(p["role"], p["role"]),
                             "mode": mode, "slice": sl, "ref_key": meta.get("ref_key"), "request_sha256": req_sha,
                             "label": p["name"]},
                            dict({"seconds": rec["seconds"], "out_sha256": rec["out_sha256"]}, **nums),
                            ok=rec["ok"], failure=rec["failure"], log_path=rec["log"],
                            store_mod=args.get("store_mod"), session_cls=args.get("session_cls"))
        if r and r.get("id"):
            session["store_records"].append(r["id"])


def _released(args):
    p = args.get("ref_path")
    if p and os.path.exists(p + ".json"):
        with open(p + ".json") as f:
            return bool(json.load(f).get("released"))
    return False


def gate_cfg(cfg):
    return {k: cfg.get(k) for k in ("qsuite_gate_k_se", "qsuite_budget_k", "qsuite_boot", "qsuite_seed", "qsuite_tau", "qsuite_cap")}


def _dedupe_model(cmd):
    out, seen, i = [], False, 0
    while i < len(cmd):
        if cmd[i] in ("-m", "--model") and i + 1 < len(cmd):
            if not seen:
                out += cmd[i:i + 2]
                seen = True
            i += 2
            continue
        out.append(cmd[i])
        i += 1
    return out


def _sidecar_files(rec):
    try:
        return qc.read_sidecar(rec["sidecar"]).get("model_files")
    except (KeyError, ValueError, OSError):
        return None


def _check_sameness(runs, meta, req_sha):
    st = json.loads(meta["settings"])
    sides = []
    for r in runs:
        if r["ok"]:
            sides.append((r["name"], qc.read_sidecar(r["sidecar"])))
    if not sides:
        return
    first = sides[0][1]
    for nm, s in sides:
        for key in ("model_sha256", "model_sha256_all", "vocab_sha256"):
            if s[key] != first[key]:
                raise SessionError("run %s differs in %s from the control" % (nm, key))
        if meta.get("model_sha256_all") and s["model_sha256_all"] != meta["model_sha256_all"]:
            raise SessionError("run %s uses another model than the reference (model_sha256_all differs)" % nm)
        if int(s["n_ctx"]) != int(st["n_ctx"]):
            raise SessionError("run %s has n_ctx %s, the reference has %s" % (nm, s["n_ctx"], st["n_ctx"]))
        if s.get("input_sha256") != req_sha:
            raise SessionError("run %s ran another request" % nm)
        cuda = {k: v for k, v in (s.get("env") or {}).items() if k.startswith("CUDA_")}
        cuda0 = {k: v for k, v in (first.get("env") or {}).items() if k.startswith("CUDA_")}
        if cuda != cuda0:
            raise SessionError("run %s has a different CUDA_* environment" % nm)
    ref_cuda = {k: v for k, v in (json.loads(meta.get("ref_env", "{}")) or {}).items() if k.startswith("CUDA_")}
    if ref_cuda:
        cuda0 = {k: v for k, v in (first.get("env") or {}).items() if k.startswith("CUDA_")}
        if cuda0 != ref_cuda:
            raise SessionError("the session's CUDA_* environment differs from the reference's")


# ---------------------------------------------------------------------------------------------------- CLI
def fmt(name, v, scale=1.0):
    return "%-18s %14.6g +- %.3g   [%.4g, %.4g]" % (name, v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale)


def report(stats, info, pr_title=""):
    lines = ["rows=%d conversations=%d %s (+- = conversation bootstrap)" % (info["n_rows"], info["n_convs"], pr_title),
             "====== KL divergence (top-k + leftover bucket + tail correction) ======",
             fmt("KLD (K_hat)", stats["kld"]) + "   (per-token naive +- %.3g)" % info["kld_naive_se"],
             fmt("kld_bucket (K_b)", stats["kld_bucket"]), fmt("tail_term", stats["tail_term"])]
    for kk, v in info["kld_pct"].items():
        lines.append("  %-8s KLD %14.6g" % (kk, v))
    lines += ["cap_hit_rows=%d nonfinite_rows=%d" % (info["cap_hit_rows"], info["nonfinite_rows"]),
              "====== Token statistics ======", fmt("Same top p (%)", stats["top1"], 100.0),
              fmt("Mean dp (%)", stats["dp_mean"], 100.0), fmt("RMS dp (%)", stats["dp_rms"], 100.0),
              "====== Perplexity (all rows) ======", fmt("PPL(test)", stats["ppl_test"]), fmt("PPL(ref)", stats["ppl_ref"]),
              fmt("ln(PPL test/ref)", stats["ln_ppl_ratio"]), fmt("PPL ratio", stats["ppl_ratio"])]
    return "\n".join(lines)


def _slice_mask(d, tensors, sl, stride):
    if sl != "smoke":
        return np.ones(len(d["conv"]), bool)
    sel = set(qc.smoke_convs(len(tensors["conv_off"]) - 1, stride))
    return np.array([int(c) in sel for c in d["conv"]], bool)


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _defaults(a):
    cfg = qc.load_config(a.config)
    a.boot = a.boot or int(cfg["qsuite_boot"])
    a.seed = int(cfg.get("qsuite_seed", 0)) if a.seed is None else a.seed


def cmd_score(a):
    _defaults(a)
    ref = load_ref(a.ref)
    model_identity_check(ref[1], a.allow_unverified_model)
    d = load_test(ref, a.test)
    pr = per_row(d)
    mask = role_mask(d, a.role) & _slice_mask(d, ref[0], a.slice, int(qc.load_config(a.config)["qsuite_smoke_stride"]))
    stats, info = summarize(d, pr, mask, a.boot, a.seed)
    print(report(stats, info, "role=%s" % a.role))
    res = {"stats": {k: list(v) for k, v in stats.items()}, "info": info}
    if a.by_kind:
        kinds = d.get("kinds") or []
        res["by_kind"] = {}
        for kind in sorted(set(kinds)):
            km = mask & np.array([kinds[c] == kind for c in d["conv"]], bool)
            if km.any():
                s2, i2 = summarize(d, pr, km, a.boot, a.seed)
                print("--- kind %s ---\n%s" % (kind, report(s2, i2)))
                res["by_kind"][kind] = {"stats": {k: list(v) for k, v in s2.items()}, "info": i2}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(_jsonable(res), f, indent=1)
    return EXIT_OK


def cmd_paired(a):
    _defaults(a)
    ref = load_ref(a.ref)
    model_identity_check(ref[1], a.allow_unverified_model)
    if qc.read_sidecar(a.a + ".json").get("input_sha256") != qc.read_sidecar(a.b + ".json").get("input_sha256"):
        raise SessionError("paired: A and B did not run the same request")
    dA, dB = load_test(ref, a.a), load_test(ref, a.b)
    pA, pB = per_row(dA), per_row(dB)
    mask = role_mask(dA, a.role) & _slice_mask(dA, ref[0], a.slice, int(qc.load_config(a.config)["qsuite_smoke_stride"]))
    pp = paired(dA, pA, dB, pB, mask, a.boot, a.seed)
    for k, v in pp.items():
        print("%s: A=%.6g+-%.3g  B=%.6g+-%.3g  A-B=%.6g  paired +-%.3g  unpaired +-%.3g" %
              (k, v["A"], v["A_se"], v["B"], v["B_se"], v["diff"], v["paired_se"], v["unpaired_se"]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(_jsonable({"paired": pp}), f, indent=1)
    return EXIT_OK


def cmd_gate(a):
    with open(a.session) as f:
        session = json.load(f)
    ref = load_ref(session["ref"]["path"])
    if session["ref"].get("file_sha256") and qc.file_sha256(session["ref"]["path"]) != session["ref"]["file_sha256"]:
        raise SessionError("gate: the reference file changed since the session")
    model_identity_check(ref[1], a.allow_unverified_model)
    stats, _ = score_runs(session, ref)
    other = None
    if a.other_session:
        with open(a.other_session) as f:
            s2 = json.load(f)
        st2, _ = score_runs(s2, load_ref(s2["ref"]["path"]))
        other = other_noise_of(s2, st2)
    g = decide(session, stats, other)
    g["stats"] = stats
    if a.json:
        with open(a.json, "w") as f:
            json.dump(_jsonable(g), f, indent=1)
    for nm, c in g["candidates"].items():
        print("GATE %s %s" % (nm, " ".join("%s=%s" % kv for kv in c["verdicts"].items())))
    print("reference_stale=%s noise_all_identical=%s session_deterministic=%s exit=%d" %
          (g["reference_stale"], g["noise_all_identical"], g["session_deterministic"], g["exit"]))
    return g["exit"]


def cmd_session(a):
    cfg = qc.load_config(a.config)
    cands = []
    for c in a.candidate or []:
        nm, _, full = c.partition("=")
        cands.append((nm, full))
    envs, bins = {}, {}
    for e in a.candidate_env or []:
        nm, _, kv = e.partition(":")
        k, _, v = kv.partition("=")
        envs.setdefault(nm, {})[k] = v
    for b in a.candidate_bin or []:
        nm, _, p = b.partition("=")
        bins[nm] = p
    args = {"ref_path": a.ref, "projector": a.projector, "control_bin": a.control_bin, "model": a.model, "work_dir": a.work_dir,
            "cfg": cfg, "out_dir": a.out_dir, "mode": a.mode, "slice": a.slice, "candidates": cands, "candidate_envs": envs,
            "candidate_bins": bins, "expect_identical": a.expect_identical or [], "no_store": a.no_store,
            "dry_run": a.dry_run, "allow_unreleased": a.allow_unreleased, "allow_unverified_model": a.allow_unverified_model}
    try:
        if a.noise == "none":
            cfg["kld_noise_variants"], cfg["qsuite_noise_threads"] = [], []
        s = run_session(args)
    except SessionError as e:
        print("session: %s" % e, file=sys.stderr)
        return e.code
    if s.get("dry_run"):
        for p in s["plan"]:
            print("PLAN %-14s %-13s %s" % (p["name"], p["role"], " ".join(str(x) for x in p["args"])))
        return EXIT_OK
    a2 = argparse.Namespace(session=os.path.join(a.out_dir, "session.json"), json=os.path.join(a.out_dir, "gates.json"), other_session=None,
                            allow_unverified_model=a.allow_unverified_model)
    return cmd_gate(a2)


def cmd_bias(a):
    res = bias(a.ref and load_ref(a.ref), a.req, a.dump_ref, a.dump_cand, qc.load_config(a.config))
    print(json.dumps(_jsonable(res), indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(_jsonable(res), f, indent=1)
    return EXIT_OK if res["release"] else EXIT_FAIL


def cmd_rank(a):
    with open(a.session) as f:
        session = json.load(f)
    ref = load_ref(session["ref"]["path"])
    stats, extra = score_runs(session, ref)
    cfg = session.get("cfg", {})
    B, seed = int(cfg.get("qsuite_boot", 2000)), cfg.get("qsuite_seed", 0)
    loaded, mask = extra["loaded"], extra["mask"]
    names = [r["name"] for r in session["runs"] if r["role"] == "candidate" and r["name"] in loaded]
    scores = {n: stats[n]["kld"] for n in names}
    ses = {n: stats[n]["kld_se"] for n in names}
    pairs = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            pp = paired(loaded[x][0], loaded[x][1], loaded[y][0], loaded[y][1], mask, B, seed)["KLD"]
            pairs["%s|%s" % (x, y)] = {"diff": pp["diff"], "se": pp["paired_se"]}
    kld = {}
    for item in a.kld_json:
        nm, _, fn = item.partition("=")
        with open(fn) as f:
            j = json.load(f)
        c = j.get("candidate", j)
        kld[nm] = {"kld_mean": c["kld_mean"], "kld_mean_err": c["kld_mean_err"]}
    res = rank_check({"scores": scores, "se": ses, "pairs": pairs}, kld, float(cfg.get("qsuite_gate_k_se", 2)))
    with open(a.out, "w") as f:
        json.dump(_jsonable(res), f, indent=1)
    if a.scores_csv:
        with open(a.scores_csv, "w") as f:
            f.write("preset,score,ci_low,ci_high\n")
            for n in names:
                sc, se = scores[n], ses[n]
                f.write("%s,%.9g,%.9g,%.9g\n" % (n, sc, sc - 1.96 * se, sc + 1.96 * se))
    print("rank-check agrees_with_t12_within_ci=%s pairs=%d" % (res["agrees_with_t12_within_ci"], len(res["pairs"])))
    return EXIT_OK if res["agrees_with_t12_within_ci"] else EXIT_FAIL


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=qc.CREDIT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--role", default="assistant", choices=["assistant", "other", "all"])
        p.add_argument("--slice", default="full", choices=["full", "smoke"])
        p.add_argument("--boot", type=int)
        p.add_argument("--seed", type=int)
        p.add_argument("--allow-unverified-model", action="store_true")
        p.add_argument("--config")
        p.add_argument("--json")
    p = sub.add_parser("score")
    p.add_argument("--ref", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--by-kind", action="store_true")
    common(p)
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("paired")
    p.add_argument("--ref", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    common(p)
    p.set_defaults(fn=cmd_paired)
    p = sub.add_parser("session")
    p.add_argument("--ref", required=True)
    p.add_argument("--projector", required=True)
    p.add_argument("--control-bin")
    p.add_argument("--model", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--config")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", default="serve", choices=["serve", "batch"])
    p.add_argument("--slice", default="full", choices=["full", "smoke"])
    p.add_argument("--candidate", action="append")
    p.add_argument("--candidate-env", action="append")
    p.add_argument("--candidate-bin", action="append")
    p.add_argument("--expect-identical", action="append")
    p.add_argument("--noise", default="auto", choices=["auto", "none"])
    p.add_argument("--no-store", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-unverified-model", action="store_true")
    p.add_argument("--allow-unreleased", action="store_true")
    p.set_defaults(fn=cmd_session)
    p = sub.add_parser("gate")
    p.add_argument("--session", required=True)
    p.add_argument("--other-session")
    p.add_argument("--allow-unverified-model", action="store_true")
    p.add_argument("--json")
    p.set_defaults(fn=cmd_gate)
    p = sub.add_parser("bias")
    p.add_argument("--ref", required=True)
    p.add_argument("--req", required=True)
    p.add_argument("--dump-ref", required=True)
    p.add_argument("--dump-cand", required=True)
    p.add_argument("--config")
    p.add_argument("--json")
    p.set_defaults(fn=cmd_bias)
    p = sub.add_parser("rank-check")
    p.add_argument("--session", required=True)
    p.add_argument("--kld-json", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scores-csv")
    p.set_defaults(fn=cmd_rank)
    return ap


def main(argv=None):
    ap = build_parser()
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT_USAGE if e.code else EXIT_OK
    try:
        return a.fn(a)
    except SessionError as e:
        print("%s: %s" % (a.cmd, e), file=sys.stderr)
        return e.code
    except (qc.FormatError, OSError, ValueError) as e:
        print("%s: %s" % (a.cmd, e), file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
