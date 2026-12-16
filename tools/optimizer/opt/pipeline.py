"""The install flow after stage C: `optimize.py all` runs tune-run, then kv-bias, stage Q (short-context KLD of every lossy
long-context option) and stage L (retrieval checks at the planned lengths), then presets, and writes a summary.

Every step can be skipped by a config key (all_skip, a list of step names) and, interactively, by answering no. Three
values are asked once in an interactive run and come from config keys in a batch run: the KLD budget (D2, kld_budget),
the retrieval pass rule (D1, retrieval_multi_min) and the long-check time budget (D5, retrieval_budget_s). A stale RAM
budget is shown and, in batch mode, refused unless config all_stale_budget_ok is true. config all_dry only reports what
each step would run (no model is loaded, no timed run, no GPU). The summary carries confirmed limits, KLD costs and
verdicts; it never carries a speed."""
import glob
import json
import os
import re

from .common import log, now_iso, read_json, write_json

STEPS = ("tune-run", "kv-bias", "kld", "long-check", "presets")


class StaleBudget(SystemExit):
    pass


def skipped_steps(s):
    skip = s.cfg.get("all_skip") or []
    if isinstance(skip, str):
        skip = [x.strip() for x in skip.split(",") if x.strip()]
    bad = [x for x in skip if x not in STEPS]
    if bad:
        raise SystemExit("config all_skip: unknown step(s) %s (steps: %s)" % (", ".join(bad), ", ".join(STEPS)))
    return set(skip)


def _num(text, default, kind=float):
    try:
        return kind(text) if text not in (None, "") else default
    except (TypeError, ValueError):
        return default


def estimate_long_check_s(s, plans):
    """Seconds the long check will take, from the prefill rate an earlier long-check grid measured (None when there is none)."""
    rates = []
    for p in glob.glob(os.path.join(s.work, "longcheck", "*", "*.json")):
        g = read_json(p) or {}
        if g.get("measured_prefill_tps"):
            rates.append(float(g["measured_prefill_tps"]))
    if not rates:
        return None
    rate = sorted(rates)[len(rates) // 2]
    items = len(s.cfg.get("retrieval_depths") or []) * len(s.cfg.get("retrieval_tasks") or [])
    return sum(c["ctx"] / rate * items for p in plans.values() for c in p.get("configs") or [])


def ask_values(s, plans):
    """D1/D2/D5: asked once when interactive (the config's value is the default shown); batch keeps the config."""
    ui = s.ui
    if not ui.interactive:
        return
    cur = s.cfg.get("kld_budget")
    a = ui.ask("KLD budget for KV options and YaRN: mean KLD above which an option moves to 'other options' (empty = show the cost only)",
               "" if cur is None else str(cur))
    s.cfg["kld_budget"] = _num(a, None)
    cur = s.cfg.get("retrieval_multi_min", 0.9)
    a = ui.ask("Retrieval pass rule: every single-needle depth must pass, and at least this share of the multi-needle items", str(cur))
    s.cfg["retrieval_multi_min"] = _num(a, cur)
    est = estimate_long_check_s(s, plans)
    ui.say("Long check: %s" % ("about %.0f min from the prefill rate measured earlier" % (est / 60) if est else
                               "no prefill rate measured yet, so no time estimate"))
    cur = s.cfg.get("retrieval_budget_s")
    a = ui.ask("Time budget of the long check in seconds (empty = no limit)", "" if cur is None else str(int(cur)))
    s.cfg["retrieval_budget_s"] = _num(a, None)


def want(s, step, skip):
    if step in skip:
        log("all: %s skipped (config all_skip)" % step)
        return False
    if s.ui.interactive and not s.ui.confirm("Run step %s?" % step, True):
        log("all: %s skipped (answered no)" % step)
        return False
    return True


def stale_gate(s, plan):
    """The plan's top-level ram_budget_stale: ask (interactive, default no) or follow all_stale_budget_ok (batch, default refuse)."""
    if not plan.get("ram_budget_stale"):
        return False
    note = next((w for w in plan.get("warnings") or [] if "STALE" in w), "the RAM budget is stale")
    log("all: WARNING: " + note)
    if s.ui.interactive:
        ok = s.ui.confirm("The RAM budget is stale (%s). Use it anyway?" % note, False)
    else:
        ok = bool(s.cfg.get("all_stale_budget_ok"))
    if not ok:
        raise StaleBudget("all: refused to go on with a stale RAM budget: %s. Run ram-budget again, or set config "
                          "all_stale_budget_ok to true to accept it." % note)
    return True


def option_args(s, bin_dir, t, c):
    """llama-perplexity candidate arguments of one planned configuration: its flags, the KV bias file filled in."""
    from . import kvslope
    flags = [str(x) for x in c.get("flags") or []]
    if "<bias file>" in flags:
        bias = kvslope.find_bias(s.work, bin_dir, t["path"])
        if not bias:
            return None, "needs a KV bias that kv-bias has not made for this build"
        flags = [bias if x == "<bias file>" else x for x in flags]
    return flags, None


def common_args_of(c):
    """The placement of a plan's slope runs as llama-perplexity arguments (the KV, context, batch and thread flags are set
    by the step itself)."""
    from . import runtune
    drop = ("-b", "--batch-size", "-t", "--threads", "-c", "--ctx-size", "-ub", "--ubatch-size", "-fa", "--flash-attn",
            "-ctk", "--cache-type-k", "-ctv", "--cache-type-v", "-np", "--parallel")
    return runtune._strip(c.get("base_args") or [], drop)


def stage_q(s, targets, plans, bin_dir, dry):
    """Short-context KLD of each distinct lossy option of the plan against the precise-KV reference. Returns
    {target: {config name: result}}; a configuration with no lossy flag is the reference itself (no run)."""
    from . import kld
    out = {}
    for t in targets:
        res = out.setdefault(t["name"], {})
        seen = {}
        for c in (plans.get(t["name"]) or {}).get("configs") or []:
            if not [x for x in c.get("flags") or []]:
                res[c["name"]] = {"reference": True}
                continue
            args, why = option_args(s, bin_dir, t, c)
            if why:
                res[c["name"]] = {"skipped": why}
                continue
            key = json.dumps(args)
            if key in seen:
                res[c["name"]] = dict(seen[key], same_as=seen[key]["name"])
                continue
            if dry:
                r = {"dry": True, "would_run": "kld %s %s" % (t["name"], " ".join(args))}
            else:
                try:
                    k = kld.step_kld(s, t["path"], bin_dir, args, None, kld.split_args(" ".join(common_args_of(c))), None,
                                     os.path.join(s.work, "kld", "%s-%s.json" % (t["name"], re.sub(r"[^A-Za-z0-9_.-]+", "_", c["name"]))))
                except SystemExit as e:
                    k = {"ok": False, "failure": str(e)}
                cand = k.get("candidate") or {}
                r = {"ok": bool(k.get("ok")), "failure": k.get("failure"), "kld_mean": cand.get("kld_mean"),
                     "kld_p999": cand.get("kld_p999"), "same_top_p": cand.get("same_top_p"),
                     "lossless_within_noise": k.get("lossless_within_noise"),
                     "noise_kld_mean": (k.get("noise") or {}).get("kld_mean")}
            r["name"] = c["name"]
            seen[key] = r
            res[c["name"]] = dict(r)
    return out


def confirmed_limit(verdict):
    """The largest length whose retrieval verdict is ok, and whether every shorter length is ok too."""
    if not verdict:
        return None, False
    ok = sorted(int(n) for n, v in verdict.items() if v.get("ok"))
    if not ok:
        return None, False
    return ok[-1], all(v.get("ok") for n, v in verdict.items() if int(n) <= ok[-1])


def long_note(lc):
    if not lc:
        return None
    if lc.get("skipped"):
        return "skipped: %s" % lc["skipped"]
    if lc.get("failure") or lc.get("error"):
        return "failed: %s" % (lc.get("failure") or lc.get("error"))
    return "verdict" if lc.get("verdict") else "incomplete (no verdict)"


def summarise(s, targets, plans, tune, bias, q, long, skipped, stale, dry):
    """The summary dict: per target, per planned configuration: planned context, KLD cost, verdict, confirmed limit."""
    budget = s.cfg.get("kld_budget")
    models = {}
    for t in targets:
        n = t["name"]
        plan = plans.get(n) or {}
        rows, other = [], []
        for c in plan.get("configs") or []:
            k = (q.get(n) or {}).get(c["name"]) or {}
            lc = (long.get(n) or {}).get(c["name"]) or {}
            lim, clean = confirmed_limit(lc.get("verdict"))
            cost = k.get("kld_mean")
            row = {"name": c["name"], "option": c.get("option"), "kv": c.get("kv"), "planned_ctx": c.get("ctx"),
                   "coverage": c.get("coverage"), "kld_mean": cost, "kld_p999": k.get("kld_p999"),
                   "lossless_within_noise": k.get("lossless_within_noise"), "kld_note": k.get("skipped") or k.get("failure") or ("precise-KV reference" if k.get("reference") else None),
                   "long_check": long_note(lc),
                   "confirmed_ctx": lim, "confirmed_all_shorter": clean,
                   "lengths": {str(a): bool(b.get("ok")) for a, b in (lc.get("verdict") or {}).items()}}
            (other if budget is not None and cost is not None and cost > budget else rows).append(row)
        models[n] = {"configurations": rows, "other_options": other, "max_planned_ctx": plan.get("max_ctx"),
                     "plan_error": plan.get("error"), "kv_bias": (bias.get(n) or {}).get("ok") if bias else None}
    return {"at": now_iso(), "dry": dry, "steps": {"skipped": sorted(skipped)}, "ram_budget_stale": bool(stale),
            "kld_budget": budget, "retrieval_pass": {"rule": s.cfg.get("retrieval_pass"),
                                                     "multi_min": s.cfg.get("retrieval_multi_min")},
            "retrieval_budget_s": s.cfg.get("retrieval_budget_s"), "tune_run": bool(tune), "models": models}


def render_summary(sm):
    L = ["# Install flow summary", ""]
    if sm["dry"]:
        L += ["Dry run: no model was loaded and nothing was timed; the KLD and retrieval cells are empty.", ""]
    if sm["ram_budget_stale"]:
        L += ["WARNING: the RAM budget is stale (accepted by the user or all_stale_budget_ok).", ""]
    L.append("Skipped steps: %s. KLD budget: %s. Retrieval rule: %s, multi-needle share >= %s." % (
        ", ".join(sm["steps"]["skipped"]) or "none", sm["kld_budget"] if sm["kld_budget"] is not None else "none (cost shown only)",
        sm["retrieval_pass"]["rule"], sm["retrieval_pass"]["multi_min"]))
    for n, m in sorted(sm["models"].items()):
        L += ["", "## %s" % n, ""]
        if m["plan_error"]:
            L += ["No long-context plan: %s" % m["plan_error"]]
            continue
        L += ["| configuration | planned context | KLD mean | within noise | long check | confirmed context |", "|---|---|---|---|---|---|"]
        for tag, rows in (("", m["configurations"]), ("(other options) ", m["other_options"])):
            for r in rows:
                L.append("| %s%s | %s | %s | %s | %s | %s |" % (
                    tag, r["name"], r["planned_ctx"], r["kld_mean"] if r["kld_mean"] is not None else (r["kld_note"] or "-"),
                    r["lossless_within_noise"] if r["lossless_within_noise"] is not None else "-",
                    r["long_check"] or "-", r["confirmed_ctx"] if r["confirmed_ctx"] is not None else "-"))
    return "\n".join(L) + "\n"


def run(s, targets, bin_dir=None):
    """The pipeline. Returns the summary dict (also written to <work>/all_summary.json and .md)."""
    from . import flow, kvbias, modelsflow, runtune
    skip = skipped_steps(s)
    dry = bool(s.cfg.get("all_dry"))
    if not targets:
        raise SystemExit("all: no targets (pass --target name=path, or run the models step first)")
    bin_dir = bin_dir or s.cfg.get("check_bin_dir") or modelsflow._bin(s)
    tune = None
    if want(s, "tune-run", skip):
        stages = tuple(s.cfg.get("all_tune_stages") or ("A", "S", "C", "D", "V", "R", "K"))
        if dry:
            log("all: dry: would run tune-run stages %s" % ",".join(stages))
        else:
            flow.step_tune_run(s, targets, stages)
        tune = True
    plans_doc = flow.step_context_plan(s, targets, os.path.join(s.work, "context_plan.json"))
    plans = plans_doc["models"]
    stale = stale_gate(s, plans_doc)
    ask_values(s, plans)
    bias, q, long = {}, {}, {}
    if want(s, "kv-bias", skip):
        if dry:
            log("all: dry: would run kv-bias for %s" % ", ".join(t["name"] for t in targets))
        else:
            bias = kvbias.step_kv_bias(s, targets, bin_dir=bin_dir)
    else:
        skip.add("kv-bias")
    if want(s, "kld", skip):
        q = stage_q(s, targets, plans, bin_dir, dry)
    else:
        skip.add("kld")
    if want(s, "long-check", skip):
        if dry:
            log("all: dry: would run long-check (budget %s s)" % s.cfg.get("retrieval_budget_s"))
        else:
            long = runtune.step_long_check(s, targets, bin_dir=bin_dir)
    else:
        skip.add("long-check")
    if want(s, "presets", skip):
        if dry:
            log("all: dry: would run presets")
        else:
            flow.step_presets(s, targets)
    else:
        skip.add("presets")
    sm = summarise(s, targets, plans, tune, bias, q, long, skip, stale, dry)
    write_json(os.path.join(s.work, "all_summary.json"), sm)
    text = render_summary(sm)
    with open(os.path.join(s.work, "all_summary.md"), "w") as f:
        f.write(text)
    s.ui.say(text)
    return sm
