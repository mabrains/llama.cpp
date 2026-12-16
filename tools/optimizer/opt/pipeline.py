"""The install flow after stage C: `optimize.py all` runs tune-run, then kv-bias, stage Q (short-context KLD of every lossy
long-context option) and stage L (retrieval checks at the planned lengths), then presets, and writes a summary.

Every step can be skipped by a config key (all_skip, a list of step names) and, interactively, by answering no. Three
values are asked once in an interactive run and come from config keys in a batch run: the KLD budget (D2, kld_budget),
the retrieval pass rule (D1, retrieval_multi_min) and the long-check time budget (D5, retrieval_budget_s). A stale RAM
budget is checked first, before any step: it is asked (interactive) or, in batch mode, refused unless config
all_stale_budget_ok is true. Order: kv-bias first (stage C skips the bias option when no bias is cached: kvslope.run), then
tune-run, the plan, stage Q, stage L, presets. config all_dry only reports what each step would run: no model is loaded, no
timed run, and the plan is built without llama-fit-params projections (labelled unverified). The summary carries confirmed limits, KLD costs and
verdicts; it never carries a speed."""
import glob
import json
import os
import re

from . import config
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


def estimate_long_check_s(s, targets, plans):
    """Rough seconds of the long check, from the prefill rate of each target's own earlier grids; counts the doubling lengths
    of every configuration the build compiles. Excludes server load time. (None, 0) when no target has a measured grid;
    otherwise (seconds, number of grids the rates came from)."""
    from . import retrieval
    total, n_grids, items = 0.0, 0, len(s.cfg.get("retrieval_depths") or []) * len(s.cfg.get("retrieval_tasks") or [])
    for t in targets:
        rates = []
        for p in glob.glob(os.path.join(s.work, "longcheck", t["name"], "*.json")):
            g = read_json(p) or {}
            if g.get("measured_prefill_tps"):
                rates.append(float(g["measured_prefill_tps"]))
        if not rates:
            continue
        rate = sorted(rates)[len(rates) // 2]
        n_grids += len(rates)
        mc = config.min_ctx(s.cfg, t["name"])
        for c in (plans.get(t["name"]) or {}).get("configs") or []:
            if c.get("coverage") == "compiled":
                total += sum(retrieval.lengths(mc, c["ctx"], cfg=s.cfg)) / rate * items
    return (total, n_grids) if n_grids else (None, 0)


def _ask_number(ui, question, cur, lo=None, hi=None):
    """A number with the current value as the default; an invalid or out-of-range answer keeps the current value (said so)."""
    a = ui.ask(question, "" if cur is None else str(cur))
    if a in (None, ""):
        return cur
    try:
        v = float(a)
    except ValueError:
        v = None
    if v is None or (lo is not None and v < lo) or (hi is not None and v > hi):
        ui.say("  not a valid value (%s): keeping %s" % (a, cur))
        return cur
    return v


def ask_rules(s, kld_on, long_on):
    """D2 (KLD budget) and D1 (retrieval rule), asked once before anything runs; only for steps that will run."""
    if not s.ui.interactive:
        return
    if kld_on:
        s.cfg["kld_budget"] = _ask_number(s.ui, "KLD budget for KV options and YaRN: mean KLD above which an option moves to "
                                          "'other options' (empty = show the cost only)", s.cfg.get("kld_budget"), 0)
    if long_on:
        s.cfg["retrieval_multi_min"] = _ask_number(s.ui, "Retrieval pass rule: every single-needle depth must pass, and at least "
                                                   "this share (0-1) of the multi-needle items", s.cfg.get("retrieval_multi_min", 0.9), 0, 1)


def ask_time_budget(s, targets, plans):
    """D5, after the plan: the time budget of the long check, with an estimate when earlier grids measured a prefill rate."""
    if not s.ui.interactive:
        return
    est, n = estimate_long_check_s(s, targets, plans)
    s.ui.say("Long check: %s" % ("estimate: about %.0f min (from the prefill rate of %d earlier grid(s); excludes load time)" % (est / 60, n)
                                 if est else "no prefill rate measured yet, so no time estimate"))
    s.cfg["retrieval_budget_s"] = _ask_number(s.ui, "Time budget of the long check in seconds (empty = no limit)",
                                              s.cfg.get("retrieval_budget_s"), 0)


def want(s, step, skip):
    if step in skip:
        log("all: %s skipped (config all_skip)" % step)
        return False
    if s.ui.interactive and not s.ui.confirm("Run step %s?" % step, True):
        log("all: %s skipped (answered no)" % step)
        return False
    return True


def stale_gate(s):
    """The RAM budget's staleness (flow.ram_budget_info: a /sys read), decided before any step: ask (interactive, default no) or
    follow all_stale_budget_ok (batch, default refuse). Returns True when a stale budget was accepted."""
    from . import flow
    ri = flow.ram_budget_info(s)
    if not ri.get("stale"):
        return False
    note = ri.get("note") or "the RAM budget is stale"
    log("all: WARNING: " + note)
    if s.ui.interactive:
        ok = s.ui.confirm("The RAM budget is stale (%s). Use it anyway?" % note, False)
    else:
        ok = bool(s.cfg.get("all_stale_budget_ok"))
    if not ok:
        raise StaleBudget("all: refused to go on with a stale RAM budget: %s. Run ram-budget again, or set config "
                          "all_stale_budget_ok to true to accept it." % note)
    return True


def is_reference(s, c):
    """True when the configuration's flags are exactly the KLD reference's KV pair (no YaRN, bias or -nkvo): no KLD run needed."""
    from . import kld
    ref = kld.split_args(s.cfg.get("kld_ref_args", ["-ctk", "f16", "-ctv", "f16"]))

    def kv(a):
        a = [str(x) for x in a]
        return {k: a[i + 1] for i, k in enumerate(a[:-1]) if k in ("-ctk", "--cache-type-k", "-ctv", "--cache-type-v")}, len(a)
    norm = lambda d: {("-ctk" if k in ("-ctk", "--cache-type-k") else "-ctv"): v for k, v in d.items()}  # noqa: E731
    (cf, cn), (rf, rn) = kv(c.get("flags") or []), kv(ref)
    return cn == rn == 2 * len(cf) and norm(cf) == norm(rf)


def option_args(s, bin_dir, t, c, dry=False):
    """llama-perplexity candidate arguments of one planned configuration: its flags, the KV bias file filled in."""
    from . import kvslope
    flags = [str(x) for x in c.get("flags") or []]
    if "<bias file>" in flags:
        if dry:
            return flags, None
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
            if is_reference(s, c):
                res[c["name"]] = {"reference": True}
                continue
            args, why = option_args(s, bin_dir, t, c, dry)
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
                                     os.path.join(s.work, "kld", "%s-%s.json" % (t["name"], re.sub(r"[^A-Za-z0-9_.-]+", "_", c["name"]))),
                                     base_dir=os.path.join(s.work, "kld", "base"))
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
    """D1: a length that fails caps the configuration. The confirmed context is the largest length L such that every checked
    length up to L passed; (None) when the shortest failed or nothing was checked. Also returns the largest passing length."""
    if not verdict:
        return None, None
    rows = sorted((int(n), bool(v.get("ok"))) for n, v in verdict.items())
    conf = None
    for n, ok in rows:
        if not ok:
            break
        conf = n
    passing = [n for n, ok in rows if ok]
    return conf, (passing[-1] if passing else None)


def long_note(lc):
    if not lc:
        return None
    if lc.get("skipped"):
        return "skipped: %s" % lc["skipped"]
    if lc.get("failure") or lc.get("error"):
        return "failed: %s" % (lc.get("failure") or lc.get("error"))
    return "verdict" if lc.get("verdict") else "incomplete (no verdict)"


def summarise(s, targets, plans, tune, bias, q, long, skipped, stale, dry, failed=None, unverified=False):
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
            lim, top = confirmed_limit(lc.get("verdict"))
            cost = k.get("kld_mean")
            row = {"name": c["name"], "option": c.get("option"), "kv": c.get("kv"), "planned_ctx": c.get("ctx"),
                   "coverage": c.get("coverage"), "kld_mean": cost, "kld_p999": k.get("kld_p999"),
                   "lossless_within_noise": k.get("lossless_within_noise"), "kld_note": k.get("skipped") or k.get("failure") or ("precise-KV reference" if k.get("reference") else None),
                   "long_check": long_note(lc),
                   "confirmed_ctx": lim, "largest_passing_length": top,
                   "lengths": {str(a): bool(b.get("ok")) for a, b in (lc.get("verdict") or {}).items()}}
            (other if budget is not None and cost is not None and cost > budget else rows).append(row)
        models[n] = {"configurations": rows, "other_options": other, "max_planned_ctx": plan.get("max_ctx"),
                     "plan_error": plan.get("error"), "kv_bias": (bias.get(n) or {}).get("ok") if bias else None}
    return {"at": now_iso(), "dry": dry, "steps": {"skipped": sorted(skipped)}, "ram_budget_stale": bool(stale),
            "kld_budget": budget, "retrieval_pass": {"rule": s.cfg.get("retrieval_pass"),
                                                     "multi_min": s.cfg.get("retrieval_multi_min")},
            "retrieval_budget_s": s.cfg.get("retrieval_budget_s"), "tune_run": bool(tune),
            "failed": dict(failed or {}), "plan_unverified": bool(unverified), "models": models}


def render_summary(sm):
    L = ["# Install flow summary", ""]
    if sm["dry"]:
        L += ["Dry run: no model was loaded, no projection or timed run was made; the KLD and retrieval cells are empty.", ""]
    if sm.get("plan_unverified"):
        L += ["The plan is unverified: the dry run skips the llama-fit-params projections that check each configuration.", ""]
    for step, why in sorted((sm.get("failed") or {}).items()):
        L += ["FAILED step %s: %s" % (step, why), ""]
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


def _guard(failed, step, fn):
    """Run one step; an error is recorded (not raised) so the summary is still written. Returns (ok, result)."""
    try:
        return True, fn()
    except (Exception, SystemExit) as e:        # noqa: B902 : a step may SystemExit with a message
        if isinstance(e, StaleBudget):
            raise
        failed[step] = str(e) or e.__class__.__name__
        log("all: step %s FAILED: %s" % (step, failed[step]))
        return False, None


def run(s, targets, bin_dir=None):
    """The pipeline. Returns the summary dict (also written to <work>/all_summary.json and .md). A failed step is recorded under
    `failed`; the steps that do not depend on it still run, but a failed tune-run stops the flow before presets."""
    from . import flow, kvbias, modelsflow, runtune
    skip = skipped_steps(s)
    dry = bool(s.cfg.get("all_dry"))
    if not targets:
        raise SystemExit("all: no targets (pass --target name=path, or run the models step first)")
    stale = stale_gate(s)               # before anything else: no llama-bench, llama-server or projection runs on a refusal
    on = {}
    for step in STEPS:
        on[step] = want(s, step, skip)
        if not on[step]:
            skip.add(step)
    ask_rules(s, on["kld"], on["long-check"])
    bin_dir = bin_dir or s.cfg.get("check_bin_dir") or modelsflow._bin(s)
    failed, bias, q, long, tune = {}, {}, {}, {}, False
    if on["kv-bias"]:      # first: stage C skips the KV-bias option when no bias is cached (kvslope.run), so a first install needs it
        if dry:
            log("all: dry: would run kv-bias for %s" % ", ".join(t["name"] for t in targets))
        else:
            ok, r = _guard(failed, "kv-bias", lambda: kvbias.step_kv_bias(s, targets, bin_dir=bin_dir))
            bias = r or {}
    if on["tune-run"]:
        stages = tuple(s.cfg.get("all_tune_stages") or ("A", "S", "C", "D", "V", "R", "K"))
        if dry:
            log("all: dry: would run tune-run stages %s" % ",".join(stages))
        else:
            ok, _ = _guard(failed, "tune-run", lambda: flow.step_tune_run(s, targets, stages))
            tune = ok
    plans = {}
    saved = s.cfg.get("plan_verify")
    if dry:
        s.cfg["plan_verify"] = False        # no llama-fit-params in a dry run
    try:
        ok, doc = _guard(failed, "plan", lambda: flow.step_context_plan(s, targets, os.path.join(s.work, "context_plan.json")))
    finally:
        if dry:
            s.cfg["plan_verify"] = saved
    plans = (doc or {}).get("models") or {}
    if on["long-check"] and plans:
        ask_time_budget(s, targets, plans)
    if on["kld"] and plans:
        ok, r = _guard(failed, "kld", lambda: stage_q(s, targets, plans, bin_dir, dry))
        q = r or {}
    if on["long-check"] and plans:
        if dry:
            log("all: dry: would run long-check (budget %s s)" % s.cfg.get("retrieval_budget_s"))
        else:
            ok, r = _guard(failed, "long-check", lambda: runtune.step_long_check(s, targets, bin_dir=bin_dir))
            long = r or {}
    if on["presets"]:
        if "tune-run" in failed:
            log("all: presets not run: tune-run failed")
        elif dry:
            log("all: dry: would run presets")
        else:
            _guard(failed, "presets", lambda: flow.step_presets(s, targets))
    sm = summarise(s, targets, plans, tune, bias, q, long, skip, stale, dry, failed, unverified=dry)
    write_json(os.path.join(s.work, "all_summary.json"), sm)
    text = render_summary(sm)
    with open(os.path.join(s.work, "all_summary.md"), "w") as f:
        f.write(text)
    s.ui.say(text)
    return sm
