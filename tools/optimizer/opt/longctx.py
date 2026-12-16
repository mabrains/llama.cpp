"""Long-context planning: the YaRN arguments for a requested context (node P1a-T02, plan section 6.3).

Rules (no numbers here; the knobs are config keys):
- ctx <= native: the planner adds no YaRN flags. When the GGUF itself states YaRN (rope.scaling.type yarn, factor > 1),
  llama.cpp applies the file's YaRN at every context with no flags (src/llama-context.cpp: the scaling type comes from the
  file when --rope-scaling is not given): the toggle's on state is then labelled `yarn: True` with `yarn_source: file`, and
  the off state passes `--rope-scaling none` (scaling type none forces freq_scale 1 and no YaRN mix).
- ctx > native and the toggle allows YaRN and the model has an extension: the scale is per policy. `ratio` = the
  smallest multiple of `yarn_scale_step` that is >= ctx / orig_ctx (the original training context the extension
  scales), never above the stated factor; `card` = the factor.
- ctx > native otherwise: infeasible; the planner reports the largest feasible context (`max_ctx`).
- `max_ctx` = orig_ctx x factor, capped at the maximum context the card states (the extension's `max_ctx`, e.g. "extensible
  up to N tokens" or the serving examples' max length) when it states one; `cap_by` names what binds.

`facts` is the planner's model facts: `native_ctx` (GGUF context_length) and `extension` (the card's
{type, factor, orig_ctx, max_ctx, max_ctx_source}), or the GGUF's `rope_scaling` keys when no card is known.
"""
import math

from . import buildopts, kvslope, probe

ROPE_OFF_FLAGS = ["--rope-scaling", "none"]     # common/arg.cpp --rope-scaling {none,linear,yarn}
YARN_FILE_NOTE = "YaRN from the file (rope.scaling.type yarn): llama.cpp applies it at this context without flags"
ROPE_OFF_NOTE = "the file states YaRN: switched off with --rope-scaling none"


def _extension(facts):
    """The stated extension as {factor, orig_ctx[, max_ctx, max_ctx_source]}, from the card's extension or from the GGUF rope
    keys; None if none."""
    native = facts.get("native_ctx")
    ext = facts.get("extension")
    if ext and ext.get("factor") and ext.get("type", "yarn") in ("yarn", None):
        out = {"factor": float(ext["factor"]), "orig_ctx": int(ext.get("orig_ctx") or native or 0)}
        if ext.get("max_ctx"):
            out["max_ctx"] = int(ext["max_ctx"])
            out["max_ctx_source"] = ext.get("max_ctx_source") or ext.get("source") or "stated"
        return out
    rs = facts.get("rope_scaling") or {}
    if rs.get("factor") and rs.get("type", "yarn") in ("yarn", None):
        return {"factor": float(rs["factor"]),
                "orig_ctx": int(rs.get("original_context_length") or native or 0)}
    return None


def file_yarn(facts):
    """The YaRN the GGUF states itself ({factor, orig_ctx}), which llama.cpp applies at every context without flags; None when
    the file states no YaRN (no type, another type, or a factor of 1 or less, which scales nothing)."""
    rs = facts.get("rope_scaling") or {}
    try:
        factor = float(rs.get("factor") or 0)
    except (TypeError, ValueError):
        return None
    if str(rs.get("type") or "").lower() != "yarn" or factor <= 1:
        return None
    return {"factor": factor, "orig_ctx": int(rs.get("original_context_length") or facts.get("native_ctx") or 0)}


def _ratio_scale(ratio, factor, step):
    """Smallest multiple of `step` that is >= ratio, capped at factor."""
    if step <= 0:
        raise ValueError("yarn_scale_step must be positive")
    scale = math.ceil(round(ratio / step, 9)) * step
    return round(min(scale, factor), 6)


def _max_ctx(native, ext, allowed):
    """(largest context, what binds it): native when YaRN is not allowed or not stated; else orig_ctx x factor, capped at the
    stated maximum context."""
    if not (ext and allowed and ext["orig_ctx"]):
        return native, "native context"
    m = int(ext["orig_ctx"] * ext["factor"])
    if ext.get("max_ctx") and int(ext["max_ctx"]) < m:
        return int(ext["max_ctx"]), "the stated maximum context (%s)" % ext.get("max_ctx_source")
    return m, ("the stated extension" if m > native else "native context")


def yarn_args(ctx, facts, policy):
    """YaRN flags for a requested context. Returns {"flags", "scale", "max_ctx", "cap_by", "on", "source", "reason"}.
    `source`: "flags" (the planner's YaRN flags), "file" (the GGUF's own YaRN, no flags) or None (off).

    `policy`: `yarn` (off/false keeps YaRN out; anything else allows it), `yarn_scale_policy` (ratio | card),
    `yarn_scale_step`.
    """
    native = int(facts.get("native_ctx") or 0)
    ext = _extension(facts)
    allowed = policy.get("yarn", "on") not in ("off", False, 0, None)
    max_ctx, cap_by = _max_ctx(native, ext, allowed)
    off = {"flags": [], "scale": None, "max_ctx": max_ctx, "cap_by": cap_by, "on": False, "source": None}
    if ctx <= native:
        fy = file_yarn(facts)
        if fy and allowed:
            return dict(off, on=True, scale=fy["factor"], source="file",
                        reason="native context: YaRN from the file (factor %s from %d), no flags" % (fy["factor"], fy["orig_ctx"]))
        if fy:
            return dict(off, flags=list(ROPE_OFF_FLAGS), reason="native context: " + ROPE_OFF_NOTE)
        return dict(off, reason="native context: YaRN off")
    if not allowed:
        return dict(off, reason="infeasible: YaRN toggle off")
    if not ext:
        return dict(off, reason="infeasible: no rope extension stated")
    if ctx > max_ctx:
        if cap_by.startswith("the stated maximum"):
            return dict(off, reason="infeasible: beyond %s: %d tokens" % (cap_by, max_ctx))
        return dict(off, reason="infeasible: beyond the stated extension (orig_ctx x factor = %d)" % max_ctx)
    if policy.get("yarn_scale_policy", "ratio") == "card":
        scale = ext["factor"]
    else:
        base = ext["orig_ctx"] or native     # YaRN scales relative to the original training context
        scale = _ratio_scale(ctx / base, ext["factor"], float(policy.get("yarn_scale_step", 0.5)))
    flags = ["--rope-scaling", "yarn", "--rope-scale", str(scale), "--yarn-orig-ctx", str(ext["orig_ctx"])]
    how = policy.get("yarn_scale_policy", "ratio")
    return {"flags": flags, "scale": scale, "max_ctx": max_ctx, "cap_by": cap_by, "on": True, "source": "flags",
            "reason": "YaRN scale %s (%s) for %d tokens over native %d" % (scale, how, ctx, native)}


# --- KV-cache options (node P1a-T04a, plan section 6.4) -------------------------------------------------------------
KV_BIAS_SWITCH = "--kv-mean-center FNAME (env LLAMA_ARG_KV_MEAN_CENTER); the loader requires -ctk q4_0"
# -nkvo, as far as code reading goes (RES-P1a-02): SET_ROWS (the KV store) runs on the CPU, and with flash attention off the
# attention ops are pinned to the CPU. Whether FLASH_ATTN_EXT then runs on the GPU with the scheduler copying the host K/V views
# to it at every graph compute is UNVERIFIED: the dry projections (llama-fit-params) show no such copy buffer (compute VRAM at
# 32K is not higher than without -nkvo), and no run has checked it either way. The planner therefore counts only what the
# projection shows (compute growth included); a load or run check has to settle the copies.
NKVO_NOTE = ("-nkvo: the KV cache and SET_ROWS stay on the host; whether flash attention then runs on the GPU with host K/V "
             "copies at every graph compute is unverified (code reading only, RES-P1a-02; the dry projection shows no copy buffer)")


def _coverage(pair, comp, known=True):
    """'compiled' when the build has the FA instances for the pair (or compiles every pair, or is not a CUDA build: nothing to
    refuse); 'needs build coverage' when its FA pair list lacks the pair; 'unknown' when a CUDA build does not report its
    pairs (its feature probe failed)."""
    if comp is None:
        return "compiled" if known else "unknown"
    return "compiled" if pair in comp else "needs build coverage"


def fa_known(build_caps):
    """False when the build has a CUDA backend (`cuda` true) but its FA_QUANTS is not known: coverage is then 'unknown'.
    A build that reports 'all', or one without a CUDA backend (no FA pair list to respect), is known."""
    return not (build_caps.get("fa_quants") is None and build_caps.get("cuda"))


def pair_coverage(k, v, build_caps):
    """The coverage of the K/V pair on a build (`build_caps`: fa_quants, cuda; as kv_options)."""
    return _coverage("%s-%s" % (k, v), buildopts.compiled_pairs(build_caps.get("fa_quants")), fa_known(build_caps))


def kv_options(build_caps, facts, cfg):
    """Every KV-cache configuration the planner may pick, with its coverage status.

    `build_caps`: `kv_types` (the types --cache-type-k accepts, capabilities.server_caps), `fa_quants` (the CUDA
    backend's FA_QUANTS feature, capabilities.backend_features; None = not reported, "all" = every pair), `cuda` (the build has
    a CUDA backend: an unreported FA_QUANTS then gives coverage 'unknown'), optional `flags` (server flags; when given,
    --kv-mean-center must be among them for the bias option). `facts`: the model's facts; `kv: False` (no KV cache) gives no
    options. `cfg`: `kv_nkvo` (list -nkvo variants, default on).

    Returns [{k, v, bias, nkvo, coverage, notes}]. Uniform pairs for every accepted type (PQ2_0M only when the build
    accepts it); mixed pairs only when `k-v` is in FA_QUANTS; KV4+bias (q4_0 with a mean-center file); and a -nkvo
    twin of each non-bias option. Coverage is 'compiled', 'needs build coverage' (a rebuild with that FA pair) or 'unknown'."""
    if (facts or {}).get("kv") is False:
        return []
    types = [str(t).lower() for t in (build_caps.get("kv_types") or [])]
    comp = buildopts.compiled_pairs(build_caps.get("fa_quants"))
    known = fa_known(build_caps)
    flags = build_caps.get("flags")
    out = []

    def add(k, v, bias=False, nkvo=False, notes=()):
        out.append({"k": k, "v": v, "bias": bias, "nkvo": nkvo,
                    "coverage": _coverage("%s-%s" % (k, v), comp, known), "notes": list(notes)})

    base = []
    for t in types:
        notes = []
        if t == "pq2_0m":
            notes.append("PQ2_0M cache type: accepted by this build")
        base.append((t, t, notes))
    if comp is not None:
        for pair in sorted(comp):
            k, v = buildopts.parse_pair(pair)
            if k != v and k in types and v in types:
                base.append((k, v, ["mixed pair, compiled in FA_QUANTS"]))
    elif types:
        pass    # every pair compiles or the build does not say: the planner names a mixed pair itself
    for k, v, notes in base:
        add(k, v, notes=notes)
    if "q4_0" in types and (flags is None or "--kv-mean-center" in flags):
        add("q4_0", "q4_0", bias=True, notes=["KV4 + K bias: " + KV_BIAS_SWITCH])
    if cfg.get("kv_nkvo", True):
        for k, v, notes in base:
            add(k, v, nkvo=True, notes=notes + [NKVO_NOTE])
    return out


# --- context plan (node P1a-T05a, plan section 6.8) ------------------------------------------------------------------
def _states(toggles):
    """The YaRN toggle states to plan: a value or a list of values out of on/off (default: on)."""
    y = (toggles or {}).get("yarn", "on")
    ys = list(y) if isinstance(y, (list, tuple)) else [y]
    return list(dict.fromkeys("off" if v in ("off", False, 0, None) else "on" for v in ys))


def _bound(avail, fixed, per_token):
    """Tokens that fit in `avail` bytes after `fixed` bytes; None when the option does not grow with the context."""
    if per_token is None or per_token <= 0:
        return None if avail >= fixed else -1
    return int((avail - fixed) // per_token)


def growth(opt):
    """Fixed bytes and bytes per token of one slope record on the GPU and in the hard part of host RAM.

    GPU: model + compute + the fixed KV part, growing by the KV slope plus the compute buffer's slope. Host (hard: cannot be
    paged out): compute + the fixed host KV part, growing by the host KV slope (-nkvo) plus the host compute slope. The compute
    buffers grow with the context (the KQ mask is a [n_kv, n_ubatch] graph input, copied to the GPU split), so kvslope fits
    them like the KV columns. A record made before that (no `compute_vram_per_token`) keeps its compute at the largest
    projected value: `compute_growth` False, and limits above its measured contexts are optimistic."""
    cv_pt, cr_pt = opt.get("compute_vram_per_token"), opt.get("compute_ram_per_token")
    cv = opt.get("compute_vram_fixed") if cv_pt is not None else opt.get("compute_vram")
    cr = opt.get("compute_ram_fixed") if cr_pt is not None else opt.get("compute_ram")
    return {"vram_fixed": (opt.get("model_vram") or 0) + (cv or 0) + (opt.get("fixed_vram") or 0),
            "vram_per_token": (opt.get("vram_per_token") or 0) + (cv_pt or 0),
            "ram_fixed": (cr or 0) + (opt.get("fixed_ram") or 0),
            "ram_per_token": (opt.get("ram_per_token") or 0) + (cr_pt or 0),
            "compute_growth": cv_pt is not None}


def vram_avail(budgets):
    """The VRAM a plan may use: free VRAM minus the margin and the unaccounted VRAM."""
    return (budgets.get("vram_bytes") or 0) - (budgets.get("vram_margin_bytes") or 0) - (budgets.get("vram_unaccounted_bytes") or 0)


def option_limits(opt, budgets):
    """The memory limits of one slope record in tokens: {vram, ram, mem, binding}; None = unbounded."""
    g = growth(opt)
    lv = _bound(vram_avail(budgets), g["vram_fixed"], g["vram_per_token"])
    ram = budgets.get("ram_bytes")
    # hard RAM = what cannot be paged out: the KV cache kept in RAM (-nkvo), compute and host buffers. The mmapped weights
    # (`model_ram`) can be paged from the SSD: they are not a limit here; `plan` reports what does not fit as an overflow.
    lr = None if ram is None else _bound(ram, g["ram_fixed"], g["ram_per_token"])
    bounds = [(x, n) for x, n in ((lv, "VRAM"), (lr, "RAM budget")) if x is not None]
    if not bounds:
        return {"vram": lv, "ram": lr, "mem": None, "binding": None}
    m, n = min(bounds)
    return {"vram": lv, "ram": lr, "mem": max(m, 0), "binding": n}


def _bits(opt):
    return ((probe.kv_bits(opt["k"]) or 0) + (probe.kv_bits(opt["v"]) or 0)) / 2.0


def _dominates(q, c):
    """q dominates c: same YaRN state and bias flag (the bias' quality effect is unknown until KLD), q has at least c's
    context and KV bits and no -nkvo that c lacks, and is strictly better in one of them. A configuration that needs a
    rebuild (coverage not 'compiled') never hides one this build runs. Speed is not compared (hold)."""
    if (q["yarn"], q["bias"]) != (c["yarn"], c["bias"]) or (q["nkvo"] and not c["nkvo"]):
        return False
    if c.get("coverage") == "compiled" and q.get("coverage") != "compiled":
        return False
    if q["ssd_overflow_bytes"] > c["ssd_overflow_bytes"]:     # paging weights from the SSD is a cost q must not add
        return False
    ge = q["ctx"] >= c["ctx"] and q["kv_bits"] >= c["kv_bits"]
    gt = q["ctx"] > c["ctx"] or q["kv_bits"] > c["kv_bits"] or (c["nkvo"] and not q["nkvo"])
    return ge and gt


def _config(o, key, st, ctx, facts, policy, budgets, native, cap, lim, bound):
    """One configuration of option `o` in toggle state `st` at `ctx` tokens; None when the on state has nothing to add there."""
    y = yarn_args(ctx, facts, policy)
    if st == "on" and not y["on"]:
        return None
    g = growth(o)
    ram = budgets.get("ram_bytes")
    hard = g["ram_fixed"] + g["ram_per_token"] * ctx
    overflow = 0 if ram is None else int(max(0, (o.get("model_ram") or 0) + hard - ram))
    pts = o.get("ctx_points") or []
    notes = ([NKVO_NOTE] if o.get("nkvo") else []) + (["weights paged from SSD: slow"] if overflow else [])
    if y["source"] == "file":
        notes.append(YARN_FILE_NOTE)
    elif y["flags"] == ROPE_OFF_FLAGS:
        notes.append(ROPE_OFF_NOTE)
    return {"name": None, "ctx": ctx, "yarn": y["on"], "yarn_source": y["source"], "yarn_scale": y["scale"],
            "bias": bool(o.get("bias")), "nkvo": bool(o.get("nkvo")), "kv": "%s/%s" % (o["k"], o["v"]), "kv_bits": _bits(o),
            "option": key, "toggle": st, "bound_by": bound, "coverage": o.get("coverage"),
            "above_native": ctx > native, "ssd_overflow_bytes": overflow, "notes": notes,
            "extrapolated": bool(pts) and ctx > max(pts), "ctx_points": list(pts),
            "kv_bytes": int(((o.get("vram_per_token") or 0) + (o.get("ram_per_token") or 0)) * ctx),
            "flags": list(y["flags"]) + list(o.get("args") or kvslope.option_args(o, "<bias file>")),
            "limits": {"vram": lim["vram"], "ram": lim["ram"], "cap": cap}, "compute_growth": g["compute_growth"],
            "verified": None, "kld_cost": None, "retrieval_verdict": None}


def _reduce(entries):
    """Pareto reduction (_dominates) of the entries' configurations: (kept entries, dropped configurations)."""
    kept, dropped = [], []
    for e in entries:
        dom = next((q for q in entries if q is not e and _dominates(q["c"], e["c"])), None)
        if dom:
            dropped.append(dict(e["c"], dropped="dominated", by=dom["c"]["option"]))
        else:
            kept.append(e)
    return kept, dropped


def _rebound(e, p, avail_v, ram, rnd):
    """The context a configuration that did not fit gets next: per exceeded budget, its context minus the excess over the
    growth per token. The growth is the larger of the slope record's and the secant from the record's largest measured
    context to this projection (the slopes missed what the projection shows). None when nothing that shrinks would fit."""
    c, g = e["c"], growth(e["o"])
    ctx, pts = c["ctx"], e["o"].get("ctx_points") or []
    cb = max(pts) if pts else None
    out = []
    for need, avail, fixed, pt in ((p["vram_bytes"], avail_v, g["vram_fixed"], g["vram_per_token"]),
                                   (p["ram_hard_bytes"], ram, g["ram_fixed"], g["ram_per_token"])):
        if avail is None or need <= avail:
            continue
        slope = pt
        if cb and ctx > cb:
            slope = max(slope, (need - (fixed + pt * cb)) / float(ctx - cb))
        if slope <= 0:
            return None
        out.append(ctx - (need - avail) / slope)
    if not out:
        return None
    n = min(int(min(out)) // rnd * rnd, ctx - rnd)
    return n if n > 0 else None


def _check(e, verify, budgets, facts, policy, native, rnd, tries):
    """Verify one kept configuration with dry projections at its planned context; re-bound it when it does not fit (at most
    `tries` projections). Sets e["c"]["verified"] (True) or e["unfit"] (the reason)."""
    c = e["c"]
    log = list(c.get("verify_log") or [])
    avail_v, ram = vram_avail(budgets), budgets.get("ram_bytes")
    while True:
        p = verify(e["o"], c["ctx"], c["flags"]) or {}
        att = {"ctx": c["ctx"]}
        log.append(att)
        c["verify_log"] = log
        if not p.get("ok"):
            att["error"] = p.get("error") or "no projection"
            e["unfit"] = "dry projection failed at %d tokens: %s" % (c["ctx"], att["error"])
            return
        fits_v = p["vram_bytes"] <= avail_v
        fits_r = ram is None or p["ram_hard_bytes"] <= ram
        att.update(vram_bytes=int(p["vram_bytes"]), vram_avail_bytes=int(avail_v), ram_hard_bytes=int(p["ram_hard_bytes"]),
                   ram_bytes=ram, fits=fits_v and fits_r)
        if fits_v and fits_r:
            c["verified"] = True
            if ram is not None and p.get("model_ram_bytes") is not None:
                c["ssd_overflow_bytes"] = int(max(0, p["model_ram_bytes"] + p["ram_hard_bytes"] - ram))
            return
        why = "%s at %d tokens: %s" % (
            "dry projection", c["ctx"], "; ".join(x for x in (
                None if fits_v else "VRAM %d MiB > %d MiB available" % (int(p["vram_bytes"]) >> 20, int(avail_v) >> 20),
                None if fits_r else "hard RAM %d MiB > budget %d MiB" % (int(p["ram_hard_bytes"]) >> 20, int(ram) >> 20)) if x))
        if len(log) >= tries:
            e["unfit"] = "does not fit after %d dry projections (%s)" % (len(log), why)
            return
        n = _rebound(e, p, avail_v, ram, rnd)
        if n is None:
            e["unfit"] = "does not fit at any context (%s)" % why
            return
        lim = dict(c["limits"])
        nc = _config(e["o"], c["option"], c["toggle"], n, facts, dict(policy, yarn=c["toggle"]), budgets, native, lim["cap"],
                     {"vram": lim["vram"], "ram": lim["ram"]}, "dry projection (%s)" % ("VRAM" if not fits_v else "RAM budget"))
        if nc is None:
            e["unfit"] = "re-bounded to %d tokens (%s): not above native, the plain configuration covers it" % (n, why)
            return
        nc.update(rebound_from=c.get("rebound_from") or c["ctx"], verify_log=log)
        e["c"] = c = nc


def plan(options, facts, toggles, budgets, cfg=None, model="model", verify=None):
    """The long-context plan: per YaRN toggle state and KV option the largest feasible context, as configurations.

    `options`: the `kv_slopes["options"]` records of stage C (skipped ones are listed, not planned). `facts`: `native_ctx`,
    `extension`, `rope_scaling` (as `yarn_args`). `toggles`: `yarn` = on / off / a list of both. `budgets`: `vram_bytes` (free
    VRAM), `vram_margin_bytes`, `vram_unaccounted_bytes` (flow.unaccounted_vram), `ram_bytes` (rambudget `budget_bytes`; None =
    not limited), `requests` (contexts asked for). `cfg`: yarn_scale_policy/step, ctx_round (tokens, default 1024),
    preset_separator, plan_verify_tries (default 3). `verify(option, ctx, flags)`: one dry projection at a planned context
    ({ok, vram_bytes, ram_hard_bytes, model_ram_bytes, error}); None = no verification.

    limit = min(VRAM limit, RAM-budget limit, native or the stated maximum), rounded down to ctx_round, from growth() (KV and
    compute slopes). The planner adds no YaRN flags at or below native: there the on state only exists when the file states
    YaRN itself (then it is the file's YaRN and the off state passes --rope-scaling none); otherwise no twin is emitted.
    Configurations are Pareto-reduced with `_dominates` (flow.pareto_merge needs measured speed and cannot be imported here:
    flow imports this module). With `verify`, every configuration the reduction keeps is projected at its planned context;
    one that does not fit is re-bounded (smaller context, projected again) or dropped with the reason, and the reduction runs
    again until every kept configuration fits (`verified` True; None = not verified).
    Returns {"configs", "dropped", "skipped", "infeasible_requests", "warnings", "verification"}. Each config has `name`
    (`<model><sep>long-<N>k[-yarn]`, plus `-<option key>` when two would share a name), `ctx`, `yarn`, `yarn_source` (flags |
    file | None), `flags` (YaRN flags + the option's args), `option`, `limits`, `bound_by`, `ssd_overflow_bytes` (mmapped weights
    that do not fit the RAM budget and are paged from the SSD; such a config sorts after those without), `above_native`,
    `extrapolated` (beyond the measured `ctx_points`), `notes`, `coverage` (the option's build coverage), `kv_bytes` (KV cache
    bytes at `ctx`: slopes only, not the fixed parts), `verified`, `verify_log`, `rebound_from` and `kld_cost` /
    `retrieval_verdict` (None until P1a-T10 / P1a-T09 fill them). `infeasible_requests` names each request no configuration
    holds, with the nearest feasible context (the largest one) and what bounds it."""
    cfg = cfg or {}
    rnd = int(cfg.get("ctx_round") or 1024)
    sep = cfg.get("preset_separator", "@")
    tries = max(1, int(cfg.get("plan_verify_tries") or 3))
    native = int(facts.get("native_ctx") or 0)
    policy = {"yarn_scale_policy": cfg.get("yarn_scale_policy", "ratio"), "yarn_scale_step": cfg.get("yarn_scale_step", 0.5)}
    entries, skipped = [], []
    states = _states(toggles)
    for st in states:
        policy["yarn"] = st
        cy = yarn_args(native + 1, facts, policy)     # native, or orig_ctx x factor (capped at a stated maximum)
        cap = cy["max_ctx"]
        for o in options:
            key = o.get("key") or kvslope.option_key(o)
            if o.get("skipped"):
                if st == states[0]:
                    skipped.append({"option": key, "reason": o["skipped"]})
                continue
            lim = option_limits(o, budgets)
            ctx = (cap if lim["mem"] is None else min(cap, lim["mem"])) // rnd * rnd
            if ctx <= 0:
                skipped.append({"option": key, "reason": "no context fits (%s)" % lim["binding"], "toggle": st})
                continue
            bound = lim["binding"] if lim["mem"] is not None and lim["mem"] < cap else cy["cap_by"]
            c = _config(o, key, st, ctx, facts, dict(policy), budgets, native, cap, lim, bound)
            if c:
                entries.append({"o": o, "c": c})
    unfit, projections = [], 0
    while True:
        kept_e, dropped = _reduce(entries)
        todo = [e for e in kept_e if verify and e["c"].get("verified") is None]
        if not todo:
            break
        for e in todo:
            n0 = len(e["c"].get("verify_log") or [])
            _check(e, verify, budgets, facts, policy, native, rnd, tries)
            projections += len(e["c"].get("verify_log") or []) - n0
        unfit += [e for e in todo if e.get("unfit")]
        entries = [e for e in entries if not e.get("unfit")]
    kept = [e["c"] for e in kept_e]
    dropped += [dict(e["c"], dropped=e["unfit"]) for e in unfit]
    kept.sort(key=lambda c: (c["ssd_overflow_bytes"] > 0, c["yarn"], -c["ctx"], c["option"]))
    for c in kept:
        base = "%s%slong-%dk%s" % (model, sep, c["ctx"] // 1024, "-yarn" if c["yarn"] else "")
        same = sum(1 for q in kept if q["yarn"] == c["yarn"] and q["ctx"] // 1024 == c["ctx"] // 1024)
        c["name"] = base if same == 1 else "%s-%s" % (base, c["option"])
    alive = [e["c"] for e in entries]
    best = max(alive, key=lambda c: c["ctx"], default=None)
    infeasible = []
    for r in sorted(set(int(x) for x in (budgets.get("requests") or []))):
        if not any(c["ctx"] >= r for c in alive):
            infeasible.append({"request": r, "nearest_feasible": best["ctx"] if best else None,
                               "nearest_option": best["option"] if best else None,
                               "bound_by": best["bound_by"] if best else "no option fits",
                               "reason": "no option holds %d tokens" % r})
    old = sorted({e["c"]["option"] for e in entries if not e["c"]["compute_growth"]})
    warnings = ["compute growth with the context is not in the KV-slope record of %s (made before it was fitted): their limits "
                "above the measured contexts are optimistic; re-run tune-run --stages C --dry-only" % ", ".join(old)] if old else []
    return {"configs": kept, "dropped": dropped, "skipped": skipped, "infeasible_requests": infeasible, "warnings": warnings,
            "verification": {"done": bool(verify), "projections": projections, "unfit": len(unfit),
                             "rebound": sum(1 for c in kept if c.get("rebound_from"))}}
