"""Long-context planning: the YaRN arguments for a requested context (node P1a-T02, plan section 6.3).

Rules (no numbers here; the knobs are config keys):
- ctx <= native: no rope flags, whatever the toggle says.
- ctx > native and the toggle allows YaRN and the model has an extension: the scale is per policy. `ratio` = the
  smallest multiple of `yarn_scale_step` that is >= ctx / native, never above the stated factor; `card` = the factor.
- ctx > native otherwise: infeasible; the planner reports the largest feasible context (`max_ctx`).

`facts` is the planner's model facts: `native_ctx` (GGUF context_length) and `extension` (the card's
{type, factor, orig_ctx}), or the GGUF's `rope_scaling` keys when no card is known.
"""
import math

from . import buildopts, kvslope, probe


def _extension(facts):
    """The stated extension as {factor, orig_ctx}, from the card's extension or from the GGUF rope keys; None if none."""
    native = facts.get("native_ctx")
    ext = facts.get("extension")
    if ext and ext.get("factor") and ext.get("type", "yarn") in ("yarn", None):
        return {"factor": float(ext["factor"]), "orig_ctx": int(ext.get("orig_ctx") or native or 0)}
    rs = facts.get("rope_scaling") or {}
    if rs.get("factor") and rs.get("type", "yarn") in ("yarn", None):
        return {"factor": float(rs["factor"]),
                "orig_ctx": int(rs.get("original_context_length") or native or 0)}
    return None


def _ratio_scale(ratio, factor, step):
    """Smallest multiple of `step` that is >= ratio, capped at factor."""
    if step <= 0:
        raise ValueError("yarn_scale_step must be positive")
    scale = math.ceil(round(ratio / step, 9)) * step
    return round(min(scale, factor), 6)


def yarn_args(ctx, facts, policy):
    """YaRN flags for a requested context. Returns {"flags", "scale", "max_ctx", "on", "reason"}.

    `policy`: `yarn` (off/false keeps YaRN out; anything else allows it), `yarn_scale_policy` (ratio | card),
    `yarn_scale_step`.
    """
    native = int(facts.get("native_ctx") or 0)
    ext = _extension(facts)
    allowed = policy.get("yarn", "on") not in ("off", False, 0, None)
    max_ctx = int(ext["orig_ctx"] * ext["factor"]) if (ext and allowed and ext["orig_ctx"]) else native
    off = {"flags": [], "scale": None, "max_ctx": max_ctx, "on": False}
    if ctx <= native:
        return dict(off, reason="native context: YaRN off")
    if not allowed:
        return dict(off, reason="infeasible: YaRN toggle off")
    if not ext:
        return dict(off, reason="infeasible: no rope extension stated")
    if ctx > max_ctx:
        return dict(off, reason="infeasible: beyond the stated extension (orig_ctx x factor = %d)" % max_ctx)
    if policy.get("yarn_scale_policy", "ratio") == "card":
        scale = ext["factor"]
    else:
        base = ext["orig_ctx"] or native     # YaRN scales relative to the original training context
        scale = _ratio_scale(ctx / base, ext["factor"], float(policy.get("yarn_scale_step", 0.5)))
    flags = ["--rope-scaling", "yarn", "--rope-scale", str(scale), "--yarn-orig-ctx", str(ext["orig_ctx"])]
    how = policy.get("yarn_scale_policy", "ratio")
    return {"flags": flags, "scale": scale, "max_ctx": max_ctx, "on": True,
            "reason": "YaRN scale %s (%s) for %d tokens over native %d" % (scale, how, ctx, native)}


# --- KV-cache options (node P1a-T04a, plan section 6.4) -------------------------------------------------------------
KV_BIAS_SWITCH = "--kv-mean-center FNAME (env LLAMA_ARG_KV_MEAN_CENTER); the loader requires -ctk q4_0"
NKVO_NOTE = ("-nkvo: SET_ROWS (the KV store) always runs on the CPU; with flash attention off the attention ops are pinned "
             "to the CPU; with flash attention on FLASH_ATTN_EXT goes to the GPU and the scheduler copies the host K/V "
             "views to it at every graph compute (RES-P1a-02, code reading, not confirmed by a run)")


def _coverage(pair, comp):
    """'compiled' when the build has the FA instances for the pair (or cannot say: nothing to refuse)."""
    return "compiled" if comp is None or pair in comp else "needs build coverage"


def kv_options(build_caps, facts, cfg):
    """Every KV-cache configuration the planner may pick, with its coverage status.

    `build_caps`: `kv_types` (the types --cache-type-k accepts, capabilities.server_caps), `fa_quants` (the CUDA
    backend's FA_QUANTS feature, capabilities.backend_features; None/"all" = unknown or every pair), optional `flags`
    (server flags; when given, --kv-mean-center must be among them for the bias option). `facts`: the model's facts;
    `kv: False` (no KV cache) gives no options. `cfg`: `kv_nkvo` (list -nkvo variants, default on).

    Returns [{k, v, bias, nkvo, coverage, notes}]. Uniform pairs for every accepted type (PQ2_0M only when the build
    accepts it); mixed pairs only when `k-v` is in FA_QUANTS; KV4+bias (q4_0 with a mean-center file); and a -nkvo
    twin of each non-bias option. Coverage is 'compiled' or 'needs build coverage' (a rebuild with that FA pair)."""
    if (facts or {}).get("kv") is False:
        return []
    types = [str(t).lower() for t in (build_caps.get("kv_types") or [])]
    comp = buildopts.compiled_pairs(build_caps.get("fa_quants"))
    flags = build_caps.get("flags")
    out = []

    def add(k, v, bias=False, nkvo=False, notes=()):
        out.append({"k": k, "v": v, "bias": bias, "nkvo": nkvo,
                    "coverage": _coverage("%s-%s" % (k, v), comp), "notes": list(notes)})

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


def option_limits(opt, budgets):
    """The memory limits of one slope record in tokens: {vram, ram, mem, binding}; None = unbounded."""
    vram_avail = (budgets.get("vram_bytes") or 0) - (budgets.get("vram_margin_bytes") or 0) - (budgets.get("vram_unaccounted_bytes") or 0)
    lv = _bound(vram_avail, (opt.get("model_vram") or 0) + (opt.get("compute_vram") or 0) + (opt.get("fixed_vram") or 0),
                opt.get("vram_per_token"))
    ram = budgets.get("ram_bytes")
    # hard RAM = what cannot be paged out: the KV cache kept in RAM (-nkvo), compute and host buffers. The mmapped weights
    # (`model_ram`) can be paged from the SSD: they are not a limit here; `plan` reports what does not fit as an overflow.
    lr = None if ram is None else _bound(ram, (opt.get("compute_ram") or 0) + (opt.get("fixed_ram") or 0), opt.get("ram_per_token"))
    bounds = [(x, n) for x, n in ((lv, "VRAM"), (lr, "RAM budget")) if x is not None]
    if not bounds:
        return {"vram": lv, "ram": lr, "mem": None, "binding": None}
    m, n = min(bounds)
    return {"vram": lv, "ram": lr, "mem": max(m, 0), "binding": n}


def _bits(opt):
    return ((probe.kv_bits(opt["k"]) or 0) + (probe.kv_bits(opt["v"]) or 0)) / 2.0


def _dominates(q, c):
    """q dominates c: same YaRN state and bias flag (the bias' quality effect is unknown until KLD), q has at least c's
    context and KV bits and no -nkvo that c lacks, and is strictly better in one of them. Speed is not compared (hold)."""
    if (q["yarn"], q["bias"]) != (c["yarn"], c["bias"]) or (q["nkvo"] and not c["nkvo"]):
        return False
    if q["ssd_overflow_bytes"] > c["ssd_overflow_bytes"]:     # paging weights from the SSD is a cost q must not add
        return False
    ge = q["ctx"] >= c["ctx"] and q["kv_bits"] >= c["kv_bits"]
    gt = q["ctx"] > c["ctx"] or q["kv_bits"] > c["kv_bits"] or (c["nkvo"] and not q["nkvo"])
    return ge and gt


def plan(options, facts, toggles, budgets, cfg=None, model="model"):
    """The long-context plan: per YaRN toggle state and KV option the largest feasible context, as configurations.

    `options`: the `kv_slopes["options"]` records of stage C (skipped ones are listed, not planned). `facts`: `native_ctx`,
    `extension` (as `yarn_args`). `toggles`: `yarn` = on / off / a list of both. `budgets`: `vram_bytes` (free VRAM),
    `vram_margin_bytes`, `vram_unaccounted_bytes` (flow.unaccounted_vram), `ram_bytes` (rambudget `budget_bytes`; None = not
    limited), `requests` (contexts asked for). `cfg`: yarn_scale_policy/step, ctx_round (tokens, default 1024),
    preset_separator.

    limit = min(VRAM limit, RAM-budget limit, native or orig_ctx x factor), rounded down to ctx_round. YaRN is never on at or
    below native: that state then only gives the plain configuration, so no twin is emitted. Configurations are Pareto-reduced
    with `_dominates` (flow.pareto_merge needs measured speed and cannot be imported here: flow imports this module).
    Returns {"configs", "dropped", "skipped", "infeasible_requests"}. Each config has `name` (`<model><sep>long-<N>k[-yarn]`,
    plus `-<option key>` when two would share a name), `ctx`, `yarn`, `flags` (YaRN flags + the option's args), `option`,
    `limits`, `bound_by`, `ssd_overflow_bytes` (mmapped weights that do not fit the RAM budget and are paged from the SSD;
    such a config sorts after those without), `above_native`, `extrapolated` (beyond the measured `ctx_points`), `notes`, `coverage` (the option's build coverage), `kv_bytes` (KV cache bytes at `ctx`: slopes only,
    not the fixed parts) and `kld_cost` / `retrieval_verdict` (None until P1a-T10 / P1a-T09 fill them). `infeasible_requests`
    names each request no configuration holds, with the nearest feasible context (the largest one) and what bounds it."""
    cfg = cfg or {}
    rnd = int(cfg.get("ctx_round") or 1024)
    sep = cfg.get("preset_separator", "@")
    native = int(facts.get("native_ctx") or 0)
    policy = {"yarn_scale_policy": cfg.get("yarn_scale_policy", "ratio"), "yarn_scale_step": cfg.get("yarn_scale_step", 0.5)}
    configs, skipped = [], []
    for st in _states(toggles):
        policy["yarn"] = st
        cap = yarn_args(native + 1, facts, policy)["max_ctx"]    # native, or orig_ctx x factor when allowed and stated
        for o in options:
            key = o.get("key") or kvslope.option_key(o)
            if o.get("skipped"):
                if st == _states(toggles)[0]:
                    skipped.append({"option": key, "reason": o["skipped"]})
                continue
            lim = option_limits(o, budgets)
            ctx = (cap if lim["mem"] is None else min(cap, lim["mem"])) // rnd * rnd
            if ctx <= 0:
                skipped.append({"option": key, "reason": "no context fits (%s)" % lim["binding"], "toggle": st})
                continue
            y = yarn_args(ctx, facts, policy)
            if st == "on" and not y["on"]:
                continue
            ram = budgets.get("ram_bytes")
            hard = (o.get("compute_ram") or 0) + (o.get("fixed_ram") or 0) + (o.get("ram_per_token") or 0) * ctx
            overflow = 0 if ram is None else int(max(0, (o.get("model_ram") or 0) + hard - ram))
            pts = o.get("ctx_points") or []
            notes = ([NKVO_NOTE] if o.get("nkvo") else []) + (["weights paged from SSD: slow"] if overflow else [])
            bound = lim["binding"] if lim["mem"] is not None and lim["mem"] < cap else ("the stated extension" if cap > native else "native context")
            configs.append({"name": None, "ctx": ctx, "yarn": y["on"], "yarn_scale": y["scale"], "bias": bool(o.get("bias")),
                            "nkvo": bool(o.get("nkvo")), "kv": "%s/%s" % (o["k"], o["v"]), "kv_bits": _bits(o), "option": key,
                            "toggle": st, "bound_by": bound, "coverage": o.get("coverage"),
                            "above_native": ctx > native, "ssd_overflow_bytes": overflow, "notes": notes,
                            "extrapolated": bool(pts) and ctx > max(pts), "ctx_points": list(pts),
                            "kv_bytes": int(((o.get("vram_per_token") or 0) + (o.get("ram_per_token") or 0)) * ctx),
                            "flags": list(y["flags"]) + list(o.get("args") or kvslope.option_args(o, "<bias file>")),
                            "limits": {"vram": lim["vram"], "ram": lim["ram"], "cap": cap},
                            "kld_cost": None, "retrieval_verdict": None})
    kept, dropped = [], []
    for c in configs:
        dom = next((q for q in configs if q is not c and _dominates(q, c)), None)
        if dom:
            dropped.append(dict(c, dropped="dominated", by=dom["option"]))
        else:
            kept.append(c)
    kept.sort(key=lambda c: (c["ssd_overflow_bytes"] > 0, c["yarn"], -c["ctx"], c["option"]))
    for c in kept:
        base = "%s%slong-%dk%s" % (model, sep, c["ctx"] // 1024, "-yarn" if c["yarn"] else "")
        same = sum(1 for q in kept if q["yarn"] == c["yarn"] and q["ctx"] // 1024 == c["ctx"] // 1024)
        c["name"] = base if same == 1 else "%s-%s" % (base, c["option"])
    best = max(configs, key=lambda c: c["ctx"], default=None)
    infeasible = []
    for r in sorted(set(int(x) for x in (budgets.get("requests") or []))):
        if not any(c["ctx"] >= r for c in configs):
            infeasible.append({"request": r, "nearest_feasible": best["ctx"] if best else None,
                               "nearest_option": best["option"] if best else None,
                               "bound_by": best["bound_by"] if best else "no option fits",
                               "reason": "no option holds %d tokens" % r})
    return {"configs": kept, "dropped": dropped, "skipped": skipped, "infeasible_requests": infeasible}
