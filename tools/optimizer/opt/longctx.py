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
