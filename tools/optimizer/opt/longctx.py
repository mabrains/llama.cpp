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

from . import buildopts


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
