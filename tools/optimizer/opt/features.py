"""User-facing feature toggles: a table-driven registry.

A toggle is user-facing when it changes what the model can do or how its output is produced, not only how fast it
runs. Each entry declares how it is detected (from the model files, the chat template and the build's own
capabilities), the values it offers, what each value requires from the planner (files, memory, flags, build
coverage), and where it is controlled (startup preset or per request). Everything else (placement, KV and model
quantization, threads, batches, kernel switches) is decided by the installer and never asked.

Adding a toggle = adding one entry with a detect function; the questionnaire and the planner iterate the registry.
"""
import re

PER_REQUEST = "per request"
STARTUP = "startup preset"


def _template(ctx):
    t = ctx.get("chat_template_text") or ""
    return t if isinstance(t, str) else ""


def detect_vision(ctx):
    mm = [f for f in ctx.get("projectors", []) if f.get("modality", "vision") == "vision"]
    if not mm or not ctx["caps"].get("has__mmproj"):
        return None
    return {"values": ["off", "on"], "control": STARTUP,
            "requires": {"on": {"files": [m["path"] for m in mm], "flags": ["--mmproj"],
                                "memory": "projector weights + its compute buffer (measured per placement)",
                                "placement_choices": ["gpu"] + (["cpu"] if ctx["caps"].get("has__no_mmproj_offload") else [])},
                         "off": {}},
            "effect": {"on": "accepts images; costs memory (context) where the projector runs",
                       "off": "text only; frees the projector's memory for context"},
            "evidence": "projector file(s): " + ", ".join(m.get("name", m["path"]) for m in mm)}


def detect_audio(ctx):
    au = [f for f in ctx.get("projectors", []) if f.get("modality") == "audio"]
    if not au:
        return None
    return {"values": ["off", "on"], "control": STARTUP, "requires": {"on": {"files": [a["path"] for a in au]}, "off": {}},
            "effect": {"on": "accepts audio", "off": "no audio"}, "evidence": "audio encoder in projector metadata"}


def detect_drafting(ctx):
    spec = set(ctx["caps"].get("spec_types") or [])
    opts = []
    nextn = (ctx.get("facts") or {}).get("nextn") or 0
    if nextn and "draft-mtp" in spec:
        opts.append({"kind": "draft-mtp", "evidence": "%d nextn (MTP) layer(s) in the model file" % nextn})
    for d in ctx.get("drafters", []):
        if d.get("mtp_sidecar"):
            if "draft-mtp" in spec:
                opts.append({"kind": "draft-mtp", "model": d["path"],
                             "evidence": "MTP-only sidecar %s (%d NextN layer(s), arch %s)" % (d.get("name"), d.get("nextn_layers") or 0, d.get("arch"))})
            continue
        st = "draft-" + (d.get("arch") or "")
        if st in spec:
            opts.append({"kind": st, "model": d["path"], "evidence": "drafter file %s (arch %s)" % (d.get("name"), d.get("arch"))})
        else:
            opts.append({"kind": None, "model": d["path"], "unsupported": True,
                         "evidence": "drafter arch %s has no --spec-type in this build" % d.get("arch")})
    usable = [o for o in opts if o.get("kind")]
    if not usable:
        return {"values": ["off"], "unsupported": opts} if opts else None
    return {"values": ["off", "on"], "control": STARTUP, "drafters": usable,
            "requires": {"on": {"flags": ["--spec-type"] + (["-md"] if any(o.get("model") for o in usable) else []),
                                "memory": "drafter weights and its KV (measured)", "tune": ["n-max"]}, "off": {}},
            "effect": {"on": "faster decode when drafts are accepted; outputs follow the target's sampling, but batched "
                             "verification runs other kernels, so greedy outputs can differ slightly (measured)",
                       "off": "reference output path"}}


def server_request_fields(tree=None):
    """Request fields the server reads that concern reasoning/thinking/template inputs, from the server's own source
    (json_value(body, "...") / body.contains("...")), so the probes follow the build, not a list typed in here."""
    import glob
    import os
    from .common import TREE_DIR
    tree = tree or TREE_DIR
    out = set()
    for f in glob.glob(os.path.join(tree, "tools", "server", "*.cpp")):
        txt = open(f, errors="replace").read()
        for m in re.finditer(r'(?:json_value\(\s*body\s*,|body\.contains\(|body\.at\()\s*"([a-z_]+)"', txt):
            if re.search(r"reason|think|template_kwargs", m.group(1)):
                out.add(m.group(1))
    return sorted(out)


def template_inputs(t):
    """Optional inputs of a Jinja chat template and the string values each takes. An input is a variable tested with
    'is defined' / 'is undefined' or read through '|default(...)'; its values are the literals it (or a variable set
    from it) is compared with or tested for membership in, plus its default."""
    names = set(re.findall(r"(?<![.\w])([a-z_][a-z0-9_]*)\s+is\s+(?:not\s+)?(?:un)?defined", t))
    names |= set(re.findall(r"(?<![.\w])([a-z_][a-z0-9_]*)\s*\|\s*default\(", t))
    names -= {"tools", "messages", "add_generation_prompt", "bos_token", "eos_token", "message", "content", "tool", "loop"}
    values = {}
    for n in names:
        aliases = {n} | set(re.findall(r"set\s+([a-z_][a-z0-9_]*)\s*=\s*%s\b" % re.escape(n), t))
        vals = set(re.findall(r"\b%s\s*\|\s*default\(\s*['\"]([^'\"]{1,24})['\"]" % re.escape(n), t))
        for a in aliases:
            vals |= set(re.findall(r"\b%s\s*(?:==|!=)\s*['\"]([^'\"]{1,24})['\"]" % re.escape(a), t))
            for lst in re.findall(r"\b%s\s+(?:not\s+)?in\s*[\[(]([^\])]{1,200})[\])]" % re.escape(a), t):
                vals |= set(re.findall(r"['\"]([^'\"]{1,24})['\"]", lst))
        if vals:
            values[n] = sorted(vals)
    return sorted(names), values


def detect_reasoning(ctx):
    """Per-request reasoning controls: optional template inputs that look like reasoning switches, plus the request
    fields this server build reads. Probing the server with real requests (opt.flow.reasoning_probe) confirms them."""
    t = _template(ctx)
    if not t:
        return None
    names, values = template_inputs(t)
    cand = [n for n in names if re.search(r"think|reason|effort", n)]
    fields = server_request_fields()
    if not cand and not fields:
        return None
    levels = sorted({v for n in cand for v in values.get(n, [])})
    return {"values": ["per request"], "control": PER_REQUEST, "template_vars": cand, "template_values": {n: values.get(n, []) for n in cand},
            "effort_levels": levels, "server_fields": fields,
            "requires": {"on": {"output_budget": "largest thinking budget the user approves (reserved from context)"}},
            "effect": {"on": "the model writes a reasoning trace before the answer; uses output tokens",
                       "off": "direct answers"},
            "evidence": "template inputs %s; server request fields %s" % (cand or "-", fields or "-")}


def detect_yarn(ctx):
    ext = ctx.get("extension")
    if not ext or not ctx["caps"].get("has__rope_scaling"):
        return None
    from . import config, longctx
    facts = dict(ctx.get("facts") or {}, extension=ext)
    cfg = ctx.get("cfg") or config.DEFAULTS
    policy = {k: cfg.get(k, config.DEFAULTS[k]) for k in ("yarn", "yarn_scale_policy", "yarn_scale_step")}
    # the flags shown are for the requested context, else for the largest one the extension allows
    max_ctx = longctx.yarn_args(0, facts, policy)["max_ctx"]
    req = longctx.yarn_args(ctx.get("ctx") or max_ctx, facts, policy)
    return {"values": ["off", "on"], "control": STARTUP,
            "requires": {"on": {"flags": req["flags"] or ["--rope-scaling", "--rope-scale", "--yarn-orig-ctx"],
                                "context": "above native only: up to orig_ctx x factor (max %s)" % max_ctx,
                                "memory": "KV grows with context"},
                         "off": {}},
            "effect": {"on": "context beyond native; static scaling may change short-text behaviour (unmeasured until P5)",
                       "off": "native context"},
            "evidence": "%s (%s)" % (ext.get("source"), ext.get("kind"))}


def detect_lossy(ctx):
    return None        # P1 offers no lossy speed switch (decision Q5: only after measured quality + user confirmation)


def detect_ssd_tier(ctx):
    return {"values": ["off"], "planned": ["on"], "control": STARTUP, "status": "planned: O_DIRECT SSD tier (later phase), not in tree",
            "requires": {"on": {"build": "switch not yet in tree", "storage": "model on a filesystem where O_DIRECT works"}},
            "effect": {"on": "models larger than RAM at SSD read speed", "off": "today's mmap paging"}}


def detect_kv_spill(ctx):
    return {"values": ["off"], "planned": ["on"], "control": STARTUP, "status": "planned: RAM/SSD KV spill (later phase), not in tree",
            "requires": {"on": {"build": "switch not yet in tree"}}, "effect": {"on": "context beyond VRAM", "off": "KV in VRAM"}}


REGISTRY = [
    {"id": "vision", "detect": detect_vision},
    {"id": "audio", "detect": detect_audio},
    {"id": "drafting", "detect": detect_drafting},
    {"id": "reasoning", "detect": detect_reasoning},
    {"id": "yarn", "detect": detect_yarn},
    {"id": "lossy", "detect": detect_lossy},
    {"id": "ssd_tier", "detect": detect_ssd_tier},
    {"id": "kv_spill", "detect": detect_kv_spill},
]


def detect_all(ctx):
    out = {}
    for e in REGISTRY:
        r = e["detect"](ctx)
        if r is not None:
            out[e["id"]] = r
    return out
