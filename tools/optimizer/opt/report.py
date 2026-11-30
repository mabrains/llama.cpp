"""Render the tool's own outputs (build decisions, configurations, recommendations, request recipes) as markdown.
Every table is produced from the JSON files the steps wrote; nothing here adds numbers of its own."""
import glob
import json
import os
import re

from .common import TREE_DIR, now_iso, read_json


def anthropic_mapping(tree=TREE_DIR):
    """How the Anthropic /v1/messages body maps to the OpenAI-style fields, parsed from the server's source:
    pass-through keys and 'if (body.contains("X")) { ... json_value(<obj>, "W") ... oai_body["Y"] ...}' blocks."""
    out = {"pass_through": [], "maps": []}
    for f in glob.glob(os.path.join(tree, "tools", "server", "server-chat.cpp")):
        txt = open(f, errors="replace").read()
        m = re.search(r"for \(const auto & key : \{([^}]*)\}\)\s*\{\s*if \(body\.contains\(key\)\)", txt)
        if m:
            out["pass_through"] = re.findall(r'"([a-z_]+)"', m.group(1))
        for b in re.finditer(r'if \(body\.contains\("([a-z_]+)"\)\)\s*\{(.*?)\n    \}', txt, re.S):
            outer, body = b.group(1), b.group(2)
            ys = re.findall(r'oai_body\["([a-z_]+)"\]', body)
            ws = [w for w in re.findall(r'json_value\(\s*[a-z_]+\s*,\s*"([a-z_]+)"', body) if w != outer]
            conds = re.findall(r'==\s*"([a-z_]+)"', body)
            if ys:
                out["maps"].append({"anthropic": outer, "subfields": ws, "when": conds, "openai": ys})
    return out


def request_recipes(rec, mapping):
    """Copy-paste request bodies for the per-request controls the probes showed to change this model's output."""
    R = (rec.get("server") or {}).get("R") or {}
    ch = R.get("changes_output") or {}
    model = rec.get("model")
    recipes = []
    for probe, changed in sorted(ch.items()):
        if not changed:
            continue
        m = re.match(r"(chat_template_kwargs\.)?([a-z_]+)=(.*)$", probe)
        if not m:
            continue
        kw, var, val = m.group(1), m.group(2), m.group(3)
        v = {"True": True, "False": False}.get(val, int(val) if val.isdigit() else val)
        fields = set(rec.get("features", {}).get("reasoning", {}).get("server_fields") or [])
        if var in fields:
            oai = {var: v}                       # the server reads this field itself
        elif kw or var in (rec.get("features", {}).get("reasoning", {}).get("template_vars") or []):
            oai = {"chat_template_kwargs": {var: v}}
        else:
            oai = {var: v}
        anth = {}
        for k, x in oai.items():
            if k in mapping.get("pass_through", []):
                anth[k] = x
            for mp in mapping.get("maps", []):
                if k in mp["openai"]:
                    sub = {}
                    if mp["when"]:
                        sub["type"] = mp["when"][0]
                    for w in mp["subfields"]:
                        if w != "type":
                            sub[w] = x
                    anth[mp["anthropic"]] = sub
        recipes.append({"control": probe, "measured": R.get("probes", {}).get(probe),
                        "openai_chat": dict({"model": model, "messages": [{"role": "user", "content": "..."}]}, **oai),
                        "anthropic_messages": dict({"model": model, "max_tokens": 1024, "messages": [{"role": "user", "content": "..."}]}, **anth) if anth else None})
    return recipes


def fmt_table(rows, cols):
    out = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(f(r)) for _, f in cols) + " |")
    return "\n".join(out)


def render(s):
    w = s.work
    lines = ["# llama.cpp optimizer report", "", "Generated %s from the files in the work directory." % now_iso(), ""]
    bo = read_json(os.path.join(w, "build_options.json"))
    if bo:
        opts = bo["options"]
        lines += ["## Build options found in the tree", ""]
        cnt = {}
        for o in opts:
            cnt[o["group"]] = cnt.get(o["group"], 0) + 1
        lines.append("Groups: " + ", ".join("%s %d" % kv for kv in sorted(cnt.items())))
        lines.append("")
        lines.append(fmt_table([o for o in opts if o["group"] in ("coverage", "speed", "size", "unclassified")],
                               [("option", lambda o: o["name"]), ("group", lambda o: o["group"]), ("decided by", lambda o: o["decision"]),
                                ("default", lambda o: o["default"]), ("where", lambda o: o["where"]), ("reason", lambda o: o["reason"])]))
        lines += ["", "Coverage flags (rules): `%s`" % json.dumps(bo["coverage_flags"]), ""]
    bt = read_json(os.path.join(w, "buildtune.json"))
    if bt:
        dec = bt["decision"]
        lines += ["## Build variants measured", "", "Noise (relative, reference measured first and last): `%s`" % json.dumps(dec["noise_rel"]), ""]
        rows = []
        res = bt.get("results") or {}

        def ops_sum(v, m):
            return (((res.get(v) or {}).get("models") or {}).get(m) or {}).get("ops_perf", {}).get("sum_us")
        for vid, d in dec["variants"].items():
            for m, r in d["per_model"].items():
                rows.append({"v": vid, "m": m, "tg": r.get("tg", {}), "pp": r.get("pp", {}), "verdict": d["verdict"],
                             "fail": r.get("ops_new_failures") or r.get("failure") or "",
                             "ops": (ops_sum("base", m), ops_sum(vid if not vid.startswith("base+") else vid, m))})
        # per model: the best variant (only a significant weighted gain counts), and how the model was measured
        per = {}
        for vid, d in dec["variants"].items():
            for m, r in d["per_model"].items():
                if r.get("weighted_gain", 0) > 0 and r["weighted_gain"] > per.get(m, ("base", 0))[1]:
                    per[m] = (vid, r["weighted_gain"])
        kinds = {t["name"]: t.get("kind") for t in bt.get("targets", [])}
        lines.append(fmt_table([{"m": m, "k": kinds.get(m)} for m in sorted(kinds)],
                               [("model", lambda r: r["m"]), ("measured on", lambda r: {"real": "the real file", "phantom": "a phantom (real header, tiled real blocks)"}.get(r["k"], r["k"])),
                                ("best build for this model", lambda r: "%s (weighted gain %+.3f)" % per[r["m"]] if r["m"] in per else "the reference (no variant beats the noise)")]))
        lines.append("")
        lines.append(fmt_table(rows, [("variant", lambda r: r["v"]), ("model", lambda r: r["m"]),
                                      ("pp ref -> variant", lambda r: "%s -> %s (%+.1f%%)" % (r["pp"].get("ref"), r["pp"].get("variant"), 100 * (r["pp"].get("rel") or 0)) if r["pp"] else "-"),
                                      ("tg ref -> variant", lambda r: "%s -> %s (%+.1f%%)" % (r["tg"].get("ref"), r["tg"].get("variant"), 100 * (r["tg"].get("rel") or 0)) if r["tg"] else "-"),
                                      ("graph ops perf, sum of µs/run ref -> variant", lambda r: "%s -> %s" % r["ops"] if all(r["ops"]) else "-"),
                                      ("verdict", lambda r: r["verdict"]), ("new op failures", lambda r: r["fail"] or "-")]))
        lines.append("")
    b = read_json(os.path.join(w, "build.json"))
    if b:
        lines += ["## Output 1: the build", "", "```", b["cmake"], "```", ""]
        for k, r in b["reasons"].items():
            lines.append("- `%s`: %s" % (k, json.dumps(r)[:400]))
        if b.get("conflicts"):
            lines.append("- conflicts: %s" % json.dumps(b["conflicts"]))
        lines.append("")
    cj = read_json(os.path.join(w, "configs.json"))
    if cj:
        lines += ["## Configurations (kept)", "", "Merge thresholds: `%s`" % json.dumps(cj.get("merge")), ""]
        cols = [("preset", lambda c: "%s@%s" % (c["model"], c.get("preset", "(unnamed)"))), ("decode tok/s at ctx", lambda c: c["decode_tps_at_ctx"]),
                ("ctx", lambda c: c["ctx"]), ("ub", lambda c: c["ub"]), ("KV", lambda c: c["kv"]), ("switches", lambda c: c["env"] or "-"),
                ("drafting", lambda c: c["drafting"]), ("vision", lambda c: c["vision"]), ("VRAM peak MiB", lambda c: c["vram_peak_mib"]),
                ("speed", lambda c: c["speed_kind"])]
        lines.append(fmt_table(cj["selected"], cols))
        lines += ["", "## Other options (dominated or merged)", ""]
        lines.append(fmt_table(cj["other"], cols + [("why dropped", lambda c: "%s (by %s)" % (c.get("dropped"), c.get("by", "")))]))
        lines.append("")
    mp = anthropic_mapping()
    for path in sorted((s.state.get("runtune") or {}).values()):
        rec = read_json(path) or {}
        rs = request_recipes(rec, mp)
        if rs:
            lines += ["## Request recipes: %s" % rec.get("model"), ""]
            for r in rs:
                lines.append("- `%s` (measured: %s)" % (r["control"], json.dumps(r["measured"])))
                lines.append("  - OpenAI `/v1/chat/completions`: `%s`" % json.dumps(r["openai_chat"]))
                if r["anthropic_messages"]:
                    lines.append("  - Anthropic `/v1/messages`: `%s`" % json.dumps(r["anthropic_messages"]))
            lines.append("")
    rc = read_json(os.path.join(w, "recommendation.json"))
    if rc:
        lines += ["## Joint recommendations", ""]
        for base, r in rc["bases"].items():
            for pr, x in r["by_priority"].items():
                lines.append("### %s, priority %s" % (base, pr))
                lines.append("```json\n%s\n```" % json.dumps(x, indent=1)[:6000])
    out = os.path.join(w, "report.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    return out
