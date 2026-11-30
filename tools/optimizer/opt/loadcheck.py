"""Load check: does every local model load and answer, does each of its drafters attach and accept drafts, does each
of its vision projectors load and answer an image prompt. Works or not, with the error text; no speed tuning.

Per model, at the context floor (config min_ctx), one llama-server per check, one short request:
  target   the model alone: a sane reply (prompts/load_check.json: the reply must contain the expected text)
  drafter  every drafter the build supports for it (MTP layers in the file, MTP-only sidecars, drafter files):
           at least one draft accepted
  mmproj   every projector file next to it: an image prompt answered
Placement, first that works:
  1. planned: the model's tuned point (ubatch, KV type, switches) on the GPU without refit, when it was tuned;
  2. fit: llama.cpp's own --fit at the same context (it counts the draft model, the MTP context and the projector,
     and keeps layers on the CPU to make room);
  3. for a projector only: the projector on the CPU (--no-mmproj-offload), with llama.cpp's fit.
Every request goes to the measurement store (as llama-server runs); the verdicts go to <work>/load_check.json.
"""
import json
import os
import re

from . import capabilities, config, features, probe, quiet, runtune
from .common import TOOL_DIR, log, now_iso, read_json, write_json


def load_prompts(cfg):
    p = cfg.get("load_check_prompts") or os.path.join(TOOL_DIR, "prompts", "load_check.json")
    with open(p) as f:
        return json.load(f), p


def _offload(logp):
    """'<n>/<total>' layers on the GPU, from the server log (llama.cpp's load_tensors line), or None."""
    try:
        txt = open(logp, errors="replace").read()
    except OSError:
        return None
    m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", txt)
    return "%s/%s" % m[0] if m else None


# the most specific cause first: an allocation failure, an assertion, a loader error, then any error line
CAUSES = [r"out of memory|failed to allocate", r"GGML_ASSERT|assert", r"error loading model|check_tensor|not found|wrong number of tensors",
          r"\bE\b.*(error|failed)|error|failed"]


def _cause(log_tail):
    lines = [ln.strip() for ln in log_tail.strip().splitlines() if ln.strip()]
    for pat in CAUSES:
        hit = next((ln for ln in lines if re.search(pat, ln, re.I)), None)
        if hit:
            return hit[-300:]
    return lines[-1][-300:] if lines else ""


def _placement_matters(r):
    """Another placement can help only when memory ran out or the server died while serving; a loader error repeats."""
    from .flow import _oom
    return _oom(r) or (r.get("failure") in ("oom", "server exited"))


def _verdict(check, r, pr, expect=None):
    res = (r.get("results") or [{}])[0] if r.get("results") else {}
    text = (res.get("reasoning") or "") + (res.get("content") or "")
    if r.get("failure") and not res.get("predicted_n"):
        return False, "%s: %s" % (r.get("failure"), _cause(r.get("log_tail") or ""))
    if res.get("error"):
        return False, "request failed: %s" % str(res["error"])[:300]
    if not text.strip():
        return False, "empty reply"
    if check == "target" and expect and expect not in text:
        return False, "reply does not contain %r: %r" % (expect, text[-200:])
    if check == "drafter":
        if not res.get("draft_n"):
            return False, "no drafts were made (draft_n 0)"
        if not res.get("draft_accepted"):
            return False, "no draft accepted (%s drafted)" % res.get("draft_n")
    return True, None


def check_model(s, t, bin_dir, caps, prof, lp, out_dir):
    from .flow import chat_template, model_extras, point_args, point_holding, spec_default_nmax
    f = t["facts"]
    proj, drafters = model_extras(t["path"], f)
    feats = features.detect_all({"caps": caps, "facts": f, "projectors": proj, "drafters": drafters,
                                 "chat_template_text": chat_template(t["path"]), "extension": t.get("extension")})
    th, _ = probe.threads_rule(prof)
    ctx = config.min_ctx(s.cfg, t["name"])
    rec = read_json((s.state.get("runtune") or {}).get(t["name"], "")) or read_json(os.path.join(s.work, "runtune", t["name"], "runtune.json")) or {}
    planned = None
    if (rec.get("stages") or {}).get("C"):
        pt, c = point_holding(rec, ctx)
        if c >= ctx:
            ngl = (rec.get("placement") or {}).get("args") or ["-ngl", "999"]
            sw = ", %s" % pt["env"] if pt.get("env") else ""
            planned = ([str(x) for x in point_args(ngl, rec.get("threads") or th, pt, ctx)], dict(pt.get("env") or {}),
                       "planned: tuned point ub %s, KV %s%s, all layers on the GPU" % (pt["ub"], pt["kv"], sw))
    kv = planned[0][planned[0].index("-ctk") + 1] if planned else None
    fit = (["-fa", "on", "-t", str(th), "-c", str(ctx), "-np", "1", "--no-webui", "--fit", "on"] + (["-ctk", kv, "-ctv", kv] if kv else []),
           dict(planned[1]) if planned else {}, "fit: llama.cpp's own --fit at %d tokens (layers may stay on the CPU)" % ctx)
    port = s.cfg.get("server_port", 18089)
    nmax = spec_default_nmax(bin_dir)
    tp, dp, ip = lp["text"], lp["draft"], lp["image"]
    img = runtune.tiny_png()
    checks = [("target", os.path.basename(t["path"]), [], [{"id": "text", "messages": tp["messages"], "n_predict": tp["n_predict"]}], [planned, fit])]
    for d in (feats.get("drafting") or {}).get("drafters", []):
        extra = ["--spec-type", d["kind"], "--spec-draft-n-max", str(nmax)]
        if d.get("model"):
            extra += ["-md", d["model"], "-ngld", "999"]
        checks.append(("drafter", "%s %s" % (d["kind"], os.path.basename(d.get("model") or "") or "(in the model file)"), extra,
                       [{"id": "draft", "messages": dp["messages"], "n_predict": dp["n_predict"]}], [planned, fit]))
    # drafter files the build cannot use are reported too (not silently skipped)
    known = {d.get("model") for d in (feats.get("drafting") or {}).get("drafters", [])}
    for d in drafters:
        if d["path"] not in known:
            checks.append(("drafter", "%s (arch %s)" % (os.path.basename(d["path"]), d.get("arch")), None, None, None))
    for pj in proj:
        cpu = (fit[0] + ["--no-mmproj-offload"], fit[1], "fit, projector on the CPU")
        checks.append(("mmproj", os.path.basename(pj["path"]), ["--mmproj", pj["path"]],
                       [{"id": "image", "n_predict": ip["n_predict"], "messages": [{"role": "user", "content": [
                           {"type": "text", "text": ip["text"]}, {"type": "image_url", "image_url": {"url": img}}]}]}],
                       [planned, fit, cpu]))
    res = []
    for check, what, extra, prompts, placements in checks:
        if extra is None:
            res.append({"check": check, "what": what, "ok": False, "attempts": [],
                        "error": "no spec type in this build for this drafter's architecture (llama-server --help lists %s)" % ", ".join(caps.get("spec_types") or [])})
            log("load-check %s %s %s: not supported by this build" % (t["name"], check, what))
            continue
        attempts = []
        ok = False
        for i, pl in enumerate(p for p in placements if p):
            args, env, how = pl
            tag = "%s_%s_%d" % (check, re.sub(r"[^A-Za-z0-9]+", "_", what)[:40], i)
            logp = os.path.join(out_dir, "%s_%s.log" % (t["name"], tag))
            quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
            r = runtune.server_run(bin_dir, t["path"], list(args) + list(extra), env, prompts, port, logp, prompts[0]["n_predict"],
                                   reuse=False)
            ok, err = _verdict(check, r, prompts[0], tp.get("expect"))
            x = (r.get("results") or [{}])[0] if r.get("results") else {}
            attempts.append({"placement": how, "ok": ok, "error": err, "gpu_layers": _offload(logp), "log": logp,
                             "reply": ((x.get("content") or "") or (x.get("reasoning") or ""))[-240:] or None,
                             "draft_n": x.get("draft_n"), "draft_accepted": x.get("draft_accepted"), "store_ids": r.get("store_ids")})
            log("load-check %s %s %s [%s]: %s" % (t["name"], check, what, how.split(":")[0], "ok" if ok else err))
            if ok or (r.get("failure") and not _placement_matters(r)):
                break
        res.append({"check": check, "what": what, "ok": ok, "attempts": attempts,
                    "placement": next((a["placement"] for a in attempts if a["ok"]), None),
                    "error": None if ok else (attempts[-1]["error"] if attempts else "no placement to try")})
    return {"path": t["path"], "ctx": ctx, "checks": res, "ok": all(c["ok"] for c in res)}


def step_check_load(s, targets):
    from . import store
    from .flow import chosen_bin
    bin_dir = s.cfg.get("check_bin_dir") or chosen_bin(s)
    caps = capabilities.server_caps(bin_dir)
    prof = s.profile() or {}
    lp, lpath = load_prompts(s.cfg)
    out_dir = os.path.join(s.work, "load_check")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(s.work, "load_check.json")
    out = read_json(p) or {"models": {}}
    out.update({"at": now_iso(), "bin_dir": bin_dir, "prompts": lpath})
    for t in targets:
        r = check_model(s, t, bin_dir, caps, prof, lp, out_dir)
        out["models"][t["name"]] = dict(r, at=now_iso(), bin_dir=bin_dir)
        for c in r["checks"]:
            wl = {"tool": "llama-server", "test": "load-check", "check": c["check"], "what": c["what"], "ctx": r["ctx"]}
            store.event(None, bin_dir, t["path"], [], {}, wl, {"placement": c.get("placement"), "attempts": c["attempts"]},
                        ok=c["ok"], failure=c.get("error"), log_path=(c["attempts"][-1]["log"] if c["attempts"] else None))
        write_json(p, out)
    s.state["load_check"] = p
    s.save()
    lines = ["| Model | Check | What | Result | Placement / error |", "|---|---|---|---|---|"]
    for name, m in out["models"].items():
        for c in m["checks"]:
            how = c.get("placement") if c["ok"] else c.get("error")
            lines.append("| %s | %s | %s | %s | %s |" % (name, c["check"], c["what"], "ok" if c["ok"] else "FAIL", how))
    print("\n".join(lines))
    return out
