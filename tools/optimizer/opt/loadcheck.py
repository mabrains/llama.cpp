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
A mixture-of-experts model (read from its GGUF) gets these fallbacks after the fit rungs and before the CPU-only one:
  --cpu-moe (experts on the CPU, the rest on the GPU, --fit off); --cpu-moe --no-op-offload. The first of these that
  loads is then refined: --n-cpu-moe N with the same flags, N bisected below the layer count (the known success), the
  fewest CPU layers that load, at most ceil(log2(layers))+1 extra loads; if neither loads there is no bisection.
  A drafter file goes through the same rungs with the drafter on the GPU, then --cpu-moe with it on the CPU.
Every request goes to the measurement store (as llama-server runs); the verdicts go to <work>/load_check.json.
"""
import json
import os
import re

from . import capabilities, config, features, probe, quiet, runtune
from .common import MIB, TOOL_DIR, log, now_iso, read_json, write_json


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


DEVICE_RE = r"(?:CUDA\d+|CUDA_Host|CPU_Mapped|CPU_REPACK|CPU|Vulkan\d+|Vulkan_Host|SYCL\d+|SYCL_Host|OpenCL\d*|OPENVINO\d*|RPC\S*|Metal\w*|ROCm\d+|HIP\d+|MTL\d+)"
BUFFER_RE = re.compile(r"(?:^|[\s:])(" + DEVICE_RE + r")\s+([A-Za-z_]+(?: [A-Za-z_]+)*?) buffer size\s*=\s*([\d.]+) MiB")


def parse_buffers(text):
    """[(device, kind, MiB)] from llama.cpp's '<DEV> <kind> buffer size = X MiB' lines (model, KV, RS, compute, output)."""
    return [(m.group(1), m.group(2), float(m.group(3))) for m in BUFFER_RE.finditer(text or "")]


def _buffers(logp):
    try:
        return parse_buffers(open(logp, errors="replace").read())
    except OSError:
        return []


def bisect_ncmoe(n_layers, loads, known=None):
    """Fewest CPU expert layers N in [1, n_layers] for which loads(N) is true, assuming more CPU layers never hurt.
    `known` is an N already known to load (--cpu-moe is N = n_layers): it is not probed again. Returns (N or None,
    probes in order); at most ceil(log2(n_layers)) + 1 probes (each N is probed once)."""
    seen = {} if known is None else {known: True}

    def probe(n):
        if n not in seen:
            seen[n] = bool(loads(n))
        return seen[n]
    lo, hi, best = 1, max(1, int(n_layers)), known
    while lo < hi:
        mid = (lo + hi) // 2
        if probe(mid):
            hi, best = mid, mid
        else:
            lo = mid + 1
    if best != lo and probe(lo):
        best = lo
    return best, [n for n in seen if n != known]


def moe_places(base, env, post=(), label="", n_layers=0, with_bisect=True):
    """The MoE placement rungs on top of the fit arguments `base`: experts on the CPU with --fit off, the same without
    op offload. Their 5th element {"seed": layers} makes check_model bisect --n-cpu-moe N below `layers` after the first
    of them that loads (with that rung's flags)."""
    off = list(base)
    if "--fit" in off:
        off[off.index("--fit") + 1] = "off"
    off += ["-ngl", "999"]
    seed = {"seed": int(n_layers)} if with_bisect and n_layers > 1 else {}
    return [(off + ["--cpu-moe"], env, "experts on the CPU (--cpu-moe, --fit off)%s" % label, list(post), seed),
            (off + ["--cpu-moe", "--no-op-offload"], env, "experts on the CPU, no op offload (--cpu-moe --no-op-offload)%s" % label, list(post), seed)]


def _placement_matters(r):
    """Another placement can help only when memory ran out or the server died while serving; a loader error repeats."""
    from .flow import _oom
    return _oom(r) or (r.get("failure") in ("oom", "server exited"))


ACC_RE = re.compile(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)")


def _acceptance(logp, prompts):
    """Per request, in order: llama-server's own line 'draft acceptance = r (a accepted / g generated), mean len = L',
    where mean len = 1 + accepted tokens per verification step (the acceptance length)."""
    try:
        txt = open(logp, errors="replace").read()
    except OSError:
        return []
    out = []
    for p, m in zip(prompts, ACC_RE.finditer(txt)):
        out.append({"id": p["id"], "acceptance_rate": float(m.group(1)), "accepted": int(m.group(2)), "generated": int(m.group(3)),
                    "mean_len": float(m.group(4))})
    return out


def _verdict(check, r, pr, expect=None):
    """(ok, note): ok answers the check's question; for a drafter that is "drafts were made and accepted", and a later
    request that failed (e.g. out of memory at the edge of VRAM) is kept as a note instead of hiding the answer."""
    res = (r.get("results") or [{}])[0] if r.get("results") else {}
    if check == "drafter" and r.get("results"):
        # every prompt of the drafting set: drafts made and at least one accepted in total
        rs = r["results"]
        bad = [x for x in rs if x.get("error")]
        res = dict(res, draft_n=sum(x.get("draft_n") or 0 for x in rs), draft_accepted=sum(x.get("draft_accepted") or 0 for x in rs),
                   error=None if any(x.get("draft_accepted") for x in rs) else next((x.get("error") for x in bad), None),
                   predicted_n=sum(x.get("predicted_n") or 0 for x in rs),
                   note="%d of %d requests failed: %s" % (len(bad), len(rs), str(bad[0]["error"])[:200]) if bad else None)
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
        return True, res.get("note")
    return True, None


def fit_target_default(bin_dir):
    """llama-server's default --fit margin per device (MiB), from its --help; None when not found."""
    from .common import run
    rc, out, err = run([os.path.join(bin_dir, "llama-server"), "--help"], timeout=60)
    m = re.search(r"--fit-target[^\n]*\n(?:[^\n]*\n){0,3}?[^\n]*default:\s*(\d+)", (out or "") + (err or ""))
    return int(m.group(1)) if m else None


def draft_len(d, build_default):
    """n-max for a drafter: the block size its GGUF declares (<arch>.block_size, block drafters such as DFlash), else
    the build's default."""
    if d.get("model"):
        try:
            from . import gguf
            kv = gguf.read_local(d["model"])["kv"]
            bs = kv.get("%s.block_size" % kv.get("general.architecture"))
            if bs:
                return int(bs), "the drafter's block_size"
        except (OSError, ValueError):
            pass
    return int(build_default), "the build's default"


# llama-server options that give a model tools or reach out of the machine: never passed by this project
REFUSED_RUN_ARGS = ("--tools", "--ui-mcp-proxy", "--agent", "--connect")


def refused_run_arg(arg):
    """The reason a --run-arg value must not be passed to llama-server, or None."""
    name = str(arg).split("=", 1)[0].strip().lower()
    if name in REFUSED_RUN_ARGS or "mcp" in name:
        return "%s is refused: tools, agent, MCP and connect options are never passed to llama-server" % name
    return None


def check_model(s, t, bin_dir, caps, prof, lp, out_dir, run_env=None, run_args=None):
    from .flow import chat_template, model_extras, point_args, point_holding, spec_default_nmax
    f = t["facts"]
    proj, drafters = model_extras(t["path"], f)
    feats = features.detect_all({"caps": caps, "facts": f, "projectors": proj, "drafters": drafters,
                                 "chat_template_text": chat_template(t["path"]), "extension": t.get("extension"), "cfg": s.cfg})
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
    # verbosity 4 (trace) makes the server log llama.cpp's "offloaded N/M layers to GPU" line, read back as gpu_layers
    fit = (["-fa", "on", "-t", str(th), "-c", str(ctx), "-np", "1", "--no-webui", "--fit", "on", "-lv", "4"] + (["-ctk", kv, "-ctv", kv] if kv else []),
           dict(planned[1]) if planned else {}, "fit: llama.cpp's own --fit at %d tokens (layers may stay on the CPU)" % ctx)
    port = s.cfg.get("server_port", 18089)
    nmax = spec_default_nmax(bin_dir)
    tp, dp, ip = lp["text"], lp["draft"], lp["image"]
    img = runtune.tiny_png()
    # the compute buffer grows with the ubatch: the last resort is llama.cpp's fit at the smallest ubatch the tool tries
    ub_low = str(s.cfg.get("ub_lowest") or 64)
    fit_low = (fit[0] + ["-ub", ub_low], fit[1], "fit at ubatch %s (the smallest of the ladder)" % ub_low)
    # works-or-not last resort: nothing offloaded to the GPU (the drafter follows --device)
    cpu_all = (fit_low[0], fit[1], "everything on the CPU (no GPU offload)", ["-dev", "none"])
    from .modelinfo import is_moe
    moe = is_moe(f)
    n_lay = int(f.get("n_main") or f.get("n_layer") or 0)
    checks = [("target", os.path.basename(t["path"]), [], [{"id": "text", "messages": tp["messages"], "n_predict": tp["n_predict"]}],
               [planned, fit, fit_low] + (moe_places(fit[0], fit[1], n_layers=n_lay) if moe else []) + [cpu_all])]
    dprompts = [{"id": q["id"], "messages": q["messages"], "n_predict": dp["n_predict"]} for q in dp["prompts"]]
    fit_default = fit_target_default(bin_dir)
    for d in (feats.get("drafting") or {}).get("drafters", []):
        n, n_src = draft_len(d, nmax)
        extra = ["--spec-type", d["kind"], "--spec-draft-n-max", str(n)]
        places = [planned, fit, fit_low]
        if d.get("model"):
            extra += ["-md", d["model"], "-ngld", "999"]
            # llama.cpp's fit may not count all of a drafter's memory: its file size added to the fit margin, then
            # the drafter on the CPU (arguments after the drafter's own, so they take precedence)
            mib = os.path.getsize(d["model"]) // MIB
            if fit_default is not None:
                places.append((fit[0] + ["-fitt", str(fit_default + mib)], fit[1],
                               "fit with the drafter's %d MiB added to the %d MiB margin" % (mib, fit_default)))
            places.append((fit[0], fit[1], "fit, drafter on the CPU", ["-ngld", "0"]))
            places.append((fit_low[0], fit[1], "fit at ubatch %s, drafter on the CPU" % ub_low, ["-ngld", "0"]))
        if moe:
            if d.get("model"):
                places += moe_places(fit[0], fit[1], label=", drafter on the GPU", n_layers=n_lay)
                places += moe_places(fit[0], fit[1], ["-ngld", "0"], ", drafter on the CPU", n_lay, with_bisect=False)
            else:
                places += moe_places(fit[0], fit[1], n_layers=n_lay)
        places.append(cpu_all)
        checks.append(("drafter", "%s %s (n-max %d: %s)" % (d["kind"], os.path.basename(d.get("model") or "") or "(in the model file)", n, n_src),
                       extra, dprompts, places))
    # drafter files the build cannot use are reported too (not silently skipped)
    known = {d.get("model") for d in (feats.get("drafting") or {}).get("drafters", [])}
    for d in drafters:
        if d["path"] not in known:
            checks.append(("drafter", "%s (arch %s)" % (os.path.basename(d["path"]), d.get("arch")), None, None, None))
    for pj in proj:
        cpu = (fit[0] + ["--no-mmproj-offload"], fit[1], "fit, projector on the CPU")
        cpu_low = (fit_low[0] + ["--no-mmproj-offload"], fit[1], "fit at ubatch %s, projector on the CPU" % ub_low)
        checks.append(("mmproj", os.path.basename(pj["path"]), ["--mmproj", pj["path"]],
                       [{"id": "image", "n_predict": ip["n_predict"], "messages": [{"role": "user", "content": [
                           {"type": "text", "text": ip["text"]}, {"type": "image_url", "image_url": {"url": img}}]}]}],
                       [planned, fit, cpu, fit_low, cpu_low, (cpu_low[0],) + cpu_all[1:]]))
    res = []
    prefix = "".join("%s%s_" % (k.lower(), v) for k, v in sorted((run_env or {}).items()))
    for check, what, extra, prompts, placements in checks:
        if extra is None:
            res.append({"check": check, "what": what, "ok": False, "attempts": [],
                        "error": "no spec type in this build for this drafter's architecture (llama-server --help lists %s)" % ", ".join(caps.get("spec_types") or [])})
            log("load-check %s %s %s: not supported by this build" % (t["name"], check, what))
            continue
        attempts = []
        ok = False
        count = [0]
        bisect_cut = None

        def attempt(args, env, how, post, n_cpu_moe=None):
            tag = "%s%s_%s_%d" % (prefix, check, re.sub(r"[^A-Za-z0-9]+", "_", what)[:40], count[0])
            count[0] += 1
            logp = os.path.join(out_dir, "%s_%s.log" % (t["name"], tag))
            quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
            # log level 4 (trace): llama.cpp's "offloaded N/M layers" and the loaders' INFO lines go to the log
            lv = [] if "-lv" in args else ["-lv", "4"]
            full = list(args) + list(extra) + post + list(run_args or []) + lv
            # a stored run with the same build, files, arguments and environment is reused (failures included: an
            # out-of-memory placement fails again on the same build); config remeasure runs everything again
            r = runtune.server_run(bin_dir, t["path"], full, dict(env, **(run_env or {})), prompts, port, logp,
                                   prompts[0]["n_predict"], load_sensitive=False)
            if r.get("reused"):
                logp = r.get("log_path") or logp
            ok, err = _verdict(check, r, prompts[0], tp.get("expect"))
            x = (r.get("results") or [{}])[0] if r.get("results") else {}
            acc = _acceptance(logp, prompts) if check == "drafter" else None
            a = {"placement": how, "ok": ok, "error": err, "gpu_layers": _offload(logp), "log": logp, "acceptance": acc,
                 "mean_len": round(sum(q["mean_len"] for q in acc) / len(acc), 2) if acc else None,
                 "reply": ((x.get("content") or "") or (x.get("reasoning") or ""))[-240:] or None,
                 "draft_n": x.get("draft_n"), "draft_accepted": x.get("draft_accepted"), "store_ids": r.get("store_ids"),
                 "flags": [str(v) for v in args + list(extra) + post], "buffers": _buffers(logp)}
            if n_cpu_moe is not None:
                a["n_cpu_moe"] = n_cpu_moe
            attempts.append(a)
            log("load-check %s %s %s [%s]: %s" % (t["name"], check, what, how.split(":")[0], "ok" if ok else err))
            return r, ok

        for pl in (p for p in placements if p):
            args, env, how = pl[:3]
            post = list(pl[3]) if len(pl) > 3 else []
            seed = pl[4].get("seed") if len(pl) > 4 else None
            r, ok = attempt(args, env, how, post, seed)
            if ok and seed:
                # refine: the same flags with --n-cpu-moe N instead of --cpu-moe; N = seed (all layers) is the known success
                nargs = [x for x in args if x != "--cpu-moe"] + ["--n-cpu-moe", "%d"]
                stop = []
                cut = []

                def loads(n):
                    r2, o = attempt([x if x != "%d" else str(n) for x in nargs], env, "%s, N=%d" % (how, n), post, n)
                    if r2.get("failure") and not _placement_matters(r2):
                        stop.append(1)
                        cut.append("N=%d: %s" % (n, attempts[-1]["error"]))
                        attempts[-1]["bisect_cut_short"] = True
                    return o
                bisect_ncmoe(seed, lambda n: False if stop else loads(n), known=seed)
                if cut:
                    # a non-memory failure (a loader error, ...) ends the search: the smallest success so far stands
                    bisect_cut = cut[0]
                break
            if ok or (r.get("failure") and not _placement_matters(r)):
                break
        okay = [a for a in attempts if a["ok"]]
        best_a = min(okay, key=lambda a: a.get("n_cpu_moe") or 10 ** 9) if okay else None
        res.append({"check": check, "what": what, "ok": ok, "attempts": attempts,
                    "placement": best_a["placement"] if best_a else None,
                    "mean_len": best_a.get("mean_len") if best_a else None,
                    "note": best_a.get("error") if best_a else None,
                    "bisect_cut_short": bool(bisect_cut), "bisect_cut_reason": bisect_cut,
                    "error": None if ok else (attempts[-1]["error"] if attempts else "no placement to try")})
    return {"path": t["path"], "ctx": ctx, "checks": res, "ok": all(c["ok"] for c in res)}


def step_check_load(s, targets, env=None, tag=None, run_args=None):
    for a in run_args or []:
        why = refused_run_arg(a)
        if why:
            raise ValueError(why)
    from . import store
    from .flow import chosen_bin
    from .flow import require_bin
    bin_dir = require_bin(s.cfg.get("check_bin_dir") or chosen_bin(s), ("llama-server",))
    caps = capabilities.server_caps(bin_dir)
    prof = s.profile() or {}
    lp, lpath = load_prompts(s.cfg)
    out_dir = os.path.join(s.work, "load_check")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(s.work, "load_check.json")
    out = read_json(p) or {"models": {}}
    out.update({"at": now_iso(), "bin_dir": bin_dir, "prompts": lpath})
    # results are kept per (model, build, extra environment), so checks of several builds or switches sit side by side
    label = tag or os.path.basename(os.path.dirname(os.path.normpath(bin_dir)))
    if env:
        label += "," + ",".join("%s=%s" % kv for kv in sorted(env.items()))
    if run_args:
        label += "," + " ".join(run_args)
    key = "%s@" + label
    for t in targets:
        r = check_model(s, t, bin_dir, caps, prof, lp, out_dir, env, run_args)
        out["models"][key % t["name"]] = dict(r, at=now_iso(), bin_dir=bin_dir, env=env or {})
        for c in r["checks"]:
            wl = {"tool": "llama-server", "test": "load-check", "check": c["check"], "what": c["what"], "ctx": r["ctx"], "extra_env": env or {}, "run_args": list(run_args or [])}
            store.event(None, bin_dir, t["path"], [], env or {}, wl, {"placement": c.get("placement"), "attempts": c["attempts"]},
                        ok=c["ok"], failure=c.get("error"), log_path=(c["attempts"][-1]["log"] if c["attempts"] else None))
        write_json(p, out)
    s.state["load_check"] = p
    s.save()
    lines = ["| Model | Check | What | Result | Placement / error |", "|---|---|---|---|---|"]
    for name, m in out["models"].items():
        if not name.endswith("@" + label):
            continue
        for c in m["checks"]:
            how = c.get("placement") if c["ok"] else c.get("error")
            if c["ok"] and c.get("mean_len"):
                how += "; acceptance length (mean len) %s" % c["mean_len"]
            if c["ok"] and c.get("note"):
                how += "; note: %s" % c["note"]
            lines.append("| %s | %s | %s | %s | %s |" % (name, c["check"], c["what"], "ok" if c["ok"] else "FAIL", how))
    print("\n".join(lines))
    return out
