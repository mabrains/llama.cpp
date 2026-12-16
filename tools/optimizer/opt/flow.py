"""Run-configuration tuning across stages, configuration assembly (Pareto + merge), presets, the model-keyed switch
table, the router test and the phantom validation. All numbers come from measurements made by these functions."""
import glob
import os
import re
import statistics
import time

from . import bench, buildopts, capabilities, common, config, features, gguf, kvslope, longctx, memory, modelinfo, phantom, probe, quiet, runtune, tunetable
from .common import MIB, TREE_DIR, log, now_iso, read_json, write_json


# ------------------------------------------------------------------------------------------------ helpers
def chosen_bin(s):
    """The build the run tuning uses: the union build when it exists, else the base variant."""
    b = s.state.get("union_build") or (s.state.get("builds") or {}).get("base") or {}
    return b.get("bin_dir")


class BuildMissing(Exception):
    """The build directory a step needs is gone (or lacks the tools); the message is the user-facing text."""


def require_bin(bin_dir, tools=("llama-fit-params", "llama-bench")):
    """bin_dir when it is a directory holding the tools, else BuildMissing (optimize.py prints it and exits 2)."""
    if not bin_dir or not os.path.isdir(bin_dir) or not all(os.path.exists(os.path.join(bin_dir, x)) for x in tools):
        raise BuildMissing("build dir %s is missing: re-run build-union or pass --bin-dir" % (bin_dir or "(none recorded)"))
    return bin_dir


def tune_bin(s, tools=("llama-fit-params", "llama-bench")):
    """The build tune-run uses: --bin-dir (config check_bin_dir) else the session's, checked."""
    return require_bin(s.cfg.get("check_bin_dir") or chosen_bin(s), tools)


def model_extras(path, facts):
    """Projectors and drafters next to a local model file (same directory or a sibling directory named after it)."""
    d = os.path.dirname(path)
    cands = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".gguf")]
    # one level of subdirectories too (e.g. a publisher's MTP/ folder with an MTP-only sidecar)
    for sub in os.listdir(d):
        sd = os.path.join(d, sub)
        if os.path.isdir(sd):
            cands += [os.path.join(sd, f) for f in os.listdir(sd) if f.endswith(".gguf")]
    parent = os.path.dirname(d)
    if re.search(r"-\d{5}-of-\d{5}\.gguf$", os.path.basename(path)) and os.path.basename(d) in os.path.basename(path):
        # a publisher's split layout: <repo>/<quant>/<name>-<quant>-0000N-of-0000M.gguf, with the projector and the MTP/
        # folder at the repo root; other quants' folders there hold no drafters (same arch, not NextN-only: skipped below)
        cands += [os.path.join(parent, f) for f in os.listdir(parent) if f.endswith(".gguf")]
        for sub in os.listdir(parent):
            sd = os.path.join(parent, sub)
            if sd != d and os.path.isdir(sd):
                cands += [os.path.join(sd, f) for f in os.listdir(sd) if f.endswith(".gguf")]
    # sibling directories named like this one up to its last dash-separated part (e.g. <name>-<quant> and
    # <name>-<drafter>); a drafter must also share the tokenizer (checked below)
    stem = os.path.basename(d).rsplit("-", 1)[0] if "-" in os.path.basename(d) else os.path.basename(d)
    for sib in os.listdir(parent):
        sp = os.path.join(parent, sib)
        if sp != d and os.path.isdir(sp) and (sib.startswith(stem) or os.path.basename(d).startswith(sib)):
            cands += [os.path.join(sp, f) for f in os.listdir(sp) if f.endswith(".gguf")]
    proj, draft = [], []
    seen = set()
    for c in sorted(set(cands)):
        st = os.stat(c)
        ident = (st.st_dev, st.st_ino)            # hard links and duplicates count once
        if os.path.realpath(c) == os.path.realpath(path) or ident in seen:
            continue
        seen.add(ident)
        try:
            h = gguf.read_local(c)
        except (OSError, ValueError, EOFError):
            continue
        a = h["kv"].get("general.architecture")
        if a == "clip":
            kv = h["kv"]
            modality = "audio" if kv.get("clip.has_audio_encoder") and not kv.get("clip.has_vision_encoder") else "vision"
            proj.append({"path": c, "name": os.path.basename(c), "modality": modality, "bytes": h["file_size"],
                         "types": modelinfo.summarize_tensors(h["tensors"], 0)["types"]})
        elif a and a != facts.get("arch"):
            # a drafter shares the target's tokenizer
            if h["kv"].get("tokenizer.ggml.tokens", {}).get("n") == gguf.read_local(path)["kv"].get("tokenizer.ggml.tokens", {}).get("n"):
                draft.append({"path": c, "name": os.path.basename(c), "arch": a, "bytes": h["file_size"]})
        elif a and a == facts.get("arch"):
            # an MTP-only sidecar: the target's architecture, NextN layers declared, and only the NextN blocks present
            # (llama.cpp loads such a file as the MTP draft: --spec-type draft-mtp -md <file>)
            nl = h["kv"].get("%s.nextn_predict_layers" % a) or 0
            bc = h["kv"].get("%s.block_count" % a) or 0
            blks = {int(t[0].split(".")[1]) for t in h["tensors"] if t[0].startswith("blk.") and t[0].split(".")[1].isdigit()}
            if nl and bc and blks and min(blks) >= bc - nl:
                draft.append({"path": c, "name": os.path.basename(c), "arch": a, "bytes": h["file_size"], "mtp_sidecar": True,
                              "nextn_layers": nl})
    proj.sort(key=lambda p: p["bytes"])           # rule: the smallest projector is used; the others are listed
    return proj, draft


def chat_template(path):
    src = gguf.LocalSource(path)
    try:
        h = gguf.read_header(src, keep_template=True)
    finally:
        src.close()
    return h["kv"].get("tokenizer.chat_template") if isinstance(h["kv"].get("tokenizer.chat_template"), str) else ""


def server_placement(ngl):
    """llama-bench placement args -> llama-server args: llama-bench reads -ngl -1 as all layers, llama-server as auto."""
    out = list(ngl)
    for i in range(len(out) - 1):
        if out[i] == "-ngl" and str(out[i + 1]) == "-1":
            out[i + 1] = "all"
    return out


def budget_mib(s, prof):
    gpu = next((g for g in prof.get("gpus", []) if g.get("vendor") == "NVIDIA"), {})
    free = (gpu.get("measured") or {}).get("vram_free_mib_with_context") or 0
    cap = (s.state.get("caps") or {}).get("vram_mib") or free
    b = min(free, cap)
    return int(b - b * (s.cfg.get("vram_margin_frac") or 0))


def spec_default_nmax(bin_dir):
    rc_txt = capabilities._help(bin_dir, "llama-server")
    m = re.search(r"--spec-draft-n-max N\s+number of tokens to draft for speculative decoding \(default:\s*(\d+)", rc_txt)
    return int(m.group(1)) if m else 3


def draft_ladder(cfg, bin_dir):
    """n-max values tried per drafter: config draft_n_max = "auto" (1 .. the build's default + 2), an int N (1 .. N) or
    a list."""
    v = cfg.get("draft_n_max", "auto")
    if isinstance(v, list):
        return [int(x) for x in v]
    if v not in (None, "auto"):
        return list(range(1, int(v) + 1))
    return list(range(1, spec_default_nmax(bin_dir) + 3))


def point_key(p):
    return "ub%s_%s%s" % (p["ub"], p["kv"], "".join("_%s%s" % kv for kv in sorted((p.get("env") or {}).items())))


def drafter_id(d, drafters):
    """A drafter's name in stage-D keys: its kind; when several drafters share a kind (a model's own MTP layer and an
    MTP sidecar file), a drafter file adds its short name."""
    if d.get("model") and sum(1 for x in drafters if x["kind"] == d["kind"]) > 1:
        return "%s@%s" % (d["kind"], short_name(d["model"]))
    return d["kind"]


def drafter_for_key(key, feats):
    """(kind, n-max, drafter) of a stage-D key such as 'draft-mtp:n2' or 'draft-mtp@mtp-x-q4_k:n2'."""
    did, n = key.rsplit(":n", 1)
    ds = (feats.get("drafting") or {}).get("drafters", [])
    return did.split("@")[0], n, next((x for x in ds if drafter_id(x, ds) == did), None)


def drafter_placement(D, key):
    """The placement args a measured drafter ran on when it needed a placement of its own (a split model), else None."""
    return (((D or {}).get(key) or {}).get("placement") or {}).get("args")


def point_args(ngl, th, p, ctx):
    """llama-server arguments of one measured point (ubatch, KV type) at a context, one slot, no refit."""
    return server_placement(ngl) + ["-fa", "on", "-t", th, "-ub", p["ub"], "-b", max(p["ub"], 2048), "-ctk", p["kv"], "-ctv", p["kv"],
                                    "-c", ctx, "-np", 1, "--no-webui", "--fit", "off"]


def held_points(rec):
    """(point, verified context) of every stage-C point, the most room first."""
    held = [(cc["point"], (cc.get("verified") or {}).get("ctx") or 0) for cc in rec["stages"].get("C", []) if cc.get("verified")]
    return sorted(held, key=lambda x: -x[1])


def point_holding(rec, c, pts=None):
    """(point, ctx): the fastest point whose context limit (verified in stage C) holds c; without one, the point with
    the largest verified limit (and c is cut to it); without stage C, the fastest stage-A point. The fastest stage-A
    point alone can run out of VRAM on a long prompt (it did on a 27B model: ub 256, f16 KV held 2,560 tokens)."""
    held = held_points(rec)
    ok = [p_ for p_, v_ in held if v_ >= c and p_.get("tg")]
    if ok:
        return max(ok, key=lambda p: p["tg"]), c
    if held:
        p_, lim = held[0]
        return p_, lim // 256 * 256
    pts = pts or [p for p in rec["stages"].get("A", []) if not p.get("failure") and p.get("tg")]
    return max(pts, key=lambda p: p["tg"]), c


def _oom(r):
    return bench.is_oom_text((r.get("log_tail") or "") + " " + str(r.get("failure") or "")) or r.get("failure") == "oom"


# ------------------------------------------------------------------------------------------------ tune-run
FIT_RETRIES = 3              # re-fits after a split placement ran out of VRAM at every stage-A point
FIT_RETRY_STEP_MIB = 512     # more free VRAM per re-fit


def placement_args(place):
    """llama-fit-params' line -> its placement part (GPU layers, tensor overrides); its context choice is dropped."""
    ngl, i = [], 0
    while i < len(place):
        if place[i] in ("-ngl", "-ot", "-ncmoe"):
            ngl += [place[i], place[i + 1]]
            i += 2
        else:
            i += 1
    return ngl or ["-ngl", "999"]


def is_split(ngl, n_layer):
    """True when the placement keeps weights on the CPU: tensor overrides, CPU experts, or fewer GPU layers than the
    model has (its layers plus the output layer)."""
    if any(a in ("-ot", "-ncmoe") for a in ngl):
        return True
    if "-ngl" in ngl:
        v = str(ngl[ngl.index("-ngl") + 1])
        return v not in ("999", "-1", "all") and bool(n_layer) and int(v) < n_layer + 1
    return False


def unaccounted_vram(s, arch):
    """VRAM llama.cpp does not account for in its fit (lazy cuBLAS workspaces, the CUDA pool), as stage A of this
    machine's run-tuned models measured it (peak minus projection): the same architecture's largest value, else the
    median of each model's largest. Returns (MiB, source)."""
    same, per_model = [], []
    for name, p in sorted((s.state.get("runtune") or {}).items()):
        rec = read_json(p) or {}
        u = [r["unaccounted_mib"] for r in (rec.get("stages") or {}).get("A", [])
             if not r.get("failure") and r.get("unaccounted_mib") is not None]
        if not u:
            continue
        per_model.append(max(u))
        try:
            if arch and gguf.read_local(rec["path"])["kv"].get("general.architecture") == arch:
                same.append((max(u), name))
        except (OSError, ValueError, EOFError, KeyError):
            pass
    if same:
        v, name = max(same)
        return int(v), "measured in stage A of %s (same architecture)" % name
    if per_model:
        return int(statistics.median(per_model)), "median of the largest stage-A values of %d run-tuned models" % len(per_model)
    return 0, "none measured"


def tune_placement(s, bin_dir, path, facts, prof, fit_ctx, margin=None):
    """llama.cpp's own fit at the bench context. A placement that splits the model is fitted again leaving the VRAM
    the fit does not see free: the measured unaccounted VRAM plus the configured margin (as the models step does).
    A placement that keeps the whole model on the GPU stays as fitted: stage A's ubatch ladder handles its memory.
    Returns (placement args, fit record)."""
    place, rec = probe.fitted_placement(bin_dir, path, fit_ctx, 0)
    ngl = placement_args(place)
    rec = dict(rec, margin_mib=0, split=is_split(ngl, facts.get("n_layer")))
    if not rec["split"] and margin is None:
        return ngl, rec
    if margin is None:
        un, src = unaccounted_vram(s, facts.get("arch"))
        gpu = next((g for g in (prof or {}).get("gpus", []) if g.get("vendor") == "NVIDIA"), {})
        free = (gpu.get("measured") or {}).get("vram_free_mib_with_context") or 0
        keep = max(0, int(free - budget_mib(s, prof or {}))) if free else 0
        margin = (un + keep, "unaccounted VRAM %d MiB (%s) + configured margin %d MiB" % (un, src, keep))
    place2, rec2 = probe.fitted_placement(bin_dir, path, fit_ctx, margin[0])
    if not place2:
        return ngl, dict(rec, refit_failed=rec2)
    ngl2 = placement_args(place2)
    return ngl2, dict(rec2, margin_mib=margin[0], margin_source=margin[1], split=is_split(ngl2, facts.get("n_layer")),
                      fit_without_margin=rec.get("fitted"))


def build_fa_caps(bin_dir):
    """The FA K/V pairs a build compiled: {"fa_quants", "cuda", "source"}. FA_QUANTS comes from capabilities.backend_features;
    `cuda` is True when the build has a CUDA backend (the features came from one, or a libggml-cuda library sits next to the
    binaries), so an unreported FA_QUANTS gives coverage 'unknown' instead of 'compiled' (longctx.fa_known)."""
    bf = capabilities.backend_features(bin_dir) or {}
    feats = bf.get("features") or {}
    fa = feats.get("FA_QUANTS") if isinstance(feats, dict) else None
    libs = [x for d in (bin_dir or "", os.path.join(bin_dir or "", "..", "lib")) for x in glob.glob(os.path.join(d, "libggml-cuda*"))]
    return {"fa_quants": fa, "cuda": bf.get("source") not in (None, "none") or bool(libs), "source": bf.get("source")}


def kv_slopes(s, bin_dir, caps, t, f, ngl):
    """Stage C, per KV option: the VRAM and RAM slopes and fixed parts (opt.kvslope) for every longctx.kv_options entry.
    The record keeps `bin_dir` and `base_args` (placement, -fa, -ub), so the planner can project a planned context the same way."""
    fa = build_fa_caps(bin_dir)
    opts = longctx.kv_options({"kv_types": caps.get("kv_types"), "fa_quants": fa["fa_quants"], "cuda": fa["cuda"],
                               "flags": caps.get("flags")}, f, s.cfg)
    ub, ub_src = s.cfg.get("kv_slope_ub"), "config kv_slope_ub"
    if not ub:
        ub, ub_src = probe.bench_default(bin_dir, "-ub"), "the build's default"
    if not ub:
        ub, ub_src = 512, "fallback 512 (llama.cpp's n_ubatch default; the build reported none)"
    base = list(ngl) + ["-fa", "on", "-ub", ub]
    return {"ctx_points": list(s.cfg["slope_ctx_points"]), "base_args": [str(a) for a in base], "bin_dir": bin_dir, "ub_source": ub_src,
            "fa_caps": fa, "options": kvslope.run(bin_dir, t["path"], base, opts, s.work, s.cfg["slope_ctx_points"])}


def _short_reason(why):
    """One line of a skipped option's reason (a failed dry run carries the whole stderr)."""
    why = str(why or "")
    if why.startswith("dry run failed"):
        pats = (r"failed to create llama_context[^\n]*", r"[^\n]*out of memory[^\n]*", r"[^\n]*error[^\n]*")
        m = next((m for m in (re.search(pat, why) for pat in pats) if m), None)
        return "dry run failed: " + (m.group(0).strip() if m else "see the record")[:160]
    return why.split("\n", 1)[0][:200]


def local_record(s, path):
    """The run-tuning record (name, record) of the local file `path`: the session's `runtune` entries first, then every
    `<work>/runtune/<name>/runtune.json`; matched by the file's real path. (None, None) when there is none."""
    want = os.path.realpath(path)
    cands = list((s.state.get("runtune") or {}).items())
    rt = os.path.join(s.work, "runtune")
    if os.path.isdir(rt):
        cands += [(n, os.path.join(rt, n, "runtune.json")) for n in sorted(os.listdir(rt))]
    for name, p in cands:
        rec = read_json(p) or {}
        if rec.get("path") and os.path.realpath(rec["path"]) == want:
            return name, rec
    return None, None


def extension_for(s, name, path, explicit=None):
    """The model's stated YaRN extension and where it comes from: (extension or None, source). Order: `explicit` (a target's or
    a models-step card dict), config `requirements.<name>.extension`, the models step's card of a base that the GGUF's
    `general.base_model.N.repo_url` (or a local variant) names, else None (the planner then reads the GGUF's rope keys)."""
    if explicit:
        return explicit, "card" if explicit.get("kind") in ("card", "config") else "given"
    ext = ((s.cfg.get("requirements") or {}).get(name) or {}).get("extension")
    if ext:
        return ext, "config requirements"
    mj = read_json(s.state.get("models", "")) or {}
    bases = mj.get("bases") or {}
    urls = []
    try:
        kv = gguf.read_local(path)["kv"] if path else {}
        urls = [str(v).split("huggingface.co/", 1)[-1].strip("/") for k, v in kv.items()
                if k.startswith("general.base_model.") and k.endswith(".repo_url")]
    except (OSError, ValueError, EOFError, KeyError):
        pass
    for base, rec in bases.items():
        ex = (rec.get("specs") or {}).get("extension")
        local = any(v.get("local") and path and os.path.realpath(v["local"]) == os.path.realpath(path) for v in rec.get("variants", []))
        if ex and (local or base in urls):
            return ex, "card (models step, %s)" % base
    return None, None


def ram_budget_info(s):
    """The RAM budget's provenance and staleness. Stale = the cgroup's memory.high / memory.max read now (a /sys read) differ from
    the ones recorded when the budget was measured. No budget: `measured` False and the note 'RAM not checked'."""
    rb = s.state.get("ram_budget") or {}
    if not rb.get("budget_bytes"):
        return {"measured": False, "bytes": None, "note": "RAM not checked: no RAM budget measured (run ram-budget on a quiet machine)"}
    then = rb.get("cgroup") or {}
    now = common.cgroup_memory() or {}
    lv = next((x for x in now.get("levels", []) if x.get("cgroup") == then.get("cgroup")), None) or now.get("tightest") or {}
    changed = [k for k in ("high_bytes", "max_bytes") if (then.get(k) if then else None) != lv.get(k)]
    stale = bool(changed) if (then or lv) else False
    return {"measured": True, "bytes": int(rb["budget_bytes"]), "at": rb.get("at"), "limited_by": rb.get("limited_by"),
            "cgroup_at_measure": {k: then.get(k) for k in ("cgroup", "high_bytes", "max_bytes", "limit_bytes")} if then else None,
            "cgroup_now": {k: lv.get(k) for k in ("cgroup", "high_bytes", "max_bytes", "limit_bytes")} if lv else None,
            "stale": stale,
            "note": ("STALE: the cgroup %s differ from when the budget was measured (%s); run ram-budget again" % (
                "/".join(changed), rb.get("at"))) if stale else "cgroup limits unchanged since the measurement"}


def _best(cs):
    """The headline config: one that fits RAM (no SSD overflow) first, then the largest context, then one compiled into the build,
    then more KV bits. A config that pages weights from the SSD is the headline only when none fits RAM."""
    return max(cs, key=lambda c: (not c.get("ssd_overflow_bytes"), c["ctx"], c.get("coverage") == "compiled", c["kv_bits"]), default=None)


def _ub_of(args):
    a = [str(x) for x in args or []]
    for i, x in enumerate(a[:-1]):
        if x in ("-ub", "--ubatch-size"):
            return int(a[i + 1])
    return None


def plan_projector(s, rec, path, project=None):
    """(verify, how) for longctx.plan: one `llama-fit-params --fit-print on` dry projection (memory.project: no weights read)
    of a planned configuration at its context, with the KV-slope runs' build and base arguments (placement, -fa, -ub) plus the
    configuration's flags. verify(option, ctx, flags) -> {ok, vram_bytes (model + context + compute of the GPU device),
    ram_hard_bytes (Host context + compute), model_ram_bytes, error}. (None, why) when it cannot run: config plan_verify off,
    no base arguments, no model file, no llama-fit-params."""
    if not s.cfg.get("plan_verify", True):
        return None, "not verified: config plan_verify is off"
    slopes = (rec or {}).get("kv_slopes") or {}
    base = slopes.get("base_args")
    if not base:
        return None, "not verified: the KV-slope record has no base arguments"
    if not path or not os.path.exists(path):
        return None, "not verified: the model file is not on this machine"
    bin_dir = slopes.get("bin_dir") or s.cfg.get("check_bin_dir") or chosen_bin(s)
    if not bin_dir or not os.path.exists(os.path.join(bin_dir, "llama-fit-params")):
        return None, "not verified: no llama-fit-params in the KV-slope build (%s)" % (bin_dir or "none recorded")
    project = project or memory.project

    def verify(o, ctx, flags):
        p = project(bin_dir, path, [str(a) for a in base] + [str(a) for a in flags] + ["-c", str(ctx)])
        g = memory.gpu_device(p)
        if not p.get("ok") or not g:
            return {"ok": False, "error": _short_reason("dry run failed: " + (p.get("stderr_tail") or "no GPU device in the projection"))}
        d, h = p["devices"][g], p["devices"].get(kvslope.HOST) or {}
        return {"ok": True, "device": g, "vram_bytes": (d["model_mib"] + d["context_mib"] + d["compute_mib"]) * MIB,
                "ram_hard_bytes": ((h.get("context_mib") or 0) + (h.get("compute_mib") or 0)) * MIB,
                "model_ram_bytes": (h.get("model_mib") or 0) * MIB}
    return verify, "dry projection (llama-fit-params) at each kept configuration's planned context, build %s" % bin_dir


def context_plan(s, name, facts, rec, extension=None, prof=None, path=None, project=None):
    """The long-context plan (opt.longctx.plan) of one model from the KV slopes of its run-tuning record (stage C, also the
    dry-only ones), against this machine's budgets: free VRAM, the unaccounted VRAM and the RAM budget when measured. Each kept
    configuration is verified with a dry projection at its planned context (plan_projector; `project` replaces
    memory.project) and carries the slope runs' `base_args` and `ub`, which long-check starts its server with.
    Returns {"model", "dry", "budgets", "extension_source", "configs", "dropped", "skipped" (each with a one-line reason),
    "infeasible_requests", "max_ctx", "max_option", "max_coverage", "max_extrapolated", "max_ctx_compiled", "verification",
    "ram_budget_stale", "ram_budget_warning", "warnings", ...} or {"model", "error"}."""
    slopes = (rec or {}).get("kv_slopes") or {}
    if not slopes.get("options"):
        return {"model": name, "error": "no KV slopes in the run-tuning record%s (run tune-run --stages C --dry-only first)" % (
            "" if rec else " (no record at %s)" % os.path.join(s.work, "runtune", name, "runtune.json"))}
    prof = prof or s.profile() or {}
    gpu = next((g for g in prof.get("gpus", []) if g.get("vendor") == "NVIDIA"), {})
    free = (gpu.get("measured") or {}).get("vram_free_mib_with_context") or 0
    cap = (s.state.get("caps") or {}).get("vram_mib") or free
    vram = int(min(free, cap) * MIB)
    un, un_src = unaccounted_vram(s, facts.get("arch"))
    ri = ram_budget_info(s)
    req = [config.min_ctx(s.cfg, name)]
    bud = {"vram_bytes": vram, "vram_margin_bytes": int(vram * (s.cfg.get("vram_margin_frac") or 0)),
           "vram_unaccounted_bytes": int(un * MIB), "ram_bytes": ri["bytes"], "requests": req}
    ext, ext_src = extension_for(s, name, path or rec.get("path"), extension or facts.get("extension"))
    native = int(facts.get("native_ctx") or 0)
    if ext and native and int(ext.get("orig_ctx") or 0) > native:
        # a card for a different (longer) base: its scale would come out below 1
        ext_src = "refused (%s): card orig_ctx %s exceeds the file's native context %d; no YaRN" % (ext_src, ext.get("orig_ctx"), native)
        ext = None
    fx = dict(facts, extension=ext)
    if not ext and longctx._extension(fx):
        ext_src = "gguf rope keys"
    elif not ext and not ext_src:
        ext_src = "none"
    if ext and ext.get("max_ctx"):
        ext_src = "%s; maximum context %s from %s" % (ext_src or "given", ext["max_ctx"], ext.get("max_ctx_source") or "the extension")
    yarn = ((s.cfg.get("requirements") or {}).get(name) or {}).get("yarn") or s.cfg.get("yarn", "on")
    verify, how = plan_projector(s, rec, path or rec.get("path"), project)
    res = longctx.plan(slopes["options"], fx, {"yarn": ["off", "on"] if yarn not in ("off", False, 0, None) else "off"}, bud,
                       cfg=s.cfg, model=name, verify=verify)
    base = [str(a) for a in slopes.get("base_args") or []]
    for c in res["configs"] + res["dropped"]:
        c["base_args"], c["ub"] = list(base), _ub_of(base)
    skipped = [dict(x, reason=_short_reason(x["reason"])) for x in res["skipped"]]
    allc = res["configs"] + [d for d in res["dropped"] if d.get("dropped") == "dominated"]     # not the ones that do not fit
    best = _best(allc)
    ovf = max(allc, key=lambda c: (c["ctx"], c.get("coverage") == "compiled", -c.get("ssd_overflow_bytes", 0)), default=None)
    comp = _best([c for c in allc if c.get("coverage") == "compiled"])
    stale = bool(ri.get("stale"))
    warns = list(res.get("warnings") or []) + ([ri["note"]] if stale else [])
    return dict(res, model=name, dry=bool(rec.get("kv_slopes_dry")), skipped=skipped, extension=ext, extension_source=ext_src or "none",
                budgets=dict(bud, unaccounted_source=un_src, ram_budget=ri, ram_budget_measured=ri["measured"],
                             vram_profile_at=prof.get("generated_at") or prof.get("at"),
                             ram_checked=ri["measured"]),
                verification=dict(res["verification"], method=how), warnings=warns,
                ram_budget_stale=stale, ram_budget_warning=ri["note"] if stale else None,
                max_extrapolated=bool(best["extrapolated"]) if best else False, max_ctx_points=best["ctx_points"] if best else [],
                max_ctx=best["ctx"] if best else 0, max_option=best["option"] if best else None,
                max_coverage=best["coverage"] if best else None, max_kv_bytes=best["kv_bytes"] if best else 0,
                max_ssd_overflow_bytes=best["ssd_overflow_bytes"] if best else 0,
                max_ctx_with_overflow=ovf["ctx"] if ovf else 0, max_option_with_overflow=ovf["option"] if ovf else None,
                max_overflow_bytes_with_overflow=ovf["ssd_overflow_bytes"] if ovf else 0,
                max_kv_bytes_with_overflow=ovf["kv_bytes"] if ovf else 0,
                max_ctx_compiled=comp["ctx"] if comp else 0, max_option_compiled=comp["option"] if comp else None,
                max_kv_bytes_compiled=comp["kv_bytes"] if comp else 0,
                max_ssd_overflow_bytes_compiled=comp["ssd_overflow_bytes"] if comp else 0)


def step_context_plan(s, targets, out_path):
    """recommend --dry: the context plan of every target that has KV slopes in a run-tuning record of its file; no model is
    loaded. Writes `out_path` with the top-level max_planned_ctx, kv_bytes_at_max_planned_ctx and ram_budget_bytes."""
    if not targets:
        raise SystemExit("recommend --dry: no targets (pass --target name=path, or run the models step first)")
    prof = s.profile() or {}
    models = {}
    for t in targets:
        _, rec = local_record(s, t["path"])
        if rec is None:
            rec = read_json(os.path.join(s.work, "runtune", t["name"], "runtune.json"))
        p = context_plan(s, t["name"], t["facts"], rec, t.get("extension"), prof, t["path"])
        models[t["name"]] = p
        if p.get("error"):
            log("context plan %s: %s" % (t["name"], p["error"]))
        else:
            log("context plan %s: %d configurations, largest %d tokens (%s, %s), %d options out; extension from %s" % (
                t["name"], len(p["configs"]), p["max_ctx"], p["max_option"], p["max_coverage"],
                len({x["option"] for x in p["skipped"]}), p["extension_source"]))
    ok = {n: p for n, p in models.items() if p.get("max_ctx")}
    best = max(ok.items(), key=lambda kv: (not kv[1]["max_ssd_overflow_bytes"], kv[1]["max_ctx"], kv[1]["max_coverage"] == "compiled"),
               default=None)
    comp = max(ok.items(), key=lambda kv: (not kv[1]["max_ssd_overflow_bytes_compiled"], kv[1]["max_ctx_compiled"]), default=None)
    ovf = max(ok.items(), key=lambda kv: kv[1]["max_ctx_with_overflow"], default=None)
    ri = ram_budget_info(s)
    warns = [ri["note"]] if (not ri["measured"] or ri.get("stale")) else []
    warns += ["%s: %s" % (n, w) for n, p in models.items() for w in (p.get("warnings") or []) if w != ri["note"]]
    dry = [n for n, p in models.items() if p.get("dry")]
    out = {"at": now_iso(),
           "kind": "estimated (KV slopes of %s and this machine's budgets; nothing loaded or timed)" % (
               "dry runs" if len(dry) == len([1 for p in models.values() if not p.get("error")]) else "dry and measured runs"),
           "max_planned_ctx": int(best[1]["max_ctx"]) if best else 0,
           "kv_bytes_at_max_planned_ctx": int(best[1]["max_kv_bytes"]) if best else 0,
           "max_planned_model": best[0] if best else None, "max_planned_option": best[1]["max_option"] if best else None,
           "max_planned_coverage": best[1]["max_coverage"] if best else None,
           "max_planned_extrapolated": bool(best[1]["max_extrapolated"]) if best else False,
           "max_planned_ctx_points": best[1]["max_ctx_points"] if best else [],
           "max_planned_ctx_ssd_overflow_bytes": int(best[1]["max_ssd_overflow_bytes"]) if best else 0,
           "max_planned_ctx_note": ("weights paged from SSD: slow (no configuration fits the RAM budget)"
                                    if best and best[1]["max_ssd_overflow_bytes"] else "fits the RAM budget"),
           "max_planned_ctx_with_overflow": int(ovf[1]["max_ctx_with_overflow"]) if ovf else 0,
           "max_planned_model_with_overflow": ovf[0] if ovf else None,
           "max_planned_option_with_overflow": ovf[1]["max_option_with_overflow"] if ovf else None,
           "max_planned_ssd_overflow_bytes_with_overflow": int(ovf[1]["max_overflow_bytes_with_overflow"]) if ovf else 0,
           "max_planned_ctx_compiled": int(comp[1]["max_ctx_compiled"]) if comp else 0,
           "max_planned_model_compiled": comp[0] if comp else None,
           "max_planned_option_compiled": comp[1]["max_option_compiled"] if comp else None,
           "kv_bytes_at_max_planned_ctx_compiled": int(comp[1]["max_kv_bytes_compiled"]) if comp else 0,
           "max_planned_ctx_compiled_ssd_overflow_bytes": int(comp[1]["max_ssd_overflow_bytes_compiled"]) if comp else 0,
           "ram_budget_bytes": int(ri["bytes"] or 0), "ram_budget_at": ri.get("at"), "ram_budget_limited_by": ri.get("limited_by"),
           "ram_budget_stale": bool(ri.get("stale")), "ram_budget_cgroup_at_measure": ri.get("cgroup_at_measure"),
           "ram_budget_cgroup_now": ri.get("cgroup_now"), "warnings": warns, "models": models}
    for w in warns:
        log("context plan WARNING: " + w)
    write_json(out_path, out)
    log("context plan: largest %d tokens (%s, %s); largest on this build without a rebuild %d (%s); written to %s" % (
        out["max_planned_ctx"], out["max_planned_model"], out["max_planned_coverage"], out["max_planned_ctx_compiled"],
        out["max_planned_model_compiled"], out_path))
    return out


def step_tune_run_dry(s, targets, stages=("C",)):
    """tune-run --dry-only: the placement fit and the KV slopes (llama-fit-params projections) per target, no timed run
    and no llama-server or llama-bench. Merges only placement, kv_slopes and kv_slopes_dry into an existing record."""
    if tuple(stages) != ("C",):
        raise ValueError("--dry-only runs the dry part of stage C only: use --stages C (got %s)" % ",".join(stages))
    prof = s.profile()
    bin_dir = tune_bin(s, ("llama-fit-params",))
    caps = capabilities.server_caps(bin_dir)
    out = s.state.setdefault("runtune", {})
    fit_ctx = s.cfg["bench_prompt"] + s.cfg["bench_gen"]
    for t in targets:
        f = t["facts"]
        ngl, fit_rec = tune_placement(s, bin_dir, t["path"], f, prof, fit_ctx)
        slopes = kv_slopes(s, bin_dir, caps, t, f, ngl)
        p = os.path.join(s.work, "runtune", t["name"], "runtune.json")
        rec = read_json(p) or {"name": t["name"], "path": t["path"], "stages": {}}
        rec["placement"] = {"args": ngl, "fit": fit_rec}
        rec["kv_slopes"] = slopes
        rec["kv_slopes_dry"] = True
        write_json(p, rec)
        out[t["name"]] = p
        log("tune-run --dry-only %s: placement %s, %d KV options" % (t["name"], " ".join(ngl), len(slopes["options"])))
        s.save()
    return out


def step_tune_run(s, targets, stages=("A", "S", "C", "D", "V", "R", "K")):
    prof = s.profile()
    bin_dir = tune_bin(s)
    caps = capabilities.server_caps(bin_dir)
    fa = buildopts.fa_head_dims(TREE_DIR)
    out = s.state.setdefault("runtune", {})
    for t in targets:
        f = t["facts"]
        proj, drafters = model_extras(t["path"], f)
        tmpl = chat_template(t["path"])
        feats = features.detect_all({"caps": caps, "facts": f, "projectors": proj, "drafters": drafters, "chat_template_text": tmpl,
                                     "extension": t.get("extension"), "cfg": s.cfg})
        kvs = buildopts.kv_candidates(caps["kv_types"], f, fa, probe.kv_bits)
        th, th_why = probe.threads_rule(prof)
        fit_ctx = s.cfg["bench_prompt"] + s.cfg["bench_gen"]
        old = None if "A" in stages else read_json(os.path.join(s.work, "runtune", t["name"], "runtune.json"))
        if old and (old.get("placement") or {}).get("args"):
            # later stages run on the placement stage A measured
            ngl, fit_rec = old["placement"]["args"], old["placement"].get("fit")
        else:
            ngl, fit_rec = tune_placement(s, bin_dir, t["path"], f, prof, fit_ctx)
        ctx = {"name": t["name"], "path": t["path"], "facts": f, "bin_dir": bin_dir, "profile": prof, "cfg": s.cfg, "ui": s.ui,
               "work": s.work, "budget_mib": budget_mib(s, prof), "ngl": ngl, "threads": th, "kv_types": kvs}
        log("tune-run %s: kv candidates %s, threads %s (%s), placement %s" % (t["name"], kvs, th, th_why, " ".join(ngl)))
        if "A" in stages:
            rec = runtune.tune_model(ctx)
            # a split placement that left too little VRAM free fails every stage-A point at load or at its first cuBLAS
            # call: re-fit with more room, in steps, a bounded number of times
            tries = 0
            while (fit_rec or {}).get("split") and tries < FIT_RETRIES and not any(
                    r.get("tg") and not r.get("failure") for r in rec["stages"].get("A", [])) and all(
                    _oom(r) for r in rec["stages"].get("A", [])):
                tries += 1
                more = (fit_rec.get("margin_mib") or 0) + FIT_RETRY_STEP_MIB
                log("tune-run %s: every stage-A point ran out of VRAM at fit margin %s MiB; re-fit with %d MiB" % (t["name"], fit_rec.get("margin_mib"), more))
                ngl, fit_rec = tune_placement(s, bin_dir, t["path"], f, prof, fit_ctx, margin=(more, "retry %d after out-of-memory" % tries))
                ctx["ngl"] = ngl
                rec = runtune.tune_model(ctx)
        else:
            rec = old or read_json(os.path.join(s.work, "runtune", t["name"], "runtune.json"))
            if (rec.get("threads_choice") or {}).get("chosen"):
                ctx["threads"] = rec["threads_choice"]["chosen"]
            if "C" in stages:
                pts = [r for r in rec["stages"].get("A", []) + rec["stages"].get("S", []) + rec["stages"].get("S2", [])
                       if not r.get("failure") and r.get("tg")]
                rec["stages"]["C"] = runtune.verify_contexts(ctx, rec, pts)
        rec["features"] = feats
        rec["threads_rule"] = th_why
        rec["threads"] = (rec.get("threads_choice") or {}).get("chosen") or th
        rec["placement"] = {"args": ngl, "fit": fit_rec}
        rec["kv_candidates"] = kvs
        rec["budget_mib"] = ctx["budget_mib"]
        if "C" in stages:
            rec["kv_slopes"] = kv_slopes(s, bin_dir, caps, t, f, ngl)
        if t.get("kind") == "phantom":
            # a phantom measures speed and memory only: drafting, vision and reasoning need the real weights
            srv = {"note": "phantom: server stages (drafting, vision, reasoning) unmeasured until download"}
            rec["kind"] = "phantom"
            rec.update({k: t.get(k) for k in ("repo", "quant", "base", "revision")})
        else:
            srv = server_stages(s, t, rec, feats, proj, drafters, bin_dir, th, ngl, stages)
        merged = dict(rec.get("server") or {})
        merged.update(srv)
        rec["server"] = merged
        write_json(os.path.join(s.work, "runtune", t["name"], "runtune.json"), rec)
        out[t["name"]] = os.path.join(s.work, "runtune", t["name"], "runtune.json")
        s.save()
    return out


def _agg(run):
    rs = [r for r in run.get("results", []) if r.get("predicted_tps")]
    if not rs:
        return None
    toks = sum(r["predicted_n"] or 0 for r in rs)
    secs = sum((r["predicted_n"] or 0) / r["predicted_tps"] for r in rs)
    dn = sum(r.get("draft_n") or 0 for r in rs)
    da = sum(r.get("draft_accepted") or 0 for r in rs)
    return {"decode_tps": round(toks / secs, 2) if secs else None, "tokens": toks, "draft_n": dn, "draft_accepted": da,
            "acceptance": round(da / dn, 4) if dn else None,
            "per_prompt": {r["id"]: {"tps": r["predicted_tps"], "acc": (r.get("draft_accepted") or 0) / r["draft_n"] if r.get("draft_n") else None}
                           for r in rs}}


def _generated(r):
    """The whole generated text of a request: thinking trace + answer (a thinking model may spend the whole token
    budget in the trace, so the answer alone can be empty)."""
    return (r.get("reasoning") or "") + (r.get("content") or "")


def server_stages(s, t, rec, feats, proj, drafters, bin_dir, th, ngl, stages):
    """Drafting (D), vision (V) and reasoning (R) through llama-server; G recomputes the drafting agreement from the
    saved outputs (no server run)."""
    out = {}
    if "G" in stages:
        D = dict((rec.get("server") or {}).get("D") or {})
        ref = D.get("no-draft") or {}
        if ref.get("results"):
            a = [_generated(r) for r in ref["results"]]
            for key, v in D.items():
                if key != "no-draft" and v.get("results"):
                    v["agreement"] = runtune.tokens_agreement(bin_dir, t["path"], a, [_generated(r) for r in v["results"]])
            out["D"] = D
    pts = [p for p in rec["stages"].get("A", []) if not p.get("failure") and p.get("tg")]
    if not pts:
        return out
    prompts = runtune.load_prompts(s.cfg)
    longest = max(len(" ".join(m["content"] for m in p["messages"])) for p in prompts)
    # context for the server stages: the context floor, doubled until it holds twice the longest prompt (chars/3 as a
    # token bound) + output
    need = longest // 3 * 2 + max(p.get("n_predict", 128) for p in prompts)
    if "K" in stages and "reasoning" in feats:
        tasks, _ = runtune.load_reasoning_tasks(s.cfg)
        lt = max(len(" ".join(m["content"] for m in q["messages"])) for q in tasks)
        need = max(need, lt // 3 * 2 + int(s.cfg["thinking_probe_max_tokens"]))
    c = config.min_ctx(s.cfg, t["name"])
    while c < need:
        c *= 2
    rec["server_ctx"] = c
    fast, c = point_holding(rec, c, pts)
    rec["server_ctx"] = c
    rec["server_point"] = {"ub": fast["ub"], "kv": fast["kv"], "env": fast.get("env") or {}, "ctx": c}
    base = point_args(ngl, th, fast, c)
    env = dict(fast.get("env") or {})
    port = s.cfg.get("server_port", 18089)
    wd = os.path.join(s.work, "runtune", t["name"])

    def run(tag, extra, env2=None, args=None, env_base=None):
        quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
        r = runtune.server_run(bin_dir, t["path"], (args or base) + list(extra), dict(env if env_base is None else env_base, **(env2 or {})),
                               prompts, port, os.path.join(wd, "server_%s.log" % tag), 192, seed=s.cfg["probe_seed"])
        r["summary"] = _agg(r)
        log("server %s %s: %s" % (t["name"], tag, r["summary"] or r.get("failure")))
        return r

    if "D" in stages and "drafting" in feats and feats["drafting"].get("drafters"):
        D = {"no-draft": dict(run("nodraft", []), point=point_key(fast))}
        ladder = draft_ladder(s.cfg, bin_dir)
        dlist = feats["drafting"]["drafters"]
        # a drafter that does not fit next to the model at the server point is retried at the points with the most
        # room at the same context (stage C), each with its own no-draft reference (config draft_fit_points)
        roomier = [p_ for p_, v_ in held_points(rec) if v_ >= c and point_key(p_) != point_key(fast)]
        fit0 = (rec.get("placement") or {}).get("fit") or {}

        def ladder_at(d, did, pk, pargs, penv, ref, tag_sfx, more=None):
            """The n-max ladder of one drafter at one point and placement. True when its first run did not serve a
            request because it ran out of memory (a load failure repeats for every n-max)."""
            for n in ladder:
                extra = ["--spec-type", d["kind"], "--spec-draft-n-max", n]
                if d.get("model"):
                    extra += ["-md", d["model"], "-ngld", "999"]
                key = "%s:n%d" % (did, n)
                tag = key.replace(":", "_").replace("@", "_") + tag_sfx
                r = dict(run(tag, extra, args=pargs, env_base=penv), point=pk, ref=ref, **(more or {}))
                if key in D and not D[key].get("summary"):
                    was = {"point": D[key].get("point"), "failure": D[key].get("failure"),
                           "placement_margin_mib": (D[key].get("placement") or {}).get("margin_mib")}
                    r["failed_before"] = (D[key].get("failed_before") or []) + [was]
                D[key] = r
                own = D.get(r.get("ref_same_placement") or ref) or {}
                if r.get("summary") and own.get("results"):
                    a = [_generated(x) for x in own["results"]]
                    b = [_generated(x) for x in r["results"]]
                    r["agreement"] = runtune.tokens_agreement(bin_dir, t["path"], a, b)
                if n == ladder[0] and not r.get("summary") and not any(x.get("predicted_tps") for x in r.get("results") or []):
                    r["skipped_n"] = ladder[1:]
                    return _oom(r)
            return False

        for d in dlist:
            did = drafter_id(d, dlist)
            oom_everywhere = False
            for pt in [fast] + roomier[:int(s.cfg.get("draft_fit_points") or 0)]:
                pk = point_key(pt)
                ref = "no-draft" if pt is fast else "no-draft@" + pk
                pargs, penv = point_args(ngl, th, pt, c), dict(pt.get("env") or {})
                if ref not in D:
                    D[ref] = dict(run(ref.replace("@", "_"), [], args=pargs, env_base=penv), point=pk)
                oom_everywhere = ladder_at(d, did, pk, pargs, penv, ref, "" if pt is fast else "_" + pk)
                if not oom_everywhere:
                    break
                log("server %s %s: does not fit at %s (out of memory); trying a point with more room" % (t["name"], did, pk))
            if oom_everywhere and fit0.get("split"):
                # a split model: a roomier KV/ubatch point frees little, moving weights to the CPU frees more. Fit the
                # placement again leaving the drafter's room free too (its file, or one step for a layer inside the
                # model file), in steps. Its speed counts against the no-draft run on the normal placement (the
                # moved weights slow decode); the preset with this drafter carries its placement.
                need = int(os.path.getsize(d["model"]) / 2 ** 20) if d.get("model") and os.path.exists(d["model"]) else FIT_RETRY_STEP_MIB
                fit_ctx = s.cfg["bench_prompt"] + s.cfg["bench_gen"]
                for i in range(FIT_RETRIES):
                    m = (fit0.get("margin_mib") or 0) + need + i * FIT_RETRY_STEP_MIB
                    ngl2, fit2 = tune_placement(s, bin_dir, t["path"], t["facts"], s.profile(), fit_ctx,
                                                margin=(m, "placement margin %s MiB + %d MiB for drafter %s%s" % (
                                                    fit0.get("margin_mib") or 0, need, did, " + %d MiB after out-of-memory" % (i * FIT_RETRY_STEP_MIB) if i else "")))
                    if fit2.get("refit_failed") or ngl2 == ngl:
                        log("server %s %s: no placement with %d MiB free; drafting left unmeasured" % (t["name"], did, m))
                        break
                    pl = {"args": ngl2, "fit": fit2, "margin_mib": m}
                    pk = point_key(fast)
                    own = "no-draft@%s_m%d" % (pk, m)
                    pargs = point_args(ngl2, th, fast, c)
                    log("server %s %s: placement fitted again with %d MiB free for the drafter: %s" % (t["name"], did, m, " ".join(ngl2)))
                    if own not in D:
                        D[own] = dict(run(own.replace("@", "_"), [], args=pargs, env_base=env), point=pk, placement=pl)
                    if not D[own].get("summary"):
                        if _oom(D[own]):
                            continue
                        break
                    if not ladder_at(d, did, pk, pargs, env, "no-draft", "_m%d" % m, more={"placement": pl, "ref_same_placement": own}):
                        break
        out["D"] = D
    if "V" in stages and "vision" in feats:
        V = {}
        img = runtune.tiny_png()
        vprompt = [{"id": "image", "n_predict": 32, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe this image in one sentence."}, {"type": "image_url", "image_url": {"url": img}}]}]}]
        for place in feats["vision"]["requires"]["on"]["placement_choices"]:
            extra = ["--mmproj", proj[0]["path"]] + (["--no-mmproj-offload"] if place == "cpu" else [])
            quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
            r = runtune.server_run(bin_dir, t["path"], base + extra, env, vprompt, port, os.path.join(wd, "server_vision_%s.log" % place), 32)
            V[place] = {"vram_peak_mib": r.get("vram_peak_mib"), "vram_baseline_mib": r.get("vram_baseline_mib"),
                        "failure": r.get("failure"), "image_prompt_tps": (r.get("results") or [{}])[0].get("prompt_tps"),
                        "image_prompt_n": (r.get("results") or [{}])[0].get("prompt_n")}
            log("vision %s %s: %s" % (t["name"], place, V[place]))
        quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
        r = runtune.server_run(bin_dir, t["path"], base, env, [dict(vprompt[0], messages=[{"role": "user", "content": "Describe a sunset in one sentence."}])],
                               port, os.path.join(wd, "server_vision_off.log"), 32)
        V["off"] = {"vram_peak_mib": r.get("vram_peak_mib"), "vram_baseline_mib": r.get("vram_baseline_mib"), "failure": r.get("failure")}
        out["V"] = V
    if "R" in stages and "reasoning" in feats:
        out["R"] = reasoning_probe(s, t, bin_dir, base, env, port, wd, feats["reasoning"])
    if "K" in stages and "reasoning" in feats:
        out["K"] = thinking_reserve(s, t, bin_dir, base, env, port, wd, rec, out, feats)
    return out


def best_drafter(D, feats):
    """The measured drafter with the highest decode speed above its own no-draft reference: (key, server extra args,
    point key) or (None, [], None)."""
    best = None
    for k, r in D.items():
        if k.startswith("no-draft"):
            continue
        tps = (r.get("summary") or {}).get("decode_tps")
        nd = ((D.get(r.get("ref") or "no-draft") or {}).get("summary") or {}).get("decode_tps")
        if tps and nd and tps > nd and (best is None or tps > D[best]["summary"]["decode_tps"]):
            best = k
    if not best:
        return None, [], None
    kind, n, d = drafter_for_key(best, feats)
    extra = ["--spec-type", kind, "--spec-draft-n-max", n]
    if (d or {}).get("model"):
        extra += ["-md", d["model"], "-ngld", "999"]
    return best, extra, D[best].get("point")


def thinking_reserve(s, t, bin_dir, base, env, port, wd, rec, out, feats):
    """Stage K: how long the model thinks on real tasks. A few generic reasoning tasks (prompts/reasoning_tasks.json),
    the server's default sampling (what users get), thinking at the model's default; the longest generation (trace +
    answer) becomes the context reserve for thinking in planning. With a measured drafter the runs use it (faster;
    the acceptance rule keeps the target's sampling), at the point where it was measured to fit. A task that hits the
    token cap runs again with the cap doubled (config thinking_probe_doublings), at a point that holds the longer
    context. Trace lengths are token counts: they do not depend on the machine load, so stored runs are reused under
    any load."""
    tasks, tasks_path = runtune.load_reasoning_tasks(s.cfg)
    cap = int(s.cfg["thinking_probe_max_tokens"])
    D = out.get("D") or (rec.get("server") or {}).get("D") or {}
    best, extra, bpk = best_drafter(D, feats)
    ngl, th = (rec.get("placement") or {}).get("args") or ["-ngl", "999"], rec.get("threads")
    dngl = drafter_placement(D, best) or ngl
    lt = max(len(" ".join(m["content"] for m in q["messages"])) for q in tasks) // 3 * 2

    def point_for(ctx, pk=None):
        if pk:
            for p_, v_ in held_points(rec):
                if point_key(p_) == pk and v_ >= ctx:
                    return point_args(dngl, th, p_, ctx), dict(p_.get("env") or {})
        if ctx <= (rec.get("server_ctx") or 0):
            return list(base), dict(env)
        p_, c_ = point_holding(rec, ctx)
        return point_args(ngl, th, p_, c_), dict(p_.get("env") or {})

    def go(qs, ncap, tag):
        ctx = config.min_ctx(s.cfg, t["name"])
        while ctx < lt + ncap:
            ctx *= 2
        used = best
        for ex in ([extra, []] if extra else [[]]):
            args, penv = point_for(ctx, bpk if ex else None)
            quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
            r = runtune.server_run(bin_dir, t["path"], args + ex, penv, [dict(q, n_predict=ncap) for q in qs], port,
                                   os.path.join(wd, "server_thinking%s.log" % tag), ncap, timeout=s.cfg["probe_timeout_s"], sampling="server",
                                   seed=s.cfg.get("probe_seed"), load_sensitive=False)
            if any(x.get("completion_tokens") or x.get("predicted_n") for x in r.get("results") or []):
                return r, used if ex else None, ctx
            log("thinking %s: the run %s failed (%s)%s" % (t["name"], "with drafting" if ex else "", r.get("failure"),
                                                           "; again without drafting" if ex else ""))
            used = None
        return r, None, ctx

    r, used, ctx = go(tasks, cap, "")
    rows = {}
    for x in r.get("results") or []:
        n = x.get("completion_tokens") or x.get("predicted_n")
        rows[x["id"]] = {"id": x["id"], "tokens": n, "reasoning_chars": len(x.get("reasoning") or ""), "answer_chars": len(x.get("content") or ""),
                         "finish": x.get("finish"), "truncated": x.get("finish") == "length", "decode_tps": x.get("predicted_tps"),
                         "error": x.get("error"), "max_tokens": cap, "ctx": ctx, "drafting": used}
    runs = [{"max_tokens": cap, "ctx": ctx, "drafting": used, "failure": r.get("failure"), "store_ids": r.get("store_ids")}]
    ncap = cap
    for i in range(int(s.cfg.get("thinking_probe_doublings") or 0)):
        trunc = [q for q in tasks if (rows.get(q["id"]) or {}).get("truncated")]
        if not trunc:
            break
        ncap *= 2
        log("thinking %s: %s hit the %d-token cap; again with %d" % (t["name"], [q["id"] for q in trunc], ncap // 2, ncap))
        r2, used2, ctx2 = go(trunc, ncap, "_cap%d" % ncap)
        runs.append({"max_tokens": ncap, "ctx": ctx2, "drafting": used2, "failure": r2.get("failure"), "store_ids": r2.get("store_ids")})
        for x in r2.get("results") or []:
            n = x.get("completion_tokens") or x.get("predicted_n")
            if n:
                rows[x["id"]] = dict(rows.get(x["id"]) or {}, tokens=n, reasoning_chars=len(x.get("reasoning") or ""),
                                     answer_chars=len(x.get("content") or ""), finish=x.get("finish"), truncated=x.get("finish") == "length",
                                     decode_tps=x.get("predicted_tps"), max_tokens=ncap, ctx=ctx2, drafting=used2, first_cap=cap)
    rows = [rows[q["id"]] for q in tasks if q["id"] in rows]
    ok = [x["tokens"] for x in rows if x.get("tokens")]
    trunc = [x["id"] for x in rows if x.get("truncated")]
    res = {"kind": "measured: %d generic reasoning tasks (%s), server default sampling, seed %s, thinking at the model's default%s" % (
        len(tasks), os.path.basename(tasks_path), s.cfg.get("probe_seed"), ", drafting %s" % used if used else ""),
        "per_prompt": rows, "max_tokens": max([x.get("max_tokens") or cap for x in rows] or [cap]), "first_cap": cap, "runs": runs,
        "failure": r.get("failure") if not ok else None,
        "reserve_tokens": max(ok) if ok else None, "median_tokens": statistics.median(ok) if ok else None, "truncated": trunc}
    log("thinking reserve %s: %s tokens (per task %s)%s" % (t["name"], res["reserve_tokens"], [x["tokens"] for x in rows],
        "; still at the token cap (a lower bound): %s" % trunc if trunc else ""))
    return res


def reasoning_probe(s, t, bin_dir, base, env, port, wd, feat):
    """Which per-request reasoning controls change the output for this model (measured with real requests)."""
    q = [{"role": "user", "content": "What is 17 * 23? Answer with the number."}]
    probes = [("default", {})]
    fields = feat.get("server_fields") or []
    for var in feat.get("template_vars", []):
        vals = feat.get("template_values", {}).get(var) or [False, True]
        if "chat_template_kwargs" in fields:
            for v in vals:
                probes.append(("chat_template_kwargs.%s=%s" % (var, v), {"chat_template_kwargs": {var: v}}))
    effort_field = next((f for f in fields if "effort" in f), None)
    for lvl in feat.get("effort_levels", []):
        if effort_field:
            probes.append(("%s=%s" % (effort_field, lvl), {effort_field: lvl}))
    budget_field = next((f for f in fields if "budget_tokens" in f), None)
    res = {}
    quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
    with bench.Server(bin_dir, ["-m", t["path"]] + [str(a) for a in base], env=env, port=port,
                      log_path=os.path.join(wd, "server_reasoning.log")) as srv:
        if not srv.ready():
            return {"failure": srv.failure}
        for name, extra in probes:
            try:
                r = runtune._chat(srv, q, 1024, extra)
            except Exception as e:  # noqa: BLE001
                res[name] = {"error": str(e)}
                continue
            msg = (r.get("choices") or [{}])[0].get("message") or {}
            rc = msg.get("reasoning_content") or ""
            res[name] = {"reasoning_chars": len(rc), "content_chars": len(msg.get("content") or ""),
                         "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                         "finish": (r.get("choices") or [{}])[0].get("finish_reason")}
    d = res.get("default", {})
    # a budget only shows when it is below the default trace: half of the measured default
    if budget_field and d.get("completion_tokens"):
        b = max(1, d["completion_tokens"] // 2)
        with bench.Server(bin_dir, ["-m", t["path"]] + [str(a) for a in base], env=env, port=port,
                          log_path=os.path.join(wd, "server_reasoning_budget.log")) as srv:
            if srv.ready():
                try:
                    r = runtune._chat(srv, q, 1024, {budget_field: b})
                    msg = (r.get("choices") or [{}])[0].get("message") or {}
                    res["%s=%d" % (budget_field, b)] = {"reasoning_chars": len(msg.get("reasoning_content") or ""),
                                                        "content_chars": len(msg.get("content") or ""),
                                                        "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                                                        "finish": (r.get("choices") or [{}])[0].get("finish_reason")}
                except Exception as e:  # noqa: BLE001
                    res["%s=%d" % (budget_field, b)] = {"error": str(e)[:200]}
    thr = s.cfg.get("reasoning_change_frac") or 0.1
    honoured = {}
    for name, r in res.items():
        if name == "default" or "error" in r:
            continue
        honoured[name] = (bool(r.get("reasoning_chars")) != bool(d.get("reasoning_chars"))) or \
            abs((r.get("reasoning_chars") or 0) - (d.get("reasoning_chars") or 0)) > thr * max(1, d.get("reasoning_chars") or 0)
    return {"probes": res, "changes_output": honoured}


# ------------------------------------------------------------------------------------------------ configurations
def noise_frac(rec):
    rel = []
    for p in rec["stages"].get("A", []):
        if p.get("tg") and p.get("tg_sd") is not None:
            rel.append(p["tg_sd"] / p["tg"])
        if p.get("pp") and p.get("pp_sd") is not None:
            rel.append(p["pp_sd"] / p["pp"])
    return statistics.median(rel) if rel else None


def speed_tolerance(ms, noise, drift):
    """Configurations within this speed fraction merge. merge_speed_frac "auto" (or unset): twice the measured noise
    (stage-A repeat spread or the build-tune drift); without either, the 5% default."""
    if ms in (None, "auto"):
        return 2 * max(noise or 0, drift or 0) or 0.05
    return float(ms or 0.05)


def build_configs(s, name, rec, quant_bpw=None):
    """Outcome-level configurations: every verified context point x feature value, with measured speed, context
    and VRAM, and the quality proxy. Returns (kept, other) after the Pareto filter and the near-duplicate merge."""
    C = rec["stages"].get("C", [])
    feats = rec.get("features", {})
    srv = rec.get("server", {})
    base_pts = []
    for c in C:
        v = c.get("verified")
        if not v:
            continue
        p = c["point"]
        ctxv = v.get("computed_ctx") or v["ctx"]
        tg_at = v["tg"]
        if v.get("computed_ctx") and v["tg"] and p["tg"]:
            # decode slows linearly with depth (KV read per token): extrapolate from the two measured depths
            d0, d1 = s.cfg["bench_prompt"], v["ctx"]
            slope = (v["tg"] - p["tg"]) / float(max(1, d1 - d0))
            # decode does not speed up with depth: a deeper reading above the shallow one is noise or warm-up (a split
            # model's first short run pays page faults), so the deeper measured value stands, not extrapolated upward
            tg_at = max(0.0, v["tg"] + min(0.0, slope) * (ctxv - d1))
            tg_kind = ("extrapolated linearly in depth from two measured depths" if slope <= 0 else
                       "measured at depth %d (the shorter-depth reading was slower: not extrapolated)" % d1)
        else:
            tg_kind = "measured at that depth"
        base_pts.append({"ub": p["ub"], "kv": p["kv"], "env": p["env"], "ctx": ctxv, "tg_short": p["tg"], "pp_short": p["pp"],
                         "tg_at_ctx": tg_at, "pp_at_ctx": v["pp"], "vram_peak_mib": v["vram_peak_mib"],
                         "slope": c["slope_mib_per_token"], "ctx_kind": v.get("ctx_kind"), "tg_kind": tg_kind})
    # feature variants
    draft_opts = [("off", None)]
    D = srv.get("D") or {}
    if D:
        best = None
        for k, r in D.items():
            if k.startswith("no-draft") or not r.get("summary") or not r["summary"].get("decode_tps"):
                continue
            if best is None or r["summary"]["decode_tps"] > D[best]["summary"]["decode_tps"]:
                best = k
        if best:
            # gain and memory against the no-draft run at the same point (a drafter may only fit at a roomier one)
            ref = D.get(D[best].get("ref") or "no-draft") or {}
            nd = ref.get("summary") or {}
            gain = D[best]["summary"]["decode_tps"] / nd["decode_tps"] if nd.get("decode_tps") else None
            extra_vram = (D[best].get("vram_peak_mib") or 0) - (ref.get("vram_peak_mib") or 0)
            draft_opts.append(("on", {"key": best, "gain": gain, "extra_vram_mib": max(0, extra_vram), "point": D[best].get("point"),
                                      "acceptance": D[best]["summary"].get("acceptance"), "agreement": D[best].get("agreement"),
                                      "placement_args": drafter_placement(D, best),
                                      "placement_margin_mib": (D[best].get("placement") or {}).get("margin_mib")}))
    vis_opts = [("none", None)]
    V = srv.get("V") or {}
    if V and V.get("off") and V["off"].get("vram_peak_mib"):
        for place in ("gpu", "cpu"):
            # a placement counts only when its image request completed (the server can pass /health and still run
            # out of memory on the first image)
            if place in V and V[place].get("vram_peak_mib") and not V[place].get("failure") and V[place].get("image_prompt_tps"):
                vis_opts.append(("on-" + place, {"extra_vram_mib": max(0, V[place]["vram_peak_mib"] - V["off"]["vram_peak_mib"]),
                                                 "image_prompt_tps": V[place].get("image_prompt_tps")}))
        vis_opts[0] = ("off", None)
    configs = []
    for bp in base_pts:
        for dv, dd in draft_opts:
            for vv, vd in vis_opts:
                extra = (dd or {}).get("extra_vram_mib", 0) + (vd or {}).get("extra_vram_mib", 0)
                ctx = int(bp["ctx"] - (extra / bp["slope"] if bp["slope"] else 0)) // 256 * 256
                if ctx <= 0:
                    continue
                tg = bp["tg_at_ctx"] or bp["tg_short"]
                kind = "measured"
                if dd:
                    tg = tg * dd["gain"] if dd.get("gain") else tg
                    kind = "measured base x measured draft gain (short context)"
                if extra:
                    kind += "; context reduced by the measured feature VRAM"
                env_nd = {k: v for k, v in bp["env"].items()}
                configs.append({
                    "model": name, "ub": bp["ub"], "kv": bp["kv"], "env": env_nd, "ctx": ctx,
                    "decode_tps_at_ctx": round(tg, 2) if tg else None, "decode_tps_short": round(bp["tg_short"] * ((dd or {}).get("gain") or 1), 2),
                    "prefill_tps_short": bp["pp_short"], "vram_peak_mib": bp["vram_peak_mib"], "speed_kind": kind + "; " + bp["tg_kind"],
                    "ctx_kind": bp["ctx_kind"],
                    "drafting": dv, "draft": dd, "vision": vv, "vision_info": vd,
                    "quality_proxy": {"weights_bpw": quant_bpw, "kv_bits": probe.kv_bits(bp["kv"]), "drafting": dv,
                                      "label": "proxy (weight bits, KV bits, drafting), not an eval score"},
                    "switches": len(env_nd) + (bp["kv"] != probe.bench_default(chosen_bin(s), "-ctk")) + (dv == "on")})
    # thinking is switched per request: reserve output room for the largest thinking mode the user approves
    # (requirements.<model>.reasoning_budget), else the longest trace observed in the reasoning probes
    R = (srv.get("R") or {}).get("probes") or {}
    K = srv.get("K") or {}
    req = (s.cfg.get("requirements") or {}).get(name, {})
    observed = max([p.get("completion_tokens") or 0 for p in R.values() if isinstance(p, dict)] or [0])
    if req.get("reasoning_budget"):
        budget, bkind = req["reasoning_budget"], "user budget"
    elif K.get("reserve_tokens"):
        budget = K["reserve_tokens"]
        bkind = "measured: longest of %d reasoning-task generations (stage K)%s" % (
            len([x for x in K.get("per_prompt", []) if x.get("tokens")]),
            "; at least: %s hit the %d-token limit" % (", ".join(K["truncated"]), K["max_tokens"]) if K.get("truncated") else "")
    else:
        budget, bkind = observed, "longest trace in the short reasoning probes (stage K not run: a lower bound)"
    for c in configs:
        c["input_ctx_thinking_off"] = c["ctx"]
        if budget:
            c["input_ctx_thinking_on"] = max(0, c["ctx"] - budget)
            c["thinking_reserve"] = {"tokens": budget, "kind": bkind}
    nf = noise_frac(rec)
    bt = read_json(s.state.get("buildtune", "")) or {}
    drift = (((bt.get("decision") or {}).get("noise_rel") or {}).get(name) or {}).get("tg")
    ms = s.cfg.get("merge_speed_frac")
    speed_tol = speed_tolerance(ms, nf, drift)
    # 3. the fastest point also as a short-context configuration (decode measured at short depth in stage A)
    sctx = rec.get("server_ctx")
    if sctx:
        for key in {(c["drafting"], c["vision"]) for c in configs}:
            grp = [c for c in configs if (c["drafting"], c["vision"]) == key]
            f = max(grp, key=lambda c: c["decode_tps_short"] or 0)
            if f["ctx"] > sctx:
                short = dict(f, ctx=sctx, decode_tps_at_ctx=f["decode_tps_short"], speed_kind="measured at short depth"
                             + ("; x measured draft gain" if f["drafting"] == "on" else ""), ctx_kind="short context (the fixed prompt set's context)")
                short["input_ctx_thinking_off"] = sctx
                if f.get("thinking_reserve"):
                    short["input_ctx_thinking_on"] = max(0, sctx - f["thinking_reserve"]["tokens"])
                configs.append(short)
    ctx_tol = float(s.cfg.get("merge_ctx_frac") or 0.1)
    kept, other = pareto_merge(configs, speed_tol, ctx_tol)
    name_configs(kept, feats)
    return kept, other, {"speed_tol": speed_tol, "ctx_tol": ctx_tol, "noise_frac": nf}


def _feature_key(c):
    return (c["drafting"], c["vision"])


def pareto_merge(configs, speed_tol, ctx_tol):
    """Pareto front per feature combination on (decode speed, context, KV bits), where a speed difference within the
    measured noise does not count; then near-duplicates merged; then a no-vision configuration is dropped when a
    vision-on-CPU configuration matches it within the noise (vision is then free)."""
    kept, other = [], []
    groups = {}
    for c in configs:
        groups.setdefault(_feature_key(c), []).append(c)
    for key, cs in groups.items():
        def better_or_equal(q, c):
            return (q["decode_tps_at_ctx"] or 0) >= (c["decode_tps_at_ctx"] or 0) * (1 - speed_tol) and q["ctx"] >= c["ctx"] and \
                (q["quality_proxy"]["kv_bits"] or 0) >= (c["quality_proxy"]["kv_bits"] or 0)

        def strictly_better(q, c):
            return (q["decode_tps_at_ctx"] or 0) > (c["decode_tps_at_ctx"] or 0) * (1 + speed_tol) or q["ctx"] > c["ctx"] or \
                (q["quality_proxy"]["kv_bits"] or 0) > (c["quality_proxy"]["kv_bits"] or 0)
        front = []
        for c in cs:
            dom = next((q for q in cs if q is not c and better_or_equal(q, c) and strictly_better(q, c)), None)
            if dom:
                other.append(dict(c, dropped="dominated", by="ub=%s kv=%s env=%s" % (dom["ub"], dom["kv"], dom["env"])))
            else:
                front.append(c)
        front.sort(key=lambda c: -(c["decode_tps_at_ctx"] or 0))
        merged = []
        for c in front:
            dup = next((m for m in merged if m["quality_proxy"]["kv_bits"] == c["quality_proxy"]["kv_bits"]
                        and abs((m["decode_tps_at_ctx"] or 0) - (c["decode_tps_at_ctx"] or 0)) <= speed_tol * max(m["decode_tps_at_ctx"] or 1, 1e-9)
                        and abs(m["ctx"] - c["ctx"]) <= ctx_tol * max(m["ctx"], 1)), None)
            if dup:
                keep, drop = (dup, c) if dup["switches"] <= c["switches"] else (c, dup)
                if keep is c:
                    merged[merged.index(dup)] = c
                other.append(dict(drop, dropped="near-duplicate", by="ub=%s kv=%s env=%s" % (keep["ub"], keep["kv"], keep["env"])))
            else:
                merged.append(c)
        kept += merged
    # vision on the GPU only stays when it buys something over the CPU placement: a faster image prompt beyond the noise

    def img(c):
        return (c.get("vision_info") or {}).get("image_prompt_tps") or 0
    kept2 = []
    for c in kept:
        if c["vision"] == "on-gpu":
            twin = next((q for q in kept if q["vision"] == "on-cpu" and q["drafting"] == c["drafting"] and q["kv"] == c["kv"]
                         and q["ctx"] >= c["ctx"] and (q["decode_tps_at_ctx"] or 0) >= (c["decode_tps_at_ctx"] or 0) * (1 - speed_tol)
                         and img(c) <= img(q) * (1 + speed_tol)), None)
            if twin:
                other.append(dict(c, dropped="vision on the CPU gives more context at the same speed (image prompt %.0f vs %.0f tok/s)"
                                  % (img(twin), img(c)), by="%s ctx %d" % (twin["vision"], twin["ctx"])))
                continue
        kept2.append(c)
    kept = kept2
    final = []
    for c in kept:
        if c["vision"] in ("off", "none"):
            twin = next((q for q in kept if q["vision"] == "on-cpu" and q["drafting"] == c["drafting"] and q["kv"] == c["kv"]
                         and q["ctx"] >= c["ctx"] * (1 - ctx_tol)
                         and (q["decode_tps_at_ctx"] or 0) >= (c["decode_tps_at_ctx"] or 0) * (1 - speed_tol)), None)
            if twin:
                other.append(dict(c, dropped="vision on the CPU costs nothing measurable here", by="%s ctx %d" % (twin["vision"], twin["ctx"])))
                continue
        final.append(c)
    return final, other


def short_name(model):
    n = re.sub(r"\.gguf$", "", os.path.basename(model)).lower()
    return re.sub(r"[^a-z0-9.]+", "-", n).strip("-")


def name_configs(kept, feats):
    groups = {}
    for c in kept:
        groups.setdefault(_feature_key(c), []).append(c)
    has_draft = "drafting" in feats and feats["drafting"].get("values", ["off"]) != ["off"]
    has_vis = "vision" in feats
    for key, cs in groups.items():
        cs.sort(key=lambda c: -(c["decode_tps_at_ctx"] or 0))
        for i, c in enumerate(cs):
            if len(cs) == 1:
                base = "fast-%dk" % (c["ctx"] // 1024)
            elif i == 0:
                base = "fast"
            elif i == len(cs) - 1:
                base = "max-context-%dk" % (c["ctx"] // 1024)
            else:
                base = "long-%dk" % (c["ctx"] // 1024)
            suf = []
            if has_draft:
                suf.append("draft" if c["drafting"] == "on" else "no-draft")
            if has_vis:
                suf.append({"off": "no-vision", "on-gpu": "vision", "on-cpu": "vision-cpu"}.get(c["vision"], "no-vision"))
            c["preset"] = "-".join([base] + suf)
            c["why"] = "%s tok/s at %d tokens of context%s" % (c["decode_tps_at_ctx"], c["ctx"],
                                                               "; drafting on" if c["drafting"] == "on" else "")
    return kept


# ------------------------------------------------------------------------------------------------ presets
def _knob_lines(c, rec, layer_b):
    """INI lines for one configuration, each with a comment saying why (measured numbers)."""
    lines = []
    dpl = (c.get("draft") or {}).get("placement_args") if c["drafting"] == "on" else None
    a = dpl or rec.get("placement", {}).get("args") or []
    why = ("llama.cpp's own fit on this machine, %s MiB left free for the drafter" % c["draft"].get("placement_margin_mib") if dpl
           else "llama.cpp's own fit on this machine")
    for i in range(0, len(a) - 1, 2):
        k, v = a[i].lstrip("-"), a[i + 1]
        if k == "ngl" and v == "-1":
            # llama-fit-params printed -1: every layer fits on the device (llama-bench reads -1 as all layers);
            # llama-server reads -1 as 'auto', so the verified placement is pinned as 'all'
            lines.append(("; placement: every layer on the GPU (%s)" % why, "n-gpu-layers = all"))
        else:
            lines.append(("; placement: %s" % why, "%s = %s" % ({"ngl": "n-gpu-layers", "ot": "override-tensor"}.get(k, k), v)))
    lines.append(("; the context and placement below are verified: no refit at start", "fit = off"))
    lines.append(("; context %d: verified end to end (llama-bench filled the context) minus measured feature memory" % c["ctx"], "ctx-size = %d" % c["ctx"]))
    lines.append(("; ubatch %d: measured (scratch VRAM vs prompt speed trade-off)" % c["ub"], "ubatch-size = %d" % c["ub"]))
    lines.append(("; KV %s: %s bits/element, measured context and speed" % (c["kv"], c["quality_proxy"]["kv_bits"]), "cache-type-k = %s" % c["kv"]))
    lines.append(("", "cache-type-v = %s" % c["kv"]))
    lines.append(("; flash attention on: required by quantized KV; FA kernels compiled for this head dim", "flash-attn = on"))
    lines.append(("; threads: %s" % rec.get("threads_rule"), "threads = %s" % rec.get("threads")))
    lines.append(("; one slot (presets serve one user; the router swaps models)", "parallel = 1"))
    if c["drafting"] == "on" and c.get("draft"):
        kind, n, d = drafter_for_key(c["draft"]["key"], rec.get("features", {}))
        lines.append(("; drafting %s n-max %s: measured %.2fx decode, acceptance %s on the prompt set" %
                      (kind, n, c["draft"]["gain"] or 0, c["draft"].get("acceptance")), "spec-type = %s" % kind))
        lines.append(("", "spec-draft-n-max = %s" % n))
        if (d or {}).get("model"):
            lines.append(("", "model-draft = %s" % d["model"]))
            lines.append(("", "gpu-layers-draft = 999"))
    if c["vision"].startswith("on"):
        proj = (rec.get("features", {}).get("vision") or {}).get("requires", {}).get("on", {}).get("files", [])
        if proj:
            lines.append(("; vision on (%s): projector memory measured %s MiB" % (c["vision"][3:], (c.get("vision_info") or {}).get("extra_vram_mib")),
                          "mmproj = %s" % proj[0]))
            if c["vision"] == "on-cpu":
                lines.append(("", "no-mmproj-offload = true"))
    for k, v in sorted((c.get("env") or {}).items()):
        if layer_b:
            lines.append(("; kernel switch measured on this machine (env passthrough, LLAMA_EXT_MODEL_TUNE build)", "env.%s = %s" % (k, v)))
        else:
            lines.append(("; requires env passthrough (LLAMA_EXT_MODEL_TUNE build): measured switch", "; env.%s = %s" % (k, v)))
    return lines


def _ngl_value(rec):
    a = (rec.get("placement") or {}).get("args") or []
    if "-ngl" in a:
        v = a[a.index("-ngl") + 1]
        return "all" if str(v) == "-1" else v
    return "all"


def preset_name(c, sep):
    return "%s%s%s" % (c["model"], sep, c["preset"])


def render_ini(selected, recs, model_paths, layer_b, provenance, sep="@"):
    out = ["; GENERATED by tools/optimizer on this machine (machine-specific; keep it local).",
           "; provenance: " + provenance, "; serve with: llama-server --models-preset <this file> --models-max 1", ""]
    for c in selected:
        sec = preset_name(c, sep)
        out.append("[%s]" % sec)
        out.append("; %s; quality proxy: weights %s bpw, KV %s bits, drafting %s" % (c["why"], c["quality_proxy"]["weights_bpw"],
                                                                                     c["quality_proxy"]["kv_bits"], c["drafting"]))
        out.append("model = %s" % model_paths[c["model"]])
        for com, line in _knob_lines(c, recs[c["model"]], layer_b):
            if com:
                out.append(com)
            out.append(line)
        out.append("")
    return "\n".join(out) + "\n"


def refuse_uncompiled_pairs(s, selected, dropped):
    """Apply fa_pair_policy to the approved configurations: a configuration whose K-V pair is not in the union build's
    GGML_CUDA_FA_QUANTS feature is dropped (refuse) or kept with a warning (warn); the message names the nearest
    compiled pair. fa_pair_policy auto = refuse for the union build this optimizer made, warn for an existing install. Unknown feature (no CUDA backend, build not readable) refuses nothing."""
    bin_dir = (s.state.get("union_build") or {}).get("bin_dir") or chosen_bin(s)
    try:
        feats = capabilities.backend_features(bin_dir)["features"] if bin_dir else {}
    except Exception:  # noqa: BLE001
        feats = {}
    policy = s.cfg.get("fa_pair_policy") or "auto"
    if policy == "auto":
        policy = "refuse" if (s.state.get("union_build") or {}).get("bin_dir") else "warn"
    prof = [(c["preset"], buildopts.pair_of_profile(c)) for c in selected]
    res = buildopts.check_fa_pairs(prof, feats.get("FA_QUANTS"), policy)
    for r in res["refused"] + res["warned"]:
        s.ui.say(("refused: " if r in res["refused"] else "warning: ") + r["message"])
    bad = {r["name"] for r in res["refused"]}
    for c in selected:
        if c["preset"] in bad:
            dropped.append(dict(c, dropped="FA pair %s not compiled" % buildopts.pair_of_profile(c)))
    return [c for c in selected if c["preset"] not in bad]


def step_presets(s, targets):
    """Questionnaire over the measured configurations, then the preset INI and the model tune table (both local)."""
    ui = s.ui
    recs, all_kept, all_other, params = {}, [], [], {}
    for t in targets:
        path = (s.state.get("runtune") or {}).get(t["name"])
        rec = read_json(path) if path else None
        if not rec:
            log("no run tuning for %s; run tune-run first" % t["name"])
            continue
        recs[t["name"]] = rec
        bpw = None
        try:
            from . import models as _m
            bpw = _m.Analyzer.variant_quality(t["facts"]).get("bpw_matmul")
        except Exception:  # noqa: BLE001
            pass
        kept, other, prm = build_configs(s, t["name"], rec, bpw)
        params[t["name"]] = prm
        req = (s.cfg.get("requirements") or {}).get(t["name"], {})
        floor_ctx = config.min_ctx(s.cfg, t["name"])
        low = [c for c in kept if c["ctx"] < floor_ctx]
        kept = [c for c in kept if c["ctx"] >= floor_ctx]
        if not kept and low:
            # nothing reaches the floor: keep the longest-context configuration, labelled, so the model stays usable
            near = max(low, key=lambda c: c["ctx"])
            low.remove(near)
            kept = [dict(near, below_min_ctx=floor_ctx)]
            ui.say("%s: no configuration reaches min_ctx %d; kept the longest, %s (%d tokens)" % (t["name"], floor_ctx, near["preset"], near["ctx"]))
        other += [dict(c, dropped="below min_ctx %d" % floor_ctx) for c in low]
        for feat, val in req.items():
            if feat in ("drafting",) and val in ("on", "off"):
                drop = [c for c in kept if c["drafting"] != val]
                kept = [c for c in kept if c["drafting"] == val]
                other += [dict(c, dropped="requirement drafting=%s" % val) for c in drop]
            if feat == "vision" and val in ("on", "off"):
                drop = [c for c in kept if (c["vision"].startswith("on")) != (val == "on")]
                kept = [c for c in kept if (c["vision"].startswith("on")) == (val == "on")]
                other += [dict(c, dropped="requirement vision=%s" % val) for c in drop]
        all_kept += kept
        all_other += other
    # questionnaire
    selected = []
    for name in recs:
        ks = sorted([c for c in all_kept if c["model"] == name], key=lambda c: (-(c["decode_tps_at_ctx"] or 0), c["ctx"]))
        ui.say("\n%s: configurations measured on this machine (fastest -> longest context)" % name)
        for i, c in enumerate(ks, 1):
            ui.say("  %d. %-34s %6s tok/s  ctx %7d  VRAM %5s MiB  quality proxy: %s bpw weights, KV %s bits%s%s" % (
                i, c["preset"], c["decode_tps_at_ctx"], c["ctx"], c["vram_peak_mib"], c["quality_proxy"]["weights_bpw"],
                c["quality_proxy"]["kv_bits"], ", drafting" if c["drafting"] == "on" else "",
                ", " + c["vision"] if c["vision"] not in ("none", "off") else ""))
        oth = [c for c in all_other if c["model"] == name]
        if oth:
            ui.say("  other options (%d, merged or dominated): %s" % (len(oth), ", ".join(
                "%s/%s ctx %d (%s)" % (c["kv"], c["ub"], c["ctx"], c["dropped"]) for c in oth[:6])) + (" ..." if len(oth) > 6 else ""))
        a = ui.ask("Keep which for %s? (all, none, or numbers like 1,3)" % name, "all")
        if a in (None, "", "all"):
            selected += ks
        elif a != "none":
            idx = {int(x) for x in re.findall(r"\d+", a)}
            selected += [c for i, c in enumerate(ks, 1) if i in idx]
    selected = refuse_uncompiled_pairs(s, selected, all_other)
    layer_b = bool(s.state.get("union_build", {}).get("layer_b"))
    paths = {t["name"]: t["path"] for t in targets}
    sep = s.cfg.get("preset_separator") or "@"
    ini = render_ini(selected, recs, paths, layer_b, "build %s, %s" % (s.state.get("union_build", {}).get("bin_dir") or chosen_bin(s), now_iso()), sep)
    ini_path = os.path.join(s.work, "presets.ini")
    with open(ini_path, "w") as f:
        f.write(ini)
    # model tune table: per model, the first approved configuration in the user's priority order
    entries = []
    for name in recs:
        mine = [c for c in selected if c["model"] == name]
        if not mine:
            continue
        pr = s.cfg.get("priority") or "quality"
        # the model's default when started without a preset: by the user's priority among the approved configurations
        if pr == "context":
            def keyf(c): return (-c["ctx"], -(c["decode_tps_at_ctx"] or 0))
        elif pr == "speed":
            def keyf(c): return (-(c["decode_tps_at_ctx"] or 0), -c["ctx"])
        else:
            def keyf(c): return (-(c["quality_proxy"]["kv_bits"] or 0), c["drafting"] == "on", -(c["decode_tps_at_ctx"] or 0), -c["ctx"])
        # a default must be usable: at least the context floor when such a configuration exists
        floor = config.min_ctx(s.cfg, name)
        usable = [c for c in mine if c["ctx"] >= floor] or mine
        first = sorted(usable, key=keyf)[0]
        h = gguf.read_local(paths[name])
        entries.append({"fingerprint": tunetable.fingerprint(h), "label": preset_name(first, sep),
                        "defaults": {"n_ubatch": first["ub"], "cache_type_k": first["kv"], "cache_type_v": first["kv"],
                                     "n_ctx": first["ctx"], "flash_attn": "on", "fit": "off", "n_parallel": 1,
                                     "n_gpu_layers": _ngl_value(recs[name]),
                                     "n_threads": recs[name].get("threads")},
                        "env": first.get("env") or {}, "tier": {"weights": "vram", "kv": "vram"},
                        "why": ["%s tok/s at ctx %d, measured" % (first["decode_tps_at_ctx"], first["ctx"])]})
    table = tunetable.write(s.work, entries, "tools/optimizer presets step, %s" % now_iso())
    # tune.json: keyed by the hardware fingerprint, the model file SHA-256 and the build commit
    from .common import file_sha256_cached
    from . import capabilities as _caps
    prof = s.profile() or {}
    bi = _caps.build_info((s.state.get("union_build") or {}).get("bin_dir") or chosen_bin(s))
    tune = {"hardware_fingerprint": prof.get("fingerprint"), "build": bi, "at": now_iso(), "models": {}}
    for name in recs:
        kk = (recs[name].get("server") or {}).get("K") or {}
        tune["models"][name] = {"sha256": file_sha256_cached(paths[name], s.work), "path": paths[name],
                                "thinking_reserve": {k: kk.get(k) for k in ("reserve_tokens", "median_tokens", "truncated", "max_tokens", "kind")} if kk else None,
                                "selected": [c for c in selected if c["model"] == name],
                                "runtune": (s.state.get("runtune") or {}).get(name)}
    write_json(os.path.join(s.work, "tune.json"), tune)
    res = {"ini": ini_path, "selected": selected, "other": all_other, "merge": params, "table": table, "entries": entries}
    write_json(os.path.join(s.work, "configs.json"), res)
    s.state["presets"] = {"ini": ini_path, "configs": os.path.join(s.work, "configs.json"), "table": table}
    s.save()
    ui.say("\nwrote %s (%d presets) and %s (%d entries)" % (ini_path, len(selected), table, len(entries)))
    return res


# ------------------------------------------------------------------------------------------------ router test
def step_router_test(s, targets, rounds=2):
    """One llama-server in router mode (--models-max 1) serving every preset; requests alternate between models so
    each request forces an unload/load. Measured tok/s per preset vs its tuned value."""
    pres = s.state.get("presets") or {}
    conf = read_json(pres.get("configs")) or {}
    sel = conf.get("selected") or []
    bin_dir = s.cfg.get("check_bin_dir") or (s.state.get("union_build") or {}).get("bin_dir") or chosen_bin(s)
    port = s.cfg.get("server_port", 18089)
    prompts = runtune.load_prompts(s.cfg)[:2]
    # one preset per model for the swap test: the fastest kept one
    by_model = {}
    for c in sel:
        if c["model"] not in by_model or (c["decode_tps_at_ctx"] or 0) > (by_model[c["model"]]["decode_tps_at_ctx"] or 0):
            by_model[c["model"]] = c
    out = {"bin_dir": bin_dir, "ini": pres.get("ini"), "rounds": [], "at": now_iso()}
    quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
    with bench.Server(bin_dir, ["--models-preset", pres["ini"], "--models-max", 1, "--no-webui"], port=port, env={bench.TABLE_ENV: "1", bench.ALL_EXT_ENV: "1"},
                      log_path=os.path.join(s.work, "router", "router.log")) as srv:
        if not srv.ready(timeout=120):
            out["failure"] = srv.failure
            write_json(os.path.join(s.work, "router_test.json"), out)
            return out
        for r in range(rounds):
            for name, c in by_model.items():
                pname = preset_name(c, s.cfg.get("preset_separator") or "@")
                t0 = time.time()
                res = []
                for p in prompts:
                    body = {"model": pname, "messages": p["messages"], "max_tokens": p.get("n_predict", 128), "temperature": 0, "top_k": 1}
                    try:
                        j = srv.post("/v1/chat/completions", body, timeout=1800)
                        t = j.get("timings") or {}
                        res.append({"id": p["id"], "tps": t.get("predicted_per_second"), "n": t.get("predicted_n"),
                                    "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")})
                    except Exception as e:  # noqa: BLE001
                        res.append({"id": p["id"], "error": str(e)[:200]})
                tps = [x["tps"] for x in res if x.get("tps")]
                out["rounds"].append({"round": r, "preset": pname, "swap_and_run_s": round(time.time() - t0, 1),
                                      "decode_tps_median": statistics.median(tps) if tps else None,
                                      "tuned_decode_tps_short": c.get("decode_tps_short"), "results": res})
                from . import store
                mp = next((t["path"] for t in targets if t["name"] == c["model"]), None)
                store.event(None, bin_dir, mp, ["--models-preset", pres["ini"], "--models-max", 1, "model=" + pname], {},
                            {"tool": "llama-server router", "test": "swap+chat", "round": r, "preset": pname,
                             "prompt_ids": [p["id"] for p in prompts], "sampling": "greedy"},
                            {"raw": res, "mean": out["rounds"][-1]["decode_tps_median"], "unit": "tok/s (median over prompts)",
                             "swap_and_run_s": out["rounds"][-1]["swap_and_run_s"]}, ok=bool(tps),
                            failure=None if tps else "no completed request", log_path=os.path.join(s.work, "router", "router.log"))
                log("router %s round %d: %s tok/s (tuned %s), %.0f s incl. load" % (pname, r, out["rounds"][-1]["decode_tps_median"],
                                                                                    c.get("decode_tps_short"), time.time() - t0))
    write_json(os.path.join(s.work, "router_test.json"), out)
    s.state["router_test"] = os.path.join(s.work, "router_test.json")
    s.save()
    return out


# ------------------------------------------------------------------------------------------------ phantom validation
def _validate_one(s, t, rec, best, ph, bin_dir, reps, out):
    args = (rec.get("placement") or {}).get("args", ["-ngl", "999"]) + ["-fa", "on", "-t", rec.get("threads"),
                                                                        "-ub", best["ub"], "-ctk", best["kv"], "-ctv", best["kv"]]
    rows = []
    if s.cfg.get("phantom_validate_warmup", True):
        # one unrecorded run first: the first run after a pause measured up to 18% low (clock ramp, file cache)
        runtune.run_bench(bin_dir, t["path"], args, best.get("env") or {}, os.path.join(s.work, "phantom"),
                          "%s_warmup" % t["name"], reps=1, prompt=s.cfg["bench_prompt"], gen=s.cfg["bench_gen"], reuse=False)
    for r in range(reps):
        # ABBA order, so any drift within the run hits real and phantom alike
        order = (("real", t["path"]), ("phantom", ph))
        for kind, f in (order if r % 2 == 0 else order[::-1]):
            quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
            x = runtune.run_bench(bin_dir, f, args, best.get("env") or {}, os.path.join(s.work, "phantom"),
                                  "%s_%s_%d" % (t["name"], kind, r), reps=3, prompt=s.cfg["bench_prompt"], gen=s.cfg["bench_gen"],
                                  reuse=False)
            rows.append(dict(x, kind=kind, rep=r))

    def mean(kind, k):
        v = [x[k] for x in rows if x["kind"] == kind and x.get(k)]
        return sum(v) / len(v) if v else None
    res = {m: {"real": mean("real", m), "phantom": mean("phantom", m)} for m in ("pp", "tg")}
    for m in res:
        if res[m]["real"] and res[m]["phantom"]:
            res[m]["rel_diff"] = round((res[m]["phantom"] - res[m]["real"]) / res[m]["real"], 4)
    out["models"][t["name"]] = {"at": now_iso(), "settings": args, "rows": rows, "summary": res}


def step_validate_phantom(s, targets, reps=2):
    """Phantom (real header, tiled real blocks) vs real file, same build, interleaved, at each model's tuned fast
    settings. Returns the relative speed difference per metric."""
    bin_dir = chosen_bin(s)
    out = {"at": now_iso(), "bin_dir": bin_dir, "models": {}}
    for t in targets:
        rec = read_json((s.state.get("runtune") or {}).get(t["name"], "")) or {}
        a = [p for p in (rec.get("stages") or {}).get("A", []) if p.get("tg") and not p.get("failure")]
        if not a:
            continue
        best = max(a, key=lambda p: p["tg"])
        ph = os.path.join(s.work, "phantom", t["name"] + ".phantom.gguf")
        src = gguf.LocalSource(t["path"])
        h = gguf.read_header(src)
        phantom.write_phantom(src, h, ph, s.cfg)
        src.close()
        from . import store
        if store.enabled():
            real, _ = store.model_id(t["path"])
            store.register_phantom(ph, dict(real, phantom_of=os.path.basename(t["path"])))
        try:
            _validate_one(s, t, rec, best, ph, bin_dir, reps, out)
        finally:
            if os.path.exists(ph):
                os.remove(ph)          # right after measuring
    # keep the results of models not in this run (a later run for one model must not drop the others)
    old = read_json(os.path.join(s.work, "phantom_validation.json")) or {}
    for name, x in (old.get("models") or {}).items():
        if name not in out["models"]:
            out["models"][name] = dict(x, at=x.get("at") or old.get("at"))
    write_json(os.path.join(s.work, "phantom_validation.json"), out)
    s.state["phantom_validation"] = os.path.join(s.work, "phantom_validation.json")
    s.save()
    return out


def step_models(s, entries):
    from . import modelsflow
    return modelsflow.analyse(s, entries)


def step_recommend(s, dry=False, targets=None, plan_out=None):
    from . import recommend
    if dry:
        return step_context_plan(s, targets or [], plan_out or os.path.join(s.work, "context_plan.json"))
    return recommend.run(s, targets=targets)


def step_all(s, targets=None, bin_dir=None):
    """`all`: tune-run, kv-bias, stage Q (KLD), stage L (long check), presets and a summary (opt.pipeline). The steps before it
    (detect, models, build-options, build-variants, tune-build, build-union) are run one by one; they need no targets."""
    from . import pipeline
    return pipeline.run(s, targets or [], bin_dir=bin_dir)


# ------------------------------------------------------------------------------------------------ layer B hook test
def step_hook_test(s, targets):
    """For each target: start the union build's llama-server with only -m, read from its log which tune entry the
    model-keyed hook matched and what it applied, compare the C++ fingerprint with the Python one, run one request."""
    ub = s.state.get("union_build") or {}
    bin_dir = s.cfg.get("check_bin_dir") or ub.get("bin_dir")
    table = read_json(os.path.join(s.work, "model_tune_table.json")) or {"entries": []}
    by_fp = {e["fingerprint"]: e for e in table["entries"]}
    port = s.cfg.get("server_port", 18089)
    out = {"bin_dir": bin_dir, "at": now_iso(), "models": {}}
    for t in targets:
        h = gguf.read_local(t["path"])
        fp = tunetable.fingerprint(h)
        logp = os.path.join(s.work, "hooktest", t["name"] + ".log")
        quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
        res = {"python_fingerprint": "%016x" % fp, "expected": (by_fp.get(fp) or {}).get("label")}
        with bench.Server(bin_dir, ["-m", t["path"], "--no-webui"], port=port, env={bench.TABLE_ENV: "1", bench.ALL_EXT_ENV: "1"}, log_path=logp) as srv:
            ok = srv.ready(timeout=600)
            res["ready"] = ok
            if ok:
                try:
                    r = runtune._chat(srv, [{"role": "user", "content": "Say hello."}], 16)
                    res["request_tps"] = (r.get("timings") or {}).get("predicted_per_second")
                except Exception as e:  # noqa: BLE001
                    res["request_error"] = str(e)[:200]
            res["vram_peak_mib"] = srv.vs.peak() if srv.vs else None
        txt = open(logp, errors="replace").read()
        m = re.search(r"model fingerprint ([0-9a-f]{16}) matched tune entry '([^']+)'", txt)
        m2 = re.search(r"model fingerprint ([0-9a-f]{16}) \(([^)]*)\) not in the tune table", txt)
        res["cpp_fingerprint"] = (m or m2).group(1) if (m or m2) else None
        res["matched"] = m.group(2) if m else None
        res["applied"] = re.findall(r"common_ext_model_tune_apply:\s+(env [^\n]+|default [^\n]+)", txt)
        res["fingerprints_equal"] = res["cpp_fingerprint"] == res["python_fingerprint"]
        res["picked_right_entry"] = res["matched"] == res["expected"]
        from . import store
        store.event(None, bin_dir, t["path"], ["-m", t["path"], "--no-webui"], {}, {"tool": "llama-server", "test": "hook smoke request",
                    "n_predict": 16, "sampling": "greedy"}, {"mean": res.get("request_tps"), "unit": "tok/s", "applied": res["applied"],
                    "matched": res["matched"]}, {"vram_peak_mib": res.get("vram_peak_mib")}, ok=bool(res.get("request_tps")),
                    failure=res.get("request_error"), log_path=logp)
        out["models"][t["name"]] = res
        log("hook %s: matched %s (expected %s), fingerprints equal %s" % (t["name"], res["matched"], res["expected"], res["fingerprints_equal"]))
    write_json(os.path.join(s.work, "hook_test.json"), out)
    s.state["hook_test"] = os.path.join(s.work, "hook_test.json")
    s.save()
    return out
