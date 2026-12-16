"""The models step and the joint recommendation.

  1. the user's list (repos, collections, orgs, search terms, local paths) -> base models (derivatives only when added
     explicitly, and labelled);
  2. sources per base: the official publisher plus the quantisers the user ticks (interactive) or lists (batch);
  3. variants from those sources: GGUF files, sizes, remote headers (range reads), tensor-type mix, quality proxy;
  4. memory per variant from llama.cpp's own dry run on a sparse header-only file (no weights), and speed from the
     calibration measured on this machine with a model of the same architecture (or labelled uncalibrated);
  5. drafters (MTP in the file, separate drafter repos in the sources or the given collections) and support in this
     build; projectors; licence, gating, chat template, YaRN where the base config or card states it;
  6. local files: matched to HF by SHA-256 against the repo's LFS ids;
  7. the table, the user's picks, the targets for tuning, and per base the joint recommendation (variant + build +
     presets), ranked by the user's priority (quality proxy / speed / context).
"""
import os
import re

from . import capabilities, config, estimate, gguf, memory, modelinfo, models, phantom, probe, quiet
from .common import GIB, MIB, TREE_DIR, log, now_iso, read_json, write_json
from .hf import HF, HFError, RemoteSource


def _ram(s):
    """A fresh RAM budget for this planning step (free RAM read on a quiet machine, minus the user's leave)."""
    from . import rambudget
    return rambudget.measure(s)


def _hf(s):
    tok = HF.find_token(s.cfg.get("hf_token_file"))
    if s.ui.interactive and not tok:
        tok = s.ui.secret("Hugging Face token (read-only is enough; empty = anonymous)")
    hf = HF(os.path.join(s.work, "hf_cache"), token=tok, min_gap_s=s.cfg.get("hf_min_gap_s", 0.35),
            ttl_s=s.cfg.get("hf_cache_ttl_s", 86400), offline=bool(s.cfg.get("hf_offline")))
    who = hf.check_token()
    log("Hugging Face access: %s" % who)
    return hf


def _calib_from_buildtune(s, bw):
    """Calibration from the build-tuning reference runs (measured here at the probe settings): decode efficiency and
    the VRAM llama.cpp's projection does not account for."""
    bt = read_json(s.state.get("buildtune", "") or os.path.join(s.work, "buildtune.json")) or {}
    base = ((bt.get("results") or {}).get("base") or {}).get("models") or {}
    out = []
    for t in bt.get("targets", []):
        r = base.get(t["name"]) or {}
        sm = {x["test"][:2]: x for x in (r.get("bench") or {}).get("summary", [])}
        if "tg" not in sm or not os.path.exists(t["path"]):
            continue
        f = modelinfo.facts_from_header(gguf.read_local(t["path"]))
        args = list(t["probe_args"])
        cut = args.index("-p") if "-p" in args else len(args)
        pj = memory.project((bt.get("variants") or {}).get("base", {}).get("bin_dir"), t["path"], args[:cut] + ["-c", s.cfg["bench_prompt"] + s.cfg["bench_gen"]])
        d = memory.gpu_device(pj)
        if not d:
            continue
        w = pj["devices"][d]["model_mib"] * MIB
        dv = pj["devices"][d]
        unacc = None
        if (r.get("bench") or {}).get("vram_peak_mib"):
            unacc = r["bench"]["vram_peak_mib"] - (r.get("load") or {}).get("gpu_mem_used_mib", [0])[0] - (dv["model_mib"] + dv["context_mib"] + dv["compute_mib"])
        out.append({"model": t["name"], "key": estimate.calib_key(f), "e_gpu_decode": round(sm["tg"]["tok_s"] * w / (bw * 1e9), 4),
                    "source": "build tuning reference run on the %s (%s)" % ("phantom" if t.get("kind") == "phantom" else "real file", " ".join(args[:cut])),
                    "tg": sm["tg"]["tok_s"], "pp": (sm.get("pp") or {}).get("tok_s"), "kind": t.get("kind"),
                    "base": t.get("base"), "repo": t.get("repo"), "quant": t.get("quant"),
                    "gpu_weights_mib": dv["model_mib"], "unaccounted_mib": unacc,
                    "ub": int(args[args.index("-ub") + 1]) if "-ub" in args else None})
    return out


def _model_file(s, rec):
    """The tuned model's file; for a phantom that was deleted after measuring, the sparse header-only file of the same
    variant (same header and size: enough for the header facts and llama.cpp's dry run)."""
    mpath = rec.get("path")
    if mpath and os.path.exists(mpath):
        return mpath
    if rec.get("kind") == "phantom" and rec.get("repo") and rec.get("quant"):
        mj = read_json(s.state.get("models", "")) or {}
        for r in (mj.get("bases") or {}).values():
            for v in r.get("variants", []):
                if v.get("repo") == rec["repo"] and v.get("quant") == rec["quant"] and v.get("files"):
                    sp = os.path.join(s.work, "sparse", rec["repo"].replace("/", "__"), os.path.basename(v["files"][0]))
                    if os.path.exists(sp):
                        return sp
    return None


def calibrations(s):
    """Measured decode efficiency per model on this machine: tg x (GPU bytes read per token) / measured VRAM read rate.
    Run-tuning results first; the build-tuning reference runs otherwise."""
    prof = s.profile() or {}
    bw = estimate.machine(prof).get("vram_read_gbps")
    out = []
    for name, path in (s.state.get("runtune") or {}).items():
        rec = read_json(path) or {}
        a = [p for p in (rec.get("stages") or {}).get("A", []) if p.get("tg") and not p.get("failure")]
        if not a or not bw:
            continue
        best = max(a, key=lambda p: p["tg"])
        mpath = _model_file(s, rec)
        h = gguf.read_local(mpath) if mpath else None
        if not h:
            continue
        f = modelinfo.facts_from_header(h)
        pj = memory.project(rec["bin_dir"], mpath, ["-ngl", "999", "-fa", "on", "-ub", best["ub"], "-ctk", best["kv"], "-ctv", best["kv"], "-c", 1024])
        d = memory.gpu_device(pj)
        if not d:
            continue
        w = pj["devices"][d]["model_mib"] * MIB
        e = best["tg"] * w / (bw * 1e9)
        out.append({"model": name, "key": estimate.calib_key(f), "e_gpu_decode": round(e, 4), "source": path, "path": rec.get("path"),
                    "tg": best["tg"], "gpu_weights_mib": pj["devices"][d]["model_mib"],
                    "pp_tok_s": best["pp"], "params_active": f.get("params_active"),
                    "prefill_flops_per_s": (best["pp"] or 0) * 2 * (f.get("params_active") or 0),
                    "unaccounted_mib": best.get("unaccounted_mib"), "ub": best["ub"], "kind": rec.get("kind"),
                    "repo": rec.get("repo"), "quant": rec.get("quant"), "base": rec.get("base"),
                    "max_ctx_verified": max([(c.get("verified") or {}).get("ctx", 0) for c in (rec.get("stages") or {}).get("C", [])] or [0])})
    have = {c["model"] for c in out}
    # phantom measurements of chosen variants (measure-variants): VRAM-only runs calibrate the GPU part, spill runs
    # (llama.cpp's fitted placement) the CPU part
    for c in (read_json(s.state.get("variant_measure", "")) or {}).get("runs", []):
        if c.get("tg") and not c.get("failure"):
            out.append(dict(c, kind="phantom"))
    out += sweep_calibrations(s, out)
    if bw:
        out += [c for c in _calib_from_buildtune(s, bw) if c["model"] not in have]
    return out


def e_cpu_from_decode(tg, rd, bw, ram_bw, eg=1.0, frac=0.0, ssd_gbps=None):
    """Inverse of the MoE decode estimate: the CPU efficiency that gives the measured tok/s `tg`, for a placement that
    reads rd = {"gpu": MiB, "cpu": MiB} per token (bw, ram_bw in bytes/s; frac of the CPU part paged from the SSD)."""
    t = 1.0 / tg - rd["gpu"] * MIB / (bw * eg)
    if frac and ssd_gbps:
        t -= rd["cpu"] * MIB * frac / (ssd_gbps * 1e9)
    if t <= 0 or not rd["cpu"]:
        return None
    return round(rd["cpu"] * MIB * (1 - frac) / (ram_bw * t), 4)


def paging_rate_from_decode(tg, rd, bw, ram_bw, eg, ec, frac):
    """Inverse of the MoE decode estimate for the paged share: the SSD rate (GB/s) that gives the measured tok/s `tg`
    when the GPU part runs at bw*eg and the RAM-resident CPU part at ram_bw*ec; None when the rest already takes longer
    than the measured token time."""
    if not (frac and rd.get("cpu") and tg and ec):
        return None
    t = 1.0 / tg - rd["gpu"] * MIB / (bw * eg) - rd["cpu"] * MIB * (1 - frac) / (ram_bw * ec)
    if t <= 0:
        return None
    return round(rd["cpu"] * MIB * frac / t / 1e9, 3)


SWEEP_FIT_SHARE = 0.02   # a sweep run with at most this share of its CPU experts paged counts as all in RAM


def sweep_decode(r):
    """(tok/s, source) of a sweep run's short decode: llama-batched-bench with one request after a 512-token prompt
    (as a server decodes), else llama-bench's tg128 on a fresh context (lower: it pays first-touch costs)."""
    b = ((r.get("parallel_short") or {}).get("1") or {}).get("decode_tok_s")
    return (b, "batched-bench short decode") if b else (r.get("tg_short"), "llama-bench tg")


def sweep_usable(r):
    """A sweep run can calibrate when it measured a MoE plan and, on a synthetic copy, passed the routing check (runs
    from before the check existed are left out: their activations may have overflowed)."""
    if r.get("kind") != "moe-plan":
        return False
    rc = r.get("routing_check")
    if str(r.get("fill") or "synthetic").startswith("synthetic"):
        return bool(rc and rc.get("ok"))
    return not (rc and rc.get("ok") is False)


def sweep_calibrations(s, cal):
    """Calibrations from the speed sweep (opt.sweep), with the split the estimate uses (GPU part at the VRAM read rate,
    the RAM-resident CPU part at the RAM read rate, the share beyond the RAM budget at the SSD paging rate):
      * runs whose CPU experts all stay in RAM give the CPU decode efficiency (e_cpu_decode);
      * runs with experts paged from the SSD then give the effective paging rate (ssd_paging_gbps), with the e_cpu of
        the same base model's all-in-RAM runs; they carry no e_cpu (it would absorb a wrong paging rate).
    The GPU part uses the same base model's measured GPU efficiency when there is one (else 1.0, so e_cpu absorbs it)."""
    m = estimate.machine(s.profile() or {})
    bw, ram_bw = (m.get("vram_read_gbps") or 0) * 1e9, (m.get("ram_read_gbps_all") or 0) * 1e9
    out, paged = [], []
    for r in (read_json(s.state.get("sweep", "")) or {}).get("runs", []):
        rd = r.get("read_per_token_mib")
        tg, src = sweep_decode(r)
        if not (rd and tg and bw and ram_bw) or not sweep_usable(r):
            continue
        same = [c for c in cal if c.get("base") == r.get("base") and c.get("e_gpu_decode")]
        eg = same[0]["e_gpu_decode"] if same else 1.0
        frac = r.get("ssd_paged_share") or 0.0
        e = {"model": "%s %s (sweep %s %d, %s)" % (r["repo"], r["quant"], r["kv"], r["ctx"], r.get("fill") or "synthetic"),
             "repo": r["repo"], "quant": r["quant"], "base": r.get("base"), "file_bytes": r.get("file_bytes"),
             "kind": "sweep" if r.get("fill") == "real file" else "synthetic-sweep", "placement_kind": "sweep",
             "placement": r.get("placement"), "ctx": r["ctx"], "tg": tg, "tg_source": src, "pp": r.get("pp"),
             "e_gpu_decode_used": eg, "ssd_paged_share": frac, "key": r.get("key") or {}}
        if frac > SWEEP_FIT_SHARE:
            paged.append((e, rd))
            continue
        ec = e_cpu_from_decode(tg, rd, bw, ram_bw, eg)
        if ec:
            out.append(dict(e, e_cpu_decode=ec))
    for e, rd in paged:
        ecs = sorted(c["e_cpu_decode"] for c in out if c.get("base") == e.get("base"))
        if not ecs:
            continue
        ec = ecs[len(ecs) // 2]
        g = paging_rate_from_decode(e["tg"], rd, bw, ram_bw, e["e_gpu_decode_used"], ec, e["ssd_paged_share"])
        if g:
            out.append(dict(e, ssd_paging_gbps=g, e_cpu_decode_used=ec))
    return out


def analyse(s, entries=None):
    hf = _hf(s)
    an = models.Analyzer(hf, s.work, TREE_DIR, s.ui)
    models.DERIVATIVE_WORDS[:] = s.cfg.get("derivative_name_words") or []
    ui = s.ui
    entries = list(entries or []) + list(s.cfg.get("models") or [])
    if ui.interactive:
        ui.say("Models to analyse: Hugging Face repo ids, collection URLs, org:<name>, search:<text>, or local paths.")
        ui.say("Configured: " + (", ".join(entries) if entries else "(none)"))
        more = ui.ask("Add entries (comma-separated), a file path with one per line, or enter to continue", "")
        if more:
            if os.path.exists(more):
                entries += [ln.strip() for ln in open(more) if ln.strip()]
            else:
                entries += [x.strip() for x in more.split(",") if x.strip()]
    parsed = [models.parse_entry(e) for e in entries]
    parsed = [p for p in parsed if p]
    found = []
    for p in parsed:
        if p["kind"] == "local":
            continue
        found += an.resolve(p)
    bases = an.group_bases(found)
    # a search term selects the original whose repo name equals the term; originals whose names only contain the
    # term are other models (often derivatives without tags) and are listed, not selected
    terms = [p["value"].lower() for p in parsed if p["kind"] == "search"]
    explicit = {p["value"] for p in parsed if p["kind"] == "repo"} | {r for r, how in found if how.startswith("collection")}
    keep, not_selected = {}, []
    for b, d in bases.items():
        bname = b.split("/")[-1].lower()
        if b in explicit or any(x["repo"] in explicit for x in d["found"]):
            keep[b] = d
        elif any(t == bname or t == b.lower() for t in terms) and not d.get("derivative_of"):
            keep[b] = d
        elif any(t in bname for t in terms):
            not_selected.append(b)
    if not_selected:
        ui.say("Not selected (the name only contains a search term): " + ", ".join(sorted(not_selected)[:12])
               + (" ..." if len(not_selected) > 12 else ""))
    bases = keep
    caps = capabilities.server_caps(_bin(s))
    prof = s.profile()
    mach = estimate.machine(prof or {}, s.state.get("caps"), s.cfg.get("vram_margin_frac"),
                            None if s.cfg.get("defer_fit") else _ram(s))
    cal = calibrations(s)
    result = {"at": now_iso(), "entries": entries, "bases": {}, "hf_stats": None, "not_selected": sorted(not_selected)}
    locals_ = an.local_models(s.cfg.get("local_model_dirs") or [])
    for b, d in sorted(bases.items()):
        if d.get("derivative_of") and b not in (s.cfg.get("derivatives_allowed") or []) and b not in explicit:
            continue
        info = an.info(b)
        rec = {"base": b, "found": d["found"], "derivative_of": d.get("derivative_of"), "relation": d.get("relation"),
               "license": (info.get("cardData") or {}).get("license"), "gated": info.get("gated"),
               "revision": info.get("sha"), "params_safetensors": (info.get("safetensors") or {}).get("total")}
        if info.get("gated") and not hf.has_token():
            rec["gated_note"] = "gated: accept the terms at https://huggingface.co/%s and give a token" % b
        # sources
        quantizers = an.quantizers(b)
        rec["quantizers_seen"] = [{"author": q["author"], "downloads": q["downloads"], "repos": q["repos"][:5]} for q in quantizers]
        srcs = (s.cfg.get("sources") or {}).get(b) or (s.cfg.get("sources") or {}).get("*") or ["official"]
        if ui.interactive:
            ui.say("\n%s: quantisers seen (downloads, last 30 days): %s" % (b, ", ".join("%s (%d)" % (q["author"], q["downloads"]) for q in quantizers[:10]) or "none"))
            a = ui.ask("Sources to search for %s (comma-separated; 'official' = %s)" % (b, b.split("/")[0]), ",".join(srcs))
            srcs = [x.strip() for x in (a or "").split(",") if x.strip()] or srcs
        rec["sources"] = srcs
        vrepos = an.variant_repos(b, srcs)
        # collection items that are GGUF repos of this base are sources too
        for x in d["found"]:
            if x["how"].startswith("collection") and x["repo"] not in [r for r, _ in vrepos]:
                vrepos.append((x["repo"], x["how"]))
        rec["variant_repos"] = vrepos
        bo = s.state.get("_base_of") or {}
        bo.update({r: b for r, _ in vrepos})
        s.state["_base_of"] = bo
        variants, drafters, projectors = [], [], []
        oq = s.cfg.get("only_quants") or {}
        for repo, src in vrepos:
            vinfo = an.info(repo)
            rev = vinfo.get("sha") or "main"
            groups = an.gguf_files(repo, rev)
            if "__error__" in groups:
                continue
            only = oq.get(repo) or oq.get(b) or oq.get("*")
            for q, g in sorted(groups.items(), key=lambda kv: kv[1]["bytes"]):
                if only and g["kind"] != "mmproj" and q not in only:
                    continue
                if g["kind"] == "mmproj":
                    projectors.append({"repo": repo, "revision": rev, "quant": q, "files": [x[0] for x in g["files"]], "bytes": g["bytes"]})
                    continue
                try:
                    row, f, h = an.analyse_variant(repo, rev, q, g)
                except (HFError, ValueError, EOFError, KeyError) as e:
                    variants.append({"repo": repo, "quant": q, "error": str(e)[:200]})
                    continue
                layers = {int(t[0].split(".")[1]) for t in h["tensors"] if t[0].startswith("blk.") and t[0].split(".")[1].isdigit()}
                if f.get("nextn") and layers and min(layers) >= f["n_main"]:
                    # only the nextn (MTP) layers: an MTP sidecar for the base model
                    row["spec_type"] = "draft-mtp" if "draft-mtp" in caps["spec_types"] else None
                    row["kind"] = "mtp sidecar (only the nextn layers); loading it as a separate drafter is unverified until download"
                    drafters.append(row)
                    continue
                if "draft-" + f["arch"] in caps["spec_types"] and f["arch"] not in base_archs(variants):
                    row["spec_type"] = "draft-" + f["arch"]
                    row["kind"] = "separate drafter model"
                    drafters.append(row)
                    continue
                row["source"] = src
                row["license"] = (vinfo.get("cardData") or {}).get("license")
                row["fit"] = fit_row(s, an, repo, rev, g, h, f, mach, cal, dry_run=not s.cfg.get("defer_fit"))
                row["specs"] = an.specs_from_facts(f, h["kv"])
                lm = [lo for lo in locals_ if lo.get("sha256") in (row.get("sha256") or [])]
                row["local"] = lm[0]["path"] if lm else None
                variants.append(row)
                if len(variants) >= (s.cfg.get("max_variants_per_base") or 40):
                    break
        rec["variants"] = variants
        rec["drafters"] = drafters
        rec["projectors"] = projectors
        ok = [v for v in variants if "error" not in v]
        if ok:
            rec["specs"] = ok[0]["specs"]
            rec["specs"]["extension"] = an.extension_from_card(b) if not d.get("derivative_of") else None
            rec["specs"]["rope_scaling"] = an.reconcile_rope_scaling(ok[0].get("rope_scaling"), rec["specs"]["extension"])
            rec["specs"]["mmproj_available"] = bool(projectors)
            attach_context_plans(s, rec)
        result["bases"][b] = rec
        log("%s: %d variants, %d drafters, %d projectors from %s" % (b, len(ok), len(drafters), len(projectors), ", ".join(srcs)))
    # local files not matched to any analysed variant
    matched = {v.get("local") for rec in result["bases"].values() for v in rec.get("variants", [])}
    result["local_models"] = []
    for lo in locals_:
        m = an.match_local(lo) if lo.get("hf_hint") else None
        row = {k: lo[k] for k in ("path", "sha256", "bytes", "arch", "kind", "hf_hint") if k in lo}
        row.update(hf_match=m, in_tables=lo["path"] in matched)
        result["local_models"].append(row)
    result["hf_stats"] = dict(hf.stats)
    result["calibrations"] = cal
    write_json(os.path.join(s.work, "models.json"), result)
    s.state["models"] = os.path.join(s.work, "models.json")
    s.save()
    return result


def base_archs(variants):
    return {v.get("arch") for v in variants if "error" not in v}


def _bin(s):
    if s.cfg.get("bin_dir"):
        return s.cfg["bin_dir"]
    b = s.state.get("union_build") or (s.state.get("builds") or {}).get("base") or {}
    return b.get("bin_dir") or os.path.join(TREE_DIR, "build", "bin")


def _placement(args):
    """(n_gpu_layers, n_cpu_moe, cpu_moe, [(regex, buffer type)]) from llama.cpp placement arguments."""
    a = [str(x) for x in args]
    ngl, ncmoe, cmoe, ot = 999, 0, False, []
    i = 0
    while i < len(a):
        x, nxt = a[i], (a[i + 1] if i + 1 < len(a) else None)
        if x in ("-ngl", "--n-gpu-layers", "--gpu-layers") and nxt is not None:
            ngl = 999 if nxt in ("all", "auto", "-1") else int(nxt)
            i += 2
        elif x in ("-ncmoe", "--n-cpu-moe") and nxt is not None:
            ncmoe = int(nxt)
            i += 2
        elif x in ("-cmoe", "--cpu-moe"):
            cmoe = True
            i += 1
        elif x in ("-ot", "--override-tensor") and nxt is not None:
            for part in nxt.strip("\"'").split(","):
                if "=" in part:
                    pat, buft = part.rsplit("=", 1)
                    ot.append((re.compile(pat), buft))
            i += 2
        else:
            i += 1
    return ngl, ncmoe, cmoe, ot


def placement_bytes(h, f, args):
    """Bytes per device for llama.cpp placement arguments, resident and read per decoded token.

    Routed experts are read in the share n_expert_used / n_expert per token (uniform routing). Token and per-layer
    embedding tables are row lookups on the CPU (mmapped or read lazily), a few rows per token: counted as 'lookup',
    neither resident nor read. MTP layers load only for MTP drafting and are left out. Placement rules as llama.cpp:
    the last n_gpu_layers layers (and the output layer) on the GPU, --cpu-moe / --n-cpu-moe keep routed experts in
    RAM, and the first matching --override-tensor pattern wins."""
    ngl, ncmoe, cmoe, ot = _placement(args)
    n_main = f.get("n_main") or 0
    E, k = f.get("n_expert") or 0, f.get("n_expert_used") or 0
    act = float(k) / E if E else 1.0
    gpu_start = max(n_main + 1 - ngl, 0)
    out = dict(gpu_read=0.0, cpu_read=0.0, gpu_resident=0, cpu_resident=0, gpu_routed=0, cpu_routed=0, lookup=0)
    for t in h["tensors"]:
        name, sz = t[0], t[4]
        m = re.match(r"blk\.(\d+)\.", name)
        layer = int(m.group(1)) if m else None
        c = modelinfo.classify(name, layer, n_main)
        if c in ("mtp", "mtp_routed"):
            continue
        if c in ("token_embd", "per_layer_embd"):
            out["lookup"] += sz
            continue
        on_gpu = layer >= gpu_start if layer is not None else ngl >= 1
        if c == "routed" and (cmoe or (layer is not None and layer < ncmoe)):
            on_gpu = False
        for rx, buft in ot:
            if rx.search(name):
                on_gpu = not (buft.upper().startswith("CPU") or "HOST" in buft.upper())
                break
        dev = "gpu" if on_gpu else "cpu"
        out[dev + "_resident"] += sz
        out[dev + "_read"] += sz * (act if c == "routed" else 1.0)
        if c == "routed":
            out[dev + "_routed"] += sz
    return out


def moe_offload(s, bin_dir, sp, h, f, budget, unacc, native):
    """For a MoE that does not fit in VRAM: per KV type, the context that fits with every routed expert in RAM, and
    at each configured context the expert layers that still fit on the GPU (checked with llama.cpp's own dry run of
    that placement, `-ngl 999 -ncmoe <n>`) and the RAM those placements keep resident."""
    n_moe = f.get("moe_layers") or 0
    routed = (f.get("groups") or {}).get("routed", 0)
    if not (f.get("n_expert") and n_moe and routed and budget):
        return None
    per_layer = routed / float(n_moe)
    native = native or max(int(c) for c in s.cfg.get("moe_ctx_targets") or [0])
    out = {"expert_layers": n_moe, "expert_mib_per_layer": round(per_layer / MIB, 1), "by_kv": {}}
    for kv in ("f16", "q8_0", "q4_0"):
        base = ["-ngl", "999", "-fa", "on", "-ctk", kv, "-ctv", kv]
        sl = memory.context_slope(bin_dir, sp, base + ["-cmoe"], *s.cfg["slope_ctx_points"])
        if not sl or not sl["mib_per_token"]:
            out["by_kv"][kv] = None
            continue
        icpt = sl["context_mib_at_a"] - sl["mib_per_token"] * sl["ctx_a"]
        room = budget - sl["model_mib"] - sl["compute_mib"] - icpt - unacc
        row = {"ctx_experts_in_ram": max(0, min(native, int(room / sl["mib_per_token"]) // 256 * 256)),
               "gpu_model_mib_experts_in_ram": sl["model_mib"], "compute_mib": sl["compute_mib"],
               "mib_per_token": round(sl["mib_per_token"], 5), "context_mib_fixed": round(icpt, 1), "at_ctx": {}}
        for c in sorted({min(int(x), native) for x in s.cfg.get("moe_ctx_targets") or []}):
            if room - c * sl["mib_per_token"] < 0:
                row["at_ctx"][str(c)] = {"fits": False}
                continue
            k = min(n_moe, int((room - c * sl["mib_per_token"]) * MIB / per_layer))
            ok = None
            while k >= 0:
                pj = memory.project(bin_dir, sp, base + ["-ncmoe", n_moe - k, "-c", c])
                d = memory.gpu_device(pj)
                if not d:
                    break
                used = sum(pj["devices"][d][x] for x in ("model_mib", "context_mib", "compute_mib"))
                if used + unacc <= budget:
                    ok = {"fits": True, "expert_layers_on_gpu": k, "placement": "-ngl 999 -ncmoe %d" % (n_moe - k),
                          "gpu_mib_projected": used, "unaccounted_mib": unacc}
                    break
                k -= 1
            if ok:
                pb = placement_bytes(h, f, ["-ngl", "999", "-ncmoe", n_moe - k])
                ok["ram_resident_mib"] = round(pb["cpu_resident"] / MIB)
                ok["read_per_token_mib"] = {"gpu": round(pb["gpu_read"] / MIB, 1), "cpu": round(pb["cpu_read"] / MIB, 1)}
            row["at_ctx"][str(c)] = ok or {"fits": False, "note": "no placement passed the dry run"}
        out["by_kv"][kv] = row
    return out


def fit_row(s, an, repo, rev, g, h, f, mach, cal, dry_run=True):
    """Fit, context and speed for one variant on this machine (no download). Memory: llama.cpp's dry run on sparse
    header-only files (each shard's real header + a hole to its real size, side by side under the shard names);
    speed: calibrated or roofline (labelled)."""
    bin_dir = _bin(s)
    sp_dir = os.path.join(s.work, "sparse", repo.replace("/", "__"))
    sp = os.path.join(sp_dir, os.path.basename(g["files"][0][0]))
    shards = h.get("shard_files") if len(g["files"]) > 1 else [{"data_start": h["data_start"], "file_size": h["file_size"]}]
    if not shards or len(shards) != len(g["files"]):
        return {"note": "split GGUF: the per-shard header sizes are missing; re-read the headers"}
    try:
        memory.sparse_shard_files(an.hf, repo, rev, g["files"], shards, sp_dir)
    except (HFError, OSError) as e:
        return {"error": str(e)[:200]}
    if not dry_run:
        return {"deferred": True, "sparse_file": sp, "bytes": g["bytes"]}
    budget = mach.get("vram_budget_mib") or 0
    rows = {}
    unacc_used = 0
    ub_default = int(probe.bench_default(bin_dir, "-ub") or 0)
    from .runtune import ub_ladder
    ubs = ub_ladder(bin_dir, s.cfg.get("ub_lowest") or 64, s.cfg.get("kv_slope_ub"))
    for kv in ("f16", "q8_0", "q4_0"):
        sl = memory.context_slope(bin_dir, sp, ["-ngl", "999", "-fa", "on", "-ctk", kv, "-ctv", kv], *s.cfg["slope_ctx_points"])
        if not sl:
            rows[kv] = None
            continue
        room = budget - sl["model_mib"] - sl["compute_mib"] - (sl["context_mib_at_a"] - sl["mib_per_token"] * sl["ctx_a"])
        # the compute buffer shrinks with the ubatch: the same dry run per ubatch of the ladder (prefill gets slower)
        compute_by_ub = {ub_default: sl["compute_mib"]}
        for ub in ubs:
            if ub not in compute_by_ub:
                pj = memory.project(bin_dir, sp, ["-ngl", "999", "-fa", "on", "-ctk", kv, "-ctv", kv, "-c", s.cfg["slope_ctx_points"][-1], "-ub", ub, "-b", max(ub, 2048)])
                d = memory.gpu_device(pj)
                if d:
                    compute_by_ub[ub] = pj["devices"][d]["compute_mib"]
        un_rows = _unaccounted(s, f)
        ph = next((c for c in cal if c.get("kind") == "phantom" and c.get("repo") == repo and c.get("unaccounted_mib") is not None), None)
        if ph:
            unacc, unacc_src = ph["unaccounted_mib"], "measured on the phantom of %s %s" % (ph["repo"], ph["quant"])
        elif un_rows:
            unacc, unacc_src = max(c.get("unaccounted_mib") or 0 for c in un_rows), "run tuning, same architecture"
        else:
            cb, lvl = estimate.pick_calibration(cal, f)
            unacc = (cb or {}).get("unaccounted_mib") or 0
            unacc_src = "build-tuning reference run of %s (%s)" % (cb["model"], lvl) if cb and cb.get("unaccounted_mib") is not None else "none measured"
        room -= unacc
        unacc_used = unacc
        ctx = int(room / sl["mib_per_token"]) // 256 * 256 if sl["mib_per_token"] else 0
        native = f.get("native_ctx") or ctx
        by_ub = {}
        for ub, comp in compute_by_ub.items():
            c = int((room + sl["compute_mib"] - comp) / sl["mib_per_token"]) // 256 * 256 if sl["mib_per_token"] else 0
            by_ub[ub] = max(0, min(c, native))
        # the largest context; on a tie (native cap) the largest ubatch (fastest prefill)
        best_ub = max(by_ub, key=lambda u: (by_ub[u], u)) if by_ub else ub_default
        rows[kv] = {"vram_only_ctx": by_ub.get(best_ub, max(0, min(ctx, native))), "ub": best_ub,
                    "vram_only_ctx_by_ub": {str(u): by_ub[u] for u in sorted(by_ub, reverse=True)},
                    "model_mib_gpu": sl["model_mib"], "mib_per_token": round(sl["mib_per_token"], 5),
                    "compute_mib": compute_by_ub.get(best_ub, sl["compute_mib"]), "compute_mib_by_ub": {str(u): compute_by_ub[u] for u in sorted(compute_by_ub, reverse=True)},
                    "unaccounted_mib_used": unacc, "unaccounted_source": unacc_src}
    # a run tuning of this very file (its phantom, or the real file) has verified context limits: those win
    for name_, path_ in (s.state.get("runtune") or {}).items():
        rt = read_json(path_) or {}
        same_local = bool(g.get("local") and rt.get("path") and os.path.realpath(rt["path"]) == os.path.realpath(g["local"]))
        if same_local or (rt.get("repo") == repo and rt.get("quant") and os.path.basename(g["files"][0][0]).find(rt["quant"]) >= 0):
            for c in (rt.get("stages") or {}).get("C", []):
                v = c.get("verified") or {}
                kv = c["point"]["kv"]
                if v.get("ctx") and kv in rows and rows[kv] is not None and v["ctx"] > (rows[kv].get("verified_ctx") or 0):
                    rows[kv]["verified_ctx"] = v["ctx"]
                    rows[kv]["verified_ub"] = c["point"]["ub"]
                    rows[kv]["verified_at"] = "ub %s, %s; decode %s tok/s at that depth (%s run tuning)" % (
                        c["point"]["ub"], v.get("ctx_kind"), v.get("tg"), rt.get("kind") or "real")
            for kv, r in rows.items():
                if r and r.get("verified_ctx"):
                    r["computed_vram_only_ctx"] = r["vram_only_ctx"]
                    r["computed_ub"] = r.get("ub")
                    r["vram_only_ctx"] = r["verified_ctx"]
                    r["ub"] = r.get("verified_ub", r.get("ub"))
    min_ctx = config.min_ctx(s.cfg, (s.state.get("_base_of") or {}).get(repo))
    fits_vram = any(r and r["vram_only_ctx"] >= min_ctx for r in rows.values())
    tier = "vram" if fits_vram else "vram+ram"
    ram_budget = mach.get("ram_budget_bytes") or 0
    grp = f.get("groups") or {}
    # resident weights: the embedding tables are row lookups and MTP layers load only for drafting
    resident = g["bytes"] - sum(grp.get(c, 0) for c in ("token_embd", "per_layer_embd", "mtp", "mtp_routed"))
    if not fits_vram and ram_budget and resident > ram_budget + budget * MIB:
        tier = "ssd (mmap paging today; O_DIRECT tier planned)"
    moe = moe_offload(s, bin_dir, sp, h, f, budget, unacc_used, f.get("native_ctx")) if (f.get("n_expert") and not fits_vram) else None
    E_, k_ = f.get("n_expert") or 0, f.get("n_expert_used") or 0
    act = float(k_) / E_ if E_ else 1.0
    # speed: a phantom measurement of this very file wins; else a calibration of the same base model; else same arch
    fname = os.path.basename(g["files"][0][0])
    mine = [c for c in cal if c.get("repo") == repo and c.get("quant") and fname.find(c["quant"]) >= 0]
    if g.get("local"):
        mine += [c for c in cal if c.get("path") and os.path.realpath(c["path"]) == os.path.realpath(g["local"]) and c not in mine]
    exact = next((c for c in mine if c.get("e_gpu_decode") and c.get("placement_kind", "vram") == "vram"), None)
    exact_spill = next((c for c in mine if c.get("placement_kind") == "spill"), None)
    base_ = (s.state.get("_base_of", {}) or {}).get(repo)
    same_base = [c for c in cal if c.get("base") and c.get("base") == base_ and c.get("e_gpu_decode")]
    # measured spill runs of the same base model calibrate the CPU part: the same dominant weight type first (CPU
    # kernels differ a lot per type), then the nearest file size
    dom = estimate.calib_key(f).get("dom_type")
    spill_cal = sorted([c for c in cal if c.get("base") and c.get("base") == base_ and c.get("e_cpu_decode") and c not in mine],
                       key=lambda c: ((c.get("key") or {}).get("dom_type") != dom, abs((c.get("file_bytes") or 0) - g["bytes"])))
    calib, level = (exact, "this file, measured on its phantom") if exact else \
        ((same_base[0], "same base model, measured on a phantom") if same_base else estimate.pick_calibration(cal, f))
    bw = (mach.get("vram_read_gbps") or 0) * 1e9
    q8 = rows.get("q8_0") or rows.get("f16") or {}
    speed = None
    if fits_vram and bw:
        w = (q8.get("model_mib_gpu") or 0) * MIB
        if E_ or grp.get("per_layer_embd"):
            w = placement_bytes(h, f, ["-ngl", "999"])["gpu_read"]
        e = (calib or {}).get("e_gpu_decode")
        if exact:
            speed = {"decode_tps_short": exact["tg"], "prefill_tps": exact.get("pp"),
                     "kind": "measured on the downloaded file (run tuning)" if exact.get("kind") != "phantom" else
                             "measured on the phantom of this file (%s)" % ("measure-variants" if exact.get("placement_kind") else "run tuning")}
        else:
            speed = {"decode_tps_short": round(bw * (e or 1.0) / w, 1) if w else None,
                     "kind": "estimated: calibrated with %s (%s)" % (calib["model"], level) if e else "estimated: roofline upper bound (uncalibrated)"}
    elif bw:
        # partial offload: llama.cpp's own fit decides the split; GPU part calibrated, CPU part at measured RAM speed
        # llama.cpp's fit does not see the VRAM it does not account for (measured) nor our margin: pass both as its target
        place, fr = probe.fitted_placement(bin_dir, sp, min_ctx, _fit_margin_mib(rows, mach))
        pj = memory.project(bin_dir, sp, place + ["-fa", "on"]) if place else None
        d = memory.gpu_device(pj) if pj else None
        ram_bw = (mach.get("ram_read_gbps_all") or 0) * 1e9
        if d and ram_bw:
            wg = pj["devices"][d]["model_mib"] * MIB
            wc = max(0, g["bytes"] - wg - f["groups"].get("token_embd", 0))
            rg, rc = wg, wc
            if E_ or grp.get("per_layer_embd"):
                # a MoE reads only the routed experts it picks, and the lookup tables only a few rows per token
                pb = placement_bytes(h, f, place)
                rg, rc, wc = pb["gpu_read"], pb["cpu_read"], pb["cpu_resident"]
            e = (calib or {}).get("e_gpu_decode") or 1.0
            ec = spill_cal[0]["e_cpu_decode"] if spill_cal else 1.0
            t = rg / (bw * e) + rc / (ram_bw * ec)
            if moe:
                # experts placed in RAM beyond the RAM budget (e.g. a cgroup memory limit, which counts the page cache
                # of the mapped file) do not stay resident: that share of the CPU experts is read from the SSD again
                # (mmap paging) whenever a token routes to it
                # the paging rate fitted from measured overflow runs (sweep) wins over the profile's mmap probe;
                # this file's own runs are left out when others exist, so its estimate stays a prediction
                pag = [c for c in cal if c.get("ssd_paging_gbps")]
                pag = [c for c in pag if c.get("base") == base_ and c not in mine] or [c for c in pag if c not in mine] or pag
                rates_cal = sorted(c["ssd_paging_gbps"] for c in pag)
                if rates_cal:
                    ssd_gbps = rates_cal[len(rates_cal) // 2]
                    ssd_src = "fitted from %d measured overflow run(s)" % len(rates_cal)
                else:
                    ssd_gbps = (prof_ssd(s) or {}).get("mmap_random_gbps")
                    ssd_src = "profile mmap random-read probe"
                for kv_row in moe["by_kv"].values():
                    for v in (kv_row or {}).get("at_ctx", {}).values():
                        if v.get("read_per_token_mib"):
                            res_b = (v.get("ram_resident_mib") or 0) * MIB
                            over = max(0, res_b - ram_budget) if ram_budget else 0
                            frac = over / res_b if res_b else 0.0
                            cpu_b = v["read_per_token_mib"]["cpu"] * MIB
                            tt = v["read_per_token_mib"]["gpu"] * MIB / (bw * e) + cpu_b * (1 - frac) / (ram_bw * ec)
                            if frac:
                                v["ram_overflow_mib"] = round(over / MIB)
                                v["ssd_paged_share"] = round(frac, 3)
                                if ssd_gbps:
                                    tt += cpu_b * frac / (ssd_gbps * 1e9)
                                    v["ssd_gbps_used"], v["ssd_rate_source"] = ssd_gbps, ssd_src
                                else:
                                    v["ssd_note"] = "SSD paging rate not measured (detect --measure full): estimate leaves it out"
                            v["decode_tps_short_estimate"] = round(1 / tt, 1) if tt else None
            speed = {"decode_tps_short": round(1 / t, 1), "placement": " ".join(place),
                     "gpu_weights_mib": round(wg / MIB), "cpu_weights_mib": round(wc / MIB),
                     "read_per_token_mib": {"gpu": round(rg / MIB, 1), "cpu": round(rc / MIB, 1)},
                     "kind": "estimated: GPU part %s, CPU part %s" % (
                         "calibrated with %s" % calib["model"] if calib else "roofline",
                         "calibrated with the measured spill run of %s %s (e_cpu %.2f)" % (spill_cal[0]["repo"], spill_cal[0]["quant"], ec)
                         if spill_cal else "at the measured RAM streaming rate (uncalibrated)")}
            if exact_spill:
                speed.update({"decode_tps_short": exact_spill["tg"], "prefill_tps": exact_spill.get("pp"),
                              "placement_measured": exact_spill.get("placement"), "estimate_before_measuring": round(1 / t, 1),
                              "kind": "measured on the phantom of this file (llama.cpp's fitted placement at %s tokens)" % exact_spill.get("ctx")})
    if tier.startswith("ssd") and bw:
        # weights beyond RAM are read from the SSD every token: today through mmap paging, later through the
        # planned O_DIRECT tier; both rates come from the profile's SSD probe on the model storage path
        ssd = (prof_ssd(s) or {})
        ram_b = ram_budget or 0
        spill = max(0, resident - budget * MIB - ram_b)
        rates = {"mmap_random_today": ssd.get("mmap_random_gbps"), "pread_random_planned_odirect": ssd.get("pread_random_gbps")}
        # the GPU and RAM part of the partial-offload estimate above still apply: the SSD term adds to them
        t_rest = 1.0 / speed["decode_tps_short"] if (speed or {}).get("decode_tps_short") else 0.0
        sp_rows = {}
        for k, r in rates.items():
            if r:
                # the spilled bytes are routed experts for a MoE: a token reads its active share of them
                t = spill * act / (r * 1e9)
                sp_rows[k] = {"decode_tps_upper_bound": round(1 / t, 2) if t else None, "ssd_gbps": r,
                              "decode_tps_with_gpu_ram_part": round(1 / (t + t_rest), 1) if t_rest and (t + t_rest) else None}
            else:
                sp_rows[k] = {"decode_tps_upper_bound": None, "note": "rate not measured (detect --measure full measures mmap patterns)"}
        speed = dict(speed or {}, ssd_tier=sp_rows, spill_bytes=spill,
                     kind=((speed or {}).get("kind", "") + "; ssd_tier: the SSD term alone (upper bound) and added to the GPU and "
                           "RAM part; 'planned' needs the O_DIRECT tier (later phase)").lstrip("; "))
        today = sp_rows.get("mmap_random_today", {}).get("decode_tps_with_gpu_ram_part")
        if today:
            speed["decode_tps_short"] = today
    return {"tier": tier, "ctx_by_kv": rows, "speed": speed, "sparse_file": sp, "moe_offload": moe,
            "memory_source": "llama-fit-params dry run on sparse header-only files"}


def attach_context_plans(s, rec):
    """Put the long-context plan (flow.context_plan) into the fit of every variant of base `rec` whose local file has a run-tuning
    record with KV slopes. Called once the base's card extension is known (analyse) and after a refit; nothing else is needed,
    so `models` carries the plan without `--refit`."""
    from . import flow
    ext = (rec.get("specs") or {}).get("extension")
    for v in rec.get("variants", []):
        if "error" in v or not v.get("local") or not v.get("fit"):
            continue
        name, rt = flow.local_record(s, v["local"])
        if not (rt or {}).get("kv_slopes"):
            continue
        try:
            facts = modelinfo.facts_from_header(gguf.read_local(v["local"]))
        except (OSError, ValueError, EOFError, KeyError):
            continue
        v["fit"]["context_plan"] = flow.context_plan(s, name, facts, rt, ext, path=v["local"])


def _fit_margin_mib(rows, mach):
    """Free VRAM llama.cpp's fit must leave: the measured unaccounted VRAM plus the configured margin."""
    un = max([(r or {}).get("unaccounted_mib_used") or 0 for r in (rows or {}).values()] or [0])
    free, budget = mach.get("vram_free_mib") or 0, mach.get("vram_budget_mib") or 0
    return int(un + max(0, free - budget))


def prof_ssd(s):
    """SSD rates measured by hwdetect on the model storage path (quick: pread; full: also mmap patterns)."""
    m = ((s.profile() or {}).get("measurements") or {}).get("ssd") or {}
    g = m.get("gbps") or {}
    mm = next((v for k, v in g.items() if "mmap" in k and "random" in k.lower()), None)
    pr = m.get("cold_random_1mib_8threads_gbps") or next((v for k, v in g.items() if "pread" in k and "random" in k.lower()), None)
    # the planned O_DIRECT tier reads like bench/paths does: O_DIRECT into pinned buffers, 4 readers
    od = (((s.profile() or {}).get("measurements") or {}).get("paths") or {}).get("gbps", {}).get("SSD->RAM O_DIRECT 4 threads")
    return {"mmap_random_gbps": mm, "pread_random_gbps": od or pr, "file": m.get("file"),
            "planned_rate_source": "bench/paths O_DIRECT 4 threads" if od else "random pread"}


def _unaccounted(s, f):
    """Measured unaccounted VRAM rows of models of the same calibration class (from run tuning)."""
    out = []
    k = estimate.calib_key(f)
    for name, path in (s.state.get("runtune") or {}).items():
        rec = read_json(path) or {}
        mp = _model_file(s, rec)
        if not mp:
            continue
        fk = estimate.calib_key(modelinfo.facts_from_header(gguf.read_local(mp)))
        if fk.get("arch") != k.get("arch"):
            continue
        out += [p for p in (rec.get("stages") or {}).get("A", []) if p.get("unaccounted_mib") is not None]
    return out


# ------------------------------------------------------------------------------------------------ recommendation
def rank_variants(rec, priority, min_ctx):
    rows = [v for v in rec.get("variants", []) if "error" not in v and v.get("fit") and v.get("supported")]

    def ctx_of(v):
        return max([(r or {}).get("vram_only_ctx", 0) for r in ((v["fit"].get("ctx_by_kv") or {}).values())] or [0])

    def tier_rank(v):
        t = v["fit"].get("tier") or ""
        return 0 if t == "vram" else (1 if t.startswith("vram+ram") else 2)

    def q(v):
        return (v.get("quality_proxy") or {}).get("bpw_matmul") or 0

    def spd(v):
        return ((v["fit"].get("speed") or {}).get("decode_tps_short")) or 0
    ok = [v for v in rows if ctx_of(v) >= min_ctx or tier_rank(v) > 0]
    if priority == "speed":
        def key(v): return (tier_rank(v), -spd(v), -q(v))
    elif priority == "context":
        def key(v): return (tier_rank(v), -ctx_of(v), -q(v))
    else:
        def key(v): return (tier_rank(v), -q(v), -spd(v))
    ranked = sorted(ok, key=key)
    return ranked, [v for v in rows if v not in ok]


def refit(s):
    """Second pass: the dry-run projections for variants analysed with defer_fit (needs the GPU, run it alone)."""
    mj = read_json(s.state.get("models", ""))
    prof = s.profile()
    mach = estimate.machine(prof or {}, s.state.get("caps"), s.cfg.get("vram_margin_frac"), _ram(s))
    cal = calibrations(s)
    hf = _hf(s)
    an = models.Analyzer(hf, s.work, TREE_DIR, s.ui)
    s.state["_base_of"] = {v["repo"]: b for b, r in mj["bases"].items() for v in r.get("variants", []) if "repo" in v}
    for base, rec in mj["bases"].items():
        for v in rec.get("variants", []):
            if "error" in v or (not (v.get("fit") or {}).get("deferred") and not s.cfg.get("refit_all", True)):
                continue
            g = {"files": [(p_, None, None) for p_ in v["files"]], "bytes": v["bytes"], "local": v.get("local")}
            h = an.remote_header(v["repo"], v["revision"], [(p_, None, None) for p_ in v["files"]])
            f = modelinfo.facts_from_header(h)
            g["files"] = [(v["files"][0], h["file_size"], None)] if len(v["files"]) == 1 else g["files"]
            v["fit"] = fit_row(s, an, v["repo"], v["revision"], g, h, f, mach, cal, dry_run=True)
        attach_context_plans(s, rec)
    mj["calibrations"] = cal
    mj["refit_at"] = now_iso()
    write_json(s.state["models"], mj)
    return mj


def make_phantoms(s, phantom_dir, priorities=None, write=True):
    """Phantom targets for the recommended (not downloaded) variant of each base, per priority, so the build and run
    tuning can measure them without the weights. Disk: each phantom costs its file size and is written only while free
    disk stays above disk_floor_gib + phantom_reserve_gib; measuring steps rewrite missing phantoms (ensure_phantoms)
    and delete them right after measuring (drop_phantoms)."""
    rec = read_json(s.state.get("recommendation", "")) or {}
    mj = read_json(s.state.get("models", "")) or {}
    hf = _hf(s)
    an = models.Analyzer(hf, s.work, TREE_DIR, s.ui)
    out = []
    only = s.cfg.get("phantom_bases")          # optional: limit phantoms to these bases
    for base, r in (rec.get("bases") or {}).items():
        if only and base not in only:
            continue
        seen = set()
        for pr, x in (r.get("by_priority") or {}).items():
            if (priorities and pr not in priorities) or "variant" not in x:
                continue
            v = x["variant"]
            key = (v["repo"], v["quant"])
            if key in seen or v.get("local"):
                continue
            seen.add(key)
            if len(v["files"]) != 1:
                log("phantom of a split GGUF not supported yet: %s %s" % key)
                continue
            size = None
            for vv in (mj.get("bases", {}).get(base, {}).get("variants") or []):
                if vv.get("repo") == v["repo"] and vv.get("quant") == v["quant"]:
                    size = vv.get("bytes")
            h = an.remote_header(v["repo"], v["revision"], [(v["files"][0], size, None)])
            src = RemoteSource(hf, v["repo"], v["files"][0], v["revision"], h["file_size"])
            path = os.path.join(phantom_dir, "%s__%s.phantom.gguf" % (v["repo"].replace("/", "__"), v["quant"]))
            if write and not os.path.exists(path):
                phantom.write_phantom(src, h, path, s.cfg)
            name = "%s-%s" % (base.split("/")[-1].lower(), v["quant"].lower())
            out.append({"name": name, "path": path, "kind": "phantom", "repo": v["repo"], "revision": v["revision"],
                        "quant": v["quant"], "base": base, "priority": pr, "file": v["files"][0], "bytes": v["bytes"]})
    s.state["phantom_targets"] = out
    s.save()
    return out


def ensure_phantoms(s, only_paths=None):
    """Rewrite missing phantom files of the session's phantom targets (they are deleted after each measuring step)."""
    targets = [t for t in s.state.get("phantom_targets", []) if not only_paths or os.path.realpath(t["path"]) in only_paths]
    missing = [t for t in targets if not os.path.exists(t["path"])]
    if not missing:
        return []
    hf = _hf(s)
    an = models.Analyzer(hf, s.work, TREE_DIR, s.ui)
    for t in missing:
        if not t.get("file"):
            raise SystemExit("phantom target %s has no source file recorded; run the phantoms step again" % t["name"])
        h = an.remote_header(t["repo"], t["revision"], [(t["file"], t.get("bytes"), None)])
        src = RemoteSource(hf, t["repo"], t["file"], t["revision"], h["file_size"])
        phantom.write_phantom(src, h, t["path"], s.cfg)
        log("phantom rewritten for measuring: %s" % t["path"])
    return missing


def drop_phantoms(s):
    """Delete the phantom files right after measuring (unless keep_phantoms)."""
    if s.cfg.get("keep_phantoms"):
        return
    for t in s.state.get("phantom_targets", []):
        if os.path.exists(t["path"]):
            os.remove(t["path"])
            log("phantom deleted after measuring: %s" % t["path"])


# ------------------------------------------------------------------------------------------------ variant measurement
def _find_variant(mj, pick):
    """'<base or repo>:<quant>' or '<quant>' -> (base, variant)."""
    who, _, quant = pick.rpartition(":")
    for base, r in (mj.get("bases") or {}).items():
        for v in r.get("variants", []):
            if v.get("quant") == quant and (not who or who in (base, v.get("repo"))):
                return base, v
    return None, None


def measure_variants(s, picks=None):
    """Phantom measurement of chosen variants that are not downloaded: one phantom at a time (written, measured,
    deleted). A variant that fits the VRAM tier runs all on the GPU at its fit's ubatch and KV type; a variant that
    does not runs at llama.cpp's own fitted placement (weights split VRAM/RAM) at measure_ctx. The results calibrate
    the estimator: GPU decode efficiency, and the CPU part's efficiency against the measured RAM read rate."""
    from . import runtune
    mj = read_json(s.state.get("models", "")) or {}
    picks = list(picks or s.cfg.get("measure_variants") or [])
    if not picks:
        log("measure-variants: nothing to measure (config measure_variants or --variants)")
        return []
    prof = s.profile() or {}
    mach = estimate.machine(prof, s.state.get("caps"), s.cfg.get("vram_margin_frac"), _ram(s))
    bw, ram_bw = (mach.get("vram_read_gbps") or 0) * 1e9, (mach.get("ram_read_gbps_all") or 0) * 1e9
    bin_dir = _bin(s)
    hf = _hf(s)
    an = models.Analyzer(hf, s.work, TREE_DIR, s.ui)
    th, th_why = probe.threads_rule(prof)
    out_path = os.path.join(s.work, "variant_measure.json")
    res = read_json(out_path) or {"runs": []}
    wd = os.path.join(s.work, "phantom")
    os.makedirs(wd, exist_ok=True)
    cal = calibrations(s)
    for pick in picks:
        base, v = _find_variant(mj, pick)
        if not v:
            log("measure-variants: %s not in the analysed variants" % pick)
            continue
        if v.get("local"):
            log("measure-variants: %s is downloaded; tune it with tune-run instead" % pick)
            continue
        ph = os.path.join(wd, "%s__%s.phantom.gguf" % (v["repo"].replace("/", "__"), v["quant"]))
        ok_disk, free_b, keep_b = phantom.fits_disk(ph, v["bytes"], s.cfg)
        if len(v["files"]) != 1 or not ok_disk:
            log("measure-variants: %s skipped (%s)" % (pick, "split GGUF" if len(v["files"]) != 1 else
                "%.1f GiB phantom would leave %.1f GiB free, below disk_floor_gib + phantom_reserve_gib = %.1f GiB" % (
                    v["bytes"] / GIB, (free_b - v["bytes"]) / GIB, keep_b / GIB)))
            continue
        fit = v.get("fit") or {}
        h = an.remote_header(v["repo"], v["revision"], [(v["files"][0], v["bytes"], None)])
        f = modelinfo.facts_from_header(h)
        src = RemoteSource(hf, v["repo"], v["files"][0], v["revision"], h["file_size"])
        phantom.write_phantom(src, h, ph, s.cfg)
        from . import store
        store.register_phantom(ph, {"sha256": (v.get("sha256") or [None])[0], "repo": v["repo"], "revision": v["revision"],
                                    "quant": v["quant"], "arch": v.get("arch"), "phantom_of": v["files"][0]})
        name = "%s-%s" % (base.split("/")[-1].lower(), v["quant"].lower())
        min_ctx = config.min_ctx(s.cfg, base)
        ctx = min_ctx if s.cfg.get("measure_ctx") in (None, "auto") else int(s.cfg["measure_ctx"])
        rows = [(kv, r) for kv, r in (fit.get("ctx_by_kv") or {}).items() if r and r.get("vram_only_ctx", 0) >= min_ctx]
        try:
            if fit.get("tier") == "vram" and rows:
                kv, r = max(rows, key=lambda x: (runtune._bits(x[0]) or 0))
                pargs = ["-ngl", "999", "-fa", "on", "-ub", r["ub"], "-b", max(r["ub"], 2048), "-ctk", kv, "-ctv", kv]
                args = pargs + ["-t", th]
                kind, place = "vram", "-ngl 999 -ub %s -ctk %s -ctv %s" % (r["ub"], kv, kv)
            else:
                pl, fr = probe.fitted_placement(bin_dir, ph, ctx, _fit_margin_mib(fit.get("ctx_by_kv"), mach))
                keep, i = [], 0
                while i < len(pl):
                    if pl[i] in ("-ngl", "-ot", "--n-gpu-layers", "--override-tensor", "-ncmoe", "--n-cpu-moe"):
                        keep += [pl[i], pl[i + 1]]
                        i += 2
                    else:
                        i += 1
                if not keep:
                    log("measure-variants: llama.cpp found no placement for %s at %d tokens" % (pick, ctx))
                    continue
                pargs = keep + ["-fa", "on"]
                args = pargs + ["-t", th]
                kind, place = "spill", " ".join(str(a) for a in keep)
            tries = 0
            while True:
                quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
                x = runtune.run_bench(bin_dir, ph, args, {}, wd, "measure_%s_%s" % (name, kind), reps=s.cfg.get("bench_reps") or 3,
                                      prompt=s.cfg["bench_prompt"], gen=s.cfg["bench_gen"])
                # out of memory at the fitted placement: one layer fewer on the GPU per retry
                if x["failure"] != "oom" or kind != "spill" or "-ngl" not in pargs or tries >= (s.cfg.get("oom_retries") or 0):
                    break
                i = pargs.index("-ngl")
                if not str(pargs[i + 1]).isdigit() or int(pargs[i + 1]) <= 1:
                    break
                pargs[i + 1] = int(pargs[i + 1]) - 1
                args = pargs + ["-t", th]
                place = " ".join(str(a) for a in pargs if a not in ("-fa", "on"))
                tries += 1
                log("measure-variants: %s out of memory; retry with %s" % (pick, place))
            pj = memory.project(bin_dir, ph, pargs + ["-c", s.cfg["bench_prompt"] + s.cfg["bench_gen"]])
            d = memory.gpu_device(pj)
            wg = pj["devices"][d]["model_mib"] * MIB if d else 0
            wc = max(0, v["bytes"] - wg - (f.get("groups") or {}).get("token_embd", 0))
            entry = {"model": name, "repo": v["repo"], "quant": v["quant"], "base": base, "file_bytes": v["bytes"],
                     "key": estimate.calib_key(f), "placement_kind": kind, "placement": place, "ctx": ctx if kind == "spill" else None,
                     "threads": th, "threads_rule": th_why, "at": now_iso(), "gpu_weights_mib": round(wg / MIB), "cpu_weights_mib": round(wc / MIB),
                     "tg": x["tg"], "tg_sd": x["tg_sd"], "pp": x["pp"], "pp_sd": x["pp_sd"], "vram_peak_mib": x["vram_peak_mib"],
                     "failure": x["failure"], "gpu_power": x.get("gpu_power"), "log": os.path.join(wd, "measure_%s_%s.log" % (name, kind)),
                     "store_ids": x.get("store_ids")}
            if x["tg"] and bw and kind == "vram" and wg:
                entry["e_gpu_decode"] = round(x["tg"] * wg / bw, 4)
            if x["tg"] and bw and ram_bw and kind == "spill" and wc:
                same = [c for c in cal if c.get("base") == base and c.get("e_gpu_decode")]
                eg = same[0]["e_gpu_decode"] if same else 1.0
                t_cpu = 1.0 / x["tg"] - wg / (bw * eg)
                entry["e_cpu_decode"] = round(wc / (ram_bw * t_cpu), 4) if t_cpu > 0 else None
                entry["e_gpu_decode_used"] = eg
            res["runs"] = [r_ for r_ in res["runs"] if not (r_["repo"] == v["repo"] and r_["quant"] == v["quant"] and r_["placement_kind"] == kind)]
            res["runs"].append(entry)
            log("measured %s (%s, %s): tg %s pp %s tok/s%s" % (pick, kind, place, x["tg"], x["pp"],
                ("; e_cpu %s" % entry.get("e_cpu_decode")) if kind == "spill" else ("; e_gpu %s" % entry.get("e_gpu_decode"))))
        finally:
            if os.path.exists(ph) and not s.cfg.get("keep_phantoms"):
                os.remove(ph)
        res["at"] = now_iso()
        write_json(out_path, res)
        s.state["variant_measure"] = out_path
        s.save()
    return res["runs"]
