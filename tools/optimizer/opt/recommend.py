"""Joint recommendation per base model: the variant, the build and the run presets for this machine, with reasons
and rejected alternatives. Every number comes from the models step (llama.cpp dry runs, measured calibration) and
the build tuning; each field says whether it is measured, estimated or inferred."""
import os

from . import buildopts, capabilities, config, gguf, modelinfo, probe
from .common import GIB, TREE_DIR, log, now_iso, read_json, write_json
from .modelsflow import rank_variants


def _ctx_of(v):
    return max([(r or {}).get("vram_only_ctx", 0) for r in ((v.get("fit") or {}).get("ctx_by_kv") or {}).values()] or [0])


def build_for_variant(s, v, bt):
    """Coverage the variant needs (rules on its header facts) + the speed options decided by measurement on the most
    similar measured model (same architecture first)."""
    caps = capabilities.server_caps(_bin(s))
    fa = buildopts.fa_head_dims(TREE_DIR)
    specs = v.get("specs") or {}
    facts = {"head_dim_k": (specs.get("head_dim") or [None, None])[0], "head_dim_v": (specs.get("head_dim") or [None, None])[1]}
    kvs = buildopts.kv_candidates(caps.get("kv_types") or [], facts, fa, probe.kv_bits)
    pairs = ["%s-%s" % (k, k) for k in kvs]
    fp4 = [t for t in (v.get("types") or {}) if t in buildopts.FP4_TYPES]
    cov = {"GGML_CUDA_FA_QUANTS": {"value": ";".join(pairs), "why": "head dims %s -> FA K/V types %s (rule)" % (specs.get("head_dim"), kvs)},
           "weight_types": {"value": sorted(v.get("types") or {}), "why": "tensor types in the header (rule: every type must have a CUDA path)"},
           "fp4_arch": {"value": bool(fp4), "why": ("FP4 tensors %s need an architecture-specific ('a'/'f') target" % fp4) if fp4 else "no FP4 tensors"}}
    speed = {}
    dec = (bt or {}).get("decision") or {}
    for vid, d in (dec.get("variants") or {}).items():
        same = [m for m in d["per_model"] if (v.get("arch") or "") and m in (bt.get("arch_of") or {}) and bt["arch_of"][m] == v["arch"]]
        speed[vid] = {"verdict": d["verdict"], "evidence": "measured on %s" % (", ".join(same) if same else ", ".join(d["per_model"])),
                      "kind": "inferred from a same-architecture model measured here" if same else "inferred from other models measured here"}
    return {"coverage": cov, "speed": speed}


def _bin(s):
    b = s.state.get("union_build") or (s.state.get("builds") or {}).get("base") or {}
    return b.get("bin_dir")


def two_device_suggestion(s, mj, prof):
    """A second GPU (an integrated one here) that the main model cannot usefully share: suggest a second, small model
    on it. Plan only. The candidate is the smallest supported variant among the user's own models that fits the
    second device's memory share; the backend it needs is checked against the tree's options and the installed SDKs."""
    gpus = prof.get("gpus") or []
    second = [g for g in gpus if g.get("integrated")]
    main = [g for g in gpus if g.get("vendor") == "NVIDIA" and not g.get("integrated")]
    if not second or not main:
        return None
    g = second[0]
    mem = ((g.get("reported") or {}).get("memories") or [{}])[0].get("total_bytes") or 0
    budget = min(mem, ((s.state.get("caps") or {}).get("ram_gib") or mem / GIB) * GIB)
    rows = []
    for base, rec in (mj.get("bases") or {}).items():
        for v in rec.get("variants", []):
            if "error" not in v and v.get("supported") and v.get("bytes") and v["bytes"] < budget / 4:
                rows.append((v["bytes"], base, v["quant"], v["repo"]))
    rows.sort()
    sdk = prof.get("sdks") or {}
    vk = bool(sdk.get("vulkan_icds") or (sdk.get("vulkan") or {}).get("icds"))
    ocl = bool((sdk.get("opencl") or {}).get("icds") or sdk.get("opencl_icds"))
    return {"device": g.get("name"), "memory_bytes": mem, "status": "plan only (nothing runs on this device in this phase)",
            "candidates": [{"base": b, "quant": q, "repo": r, "bytes": n} for n, b, q, r in rows[:3]],
            "backends": {"GGML_VULKAN": "ICD present" if vk else "no ICD found", "GGML_OPENCL": "ICD present" if ocl else "no ICD found"},
            "why": "the main model runs entirely on %s; a second model on %s serves another request stream at the same time"
                   % (main[0].get("name"), g.get("name"))}


def _context_plan(s, local, targets, extension=None):
    """The long-context plan (flow.context_plan) of the local file `local`, when a run-tuning record of that file holds KV
    slopes; None otherwise (no local file, or no record). A model without slopes is not an error here."""
    if not local:
        return None
    from . import flow
    facts, ext, name, rec = None, extension, None, None
    for t in targets or []:
        if os.path.realpath(t["path"]) == os.path.realpath(local):
            facts, ext = t.get("facts"), ext or t.get("extension")
    name, rec = flow.local_record(s, local)
    if not (rec or {}).get("kv_slopes"):
        return None
    facts = facts or modelinfo.facts_from_header(gguf.read_local(local))
    return flow.context_plan(s, name, facts, rec, ext, path=local)


def run(s, priorities=None, targets=None):
    mj = read_json(s.state.get("models", "")) or {}
    bt = read_json(s.state.get("buildtune", "")) or {}
    priorities = priorities or s.cfg.get("priorities") or [s.cfg.get("priority") or "quality"]
    out = {"at": now_iso(), "bases": {}, "warnings": []}
    for base, rec in (mj.get("bases") or {}).items():
        per = {}
        for pr in priorities:
            ranked, rejected = rank_variants(rec, pr, config.min_ctx(s.cfg, base))
            if not ranked:
                if not rec.get("variants"):
                    per[pr] = {"error": "no GGUF variant in the chosen sources (%s)" % ", ".join(rec.get("sources") or [])}
                else:
                    per[pr] = {"error": "no supported variant fits; nearest: %s" % [(x["quant"], (x.get("fit") or {}).get("tier")) for x in rejected[:3]]}
                continue
            best = ranked[0]
            alt = ranked[1:4]
            ctx = (best.get("fit") or {}).get("ctx_by_kv") or {}
            presets = []
            for kv, r in ctx.items():
                if r and r.get("vram_only_ctx"):
                    presets.append({"kv": kv, "ctx": r["vram_only_ctx"], "kind": "estimated (dry-run memory + measured overhead of the same architecture)"})
            draft = []
            if best.get("nextn"):
                draft.append({"kind": "MTP in the file (%d nextn layer)" % best["nextn"], "status": "unmeasured until download"})
            for d in rec.get("drafters", []):
                draft.append({"repo": d["repo"], "quant": d["quant"], "arch": d["arch"], "spec_type": d.get("spec_type"),
                              "status": "supported by this build, unmeasured until download" if d.get("spec_type") else "not supported by this build"})
            plan = _context_plan(s, best.get("local"), targets, (rec.get("specs") or {}).get("extension"))
            for w in (plan or {}).get("warnings") or []:
                w = "%s [%s] context plan: %s" % (base, pr, w)
                if w not in out["warnings"]:
                    out["warnings"].append(w)
                    log("recommend WARNING: " + w)
            per[pr] = {
                "variant": {k: best.get(k) for k in ("repo", "revision", "quant", "files", "bytes", "quality_proxy", "source", "license", "local")},
                "fit": best.get("fit"), "why": "priority %s: tier %s, quality proxy %s bpw (%s), speed %s" % (
                    pr, (best.get("fit") or {}).get("tier"), (best.get("quality_proxy") or {}).get("bpw_matmul"),
                    (best.get("quality_proxy") or {}).get("dominant_type"), ((best.get("fit") or {}).get("speed") or {}).get("decode_tps_short")),
                "alternatives": [{"quant": a["quant"], "repo": a["repo"], "bpw": (a.get("quality_proxy") or {}).get("bpw_matmul"),
                                  "tier": (a.get("fit") or {}).get("tier"), "ctx_max": _ctx_of(a),
                                  "decode_tps_est": ((a.get("fit") or {}).get("speed") or {}).get("decode_tps_short")} for a in alt],
                "rejected": [{"quant": x["quant"], "repo": x["repo"], "reason": "below the required context" if (x.get("fit") or {}).get("tier") == "vram" else (x.get("fit") or {}).get("tier")}
                             for x in rejected[:8]],
                "context_plan": plan, "ram_budget_stale": bool((plan or {}).get("ram_budget_stale")),
                "build": build_for_variant(s, best, bt), "presets_estimated": presets, "drafting": draft,
                "download": "not downloaded (needs explicit approval)" if not best.get("local") else "already on disk: %s" % best["local"],
                "measurement": "phantom of this file measured (see buildtune)" if best.get("quant") and not best.get("local") else "real file"}
        out["bases"][base] = {"specs": rec.get("specs"), "sources": rec.get("sources"), "license": rec.get("license"),
                              "gated": rec.get("gated"), "by_priority": per}
    out["two_device"] = two_device_suggestion(s, mj, s.profile() or {})
    write_json(os.path.join(s.work, "recommendation.json"), out)
    s.state["recommendation"] = os.path.join(s.work, "recommendation.json")
    s.save()
    for base, r in out["bases"].items():
        for pr, x in r["by_priority"].items():
            if "error" in x:
                s.ui.say("%s [%s]: %s" % (base, pr, x["error"]))
            else:
                s.ui.say("%s [%s]: %s %s - %s" % (base, pr, x["variant"]["repo"], x["variant"]["quant"], x["why"]))
    return out
