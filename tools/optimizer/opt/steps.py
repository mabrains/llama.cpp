"""The installer's steps. Each reads and extends the session state in <work>/session.json."""
import glob
import os
import subprocess
import sys

from . import bench, buildopts, buildtune, builder, capabilities, gguf, modelinfo, probe, quiet, redact
from .common import GIB, TOOL_DIR, TREE_DIR, log, now_iso, read_json, write_json


class _Tracked(dict):
    """The session state; remembers which top-level keys this process changed."""

    def __init__(self, *a):
        dict.__init__(self, *a)
        self.touched = set()

    def __setitem__(self, k, v):
        self.touched.add(k)
        dict.__setitem__(self, k, v)

    def setdefault(self, k, d=None):
        self.touched.add(k)
        return dict.setdefault(self, k, d)


class Session:
    def __init__(self, work, cfg, ui):
        self.work, self.cfg, self.ui = work, cfg, ui
        self.path = os.path.join(work, "session.json")
        self.state = _Tracked(read_json(self.path, {}) or {})

    def save(self):
        """Merge the keys this process changed into the file on disk (another step may have saved meanwhile)."""
        disk = read_json(self.path, {}) or {}
        for k in self.state.touched:
            v = self.state[k]
            if isinstance(v, dict) and isinstance(disk.get(k), dict) and k in ("builds", "runtune"):
                disk[k].update(v)
            else:
                disk[k] = v
        disk["updated"] = now_iso()
        write_json(self.path, disk)
        for k, v in disk.items():
            cur = dict.get(self.state, k)
            if isinstance(cur, dict) and isinstance(v, dict):
                if cur is not v:          # keep the object identity: callers may hold a reference to it
                    cur.clear()
                    cur.update(v)
            else:
                dict.__setitem__(self.state, k, v)

    def profile(self):
        p = self.state.get("profile_path")
        if not (p and os.path.exists(p)) and os.path.exists(os.path.join(self.work, "profile.json")):
            # a moved work directory: the profile is where step_detect writes it
            p = os.path.join(self.work, "profile.json")
        return read_json(p) if p else None


# ------------------------------------------------------------------------------------------------ detect
def step_detect(s, measure="quick", ssd_file=None, redact_out=None):
    prof = os.path.join(s.work, "profile.json")
    ui = s.ui
    if measure != "none":
        tag = quiet.wait_quiet(ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
        s.state["detect_load"] = tag
    storage = s.cfg.get("local_model_dirs") or [s.work]
    if not ssd_file:
        # the cold-read test runs on a large file on the model storage path
        cands = []
        for d in storage:
            cands += [f for f in glob.glob(os.path.join(d, "**", "*.gguf"), recursive=True) if "/.cache/" not in f]
        cands.sort(key=lambda f: -os.path.getsize(f))
        ssd_file = cands[0] if cands else None
    cmd = [sys.executable, "-I", os.path.join(TOOL_DIR, "hwdetect", "hwdetect.py"), "--out", prof, "--measure", measure,
           "--work-dir", s.work, "--build-bench", "--storage-path", storage[0], "--cache", prof]
    if ssd_file:
        cmd += ["--ssd-file", ssd_file]
    if s.cfg.get("openvino_python"):
        cmd += ["--openvino-python", s.cfg["openvino_python"]]
    log("hwdetect:", " ".join(cmd[3:]))
    rc = subprocess.call(cmd)
    if rc != 0:
        raise SystemExit("hwdetect failed (rc %d)" % rc)
    s.state["profile_path"] = prof
    p = read_json(prof)
    if redact_out:
        write_json(redact_out, redact.redact(p))
        s.state["redacted_profile"] = redact_out
    # caps: asked in interactive mode, from the config otherwise
    caps = dict(s.cfg.get("caps") or {})
    gpu = next((g for g in p.get("gpus", []) if g.get("vendor") == "NVIDIA"), None)
    free = ((gpu or {}).get("measured") or {}).get("vram_free_mib_with_context")
    if ui.interactive:
        if free:
            a = ui.ask("Maximum VRAM this deployment may use, MiB (measured free: %d)" % free, str(caps.get("vram_mib") or free))
            caps["vram_mib"] = int(a) if a and a.isdigit() else free
        tot = (p.get("memory") or {}).get("total_bytes") or 0
        a = ui.ask("Maximum system RAM it may use, GiB (total %.0f)" % (tot / GIB), str(caps.get("ram_gib") or ""))
        caps["ram_gib"] = float(a) if a else None
    s.state["caps"] = caps
    s.save()
    return p


# ------------------------------------------------------------------------------------------------ build options
def step_build_options(s, targets):
    """targets: [{"name", "facts", "kv_types"?}] - the approved configurations' models. Writes build_options.json."""
    prof = s.profile()
    ref_bin = s.cfg.get("reference_bin") or _any_bin(s)
    caps = capabilities.server_caps(ref_bin) if ref_bin else {"kv_types": []}
    fa = buildopts.fa_head_dims(TREE_DIR)
    for t in targets:
        t["kv_types"] = buildopts.kv_candidates(caps["kv_types"], t["facts"], fa, probe.kv_bits)
        place, _ = probe.fitted_placement(ref_bin, t["path"], s.cfg["bench_prompt"] + s.cfg["bench_gen"], 0) if ref_bin else ([], None)
        t["cpu_weights"] = any(a in ("-ot", "-ncmoe") for a in place) or ("-ngl" in place and place[place.index("-ngl") + 1] not in ("999", "-1", "all")
                                                                          and int(place[place.index("-ngl") + 1]) < (t["facts"].get("n_layer") or 0))
    opts = buildopts.scan()
    rt = buildopts.runtime_switches()
    for o in opts:
        if o["group"] in ("speed", "coverage"):
            o["used_at"] = buildopts.option_usage(TREE_DIR, o["name"])
    for t in targets:
        t["fa_pairs"] = buildopts.run_profile_pairs(read_json((s.state.get("runtune") or {}).get(t["name"]) or "", {}) or {})
    flags, reasons, per_model = buildopts.coverage(prof, targets, cccl=s.cfg.get("cccl_version", "auto"),
                                                   fetchcontent_dir=s.cfg.get("fetchcontent_dir"), fa_pairs=s.cfg.get("fa_pairs"))
    for t in targets:
        per_model[t["name"]]["cpu_weights"] = t["cpu_weights"]
        per_model[t["name"]]["kv_candidates"] = t["kv_types"]
    cands = buildopts.speed_candidates(prof, flags, opts, rt)
    rec = {"at": now_iso(), "options": opts, "runtime_switches": rt, "coverage_flags": flags, "coverage_reasons": reasons,
           "per_model": per_model, "speed_candidates": cands}
    write_json(os.path.join(s.work, "build_options.json"), rec)
    s.state["build_options"] = os.path.join(s.work, "build_options.json")
    s.save()
    return rec


def step_build_variants(s, only=None):
    bo = read_json(s.state["build_options"])
    flags = bo["coverage_flags"]
    from .config import build_jobs
    jobs = build_jobs(s.cfg)
    cap = (s.cfg.get("build_tune_cap_gib") or 15) * GIB
    out = {}
    plan = [{"id": "base", "flags": {}, "env": {}}] + [c for c in bo["speed_candidates"] if not c.get("runtime_only")]
    for v in plan:
        if only and v["id"] not in only:
            continue
        if v.get("needs_cpu_target") and not any(pm.get("cpu_weights") for pm in bo["per_model"].values()):
            log("skip %s: no target runs weights on the CPU" % v["id"])
            continue
        f = dict(flags)
        f.update(v["flags"])
        prev = _reusable(s.work, f)
        if prev:
            log("reuse build %s for %s (identical flags)" % (prev["variant"], v["id"]))
            out[v["id"]] = dict(prev, reused_for=v["id"])
            continue
        out[v["id"]] = builder.build_variant(s.work, v["id"], f, jobs=jobs, cap_bytes=cap, fetchcontent_dir=s.cfg.get("fetchcontent_dir"))
    builds = dict(s.state.get("builds") or {})
    builds.update({k: {"bin_dir": r.get("bin_dir"), "ok": r.get("ok"), "variant_dir": r.get("variant")} for k, r in out.items()})
    s.state["builds"] = builds
    s.save()
    return out


def _any_bin(s):
    """A bin dir of an existing build of this tree to ask for capabilities before any variant is built."""
    b = (s.state.get("builds") or {}).get("base") or {}
    if b.get("bin_dir") and os.path.isdir(b["bin_dir"]):
        return b["bin_dir"]
    for d in sorted(glob.glob(os.path.join(TREE_DIR, "build*", "bin"))):
        if os.path.exists(os.path.join(d, "llama-server")):
            return d
    return None


def _reusable(work, flags):
    for f in glob.glob(os.path.join(work, "builds", "*.json")):
        r = read_json(f) or {}
        if r.get("ok") and not r.get("deleted"):
            rf = {k: v for k, v in (r.get("flags") or {}).items() if k != "FETCHCONTENT_SOURCE_DIR_CCCL"}
            want = dict(flags)
            want.setdefault("CMAKE_BUILD_TYPE", "Release")
            want.setdefault("GGML_CCACHE", False)
            if rf == {k: v for k, v in want.items() if k != "FETCHCONTENT_SOURCE_DIR_CCCL"} and os.path.isdir(r.get("bin_dir", "")):
                return r
    return None


# ------------------------------------------------------------------------------------------------ build tuning
def step_tune_build(s, models, ref_bin=None):
    """models: [{"name", "path", "kind": real|phantom, "facts"}]. Finds probe settings on the reference build, then
    measures every variant (ops test/perf + llama-bench), decides each option, writes build.json."""
    prof = s.profile()
    builds = s.state.get("builds") or {}
    ref_bin = ref_bin or (builds.get("base") or {}).get("bin_dir")
    bo = read_json(s.state["build_options"])
    gpu = next((g for g in prof.get("gpus", []) if g.get("vendor") == "NVIDIA"), {})
    free = (gpu.get("measured") or {}).get("vram_free_mib_with_context") or 0
    margin = int(free * (s.cfg.get("vram_margin_frac") or 0))
    targets = []
    for m in models:
        kv_c = bo["per_model"].get(m["name"], {}).get("kv_types_fa") or ["f16"]
        pa, trail, why = probe.find_probe(ref_bin, m["path"], prof, kv_c, s.cfg["bench_prompt"], s.cfg["bench_gen"],
                                          s.work, m["name"], margin)
        if not pa:
            log("no runnable probe settings for %s; skipped" % m["name"])
            continue
        ops_args = []
        it = iter(range(len(pa)))
        for i in it:
            if pa[i] in ("-ub", "-ctk", "-ctv", "-fa", "-t"):
                ops_args += [pa[i], pa[i + 1]]
        ops_file = buildtune.export_ops(ref_bin, m["path"], os.path.join(s.work, "ops", m["name"] + ".txt"),
                                        ops_args + ["-c", str(s.cfg["bench_prompt"] + s.cfg["bench_gen"])])
        targets.append(dict(m, probe_args=pa, probe_trail=trail, probe_rules=why, ops_file=ops_file,
                            kv_types=bo["per_model"].get(m["name"], {}).get("kv_candidates") or []))
    variants = [{"id": "base", "bin_dir": ref_bin}]
    for c in bo["speed_candidates"]:
        if c.get("runtime_only"):
            variants.append({"id": c["id"], "bin_dir": ref_bin, "env": c["env"]})
        elif (builds.get(c["id"]) or {}).get("ok"):
            variants.append({"id": c["id"], "bin_dir": builds[c["id"]]["bin_dir"]})
    variants.append({"id": "base#repeat", "bin_dir": ref_bin, "always": True})      # drift of the reference over the session
    results = {}
    for v in variants:
        results[v["id"]] = buildtune.measure_variant(s.work, v, targets, s.ui, s.cfg)
    dec = buildtune.decide(results, "base", "base#repeat", s.cfg.get("objective_weights"), s.cfg.get("model_weights"))
    for t in targets:
        t["probe_bin"] = ref_bin
    rec = {"at": now_iso(), "targets": [{k: t.get(k) for k in ("name", "path", "kind", "probe_args", "probe_rules", "probe_bin", "repo", "quant", "base")} for t in targets],
           "variants": {v["id"]: {k: v.get(k) for k in ("bin_dir", "env")} for v in variants},
           "results": results, "decision": dec}
    write_json(os.path.join(s.work, "buildtune.json"), rec)
    s.state["buildtune"] = os.path.join(s.work, "buildtune.json")
    s.save()
    return rec


# ------------------------------------------------------------------------------------------------ targets
def resolve_targets(s, target_args, with_phantoms=False):
    """Targets for build/run tuning: --target name=path entries, else the session's approved targets (models step).
    Each: {"name", "path", "kind": real|phantom|sparse, "facts", "projectors", "drafters"}."""
    out = []
    for t in target_args or []:
        if "=" not in t:
            raise SystemExit("--target wants name=path")
        name, path = t.split("=", 1)
        path = os.path.abspath(os.path.expanduser(path))
        h = gguf.read_local(path)
        ph = next((p for p in s.state.get("phantom_targets", []) if os.path.realpath(p["path"]) == os.path.realpath(path)), None)
        out.append(dict(ph or {}, name=name, path=path, kind="phantom" if ph else "real", facts=modelinfo.facts_from_header(h)))
    if with_phantoms:
        for t in s.state.get("phantom_targets", []):
            if os.path.exists(t["path"]):
                h = gguf.read_local(t["path"])
                out.append(dict(t, facts=modelinfo.facts_from_header(h)))
    if out:
        return out
    for t in s.state.get("targets", []):
        if os.path.exists(t.get("path", "")):
            h = gguf.read_local(t["path"])
            out.append(dict(t, facts=modelinfo.facts_from_header(h)))
    return out


# ------------------------------------------------------------------------------------------------ union build
def step_build_union(s, rebuild_table_only=False):
    """Output 1: one CMake configuration for all targets = coverage (rules) + the speed decisions (measurements),
    with the model-keyed switch table compiled in (LLAMA_EXT_MODEL_TUNE). Writes build.json with every reason."""
    bo = read_json(s.state["build_options"])
    bt = read_json(s.state.get("buildtune", "")) or {}
    dec = (bt.get("decision") or {}).get("variants") or {}
    flags = dict(bo["coverage_flags"])
    reasons = {k: {"kind": "rule", "why": v} for k, v in bo["coverage_reasons"].items() if k in flags}
    cands = {c["id"]: c for c in bo["speed_candidates"]}
    conflicts = []
    for vid, d in dec.items():
        c = cands.get(vid)
        if not c:
            continue
        nums = {m: {k: v for k, v in row.items() if k in ("tg", "pp")} for m, row in d["per_model"].items()}
        if d["verdict"] == "adopt":
            flags.update(c["flags"])
            for k in c["flags"]:
                reasons[k] = {"kind": "measured", "verdict": "adopted", "numbers": nums}
        else:
            for k in ([c["option"]] if c.get("option") else list(c["flags"] or c.get("env", {}))):
                reasons[k] = {"kind": "measured", "verdict": d["verdict"], "numbers": nums, "variant": vid,
                              "kept": "the reference (tree default)"}
            if d.get("conflict"):
                conflicts.append({"option": vid, "per_model_gain": {m: r["weighted_gain"] for m, r in d["per_model"].items()},
                                  "resolution": "kept the reference (smaller total weighted loss); candidate for per-model dispatch"})
    table = os.path.join(s.work, "model_tune_table.inc")
    if not os.path.exists(table):
        from . import tunetable
        tunetable.write(s.work, [], "empty: no tuned entries yet")
    flags["LLAMA_EXT_MODEL_TUNE"] = True
    flags["LLAMA_EXT_MODEL_TUNE_TABLE"] = table
    reasons["LLAMA_EXT_MODEL_TUNE"] = {"kind": "rule", "why": "one executable for every selected model; switches per model from the table"}
    from .config import build_jobs
    rec = builder.build_variant(s.work, "union", flags, jobs=build_jobs(s.cfg), cap_bytes=(s.cfg.get("build_tune_cap_gib") or 15) * GIB,
                                fetchcontent_dir=s.cfg.get("fetchcontent_dir"))
    out = {"at": now_iso(), "cmake": " ".join(rec.get("configure_cmd") or []), "flags": flags, "reasons": reasons,
           "conflicts": conflicts, "build": {k: rec.get(k) for k in ("ok", "build_s", "dir_bytes", "bin_dir")},
           "targets": [t["name"] for t in bt.get("targets", [])], "noise": (bt.get("decision") or {}).get("noise_rel")}
    write_json(os.path.join(s.work, "build.json"), out)
    s.state["union_build"] = {"bin_dir": rec.get("bin_dir"), "ok": rec.get("ok"), "layer_b": True, "table": table}
    s.save()
    return out


def step_rebuild_table(s):
    """After presets regenerate the table: incremental rebuild of the union build (only the table user recompiles)."""
    ub = s.state.get("union_build") or {}
    bdir = os.path.dirname(ub.get("bin_dir", ""))
    import time as _t
    t0 = _t.time()
    from .config import build_jobs
    rc = subprocess.call(["cmake", "--build", bdir, "-j%d" % build_jobs(s.cfg), "--target"] + builder.DEFAULT_TARGETS)
    log("table rebuild rc=%d in %.0f s" % (rc, _t.time() - t0))
    return rc


def step_decide(s, extra_results=()):
    """Recompute the decision from every saved variant measurement (several rounds merge; the last base#repeat wins)."""
    bt = read_json(s.state.get("buildtune", "")) or {}
    results = dict(bt.get("results") or {})
    for f in extra_results:
        r = read_json(f) or {}
        results.update(r.get("results") or {})
    # re-parse the saved op-test logs with the current rules
    import re as _re
    for vid, res in results.items():
        for m, r in (res.get("models") or {}).items():
            lp = os.path.join(s.work, "buildtune", vid, m, "ops_test.log")
            if r.get("ops_test") and os.path.exists(lp):
                txt = _re.sub(r"\x1b\[[0-9;]*m", "", open(lp, errors="replace").read())
                r["ops_test"]["fail_lines"] = buildtune.parse_fail_lines(txt)[:60]
    dec = buildtune.decide(results, "base", "base#repeat", s.cfg.get("objective_weights"), s.cfg.get("model_weights"))
    bt["results"], bt["decision"] = results, dec
    bt["arch_of"] = {t["name"]: (modelinfo.facts_from_header(gguf.read_local(t["path"]))["arch"]) for t in bt.get("targets", []) if os.path.exists(t["path"])}
    write_json(s.state["buildtune"], bt)
    for vid, d in dec["variants"].items():
        log("%-34s %-26s gain %+.3f %s" % (vid, d["verdict"], d["total_weighted_gain"],
                                           "; ".join("%s: %s" % (m, {k: v.get("rel") for k, v in r.items() if isinstance(v, dict)}) for m, r in d["per_model"].items())))
    return dec


def step_verify_build(s, targets, variant="union"):
    """Correctness gate: upstream's op tests for every op in each target's graph, on the build that ships (or an
    adopted variant), narrowed to the target's types, head dims and KV types."""
    b = s.state.get("union_build") if variant == "union" else (s.state.get("builds") or {}).get(variant)
    bin_dir = (b or {}).get("bin_dir")
    bo = read_json(s.state["build_options"])
    out = {"variant": variant, "bin_dir": bin_dir, "at": now_iso(), "models": {}}
    for t in targets:
        d = os.path.join(s.work, "verify", variant, t["name"])
        ops_file = os.path.join(s.work, "ops", t["name"] + ".txt")
        names = buildtune.op_names_from_log(os.path.join(s.work, "buildtune", "base", t["name"], "ops_test.log"))
        if not names and os.path.exists(ops_file):
            buildtune.ops_check(bin_dir, ops_file, "test", os.path.join(d, "ops_test.log"))
            names = buildtune.op_names_from_log(os.path.join(d, "ops_test.log"))
        kv = bo["per_model"].get(t["name"], {}).get("kv_candidates") or []
        quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
        r = buildtune.builtin_check(bin_dir, names, t["facts"], kv, os.path.join(d, "builtin.log"))
        # every failing case is re-run on this build and on the reference: a case that also fails on the reference
        # (random inputs, tiny outputs) is flaky, one that fails only here is a regression
        ref_bin = (s.state.get("builds") or {}).get("base", {}).get("bin_dir")
        reruns = s.cfg.get("verify_reruns") or 3
        for lab, g in list(r.items()):
            if not isinstance(g, dict) or not g.get("fails"):
                continue
            cases = sorted({buildtune._case(x) for x in g["fails"] if "(" in buildtune._case(x)})
            g["reruns"] = {}
            for c in cases[:20]:
                res = {}
                for name, bd in (("this build", bin_dir), ("reference", ref_bin)):
                    if not bd:
                        continue
                    n_fail = 0
                    for _ in range(reruns):
                        rr = bench.run_measured([os.path.join(bd, "test-backend-ops"), "test", "-b", "CUDA0", "-o", c], timeout=600)
                        n_fail += "FAIL" in (rr["stdout"] or "") + (rr["stderr"] or "")
                    res[name] = "%d/%d failed" % (n_fail, reruns)
                g["reruns"][c] = res
                g.setdefault("classified", {})[c] = "flaky (fails on the reference too)" if not res.get("reference", "0/").startswith("0/") \
                    else ("regression" if not res["this build"].startswith("0/") else "flaky (passes on re-run)")
        out["models"][t["name"]] = r
        log("verify %s / %s: %s" % (variant, t["name"], {k: "%s/%s" % (v.get("passed"), v.get("total")) for k, v in out["models"][t["name"]].items() if isinstance(v, dict)}))
    write_json(os.path.join(s.work, "verify_%s.json" % variant), out)
    s.state["verify_" + variant] = os.path.join(s.work, "verify_%s.json" % variant)
    s.save()
    return out


def step_cleanup_builds(s):
    """Delete the build directories of variants that lost (their measurements stay in the work dir)."""
    bt = read_json(s.state.get("buildtune", "")) or {}
    dec = (bt.get("decision") or {}).get("variants") or {}
    builds = dict(s.state.get("builds") or {})
    removed = []
    for vid, d in dec.items():
        b = builds.get(vid)
        if not b or d.get("verdict") == "adopt" or vid in ("base", "union") or s.cfg.get("keep_losers"):
            continue
        builder.delete_variant(s.work, b.get("variant_dir") or vid)
        b["deleted"] = now_iso()
        removed.append(vid)
    s.state["builds"] = builds
    s.save()
    log("deleted losing variants: %s; build-tune now %.2f GiB" % (", ".join(removed) or "none", builder.disk_used() / GIB))
    return removed
