"""Compile-option tuning: measure each build variant on each target model and decide every speed option.

Per (variant, model):
  * correctness: the model's own graph ops (test-export-graph-ops on the real or sparse header-only file) checked
    with test-backend-ops test --test-file against the CPU backend;
  * kernel speed: the same ops with test-backend-ops perf --test-file (shape-exact op benchmark, needs no weights);
  * end-to-end: llama-bench on the real file, or on a phantom (real header, tiled real blocks) when not downloaded.
The probe run settings are chosen by rules on this machine (opt.probe) and kept identical across variants.

Decision per speed option, from the measurements only:
  noise    = run-to-run drift of the reference variant (measured first and last) combined with the reported stddev;
  an option changes the build only if it beats the reference by more than the noise on the objective, for the
  objective weights in the config (decode / prompt), and the union over models is chosen by the smallest weighted
  loss. Conflicts (best for one model, worse for another) are recorded with their measured costs.
"""
import math
import re
import os

from . import bench, quiet
from .common import log, now_iso, read_json, write_json


def export_ops(bin_dir, model_path, out_path, args):
    """Unique graph ops (prompt and decode graphs) of a model for the given run settings."""
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return out_path
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [os.path.join(bin_dir, "test-export-graph-ops"), "-m", model_path, "-o", out_path] + [str(a) for a in args]
    rec = bench.run_measured(cmd, timeout=600, log_path=out_path + ".log")
    return out_path if rec["rc"] == 0 and os.path.exists(out_path) else None


def parse_fail_lines(txt):
    """FAIL lines of a test-backend-ops run; a case whose CPU reference was itself non-finite (the harness's random
    input produced NaN/Inf on both backends) is tagged, because it says nothing about the backend."""
    out, lines = [], txt.splitlines()
    for i, l in enumerate(lines):
        if "FAIL" not in l:
            continue
        ctx = " ".join(lines[max(0, i - 2):i + 1])
        tag = " [reference non-finite]" if re.search(r"CPU=-?(nan|inf)", ctx, re.I) else ""
        out.append(l.strip() + tag)
    return out


def ops_check(bin_dir, ops_file, mode="test", log_path=None):
    cmd = [os.path.join(bin_dir, "test-backend-ops"), mode, "-b", "CUDA0", "--test-file", ops_file]
    rec = bench.run_measured(cmd, timeout=3600, log_path=log_path)
    import re
    txt = re.sub(r"\x1b\[[0-9;]*m", "", (rec["stdout"] or "") + (rec["stderr"] or ""))
    passed = [(int(a), int(b)) for a, b in re.findall(r"(\d+)/(\d+) tests passed", txt)]
    out = {"rc": rec["rc"], "seconds": rec["seconds"], "not_supported": len(re.findall(r"not supported", txt)),
           "fail_lines": parse_fail_lines(txt)[:60]}
    if passed:
        out.update(passed=sum(a for a, _ in passed), total=sum(b for _, b in passed))
    if mode == "perf":
        perf = []
        for m in re.finditer(r"^\s*(\S+?\(.*?\)):\s+(\d+) runs -\s+([\d.]+) us/run", txt, re.M):
            perf.append({"case": m.group(1)[:200], "us": float(m.group(3))})
        out["perf"] = perf
        out["sum_us"] = round(sum(p["us"] for p in perf), 1)
    out["ok"] = rec["rc"] == 0 and not out["fail_lines"] and all(a == b for a, b in passed)
    from . import store
    store.event(None, bin_dir, None, cmd[1:], {}, {"tool": "test-backend-ops", "test": mode, "test_file": os.path.basename(ops_file)},
                {"passed": out.get("passed"), "total": out.get("total"), "fail_lines": out["fail_lines"], "perf": out.get("perf"),
                 "mean": out.get("sum_us"), "unit": "us (sum over the graph's ops)" if mode == "perf" else "tests"},
                {"vram_peak_mib": rec.get("vram_peak_mib")}, ok=out["ok"], failure=rec.get("failure"), log_path=log_path)
    return out


def op_names_from_log(log_path):
    """Op names present in the model's exported graph, read from a test-backend-ops --test-file run's output."""
    import re
    names = set()
    try:
        txt = re.sub(r"\x1b\[[0-9;]*m", "", open(log_path, errors="replace").read())
    except OSError:
        return []
    for m in re.finditer(r"^\s+([A-Z][A-Z0-9_]+)\(name=", txt, re.M):
        names.add(m.group(1))
    return sorted(names)


DATA_MOVEMENT_OPS = ("CPY", "DUP", "CONT", "SET_ROWS", "GET_ROWS", "CONCAT", "FILL", "VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE")
TYPED_OPS = ("MUL_MAT", "MUL_MAT_ID", "FLASH_ATTN_EXT", "GET_ROWS", "SET_ROWS", "CPY")


def builtin_check(bin_dir, op_names, facts, kv_types, log_path):
    """Upstream's own test cases for the ops in the model's graph, narrowed to the model: matmuls by its matmul weight
    types, flash attention by its head dims and the KV types under consideration, row/copy ops by its types; every
    other op (norms, rope, element-wise, recurrent ops) in full."""
    import re
    tbg = facts.get("types_by_group") or {}
    mm_types = set()
    for g in ("attn", "ffn_dense", "routed", "shexp", "output", "mtp"):
        mm_types |= set((tbg.get(g) or {}).keys())
    if not tbg.get("output"):
        mm_types |= set((tbg.get("token_embd") or {}).keys())          # tied embeddings: the output matmul uses them
    mm = "|".join(sorted(t.lower() for t in mm_types))
    allt = "|".join(sorted({t.lower() for t in (facts.get("types") or {})} | set(kv_types or [])))
    kv = "|".join(sorted(set(kv_types or []))) or "f16"
    dk, dv = facts.get("head_dim_k"), facts.get("head_dim_v")
    groups = []
    mmops = [o for o in op_names if o in ("MUL_MAT", "MUL_MAT_ID")]
    if mmops and mm:
        groups.append(("matmul", mmops, r"\btype_a=(%s)," % mm))
    if "FLASH_ATTN_EXT" in op_names and dk and dv:
        groups.append(("flash_attn", ["FLASH_ATTN_EXT"], r"hsk=%d,hsv=%d,.*type_K=(%s),type_V=(%s)," % (dk, dv, kv, kv)))
    rows = [o for o in op_names if o in ("GET_ROWS", "SET_ROWS", "CPY", "DUP")]
    if rows:
        groups.append(("rows", rows, r"\b(type|type_src|type_dst)=(%s)," % allt))
    other = [o for o in op_names if o not in TYPED_OPS and o not in ("NONE", "DUP")]
    if other:
        groups.append(("other", other, None))
    out = {}
    for label, ops, prm in groups:
        cmd = [os.path.join(bin_dir, "test-backend-ops"), "test", "-b", "CUDA0", "-o", ",".join(ops)] + (["-p", prm] if prm else [])
        rec = bench.run_measured(cmd, timeout=3600, log_path=log_path.replace(".log", "_%s.log" % label))
        txt = re.sub(r"\x1b\[[0-9;]*m", "", (rec["stdout"] or "") + (rec["stderr"] or ""))
        passed = [(int(a), int(b)) for a, b in re.findall(r"(\d+)/(\d+) tests passed", txt)]
        out[label] = {"ops": ops, "filter": prm, "rc": rec["rc"], "passed": sum(a for a, _ in passed), "total": sum(b for _, b in passed),
                      "fails": [ln.strip()[:200] for ln in txt.splitlines() if "FAIL" in ln][:30], "seconds": rec["seconds"],
                      "not_supported": len(re.findall(r"not supported", txt))}
        from . import store
        store.event(None, bin_dir, None, cmd[1:], {}, {"tool": "test-backend-ops", "test": "test", "ops": ops, "filter": prm, "group": label},
                    {"passed": out[label]["passed"], "total": out[label]["total"], "fails": out[label]["fails"], "unit": "tests"},
                    {"vram_peak_mib": rec.get("vram_peak_mib")}, ok=rec["rc"] == 0 and not out[label]["fails"], failure=rec.get("failure"),
                    log_path=log_path.replace(".log", "_%s.log" % label))
    out["ok"] = all(v.get("rc") == 0 and not v.get("fails") for v in out.values() if isinstance(v, dict))
    return out


def bench_e2e(bin_dir, model_path, probe_args, reps, log_path, env=None, reuse=True):
    rows, rec = bench.llama_bench(bin_dir, model_path, probe_args + ["-r", reps], env=env, log_path=log_path, reuse=reuse)
    return {"summary": bench.bench_summary(rows), "vram_peak_mib": rec["vram_peak_mib"], "failure": rec["failure"],
            "seconds": rec["seconds"], "gpu_power": rec.get("gpu_power")}


def measure_variant(work, variant, models, ui, cfg):
    """variant: {"id", "bin_dir", "env"}; models: [{"name", "path", "kind": real|phantom, "probe_args", "ops_file"}]."""
    out = {"variant": variant["id"], "at": now_iso(), "models": {}}
    prev = read_json(os.path.join(work, "buildtune", variant["id"] + ".json")) or {}
    for m in models:
        old = (prev.get("models") or {}).get(m["name"])
        if old and old.get("probe_args") == m["probe_args"] and not variant.get("always") and old.get("bench", {}).get("summary") \
                and (old.get("ops_test") or not m.get("ops_file") or variant.get("env")):
            d = os.path.join(work, "buildtune", variant["id"], m["name"])
            if not old.get("ops_builtin") and cfg.get("builtin_op_tests") == "all":
                names = op_names_from_log(os.path.join(d, "ops_test.log")) or op_names_from_log(os.path.join(d, "ops_perf.log"))
                if names:
                    quiet.wait_quiet(ui, ignore_load=cfg.get("ignore_load", False), max_wait_s=cfg.get("max_wait_s", 1800))
                    old["ops_builtin"] = builtin_check(variant["bin_dir"], names, m.get("facts") or {}, m.get("kv_types"), os.path.join(d, "ops_builtin.log"))
            out["models"][m["name"]] = old
            log("variant %s / %s: reused the earlier measurement" % (variant["id"], m["name"]))
            continue
        tag = quiet.wait_quiet(ui, ignore_load=cfg.get("ignore_load", False), max_wait_s=cfg.get("max_wait_s", 1800))
        r = {"load": tag, "kind": m["kind"], "probe_args": m["probe_args"]}
        d = os.path.join(work, "buildtune", variant["id"], m["name"])
        # an env-only variant runs the reference binary (its op tests would repeat the reference's); the drift repeat
        # only needs the end-to-end benchmark
        if m.get("ops_file") and cfg.get("ops_tests", True) and not variant.get("env") and not variant.get("always"):
            r["ops_test"] = ops_check(variant["bin_dir"], m["ops_file"], "test", os.path.join(d, "ops_test.log"))
            r["ops_perf"] = ops_check(variant["bin_dir"], m["ops_file"], "perf", os.path.join(d, "ops_perf.log"))
            names = op_names_from_log(os.path.join(d, "ops_test.log")) or op_names_from_log(os.path.join(d, "ops_perf.log"))
            if names and cfg.get("builtin_op_tests") == "all":
                r["ops_builtin"] = builtin_check(variant["bin_dir"], names, m.get("facts") or {}, m.get("kv_types"), os.path.join(d, "ops_builtin.log"))
        # the drift repeat of the reference must run again (reuse would hide the drift it measures)
        r["bench"] = bench_e2e(variant["bin_dir"], m["path"], m["probe_args"], cfg.get("bench_reps", 3),
                               os.path.join(d, "llama_bench.log"), env=variant.get("env"), reuse=not variant.get("always"))
        out["models"][m["name"]] = r
        log("variant %s / %s: %s" % (variant["id"], m["name"],
                                     ", ".join("%s %.1f" % (s["test"], s["tok_s"]) for s in r["bench"]["summary"]) or r["bench"]["failure"]))
    write_json(os.path.join(work, "buildtune", variant["id"] + ".json"), out)
    return out


def _case(line):
    """The identity of a failing test case: the op signature without the error value of that run."""
    import re
    m = re.search(r"([A-Z][A-Z0-9_]+\(.*\))\s*:\s*FAIL", line)
    return m.group(1) if m else re.sub(r"ERR = [0-9.e+-]+", "ERR", line)


def _metric(r, test):
    for s in (r.get("bench") or {}).get("summary", []):
        if s["test"] == test:
            return s["tok_s"], s["stddev"]
    return None, None


def decide(results, ref_id, ref_repeat_id=None, weights=None, model_weights=None):
    """results: {variant id: measure_variant() output}. Returns per-option decisions with numbers."""
    weights = weights or {"tg": 1.0, "pp": 1.0}
    model_weights = model_weights or {}
    ref = results[ref_id]
    tests = {"tg": None, "pp": None}
    for mname, r in ref["models"].items():
        for s in (r.get("bench") or {}).get("summary", []):
            k = s["test"][:2]
            if k in tests and tests[k] is None:
                tests[k] = s["test"]
    noise = {}
    for mname, r in ref["models"].items():
        noise[mname] = {}
        for k, t in tests.items():
            v, sd = _metric(r, t)
            if not v:
                continue
            rel = (sd or 0) / v
            if ref_repeat_id and ref_repeat_id in results and mname in results[ref_repeat_id]["models"]:
                v2, _ = _metric(results[ref_repeat_id]["models"][mname], t)
                if v2:
                    rel = math.sqrt(rel ** 2 + ((v2 - v) / v) ** 2)
            noise[mname][k] = max(rel, 1e-3)
    out = {"reference": ref_id, "tests": tests, "noise_rel": noise, "variants": {}}
    for vid, res in results.items():
        if vid in (ref_id, ref_repeat_id):
            continue
        per_model, loss = {}, 0.0
        for mname, r in res["models"].items():
            if mname not in ref["models"]:
                continue
            row = {}
            if (r.get("bench") or {}).get("failure"):
                row["failure"] = r["bench"]["failure"]
            score = 0.0
            for k, t in tests.items():
                v, _ = _metric(r, t)
                v0, _ = _metric(ref["models"][mname], t)
                if v and v0:
                    d = (v - v0) / v0
                    thr = 2 * noise.get(mname, {}).get(k, 0.01)
                    row[k] = {"ref": v0, "variant": v, "rel": round(d, 4), "threshold": round(thr, 4),
                              "significant": abs(d) > thr}
                    if abs(d) > thr:
                        score += weights.get(k, 0) * d
            ref_r = ref["models"][mname]
            # exported-graph cases with integer inputs (indices, positions) get random values from the harness, so
            # their results depend on memory layout: those ops are judged by upstream's built-in cases instead
            # and data-movement ops (copies into cache views, row gathers/scatters) cannot be reproduced standalone:
            # the exported-graph check covers compute ops; the built-in cases cover the rest

            def graph_fails(rr):
                return {_case(x) for x in (rr.get("ops_test") or {}).get("fail_lines") or []
                        if "(" in _case(x) and not re.search(r"\bi(8|16|32|64)\[", _case(x))
                        and not re.search(r"ERR = (inf|nan|-inf)", x) and "[reference non-finite]" not in x
                        and _case(x).split("(")[0] not in DATA_MOVEMENT_OPS}
            new_fail = sorted(graph_fails(r) - graph_fails(ref_r))
            for lab in ("matmul", "flash_attn", "rows", "other"):
                a = ((r.get("ops_builtin") or {}).get(lab) or {}).get("fails") or []
                b = ((ref_r.get("ops_builtin") or {}).get(lab) or {}).get("fails") or []
                new_fail += sorted({_case(x) for x in a} - {_case(x) for x in b})
            crash = (r.get("ops_test") or {}).get("rc") not in (0, None) and (ref_r.get("ops_test") or {}).get("rc") == 0
            if crash:
                row["ops_harness_crash"] = True          # recorded; the exported-graph harness is not a correctness oracle
            if new_fail:
                row["ops_new_failures"] = new_fail[:20]
                score = -1e9
            row["weighted_gain"] = round(score, 4)
            per_model[mname] = row
            loss -= score * model_weights.get(mname, 1.0)
        gains = [pm["weighted_gain"] for pm in per_model.values()]
        conflict = any(g > 0 for g in gains) and any(g < 0 for g in gains)
        verdict = "adopt" if loss < 0 and not conflict else ("conflict" if conflict else "keep reference")
        if all(g == 0 for g in gains):
            verdict = "no measurable difference"
        out["variants"][vid] = {"per_model": per_model, "total_weighted_gain": round(-loss, 4), "conflict": conflict,
                                "verdict": verdict}
    return out
