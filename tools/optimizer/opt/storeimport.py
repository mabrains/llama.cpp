"""Backfill of the measurement store from earlier runs: the tool's own run logs and result files, and llama-bench
markdown tables. Every imported record keeps its provenance (source = import:<file>) and is marked partial when a
field the store wants (machine state, per-repetition values, build options) is not in the source. No value is
invented; a field that is not known stays empty. Imported records are never reused as fresh measurements (reuse looks
at records the tool made itself)."""
import hashlib
import json
import os
import re
import uuid

from . import store
from .common import read_json


def _imported_sources():
    return {r.get("source") for r in store.records() if (r.get("source") or "").startswith("import:")}


def _model_from_path(s, mp):
    """Identity of a model path from a log, also when the file is gone (deleted phantoms)."""
    if mp and os.path.exists(mp):
        return store.model_id(mp)
    name = os.path.basename(mp or "")
    m = re.match(r"^(.+?)__(.+?)__(.+)\.phantom\.gguf$", name)
    if m:
        repo, quant = m.group(1) + "/" + m.group(2), m.group(3)
        mj = read_json(s.state.get("models", "")) or {}
        for r in (mj.get("bases") or {}).values():
            for v in r.get("variants", []):
                if v.get("repo") == repo and v.get("quant") == quant:
                    return {"path": mp, "file": name, "sha256": (v.get("sha256") or [None])[0], "repo": repo,
                            "revision": v.get("revision"), "quant": quant, "arch": v.get("arch")}, "phantom-measured"
        return {"path": mp, "file": name, "sha256": None, "repo": repo, "quant": quant}, "phantom-measured"
    m = re.match(r"^(.+)\.phantom\.gguf$", name)
    if m:
        # validate-phantom names the phantom after the target: the real file is that target's
        for t in s.state.get("targets", []) or []:
            if t.get("name") == m.group(1) and os.path.exists(t.get("path", "")):
                mid, _ = store.model_id(t["path"])
                return dict(mid, path=mp, file=name, phantom_of=os.path.basename(t["path"])), "phantom-measured"
        return {"path": mp, "file": name, "sha256": None}, "phantom-measured"
    if store.is_phantom_name(mp):
        return {"path": mp, "file": name, "sha256": None}, "phantom-measured"
    return {"path": mp, "file": name, "sha256": None}, "measured"


def _build_from_bin(s, bin_dir, rows):
    if bin_dir and os.path.exists(os.path.join(bin_dir, "llama-bench")):
        return store.build_id(bin_dir), False
    bdir = os.path.dirname(bin_dir or "")
    vid = os.path.basename(bdir)
    brec = read_json(os.path.join(s.work, "builds", vid + ".json")) or {}
    flags = brec.get("flags") or {}
    commit = next((r.get("build_commit") for r in rows or [] if r.get("build_commit")), None)
    bno = next((r.get("build_number") for r in rows or [] if r.get("build_number")), None)
    return {"bin_dir": bin_dir, "build_dir": vid, "commit": commit, "build_number": bno,
            "cmake_options": {k: ("ON" if v is True else "OFF" if v is False else str(v)) for k, v in flags.items()},
            "cmake_options_source": "the tool's build record (configure flags only; the build is deleted)" if flags else None,
            "cmake_hash": hashlib.sha256(json.dumps(flags, sort_keys=True, default=str).encode()).hexdigest()[:16] if flags else None,
            "binary": None}, True


def _parse_tool_log(path):
    """A log written by bench.run_measured: '$ [ENV=V ...] cmd args', '# rc=.. seconds=.. vram_peak=.. baseline=..
    failure=..', '--- stdout', '--- stderr'."""
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return None
    lines = txt.splitlines()
    if not lines or not lines[0].startswith("$ "):
        return None
    toks = lines[0][2:].split()
    env, i = {}, 0
    while i < len(toks) and re.match(r"^[A-Z][A-Z0-9_]*=", toks[i]):
        k, v = toks[i].split("=", 1)
        env[k] = v
        i += 1
    cmd = toks[i:]
    meta = {}
    if len(lines) > 1 and lines[1].startswith("# "):
        for kv in lines[1][2:].split():
            if "=" in kv:
                k, v = kv.split("=", 1)
                meta[k] = None if v == "None" else v
    out = txt.split("--- stdout\n", 1)[1].split("\n--- stderr\n", 1) if "--- stdout\n" in txt else ["", ""]
    return {"env": env, "cmd": cmd, "meta": meta, "stdout": out[0], "stderr": out[1] if len(out) > 1 else ""}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def import_logs(s, roots):
    done = _imported_sources()
    n = 0
    for root in roots:
        for d, _, files in os.walk(root):
            for f in sorted(files):
                if not f.endswith(".log"):
                    continue
                p = os.path.join(d, f)
                src = "import:" + os.path.abspath(p)
                if src in done:
                    continue
                lg = _parse_tool_log(p)
                if not lg or not lg["cmd"]:
                    continue
                exe = os.path.basename(lg["cmd"][0])
                if exe == "llama-bench":
                    n += _import_bench_log(s, p, lg, src)
                elif exe == "test-backend-ops":
                    n += _import_ops_log(s, p, lg, src)
    return n


def _state_from_meta(meta):
    return {"vram_peak_mib": _num(meta.get("vram_peak")), "vram_baseline_mib": _num(meta.get("baseline"))}


def _import_bench_log(s, p, lg, src):
    cmd = lg["cmd"]
    args = cmd[1:]
    mp = args[args.index("-m") + 1] if "-m" in args else None
    rest = [a for i, a in enumerate(args) if not (a in ("-m", "-o") or (i > 0 and args[i - 1] in ("-m", "-o")))]
    rows = []
    for line in lg["stdout"].splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    model, kind = _model_from_path(s, mp)
    build, bpartial = _build_from_bin(s, os.path.dirname(cmd[0]), rows)
    bdir = os.path.dirname(cmd[0])
    tests, reps = store._bench_tests(rest, bdir, rows)
    inv = store._invocation(rest, bdir)
    sett = store._bench_settings(rest)
    by = {}
    for r in rows:
        k = "pp" if r.get("n_prompt") and not r.get("n_gen") else "tg"
        by[("%s%d" % (k, r.get("n_prompt") or r.get("n_gen")), r.get("n_depth", 0))] = r
    n = 0
    for name, pp, ng, dd in tests:
        row = by.get((name, dd))
        wl = {"tool": "llama-bench", "test": name, "n_prompt": pp, "n_gen": ng, "depth": dd, "reps": reps, "invocation": inv}
        rec = {"id": uuid.uuid4().hex, "ts": (row or {}).get("test_time") or None, "schema": store.SCHEMA,
               "kind": kind, "tool_version": None, "source": src, "partial": True,
               "partial_fields": ["machine.state (only VRAM from the log)", "tool_version"] + (["build (deleted)"] if bpartial else []),
               "machine": {"fingerprint": (s.profile() or {}).get("fingerprint"), "state": {}}, "build": build, "model": model,
               "settings": {"argv": sett, "env": lg["env"], "parsed": store.parse_argv(sett)}, "workload": wl,
               "results": {"raw": row, "samples_ts": (row or {}).get("samples_ts"), "samples_ns": (row or {}).get("samples_ns"),
                           "mean": (row or {}).get("avg_ts"), "stddev": (row or {}).get("stddev_ts"), "unit": "tok/s",
                           "seconds_invocation": _num(lg["meta"].get("seconds"))},
               "resources": _state_from_meta(lg["meta"]),
               "outcome": {"ok": row is not None, "failure": None if row else (lg["meta"].get("failure") or "no result"),
                           "error": None if row else lg["stderr"][-600:]},
               "log_path": p}
        store.append(rec)
        n += 1
    return n


def _import_ops_log(s, p, lg, src):
    cmd = lg["cmd"]
    txt = re.sub(r"\x1b\[[0-9;]*m", "", lg["stdout"] + "\n" + lg["stderr"])
    passed = [(int(a), int(b)) for a, b in re.findall(r"(\d+)/(\d+) tests passed", txt)]
    perf = [{"case": m.group(1)[:200], "us": float(m.group(3))} for m in re.finditer(r"^\s*(\S+?\(.*?\)):\s+(\d+) runs -\s+([\d.]+) us/run", txt, re.M)]
    mode = cmd[1] if len(cmd) > 1 else None
    build, bpartial = _build_from_bin(s, os.path.dirname(cmd[0]), [])
    tf = cmd[cmd.index("--test-file") + 1] if "--test-file" in cmd else None
    ops = cmd[cmd.index("-o") + 1].split(",") if "-o" in cmd else None
    rec = {"id": uuid.uuid4().hex, "ts": None, "schema": store.SCHEMA, "kind": "measured", "tool_version": None,
           "source": src, "partial": True, "partial_fields": ["ts", "machine.state", "tool_version"] + (["build (deleted)"] if bpartial else []),
           "machine": {"fingerprint": (s.profile() or {}).get("fingerprint"), "state": {}}, "build": build, "model": {},
           "settings": {"argv": cmd[1:], "env": lg["env"], "parsed": store.parse_argv(cmd[1:])},
           "workload": {"tool": "test-backend-ops", "test": mode, "test_file": os.path.basename(tf) if tf else None, "ops": ops},
           "results": {"passed": sum(a for a, _ in passed) if passed else None, "total": sum(b for _, b in passed) if passed else None,
                       "perf": perf or None, "mean": round(sum(x["us"] for x in perf), 1) if perf else None,
                       "unit": "us (sum over cases)" if perf else "tests"},
           "resources": _state_from_meta(lg["meta"]),
           "outcome": {"ok": lg["meta"].get("rc") == "0", "failure": lg["meta"].get("failure"), "error": None},
           "log_path": p}
    store.append(rec)
    return 1


def import_server_results(s):
    """Server-stage results kept in the run-tuning records, the router test and the hook test."""
    done = _imported_sources()
    n = 0
    for name, path in (s.state.get("runtune") or {}).items():
        src = "import:" + os.path.abspath(path)
        if src in done:
            continue
        rec = read_json(path) or {}
        mp = rec.get("path")
        model, kind = _model_from_path(s, mp)
        build, bp = _build_from_bin(s, rec.get("bin_dir"), [])
        srv = rec.get("server") or {}
        for stage in ("D", "K"):
            runs = srv.get(stage) or {}
            if stage == "K" and runs:
                runs = {"thinking": {"args": None, "results": runs.get("per_prompt"), "summary": {"reserve_tokens": runs.get("reserve_tokens")}}}
            for key, r in runs.items():
                if not isinstance(r, dict):
                    continue
                for x in r.get("results") or []:
                    ok = bool(x.get("predicted_tps") or x.get("tokens"))
                    store.append({"id": uuid.uuid4().hex, "ts": rec.get("at"), "schema": store.SCHEMA, "kind": kind,
                                  "tool_version": None, "source": src, "partial": True,
                                  "partial_fields": ["ts (the tuning run's start)", "machine.state", "tool_version"] + (["build (deleted)"] if bp else []),
                                  "machine": {"fingerprint": (s.profile() or {}).get("fingerprint"), "state": {}}, "build": build,
                                  "model": model, "settings": {"argv": r.get("args"), "env": r.get("env") or {}, "parsed": store.parse_argv(r.get("args") or [])},
                                  "workload": {"tool": "llama-server", "test": "chat" if stage == "D" else "thinking-reserve", "stage": stage,
                                               "variant": key, "prompt_id": x.get("id"), "sampling": "greedy" if stage == "D" else "server"},
                                  "results": dict(x, mean=x.get("predicted_tps") or x.get("decode_tps"), unit="tok/s"),
                                  "resources": {"vram_peak_mib": r.get("vram_peak_mib"), "vram_baseline_mib": r.get("vram_baseline_mib")},
                                  "outcome": {"ok": ok, "failure": None if ok else (r.get("failure") or x.get("error")), "error": x.get("error")},
                                  "log_path": None})
                    n += 1
        V = srv.get("V") or {}
        for place, v in V.items():
            store.append({"id": uuid.uuid4().hex, "ts": rec.get("at"), "schema": store.SCHEMA, "kind": kind, "tool_version": None,
                          "source": src, "partial": True, "partial_fields": ["ts", "settings (projector args only)", "machine.state"],
                          "machine": {"fingerprint": (s.profile() or {}).get("fingerprint"), "state": {}}, "build": build, "model": model,
                          "settings": {"argv": None, "env": {}, "parsed": {"mmproj_placement": place}},
                          "workload": {"tool": "llama-server", "test": "vision", "placement": place},
                          "results": {"mean": v.get("image_prompt_tps"), "unit": "tok/s (image prompt)", "image_prompt_n": v.get("image_prompt_n")},
                          "resources": {"vram_peak_mib": v.get("vram_peak_mib"), "vram_baseline_mib": v.get("vram_baseline_mib")},
                          "outcome": {"ok": not v.get("failure") and (place == "off" or bool(v.get("image_prompt_tps"))),
                                      "failure": v.get("failure") or (None if place == "off" or v.get("image_prompt_tps") else "image request did not complete"),
                                      "error": None}, "log_path": None})
            n += 1
    for fname, test in (("router_test.json", "router swap"), ("hook_test.json", "hook smoke request")):
        p = os.path.join(s.work, fname)
        src = "import:" + os.path.abspath(p)
        if not os.path.exists(p) or src in done:
            continue
        j = read_json(p) or {}
        items = [(x.get("preset"), x) for x in j.get("rounds") or []] if fname == "router_test.json" else list((j.get("models") or {}).items())
        for name, x in items:
            store.append({"id": uuid.uuid4().hex, "ts": j.get("at"), "schema": store.SCHEMA, "kind": "measured",
                          "tool_version": None, "source": src, "partial": True, "partial_fields": ["machine.state", "model identity", "settings"],
                          "machine": {"fingerprint": (s.profile() or {}).get("fingerprint"), "state": {}},
                          "build": {"bin_dir": j.get("bin_dir")}, "model": {"file": name},
                          "settings": {"argv": None, "env": {}, "parsed": {}}, "workload": {"tool": "llama-server", "test": test},
                          "results": dict(x, mean=x.get("decode_tps_median") or x.get("request_tps"), unit="tok/s"),
                          "resources": {"vram_peak_mib": x.get("vram_peak_mib")},
                          "outcome": {"ok": bool(x.get("decode_tps_median") or x.get("request_tps")), "failure": x.get("request_error"), "error": None},
                          "log_path": None})
            n += 1
    return n


def import_bench_markdown(s, md_path, bin_dir, model_path, args):
    """A llama-bench markdown table (-o md). Per-repetition values are not in it (partial)."""
    src = "import:" + os.path.abspath(md_path)
    if src in _imported_sources():
        return 0
    lines = [ln for ln in open(md_path, errors="replace").read().splitlines() if ln.startswith("|")]
    if len(lines) < 3:
        return 0
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    model, kind = _model_from_path(s, model_path)
    build, bp = _build_from_bin(s, bin_dir, [])
    n = 0
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) != len(head):
            continue
        row = dict(zip(head, cells))
        m = re.match(r"^(pp|tg)(\d+)(?: @ d(\d+))?$", row.get("test", ""))
        v = re.match(r"^([\d.]+) ± ([\d.]+)$", row.get("t/s", ""))
        if not m or not v:
            continue
        pa = store.parse_argv(args)
        cols = {k: row[k] for k in head if k not in ("model", "size", "params", "backend", "test", "t/s")}
        store.append({"id": uuid.uuid4().hex, "ts": None, "schema": store.SCHEMA, "kind": kind, "tool_version": None,
                      "source": src, "partial": True,
                      "partial_fields": ["ts", "machine.state", "per-repetition values", "resources", "tool_version"] + (["build (deleted)"] if bp else []),
                      "machine": {"fingerprint": (s.profile() or {}).get("fingerprint"), "state": {}}, "build": build, "model": model,
                      "settings": {"argv": [str(a) for a in args], "env": {}, "parsed": dict(pa, table_columns=cols)},
                      "workload": {"tool": "llama-bench", "test": "%s%s" % (m.group(1), m.group(2)), "depth": int(m.group(3) or 0),
                                   "reps": store._bench_tests(args, bin_dir)[1], "invocation": store._invocation(args, bin_dir)},
                      "results": {"mean": float(v.group(1)), "stddev": float(v.group(2)), "unit": "tok/s", "raw": None},
                      "resources": {}, "outcome": {"ok": True, "failure": None, "error": None}, "log_path": md_path})
        n += 1
    return n


def import_profile(s):
    """The machine profile's micro-benchmarks (hwdetect): RAM, CPU dot product, VRAM and PCIe, SSD, iGPU, NPU."""
    prof = s.profile() or {}
    m = prof.get("measurements") or {}
    src = "import:" + os.path.abspath(os.path.join(s.work, "profile.json")) + "#measurements"
    if not m or src in _imported_sources():
        return 0
    n = 0
    for k, v in m.items():
        if not isinstance(v, dict):
            continue
        store.append({"id": uuid.uuid4().hex, "ts": m.get("measured_at"), "schema": store.SCHEMA, "kind": "measured",
                      "tool_version": None, "source": src, "partial": True, "partial_fields": ["machine.state", "build (not a llama.cpp run)"],
                      "machine": {"fingerprint": prof.get("fingerprint"), "state": {}}, "build": {}, "model": {},
                      "settings": {"argv": None, "env": {}, "parsed": {"mode": m.get("mode")}},
                      "workload": {"tool": "hwdetect", "test": k, "method": v.get("method")},
                      "results": v, "resources": {}, "outcome": {"ok": not v.get("errors"), "failure": None, "error": v.get("errors") or None},
                      "log_path": None})
        n += 1
    return n
