"""Speed history: every local model measured on every build with one fixed protocol, appended to a CSV.

The rule (user, 2026-11-30): before old build folders are deleted for a new build, all local models are measured on
them, so the history keeps old builds comparable with new ones. The protocol is a config key (`speed_protocol`) and is
the same for every build. The settings of each model are pinned the first time it is measured (keyed by the model
file's SHA-256, in <csv name>_settings.json next to the CSV) and reused on every later build, so a re-tune does not
change what the history compares; `--repin` takes the current tuned settings instead.
- llama-bench: the model's tuned defaults (its model-tune entry from the presets step; else its best stage-A point).
- llama-server decode on the fixed prompt set, drafting off and on: at the point where the model's best drafter was
  measured to fit (stage D), each against the no-draft run at that point; without a measured drafter, drafting off
  only, at the server point.
Each row carries the machine state (GPU power limit, power draw, SM clock, load).

Every run goes to the measurement store (opt.store); the CSV is a view of it, one row per llama-bench test and one per
server run. It is machine-specific: it belongs in the user's data directory, never in the source tree.
"""
import csv
import json
import os
import statistics

from . import quiet, runtune
from .common import log, now_iso, read_json, write_json

COLUMNS = ["date", "build_dir", "commit", "build_number", "cmake_options", "model", "model_file", "sha256", "settings", "env",
           "metric", "depth", "value", "stddev", "unit", "power_limit_w", "power_draw_w", "sm_clock_mhz", "load_1m", "quiet",
           "notes", "store_ids"]


def _sep(s):
    return s.cfg.get("preset_separator") or "@"


def tuned_settings(s, name):
    """The current tuned settings of a model: {"bench": (args, env, source), "server": {...}} or None."""
    from .flow import held_points, point_args, point_key
    rec = read_json((s.state.get("runtune") or {}).get(name, "")) or {}
    if not rec:
        return None
    cj = read_json(os.path.join(s.work, "configs.json")) or {}
    ent = next((e for e in cj.get("entries") or [] if e.get("label", "").split(_sep(s))[0] == name), None)
    ngl = (rec.get("placement") or {}).get("args") or ["-ngl", "999"]
    th = rec.get("threads")
    if not th:
        # a record without a thread count (e.g. a stage-A-only run): the machine's thread rule, as tune-run uses
        from .probe import threads_rule
        th = threads_rule(s.profile() or {})[0]
    if ent:
        d = ent["defaults"]
        bench = (list(ngl) + ["-fa", "on", "-t", d.get("n_threads") or th, "-ub", d["n_ubatch"], "-ctk", d["cache_type_k"],
                              "-ctv", d["cache_type_v"]], dict(ent.get("env") or {}), "model-tune entry %s" % ent["label"])
    else:
        a = [p for p in (rec.get("stages") or {}).get("A", []) if p.get("tg") and not p.get("failure")]
        if not a:
            return None
        b = max(a, key=lambda p: p["tg"])
        bench = (list(ngl) + ["-fa", "on", "-t", th, "-ub", b["ub"], "-ctk", b["kv"], "-ctv", b["kv"]], dict(b.get("env") or {}),
                 "best stage-A point (no model-tune entry)")
    # server: the drafter's point (or the server point) at the server context
    from .flow import best_drafter, drafter_placement
    D = (rec.get("server") or {}).get("D") or {}
    key, extra, pk = best_drafter(D, rec.get("features") or {})
    dpl = drafter_placement(D, key)
    ctx = rec.get("server_ctx")
    sp = rec.get("server_point")
    pt = None
    if pk:
        pt = next((p_ for p_, _ in held_points(rec) if point_key(p_) == pk), None)
    if pt is None and sp:
        pt = {"ub": sp["ub"], "kv": sp["kv"], "env": sp.get("env") or {}}
    server = None
    if pt and ctx:
        server = {"args": [str(x) for x in point_args(ngl, th, pt, ctx)], "env": dict(pt.get("env") or {}), "point": point_key(pt),
                  "drafting": {"key": key, "extra": [str(x) for x in extra],
                               "acceptance": ((D.get(key) or {}).get("summary") or {}).get("acceptance"),
                               # a split model's drafter runs on a placement of its own (more weights on the CPU)
                               "args": [str(x) for x in point_args(dpl, th, pt, ctx)] if dpl else None} if key else None}
    return {"bench": {"args": [str(x) for x in bench[0]], "env": bench[1], "source": bench[2]}, "server": server}


def pinned_settings(s, t, sha, csv_path, repin=False):
    p = os.path.splitext(csv_path)[0] + "_settings.json"
    pins = read_json(p) or {}
    if sha in pins and not repin:
        return pins[sha], "pinned %s" % pins[sha].get("pinned_at")
    cur = tuned_settings(s, t["name"])
    if not cur:
        return None, "not tuned"
    pins[sha] = dict(cur, pinned_at=now_iso(), model=t["name"], file=os.path.basename(t["path"]))
    write_json(p, pins)
    return pins[sha], "pinned now"


def _row(r, **kw):
    b, m, st = r.get("build") or {}, r.get("model") or {}, (r.get("machine") or {}).get("state") or {}
    gp = (r.get("results") or {}).get("gpu_power") or {}
    opts = b.get("cmake_options") or {}
    row = {"date": r.get("ts"), "build_dir": b.get("build_dir"), "commit": b.get("commit"), "build_number": b.get("build_number"),
           "cmake_options": ";".join("%s=%s" % kv for kv in sorted(opts.items()) if not kv[0].startswith("FETCHCONTENT_")),
           "model_file": m.get("file"), "sha256": m.get("sha256"),
           "env": ";".join("%s=%s" % kv for kv in sorted(((r.get("settings") or {}).get("env") or {}).items())),
           "power_limit_w": st.get("power_limit_w"), "power_draw_w": gp.get("power_draw_w_busy_median") or st.get("power_draw_w"),
           "sm_clock_mhz": gp.get("sm_clock_mhz_busy_median") or st.get("sm_clock_mhz"), "load_1m": st.get("load_1m"),
           "quiet": st.get("quiet"), "store_ids": r.get("id")}
    row.update(kw)
    return row


def rows_for_bench(recs, name, source):
    out = []
    for r in recs:
        w, res = r.get("workload") or {}, r.get("results") or {}
        ok = (r.get("outcome") or {}).get("ok")
        out.append(_row(r, model=name, settings="%s (%s)" % (" ".join((r.get("settings") or {}).get("argv") or []), source),
                        metric=w.get("test"), depth=w.get("depth"), value=res.get("mean") if ok else None, stddev=res.get("stddev") if ok else None,
                        unit=res.get("unit"), notes=None if ok else "failed: %s" % (r.get("outcome") or {}).get("failure")))
    return out


def row_for_server(recs, name, mode, drafting, source):
    """One row per server run: decode tok/s over the prompt set (tokens / decode time), stddev over the prompts."""
    if not recs:
        return []
    ok = [r for r in recs if (r.get("outcome") or {}).get("ok") and (r.get("results") or {}).get("predicted_tps")]
    toks = sum((r["results"].get("predicted_n") or 0) for r in ok)
    secs = sum((r["results"].get("predicted_n") or 0) / r["results"]["predicted_tps"] for r in ok)
    per = [r["results"]["predicted_tps"] for r in ok]
    dn = sum(r["results"].get("draft_n") or 0 for r in ok)
    da = sum(r["results"].get("draft_accepted") or 0 for r in ok)
    notes = []
    if mode == "on" and drafting:
        notes.append("drafter %s, acceptance %s" % (drafting.get("key"), round(da / dn, 4) if dn else None))
    if len(ok) < len(recs):
        failed = next(((r.get("outcome") or {}).get("failure") for r in recs if r not in ok), None)
        notes.append("%d of %d requests failed: %s" % (len(recs) - len(ok), len(recs), failed))
    r0 = recs[0]
    return [_row(r0, model=name, settings="%s (%s)" % (" ".join((r0.get("settings") or {}).get("argv") or []), source),
                 metric="server_decode_drafting_%s" % mode, depth=None, value=round(toks / secs, 2) if secs else None,
                 stddev=round(statistics.pstdev(per), 2) if len(per) > 1 else None, unit="tok/s",
                 notes="; ".join(notes) or None, store_ids=";".join(r["id"] for r in recs))]


def measure(s, build_dirs, targets, csv_path, repin=False, protocol=None):
    """Run the fixed protocol on every build x target (every run goes to the measurement store; a stored identical run
    is reused) and append one CSV row per llama-bench test and per server run (a view of the store)."""
    from . import bench, store
    from .common import file_sha256_cached
    if not store.enabled():
        raise SystemExit("speed-history needs the measurement store (config measurements_store)")
    proto = protocol or s.cfg["speed_protocol"]
    wd = os.path.join(s.work, "speed_history")
    os.makedirs(wd, exist_ok=True)
    rows = []
    for bdir in build_dirs:
        bin_dir = os.path.join(bdir, "bin")
        if not os.path.exists(os.path.join(bin_dir, "llama-bench")):
            log("speed-history: no llama-bench in %s, skipped" % bin_dir)
            continue
        bname = os.path.basename(os.path.normpath(bdir))
        for t in targets:
            sha = file_sha256_cached(t["path"], s.work)
            pin, how = pinned_settings(s, t, sha, csv_path, repin)
            if not pin:
                log("speed-history: %s has no tuned settings; run tune-run first" % t["name"])
                continue
            tagname = "%s_%s" % (bname, t["name"])
            quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
            a = list(pin["bench"]["args"]) + ["-p", ",".join(str(x) for x in proto["prompt"]), "-n", proto["gen"],
                                              "-d", ",".join(str(x) for x in proto["depths"]), "-r", proto["reps"]]
            _, rec = bench.llama_bench(bin_dir, t["path"], a, env=pin["bench"]["env"], log_path=os.path.join(wd, tagname + "_bench.log"))
            want = set(rec.get("store_ids") or [])
            src = "%s; %s" % (pin["bench"]["source"], how)
            rows += rows_for_bench([r for r in store.records() if r.get("id") in want], t["name"], src)
            srv = pin.get("server")
            if not srv:
                log("speed-history %s %s: no server point recorded (run tune-run stage D); server rows skipped" % (bname, t["name"]))
                continue
            prompts = runtune.load_prompts(s.cfg)
            dr = srv.get("drafting")
            for mode, extra in (("off", []), ("on", (dr or {}).get("extra"))):
                if not extra and mode == "on":
                    log("speed-history %s %s: no measured drafter, drafting-on run skipped" % (bname, t["name"]))
                    continue
                quiet.wait_quiet(s.ui, ignore_load=s.cfg.get("ignore_load"), max_wait_s=s.cfg.get("max_wait_s", 1800))
                sargs = (dr or {}).get("args") if mode == "on" and (dr or {}).get("args") else srv["args"]
                r = runtune.server_run(bin_dir, t["path"], list(sargs) + list(extra), srv["env"], prompts, s.cfg.get("server_port", 18089),
                                       os.path.join(wd, "%s_server_draft_%s.log" % (tagname, mode)), 192, seed=s.cfg["probe_seed"])
                want = set(r.get("store_ids") or [])
                rows += row_for_server([x for x in store.records() if x.get("id") in want], t["name"], mode, dr,
                                       "point %s; %s" % (srv.get("point"), how))
            log("speed-history %s %s: done (%s)" % (bname, t["name"], how))
    new = not os.path.exists(csv_path)
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS + ["protocol"])
        if new:
            w.writeheader()
        for row in rows:
            w.writerow(dict(row, protocol=json.dumps(proto, sort_keys=True)))
    log("speed-history: %d rows appended to %s" % (len(rows), csv_path))
    return rows
