"""Measurement store: every real measurement the tool makes, one JSON Lines record each, append-only.

Why: a measurement is expensive and stays valid for the same machine, build, model file, settings and workload, so
it is kept with everything needed to reuse it later under other settings (user rule, 2026-11-30). Estimates and
llama.cpp's dry-run projections are not measurements and are never stored here.

Record (schema 1):
  id, ts, schema, kind (measured | phantom-measured | synthetic-measured: opt.synth random blocks), tool_version, source (tool | import:<file>), partial
  machine   {fingerprint (the profile's redacted hash), state: load, quiet, GPU power limit, clocks, temperature,
             free VRAM, free RAM}
  build     {bin_dir, build_dir, commit, build_number, cmake_options {...}, cmake_hash, binary {path, sha256}}
  model     {path, file, sha256, repo, revision, quant, arch}   (a phantom: the real file's identity)
  settings  {argv [...], env {...}, parsed {...}}               (everything that is not the workload)
  workload  {tool, test, n_prompt, n_gen, depth, reps, prompt_set, ...}
  results   {raw (per repetition), mean, stddev, unit, ...}
  resources {vram_peak_mib, vram_baseline_mib, rss_peak_mib, compute_buffers_mib}
  outcome   {ok, failure, error}
  log_path, key (machine + build + model + settings + workload)

Reuse: bench.llama_bench and runtune.server_run look a measurement up by its key before running it and reuse a
match unless the config says remeasure, or the GPU power limit now differs from the stored one, or the stored run was
under load while the machine is quiet now.
"""
import hashlib
import json
import os
import re
import uuid

from .common import TREE_DIR, log, now_iso, read_json, run

SCHEMA = 1
ACTIVE = {"s": None, "index": None, "mtime": None}
PHANTOMS = {}            # phantom path -> the real file's identity (registered by the code that writes phantoms)
_builds = {}
_tool = [None]


# ------------------------------------------------------------------------------------------------ identity
def init(s):
    ACTIVE["s"] = s


def enabled():
    s = ACTIVE["s"]
    return bool(s and s.cfg.get("measurements_store"))


def path():
    return os.path.abspath(os.path.expanduser(ACTIVE["s"].cfg["measurements_store"]))


def tool_version():
    if _tool[0] is None:
        h = hashlib.sha256()
        root = os.path.join(TREE_DIR, "tools", "optimizer")
        for d, _, files in sorted(os.walk(root)):
            if "__pycache__" in d:
                continue
            for f in sorted(files):
                if f.endswith((".py", ".json")):
                    h.update(f.encode())
                    with open(os.path.join(d, f), "rb") as fh:
                        h.update(fh.read())
        _tool[0] = "optimizer-" + h.hexdigest()[:12]
    return _tool[0]


def _sha_small(p):
    try:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def cmake_options(build_dir):
    """Every GGML_*/LLAMA_* and build-type/CUDA cache entry of the build (its effective configuration)."""
    out = {}
    cache = os.path.join(build_dir, "CMakeCache.txt")
    if os.path.exists(cache):
        for line in open(cache, errors="replace"):
            m = re.match(r"^([A-Za-z0-9_]+):(BOOL|STRING|FILEPATH|PATH)=(.*)$", line.rstrip("\n"))
            if m and re.match(r"^(GGML_|LLAMA_|CMAKE_BUILD_TYPE$|CMAKE_CUDA_ARCHITECTURES$|CMAKE_CUDA_COMPILER$|BUILD_SHARED_LIBS$|"
                              r"FETCHCONTENT_SOURCE_DIR_|FETCHCONTENT_BASE_DIR$)", m.group(1)):
                out[m.group(1)] = m.group(3)
    return out


def build_id(bin_dir):
    bin_dir = os.path.abspath(bin_dir)
    exe = os.path.join(bin_dir, "llama-bench")
    st = os.stat(exe) if os.path.exists(exe) else None
    ck = (bin_dir, st.st_mtime if st else None)
    if ck in _builds:
        return _builds[ck]
    bdir = os.path.dirname(bin_dir)
    opts = cmake_options(bdir)
    rc, out, err = run([os.path.join(bin_dir, "llama-server"), "--version"], timeout=60)
    m = re.search(r"build (\d+), commit ([0-9a-f]+)", (out or "") + (err or ""))
    libs = sorted(f for f in os.listdir(bin_dir) if f.startswith("libggml-cuda") or f.startswith("libllama")) if os.path.isdir(bin_dir) else []
    b = {"bin_dir": bin_dir, "build_dir": os.path.basename(bdir), "commit": m.group(2) if m else None,
         "build_number": int(m.group(1)) if m else None, "cmake_options": opts,
         # where a dependency's source lives (FETCHCONTENT_*) does not change the build
         "cmake_hash": hashlib.sha256(json.dumps({k: v for k, v in opts.items() if not k.startswith("FETCHCONTENT_")},
                                                 sort_keys=True).encode()).hexdigest()[:16] if opts else None,
         "binary": {"path": exe, "sha256": _sha_small(exe),
                    "libs": {f: _sha_small(os.path.join(bin_dir, f)) for f in libs if not os.path.islink(os.path.join(bin_dir, f))}}}
    _builds[ck] = b
    return b


def is_phantom_name(path):
    """A phantom file by its name: 'phantom' as a separate token of the file name (<x>.phantom.gguf, <x>-phantom.gguf)."""
    stem = os.path.basename(path or "")
    return bool(re.search(r"(^|[._-])phantom([._-]|$)", stem[:-5] if stem.endswith(".gguf") else stem))


def register_phantom(ph_path, real):
    PHANTOMS[os.path.realpath(ph_path)] = dict(real)


def model_id(model_path):
    s = ACTIVE["s"]
    rp = os.path.realpath(model_path)
    if rp in PHANTOMS:
        kind = "synthetic-measured" if PHANTOMS[rp].get("fill") == "synthetic" else "phantom-measured"
        return dict(PHANTOMS[rp], path=model_path, file=os.path.basename(model_path)), kind
    for t in (s.state.get("phantom_targets") or []):
        if os.path.realpath(t["path"]) == rp:
            mj = read_json(s.state.get("models", "")) or {}
            sha = None
            for r in (mj.get("bases") or {}).values():
                for v in r.get("variants", []):
                    if v.get("repo") == t["repo"] and v.get("quant") == t["quant"]:
                        sha = (v.get("sha256") or [None])[0]
            return {"path": model_path, "file": os.path.basename(model_path), "sha256": sha, "repo": t.get("repo"),
                    "revision": t.get("revision"), "quant": t.get("quant"), "arch": None, "phantom_of": t.get("file")}, "phantom-measured"
    if is_phantom_name(model_path):
        return {"path": model_path, "file": os.path.basename(model_path), "sha256": None}, "phantom-measured"
    from .common import file_sha256_cached
    from . import gguf
    m = {"path": model_path, "file": os.path.basename(model_path)}
    try:
        m["sha256"] = file_sha256_cached(model_path, s.work)
    except OSError:
        m["sha256"] = None
    try:
        m["arch"] = gguf.read_local(model_path)["kv"].get("general.architecture")
    except Exception:  # noqa: BLE001
        m["arch"] = None
    mj = read_json(s.state.get("models", "")) or {}
    for lm in mj.get("local_models") or []:
        if os.path.realpath(lm.get("path", "")) == rp and lm.get("hf_match"):
            m.update(repo=lm["hf_match"].get("repo"), revision=lm["hf_match"].get("revision"))
    for r in (mj.get("bases") or {}).values():
        for v in r.get("variants", []):
            if v.get("local") and os.path.realpath(v["local"]) == rp:
                m.update(repo=v.get("repo"), revision=v.get("revision"), quant=v.get("quant"))
    if not m.get("repo"):
        # a file the models step has not analysed yet: the folder's revision hint (unconfirmed) and the quant name
        from . import models
        hint = models.revision_hint(model_path)
        if hint:
            m.update(repo=hint["repo"], revision=hint["revision"], repo_source="REVISION.txt hint (not confirmed by SHA-256)")
    if not m.get("quant"):
        from . import models
        m["quant"] = models.quant_name(model_path)
    return m, "measured"


def machine_state(tag=None):
    st = {}
    rc, out, _ = run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,enforced.power.limit,power.draw,memory.free,memory.used",
                      "--format=csv,noheader,nounits"], timeout=20)
    if rc == 0 and out.strip():
        p = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        keys = ["gpu_temp_c", "sm_clock_mhz", "mem_clock_mhz", "power_limit_w", "power_draw_w", "vram_free_mib", "vram_used_mib"]
        for k, v in zip(keys, p):
            try:
                st[k] = float(v)
            except ValueError:
                st[k] = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                st["ram_available_bytes"] = int(line.split()[1]) * 1024
    except OSError:
        pass
    if tag:
        st.update(load_1m=tag.get("loadavg_1m"), quiet=tag.get("quiet"), cpu_quiet=tag.get("cpu_quiet"),
                  reasons=tag.get("reasons"), run_under_load=tag.get("run_under_load"))
    else:
        try:
            st["load_1m"] = os.getloadavg()[0]
        except OSError:
            pass
    return st


def machine(tag=None):
    """The redacted machine fingerprint (the profile's hash) and its state now; the quiet tag of the last quiet check
    when none is given."""
    s = ACTIVE["s"]
    prof = s.profile() or {}
    from . import quiet
    tag = tag or quiet.LAST_TAG[0]
    return {"fingerprint": prof.get("fingerprint"), "state": machine_state(tag)}


# ------------------------------------------------------------------------------------------------ settings
def parse_argv(argv):
    """-x value pairs and bare flags -> dict (values as given)."""
    out, i, a = {}, 0, [str(x) for x in argv]
    while i < len(a):
        k = a[i]
        if k.startswith("-") and not re.match(r"^-\d", k):
            if i + 1 < len(a) and (not a[i + 1].startswith("-") or re.match(r"^-\d", a[i + 1])):
                out[k] = a[i + 1]
                i += 2
                continue
            out[k] = True
        i += 1
    return out


BENCH_WORKLOAD = ("-p", "-n", "-d", "-r", "-o", "-m", "--n-prompt", "--n-gen", "--n-depth", "--repetitions", "--output", "--model")


def _key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


# ------------------------------------------------------------------------------------------------ io
def append(rec):
    """Append one record; an exclusive lock keeps concurrent writers (two tool processes) from interleaving lines."""
    p = path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    line = (json.dumps(rec, sort_keys=True, default=str) + "\n").encode()
    with open(p, "ab") as f:
        try:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        f.write(line)
        f.flush()
    if ACTIVE["index"] is not None and rec.get("key"):
        ACTIVE["index"][rec["key"]] = rec


def records():
    p = path()
    if not os.path.exists(p):
        return []
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out


def _index():
    p = path()
    mt = os.path.getmtime(p) if os.path.exists(p) else None
    if ACTIVE["index"] is None or ACTIVE["mtime"] != mt:
        idx = {}
        for r in records():
            if r.get("key") and r.get("source") == "tool":
                idx[r["key"]] = r                     # the latest record of a key wins
        ACTIVE["index"], ACTIVE["mtime"] = idx, mt
    return ACTIVE["index"]


def _reusable(r, now, load_sensitive=True):
    """A stored record is reused unless the config says remeasure, the enforced GPU power limit differs, or (for
    speed results) the stored run was under load while the machine is quiet now. Failures (out of memory included)
    are measurements too and are reused like successes."""
    s = ACTIVE["s"]
    if s.cfg.get("remeasure"):
        return False
    old = (r.get("machine") or {}).get("state") or {}
    if old.get("power_limit_w") is not None and now.get("power_limit_w") is not None and old["power_limit_w"] != now["power_limit_w"]:
        return False
    if load_sensitive and old.get("quiet") is False and now.get("quiet") is not False and not s.cfg.get("ignore_load"):
        return False
    return True


def base_record(kind, bin_dir, model_path, argv, env, workload, tag=None, log_path=None, source="tool", mach=None):
    """The common part of a record and its key: machine fingerprint + build (commit and cmake options) + model file +
    settings + workload. The machine state is stored, not keyed (reuse checks it separately)."""
    m, mk = model_id(model_path) if model_path else ({}, "measured")
    b = build_id(bin_dir) if bin_dir else {}
    mach = mach or machine(tag)
    sett = {"argv": [str(x) for x in argv], "env": dict(env or {}), "parsed": parse_argv(argv)}
    parts = [mach.get("fingerprint"), b.get("commit"), b.get("cmake_hash"), m.get("sha256"), m.get("file") if not m.get("sha256") else None,
             sett["argv"], sett["env"], workload]
    if mk == "synthetic-measured":
        # random weights route tokens uniformly across experts, real weights do not: a run on the real file (same
        # SHA-256, same settings) must not reuse a synthetic result, nor the reverse (other keys stay as they were)
        parts.append("synthetic")
    key = _key(*parts)
    return {"id": uuid.uuid4().hex, "ts": now_iso(), "schema": SCHEMA, "kind": kind or mk, "tool_version": tool_version(),
            "source": source, "partial": False, "machine": mach, "build": b, "model": m, "settings": sett,
            "workload": workload, "log_path": log_path, "key": key}


# ------------------------------------------------------------------------------------------------ llama-bench
_BENCH_DEFAULTS = {}


def bench_defaults(bin_dir):
    """llama-bench's own defaults for the workload flags, read from its --help (cached per build); {} without a binary."""
    if bin_dir not in _BENCH_DEFAULTS:
        d = {}
        if bin_dir and os.path.exists(os.path.join(bin_dir, "llama-bench")):
            from . import probe
            d = {f: probe.bench_default(bin_dir, f) for f in ("-p", "-n", "-d", "-r")}
        _BENCH_DEFAULTS[bin_dir] = {k: v for k, v in d.items() if v is not None}
    return _BENCH_DEFAULTS[bin_dir]


def _bench_tests(argv, bin_dir=None, rows=None):
    """The (name, n_prompt, n_gen, depth) tests of a llama-bench call and its repetitions. A flag the call does not set
    takes llama-bench's default (from the binary); without the binary (a deleted build) the tests come from the rows
    it printed."""
    pa, dflt = parse_argv(argv), bench_defaults(bin_dir)

    def lst(k):
        v = pa.get(k, dflt.get(k))
        return None if v is None else [int(x) for x in str(v).split(",") if x != ""]
    ps, ns, ds = lst("-p"), lst("-n"), lst("-d")
    reps = pa.get("-r", dflt.get("-r"))
    reps = int(reps) if reps is not None else None
    if ps is None or ns is None or ds is None:
        tests = []
        for r in rows or []:
            k = "pp" if r.get("n_prompt") and not r.get("n_gen") else "tg"
            tests.append(("%s%d" % (k, r.get("n_prompt") or r.get("n_gen")), r.get("n_prompt") or 0, r.get("n_gen") or 0, r.get("n_depth", 0)))
        return tests, reps
    tests = []
    for d in ds:
        tests += [("pp%d" % p, p, 0, d) for p in ps if p > 0]
        tests += [("tg%d" % n, 0, n, d) for n in ns if n > 0]
    return tests, reps


def _invocation(argv, bin_dir=None):
    """The test lists of the llama-bench call (-p, -n, -d): the order of tests in one process is part of the workload."""
    pa, dflt = parse_argv(argv), bench_defaults(bin_dir)
    return {k[1]: (str(pa[k]) if k in pa else dflt.get(k)) for k in ("-p", "-n", "-d")}


def _bench_settings(argv):
    out, i, a = [], 0, [str(x) for x in argv]
    while i < len(a):
        if a[i] in BENCH_WORKLOAD:
            i += 2
            continue
        out.append(a[i])
        i += 1
    return out


def bench_lookup(bin_dir, model, argv, env):
    """Stored rows for every test of this invocation, or None."""
    if not enabled():
        return None
    tests, reps = _bench_tests(argv, bin_dir)
    inv = _invocation(argv, bin_dir)
    sett = _bench_settings(argv)
    idx = _index()
    now = machine_state()
    mach = {"fingerprint": (ACTIVE["s"].profile() or {}).get("fingerprint"), "state": now}
    found = []
    for name, p, n, d in tests:
        wl = {"tool": "llama-bench", "test": name, "n_prompt": p, "n_gen": n, "depth": d, "reps": reps, "invocation": inv}
        rec = base_record(None, bin_dir, model, sett, env, wl, mach=mach)
        r = idx.get(rec["key"])
        if not r or not _reusable(r, now):
            return None
        found.append(r)
    return found


def bench_from_store(found):
    rows = [r["results"]["raw"] for r in found if (r.get("outcome") or {}).get("ok") and (r.get("results") or {}).get("raw")]
    res = dict((found[0].get("resources") or {}))
    rec = {"rc": 0 if rows else 1, "stdout": "", "stderr": "", "seconds": 0.0, "vram_peak_mib": res.get("vram_peak_mib"),
           "vram_baseline_mib": res.get("vram_baseline_mib"), "rss_peak_mib": res.get("rss_peak_mib"),
           "gpu_power": (found[0].get("results") or {}).get("gpu_power"),
           "failure": None if rows else ((found[0].get("outcome") or {}).get("failure") or "error"),
           "reused": [r["id"] for r in found], "store_ids": [r["id"] for r in found]}
    return rows, rec


def bench_record(bin_dir, model, argv, env, rows, rec, log_path, tag=None, mach=None):
    if not enabled():
        return []
    mach = mach or machine(tag)
    tests, reps = _bench_tests(argv, bin_dir)
    inv = _invocation(argv, bin_dir)
    sett = _bench_settings(argv)
    by = {}
    for r in rows:
        kind = "pp" if r.get("n_prompt") and not r.get("n_gen") else "tg"
        by[("%s%d" % (kind, r.get("n_prompt") or r.get("n_gen")), r.get("n_depth", 0))] = r
    bufs = [{"device": m.group(1), "mib": float(m.group(2))} for m in re.finditer(r"(\S+)\s+compute buffer size =\s+([\d.]+) MiB", rec.get("stderr") or "")]
    out = []
    for name, p, n, d in tests:
        wl = {"tool": "llama-bench", "test": name, "n_prompt": p, "n_gen": n, "depth": d, "reps": reps, "invocation": inv}
        r = base_record(None, bin_dir, model, sett, env, wl, tag, log_path, mach=mach)
        row = by.get((name, d))
        r["results"] = {"raw": row, "samples_ts": (row or {}).get("samples_ts"), "samples_ns": (row or {}).get("samples_ns"),
                        "mean": (row or {}).get("avg_ts"), "stddev": (row or {}).get("stddev_ts"), "unit": "tok/s",
                        "gpu_power": rec.get("gpu_power"), "seconds_invocation": rec.get("seconds")}
        r["resources"] = {"vram_peak_mib": rec.get("vram_peak_mib"), "vram_baseline_mib": rec.get("vram_baseline_mib"),
                          "rss_peak_mib": rec.get("rss_peak_mib"), "compute_buffers_mib": bufs or None}
        err = None if row else ((rec.get("stderr") or "")[-600:] or rec.get("failure"))
        r["outcome"] = {"ok": row is not None, "failure": None if row else (rec.get("failure") or "no result"), "error": err}
        append(r)
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ llama-server
def _prompt_set_id(prompts):
    return _key([{"id": p.get("id"), "messages": p.get("messages"), "n_predict": p.get("n_predict")} for p in prompts])


def server_lookup(bin_dir, model, argv, env, prompts, sampling, seed, load_sensitive=True):
    if not enabled():
        return None
    idx = _index()
    now = machine_state()
    mach = {"fingerprint": (ACTIVE["s"].profile() or {}).get("fingerprint"), "state": now}
    ps = _prompt_set_id(prompts)
    found = []
    for p in prompts:
        wl = {"tool": "llama-server", "test": "chat", "prompt_id": p.get("id"), "prompt_set": ps, "n_predict": p.get("n_predict"),
              "sampling": sampling, "seed": seed}
        rec = base_record(None, bin_dir, model, argv, env, wl, mach=mach)
        r = idx.get(rec["key"])
        if not r or not _reusable(r, now, load_sensitive):
            return None
        found.append(r)
    return found


def server_record(bin_dir, model, argv, env, prompts, sampling, seed, out, log_path, tag=None, mach=None):
    if not enabled():
        return []
    mach = mach or machine(tag)
    ps = _prompt_set_id(prompts)
    res = []
    by = {x.get("id"): x for x in out.get("results") or []}
    for p in prompts:
        wl = {"tool": "llama-server", "test": "chat", "prompt_id": p.get("id"), "prompt_set": ps, "n_predict": p.get("n_predict"),
              "sampling": sampling, "seed": seed}
        r = base_record(None, bin_dir, model, argv, env, wl, tag, log_path, mach=mach)
        x = by.get(p.get("id"))
        r["results"] = dict(x or {}, unit="tok/s", mean=(x or {}).get("predicted_tps"))
        r["resources"] = {"vram_peak_mib": out.get("vram_peak_mib"), "vram_baseline_mib": out.get("vram_baseline_mib")}
        ok = bool(x and x.get("predicted_tps") and not x.get("error"))
        r["outcome"] = {"ok": ok, "failure": None if ok else (out.get("failure") or (x or {}).get("error") or "no result"),
                        "error": (x or {}).get("error") or (out.get("log_tail") or "")[-600:] or None}
        append(r)
        res.append(r)
    return res


def event(kind, bin_dir, model, argv, env, workload, results, resources=None, ok=True, failure=None, log_path=None, tag=None):
    """Any other measurement (router swaps, hook requests, op timings)."""
    if not enabled():
        return None
    r = base_record(kind, bin_dir, model, argv, env, workload, tag, log_path)
    r["results"], r["resources"] = results, resources or {}
    r["outcome"] = {"ok": ok, "failure": failure, "error": None if ok else failure}
    append(r)
    return r


# ------------------------------------------------------------------------------------------------ views
def flatten(r):
    """One CSV row per record."""
    st = (r.get("machine") or {}).get("state") or {}
    res = r.get("results") or {}
    rs = r.get("resources") or {}
    b = r.get("build") or {}
    m = r.get("model") or {}
    w = r.get("workload") or {}
    return {"id": r.get("id"), "ts": r.get("ts"), "kind": r.get("kind"), "source": r.get("source"), "partial": r.get("partial"),
            "machine": (r.get("machine") or {}).get("fingerprint"), "build_dir": b.get("build_dir"), "commit": b.get("commit"),
            "cmake_hash": b.get("cmake_hash"), "model": m.get("file"), "sha256": m.get("sha256"), "repo": m.get("repo"),
            "quant": m.get("quant"), "tool": w.get("tool"), "test": w.get("test"), "depth": w.get("depth"), "reps": w.get("reps"),
            "prompt_id": w.get("prompt_id"), "protocol": w.get("protocol"),
            "settings": " ".join((r.get("settings") or {}).get("argv") or []),
            "env": ";".join("%s=%s" % kv for kv in sorted(((r.get("settings") or {}).get("env") or {}).items())),
            "mean": res.get("mean"), "stddev": res.get("stddev"), "unit": res.get("unit"),
            "samples": ";".join(str(x) for x in (res.get("samples_ts") or [])),
            "vram_peak_mib": rs.get("vram_peak_mib"), "ok": (r.get("outcome") or {}).get("ok"),
            "failure": (r.get("outcome") or {}).get("failure"), "power_limit_w": st.get("power_limit_w"),
            "sm_clock_mhz": st.get("sm_clock_mhz"), "gpu_temp_c": st.get("gpu_temp_c"), "load_1m": st.get("load_1m"),
            "quiet": st.get("quiet"), "log_path": r.get("log_path")}


def export_csv(csv_path, pred=None):
    import csv
    rows = [flatten(r) for r in records() if pred is None or pred(r)]
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    cols = list(flatten({}).keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    log("exported %d records to %s" % (len(rows), csv_path))
    return len(rows)


def counts():
    from collections import Counter
    rs = records()
    return {"total": len(rs),
            "by_kind": dict(Counter(r.get("kind") for r in rs)),
            "by_model": dict(Counter((r.get("model") or {}).get("file") for r in rs)),
            "by_build": dict(Counter((r.get("build") or {}).get("build_dir") for r in rs)),
            "by_source": dict(Counter((r.get("source") or "").split(":")[0] for r in rs)),
            "partial": sum(1 for r in rs if r.get("partial"))}
