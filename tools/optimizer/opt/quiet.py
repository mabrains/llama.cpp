"""Quiet-machine check: is the machine idle enough for a benchmark to mean something?

Looks at the load average, the top CPU consumers visible to this user, GPU utilisation and memory in use (and which
processes hold the GPU), and memory pressure (PSI on Linux, MemAvailable otherwise). Every benchmark result is tagged
with the snapshot taken just before it, so a number measured under load says so.

The GPU rule is strict and separate from the CPU rule: a benchmark never starts while another process holds the GPU
(the measurement would be wrong and the other job could run out of memory). --ignore-load only waives the CPU and
memory conditions.
"""
import os
import re
import time

from .common import log, run

# thresholds are rules of the check, not machine numbers
DEFAULTS = {
    "load_per_cpu": 0.10,        # 1-minute load average / logical CPUs
    "load_abs_min": 1.0,         # always tolerate this much load (shells, the desktop)
    "cpu_busy_pct": 50.0,        # a single foreign process above this %CPU counts as busy
    "gpu_util_pct": 10.0,
    "gpu_foreign_mib": 300,      # memory held by other compute processes
    "mem_psi_some_avg10": 5.0,
    "mem_available_frac": 0.15,
}


def _proc_cpu_times():
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % d) as f:
                s = f.read()
            r = s.rindex(")")
            comm = s[s.index("(") + 1:r]
            f2 = s[r + 2:].split()
            out[int(d)] = (comm, int(f2[11]) + int(f2[12]))
        except (OSError, ValueError, IndexError):
            continue
    return out


def _uid_name(pid):
    try:
        uid = os.stat("/proc/%d" % pid).st_uid
        import pwd
        return pwd.getpwuid(uid).pw_name
    except (OSError, KeyError, ImportError):
        return None


def top_cpu(sample_s=1.0, n=5):
    """Top CPU consumers over a short window (Linux /proc). Only processes visible to this user appear."""
    if not os.path.isdir("/proc"):
        return []
    a = _proc_cpu_times()
    t0 = time.time()
    time.sleep(sample_s)
    b = _proc_cpu_times()
    dt = time.time() - t0
    hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    me = os.getpid()
    rows = []
    for pid, (comm, tb) in b.items():
        if pid == me or pid not in a:
            continue
        pct = 100.0 * (tb - a[pid][1]) / hz / dt
        if pct >= 1.0:
            rows.append({"pid": pid, "comm": comm, "cpu_pct": round(pct, 1), "same_user": _uid_name(pid) == _uid_name(me)})
    rows.sort(key=lambda r: -r["cpu_pct"])
    # group by command name (16 workers of one job are one consumer)
    groups = {}
    for r in rows:
        g = groups.setdefault(r["comm"], {"comm": r["comm"], "processes": 0, "cpu_pct": 0.0})
        g["processes"] += 1
        g["cpu_pct"] = round(g["cpu_pct"] + r["cpu_pct"], 1)
    return sorted(groups.values(), key=lambda g: -g["cpu_pct"])[:n]


def _psi(kind):
    try:
        txt = open("/proc/pressure/%s" % kind).read()
    except OSError:
        return None
    m = re.search(r"some avg10=([\d.]+) avg60=([\d.]+)", txt)
    return {"some_avg10": float(m.group(1)), "some_avg60": float(m.group(2))} if m else None


def _meminfo():
    d = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0]) * 1024
    except (OSError, ValueError):
        return None
    return {"total_bytes": d.get("MemTotal"), "available_bytes": d.get("MemAvailable")}


def gpu_state():
    """NVIDIA GPUs through nvidia-smi: utilisation, memory used, compute processes. Empty list if none."""
    rc, out, _ = run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                      "--format=csv,noheader,nounits"], timeout=20)
    if rc != 0:
        return []
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        try:
            gpus.append({"index": int(p[0]), "util_pct": float(p[1]), "mem_used_mib": float(p[2]), "mem_total_mib": float(p[3]),
                         "processes": []})
        except (ValueError, IndexError):
            continue
    rc, out, _ = run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
                      "--format=csv,noheader,nounits"], timeout=20)
    if rc == 0 and gpus:
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 4:
                continue
            try:
                gpus[0 if len(gpus) == 1 else 0]["processes"].append({"pid": int(p[1]), "name": os.path.basename(p[2]),
                                                                      "used_mib": float(p[3]) if p[3].replace(".", "").isdigit() else None})
            except ValueError:
                continue
    return gpus


def _cpu_stat():
    """(busy, total) jiffies of all CPUs from /proc/stat, or None."""
    try:
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:9]]
    except (OSError, ValueError):
        return None
    return sum(v) - v[3] - v[4], sum(v)     # idle and iowait are not busy


def snapshot(sample_s=1.0):
    try:
        l1, l5, l15 = os.getloadavg()
    except (OSError, AttributeError):
        l1 = l5 = l15 = None
    c0 = _cpu_stat()
    top = top_cpu(sample_s)
    c1 = _cpu_stat()
    busy = None
    if c0 and c1 and c1[1] > c0[1]:
        # CPUs busy during the sampling window: unlike the 1-minute load average it does not remember our own
        # finished run, and it counts every user's processes (the per-process list only shows visible ones)
        busy = round((c1[0] - c0[0]) / (c1[1] - c0[1]) * (os.cpu_count() or 1), 2)
    return {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "loadavg": [l1, l5, l15],
        "cpus": os.cpu_count(),
        "cpu_busy": busy,
        "top_cpu": top,
        "gpus": gpu_state(),
        "mem": _meminfo(),
        "psi_memory": _psi("memory"),
        "psi_cpu": _psi("cpu"),
    }


def assess(s, th=None, own_pids=(), instant=False):
    """Returns (cpu_quiet, gpu_free, reasons).
    instant: judge CPU load by the CPUs busy right now instead of the 1-minute load average (for a check right after
    this tool's own run, which the load average still counts for a minute or two)."""
    th = dict(DEFAULTS, **(th or {}))
    reasons, cpu_quiet, gpu_free = [], True, True
    l1 = (s.get("loadavg") or [None])[0]
    ncpu = s.get("cpus") or 1
    limit = max(th["load_abs_min"], th["load_per_cpu"] * ncpu)
    if instant and s.get("cpu_busy") is not None:
        if s["cpu_busy"] > limit:
            cpu_quiet = False
            reasons.append("%.1f of %d CPUs busy" % (s["cpu_busy"], ncpu))
    elif l1 is not None and l1 > limit:
        cpu_quiet = False
        reasons.append("load average %.1f on %d CPUs" % (l1, ncpu))
    busy = [g for g in s.get("top_cpu") or [] if g["cpu_pct"] >= th["cpu_busy_pct"]]
    if busy:
        cpu_quiet = False
        reasons.append("busy: " + ", ".join("%s x%d %.0f%%" % (g["comm"], g["processes"], g["cpu_pct"]) for g in busy[:3]))
    pm = s.get("psi_memory")
    if pm and pm["some_avg10"] > th["mem_psi_some_avg10"]:
        cpu_quiet = False
        reasons.append("memory pressure (PSI some avg10 %.1f)" % pm["some_avg10"])
    m = s.get("mem")
    if m and m.get("total_bytes") and m.get("available_bytes") is not None and m["available_bytes"] < th["mem_available_frac"] * m["total_bytes"]:
        cpu_quiet = False
        reasons.append("low available RAM (%.1f GiB)" % (m["available_bytes"] / 2 ** 30))
    for g in s.get("gpus") or []:
        foreign = [p for p in g["processes"] if p["pid"] not in own_pids]
        if foreign:
            gpu_free = False
            reasons.append("GPU %d in use by %s" % (g["index"], ", ".join("%s(%s MiB)" % (p["name"], p["used_mib"]) for p in foreign)))
        elif g["util_pct"] > th["gpu_util_pct"]:
            gpu_free = False
            reasons.append("GPU %d utilisation %.0f%%" % (g["index"], g["util_pct"]))
    return cpu_quiet, gpu_free, reasons


THRESHOLDS = {}       # overrides from the config key "quiet" (set by the CLI)
LAST_TAG = [None]     # the load tag of the latest quiet check (stored with the measurement that follows it)


def load_tag(s, ignored, instant=False):
    """The compact tag stored next to every measured number."""
    cpu_quiet, gpu_free, reasons = assess(s, THRESHOLDS, instant=instant)
    LAST_TAG[0] = {"at": s["at"], "loadavg_1m": (s.get("loadavg") or [None])[0], "cpus": s.get("cpus"),
                   "cpu_busy": s.get("cpu_busy"), "judged_by": "cpu_busy" if instant else "loadavg_1m",
                   "top_cpu": [{"comm": g["comm"], "processes": g["processes"], "cpu_pct": g["cpu_pct"]} for g in (s.get("top_cpu") or [])[:3]],
                   "gpu_util_pct": [g["util_pct"] for g in s.get("gpus") or []],
                   "gpu_mem_used_mib": [g["mem_used_mib"] for g in s.get("gpus") or []],
                   "quiet": cpu_quiet and gpu_free, "cpu_quiet": cpu_quiet, "reasons": reasons,
                   "run_under_load": (not cpu_quiet) and bool(ignored)}
    return LAST_TAG[0]


def wait_quiet(ui, ignore_load=False, max_wait_s=1800, interval_s=20, need=3, gpu_only=False, allow_override=True, th_override=None,
               instant=False):
    """Block until the machine is quiet (3 checks in a row) or the limit is hit.
    instant=True right after this tool's own run: CPU load is judged by the CPUs busy now (see assess).
    Interactive: warn and ask whether to wait, run anyway or abort. Batch: wait up to max_wait_s; then run only with
    --ignore-load (results are tagged as run under load). The GPU must always be free; that is never waived.
    allow_override=False: the caller needs a quiet reading (no "run anyway", --ignore-load does not apply).
    Returns the load tag of the last snapshot."""
    deadline = time.time() + max_wait_s
    ok = 0
    asked = False
    th = dict(THRESHOLDS, **(th_override or {}))
    if not allow_override:
        ignore_load = False
    while True:
        s = snapshot()
        cpu_quiet, gpu_free, reasons = assess(s, th, instant=instant)
        if not gpu_free:
            ok = 0
            if time.time() > deadline:
                raise SystemExit("GPU still in use by another process after %d s: %s" % (max_wait_s, "; ".join(reasons)))
            log("waiting: GPU not free (%s)" % "; ".join(r for r in reasons if r.startswith("GPU")))
            time.sleep(interval_s)
            continue
        if cpu_quiet or gpu_only:
            ok += 1
            if ok >= need or gpu_only:
                return load_tag(s, False, instant)
            time.sleep(min(interval_s, 5))
            continue
        ok = 0
        if ignore_load:
            log("machine not quiet (%s); running anyway (--ignore-load), results tagged" % "; ".join(reasons))
            return load_tag(s, True, instant)
        if ui.interactive and not asked:
            asked = True
            print("The machine is not quiet: " + "; ".join(reasons))
            if not allow_override:
                a = ui.ask("this reading needs a quiet machine: wait for it, or abort?", "wait", ["wait", "abort"])
            else:
                a = ui.ask("wait for it, run anyway (results tagged as under load), or abort?", "wait", ["wait", "run", "abort"])
            if a == "run":
                return load_tag(s, True, instant)
            if a == "abort":
                raise SystemExit("aborted: machine not quiet")
        if time.time() > deadline:
            raise SystemExit("machine not quiet after %d s (%s); rerun later%s" % (max_wait_s, "; ".join(reasons),
                             " or pass --ignore-load" if allow_override else " (this reading cannot be taken under load)"))
        log("waiting for a quiet machine: " + "; ".join(reasons))
        time.sleep(interval_s)
