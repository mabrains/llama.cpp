"""RAM budget for planning: free RAM read only on a quiet machine, minus what the user leaves for other apps.

A reading taken while another job holds memory or CPU would make the RAM tier too small (or too large once that job
ends), so the reading waits for the quiet check and cannot be forced with --ignore-load. The amount to leave for other
apps is the user's: asked in interactive mode, read from the config (`ram_leave_gib`) in batch mode.

A memory limit on this process's cgroup (a systemd user slice, a service's MemoryHigh/MemoryMax, a container) caps
the budget too: page cache of mmapped weights counts against it, so experts placed in RAM beyond it are evicted and
read from the SSD again on every pass. The limit's room (limit minus what the group holds besides reclaimable page
cache) is the cap.
"""
from .common import GIB, cgroup_memory, log, now_iso
from . import quiet


def _meminfo():
    out = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return out


def measure(s):
    """Measure free RAM on a quiet machine, ask how much to leave, store and return the budget record."""
    # the available-RAM condition of the quiet check is the quantity measured here, so it does not gate the reading;
    # load, busy processes and memory pressure do
    tag = quiet.wait_quiet(s.ui, ignore_load=False, max_wait_s=s.cfg.get("max_wait_s", 1800), allow_override=False,
                           th_override={"mem_available_frac": 0.0})
    mi = _meminfo()
    avail, total = mi.get("MemAvailable"), mi.get("MemTotal")
    if not avail or not total:
        raise SystemExit("could not read MemAvailable/MemTotal from /proc/meminfo")
    leave = s.cfg.get("ram_leave_gib")
    if leave is None:
        leave = (s.state.get("ram_budget") or {}).get("leave_gib")
    if s.ui.interactive:
        a = s.ui.ask("Free RAM now: %.1f GiB of %.1f GiB (read on a quiet machine). How many GiB should stay free for "
                     "other apps?" % (avail / GIB, total / GIB), None if leave is None else str(leave))
        try:
            leave = float(a)
        except (TypeError, ValueError):
            raise SystemExit("need a number of GiB to leave for other apps")
    elif leave is None:
        raise SystemExit("batch mode: set ram_leave_gib in the config (GiB of RAM to leave for other apps); free RAM now "
                         "is %.1f GiB of %.1f GiB" % (avail / GIB, total / GIB))
    budget = max(0, int(avail - float(leave) * GIB))
    cap = ((s.state.get("caps") or {}).get("ram_gib") or (s.cfg.get("caps") or {}).get("ram_gib"))
    if cap:
        budget = min(budget, int(float(cap) * GIB))
    cg = cgroup_memory()
    cgt = (cg or {}).get("tightest")
    limited_by = "free RAM"
    if cgt and cgt["room_bytes"] < budget:
        budget, limited_by = int(cgt["room_bytes"]), "cgroup %s memory limit" % cgt["cgroup"]
    rec = {"at": now_iso(), "available_bytes": avail, "total_bytes": total, "leave_gib": float(leave), "cap_gib": cap,
           "cgroup": cgt, "limited_by": limited_by, "budget_bytes": budget, "quiet": tag, "kind": "measured on a quiet machine"}
    s.state["ram_budget"] = rec
    s.save()
    log("RAM budget: %.1f GiB (free %.1f GiB on a quiet machine, %.1f GiB left for other apps%s%s)" % (
        budget / GIB, avail / GIB, float(leave), ", cap %s GiB" % cap if cap else "",
        "; limited by the %s: %.1f GiB (memory.high %s, memory.max %s), %.1f GiB of it in use" % (
            limited_by, cgt["limit_bytes"] / GIB, cgt["high_bytes"], cgt["max_bytes"], cgt["in_use_bytes"] / GIB)
        if limited_by != "free RAM" else ""))
    return rec
