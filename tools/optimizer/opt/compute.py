"""Processing speed of llama.cpp's own kernels on this machine, per weight type and backend.

`test-backend-ops perf` times MUL_MAT (dense weights) and MUL_MAT_ID (MoE experts) at the decode width (n=1) and a
prompt width (n=512) on every backend (the GPU and the CPU). The weight bytes one run reads give the effective read
rate (decode is bound by it); the FLOPs per run give the compute rate (prompt processing is bound by it).

test-backend-ops repeats each op on the same weights: when they fit in the last-level cache (GPU L2, CPU L3) the read
rate is the cache's, not DRAM's. Such rows are flagged `cache_resident` and are not a DRAM rate.
"""
import os
import re

from .common import log, now_iso, run
from .gguf import GGML_TYPES

ANSI = re.compile(r"\x1b\[[0-9;]*m")
LINE = re.compile(r"^\s*(MUL_MAT(?:_ID)?)\((.*)\):\s+(\d+) runs -\s+([\d.]+) us/run -\s+([\d.]+) (\w?)FLOP/run -\s+([\d.]+) (\w?)FLOPS")
UNIT = {"": 1.0, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}


def _bits(type_name):
    for _, (name, blk, nbytes) in GGML_TYPES.items():
        if name.lower() == type_name.lower() and blk:
            return 8.0 * nbytes / blk
    return None


def parse(out):
    """Rows of test-backend-ops perf console output: op, params, us per run, FLOP per run, FLOPS."""
    rows = []
    for line in (out or "").splitlines():
        m = LINE.match(ANSI.sub("", line))
        if not m:
            continue
        params = dict(kv.split("=", 1) for kv in re.split(r",(?![^\[]*\])", m.group(2)) if "=" in kv)
        rows.append({"op": m.group(1), "params": params, "runs": int(m.group(3)), "us": float(m.group(4)),
                     "flop": float(m.group(5)) * UNIT.get(m.group(6), 1.0), "flops": float(m.group(7)) * UNIT.get(m.group(8), 1.0)})
    return rows


def weight_bytes(row):
    """Weight bytes one run reads: m x k of type_a, times the experts used for MUL_MAT_ID at n=1."""
    p = row["params"]
    b = _bits(p.get("type_a", ""))
    if not b:
        return None
    mats = int(p.get("n_used", 1)) if row["op"] == "MUL_MAT_ID" and int(p.get("n", 1)) == 1 else \
        (int(p.get("n_mats", 1)) if row["op"] == "MUL_MAT_ID" else 1)
    return int(p.get("m", 0)) * int(p.get("k", 0)) * b / 8 * mats


def probe(bin_dir, type_names, backends, llc_bytes=None, timeout=1800):
    """Time the weight types on each backend. llc_bytes: {backend: last-level cache bytes} for the cache flag."""
    exe = os.path.join(bin_dir, "test-backend-ops")
    out = {"at": now_iso(), "bin_dir": bin_dir, "rows": [], "summary": {}}
    for be in backends:
        for op in ("MUL_MAT", "MUL_MAT_ID"):
            for t in sorted(set(type_names)):
                rc, so, se = run([exe, "perf", "-b", be, "-o", op, "-p", r"type_a=%s,.*,n=(1|512)," % t.lower()], timeout=timeout)
                rows = parse(so)
                if rc != 0 and not rows:
                    log("probe-compute: %s %s %s failed (rc %s)" % (be, op, t, rc))
                for r in rows:
                    wb = weight_bytes(r)
                    r.update(backend=be, type=t.lower(), n=int(r["params"].get("n", 0)), weight_bytes=wb,
                             read_gbps=round(wb / (r["us"] * 1e-6) / 1e9, 1) if wb and r["us"] else None,
                             tflops=round(r["flops"] / 1e12, 3),
                             cache_resident=bool(wb and (llc_bytes or {}).get(be) and wb <= llc_bytes[be]))
                    out["rows"].append(r)
    for r in out["rows"]:
        k = "%s|%s|%s" % (r["backend"], r["op"], r["type"])
        s = out["summary"].setdefault(k, {"backend": r["backend"], "op": r["op"], "type": r["type"]})
        if r["n"] == 1:
            if (r["read_gbps"] or 0) > (s.get("decode_read_gbps") or 0):
                s.update(decode_read_gbps=r["read_gbps"], decode_us=r["us"], decode_cache_resident=r["cache_resident"],
                         decode_shape=r["params"])
        elif r["n"] == 512 and r["tflops"] > (s.get("prompt_tflops") or 0):
            s.update(prompt_tflops=r["tflops"], prompt_shape=r["params"])
    return out


def llc_sizes(profile):
    """{backend: bytes} of the last-level caches the profile knows (NVIDIA L2 from membw, CPU L3 from the topology)."""
    out = {}
    g = ((profile.get("measurements") or {}).get("gpu") or {})
    if g.get("l2_mib"):
        out["CUDA0"] = g["l2_mib"] << 20
    caches = (profile.get("cpu") or {}).get("caches_cpu0") or []
    llc = max((c.get("size_bytes") or 0 for c in caches if c.get("type") in ("Unified", "Data")), default=0)
    if llc:
        out["CPU"] = int(llc)
    return out
