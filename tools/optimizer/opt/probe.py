"""Probe run settings for build comparison, found by rules and measurement on this machine (never typed in):

  threads  the P-core count of a hybrid CPU (hwdetect), else the physical core count
  ubatch   llama-bench's own default (parsed from its --help), halved after every out-of-memory
  KV type  llama-bench's own default first; after OOM at the smallest ubatch allowed, the next smaller KV type the
           build compiles flash-attention kernels for (bits per element from the tree's type table)
  layers   all on the GPU when llama.cpp's own projection fits the measured free VRAM, else llama-fit-params' fitted
           arguments (-ngl / -ot), which is llama.cpp's own placement
The same probe settings are then used for every build variant, so the comparison is fair.
"""
import os
import re
import shlex

from . import bench
from .common import log, run
from .gguf import GGML_TYPES


def bench_default(bin_dir, flag):
    rc, out, err = run([os.path.join(bin_dir, "llama-bench"), "--help"], timeout=60)
    txt = (out or "") + (err or "")
    # the flag as an option token at the start of its help line ("  -p, --n-prompt <n>  (default: 512)"), not as a
    # substring of another option ("--prio", "--fit-target")
    m = re.search(r"(?m)^\s*(?:-[\w-]+,\s*)*%s[,\s][^\n]*\(default:\s*([^)]*)\)" % re.escape(flag), txt)
    return (m.group(1).strip() or None) if m else None


def kv_bits(t):
    for tid, (name, blk, nbytes) in GGML_TYPES.items():
        if name.lower() == t.lower() and blk:
            return 8.0 * nbytes / blk
    return None


def threads_rule(profile):
    hy = (profile.get("cpu") or {}).get("hybrid") or {}
    if hy.get("p_cores"):
        return len(hy["p_cores"]), "P-cores of a hybrid CPU (%d)" % len(hy["p_cores"])
    n = (profile.get("cpu") or {}).get("physical_cores") or os.cpu_count()
    return n, "physical cores (%d)" % n


def fitted_placement(bin_dir, model_path, ctx, margin_mib, extra=()):
    """llama.cpp's own fit: the CLI args llama-fit-params prints (e.g. '-c 4096 -ngl 48 -ot ...')."""
    cmd = [os.path.join(bin_dir, "llama-fit-params"), "-m", model_path, "-c", str(ctx), "-fitt", str(margin_mib)] + list(extra)
    rc, out, err = run(cmd, timeout=300)
    line = (out or "").strip().splitlines()[-1] if (out or "").strip() else ""
    # shell-quoted (the -ot patterns): split like a shell, or the quotes become part of the pattern
    args = shlex.split(line) if line.startswith("-") else []
    return args, {"cmd": cmd, "rc": rc, "fitted": line}


def find_probe(bin_dir, model_path, profile, kv_candidates, prompt, gen, work, name, margin_mib, ctx_for_fit=None):
    """Returns (args, trail): the first settings that run end to end without failure, and every attempt."""
    t, t_why = threads_rule(profile)
    ubd, kv0 = bench_default(bin_dir, "-ub"), bench_default(bin_dir, "-ctk")
    if not ubd or not kv0:
        raise SystemExit("could not read llama-bench's defaults from its --help (-ub, -ctk)")
    ub = int(ubd)
    kvs = [kv0] + [k for k in sorted(kv_candidates, key=lambda k: -(kv_bits(k) or 0)) if k != kv0 and (kv_bits(k) or 99) < (kv_bits(kv0) or 0)]
    place, fit_rec = fitted_placement(bin_dir, model_path, ctx_for_fit or (prompt + gen), margin_mib)
    ngl = []
    if place:
        # keep llama.cpp's layer/tensor placement, drop its context choice (the probe sets its own)
        i = 0
        while i < len(place):
            if place[i] in ("-ngl", "-ot", "--n-gpu-layers", "--override-tensor", "-ncmoe", "--n-cpu-moe"):
                ngl += [place[i], place[i + 1]]
                i += 2
            else:
                i += 1
    if not ngl:
        ngl = ["-ngl", "999"]
    trail = [{"fit": fit_rec}]
    for kv in kvs:
        u = ub
        while u >= 32:
            args = ngl + ["-fa", "on", "-t", t, "-ub", u, "-ctk", kv, "-ctv", kv, "-p", prompt, "-n", gen]
            rows, rec = bench.llama_bench(bin_dir, model_path, args + ["-r", 1],
                                          log_path=os.path.join(work, "probe", name, "ub%d_%s.log" % (u, kv)))
            trail.append({"ub": u, "kv": kv, "failure": rec["failure"], "vram_peak_mib": rec["vram_peak_mib"]})
            if rec["failure"] is None and rows:
                log("probe %s: %s" % (name, " ".join(str(a) for a in args)))
                return [str(a) for a in args], trail, {"threads_rule": t_why, "ub_default": ub, "kv_default": kv0}
            if rec["failure"] != "oom":
                break
            u //= 2
    return None, trail, {"threads_rule": t_why}
