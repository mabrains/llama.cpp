"""Routing and finite check of a model file before its speed is measured (bench/routestat.cpp).

A synthetic copy can be numerically broken: on 2026-12-13 one went inf/NaN within a few hundred tokens (a recurrent
decay with the wrong sign), after which every token picked the same 8 of 256 experts. Its decode then never touched
the experts paged out of RAM and measured about 3x too fast, and nothing in llama-bench's output showed it. This
check decodes a few random tokens at a short and a long depth and reports, per depth, the distinct experts chosen
against uniform routing, the top-k overlap of consecutive tokens, the router logit spread, and output logits that are
not finite. verdict() fails a file whose activations are not finite or whose routing collapsed.

routestat links libllama, so it is built against the headers and libraries of the build whose binaries the sweep runs
(an install's include/ and lib/, or this source tree's headers with a build tree's bin/), once per library and source.
"""
import hashlib
import json
import os
import shutil

from .common import TOOL_DIR, TREE_DIR, log, run

SRC = os.path.join(TOOL_DIR, "bench", "routestat.cpp")
LIBS = ["-lllama", "-lggml", "-lggml-base", "-lggml-cpu"]
MIN_DISTINCT_SHARE = 0.5   # distinct experts per decode window, against uniform routing (a collapse gives k/n_e)


def _layout(bin_dir):
    """(include dirs, lib dir) matching the binaries in bin_dir, or None."""
    inst_inc, inst_lib = os.path.join(bin_dir, "..", "include"), os.path.join(bin_dir, "..", "lib")
    if os.path.exists(os.path.join(inst_inc, "llama.h")) and os.path.exists(os.path.join(inst_lib, "libllama.so")):
        return [os.path.realpath(inst_inc)], os.path.realpath(inst_lib)
    if os.path.exists(os.path.join(bin_dir, "libllama.so")):
        return [os.path.join(TREE_DIR, "include"), os.path.join(TREE_DIR, "ggml", "include")], os.path.realpath(bin_dir)
    return None


def build(bin_dir, work):
    """Path of a routestat built for bin_dir's libraries, or (None, why)."""
    lay = _layout(bin_dir)
    if not lay:
        return None, "no llama.h / libllama.so next to %s" % bin_dir
    cxx = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        return None, "no C++ compiler"
    incs, lib = lay
    h = hashlib.sha256()
    with open(SRC, "rb") as f:
        h.update(f.read())
    h.update(os.path.realpath(os.path.join(lib, "libllama.so")).encode())
    exe = os.path.join(work, "bench", "routestat-" + h.hexdigest()[:12])
    if os.path.exists(exe):
        return exe, None
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    cmd = [cxx, "-O2", "-std=c++17", "-Wno-deprecated-declarations", SRC] + ["-I" + d for d in incs] + ["-L" + lib] + LIBS
    cmd += ["-Wl,-rpath," + lib, "-o", exe + ".tmp"]
    rc, out, err = run(cmd, timeout=600)
    if rc != 0:
        return None, "routestat build failed: %s" % (err or out or rc)[-400:]
    os.replace(exe + ".tmp", exe)
    return exe, None


def placement(args):
    """(-ngl, -ncmoe) of a llama-bench argument list; other placement flags are not replicated (the routing does not
    depend on where the weights sit)."""
    a = [str(x) for x in args]
    ngl = a[a.index("-ngl") + 1] if "-ngl" in a else "999"
    ncmoe = a[a.index("-ncmoe") + 1] if "-ncmoe" in a else "0"
    return ngl, ncmoe


def parse(text):
    """The JSON lines routestat prints, one per depth."""
    rows = []
    for ln in (text or "").splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    return rows


def verdict(rows, synthetic=True):
    """(ok, why): not ok when output logits are not finite, router logits are NaN, or (synthetic weights only) routing
    collapsed. A real model may route to few experts on purpose (Qwen4: ~85 of 222 per 64 tokens, found 2026-12-14),
    so a real file's spread is recorded, not judged."""
    if not rows:
        return False, "no result"
    for r in rows:
        d = r.get("depth")
        if r.get("logits_nonfinite"):
            return False, "depth %s: %s of %s decode tokens have non-finite logits" % (d, r["logits_nonfinite"], r.get("tokens"))
        if r.get("moe_layers"):
            if r.get("logit_sd") is None:
                return False, "depth %s: router logits are not finite" % d
            uni = r.get("distinct_uniform") or 0
            if synthetic and uni and (r.get("distinct") or 0) < MIN_DISTINCT_SHARE * uni:
                return False, "depth %s: %.1f distinct experts per %s tokens, uniform routing gives %.1f" % (
                    d, r.get("distinct") or 0, r.get("tokens"), uni)
    return True, "finite; " + ", ".join(
        "depth %s: %s/%s distinct experts" % (r["depth"], r.get("distinct"), round(r.get("distinct_uniform") or 0, 1))
        if r.get("moe_layers") else "depth %s: dense" % r["depth"] for r in rows)


def check(bin_dir, work, model, args, threads, depths=(0, 4096), tokens=64, timeout=1800, synthetic=True):
    """Run the check on model with the placement in args. Returns a dict for the sweep record: ok (None when the
    check could not run), why, rows."""
    exe, why = build(bin_dir, work)
    if not exe:
        log("routing check skipped: %s" % why)
        return {"ok": None, "why": why, "rows": []}
    ngl, ncmoe = placement(args)
    cmd = [exe, "-m", model, "-ngl", ngl, "-ncmoe", ncmoe, "-d", ",".join(str(d) for d in depths), "-n", str(tokens),
           "-t", str(threads)]
    rc, out, err = run(cmd, timeout=timeout)
    rows = parse(out)
    if rc != 0 and not rows:
        return {"ok": None, "why": "routestat rc %s: %s" % (rc, (err or "")[-300:]), "rows": []}
    ok, why = verdict(rows, synthetic)
    log("routing check %s: %s" % ("ok" if ok else "FAILED", why))
    return {"ok": ok, "why": why, "rows": rows, "depths": list(depths), "tokens": tokens}
