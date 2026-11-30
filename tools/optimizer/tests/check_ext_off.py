#!/usr/bin/env python3
"""Check that the LLAMA_EXT_MODEL_TUNE sources compile to the same code as a base revision when the switch is OFF.

For every tracked C/C++ file that mentions LLAMA_EXT_MODEL_TUNE (and exists in the base revision), preprocess the base
revision's text and the working copy with the switch undefined, normalise __FILE__/__LINE__ in the output, and compare.
Files new since the base revision must compile to nothing with the switch OFF.

  python3 -I tools/optimizer/tests/check_ext_off.py [--base HEAD] [--build-dir build] [--cxx g++]
Writes temporary copies into --scratch (default: a directory under the system temp dir is NOT used; pass one).
"""
import argparse
import os
import re
import subprocess
import sys

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=TREE, **kw)


def preprocess(cxx, path, includes):
    p = subprocess.run([cxx, "-std=c++17", "-E", "-P", "-DNDEBUG"] + includes + [path], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit("preprocessing failed for %s:\n%s" % (path, p.stderr[-2000:]))
    out = [ln for ln in p.stdout.splitlines() if ln.strip()]
    return [re.sub(r'"[^"]*", \d+', '"F", L', ln) for ln in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="HEAD")
    ap.add_argument("--build-dir", default="build", help="a configured build dir (for generated headers)")
    ap.add_argument("--cxx", default="g++")
    ap.add_argument("--scratch", required=True, help="directory for temporary copies (outside the tree)")
    a = ap.parse_args()
    os.makedirs(a.scratch, exist_ok=True)
    files = sh(["git", "grep", "-l", "LLAMA_EXT_MODEL_TUNE", "--", "*.cpp", "*.h"]).stdout.split()
    files += [ln[3:] for ln in sh(["git", "status", "--porcelain", "--untracked-files=all"]).stdout.splitlines() if ln.startswith("?? ") and ln.endswith((".cpp", ".h"))]
    bd = os.path.join(TREE, a.build_dir)
    inc = []
    for d in ("common", "include", "ggml/include", "vendor", "src", "tools/server", "tools/mtmd"):
        inc.append("-I" + os.path.join(TREE, d))
    for d in ("common", "tools/server"):
        inc.append("-I" + os.path.join(bd, d))
    bad = 0
    for f in sorted(set(files)):
        if not f.endswith(".cpp"):
            continue
        base = sh(["git", "show", "%s:%s" % (a.base, f)])
        mod_path = os.path.join(TREE, f)
        incs = inc + ["-I" + os.path.join(TREE, os.path.dirname(f))]
        mod = preprocess(a.cxx, mod_path, incs)
        if base.returncode != 0:
            ok = not mod or all(not ln.strip() for ln in mod)
            print("%-40s new file: %s with the switch OFF" % (f, "compiles to nothing" if ok else "NOT EMPTY"))
            bad += not ok
            continue
        tmp = os.path.join(a.scratch, os.path.basename(f))
        with open(tmp, "w") as fh:
            fh.write(base.stdout)
        orig = preprocess(a.cxx, tmp, incs)
        same = orig == mod
        print("%-40s %s (%d lines)" % (f, "identical with the switch OFF" if same else "DIFFERS", len(mod)))
        bad += not same
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
