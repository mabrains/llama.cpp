#!/usr/bin/env python3
"""Check that the ext option sources compile to the same code as a base revision when the switch is OFF.

The options come from a registry file next to this script (ext_options.txt: one name per line, '#' comments allowed).
Add a name with --option NAME (repeatable); the list is the registry plus the --option names, de-duplicated, in order.

For every tracked or untracked source file that mentions one of the options (and exists in the base revision),
preprocess the base revision's text and the working copy with the options undefined, normalise __FILE__/__LINE__ in
the output, and compare. Files new since the base revision must compile to nothing with the options OFF.

Every source file is preprocessed: .cpp and headers with --cxx, .c with --cc (-std=c11), .cu/.cuh with --cxx as C++17
with -D__CUDACC__ and --nvcc-include (plus the ggml include dirs for files under ggml/). A file that cannot be
preprocessed is printed with its error and counted as DIFFERS. CMake files that mention an option are listed but not
checked. The run ends with a summary line and exits 1 if any file differs.

A file matches when it mentions an option name, or a longer name that starts with it (NAME_TABLE for NAME).

  python3 -I tools/optimizer/tests/check_ext_off.py [--base HEAD] [--build-dir build] [--cxx g++] [--cc gcc]
                                                    [--nvcc-include DIR] [--options FILE] [--option NAME ...]
                                                    --scratch DIR
Writes temporary copies into --scratch (default: a directory under the system temp dir is NOT used; pass one).
"""
import argparse
import os
import re
import subprocess
import sys

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext_options.txt")
SOURCE_PATHSPECS = ["*.cpp", "*.h", "*.hpp", "*.c", "*.cu", "*.cuh"]
SOURCE_SUFFIXES = (".cpp", ".h", ".hpp", ".c", ".cu", ".cuh")
CMAKE_PATHSPECS = ["*CMakeLists.txt", "*.cmake"]
CMAKE_SUFFIXES = ("CMakeLists.txt", ".cmake")
DEFAULT_NVCC_INCLUDE = "/usr/local/cuda/include" if os.path.isdir("/usr/local/cuda/include") else None
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=TREE, **kw)


class PreprocessError(Exception):
    pass


def preprocess(cmd, path, flags):
    p = subprocess.run(cmd + ["-E", "-P", "-DNDEBUG"] + flags + [path], capture_output=True, text=True)
    if p.returncode != 0:
        raise PreprocessError(p.stderr[-2000:])
    out = [ln for ln in p.stdout.splitlines() if ln.strip()]
    return [re.sub(r'"[^"]*", \d+', '"F", L', ln) for ln in out]


def compiler(f, a, incs):
    """The preprocessor command and its flags for source file f."""
    if f.endswith(".c"):
        return [a.cc, "-std=c11"], incs
    if f.endswith((".cu", ".cuh")):
        flags = ["-D__CUDACC__"] + incs
        if a.nvcc_include:
            flags.append("-I" + a.nvcc_include)
        if f.startswith("ggml/"):
            flags += ["-I" + os.path.join(TREE, d) for d in ("ggml/src", "ggml/src/ggml-cuda", "ggml/src/ggml-cuda/vendors")]
        return [a.cxx, "-x", "c++", "-std=c++17"], flags
    return [a.cxx, "-std=c++17"], incs


def read_registry(path):
    """Option names from a registry file: blank lines and '#' comment lines are skipped."""
    names = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if s and not s.startswith("#"):
                names.append(s)
    return names


def untracked(suffixes):
    """Untracked files (not ignored) whose path ends with one of the suffixes."""
    out = sh(["git", "status", "--porcelain", "--untracked-files=all"]).stdout.splitlines()
    return [ln[3:] for ln in out if ln.startswith("?? ") and ln[3:].endswith(suffixes)]


def grep_files(pattern, pathspecs, suffixes):
    """Tracked files that match the regex, plus every untracked file with one of the suffixes (as before; sorted)."""
    found = set(sh(["git", "grep", "-l", "-E", pattern, "--"] + pathspecs).stdout.split())
    found.update(untracked(suffixes))
    return sorted(found)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="HEAD")
    ap.add_argument("--build-dir", default="build", help="a configured build dir (for generated headers)")
    ap.add_argument("--cxx", default="g++", help="C++ preprocessor (.cpp, headers, .cu, .cuh)")
    ap.add_argument("--cc", default="gcc", help="C preprocessor (.c)")
    ap.add_argument("--nvcc-include", default=DEFAULT_NVCC_INCLUDE, metavar="DIR",
                    help="CUDA toolkit include dir for .cu/.cuh (default: /usr/local/cuda/include if it exists)")
    ap.add_argument("--options", default=REGISTRY, metavar="FILE",
                    help="option registry, one name per line (default: ext_options.txt next to this script)")
    ap.add_argument("--option", action="append", default=[], metavar="NAME",
                    help="an extra option name to check (repeatable); OFF means not defined")
    ap.add_argument("--scratch", required=True, help="directory for temporary copies (outside the tree)")
    a = ap.parse_args()

    try:
        names = read_registry(a.options)
    except OSError as e:
        ap.error("cannot read the option registry %s: %s" % (a.options, e.strerror))
    options = []
    for name in names + a.option:
        if not NAME_RE.match(name):
            ap.error("not an option name: %r" % name)
        if name not in options:
            options.append(name)
    if not options:
        ap.error("no ext options to check (registry %s is empty and no --option was given)" % a.options)

    # \b at the start only: a file that mentions just NAME_SUFFIX (a longer name) is found as well
    pattern = r"\b(" + "|".join(re.escape(o) for o in options) + r")"
    os.makedirs(a.scratch, exist_ok=True)
    files = grep_files(pattern, SOURCE_PATHSPECS, SOURCE_SUFFIXES)
    cmake_files = grep_files(pattern, CMAKE_PATHSPECS, CMAKE_SUFFIXES)

    bd = os.path.join(TREE, a.build_dir)
    inc = []
    for d in ("common", "include", "ggml/include", "vendor", "src", "tools/server", "tools/mtmd"):
        inc.append("-I" + os.path.join(TREE, d))
    for d in ("common", "tools/server"):
        inc.append("-I" + os.path.join(bd, d))
    counts = {"identical": 0, "empty": 0, "differ": 0}
    for f in files:
        base = sh(["git", "show", "%s:%s" % (a.base, f)])
        mod_path = os.path.join(TREE, f)
        incs = inc + ["-I" + os.path.join(TREE, os.path.dirname(f))]
        cmd, flags = compiler(f, a, incs)
        try:
            mod = preprocess(cmd, mod_path, flags)
            if base.returncode != 0:
                ok = not mod or all(not ln.strip() for ln in mod)
                print("%-40s new file: %s with the switch OFF" % (f, "compiles to nothing" if ok else "NOT EMPTY"))
                counts["empty" if ok else "differ"] += 1
                continue
            # one folder per file, so a copied base header never shadows the real one for a later file's quote includes
            tmp_dir = os.path.join(a.scratch, "f%d" % files.index(f))
            os.makedirs(tmp_dir, exist_ok=True)
            tmp = os.path.join(tmp_dir, os.path.basename(f))
            with open(tmp, "w") as fh:
                fh.write(base.stdout)
            orig = preprocess(cmd, tmp, flags)
        except PreprocessError as e:
            print("%-40s DIFFERS (cannot be preprocessed):\n%s" % (f, e))
            counts["differ"] += 1
            continue
        same = orig == mod
        print("%-40s %s (%d lines)" % (f, "identical with the switch OFF" if same else "DIFFERS", len(mod)))
        counts["identical" if same else "differ"] += 1
    for f in cmake_files:
        try:
            with open(os.path.join(TREE, f), encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        for opt in options:
            if re.search(r"\b%s" % re.escape(opt), text):
                print("cmake file mentions %s: %s (not checked by preprocessing)" % (opt, f))
    print("checked %d files for %d options: %d identical, %d new-and-empty, %d differ"
          % (len(files), len(options), counts["identical"], counts["empty"], counts["differ"]))
    sys.exit(1 if counts["differ"] else 0)


if __name__ == "__main__":
    main()
