#!/usr/bin/env python3
"""Check that the ext option sources compile to the same code as a base revision when the switch is OFF.

The options come from a registry file next to this script (ext_options.txt: one name per line, '#' comments allowed).
Add a name with --option NAME (repeatable); the list is the registry plus the --option names, de-duplicated, in order.

For every tracked or untracked source file that mentions one of the options, preprocess the base revision's text and
the working copy with the options undefined and compare. Files that do not exist in the base revision must compile to
nothing with the options OFF. __FILE__ is reduced to the file name and __LINE__ is 0, so no output text is rewritten.

Every source file is preprocessed: .cpp and headers with --cxx, .c with --cc, .cu/.cuh (and headers under
ggml/src/ggml-cuda) with --cxx as C++17 with -D__CUDACC__ and --nvcc-include. The -D, -I, -isystem and -std flags come
from <build-dir>/compile_commands.json when the file has an entry (a header borrows the entry of a file in its folder
or the nearest parent folder), so CMake-defined macros such as GGML_USE_CUDA are set as in that build; the build must be
an OFF build (a -D of a checked option is refused). Files without an entry get fixed include dirs. CUDA files are
preprocessed once as host code and once per arch of the build (CMAKE_CUDA_ARCHITECTURES in CMakeCache.txt, 120a-real
is 1200) with -D__CUDA_ARCH__; every pass must match. A file that cannot be preprocessed is printed with its error and
counted as DIFFERS. CMake files that mention an option are listed but not checked.

Unconditional changes: every C/C++/CUDA source file changed since --base (tracked changes and untracked files) that
mentions no checked option is listed with the same kind of check skipped. Such a file must be on the allow-list
(ext_unconditional.txt next to this script, or --unconditional FILE: one 'path  # reason' per line, the reason is
required). Any other one is UNCHECKED and fails the run. A listed file that is no longer changed is reported as stale.

The run ends with a summary line. Exit codes: 0 every file identical (or new and empty) and nothing unchecked;
1 a file differs, or a changed file is unchecked; 2 usage errors and refusals (unknown base, unreadable or incomplete
registry or allow-list, a build that is foreign or lacks CUDA archs, a build that defines a checked option).

Files that need another compiler: a source under a SYCL folder (ggml/src/ggml-sycl/) cannot be preprocessed by gcc
(no sycl/sycl.hpp). Unless --sycl-pass is given, such a file is not preprocessed: it is reported as NEEDS SYCL PASS and
fails the run (UNCHECKED), unless every --sycl-log FILE (repeatable; give at least two: an icpx host pass and an icpx
device pass) is a log of a check_ext_off run with --sycl-pass, the same base, 0 differ, and a RESULT line for that file
whose blob (git hash of the file's current text) is the file's blob now. So a stale log, or a file edited after the
pass, is refused. Every run prints '#HEAD', '#BASE' and, per file, '#RESULT path status blob' lines for this.
Run the SYCL pass with --sycl-pass --cxx <icpx wrapper> --cc icx on a configure-only OFF build of the SYCL tree.

Allow-listed files that mention an option: a file on the allow-list (earlier unconditional changes) that now also
mentions a checked option is compared OFF against its "pre-option" text, not against the base: the text at the newest
commit in base..HEAD after which the file did not mention any checked option yet (the base text when there is none).
The commit used is printed. So the allow-listed changes are not reported as a difference, but anything the option added is.

A file matches when it mentions an option name, or a longer name that starts with it (NAME_TABLE for NAME).

  python3 -I tools/optimizer/tests/check_ext_off.py [--base HEAD] [--build-dir build] [--cxx g++] [--cc gcc]
                                                    [--nvcc-include DIR] [--options FILE] [--option NAME ...]
                                                    [--unconditional FILE] [--sycl-pass] [--sycl-log FILE ...] --scratch DIR
Writes temporary copies into --scratch (default: a directory under the system temp dir is NOT used; pass one).
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext_options.txt")
UNCONDITIONAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext_unconditional.txt")
SOURCE_PATHSPECS = ["*.cpp", "*.h", "*.hpp", "*.c", "*.cu", "*.cuh"]
SOURCE_SUFFIXES = (".cpp", ".h", ".hpp", ".c", ".cu", ".cuh")
CMAKE_PATHSPECS = ["*CMakeLists.txt", "*.cmake"]
CMAKE_SUFFIXES = ("CMakeLists.txt", ".cmake")
SYCL_PREFIXES = ("ggml/src/ggml-sycl/",)
DEFAULT_NVCC_INCLUDE = "/usr/local/cuda/include" if os.path.isdir("/usr/local/cuda/include") else None
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=TREE, **kw)


class PreprocessError(Exception):
    pass


def preprocess(cmd, path, flags, maps):
    """Preprocessed lines of one file. maps = [(from, to)] path prefixes for __FILE__ and assert strings, and
    __LINE__ is 0, so no output text is rewritten."""
    extra = ["-fmacro-prefix-map=%s=%s" % m for m in maps] + ["-U__LINE__", "-D__LINE__=0", "-w"]
    p = subprocess.run(cmd + ["-E", "-P", "-DNDEBUG"] + extra + flags + [path], capture_output=True, text=True)
    if p.returncode != 0:
        raise PreprocessError(p.stderr[-2000:])
    return [ln for ln in p.stdout.splitlines() if ln.strip()]


def load_compile_commands(build_dir):
    """{real path of source: (directory, tokens)} from <build_dir>/compile_commands.json, or {} if there is none."""
    try:
        with open(os.path.join(build_dir, "compile_commands.json"), encoding="utf-8") as fh:
            entries = json.load(fh)
    except (OSError, ValueError):
        return {}
    out = {}
    for e in entries:
        src = os.path.realpath(os.path.join(e["directory"], e["file"]))
        out[src] = (e["directory"], shlex.split(e["command"]))
    return out


def entry_flags(entry):
    """The flags of a compile command that change what the preprocessor sees: -D, -U, -I, -isystem, -include, -std,
    -m* (-march=native, -mavx2, ...), -fopenmp and -pthread. For nvcc, the host compiler's -Xcompiler values count too."""
    directory, toks = entry
    toks = list(toks)
    host = []
    i = 0
    while i < len(toks):                      # unpack -Xcompiler[=] VALUE (VALUE may hold several flags)
        t = toks[i]
        if t == "-Xcompiler" and i + 1 < len(toks):
            host += re.split(r"[\s,]+", toks[i + 1].strip())
            i += 2
            continue
        if t.startswith("-Xcompiler="):
            host += re.split(r"[\s,]+", t[len("-Xcompiler="):].strip())
            i += 1
            continue
        host.append(t)
        i += 1
    flags = []
    i = 0
    while i < len(host):
        t = host[i]
        if t in ("-I", "-isystem", "-D", "-U", "-include") and i + 1 < len(host):
            kind, val = t, host[i + 1]
            i += 2
        elif t.startswith("-isystem"):
            kind, val = "-isystem", t[8:]
            i += 1
        elif t.startswith(("-I", "-D", "-U")):
            kind, val = t[:2], t[2:]
            i += 1
        elif t.startswith("-std=") or t.startswith("-m") or t in ("-fopenmp", "-pthread"):
            flags.append(t)
            i += 1
            continue
        else:
            i += 1
            continue
        if kind == "-I":
            flags.append("-I" + os.path.join(directory, val))
        elif kind == "-isystem":
            flags += ["-isystem", os.path.join(directory, val)]
        elif kind == "-include":
            flags += ["-include", os.path.join(directory, val)]
        else:
            flags.append(kind + val)
    return flags


def refuse(msg):
    sys.stderr.write("check_ext_off: %s\n" % msg)
    sys.exit(2)


def check_build(commands, options, allow_foreign):
    """Exit 2 unless the build's compile commands are for this tree and define none of the options (or a longer name)."""
    tree = os.path.realpath(TREE) + os.sep
    if not any(k.startswith(tree) for k in commands) and not allow_foreign:
        refuse("compile_commands.json is missing or names another source tree: every file would silently fall back to "
               "fixed include dirs and CMake macros would not be set (pass --allow-foreign-build to accept that)")
    for directory, toks in commands.values():
        for i, t in enumerate(toks):
            val = toks[i + 1] if t == "-D" and i + 1 < len(toks) else t[2:] if t.startswith("-D") else None
            name = val.split("=")[0] if val else ""
            if any(name.startswith(o) for o in options):
                refuse("the build's compile_commands.json defines %s: use an OFF build" % name)


def find_entry(commands, path):
    """(entry, note) for a file: its own entry, else one from its folder or the nearest parent folder with entries."""
    real = os.path.realpath(path)
    if real in commands:
        return commands[real], "compile_commands"
    d = os.path.dirname(real)
    tree = os.path.realpath(TREE)
    while d.startswith(tree + os.sep):
        near = sorted(k for k in commands if os.path.dirname(k) == d)
        if near:
            return commands[near[0]], "flags borrowed from %s" % os.path.relpath(near[0], tree)
        d = os.path.dirname(d)
    return None, "fixed include dirs"


def cuda_archs(build_dir):
    """Device arch macro values (e.g. 1200) from CMAKE_CUDA_ARCHITECTURES in the build's CMakeCache.txt."""
    try:
        with open(os.path.join(build_dir, "CMakeCache.txt"), encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return []
    m = re.search(r"^CMAKE_CUDA_ARCHITECTURES:[A-Z]+=(.*)$", text, re.M)
    archs = []
    for part in (m.group(1).split(";") if m else []):
        d = re.match(r"\d+", part.strip())
        if d and int(d.group(0)) * 10 not in archs:
            archs.append(int(d.group(0)) * 10)
    return archs


def is_cuda(f):
    return f.endswith((".cu", ".cuh")) or (f.startswith("ggml/src/ggml-cuda/") and f.endswith((".h", ".hpp")))


def passes(f, a, incs, entry, archs):
    """[(pass name, command, flags)] for source file f: one pass, or host plus one per CUDA arch."""
    flags = (entry_flags(entry) if entry else []) + incs
    if f.startswith("ggml/"):
        flags += ["-I" + os.path.join(TREE, d) for d in ("ggml/src", "ggml/src/ggml-cuda", "ggml/src/ggml-cuda/vendors")]
        flags.append("-I" + os.path.join(TREE, a.build_dir, "ggml/src"))
    if f.endswith(".c"):
        return [("host", [a.cc], ["-std=c11"] + flags)]
    if is_cuda(f):
        flags = ["-D__CUDACC__"] + flags + (["-I" + a.nvcc_include] if a.nvcc_include else [])
        cmd = [a.cxx, "-x", "c++", "-std=c++17"]
        return [("host", cmd, flags)] + [("__CUDA_ARCH__=%d" % n, cmd, flags + ["-D__CUDA_ARCH__=%d" % n]) for n in archs]
    return [("host", [a.cxx], ["-std=c++17"] + flags)]


def read_registry(path):
    """Option names from a registry file: blank lines and '#' comment lines are skipped."""
    names = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            s = ln.strip()
            if s and not s.startswith("#"):
                names.append(s)
    return names


def read_allow_list(path):
    """{path: reason} from the unconditional-change list: 'path  # reason' per line; blank and '#' lines are skipped.
    A path without a reason, or one that is absolute or leaves the tree, is an error (ValueError)."""
    allow = {}
    with open(path, encoding="utf-8") as fh:
        for n, ln in enumerate(fh, 1):
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            p, sep, reason = s.partition("#")
            p, reason = p.strip(), reason.strip()
            if not p or not sep or not reason:
                raise ValueError("%s:%d: expected 'path  # reason' (a reason is required): %s" % (path, n, s))
            if os.path.isabs(p) or ".." in p.split("/"):
                raise ValueError("%s:%d: path must be relative to the tree: %s" % (path, n, p))
            allow[p] = reason
    return allow


def blob_of(text):
    """Git blob hash of a text (what git hash-object prints for a file with that content)."""
    p = subprocess.run(["git", "hash-object", "--stdin"], input=text.encode("utf-8", "surrogateescape"),
                       capture_output=True, cwd=TREE)
    return p.stdout.decode().strip()


def is_sycl(f):
    return f.startswith(SYCL_PREFIXES)


def read_sycl_log(path):
    """(base sha, {file: blob} of RESULT ok lines, number of differ) from a check_ext_off log; ValueError if unusable."""
    base, ok, differ = None, {}, None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ln = ln.rstrip("\n")
            if ln.startswith("#BASE "):
                base = ln.split()[1]
            elif ln.startswith("#RESULT "):
                parts = ln.split()
                if len(parts) == 4 and parts[2] == "ok":
                    ok[parts[1]] = parts[3]
            else:
                m = re.match(r"checked \d+ files for \d+ options: .* (\d+) differ", ln)
                if m:
                    differ = int(m.group(1))
    if base is None or differ is None:
        raise ValueError("%s: not a complete check_ext_off log (no #BASE line or no summary line)" % path)
    return base, ok, differ


def pre_option_text(base, f, pattern):
    """(text or None, label): f's text at the newest commit in base..HEAD after which it mentions no option; else the
    base text (None when f is new since base)."""
    revs = sh(["git", "log", "--format=%H", "%s..HEAD" % base, "--", f]).stdout.split()
    for r in revs:
        t = sh(["git", "show", "%s:%s" % (r, f)])
        if t.returncode == 0 and not re.search(pattern, t.stdout):
            return t.stdout, "commit %s" % r[:9]
    t = sh(["git", "show", "%s:%s" % (base, f)])
    return (t.stdout if t.returncode == 0 else None), "base"


def untracked(suffixes):
    """Untracked files (not ignored) whose path ends with one of the suffixes."""
    out = sh(["git", "status", "--porcelain", "--untracked-files=all"]).stdout.splitlines()
    return [ln[3:] for ln in out if ln.startswith("?? ") and ln[3:].endswith(suffixes)]


def changed_sources(base):
    """C/C++/CUDA source files changed since base: tracked changes in the working tree, plus untracked source files."""
    out = sh(["git", "diff", "--name-only", "--diff-filter=ACMR", base, "--"] + SOURCE_PATHSPECS).stdout.split()
    return sorted(set(out) | set(untracked(SOURCE_SUFFIXES)))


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
    ap.add_argument("--allow-foreign-build", action="store_true",
                    help="accept a --build-dir whose compile_commands.json is missing or names another source tree")
    ap.add_argument("--no-arch-pass", action="store_true",
                    help="accept that device code is not checked when the build has no CMAKE_CUDA_ARCHITECTURES")
    ap.add_argument("--unconditional", default=UNCONDITIONAL, metavar="FILE",
                    help="allow-list of changed source files that mention no option: 'path  # reason' per line "
                         "(default: ext_unconditional.txt next to this script)")
    ap.add_argument("--sycl-pass", action="store_true",
                    help="this run's compilers can preprocess SYCL sources (icpx): check them here instead of "
                         "requiring --sycl-log")
    ap.add_argument("--sycl-log", action="append", default=[], metavar="FILE",
                    help="log of a --sycl-pass run (repeatable; at least two: host and device pass) covering the SYCL files")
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
    try:
        allow = read_allow_list(a.unconditional)
    except OSError as e:
        ap.error("cannot read the unconditional-change list %s: %s" % (a.unconditional, e.strerror))
    except ValueError as e:
        ap.error(str(e))
    if sh(["git", "rev-parse", "--verify", "-q", a.base + "^{commit}"]).returncode != 0:
        ap.error("unknown base revision: %s" % a.base)

    base_sha = sh(["git", "rev-parse", a.base + "^{commit}"]).stdout.strip()
    print("#HEAD %s" % sh(["git", "rev-parse", "HEAD"]).stdout.strip())
    print("#BASE %s" % base_sha)
    sycl_logs = []
    for lp in a.sycl_log:
        try:
            sycl_logs.append((lp,) + read_sycl_log(lp))
        except (OSError, ValueError) as e:
            ap.error("cannot use --sycl-log: %s" % e)
    # \b at the start only: a file that mentions just NAME_SUFFIX (a longer name) is found as well
    pattern = r"\b(" + "|".join(re.escape(o) for o in options) + r")"
    a.scratch = os.path.abspath(a.scratch)
    os.makedirs(a.scratch, exist_ok=True)
    files = grep_files(pattern, SOURCE_PATHSPECS, SOURCE_SUFFIXES)
    cmake_files = grep_files(pattern, CMAKE_PATHSPECS, CMAKE_SUFFIXES)

    bd = os.path.join(TREE, a.build_dir)
    inc = []
    for d in ("common", "include", "ggml/include", "vendor", "src", "tools/server", "tools/mtmd"):
        inc.append("-I" + os.path.join(TREE, d))
    for d in ("common", "tools/server"):
        inc.append("-I" + os.path.join(bd, d))
    commands = load_compile_commands(bd)
    archs = cuda_archs(bd)
    check_build(commands, options, a.allow_foreign_build)
    if any(is_cuda(f) for f in files):
        if archs:
            print("CUDA device passes: %s" % ", ".join("__CUDA_ARCH__=%d" % n for n in archs))
        elif a.no_arch_pass:
            print("CUDA device code NOT checked (--no-arch-pass): the build has no CMAKE_CUDA_ARCHITECTURES")
        else:
            refuse("CUDA files are checked but %s has no CMAKE_CUDA_ARCHITECTURES (no CMakeCache.txt?): the device code "
                   "would not be checked (pass --no-arch-pass to accept that)" % bd)
    counts = {"identical": 0, "empty": 0, "differ": 0}
    unchecked = 0
    for idx, f in enumerate(files):
        mod_path = os.path.join(TREE, f)
        if is_sycl(f) and not a.sycl_pass:
            with open(mod_path, encoding="utf-8", errors="surrogateescape") as fh:
                blob = blob_of(fh.read())
            bad = []
            if len(sycl_logs) < 2:
                bad.append("need at least two --sycl-log (icpx host and device pass), got %d" % len(sycl_logs))
            for lp, lbase, lok, ldiff in sycl_logs:
                if lbase != base_sha:
                    bad.append("%s: other base %s" % (os.path.basename(lp), lbase[:9]))
                elif ldiff:
                    bad.append("%s: %d differ" % (os.path.basename(lp), ldiff))
                elif lok.get(f) != blob:
                    bad.append("%s: %s" % (os.path.basename(lp), "file not covered" if f not in lok else "file changed since"))
            if bad:
                print("%-40s NEEDS SYCL PASS (not preprocessable by %s): %s" % (f, a.cxx, "; ".join(bad)))
                unchecked += 1
            else:
                print("%-40s identical/new-and-empty with the switch OFF in %d SYCL passes (blob %s)"
                      % (f, len(sycl_logs), blob[:9]))
                counts["identical"] += 1
            continue
        if f in allow:
            btext, blabel = pre_option_text(a.base, f, pattern)
            print("%-40s allow-listed file now mentions an option: compared with its pre-option text (%s)" % (f, blabel))
            base = subprocess.CompletedProcess([], 0 if btext is not None else 1, btext or "")
        else:
            base = sh(["git", "show", "%s:%s" % (a.base, f)])
        incs = inc + ["-I" + os.path.join(TREE, os.path.dirname(f))]
        entry, note = find_entry(commands, mod_path)
        # Both texts are preprocessed as copies in folders that also hold links to the file's siblings, so quote includes
        # resolve (and #pragma once behaves) the same for both; each folder is mapped back to the file's tree folder.
        rel_dir = os.path.dirname(f)
        tree_map = (TREE + "/", "")
        copies = []
        for tag, text in (("new", None), ("old", base.stdout if base.returncode == 0 else None)):
            if tag == "new":
                with open(mod_path, encoding="utf-8", errors="surrogateescape") as fh:
                    text = new_text = fh.read()
            if text is None:
                copies.append(None)
                continue
            tmp_dir = os.path.join(a.scratch, "f%d" % idx, tag)
            # a scratch dir from an earlier run is reused: its copy folder (with its sibling links) is rebuilt
            shutil.rmtree(tmp_dir, ignore_errors=True)
            os.makedirs(tmp_dir)
            tmp = os.path.join(tmp_dir, os.path.basename(f))
            with open(tmp, "w", encoding="utf-8", errors="surrogateescape") as fh:
                fh.write(text)
            real_dir = os.path.dirname(mod_path)
            for sib in os.listdir(real_dir):
                if sib != os.path.basename(f):
                    os.symlink(os.path.join(real_dir, sib), os.path.join(tmp_dir, sib))
            copies.append((tmp, [(tmp_dir + "/", rel_dir + "/" if rel_dir else ""), tree_map]))
        new_copy, old_copy = copies
        status = None
        total = 0
        for name, cmd, flags in passes(f, a, incs, entry, archs):
            try:
                mod = preprocess(cmd, new_copy[0], flags, new_copy[1])
                orig = preprocess(cmd, old_copy[0], flags, old_copy[1]) if old_copy else None
            except PreprocessError as e:
                status = "DIFFERS (cannot be preprocessed, %s pass):\n%s" % (name, e)
                break
            total += len(mod)
            if orig is None and mod:
                status = "new file: DIFFERS (NOT EMPTY with the switch OFF, %s pass)" % name
                break
            if orig is not None and orig != mod:
                first = next((i for i, (x, y) in enumerate(zip(orig, mod)) if x != y), min(len(orig), len(mod)))
                status = "DIFFERS (%s pass), first difference:\n  base: %s\n  now:  %s" % (
                    name, orig[first][:200] if first < len(orig) else "(end)", mod[first][:200] if first < len(mod) else "(end)")
                break
        if status is None and old_copy is not None and total == 0 and base.stdout != new_text:
            status = "DIFFERS (0 lines in both versions but the text changed: not checkable standalone, e.g. a header whose " \
                     "code is under a macro its includers define)"
        print("#RESULT %s %s %s" % (f, "ok" if status is None else "differ", blob_of(new_text)))
        if status is None and old_copy is None:
            print("%-40s new file: compiles to nothing with the switch OFF [%s]" % (f, note))
            counts["empty"] += 1
        elif status is None:
            print("%-40s identical with the switch OFF (%d lines) [%s]" % (f, total, note))
            counts["identical"] += 1
        else:
            print("%-40s %s [%s]" % (f, status, note))
            counts["differ"] += 1
    for f in cmake_files:
        try:
            with open(os.path.join(TREE, f), encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        for opt in options:
            if re.search(r"\b%s" % re.escape(opt), text):
                print("cmake file mentions %s: %s (not checked by preprocessing)" % (opt, f))
    # Unconditional changes (S5): a changed source file that mentions no option is not preprocessed at all, so it must
    # be on the allow-list with a reason, or the run fails. A guard removed entirely shows up here too.
    changed = changed_sources(a.base)
    allowed = 0
    for f in changed:
        if f in files:
            continue
        if f in allow:
            print("%-40s unconditional change since %s, allow-listed: %s" % (f, a.base, allow[f]))
            allowed += 1
        else:
            print("%-40s UNCHECKED: changed since %s and mentions no checked option (a guard removed, or code outside "
                  "any guard); guard it, or add it to %s with a reason" % (f, a.base, os.path.relpath(a.unconditional)))
            unchecked += 1
    for f in sorted(allow):
        if f not in changed:
            print("%-40s allow-list entry not changed since %s (stale: remove it from the list)" % (f, a.base))
    print("unconditional changes since %s: %d allow-listed, %d UNCHECKED" % (a.base, allowed, unchecked))
    print("checked %d files for %d options: %d identical, %d new-and-empty, %d differ"
          % (len(files), len(options), counts["identical"], counts["empty"], counts["differ"]))
    if unchecked:
        print("%d file(s) UNCHECKED (see NEEDS SYCL PASS / UNCHECKED above)" % unchecked)
    sys.exit(1 if counts["differ"] or unchecked else 0)


if __name__ == "__main__":
    main()
