"""Shared helpers: subprocess calls, JSON files, prompts, the work directory and provenance tags."""
import hashlib
import json
import os
import subprocess
import sys
import time

GIB, MIB, KIB = 2 ** 30, 2 ** 20, 2 ** 10
GB = 1e9

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)                     # tools/optimizer
TREE_DIR = os.path.dirname(os.path.dirname(TOOL_DIR))  # the llama.cpp source tree

VERBOSE = [1]


def log(*a):
    if VERBOSE[0]:
        print("[optimizer]", *a, file=sys.stderr, flush=True)


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def run(cmd, timeout=60, env=None, cwd=None):
    """(returncode, stdout, stderr); returncode None when the program is missing or timed out."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
        return p.returncode, p.stdout, p.stderr
    except (FileNotFoundError, PermissionError, OSError):
        return None, "", "not found"
    except subprocess.TimeoutExpired:
        return None, "", "timeout"


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.write("\n")
    os.replace(tmp, path)


def sha256_file(path, chunk=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_sha256_cached(path, work):
    """SHA-256 of a model file, cached by (path, size, mtime) in the work dir (hashing 6 GB takes a while)."""
    st = os.stat(path)
    key = hashlib.sha1(("%s|%d|%d" % (os.path.abspath(path), st.st_size, int(st.st_mtime))).encode()).hexdigest()
    cache = os.path.join(work, "sha256_cache.json")
    c = read_json(cache, {}) or {}
    if key in c:
        return c[key]
    # a SHA256SUMS file next to the model (as written by verified downloads) is used when it names the file
    sums = os.path.join(os.path.dirname(path), "SHA256SUMS")
    digest = None
    if os.path.exists(sums):
        for line in open(sums, errors="replace"):
            parts = line.split()
            if len(parts) >= 2 and os.path.basename(parts[-1].lstrip("*")) == os.path.basename(path):
                digest = parts[0].lower()
                break
    if digest is None:
        log("hashing", os.path.basename(path), "(once; cached)")
        digest = sha256_file(path)
    c[key] = digest
    write_json(cache, c)
    return digest


def tag(value, kind, source=None, **extra):
    """A number with its provenance: kind is 'measured', 'estimated' or 'docs'."""
    d = {"value": value, "kind": kind}
    if source:
        d["source"] = source
    d.update(extra)
    return d


# ------------------------------------------------------------------------------------------------ interaction
class UI:
    """Interactive (questions on a TTY), scripted (answers read from a file, for a simulated session) or batch
    (answers from flags/config only, never a prompt). Every question and answer can be recorded in a transcript."""

    def __init__(self, interactive, answers=None, transcript=None):
        self.answers = list(answers) if answers is not None else None
        self.interactive = (bool(interactive) and sys.stdin.isatty()) or self.answers is not None
        self.transcript = transcript

    def say(self, text=""):
        print(text)
        if self.transcript:
            with open(self.transcript, "a") as f:
                f.write(text + "\n")

    def _input(self, prompt):
        if self.answers is not None:
            a = self.answers.pop(0) if self.answers else ""
            print(prompt + a)
            return a
        return input(prompt)

    def ask(self, question, default=None, choices=None):
        if not self.interactive:
            return default
        hint = ""
        if choices:
            hint = " [" + "/".join(choices) + "]"
        if default not in (None, ""):
            hint += " (default %s)" % default
        while True:
            try:
                a = self._input("%s%s: " % (question, hint)).strip()
            except EOFError:
                a = ""
            if self.transcript:
                with open(self.transcript, "a") as f:
                    f.write("? %s%s\n> %s\n" % (question, hint, a if a else "(enter: %s)" % default))
            if not a:
                return default
            if choices and a not in choices:
                print("  please answer one of:", ", ".join(choices))
                if self.answers is not None:
                    return default
                continue
            return a

    def confirm(self, question, default=False):
        if not self.interactive:
            return default
        a = self.ask(question, "y" if default else "n", ["y", "n"])
        return a == "y"

    def secret(self, question):
        if not self.interactive or self.answers is not None:
            return None
        import getpass
        try:
            v = getpass.getpass(question + " (input hidden, empty = none): ")
        except (EOFError, KeyboardInterrupt):
            return None
        if self.transcript:
            with open(self.transcript, "a") as f:
                f.write("? %s\n> %s\n" % (question, "(hidden)" if v else "(none)"))
        return v.strip() or None


# ------------------------------------------------------------------------------------------------ work directory
def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def resolve_work_dir(arg=None, allow_in_tree=False):
    """The directory for profiles, caches, logs and tune.json. Never inside the llama.cpp tree by default, because
    machine profiles carry host and user names and must not end up in a commit."""
    w = arg or os.environ.get("LLAMA_OPTIMIZER_HOME")
    if not w:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        w = os.path.join(base, "llama-optimizer")
    w = os.path.abspath(w)
    if _inside(w, TREE_DIR) and not allow_in_tree:
        raise SystemExit("work dir %s is inside the llama.cpp source tree; machine profiles must stay out of the repo. "
                         "Pass --work-dir elsewhere (or --allow-in-tree if you know it is git-ignored)." % w)
    os.makedirs(w, exist_ok=True)
    return w


def build_commit(tree=TREE_DIR):
    rc, out, _ = run(["git", "-C", tree, "rev-parse", "--short=9", "HEAD"], timeout=10)
    commit = out.strip() if rc == 0 else None
    rc, out, _ = run(["git", "-C", tree, "status", "--porcelain", "--untracked-files=no"], timeout=20)
    dirty = bool(out.strip()) if rc == 0 else None
    return {"commit": commit, "dirty": dirty}


def binary_build_info(bin_dir):
    """The commit the binaries were built from, as llama-bench --version reports it."""
    exe = os.path.join(bin_dir, "llama-bench")
    rc, out, err = run([exe, "--version"], timeout=60)
    txt = (out or "") + (err or "")
    import re
    m = re.search(r"build (\d+), commit ([0-9a-f]+)", txt)
    if m:
        return {"build_number": int(m.group(1)), "commit": m.group(2)}
    m = re.search(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", txt)
    if m:
        return {"build_number": int(m.group(1)), "commit": m.group(2)}
    m = re.search(r"build:\s*([0-9a-f]+)\s*\((\d+)\)", txt)
    if m:
        return {"build_number": int(m.group(2)), "commit": m.group(1)}
    return {"build_number": None, "commit": None, "raw": txt.strip()[-200:]}
