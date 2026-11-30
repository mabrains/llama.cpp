"""Configure and build llama.cpp variants for compile-option tuning, one build directory per variant.

Each variant lives in <tree>/build-tune/<variant-id>/ (git-ignored by the tree's /build* rule). Every configure line,
the build time and the binary sizes are logged into <work>/builds/<variant-id>.json. A fetched CCCL checkout is reused
through FETCHCONTENT_SOURCE_DIR_CCCL so no variant downloads it again.
"""
import glob
import os
import shutil
import subprocess
import time

from .common import TREE_DIR, log, now_iso, read_json, write_json

DEFAULT_TARGETS = ["llama-bench", "test-backend-ops", "llama-server", "llama-fit-params", "test-export-graph-ops", "llama-tokenize"]


def find_cccl_src(tree=TREE_DIR, fetchcontent_dir=None):
    """An already fetched CCCL source tree: the FetchContent cache outside the build folders (config fetchcontent_dir),
    else inside any build dir of this tree (FetchContent's _deps/cccl-src)."""
    cands = [os.path.join(fetchcontent_dir, "cccl-src")] if fetchcontent_dir else []
    for d in cands + sorted(glob.glob(os.path.join(tree, "build*", "_deps", "cccl-src"))) + \
            sorted(glob.glob(os.path.join(tree, "build-tune", "*", "_deps", "cccl-src"))):
        if os.path.exists(os.path.join(d, "lib", "cmake", "cccl", "cccl-config.cmake")):
            return d
    return None


def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def tune_root(tree=TREE_DIR):
    return os.path.join(tree, "build-tune")


def disk_used(tree=TREE_DIR):
    r = tune_root(tree)
    return dir_size(r) if os.path.isdir(r) else 0


def configure_cmd(build_dir, flags, tree=TREE_DIR, generator="Ninja"):
    cmd = ["cmake", "-S", tree, "-B", build_dir, "-G", generator]
    for k in sorted(flags):
        v = flags[k]
        if isinstance(v, bool):
            v = "ON" if v else "OFF"
        cmd.append("-D%s=%s" % (k, v))
    return cmd


def build_variant(work, vid, flags, targets=None, jobs=10, tree=TREE_DIR, cap_bytes=15 * 2 ** 30, env=None, fetchcontent_dir=None):
    """Configure + build one variant. Returns the build record (also written to <work>/builds/<vid>.json)."""
    targets = targets or DEFAULT_TARGETS
    bdir = os.path.join(tune_root(tree), vid)
    rec_path = os.path.join(work, "builds", vid + ".json")
    used = disk_used(tree)
    if used > cap_bytes:
        raise SystemExit("build-tune uses %.1f GiB, above the %.1f GiB cap; delete losing variants first" % (used / 2 ** 30, cap_bytes / 2 ** 30))
    flags = dict(flags)
    flags.setdefault("CMAKE_BUILD_TYPE", "Release")
    flags.setdefault("GGML_CCACHE", False)
    if flags.get("GGML_CUDA_CCCL_VERSION") and "FETCHCONTENT_SOURCE_DIR_CCCL" not in flags:
        src = find_cccl_src(tree, fetchcontent_dir)
        if src:
            flags["FETCHCONTENT_SOURCE_DIR_CCCL"] = src
    env2 = dict(os.environ)
    env2.update(env or {})
    rec = {"variant": vid, "build_dir": bdir, "flags": flags, "targets": targets, "jobs": jobs, "started": now_iso()}
    cfg = configure_cmd(bdir, flags, tree)
    rec["configure_cmd"] = cfg
    log("configure", vid, ":", " ".join(cfg))
    os.makedirs(os.path.join(work, "builds"), exist_ok=True)
    logf = os.path.join(work, "builds", vid + ".log")
    t0 = time.time()
    with open(logf, "w") as lf:
        lf.write("$ " + " ".join(cfg) + "\n")
        lf.flush()
        p = subprocess.run(cfg, stdout=lf, stderr=subprocess.STDOUT, env=env2)
        rec["configure_rc"] = p.returncode
        rec["configure_s"] = round(time.time() - t0, 1)
        if p.returncode != 0:
            rec["ok"] = False
            write_json(rec_path, rec)
            return rec
        bcmd = ["cmake", "--build", bdir, "-j%d" % jobs, "--target"] + targets
        rec["build_cmd"] = bcmd
        lf.write("$ " + " ".join(bcmd) + "\n")
        lf.flush()
        t1 = time.time()
        p = subprocess.run(bcmd, stdout=lf, stderr=subprocess.STDOUT, env=env2)
        rec["build_rc"] = p.returncode
        rec["build_s"] = round(time.time() - t1, 1)
    rec["ok"] = rec["build_rc"] == 0
    rec["finished"] = now_iso()
    rec["log"] = logf
    rec["bin_dir"] = os.path.join(bdir, "bin")
    rec["dir_bytes"] = dir_size(bdir)
    sizes = {}
    for f in glob.glob(os.path.join(bdir, "bin", "*.so*")) + [os.path.join(bdir, "bin", t) for t in targets]:
        if os.path.isfile(f) and not os.path.islink(f):
            sizes[os.path.basename(f)] = os.path.getsize(f)
    rec["binary_bytes"] = sizes
    # what the CUDA backend reports it was built with (ARCHS, FA_QUANTS, USE_GRAPHS, ...)
    write_json(rec_path, rec)
    log("built", vid, "ok" if rec["ok"] else "FAILED", "in %.0f s" % rec["build_s"])
    return rec


def delete_variant(work, vid, tree=TREE_DIR):
    bdir = os.path.join(tune_root(tree), vid)
    if os.path.isdir(bdir) and os.path.realpath(bdir).startswith(os.path.realpath(tune_root(tree)) + os.sep):
        shutil.rmtree(bdir)
        rec = read_json(os.path.join(work, "builds", vid + ".json"), {}) or {}
        rec["deleted"] = now_iso()
        write_json(os.path.join(work, "builds", vid + ".json"), rec)
        log("deleted build dir of", vid)


def reference_flags(build_dir):
    """The non-default cache entries of an existing build (for the record), from its CMakeCache.txt."""
    out = {}
    path = os.path.join(build_dir, "CMakeCache.txt")
    if not os.path.exists(path):
        return out
    keep = ("GGML_", "LLAMA_", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_BUILD_TYPE", "BUILD_SHARED_LIBS")
    for line in open(path, errors="replace"):
        if line.startswith(keep) and ":" in line and "=" in line:
            k, v = line.rstrip("\n").split("=", 1)
            name, typ = k.split(":", 1)
            if typ in ("INTERNAL", "STATIC"):
                continue
            out[name] = v
    return out
