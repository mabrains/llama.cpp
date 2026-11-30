"""What a build can do, read from the build itself: the binaries' --help and --version output, the CUDA backend's
feature line, test-backend-ops support mode, and the tree's architecture list. Nothing here is a list typed in by hand.
"""
import os
import re

from .common import TREE_DIR, run


def _help(bin_dir, exe):
    rc, out, err = run([os.path.join(bin_dir, exe), "--help"], timeout=60)
    return (out or "") + (err or "")


def server_caps(bin_dir):
    """Flags and allowed values of llama-server in this build."""
    h = _help(bin_dir, "llama-server")
    flags = set(re.findall(r"(?:^|[\s,])(--?[a-zA-Z][\w-]*)", h))
    caps = {"flags": sorted(flags)}
    m = re.search(r"--spec-type\s+(\S+)", h)
    caps["spec_types"] = m.group(1).split(",") if m else []
    m = re.search(r"--cache-type-k TYPE\s+KV cache data type for K\s+allowed values:\s*(.+?)\n\s*\(", h, re.S) or \
        re.search(r"cache-type-k TYPE.*?allowed values:\s*(.+?)\n(?:\s{10,}\S.*\n)*?\s*\(env", h, re.S)
    vals = []
    if m:
        vals = [v.strip() for v in re.split(r"[,\s]+", m.group(1)) if v.strip() and re.match(r"^[a-z0-9_]+$", v.strip())]
    caps["kv_types"] = vals
    for f in ("--models-preset", "--models-max", "--reasoning", "--reasoning-budget", "--chat-template-kwargs",
              "--reasoning-format", "--no-mmproj-offload", "--mmproj", "--rope-scaling", "--yarn-orig-ctx", "-lm"):
        caps["has" + f.replace("-", "_")] = f in flags
    return caps


def bench_caps(bin_dir):
    h = _help(bin_dir, "llama-bench")
    return {"flags": sorted(set(re.findall(r"(?:^|\s)(--?[a-zA-Z][\w-]*)", h)))}


def build_info(bin_dir):
    rc, out, err = run([os.path.join(bin_dir, "llama-server"), "--version"], timeout=60)
    txt = (out or "") + (err or "")
    info = {}
    m = re.search(r"build (\d+), commit ([0-9a-f]+)", txt)
    if m:
        info.update(build_number=int(m.group(1)), commit=m.group(2))
    return info


def backend_features(bin_dir):
    """CUDA backend features as the build reports them (ARCHS, FA_QUANTS, USE_GRAPHS, NO_VMM, FORCE_CUBLAS, ...),
    from llama-bench --list-devices plus the system_info line of a dry run."""
    rc, out, err = run([os.path.join(bin_dir, "llama-bench"), "--list-devices"], timeout=60)
    txt = (out or "") + (err or "")
    feats = {}
    for m in re.finditer(r"\b([A-Z][A-Z0-9_]+) = ([^|\n]+)", txt):
        feats[m.group(1)] = m.group(2).strip()
    return {"raw": txt[-2000:], "features": feats}


def tree_archs(tree=TREE_DIR):
    try:
        txt = open(os.path.join(tree, "src", "llama-arch.cpp")).read()
    except OSError:
        return []
    return sorted(set(re.findall(r'\{\s*LLM_ARCH_[A-Z0-9_]+,\s*"([^"]+)"', txt)))


def op_support(bin_dir, ops, backend="CUDA0", timeout=600):
    """test-backend-ops support mode: which (op, params) cases the backend supports in this build."""
    rc, out, err = run([os.path.join(bin_dir, "test-backend-ops"), "support", "-b", backend, "-o", ",".join(ops)], timeout=timeout)
    txt = re.sub(r"\x1b\[[0-9;]*m", "", (out or "") + (err or ""))
    sup, nsup = [], []
    for m in re.finditer(r"^\s*(\S+\(.*?\)):\s*(\S.*)$", txt, re.M):
        (sup if "not supported" not in m.group(2) and "unsupported" not in m.group(2).lower() else nsup).append(m.group(1))
    return {"supported": len(sup), "not_supported": len(nsup), "not_supported_cases": nsup[:200], "rc": rc}
