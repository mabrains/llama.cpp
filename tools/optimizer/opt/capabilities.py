"""What a build can do, read from the build itself: the binaries' --help and --version output, the CUDA backend's
feature line, test-backend-ops support mode, and the tree's architecture list. Nothing here is a list typed in by hand.
"""
import json
import os
import re
import sys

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


_FEATURES_PROBE = r"""
import ctypes, os, sys, json
b = sys.argv[1]
d = b if os.path.exists(os.path.join(b, "libggml.so")) else os.path.join(b, "..", "lib")
ctypes.CDLL(os.path.join(d, "libggml-base.so"), mode=ctypes.RTLD_GLOBAL)
g = ctypes.CDLL(os.path.join(d, "libggml.so"))
g.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
g.ggml_backend_reg_count.restype = ctypes.c_size_t
g.ggml_backend_reg_get.restype = ctypes.c_void_p
g.ggml_backend_reg_get.argtypes = [ctypes.c_size_t]
g.ggml_backend_reg_name.restype = ctypes.c_char_p
g.ggml_backend_reg_name.argtypes = [ctypes.c_void_p]
g.ggml_backend_reg_get_proc_address.restype = ctypes.c_void_p
g.ggml_backend_reg_get_proc_address.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
g.ggml_backend_load_all_from_path(b.encode())


class F(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("value", ctypes.c_char_p)]


out = {}
for i in range(g.ggml_backend_reg_count()):
    r = g.ggml_backend_reg_get(i)
    p = g.ggml_backend_reg_get_proc_address(r, b"ggml_backend_get_features")
    if p:
        a = ctypes.CFUNCTYPE(ctypes.POINTER(F), ctypes.c_void_p)(p)(r)
        k = 0
        while a[k].name:
            out.setdefault(g.ggml_backend_reg_name(r).decode(), {})[a[k].name.decode()] = (a[k].value or b"").decode()
            k += 1
print(json.dumps(out))
"""


def parse_system_info(txt):
    """The 'NAME = VALUE' features of the CUDA part of a system_info line, e.g.
    'CUDA : ARCHS = 1200 | FA_QUANTS = f16-f16,q8_0-q8_0 | USE_GRAPHS = 1 | ...'."""
    feats = {}
    for line in (txt or "").splitlines():
        if "CUDA" not in line or " = " not in line:
            continue
        for m in re.finditer(r"\b([A-Z][A-Z0-9_]+) = ([^|\n]+)", line.split("CUDA", 1)[1].split("CPU :", 1)[0]):
            feats[m.group(1)] = m.group(2).strip()
    return feats


def cmake_cache_features(bin_dir):
    """Build-tree fallback: GGML_CUDA_FA_QUANTS of <build>/CMakeCache.txt (bin_dir is <build>/bin)."""
    try:
        txt = open(os.path.join(os.path.dirname(os.path.abspath(bin_dir)), "CMakeCache.txt")).read()
    except OSError:
        return {}
    m = re.search(r"^GGML_CUDA_FA_QUANTS:\w+=(.*)$", txt, re.M)
    feats = {"FA_QUANTS": m.group(1).strip().lower().replace(";", ",")} if m and m.group(1).strip() else {}
    if re.search(r"^GGML_CUDA_FA_ALL_QUANTS:\w+=(ON|1|TRUE)$", txt, re.M):
        feats["FA_QUANTS"] = "all"
    return feats


def backend_features(bin_dir):
    """CUDA backend features as the build reports them (ARCHS, FA_QUANTS, USE_GRAPHS, NO_VMM, FORCE_CUBLAS, ...).
    Sources, in order: the backend registry through ctypes (ggml_backend_get_features of each loaded backend; works for
    GGML_BACKEND_DL installs too), then the build tree's CMakeCache.txt (a tool's system_info line is not usable: llama-cli, -server and -bench print it
    only after a model loads; parse_system_info reads one from a log). The result's "source" says which one answered ("none" when none did).
    (llama-bench --list-devices prints only devices, never these features.)"""
    try:
        rc, out, err = run([sys.executable, "-I", "-c", _FEATURES_PROBE, bin_dir], timeout=120)
        reg = json.loads((out or "").strip().splitlines()[-1]) if rc == 0 and (out or "").strip() else {}
    except (OSError, ValueError, IndexError):
        reg = {}
    feats = next((v for k, v in reg.items() if "CUDA" in k.upper() and v), None)
    if feats:
        return {"features": feats, "source": "backend registry", "raw": json.dumps(reg)[-2000:]}
    feats = cmake_cache_features(bin_dir)
    return {"features": feats, "source": "CMakeCache.txt" if feats else "none", "raw": ""}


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
