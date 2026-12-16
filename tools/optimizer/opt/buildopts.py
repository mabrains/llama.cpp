"""Build options: scan the tree's CMake files, classify every option, derive coverage options from rules and list the
speed candidates that must be measured.

Groups:
  coverage  must match the target models (a miss means a silent CPU fallback or a missing feature); decided by rules
  speed     changes run speed; decided only by measurement on the target (candidates are built and benchmarked)
  size      binary size / compile time only
  other     not relevant to an inference install on this class of machine (other backends, debug, sanitizers, ...)
The classification table below holds what is known about each option, with the code reference that justifies it.
Options found in the tree but missing from the table are reported as "unclassified" so a new upstream option is never
silently ignored.
"""
import glob
import os
import re

from .common import TREE_DIR

CMAKE_FILES = ["CMakeLists.txt", "ggml/CMakeLists.txt", "ggml/src/CMakeLists.txt", "ggml/src/ggml-cuda/CMakeLists.txt",
               "ggml/src/ggml-cpu/CMakeLists.txt", "common/CMakeLists.txt", "tools/server/CMakeLists.txt",
               "src/CMakeLists.txt", "tools/CMakeLists.txt"]

OPT_RE = re.compile(r'^\s*option\s*\(\s*(\w+)\s+"([^"]*)"\s+([^)\s]*)\s*\)', re.M)
SET_RE = re.compile(r'^[ \t]*set[ \t]*\([ \t]*(\w+)[ \t]+("[^"\n]*"|[^\s)]+)[ \t]+CACHE[ \t]+(\w+)\s+"([^"]*)"', re.M)

# name -> (group, applies, decision, reason). decision: rule | measure | fixed | none
KNOWN = {
    "GGML_CUDA": ("coverage", "nvidia", "rule", "an NVIDIA GPU is accessible and a CUDA toolkit is installed (hwdetect)"),
    "CMAKE_CUDA_ARCHITECTURES": ("coverage", "nvidia", "rule",
                                 "the detected compute capabilities, rewritten the way the tree's CUDA CMakeLists rewrites "
                                 "them (parsed at run time); -real only, the build runs where it was built"),
    "GGML_CUDA_FA_QUANTS": ("coverage", "nvidia", "rule",
                            "exactly the K/V pairs the approved configurations use, limited to types with FA instances "
                            "for the model's head dims (template instances parsed at run time)"),
    "GGML_CUDA_FA_ALL_QUANTS": ("size", "nvidia", "fixed", "deprecated alias of GGML_CUDA_FA_QUANTS=all"),
    "GGML_CUDA_FA": ("coverage", "nvidia", "fixed", "FlashAttention kernels; required for quantized KV"),
    "GGML_CUDA_CCCL_VERSION": ("coverage", "nvidia", "rule",
                               "config cccl_version; 'auto' reuses the version an earlier build of this tree fetched "
                               "(its CMakeCache); drafting acceptance is then measured, never assumed"),
    "GGML_CUDA_FORCE_MMQ": ("speed", "nvidia", "measure", "MMQ kernels instead of cuBLAS for quantized matmuls"),
    "GGML_CUDA_FORCE_CUBLAS": ("speed", "nvidia", "measure", "cuBLAS instead of MMQ for quantized prompt matmuls"),
    "GGML_CUDA_NO_VMM": ("speed", "nvidia", "measure", "legacy cudaMalloc pool instead of the VMM pool (speed and peak VRAM)"),
    "GGML_CUDA_GRAPHS": ("speed", "nvidia", "measure",
                         "CUDA graphs; measured without a rebuild when the backend reads a run-time disable variable"),
    "GGML_CUDA_NO_PEER_COPY": ("other", "multi-gpu", "none", "multi-GPU only"),
    "GGML_CUDA_NCCL": ("other", "multi-gpu", "none", "multi-GPU only"),
    "GGML_CUDA_COMPRESSION_MODE": ("size", "nvidia", "fixed", "fatbin compression (none/speed/balance/size); size only"),
    "GGML_CUDA_HOPPER_Q1": ("coverage", "arch-specific", "rule", "an architecture-specific path (its description names the "
                            "architecture); offered only when the detected GPU matches and its dependency is present"),
    "GGML_CUDA_CUTLASS_DIR": ("coverage", "arch-specific", "rule", "dependency path of GGML_CUDA_HOPPER_Q1"),
    "GGML_CUDA_DEBUG": ("other", "nvidia", "none", "debug line info"),
    "GGML_NATIVE": ("speed", "cpu", "rule",
                    "-march=native when the build machine is the target; else explicit ISA flags from /proc/cpuinfo"),
    "GGML_CPU_ALL_VARIANTS": ("speed", "cpu", "measure",
                              "all CPU variants + runtime selection (needs GGML_BACKEND_DL); for portable binaries"),
    "GGML_BACKEND_DL": ("size", "all", "fixed", "backends as loadable modules (needed by GGML_CPU_ALL_VARIANTS)"),
    "GGML_LTO": ("speed", "cpu", "measure", "link-time optimisation of host code"),
    "GGML_LLAMAFILE": ("speed", "cpu", "fixed", "llamafile sgemm for CPU prompt matmuls (default ON in llama.cpp)"),
    "GGML_OPENMP": ("speed", "cpu", "fixed", "OpenMP thread pool (default ON)"),
    "GGML_CPU_REPACK": ("speed", "cpu", "fixed", "runtime Q4_0 repack for CPU weights (default ON)"),
    "GGML_CPU": ("coverage", "cpu", "fixed", "CPU backend (always needed)"),
    "GGML_BLAS": ("speed", "cpu", "none", "BLAS for CPU prompt matmuls; not used with a GPU build"),
    "GGML_AVX": ("speed", "cpu", "rule", "explicit ISA flag, from /proc/cpuinfo when GGML_NATIVE is off"),
    "GGML_AVX2": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_AVX_VNNI": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_AVX512": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_AVX512_VBMI": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_AVX512_VNNI": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_AVX512_BF16": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_FMA": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_F16C": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_BMI2": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_SSE42": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_SSSE3": ("speed", "cpu", "rule", "explicit ISA flag"),
    "GGML_AMX_TILE": ("speed", "cpu", "rule", "Xeon AMX only"),
    "GGML_AMX_INT8": ("speed", "cpu", "rule", "Xeon AMX only"),
    "GGML_AMX_BF16": ("speed", "cpu", "rule", "Xeon AMX only"),
    "GGML_VULKAN": ("coverage", "second-gpu", "rule", "a second GPU for a two-model setup; planned, not built yet"),
    "GGML_OPENCL": ("coverage", "second-gpu", "rule", "integrated-GPU route; planned"),
    "GGML_SYCL": ("coverage", "second-gpu", "rule", "integrated-GPU route; needs oneAPI"),
    "GGML_OPENVINO": ("other", "npu", "none", "whole-graph backend; not used by this planner yet"),
    "CMAKE_BUILD_TYPE": ("speed", "all", "fixed", "Release"),
    "GGML_CCACHE": ("size", "all", "fixed", "OFF in tuning builds (no cache outside the work area)"),
    "BUILD_SHARED_LIBS": ("size", "all", "fixed", "shared libs (default)"),
    "LLAMA_BUILD_TESTS": ("coverage", "all", "fixed", "ON in tuning builds: test-backend-ops checks every variant"),
    "LLAMA_DSPARK_MARKOV_CUDA": ("coverage", "nvidia", "rule", "CUDA path for a drafter type; kept at the tree default"),
    "LLAMA_DSPARK_MARKOV_BLAS": ("speed", "cpu", "none", "BLAS Markov resample (CPU drafters only)"),
    "LLAMA_EXT_MODEL_TUNE": ("coverage", "all", "rule", "model-keyed run-time switch table (this optimizer's layer B)"),
    "LLAMA_EXT_MODEL_TUNE_TABLE": ("coverage", "all", "rule", "path of the generated switch table (in the work dir, never in the tree)"),
    "GGML_OPENMP_ENABLED": ("other", "n/a", "none", "internal status variable set by the OpenMP check"),
    "GGML_SCHED_MAX_COPIES": ("other", "multi-gpu", "none", "pipeline parallel copies"),
}
OTHER_PREFIXES = ("GGML_HIP", "GGML_MUSA", "GGML_VULKAN_", "GGML_WEBGPU", "GGML_METAL", "GGML_SYCL_", "GGML_OPENCL_",
                  "GGML_ZDNN", "GGML_VIRTGPU", "GGML_HEXAGON", "GGML_ZENDNN", "ZENDNN", "GGML_ET", "GGML_RV", "GGML_LASX",
                  "GGML_LSX", "GGML_VXE", "GGML_XTHEAD", "GGML_SANITIZE", "LLAMA_SANITIZE", "GGML_ALL_WARNINGS",
                  "LLAMA_ALL_WARNINGS", "GGML_FATAL", "LLAMA_FATAL", "GGML_GPROF", "GGML_WASM", "LLAMA_WASM", "GGML_CPU_ARM",
                  "GGML_CPU_POWERPC", "GGML_CPU_KLEIDIAI", "GGML_CPU_HBM", "GGML_ACCELERATE", "GGML_BLAS_VENDOR",
                  "GGML_BUILD_", "LLAMA_BUILD_", "LLAMA_TOOLS_INSTALL", "LLAMA_TESTS_INSTALL", "GGML_INCLUDE_INSTALL",
                  "GGML_LIB_INSTALL", "GGML_BIN_INSTALL", "LLAMA_INCLUDE_INSTALL", "LLAMA_LIB_INSTALL", "LLAMA_BIN_INSTALL",
                  "GGML_STATIC", "GGML_BACKEND_DIR", "GGML_RPC", "LLAMA_OPENSSL", "LLAMA_SUBPROCESS", "LLAMA_LLGUIDANCE",
                  "LLAMA_USE_", "LLAMA_CONNECT", "LLAMA_BUILD_UI", "LLAMA_BUILD_HTML", "LLAMA_BUILD_IS_DEV", "GGML_OPENMP_FETCH",
                  "GGML_SCHED_NO_REALLOC", "GGML_CPU_ALL", "GGML_ZDNN", "GGML_AMX", "KLEIDIAI_", "LLAMA_DSPARK_MARKOV_METAL")


def scan(tree=TREE_DIR):
    """Every option()/set(... CACHE ...) in the main CMake files, with file:line."""
    found = {}
    for rel in CMAKE_FILES:
        path = os.path.join(tree, rel)
        if not os.path.exists(path):
            continue
        txt = open(path, errors="replace").read()
        for m in OPT_RE.finditer(txt):
            line = txt.count("\n", 0, m.start()) + 1
            found.setdefault(m.group(1), {"name": m.group(1), "kind": "option", "desc": m.group(2), "default": m.group(3),
                                          "where": "%s:%d" % (rel, line)})
        for m in SET_RE.finditer(txt):
            line = txt.count("\n", 0, m.start()) + 1
            found.setdefault(m.group(1), {"name": m.group(1), "kind": "cache_" + m.group(3).lower(), "desc": m.group(4),
                                          "default": m.group(2).strip('"'), "where": "%s:%d" % (rel, line)})
    out = []
    for name, rec in sorted(found.items()):
        k = KNOWN.get(name)
        if k:
            rec.update(group=k[0], applies=k[1], decision=k[2], reason=k[3])
        elif name.startswith(OTHER_PREFIXES):
            rec.update(group="other", applies="n/a", decision="none", reason="other backend, debug or packaging option")
        else:
            rec.update(group="unclassified", applies="?", decision="review", reason="new or unknown option: review it")
        out.append(rec)
    # CMAKE_CUDA_ARCHITECTURES is a CMake variable, not an option; list it explicitly
    if not any(r["name"] == "CMAKE_CUDA_ARCHITECTURES" for r in out):
        k = KNOWN["CMAKE_CUDA_ARCHITECTURES"]
        out.append({"name": "CMAKE_CUDA_ARCHITECTURES", "kind": "cmake", "desc": "CUDA architectures", "default": "(see CMakeLists)",
                    "where": "ggml/src/ggml-cuda/CMakeLists.txt", "group": k[0], "applies": k[1], "decision": k[2], "reason": k[3]})
    return out


def option_usage(tree, name, limit=3):
    """Where an option acts: the CMake lines that read it and the C/C++ lines that test its compile definition."""
    hits = []
    for pat in ("**/CMakeLists.txt", "**/*.cmake"):
        for f in glob.glob(os.path.join(tree, pat), recursive=True):
            if "/build" in f[len(tree):]:
                continue
            for i, line in enumerate(open(f, errors="replace"), 1):
                if re.search(r"\bif\s*\(\s*(NOT\s+)?%s\b" % re.escape(name), line):
                    hits.append("%s:%d" % (os.path.relpath(f, tree), i))
    return hits[:limit]


def runtime_switches(tree=TREE_DIR):
    """Run-time env switches read by the CUDA backend (getenv), with file:line. Those are tuned without rebuilding."""
    out = {}
    for f in glob.glob(os.path.join(tree, "ggml", "src", "ggml-cuda", "**", "*.cu*"), recursive=True):
        txt = open(f, errors="replace").read()
        for m in re.finditer(r'(?:getenv|ggml_cuda_env_tristate)\("(GGML_CUDA_[A-Z0-9_]+)"', txt):
            line = txt.count("\n", 0, m.start()) + 1
            out.setdefault(m.group(1), "%s:%d" % (os.path.relpath(f, tree), line))
    return out


def fa_head_dims(tree=TREE_DIR):
    """Head dims compiled per FA kernel family: {'vec': {D: set(types)}, 'mma_f16': set(D), 'mma_kv': {type: set(D)}}."""
    d = os.path.join(tree, "ggml", "src", "ggml-cuda", "template-instances")
    vec, mma, mma_kv, tile = {}, set(), {}, set()
    for f in glob.glob(os.path.join(d, "fattn-*.cu")):
        txt = open(f, errors="replace").read()
        for m in re.finditer(r"DECL_FATTN_VEC_CASE\(\s*(\d+),\s*GGML_TYPE_(\w+),\s*GGML_TYPE_(\w+)\)", txt):
            vec.setdefault(int(m.group(1)), set()).add((m.group(2).lower(), m.group(3).lower()))
        for m in re.finditer(r"DECL_FATTN_MMA_F16_CASE\(\s*(\d+),\s*(\d+)", txt):
            mma.add((int(m.group(1)), int(m.group(2))))
        for m in re.finditer(r"DECL_FATTN_MMA_F16_CASE_KV\(\s*(\d+),\s*(\d+),\s*\d+,\s*\d+,\s*GGML_TYPE_(\w+)\)", txt):
            mma_kv.setdefault(m.group(3).lower(), set()).add((int(m.group(1)), int(m.group(2))))
        m = re.search(r"dkq(\d+)-dv(\d+)", os.path.basename(f))
        if m and "tile" in f:
            tile.add((int(m.group(1)), int(m.group(2))))
    return {"vec": vec, "mma_f16": mma, "mma_kv": mma_kv, "tile_f16": tile}


def kv_types_supported(facts, fa):
    """KV cache types usable with flash attention on CUDA for this model's head dims (from the compiled instances)."""
    dk, dv = facts.get("head_dim_k") or 0, facts.get("head_dim_v") or 0
    ok = ["f16"] if ((dk, dv) in fa["mma_f16"] or (dk, dv) in fa["tile_f16"]) else []
    if dk == dv and dk in fa["vec"]:
        for t in ("q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "bf16"):
            if (t, t) in fa["vec"][dk] and t not in ok:
                ok.append(t)
    return ok


def cuda_archs(profile):
    archs = []
    for g in profile.get("gpus", []):
        if g.get("vendor") != "NVIDIA":
            continue
        cc = (g.get("reported") or {}).get("compute_capability")
        if not cc:
            continue
        a = cc.replace(".", "")
        if a.startswith("12") or a in ("100", "101", "103", "110"):
            a += "a"
        if a not in archs:
            archs.append(a)
    return archs


def cuda_toolkit(profile):
    tk = ((profile.get("sdks") or {}).get("cuda") or {}).get("toolkits") or []
    best = None
    for t in tk:
        v = t.get("version")
        if v and (best is None or [int(x) for x in v.split(".")[:2]] > [int(x) for x in best["version"].split(".")[:2]]):
            best = t
    return best


def _fp4_types():
    from .gguf import GGML_TYPES
    return tuple(n for n, _, _ in GGML_TYPES.values() if "FP4" in n)


FP4_TYPES = _fp4_types()


def cccl_version(tree, setting="auto", fetchcontent_dir=None):
    """The CCCL tag for GGML_CUDA_CCCL_VERSION: an explicit config value, or 'auto' = the value an existing build of
    this tree was configured with (its CMakeCache), so variants match the reference. None = the toolkit's own CCCL."""
    if setting not in (None, "auto", ""):
        return {"version": setting, "source": "config cccl_version"}
    for cache in sorted(glob.glob(os.path.join(tree, "build*", "CMakeCache.txt"))):
        for line in open(cache, errors="replace"):
            if line.startswith("GGML_CUDA_CCCL_VERSION:") and "=" in line:
                v = line.split("=", 1)[1].strip()
                if v:
                    return {"version": v, "source": "reused from %s" % os.path.relpath(cache, tree)}
    # the CCCL checkout kept outside the build folders (config fetchcontent_dir): its git tag
    src = os.path.join(fetchcontent_dir, "cccl-src") if fetchcontent_dir else None
    if src and os.path.isdir(os.path.join(src, ".git")):
        from .common import run
        rc, out, _ = run(["git", "-C", src, "describe", "--tags", "--exact-match"], timeout=30)
        if rc == 0 and out.strip():
            return {"version": out.strip(), "source": "the kept CCCL checkout (%s)" % src}
    return None


def kv_candidates(build_kv_types, facts, fa, bits_of):
    """One KV type per bit class (16 / ~8 / ~4 bits per element) among the types the build accepts and has FA
    kernels for at this model's head dims; within a class the type closest to the class width wins."""
    sup = [t for t in kv_types_supported(facts, fa) if t in build_kv_types]
    classes = {}
    for t in sup:
        b = bits_of(t)
        if not b:
            continue
        c = 16 if b >= 12 else (8 if b >= 6 else 4)
        if c not in classes or abs(b - c) < abs(bits_of(classes[c]) - c):
            classes[c] = t
    return [classes[c] for c in sorted(classes, reverse=True)]


F16_PAIR = "f16-f16"


def parse_pair(p):
    """'K-V' -> (k, v) lower-case, or None when it is not a pair."""
    m = re.fullmatch(r"\s*([A-Za-z0-9_]+)\s*-\s*([A-Za-z0-9_]+)\s*", str(p or ""))
    return (m.group(1).lower(), m.group(2).lower()) if m else None


def pair_of_profile(p):
    """The FA pair of a run profile / preset configuration: keys kv (K and V alike) with optional kv_v, or
    cache_type_k / cache_type_v (the preset INI names). None when the profile carries no K/V type."""
    k = p.get("cache_type_k") or p.get("kv")
    v = p.get("cache_type_v") or p.get("kv_v") or k
    return "%s-%s" % (str(k).lower(), str(v).lower()) if k and v else None


def run_profile_pairs(rec):
    """Pairs of one run-tune record: the server point it ended on (the profile the presets are built from)."""
    sp = (rec or {}).get("server_point") or {}
    pr = pair_of_profile(sp)
    return [pr] if pr else []


def cmake_fa_types(tree=TREE_DIR):
    """The K/V types cmake can compile FA instances for: `set(FA_TYPES ...)` in ggml/cmake/common.cmake (None if unreadable)."""
    try:
        txt = open(os.path.join(tree, "ggml", "cmake", "common.cmake")).read()
    except OSError:
        return None
    m = re.search(r"set\(\s*FA_TYPES\s+([^)]+)\)", txt)
    return m.group(1).split() if m else None


def collect_fa_pairs(sources, fa_types=None):
    """sources: [(owner, [pairs])] (approved run profiles first, then configured candidates). Returns (pairs, reasons,
    dropped): deduplicated, f16-f16 first (always compiled, common.cmake), one reason per pair naming who asked for it.
    With fa_types (cmake's FA_TYPES) a pair using another type is dropped, with a reason in `dropped` (cmake would
    abort at configure on it)."""
    why = {F16_PAIR: ["always compiled (common.cmake)"]}
    order = [F16_PAIR]
    dropped = []
    for owner, pairs in sources:
        for p in pairs or []:
            kv = parse_pair(p)
            if not kv:
                continue
            bad = [t for t in kv if fa_types is not None and t not in fa_types]
            if bad:
                dropped.append("%s (%s): type %s is not in cmake's FA_TYPES (%s)" % ("%s-%s" % kv, owner, ",".join(bad), " ".join(fa_types)))
                continue
            key = "%s-%s" % kv
            if key not in why:
                why[key] = []
                order.append(key)
            if owner not in why[key]:
                why[key].append(owner)
    return order, {p: ", ".join(why[p]) for p in order}, dropped


def compiled_pairs(feature):
    """The pairs a build's FA_QUANTS feature lists: a set, or None when it compiles every pair ('all') or the build
    does not report the feature (unknown: nothing can be refused). f16-f16 is always compiled."""
    if feature is None or str(feature).strip().lower() in ("", "all", "1", "on"):
        return None
    out = {F16_PAIR}
    for t in re.split(r"[;,\s]+", str(feature)):
        kv = parse_pair(t)
        if kv:
            out.add("%s-%s" % kv)
    return out


def nearest_compiled_pair(pair, compiled):
    """The rule: the compiled pair with the same K type (f16-f16 first when it is among them), else f16-f16."""
    kv = parse_pair(pair)
    same_k = sorted(p for p in compiled if kv and parse_pair(p)[0] == kv[0] and p != pair)
    if same_k:
        return same_k[0]
    return F16_PAIR


def check_fa_pairs(profiles, feature, policy="refuse"):
    """profiles: [(name, pair)]. For each profile whose pair the build did not compile: refuse it (policy 'refuse') or
    keep it with a warning (policy 'warn'; at run time CUDA converts K and V to f16 for an uncompiled pair, which is
    slow but correct). Returns {'ok': [...], 'refused': [...], 'warned': [...]} with a message naming the nearest
    compiled pair."""
    comp = compiled_pairs(feature)
    res = {"ok": [], "refused": [], "warned": [], "compiled": sorted(comp) if comp is not None else None, "policy": policy}
    for name, pair in profiles:
        if comp is None or pair is None or pair in comp:
            res["ok"].append(name)
            continue
        near = nearest_compiled_pair(pair, comp)
        msg = ("%s: FA pair %s is not in the build's GGML_CUDA_FA_QUANTS (%s); nearest compiled pair: %s"
               % (name, pair, ";".join(sorted(comp)), near))
        (res["refused"] if policy != "warn" else res["warned"]).append({"name": name, "pair": pair, "nearest": near, "message": msg})
    return res


def coverage(profile, models, kv_types=None, tree=TREE_DIR, cccl="auto", fetchcontent_dir=None, fa_pairs=None):
    """Coverage options for the union of target models. models: list of dicts with 'name' and 'facts' (opt.modelinfo);
    a model may carry 'fa_pairs' (its approved run profiles' K-V pairs); fa_pairs = configured extra candidates.
    Returns (flags, reasons, per_model) where reasons maps flag -> list of human-readable reasons with their inputs."""
    flags, reasons, per_model = {}, {}, {}
    nv = [g for g in profile.get("gpus", []) if g.get("vendor") == "NVIDIA" and (g.get("access") or {}).get("ok", True)]
    tk = cuda_toolkit(profile)
    if nv and tk:
        flags["GGML_CUDA"] = True
        reasons["GGML_CUDA"] = ["NVIDIA GPU %s accessible; CUDA toolkit %s at %s" % (nv[0].get("name"), tk.get("version"), tk.get("path"))]
        nvcc = os.path.join(tk.get("path") or "", "bin", "nvcc")
        if os.path.exists(nvcc):
            flags["CMAKE_CUDA_COMPILER"] = nvcc
        archs = cuda_archs(profile)
        flags["CMAKE_CUDA_ARCHITECTURES"] = ";".join(a + "-real" for a in archs)
        reasons["CMAKE_CUDA_ARCHITECTURES"] = ["detected compute capability -> %s (real SASS only: the build runs on this machine)" % ",".join(archs)]
    fa = fa_head_dims(tree)
    sources = []
    for m in models:
        f = m["facts"]
        name = m["name"]
        sup = kv_types_supported(f, fa)
        use = [t for t in (m.get("kv_types") or kv_types or sup) if t in sup]
        per_model[name] = {"head_dim": [f.get("head_dim_k"), f.get("head_dim_v")], "kv_types_fa": use,
                           "kv_types_unsupported": [t for t in (m.get("kv_types") or kv_types or []) if t not in sup],
                           "quant_types": sorted((f.get("types") or {}).keys()),
                           "fp4": [t for t in (f.get("types") or {}) if t in FP4_TYPES], "nextn": f.get("nextn") or 0,
                           "arch": f.get("arch")}
        mine = ["%s-%s" % (t, t) for t in use]
        bad = []
        for p in (m.get("fa_pairs") or []):
            kv = parse_pair(p)
            if kv and kv[0] in sup and kv[1] in sup:
                mine.append("%s-%s" % kv)
            elif kv:
                bad.append(p)
        if bad:
            per_model[name]["fa_pairs_unsupported"] = bad
        per_model[name]["fa_pairs"] = mine
        sources.append((name, mine))
        for d in m.get("drafters", []):
            if d.get("facts", {}).get("arch") in ("dflash", "dspark"):
                per_model[name]["drafter"] = d["facts"]["arch"]
        if per_model[name]["fp4"] and flags.get("CMAKE_CUDA_ARCHITECTURES") and "a-real" not in flags["CMAKE_CUDA_ARCHITECTURES"]:
            reasons.setdefault("warnings", []).append("%s has FP4 tensors but no 'a' architecture is selected" % name)
    if flags.get("GGML_CUDA"):
        sources.append(("config fa_pairs", fa_pairs or []))
        pairs, why, dropped = collect_fa_pairs(sources, cmake_fa_types(tree))   # f16-f16 first: always compiled (common.cmake)
        if dropped:
            reasons.setdefault("warnings", []).extend("FA pair dropped: " + d for d in dropped)
        flags["GGML_CUDA_FA_QUANTS"] = ";".join(pairs)
        reasons["GGML_CUDA_FA_QUANTS"] = ["%s: head dims %s -> FA K/V types %s" % (n, pm["head_dim"], ",".join(pm["kv_types_fa"]))
                                          for n, pm in per_model.items()] + ["%s: %s" % (p, why[p]) for p in pairs]
        cv = cccl_version(tree, cccl, fetchcontent_dir)
        if cv:
            flags["GGML_CUDA_CCCL_VERSION"] = cv["version"]
            reasons["GGML_CUDA_CCCL_VERSION"] = ["%s (%s)" % (cv["version"], cv["source"])]
    flags["GGML_NATIVE"] = True
    reasons["GGML_NATIVE"] = ["the build runs on the target machine (installer mode)"]
    flags["LLAMA_BUILD_TESTS"] = True
    reasons["LLAMA_BUILD_TESTS"] = ["test-backend-ops validates each variant"]
    return flags, reasons, per_model


def speed_candidates(profile, base_flags, options, runtime):
    """Every option classified speed + measure that applies to the detected hardware becomes a variant (a delta on
    the coverage flags). An option with a run-time equivalent in the backend (a *_DISABLE_* / *_FORCE_* env read)
    is measured on the base build without rebuilding."""
    out = []
    has_nv = bool(base_flags.get("GGML_CUDA"))
    for o in options:
        if o.get("group") != "speed" or o.get("decision") != "measure":
            continue
        if o.get("applies") == "nvidia" and not has_nv:
            continue
        if o.get("applies") == "cpu" and o["name"] in ("GGML_CPU_ALL_VARIANTS", "GGML_LTO"):
            # host-code options: only relevant when a target runs weights on the CPU; measured on such targets
            out.append({"id": o["name"].lower().replace("ggml_", ""), "flags": _toggle(o), "env": {},
                        "why": o["reason"], "needs_cpu_target": True})
            continue
        env_twin = None
        stem = o["name"].replace("GGML_CUDA_", "")
        for sw, where in runtime.items():
            if stem in sw and ("DISABLE" in sw or "FORCE" in sw):
                env_twin = (sw, where)
        if env_twin and o.get("default") == "ON" or (env_twin and o["name"].endswith("GRAPHS")):
            out.append({"id": "base+" + env_twin[0].lower(), "flags": {}, "env": {env_twin[0]: "1"}, "runtime_only": True, "option": o["name"],
                        "why": "%s; run-time twin %s (%s)" % (o["reason"], env_twin[0], env_twin[1])})
            continue
        out.append({"id": stem.lower().replace("_", "-"), "flags": _toggle(o), "env": {}, "why": o["reason"], "option": o["name"]})
    return out


def _toggle(o):
    d = str(o.get("default", "OFF")).upper()
    return {o["name"]: d not in ("ON", "TRUE", "1")}
